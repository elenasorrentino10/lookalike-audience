"""Run the whole demo: synthetic users -> feature selection -> kNN expansion -> evaluation.

Writes docs/report.md and three PNG charts. Every number in the report comes from this run.

    python run_demo.py                      # 50,000 users, seed of 300, audience 5%
    python run_demo.py --users 10000 --out /tmp/demo
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lookalike.data import FEATURES, TRUE_DRIVERS, make_population  # noqa: E402
from lookalike.evaluate import DEFAULT_SIZES, compare_methods, precision_curve, top_n  # noqa: E402
from lookalike.expand import knn_scores, random_scores, segment_rule_scores  # noqa: E402
from lookalike.fairness import composition, disparity_ratio, proxy_auc  # noqa: E402
from lookalike.select import feature_importance, select_features  # noqa: E402

# Reference categorical palette (validated light-mode steps), plus neutral grey for "random".
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GREY, INK, INK2, GRID, SURFACE = "#8a8984", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
METHOD_COLORS = {
    "RF-selected kNN": BLUE,
    "kNN, all features": ORANGE,
    "segment rule": AQUA,
    "random": GREY,
}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def run(n_users: int, seed_size: int, audience_share: float, top_k: int, k: int, seed: int, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    pop = make_population(n_users, seed, seed_size=seed_size)
    users = pop.users
    candidates = np.setdiff1d(np.arange(len(users)), pop.seed_idx)
    labels = users["is_target"].to_numpy()[candidates]

    imp = feature_importance(users, pop.seed_idx, random_state=seed)
    selected = select_features(imp, top_k=top_k)

    scores = {
        "RF-selected kNN": knn_scores(users, pop.seed_idx, candidates, selected, k=k),
        "kNN, all features": knn_scores(users, pop.seed_idx, candidates, FEATURES, k=k),
        "segment rule": segment_rule_scores(users, pop.seed_idx, candidates, random_state=seed),
        "random": random_scores(candidates, random_state=seed),
    }
    table = compare_methods(scores, labels, DEFAULT_SIZES)
    curve_sizes = np.geomspace(0.002, 1.0, 60)
    curves = {m: precision_curve(s, labels, curve_sizes) for m, s in scores.items()}

    n_aud = int(round(audience_share * len(candidates)))
    audience = candidates[top_n(scores["RF-selected kNN"], n_aud)]
    comp = {a: composition(users, candidates, audience, a) for a in ("age_band", "gender")}
    proxy = pd.DataFrame(
        [
            {
                "attribute": f"{attr} = {pos}",
                "selected features": proxy_auc(users, selected, attr, pos, random_state=seed),
                "all model features": proxy_auc(users, FEATURES, attr, pos, random_state=seed),
            }
            for attr, pos in (("gender", "M"), ("age_band", "18-34"), ("age_band", "55+"))
        ]
    )

    _plot_importance(imp, selected, out / "feature_importance.png")
    _plot_curves(curves, labels.mean(), audience_share, out / "size_vs_precision.png")
    _plot_composition(comp, out / "audience_composition.png")
    _write_report(out / "report.md", pop, n_users, seed_size, seed, k, imp, selected, table,
                  audience_share, n_aud, comp, proxy, labels.mean(), int(labels.sum()))
    return {"importance": imp, "selected": selected, "table": table, "composition": comp, "proxy": proxy}


def _plot_importance(imp: pd.DataFrame, selected: list[str], path: Path):
    d = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.2), facecolor=SURFACE)
    colors = [BLUE if f in selected else "#c9c8c2" for f in d["feature"]]
    ax.barh(d["feature"], d["importance"], xerr=d["std"], color=colors, height=0.6,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.axvline(0, color=INK2, linewidth=0.8)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("drop in validation ROC AUC when the feature is shuffled", color=INK2, fontsize=9)
    ax.set_title(f"Feature importance (Random Forest, grouped permutation)\n"
                 f"blue = the {len(selected)} features passed to kNN", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_curves(curves: dict[str, pd.DataFrame], base: float, audience_share: float, path: Path):
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    for m, c in curves.items():
        ax.plot(c["audience_share"] * 100, c["precision"] * 100, color=METHOD_COLORS[m],
                linewidth=2, label=m)
    ax.axhline(base * 100, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"base rate {base:.1%}", (0.25, base * 100), xytext=(0, 4), textcoords="offset points",
                fontsize=8, color=INK2)
    ax.axvline(audience_share * 100, color=GRID, linewidth=1.2)
    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["0.2%", "0.5%", "1%", "2%", "5%", "10%", "20%", "50%", "100%"])
    ax.set_xlim(0.2, 100)
    ax.set_ylim(0, None)
    _style(ax)
    ax.set_xlabel("audience size (share of non-seed users, log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("precision: share of hidden targets in the audience (%)", color=INK2, fontsize=9)
    ax.set_title("Bigger audience, lower precision: look-alike vs baselines on the holdout",
                 loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_composition(comp: dict[str, pd.DataFrame], path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [3, 2]})
    series = [("population", "population", GREY), ("true_audience", "true audience (hidden)", AQUA),
              ("lookalike", "look-alike audience", BLUE)]
    for ax, (attr, df) in zip(axes, comp.items()):
        x = np.arange(len(df))
        w = 0.26
        for i, (col, label, color) in enumerate(series):
            ax.bar(x + (i - 1) * (w + 0.02), df[col] * 100, width=w, color=color, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(df.index)
        _style(ax)
        ax.grid(axis="x", visible=False)
        ax.set_title(attr, loc="left", color=INK, fontsize=10)
        ax.set_ylabel("share (%)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.suptitle("Who ends up in the audience? (age and gender were never given to the model)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_report(path, pop, n_users, seed_size, seed, k, imp, selected, table, audience_share, n_aud,
                  comp, proxy, cand_base, n_hidden):
    t = table.copy()
    t["audience_share"] = (t["audience_share"] * 100).map(lambda v: f"{v:g}%")
    wide = t.pivot(index="audience_share", columns="method", values="lift")
    wide = wide.loc[[f"{s * 100:g}%" for s in DEFAULT_SIZES], list(METHOD_COLORS)].reset_index()
    prec = t[t["method"] == "RF-selected kNN"][["audience_share", "audience_size", "precision", "recall", "lift"]]

    found = [f for f in selected if f in TRUE_DRIVERS]
    parts = [
        "# Look-alike demo report",
        "",
        "Generated by `run_demo.py` on **synthetic data**. Every number below comes from this run; "
        "none is a benchmark of a real platform.",
        "",
        f"- users: {n_users:,} (generator seed {seed}); hidden true audience: "
        f"{pop.target_rate:.2%} of users",
        f"- seed: {seed_size} known targets; holdout: the {n_hidden:,} "
        f"other targets, hidden among {n_users - seed_size:,} candidates (base rate {cand_base:.2%})",
        f"- kNN: k = {k}, mean distance to the k nearest seed users, standardised features",
        "",
        "## 1. Feature selection (Random Forest)",
        "",
        f"Validation ROC AUC of seed vs random users: {imp.attrs['validation_auc']:.3f}. "
        f"Selected for kNN: {', '.join(f'`{f}`' for f in selected)}. "
        f"Of these, {len(found)} are true drivers in the generator ({', '.join(found) or 'none'}).",
        "",
        _md(imp, ".4f"),
        "",
        "![feature importance](feature_importance.png)",
        "",
        "## 2. Holdout evaluation: lift by audience size",
        "",
        "Lift = precision / base rate among candidates. 1.0 = random.",
        "",
        _md(wide, ".2f"),
        "",
        "RF-selected kNN in detail:",
        "",
        _md(prec, ".3f"),
        "",
        "![size vs precision](size_vs_precision.png)",
        "",
        f"## 3. Fairness checks on the look-alike audience (top {audience_share:.0%} = {n_aud:,} users)",
        "",
    ]
    for attr, df in comp.items():
        parts += [f"**{attr}** - disparity ratio (min/max selection rate): {disparity_ratio(df):.2f}", "",
                  _md(df.reset_index(), ".3f"), ""]
    parts += [
        "![audience composition](audience_composition.png)",
        "",
        "**Proxy test** - cross-validated ROC AUC for predicting the sensitive attribute from the "
        "features (0.5 = no information):",
        "",
        _md(proxy, ".3f"),
        "",
    ]
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--users", type=int, default=50_000)
    p.add_argument("--seed-size", type=int, default=300)
    p.add_argument("--audience", type=float, default=0.05, help="audience share for the fairness check")
    p.add_argument("--top-k", type=int, default=5, help="features passed from the Random Forest to kNN")
    p.add_argument("--k", type=int, default=10, help="neighbours in the seed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("docs"))
    a = p.parse_args()
    r = run(a.users, a.seed_size, a.audience, a.top_k, a.k, a.seed, a.out)
    print(r["table"][r["table"]["audience_share"].isin([0.01, 0.05, 0.2])].to_string(index=False))
    print("selected:", r["selected"])
    print(f"report: {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
