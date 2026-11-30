"""Tests run on a small population so CI stays fast (about 10-20 s)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lookalike.data import FEATURES, SENSITIVE, TRUE_DRIVERS, generate_users, make_population
from lookalike.evaluate import compare_methods, precision_curve, top_n
from lookalike.expand import knn_scores, random_scores, segment_rule_scores
from lookalike.fairness import composition, disparity_ratio, proxy_auc
from lookalike.select import encode, feature_importance, select_features

N = 12_000


@pytest.fixture(scope="module")
def pop():
    return make_population(N, seed=7, seed_size=150)


@pytest.fixture(scope="module")
def candidates(pop):
    return np.setdiff1d(np.arange(N), pop.seed_idx)


@pytest.fixture(scope="module")
def importance(pop):
    return feature_importance(pop.users, pop.seed_idx, n_repeats=5, random_state=0)


# --- data -------------------------------------------------------------------------------

def test_generator_is_reproducible():
    a = generate_users(2_000, seed=3)
    b = generate_users(2_000, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(generate_users(2_000, seed=4))


def test_target_rate_is_calibrated():
    users = generate_users(20_000, seed=1, target_rate=0.05)
    assert 0.04 < users["is_target"].mean() < 0.06


def test_sensitive_attributes_are_not_model_features():
    assert not set(SENSITIVE) & set(FEATURES)
    assert "is_target" not in FEATURES


def test_seed_is_only_targets_and_unique(pop):
    seed_users = pop.users.iloc[pop.seed_idx]
    assert seed_users["is_target"].all()
    assert len(np.unique(pop.seed_idx)) == len(pop.seed_idx) == 150


def test_seed_larger_than_targets_fails():
    with pytest.raises(ValueError):
        make_population(1_000, seed=1, target_rate=0.01, seed_size=500)


# --- feature selection ------------------------------------------------------------------

def test_encode_one_hot_groups():
    users = generate_users(500, seed=1)
    X, cols = encode(users, ["device_type", "sports_share"])
    assert cols["device_type"] == ["device_type_ctv", "device_type_desktop", "device_type_mobile"]
    assert X.shape == (500, 4)
    assert (X[cols["device_type"]].sum(axis=1) == 1).all()


def test_random_forest_finds_the_main_driver_and_skips_noise(importance):
    selected = select_features(importance, top_k=5)
    assert importance.iloc[0]["feature"] == "sports_share"
    assert len(set(selected) & set(TRUE_DRIVERS)) >= 3
    assert not [f for f in selected if f.startswith("noise_")]


def test_select_features_respects_threshold():
    imp = pd.DataFrame({"feature": ["a", "b", "c"], "importance": [0.3, 0.0, -0.1], "std": [0, 0, 0]})
    assert select_features(imp, top_k=5) == ["a"]
    assert select_features(imp, top_k=1, min_importance=-1) == ["a"]


# --- expansion --------------------------------------------------------------------------

def test_seed_members_score_highest_against_themselves(pop):
    # A seed user compared with the seed has distance 0 to itself, so it outranks everyone.
    users = pop.users
    probe = np.r_[pop.seed_idx[:5], np.arange(5)]
    s = knn_scores(users, pop.seed_idx, probe, ["sports_share", "completion_rate"], k=1)
    assert np.allclose(s[:5], 0.0)
    assert (s[5:] <= 0).all()


def test_segment_rule_prefers_overrepresented_cells(pop, candidates):
    s = segment_rule_scores(pop.users, pop.seed_idx, candidates)
    ctv = pop.users["device_type"].to_numpy()[candidates] == "ctv"
    assert s[ctv].mean() > s[~ctv].mean()   # CTV is a true driver, so it is over-represented


def test_lookalike_beats_baselines_on_holdout(pop, candidates, importance):
    labels = pop.users["is_target"].to_numpy()[candidates]
    selected = select_features(importance, top_k=5)
    scores = {
        "rf": knn_scores(pop.users, pop.seed_idx, candidates, selected),
        "random": random_scores(candidates),
        "rule": segment_rule_scores(pop.users, pop.seed_idx, candidates),
    }
    t = compare_methods(scores, labels, sizes=(0.05,)).set_index("method")["lift"]
    assert t["rf"] > 2.0
    assert t["rf"] > t["rule"] > 0.8
    assert 0.5 < t["random"] < 1.6


# --- evaluation -------------------------------------------------------------------------

def test_precision_curve_perfect_and_worst_ranking():
    labels = np.r_[np.ones(10), np.zeros(90)].astype(bool)
    perfect = precision_curve(labels.astype(float), labels, np.array([0.1, 1.0]))
    assert perfect["precision"].tolist() == [1.0, 0.1]
    assert perfect["lift"].iloc[0] == pytest.approx(10.0)
    assert perfect["recall"].tolist() == [1.0, 1.0]
    worst = precision_curve(-labels.astype(float), labels, np.array([0.1]))
    assert worst["precision"].iloc[0] == 0.0


def test_top_n_returns_highest():
    assert set(top_n(np.array([0.1, 0.9, 0.5, 0.7]), 2)) == {1, 3}


# --- fairness ---------------------------------------------------------------------------

def test_composition_shares_and_rates():
    users = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 4, "is_target": [True, False] * 5})
    comp = composition(users, np.arange(10), np.array([0, 1, 2, 6]), "g")
    assert comp["population"].sum() == pytest.approx(1.0)
    assert comp.loc["a", "lookalike"] == pytest.approx(0.75)
    assert comp.loc["a", "selection_rate"] == pytest.approx(0.5)
    assert comp.loc["b", "selection_rate"] == pytest.approx(0.25)
    assert disparity_ratio(comp) == pytest.approx(0.5)


def test_proxy_auc_detects_proxies_and_noise(pop):
    users = pop.users
    # kids_share depends on age in the generator; the noise columns do not.
    assert proxy_auc(users, ["kids_share", "night_share"], "age_band", "35-54", sample=6_000) > 0.6
    assert abs(proxy_auc(users, ["noise_1", "noise_2"], "gender", "M", sample=6_000) - 0.5) < 0.05


# --- end to end -------------------------------------------------------------------------

def test_run_demo_writes_report_and_charts(tmp_path):
    import run_demo

    r = run_demo.run(n_users=6_000, seed_size=100, audience_share=0.05, top_k=4, k=5, seed=11, out=tmp_path)
    for name in ("report.md", "feature_importance.png", "size_vs_precision.png", "audience_composition.png"):
        assert (tmp_path / name).stat().st_size > 1_000
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "synthetic data" in text and "Proxy test" in text
    assert len(r["selected"]) <= 4
