"""Fairness and sensitive-attribute checks.

Age and gender are never given to the model. That is not enough: other features can act as
proxies. Two checks:

1. Composition: share of each group in the population, in the hidden true audience and in
   the look-alike audience, plus each group's selection rate and the min/max ratio of
   those rates (the "four-fifths" style disparity ratio; 1 = equal rates).
2. Proxy test: how well the features used by the model predict the sensitive attribute
   (cross-validated ROC AUC of a logistic regression; 0.5 = no information).

These are diagnostics, not a legal assessment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .select import encode


def composition(
    users: pd.DataFrame, candidates: np.ndarray, audience: np.ndarray, attr: str
) -> pd.DataFrame:
    """Group shares and selection rates. `audience` holds row positions in `users`."""
    cand = users.iloc[candidates]
    aud = users.iloc[audience]
    true_aud = cand[cand["is_target"]]
    out = pd.DataFrame(
        {
            "population": cand[attr].value_counts(normalize=True),
            "true_audience": true_aud[attr].value_counts(normalize=True),
            "lookalike": aud[attr].value_counts(normalize=True),
        }
    ).fillna(0.0)
    out["selection_rate"] = (aud[attr].value_counts() / cand[attr].value_counts()).fillna(0.0)
    out.index.name = attr
    return out.sort_index()


def disparity_ratio(comp: pd.DataFrame) -> float:
    """min / max selection rate across groups (1 = equal; < 0.8 is a common warning line)."""
    r = comp["selection_rate"]
    return float(r.min() / r.max()) if r.max() > 0 else float("nan")


def proxy_auc(
    users: pd.DataFrame,
    features: list[str],
    attr: str,
    positive: str,
    sample: int = 10_000,
    random_state: int = 0,
) -> float:
    """Cross-validated AUC for predicting `attr == positive` from `features`."""
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(users), min(sample, len(users)), replace=False)
    X, _ = encode(users.iloc[idx], features)
    y = (users[attr].iloc[idx] == positive).to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return float(cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean())
