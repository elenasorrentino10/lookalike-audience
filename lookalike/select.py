"""Step 1: a Random Forest tells which features separate the seed from everyone else.

Positive-unlabeled setup: the seed is labelled 1, a random sample of the other users is
labelled 0. Some of those "negatives" are in fact hidden targets, so the classifier is
biased; we only use it to *rank features*, not to score users.

Importance is grouped permutation importance (a one-hot feature is shuffled as one block),
measured as the drop in ROC AUC on a validation split. Impurity importance is not used: it
favours continuous and high-cardinality features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .data import CATEGORICAL, FEATURES


def encode(users: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """One-hot the categorical features. Returns the matrix and feature -> columns."""
    cols: dict[str, list[str]] = {}
    parts = []
    for f in features:
        if f in CATEGORICAL:
            d = pd.get_dummies(users[f], prefix=f, dtype=float)
            parts.append(d)
            cols[f] = list(d.columns)
        else:
            parts.append(users[[f]].astype(float))
            cols[f] = [f]
    return pd.concat(parts, axis=1), cols


def feature_importance(
    users: pd.DataFrame,
    seed_idx: np.ndarray,
    features: list[str] = FEATURES,
    neg_ratio: int = 10,
    n_repeats: int = 10,
    random_state: int = 0,
) -> pd.DataFrame:
    """Grouped permutation importance of each feature (mean and std of the AUC drop)."""
    rng = np.random.default_rng(random_state)
    others = np.setdiff1d(np.arange(len(users)), seed_idx)
    neg_idx = rng.choice(others, min(len(others), neg_ratio * len(seed_idx)), replace=False)
    idx = np.concatenate([seed_idx, neg_idx])
    y = np.r_[np.ones(len(seed_idx)), np.zeros(len(neg_idx))]

    X, cols = encode(users, features)
    X = X.iloc[idx].reset_index(drop=True)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=random_state
    )
    rf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    ).fit(X_tr, y_tr)
    base = roc_auc_score(y_va, rf.predict_proba(X_va)[:, 1])

    rows = []
    for f in features:
        drops = []
        for _ in range(n_repeats):
            Xp = X_va.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols[f]] = Xp[cols[f]].to_numpy()[perm]
            drops.append(base - roc_auc_score(y_va, rf.predict_proba(Xp)[:, 1]))
        rows.append({"feature": f, "importance": float(np.mean(drops)), "std": float(np.std(drops))})
    out = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    out.attrs["validation_auc"] = float(base)
    return out


def select_features(importance: pd.DataFrame, top_k: int = 5, min_importance: float = 0.0) -> list[str]:
    """Top-k features whose importance is above `min_importance`."""
    keep = importance[importance["importance"] > min_importance]
    return keep["feature"].head(top_k).tolist()
