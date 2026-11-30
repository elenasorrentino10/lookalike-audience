"""Step 2: rank every non-seed user by how close they are to the seed (kNN).

Features are standardised on the whole population, then each candidate gets the mean
Euclidean distance to its k nearest seed users. Lower distance = more similar; the score is
the negative distance so that "higher is better" everywhere in the package.

Also here: the two simple baselines the method is compared with.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .select import encode


def knn_scores(
    users: pd.DataFrame, seed_idx: np.ndarray, candidates: np.ndarray, features: list[str], k: int = 10
) -> np.ndarray:
    """Similarity score of each candidate (same order as `candidates`)."""
    X, _ = encode(users, features)
    Z = StandardScaler().fit_transform(X.to_numpy())
    nn = NearestNeighbors(n_neighbors=min(k, len(seed_idx))).fit(Z[seed_idx])
    dist, _ = nn.kneighbors(Z[candidates])
    return -dist.mean(axis=1)


def segment_rule_scores(
    users: pd.DataFrame,
    seed_idx: np.ndarray,
    candidates: np.ndarray,
    by: tuple[str, ...] = ("device_type", "region"),
    random_state: int = 0,
) -> np.ndarray:
    """Classic segment index: (share of seed in the cell) / (share of population in the cell).

    Every candidate gets the index of its cell; ties are broken at random.
    """
    cell = users[list(by)].astype(str).agg("|".join, axis=1)
    pop_share = cell.value_counts(normalize=True)
    seed_share = cell.iloc[seed_idx].value_counts(normalize=True)
    index = (seed_share / pop_share).fillna(0.0)
    s = cell.iloc[candidates].map(index).fillna(0.0).to_numpy()
    jitter = np.random.default_rng(random_state).random(len(candidates)) * 1e-6
    return s + jitter


def random_scores(candidates: np.ndarray, random_state: int = 0) -> np.ndarray:
    return np.random.default_rng(random_state).random(len(candidates))
