"""Honest evaluation on the hidden holdout.

Candidates are all users outside the seed. The targets among them were never shown to the
model: they are the holdout. For an audience of the top-N candidates we report
precision (share of targets), recall (share of hidden targets found) and lift
(precision / base rate among candidates). Lift 1 = no better than random.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_SIZES = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)


def top_n(scores: np.ndarray, n: int) -> np.ndarray:
    """Positions of the n highest scores (stable: ties keep input order)."""
    return np.argsort(-scores, kind="stable")[:n]


def precision_curve(scores: np.ndarray, labels: np.ndarray, sizes: np.ndarray) -> pd.DataFrame:
    """Precision, recall and lift for audiences of the given sizes (fractions of candidates)."""
    labels = np.asarray(labels, dtype=bool)
    order = np.argsort(-scores, kind="stable")
    hits = np.cumsum(labels[order])
    base = labels.mean()
    rows = []
    for f in sizes:
        n = max(1, int(round(f * len(labels))))
        prec = hits[n - 1] / n
        rows.append(
            {
                "audience_share": float(f),
                "audience_size": n,
                "precision": float(prec),
                "recall": float(hits[n - 1] / labels.sum()),
                "lift": float(prec / base),
            }
        )
    return pd.DataFrame(rows)


def compare_methods(
    method_scores: dict[str, np.ndarray], labels: np.ndarray, sizes=DEFAULT_SIZES
) -> pd.DataFrame:
    frames = []
    for name, s in method_scores.items():
        df = precision_curve(s, labels, np.asarray(sizes))
        df.insert(0, "method", name)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
