"""Synthetic users with a hidden "true" audience.

Everything here is invented with a fixed seed. Nothing is modelled on a real platform,
broadcaster or advertiser. Field names follow the fake log-level data of
`adserver-log-analyzer` (device_type, region, impressions, completion rate), as if the
behavioural features had been aggregated per device from those logs.

The generator knows the truth: `is_target` marks users who would respond to an invented
"sports streaming" campaign. A look-alike model never sees it, except for a small seed.
Age and gender are invented too; they are *sensitive* attributes and are never given to
the model, but some behaviour depends on them, so behaviour can act as a proxy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEVICE_TYPES = ["ctv", "mobile", "desktop"]          # same values as adserver-log-analyzer
REGIONS = ["north-west", "north-east", "centre", "south", "islands"]
REGION_MIX = [0.27, 0.19, 0.20, 0.23, 0.11]
AGE_BANDS = ["18-34", "35-54", "55+"]
AGE_MIX = [0.30, 0.35, 0.35]
GENDERS = ["F", "M"]

# Device mix by age band (younger users watch more on mobile).
DEVICE_BY_AGE = {
    "18-34": [0.35, 0.45, 0.20],
    "35-54": [0.50, 0.30, 0.20],
    "55+": [0.62, 0.18, 0.20],
}

SENSITIVE = ["age_band", "gender"]
CATEGORICAL = ["device_type", "region"]
NUMERIC = [
    "sessions_per_week",
    "avg_session_min",
    "impressions_per_week",
    "completion_rate",
    "night_share",
    "weekend_share",
    "sports_share",
    "news_share",
    "kids_share",
    "days_since_last_visit",
    "noise_1",
    "noise_2",
    "noise_3",
    "noise_4",
]
FEATURES = CATEGORICAL + NUMERIC                      # what the model may use
# The features that really drive `is_target` in this generator (used only by tests/docs).
TRUE_DRIVERS = ["sports_share", "completion_rate", "weekend_share", "device_type", "days_since_last_visit"]


@dataclass(frozen=True)
class Population:
    users: pd.DataFrame      # one row per user, includes is_target and sensitive columns
    seed_idx: np.ndarray     # row positions of the seed (known targets)
    target_rate: float       # share of is_target in the whole population


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std()


def _beta(rng: np.random.Generator, mean: np.ndarray | float, conc: float, n: int) -> np.ndarray:
    mean = np.clip(np.broadcast_to(mean, (n,)), 0.01, 0.99)
    return rng.beta(mean * conc, (1 - mean) * conc)


def _intercept_for_rate(score: np.ndarray, rate: float) -> float:
    """Bisection: intercept a such that mean(sigmoid(a + score)) == rate."""
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(mid + score)))).mean() < rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def generate_users(n: int = 50_000, seed: int = 42, target_rate: float = 0.04) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.choice(AGE_BANDS, n, p=AGE_MIX)
    gender = rng.choice(GENDERS, n)
    region = rng.choice(REGIONS, n, p=REGION_MIX)
    device = np.empty(n, dtype=object)
    for band, mix in DEVICE_BY_AGE.items():
        m = age == band
        device[m] = rng.choice(DEVICE_TYPES, m.sum(), p=mix)

    young, old = age == "18-34", age == "55+"
    male = gender == "M"
    ctv = device == "ctv"

    sessions = rng.gamma(3.0, 1.5 + 0.6 * old, n)
    session_min = rng.lognormal(np.log(18 + 14 * ctv), 0.5)
    impressions = rng.poisson(1.5 * sessions)
    completion = _beta(rng, 0.62 + 0.18 * ctv - 0.05 * (device == "mobile"), 12, n)
    night = _beta(rng, 0.12 + 0.12 * young - 0.05 * old, 10, n)
    weekend = _beta(rng, 0.33, 8, n)
    sports = _beta(rng, 0.10 + 0.07 * male, 6, n)
    news = _beta(rng, 0.10 + 0.10 * old, 8, n)
    kids = _beta(rng, 0.04 + 0.08 * (age == "35-54"), 6, n)
    days_since = rng.geometric(np.clip(0.08 * sessions, 0.02, 0.9)) - 1

    users = pd.DataFrame(
        {
            "device_id": [f"d{seed:02d}-{i:07d}" for i in range(n)],
            "device_type": device,
            "region": region,
            "sessions_per_week": sessions.round(2),
            "avg_session_min": session_min.round(1),
            "impressions_per_week": impressions,
            "completion_rate": completion.round(3),
            "night_share": night.round(3),
            "weekend_share": weekend.round(3),
            "sports_share": sports.round(3),
            "news_share": news.round(3),
            "kids_share": kids.round(3),
            "days_since_last_visit": days_since,
            "noise_1": rng.normal(size=n).round(3),
            "noise_2": rng.normal(size=n).round(3),
            "noise_3": rng.uniform(size=n).round(3),
            "noise_4": rng.integers(0, 10, n),
            "age_band": age,
            "gender": gender,
        }
    )

    # Hidden truth: behaviour only (no age or gender term), but behaviour depends on them.
    score = (
        2.2 * _z(sports)
        + 1.2 * _z(completion)
        + 0.9 * _z(weekend)
        + 0.8 * ctv
        - 0.6 * _z(np.log1p(days_since))
    )
    a = _intercept_for_rate(score, target_rate)
    p = 1 / (1 + np.exp(-(a + score)))
    users["is_target"] = rng.random(n) < p
    return users


def make_population(
    n: int = 50_000, seed: int = 42, target_rate: float = 0.04, seed_size: int = 300
) -> Population:
    """Users plus a seed: `seed_size` targets drawn at random. The other targets stay hidden."""
    users = generate_users(n, seed, target_rate)
    rng = np.random.default_rng(seed + 1)
    targets = np.flatnonzero(users["is_target"].to_numpy())
    if seed_size > len(targets):
        raise ValueError(f"seed_size {seed_size} > number of targets {len(targets)}")
    seed_idx = np.sort(rng.choice(targets, seed_size, replace=False))
    return Population(users, seed_idx, float(users["is_target"].mean()))
