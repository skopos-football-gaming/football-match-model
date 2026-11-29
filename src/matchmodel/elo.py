"""Elo ratings as a simple baseline.

Ratings update after every match. To turn a rating difference into home win,
draw and away win probabilities, an ordered (cumulative) logit is fitted on
past matches only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class Elo:
    k: float = 20.0
    home_adv: float = 60.0
    init: float = 1500.0
    ratings: dict = field(default_factory=dict)

    def expected(self, home: str, away: str) -> float:
        rh = self.ratings.get(home, self.init) + self.home_adv
        ra = self.ratings.get(away, self.init)
        return 1 / (1 + 10 ** ((ra - rh) / 400))

    def diff(self, home: str, away: str) -> float:
        return self.ratings.get(home, self.init) + self.home_adv - self.ratings.get(away, self.init)

    def update(self, home: str, away: str, hg: int, ag: int) -> None:
        e = self.expected(home, away)
        s = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        mult = np.log1p(abs(hg - ag)) + 1  # bigger wins move ratings more
        delta = self.k * mult * (s - e)
        self.ratings[home] = self.ratings.get(home, self.init) + delta
        self.ratings[away] = self.ratings.get(away, self.init) - delta


def fit_ordered_logit(d: np.ndarray, outcome: np.ndarray) -> tuple[float, float, float]:
    """outcome: 0 away win, 1 draw, 2 home win. Returns (beta, c1, c2)."""
    def nll(p):
        b, c1, gap = p
        c2 = c1 + np.exp(gap)
        z = b * d
        p_a = 1 / (1 + np.exp(-(c1 - z)))
        p_ad = 1 / (1 + np.exp(-(c2 - z)))
        probs = np.stack([p_a, p_ad - p_a, 1 - p_ad], axis=1).clip(1e-12)
        return -np.log(probs[np.arange(len(d)), outcome]).sum()
    res = minimize(nll, [0.005, -0.5, np.log(1.0)], method="Nelder-Mead", options={"maxiter": 4000})
    b, c1, gap = res.x
    return b, c1, c1 + np.exp(gap)


def ordered_probs(d: np.ndarray, b: float, c1: float, c2: float) -> np.ndarray:
    z = b * d
    p_a = 1 / (1 + np.exp(-(c1 - z)))
    p_ad = 1 / (1 + np.exp(-(c2 - z)))
    return np.stack([1 - p_ad, p_ad - p_a, p_a], axis=1)  # home, draw, away
