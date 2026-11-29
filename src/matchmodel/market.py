"""Bookmaker odds to probabilities, and probability scoring rules."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def overround(odds: np.ndarray) -> np.ndarray:
    return (1 / odds).sum(axis=1) - 1


def implied_proportional(odds: np.ndarray) -> np.ndarray:
    """Scale raw implied probabilities so they sum to one."""
    q = 1 / odds
    return q / q.sum(axis=1, keepdims=True)


def implied_shin(odds: np.ndarray) -> np.ndarray:
    """Shin (1993) method: allows for insider trading; shades longshots more than favourites."""
    out = np.empty_like(odds, dtype=float)
    for r, o in enumerate(odds):
        q = 1 / o
        b = q.sum()

        def total(z):
            p = (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / b) - z) / (2 * (1 - z))
            return p.sum() - 1

        if total(0.0) <= 0:
            z = 0.0
        elif total(0.99) < 0:
            z = brentq(total, 0.0, 0.99)
        else:  # extreme margins: fall back to proportional
            out[r] = q / b
            continue
        p = (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / b) - z) / (2 * (1 - z))
        out[r] = p / p.sum()
    return out


def outcome_index(home_goals, away_goals) -> np.ndarray:
    """0 = home win, 1 = draw, 2 = away win."""
    hg, ag = np.asarray(home_goals), np.asarray(away_goals)
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


def rps(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ranked probability score for ordered outcomes (home, draw, away). Lower is better."""
    obs = np.zeros_like(p)
    obs[np.arange(len(y)), y] = 1
    cp, co = np.cumsum(p, axis=1), np.cumsum(obs, axis=1)
    return ((cp - co)[:, :-1] ** 2).sum(axis=1) / (p.shape[1] - 1)


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(p[np.arange(len(y)), y].clip(1e-12))


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    obs = np.zeros_like(p)
    obs[np.arange(len(y)), y] = 1
    return ((p - obs) ** 2).sum(axis=1)
