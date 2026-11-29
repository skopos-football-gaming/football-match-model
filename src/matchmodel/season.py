"""Monte Carlo season simulation from the current table and remaining fixtures."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dixon_coles import DixonColes, score_matrix


def table(played: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in played.itertuples():
        hp = 3 if r.home_goals > r.away_goals else 1 if r.home_goals == r.away_goals else 0
        ap = 3 if r.away_goals > r.home_goals else 1 if r.home_goals == r.away_goals else 0
        rows += [{"team": r.home, "pts": hp, "gd": r.home_goals - r.away_goals, "gf": r.home_goals},
                 {"team": r.away, "pts": ap, "gd": r.away_goals - r.home_goals, "gf": r.away_goals}]
    t = pd.DataFrame(rows).groupby("team").sum()
    t["played"] = pd.DataFrame(rows).groupby("team").size()
    return t.sort_values(["pts", "gd", "gf"], ascending=False)


def simulate_rest(model: DixonColes, played: pd.DataFrame, remaining: pd.DataFrame,
                  n_sims: int = 5000, top: int = 4, relegated: int = 3, seed: int = 0,
                  max_goals: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = table(played)
    teams = list(base.index)
    pos = {t: i for i, t in enumerate(teams)}
    pts0 = base["pts"].to_numpy().astype(float)
    gd0 = base["gd"].to_numpy().astype(float)
    pts = np.tile(pts0, (n_sims, 1))
    gd = np.tile(gd0, (n_sims, 1))
    for r in remaining.itertuples():
        lam, mu = model.rates(r.home, r.away)
        M = score_matrix(lam, mu, model.rho_, max_goals)
        flat = (M / M.sum()).ravel()
        k = rng.choice(flat.size, size=n_sims, p=flat)
        hg, ag = k // (max_goals + 1), k % (max_goals + 1)
        i, j = pos[r.home], pos[r.away]
        pts[:, i] += np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
        pts[:, j] += np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
        gd[:, i] += hg - ag
        gd[:, j] += ag - hg
    key = pts * 1000 + gd + rng.random(pts.shape) * 1e-3  # tie-break by goal difference, then random
    rank = (-key).argsort(axis=1).argsort(axis=1) + 1
    n = len(teams)
    out = pd.DataFrame({
        "team": teams,
        "points_now": pts0.astype(int),
        "expected_points": pts.mean(axis=0),
        "title": (rank == 1).mean(axis=0),
        f"top_{top}": (rank <= top).mean(axis=0),
        "relegation": (rank > n - relegated).mean(axis=0),
    })
    return out.sort_values("expected_points", ascending=False).reset_index(drop=True)
