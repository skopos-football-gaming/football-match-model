"""Simulated league with known true team strengths and bookmaker odds.

Because the true probabilities are known, we can check whether a model
recovers them, and how it compares with a noisy opening price and a sharper
closing price. Columns match `football_data.py` so the same code runs on
real data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .dixon_coles import dc_outcome_probs


@dataclass
class LeagueConfig:
    n_teams: int = 20
    n_seasons: int = 4
    home_adv: float = 0.25          # log-scale home advantage
    rho: float = -0.08              # Dixon-Coles low-score dependence
    base_rate: float = 0.20         # log mean goals intercept
    strength_sd: float = 0.28       # spread of attack/defence strengths
    drift_sd: float = 0.06          # season-to-season change in strengths
    margin: float = 0.055           # bookmaker overround
    opening_noise: float = 0.30     # noise (logit scale) in opening prices
    closing_noise: float = 0.10     # closing prices are sharper
    start: str = "2022-08-06"
    seed: int = 1


def _round_robin(n: int, rng) -> list[list[tuple[int, int]]]:
    """Double round robin: 2*(n-1) rounds of n/2 matches."""
    teams = list(range(n))
    rounds = []
    for r in range(n - 1):
        pairs = [(teams[i], teams[n - 1 - i]) for i in range(n // 2)]
        pairs = [(a, b) if (r + i) % 2 == 0 else (b, a) for i, (a, b) in enumerate(pairs)]
        rounds.append(pairs)
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    second = [[(b, a) for a, b in rnd] for rnd in rounds]
    order = rounds + second
    return order


def _priced_odds(p: np.ndarray, noise: float, margin: float, rng) -> np.ndarray:
    """Bookmaker's view = truth + logit noise, then margin added proportionally."""
    logit = np.log(p) + rng.normal(0, noise, size=p.shape)
    q = np.exp(logit)
    q = q / q.sum(axis=1, keepdims=True)
    return 1.0 / (q * (1 + margin))


def simulate_league(cfg: LeagueConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or LeagueConfig()
    rng = np.random.default_rng(cfg.seed)
    names = [f"Team {chr(65 + i)}" for i in range(cfg.n_teams)]
    att = rng.normal(0, cfg.strength_sd, cfg.n_teams)
    dfn = rng.normal(0, cfg.strength_sd, cfg.n_teams)
    rows, truth = [], []
    for s in range(cfg.n_seasons):
        if s > 0:
            att = att + rng.normal(0, cfg.drift_sd, cfg.n_teams)
            dfn = dfn + rng.normal(0, cfg.drift_sd, cfg.n_teams)
        att_c, dfn_c = att - att.mean(), dfn - dfn.mean()
        truth.append(pd.DataFrame({"season": s, "team": names, "attack": att_c, "defence": dfn_c}))
        season_start = pd.Timestamp(cfg.start) + pd.DateOffset(years=s)
        for r, rnd in enumerate(_round_robin(cfg.n_teams, rng)):
            day = season_start + pd.Timedelta(days=7 * r)
            for h, a in rnd:
                lam = np.exp(cfg.base_rate + cfg.home_adv + att_c[h] - dfn_c[a])
                mu = np.exp(cfg.base_rate + att_c[a] - dfn_c[h])
                p = dc_outcome_probs(lam, mu, cfg.rho)
                # sample score from the DC joint distribution
                hg, ag = _sample_dc(lam, mu, cfg.rho, rng)
                rows.append({"season": s, "round": r, "date": day, "home": names[h], "away": names[a],
                             "home_goals": hg, "away_goals": ag,
                             "p_true_h": p[0], "p_true_d": p[1], "p_true_a": p[2]})
    m = pd.DataFrame(rows)
    pt = m[["p_true_h", "p_true_d", "p_true_a"]].to_numpy()
    op = _priced_odds(pt, cfg.opening_noise, cfg.margin, rng)
    cl = _priced_odds(pt, cfg.closing_noise, cfg.margin, rng)
    m[["odds_open_h", "odds_open_d", "odds_open_a"]] = np.round(op, 2)
    m[["odds_close_h", "odds_close_d", "odds_close_a"]] = np.round(cl, 2)
    return m, pd.concat(truth, ignore_index=True)


def _sample_dc(lam, mu, rho, rng, max_goals=10):
    from .dixon_coles import score_matrix
    M = score_matrix(lam, mu, rho, max_goals)
    flat = M.ravel() / M.sum()
    k = rng.choice(flat.size, p=flat)
    return int(k // (max_goals + 1)), int(k % (max_goals + 1))
