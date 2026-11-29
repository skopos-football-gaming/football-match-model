"""Dixon-Coles (1997) model for football scores.

Goals for each side are Poisson, with team attack and defence strengths and a
home advantage. A small correction (rho) adjusts the probabilities of 0-0,
1-0, 0-1 and 1-1, which independent Poisson gets wrong. Older matches are
down-weighted with an exponential time decay (xi).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


def tau(x, y, lam, mu, rho):
    """Low-score correction factor (vectorised)."""
    out = np.ones(np.broadcast(x, y, lam, mu).shape, dtype=float)
    out = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, out)
    out = np.where((x == 0) & (y == 1), 1 + lam * rho, out)
    out = np.where((x == 1) & (y == 0), 1 + mu * rho, out)
    out = np.where((x == 1) & (y == 1), 1 - rho, out)
    return out


def score_matrix(lam: float, mu: float, rho: float, max_goals: int = 10) -> np.ndarray:
    g = np.arange(max_goals + 1)
    M = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    M[0, 0] *= 1 - lam * mu * rho
    M[0, 1] *= 1 + lam * rho
    M[1, 0] *= 1 + mu * rho
    M[1, 1] *= 1 - rho
    return M


def dc_outcome_probs(lam: float, mu: float, rho: float, max_goals: int = 10) -> np.ndarray:
    M = score_matrix(lam, mu, rho, max_goals)
    M = M / M.sum()
    return np.array([np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()])


@dataclass
class DixonColes:
    xi: float = 0.0019          # time decay per day (half-life about a year)
    ridge: float = 0.01         # light shrinkage of strengths towards average
    teams_: list | None = None
    attack_: np.ndarray | None = None
    defence_: np.ndarray | None = None
    home_: float = 0.0
    base_: float = 0.0
    rho_: float = 0.0

    def fit(self, matches: pd.DataFrame, as_of=None) -> "DixonColes":
        m = matches.dropna(subset=["home_goals", "away_goals"])
        as_of = pd.Timestamp(as_of) if as_of is not None else m["date"].max()
        teams = sorted(set(m["home"]) | set(m["away"]))
        idx = {t: i for i, t in enumerate(teams)}
        h = m["home"].map(idx).to_numpy()
        a = m["away"].map(idx).to_numpy()
        x = m["home_goals"].to_numpy()
        y = m["away_goals"].to_numpy()
        age = (as_of - m["date"]).dt.days.to_numpy().clip(min=0)
        w = np.exp(-self.xi * age)
        n = len(teams)

        def unpack(p):
            att = p[:n] - p[:n].mean()
            dfn = p[n:2 * n] - p[n:2 * n].mean()
            return att, dfn, p[2 * n], p[2 * n + 1], p[2 * n + 2]

        def nll(p):
            att, dfn, base, home, rho = unpack(p)
            lam = np.exp(base + home + att[h] - dfn[a])
            mu = np.exp(base + att[a] - dfn[h])
            t = tau(x, y, lam, mu, rho)
            if np.any(t <= 0):
                return 1e10
            ll = np.log(t) + poisson.logpmf(x, lam) + poisson.logpmf(y, mu)
            return -(w * ll).sum() + self.ridge * (np.sum(att ** 2) + np.sum(dfn ** 2)) * w.sum() / n

        p0 = np.concatenate([np.zeros(2 * n), [0.2, 0.2, -0.05]])
        bounds = [(None, None)] * (2 * n + 2) + [(-0.25, 0.25)]
        res = minimize(nll, p0, method="L-BFGS-B", bounds=bounds)
        att, dfn, base, home, rho = unpack(res.x)
        self.teams_, self.attack_, self.defence_ = teams, att, dfn
        self.base_, self.home_, self.rho_ = base, home, rho
        return self

    def rates(self, home: str, away: str) -> tuple[float, float]:
        i, j = self.teams_.index(home), self.teams_.index(away)
        lam = np.exp(self.base_ + self.home_ + self.attack_[i] - self.defence_[j])
        mu = np.exp(self.base_ + self.attack_[j] - self.defence_[i])
        return lam, mu

    def predict_proba(self, fixtures: pd.DataFrame) -> np.ndarray:
        out = []
        for hm, aw in zip(fixtures["home"], fixtures["away"]):
            if hm not in self.teams_ or aw not in self.teams_:
                out.append([np.nan] * 3)
                continue
            lam, mu = self.rates(hm, aw)
            out.append(dc_outcome_probs(lam, mu, self.rho_))
        return np.array(out)

    def ratings(self) -> pd.DataFrame:
        return pd.DataFrame({"team": self.teams_, "attack": self.attack_, "defence": self.defence_}) \
            .assign(overall=lambda d: d["attack"] + d["defence"]).sort_values("overall", ascending=False)
