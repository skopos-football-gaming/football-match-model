"""Walk-forward backtest: every prediction uses only matches played before it.

For each matchday in the test period the Dixon-Coles model is refitted on
earlier results, the Elo baseline is updated match by match, and both are
compared with the bookmaker's opening and closing prices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dixon_coles import DixonColes
from .elo import Elo, fit_ordered_logit, ordered_probs
from .market import brier, implied_shin, log_loss, outcome_index, rps

SOURCES = ["dixon_coles", "elo", "market_open", "market_close"]


def walk_forward(matches: pd.DataFrame, test_from, train_days: int = 730,
                 xi: float = 0.0019) -> pd.DataFrame:
    m = matches.sort_values("date").reset_index(drop=True)
    test_from = pd.Timestamp(test_from)
    elo = Elo()
    # Warm up Elo on everything before the test period, recording diffs for the ordered logit.
    pre = m[m["date"] < test_from]
    diffs, outs = [], []
    for r in pre.itertuples():
        diffs.append(elo.diff(r.home, r.away))
        outs.append(2 - outcome_index(r.home_goals, r.away_goals))  # 2 home, 1 draw, 0 away
        elo.update(r.home, r.away, r.home_goals, r.away_goals)
    b, c1, c2 = fit_ordered_logit(np.array(diffs), np.array(outs))

    test = m[m["date"] >= test_from]
    preds = []
    for day, games in test.groupby("date", sort=True):
        hist = m[(m["date"] < day) & (m["date"] >= day - pd.Timedelta(days=train_days))]
        dc = DixonColes(xi=xi).fit(hist, as_of=day)
        p_dc = dc.predict_proba(games)
        d = np.array([elo.diff(h, a) for h, a in zip(games["home"], games["away"])])
        p_elo = ordered_probs(d, b, c1, c2)
        for i, r in enumerate(games.itertuples()):
            preds.append({"date": day, "home": r.home, "away": r.away,
                          "home_goals": r.home_goals, "away_goals": r.away_goals,
                          **{f"dixon_coles_{k}": v for k, v in zip("hda", p_dc[i])},
                          **{f"elo_{k}": v for k, v in zip("hda", p_elo[i])}})
        for r in games.itertuples():  # update Elo only after the matchday is predicted
            elo.update(r.home, r.away, r.home_goals, r.away_goals)
    out = pd.DataFrame(preds)
    t = test.reset_index(drop=True)
    for src, cols in [("market_open", ["odds_open_h", "odds_open_d", "odds_open_a"]),
                      ("market_close", ["odds_close_h", "odds_close_d", "odds_close_a"])]:
        if set(cols) <= set(t.columns):
            p = implied_shin(t[cols].to_numpy())
            out[[f"{src}_h", f"{src}_d", f"{src}_a"]] = p
    if {"p_true_h", "p_true_d", "p_true_a"} <= set(t.columns):
        out[["true_h", "true_d", "true_a"]] = t[["p_true_h", "p_true_d", "p_true_a"]].to_numpy()
    return out


def probs(pred: pd.DataFrame, src: str) -> np.ndarray:
    return pred[[f"{src}_h", f"{src}_d", f"{src}_a"]].to_numpy()


def score_table(pred: pd.DataFrame) -> pd.DataFrame:
    y = outcome_index(pred["home_goals"], pred["away_goals"])
    rows = []
    srcs = [s for s in SOURCES + ["true"] if f"{s}_h" in pred.columns]
    for s in srcs:
        p = probs(pred, s)
        rows.append({"source": s, "RPS": rps(p, y).mean(), "log loss": log_loss(p, y).mean(),
                     "Brier": brier(p, y).mean()})
    return pd.DataFrame(rows).set_index("source")


def calibration(pred: pd.DataFrame, src: str, bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed frequency, pooling home, draw and away predictions."""
    y = outcome_index(pred["home_goals"], pred["away_goals"])
    p = probs(pred, src)
    obs = np.zeros_like(p)
    obs[np.arange(len(y)), y] = 1
    df = pd.DataFrame({"p": p.ravel(), "o": obs.ravel()})
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    return df.groupby("bin", observed=True).agg(predicted=("p", "mean"), observed=("o", "mean"), n=("p", "size"))


def closing_line_check(pred: pd.DataFrame, src: str = "dixon_coles", threshold: float = 0.03) -> dict:
    """Does the model know something the opening price does not?

    Where the model's probability exceeds the opening price's by `threshold`,
    check whether the closing price moved towards the model. A model with real
    information sees the market move its way more often than not.
    """
    pm, po, pc = probs(pred, src), probs(pred, "market_open"), probs(pred, "market_close")
    edge = pm - po
    mask = edge > threshold
    moved = (pc - po)[mask]
    return {"signals": int(mask.sum()),
            "share_closing_moved_towards_model": float((moved > 0).mean()) if mask.any() else float("nan"),
            "mean_closing_move": float(moved.mean()) if mask.any() else float("nan")}
