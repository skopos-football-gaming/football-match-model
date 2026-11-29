"""Single-file HTML report: accuracy against the market, calibration, ratings, season outlook."""
from __future__ import annotations

import base64
import html
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .backtest import calibration, closing_line_check, score_table, walk_forward  # noqa: E402
from .dixon_coles import DixonColes  # noqa: E402
from .season import simulate_rest  # noqa: E402

NAVY, GREEN, GREY, RED = "#14213d", "#2e8b57", "#9aa5b1", "#c0392b"
LABELS = {"dixon_coles": "Dixon-Coles model", "elo": "Elo baseline", "market_open": "Opening odds",
          "market_close": "Closing odds", "true": "True probabilities (simulation only)"}


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _score_chart(scores: pd.DataFrame) -> str:
    s = scores["RPS"].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 2.8))
    colors = [GREEN if i == "dixon_coles" else NAVY if i.startswith("market") else GREY for i in s.index]
    ax.barh([LABELS.get(i, i) for i in s.index], s.values, color=colors)
    lo = s.min() * 0.97
    ax.set_xlim(lo, s.max() * 1.005)
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v:.4f}", va="center", fontsize=8)
    ax.set_title("Ranked probability score (lower is better)", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def _calibration_chart(pred: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    for src, col in [("dixon_coles", GREEN), ("market_close", NAVY)]:
        c = calibration(pred, src)
        c = c[c["n"] >= 15]
        ax.plot(c["predicted"], c["observed"], marker="o", color=col, label=LABELS[src])
    ax.set_xlabel("Predicted probability", fontsize=9)
    ax.set_ylabel("Observed frequency", fontsize=9)
    ax.set_title("Calibration", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def _ratings_chart(r: pd.DataFrame, truth: pd.DataFrame | None) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 4))
    if truth is not None:
        m = r.merge(truth, on="team", suffixes=("", "_true"))
        ax.scatter(m["overall_true"], m["overall"], color=GREEN)
        lim = [m[["overall", "overall_true"]].min().min() - 0.05, m[["overall", "overall_true"]].max().max() + 0.05]
        ax.plot(lim, lim, color=GREY, ls="--", lw=1)
        ax.set_xlabel("True strength (simulation)", fontsize=9)
        ax.set_ylabel("Estimated strength", fontsize=9)
        ax.set_title(f"Recovered team strengths (r = {np.corrcoef(m['overall'], m['overall_true'])[0, 1]:.2f})", fontsize=10)
    else:
        ax.barh(r["team"][::-1], r["overall"][::-1], color=GREEN)
        ax.set_title("Team strength (attack + defence)", fontsize=10)
        ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def _pct(df: pd.DataFrame, cols) -> pd.DataFrame:
    d = df.copy()
    for c in cols:
        d[c] = d[c].map(lambda v: f"{v:.0%}" if v >= 0.005 else "<1%" if v > 0 else "0%")
    return d


def build_report(matches: pd.DataFrame, test_from, truth: pd.DataFrame | None = None,
                 title: str = "Football match model report", sim_at_round: int | None = 19) -> str:
    pred = walk_forward(matches, test_from)
    scores = score_table(pred)
    clv = closing_line_check(pred) if "market_open_h" in pred.columns else None

    # Season outlook: last season, simulated from the halfway point.
    last = matches[matches["season"] == matches["season"].max()].sort_values("date")
    dates = sorted(last["date"].unique())
    cut = dates[min(sim_at_round, len(dates) - 1)] if sim_at_round is not None else dates[len(dates) // 2]
    played, remaining = last[last["date"] < cut], last[last["date"] >= cut]
    dc = DixonColes().fit(matches[matches["date"] < cut], as_of=cut)
    outlook = simulate_rest(dc, played, remaining, n_sims=4000)
    ratings = dc.ratings()
    truth_last = None
    if truth is not None:
        tl = truth[truth["season"] == truth["season"].max()].copy()
        tl["overall"] = tl["attack"] + tl["defence"]
        truth_last = tl[["team", "overall"]]

    sc = scores.copy()
    sc.index = [LABELS.get(i, i) for i in sc.index]
    sc = sc.map(lambda v: f"{v:.4f}")
    ol = _pct(outlook.head(20), ["title", "top_4", "relegation"])
    ol["expected_points"] = ol["expected_points"].map(lambda v: f"{v:.1f}")
    ol.columns = ["Team", "Points now", "Expected final points", "Title", "Top 4", "Relegation"]

    d, o, c = (scores.loc[k, "RPS"] for k in ("dixon_coles", "market_open", "market_close"))
    beats_open = d < o
    beats_close = d < c
    finding = (
        f"Across {len(pred)} matches predicted strictly in advance, the Dixon-Coles model scores {d:.4f} "
        f"(ranked probability score, lower is better) against {o:.4f} for the opening odds and {c:.4f} for the closing odds. "
        + ("It is more accurate than the opening prices " if beats_open else "It is less accurate than the opening prices ")
        + ("and also beats the closing prices." if beats_close else
           "but, as expected, not the closing prices, which already include everything the market learned before kick-off.")
    )
    clv_line = ""
    if clv and clv["signals"]:
        clv_line = (f"Where the model rated an outcome at least 3 points more likely than the opening price "
                    f"({clv['signals']} cases), the closing price moved towards the model {clv['share_closing_moved_towards_model']:.0%} "
                    f"of the time. Movement towards a model's view before kick-off is the standard test of whether it adds information.")

    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>
<style>body{{font-family:Helvetica,Arial,sans-serif;color:#222;max-width:1000px;margin:24px auto;padding:0 16px}}
h1{{color:{NAVY};margin-bottom:0}} h2{{color:{NAVY};border-bottom:2px solid {NAVY};padding-bottom:4px;margin-top:30px}}
.sub{{color:#666;margin-top:4px}} table{{border-collapse:collapse;width:100%;font-size:13px}}
td,th{{padding:5px 8px;border-bottom:1px solid #e5e5e5;text-align:right}} td:first-child,th:first-child{{text-align:left}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} img{{max-width:100%}} .note{{color:#777;font-size:12px;margin-top:30px}}
.box{{background:#f4f6f8;border-left:4px solid {GREEN};padding:10px 14px}}</style></head><body>
<h1>{html.escape(title)}</h1><div class='sub'>Walk-forward test from {pd.Timestamp(test_from):%d %B %Y} · {len(pred)} matches</div>
<h2>1. How accurate is it?</h2>
<div class='box'><p>{html.escape(finding)}</p><p>{html.escape(clv_line)}</p></div>
<div class='grid'><img src='data:image/png;base64,{_score_chart(scores)}'><div>{sc.to_html(border=0)}</div></div>
<h2>2. Can the probabilities be trusted?</h2>
<p>A well-calibrated model's 30% predictions happen about 30% of the time. Points near the dashed line are good.</p>
<div class='grid'><img src='data:image/png;base64,{_calibration_chart(pred)}'><img src='data:image/png;base64,{_ratings_chart(ratings, truth_last)}'></div>
<h2>3. Season outlook from {pd.Timestamp(cut):%d %B %Y}</h2>
<p>{len(remaining)} remaining matches simulated 4,000 times with the model fitted on results up to that date.</p>
{ol.to_html(index=False, border=0)}
<p class='note'>Skopos Football &amp; Gaming Analytics, part of Skopos Intelligence Group. The example uses simulated data.
This is a research and analytics tool. It is not betting advice and makes no promise of profit.</p></body></html>"""
