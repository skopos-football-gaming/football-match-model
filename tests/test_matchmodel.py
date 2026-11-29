import numpy as np
import pandas as pd
import pytest

from matchmodel.backtest import closing_line_check, score_table, walk_forward
from matchmodel.dixon_coles import DixonColes, dc_outcome_probs, score_matrix
from matchmodel.football_data import load_football_data
from matchmodel.market import implied_proportional, implied_shin, outcome_index, rps
from matchmodel.season import simulate_rest, table
from matchmodel.simulate import LeagueConfig, simulate_league


@pytest.fixture(scope="module")
def league():
    # Opening prices are made deliberately noisy so the comparison tests are not at the mercy of sampling luck.
    return simulate_league(LeagueConfig(n_teams=16, n_seasons=3, opening_noise=0.45, seed=5))


def test_score_matrix_and_outcomes_are_probabilities():
    M = score_matrix(1.6, 1.1, -0.1)
    assert M.min() >= 0
    p = dc_outcome_probs(1.6, 1.1, -0.1)
    assert p.sum() == pytest.approx(1.0)
    assert p[0] > p[2]  # stronger home rate -> home win more likely


def test_rho_zero_matches_independent_poisson():
    from scipy.stats import poisson
    g = np.arange(11)
    ind = np.outer(poisson.pmf(g, 1.4), poisson.pmf(g, 0.9))
    assert np.allclose(score_matrix(1.4, 0.9, 0.0), ind)


def test_fit_recovers_strengths(league):
    m, truth = league
    dc = DixonColes(xi=0.0).fit(m)  # all seasons: enough matches to pin down home advantage
    r = dc.ratings().merge(truth[truth["season"] == 1], on="team", suffixes=("", "_true"))
    assert np.corrcoef(r["attack"], r["attack_true"])[0, 1] > 0.6
    assert 0.1 < dc.home_ < 0.45


def test_margin_removal_sums_to_one():
    odds = np.array([[2.10, 3.40, 3.60], [1.40, 4.80, 8.00], [1.05, 9.0, 21.0]])
    for f in (implied_proportional, implied_shin):
        assert np.allclose(f(odds).sum(axis=1), 1.0)
    # Shin shades the longshot more than proportional does
    assert implied_shin(odds)[1, 2] < implied_proportional(odds)[1, 2]


def test_rps_perfect_and_worst():
    y = np.array([0, 2])
    perfect = np.array([[1, 0, 0], [0, 0, 1]], dtype=float)
    worst = np.array([[0, 0, 1], [1, 0, 0]], dtype=float)
    assert rps(perfect, y).sum() == 0
    assert rps(worst, y).mean() == pytest.approx(1.0)


def test_walk_forward_has_no_lookahead(league):
    m, _ = league
    test_from = m.loc[m["season"] == 2, "date"].min()
    # Changing a future result must not change an earlier prediction.
    p1 = walk_forward(m, test_from)
    m2 = m.copy()
    last_day = m2["date"].max()
    m2.loc[m2["date"] == last_day, "home_goals"] += 5
    p2 = walk_forward(m2, test_from)
    early = p1["date"] < last_day
    cols = ["dixon_coles_h", "dixon_coles_d", "dixon_coles_a", "elo_h"]
    assert np.allclose(p1.loc[early, cols], p2.loc[early, cols])


def test_model_closer_to_truth_than_noisy_opening_prices(league):
    # Compare probabilities with the known true ones: far less noisy than scoring on results.
    m, _ = league
    p = walk_forward(m, m.loc[m["season"] == 2, "date"].min())
    true = p[["true_h", "true_d", "true_a"]].to_numpy()
    err = lambda src: np.abs(p[[f"{src}_h", f"{src}_d", f"{src}_a"]].to_numpy() - true).mean()
    assert err("dixon_coles") < err("market_open")
    assert err("market_close") < err("market_open")
    assert set(score_table(p).index) >= {"dixon_coles", "elo", "market_open", "market_close"}
    assert closing_line_check(p)["signals"] > 0


def test_season_simulation_probabilities(league):
    m, _ = league
    last = m[m["season"] == 2]
    cut = sorted(last["date"].unique())[15]
    played, rest = last[last["date"] < cut], last[last["date"] >= cut]
    dc = DixonColes().fit(m[m["date"] < cut], as_of=cut)
    out = simulate_rest(dc, played, rest, n_sims=500, top=4, relegated=3)
    assert out["title"].sum() == pytest.approx(1.0)
    assert out["top_4"].sum() == pytest.approx(4.0)
    assert out["relegation"].sum() == pytest.approx(3.0)
    assert (out["expected_points"] >= out["points_now"]).all()
    assert table(played)["played"].sum() == 2 * len(played)


def test_football_data_loader(tmp_path):
    csv = tmp_path / "E0.csv"
    pd.DataFrame({
        "Div": ["E0", "E0"], "Date": ["16/08/2024", "17/08/2024"],
        "HomeTeam": ["Man United", "Ipswich"], "AwayTeam": ["Fulham", "Liverpool"],
        "FTHG": [1, 0], "FTAG": [0, 2],
        "PSH": [1.6, 6.5], "PSD": [4.2, 4.8], "PSA": [5.5, 1.5],
        "PSCH": [1.62, 6.8], "PSCD": [4.1, 4.9], "PSCA": [5.4, 1.48],
    }).to_csv(csv, index=False)
    d = load_football_data([csv])
    assert list(d["home"]) == ["Man United", "Ipswich"]
    assert {"odds_open_h", "odds_close_a"} <= set(d.columns)
    assert (outcome_index(d["home_goals"], d["away_goals"]) == np.array([0, 2])).all()
