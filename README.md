# Football Match Model

![tests](https://github.com/skopos-football-gaming/football-match-model/actions/workflows/tests.yml/badge.svg)

Match probabilities for football that you can trust, and an honest test of whether they add anything to what the betting market already knows.

The model predicts home win, draw and away win for every match **using only results available before kick-off**, then compares itself with a simple Elo baseline and with bookmakers' opening and closing prices. It also simulates the rest of a season to give title, top-four and relegation chances.

> The example uses a **simulated league**, so the true probabilities are known and the model can be checked against them. Run it on real results and odds with the loader described below. This is a research and analytics tool. It is not betting advice and makes no promise of profit.

![Accuracy](examples/report_accuracy.png)

## What it shows on the simulated league

- **More accurate than the opening prices, not the closing prices.** Across 380 matches predicted in advance, the model's ranked probability score is 0.2043, against 0.2085 for opening odds and 0.2034 for closing odds (lower is better). The closing price already contains everything the market learned before kick-off, so beating it is the hard test. Most models don't.
- **It finds information the market later agrees with.** Where the model rated an outcome at least three percentage points more likely than the opening price, the closing price moved towards the model 85% of the time.
- **Its probabilities are calibrated.** Outcomes it gives a 30% chance happen about 30% of the time.
- **It recovers the true team strengths** (correlation 0.93 with the simulation's hidden values).

![Calibration](examples/report_calibration.png)

## Methods

| Piece | What it does |
| --- | --- |
| Dixon-Coles model | Goals for each side as Poisson, with attack and defence strength per team, home advantage, a correction for low scores (0-0, 1-0, 0-1, 1-1) and time decay so recent matches count more |
| Elo baseline | Ratings updated after every match, turned into home, draw and away probabilities with an ordered logit fitted on past matches only |
| Market probabilities | Bookmaker margin removed with the Shin method (proportional method also included) |
| Walk-forward backtest | Refits before every matchday on earlier results only. A test checks that changing a future result cannot change an earlier prediction |
| Scoring | Ranked probability score (the standard for home/draw/away), log loss, Brier score, calibration table |
| Closing-line check | How often the closing price moves towards the model when it disagrees with the opening price |
| Season simulation | Monte Carlo of the remaining fixtures for expected points, title, top-four and relegation chances |

## Quick start

```bash
pip install -r requirements.txt
make demo   # writes examples/match_model_report.html
make test
```

### Real data

Download season CSVs from [football-data.co.uk](https://www.football-data.co.uk) (check their terms of use; the data is not included here), then:

```bash
PYTHONPATH=src python -m matchmodel.cli \
  --csv E0_2223.csv E0_2324.csv E0_2425.csv \
  --test-from 2024-08-01 --out premier_league_report.html
```

Opening prices use Pinnacle where available, otherwise Bet365. Closing prices use Pinnacle closing, otherwise the market-average closing price.

## Limits

- Results-only models know nothing about injuries, line-ups, transfers or managers. Adding expected goals (xG) and team news is the natural next step.
- Promoted teams have little or no history in the league; their first few matches are the least reliable.
- On real data, expect the model to sit between the opening and closing prices. Treat any apparent "edge" with suspicion until it survives a long out-of-sample test.

---

Built by **Skopos Football & Gaming Analytics**, part of Skopos Intelligence Group.
