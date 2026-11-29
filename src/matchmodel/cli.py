"""Command line entry point.

    python -m matchmodel.cli --demo
    python -m matchmodel.cli --csv E0_2223.csv E0_2324.csv E0_2425.csv --test-from 2024-08-01
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .football_data import load_football_data
from .report import build_report
from .simulate import simulate_league


def main(argv=None):
    ap = argparse.ArgumentParser(description="Football match model report.")
    ap.add_argument("--demo", action="store_true", help="use a simulated league")
    ap.add_argument("--csv", nargs="+", help="football-data.co.uk season CSVs, oldest first")
    ap.add_argument("--test-from", help="first date of the walk-forward test (YYYY-MM-DD)")
    ap.add_argument("--out", default="examples/match_model_report.html")
    a = ap.parse_args(argv)
    if a.demo:
        matches, truth = simulate_league()
        test_from = a.test_from or matches.loc[matches["season"] == matches["season"].max(), "date"].min()
        html = build_report(matches, test_from, truth=truth, title="Football match model (simulated league)")
    elif a.csv:
        matches = load_football_data(a.csv)
        test_from = a.test_from or matches.loc[matches["season"] == matches["season"].max(), "date"].min()
        html = build_report(matches, test_from, title="Football match model")
    else:
        ap.error("give --demo or --csv")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(html, encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
