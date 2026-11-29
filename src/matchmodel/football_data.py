"""Load real results and odds from football-data.co.uk season CSVs.

Download the CSVs yourself from https://www.football-data.co.uk (check their
terms of use) and pass the file paths. Each file is one league season, for
example E0.csv for the English Premier League. The data is not included in
this repository.

Opening prices use Pinnacle (PSH/PSD/PSA) where present, otherwise Bet365
(B365H/D/A). Closing prices use Pinnacle closing (PSCH/PSCD/PSCA), otherwise
the market average closing price (AvgCH/AvgCD/AvgCA).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

_OPEN = [("PSH", "PSD", "PSA"), ("B365H", "B365D", "B365A")]
_CLOSE = [("PSCH", "PSCD", "PSCA"), ("AvgCH", "AvgCD", "AvgCA")]


def _pick(df: pd.DataFrame, options) -> tuple | None:
    for cols in options:
        if set(cols) <= set(df.columns):
            return cols
    return None


def load_football_data(paths) -> pd.DataFrame:
    frames = []
    for s, path in enumerate(paths if isinstance(paths, (list, tuple)) else [paths]):
        raw = pd.read_csv(path, encoding="latin-1")
        raw = raw.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        df = pd.DataFrame({
            "season": s,
            "date": pd.to_datetime(raw["Date"], dayfirst=True, format="mixed"),
            "home": raw["HomeTeam"].str.strip(),
            "away": raw["AwayTeam"].str.strip(),
            "home_goals": raw["FTHG"].astype(int),
            "away_goals": raw["FTAG"].astype(int),
        })
        for label, options in [("open", _OPEN), ("close", _CLOSE)]:
            cols = _pick(raw, options)
            if cols:
                df[[f"odds_{label}_h", f"odds_{label}_d", f"odds_{label}_a"]] = raw[list(cols)].to_numpy()
        df["source_file"] = Path(path).name
        frames.append(df)
    out = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    odds_cols = [c for c in out.columns if c.startswith("odds_")]
    return out.dropna(subset=odds_cols) if odds_cols else out
