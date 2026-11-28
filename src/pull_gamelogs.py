"""Pull player and team game logs from stats.nba.com and cache them as parquet.

Run from your own laptop: stats.nba.com blocks most cloud IPs.
Usage: .venv/bin/python src/pull_gamelogs.py [season ...]
"""
import sys
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
DEFAULT_SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]


def pull(season: str, kind: str) -> pd.DataFrame:
    """kind: 'P' for player logs, 'T' for team logs."""
    for attempt in range(4):
        try:
            resp = leaguegamelog.LeagueGameLog(
                season=season,
                player_or_team_abbreviation=kind,
                season_type_all_star="Regular Season",
                timeout=60,
            )
            return resp.get_data_frames()[0]
        except Exception as exc:  # network hiccups are common on this API
            wait = 5 * (attempt + 1)
            print(f"  {season} {kind} failed ({exc!r}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"could not pull {season} {kind}")


def main(seasons):
    RAW.mkdir(parents=True, exist_ok=True)
    for season in seasons:
        for kind, name in [("P", "player"), ("T", "team")]:
            df = pull(season, kind)
            df["SEASON"] = season
            out = RAW / f"{name}_logs_{season}.parquet"
            df.to_parquet(out, index=False)
            print(f"{season} {name}: {len(df):,} rows -> {out.name}")
            time.sleep(1.5)  # stay polite; the API throttles bursts


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_SEASONS)
