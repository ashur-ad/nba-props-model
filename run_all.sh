#!/usr/bin/env bash
# Rebuild everything from scratch. Steps 1-2 hit free public sources;
# step 3 needs an Odds API key in .env and costs about 83K credits (paid plan).
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

echo "1/7 game logs";            $PY src/pull_gamelogs.py
echo "2/7 injury reports";       $PY src/injury_reports.py backfill 2023-10-24 2024-04-14 light
                                 $PY src/injury_reports.py backfill 2024-10-22 2025-04-13 light
                                 $PY src/injury_reports.py backfill 2025-10-21 2026-04-12 light
                                 $PY src/injury_reports.py backfill 2026-10-20 "$(date +%F)"
if grep -q '^ODDS_API_KEY=.' .env 2>/dev/null; then
  echo "3/7 prop lines (paid)"
  $PY src/pull_odds.py pull 2024-10-22 2025-04-13
  $PY src/pull_odds.py pull 2025-10-21 2026-04-12
  $PY src/pull_odds.py pull 2026-10-20 "$(date +%F)" --snapshots close,open
  $PY src/pull_odds.py parse
else
  echo "3/7 skipped: no ODDS_API_KEY in .env"
fi
echo "4/7 features";             $PY src/features.py && $PY src/features.py morning
echo "5/7 tests";                $PY -m pytest -q tests
cd src
echo "6/7 backtest";             ../$PY backtest.py
if [ -f ../data/odds/props.parquet ]; then
  echo "7/7 market tests";       ../$PY market.py && ../$PY market_backtest.py && ../$PY open_test.py
fi
