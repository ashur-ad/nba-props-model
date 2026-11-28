# NBA player props model

Forecasts a full probability distribution for a player's points, rebounds and assists, then tests those probabilities against 120,000 real sportsbook lines. It's a forecasting and market-efficiency study. No bets are placed.

**Read the write-up first: [WRITEUP.md](WRITEUP.md).**

## Headline results

| Comparison | Result |
|---|---|
| Model vs. last-10-game baseline (44.5K player-games) | Model wins: points CRPS 3.45 vs 3.81, better calibrated for all three stats |
| Model vs. closing market (120.5K props, 9 books) | Market wins: Brier 0.247 vs 0.256 |
| Does the model add information beyond the close? | A little: blend weight +0.07 in both test seasons |
| Does it predict 10 AM → close line moves? | Yes, 64% of the time when it strongly disagrees, but closing line value is −1.2% per bet, so no edge |

Charts: [baseline calibration](reports/calibration.png) · [model vs. market calibration](reports/market_calibration.png). Tables: [backtest](reports/backtest_summary.md) · [market](reports/market_summary.md) · [10 AM test](reports/open_test.md).

## How it works

1. **Minutes given that he plays** (gradient boosting for the mean and spread). Books void a prop when the player sits, so pricing only needs minutes conditional on playing.
2. **Per-minute rate**, shrunk toward the league rate for the player's role (empirical Bayes).
3. **Matchup multipliers** from a Poisson GLM: opponent defense, pace, home court, rest, teammates expected out.
4. **Negative binomial noise.** Minutes are drawn once per simulated game and shared across all three stats, so they stay correlated.

## Leakage guards

- Walk-forward backtest, refit monthly, no shuffling.
- Injury status comes from the last official report posted 30+ minutes before tip (or 9:45 AM for the morning test). No hindsight about who sat.
- `tests/test_core.py` proves that scrambling tonight's box score doesn't change tonight's features, and that no report from after the cutoff is used.

## Layout

```
src/pull_gamelogs.py     box scores from stats.nba.com (run locally; it blocks cloud IPs)
src/injury_reports.py    downloads and parses official injury report PDFs
src/pull_odds.py         historical prop lines from The Odds API, with a credit budget
src/features.py          pregame features (tip-off or 9:45 AM cutoff)
src/model.py             minutes x rate x context x negative binomial
src/backtest.py          walk-forward test vs. a naive baseline
src/market.py            de-vigging and consensus market lines
src/market_backtest.py   model vs. closing market, information test, paper bets
src/open_test.py         10 AM line-move and closing-line-value test
tests/                   leakage and math checks
```

## Run it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
./run_all.sh
```

Box scores and injury reports are free. Prop lines need an Odds API key in `.env` (`ODDS_API_KEY=...`) and about 83K credits. Raw data isn't committed because of the data provider's terms.
