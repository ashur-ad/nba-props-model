# NBA player props model

Forecasts a full probability distribution for a player's points, rebounds and assists, then tests those probabilities against 120,000 real sportsbook lines. It's a forecasting and market-efficiency study. No bets are placed.

**▶ [Try the live demo](https://nba-props-model.streamlit.app/)** (no setup, shows the current day's projections) · **[Read the write-up](WRITEUP.md)**

![Tests](https://github.com/ashur-ad/nba-props-model/actions/workflows/tests.yml/badge.svg)

<p align="center">
  <img src="reports/market_calibration.png" width="900" alt="Calibration of model vs. de-vigged closing market"><br>
  <em>Model vs. the closing market: the market (gray) tracks the diagonal; the model's strong disagreements mostly don't pan out.</em>
</p>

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
src/pull_gamelogs.py     full-season box scores from stats.nba.com (run locally; it blocks cloud IPs)
src/espn.py              daily schedule and box scores from ESPN (works from the cloud)
src/injury_reports.py    downloads and parses official injury report PDFs
src/pull_odds.py         historical prop lines from The Odds API, with a credit budget
src/features.py          pregame features (tip-off or 9:45 AM cutoff)
src/model.py             minutes x rate x context x negative binomial
src/backtest.py          walk-forward test vs. a naive baseline
src/market.py            de-vigging and consensus market lines
src/market_backtest.py   model vs. closing market, information test, paper bets
src/open_test.py         10 AM line-move and closing-line-value test
src/line_logger.py       pick'em vs sharp-book line logger (lag study)
src/lag_study.py         lag and stale-pick analysis
tests/                   leakage and math checks
```

## Use it day to day

<p align="center"><img src="docs/app_simple_view.jpg" width="800" alt="Dashboard simple view"></p>


- **Dashboard:** double-click `Open Props App.command` (or run `.venv/bin/streamlit run app.py`). It shows tonight's props, model vs. market, each player's projected distribution, and a running track record.
- **Automatic runs:** `./install_schedule.sh` turns on a macOS background job. Every 30 minutes it checks for games tipping in the next 75 minutes; for each one it saves the latest injury report, runs the model, pulls that game's lines and logs the forecast to `forecasts/forecast_log.csv`. Each morning it refreshes box scores and grades past forecasts (`forecasts/settled.csv`). `./install_schedule.sh off` turns it off. The Mac has to be awake.
- **Runs in the cloud too:** `.github/workflows/daily.yml` runs the same tick on GitHub's servers every 30 minutes, so the public demo updates even when the laptop is off. It uses ESPN's public API for schedules and box scores (stats.nba.com blocks cloud servers) and keeps its working data on the `cloud-data` branch. It publishes model projections only, never sportsbook odds, to the `demo-data` branch that the live demo reads. Another Action visits the demo every 6 hours so it doesn't fall asleep.
- **Pick'em line-lag study (in progress):** `src/line_logger.py` records PrizePicks and Underdog lines next to sharp books (Pinnacle, BetOnline, FanDuel, DraftKings) in the 3 hours before each game. It polls every minute for 10 minutes after a sharp move or a new injury report. `src/lag_study.py` measures how long the apps take to catch up and whether the stale lines win. The hypotheses and stop rules were written down before any data came in: [docs/lag_study_plan.md](docs/lag_study_plan.md). `.github/workflows/lines.yml` runs the logger in the cloud and encrypts the odds before saving them, since they can't be shared.
- **API credits:** about 3 per game. Put `ODDS_MARKETS=player_points` in `.env` to use 1 per game, which fits the free tier.

## Run it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
./run_all.sh
```

Box scores and injury reports are free. Prop lines need an Odds API key in `.env` (`ODDS_API_KEY=...`) and about 83K credits. Raw data isn't committed because of the data provider's terms.

## License

MIT. See [LICENSE](LICENSE).
