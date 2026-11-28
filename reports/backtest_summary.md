# Backtest summary (walk-forward, refit monthly)

Test window: 2024-11-01 to 2026-11-27, 44,508 player-games per stat.

Lines are stand-ins (baseline median + 0.5) until real sportsbook lines are loaded.

| Stat | CRPS model | CRPS baseline | Brier model | Brier baseline | Log loss model | Log loss baseline | Over rate | Mean P(over) |
|---|---|---|---|---|---|---|---|---|
| PTS | 3.450 | 3.812 | 0.2363 | 0.2469 | 0.6651 | 0.6870 | 0.438 | 0.428 |
| REB | 1.361 | 1.435 | 0.2269 | 0.2381 | 0.6451 | 0.6694 | 0.396 | 0.406 |
| AST | 0.992 | 1.039 | 0.2206 | 0.2321 | 0.6313 | 0.6575 | 0.371 | 0.380 |

## Calibration, points (model)

| Predicted P(over) | Props | Actual over rate |
|---|---|---|
| (0.0, 0.1] | 179 | 0.056 |
| (0.1, 0.2] | 1,378 | 0.192 |
| (0.2, 0.3] | 5,981 | 0.305 |
| (0.3, 0.4] | 11,903 | 0.389 |
| (0.4, 0.5] | 12,497 | 0.454 |
| (0.5, 0.6] | 7,839 | 0.530 |
| (0.6, 0.7] | 3,405 | 0.597 |
| (0.7, 0.8] | 1,043 | 0.672 |
| (0.8, 0.9] | 253 | 0.660 |

## Minutes model

Mean absolute error, minutes: model 4.56
