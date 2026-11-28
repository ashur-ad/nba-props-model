# Backtest summary (walk-forward, refit monthly)

Test window: 2024-11-01 to 2026-11-27, 44,508 player-games per stat.

Lines are stand-ins (baseline median + 0.5) until real sportsbook lines are loaded.

| Stat | CRPS model | CRPS baseline | Brier model | Brier baseline | Log loss model | Log loss baseline | Over rate | Mean P(over) |
|---|---|---|---|---|---|---|---|---|
| PTS | 3.442 | 3.812 | 0.2359 | 0.2469 | 0.6644 | 0.6870 | 0.438 | 0.431 |
| REB | 1.359 | 1.435 | 0.2266 | 0.2381 | 0.6442 | 0.6694 | 0.396 | 0.409 |
| AST | 0.992 | 1.039 | 0.2207 | 0.2321 | 0.6315 | 0.6575 | 0.371 | 0.382 |

## Calibration, points (model)

| Predicted P(over) | Props | Actual over rate |
|---|---|---|
| (0.0, 0.1] | 210 | 0.086 |
| (0.1, 0.2] | 1,529 | 0.196 |
| (0.2, 0.3] | 6,053 | 0.304 |
| (0.3, 0.4] | 11,222 | 0.387 |
| (0.4, 0.5] | 12,151 | 0.453 |
| (0.5, 0.6] | 8,190 | 0.531 |
| (0.6, 0.7] | 3,710 | 0.585 |
| (0.7, 0.8] | 1,139 | 0.670 |
| (0.8, 0.9] | 274 | 0.672 |

## Minutes model

Mean absolute error, minutes: model 4.49
