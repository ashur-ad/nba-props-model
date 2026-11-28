# Model vs. the closing market

120,503 props with a closing consensus line, 2024-10-22 to 2026-11-27. Market = average de-vigged P(over) across books at the most common line.

## 1. Accuracy at the closing line

| Stat | Props | Brier market | Brier model | Log loss market | Log loss model | Over rate | Market mean P(over) | Model mean P(over) |
|---|---|---|---|---|---|---|---|---|
| PTS | 41,585 | 0.2493 | 0.2619 | 0.6917 | 0.7204 | 0.489 | 0.499 | 0.465 |
| REB | 40,759 | 0.2466 | 0.2537 | 0.6864 | 0.7026 | 0.479 | 0.493 | 0.472 |
| AST | 38,159 | 0.2449 | 0.2515 | 0.6829 | 0.6981 | 0.488 | 0.494 | 0.481 |
| ALL | 120,503 | 0.2470 | 0.2558 | 0.6871 | 0.7073 | 0.485 | 0.495 | 0.472 |

## 2. Does the model add information beyond the market?

Logistic regression: outcome ~ logit(market) + logit(model). Fit on earlier seasons, scored on the next. A positive model weight that also improves out-of-sample log loss means the model knows something the closing line did not.

| Test season | Weight market | Weight model | Log loss market only | Log loss blend |
|---|---|---|---|---|
| 2025-26 | 1.08 | 0.07 | 0.6882 | 0.6880 |
| 2026-27 | 1.00 | 0.07 | 0.6866 | 0.6861 |

## 3. Paper bets at the best closing price (1 unit each, no real money)

| Min model edge | Bets | Win rate | ROI | 90% CI on ROI | Overs share |
|---|---|---|---|---|---|
| 0% | 102,219 | 51.1% | -1.0% | [-1.5%, -0.5%] | 41% |
| 3% | 87,229 | 51.1% | -0.9% | [-1.4%, -0.4%] | 39% |
| 5% | 77,611 | 51.0% | -0.9% | [-1.4%, -0.3%] | 38% |
| 8% | 64,286 | 50.9% | -0.6% | [-1.3%, -0.0%] | 37% |
| 12% | 48,945 | 50.8% | -0.5% | [-1.2%, +0.2%] | 34% |

Same, edge at least 5%, split by stat and role (role player = under 26 projected minutes):

| Segment | Bets | ROI | 90% CI |
|---|---|---|---|
| AST | 23,074 | -0.3% | [-1.4%, +0.8%] |
| PTS | 29,539 | -1.8% | [-2.8%, -0.9%] |
| REB | 24,998 | -0.2% | [-1.2%, +0.8%] |
| role player | 35,692 | -0.6% | [-1.5%, +0.3%] |
| starter | 41,919 | -1.1% | [-1.9%, -0.3%] |
