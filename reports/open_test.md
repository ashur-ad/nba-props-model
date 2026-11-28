# Opening-line test (10 AM ET lines, 2026-27 season)

Model inputs frozen at 9:45 AM ET (game logs through yesterday plus the 9:45 AM injury report), compared with the same model using tip-time inputs.

## morning (clean)

- Props with both a 10 AM and a closing line: 9,392
- Correlation between the model's disagreement at 10 AM and the market's move by close (line unchanged): **0.184**
- When the model disagreed by more than 8 points and the market moved: moved toward the model **63.6%** of the time (n = 4,011)
- Paper bets at the best 10 AM price, model edge at least 5%: 6,024 bets, ROI **+1.4%** (90% CI -0.6% to +3.5%)
- Closing line value on those bets (line unchanged, n = 4,506): average **-1.19%** per bet (90% CI -1.26% to -1.12%); beat the close 27% of the time

| Stat | Bets | ROI | Avg CLV |
|---|---|---|---|
| PTS | 2,410 | +1.4% | -1.63% |
| REB | 1,896 | -0.5% | -1.06% |
| AST | 1,718 | +3.5% | -0.90% |

## tip-off (leaky)

- Props with both a 10 AM and a closing line: 9,392
- Correlation between the model's disagreement at 10 AM and the market's move by close (line unchanged): **0.226**
- When the model disagreed by more than 8 points and the market moved: moved toward the model **67.3%** of the time (n = 3,809)
- Paper bets at the best 10 AM price, model edge at least 5%: 5,932 bets, ROI **+1.4%** (90% CI -0.7% to +3.3%)
- Closing line value on those bets (line unchanged, n = 4,446): average **-1.07%** per bet (90% CI -1.14% to -1.00%); beat the close 29% of the time

Caveats: one partial season (about five weeks); the model is trained on tip-time features and applied to morning features; 19% of team-games had no injury report filed by 9:45 AM.
