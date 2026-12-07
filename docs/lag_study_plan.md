# Pick'em line-lag study: plan, written before any data

Written 2026-12-02, before the logger collected anything. The point of writing it first is so I can't move the goalposts after seeing results.

## Question

When a sharp sportsbook moves a player prop (usually because of injury news), how long do the pick'em apps (PrizePicks, Underdog) take to move their line? And are the picks that are "stale" in that window good enough to clear a pick'em break-even?

My model lost to the closing sportsbook market (Brier 0.247 vs 0.256), so this study doesn't depend on the model being better than the books. It tests whether the apps are slower than the books.

## Data

- `src/line_logger.py` polls The Odds API for every game in the 3 hours before tip. Each call covers PrizePicks, Underdog, Pinnacle, BetOnline, FanDuel, DraftKings, BetMGM, Caesars, ESPN Bet and Fliff, for points, rebounds, assists and threes (4 credits per call).
- Normal polling is every 10 minutes, and every 5 minutes in the last 30 minutes before tip.
- **Bursts:** a game is polled every minute for 10 minutes after either of these:
  - a sharp book moves a line by 1 or more, or a player's prop appears or disappears at the sharp books;
  - a new official injury report changes a player's status in that game.

  This matters because the books react to news in well under a minute. Slow polling would hide the lag.
- The feed also stamps each book's market with its own `last_update` time, which I keep.
- Only changes are stored, plus a log of every poll, so I know when a line was *not* seen.
- Sharp books, in order of trust: Pinnacle, BetOnline, FanDuel, DraftKings.
- Fair probability uses the power devig, averaged over the sharp books that post the same line as the app.
- When no sharp book posts the app's exact line, I shift the sharp probability by the model's own distribution: p(app line) = p_sharp(sharp line) + [model P(over app line) − model P(over sharp line)]. Threes have no model distribution, so those need an exact line match.
- Outcomes are graded from ESPN box scores. Players with 0 minutes are void, as on the apps.

## Hypotheses and tests

**H1: the apps lag.** A "sharp move" is the sharp consensus line moving by at least 1. For each move, I record how many minutes pass until the app line moves the same way by at least half as much, or the app pulls the prop. Moves that reach tip-off with the app line still unchanged count as censored.

- I report the median lag and the share still stale after 2, 5, 15 and 30 minutes, for each app.
- **Lag is "real"** if, over at least 100 sharp moves, the share still stale at 5 minutes is at least 25%.

**H2: stale picks win.** A pick is flagged when the sharp fair probability at the app's line is at least 55% on one side. I keep only the first time each player, stat and side qualifies each day.

- The main test is a one-sided binomial test of hit rate against 53.6%, the best confirmed fixed-payout break-even (Underdog 3-pick at 6.5x).
- I also report results against 54.7% (6-pick power) and 57.7% (2-pick at 3x).
- I split the results by app, stat, whether the pick came during a burst or a normal poll, and minutes before tip.

**H3: the model adds something.** Among flagged picks, I compare hit rates when the model agrees with the side versus when it disagrees. This is exploratory and doesn't count toward any decision.

**CLV:**
- On each flagged pick, I record whether the app's last line before tip moved toward my side. This is CLV against the app, not against the books.
- I also record the sharp closing fair probability at the app line.

## Sample size

- At a true hit rate of 55%, about 3,000 independent picks put the standard error near 0.9 points. That's what it takes to separate 55% from 53.6% with any confidence.
- Picks within one game aren't fully independent, so I also report a cluster bootstrap by game.

## Stop rules

- **After 4 weeks of logging:** if there are fewer than 300 flagged picks, *or* the share still stale at 5 minutes is under 10%, stop and write up the null result.
- **Decision at 3,000 flagged picks, or the end of the regular season, whichever comes first:**
  - **Go**, and build a late-news alert, only if the hit rate's lower 90% bound is above 53.6% *and* the average app CLV is positive.
  - **Anything else:** write it up as a negative result.
- No real money either way. Pick'em with fixed payouts isn't offered in California, and this is a measurement project.

## Things I'm not doing

- I'm not tuning the 55% threshold after seeing results. If I try other thresholds, I'll report every one of them.
- I'm not counting picks after tip-off.
- I'm not using the morning line-move result (the 64% figure) here. It comes from a different subset and needs its own held-out test.

## v2 rules (added 2026-12-04, after 46 graded v1 picks)

v1 went 20 for 46 (43.5%). That's too few picks to judge, and most came from one night. The v1 test continues unchanged. v2 is tracked as a separate record next to it. Its rules come from the backtest and from how minutes work, not from tuning on those 46 picks:

1. **Sharp books only.** The probability comes from the sharp books alone, and the model gets zero weight. In the backtest the model leaned under: it put the average chance of an over at 47.2%, while overs actually hit 48.5%. The model is only used to shift a probability across a gap of at most 1 point between the app's line and a sharp book's line.
2. **Well-backed prices.** Pinnacle and at least one other sharp book must post the prop.
3. **Minutes shifts from injuries.** I use the latest official injury report posted before the pick.
   - If a rotation teammate (20+ minutes a game over his last 10) is Out or Doubtful, there are no unders on that player unless he already averages 32+ minutes.
   - If the player himself is Questionable or Doubtful, there's no pick.
4. **Blowout risk.** When the sharp spread is 10 or more, there are no unders on bench players (under 24 minutes a game) and no overs on starters (30+ minutes).
5. **No more than 2 picks per game,** taking the earliest that qualify, so one game can't sink a night.

The 55% threshold, the break-evens and the stop rules don't change. The report shows v2 two ways:
- **Since launch:** picks made from 2026-12-04 on. This is the real test.
- **Replayed on earlier days:** v2's rules applied to the earlier data. Those days have no spread data, so rule 4 can't apply to them.

## Combo arm (added 2026-12-05, before any combo line was logged)

Combo props are points + rebounds + assists (PRA), points + rebounds (P+R), points + assists (P+A) and rebounds + assists (R+A). The research behind this arm is in `reports/NBA combo props and soft lines.md`.
- Pinnacle posts PRA but not the three two-stat combos, so those have no sharp anchor.
- Combos also concentrate minutes error, so they're the cleanest test of whether the minutes model knows something the lines don't.

The arm is tracked as its own record. v1 and v2 don't change, and combo lines never enter them.

**Data:**
- The logger adds the four combo markets on its regular polls: every 10 minutes, every 5 in the last half hour, and on injury-report triggers.
- The one-minute bursts after a sharp move stay points/rebounds/assists/threes only, to save credits. So lag (H1) isn't measured for combos.
- Combo moves don't trigger bursts.

**Prices:**
- Same as v2: sharp books only (Pinnacle, BetOnline, FanDuel, DraftKings), with the power method used to remove the vig.
- The model's combo distribution sums points, rebounds and assists along each simulated path. Every path shares one minutes draw, so the stats stay correlated.
- The model is used only to shift across a line gap of 1 point or less.

**Rules:** v2's rules 1 and 3–5 apply as written. Rule 2 is replaced:
- 2c. FanDuel and DraftKings must both post the combo. Pinnacle is optional, because it doesn't post three of the four.
- The 2-per-game cap counts combo picks separately from v2 picks.

**Threshold:** 55% sharp fair probability, the same as v1 and v2. I won't tune it.

**Primary metric:**
- The sharp closing fair probability of the picked side at the app's line, averaged over picks.
- It's reported with a game-clustered 90% bootstrap interval.
- Hit rate is secondary.

**Stop rules:**
- **Early check:** after 4 weeks, if there are fewer than 100 graded combo picks, write up what there is and stop.
- **Verdict:** at 300 graded combo picks, call the arm *promising* only if the lower 90% bound of the average closing fair probability is above 53.6%. Anything else is a null result.
- The verdict comes at 300 picks, not on a hot streak.

**Known weakness:** the combo distributions haven't yet passed a walk-forward calibration check. The 1-point shift limit keeps how much they move a price small, and that check is the next modeling task.

## Correction: one pick per prop (2026-12-06)

The pick code allowed the same player and stat on the same night to be picked more than once:
- on both apps (Landry Shamet under 11.5 points on PrizePicks *and* Underdog), or
- on both sides at different lines (Collin Gillespie over 4 and under 4.5 assists).

That counted one outcome twice, or guaranteed a loss. From now on every arm (v1, v2, combo, v3) takes **one pick per player, stat and night**: the first one that qualifies. Earlier results are recounted the same way. This is a bookkeeping fix, not a new rule.

## v3: overs only (added 2026-12-06, picks counted from 2026-12-07)

**Why:** after 61 graded v1 picks, unders hit 15 of 44 (34%; game-clustered 90% interval 22–50%), while overs hit 10 of 17.
- On under misses, the median player played 3.7 more minutes than his 10-game average. The minutes jumps the lines missed hurt unders and help overs.
- I found this by looking at these same picks, so they're evidence for writing the rule, not for judging it. v3 is judged only on picks made from 2026-12-07 on.

**Rules:**
- v2's rules exactly. The combo arm's rule 2c applies to combo lines.
- Only overs are taken.
- The 2-per-game cap counts v3 picks on their own.
- v1, v2 and the combo arm keep running unchanged next to it.

**Threshold:** 55% sharp fair probability. I won't tune it.

**Metrics:**
- **Primary:** hit rate with a game-clustered 90% bootstrap interval.
- **Secondary:** the sharp closing fair probability of the over at the app's line, which is CLV.

**Stop rules:**
- **Early check:** after 4 weeks, if there are fewer than 100 graded v3 picks, write up what there is and stop.
- **Verdict:** at 300 graded v3 picks, call it *promising* only if the lower 90% bound of the hit rate is above 53.6% *and* average CLV is positive. Anything else is a null result.
- There's no real money either way.

**Not doing:** I won't add a second "unders when minutes aren't rising" arm now. If v3 shows something, that's the next pre-registered test, and it would get its own start date.
