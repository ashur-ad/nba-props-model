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
