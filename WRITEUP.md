# Can a public-data model beat NBA player prop lines?

*Ashur Adamov · November 2026 · [Live demo](https://nba-props-model.streamlit.app/)*

## The question

Sportsbooks post over/under lines on individual players: "LeBron James, 24.5 points." Hundreds of these go up every night. Plenty of hobby models online claim to beat them, but almost none test it properly. They score themselves on hit rate instead of probability, shuffle games so the model sees the future, and never compare against the market.

I wanted to answer the question properly: **using only free public data, can a model predict player points, rebounds and assists better than the betting market, and if not, where does it fall short?**

No real money was involved. Sportsbook betting isn't legal in California, so this is a forecasting study scored against real market prices.

## Data

| Source | What | Size |
|---|---|---|
| stats.nba.com (`nba_api`) | Box scores, 2023-24 through Nov 2026 | ~85,000 player-games |
| Official NBA injury reports | Every PDF report, with its posting time | ~290,000 player-status rows |
| The Odds API | Prop prices from 9 US sportsbooks, 10 AM and pre-tip snapshots | 1.9M prices, 2,740 games |

The injury reports were the most useful data source and the messiest. The league posts them as PDFs every 15 minutes on game days, with a layout that wraps text across lines. I wrote a parser that reads word positions on the page to rebuild each row. Keeping the posting time matters: it lets the model use only what the public knew at a given moment.

## The model

A player's points are roughly **minutes × points per minute**. I modeled each part separately:

1. **Minutes, given that he plays.** Books void a prop if the player sits, so the model only needs minutes conditional on playing. A gradient-boosted model predicts the average and the spread of his minutes from recent minutes, rest, back-to-backs, the matchup's expected blowout risk, his own injury status, and how many minutes his teammates are expected to miss.
2. **Production per minute.** His recent per-minute rate, pulled toward the league average for players with a similar role. Players with little history get pulled harder. This is empirical Bayes shrinkage.
3. **Matchup adjustments.** A Poisson regression learns multipliers for opponent defense, pace, home court, back-to-backs and missing teammates.
4. **Randomness.** Outcomes are drawn from a negative binomial distribution. Each simulated game draws minutes once and uses them for points, rebounds and assists together, so the three stay correlated.

The output is a full probability distribution, so the model can price any line ("P(over 24.5) = 41%"), not just give a single guess.

## Testing it honestly

- **Walk-forward only.** The model is refit at the start of each month on games before that month, then predicts the month. Nothing is shuffled.
- **No peeking at the box score.** A unit test scrambles tonight's stats and checks that tonight's features don't change.
- **No peeking at the news.** Injury status comes from the last official report posted at least 30 minutes before tip (or 9:45 AM for the morning test). A second test checks that no report after the cutoff gets in.
- **The market as the benchmark.** Each book's price has its margin removed ("de-vigged"), then averaged across books to get the market's fair probability.

## Results

**Against a simple baseline, the model wins clearly.** The baseline is a Poisson distribution around the player's last-10-game average. Over two seasons (44,500 player-games), the model's distribution error (CRPS) for points was 3.45 versus 3.81 for the baseline. It was also better calibrated and had a lower Brier score for all three stats.

**Against the closing market, the model loses.** On 120,503 closing props:

| | Market | Model |
|---|---|---|
| Brier score, all props (lower is better) | **0.247** | 0.256 |
| Average predicted P(over) | 49.5% | 47.2% |
| Actual over rate | 48.5% | |

The market is close to perfectly calibrated. The model leans toward unders, and where it disagrees strongly with the closing line it is usually wrong.

**But the model isn't useless.** I fit a blend of market and model on one season and tested it on the next. The model got a small positive weight in both seasons (0.07), and the blend slightly beat the market alone. So it carries a sliver of information the closing line doesn't, just not enough to matter on its own.

**It also predicts which way morning lines move.** I froze the model's inputs at 9:45 AM and compared it with the 10 AM lines. When it disagreed by more than 8 percentage points, the line moved toward the model by tip-off 64% of the time (4,011 props). Then I checked whether that's worth anything. Betting the best 10 AM price whenever the model saw a 5%+ edge, the bets still lost about 1.2% each to the eventual fair closing price. **The model sees where the line is going, but the move is smaller than the books' margin, which averages 6.8% on these props.**

**Paper betting confirms it.** At the best closing price across books, the model's picks returned −0.5% to −1% depending on the edge threshold. That's much better than paying the 6.8% margin at a single book (shopping across books recovers most of it), but never reliably positive.

## What I learned

- **Beating a naive baseline is easy; beating a market is not.** The model improved on the baseline by about 10% and still lost to the closing line. Most online prop models only ever report the first comparison.
- **Measure probability quality, not hit rate.** Calibration and closing line value told a consistent story. Hit rate and small-sample ROI were noisy enough to mislead: one subset showed +1.4% ROI with a confidence interval that included zero, while closing line value on the same bets was clearly negative.
- **Data timing is half the work.** My first version used who actually sat out, which leaks late scratches. Switching to the official pre-tip report cost a little accuracy but made every comparison fair. In the morning test, the leaky version looked about 25% better than the clean one.
- **An honest negative result is still a result.** I found no published study of NBA player prop market efficiency. This is a small one: the closing market is efficient enough that public box-score data can't beat it, and the gap is about the size of the books' margin.

## Limitations

- **Two seasons of lines, and only one partial season of morning lines.** The morning result rests on about five weeks.
- **No paid tracking data or reporter news feeds.** Professional bettors use both.
- **Prices come from snapshots.** Real bet limits and fill sizes aren't modeled.
- **Market-making books like Pinnacle aren't in the data.** The benchmark is a consensus of US retail books.

## Reproducing it

Everything runs from `run_all.sh`. Box scores and injury reports are free. Prop lines need a paid Odds API key (about 83K credits). The raw data isn't included in the repo because of the provider's terms.
