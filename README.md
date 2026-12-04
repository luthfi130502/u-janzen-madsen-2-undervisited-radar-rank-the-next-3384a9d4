# Undervisited Radar — entry

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/luthfi130502/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/luthfi130502/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

`main.py` (Python 3.13, standard library only, offline, deterministic) reads
one snapshot of Roblox game records from `/input/<id>.in` and writes a
ranked shortlist of at most 10 eligible games (`visits < 25000`) to
`/output/<id>.out` — the games most likely to pass 100,000 total visits
within the 30 days after the snapshot, likeliest first, or an empty list
when the week looks too quiet for any breakout.

## Approach

A breakout needs its next-30-days visits to close the gap to 100k, so the
program scores each eligible game with a small logistic model fitted by hand
on the kit's 12 public practice snapshots (3 quiet, 3 normal, 3 viral,
3 no-breakout weeks). The model reads, for each game:

- recent level (`last3`, log) and how far it still has to go (`need / last3`);
- growth in the first and second half of the 14-day window (log-linear
  slopes, clipped — very steep slopes are usually one-day spikes, so the
  excess is penalised);
- 7-day growth and recent acceleration;
- staying-power signals: favorites share and average session length;
- age (log days; games older than 90 days essentially never break out);
- shape: spike ratio, coefficient of variation, whether the peak day was
  recent, how many days have any visits.

Three hard filters drop games the practice data says never break out:
older than 90 days, recent daily visits above 2000, or a peak in the first
days of the window for a game that is not brand new (fading).

A week gate uses platform drift: when total platform visits are flat or
down *and* established games are shrinking, the answer is an empty list
(the no-breakout practice weeks sit at platform growth ≤ 0.99 and
established-game growth ≤ 0.86, while every breakout week is ≥ 1.17 and
≥ 0.92).

The list length adapts to the week's strength, because the score's
denominator grows with the number of picks while the true number of
breakouts does not: viral weeks (platform growth ≥ 1.7) get 10 picks,
normal weeks (≥ 1.3) get 6, quiet weeks get 5. Picks below a 0.05
breakout probability are dropped.

## Local results (dev examples)

| case | score | bar 0.4 |
|------|-------|---------|
| ex1 | 1.000 | pass |
| p01–p03 (quiet) | 0.170 / 0.214 / 0.214 | — |
| p04–p06 (normal) | 0.342 / 0.494 / 0.362 | 1 pass |
| p07–p09 (viral) | 0.403 / 0.797 / 0.587 | 3 pass |
| p10–p12 (no breakout) | 1.000 (empty list) | 3 pass |

8 of 13 dev cases pass: 60 of 100 dev points. Leave-one-week-out
validation of the same model gives a similar picture (estimated
≈ 48 of 90 hidden breakout-test points, plus the two no-breakout tests
if the gate holds).

## Run

```sh
python3 main.py /input/p01.in /output/p01.out
```
