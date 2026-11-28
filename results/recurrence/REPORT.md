# Saboteur recurrence and observed completion

Of 4,041 recorded fixed-pure Saboteur games, 353 completed (8.7%) and 3,688 reached the turn cap.

Among 353 completed cross-policy games, Saboteur won 351 (99.4%). That win rate is conditional on completion.

The portable pilot contains 10,000 attempts. This analysis covers 4,122 fixed-pure games and 7,623,279 recorded player turns. The cap was 2,000 turns. Sprinter self-play provides a race-oriented control.

Both seats must use a fixed pure policy. Mixture and noisy wrappers are excluded even when they happened to select Saboteur. A win or loss is from Saboteur's perspective for cross-policy games. Self-play results show White and Brown wins as W/B.

## Observed results

| Pairing | Attempts | Completed | Wins/losses | Capped | Games with a repeated state | Repeated visits | Largest state visit count |
|---|---:|---:|---:|---:|---:|---:|---:|
| saboteur vs assassin | 24 | 0 | 0/0 | 24 | 100.0% | 0.6% | 3 |
| saboteur vs baseline | 24 | 0 | 0/0 | 24 | 100.0% | 2.9% | 5 |
| saboteur vs blockader | 520 | 290 | 290/0 | 230 | 85.2% | 1.2% | 5 |
| saboteur vs fortress | 23 | 11 | 11/0 | 12 | 95.7% | 2.0% | 4 |
| saboteur vs hoarder | 392 | 33 | 33/0 | 359 | 97.7% | 0.5% | 4 |
| saboteur vs optimizer | 98 | 1 | 1/0 | 97 | 99.0% | 0.7% | 4 |
| saboteur vs random | 49 | 3 | 3/0 | 46 | 98.0% | 0.6% | 3 |
| saboteur vs saboteur | 78 | 0 | 0W/0B | 78 | 100.0% | 3.9% | 5 |
| saboteur vs sprinter | 2,833 | 15 | 13/2 | 2,818 | 99.8% | 0.8% | 5 |
| sprinter vs sprinter | 81 | 81 | 42W/39B | 0 | 0.0% | 0.0% | 1 |

A repeated state matches all 24 physical point counts, both bars, and the player to move. The count includes the opening state with its actual die-determined opener. All later turn starts precede a fresh roll. The last afterstate is used for progress measurements and excluded from recurrence counts. Return gaps compare consecutive visits to the same state within one game.

## Survival within the observed window

Each entry is the fraction of attempts still unfinished after the indicated number of player turns. A game winning on that exact turn counts as completed. The analysis makes no estimate beyond observed follow-up.

| Pairing | 100 | 250 | 500 | 1,000 | 2,000 |
|---|---:|---:|---:|---:|---:|
| saboteur vs assassin | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| saboteur vs baseline | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| saboteur vs blockader | 84.4% | 78.3% | 71.2% | 60.2% | 44.2% |
| saboteur vs fortress | 95.7% | 91.3% | 82.6% | 73.9% | 52.2% |
| saboteur vs hoarder | 98.0% | 97.7% | 97.7% | 97.2% | 91.6% |
| saboteur vs optimizer | 99.0% | 99.0% | 99.0% | 99.0% | 99.0% |
| saboteur vs random | 100.0% | 100.0% | 95.9% | 95.9% | 93.9% |
| saboteur vs saboteur | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| saboteur vs sprinter | 99.7% | 99.7% | 99.7% | 99.7% | 99.5% |
| sprinter vs sprinter | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Completion conditioning and progress

The binary training records include only attempts that reached a real bear-off. Each capped attempt contributes zero binary labels. The completion fractions above therefore quantify which fixed-policy games enter that training population. They do not measure an uncapped winning probability.

| Pairing | Initial attempts completed | All attempts completed | Median capped plies since focal policy best progress | Median capped final outsiders |
|---|---:|---:|---:|---:|
| saboteur vs assassin | 0.0% | 0.0% | 1998.0 | 15.0 |
| saboteur vs baseline | 0.0% | 0.0% | 1991.5 | 15.0 |
| saboteur vs blockader | 51.8% | 55.8% | 1442.0 | 13.0 |
| saboteur vs fortress | 47.8% | 47.8% | 1513.5 | 14.5 |
| saboteur vs hoarder | 9.8% | 8.4% | 1979.0 | 13.0 |
| saboteur vs optimizer | 1.6% | 1.0% | 1995.0 | 15.0 |
| saboteur vs random | 11.1% | 6.1% | 1979.0 | 14.0 |
| saboteur vs saboteur | 0.0% | 0.0% | 1999.0 | 15.0 |
| saboteur vs sprinter | 0.6% | 0.5% | 1988.0 | 14.0 |
| sprinter vs sprinter | 100.0% | 100.0% | — | — |

Progress is the best observed tuple of outsider count, total pips to the home half, and leading-checker distance to the exit, compared in that order. Bars count as outsiders 13 pips from the home half. The accompanying JSON preserves final and best outsider counts, eligibility observations, bar occupancy, first repeats, return-gap distributions, and exact recurring-state examples separately for wins, losses, and capped games.
First-repeat timing is conditional on games that repeat. Self-play progress distributions pool both seats, contributing two observations per game.

The initial-attempt comparison removes replacement attempts from the same allocation slots. It still reflects the planned matchup allocation. Repeated attempts have distinct seeds, but the retry catalog and stopping rules influence the realized opponent mix.

## Limits of the evidence

An observed return to the same state does not establish a closed communicating class or positive-probability nontermination. Later dice can select an exit from a recurring region. These finite capped records cannot determine whether every game eventually terminates. Long gaps without a new progress record are descriptive and do not prove that future progress is impossible.

All 4,122 selected archived games were read from portable files. 0 selected games lacked a trajectory. Portable checksums, recorded results, and pure-policy traces were checked. The existing dataset audit supplies move-legality validation.

Source manifest SHA-256 is 21340f92ac63c7b7a03d5dd3f68626945cda6b4a6104fc8676bc013d2102001b.

Reproduce from the source directory with

```sh
python recurrence_analysis.py datasets/synthetic_v1/pilot --output results/recurrence
```
