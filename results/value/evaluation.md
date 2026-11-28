# ValueNet evaluation

Status: **complete**. 30 of 30 starts have a recorded outcome.

| Opponent | Starts | Wins | Losses | Unfinished | Wins / all starts | Pair bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|---|
| baseline | 10 | 1 | 0 | 9 | 10.0% | 0%–30% (5 pairs) |
| hydra_lite | 10 | 10 | 0 | 0 | 100.0% | 100%–100% (5 pairs) |
| hydra_search | 10 | 4 | 1 | 5 | 40.0% | 20%–50% (5 pairs) |

Wins/losses are from ValueNet's perspective. Unfinished games reach the 2,000-player-turn cap without a winner; they are neither draws nor losses. The primary rate is wins divided by all starts. Completed-game-only rates in JSON are secondary and conditional on finishing.

Each opponent has 10 planned starts, paired by swapped colors and a shared dice stream. The 95% percentile interval resamples whole two-game pairs 10,000 times; partial pairs are excluded from the interval. Five pairs is a very small sample. An interval can be degenerate if all observed pairs agree, and does not establish certainty or verified playing strength. These are individual matchup intervals, not simultaneous bounds.

The checkpoint was fixed before this evaluation; game results must not select or tune it. It estimates outcomes in completed heuristic pilot games, not optimal-play probabilities. HydraSearch retains its fixed Saboteur reply model and configured shortlist.

Game records and per-100-turn progress files are stored beside this report. On resume, finished attempts are reused, while interrupted attempts restart from the same seed. Checkpoint and source hashes must match. No unfinished game is imported into History.
