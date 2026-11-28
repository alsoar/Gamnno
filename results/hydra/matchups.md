# Hydra development games

Status: **complete**. 20 of 20 planned games were played to a win or the 2,000-player-turn limit.

| Hydra | Opponent | Games | Wins | Losses | Unfinished |
|---|---|---:|---:|---:|---:|
| hydra_lite | fortress | 2 | 2 | 0 | 0 |
| hydra_lite | hoarder | 2 | 2 | 0 | 0 |
| hydra_lite | optimizer | 2 | 0 | 2 | 0 |
| hydra_lite | saboteur | 2 | 0 | 0 | 2 |
| hydra_lite | sprinter | 2 | 0 | 2 | 0 |
| hydra_search | fortress | 2 | 2 | 0 | 0 |
| hydra_search | hoarder | 2 | 2 | 0 | 0 |
| hydra_search | optimizer | 2 | 1 | 1 | 0 |
| hydra_search | saboteur | 2 | 0 | 0 | 2 |
| hydra_search | sprinter | 2 | 1 | 1 | 0 |

Wins and losses are from Hydra's perspective. Unfinished games are censored; they have no assigned winner or draw label.

There are only 2 starts per pairing. Each two-game pair swaps colors with the same dice seed, and both Hydra versions share the schedule. These dependent, small samples check behavior and do not establish reliable relative strength.

HydraSearch uses the unchanged Saboteur as its opponent model for every matchup. Its candidate shortlist size is 4; every evaluated child receives all 21 weighted rolls. Immediate wins and sole safe children bypass reply evaluation. The next-roll bear-off score is a proxy, not an exact two-turn win probability.

The companion JSON contains the complete schedule, outcomes, individual turn counts, per-game measured runtime, behavior totals, configuration and execution source hashes.

This experiment used the runner before an integrity fix added the agent factory to resume fingerprints. The published game-policy code is unchanged from this experiment.

See [the strategy and reproduction guide](../../HYDRA.md) and [the recorded-game recurrence analysis](../recurrence/REPORT.md).
