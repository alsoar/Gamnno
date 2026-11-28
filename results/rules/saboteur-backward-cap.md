# Saboteur backward-limit experiment

Status: **complete**. 160 of 160 games recorded.

New rule: at most one backward checker move on a normal roll, or two on doubles. If any sequence within that cap can move an own checker, a turn must do so. Otherwise one backward move is allowed (the higher die where applicable), or a forced pass if none is legal. Use the maximum dice among qualifying turns; an immediate winning bear-off ends the game. Own bar re-entry counts as own movement. Both players follow the selected rules.

| Opponent | Old completed / starts | New completed / starts | New Saboteur wins | New losses | New unfinished | New mean completed turns |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 / 10 | 0 / 10 | 0 | 0 | 10 | — |
| sprinter | 0 / 10 | 1 / 10 | 1 | 0 | 9 | 16.0 |
| fortress | 7 / 10 | 4 / 10 | 4 | 0 | 6 | 439.5 |
| assassin | 0 / 10 | 0 / 10 | 0 | 0 | 10 | — |
| blockader | 4 / 10 | 9 / 10 | 9 | 0 | 1 | 1077.7 |
| optimizer | 0 / 10 | 0 / 10 | 0 | 0 | 10 | — |
| hoarder | 1 / 10 | 3 / 10 | 3 | 0 | 7 | 1592.3 |
| random | 0 / 10 | 0 / 10 | 0 | 0 | 10 | — |
| all | 12 / 80 | 17 / 80 | 17 | 0 | 63 | 955.9 |

Each ruleset has 10 starts per opponent, paired by swapped colors. Both rulesets share each pair’s dice seed and unchanged policy settings. The eight opponents are the other original heuristic strategies, including Random. The cap is 2,000 player turns, including passes. Unfinished games are neither wins, losses, nor draws.

Five seed pairs per matchup is a small development sample. Completion rate is the primary comparison. The mean among completed games excludes capped games and must not be read as the unconditional mean time to finish. The JSON also reports mean observed turns, with capped attempts contributing the full limit.

All chosen turns were checked by the active rules engine. Every game, including capped attempts, has a versioned compressed trajectory. These experiment archives are separate from saved playable histories and the training pilot. The default app rules and existing datasets remain classic_v1.
