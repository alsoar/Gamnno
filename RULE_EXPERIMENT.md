# Testing a limit on backward moves

This experiment compares Saboteur against the other eight original strategies
under two explicitly named rulesets. The ordinary app, archived games, pilot
dataset and ValueNet checkpoint continue to use the original rules.

## Experimental rule: backward_cap_v2

- A normal roll permits at most **one** opposing-checker move.
- Doubles permit at most **two** opposing-checker moves across the four dice uses.
- If any legal sequence within that allowance can move an own checker, the turn
  **must include an own-checker move**. A backward setup move can come first.
- If no sequence within that allowance can move an own checker, allow **one**
  backward move, including on doubles. Use the higher die if only one die is
  playable and both values offer such a move.
- If neither kind of move is available, pass. Own bar re-entry retains priority;
  a blocked own bar does not allow moving enemy checkers instead.
- Use as many dice as possible **among turns satisfying those constraints**, then
  apply the higher-die rule. An immediate winning bear-off still ends the game.
- Own bar re-entry and bearing off both count as own-checker movement.

"Possible" is evaluated over the entire turn from its original board and dice,
including backward setup within the quota. It is not limited to moves available
before the first die. A player's partial move selection cannot change the
roll-wide requirement or deliberately discard dice to avoid it.

This is an interpretation of the requested one-backward / two-on-doubles rule
with a one-backward fallback. It requires own movement whenever attainable,
even where an alternative backward-only path could have used more dice. Both
players follow the same rule. It does not guarantee termination: captures,
backward displacement and mixed-turn cycles remain possible.

## Matched experiment

The [results report](results/rules/saboteur-backward-cap.md) and
[full records](results/rules/saboteur-backward-cap.json) compare ten starts per
opponent per ruleset: 80 original-rule games and 80 experimental-rule games.
The opponents are Baseline, Sprinter, Fortress, Assassin, Blockader, Optimizer,
Hoarder and Random. Hydra and ValueNet are not part of this initial cohort.

For each opponent, five independently generated dice seeds each supply four
games: both color assignments under each ruleset. This gives 40 independent
seed bundles overall. Agent settings and seed streams are unchanged across
rules. Every game runs to a real bear-off or the existing **2,000-player-turn**
limit, including passes.

Completion rate is the primary comparison. Saboteur wins, losses and unfinished
games are reported separately. A capped game has no invented winner or draw
label. The completed-game mean excludes the unfinished games; it does not
estimate the unconditional mean time to finish. The JSON also includes mean
observed turns, counting a capped attempt as 2,000 observed turns. Results from
five pairs per opponent are a small development sample.

## Observed results

All 160 scheduled games have a result. Under the original rules, 12 of 80 games
finished (15%); under the experimental rule, 17 of 80 finished (21.25%). Every
completed game in both cohorts was a Saboteur win. The new rule still left
**63 of 80 games unfinished** at the cap.

| Opponent | Old completions / 10 | New completions / 10 |
|---|---:|---:|
| Baseline | 0 | 0 |
| Sprinter | 0 | 1 |
| Fortress | 7 | 4 |
| Assassin | 0 | 0 |
| Blockader | 4 | 9 |
| Optimizer | 0 | 0 |
| Hoarder | 1 | 3 |
| Random | 0 | 0 |

Comparing the exact same seed and color assignment, nine games changed from
capped to completed, four changed from completed to capped, eight completed
under both rules and 59 capped under both. All four regressions were against
Fortress. Grouping the two colors by their independent dice seed gives seven
improved bundles, three worse bundles and 30 ties. The net gain of five completed
games is a result for this small cohort, not evidence of uniform improvement.

Saboteur moved an own checker on 76.02% of its turns under the old rules and
99.97% under the new rule, including passes in the denominator. Its average
backward checker moves per turn fell from 1.026 to 0.765. This substantially
changes behavior but does not resolve most stalled games. Against Baseline,
neither side reached bearing-off eligibility in any of the ten games under
either ruleset despite the increased own movement.

Among the 59 matched starts capped under both rules, Saboteur ended with an
average of 13.93 checkers outside its home half under the old rules and 13.24
under the new rules. Opponents averaged 14.81 outsiders under either rule.
Final bar counts were small. More own movement therefore coexists with captures,
re-entry and backward displacement, while most checkers still remain outside
the half needed to become eligible.

The mean observed duration, including capped games at 2,000, was 1,837.6 turns
under the old rules and 1,778.1 under the new rules. The means among completed
games alone were 917.2 and 955.9 turns respectively. These describe different
selected subsets and do not imply that a particular finished game became faster.

All **259 unit tests passed**. The independent archive audit checked all
**289,256 player turns and 672,980 checker moves**, including deterministic dice
streams, legal individual moves, complete-turn constraints, intermediate and
final states, event counters, source hashes, paired schedules and summaries.

## Recording and validation

Every selected turn is checked with the active rules engine. All attempts,
including capped games, retain compressed move-by-move trajectories with a
`rule_id`, seed, players, initial state, every roll and move, and every resulting
state. These archives are experiment data, not automatically added to the app's
completed-game History. Per-game summaries and archive checksums make interrupted
runs resumable, while source hashes reject mixing different implementations.

## Reproduce and inspect

```sh
python -m unittest discover -v
python rule_experiment.py --games 10 --seed 20261128 --max-turns 2000 --workers 4 --out results/rules/saboteur-backward-cap.json
```

A compatible run resumes durable completed attempts. An interrupted individual
game restarts from its seed. Use a new output path for changed code or settings.
Transient progress files are ignored by Git; completed records and trajectories
are retained. Per-game runtime includes rule validation and archive work, so it
is not a standalone policy speed benchmark.

The rule is selected explicitly in Python:

```python
from backgammon import starting_state, legal_turns
from rules import BACKWARD_CAP_V2, use_rules

with use_rules(BACKWARD_CAP_V2):
    choices = legal_turns(starting_state(), (3, 3))
```

Leaving the context restores its predecessor, normally `classic_v1`. The
experiment enters the context inside each worker, ensuring both players use the
same rules. Public turn generation, application, interactive prefixes, random
sampling, heuristic paths and Hydra replies respect the context. The board
remains the same immutable 27-byte state, and the network input remains 52 values.

This trial does not regenerate or relabel the historical pilot, retrain ValueNet,
or switch the web app's default rules. Published old reports retain their original
source hashes and can be reproduced from their original commits. New datasets,
models and saved histories need explicit rule-version provenance before adopting
the experimental rule more broadly.
