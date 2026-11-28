# The first magnno value network

ValueNet is a small, supervised neural network trained on the existing pilot.
The [trained checkpoint](models/pilot_value_v1/model.npz) is bundled with the
repository. Select **ValueNet** under **New game** in the Streamlit app, or
select it for either side in the standalone visualizer.

## What was trained

The network has 5,505 parameters: 52 inputs, hidden layers of 64 and 32 ReLU
units, and one sigmoid output. NumPy implements both training and inference;
no new dependency or GPU is required. The inputs are the existing two 24-point
checker channels and four bar/off counts, divided by 15. Brown positions are
mirrored and their colors swapped so the active player always moves forward
in the same encoded direction.

Only the board and bar/off counts enter the network. Policy identities, dice,
turn number, game length and winner are excluded. The target is the recorded
eventual winner from the active player's perspective: 1 for a win, 0 for a loss.

The existing split assignments were preserved:

| Use | Positions | Games |
|---|---:|---:|
| Training | 55,316 | 3,744 |
| Validation | 6,566 | 468 |
| Test | 6,596 | 470 |
| Held-out strategy mixtures | 1,369 | 100 |

Checks verified file hashes, labels, complete shard inventories, and zero
cross-split overlap of game IDs or player-normalized model inputs. Repeated
positions within a split retain their original sampling weight.

Training used Adam with learning rate 0.001, batches of 256, weight-only L2
coefficient 0.0001, and seed 20261129. The 150-epoch budget ended after 35 epochs
under a 15-epoch validation patience rule. **Epoch 20** had the smallest
validation binary cross-entropy and was retained. Selection uses stable raw
logits without probability clipping or the regularization penalty. Test and
held-out results were used only for reporting, never for selection or tuning.

The [training report](models/pilot_value_v1/REPORT.md) records test accuracy
**85.2%**, test log loss **0.3282**, and held-out mixture accuracy **82.8%**.
A constant prediction of the training win fraction has log loss approximately
0.6931. The [full report data](models/pilot_value_v1/training.json) include the
learning curve, Brier scores, AUC, calibration bins, phase and matchup
diagnostics, exact source hashes and the pilot manifest hash.

An additional loader dependency, `synthetic_store.py`, supplies the dataset
schema and normalization helpers. Its SHA-256 for this run is
`b265b25aac48a7ed6b877648d51fbaf8eca554cebe70573dcd40e97c8fcdf628`;
this supplements the direct source hashes stored in the frozen checkpoint.

These are per-position metrics. Samples within a game are correlated, and
accuracy on these recorded outcomes is not a win rate in new play.

![Training and validation loss with the selected epoch, and test/held-out calibration](models/pilot_value_v1/diagnostics.png)

## How the bot chooses a turn

ValueNet enumerates complete legal turns with the shared engine. It takes an
immediate winning bear-off exactly. Otherwise, it evaluates every distinct
resulting board in one batch and chooses the highest value for itself.

Every resulting state already gives the turn to the opponent. The network
therefore predicts the opponent's outcome, so the actor's score is **1 minus
the child value**. This perspective change also applies to forced passes.
Equal scores use deterministic mirrored ordering. A partially played turn is
completed through the engine's legal-prefix interface.

The bot looks one complete legal turn ahead and uses the network to evaluate
the resulting position. Terminal states use the rules engine;
their result does not depend on the neural estimate.

The [game evaluation](results/value/evaluation.md) uses ten starts against
each of Baseline, HydraLite and HydraSearch. Each opponent gets five independently
seeded two-game color pairs, with the dice stream shared within a pair. Every
game runs to a genuine win or the 2,000-player-turn cap. The model remains fixed
throughout; these game outcomes do not train or select it.

All 30 scheduled starts have a recorded result:

| Opponent | ValueNet wins | ValueNet losses | Unfinished at 2,000 turns |
|---|---:|---:|---:|
| Baseline | 1 | 0 | 9 |
| HydraLite | 10 | 0 | 0 |
| HydraSearch | 4 | 1 | 5 |

ValueNet won every observed HydraLite game, but its Baseline matchup resolved
only once. Against HydraSearch, half the games remained unfinished. These
results show useful learned behavior against HydraLite and a substantial
completion problem against the more defensive opponents. They do not establish
that ValueNet is generally stronger than Baseline or HydraSearch.

Wins, losses and unfinished games are separate. Rates among completed games
alone can be misleading, so the primary denominator is all starts. Ten starts
per opponent is a small initial evaluation, not a precise strength estimate.
The report's pair-bootstrap intervals are exploratory; a degenerate interval
from five identical pair outcomes does not establish certainty.

## Reproduce or use the model

The regular project requirements are sufficient. From the repository:

```sh
python -m unittest discover -v
python train_value.py --dataset datasets/synthetic_v1/pilot --out models/my_value_model --seed 20261129
python value_evaluation.py --model models/my_value_model/model.npz --games 10 --seed 20261129 --max-turns 2000 --workers 4 --record-replays --out results/value/my-evaluation.json
```

Training refuses to overwrite a nonempty output directory. Evaluation saves
each finished attempt independently, reports progress every 100 turns, and
resumes missing games with the same seeds. Changed model weights, source files
or settings require a new output path. HydraSearch is the most expensive opponent.
The checkpoint and configuration are frozen before play.

```python
from agents import create_agent
from backgammon import starting_state
from value_network import ValueNetwork

model = ValueNetwork.load("models/pilot_value_v1/model.npz")
state = starting_state()
print(model.predict_batch([state])[0])  # The current player's model estimate.
bot = create_agent("value_net")
turn = bot.choose_turn(state, (3, 1))
print(bot.explain(state, turn))
```

NPZ files contain validated float32 arrays and JSON metadata, with Python object
pickles disabled. `create_agent("value_net", {"model_path": ".../model.npz"})`
loads another checkpoint. The original nine policy IDs remain unchanged for
old datasets; ValueNet is added only to the playable agent list.

With `--record-replays`, completed games are saved as actual move-by-move
`*.json.gz` histories beside the evaluation. They contain bot/bot identities,
every roll and every intermediate board. Unfinished games remain evaluation
records and are not presented as completed histories.

Validation passed all 243 unit tests, an actual Streamlit turn with the bundled
checkpoint, and a replay audit of every completed game. The 16 archived games
contain 5,705 player turns and 13,049 checker moves; their legal moves,
intermediate boards, dice streams, identities and terminal results were checked.

## What the value means

The pilot provides outcomes only for games which finished. Some defensive
policies almost never finished within its cap. This model consequently estimates
outcomes in that selected population of heuristic-generated games. It does not
estimate optimal play or prove that a high-valued position can be converted
into a win against every opponent. No artificial draw or winner was assigned
to the pilot's unfinished games.

This first checkpoint tests whether the pilot contains learnable signal and
whether that signal helps choose moves. Prediction quality and actual game
outcomes must be read together, especially when a matchup frequently reaches
the turn cap.

The initial Baseline matchup illustrates this limitation. ValueNet won once
and reached the cap nine times. In those capped games, 45.1% of ValueNet's
checker moves moved an opposing checker backward. Neither side ended a turn
eligible to bear off, and ValueNet finished with 14–15 checkers outside its
home half, compared with seven at the opening. One final position still
received a 96.8% model estimate despite 14 outsiders. Its eventual outcome
is unknown. The observation shows that a high score can persist without
progress within the observed window.

A useful next experiment is to collect trajectories from ValueNet's own play,
including capped attempts, and add a time-to-finish or declared-horizon outcome
objective. An unfinished trajectory supplies an observation window, not an
invented winner label. That experiment would need a separate checkpoint and
fresh evaluation seeds; none of these playing results changed this model.
