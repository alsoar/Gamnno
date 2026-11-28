# Pilot value network

A 52–64–32–1 (ReLU hidden layers, sigmoid output) neural network with 5,505 parameters was trained on the pilot's existing training partition. The selected checkpoint minimizes validation log loss. Neither test nor held-out evaluation results were available to model selection.

Selected epoch: **20** of 35 run. Training time: 1.8 seconds.

| Split | Positions | Games | Log loss | Constant log loss | Brier | Accuracy | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 55,316 | 3,744 | 0.3283 | 0.6931 | 0.1051 | 84.5% | 0.932 |
| validation | 6,566 | 468 | 0.3236 | 0.6931 | 0.1020 | 85.2% | 0.936 |
| test | 6,596 | 470 | 0.3282 | 0.6931 | 0.1027 | 85.2% | 0.934 |
| heldout_evaluation | 1,369 | 100 | 0.3716 | 0.6931 | 0.1196 | 82.8% | 0.914 |

The constant comparison always predicts the training-label prevalence. Log loss and Brier are lower-is-better. All metrics above weight positions equally; positions from one game are correlated. Detailed phase, matchup and calibration diagnostics are in training.json.

Input is 52 active-player-relative checker/bar/off counts divided by 15. No dice, policy identity, turn number, future trajectory, or winner enters the input. Labels are 0/1 eventual outcomes for the player to move. Exact normalized input and game-ID overlap across partitions was checked.

The model estimates outcomes in completed heuristic-generated games. The pilot omitted unfinished attempts from binary training, and some policies rarely finished. Consequently this is a policy-mixture, completion-conditioned estimate, not an optimal-play winning probability. Prediction metrics alone do not establish playing strength.

ValueNet enumerates complete legal turns, takes an available immediate win, and otherwise maximizes 1 minus the network value of the next-player child. Terminal outcomes are handled exactly. The game rules and the historical nine-policy dataset vocabulary are unchanged.

Checkpoint SHA-256: ce494cb39081dac0fd4afababb4be9bed83d1fc6adcefbf0776d6bd60ba9e7e1

Pilot manifest SHA-256: 21340f92ac63c7b7a03d5dd3f68626945cda6b4a6104fc8676bc013d2102001b
