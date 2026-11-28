"""Train a small pre-roll value network using the pilot's existing game splits."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from value_data import audit_splits, load_split
from value_network import Adam, INPUT_ENCODING, ValueNetwork


HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class TrainConfig:
    hidden: tuple = (64, 32)
    epochs: int = 150
    batch_size: int = 256
    patience: int = 15
    learning_rate: float = 0.001
    l2: float = 0.0001
    min_delta: float = 0.00001
    seed: int = 20261129

    def __post_init__(self):
        for name in ("epochs", "batch_size", "patience"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("learning_rate", "l2", "min_delta"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0:
            raise ValueError("learning_rate must be positive")


def binary_metrics(target, probability, *, logits=None):
    """Position-level diagnostics; no independence assumption or inferred CI."""
    y, p = np.asarray(target, dtype=np.float64), np.asarray(probability, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("expected equally sized nonempty target/probability vectors")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid binary labels or probabilities")
    if logits is not None and (np.asarray(logits).shape != y.shape or not np.isfinite(logits).all()):
        raise ValueError("expected one finite logit per target")
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    # Mann-Whitney AUC with average ranks for tied predictions.
    order = np.argsort(p, kind="stable")
    sorted_p = p[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_p)) + 1]
    stops = np.r_[starts[1:], len(p)]
    ranks = np.empty(len(p), dtype=np.float64)
    for start, stop in zip(starts, stops):
        ranks[order[start:stop]] = (start + 1 + stop) / 2
    positive = int(y.sum())
    negative = len(y) - positive
    auc = float((ranks[y == 1].sum() - positive * (positive + 1) / 2) / (positive * negative)) if positive and negative else None
    calibration = []
    bins = np.minimum((p * 10).astype(int), 9)
    ece = 0.
    for i in range(10):
        mask = bins == i
        n = int(mask.sum())
        predicted, observed = (float(p[mask].mean()), float(y[mask].mean())) if n else (None, None)
        if n:
            ece += n / len(y) * abs(predicted - observed)
        calibration.append(dict(lower=i / 10, upper=(i + 1) / 10, count=n,
                                mean_prediction=predicted, observed_win_fraction=observed))
    return dict(positions=len(y), win_fraction=float(y.mean()), mean_prediction=float(p.mean()),
                log_loss=(logit_log_loss(y, logits) if logits is not None else
                          float(-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)).mean())),
                brier=float(np.mean((p - y) ** 2)), accuracy=float(np.mean((p >= .5) == y)),
                auc=auc, expected_calibration_error=float(ece), calibration=calibration)


def logit_log_loss(target, logits):
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    return float(np.mean(np.logaddexp(0, z) - y * z))


def evaluate_split(model, data, train_prevalence):
    prediction = model.predict_features(data.x)
    logits = model.predict_logits(data.x)
    result = dict(model=binary_metrics(data.y, prediction, logits=logits),
                  constant_train_prevalence=binary_metrics(data.y, np.full(len(data.y), train_prevalence)),
                  games=len(set(data.game_ids)))
    for field in ("phases", "categories"):
        values = getattr(data, field)
        result["by_" + field] = {str(int(key)): binary_metrics(data.y[values == key], prediction[values == key],
                                                            logits=logits[values == key])
                                for key in np.unique(values)}
    pairs = np.array([f"{min(a, b)}:{max(a, b)}" for a, b in zip(data.white_agents, data.brown_agents)])
    result["by_agent_pair"] = {str(key): binary_metrics(data.y[pairs == key], prediction[pairs == key],
                                                      logits=logits[pairs == key])
                               for key in np.unique(pairs)}
    return result


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def fit(train, validation, config, *, checkpoint=None, metadata=None, progress=None):
    """Only train and validation objects enter model fitting or early stopping."""
    if not len(train.y) or not len(validation.y):
        raise ValueError("training and validation splits must be nonempty")
    model = ValueNetwork(hidden=tuple(config.hidden), seed=config.seed)
    optimizer = Adam(model, learning_rate=config.learning_rate)
    rng = np.random.default_rng(config.seed + 1)
    history, best_params = [], None
    best_loss, best_epoch, patience_reference, stale = float("inf"), 0, float("inf"), 0
    started = perf_counter()
    for epoch in range(1, config.epochs + 1):
        shuffled = rng.permutation(len(train.y))
        for start in range(0, len(shuffled), config.batch_size):
            rows = shuffled[start:start + config.batch_size]
            loss, gradients = model.loss_and_gradients(train.x[rows], train.y[rows], l2=config.l2)
            if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in gradients.values()):
                raise FloatingPointError("nonfinite training loss or gradient")
            optimizer.step(gradients)
        train_logits = model.predict_logits(train.x)
        validation_logits = model.predict_logits(validation.x)
        row = dict(epoch=epoch, train_log_loss=logit_log_loss(train.y, train_logits),
                   validation_log_loss=logit_log_loss(validation.y, validation_logits),
                   validation_accuracy=float(np.mean((validation_logits >= 0) == validation.y)),
                   elapsed_seconds=perf_counter() - started)
        history.append(row)
        # Select the literal minimum validation BCE. min_delta only governs patience.
        if row["validation_log_loss"] < best_loss:
            best_loss, best_epoch = row["validation_log_loss"], epoch
            best_params = {key: value.copy() for key, value in model.params.items()}
            if checkpoint is not None:
                model.save(checkpoint, metadata=dict(metadata or {}, selected_epoch=epoch,
                                                     validation_log_loss=best_loss))
        if row["validation_log_loss"] < patience_reference - config.min_delta:
            patience_reference, stale = row["validation_log_loss"], 0
        else:
            stale += 1
        if progress:
            progress(row)
        if stale >= config.patience:
            break
    for key, value in best_params.items():
        model.params[key][...] = value
    model.metadata = dict(metadata or {}, selected_epoch=best_epoch, validation_log_loss=best_loss)
    if checkpoint is not None:
        model.save(checkpoint, metadata=model.metadata)
    return model, dict(selected_epoch=best_epoch, epochs_run=len(history),
                       stop_reason="validation_patience" if stale >= config.patience else "epoch_budget",
                       training_seconds=perf_counter() - started, history=history)


def markdown(report):
    lines = ["# Pilot value network", "",
             f"A {report['architecture']} neural network with {report['parameters']:,} parameters was trained "
             "on the pilot's existing training partition. The selected checkpoint minimizes validation log loss. "
             "Neither test nor held-out evaluation results were available to model selection.", "",
             f"Selected epoch: **{report['fit']['selected_epoch']}** of {report['fit']['epochs_run']} run. "
             f"Training time: {report['fit']['training_seconds']:.1f} seconds.", "",
             "| Split | Positions | Games | Log loss | Constant log loss | Brier | Accuracy | AUC |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split, values in report["evaluation"].items():
        score, constant = values["model"], values["constant_train_prevalence"]
        auc = f"{score['auc']:.3f}" if score["auc"] is not None else "—"
        lines.append(f"| {split} | {score['positions']:,} | {values['games']:,} | {score['log_loss']:.4f} | "
                     f"{constant['log_loss']:.4f} | {score['brier']:.4f} | {score['accuracy']:.1%} | {auc} |")
    lines.extend(["", "The constant comparison always predicts the training-label prevalence. "
                  "Log loss and Brier are lower-is-better. All metrics above weight positions equally; "
                  "positions from one game are correlated. Detailed phase, matchup and calibration diagnostics are in training.json.", "",
                  "Input is 52 active-player-relative checker/bar/off counts divided by 15. "
                  "No dice, policy identity, turn number, future trajectory, or winner enters the input. "
                  "Labels are 0/1 eventual outcomes for the player to move. Exact normalized input and "
                  "game-ID overlap across partitions was checked.", "",
                  "The model estimates outcomes in completed heuristic-generated games. The pilot omitted "
                  "unfinished attempts from binary training, and some policies rarely finished. Consequently "
                  "this is a policy-mixture, completion-conditioned estimate, not an optimal-play winning probability. "
                  "Prediction metrics alone do not establish playing strength.", "",
                  "ValueNet enumerates complete legal turns, takes an available immediate win, and otherwise "
                  "maximizes 1 minus the network value of the next-player child. Terminal outcomes are handled exactly. "
                  "The game rules and the historical nine-policy dataset vocabulary are unchanged.", "",
                  f"Checkpoint SHA-256: {report['checkpoint_sha256']}", "",
                  f"Pilot manifest SHA-256: {report['dataset_manifest_sha256']}", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/synthetic_v1/pilot"))
    parser.add_argument("--out", type=Path, default=Path("models/pilot_value_v1"))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    config = TrainConfig(epochs=args.epochs, patience=args.patience, seed=args.seed)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("output directory is not empty; choose a new --out to preserve existing checkpoints")
    args.out.mkdir(parents=True, exist_ok=True)
    train, validation = load_split(args.dataset, "train"), load_split(args.dataset, "validation")
    splits = dict(train=train, validation=validation)
    audit_splits(splits)
    source_files = ("train_value.py", "value_network.py", "value_data.py", "synthetic_store.py",
                    "training.py", "game_state.py", "backgammon.py", "rules.py", "limited_rules.py")
    metadata = dict(training_config=asdict(config), input=INPUT_ENCODING, target="player_to_move_win_0_or_1",
                    dataset_manifest_sha256=sha256((args.dataset / "manifest.json").read_bytes()).hexdigest(),
                    training_positions=len(train.y), validation_positions=len(validation.y),
                    source_sha256={p: sha256((HERE / p).read_bytes()).hexdigest() for p in source_files},
                    python=platform.python_version(), numpy=np.__version__,
                    selection_metric="Mean binary cross-entropy from stable logits, without regularization",
                    target_scope="Completed heuristic-policy pilot games; not optimal-play value.")
    checkpoint = args.out / "model.npz"
    print(f"Training on {len(train.y):,} positions; validation {len(validation.y):,}.", flush=True)
    def progress(row):
        write_json(args.out / "progress.json", row)
        print(f"Epoch {row['epoch']}: train {row['train_log_loss']:.5f}, "
              f"validation {row['validation_log_loss']:.5f}", flush=True)
    model, fitted = fit(train, validation, config, checkpoint=checkpoint, metadata=metadata, progress=progress)
    fixed_hash = sha256(checkpoint.read_bytes()).hexdigest()
    print(f"Checkpoint fixed at epoch {fitted['selected_epoch']}; evaluating untouched partitions.", flush=True)
    # Evaluation partitions are first opened after checkpoint selection and saving.
    splits.update(test=load_split(args.dataset, "test"), heldout_evaluation=load_split(args.dataset, "heldout_evaluation"))
    audit = audit_splits(splits)
    evaluations = {name: evaluate_split(model, data, float(train.y.mean())) for name, data in splits.items()}
    assert sha256(checkpoint.read_bytes()).hexdigest() == fixed_hash
    report = dict(metadata, architecture="52–64–32–1 (ReLU hidden layers, sigmoid output)",
                  parameters=sum(p.size for p in model.params.values()), fit=fitted,
                  checkpoint_sha256=fixed_hash, split_audit=audit, evaluation=evaluations,
                  codebook=json.loads((args.dataset / "agent_metadata.json").read_text()))
    write_json(args.out / "training.json", report)
    (args.out / "REPORT.md").write_text(markdown(report))
    print(f"Saved model and training report to {args.out}.", flush=True)


if __name__ == "__main__":
    main()
