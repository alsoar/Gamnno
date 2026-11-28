"""Small NumPy value MLP for pre-roll, active-player win probabilities.

Inputs concatenate training.encode_state's 2x24 checker channels and four
bar/off values, then divide every count by 15. Dice and policy metadata are
excluded. The default architecture is 52 -> ReLU64 -> ReLU32 -> one logit.
loss_and_gradients returns mean binary cross-entropy plus half l2 times the
sum of squared weights. Biases are unregularized. Parameters and gradients
use float32, while loss reductions use float64.
"""
from pathlib import Path
from numbers import Real
import json
import os
import tempfile

import numpy as np

from training import encode_state


INPUT_SIZE = 52
INPUT_ENCODING = "active_counts_board2x24_aux4_div15-v1"
FORMAT_VERSION = 1


def feature_vector(state):
    encoded = encode_state(state)
    return np.concatenate((encoded.board.reshape(-1), encoded.aux)).astype(np.float32) / np.float32(15)


def encode_batch(states):
    rows = [feature_vector(state) for state in states]
    return np.stack(rows) if rows else np.empty((0, INPUT_SIZE), dtype=np.float32)


def _features(value):
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != INPUT_SIZE or not np.isfinite(array).all():
        raise ValueError("expected a finite feature matrix with shape (N, 52)")
    return array


def _sigmoid(logits):
    tail = np.exp(-np.abs(logits))
    return np.where(logits >= 0, 1 / (1 + tail), tail / (1 + tail))


def _number(value, name, *, minimum=0, strict=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or strict and value == minimum:
        raise ValueError(f"invalid {name}")
    return float(value)


def _metadata(value):
    if not isinstance(value, dict):
        raise ValueError("metadata must be a JSON object")
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("metadata must contain finite JSON values") from error


class ValueNetwork:
    def __init__(self, hidden=(64, 32), seed=20261128):
        self.hidden = tuple(hidden)
        if any(type(size) is not int or size < 1 for size in self.hidden):
            raise ValueError("hidden layer widths must be positive integers")
        sizes = (INPUT_SIZE,) + self.hidden + (1,)
        rng = np.random.default_rng(seed)
        self.params = {}
        for layer, (fan_in, fan_out) in enumerate(zip(sizes, sizes[1:])):
            scale = np.sqrt((2 if layer < len(self.hidden) else 1) / fan_in)
            self.params[f"W{layer}"] = (rng.standard_normal((fan_in, fan_out)) * scale).astype(np.float32)
            self.params[f"b{layer}"] = np.zeros(fan_out, dtype=np.float32)
        self.metadata = {}

    def _forward(self, X):
        activations, preactivations = [X], []
        # Some BLAS builds leave floating exception flags set after finite
        # matrix products. Validate every result explicitly instead of flags.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for layer in range(len(self.hidden) + 1):
                linear = activations[-1] @ self.params[f"W{layer}"] + self.params[f"b{layer}"]
                if not np.isfinite(linear).all():
                    raise ValueError("network activations became nonfinite")
                preactivations.append(linear)
                activations.append(np.maximum(linear, 0) if layer < len(self.hidden) else linear)
        return activations, preactivations

    def predict_logits(self, X):
        """Return raw logits for stable, exact binary-cross-entropy evaluation."""
        _, linear = self._forward(_features(X))
        return linear[-1][:, 0]

    def predict_features(self, X):
        return _sigmoid(self.predict_logits(X)).astype(np.float32)

    def predict_batch(self, states):
        return self.predict_features(encode_batch(states))

    def loss_and_gradients(self, X, y, l2=0):
        X = _features(X)
        y = np.asarray(y, dtype=np.float32)
        if not len(X) or y.shape != (len(X),) or not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
            raise ValueError("expected one target in [0, 1] per nonempty feature row")
        l2 = _number(l2, "l2")
        activations, linear = self._forward(X)
        logits = linear[-1][:, 0]
        precise = logits.astype(np.float64)
        loss = np.mean(np.logaddexp(0, precise) - y * precise)
        gradients = {}
        delta = ((_sigmoid(logits) - y) / np.float32(len(X)))[:, None]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for layer in reversed(range(len(self.hidden) + 1)):
                weight = self.params[f"W{layer}"]
                gradients[f"W{layer}"] = activations[layer].T @ delta + np.float32(l2) * weight
                gradients[f"b{layer}"] = delta.sum(axis=0)
                loss += .5 * l2 * np.square(weight.astype(np.float64)).sum()
                if layer:
                    delta = (delta @ weight.T) * (linear[layer - 1] > 0)
        if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in gradients.values()):
            raise ValueError("loss or gradients became nonfinite")
        return float(loss), gradients

    def train_batch(self, X, y, optimizer, l2=0):
        if optimizer.model is not self:
            raise ValueError("optimizer belongs to a different model")
        loss, gradients = self.loss_and_gradients(X, y, l2)
        optimizer.step(gradients)
        return loss

    def _validate_parameters(self):
        sizes = (INPUT_SIZE,) + self.hidden + (1,)
        expected = {name for i in range(len(sizes) - 1) for name in (f"W{i}", f"b{i}")}
        if set(self.params) != expected:
            raise ValueError("model parameter names do not match its architecture")
        for i, (source, target) in enumerate(zip(sizes, sizes[1:])):
            for name, shape in ((f"W{i}", (source, target)), (f"b{i}", (target,))):
                value = self.params[name]
                if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                    raise ValueError(f"invalid model parameter {name}")

    def save(self, path, metadata=None):
        """Atomically save arrays and JSON metadata, without Python object pickles."""
        self._validate_parameters()
        info = _metadata(self.metadata if metadata is None else metadata)
        arrays = dict(self.params, format_version=np.asarray(FORMAT_VERSION, dtype=np.int64),
                      input_encoding=np.asarray(INPUT_ENCODING), hidden=np.asarray(self.hidden, dtype=np.int64),
                      metadata=np.asarray(json.dumps(info, sort_keys=True, allow_nan=False)))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
                temporary = Path(file.name)
                np.savez_compressed(file, **arrays)
            os.replace(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        self.metadata = info
        return path

    @classmethod
    def load(cls, path):
        """Validate the complete NPZ schema before accepting a saved model."""
        try:
            with np.load(path, allow_pickle=False) as arrays:
                version = arrays["format_version"]
                encoding = arrays["input_encoding"]
                hidden = arrays["hidden"]
                metadata = arrays["metadata"]
                if version.shape != () or version.dtype.kind not in "iu" or int(version) != FORMAT_VERSION:
                    raise ValueError("unsupported model format version")
                if encoding.shape != () or encoding.dtype.kind != "U" or str(encoding) != INPUT_ENCODING:
                    raise ValueError("unsupported input encoding")
                if hidden.ndim != 1 or hidden.dtype.kind not in "iu":
                    raise ValueError("invalid hidden layer dimensions")
                if metadata.shape != () or metadata.dtype.kind != "U":
                    raise ValueError("invalid metadata encoding")
                model = cls(hidden=tuple(map(int, hidden)), seed=0)
                expected = set(model.params) | {"format_version", "input_encoding", "hidden", "metadata"}
                if set(arrays.files) != expected or len(arrays.files) != len(expected):
                    raise ValueError("unexpected or missing model arrays")
                model.params = {name: arrays[name].copy() for name in model.params}
                model.metadata = _metadata(json.loads(str(metadata)))
                model._validate_parameters()
                return model
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("invalid value network archive") from error


class Adam:
    """Adam with validated, simultaneous updates to one ValueNetwork's parameters."""
    def __init__(self, model, learning_rate=.001, beta1=.9, beta2=.999, epsilon=1e-8):
        self.model = model
        self.learning_rate = _number(learning_rate, "learning_rate", strict=True)
        self.beta1 = _number(beta1, "beta1")
        self.beta2 = _number(beta2, "beta2")
        if self.beta1 >= 1 or self.beta2 >= 1:
            raise ValueError("Adam beta values must be below one")
        self.epsilon = _number(epsilon, "epsilon", strict=True)
        self.steps = 0
        self.first = {name: np.zeros_like(value) for name, value in model.params.items()}
        self.second = {name: np.zeros_like(value) for name, value in model.params.items()}

    def step(self, gradients):
        if set(gradients) != set(self.model.params):
            raise ValueError("gradient names do not match model parameters")
        checked = {}
        for name, parameter in self.model.params.items():
            gradient = np.asarray(gradients[name], dtype=np.float32)
            if gradient.shape != parameter.shape or not np.isfinite(gradient).all():
                raise ValueError(f"invalid gradient {name}")
            checked[name] = gradient
        step = self.steps + 1
        first, second, updated = {}, {}, {}
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for name, gradient in checked.items():
                    first[name] = self.beta1 * self.first[name] + (1 - self.beta1) * gradient
                    second[name] = self.beta2 * self.second[name] + (1 - self.beta2) * gradient * gradient
                    estimate = first[name] / (1 - self.beta1 ** step)
                    variance = second[name] / (1 - self.beta2 ** step)
                    updated[name] = self.model.params[name] - self.learning_rate * estimate / (np.sqrt(variance) + self.epsilon)
        except FloatingPointError as error:
            raise ValueError("Adam update became nonfinite") from error
        if not all(np.isfinite(value).all() for value in updated.values()):
            raise ValueError("Adam update became nonfinite")
        for name, value in updated.items():
            self.model.params[name][...] = value
        self.first, self.second, self.steps = first, second, step
