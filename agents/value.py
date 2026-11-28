"""One-ply value agent using probabilities learned from completed heuristic games."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import backgammon as game
import features
from heuristic import _legal_paths
from value_network import ValueNetwork


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models/pilot_value_v1/model.npz"


@dataclass(frozen=True)
class ValueConfig:
    model_path: str = str(DEFAULT_MODEL_PATH)
    bar_penalty: float = 3

    def __post_init__(self):
        if not isinstance(self.model_path, (str, Path)) or not str(self.model_path):
            raise ValueError("model_path must be a nonempty path")
        if (isinstance(self.bar_penalty, bool) or not isinstance(self.bar_penalty, (int, float))
                or not np.isfinite(self.bar_penalty) or self.bar_penalty < 0):
            raise ValueError("bar_penalty must be finite and nonnegative")


class ValueAgent:
    name = "value_net"

    def __init__(self, config=None, seed=None, *, model=None):
        self.config = config if isinstance(config, ValueConfig) else ValueConfig(**(config or {}))
        self.model = ValueNetwork.load(self.config.model_path) if model is None else model
        self._last = None

    @staticmethod
    def _children(state, dice, prefix):
        prefix = tuple(prefix)
        if not prefix:
            turns = game.legal_turns(state, dice)
            if not turns:
                raise ValueError("there is no complete legal turn for this position and prefix")
            actor = int(state.player)
            def canonical(turn):
                return tuple((m.checker != actor,
                              23-m.source if actor == game.BROWN and m.source < 24 else m.source,
                              23-m.target if actor == game.BROWN and m.target < 24 else m.target,
                              m.die) for m in turn.moves)
            return tuple(sorted(turns, key=canonical))
        # The existing path generator orders moves in actor-relative coordinates.
        # Preserve its first representative of each distinct complete afterstate.
        unique = {}
        for turn, _ in _legal_paths(state, dice, prefix, prefer_win=True):
            unique.setdefault(game.state_key(turn.state), turn)
        if not unique:
            raise ValueError("there is no complete legal turn for this position and prefix")
        return tuple(unique.values())

    def choose_turn(self, state, dice, rng=None, *, prefix=()):
        self._last = None
        turns = self._children(state, dice, prefix)
        for turn in turns:
            if game.winner(turn.state) == state.player:
                self._last = (game.state_key(state), turn, 1.)
                return turn
        opponent_probabilities = np.asarray(self.model.predict_batch([t.state for t in turns]))
        if (opponent_probabilities.shape != (len(turns),) or not np.isfinite(opponent_probabilities).all()
                or np.any((opponent_probabilities < 0) | (opponent_probabilities > 1))):
            raise ValueError("model must return one finite probability in [0, 1] for each child")
        # Every child has already switched the side to move, including a pass.
        # argmin preserves the first canonical path on exact prediction ties.
        index = int(np.argmin(opponent_probabilities))
        turn = turns[index]
        self._last = (game.state_key(state), turn, 1. - float(opponent_probabilities[index]))
        return turn

    def choose_candidate(self, state, dice, rng=None, *, prefix=()):
        turn = self.choose_turn(state, dice, rng, prefix=prefix)
        return features.evaluate_chosen(state, turn, bar_penalty=self.config.bar_penalty)

    def explain(self, state, turn):
        if game.winner(turn.state) == state.player:
            return "Bore off the winning checker."
        if self._last is not None and self._last[:2] == (game.state_key(state), turn):
            estimate = self._last[2]
        else:
            probability = np.asarray(self.model.predict_batch([turn.state]))
            if probability.shape != (1,) or not np.isfinite(probability).all() or not 0 <= probability[0] <= 1:
                raise ValueError("model must return a finite probability in [0, 1]")
            estimate = 1. - float(probability[0])
        action = "Passed because no checker could move. " if not turn.moves else ""
        return (action + f"Model estimate for this side after the turn: {estimate:.1%}. "
                "The estimate is learned from completed games played by the pilot's heuristic policies.")
