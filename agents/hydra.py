"""Hydra policies for the existing magnno rules and historical Saboteur.

Lite first advances the rearmost checker, then outside-home count and distance.
Once eligible, it raises the minimum home-half buffer toward buffer_target (six
pips by default), then creates distinct immediate bear-off faces. Buffer at a
normalized home point p is p - 11, so entry at 12 has buffer one. Bar/outside
positions have no eligible buffer. Stack size never protects a checker source
from an opponent's backward action.

Search evaluates the real, unchanged Saboteur on all 21 unordered rolls for each
shortlisted child. The default shortlist contains four Lite-ranked distinct
children after minimum additional self-hit filtering. shortlist_size=None checks
all such children. Roll outcomes are exact for this one-response opponent model.
The following-turn threat score is a proxy based on direct one-die bear-offs. It
omits setup using both dice and is not an overall probability of winning.
Reply summaries use a per-agent least-recently-used cache of at most 1,024
children by default. Set response_cache_size=0 to disable it. A forced sole
safe child bypasses search; explaining it can still compute its response summary.
"""
from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple, Optional

import backgammon as game
import features
from rules import current_rule
from .policies import SaboteurAgent


# Integer multiplicities make aggregation exact until the final division by 36.
ROLLS = tuple(((first, second), 1 if first == second else 2)
              for first in range(1, 7) for second in range(first, 7))


@dataclass(frozen=True)
class HydraConfig:
    bar_penalty: float = 3
    buffer_target: int = 6
    shortlist_size: Optional[int] = 4
    response_cache_size: int = 1024

    def __post_init__(self):
        if (isinstance(self.bar_penalty, bool) or not isinstance(self.bar_penalty, (float, int))
                or not isfinite(self.bar_penalty) or self.bar_penalty < 0):
            raise ValueError("bar_penalty must be finite and nonnegative")
        if type(self.buffer_target) is not int or not 1 <= self.buffer_target <= 12:
            raise ValueError("buffer_target must be an integer from 1 to 12")
        if self.shortlist_size is not None and (type(self.shortlist_size) is not int or self.shortlist_size < 1):
            raise ValueError("shortlist_size must be positive or None for all children")
        if type(self.response_cache_size) is not int or self.response_cache_size < 0:
            raise ValueError("response_cache_size must be a nonnegative integer")


class PositionMetrics(NamedTuple):
    side: features.Side
    rearmost: int
    buffer: Optional[int]
    bearoff_faces: tuple

    @property
    def threat_probability_proxy(self):
        """Chance of rolling at least one currently direct winning face, ignoring setups."""
        return 1 - (1 - len(self.bearoff_faces) / 6) ** 2


def position_metrics(state, player, *, bar_penalty=3):
    """Measure an explicitly named color, regardless of whose turn the state stores."""
    side = features.side_features(state, player, bar_penalty=bar_penalty)
    points = state.board if player == game.WHITE else -state.board[::-1]
    rear = -1 if side.bar else next(p for p, n in enumerate(points) if n > 0)
    buffer = rear - 11 if side.eligible else None
    faces = ()
    if side.eligible and game.winner(state) is None:
        scratch = game._scratch(state)
        faces = tuple(die for die in range(1, 7)
                      if any(m.target == game.OFF for m in game._moves(scratch, player, die)))
    return PositionMetrics(side, rear, buffer, faces)


def _additional_hits(candidate, prefix_length):
    return sum(event.self_hit for event in candidate.events if event.step >= prefix_length)


class HydraLiteAgent:
    name = "hydra_lite"

    def __init__(self, config=None, seed=None):
        self.config = config if isinstance(config, HydraConfig) else HydraConfig(**(config or {}))

    def rank(self, candidate):
        actor = -int(candidate.turn.state.player)
        position = position_metrics(candidate.turn.state, actor, bar_penalty=self.config.bar_penalty)
        side = position.side
        if not side.eligible:
            return (0, position.rearmost, -side.outside_home_half, -side.distance_to_home_half,
                    -side.bar, side.forward_mobility, -side.leading_checker_distance,
                    -side.effective_vulnerability, candidate.forward_progress)
        return (1, min(position.buffer, self.config.buffer_target), len(position.bearoff_faces),
                -side.leading_checker_distance, side.forward_mobility, position.buffer,
                -side.effective_vulnerability, candidate.forward_progress)

    def _safe_candidates(self, state, dice, prefix):
        """One lowest-cost canonical path per child, then the global minimum cost."""
        children = {}
        candidates = features.iter_candidates(state, dice, prefix=prefix, prefer_win=True,
                                               bar_penalty=self.config.bar_penalty)
        for order, candidate in enumerate(candidates):
            if candidate.wins:
                return [candidate]
            key = game.state_key(candidate.turn.state)
            cost = _additional_hits(candidate, len(prefix))
            current = children.get(key)
            if current is None or cost < current[0]:
                children[key] = (cost, order, candidate)
        if not children:
            raise ValueError("there is no complete legal turn for this position and prefix")
        minimum = min(cost for cost, _, _ in children.values())
        return [candidate for cost, _, candidate in sorted(children.values(), key=lambda row: row[1])
                if cost == minimum]

    def choose_candidate(self, state, dice, rng=None, *, prefix=()):
        candidates = self._safe_candidates(state, dice, tuple(prefix))
        return candidates[0] if candidates[0].wins else max(candidates, key=self.rank)

    def choose_turn(self, state, dice, rng=None, *, prefix=()):
        return self.choose_candidate(state, dice, rng, prefix=prefix).turn

    def explain(self, state, turn):
        if game.winner(turn.state) == state.player:
            return "Bore off the winning checker."
        if not turn.moves:
            return "Passed because no complete legal turn could move a checker."
        p = position_metrics(turn.state, int(state.player), bar_penalty=self.config.bar_penalty)
        if not p.side.eligible:
            return (f"{p.side.outside_home_half} checkers remain outside the home half, "
                    f"requiring {p.side.distance_to_home_half} pips to enter. "
                    f"The rearmost checker is {'on the bar' if p.rearmost < 0 else f'at relative point {p.rearmost}' }.")
        return (f"All checkers are home with a minimum buffer of {p.buffer} pips. "
                f"{len(p.bearoff_faces)} distinct die faces can bear off immediately.")


class ReplyAssessment(NamedTuple):
    opponent_win_probability: float
    eligibility_revocation_probability: Optional[float]
    eligible_probability: float
    expected_capped_rearmost: float
    expected_outside: float
    expected_home_distance: float
    expected_buffer: float
    expected_threat_probability_proxy: float
    expected_forward_mobility: float
    expected_leading_distance: float


class HydraSearchAgent(HydraLiteAgent):
    name = "hydra_search"

    def __init__(self, config=None, seed=None):
        super().__init__(config, seed)
        self._opponent = SaboteurAgent()
        self._responses = OrderedDict()
        self._last = None

    def assess_replies(self, child):
        """Evaluate every unordered roll for the opponent who is to act in child."""
        if game.winner(child) is not None:
            raise ValueError("a terminal child has no opponent responses")
        cache_key = (current_rule(), game.state_key(child), self.config)
        if cache_key in self._responses:
            self._responses.move_to_end(cache_key)
            return self._responses[cache_key]
        actor = -int(child.player)
        was_eligible = features.side_features(child, actor).eligible
        totals = [0.] * 10
        for dice, weight in ROLLS:
            response = self._opponent.choose_turn(child, dice)
            p = position_metrics(response.state, actor, bar_penalty=self.config.bar_penalty)
            opponent_wins = bool(game.winner(response.state) == child.player)
            eligible = p.side.eligible
            # Losing branches contribute to the loss rate, with no remaining
            # eligibility survival, mobility or offensive threat credit.
            alive = not opponent_wins
            rear_progress = min(p.rearmost, 11 + self.config.buffer_target) if eligible else p.rearmost
            values = (opponent_wins, not eligible, eligible and alive, rear_progress if alive else 0,
                      p.side.outside_home_half if alive else 0, p.side.distance_to_home_half if alive else 0,
                      min(p.buffer, self.config.buffer_target) if eligible and alive else 0,
                      p.threat_probability_proxy if alive else 0,
                      p.side.forward_mobility if alive else 0, p.side.leading_checker_distance if alive else 0)
            for i, value in enumerate(values):
                totals[i] += weight * value
        mean = [float(value / 36) for value in totals]
        mean[1] = mean[1] if was_eligible else None
        assessment = ReplyAssessment(*mean)
        if self.config.response_cache_size:
            self._responses[cache_key] = assessment
            if len(self._responses) > self.config.response_cache_size:
                self._responses.popitem(last=False)
        return assessment

    @staticmethod
    def _reply_rank(assessment):
        # Opponent wins take precedence over every positional preference.
        # Eligibility survival compares eligible and ineligible children without
        # assigning an artificial q=0 to a child which was never eligible.
        return (-assessment.opponent_win_probability, assessment.eligible_probability,
                assessment.expected_capped_rearmost, -assessment.expected_outside,
                -assessment.expected_home_distance, assessment.expected_buffer,
                assessment.expected_threat_probability_proxy, assessment.expected_forward_mobility,
                -assessment.expected_leading_distance)

    def choose_candidate(self, state, dice, rng=None, *, prefix=()):
        self._last = None
        candidates = self._safe_candidates(state, dice, tuple(prefix))
        if candidates[0].wins or len(candidates) == 1:
            return candidates[0]
        ranked = sorted(candidates, key=self.rank, reverse=True)
        shortlist = ranked if self.config.shortlist_size is None else ranked[:self.config.shortlist_size]
        best = None
        for candidate in shortlist:
            assessment = self.assess_replies(candidate.turn.state)
            rank = self._reply_rank(assessment) + (self.rank(candidate),)
            if best is None or rank > best[0]:
                best = rank, candidate, assessment
        _, selected, assessment = best
        self._last = (current_rule(), game.state_key(state), selected.turn, assessment, len(shortlist), len(candidates))
        return selected

    def explain(self, state, turn):
        basic = super().explain(state, turn)
        if game.winner(turn.state) is not None or not turn.moves:
            return basic
        if self._last is not None and self._last[:3] == (current_rule(), game.state_key(state), turn):
            _, _, _, a, evaluated, available = self._last
            scope = f"Evaluated {evaluated} of {available} distinct minimum-self-hit children. "
        else:
            a = self.assess_replies(turn.state)
            scope = ""
        revocation = (f"Eligibility was revoked on {a.eligibility_revocation_probability:.1%} of weighted rolls. "
                      if a.eligibility_revocation_probability is not None else "")
        return (basic + " " + scope + "Across all 21 weighted Saboteur rolls, "
                f"the opponent won on {a.opponent_win_probability:.1%}. " + revocation +
                f"The following-turn direct-bear-off threat proxy was {a.expected_threat_probability_proxy:.1%}.")
