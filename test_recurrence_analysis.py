"""Observed recurrence, censoring, side symmetry, and portable archive regressions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import pyarrow as pa
import pyarrow.parquet as pq
import backgammon as game
from features import evaluate_chosen, side_features
from recurrence_analysis import Recurrence, _cohort, _outcome, analyze, analyze_trajectory, empirical_survival, progress_features
from synthetic_game import SamplingConfig, _Observer


class RecurrenceTests(unittest.TestCase):
    def test_forced_pass_returns_to_exact_state_after_two_plies(self):
        # Both bars have three checkers and all six entries are blocked.
        # This exercises legal steps from a full-count fixture, without
        # claiming its reachability under either evaluated policy.
        state = game.State([-2] * 6 + [0] * 12 + [2] * 6, 3, 3, game.WHITE)
        tracker, current = Recurrence(), state
        for number in range(1, 6):
            tracker.add(current, number)
            turns = game.legal_turns(current, (1, 6))
            self.assertEqual(len(turns), 1)
            self.assertEqual(turns[0].moves, ())
            current = game.apply_turn(current, (1, 6), ())
        result = tracker.result(current)
        self.assertEqual(result["distinct_states"], 2)
        self.assertEqual(result["repeat_visits"], 3)
        self.assertEqual(result["repeated_distinct_states"], 2)
        self.assertEqual(result["maximum_state_visits"], 3)
        self.assertEqual(result["first_repeat_turn"], 3)
        self.assertEqual(result["recurrence_gap_histogram"], {2: 3})
        self.assertEqual(result["most_visited_state"]["state_hex"], game.state_key(state).hex())
        self.assertEqual([s["plies_since_last_strict_progress"] for s in result["sides"]], [5, 5])
        self.assertEqual([s["eligible_turn_starts"] for s in result["sides"]], [0, 0])

    def test_progress_matches_shared_features_and_color_reflection(self):
        states = [game.starting_state(),
                  game.State([-2] * 6 + [0] * 12 + [2] * 6, 3, 3, game.WHITE),
                  game.State([-15] + [0] * 21 + [14, 0], 1, 0, game.BROWN),
                  game.State([-15] + [0] * 22 + [14], 0, 0, game.BROWN)]
        for state in states:
            measured = progress_features(game.state_key(state))
            for index, color in enumerate((game.WHITE, game.BROWN)):
                side = side_features(state, color)
                self.assertEqual(measured[index], (side.outside_home_half, side.distance_to_home_half,
                                                    side.leading_checker_distance, side.bar))
            reflected = game.State(-state.board[::-1], state.brown_bar, state.white_bar, -int(state.player))
            self.assertEqual(progress_features(game.state_key(reflected)), measured[::-1])

    def test_event_at_checkpoint_and_early_censoring(self):
        completed, censored = Counter({100: 2, 300: 1}), Counter({2000: 2})
        rows = {r["turn"]: r for r in empirical_survival(completed, censored)}
        self.assertEqual(rows[100]["completed_by_turn"], 2)
        self.assertEqual(rows[100]["survival_fraction"], 3 / 5)
        self.assertEqual(rows[100]["completion_fraction_after_turn_among_known_survivors"], 1 / 3)
        self.assertEqual(rows[500]["survival_fraction"], 2 / 5)
        self.assertEqual(rows[2000]["known_unfinished_through_turn"], 2)
        self.assertEqual(empirical_survival(completed, censored, (2001,)), [])
        unknown = empirical_survival(Counter({300: 1}), Counter({100: 1}), (250,))[0]
        self.assertIsNone(unknown["survival_fraction"])
        self.assertEqual((unknown["survival_lower_bound"], unknown["survival_upper_bound"]), (.5, 1))
        ended = empirical_survival(Counter({15: 2}), Counter(), (100, 500, 2001), horizon=2000)
        self.assertEqual([r["survival_fraction"] for r in ended], [0, 0])

    def test_pure_selection_and_outcome_orientation(self):
        entry = dict(white_agent="saboteur", brown_agent="sprinter",
                     white_meta=json.dumps(dict(kind="pure", base="saboteur")),
                     brown_meta=json.dumps(dict(kind="pure", base="sprinter")), winner=game.WHITE)
        self.assertEqual(_cohort(entry), ("saboteur_vs_sprinter", "saboteur", "sprinter"))
        self.assertEqual(_outcome(entry, "saboteur"), "win")
        self.assertEqual(_outcome(dict(entry, winner=game.BROWN), "saboteur"), "loss")
        self.assertEqual(_outcome(dict(entry, winner=None), "saboteur"), "unfinished")
        self.assertIsNone(_cohort(dict(entry, white_meta=json.dumps(dict(kind="game", base="saboteur")))))


class PortableTests(unittest.TestCase):
    @staticmethod
    def fixture():
        state, dice = game.starting_state(game.WHITE), (6, 1)
        turn = game.legal_turns(state, dice)[0]
        observer = _Observer(SamplingConfig(), 5, True)
        observer.opened(state)
        observer.chosen(1, state, dice, SimpleNamespace(selected_strategy="sprinter", explored=False),
                        evaluate_chosen(state, turn))
        blob = observer.compact_trajectory(1, None)
        entry = dict(game_id="fixture", slot_id="slot0", attempt=0, generation_seed=7,
                     white_agent="sprinter", brown_agent="sprinter",
                     white_meta=json.dumps(dict(kind="pure", base="sprinter")),
                     brown_meta=json.dumps(dict(kind="pure", base="sprinter")),
                     opener=game.WHITE, winner=None, turns=1, initial=game.state_key(state),
                     final=game.state_key(turn.state), policy_trace=bytes(observer.trace),
                     trajectory_file="trajectories/part-00000.bin", trajectory_offset=0,
                     trajectory_size=len(blob))
        return entry, blob

    def test_portable_analysis_is_deterministic_without_checkpoint(self):
        entry, blob = self.fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "games").mkdir()
            (root / "trajectories").mkdir()
            gamefile = root / "games/part-00000.parquet"
            binary = root / entry["trajectory_file"]
            pq.write_table(pa.Table.from_pylist([entry]), gamefile)
            binary.write_bytes(blob)
            manifest = dict(config=dict(plan=dict(max_turns=1),
                                        software=dict(rule_sha256="fixture", decision_sha256="fixture")),
                            checksums={str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
                                       for p in (gamefile, binary)})
            (root / "manifest.json").write_text(json.dumps(manifest))
            report = analyze(root)
            self.assertEqual(report, analyze(root))
            self.assertIsInstance(json.dumps(report, sort_keys=True, allow_nan=False), str)
            self.assertFalse((root / "checkpoints").exists())
            self.assertEqual(report["coverage"]["analyzed_turns"], 1)
            outcome = report["cohorts"]["all_attempts"]["sprinter_vs_sprinter"]["by_outcome"]["unfinished"]
            self.assertEqual(outcome["games"], 1)
            self.assertEqual(outcome["repeat_visits"], 0)
            self.assertEqual(outcome["turn_start_observations"], 1)
            missing = "games/part-00001.parquet"
            manifest["checksums"][missing] = "missing"
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "inventory"):
                analyze(root)
            del manifest["checksums"][missing]
            (root / "manifest.json").write_text(json.dumps(manifest))
            binary.write_bytes(blob + b"x")
            with self.assertRaisesRegex(ValueError, "checksum"):
                analyze(root)

    def test_catalog_terminal_and_policy_disagreements_fail(self):
        entry, blob = self.fixture()
        for changed in (dict(entry, winner=1), dict(entry, turns=2),
                        dict(entry, policy_trace=b""), dict(entry, white_agent="saboteur")):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                analyze_trajectory(changed, blob)


if __name__ == "__main__":
    unittest.main()
