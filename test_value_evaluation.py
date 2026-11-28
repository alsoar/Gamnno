"""Evaluation integrity, censoring, paired uncertainty, and ValueNet integration."""

from concurrent.futures import Future
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import backgammon as game
from agents import AGENT_NAMES, PLAYABLE_AGENT_NAMES, REGISTRY, agent_label, create_agent
from history_store import HistoryStore
from match import Match
from value_network import ValueNetwork
import value_evaluation as evaluation


class InlinePool:
    """Test the coordinator and disk recovery without subprocess mocking."""
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, function, *args):
        future = Future()
        try:
            future.set_result(function(*args))
        except Exception as error:
            future.set_exception(error)
        return future


def baseline_named(name, config=None):
    baseline = create_agent("baseline")
    return SimpleNamespace(name=name, choose_candidate=baseline.choose_candidate)


class ValueEvaluationTests(unittest.TestCase):
    def test_schedule_pairs_colors_and_dice_with_independent_namespace(self):
        jobs = evaluation.schedule()
        self.assertEqual(len(jobs), 30)
        self.assertEqual(len({row["id"] for row in jobs}), 30)
        self.assertEqual(len({row["seed"] for row in jobs}), 15)
        for first, second in zip(jobs[::2], jobs[1::2]):
            self.assertEqual(first["seed"], second["seed"])
            self.assertEqual((first["value_color"], second["value_color"]), (game.WHITE, game.BROWN))
            self.assertEqual(first["max_turns"], 2000)
        self.assertEqual(evaluation.schedule(("hydra_search",)), jobs[20:])
        self.assertEqual(evaluation.schedule(tuple(reversed(evaluation.OPPONENTS)))[20:], jobs[:10])
        self.assertTrue(all(j["seed"] > 2**32 for j in jobs))
        with self.assertRaises(ValueError):
            evaluation.schedule(games=3)
        with self.assertRaises(ValueError):
            evaluation.schedule(("baseline", "baseline"))

    def test_censoring_and_pair_bootstrap_do_not_invent_independent_games(self):
        rows = []
        # Each pair contains one win and one non-win: its score is always 1/2.
        for pair in range(5):
            for color, outcome in ((game.WHITE, "win"), (game.BROWN, "unfinished")):
                rows.append(dict(opponent="baseline", pair=pair, value_color=color,
                                 outcome=outcome, turns=10 if outcome == "win" else 2000, seconds=1))
        result, = evaluation.summarize(rows)
        self.assertEqual((result["wins"], result["losses"], result["unfinished"]), (5, 0, 5))
        self.assertEqual(result["win_fraction_all_starts"], .5)
        self.assertEqual(result["win_fraction_completed"], 1)
        self.assertEqual(result["mean_turns_completed_only"], 10)
        interval = result["paired_win_fraction_interval"]
        self.assertEqual((interval["pairs"], interval["starts"], interval["lower"], interval["upper"]), (5, 10, .5, .5))
        short = evaluation.cluster_interval(rows[:3], seed=1)
        self.assertEqual((short["pairs"], short["starts"], short["estimate"], short["lower"]), (1, 2, .5, None))

    def test_observer_writes_opening_hundred_turn_checkpoint_and_actual_replay(self):
        with TemporaryDirectory() as temp:
            job = dict(evaluation.schedule(("baseline",), games=2)[0], run_id="test")
            observer = evaluation.ProgressObserver(job, Path(temp) / "progress.json")
            state = game.starting_state()
            observer.opened(state)
            candidate = SimpleNamespace(turn=game.legal_turns(state, (1, 2))[0])
            observer.chosen(99, state, (1, 2), None, candidate)
            self.assertEqual(json.loads(observer.path.read_text())["completed_turns"], 0)
            observer.chosen(100, state, (1, 2), None, candidate)
            self.assertEqual(json.loads(observer.path.read_text())["completed_turns"], 100)
            self.assertEqual(observer.turns, [])

            # Real baseline moves exercise _play, frame capture, and History validation.
            model = Path(temp) / "model.npz"
            model.write_bytes(b"test checkpoint")
            job.update(seed=2095, max_turns=2000)
            metadata = dict(model_sha256=evaluation._digest(model), source_sha256={},
                            hydra_config={}, record_replays=True)
            directories = evaluation._paths(Path(temp) / "run.json")
            with patch.object(evaluation, "create_agent", side_effect=baseline_named):
                record = evaluation.execute(job, metadata, model, directories)
            self.assertIsNotNone(record["winner"])
            replay = json.loads(gzip.decompress((directories["replays"] / record["replay_file"]).read_bytes()))
            self.assertEqual(len(replay["turns"]), record["turns"])
            store = HistoryStore(Path(temp) / "history.sqlite")
            self.assertTrue(store.save(replay))
            self.assertEqual(store.load(replay["id"])["players"], {"white": "value_net", "brown": "baseline"})
            progress = json.loads((directories["progress"] / (job["id"] + ".json")).read_text())
            self.assertEqual((progress["status"], progress["completed_turns"]), ("finished", record["turns"]))

    def test_resume_recovers_durable_results_and_rejects_changed_checkpoint(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "run.json"
            model = Path(temp) / "model.npz"
            model.write_bytes(b"checkpoint A")
            kwargs = dict(model_path=model, opponents=("baseline",), games=2, max_turns=2,
                          workers=1, out=out)
            with patch.object(evaluation, "SOURCES", ("agents/__init__.py",)), \
                 patch.object(evaluation, "create_agent", side_effect=baseline_named), \
                 patch.object(evaluation, "ProcessPoolExecutor", InlinePool):
                report = evaluation.run(**kwargs)
            self.assertEqual(report["matchups"][0]["unfinished"], 2)
            self.assertEqual(report["matchups"][0]["losses"], 0)
            # Emulate coordinator dying after a worker's durable write.
            report["games"] = report["games"][:1]
            evaluation.atomic_json(out, report)
            with patch.object(evaluation, "SOURCES", ("agents/__init__.py",)), \
                 patch.object(evaluation, "ProcessPoolExecutor") as pool:
                recovered = evaluation.run(**kwargs)
                pool.assert_not_called()
            self.assertEqual((recovered["status"], recovered["recorded_attempts"]), ("complete", 2))
            self.assertIn("agents/__init__.py", recovered["source_sha256"])
            model.write_bytes(b"checkpoint B")
            with patch.object(evaluation, "SOURCES", ("agents/__init__.py",)), self.assertRaisesRegex(ValueError, "different model"):
                evaluation.run(**kwargs)
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                evaluation._verify_frozen(recovered, model)

    def test_factory_preserves_historical_ids_and_loads_configured_value_model(self):
        historical = ("baseline", "sprinter", "fortress", "saboteur", "assassin", "blockader", "optimizer", "hoarder", "random")
        self.assertEqual((AGENT_NAMES, tuple(REGISTRY)), (historical, historical))
        self.assertEqual(PLAYABLE_AGENT_NAMES, historical + ("hydra_lite", "hydra_search", "value_net"))
        self.assertEqual(agent_label("value_net"), "ValueNet")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.npz"
            ValueNetwork(hidden=(4,), seed=1).save(path)
            agent = create_agent("value_net", {"model_path": str(path)}, seed=9)
            state = game.starting_state()
            turn = agent.choose_turn(state, (1, 2))
            self.assertEqual(game.apply_turn(state, (1, 2), turn.moves), turn.state)
            self.assertIn("completed", agent.explain(state, turn))

    def test_streamlit_offers_value_agent_and_keeps_current_game_on_load_failure(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_string("from play_tab import render_play\nrender_play(None)", default_timeout=8)
        app.session_state["play_match"] = Match.new(seed=2095)
        app.run()
        app.selectbox(key="play_opponent").select("value_net").run()
        self.assertTrue(any("completed heuristic games" in caption.value for caption in app.caption))
        with patch("agents.value.ValueNetwork.load", return_value=ValueNetwork(hidden=(4,), seed=1)), \
             patch("match.randbits", return_value=2095):
            app.button(key="play_new").click().run()
        self.assertFalse(list(app.exception))
        self.assertEqual(app.session_state["play_match"].agent.name, "value_net")
        match_id = app.session_state["play_match"].id
        with patch("agents.value.ValueNetwork.load", side_effect=FileNotFoundError("missing checkpoint")):
            app.button(key="play_new").click().run()
        self.assertFalse(list(app.exception))
        self.assertEqual(app.session_state["play_match"].id, match_id)
        self.assertTrue(any("missing checkpoint" in error.value for error in app.error))


if __name__ == "__main__":
    unittest.main()
