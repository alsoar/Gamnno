"""Hydra entry points and compatibility with the historical nine-agent datasets."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from streamlit.testing.v1 import AppTest

import backgammon as game
from agents import AGENT_NAMES, PLAYABLE_AGENT_NAMES, REGISTRY, agent_label, create_agent
from history_store import HistoryStore
from history_tab import _game_label
from match import Match
from visualizer import _browser_move, _native_move, game_response


HISTORICAL = ("baseline", "sprinter", "fortress", "saboteur", "assassin",
              "blockader", "optimizer", "hoarder", "random")
HYDRAS = ("hydra_lite", "hydra_search")


class HydraIntegrationTests(unittest.TestCase):
    def test_factory_adds_playable_policies_without_reordering_dataset_ids(self):
        self.assertEqual(AGENT_NAMES,HISTORICAL)
        self.assertEqual(tuple(REGISTRY),HISTORICAL)
        self.assertEqual(PLAYABLE_AGENT_NAMES[:len(HISTORICAL+HYDRAS)],HISTORICAL+HYDRAS)
        for name in HYDRAS:
            agent = create_agent(name,config={"buffer_target":5,"shortlist_size":1},seed="reproducible")
            self.assertEqual((agent.name,agent.config.buffer_target,agent.config.shortlist_size),(name,5,1))
        with self.assertRaises(ValueError):
            create_agent("missing")
        opening = game_response("/api/new",{})
        self.assertEqual(opening["agents"],list(PLAYABLE_AGENT_NAMES))
        self.assertEqual(opening["agent_labels"]["hydra_search"],"HydraSearch")

    def test_browser_api_finishes_a_hydra_prefix_and_explains_the_result(self):
        points = [0]*24
        points[0],points[19],points[22] = -15,14,1
        state = game.State(points,0,0,game.WHITE)
        prefix = game.Move(game.WHITE,19,20,1)
        for name in HYDRAS:
            with self.subTest(name=name):
                result = game_response("/api/agent",{
                    "board":game.to_legacy(state),"player":0,"dice":[1,2],
                    "prefix":[_browser_move(prefix)],"agent":name,
                })
                moves = tuple(map(_native_move,result["moves"]))
                self.assertEqual(moves[:1],(prefix,))
                after = game.apply_turn(state,(1,2),moves)
                self.assertEqual(result["board"],game.to_legacy(after))
                self.assertEqual(game.winner(after),game.WHITE)
                self.assertTrue(result["explanation"])

    def test_streamlit_can_start_each_hydra_and_history_accepts_the_roles(self):
        app = AppTest.from_string("""
from play_tab import render_play
render_play(None)
""",default_timeout=8)
        app.session_state["play_match"] = Match.new(human_color=game.WHITE,seed=2095)
        app.run()
        for name in HYDRAS:
            with self.subTest(name=name), patch("match.randbits",return_value=2095):
                app.selectbox(key="play_opponent").select(name).run()
                app.button(key="play_new").click().run()
                self.assertFalse(list(app.exception))
                self.assertEqual(app.session_state["play_match"].agent.name,name)
                self.assertEqual(app.session_state["play_match"].state.player,game.WHITE)
                self.assertTrue(any(agent_label(name) in c.value for c in app.caption))
        self.assertTrue(any("may take longer" in c.value for c in app.caption))
        with TemporaryDirectory() as temp:
            store = HistoryStore(Path(temp)/"history.sqlite")
            record = store.load("baseline-2095")
            record.update(id=str(uuid4()),completed_at="2026-11-28T20:00:00Z",agent_framework=1)
            record["players"] = {"white":"hydra_lite","brown":"hydra_search"}
            self.assertTrue(store.save(record))
            reopened = HistoryStore(store.path)
            self.assertEqual(reopened.load(record["id"]),record)
            summary = next(s for s in reopened.list_games() if s["id"]==record["id"])
            self.assertIn("HydraLite vs HydraSearch",_game_label(summary))


if __name__ == "__main__":
    unittest.main()
