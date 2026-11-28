"""Hydra decisions through the real engine and weighted, actual Saboteur responses."""
from collections import defaultdict
from dataclasses import replace
from random import Random
import unittest
from unittest.mock import patch

import backgammon as game
import features
from agents.hydra import HydraConfig, HydraLiteAgent, HydraSearchAgent, ROLLS, position_metrics
from agents.policies import SaboteurAgent


def position(stacks, white_bar=0, brown_bar=0, player=game.WHITE):
    return game.State([stacks.get(i, 0) for i in range(24)], white_bar, brown_bar, player)


def mirrored(state):
    return game.State(-state.board[::-1], state.brown_bar, state.white_bar, -state.player)


def mirror_move(m):
    return game.Move(-m.checker, 23 - m.source if m.source < 24 else m.source,
                     23 - m.target if m.target < 24 else m.target, m.die)


class HydraTests(unittest.TestCase):
    def agents(self):
        return HydraLiteAgent(), HydraSearchAgent({"shortlist_size": 2})

    def assert_legal(self, state, dice, candidate):
        self.assertEqual(game.apply_turn(state, dice, candidate.turn.moves), candidate.turn.state)
        self.assertEqual(candidate, features.evaluate_chosen(state, candidate.turn))

    def test_bar_home_buffer_and_direct_face_geometry(self):
        fixtures = [(position({11: 1, 18: 14, 0: -15}), 11, None, ()),
                    (position({18: 14, 0: -15}, white_bar=1), -1, None, ()),
                    (position({12: 1, 18: 14, 0: -15}), 12, 1, (6,)),
                    (position({21: 15, 0: -15}), 21, 10, (3, 4, 5, 6))]
        for state, rear, buffer, faces in fixtures:
            p = position_metrics(state, game.WHITE)
            self.assertEqual((p.rearmost, p.buffer, p.bearoff_faces), (rear, buffer, faces))
            self.assertEqual(p, position_metrics(mirrored(state), game.BROWN))
            self.assertAlmostEqual(p.threat_probability_proxy, 1 - (1 - len(faces) / 6) ** 2)

    def test_lite_advances_rearmost_before_other_stragglers(self):
        state = position({2: 1, 5: 1, 13: 13, 0: -15})
        chosen = HydraLiteAgent().choose_candidate(state, (1, 2))
        self.assert_legal(state, (1, 2), chosen)
        self.assertEqual(position_metrics(chosen.turn.state, game.WHITE).rearmost, 5)
        self.assertEqual(chosen.self_captures, 0)

    def test_lite_builds_minimum_buffer_then_distinct_bearoff_faces(self):
        state = position({12: 1, 16: 14, 23: -15})
        chosen = HydraLiteAgent().choose_candidate(state, (1, 2))
        self.assert_legal(state, (1, 2), chosen)
        self.assertEqual(position_metrics(chosen.turn.state, game.WHITE).buffer, 4)
        threat = position({17: 1, 18: 13, 19: 1, 0: -15})
        agent = HydraLiteAgent()
        chosen = agent.choose_candidate(threat, (1, 2))
        options = agent._safe_candidates(threat, (1, 2), ())
        self.assertFalse(chosen.wins)
        self.assertGreater(len(options), 1)
        self.assertEqual(len(position_metrics(chosen.turn.state, game.WHITE).bearoff_faces),
                         max(len(position_metrics(c.turn.state, game.WHITE).bearoff_faces) for c in options))
        self.assert_legal(threat, (1, 2), chosen)

    def test_immediate_wins_and_terminal_input_skip_response_search(self):
        state = position({20: 14, 23: 1, 0: -15})
        first = next(c for c in features.iter_candidates(state, (1, 2)) if c.wins)
        for agent in self.agents():
            with self.subTest(agent=agent.name), patch.object(SaboteurAgent, "choose_turn", side_effect=AssertionError("unneeded response")):
                chosen = agent.choose_candidate(state, (1, 2))
                self.assertEqual(chosen, first)
                self.assert_legal(state, (1, 2), chosen)
                self.assertIn("winning", agent.explain(state, chosen.turn))
                with self.assertRaises(ValueError):
                    agent.choose_turn(chosen.turn.state, (1, 2))

    def test_pass_and_forced_self_hit_skip_unneeded_response_search(self):
        blocked = position({0: -7, 1: -8, 22: 14}, white_bar=1)
        forced = position({9: 2, 15: 9, 19: 2, 23: 1, 4: -2, 5: -1, 10: -2,
                           14: -2, 18: -1, 20: -7}, white_bar=1)
        for agent in self.agents():
            with patch.object(SaboteurAgent, "choose_turn", side_effect=AssertionError("forced decision")):
                passed = agent.choose_candidate(blocked, (1, 2))
                chosen = agent.choose_candidate(forced, (5, 6))
            self.assertEqual(passed.turn.moves, ())
            self.assertEqual(passed.turn.state.player, game.BROWN)
            self.assert_legal(blocked, (1, 2), passed)
            self.assert_legal(forced, (5, 6), chosen)
            self.assertEqual(chosen.self_captures, 1)
            self.assertIn("Passed", agent.explain(blocked, passed.turn))

    def test_safe_dedup_keeps_minimum_hits_and_one_path_per_state(self):
        state = position({10: 14, 12: 1, 9: -8, 3: -1, 14: -6})
        paths = list(features.iter_candidates(state, (3, 4)))
        per_child = defaultdict(list)
        for c in paths:
            per_child[game.state_key(c.turn.state)].append(c)
        self.assertGreater(len(paths), len(per_child))
        minimum = min(c.self_captures for c in paths)
        self.assertTrue(any(c.self_captures > minimum for c in paths))
        expected = {key for key, cs in per_child.items() if min(c.self_captures for c in cs) == minimum}
        for agent in self.agents():
            options = agent._safe_candidates(state, (3, 4), ())
            self.assertEqual(len({c.turn.state for c in options}), len(options))
            self.assertEqual({game.state_key(c.turn.state) for c in options}, expected)
            for c in options:
                self.assertEqual(c.self_captures, minimum)
                self.assert_legal(state, (3, 4), c)
            self.assertEqual(agent.choose_candidate(state, (3, 4)).self_captures, minimum)

    def test_committed_prefix_hit_never_licenses_an_extra_avoidable_hit(self):
        state = position({9: 1, 11: 1, 16: 13, 2: -1, 6: -3, 8: -3}, brown_bar=8)
        dice = (3, 3)
        prefix = (game.Move(-1, 6, 9, 3), game.Move(1, game.BAR, 2, 3))
        self.assertEqual({c.self_captures for c in features.iter_candidates(state, dice, prefix=prefix)}, {1, 2})
        for agent in self.agents():
            chosen = agent.choose_candidate(state, dice, prefix=prefix)
            self.assertEqual(chosen.turn.moves[:2], prefix)
            self.assertEqual(chosen.self_captures, 1)
            self.assert_legal(state, dice, chosen)
            self.assertEqual(agent.choose_turn(state, dice, prefix=chosen.turn.moves), chosen.turn)
            with self.assertRaises(ValueError):
                agent.choose_turn(state, dice, prefix=(game.Move(game.WHITE, 0, 3, 3),))

    def test_mirror_die_order_rng_independence_and_immutability(self):
        state = position({10: 14, 12: 1, 9: -8, 3: -1, 14: -6})
        before = game.state_key(state)
        for agent in self.agents():
            left = agent.choose_turn(state, (3, 4), rng=Random(1))
            self.assertEqual(left, agent.choose_turn(state, (4, 3), rng=Random(2)))
            right = agent.choose_turn(mirrored(state), (3, 4))
            self.assertEqual(right.moves, tuple(mirror_move(m) for m in left.moves))
            self.assertEqual(right.state, mirrored(left.state))
            self.assertEqual(game.state_key(state), before)
            self.assertFalse(state.board.flags.writeable)
            self.assertTrue(agent.explain(state, left))

    def test_configuration_rejects_invalid_limits(self):
        for config in ({"shortlist_size": 0}, {"shortlist_size": True}, {"buffer_target": 0},
                       {"buffer_target": 13}, {"bar_penalty": float("nan")},
                       {"response_cache_size": -1}, {"response_cache_size": True}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                HydraConfig(**config)
        self.assertIsNone(HydraConfig(shortlist_size=None).shortlist_size)


class SearchTests(unittest.TestCase):
    def test_exact_roll_weights_and_real_saboteur_revocation_of_stack(self):
        self.assertEqual(len(ROLLS), 21)
        self.assertEqual(sum(w for _, w in ROLLS), 36)
        self.assertEqual({roll for roll, _ in ROLLS}, {(i, j) for i in range(1, 7) for j in range(i, 7)})
        self.assertTrue(all(w == (1 if a == b else 2) for (a, b), w in ROLLS))
        child = position({18: 15, 23: -15}, player=game.BROWN)
        search = HydraSearchAgent({"response_cache_size": 0})
        with patch.object(search._opponent, "choose_turn", wraps=search._opponent.choose_turn) as choose:
            assessment = search.assess_replies(child)
        self.assertEqual([call.args[1] for call in choose.call_args_list], [roll for roll, _ in ROLLS])
        # From18, crossing home boundary needs total backward pips >6. Nine
        # unequal rolls and doubles2..6 suffice, so the exact mass is (18+5)/36.
        self.assertEqual(assessment.eligibility_revocation_probability, 23 / 36)
        self.assertEqual(assessment.eligible_probability, 13 / 36)
        self.assertEqual(assessment.opponent_win_probability, 0)
        direct = position({12: 15, 23: -15}, player=game.BROWN)
        self.assertEqual(search.assess_replies(direct).eligibility_revocation_probability, 1)
        self.assertEqual(assessment, search.assess_replies(mirrored(child)))
        with self.assertRaises(ValueError):
            search.assess_replies(position({18: 14, 23: -15}, player=game.BROWN))

    def test_ineligible_has_no_q_and_terminal_losses_get_no_survival_credit(self):
        search = HydraSearchAgent()
        outside = position({11: 1, 18: 14, 23: -15}, player=game.BROWN)
        self.assertIsNone(search.assess_replies(outside).eligibility_revocation_probability)
        lost = search.assess_replies(position({18: 15, 0: -15}, player=game.BROWN))
        self.assertEqual(lost.opponent_win_probability, 1)
        self.assertEqual(lost.eligibility_revocation_probability, 0)
        self.assertEqual(lost.eligible_probability, 0)
        self.assertEqual(lost.expected_threat_probability_proxy, 0)
        self.assertEqual(lost.expected_forward_mobility, 0)

    def test_exact_all_child_option_and_documented_shortlist(self):
        state = position({12: 1, 16: 14, 23: -15})
        search = HydraSearchAgent({"shortlist_size": None})
        safe = search._safe_candidates(state, (1, 2), ())
        self.assertGreater(len(safe), 2)
        with patch.object(search, "assess_replies", wraps=search.assess_replies) as assess:
            chosen = search.choose_candidate(state, (1, 2))
        self.assertEqual(assess.call_count, len(safe))
        self.assertEqual(len({game.state_key(c.args[0]) for c in assess.call_args_list}), len(safe))
        ranks = [search._reply_rank(search.assess_replies(c.turn.state)) + (search.rank(c),) for c in safe]
        self.assertEqual(search._reply_rank(search.assess_replies(chosen.turn.state)) + (search.rank(chosen),), max(ranks))
        self.assertEqual(game.apply_turn(state, (1, 2), chosen.turn.moves), chosen.turn.state)
        explanation = search.explain(state, chosen.turn)
        self.assertIn("21 weighted Saboteur rolls", explanation)
        self.assertIn("proxy", explanation)
        limited = HydraSearchAgent({"shortlist_size": 2})
        with patch.object(limited, "assess_replies", wraps=limited.assess_replies) as assess:
            limited.choose_turn(state, (1, 2))
        self.assertEqual(assess.call_count, 2)

    def test_opponent_loss_precedes_geometric_gains_and_rearmost_is_capped(self):
        search = HydraSearchAgent()
        base = search.assess_replies(position({18: 15, 23: -15}, player=game.BROWN))
        dangerous = base._replace(opponent_win_probability=1 / 36, eligible_probability=1,
                                 expected_capped_rearmost=23, expected_buffer=12,
                                 expected_threat_probability_proxy=1, expected_forward_mobility=1)
        self.assertGreater(search._reply_rank(base), search._reply_rank(dangerous))
        self.assertLessEqual(base.expected_capped_rearmost, 11 + search.config.buffer_target)

    def test_cache_is_per_agent_bounded_and_config_aware(self):
        one = position({18: 15, 23: -15}, player=game.BROWN)
        two = position({17: 15, 23: -15}, player=game.BROWN)
        agent = HydraSearchAgent({"response_cache_size": 1})
        with patch.object(agent._opponent, "choose_turn", wraps=agent._opponent.choose_turn) as choose:
            first = agent.assess_replies(one)
            self.assertEqual(agent.assess_replies(one), first)
            self.assertEqual(choose.call_count, 21)
            agent.assess_replies(two)
            self.assertEqual(len(agent._responses), 1)
            self.assertEqual(agent.assess_replies(one), first)
            self.assertEqual(choose.call_count, 63)
            agent.config = replace(agent.config, buffer_target=2)
            agent.assess_replies(one)
            self.assertEqual(choose.call_count, 84)
        self.assertEqual(len(HydraSearchAgent()._responses), 0)


if __name__ == "__main__":
    unittest.main()
