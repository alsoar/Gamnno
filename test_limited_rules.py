"""Independent sequence oracle and focused regressions for backward_cap_v2."""
from contextvars import copy_context
from itertools import combinations_with_replacement
from random import Random
import unittest
from unittest.mock import patch

import backgammon as game
from heuristic import _legal_paths
from rules import current_rule, use_rules


def position(points, bars=(0, 0), player=game.WHITE):
    return game.State([points.get(i, 0) for i in range(24)], *bars, player)


def mirror(state):
    return game.State(-state.board[::-1], state.brown_bar, state.white_bar, -int(state.player))


def mirror_move(move):
    return game.Move(-move.checker, 23 - move.source if move.source < 24 else move.source,
                     23 - move.target if move.target < 24 else move.target, move.die)


def independent_steps(board, bars, player, die):
    """Single checker rules, with copied Python lists and no engine move helpers."""
    own = 0 if player == game.WHITE else 1
    if bars[own]:
        target = die - 1 if player == game.WHITE else 24 - die
        if board[target] * player >= -1:
            yield _independent_step(board, bars, game.Move(player, game.BAR, target, die))
        return
    own_points = [point for point, count in enumerate(board) if count * player > 0]
    eligible = bool(own_points) and all(point >= 12 if player == 1 else point <= 11 for point in own_points)
    farthest = min(own_points) if player == 1 else max(own_points)
    for source, count in enumerate(board):
        if not count:
            continue
        checker = 1 if count > 0 else -1
        target = source + player * die
        if 0 <= target < 24:
            if board[target] * checker >= -1:
                yield _independent_step(board, bars, game.Move(checker, source, target, die))
        elif checker == player and eligible:
            exact = target == (24 if player == 1 else -1)
            if exact or source == farthest:
                yield _independent_step(board, bars, game.Move(checker, source, game.OFF, die))


def _independent_step(board, bars, move):
    after, jailed = list(board), list(bars)
    color = 0 if move.checker == game.WHITE else 1
    if move.source == game.BAR:
        jailed[color] -= 1
    else:
        after[move.source] -= move.checker
    if move.target != game.OFF:
        if after[move.target] == -move.checker:
            after[move.target] = 0
            jailed[1 - color] += 1
        after[move.target] += move.checker
    return move, after, jailed


def oracle_paths(state, dice):
    """Enumerate all prefixes first, then apply the independent whole-turn rule."""
    if game.winner(state) is not None:
        return ()
    player = int(state.player)
    budget = (dice[0],) * 4 if dice[0] == dice[1] else tuple(dice)
    limit = 2 if len(budget) == 4 else 1
    paths = []

    def visit(board, bars, remaining, moves, backwards):
        paths.append((moves, board, bars))
        if not remaining or (moves and moves[-1].target == game.OFF):
            return
        for die in set(remaining):
            rest = list(remaining)
            rest.remove(die)
            for move, after, jailed in independent_steps(board, bars, player, die):
                used = backwards + (move.checker != player)
                if used <= limit:
                    visit(after, jailed, tuple(rest), moves + (move,), used)

    visit(state.board.tolist(), [int(state.white_bar), int(state.brown_bar)], budget, (), 0)
    own = [item for item in paths if any(m.checker == player for m in item[0])]
    rank = lambda item: (len(item[0]), item[0][0].die if len(item[0]) == 1 else 0)
    if own:
        best = max(map(rank, own))
        chosen = [item for item in own if item[0][-1].target == game.OFF or rank(item) == best]
    else:
        single = [item for item in paths if len(item[0]) == 1]
        best = max((item[0][0].die for item in single), default=0)
        chosen = [item for item in single if item[0][0].die == best] if single else [paths[0]]
    return tuple(game.Turn(moves, game.State(board, *bars, -player)) for moves, board, bars in chosen)


def path_set(turns):
    return {(turn.moves, game.state_key(turn.state)) for turn in turns}


class LimitedRulesTests(unittest.TestCase):
    def setUp(self):
        self.context = use_rules("backward_cap_v2")
        self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)

    def test_backward_setup_can_be_required_before_any_own_move(self):
        state = position({0: 15, 1: -2, 2: -2, 23: -11})
        moves = (game.Move(-1, 1, 3, 2), game.Move(1, 0, 1, 1))
        turns = game.legal_turns(state, (1, 2))
        self.assertTrue(turns)
        self.assertTrue(all(t.moves[0].checker == -1 and t.moves[1].checker == 1 for t in turns))
        after = game.apply_turn(state, (1, 2), moves)
        self.assertEqual((int(after.board[0]), int(after.board[1]), int(after.brown_bar)), (14, 1, 1))
        self.assertEqual(path_set([game.Turn(moves, after)]) - path_set(oracle_paths(state, (1, 2))), set())
        preview, options, done = game.turn_options(state, (1, 2))
        self.assertFalse(done)
        self.assertEqual(set(options), {game.Move(-1, 1, 3, 2), game.Move(-1, 2, 3, 1)})
        self.assertEqual(preview, state)
        with self.assertRaises(ValueError):
            game.turn_options(state, (1, 2), (game.Move(-1, 2, 4, 2),))
        with self.assertRaises(ValueError):
            game.apply_turn(state, (1, 2), moves[:1])

    def test_two_backward_setup_moves_in_doubles_then_own_hit(self):
        state = position({0: 15, 1: -3, 23: -12})
        moves = (game.Move(-1, 1, 2, 1), game.Move(-1, 1, 2, 1),
                 game.Move(1, 0, 1, 1), game.Move(1, 0, 1, 1))
        after = game.apply_turn(state, (1, 1), moves)
        self.assertEqual((int(after.board[0]), int(after.board[1]), int(after.brown_bar)), (13, 2, 1))
        preview, options, done = game.turn_options(state, (1, 1), moves[:2])
        self.assertFalse(done)
        self.assertEqual(options, (moves[2],))
        self.assertEqual(int(preview.board[1]), -1)
        for short in (moves[:1], moves[:2], moves[:3]):
            with self.assertRaises(ValueError):
                game.apply_turn(state, (1, 1), short)

    def test_no_own_sequence_falls_back_to_exactly_one_higher_backward_die(self):
        state = position({0: 15, 1: -3, 2: -3, 23: -9})
        turns = game.legal_turns(state, (1, 2))
        self.assertEqual({t.moves for t in turns},
                         {(game.Move(-1, 1, 3, 2),), (game.Move(-1, 2, 4, 2),)})
        with self.assertRaises(ValueError):
            game.apply_turn(state, (1, 2), (game.Move(-1, 1, 2, 1),))
        with self.assertRaises(ValueError):
            game.apply_turn(state, (1, 2), (game.Move(-1, 1, 3, 2), game.Move(-1, 3, 4, 1)))
        for turn in turns:
            self.assertEqual(game.apply_turn(state, (2, 1), turn.moves), turn.state)
            self.assertEqual(game.turn_options(state, (1, 2), turn.moves)[1:], ((), True))

    def test_doubles_fallback_is_one_move_even_though_quota_is_two(self):
        state = position({0: 15, 1: -4, 23: -11})
        allowed = (game.Move(-1, 1, 2, 1),)
        self.assertEqual({t.moves for t in game.legal_turns(state, (1, 1))}, {allowed})
        self.assertTrue(game.turn_options(state, (1, 1), allowed)[2])
        with self.assertRaises(ValueError):
            game.apply_turn(state, (1, 1), allowed * 2)
        with self.assertRaises(ValueError):
            game.turn_options(state, (1, 1), allowed * 2)

    def test_fully_consumed_turn_cannot_bypass_backward_caps(self):
        state = game.starting_state()
        bad_regular = (game.Move(-1, 5, 6, 1), game.Move(-1, 6, 8, 2))
        bad_doubles = (game.Move(-1, 5, 6, 1), game.Move(-1, 6, 7, 1),
                       game.Move(-1, 7, 8, 1), game.Move(1, 0, 1, 1))
        with use_rules("classic_v1"):
            game.apply_turn(state, (1, 2), bad_regular)
            game.apply_turn(state, (1, 1), bad_doubles)
        for dice, moves in (((1, 2), bad_regular), ((1, 1), bad_doubles)):
            with self.assertRaises(ValueError):
                game.apply_turn(state, dice, moves)
        good = (game.Move(-1, 5, 6, 1), game.Move(-1, 6, 7, 1),
                game.Move(1, 0, 1, 1), game.Move(1, 1, 2, 1))
        after = game.apply_turn(state, (1, 1), good)
        self.assertIn((good, game.state_key(after)), path_set(oracle_paths(state, (1, 1))))

    def test_bar_priority_and_self_hit_reentry_count_as_own_moves(self):
        blocked = position({0: -2, 1: -2, 20: 14, 23: -11}, (1, 0))
        turns = game.legal_turns(blocked, (1, 2))
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].moves, ())
        self.assertTrue(game.turn_options(blocked, (1, 2))[2])
        self.assertEqual(game.apply_turn(blocked, (1, 2), ()), turns[0].state)
        hit = position({1: -1, 2: 1, 8: 14, 23: -14})
        moves = (game.Move(-1, 1, 2, 1), game.Move(1, game.BAR, 1, 2))
        after = game.apply_turn(hit, (1, 2), moves)
        preview, options, done = game.turn_options(hit, (1, 2), moves[:1])
        self.assertEqual(int(preview.white_bar), 1)
        self.assertEqual(options, (moves[1],))
        self.assertFalse(done)
        self.assertEqual(int(after.white_bar), 0)

    def test_immediate_wins_are_short_but_cannot_exceed_backward_quota(self):
        state = position({0: -15, 18: 14, 23: 1})
        win = (game.Move(1, 23, game.OFF, 1),)
        self.assertEqual(game.winner(game.apply_turn(state, (1, 2), win)), game.WHITE)
        self.assertIn(win, {t.moves for t in game.legal_turns(state, (1, 2))})
        over = (game.Move(-1, 0, 1, 1), game.Move(-1, 1, 2, 1),
                game.Move(-1, 2, 3, 1), win[0])
        with use_rules("classic_v1"):
            self.assertEqual(game.winner(game.apply_turn(state, (1, 1), over)), game.WHITE)
        with self.assertRaises(ValueError):
            game.apply_turn(state, (1, 1), over)
        self.assertEqual(game.turn_options(state, (1, 2), win)[1:], ((), True))

    def test_equivalent_wins_with_different_dice_or_lengths_stay_legal(self):
        fixtures = [(position({0: -15, 23: 15}),
                     ((game.Move(1, 23, game.OFF, 1),),
                      (game.Move(1, 23, game.OFF, 2),))),
                    (position({0: -15, 22: 1, 23: 14}),
                     ((game.Move(1, 22, game.OFF, 2),),
                      (game.Move(1, 22, 23, 1), game.Move(1, 23, game.OFF, 2))))]
        for state, paths in fixtures:
            for current, candidates in ((state, paths), (mirror(state), tuple(
                    tuple(mirror_move(move) for move in path) for path in paths))):
                with self.subTest(state=game.state_key(current).hex()):
                    afterstates = [game.apply_turn(current, (1, 2), path) for path in candidates]
                    self.assertEqual(afterstates[0], afterstates[1])
                    self.assertEqual(game.winner(afterstates[0]), current.player)
                    legal = path_set(turn for turn, _ in _legal_paths(current, (1, 2)))
                    for path, after in zip(candidates, afterstates):
                        self.assertIn((path, game.state_key(after)), legal)
                        preview, options, done = game.turn_options(current, (1, 2), path)
                        self.assertEqual(preview.player, current.player)
                        self.assertEqual((options, done), ((), True))
                        self.assertEqual(game.winner(preview), current.player)
                    self.assertEqual(legal, path_set(oracle_paths(current, (1, 2))))

    def test_complete_paths_prefixes_and_mirrors_match_independent_oracle(self):
        fixtures = [(position({0: 15, 1: -2, 2: -2, 23: -11}), (1, 2)),
                    (position({0: 15, 1: -3, 23: -12}), (1, 1)),
                    (position({0: 15, 1: -4, 23: -11}), (1, 1)),
                    (position({1: -1, 2: 1, 8: 14, 23: -14}), (1, 2))]
        for state, dice in fixtures:
            for current in (state, mirror(state)):
                expected = oracle_paths(current, dice)
                with self.subTest(state=game.state_key(current).hex(), dice=dice):
                    self.assertEqual(path_set(t for t, _ in _legal_paths(current, dice)), path_set(expected))
                    for turn in expected:
                        self.assertEqual(game.apply_turn(current, dice, turn.moves), turn.state)
                    prefixes = {t.moves[:i] for t in expected for i in range(len(t.moves) + 1)}
                    for prefix in prefixes:
                        matching = [t for t in expected if t.moves[:len(prefix)] == prefix]
                        choices = {t.moves[len(prefix)] for t in matching if len(t.moves) > len(prefix)}
                        completed = any(t.moves == prefix for t in matching)
                        preview, actual, done = game.turn_options(current, dice, prefix)
                        self.assertEqual(int(preview.player), int(current.player))
                        self.assertEqual(set(actual), choices)
                        self.assertEqual(done, completed)
                        self.assertEqual(path_set(t for t, _ in _legal_paths(current, dice, prefix)), path_set(matching))
            reflected = {tuple(mirror_move(m) for m in t.moves) for t in oracle_paths(state, dice)}
            self.assertEqual(reflected, {t.moves for t in oracle_paths(mirror(state), dice)})

    def test_seeded_reachable_positions_all_21_rolls_and_both_colors(self):
        rng = Random(773)
        states, current = [], game.starting_state()
        for step in range(9):
            dice = (rng.randint(1, 6), rng.randint(1, 6))
            current = rng.choice(oracle_paths(current, dice)).state
            if step in (1, 4, 8):
                states.extend((current, mirror(current)))
        for state in states:
            for dice in combinations_with_replacement(range(1, 7), 2):
                with self.subTest(state=game.state_key(state).hex(), dice=dice):
                    expected = {game.state_key(t.state) for t in oracle_paths(state, dice)}
                    actual = game.legal_turns(state, dice)
                    self.assertEqual({game.state_key(t.state) for t in actual}, expected)
                    self.assertEqual(len(actual), len(expected))
                    chosen = game.sample_turn(state, dice, rng)
                    self.assertIn(game.state_key(chosen.state), expected)
                    self.assertEqual(game.apply_turn(state, dice, chosen.moves), chosen.state)


class RuleContextTests(unittest.TestCase):
    def test_default_nested_context_exception_and_copied_context_restore(self):
        self.assertEqual(current_rule(), "classic_v1")
        original_context = copy_context()
        with use_rules("backward_cap_v2"):
            self.assertEqual(current_rule(), "backward_cap_v2")
            self.assertEqual(original_context.run(current_rule), "classic_v1")
            inherited_context = copy_context()
            with self.assertRaisesRegex(RuntimeError, "sentinel"):
                with use_rules("classic_v1"):
                    self.assertEqual(current_rule(), "classic_v1")
                    raise RuntimeError("sentinel")
            self.assertEqual(current_rule(), "backward_cap_v2")
            with self.assertRaises(ValueError):
                with use_rules("unknown_rule"):
                    self.fail("invalid rule context entered")
            self.assertEqual(current_rule(), "backward_cap_v2")
        self.assertEqual(current_rule(), "classic_v1")
        self.assertEqual(inherited_context.run(current_rule), "backward_cap_v2")

    def test_repeated_interactive_and_generation_calls_do_not_cross_rule_caches(self):
        state, dice = position({0: 15, 1: -4, 23: -11}), (1, 1)
        backward = game.Move(-1, 1, 2, 1)
        classic = game.legal_turns(state, dice)
        classic_options = game.turn_options(state, dice, (backward,))
        self.assertFalse(classic_options[2])
        self.assertIn(backward, classic_options[1])
        self.assertTrue(all(len(turn.moves) == 4 for turn in classic))
        with use_rules("backward_cap_v2"):
            limited = game.legal_turns(state, dice)
            self.assertEqual({turn.moves for turn in limited}, {(backward,)})
            self.assertEqual(game.turn_options(state, dice, (backward,))[1:], ((), True))
        self.assertEqual(game.legal_turns(state, dice), classic)
        self.assertEqual(game.turn_options(state, dice, (backward,)), classic_options)
        with use_rules("backward_cap_v2"):
            self.assertEqual(game.legal_turns(state, dice), limited)

    def test_same_hydra_instance_keeps_separate_reply_caches_per_rule(self):
        from agents.hydra import HydraSearchAgent

        agent = HydraSearchAgent()
        state = position({0: 15, 1: -3, 23: -12})
        with patch.object(agent._opponent, "choose_turn", wraps=agent._opponent.choose_turn) as choose:
            classic = agent.assess_replies(state)
            self.assertEqual(choose.call_count, 21)
            self.assertEqual(agent.assess_replies(state), classic)
            self.assertEqual(choose.call_count, 21)
            with use_rules("backward_cap_v2"):
                limited = agent.assess_replies(state)
                self.assertEqual(choose.call_count, 42)
                self.assertEqual(agent.assess_replies(state), limited)
                self.assertEqual(choose.call_count, 42)
            self.assertEqual(agent.assess_replies(state), classic)
            self.assertEqual(choose.call_count, 42)
        self.assertNotEqual(classic, limited)


if __name__ == "__main__":
    unittest.main()
