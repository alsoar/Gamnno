"""Experimental backward_cap_v2 full-turn legality using the original move rules.

An ordinary roll allows one opposing-checker step; doubles allow two. If any
quota-compliant sequence can move an own checker, every accepted turn must do
so. Maximal dice use and then the higher die are applied within that class.
Immediate winning bear-offs remain legal regardless of unused dice. If no own
step is possible anywhere in the quota-compliant tree, permit one opposing step
using the higher playable face, or a pass if no step exists.

The only extra search history is opposing-step count and whether an own step
has occurred. Public State objects and their 27-byte encoding are unchanged.
"""
from functools import lru_cache
from random import choice
from typing import NamedTuple

import backgammon as game


class _Plan(NamedTuple):
    endings: dict
    own_required: bool
    backward_cap: int


def _steps(board, player, remaining, backward, cap):
    return ((move, rest) for move, rest in game._steps(board, player, remaining)
            if move.checker == player or backward < cap)


@lru_cache(maxsize=8)
def _plan(state, pips):
    cap = 2 if len(pips) == 4 else 1
    if game.winner(state) is not None:
        return _Plan({}, False, cap)
    actor = int(state.player)
    board = game._scratch(state)
    board[26] = -actor
    seen, wins, ordinary = set(), {}, {}
    best = (-1, 0)
    own_possible = False

    def visit(remaining, moves, backward, own):
        nonlocal best, own_possible
        key = bytes(board)
        visited = key, remaining, backward, own
        if visited in seen:
            return
        seen.add(visited)
        won = bool(moves and moves[-1].target == game.OFF)
        if remaining and not won:
            played = False
            for move, rest in _steps(board, actor, remaining, backward, cap):
                played = True
                undo = game._push(board, move)
                visit(rest, moves + (move,), backward + (move.checker != actor), own or move.checker == actor)
                game._pop(board, move, undo)
            if played:
                return
        if not own:
            return
        own_possible = True
        priority = game._rank(moves)
        if priority > best:
            best = priority
            ordinary.clear()
        if won:
            wins.setdefault(key, moves)
        elif priority == best:
            ordinary.setdefault(key, moves)

    visit(pips, (), 0, False)
    del visit
    if own_possible:
        ordinary.update(wins)
        return _Plan(ordinary, True, cap)
    # The global tree proved no own step is attainable, even after setup.
    # Shorten this fallback to exactly one opposing step, then apply high die.
    fallback = {}
    for die in dict.fromkeys(pips):
        for move in game._moves(board, actor, die):
            if move.checker == actor:
                raise AssertionError("own step missing from the complete search")
            undo = game._push(board, move)
            fallback.setdefault(bytes(board), (move,))
            game._pop(board, move, undo)
        if fallback:
            break
    if not fallback:
        fallback[bytes(board)] = ()
    return _Plan(fallback, False, cap)


def _admissible(plan, actor, moves):
    own = any(move.checker == actor for move in moves)
    backward = sum(move.checker != actor for move in moves)
    return ((own and backward <= plan.backward_cap) if plan.own_required
            else not own and len(moves) <= 1)


def _accepted(plan, actor, moves, key):
    canonical = plan.endings.get(key)
    return (canonical is not None and _admissible(plan, actor, moves)
            and (bool(moves and moves[-1].target == game.OFF)
                 or game._rank(moves) == game._rank(canonical)))


def legal_turns(state, dice):
    plan = _plan(state, game._pips(dice))
    return tuple(game.Turn(moves, game.State._from_valid_bytes(key)) for key, moves in plan.endings.items())


def sample_turn(state, dice, rng=None):
    endings = _plan(state, game._pips(dice)).endings
    if not endings:
        raise ValueError("the game has already finished")
    key = choice(tuple(endings)) if rng is None else rng.choice(tuple(endings))
    return game.Turn(endings[key], game.State._from_valid_bytes(key))


def apply_turn(state, dice, moves):
    pips, moves = game._pips(dice), tuple(moves)
    board, _, _ = game._replay(state, pips, moves)
    board[26] = -board[26]
    key = bytes(board)
    if not _accepted(_plan(state, pips), int(state.player), moves, key):
        raise ValueError("turn violates backward cap, own-move requirement, or dice-use priority")
    return game.State._from_valid_bytes(key)


def _prefix(state, pips, moves, plan):
    board, remaining, won = game._replay(state, pips, moves)
    backward = sum(move.checker != state.player for move in moves)
    if backward > plan.backward_cap or not plan.own_required and len(moves) > 1:
        raise ValueError("prefix exceeds this turn's backward-move allowance")
    return board, remaining, won, backward


def turn_options(state, dice, prefix=()):
    pips, prefix = game._pips(dice), tuple(prefix)
    plan = _plan(state, pips)
    board, remaining, won, backward = _prefix(state, pips, prefix, plan)
    preview = game.State._from_valid_bytes(bytes(board))
    actor = int(state.player)
    board[26] = -actor
    if _accepted(plan, actor, prefix, bytes(board)):
        return preview, (), True
    if won:
        raise ValueError("prefix cannot complete a legal turn")

    @lru_cache(maxsize=None)
    def can_finish(raw, rest, back, own, first_die, terminal):
        used = len(pips) - len(rest)
        ending = plan.endings.get(raw)
        valid_class = own if plan.own_required else not own and used <= 1
        if ending is not None and valid_class and (bool(ending and ending[-1].target == game.OFF)
                or game._rank(ending) == (used, first_die if used == 1 else 0)):
            return True
        if terminal or not plan.own_required and used >= 1:
            return False
        scratch = memoryview(bytearray(raw)).cast("b")
        for step, left in _steps(scratch, actor, rest, back, plan.backward_cap):
            undo = game._push(scratch, step)
            child = bytes(scratch)
            game._pop(scratch, step, undo)
            if can_finish(child, left, back + (step.checker != actor), own or step.checker == actor,
                          first_die or step.die, step.target == game.OFF):
                return True
        return False

    options = []
    own = any(move.checker == actor for move in prefix)
    if plan.own_required or not prefix:
        for step, rest in _steps(board, actor, remaining, backward, plan.backward_cap):
            undo = game._push(board, step)
            allowed = can_finish(bytes(board), rest, backward + (step.checker != actor),
                                 own or step.checker == actor, prefix[0].die if prefix else step.die,
                                 step.target == game.OFF)
            game._pop(board, step, undo)
            if allowed:
                options.append(step)
    can_finish.cache_clear()
    if not options:
        raise ValueError("prefix cannot complete a legal turn")
    return preview, tuple(options), False


def legal_paths(state, dice, prefix=(), *, observe_step=None, prefer_win=False):
    """Stream every qualifying path in the original actor-relative canonical order."""
    pips, prefix = game._pips(dice), tuple(prefix)
    plan = _plan(state, pips)
    if not plan.endings:
        return
    actor = int(state.player)
    initial, remaining, _, backward = _prefix(state, pips, prefix, plan)
    annotations = ()
    if prefix:
        board = game._scratch(state)
        for index, move in enumerate(prefix):
            note = (observe_step(bytes(board), move, index) if observe_step is not None
                    else move if move.target < game.BAR and board[move.target] == -move.checker else None)
            if note is not None:
                annotations += (note,)
            game._push(board, move)
    initial[26] = -actor

    @lru_cache(maxsize=None)
    def branches(raw, rest, back):
        board = memoryview(bytearray(raw)).cast("b")
        result = []
        for move, left in _steps(board, actor, rest, back, plan.backward_cap):
            note = observe_step(raw, move, len(pips) - len(rest)) if observe_step is not None else None
            undo = game._push(board, move)
            if observe_step is None:
                note = move if undo[2] == -move.checker else None
            result.append((move, left, bytes(board), note))
            game._pop(board, move, undo)
        def order(child):
            move = child[0]
            orient = lambda point: 23-point if actor == game.BROWN and point < 24 else point
            return move.checker != actor, orient(move.source), orient(move.target), move.die
        result.sort(key=order)
        return result

    def visit(raw, rest, moves, notes, back, own, only_wins):
        won = bool(moves and moves[-1].target == game.OFF)
        if _accepted(plan, actor, moves, raw):
            if not only_wins or won:
                yield game.Turn(moves, game.State._from_valid_bytes(raw)), notes
            return
        if won or not plan.own_required and len(moves) >= 1:
            return
        for move, left, child, note in branches(raw, rest, back):
            yield from visit(child, left, moves + (move,), notes if note is None else notes + (note,),
                             back + (move.checker != actor), own or move.checker == actor, only_wins)

    raw = bytes(initial)
    own = any(move.checker == actor for move in prefix)
    try:
        if prefer_win and any(path and path[-1].target == game.OFF for path in plan.endings.values()):
            win = next(visit(raw, remaining, prefix, annotations, backward, own, True), None)
            if win is not None:
                yield win
                return
        yield from visit(raw, remaining, prefix, annotations, backward, own, False)
    finally:
        branches.cache_clear()
        del visit
