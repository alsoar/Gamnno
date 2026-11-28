"""Gradient, model-file and rules-engine integration checks for the value network."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import backgammon as game
from agents.value import ValueAgent
from training import encode_state
from value_network import Adam, INPUT_ENCODING, ValueNetwork, encode_batch, feature_vector


def position(stacks, white_bar=0, brown_bar=0, player=game.WHITE):
    return game.State([stacks.get(i, 0) for i in range(24)], white_bar, brown_bar, player)


def mirror(state):
    return game.State(-state.board[::-1], state.brown_bar, state.white_bar, -state.player)


def mirror_move(m):
    return game.Move(-m.checker, 23-m.source if m.source < 24 else m.source,
                     23-m.target if m.target < 24 else m.target, m.die)


class NetworkTests(unittest.TestCase):
    def test_encoding_is_existing_active_perspective_counts_normalized(self):
        state = position({3: 1, 12: 13, 5: -2, 20: -12}, white_bar=1, brown_bar=1)
        encoded = encode_state(state)
        expected = np.concatenate((encoded.board.ravel(), encoded.aux)) / 15
        vector = feature_vector(state)
        self.assertEqual(vector.shape, (52,))
        self.assertEqual(vector.dtype, np.float32)
        np.testing.assert_array_equal(vector, expected)
        np.testing.assert_array_equal(vector, feature_vector(mirror(state)))
        np.testing.assert_array_equal(encode_batch(iter((state, mirror(state)))), np.stack((vector, vector)))
        self.assertEqual(encode_batch([]).shape, (0, 52))
        model = ValueNetwork(seed=9)
        np.testing.assert_array_equal(model.predict_batch([state]), model.predict_batch([mirror(state)]))
        self.assertEqual(model.predict_batch([]).shape, (0,))

    def test_backprop_matches_finite_differences_with_l2_and_unregularized_biases(self):
        rng = np.random.default_rng(45)
        model = ValueNetwork(hidden=(3, 2), seed=8)
        for name in model.params:
            if name.startswith("b"):
                model.params[name][...] = .8
        model.params["b0"][0] = -.8  # Exercise a closed ReLU gate as well as active units.
        X = rng.uniform(0, .2, (7, 52)).astype(np.float32)
        y = np.array([0, 1, 1, 0, 1, 0, 0], np.float32)
        l2 = .07
        loss, gradients = model.loss_and_gradients(X, y, l2)
        plain_loss, plain_gradients = model.loss_and_gradients(X, y)
        penalty = .5*l2*sum(np.square(p.astype(np.float64)).sum() for k, p in model.params.items() if k.startswith("W"))
        self.assertAlmostEqual(loss - plain_loss, penalty)
        for name, parameter in model.params.items():
            self.assertEqual(gradients[name].dtype, np.float32)
            expected = l2 * parameter if name.startswith("W") else np.zeros_like(parameter)
            np.testing.assert_allclose(gradients[name] - plain_gradients[name], expected, atol=3e-8, rtol=1e-5)
            indices = np.unique(np.linspace(0, parameter.size-1, min(8, parameter.size), dtype=int))
            for flat in indices:
                index = np.unravel_index(flat, parameter.shape)
                original = float(parameter[index])
                epsilon = .002
                parameter[index] = original + epsilon
                upper = model.loss_and_gradients(X, y, l2)[0]
                parameter[index] = original - epsilon
                lower = model.loss_and_gradients(X, y, l2)[0]
                parameter[index] = original
                numeric = (upper - lower)/(2*epsilon)
                self.assertAlmostEqual(float(gradients[name][index]), numeric, delta=8e-5,
                                       msg=f"gradient {name}{index}")

    def test_sigmoid_and_bce_remain_finite_at_extreme_logits(self):
        model = ValueNetwork(hidden=())
        model.params["W0"][...] = 0
        model.params["W0"][0, 0] = 1000
        X = np.zeros((2, 52), np.float32)
        X[:, 0] = (-1, 1)
        probability = model.predict_features(X)
        np.testing.assert_array_equal(probability, (0., 1.))
        loss, gradients = model.loss_and_gradients(X, np.array([1, 0], np.float32))
        self.assertEqual(loss, 1000)
        self.assertTrue(all(np.isfinite(g).all() for g in gradients.values()))

    def test_public_logits_preserve_exact_unregularized_validation_loss(self):
        model = ValueNetwork(hidden=())
        model.params["W0"][...] = 0
        model.params["W0"][0, 0] = 30
        X = np.zeros((2, 52), np.float32)
        X[:, 0] = (-1, 1)
        wrong_labels = np.array([1, 0], np.float32)
        with patch.object(model, "_forward", wraps=model._forward) as forward:
            logits = model.predict_logits(X)
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(logits.dtype, np.float32)
        np.testing.assert_array_equal(logits, (-30, 30))
        precise = logits.astype(np.float64)
        exact = np.mean(np.logaddexp(0, precise) - wrong_labels * precise)
        self.assertAlmostEqual(exact, 30, places=11)
        self.assertEqual(exact, model.loss_and_gradients(X, wrong_labels, l2=0)[0])
        clipped = np.clip(model.predict_features(X).astype(np.float64), 1e-7, 1-1e-7)
        clipped_loss = -np.mean(wrong_labels*np.log(clipped)+(1-wrong_labels)*np.log1p(-clipped))
        self.assertLess(clipped_loss, 17)
        self.assertEqual(model.predict_logits(np.empty((0, 52), np.float32)).shape, (0,))

    def test_adam_learns_a_simple_signal_deterministically(self):
        X = np.zeros((64, 52), np.float32)
        X[:, 0] = np.linspace(-1, 1, 64)
        y = (X[:, 0] > 0).astype(np.float32)
        models = [ValueNetwork(hidden=(8, 4), seed=11) for _ in range(2)]
        initial = models[0].loss_and_gradients(X, y)[0]
        for model in models:
            optimizer = Adam(model, learning_rate=.02)
            for _ in range(180):
                model.train_batch(X, y, optimizer, l2=.0001)
            final = model.loss_and_gradients(X, y)[0]
            self.assertLess(final, initial / 8)
            self.assertGreaterEqual(np.mean((model.predict_features(X) >= .5) == y), .98)
        for name in models[0].params:
            np.testing.assert_array_equal(models[0].params[name], models[1].params[name])

    def test_invalid_gradients_do_not_partially_update_adam(self):
        model = ValueNetwork(hidden=(2,))
        optimizer = Adam(model)
        before = {k: p.copy() for k, p in model.params.items()}
        gradients = {k: np.ones_like(p) for k, p in model.params.items()}
        gradients["b1"][0] = np.nan
        with self.assertRaises(ValueError):
            optimizer.step(gradients)
        self.assertEqual(optimizer.steps, 0)
        for name in before:
            np.testing.assert_array_equal(before[name], model.params[name])
            self.assertFalse(optimizer.first[name].any())
        with self.assertRaises(ValueError):
            model.train_batch(np.zeros((1, 52)), np.zeros(1), Adam(ValueNetwork()))

    def test_safe_model_roundtrip_and_reject_damaged_schema(self):
        model = ValueNetwork(seed=12)
        states = [game.starting_state(), position({12: 15, 23: -15})]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.npz"
            model.save(path, {"purpose": "test", "seed": 12})
            restored = ValueNetwork.load(path)
            self.assertEqual(restored.hidden, (64, 32))
            self.assertEqual(restored.metadata, {"purpose": "test", "seed": 12})
            np.testing.assert_array_equal(restored.predict_batch(states), model.predict_batch(states))
            with np.load(path, allow_pickle=False) as archive:
                original = {name: archive[name].copy() for name in archive.files}
                self.assertEqual(str(archive["input_encoding"]), INPUT_ENCODING)
            bad = Path(temp) / "bad.npz"
            corruptions = ({"W0": np.zeros((51, 64), np.float32)},
                           {"b2": np.array([np.nan], np.float32)},
                           {"format_version": np.asarray(999)},
                           {"input_encoding": np.asarray("wrong")},
                           {"metadata": np.asarray('{"x": NaN}')},
                           {"metadata": np.asarray({"x": 1}, dtype=object)},
                           {"unexpected": np.zeros(1)}, {"hidden": np.array([64, 0])})
            for modification in corruptions:
                with self.subTest(modification=list(modification)):
                    np.savez(bad, **dict(original, **modification))
                    with self.assertRaises(ValueError):
                        ValueNetwork.load(bad)
            original.pop("W0")
            np.savez(bad, **original)
            with self.assertRaises(ValueError):
                ValueNetwork.load(bad)
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                model.save(path, {"not_json": object()})
            self.assertEqual(path.read_bytes(), before)

    def test_malformed_training_inputs_fail_clearly(self):
        model = ValueNetwork()
        for X, y in [(np.zeros((0, 52)), np.zeros(0)), (np.zeros((2, 51)), np.zeros(2)),
                     (np.zeros((2, 52)), np.array([0, 2])), (np.zeros((2, 52)), np.zeros((2, 1))),
                     (np.full((2, 52), np.nan), np.zeros(2))]:
            with self.subTest(shape=X.shape), self.assertRaises(ValueError):
                model.loss_and_gradients(X, y)
        for option in ({"beta1": 1}, {"epsilon": 0}, {"learning_rate": -1}, {"beta2": "bad"}):
            with self.assertRaises(ValueError):
                Adam(model, **option)


class AgentTests(unittest.TestCase):
    def test_immediate_win_is_exact_and_does_not_query_model(self):
        model = ValueNetwork()
        agent = ValueAgent(model=model)
        state = position({20: 14, 23: 1, 0: -15})
        with patch.object(model, "predict_batch", side_effect=AssertionError("terminal model call")):
            turn = agent.choose_turn(state, (1, 2))
            self.assertEqual(game.winner(turn.state), game.WHITE)
            self.assertEqual(game.apply_turn(state, (1, 2), turn.moves), turn.state)
            self.assertIn("winning", agent.explain(state, turn))
            with self.assertRaises(ValueError):
                agent.choose_turn(turn.state, (1, 2))

    def test_all_distinct_children_batched_and_opponent_probability_complemented(self):
        state = position({10: 14, 12: 1, 9: -8, 3: -1, 14: -6})
        model = ValueNetwork()
        agent = ValueAgent(model=model)
        children = agent._children(state, (3, 4), ())
        self.assertGreater(len(children), 2)
        selected = len(children) // 2
        probabilities = np.full(len(children), .8, np.float32)
        probabilities[selected] = .1
        with patch.object(model, "predict_batch", return_value=probabilities) as predict, \
                patch("agents.value._legal_paths", side_effect=AssertionError("expanded unprefixed paths")):
            chosen = agent.choose_candidate(state, (3, 4))
        queried, = predict.call_args.args
        self.assertEqual(len(queried), len(set(queried)))
        self.assertEqual(set(queried), {t.state for t in game.legal_turns(state, (3, 4))})
        self.assertTrue(all(s.player == game.BROWN for s in queried))
        self.assertEqual(chosen.turn, children[selected])
        self.assertEqual(game.apply_turn(state, (3, 4), chosen.turn.moves), chosen.turn.state)
        explanation = agent.explain(state, chosen.turn)
        self.assertIn("90.0%", explanation)
        self.assertIn("completed games", explanation)

    def test_canonical_ties_mirror_prefix_pass_and_immutable_input(self):
        model = ValueNetwork()
        for parameter in model.params.values():
            parameter[...] = 0
        agent = ValueAgent(model=model)
        state = position({10: 14, 12: 1, 9: -8, 3: -1, 14: -6})
        before = game.state_key(state)
        turn = agent.choose_turn(state, (3, 4), rng=Random(1))
        canonical = min(game.legal_turns(state, (3, 4)), key=lambda t: tuple(
            (m.checker != state.player, m.source, m.target, m.die) for m in t.moves))
        self.assertEqual(turn, canonical)
        self.assertEqual(turn, agent.choose_turn(state, (4, 3), rng=Random(2)))
        other = agent.choose_turn(mirror(state), (3, 4))
        self.assertEqual(other.moves, tuple(mirror_move(m) for m in turn.moves))
        self.assertEqual(other.state, mirror(turn.state))
        prefix = game.turn_options(state, (3, 4))[1][-1:]
        constrained = agent.choose_turn(state, (3, 4), prefix=prefix)
        self.assertEqual(constrained.moves[:1], prefix)
        self.assertEqual(game.apply_turn(state, (3, 4), constrained.moves), constrained.state)
        self.assertEqual(agent.choose_turn(state, (3, 4), prefix=constrained.moves), constrained)
        self.assertEqual(game.state_key(state), before)
        self.assertFalse(state.board.flags.writeable)
        blocked = position({0: -7, 1: -8, 22: 14}, white_bar=1)
        passed = agent.choose_turn(blocked, (1, 2))
        self.assertEqual(passed.moves, ())
        self.assertEqual(passed.state.player, game.BROWN)
        self.assertIn("Passed", agent.explain(blocked, passed))

    def test_model_path_loading_and_invalid_predictions(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "network.npz"
            ValueNetwork().save(path)
            self.assertIsInstance(ValueAgent({"model_path": str(path)}, seed=1).model, ValueNetwork)
        model = ValueNetwork()
        agent = ValueAgent(model=model)
        state = game.starting_state()
        for output in (np.array([.5]), np.full(len(agent._children(state, (1, 2), ())), np.nan)):
            with patch.object(model, "predict_batch", return_value=output), self.assertRaises(ValueError):
                agent.choose_turn(state, (1, 2))
        with self.assertRaises(ValueError):
            agent.choose_turn(state, (1, 2), prefix=(game.Move(1, 1, 2, 1),))


if __name__ == "__main__":
    unittest.main()
