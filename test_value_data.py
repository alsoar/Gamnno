"""Leakage, side orientation, label, and portable-integrity checks using tiny fake splits."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import backgammon as game
from synthetic_store import SPLITS, VALUE_SCHEMA
from training import encode_state
from value_data import INPUT_ENCODING, INPUT_SIZE, audit_splits, load_split


def row(state=None, identifier="game-a", target=1):
    state = game.starting_state(game.WHITE) if state is None else state
    wire = game.state_key(state)
    player = int(state.player)
    return dict(game_id=identifier, position_id=2, turn_number=2, board=wire[:24],
                white_bar=wire[24], brown_bar=wire[25], player_to_move=player,
                winner=player if target else -player, win_target=target, white_agent=0,
                brown_agent=1, matchup_category=0, mixture_type=0, game_phase=0,
                game_length=40, generation_seed=123, source_policy_metadata=0)


def write_fixture(root, records):
    checksums, sizes = {}, {}
    for split in SPLITS:
        folder = root / split
        folder.mkdir(exist_ok=True)
        path = folder / "part-00000.parquet"
        rows = records.get(split, [])
        pq.write_table(pa.Table.from_pylist(rows, schema=VALUE_SCHEMA), path)
        checksums[str(path.relative_to(root))] = sha256(path.read_bytes()).hexdigest()
        sizes[split] = len(rows)
    metadata = dict(agents={"0": "sprinter", "1": "saboteur"}, categories={"0": "cross_strategy"},
                    phases={str(i): name for i, name in enumerate(("early", "middle", "late", "near_terminal"))})
    meta_path = root / "agent_metadata.json"
    meta_path.write_text(json.dumps(metadata))
    checksums["agent_metadata.json"] = sha256(meta_path.read_bytes()).hexdigest()
    manifest = dict(schema_version=1, split_sizes=sizes, checksums=checksums)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_52_features_match_encoder_and_mirrored_state(self):
        original = game.State([-15] + [0] * 21 + [14, 0], 1, 0, game.BROWN)
        mirrored = game.State(-original.board[::-1], original.brown_bar, original.white_bar, game.WHITE)
        write_fixture(self.root, {"train": [row(original), row(mirrored, "game-b")]})
        data = load_split(self.root, "train")
        self.assertEqual(data.x.shape, (2, 52))
        self.assertEqual(data.x.dtype, np.float32)
        self.assertEqual(data.y.dtype, np.float32)
        self.assertEqual(INPUT_SIZE, 52)
        self.assertEqual(INPUT_ENCODING, "active_counts_board2x24_aux4_div15-v1")
        encoded = encode_state(original)
        expected = np.concatenate((encoded.board.ravel(), encoded.aux)) / np.float32(15)
        np.testing.assert_array_equal(data.x[0], expected)
        np.testing.assert_array_equal(data.x[0], data.x[1])
        np.testing.assert_array_equal(data.players, [-1, 1])
        self.assertEqual(data._normalized_keys[0], data._normalized_keys[1])
        result = audit_splits({"train": data})
        self.assertEqual(result["splits"]["train"]["within_split_repeated_positions"], 1)

    def test_outcomes_and_future_metadata_never_enter_features(self):
        first = row()
        second = dict(first, game_id="game-b", winner=-1, win_target=0, game_length=2000,
                      generation_seed=987, game_phase=3, white_agent=1, brown_agent=0,
                      source_policy_metadata=136)
        write_fixture(self.root, {"train": [first, second]})
        data = load_split(self.root, "train")
        np.testing.assert_array_equal(data.x[0], data.x[1])
        np.testing.assert_array_equal(data.y, [1, 0])
        self.assertEqual(data.categories.dtype, np.uint16)
        np.testing.assert_array_equal(data.phases, [0, 3])

    def test_only_requested_partition_is_opened(self):
        write_fixture(self.root, {"train": [row()], "test": [row(identifier="sealed-test")]})
        opened = []
        original = pq.ParquetFile

        def observe(path, *args, **kwargs):
            opened.append(Path(path).parent.name)
            return original(path, *args, **kwargs)

        with patch("value_data.pq.ParquetFile", side_effect=observe):
            load_split(self.root, "train")
        self.assertEqual(opened, ["train"])

    def test_wrong_labels_terminal_states_and_invalid_counts_fail(self):
        base = row()
        terminal = row(game.State([-15] + [0] * 22 + [14], 0, 0, game.BROWN))
        broken = bytearray(base["board"])
        broken[0] = 16
        for invalid in (dict(base, winner=-1), dict(base, win_target=2), dict(base, winner=None),
                        dict(base, player_to_move=0), dict(base, board=bytes(broken)),
                        dict(base, turn_number=1, position_id=1), dict(base, white_agent=99), terminal):
            with self.subTest(invalid=invalid):
                write_fixture(self.root, {"train": [invalid]})
                with self.assertRaises(ValueError):
                    load_split(self.root, "train")

    def test_missing_modified_shard_and_wrong_count_fail(self):
        manifest = write_fixture(self.root, {"train": [row()]})
        path = self.root / "train/part-00000.parquet"
        path.rename(path.with_suffix(".missing"))
        with self.assertRaisesRegex(ValueError, "inventory"):
            load_split(self.root, "train")
        path.with_suffix(".missing").rename(path)
        path.write_bytes(path.read_bytes() + b"modified")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_split(self.root, "train")
        manifest = write_fixture(self.root, {"train": [row()]})
        manifest["split_sizes"]["train"] = 2
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "row count"):
            load_split(self.root, "train")

    def test_extra_future_dice_column_is_not_the_value_schema(self):
        manifest = write_fixture(self.root, {"train": [row()]})
        path = self.root / "train/part-00000.parquet"
        schema = VALUE_SCHEMA.append(pa.field("next_die", pa.uint8()))
        pq.write_table(pa.Table.from_pylist([dict(row(), next_die=6)], schema=schema), path)
        manifest["checksums"]["train/part-00000.parquet"] = sha256(path.read_bytes()).hexdigest()
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "schema"):
            load_split(self.root, "train")

    def test_duplicate_position_rejected_and_empty_split_supported(self):
        write_fixture(self.root, {"train": [row(), row()]})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_split(self.root, "train")
        data = load_split(self.root, "validation")
        self.assertEqual(data.x.shape, (0, 52))
        self.assertEqual(audit_splits({"validation": data})["total_positions"], 0)

    def test_cross_split_game_ids_and_mirrored_inputs_are_rejected(self):
        first = game.starting_state(game.WHITE)
        distinct = game.legal_turns(first, (1, 2))[0].state
        write_fixture(self.root, {"train": [row(first)], "validation": [row(distinct)]})
        with self.assertRaisesRegex(ValueError, "game appears"):
            audit_splits({name: load_split(self.root, name) for name in ("train", "validation")})
        mirror = game.State(-first.board[::-1], first.brown_bar, first.white_bar, game.BROWN)
        write_fixture(self.root, {"train": [row(first)], "validation": [row(mirror, "game-b")]})
        with self.assertRaisesRegex(ValueError, "normalized input"):
            audit_splits({name: load_split(self.root, name) for name in ("train", "validation")})

    def test_distinct_splits_preserved_without_reshuffling(self):
        state = game.legal_turns(game.starting_state(), (1, 2))[0].state
        write_fixture(self.root, {"train": [row()], "validation": [row(state, "game-b")]})
        train, val = (load_split(self.root, name) for name in ("train", "validation"))
        result = audit_splits({"train": train, "validation": val})
        self.assertEqual(result["total_positions"], 2)
        self.assertEqual(result["cross_split_game_overlap"], 0)
        self.assertEqual(result["cross_split_normalized_input_overlap"], 0)
        self.assertEqual(train.game_ids.tolist(), ["game-a"])
        self.assertEqual(val.game_ids.tolist(), ["game-b"])
        json.dumps(result)
        with self.assertRaisesRegex(ValueError, "mapping name"):
            audit_splits({"test": train})


if __name__ == "__main__":
    unittest.main()
