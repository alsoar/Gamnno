"""Checked board-only value inputs from the pilot's existing Parquet partitions.

load_split reads only its requested partition. The 52 inputs are the active
player's two checker-count channels and four bar/off counts, divided by 15.
Dice, outcomes, policies, phases, game identifiers and future game lengths are
excluded from x. The recorded split assignment is preserved.
"""
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import backgammon as game
from synthetic_store import SPLITS, VALUE_SCHEMA, normalized_key, state_from_row
from training import encode_state


INPUT_SIZE = 52
INPUT_ENCODING = "active_counts_board2x24_aux4_div15-v1"


@dataclass(frozen=True)
class ValueSplit:
    x: np.ndarray = field(repr=False)
    y: np.ndarray = field(repr=False)
    game_ids: np.ndarray = field(repr=False)
    phases: np.ndarray = field(repr=False)
    white_agents: np.ndarray = field(repr=False)
    brown_agents: np.ndarray = field(repr=False)
    categories: np.ndarray = field(repr=False)
    players: np.ndarray = field(repr=False)
    split: str
    source_manifest_sha256: str
    _normalized_keys: tuple = field(repr=False)

    def __len__(self):
        return len(self.y)


def _digest(path):
    result = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _verified_file(root, relative, checksums):
    path = root / relative
    expected = checksums.get(relative)
    if not isinstance(expected, str) or not path.is_file():
        raise ValueError(f"missing manifest-listed file or checksum: {relative}")
    if _digest(path) != expected:
        raise ValueError(f"checksum mismatch: {relative}")
    return path


def _codes(metadata, name):
    values = metadata.get(name)
    if not isinstance(values, dict):
        raise ValueError(f"missing metadata dictionary: {name}")
    try:
        codes = {int(key) for key in values}
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid numeric metadata dictionary: {name}") from exc
    if any(str(code) not in values or code < 0 or code > 65535 for code in codes):
        raise ValueError(f"invalid numeric metadata dictionary: {name}")
    return codes


def _check_row(row, dictionaries):
    if any(value is None for value in row.values()):
        raise ValueError("value rows must have complete state, outcome, and metadata fields")
    if not isinstance(row["game_id"], str) or not row["game_id"]:
        raise ValueError("each value row needs a game identifier")
    if (row["winner"] not in (game.WHITE, game.BROWN) or row["win_target"] not in (0, 1)
            or row["player_to_move"] not in (game.WHITE, game.BROWN)
            or row["win_target"] != int(row["winner"] == row["player_to_move"])):
        raise ValueError("win_target disagrees with winner and player to move")
    state = state_from_row(row)
    if game.winner(state) is not None:
        raise ValueError("value inputs must be nonterminal pre-roll positions")
    if (row["turn_number"] is None or row["game_length"] is None or row["position_id"] is None
            or not 2 <= row["turn_number"] <= row["game_length"]
            or row["position_id"] != row["turn_number"]):
        raise ValueError("invalid pre-roll position timing or identifier")
    for column, dictionary in (("game_phase", "phases"), ("white_agent", "agents"),
                               ("brown_agent", "agents"), ("matchup_category", "categories")):
        if row[column] not in dictionaries[dictionary]:
            raise ValueError(f"unmapped diagnostic metadata: {column}")
    if row["game_phase"] not in (0, 1, 2, 3):
        raise ValueError("invalid game phase")
    return state


def load_split(root, split):
    """Load one verified existing split without opening other value partitions."""
    if split not in SPLITS:
        raise ValueError(f"unknown dataset split: {split}")
    root = Path(root)
    manifest_path = root / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported value dataset schema version")
    checksums = manifest["checksums"]
    prefix = split + "/"
    expected = sorted(name for name in checksums if name.startswith(prefix) and name.endswith(".parquet"))
    actual = sorted(str(path.relative_to(root)) for path in (root / split).glob("*.parquet"))
    if not expected or actual != expected:
        raise ValueError(f"{split} shard inventory differs from the manifest")
    paths = [_verified_file(root, relative, checksums) for relative in expected]
    metadata_path = _verified_file(root, "agent_metadata.json", checksums)
    metadata = json.loads(metadata_path.read_text())
    dictionaries = {key: _codes(metadata, key) for key in ("phases", "agents", "categories")}
    expected_count = manifest["split_sizes"][split]
    if type(expected_count) is not int or expected_count < 0:
        raise ValueError("manifest split count must be a nonnegative integer")

    files = [pq.ParquetFile(path) for path in paths]
    for source in files:
        if not source.schema_arrow.equals(VALUE_SCHEMA, check_metadata=False):
            raise ValueError("value shard schema differs from the pre-roll dataset schema")
    if sum(source.metadata.num_rows for source in files) != expected_count:
        raise ValueError(f"{split} row count differs from the manifest")

    x = np.empty((expected_count, INPUT_SIZE), dtype=np.float32)
    y = np.empty(expected_count, dtype=np.float32)
    phases = np.empty(expected_count, dtype=np.uint8)
    white_agents = np.empty(expected_count, dtype=np.uint16)
    brown_agents = np.empty(expected_count, dtype=np.uint16)
    categories = np.empty(expected_count, dtype=np.uint16)
    players = np.empty(expected_count, dtype=np.int8)
    game_ids, keys, positions = [], [], set()
    offset = 0
    for source in files:
        for batch in source.iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                state = _check_row(row, dictionaries)
                identifier = row["game_id"], row["position_id"]
                if identifier in positions:
                    raise ValueError("duplicate game and position identifier within split")
                positions.add(identifier)
                encoded = encode_state(state)
                x[offset, :48] = encoded.board.reshape(48)
                x[offset, 48:] = encoded.aux
                y[offset] = row["win_target"]
                phases[offset] = row["game_phase"]
                white_agents[offset] = row["white_agent"]
                brown_agents[offset] = row["brown_agent"]
                categories[offset] = row["matchup_category"]
                players[offset] = int(state.player)
                game_ids.append(row["game_id"])
                keys.append(normalized_key(game.state_key(state)))
                offset += 1
    x /= np.float32(15)
    return ValueSplit(x, y, np.asarray(game_ids, dtype=str), phases, white_agents, brown_agents,
                      categories, players, split, sha256(manifest_bytes).hexdigest(), tuple(keys))


def audit_splits(splits):
    """Check only supplied splits. Cross-split games and mirrored inputs must differ.

    A repeated board within one split is permitted. This routine accepts a
    train/validation mapping during model selection, then all four partitions
    once the selected checkpoint is fixed.
    """
    owners, games = {}, {}
    summaries = {}
    source = None
    for name, data in splits.items():
        if name not in SPLITS or name != data.split:
            raise ValueError("mapping name disagrees with the recorded split")
        if source is None:
            source = data.source_manifest_sha256
        elif source != data.source_manifest_sha256:
            raise ValueError("splits were loaded from different dataset manifests")
        size = len(data)
        if (data.x.dtype != np.float32 or data.y.dtype != np.float32
                or data.x.shape != (size, INPUT_SIZE) or data.y.shape != (size,)
                or not np.isfinite(data.x).all() or not np.isfinite(data.y).all()
                or not np.isin(data.y, (0, 1)).all()
                or len(data._normalized_keys) != size or len(data.game_ids) != size):
            raise ValueError("invalid value array shape, encoding, or labels")
        unique_games = set(data.game_ids.tolist())
        unique_inputs = set(data._normalized_keys)
        for identifier in unique_games:
            if identifier in games:
                raise ValueError(f"game appears in both {games[identifier]} and {name}: {identifier}")
            games[identifier] = name
        for key in unique_inputs:
            if key in owners:
                raise ValueError(f"normalized input appears in both {owners[key]} and {name}")
            owners[key] = name
        summaries[name] = {
            "positions": size, "games": len(unique_games), "unique_normalized_inputs": len(unique_inputs),
            "within_split_repeated_positions": size - len(unique_inputs),
            "wins": int(np.count_nonzero(data.y)), "losses": size - int(np.count_nonzero(data.y)),
        }
    return {
        "input_size": INPUT_SIZE, "input_encoding": INPUT_ENCODING,
        "source_manifest_sha256": source, "splits": summaries,
        "total_positions": sum(len(data) for data in splits.values()),
        "cross_split_game_overlap": 0, "cross_split_normalized_input_overlap": 0,
    }
