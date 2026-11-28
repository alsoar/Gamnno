"""Paired-color evaluation of one frozen value checkpoint against fixed policies.

Example: python value_evaluation.py --games 10 --workers 4 --record-replays
Each pair shares a dice stream and swaps colors. Durable per-game records allow
resume after interruption; an interrupted game restarts from its original seed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

import backgammon as game
from agents import create_agent
from agents.hydra import HydraConfig
from selfplay import DEFAULT_MAX_TURNS
from simulation import _play


HERE = Path(__file__).resolve().parent
OPPONENTS = ("baseline", "hydra_lite", "hydra_search")
DEFAULT_SEED = 20261129
DEFAULT_MODEL = HERE / "models/pilot_value_v1/model.npz"
SOURCES = ("rules.py", "limited_rules.py", "agents/__init__.py", "agents/value.py", "value_network.py", "training.py",
           "agents/hydra.py", "agents/policies.py", "backgammon.py", "game_state.py",
           "features.py", "heuristic.py", "simulation.py", "selfplay.py",
           "training_data.py", "visualizer.py", "value_evaluation.py")


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _seed(namespace, *parts):
    key = "/".join(map(str, ("magnno-value-evaluation-v1", namespace, *parts)))
    return int.from_bytes(sha256(key.encode()).digest()[:8], "big")


def schedule(opponents=OPPONENTS, games=10, seed=DEFAULT_SEED, max_turns=DEFAULT_MAX_TURNS):
    """Return pairs stable under opponent reordering and separate cohort runs.

    Seeds use an evaluation-only hash namespace, not the dataset generation seeds.
    A start is one game, so the default gives five paired replicates per opponent.
    """
    if type(games) is not int or games < 2 or games % 2:
        raise ValueError("games must be a positive even number of starts per opponent")
    if type(seed) is not int or type(max_turns) is not int or max_turns < 1:
        raise ValueError("seed must be an integer and max_turns must be positive")
    if not opponents or len(set(opponents)) != len(opponents) or any(o not in OPPONENTS for o in opponents):
        raise ValueError("choose distinct opponents from " + ", ".join(OPPONENTS))
    return [dict(id=f"{opponent}-{index:04d}", opponent=opponent, pair=index // 2,
                 value_color=game.WHITE if index % 2 == 0 else game.BROWN,
                 seed=_seed("dice", seed, opponent, index // 2), max_turns=max_turns)
            for opponent in opponents for index in range(games)]


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _paths(out):
    base = out.parent / out.stem
    return {kind: base.with_name(base.name + "." + kind)
            for kind in ("games", "progress", "replays")}


def _fingerprint(metadata):
    return sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _verify_frozen(metadata, model_path):
    if _digest(model_path) != metadata["model_sha256"]:
        raise ValueError("model checkpoint changed; choose a new output for a new experiment")
    for name, expected in metadata["source_sha256"].items():
        if _digest(HERE / name) != expected:
            raise ValueError(f"source changed during evaluation: {name}")


class ProgressObserver:
    """No additional policy search; retain frames only when explicitly requested."""

    def __init__(self, job, path, *, record_replay=False):
        self.job, self.path, self.record_replay = job, Path(path), record_replay
        self.started = perf_counter()
        self.turns = []
        self.initial = self.final = None
        self.number = 0

    def _write(self, status, **extra):
        atomic_json(self.path, dict(id=self.job["id"], opponent=self.job["opponent"],
                    value_color=self.job["value_color"], seed=self.job["seed"],
                    completed_turns=self.number, max_turns=self.job["max_turns"],
                    elapsed_seconds=perf_counter() - self.started, status=status,
                    updated_at=datetime.now(timezone.utc).isoformat(), **extra))

    def opened(self, state):
        self.initial = self.final = state
        self._write("running", next_player=int(state.player))

    def before_roll(self, number, state):
        pass

    def chosen(self, number, state, dice, agent, candidate):
        self.number, self.final = number, candidate.turn.state
        if self.record_replay:
            from visualizer import _browser_color, _browser_move
            scratch = game._scratch(state)
            boards = []
            for move in candidate.turn.moves:
                game._push(scratch, move)
                boards.append([list(c) for c in game.to_legacy(game.deserialize_state(bytes(scratch)))])
            self.turns.append(dict(player=_browser_color(state.player), roll=list(dice),
                                   moves=[_browser_move(m) for m in candidate.turn.moves], boards=boards))
        if number % 100 == 0:
            self._write("running", next_player=int(self.final.player))

    def recording(self, winner):
        if winner is None or not self.record_replay:
            return None
        from visualizer import _browser_color
        white = "value_net" if self.job["value_color"] == game.WHITE else self.job["opponent"]
        brown = "value_net" if self.job["value_color"] == game.BROWN else self.job["opponent"]
        return dict(id=f"value-evaluation-{self.job['run_id']}-{self.job['id']}",
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    players=dict(white=white, brown=brown), seed=self.job["seed"], agent_framework=1,
                    opening=[list(c) for c in game.to_legacy(self.initial)], turns=self.turns,
                    winner=_browser_color(winner))


def execute(job, metadata, model_path, directories):
    """Run one game and persist its result before returning to the coordinator."""
    _verify_frozen(metadata, model_path)
    value = create_agent("value_net", {"model_path": str(model_path)})
    opponent_config = metadata["hydra_config"] if job["opponent"].startswith("hydra_") else None
    opponent = create_agent(job["opponent"], opponent_config)
    white, brown = (value, opponent) if job["value_color"] == game.WHITE else (opponent, value)
    observer = ProgressObserver(job, directories["progress"] / (job["id"] + ".json"),
                                record_replay=metadata["record_replays"])
    started = perf_counter()
    try:
        result = _play(white, brown, job["seed"], job["max_turns"], job["id"], 0, observer=observer)
        _verify_frozen(metadata, model_path)
        outcome = "unfinished" if result.winner is None else "win" if result.winner == job["value_color"] else "loss"
        record = dict(job, run_fingerprint=_fingerprint(metadata), winner=result.winner, outcome=outcome,
                      turns=result.turns, seconds=perf_counter() - started,
                      white_stats=dict(result.white_stats), brown_stats=dict(result.brown_stats),
                      initial_state=game.serialize_state(observer.initial).hex(),
                      final_state=game.serialize_state(observer.final).hex())
        replay = observer.recording(result.winner)
        if replay is not None:
            path = directories["replays"] / (job["id"] + ".json.gz")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(gzip.compress(json.dumps(replay, separators=(",", ":")).encode(), mtime=0))
            temporary.replace(path)
            record["replay_file"] = str(path.name)
            record["replay_sha256"] = _digest(path)
        atomic_json(directories["games"] / (job["id"] + ".json"), record)
        observer._write("finished", winner=result.winner, outcome=outcome)
        return record
    except Exception as error:
        observer._write("error", error=f"{type(error).__name__}: {error}")
        raise


def cluster_interval(records, *, seed, resamples=10000):
    """Percentile bootstrap of complete two-color pairs, never individual games.

    Partial pairs are excluded from this interval, but remain in raw outcome
    totals. Fewer than two full pairs cannot support a reported interval.
    """
    pairs = {}
    for row in records:
        pairs.setdefault(row["pair"], []).append(row)
    complete = [rows for _, rows in sorted(pairs.items())
                if len(rows) == 2 and {r["value_color"] for r in rows} == {game.WHITE, game.BROWN}]
    scores = np.asarray([sum(r["outcome"] == "win" for r in rows) / 2 for rows in complete], dtype=float)
    result = dict(method="paired-cluster percentile bootstrap", confidence=0.95,
                  pairs=len(scores), starts=2 * len(scores), resamples=resamples, seed=seed,
                  estimate=float(scores.mean()) if len(scores) else None, lower=None, upper=None)
    if len(scores) >= 2:
        draws = np.random.default_rng(seed).choice(scores, size=(resamples, len(scores))).mean(axis=1)
        result["lower"], result["upper"] = map(float, np.quantile(draws, (0.025, 0.975)))
    return result


def summarize(records, *, seed=DEFAULT_SEED):
    groups = []
    for opponent in OPPONENTS:
        rows = [r for r in records if r["opponent"] == opponent]
        if not rows:
            continue
        wins, losses, unfinished = (sum(r["outcome"] == status for r in rows)
                                     for status in ("win", "loss", "unfinished"))
        finished = [r for r in rows if r["outcome"] != "unfinished"]
        groups.append(dict(opponent=opponent, games=len(rows), wins=wins, losses=losses, unfinished=unfinished,
                           win_fraction_all_starts=wins / len(rows),
                           win_fraction_completed=wins / len(finished) if finished else None,
                           mean_turns_all_observed=sum(r["turns"] for r in rows) / len(rows),
                           mean_turns_completed_only=sum(r["turns"] for r in finished) / len(finished) if finished else None,
                           worker_seconds=sum(r["seconds"] for r in rows),
                           paired_win_fraction_interval=cluster_interval(rows, seed=_seed("bootstrap", seed, opponent))))
    return groups


def markdown(report):
    lines = ["# ValueNet evaluation", "", f"Status: **{report['status']}**. "
             f"{report['recorded_attempts']} of {report['planned_games']} starts have a recorded outcome.", "",
             "| Opponent | Starts | Wins | Losses | Unfinished | Wins / all starts | Pair bootstrap 95% interval |",
             "|---|---:|---:|---:|---:|---:|---| "]
    for row in report["matchups"]:
        interval = row["paired_win_fraction_interval"]
        ci = "insufficient complete pairs" if interval["lower"] is None else f"{interval['lower']:.0%}–{interval['upper']:.0%} ({interval['pairs']} pairs)"
        lines.append(f"| {row['opponent']} | {row['games']} | {row['wins']} | {row['losses']} | "
                     f"{row['unfinished']} | {row['win_fraction_all_starts']:.1%} | {ci} |")
    lines.extend(["", "Wins/losses are from ValueNet's perspective. Unfinished games reach the "
                  f"{report['max_turns']:,}-player-turn cap without a winner; they are neither draws nor losses. "
                  "The primary rate is wins divided by all starts. Completed-game-only rates in JSON are secondary and conditional on finishing.", "",
                  f"Each opponent has {report['games_per_opponent']} planned starts, paired by swapped colors "
                  "and a shared dice stream. The 95% percentile interval resamples whole two-game pairs "
                  "10,000 times; partial pairs are excluded from the interval. Five pairs is a very small "
                  "sample. An interval can be degenerate if all observed pairs agree, and does not establish "
                  "certainty or verified playing strength. These are individual matchup intervals, not simultaneous bounds.", "",
                  "The checkpoint was fixed before this evaluation; game results must not select or tune it. "
                  "It estimates outcomes in completed heuristic pilot games, not optimal-play probabilities. "
                  "HydraSearch retains its fixed Saboteur reply model and configured shortlist.", "",
                  "Game records and per-100-turn progress files are stored beside this report. On resume, "
                  "finished attempts are reused, while interrupted attempts restart from the same seed. "
                  "Checkpoint and source hashes must match. No unfinished game is imported into History.", ""])
    return "\n".join(lines)


def save(out, metadata, records):
    ordered = sorted(records, key=lambda r: r["id"])
    report = dict(metadata, status="complete" if len(records) == metadata["planned_games"] else "partial",
                  recorded_attempts=len(records), matchups=summarize(ordered, seed=metadata["master_seed"]), games=ordered)
    atomic_json(out, report)
    path = out.with_suffix(".md")
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(markdown(report), encoding="utf-8")
    temporary.replace(path)
    return report


def _validate_record(record, job, metadata):
    if any(record.get(key) != value for key, value in job.items()) or record.get("run_fingerprint") != _fingerprint(metadata):
        raise ValueError(f"incompatible game record: {job['id']}")
    winner = record.get("winner")
    expected = "unfinished" if winner is None else "win" if winner == job["value_color"] else "loss"
    turns = record.get("turns")
    if winner not in (None, game.WHITE, game.BROWN) or record.get("outcome") != expected or type(turns) is not int or not 1 <= turns <= job["max_turns"]:
        raise ValueError(f"invalid game outcome: {job['id']}")
    if winner is None and turns != job["max_turns"]:
        raise ValueError("unfinished record stopped before the specified turn cap")
    if game.winner(game.deserialize_state(bytes.fromhex(record["final_state"]))) != winner:
        raise ValueError("recorded winner differs from the terminal state")


def run(*, model_path=DEFAULT_MODEL, opponents=OPPONENTS, games=10, seed=DEFAULT_SEED,
        max_turns=DEFAULT_MAX_TURNS, workers=4, out=Path("results/value/evaluation.json"),
        shortlist_size=4, record_replays=False):
    """Execute or resume a fixed experiment. The default is 30 starts total."""
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    if type(shortlist_size) is not int or shortlist_size < 0:
        raise ValueError("shortlist_size must be nonnegative; zero evaluates all candidates")
    jobs = schedule(opponents, games, seed, max_turns)
    model_path, out = Path(model_path).resolve(), Path(out).resolve()
    config = asdict(HydraConfig(shortlist_size=shortlist_size or None))
    metadata = dict(schema_version=1, master_seed=seed, max_turns=max_turns,
                    games_per_opponent=games, opponents=list(opponents), planned_games=len(jobs),
                    model_sha256=_digest(model_path), model_filename=model_path.name,
                    source_sha256={name: _digest(HERE / name) for name in SOURCES},
                    hydra_config=config, record_replays=bool(record_replays),
                    seed_namespace="magnno-value-evaluation-v1", bootstrap_resamples=10000,
                    runtime=dict(python=platform.python_version(), numpy=np.__version__,
                                 system=platform.system(), machine=platform.machine()))
    run_id = _fingerprint(metadata)[:16]
    jobs = [dict(job, run_id=run_id) for job in jobs]
    directories = _paths(out)
    records = {}
    if out.exists():
        prior = json.loads(out.read_text())
        if any(prior.get(key) != value for key, value in metadata.items()):
            raise ValueError("existing results use different model/code/configuration; choose a new --out path")
        for record in prior["games"]:
            if record["id"] in records:
                raise ValueError("duplicate game id in report")
            records[record["id"]] = record
    expected = {job["id"]: job for job in jobs}
    for path in sorted(directories["games"].glob("*.json")):
        record = json.loads(path.read_text())
        if record["id"] in records and records[record["id"]] != record:
            raise ValueError("game file differs from the summary report")
        records[record["id"]] = record
    for game_id, record in records.items():
        if game_id not in expected:
            raise ValueError(f"unexpected saved game: {game_id}")
        _validate_record(record, expected[game_id], metadata)
        if record.get("replay_file"):
            path = directories["replays"] / record["replay_file"]
            if _digest(path) != record["replay_sha256"]:
                raise ValueError("saved replay differs from its recorded checksum")
    report = save(out, metadata, list(records.values()))
    pending = [job for job in jobs if job["id"] not in records]
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(execute, job, metadata, model_path, directories): job for job in pending}
            for future in as_completed(futures):
                record = future.result()
                _validate_record(record, expected[record["id"]], metadata)
                records[record["id"]] = record
                report = save(out, metadata, list(records.values()))
                print(f"{len(records)}/{len(jobs)} {record['id']}: {record['outcome']}, "
                      f"{record['turns']} turns, {record['seconds']:.2f}s", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=OPPONENTS)
    parser.add_argument("--games", type=int, default=10, help="even number of starts per opponent")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--workers", type=int, default=4, help="one to four processes")
    parser.add_argument("--shortlist-size", type=int, default=4, help="HydraSearch shortlist; zero means all")
    parser.add_argument("--record-replays", action="store_true", help="write History-compatible completed game files")
    parser.add_argument("--out", type=Path, default=Path("results/value/evaluation.json"))
    args = parser.parse_args()
    try:
        run(model_path=args.model, opponents=args.opponents, games=args.games, seed=args.seed,
            max_turns=args.max_turns, workers=args.workers, out=args.out,
            shortlist_size=args.shortlist_size, record_replays=args.record_replays)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
