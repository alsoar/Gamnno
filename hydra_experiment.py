"""Reproducible, paired-color Hydra experiments with incremental result files."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import backgammon as game
from agents import AGENT_NAMES, create_agent
from agents.hydra import HydraConfig
from selfplay import DEFAULT_MAX_TURNS
from simulation import play_game


HYDRAS = ("hydra_lite", "hydra_search")
OPPONENTS = ("saboteur", "sprinter", "hoarder", "fortress", "optimizer")
HERE = Path(__file__).resolve().parent


def schedule(agents, opponents, games, seed, max_turns, config):
    """Both colors share a die seed; all Hydra versions share the same schedule."""
    if games < 2 or games % 2:
        raise ValueError("games must be a positive even number for color pairing")
    if max_turns < 1:
        raise ValueError("max_turns must be positive")
    if not agents or len(set(agents)) != len(agents) or any(a not in HYDRAS for a in agents):
        raise ValueError("choose distinct Hydra agents")
    if not opponents or len(set(opponents)) != len(opponents) or any(o not in AGENT_NAMES for o in opponents):
        raise ValueError("choose distinct historical opponents")
    jobs = []
    for agent in agents:
        for opponent in opponents:
            for index in range(games):
                # Stable even if opponents are reordered or a cohort is run separately.
                key = f"hydra-experiment/{seed}/{opponent}/{index // 2}"
                die_seed = int.from_bytes(sha256(key.encode()).digest()[:8], "big")
                jobs.append(dict(id=f"{agent}/{opponent}/{index}", agent=agent, opponent=opponent,
                                 hydra_color=1 if index % 2 == 0 else -1, seed=die_seed,
                                 max_turns=max_turns, config=config))
    return jobs


def execute(job):
    hydra = create_agent(job["agent"], job["config"])
    opponent = create_agent(job["opponent"])
    white, brown = (hydra, opponent) if job["hydra_color"] == game.WHITE else (opponent, hydra)
    started = perf_counter()
    result = play_game(white, brown, job["seed"], max_turns=job["max_turns"], game_id=job["id"])
    status = "unfinished" if result.winner is None else "win" if result.winner == job["hydra_color"] else "loss"
    return dict(id=job["id"], agent=job["agent"], opponent=job["opponent"], seed=job["seed"],
                hydra_color=job["hydra_color"], winner=result.winner, outcome=status, turns=result.turns,
                seconds=perf_counter() - started,
                white_stats=dict(result.white_stats), brown_stats=dict(result.brown_stats))


def summarize(records):
    groups = {}
    for record in records:
        key = (record["agent"], record["opponent"])
        group = groups.setdefault(key, dict(agent=key[0], opponent=key[1], games=0,
                                           wins=0, losses=0, unfinished=0, observed_turns=0,
                                           completed_turns=0, worker_seconds=0.0))
        group["games"] += 1
        group[{"win": "wins", "loss": "losses", "unfinished": "unfinished"}[record["outcome"]]] += 1
        group["observed_turns"] += record["turns"]
        group["worker_seconds"] += record["seconds"]
        if record["outcome"] != "unfinished":
            group["completed_turns"] += record["turns"]
    for group in groups.values():
        finished = group["wins"] + group["losses"]
        group["win_fraction_all_starts"] = group["wins"] / group["games"]
        group["mean_turns_completed_only"] = group["completed_turns"] / finished if finished else None
    return list(groups.values())


def markdown(report):
    lines = ["# Hydra development games", "",
             f"Status: **{report['status']}**. {report['completed_attempts']} of "
             f"{report['planned_games']} planned games were played to a win or the "
             f"{report['max_turns']:,}-player-turn limit.", "",
             "| Hydra | Opponent | Games | Wins | Losses | Unfinished |",
             "|---|---|---:|---:|---:|---:|"]
    for row in report["matchups"]:
        lines.append(f"| {row['agent']} | {row['opponent']} | {row['games']} | "
                     f"{row['wins']} | {row['losses']} | {row['unfinished']} |")
    lines.extend(["", "Wins and losses are from Hydra's perspective. Unfinished games are censored; "
                  "they have no assigned winner or draw label.", "",
                  f"There are only {report['games_per_matchup']} starts per pairing. Each two-game pair "
                  "swaps colors with the same dice seed, and both Hydra versions share the schedule. "
                  "These dependent, small samples check behavior and do not establish reliable relative strength.", "",
                  "HydraSearch uses the unchanged Saboteur as its opponent model for every matchup. "
                  f"Its candidate shortlist size is {report['hydra_config']['shortlist_size']}; "
                  "every evaluated child receives all 21 weighted rolls. Immediate wins and sole safe "
                  "children bypass reply evaluation. The next-roll bear-off score is a proxy, not an exact "
                  "two-turn win probability.", "",
                  "The companion JSON contains the complete schedule, outcomes, individual turn counts, "
                  "per-game measured runtime, behavior totals, configuration and execution source hashes.", ""])
    if "agents/__init__.py" not in report["source_sha256"]:
        lines.extend(["This experiment used the runner before an integrity fix added the agent factory to resume fingerprints. "
                      "The published game-policy code is unchanged from this experiment.", ""])
    lines.extend(["See [the strategy and reproduction guide](../../HYDRA.md) and "
                  "[the recorded-game recurrence analysis](../recurrence/REPORT.md).", ""])
    return "\n".join(lines)


def save(path, metadata, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: r["id"])
    payload = dict(metadata, status="complete" if len(records) == metadata["planned_games"] else "partial",
                   completed_attempts=len(records), matchups=summarize(ordered), games=ordered)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    path.with_suffix(".md").write_text(markdown(payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", choices=HYDRAS, default=HYDRAS)
    parser.add_argument("--opponents", nargs="+", choices=AGENT_NAMES, default=OPPONENTS)
    parser.add_argument("--games", type=int, default=2, help="starts per Hydra/opponent, even for color pairing")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--shortlist-size", type=int, default=4, help="Search candidates; 0 means all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("results/hydra/matchups.json"))
    args = parser.parse_args()
    if args.workers < 1 or args.shortlist_size < 0:
        parser.error("workers must be positive and shortlist-size nonnegative")
    config = asdict(HydraConfig(shortlist_size=args.shortlist_size or None))
    try:
        jobs = schedule(args.agents, args.opponents, args.games, args.seed, args.max_turns, config)
    except ValueError as error:
        parser.error(str(error))
    sources = ("rules.py", "limited_rules.py", "agents/__init__.py", "agents/hydra.py", "agents/policies.py", "backgammon.py", "game_state.py", "features.py",
               "heuristic.py", "simulation.py", "hydra_experiment.py")
    metadata = dict(schema_version=1, master_seed=args.seed, max_turns=args.max_turns,
                    games_per_matchup=args.games, agents=list(args.agents), opponents=list(args.opponents),
                    hydra_config=config, planned_games=len(jobs),
                    source_sha256={name: sha256((HERE / name).read_bytes()).hexdigest() for name in sources},
                    interpretation="Development experiment; paired colors share dice seeds and are not independent replicates. "
                                   "Unfinished games are censored, not losses or draws. Search always models Saboteur, "
                                   "including when the actual opponent is another strategy.")
    records = []
    if args.out.exists():
        prior = json.loads(args.out.read_text())
        if any(prior.get(key) != value for key, value in metadata.items()):
            parser.error("existing results use different code/configuration; choose a new --out path")
        records = prior["games"]
    done = {record["id"] for record in records}
    pending = [job for job in jobs if job["id"] not in done]
    save(args.out, metadata, records)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(execute, job): job for job in pending}
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            save(args.out, metadata, records)
            print(f"{len(records)}/{len(jobs)} {record['id']}: {record['outcome']}, "
                  f"{record['turns']} turns, {record['seconds']:.2f}s", flush=True)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
