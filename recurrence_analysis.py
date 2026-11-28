"""Diagnose observed recurrence and capped completion from portable game archives.

Run python recurrence_analysis.py DATASET --output results/recurrence.
Reads Parquet and compressed trajectories without the writer's SQLite checkpoint.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from struct import Struct

import pyarrow.parquet as pq

import backgammon as game
from agents import AGENT_NAMES
from synthetic_audit import distribution
from synthetic_game import iter_trajectory


CHECKPOINTS = (100, 250, 500, 1000, 2000)
_POINTS = Struct("24b")
_POLICY_CODES = {name: code for code, name in enumerate(AGENT_NAMES)}
CATALOG_COLUMNS = (
    "game_id", "slot_id", "attempt", "generation_seed", "white_agent", "brown_agent",
    "white_meta", "brown_meta", "opener", "winner", "turns", "initial", "final",
    "policy_trace", "trajectory_file", "trajectory_offset", "trajectory_size",
)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def empirical_survival(completed, censored, checkpoints=CHECKPOINTS, *, horizon=None):
    """Observed noncompletion, with bounds for censoring before a checkpoint.

    A win on ply t has finished by t. A capped game of length t is known
    unfinished through t. A cap below t leaves its status at t unknown.
    No extrapolation or population confidence interval is fitted.
    """
    total = sum(completed.values()) + sum(censored.values())
    last_observed = max((*completed, *censored), default=0) if horizon is None else horizon
    output = []
    for turn in checkpoints:
        if turn > last_observed:
            continue
        finished = sum(n for length, n in completed.items() if length <= turn)
        later = sum(n for length, n in completed.items() if length > turn)
        still_censored = sum(n for length, n in censored.items() if length >= turn)
        unknown = sum(n for length, n in censored.items() if length < turn)
        survivors = later + still_censored
        output.append({
            "turn": turn, "games": total, "completed_by_turn": finished,
            "known_unfinished_through_turn": survivors, "censored_before_turn": unknown,
            "survival_fraction": _ratio(survivors, total) if not unknown else None,
            "survival_lower_bound": _ratio(survivors, total),
            "survival_upper_bound": _ratio(survivors + unknown, total),
            "later_observed_completions": later,
            "completion_fraction_after_turn_among_known_survivors": _ratio(later, survivors),
        })
    return output


def progress_features(raw):
    """Each color's (outsiders, pips to home half, leader-to-exit, bar).

    Bars count as outsiders 13 pips from the home half, matching
    features.side_features. The leader distance is zero after a bear-off.
    """
    board = _POINTS.unpack_from(raw)
    outside = [raw[24], raw[25]]
    distance = [13 * raw[24], 13 * raw[25]]
    leader = [25, 25]
    checkers = [raw[24], raw[25]]
    for index, value in enumerate(board):
        if not value:
            continue
        color = 0 if value > 0 else 1
        count = abs(value)
        relative = index if color == 0 else 23 - index
        checkers[color] += count
        leader[color] = min(leader[color], 24 - relative)
        if relative < 12:
            outside[color] += count
            distance[color] += count * (12 - relative)
    for color in range(2):
        if checkers[color] < 15:
            leader[color] = 0
    return tuple((outside[c], distance[c], leader[c], raw[24 + c]) for c in range(2))


@dataclass
class Recurrence:
    """One game's exact observed turn starts, with no cross-game state mixing."""
    seen: dict = field(default_factory=dict)
    gaps: Counter = field(default_factory=Counter)
    observations: int = 0
    first_repeat_turn: object = None
    first: object = None
    best: object = None
    final_progress: object = None
    last_improvement: list = field(default_factory=lambda: [0, 0])
    eligible_starts: list = field(default_factory=lambda: [0, 0])
    bar_sum: list = field(default_factory=lambda: [0, 0])
    best_improvements: list = field(default_factory=lambda: [0, 0])

    def add(self, state, turn_number):
        if turn_number != self.observations + 1:
            raise ValueError("turn starts must be consecutive and one-based")
        raw = game.state_key(state)
        existing = self.seen.get(raw)
        if existing is None:
            progress = progress_features(raw)
            self.seen[raw] = [1, turn_number, turn_number, progress]
        else:
            self.gaps[turn_number - existing[2]] += 1
            existing[0] += 1
            existing[2] = turn_number
            progress = existing[3]
            if self.first_repeat_turn is None:
                self.first_repeat_turn = turn_number
        self.observations += 1
        self.observe_progress(progress, turn_number - 1)
        for color in range(2):
            self.eligible_starts[color] += progress[color][0] == 0
            self.bar_sum[color] += progress[color][3]

    def observe_progress(self, progress, elapsed):
        if self.first is None:
            self.first = progress
            self.best = [p[:3] for p in progress]
        for color in range(2):
            if progress[color][:3] < self.best[color]:
                self.best[color] = progress[color][:3]
                self.last_improvement[color] = elapsed
                self.best_improvements[color] += 1
        self.final_progress = progress

    def result(self, final_state):
        if not self.seen:
            raise ValueError("a recurrence record needs at least one turn")
        self.observe_progress(progress_features(game.state_key(final_state)), self.observations)
        most_key = max(self.seen, key=lambda key: (self.seen[key][0], -self.seen[key][1]))
        most = self.seen[most_key]
        sides = []
        for color in range(2):
            sides.append({
                "initial_outside": self.first[color][0], "final_outside": self.final_progress[color][0],
                "best_outside": self.best[color][0], "final_distance_to_home_half": self.final_progress[color][1],
                "best_distance_at_best_outside": self.best[color][1],
                "final_leading_distance": self.final_progress[color][2],
                "eligible_turn_starts": self.eligible_starts[color],
                "bar_sum_over_turn_starts": self.bar_sum[color],
                "strict_progress_records": self.best_improvements[color],
                "plies_since_last_strict_progress": self.observations - self.last_improvement[color],
            })
        return {
            "turn_start_observations": self.observations, "distinct_states": len(self.seen),
            "repeat_visits": self.observations - len(self.seen),
            "repeated_distinct_states": sum(row[0] > 1 for row in self.seen.values()),
            "maximum_state_visits": most[0], "first_repeat_turn": self.first_repeat_turn,
            "recurrence_gap_histogram": dict(sorted(self.gaps.items())), "sides": sides,
            "most_visited_state": {"state_hex": most_key.hex(), "visits": most[0],
                                   "first_turn": most[1], "last_turn": most[2]},
        }


def analyze_trajectory(entry, blob):
    """Decode a recorded game and check catalog/trajectory agreement."""
    tracker = Recurrence()
    captures = self_captures = backward_moves = passes = 0
    final = None
    for ply in iter_trajectory(blob):
        if ply.number == 1 and game.state_key(ply.state) != entry["initial"]:
            raise ValueError("catalog opening differs from trajectory")
        expected_policy = entry["white_agent"] if ply.state.player == game.WHITE else entry["brown_agent"]
        if ply.policy_code != _POLICY_CODES[expected_policy]:
            raise ValueError("fixed-pure trajectory selected another policy")
        if ply.number > len(entry["policy_trace"]) or entry["policy_trace"][ply.number - 1] != ply.policy_code:
            raise ValueError("catalog policy trace differs from trajectory")
        tracker.add(ply.state, ply.number)
        captures += ply.captures
        self_captures += ply.self_captures
        backward_moves += sum(m.checker != int(ply.state.player) for m in ply.moves)
        passes += not ply.moves
        final = ply.after
    if (tracker.observations != entry["turns"] or final is None
            or len(entry["policy_trace"]) != entry["turns"]
            or game.state_key(final) != entry["final"] or game.winner(final) != entry["winner"]):
        raise ValueError("catalog result differs from trajectory")
    result = tracker.result(final)
    result.update(captures=captures, self_captures=self_captures, backward_moves=backward_moves, passes=passes)
    return result


@dataclass
class Aggregate:
    completed: Counter = field(default_factory=Counter)
    censored: Counter = field(default_factory=Counter)
    metrics: dict = field(default_factory=lambda: defaultdict(Counter))
    sides: dict = field(default_factory=lambda: defaultdict(lambda: defaultdict(Counter)))
    gaps: Counter = field(default_factory=Counter)
    examples: list = field(default_factory=list)
    outcomes: Counter = field(default_factory=Counter)
    colors: Counter = field(default_factory=Counter)
    games_with_recurrence: int = 0
    observed_trajectories: int = 0
    repeated_visits: int = 0
    observations: int = 0
    unique_states_within_games: int = 0

    def add(self, entry, measured, focal, outcome):
        (self.censored if entry["winner"] is None else self.completed)[entry["turns"]] += 1
        self.outcomes[outcome] += 1
        self.colors["white"] += entry["white_agent"] == focal
        self.colors["brown"] += entry["brown_agent"] == focal
        if measured is None:
            return
        self.observed_trajectories += 1
        self.games_with_recurrence += bool(measured["repeat_visits"])
        self.repeated_visits += measured["repeat_visits"]
        self.observations += measured["turn_start_observations"]
        self.unique_states_within_games += measured["distinct_states"]
        for key in ("distinct_states", "repeat_visits", "repeated_distinct_states", "maximum_state_visits",
                    "first_repeat_turn", "captures", "self_captures", "backward_moves", "passes"):
            if measured[key] is not None:
                self.metrics[key][measured[key]] += 1
        self.gaps.update(measured["recurrence_gap_histogram"])
        for color, name in enumerate((entry["white_agent"], entry["brown_agent"])):
            role = "focal" if name == focal else "opponent"
            for key, value in measured["sides"][color].items():
                self.sides[role][key][value] += 1
        example = dict(game_id=entry["game_id"], white=entry["white_agent"], brown=entry["brown_agent"],
                       winner=entry["winner"], turns=entry["turns"], attempt=entry["attempt"],
                       repeat_visits=measured["repeat_visits"], **measured["most_visited_state"])
        self.examples.append(example)
        self.examples.sort(key=lambda x: (-x["visits"], -x["repeat_visits"], x["game_id"]))
        del self.examples[3:]

    def report(self, horizon=None):
        total = sum(self.completed.values()) + sum(self.censored.values())
        ncomplete = sum(self.completed.values())
        return {
            "games": total, "completed": ncomplete, "unfinished": total - ncomplete,
            "completion_fraction": _ratio(ncomplete, total), "outcomes": dict(sorted(self.outcomes.items())),
            "focal_seat_appearances": dict(self.colors), "observed_trajectories": self.observed_trajectories,
            "length_completed": distribution(self.completed), "length_unfinished": distribution(self.censored),
            "survival": empirical_survival(self.completed, self.censored, horizon=horizon),
            "games_with_recurrence": self.games_with_recurrence,
            "game_recurrence_fraction": _ratio(self.games_with_recurrence, self.observed_trajectories),
            "turn_start_observations": self.observations, "repeat_visits": self.repeated_visits,
            "repeat_visit_fraction": _ratio(self.repeated_visits, self.observations),
            "distinct_states_summed_within_games": self.unique_states_within_games,
            "per_game": {key: distribution(value) for key, value in sorted(self.metrics.items())},
            "recurrence_gaps": distribution(self.gaps),
            "progress": {role: {key: distribution(value) for key, value in sorted(metrics.items())}
                         for role, metrics in sorted(self.sides.items())},
            "most_recurrent_examples": self.examples,
        }


def _cohort(entry):
    white, brown = entry["white_agent"], entry["brown_agent"]
    for metadata, agent in ((entry["white_meta"], white), (entry["brown_meta"], brown)):
        meta = json.loads(metadata)
        if meta.get("kind") != "pure" or meta.get("base") != agent:
            return None
    if "saboteur" in (white, brown):
        other = brown if white == "saboteur" else white
        return "saboteur_vs_" + other, "saboteur", other
    if white == brown == "sprinter":
        return "sprinter_vs_sprinter", "sprinter", "sprinter"
    return None


def _outcome(entry, focal):
    winner = entry["winner"]
    if winner is None:
        return "unfinished"
    if entry["white_agent"] == entry["brown_agent"]:
        return "white_win" if winner == game.WHITE else "brown_win"
    name = entry["white_agent"] if winner == game.WHITE else entry["brown_agent"]
    return "win" if name == focal else "loss"


def _digest(path):
    value = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def analyze(dataset, *, progress=None):
    root = Path(dataset)
    manifest = json.loads((root / "manifest.json").read_text())
    hashes = manifest["checksums"]
    catalog_files = sorted((root / "games").glob("part-*.parquet"))
    expected_catalog = {name for name in hashes if name.startswith("games/part-") and name.endswith(".parquet")}
    if {str(path.relative_to(root)) for path in catalog_files} != expected_catalog:
        raise ValueError("portable catalog shards differ from the manifest inventory")
    verified = set()
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(Aggregate)))
    slots = defaultdict(set)
    coverage = Counter()
    seeds = set()
    identifiers = set()
    checked_records = sha256()

    def verify(path):
        relative = str(path.relative_to(root))
        if relative not in verified:
            if _digest(path) != hashes.get(relative):
                raise ValueError(f"checksum differs for {relative}")
            verified.add(relative)

    for shard in catalog_files:
        verify(shard)
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=128, columns=CATALOG_COLUMNS):
            for entry in batch.to_pylist():
                coverage["catalog_games"] += 1
                selected = _cohort(entry)
                if selected is None:
                    continue
                name, focal, opponent = selected
                coverage["selected_games"] += 1
                if entry["game_id"] in identifiers or entry["generation_seed"] in seeds:
                    raise ValueError("selected catalog repeats a game id or generation seed")
                identifiers.add(entry["game_id"])
                seeds.add(entry["generation_seed"])
                measured = None
                file = entry["trajectory_file"]
                if file is not None:
                    path = root / file
                    if path.resolve().parent != (root / "trajectories").resolve():
                        raise ValueError("trajectory path is outside the archive")
                    verify(path)
                    with path.open("rb") as stream:
                        stream.seek(entry["trajectory_offset"])
                        blob = stream.read(entry["trajectory_size"])
                    if len(blob) != entry["trajectory_size"]:
                        raise ValueError("truncated archived game")
                    measured = analyze_trajectory(entry, blob)
                    coverage["analyzed_trajectories"] += 1
                    coverage["analyzed_turns"] += entry["turns"]
                    checked_records.update(entry["game_id"].encode() + b"\0" + sha256(blob).digest())
                else:
                    coverage["missing_trajectories"] += 1
                outcome = _outcome(entry, focal)
                cohorts = ["all_attempts"] + (["initial_attempts"] if entry["attempt"] == 0 else [])
                for cohort in cohorts:
                    slots[cohort, name].add(entry["slot_id"])
                    groups[cohort][name]["all"].add(entry, measured, focal, outcome)
                    groups[cohort][name][outcome].add(entry, measured, focal, outcome)
                if progress and coverage["selected_games"] % 250 == 0:
                    progress(dict(coverage))
    if coverage["catalog_games"] != manifest.get("attempted_games", coverage["catalog_games"]):
        raise ValueError("portable catalog game count differs from manifest")
    reports = {}
    for cohort, matchups in sorted(groups.items()):
        reports[cohort] = {}
        for name, results in sorted(matchups.items()):
            reports[cohort][name] = {
                "distinct_allocation_slots": len(slots[cohort, name]),
                "by_outcome": {key: aggregate.report(manifest["config"]["plan"]["max_turns"])
                               for key, aggregate in sorted(results.items())},
            }
    return {
        "analysis_version": 1, "source_manifest_sha256": _digest(root / "manifest.json"),
        "source_rule_sha256": manifest["config"]["software"]["rule_sha256"],
        "source_decision_sha256": manifest["config"]["software"]["decision_sha256"],
        "source_cap": manifest["config"]["plan"]["max_turns"],
        "checked_selected_records_sha256": checked_records.hexdigest(), "coverage": dict(coverage),
        "verified_portable_files": len(verified), "cohorts": reports,
        "methods": {
            "selection": "Both seat metadata records have kind=pure. Select every Saboteur pairing and Sprinter self-play.",
            "state_key": "Exact 27-byte physical board, White bar, Brown bar, player to move. No color normalization.",
            "recurrence": "Observe the state at each recorded turn start. A repeat is an additional visit to an identical key within the same game.",
            "gaps": "Ply difference between consecutive visits to each identical key. These are observed return times, not proven deterministic cycles.",
            "opening": "Turn one is included with its actual opener, which is determined by the opening roll. Later starts precede fresh rolls. Final afterstates are excluded from recurrence counts.",
            "progress": "Track the lexicographically smallest (outsiders including bar, pips to the home half, leading checker distance to exit) seen for each color. Compare the final afterstate too. Time since progress measures plies since the last strict improvement.",
            "survival": "At t, count games without a bear-off through ply t. Wins exactly at t have finished. Earlier censored games produce bounds. Omit checkpoints beyond observed follow-up.",
            "validation": "Verify portable file checksums, decode with the existing trajectory reader, and compare catalog outcomes and fixed policy traces. Prior dataset audit validated move legality. This analysis does not regenerate policy choices.",
            "limits": "Finite capped, deliberately allocated attempts establish observed recurrence and censoring only. Repeated states do not prove a closed communicating class or positive-probability nontermination. Retries share allocation slots and rotate pairing catalogs; they are not an independent random population sample.",
        },
    }


def _percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def markdown(report):
    all_groups = report["cohorts"].get("all_attempts", {})
    saboteur = [g["by_outcome"]["all"] for name, g in all_groups.items() if name.startswith("saboteur_vs_")]
    attempts = sum(g["games"] for g in saboteur)
    completed = sum(g["completed"] for g in saboteur)
    cross_wins = sum(g["outcomes"].get("win", 0) for g in saboteur)
    cross_losses = sum(g["outcomes"].get("loss", 0) for g in saboteur)
    lines = [
        "# Saboteur recurrence and observed completion",
        "",
        f"Of {attempts:,} recorded fixed-pure Saboteur games, {completed:,} completed "
        f"({_percent(_ratio(completed, attempts))}) and {attempts - completed:,} reached the turn cap.",
        "",
        f"Among {cross_wins + cross_losses:,} completed cross-policy games, Saboteur won {cross_wins:,} "
        f"({_percent(_ratio(cross_wins, cross_wins + cross_losses))}). That win rate is conditional on completion.",
        "",
        f"The portable pilot contains {report['coverage']['catalog_games']:,} attempts. This analysis covers "
        f"{report['coverage']['selected_games']:,} fixed-pure games and "
        f"{report['coverage'].get('analyzed_turns', 0):,} recorded player turns. The cap was "
        f"{report['source_cap']:,} turns. Sprinter self-play provides a race-oriented control.",
        "",
        "Both seats must use a fixed pure policy. Mixture and noisy wrappers are excluded even when they happened to select Saboteur. "
        "A win or loss is from Saboteur's perspective for cross-policy games. Self-play results show White and Brown wins as W/B.",
        "",
        "## Observed results",
        "",
        "| Pairing | Attempts | Completed | Wins/losses | Capped | Games with a repeated state | Repeated visits | Largest state visit count |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in all_groups.items():
        a = group["by_outcome"]["all"]
        maximum = a["per_game"].get("maximum_state_visits", {}).get("max")
        results = a["outcomes"]
        players = name.split("_vs_")
        wins_losses = (f"{results.get('white_win', 0)}W/{results.get('brown_win', 0)}B" if players[0] == players[1]
                       else f"{results.get('win', 0)}/{results.get('loss', 0)}")
        lines.append(f"| {name.replace('_vs_', ' vs ')} | {a['games']:,} | {a['completed']:,} | {wins_losses} | {a['unfinished']:,} "
                     f"| {_percent(a['game_recurrence_fraction'])} | {_percent(a['repeat_visit_fraction'])} | {maximum} |")
    lines.extend([
        "",
        "A repeated state matches all 24 physical point counts, both bars, and the player to move. "
        "The count includes the opening state with its actual die-determined opener. All later turn starts precede a fresh roll. "
        "The last afterstate is used for progress measurements and excluded from recurrence counts. "
        "Return gaps compare consecutive visits to the same state within one game.",
        "",
        "## Survival within the observed window",
        "",
        "Each entry is the fraction of attempts still unfinished after the indicated number of player turns. "
        "A game winning on that exact turn counts as completed. The analysis makes no estimate beyond observed follow-up.",
        "",
        "| Pairing | 100 | 250 | 500 | 1,000 | 2,000 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, group in all_groups.items():
        curve = {item["turn"]: item for item in group["by_outcome"]["all"]["survival"]}
        values = []
        for turn in CHECKPOINTS:
            row = curve.get(turn)
            if row is None:
                values.append("—")
            elif row["survival_fraction"] is None:
                values.append(f"{_percent(row['survival_lower_bound'])}–{_percent(row['survival_upper_bound'])}")
            else:
                values.append(_percent(row["survival_fraction"]))
        lines.append("| " + name.replace("_vs_", " vs ") + " | " + " | ".join(values) + " |")
    lines.extend([
        "",
        "## Completion conditioning and progress",
        "",
        "The binary training records include only attempts that reached a real bear-off. Each capped attempt contributes zero binary labels. "
        "The completion fractions above therefore quantify which fixed-policy games enter that training population. "
        "They do not measure an uncapped winning probability.",
        "",
        "| Pairing | Initial attempts completed | All attempts completed | Median capped plies since focal policy best progress | Median capped final outsiders |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, group in all_groups.items():
        initial = report["cohorts"].get("initial_attempts", {}).get(name, {}).get("by_outcome", {}).get("all", {})
        capped = group["by_outcome"].get("unfinished", {}).get("progress", {}).get("focal", {})
        stale = capped.get("plies_since_last_strict_progress", {}).get("median")
        outside = capped.get("final_outside", {}).get("median")
        lines.append(f"| {name.replace('_vs_', ' vs ')} | {_percent(initial.get('completion_fraction'))} | "
                     f"{_percent(group['by_outcome']['all']['completion_fraction'])} | "
                     f"{stale if stale is not None else '—'} | {outside if outside is not None else '—'} |")
    lines.extend([
        "",
        "Progress is the best observed tuple of outsider count, total pips to the home half, and leading-checker distance to the exit, "
        "compared in that order. Bars count as outsiders 13 pips from the home half. The accompanying JSON preserves final and best outsider counts, "
        "eligibility observations, bar occupancy, first repeats, return-gap distributions, and exact recurring-state examples separately for wins, losses, and capped games.",
        "First-repeat timing is conditional on games that repeat. Self-play progress distributions pool both seats, contributing two observations per game.",
        "",
        "The initial-attempt comparison removes replacement attempts from the same allocation slots. It still reflects the planned matchup allocation. "
        "Repeated attempts have distinct seeds, but the retry catalog and stopping rules influence the realized opponent mix.",
        "",
        "## Limits of the evidence",
        "",
        "An observed return to the same state does not establish a closed communicating class or positive-probability nontermination. "
        "Later dice can select an exit from a recurring region. These finite capped records cannot determine whether every game eventually terminates. "
        "Long gaps without a new progress record are descriptive and do not prove that future progress is impossible.",
        "",
        f"All {report['coverage'].get('analyzed_trajectories', 0):,} selected archived games were read from portable files. "
        f"{report['coverage'].get('missing_trajectories', 0):,} selected games lacked a trajectory. "
        "Portable checksums, recorded results, and pure-policy traces were checked. The existing dataset audit supplies move-legality validation.",
        "",
        f"Source manifest SHA-256 is {report['source_manifest_sha256']}.",
        "",
        "Reproduce from the source directory with",
        "",
        chr(96) * 3 + "sh",
        "python recurrence_analysis.py datasets/synthetic_v1/pilot --output results/recurrence",
        chr(96) * 3,
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/recurrence"))
    args = parser.parse_args()
    report = analyze(args.dataset, progress=lambda c: print(
        f"Read {c['selected_games']:,} selected games and {c.get('analyzed_turns', 0):,} turns.", flush=True))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (args.output / "REPORT.md").write_text(markdown(report))
    print(f"Saved recurrence analysis for {report['coverage']['selected_games']:,} games to {args.output}.")


if __name__ == "__main__":
    main()
