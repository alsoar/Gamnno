"""Matched Saboteur games under classic and limited-backward magnno rules.

Ten starts per opponent: five dice seeds, each with both color assignments,
under each ruleset. All trajectories, including capped attempts, are retained.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np

import backgammon as game
from agents import AGENT_NAMES, create_agent
from rules import CLASSIC_V1, BACKWARD_CAP_V2, use_rules
from selfplay import DEFAULT_MAX_TURNS
from simulation import _play

HERE = Path(__file__).resolve().parent
RULESETS = (CLASSIC_V1, BACKWARD_CAP_V2)
OPPONENTS = tuple(name for name in AGENT_NAMES if name != 'saboteur')
SOURCES = ('rules.py', 'limited_rules.py', 'backgammon.py', 'game_state.py', 'heuristic.py',
           'features.py', 'agents/__init__.py', 'agents/policies.py', 'simulation.py',
           'selfplay.py', 'training_data.py', 'rule_experiment.py')


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def schedule(opponents=OPPONENTS, games=10, seed=20261128, max_turns=DEFAULT_MAX_TURNS):
    if type(games) is not int or games < 2 or games % 2:
        raise ValueError('games must be a positive even number of starts per opponent and ruleset')
    if type(seed) is not int or type(max_turns) is not int or max_turns < 1:
        raise ValueError('seed must be an integer and max_turns positive')
    if not opponents or len(set(opponents)) != len(opponents) or any(o not in OPPONENTS for o in opponents):
        raise ValueError('choose distinct original non-Saboteur opponents')
    jobs = []
    for opponent in opponents:
        for pair in range(games // 2):
            key = f'magnno-backward-cap-experiment-v1/{seed}/{opponent}/{pair}'
            die_seed = int.from_bytes(sha256(key.encode()).digest()[:8], 'big')
            for color in (game.WHITE, game.BROWN):
                for rule in RULESETS:
                    jobs.append(dict(id=f'{rule}-{opponent}-{pair:04d}-{color:+d}', rule_id=rule,
                                     opponent=opponent, pair=pair, saboteur_color=color,
                                     seed=die_seed, max_turns=max_turns))
    return jobs


def verify_sources(metadata):
    for name, expected in metadata['source_sha256'].items():
        if digest(HERE / name) != expected:
            raise ValueError(f'experiment source changed: {name}; use a new output path')


def fingerprint(metadata):
    return sha256(json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_record(row, job, metadata, directories):
    if row.get('run_fingerprint') != fingerprint(metadata) or any(row.get(k) != v for k,v in job.items()):
        raise ValueError('durable record does not match this experiment')
    archive = directories['trajectories'] / (job['id'] + '.json.gz')
    if row.get('trajectory_file') != archive.name or not archive.exists() or digest(archive) != row['trajectory_sha256']:
        raise ValueError('durable trajectory is missing or changed')
    replay = json.loads(gzip.decompress(archive.read_bytes()))
    final = game.deserialize_state(bytes.fromhex(row['final']))
    winner = game.winner(final)
    expected = 'unfinished' if winner is None else 'win' if winner == job['saboteur_color'] else 'loss'
    roles = dict(white='saboteur' if job['saboteur_color'] == game.WHITE else job['opponent'],
                 brown='saboteur' if job['saboteur_color'] == game.BROWN else job['opponent'])
    valid = (row['outcome'] == expected and row['winner'] == winner and replay['winner'] == winner
             and replay['rule_id'] == job['rule_id'] and replay['id'] == job['id']
             and replay['seed'] == job['seed'] and replay['players'] == roles
             and row['initial'] == replay['initial'] and 1 <= row['turns'] <= job['max_turns']
             and row['turns'] == len(replay['turns']) and replay['turns'][-1]['after'] == row['final']
             and (winner is not None or row['turns'] == job['max_turns']))
    if not valid:
        raise ValueError('durable outcome or trajectory metadata is inconsistent')


def paths(out):
    out = Path(out)
    return {kind: out.parent / (out.stem + '.' + kind) for kind in ('games', 'progress', 'trajectories')}


class Recorder:
    def __init__(self, job, destination):
        self.job, self.destination = job, destination
        self.initial = self.final = None
        self.turns = []
        self.behavior = {game.WHITE: Counter(), game.BROWN: Counter()}
        self.started = perf_counter()
    def progress(self, status, **extra):
        atomic_json(self.destination, dict(id=self.job['id'], rule_id=self.job['rule_id'], status=status,
                    turns=len(self.turns), seconds=perf_counter()-self.started, **extra))
    def opened(self, state):
        self.initial = self.final = state
        self.progress('running')
    def before_roll(self, number, state):
        pass
    def chosen(self, number, state, dice, agent, candidate):
        turn = candidate.turn
        # Validate the policy output with the active rules, including path-dependent caps.
        if game.apply_turn(state, dice, turn.moves) != turn.state:
            raise ValueError('chosen turn does not match the rules engine')
        actor = int(state.player)
        budget = 4 if dice[0] == dice[1] else 2
        backward = sum(move.checker != actor for move in turn.moves)
        forward = len(turn.moves) - backward
        if candidate.backward_moves != backward:
            raise ValueError('feature backward count disagrees with moves')
        self.behavior[actor].update(rolls=1, doubles=int(budget == 4), unused_dice=budget-len(turn.moves),
            full_roll_backward=int(backward == budget and forward == 0),
            backward_only=int(backward > 0 and forward == 0),
            two_back_on_doubles=int(budget == 4 and backward == 2),
            own_move_turns=int(forward > 0), passes=int(not turn.moves),
            **{f'backward_count_{backward}': 1})
        self.turns.append(dict(player=actor, roll=list(dice), moves=[list(m) for m in turn.moves],
                               after=game.serialize_state(turn.state).hex()))
        self.final = turn.state
        if number % 100 == 0:
            self.progress('running')


def execute(job, metadata, directories):
    verify_sources(metadata)
    observer = Recorder(job, directories['progress'] / (job['id'] + '.json'))
    started = perf_counter()
    try:
        with use_rules(job['rule_id']):
            saboteur, other = create_agent('saboteur'), create_agent(job['opponent'])
            white, brown = (saboteur, other) if job['saboteur_color'] == game.WHITE else (other, saboteur)
            result = _play(white, brown, job['seed'], job['max_turns'], job['id'], 0, observer=observer)
        verify_sources(metadata)
        outcome = 'unfinished' if result.winner is None else 'win' if result.winner == job['saboteur_color'] else 'loss'
        archive = dict(schema_version=1, rule_id=job['rule_id'], id=job['id'], seed=job['seed'],
                       players=dict(white=white.name, brown=brown.name), winner=result.winner,
                       initial=game.serialize_state(observer.initial).hex(), turns=observer.turns)
        packed = gzip.compress(json.dumps(archive, separators=(',', ':')).encode(), mtime=0)
        archive_path = directories['trajectories'] / (job['id'] + '.json.gz')
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        temp = archive_path.with_suffix('.tmp')
        temp.write_bytes(packed); temp.replace(archive_path)
        record = dict(job, run_fingerprint=fingerprint(metadata), outcome=outcome, winner=result.winner,
                      turns=result.turns, seconds=perf_counter()-started,
                      white_stats=dict(result.white_stats), brown_stats=dict(result.brown_stats),
                      white_behavior=dict(observer.behavior[game.WHITE]), brown_behavior=dict(observer.behavior[game.BROWN]),
                      initial=game.serialize_state(observer.initial).hex(), final=game.serialize_state(observer.final).hex(),
                      trajectory_file=archive_path.name, trajectory_sha256=sha256(packed).hexdigest())
        atomic_json(directories['games'] / (job['id'] + '.json'), record)
        observer.progress('finished', outcome=outcome)
        return record
    except Exception as error:
        observer.progress('error', error=f'{type(error).__name__}: {error}')
        raise


def summarize(records):
    output = []
    for rule in RULESETS:
        for opponent in ('all',) + OPPONENTS:
            rows = [r for r in records if r['rule_id'] == rule and (opponent == 'all' or r['opponent'] == opponent)]
            if not rows:
                continue
            finished = [r for r in rows if r['winner'] is not None]
            sab_stats, opp_stats, sab_behavior, opp_behavior = Counter(), Counter(), Counter(), Counter()
            for row in rows:
                own, other = ('white', 'brown') if row['saboteur_color'] == game.WHITE else ('brown', 'white')
                sab_stats.update(row[own + '_stats']); opp_stats.update(row[other + '_stats'])
                sab_behavior.update(row[own + '_behavior']); opp_behavior.update(row[other + '_behavior'])
            output.append(dict(rule_id=rule, opponent=opponent, games=len(rows),
                wins=sum(r['outcome'] == 'win' for r in rows), losses=sum(r['outcome'] == 'loss' for r in rows),
                unfinished=len(rows)-len(finished), completion_fraction=len(finished)/len(rows),
                mean_observed_turns=sum(r['turns'] for r in rows)/len(rows),
                mean_completed_turns=sum(r['turns'] for r in finished)/len(finished) if finished else None,
                median_completed_turns=median(r['turns'] for r in finished) if finished else None,
                saboteur_stats=dict(sab_stats), opponent_stats=dict(opp_stats),
                saboteur_behavior=dict(sab_behavior), opponent_behavior=dict(opp_behavior)))
    return output


def markdown(report):
    rows = {(r['rule_id'], r['opponent']): r for r in report['matchups']}
    lines = ['# Saboteur backward-limit experiment', '',
             f"Status: **{report['status']}**. {report['recorded_attempts']} of {report['planned_games']} games recorded.", '',
             'New rule: at most one backward checker move on a normal roll, or two on doubles. '
             'If any sequence within that cap can move an own checker, a turn must do so. '
             'Otherwise one backward move is allowed (the higher die where applicable), or a forced pass if none is legal. '
             'Use the maximum dice among qualifying turns; an immediate winning bear-off ends the game. '
             'Own bar re-entry counts as own movement. Both players follow the selected rules.', '',
             '| Opponent | Old completed / starts | New completed / starts | New Saboteur wins | New losses | New unfinished | New mean completed turns |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for opponent in OPPONENTS + ('all',):
        old, new = rows.get((CLASSIC_V1, opponent)), rows.get((BACKWARD_CAP_V2, opponent))
        if old is None and new is None:
            continue
        fmt = lambda r: 'pending' if r is None else f"{r['wins']+r['losses']} / {r['games']}"
        nums = ['pending'] * 4 if new is None else [str(new['wins']), str(new['losses']), str(new['unfinished']),
               '—' if new['mean_completed_turns'] is None else f"{new['mean_completed_turns']:.1f}"]
        lines.append('| ' + ' | '.join([opponent, fmt(old), fmt(new)] + nums) + ' |')
    lines += ['', f"Each ruleset has {report['games_per_opponent']} starts per opponent, paired by swapped colors. "
              'Both rulesets share each pair’s dice seed and unchanged policy settings. The eight opponents are the other original heuristic strategies, including Random. '
              f"The cap is {report['max_turns']:,} player turns, including passes. Unfinished games are neither wins, losses, nor draws.", '',
              'Five seed pairs per matchup is a small development sample. Completion rate is the primary comparison. '
              'The mean among completed games excludes capped games and must not be read as the unconditional mean time to finish. '
              'The JSON also reports mean observed turns, with capped attempts contributing the full limit.', '',
              'All chosen turns were checked by the active rules engine. Every game, including capped attempts, has a versioned compressed trajectory. '
              'These experiment archives are separate from saved playable histories and the training pilot. '
              'The default app rules and existing datasets remain classic_v1.', '']
    return '\n'.join(lines)


def save(out, metadata, records):
    ordered = sorted(records, key=lambda r:r['id'])
    report = dict(metadata, status='complete' if len(ordered) == metadata['planned_games'] else 'partial',
                  recorded_attempts=len(ordered), matchups=summarize(ordered), games=ordered)
    atomic_json(out, report)
    Path(out).with_suffix('.md').write_text(markdown(report))
    return report


def run(*, opponents=OPPONENTS, games=10, seed=20261128, max_turns=DEFAULT_MAX_TURNS,
        workers=4, out=Path('results/rules/saboteur-backward-cap.json')):
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    jobs = schedule(opponents, games, seed, max_turns)
    metadata = dict(schema_version=1, master_seed=seed, max_turns=max_turns, games_per_opponent=games,
                    opponents=list(opponents), rulesets=list(RULESETS), planned_games=len(jobs),
                    source_sha256={name:digest(HERE/name) for name in SOURCES},
                    runtime=dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform()),
                    seed_namespace='magnno-backward-cap-experiment-v1')
    out = Path(out)
    if out.exists():
        prior = json.loads(out.read_text())
        if any(prior.get(k) != v for k,v in metadata.items()):
            raise ValueError('existing output uses different source or configuration; choose a new output')
    directories = paths(out)
    records = []
    for job in jobs:
        file = directories['games'] / (job['id'] + '.json')
        if not file.exists():
            continue
        row = json.loads(file.read_text())
        validate_record(row, job, metadata, directories)
        records.append(row)
    done = {r['id'] for r in records}
    pending = [j for j in jobs if j['id'] not in done]
    report = save(out, metadata, records)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(execute, j, metadata, directories) for j in pending]
            for future in as_completed(futures):
                record = future.result(); records.append(record)
                report = save(out, metadata, records)
                print(f"{len(records)}/{len(jobs)} {record['id']}: {record['outcome']}, {record['turns']} turns, {record['seconds']:.2f}s", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opponents', nargs='+', choices=OPPONENTS, default=OPPONENTS)
    parser.add_argument('--games', type=int, default=10)
    parser.add_argument('--seed', type=int, default=20261128)
    parser.add_argument('--max-turns', type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=Path, default=Path('results/rules/saboteur-backward-cap.json'))
    args = parser.parse_args()
    run(**vars(args))
    print(args.out)

if __name__ == '__main__':
    main()
