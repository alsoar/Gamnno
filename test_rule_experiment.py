"""Pairing, ruleset isolation, and durable rule-experiment trajectories."""
from concurrent.futures import Future
from hashlib import sha256
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import backgammon as game
from rules import CLASSIC_V1, BACKWARD_CAP_V2, current_rule, use_rules
import rule_experiment as experiment


class InlinePool:
    def __init__(self, **kwargs):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as error:
            future.set_exception(error)
        return future


class RuleExperimentTests(unittest.TestCase):
    def test_schedule_matches_seed_color_and_opponent_across_rules(self):
        jobs = experiment.schedule()
        self.assertEqual(len(jobs), 160)
        self.assertEqual(len({r['id'] for r in jobs}), 160)
        self.assertEqual(len({r['seed'] for r in jobs}), 40)
        for start in range(0, len(jobs), 4):
            bundle = jobs[start:start+4]
            self.assertEqual(len({r['seed'] for r in bundle}), 1)
            self.assertEqual(len({(r['opponent'],r['pair']) for r in bundle}), 1)
            self.assertEqual({(r['rule_id'],r['saboteur_color']) for r in bundle},
                             {(rule,color) for rule in experiment.RULESETS for color in (1,-1)})
            self.assertTrue(all(r['max_turns']==2000 for r in bundle))
        selected = experiment.schedule(('random','baseline'))
        self.assertEqual([r for r in jobs if r['opponent']=='random'], selected[:20])
        with self.assertRaises(ValueError):
            experiment.schedule(games=3)
        with self.assertRaises(ValueError):
            experiment.schedule(('saboteur',))

    def test_real_short_games_archive_caps_and_resume_without_replaying(self):
        with TemporaryDirectory() as root:
            out = Path(root)/'experiment.json'
            kwargs = dict(opponents=('random',),games=2,max_turns=3,workers=1,out=out)
            with patch.object(experiment,'ProcessPoolExecutor',InlinePool):
                report=experiment.run(**kwargs)
            self.assertEqual(current_rule(),CLASSIC_V1)
            self.assertEqual((report['status'],report['recorded_attempts']),('complete',4))
            dirs=experiment.paths(out)
            for row in report['games']:
                self.assertEqual((row['winner'],row['outcome'],row['turns']),(None,'unfinished',3))
                data=(dirs['trajectories']/row['trajectory_file']).read_bytes()
                self.assertEqual(sha256(data).hexdigest(),row['trajectory_sha256'])
                replay=json.loads(gzip.decompress(data))
                self.assertEqual(replay['rule_id'],row['rule_id'])
                self.assertEqual(len(replay['turns']),3)
                state=game.deserialize_state(bytes.fromhex(replay['initial']))
                with use_rules(replay['rule_id']):
                    for turn in replay['turns']:
                        self.assertEqual(turn['player'],state.player)
                        state=game.apply_turn(state,turn['roll'],tuple(game.Move(*m) for m in turn['moves']))
                        self.assertEqual(game.serialize_state(state).hex(),turn['after'])
                self.assertEqual(game.serialize_state(state).hex(),row['final'])
                if row['rule_id']==BACKWARD_CAP_V2:
                    self.assertEqual(row['white_behavior'].get('full_roll_backward',0),0)
                    self.assertEqual(row['brown_behavior'].get('full_roll_backward',0),0)
            # A lost aggregate update recovers from durable per-game records.
            report['games']=report['games'][:1]
            experiment.atomic_json(out,report)
            with patch.object(experiment,'ProcessPoolExecutor') as pool:
                recovered=experiment.run(**kwargs)
                pool.assert_not_called()
            self.assertEqual(recovered['recorded_attempts'],4)
            row=recovered['games'][0]
            changed=dict(row,outcome='win')
            experiment.atomic_json(dirs['games']/(row['id']+'.json'),changed)
            with self.assertRaisesRegex(ValueError,'outcome'):
                experiment.run(**kwargs)
            experiment.atomic_json(dirs['games']/(row['id']+'.json'),row)
            # Archives are part of the resumable result, never silently ignored.
            (dirs['trajectories']/row['trajectory_file']).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'trajectory'):
                experiment.run(**kwargs)

    def test_summary_keeps_unfinished_out_of_winner_and_completed_duration(self):
        base=dict(rule_id=BACKWARD_CAP_V2,opponent='baseline',saboteur_color=1,
                  white_stats={'own_turns':1},brown_stats={'own_turns':1},
                  white_behavior={'rolls':1},brown_behavior={'rolls':1})
        rows=[dict(base,outcome='win',winner=1,turns=20),
              dict(base,outcome='loss',winner=-1,turns=40),
              dict(base,outcome='unfinished',winner=None,turns=2000)]
        group=next(r for r in experiment.summarize(rows) if r['opponent']=='baseline')
        self.assertEqual((group['wins'],group['losses'],group['unfinished']),(1,1,1))
        self.assertEqual(group['completion_fraction'],2/3)
        self.assertEqual(group['mean_completed_turns'],30)
        self.assertEqual(group['mean_observed_turns'],2060/3)

if __name__=='__main__':
    unittest.main()
