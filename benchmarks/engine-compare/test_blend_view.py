"""Tests for the reading of a blend run beside a plain one, and for which arms ask for a blend and which hold back only a few rows.

  python -m unittest benchmarks/engine-compare/test_blend_view.py     (needs numpy, as run.py does)
"""
import contextlib, importlib.util, io, json, os, tempfile, unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('engine_run', os.path.join(HERE, 'run.py'))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def row(dataset, seed, system, auc, **more):
    return {'dataset': dataset, 'task': 'binary', 'rows': 100, 'seed': seed, 'system': system, 'budget': 60, 'test': {'auc': auc}, 'wall_s': 50, 'trials': 9, **more}


def summary(rows):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'r.jsonl')
        with open(path, 'w', encoding='utf-8') as out:
            out.writelines(json.dumps(r) + '\n' for r in rows)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            run.summarize([path])
    return said.getvalue()


def pair(dataset, gain):
    rows = []
    for seed in (0, 1, 2):
        base = .7 + seed / 100
        rows.append(row(dataset, seed, 'mloop', base, learner='LightGbm', trial_log=[
            {'metrics': {'auc': .5}}, {'metrics': {'auc': .7512}}, {'error': 'stopped'}]))
        rows.append(row(dataset, seed, 'mloop-ensemble', base + gain + seed / 1000, ensemble={
            'blend': True, 'oof': .7634, 'oof_single': .7423, 'members': [{'trainer': 'FastTree', 'count': 3}, {'trainer': 'FastForest', 'count': 1}]}))
        rows.append(row(dataset, seed, 'autogluon', base + .01))
    return rows


class TheBlendView(unittest.TestCase):
    def test_a_table_the_blend_made_worse_is_set_out_by_seed_and_one_it_helped_is_not(self):
        said = summary(pair('worse', -.02) + pair('better', .02))
        view = [l for l in said.split('Where the blend did not help')[1].split('\n\n')[0].splitlines() if l.startswith('| ') and 'dataset' not in l]
        self.assertEqual(3, len(view))
        self.assertEqual('| worse | 0 | auc | 9 | 9 | 0.7512 | 0.7423 | 0.7634 | 0.7000 | 0.6800 | LightGbm | FastTree×3 + FastForest×1 |', view[0])

    def test_the_single_model_is_the_trial_marked_as_chosen_and_the_best_one_when_none_is(self):
        trials = [{'metrics': {'rmse': 3}}, {'metrics': {'rmse': 2}}, {'metrics': {'rmse': 2.5}, 'selected': True}]
        self.assertEqual(2.5, run.validated({'trial_log': trials}, 'rmse', -1))
        self.assertEqual(2, run.validated({'trial_log': trials[:2]}, 'rmse', -1))
        self.assertEqual(3, run.validated({'trial_log': trials[:2]}, 'rmse', +1))
        self.assertIsNone(run.validated({'trial_log': []}, 'rmse', -1))

    def test_a_multiclass_blend_is_judged_against_a_single_model_tempered_as_it_is(self):
        rows = [{**row('m', seed, system, 0), 'task': 'multiclass', 'test': {'log_loss': loss + seed / 100}}
                for seed in (0, 1, 2) for system, loss in (('ens-single', .9), ('ens-fwd', .5), ('ens-single-cal', .4), ('ens-fwd-cal', .45), ('ens-log-cal', .3))]
        said = summary(rows)
        self.assertIn('- - - (behind) | + + + (ahead) |', said.split('Tempered as the product serves them')[1])

    def test_a_blend_is_judged_against_autogluon(self):
        said = summary(pair('worse', -.02) + pair('better', .02))
        self.assertIn("ensemble vs autogluon: {'behind': 1, 'ahead': 1}", said)


class TheArms(unittest.TestCase):
    def asked(self, system):
        entry = {'name': 't', 'id': 1, 'task': 'binary', 'target': 'y'}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(run, 'load_table', return_value=[0] * 10), \
                mock.patch.object(run, 'split', return_value=([0] * 8, [0] * 2)), mock.patch.object(run, 'provenance', return_value={}), \
                mock.patch.object(run, 'run_mloop', return_value={}) as mloop, mock.patch.object(run.json, 'load', return_value=[entry]), \
                contextlib.redirect_stdout(io.StringIO()):
            run.run_all(mock.Mock(mloop='m', table_list='datasets.json', datasets='', ensemble_probe='e', out=os.path.join(folder, 'o'), work=folder,
                                  seeds='0', systems=system, budget=1))
        return mloop.call_args.kwargs['ensemble'], mloop.call_args.kwargs['train_rows']

    def test_each_arm_asks_for_what_its_name_says(self):
        self.assertEqual((False, None), self.asked('mloop'))
        self.assertEqual((True, None), self.asked('mloop-ensemble'))
        self.assertEqual((False, 8), self.asked('mloop-refit'))
        self.assertEqual((True, 8), self.asked('mloop-ensemble-refit'))


if __name__ == '__main__':
    unittest.main()
