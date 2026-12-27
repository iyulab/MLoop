"""Tests for `document.py`: the document says what the rows say, losses included, and refuses rows that cannot stand behind one figure.

  python -m unittest benchmarks/engine-compare/test_document.py     (needs numpy)
"""
import contextlib, copy, importlib.util, io, json, os, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('engine_document', os.path.join(HERE, 'document.py'))
doc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(doc)

STAMP = {'mloop': '1.2.3+' + 'a' * 40, 'python': '3.12', 'platform': 'Linux', 'libraries': {'flaml': '2.0', 'lightgbm': '4.0'}, 'run_id': '7'}


def rows(name, task, mloop, flaml, lightgbm=None, stamp=STAMP, budget=60):
    metric = doc.run.PRIMARY[task][0]
    out = []
    for system, values in (('mloop', mloop), ('flaml', flaml), ('lightgbm', lightgbm or flaml)):
        for seed, value in enumerate(values):
            out.append({'dataset': name, 'openml_id': 1, 'task': task, 'rows': 1000, 'seed': seed, 'system': system, 'budget': budget, 'learner': system + '-model',
                        'trials': 10 + seed, 'provenance': copy.deepcopy(stamp), **({'test': {metric: value}} if value is not None else {'error': 'it broke'})})
    return out


def tally(text, system='FLAML'):
    """The (win, equal, loss, not judged) of each section, in the document's order."""
    return [tuple(int(c) for c in line.split('|')[2:6]) for line in text.splitlines() if line.startswith(f'| {system} |') and line.count('|') == 6]


class Document(unittest.TestCase):
    def test_a_lower_rmse_is_a_win_and_a_lower_auc_is_a_loss_that_is_listed(self):
        text = doc.document(rows('credit-g', 'binary', [.70, .71, .72], [.80, .81, .83]) + rows('diamonds', 'regression', [1.0, 1.1, 1.2], [2.0, 2.1, 2.3]), [], '2026-01-31')
        self.assertEqual([(1, 0, 1, 0)], tally(text))
        lost = text.split('**Where MLoop lost**')[1]
        self.assertIn('| credit-g | FLAML | -0.103', lost)
        self.assertIn('mloop-model 3 | 10, 11, 12 | flaml-model 3', lost)
        self.assertNotIn('| diamonds |', lost)

    def test_the_two_sets_are_counted_apart_and_the_held_out_one_comes_first(self):
        text = doc.document(rows('credit-g', 'binary', [.9, .91], [.8, .82]), rows('MIC', 'multiclass', [.9, .95], [.5, .52]), '2026-01-31')
        self.assertEqual([(0, 0, 1, 0), (1, 0, 0, 0)], tally(text))
        self.assertLess(text.index('no change was judged on'), text.index('used in development'))

    def test_the_document_says_what_made_it_and_which_listed_tables_did_not_run(self):
        text = doc.document([], rows('MIC', 'multiclass', [.9, .95], [.5, .52]), '2026-01-31', reasons={'heloc': 'terms not confirmed'})
        for said in ('| MLoop | 1.2.3 ([`aaaaaaaa`]', '2026-01-31', 'FLAML 2.0, LightGBM 4.0', '60 s', 'seeds 0, 1', 'actions/runs/7', 'heloc (terms not confirmed)', 'Not run for this version.'):
            self.assertIn(said, text)

    def test_a_run_without_a_score_is_named_and_left_out_of_the_pair(self):
        text = doc.document(rows('credit-g', 'binary', [None, .71, .72], [.99, .71, .72]), [], '2026-01-31')
        self.assertEqual([(0, 1, 0, 0)], tally(text))
        self.assertIn('credit-g · MLoop · seed 0', text)

    def refused(self, *args):
        with self.assertRaises(doc.Refused) as raised:
            doc.document(*args, '2026-01-31')
        return str(raised.exception)

    def test_rows_that_cannot_stand_behind_one_figure_are_refused(self):
        good = rows('credit-g', 'binary', [.7, .71], [.8, .82])
        self.assertIn('more than one MLoop build', self.refused(good, rows('MIC', 'multiclass', [.7, .71], [.8, .82], stamp={**STAMP, 'mloop': '1.2.4'})))
        self.assertIn('more than one library set', self.refused(good, rows('MIC', 'multiclass', [.7, .71], [.8, .82], stamp={**STAMP, 'libraries': {'flaml': '3'}})))
        self.assertIn('more than one time budget', self.refused(good, rows('MIC', 'multiclass', [.7, .71], [.8, .82], budget=30)))
        self.assertIn('does not say which', self.refused(rows('credit-g', 'binary', [.7, .71], [.8, .82], stamp={}), []))
        self.assertIn('appears twice', self.refused(good + good[:1], []))
        self.assertIn('is not in datasets-heldout.json', self.refused([], good))
        self.assertIn('did not run the same seeds', self.refused([r for r in good if (r['system'], r['seed']) != ('flaml', 1)], []))

    def test_a_refusal_is_exit_2_and_leaves_the_file_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            results, out = os.path.join(folder, 'r.jsonl'), os.path.join(folder, 'B.md')
            with open(results, 'w') as f:
                f.writelines(json.dumps(r) + '\n' for r in rows('credit-g', 'binary', [.7, .71], [.8, .82]))
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(2, doc.main(['--held-out', results, '--date', '2026-01-31', '--out', out]))
            self.assertFalse(os.path.exists(out))
            self.assertEqual(0, doc.main(['--development', results, '--date', '2026-01-31', '--out', out]))
            self.assertTrue(os.path.getsize(out))


if __name__ == '__main__':
    unittest.main()
