#!/usr/bin/env python3
"""Write the comparison document (docs/BENCHMARKS.md) from result files of `run.py run`.

  python document.py --development bench-results.jsonl --held-out results-*.jsonl --date 2026-01-31 --out ../../docs/BENCHMARKS.md

The document is generated, never edited: every figure is computed from the rows, with the verdict rule `run.py` uses, and every table where MLoop lost is
listed with what the two searches chose. The tables the search was developed on and the tables no change was judged on are never added together.

It refuses (exit 2, the reason on stderr) what would make a figure untrue or impossible to question later:
  - rows of more than one MLoop build, library set or time budget, or rows that do not say what made them
  - a row that appears twice, a table that is not on the list it is presented as, a system that ran a table on other seeds than MLoop
A table on the list that has no rows is named in the document, with the reason when `--not-run NAME=REASON` gives one.
"""
import argparse, collections, importlib.util, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('engine_run', os.path.join(HERE, 'run.py'))
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

WORD = {'ahead': 'win', 'equal': 'equal', 'behind': 'loss'}
LABEL = {'flaml': 'FLAML', 'lightgbm': 'LightGBM', 'xgboost': 'XGBoost', 'autogluon': 'AutoGluon'}
# how the document describes each system it can be asked to compare with
ABOUT = {'flaml': 'FLAML with its default learners, given the same time budget', 'lightgbm': 'LightGBM with the library\'s defaults, one fit, no tuning',
         'xgboost': 'XGBoost with the library\'s defaults, one fit, no tuning', 'autogluon': 'AutoGluon-Tabular with its default preset, given the same time budget'}
LIBRARY = {'flaml': 'flaml', 'lightgbm': 'lightgbm', 'xgboost': 'xgboost', 'autogluon': 'autogluon.tabular'}
METRIC = {'auc': 'ROC AUC', 'log_loss': 'log-loss', 'rmse': 'RMSE'}


class Refused(Exception):
    pass


def read(paths):
    rows = []
    for path in paths:
        with open(path, encoding='utf-8') as lines:
            rows += [json.loads(line) for line in lines if line.strip()]
    if not rows:
        raise Refused('no rows in ' + ', '.join(paths))
    return rows


def one_origin(rows):
    """The single build, library set and budget behind every row; refuses when there is more than one or a row names none."""
    seen = {}
    for r in rows:
        p = r.get('provenance') or {}
        if not p.get('mloop') or not p.get('libraries'):
            raise Refused(f"a row of {r['dataset']} (seed {r['seed']}, {r['system']}) does not say which MLoop and which libraries made it")
        for what, value in (('MLoop build', p['mloop']), ('library set', json.dumps(p['libraries'], sort_keys=True)), ('time budget', r.get('budget'))):
            seen.setdefault(what, set()).add(value)
    for what, values in seen.items():
        if len(values) > 1:
            raise Refused(f'the rows come from more than one {what}: ' + ' / '.join(sorted(str(v) for v in values)))
    return rows[0]['provenance'], rows[0].get('budget')


def collect(rows, table_list, against):
    """dataset -> {task, rows, licence, systems: system -> seed -> row}, in the order of the table list."""
    listed = [t['name'] for t in json.load(open(os.path.join(HERE, table_list), encoding='utf-8'))]
    tables = {}
    for r in rows:
        if r['dataset'] not in listed:
            raise Refused(f"{r['dataset']} is not in {table_list}")
        if r['system'] != 'mloop' and r['system'] not in against:
            continue
        table = tables.setdefault(r['dataset'], {'id': r.get('openml_id'), 'task': r['task'], 'rows': r['rows'], 'licence': r.get('openml_licence'), 'systems': {}})
        seeds = table['systems'].setdefault(r['system'], {})
        if r['seed'] in seeds:
            raise Refused(f"{r['dataset']} seed {r['seed']} {r['system']} appears twice")
        seeds[r['seed']] = r
    for name, table in tables.items():
        ran = set(table['systems'].get('mloop', {}))
        for system in against:
            if set(table['systems'].get(system, {})) != ran:
                raise Refused(f'{name}: {system} and mloop did not run the same seeds')
    return {name: tables[name] for name in listed if name in tables}, [name for name in listed if name not in tables]


def scores(table, system):
    """seed -> score, without the runs that ended in an error."""
    metric = run.PRIMARY[table['task']][0]
    values = {seed: (r.get('test') or {}).get(metric) for seed, r in table['systems'].get(system, {}).items()}
    return {seed: v for seed, v in values.items() if v is not None}


def failures(tables, systems):
    """(dataset, system, seed) of every run that gave no score."""
    return [(name, system, seed) for name, t in tables.items() for system in systems
            for seed in sorted(t['systems'].get(system, {})) if seed not in scores(t, system)]


def number(value):
    return f'{value:.4g}' if abs(value) < 1000 else f'{value:,.0f}'


def chosen(table, system):
    """Which learner the final model was, over the seeds: `FastTree 3, LightGbm 2`."""
    count = collections.Counter(str(r.get('learner')) for r in table['systems'][system].values() if r.get('learner'))
    return ', '.join(f'{name} {n}' for name, n in sorted(count.items(), key=lambda x: (-x[1], x[0]))) or 'not recorded'


def section(tables, missing, reasons, against):
    """The markdown of one set of tables: the tally, the table and the losses."""
    direction = {name: run.PRIMARY[t['task']][1] for name, t in tables.items()}
    verdicts = {(name, system): run.pair_verdict(scores(t, 'mloop'), scores(t, system), direction[name]) for name, t in tables.items() for system in against}
    out = ['| MLoop against | win | equal | loss | not judged |', '|---|---:|---:|---:|---:|']
    for system in against:
        tally = collections.Counter(verdicts[name, system][0] for name in tables)
        out.append(f"| {LABEL.get(system, system)} | {tally['ahead']} | {tally['equal']} | {tally['behind']} | {tally['n/a']} |")
    out += ['', '| table | rows | metric | MLoop | ' + ' | '.join(f'{LABEL.get(s, s)} | MLoop against {LABEL.get(s, s)}' for s in against) + ' |',
            '|---|---:|---|---:|' + '---:|---|' * len(against)]
    mean = lambda values: number(sum(values.values()) / len(values)) if values else '—'

    def verdict(name, system):
        v, diff, se = verdicts[name, system]
        if v == 'n/a':
            return 'not judged'
        size = f' ({abs(diff) / se:.1f} SE)' if se > 0 and v != 'equal' else ''
        return (f'**{WORD[v]}**' if v == 'behind' else WORD[v]) + size

    for name, t in sorted(tables.items(), key=lambda x: (list(run.PRIMARY).index(x[1]['task']), x[1]['rows'], x[0])):
        metric, up = run.PRIMARY[t['task']]
        cells = [f"[{name}](https://www.openml.org/d/{t['id']})", f"{t['rows']:,}", f"{METRIC[metric]} {'↑' if up > 0 else '↓'}", mean(scores(t, 'mloop'))]
        for system in against:
            cells += [mean(scores(t, system)), verdict(name, system)]
        out.append('| ' + ' | '.join(cells) + ' |')

    out += ['', '**Where MLoop lost**', '']
    lost = [(name, system) for system in against for name in tables if verdicts[name, system][0] == 'behind']
    if lost:
        out += ['| table | to | MLoop − other (SE) | MLoop\'s final model, by seed | trials, by seed | the other\'s final model, by seed |', '|---|---|---:|---|---|---|']
    for name, system in lost:
        t, (_, diff, se) = tables[name], verdicts[name, system]
        trials = ', '.join(str(r['trials']) for _, r in sorted(t['systems']['mloop'].items()) if r.get('trials') is not None) or 'not recorded'
        out.append(f"| {name} | {LABEL.get(system, system)} | {diff * direction[name]:+.3g} ({se:.2g}) | {chosen(t, 'mloop')} | {trials} | {chosen(t, system)} |")
    if not lost:
        out.append('No table in this set.')
    failed = failures(tables, ['mloop'] + against)
    if failed:
        out += ['', 'Runs that ended without a score, left out of the means and the pairs: ' + '; '.join(f'{n} · {LABEL.get(s, "MLoop")} · seed {k}' for n, s, k in failed) + '.']
    if missing:
        out += ['', 'On the list and not run: ' + '; '.join(name + (f' ({reasons[name]})' if name in reasons else '') for name in missing) + '.']
    return out


def document(development, held_out, date, against=('flaml', 'lightgbm'), reasons=None):
    """The whole document. `development` and `held_out` are lists of rows; either may be empty, and then its section says so."""
    against, reasons = list(against), reasons or {}
    origin, budget = one_origin(development + held_out)
    version, _, commit = origin['mloop'].partition('+')
    seeds = sorted({r['seed'] for r in development + held_out})
    libraries = origin['libraries']
    versions = ', '.join(f'{LABEL.get(s, s)} {libraries[LIBRARY[s]]}' for s in against if LIBRARY.get(s) in libraries)
    runs = sorted({r['provenance']['run_id'] for r in development + held_out if r['provenance'].get('run_id')})
    out = ['# Benchmarks', '',
           '<!-- Generated by benchmarks/engine-compare/document.py. Do not edit: run it again on new results. -->', '',
           'How the models `mloop train` finds compare with other tools on public tables, the tables where they are worse included.', '',
           '| | |', '|---|---|',
           f'| MLoop | {version}' + (f' ([`{commit[:8]}`](https://github.com/iyulab/MLoop/commit/{commit}))' if commit else '') + ' |',
           f'| Measured | {date} |',
           f'| Compared with | {versions} |',
           f"| Time budget | {budget} s for each search |",
           f"| Splits | {len(seeds)} a table (seeds {', '.join(map(str, seeds))}), 80 % to train and 20 % to score |",
           f"| Machine | {origin.get('platform')}, Python {origin.get('python')} |"]
    if runs:
        out.append('| Runs | ' + ', '.join(f'[{r}](https://github.com/iyulab/MLoop/actions/runs/{r})' for r in runs) + ' |')
    out += ['', '## How to read it', '',
            '- Every tool gets the same train file and is scored on the same held-out rows. MLoop is told to optimize the metric shown and keeps 5 % of the train file for its own test.']
    out += [f'- **{LABEL.get(s, s)}**: {ABOUT[s]}.' for s in against if s in ABOUT]
    out += ['- ↑ higher is better, ↓ lower is better. A score is the mean over the splits.',
            '- **win / equal / loss**: *equal* when the mean difference over the splits lies within one standard error (SE) of zero. That is a low bar: with five splits, two tools that are '
            'truly alike are still read as a win or a loss more than a third of the time. The number beside a verdict is the difference in SE; only above about 3 is one table evidence by itself.',
            '- The figures say something about these tables under this budget. They do not say which tool is better on yours; that takes your data.',
            '- Tables are fetched from [OpenML](https://www.openml.org/) when the benchmark runs; none is stored in this repository. Their licences as OpenML states them are in '
            '[`datasets.json`](../benchmarks/engine-compare/datasets.json) and [`datasets-heldout.json`](../benchmarks/engine-compare/datasets-heldout.json).']
    for title, about, table_list, rows in (
            ('Tables no change was judged on', 'No change to the search was accepted or rejected on these tables, so this is the fairer reading.', 'datasets-heldout.json', held_out),
            ('Tables used in development', 'Changes to the search were accepted or rejected on these tables, so they can flatter MLoop. Do not add them to the set above.', 'datasets.json', development)):
        out += ['', f'## {title}', '', about, '']
        if rows:
            tables, missing = collect(rows, table_list, against)
            out += section(tables, missing, reasons, against)
        else:
            out.append('Not run for this version.')
    out += ['', '## Run it yourself', '',
            'The comparison, its locked library versions and the lists of tables are in [`benchmarks/engine-compare`](../benchmarks/engine-compare/README.md). '
            'What became of the design changes behind these figures is in the [technical report](https://doi.org/10.5281/zenodo.25606462).', '']
    return '\n'.join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--development', nargs='+', default=[], help='result files of the tables in datasets.json')
    parser.add_argument('--held-out', nargs='+', default=[], help='result files of the tables in datasets-heldout.json')
    parser.add_argument('--date', required=True, help='the day of the runs, YYYY-MM-DD (a row does not carry it)')
    parser.add_argument('--against', default='flaml,lightgbm', help='comma-separated systems to compare MLoop with')
    parser.add_argument('--not-run', action='append', default=[], metavar='NAME=REASON', help='why a listed table was not run (may be repeated)')
    parser.add_argument('--out', help='file to write (default: standard output)')
    args = parser.parse_args(argv)
    if not args.development and not args.held_out:
        parser.error('give --development, --held-out or both')
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', args.date):
        parser.error('--date is YYYY-MM-DD')
    try:
        text = document(read(args.development) if args.development else [], read(args.held_out) if args.held_out else [], args.date,
                        args.against.split(','), dict(x.split('=', 1) for x in args.not_run))
    except Refused as refusal:
        print(f'refused: {refusal}', file=sys.stderr)
        return 2
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as out:
            out.write(text)
    else:
        print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
