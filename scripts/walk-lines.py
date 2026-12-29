#!/usr/bin/env python3
"""The world «lines»: parts of two production lines that one model judges below a judge that is trusted already, week by week.

  walk-lines.py <out dir> [--seed N] [--weeks N] [--changed N]

A part has an id, its line, three readings (temp, load, wear) and a result, normal or defect; a fifth of the parts are defects.
  line a   every defect shows in temp, far from the good parts: a model misses almost none
  line b   a fifth of the defects show in none of the readings: a model misses them, however it is trained
After the change two in five of the defects of line a stop showing in temp and show in wear instead: a model trained before misses them, and one
trained on parts since then can find them. Line b stays as it was.
In the files `both` the same happened on line b too: a change so large that one turn of `mloop retrain` can see it in a week.

Written under <out dir>:
  train.csv              4,000 parts before the change with their result - the training file (no id)
  train-other.csv        4,000 other parts before the change - for a second model
  week-01..NN.csv        400 parts of each line before the change, mixed, without a result
  changed-01..NN.csv     the same after the change
  both-01..02.csv        a week after the change of both lines
  ten.csv                the first ten parts of a week of their own
  known.csv              400 parts whose defect is known, with their result - what the judge is measured on
  answers.csv            the result of every part above but the training files, by id: a judge that is always right
  answers-weak.csv       the same, but only 60% of the known defects are found
  probe.csv              5,000 fresh parts of each line before the change with their result, to measure a model on
  probe-changed.csv      the same after the change
The same seed gives the same files.
"""
import argparse, csv, os, random

READINGS = ['line', 'temp', 'load', 'wear']


def part(g, line, changed, defect=None):
    """`changed`: the lines whose defects show another way now."""
    defect = g.random() < .2 if defect is None else defect
    temp, wear = g.uniform(20, 60), g.uniform(5, 40)
    if defect:
        if line == 'b' and g.random() < .2:
            pass
        elif line in changed and g.random() < .4:
            wear = g.uniform(60, 95)
        else:
            temp = g.uniform(72, 110)
    return [line, round(temp, 2), round(g.uniform(0, 100), 2), round(wear, 2), 'defect' if defect else 'normal']


def main():
    a = argparse.ArgumentParser()
    a.add_argument('out')
    a.add_argument('--seed', type=int, default=int(os.environ.get('MLOOP_WALK_SEED', '1')))
    a.add_argument('--weeks', type=int, default=16)
    a.add_argument('--changed', type=int, default=14)
    o = a.parse_args()
    os.makedirs(o.out, exist_ok=True)

    def write(name, header, rows):
        with open(os.path.join(o.out, name), 'w', newline='') as f:
            csv.writer(f).writerows([header] + rows)

    # Every file from a seed of its own, so that asking for more weeks changes none of the others.
    rng = lambda name: random.Random(f'{o.seed}/{name}')
    answers = []

    def batch(name, prefix, n, changed):
        g = rng(name)
        rows = [part(g, line, changed) for line in 'ab' for _ in range(n)]
        g.shuffle(rows)
        rows = [[f'{prefix}-{i + 1:04d}'] + r for i, r in enumerate(rows)]
        answers.extend([r[0], r[-1]] for r in rows)
        write(name, ['id'] + READINGS, [r[:-1] for r in rows])

    for name in ('train.csv', 'train-other.csv'):
        g = rng(name)
        write(name, READINGS + ['result'], [part(g, g.choice('ab'), '') for _ in range(4000)])
    for w in range(1, o.weeks + 1):
        batch(f'week-{w:02d}.csv', f'w{w:02d}', 400, '')
    for w in range(1, o.changed + 1):
        batch(f'changed-{w:02d}.csv', f'c{w:02d}', 400, 'a')
    for w in (1, 2):
        batch(f'both-{w:02d}.csv', f'b{w:02d}', 400, 'ab')
    batch('ten.csv', 'ten', 5, '')
    g = rng('known.csv')
    known = [[f'known-{i + 1:03d}'] + part(g, 'ab'[i % 2], '', defect=True) for i in range(400)]
    write('known.csv', ['id'] + READINGS + ['result'], known)
    write('answers.csv', ['id', 'answer'], answers + [[k[0], k[-1]] for k in known])
    write('answers-weak.csv', ['id', 'answer'], answers + [[k[0], 'defect' if g.random() < .6 else 'normal'] for k in known])
    for name, changed in (('probe.csv', ''), ('probe-changed.csv', 'a')):
        g = rng(name)
        write(name, READINGS + ['result'], [part(g, line, changed) for line in 'ab' for _ in range(5000)])
    print(f'lines (seed {o.seed}) in {o.out}')


if __name__ == '__main__':
    main()
