#!/usr/bin/env python3
"""Generated worlds for walking the retraining loop: a table before a change, the rows that arrive turn by turn, and fresh rows to measure on.

  walk-worlds.py <out dir> [--seed N] [--worlds flip,segment,reg,multi]

Each world has four input columns (months, fee, tickets, plan) and a label y. In every world the label depends on the inputs one way
until a change, and another way after it:
  flip     binary; after the change the label depends on every column differently
  segment  binary; the change touches the rows of one plan of three (pro)
  reg      regression, fee 10% empty; the change touches the rows of plan pro
  multi    three classes (low, mid, high); the change touches every row; each answer is reviewed with probability 0.3 or 0.8

Written for each world, under <out dir>/<world>/:
  train.csv              1,500 rows before the change - the user's training file
  before-01..20.csv      100 rows each, before the change      (S7-3; the first five, at 200 rows, are steady-01..05)
  steady-01..05.csv      200 rows each, before the change      (S7-1)
  after-01..03.csv       200 rows each, after the change
  back-01..02.csv        100 rows each, the world before the change again (S7-4)
  moved.csv              400 rows before the change whose fee is 40 higher, no label (S7-3)
  probe-before.csv       2,000 rows before the change, to measure a model on (never sent to the product)
  probe-after.csv        2,000 rows after the change
Every batch has the label y and two more columns: reviewed (yes/no - whether its true label became known) and weight (1/p for a row
reviewed with probability p; 1 when every row is). Send the four inputs to the model, and record y with that weight for the reviewed rows.
The same seed gives the same files.
"""
import argparse, csv, os, random

H = ['months', 'fee', 'tickets', 'plan', 'y']


def row(g, world, changed):
    m, f, t, pl = g.randint(1, 60), round(g.uniform(5, 90), 2), g.randint(0, 9), g.choice(['basic', 'pro', 'team'])
    hit = changed and (world not in ('segment', 'reg') or pl == 'pro')
    if world == 'reg':
        y = round(3 * m + .5 * f + 7 * t + (20 if pl == 'pro' else 0) + (60 - 4 * m if hit else 0) + g.gauss(0, 6), 1)
        f = '' if g.random() < .1 else f
    elif world == 'multi':
        z = m + f + 5 * t + g.gauss(0, 5)
        z = 160 - z if hit else z
        y = 'low' if z < 75 else 'mid' if z < 110 else 'high'
    else:
        z = t * 8 - m + (10 if pl == 'basic' else 0) + g.gauss(0, 6)
        z = -t * 8 + m + f * .3 - 10 + g.gauss(0, 6) if hit else z
        y = 'yes' if z > 0 else 'no'
    return [m, f, t, pl, y]


def reviewed(g, world):
    if world != 'multi':
        return 'yes', 1
    p = g.choice([.3, .8])
    return ('yes' if g.random() <= p else 'no'), round(1 / p, 4)


def write(path, rows, header):
    with open(path, 'w', newline='') as f:
        csv.writer(f).writerows([header] + rows)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('out')
    a.add_argument('--seed', type=int, default=int(os.environ.get('MLOOP_WALK_SEED', '1')))
    a.add_argument('--worlds', default='flip,segment,reg,multi')
    o = a.parse_args()
    for world in o.worlds.split(','):
        g = random.Random(o.seed * 101 + len(world))
        d = os.path.join(o.out, world)
        os.makedirs(d, exist_ok=True)
        write(os.path.join(d, 'train.csv'), [row(g, world, False) for _ in range(1500)], H)
        batch = lambda name, n, changed: write(os.path.join(d, name), [row(g, world, changed) + list(reviewed(g, world)) for _ in range(n)],
                                               H + ['reviewed', 'weight'])
        for k in range(5):
            batch(f'steady-{k + 1:02d}.csv', 200, False)
        for k in range(3):
            batch(f'after-{k + 1:02d}.csv', 200, True)
        for k in range(2):
            batch(f'back-{k + 1:02d}.csv', 100, False)
        for k in range(20):
            batch(f'before-{k + 1:02d}.csv', 100, False)
        moved = []
        for _ in range(400):
            r = row(g, world, False)
            r[1] = round(r[1] + 40, 2) if r[1] != '' else ''
            moved.append(r[:4])
        write(os.path.join(d, 'moved.csv'), moved, H[:4])
        write(os.path.join(d, 'probe-before.csv'), [row(g, world, False) for _ in range(2000)], H)
        write(os.path.join(d, 'probe-after.csv'), [row(g, world, True) for _ in range(2000)], H)
    print(f'worlds {o.worlds} (seed {o.seed}) in {o.out}')


if __name__ == '__main__':
    main()
