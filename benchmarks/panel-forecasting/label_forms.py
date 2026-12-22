"""Compares the ways `panel-forecasting` writes its label, through the product: `mloop train`, `promote`, `predict <history>`.

    python label_forms.py --mloop <path to mloop> [--forms week-mean,scaled,difference,ratio] [--panels ...] [--seeds 1,2,3] [--jobs 3] --out results.csv

One model a panel, seed and form, trained on generated series; it then forecasts 14 days from each of four later days, given the values up to
that day. WAPE: summed absolute error over summed values. MASE: a series' mean absolute error over that of repeating the last week in its
training rows, averaged over the series, so every series counts alike whatever its size.
"""
import argparse
import csv
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DAYS, HORIZON, ORIGINS, SERIES = 730, 14, 4, 30
PANELS = ["drift", "growth", "growth-closed", "shift", "sizes", "counts", "intermittent"]


def panel(kind, seed):
    """values[series, day], promo[series, day]; the last ORIGINS * HORIZON days are not trained on."""
    rng = np.random.default_rng([seed, PANELS.index(kind)])
    days = DAYS + ORIGINS * HORIZON
    t = np.arange(days)
    promo = (rng.random((SERIES, days)) < .1).astype(int)
    week = 1 + .25 * np.sin(2 * np.pi * (t % 7) / 7)
    out = np.empty((SERIES, days))
    for s in range(SERIES):
        size = rng.uniform(50, 200)
        noise = rng.normal(0, 1, days)
        if kind == "drift":
            out[s] = size + np.cumsum(rng.normal(0, .8, days)) + 10 * (week - 1) + 5 * promo[s] + noise
        elif kind in ("growth", "growth-closed"):
            size = 10 ** rng.uniform(1, 3)
            rate = rng.uniform(-.3, 1.2) / 365
            out[s] = size * np.exp(rate * t + np.cumsum(rng.normal(0, .01, days))) * week * (1 + .3 * promo[s]) * np.exp(.08 * noise)
            if kind == "growth-closed" and s % 3 == 0:      # closed for some weeks: the level reaches zero
                for start in rng.integers(100, days - 150, 2):
                    out[s, start:start + int(rng.integers(10, 30))] = 0
        elif kind == "shift":
            level = np.full(days, size)
            for at in rng.integers(60, days - 100, 3):
                level[at:] *= rng.uniform(.6, 1.6)
            out[s] = level * week * (1 + .2 * promo[s]) * np.exp(.08 * noise)
        elif kind == "sizes":                               # sizes four orders apart, noise in proportion
            size = 10 ** rng.uniform(0, 4)
            out[s] = size * (1 + .1 * np.sin(2 * np.pi * t / 365)) * week * (1 + .3 * promo[s]) * np.exp(.15 * noise)
        elif kind == "counts":
            out[s] = rng.poisson(rng.uniform(1, 8) * week * (1 + .5 * promo[s]))
        else:
            out[s] = np.where(rng.random(days) < rng.uniform(.1, .35) * (1 + promo[s]), rng.poisson(3, days) + 1, 0)
    return np.round(out, 3), promo


def write(path, values, promo, until, ahead=0):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "shop", "sales", "promo"])
        start = np.datetime64("2023-01-02")
        for d in range(until + ahead):
            for s in range(len(values)):
                w.writerow([start + d, f"s{s:02d}", values[s, d] if d < until else "", promo[s, d]])


def scores(values, forecasts):
    """forecasts[origin][series, step]"""
    past = values[:, :DAYS]
    naive = np.abs(past[:, 7:] - past[:, :-7]).mean(1)
    actual = np.stack([values[:, DAYS + k * HORIZON:DAYS + (k + 1) * HORIZON] for k in range(ORIGINS)])
    error = np.abs(np.stack(forecasts) - actual)
    return error.sum() / np.abs(actual).sum(), (error.mean((0, 2)) / naive).mean()


def run(mloop, kind, seed, form, trials):
    values, promo = panel(kind, seed)
    if form == "week-mean":
        return scores(values, [np.repeat(values[:, DAYS + k * HORIZON - 7:DAYS + k * HORIZON].mean(1, keepdims=True), HORIZON, 1) for k in range(ORIGINS)])
    folder = tempfile.mkdtemp(prefix="mloop-panel-")
    try:
        def call(*args):
            done = subprocess.run([mloop, *args], cwd=folder, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
            if done.returncode:
                lines = [l.strip() for l in (done.stderr + done.stdout).splitlines() if "rror" in l or "needs one above" in l]
                raise RuntimeError(f"{args[0]}: {(lines or ['?'])[0][:160]}")
        os.makedirs(os.path.join(folder, "datasets"))
        os.makedirs(os.path.join(folder, ".mloop"))
        metric = "rmse" if kind == "intermittent" else "mae"
        with open(os.path.join(folder, "mloop.yaml"), "w") as f:
            f.write(f"""project: p
models:
  default:
    task: panel-forecasting
    label: sales
    horizon: {HORIZON}
    panel:
      series: [shop]
      time: date
      known_ahead: [promo]
      label_form: {form}
    training:
      metric: {metric}
      max_trials: {trials}
      time_limit_seconds: 600
data:
  train: datasets/train.csv
""")
        write(os.path.join(folder, "datasets", "train.csv"), values, promo, DAYS)
        call("train", "--no-promote")
        call("promote", "exp-001", "--force")
        forecasts = []
        for k in range(ORIGINS):
            until = DAYS + k * HORIZON
            write(os.path.join(folder, "history.csv"), values, promo, until, HORIZON)
            call("predict", "history.csv", "--output", "out.csv")
            with open(os.path.join(folder, "out.csv"), newline="", encoding="utf-8-sig") as f:
                rows = sorted(csv.DictReader(f), key=lambda r: (r["series"], r["date"]))
            forecasts.append(np.array([float(r["forecast"]) for r in rows]).reshape(SERIES, HORIZON))
        return scores(values, forecasts)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mloop", required=True)
    p.add_argument("--forms", default="week-mean,difference,ratio,scaled")
    p.add_argument("--panels", default=",".join(PANELS))
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cells = [(k, int(s), f) for k in a.panels.split(",") for s in a.seeds.split(",") for f in a.forms.split(",")]

    def one(cell):
        try:
            wape, mase = run(a.mloop, *cell, a.trials)
            return (*cell, f"{wape:.4f}", f"{mase:.4f}", "")
        except RuntimeError as e:
            return (*cell, "", "", str(e))

    with ThreadPoolExecutor(a.jobs) as pool, open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "seed", "form", "wape", "mase", "refused"])
        for row in pool.map(one, cells):
            w.writerow(row)
            f.flush()
            print(*row, flush=True)


if __name__ == "__main__":
    main()
