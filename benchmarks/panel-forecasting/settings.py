"""Two values of one setting of `panel-forecasting` against each other, through the product: `long_season` 0 and 364, or `--setting refit`, false and true.

    python settings.py --mloop <path to mloop> [--cells 28:560,28:1095,112:730] [--seeds 1,2] [--jobs 6] [--setting long_season|refit]

A cell is horizon:days of history. Prints, for each kind of series and seed, the WAPE without and with it, and the change. The history ends
on the same day whatever its length; forecasts of up to 112 days are made from four later days.
"""
import argparse
import csv
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SERIES, DAYS, AFTER = 20, 1400, 3 * 28 + 112     # AFTER: the days kept after every history, for the four forecasts
KINDS = ["yearly", "yearly-phase", "none", "drift"]     # one yearly pattern for all, each its own phase, no season of the year, none and a wandering level


def panel(kind, seed, days):
    r = np.random.default_rng([seed, KINDS.index(kind)])
    t = np.arange(DAYS)
    out = np.empty((SERIES, DAYS))
    for s in range(SERIES):
        size = 10 ** r.uniform(1, 3)
        week = 1 + .25 * np.sin(2 * np.pi * (t % 7) / 7)
        phase = 0 if kind == "yearly" else r.uniform(0, 365)
        year = 1 + (.35 * np.sin(2 * np.pi * (t + phase) / 365.25) + .2 * np.sin(4 * np.pi * (t + 2 * phase) / 365.25) if kind.startswith("yearly") else 0)
        level = np.exp(np.cumsum(r.normal(0, .012 if kind == "drift" else .004, DAYS)))
        out[s] = size * week * year * level * np.exp(.1 * r.normal(0, 1, DAYS))
    return out[:, DAYS - AFTER - days:]


# Without and with; the season of the year is compared on the models as they were measured.
SETTINGS = {
    "long_season": ("long_season: 0\n      refit: false", "long_season: 364\n      refit: false"),
    "refit": ("refit: false", "refit: true"),
}


def run(mloop, setting, kind, seed, days, horizon):
    values = panel(kind, seed, days)
    folder = tempfile.mkdtemp(prefix="mloop-panel-")

    def write(name, until):
        with open(os.path.join(folder, name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "shop", "sales"])
            for d in range(until):
                for s in range(SERIES):
                    w.writerow([np.datetime64("2021-03-01") + d, f"s{s:02d}", round(values[s, d], 4)])

    def call(*args):
        done = subprocess.run([mloop, *args], cwd=folder, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        if done.returncode:
            raise RuntimeError(" ".join((done.stdout + done.stderr).split())[-300:])

    try:
        os.makedirs(os.path.join(folder, ".mloop"))
        os.makedirs(os.path.join(folder, "datasets"))
        write("datasets/train.csv", days)
        wape = []
        for experiment, lines in zip(("exp-001", "exp-002"), SETTINGS[setting]):
            with open(os.path.join(folder, "mloop.yaml"), "w") as f:
                f.write(f"""project: p
models:
  default:
    task: panel-forecasting
    label: sales
    horizon: {horizon}
    panel:
      series: [shop]
      time: date
      {lines}
    training:
      metric: mae
      max_trials: 10
      time_limit_seconds: 600
""")
            call("train", "datasets/train.csv", "--no-promote")
            error = total = 0
            for k in range(4):
                until = days + k * 28
                write("history.csv", until)
                call("predict", "history.csv", "--experiment", experiment, "--output", "out.csv")
                with open(os.path.join(folder, "out.csv"), newline="", encoding="utf-8-sig") as f:
                    forecast = np.array([float(r["forecast"]) for r in csv.DictReader(f)]).reshape(SERIES, horizon)
                actual = values[:, until:until + horizon]
                error += np.abs(forecast - actual).sum()
                total += actual.sum()
            wape.append(error / total)
        return wape
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mloop", required=True)
    p.add_argument("--cells", default="28:560,28:730,28:1095,112:730,112:900,112:1095")
    p.add_argument("--seeds", default="1,2")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--setting", choices=list(SETTINGS), default="long_season")
    a = p.parse_args()
    cells = [(k, int(s), int(c.split(":")[1]), int(c.split(":")[0])) for c in a.cells.split(",") for k in KINDS for s in a.seeds.split(",")]
    print("horizon,days,kind,seed,without,with,change")
    with ThreadPoolExecutor(a.jobs) as pool:
        for (kind, seed, days, horizon), (without, with_it) in zip(cells, pool.map(lambda c: run(a.mloop, a.setting, *c), cells)):
            print(f"{horizon},{days},{kind},{seed},{without:.4f},{with_it:.4f},{with_it / without - 1:+.0%}", flush=True)


if __name__ == "__main__":
    main()
