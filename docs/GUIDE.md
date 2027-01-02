# MLoop User Guide

Complete guide for using MLoop, the ML.NET CLI tool for building and managing machine learning models.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Core Commands](#core-commands)
3. [Deployment Commands](#deployment-commands)
4. [Data Preprocessing](#data-preprocessing)
5. [Extensibility](#extensibility)
6. [Project Structure](#project-structure)
7. [Best Practices](#best-practices)
8. [Troubleshooting](#troubleshooting)
9. [Exit Codes](#exit-codes)

---

## Quick Start

### Installation

`dotnet tool install --global mloop`, or download the binary for your platform from
[GitHub Releases](https://github.com/iyulab/MLoop/releases) and place it in your PATH. Either one runs on the .NET 10 runtime
(`Microsoft.NETCore.App` 10.0 or later) already on the machine — the binary does not carry one, nor the server (`mloop serve`
needs the tool). The README says how to carry the runtime to a machine with no .NET and no network.

```bash
# Self-update to latest version
mloop update
```

### Initialize Project

```bash
# Create new ML project
mloop init my-ml-project --task regression
cd my-ml-project

# Project structure created:
# .mloop/               # Project marker
# datasets/             # Your training data goes here
# models/
#   ├── staging/        # All experiments
#   └── production/     # Promoted model
# predictions/          # Prediction outputs
```

### Train Your First Model

```bash
# 1. Add your training data
cp ~/data/train.csv datasets/train.csv

# 2. Train with AutoML (60 seconds)
mloop train datasets/train.csv --label price --time 60

# Output (after the search's progress lines):
# ── Training Complete! ──
# > Model: default
# > Experiment ID: exp-001
# > Best Trainer: FastTree
# > Training Time: 60.1s
# then a table of the metrics (R SQUARED, RMSE, MAE, ...) for the held-out rows, and under it
# "Validated on the training rows: R SQUARED 0.4316 ± 0.102 (standard error over 5 folds)" — what the search
# validated the kept model at, with how far that could move on other rows. The table is one split: on a
# few hundred rows it can sit well away from the validated score, and the standard error says by how much to trust either.
# (`--json`: `validated` on the result event; the experiment's report.md: "Validated on the training rows")
# "Answering every row with the training rows' mean: R SQUARED -0.0021" — what an answer that reads no feature scores on
# the same held-out rows, which the table is read against (`--json`: `baseline`; see "What a score is read against")

# 3. Make predictions
mloop predict
# Auto-uses production model + datasets/predict.csv
# Output: predictions/default-predictions-20241110-143022.csv
```

---

## Core Commands

### `mloop init`

Initialize a new ML project with filesystem structure.

```bash
# Basic usage
mloop init <project-name> --task <regression|binary-classification|multiclass-classification>

# Examples
mloop init sales-forecast --task regression
mloop init fraud-detection --task binary-classification
mloop init sentiment-analysis --task multiclass-classification
```

**Created Structure**:
```
my-project/
├── .mloop/
│   └── scripts/
│       ├── hooks/       # Lifecycle hooks (pre-train · post-train · pre-predict · post-evaluate)
│       └── metrics/     # Custom metrics
├── datasets/
├── models/
│   ├── staging/
│   └── production/
└── predictions/
```

### `mloop train`

Train models with MLoop's trainer search (over ML.NET's trainers) and automatic experiment tracking.

```bash
# Basic training
mloop train [data-file] [options]    # the label is --label, or the one in mloop.yaml

# What to train:
#   --name, -n <model>          Model name (default: 'default')
#   --label, -l <column>        Label column (default: from mloop.yaml)
#   --task, -t <type>           ML task type (default: from mloop.yaml)
#   --metric, -m <name>         Metric to optimize (default `auto`: AUC for a binary task, log-loss for a
#                               multiclass one — the log-loss of the calibrated probabilities, as the
#                               model is served —, the task's primary metric otherwise; a binary run is
#                               recorded and judged for promotion on its AUC, a multiclass
#                               one on macro accuracy). Case and
#                               separators do not matter (F1Score, f1-score and f1_score are one
#                               name); an unknown name, or one the task cannot optimize, is
#                               refused before training starts. A regression optimized for `mae` also
#                               tries its best trials fitted for the absolute error (the trainers
#                               minimize the squared one): the trials with AbsoluteError=true, at most
#                               five beyond --max-trials
#   --test-split <0-1>          Test split fraction (default: 0.2)

# Time budget:
#   --time <seconds>            Fixed training time limit. Without it, the budget is estimated from
#                               the data (auto-time) unless mloop.yaml sets time_limit_seconds
#   --auto-time                 Force the estimate even when mloop.yaml sets time_limit_seconds
#   --max-trials <n>            Stop the trainer search after n trials (within the time budget; also
#                               training.max_trials in mloop.yaml). The search's seed is fixed, so the
#                               same n gives the same search on a fast machine and a slow one. Tasks
#                               that run no search (clustering, anomaly detection, recommendation,
#                               forecasting, deep learning) refuse it. With a trial limit there is no
#                               auto-time estimate (it would run the same search twice): --time, or 300s,
#                               is only the ceiling, and --auto-time with --max-trials is refused
#   --trainers <a,b>            Search among these trainers only (also training.trainers: [a, b] in
#                               mloop.yaml), e.g. SdcaMaximumEntropy,LightGbm. A retraining of a table
#                               whose good trainer is known need not try the others again: with one
#                               trainer and a small --max-trials it is a few fits. A name the task does
#                               not have is refused with the list of those it has
#   --settings-from <id>        No search: the trainer and hyperparameters an earlier experiment settled on
#                               (or 'production'), validated and fitted once on this data. --trainers,
#                               --max-trials, --ensemble and --auto-time are refused with it. The settings
#                               are the ones that were best on the earlier data: search again when the
#                               columns or the task change, and now and then when they do not
#   --no-auto-time              Disable the estimate (falls back to 300s)
#                               Deep-learning tasks (text classification, NER, sentence similarity,
#                               question answering, object detection) run 10 epochs whatever the
#                               budget — a fit cannot stop early and keep a model. Their progress
#                               bar counts epochs and estimates the time left after the first one.
#   --epochs <n>                Epochs those tasks train for (also training.epochs in mloop.yaml;
#                               default 10). It is their one dial on cost: on a CPU an object-detection
#                               epoch over a few hundred images takes minutes, so a first run with
#                               --epochs 2 shows what the fit costs before a full one. Other tasks
#                               refuse it (image classification already stops on its own once accuracy
#                               stops improving; tabular tasks search trainers, they do not run epochs)

# Data:
#   --data, -d <files...>       Training file(s); several files with the same schema are merged
#   --auto-merge                Merge every same-schema CSV found in datasets/
#   --drop-missing-labels       Drop rows with a missing label (default: on wherever the label is
#                               a target to learn; off for a time series, whose label is the series)
#   --max-rows <n>              Cap on training rows; larger data is sampled (random for
#                               regression/anomaly, stratified for classification; a time series
#                               keeps its latest rows)
#   --sampling-strategy <s>     'random' or 'stratified' when --max-rows applies (alias: --sampling);
#                               refused for a time series
#   --seed <n>                  Random seed for sampling (default: 42)
#   --balance [strategy]        Class balancing: 'auto' (to 10:1 when the ratio exceeds 10:1),
#                               'none', or a target ratio such as '5'; bare --balance means 'auto'
#   --group-column <column>     Query/group column for the ranking task
#   --user-column <column>      User column for the recommendation task (who rated)
#   --item-column <column>      Item column for the recommendation task (what was rated)
#   --weight <column>           Column that weights the rows (binary, multiclass, regression);
#                               never a feature. Same as `weight:` in mloop.yaml
#   --split-group <column>      Column that names what a row belongs to (a lot, a patient, a machine):
#                               its rows are trained on together or tested on together (binary,
#                               multiclass, regression); never a feature. Same as `split_group:`
#   --present-rule <rule>       How the answer is decided today, e.g. "ng if pressure / temperature > 0.27":
#                               scored beside the model on the held-out rows, and a model that is not
#                               clearly better is not promoted (binary, regression). Same as `present_rule:`
#   --split-time <column>       Column that says when a row is from: the latest rows are tested on
#                               (binary, multiclass, regression); never a feature. Same as `split_time:`
#   --label-transform log       Learn the logarithm of the label (regression; every label above zero);
#                               answers and metrics stay in its own unit. Same as `label_transform: log`
#   --portable                  Train only with steps ONNX can express, so `mloop export onnx`
#                               works (binary, multiclass, regression). Same as `portable: true`
#   --ensemble                  Weigh a blend of the search's best trials also where --time is under
#                               20 seconds; from 20 on it is the default (binary, multiclass, regression).
#                               Same as `ensemble: true`
#   --no-ensemble               Keep the single best trial: a smaller file, a quicker answer, as a rule
#                               more error. Same as `ensemble: false`
#   --refit-full                Save a model fitted again on every row once it is measured (binary,
#                               multiclass, regression); the default with --split-time. Same as `refit_full: true`
#   --no-refit-full             Save the model that was measured, which has not learned the rows held
#                               out. Same as `refit_full: false`
#   --allow-unread-text         Train a text task on text its model cannot read (more than half of a
#                               column above Latin-1, such as Korean) — refused without it
#   --input-contract <name>     Your name for how the rows were prepared (your preprocessing's
#                               version), kept with the experiment; see "Input contract" below

# Before and after training:
#   --analyze-data              Analyze data quality and print preprocessing recommendations
#                               without training
#   --generate-script <path>    Write a preprocessing script from that analysis
#   --no-promote                Skip automatic promotion to production
#   --json                      Newline-delimited JSON events (phase/trial/warning/working/result/promotion/error)
#                               on stdout instead of the rich display; `working` comes when a minute passed
#                               without another event while the run computes; --analyze-data answers with one
#                               `analysis` event (its `issues`) and --generate-script with a `script` event
#                               — after `result`, `promotion` says whether the
#                               experiment went to production (`promoted`) and, when not, why
#                               (`keptInStagingReason`), as a POST /train job does

# Examples
mloop train datasets/train.csv --label price --time 120
mloop train data/sales.csv --label revenue --time 300 --metric r_squared
mloop train data/fraud.csv --label is_fraud --time 180 --test-split 0.3

# Ranking: the held-out share is held out by query. A query's rows are all in training or all in the test,
# and the test NDCG is that of queries the model has not seen. `mloop evaluate` on a file of new queries
# scores that file's own queries, whatever ids the model was trained on. The two ranking trainers are compared on
# queries held out of the training share, and the one reported is the winner fitted again on the whole share and
# scored once on the test queries (a share of fewer than ten queries has none to spare: the first trainer that fits is used).
mloop train rank.train --label label --group-column qid --test-split 0.2

# Recommendation: one row per rating. Name the column that says who rated, the one that says what was rated, and the
# rating itself (--label). They are written to mloop.yaml (user_column, item_column), as --group-column writes its key;
# `mloop init` puts placeholders there (user_id, item_id), which train refuses when the file has no such column.
# `mloop predict` takes a file of user and item pairs and answers a score per pair near the scale of the ratings (a score can
# overshoot its ends a little; it is not clamped).
mloop init shop --task recommendation
mloop train datasets/ratings.csv --label rating --user-column user --item-column item
mloop predict datasets/pairs.csv

# Multi-file training (v0.4.0+)
mloop train --data normal.csv outlier.csv --label Target --task regression
mloop train --auto-merge --label Status --task binary-classification

# Class imbalance handling (v0.5.0+)
mloop train data.csv --label is_fraud --task binary-classification --balance auto
mloop train data.csv --label defect --task binary-classification --balance 5  # Target 5:1 ratio
mloop train datasets/images --task image-classification --balance 3   # oversamples the smaller classes of the training split

# Weighted rows — e.g. labels from a recheck sample, each row weighted 1/π
mloop train data.csv --label risk --task binary-classification --weight inv_pi
```

**The time limit and large tables.** `--time` is the budget of the trainer search, the final fit included. A run lasts
longer than its limit by the time to read the file and to score the held-out rows (a fifth of it by default) — and that
time grows with the model the search finds: a forest of thousands of trees scores slowly. A search
always finishes its first trial so that it returns a model, and a trial costs more the more rows it fits — and, for a
one-versus-all trainer, the more classes: the smallest forest took 7.9 s on 100 classes and 4,000 rows, where
maximum-entropy L-BFGS took 0.9 s. So a multiclass search opens with a trainer that fits one model when the label has
five classes or more, and from 50,000 training rows the search times its own first trial on a sample of 10,000 rows
first: when that trial on all the rows would take more than a tenth of `--time`, the trials run on the largest sample
of 10,000 × 2^k rows for which it would not, and the chosen settings are fitted on all the rows — or, when that fit
would take more than half of `--time`, on the sample and as many more rows as the time left pays for (a warning says how many;
a longer `--time` buys more). A search on a sample takes the trainer that leads through its next starting settings, while they
fit the time left, before it opens another trainer: with time for a few trials, one trial of each trainer's smallest model finds
no better one. On generated tables
(Linux x64 runner with four cores, 20 numeric columns, `--time 60`) training took 66–71 s at 100,000 rows and
84–131 s at 1,000,000 (the longest where the search found a forest of thousands of trees). The worst case, 1,000,000 rows and 100 classes, took 884 s and 8 GB before the search
learned to size itself, and takes 108 s and 0.9 GB now.

A label of hundreds of classes makes a trial costly well below 50,000 rows — a softmax's weights and a boosted model's trees
are per class too — and a sample would not help there: under 15,000 rows a trial is three folds, so it fits about as many
rows as a holdout on twice the table. Training says so as it happens: when the probe of a large table forecasts a first
trial longer than `--time`, before the search starts; on any table, the moment the first trial passes `--time` without
finishing; and at the end, how long the first trial took and how long fitting the chosen model on all the rows took after
it, which on such a table is about as long again.

**Weighted training** (`--weight <column>`, or `weight: <column>` under the model in `mloop.yaml`):
each row counts by its weight — the relative frequency it should have, such as 1/π for a row drawn
with probability π, or a lower weight for a less reliable label source. AutoML takes a weight
column and does not pass it to the trainers it builds, so MLoop resamples instead: the training
rows are split into the rows models are fitted on and the rows they are chosen on, each part is
resampled in proportion to the weight on its own (the same row is never on both sides), and the test
metrics are weighted too — every metric of the task, under its usual name, with `report.md` and the
training output saying "Each test row counts by its *column*". The weight is never a feature. It
applies to binary-classification, multiclass-classification and regression; on any other task, with
`--balance`, on the label column itself, or on a column also declared a feature, training refuses it
instead of ignoring it. Weights must be zero or positive numbers, and not all zero.

Metrics weighted by different columns — or one weighted and one not — share names, not a
distribution. Training therefore does not promote a model over a production model measured another
way (it says so and leaves production unchanged; promote explicitly once both are scored on one
evaluation set with `mloop evaluate … --weight`), and `mloop compare` warns, adds a Weight row, and
carries `weightsDiffer` and each experiment's `weightColumn` in `--json`.

**Split by group** (`--split-group <column>`, or `split_group: <column>` under the model in
`mloop.yaml`): for a table with several rows of one thing — pieces of a lot, visits of a patient,
readings of a machine — whose outcome those rows share. Split row by row, the test asks about things the
model has already seen rows of; it can recognise each and score well, then fail on the next one. With
this declared, the rows of one value go to training together or to the test together. The folds the
search compares models on, the rows probabilities are calibrated on, and a regression's interval
are split the same way, so the score is that of values the model has not seen. The column is never a
feature. Classes are spread over the parts as evenly as whole groups allow, and training says how many values went to
each side. It warns when fewer than ten are tested on, and when a class is found in fewer than five of them: the score then
rests on those few. A row with an empty value is a group of its own.

It applies to binary-classification, multiclass-classification and regression. Training refuses it on
any other task, on the label or weight column, on a column also declared a feature, and when the column has too few
values to train, choose and test on. A column that names a thing and that the answer follows is
pointed out when one column alone predicts the label: the warning then names `--split-group`.

Rows written more than once do the same to a score without any column that names them: copies fall on both sides of the
split. Training warns when a tenth of the rows or more equal another row in every column the model reads, the label
included, and that is more than the table's own values give by chance. Keep one of each and train again:
`fileprepper drop-duplicates -i datasets/train.csv -o datasets/train-once.csv`.

Training also warns when a quarter of the rows or more are *nearly* the same as others and share their label: several
readings of one thing in a table that does not name the thing. Add a column that does, and pass it as `--split-group`. The
warning needs the readings to be much closer to one another than the things are; silence does not mean there are none. Tables of more than four
million cells are not looked at.

`POST /train` takes `"splitGroup"` for the same, and a job and an experiment report it as `splitGroup`.

**Beside the way it is decided today** (`--present-rule "<rule>"`, or `present_rule: <rule>` under the model in `mloop.yaml`): where
people already decide by a limit or a formula, that is what a model has to beat, and its own score does not say whether it does. Write the rule down:

```yaml
    present_rule: ng if pressure / temperature > 0.27                 # the answer it gives, and when; the other answer elsewhere
    # present_rule: ng if pressure > 70 and machine == M3 or drip > 9    comparisons joined by and / or (and binds tighter)
    # present_rule: 1.8 * width + 4                                      a regression: the expression that gives the number
```

Training answers the held-out rows with both and compares them row by row, as `mloop evaluate --against` compares two models: `presentRule` in the `result` event of `--json`,
a line under the metrics and in `report.md`. A model that is not clearly better there does not pass the quality gate — it stays in staging, `mloop promote` refuses it, `--force`
overrides. A rule that cannot be compared holds the model back too. The rows compared are the ones neither saw: the rule is not fitted, and the model was trained on the
others. The measure is the error rate (squared error for a regression) at the point the model answers yes, so where a miss costs far more than a false alarm, weigh the two
yourself. It applies to binary classification and regression; a name in the rule that is no column, or an answer no row has, is refused before the run.
`POST /train` takes `"presentRule"` for the same, and `GET /jobs/{id}` and `GET /experiments/{id}` answer with the comparison as `presentRule`.

**Rows still being watched** (`event:` under the model in `mloop.yaml`): a table about how long something takes - until a customer
leaves, a machine fails, a buyer returns - holds rows to which it has not happened yet. Their time is the time so far. Declare the two columns:

```yaml
models:
  default:
    task: regression
    label: months
    event:
      column: churned     # whether it has happened
      time: months        # how long the row was watched: until it happened, or until now
```

Neither column is then a feature: beside the other as the label, each says something of the answer that is not known when a prediction is made.
Training warns that MLoop learns every row as if it had been watched to its end - predicted times are too short, and a predicted chance too low - and changes
neither the labels nor the score. MLoop has no survival task. A binary label with a stated time (`left within 6 months`), made from the rows
watched at least that long or whose event came earlier, is a question it can be asked, though leaving out the rows watched for less makes
the event look more frequent than it is.

It does not order rows by time: when the model will be asked about later rows, split by time instead.

A score on unseen groups and a score on unseen rows answer different questions. As with weights, training
does not promote a model over a production model tested the other way, `promote --best` does not choose
between the two kinds, and `mloop compare` warns and carries `splitsDiffer` and each experiment's
`splitGroup` in `--json`. Score both on one file of new groups with `mloop evaluate` to compare them.

**Split by time** (`--split-time <column>`, or `split_time: <column>` under the model in `mloop.yaml`):
for a model that will be asked about a later period than the one it is trained on — sales of next month,
the next weeks of a machine. Split row by row, a tested day has the days around it in training, and the
model is scored on filling it in. With this declared, the latest rows (the share `test_split` asks for)
are tested on, and the search compares models on three later periods of the rest - its latest sixth, the sixth before, and the one before that -
each answered by a model of the rows before it (on its latest fifth alone when its times or classes do not fill three). Rows of one time are never
on both sides. The share is of the rows, so a busier period counts for more time.

The column holds dates (`2024-01-15`, `2024-01-15 09:30`) or numbers that grow with time (a year, a step,
a Unix time), in every row; a date with its day first (`31/12/2023`) is not guessed at and is refused. It is
never a feature: every time the model will be asked about is past the ones it has seen. Its parts are read, as
those of any date (below), because they come round again; `type: ignore` under `columns:` leaves them out. Training says so when a model
reads parts of a date and its rows are split without looking at time.

Training names the two periods, and `testPeriod` carries them in the `result` event of `train --json` and
in the experiment's `metadata.json` and `GET /experiments/{id}` (`column`, `trainFrom`, `trainTo`, `testFrom`, `testTo`, `testTimes`). Read
them beside the score: one tested on two months says little about three years ahead. One later period is also one
draw: a quiet or a turbulent one moves the score either way. The model that is measured was trained
on the rows before the cut, and on a process that drifts one that has not seen the latest rows answers worse. So once it is measured the model is
fitted again on every row, the latest included, and that one is saved (`--refit-full`, below, is the default with a time split): on 22 public tables with dates, a fifth of the rows
tested on, it answered the rows after them better on 15 and worse on one. The score stays that of the measured model. `--no-refit-full`, or `refit_full: false`, saves the
measured model itself, where the score has to be of the very model that is served; training then says that it has not learned the latest rows.

It applies to binary-classification, multiclass-classification and regression, and not together with `split_group`.
Forecasting and time-series anomaly detection hold out the end of their series already. A two-class label needs
both classes in each period. `POST /train` takes `"splitTime"`. Scores by time are kept apart from the others
as scores by group are, with `splitTime` beside `splitGroup` in `--json`.

**Learning the logarithm of the label** (`--label-transform log`, or `label_transform: log` under the model in `mloop.yaml`) is for a
regression whose label spans orders of magnitude and whose error matters as a share of the value - sales of small and large shops, prices,
durations. Trained on the label itself, the large rows decide what is learned and the small ones can be answered many times over. Predictions,
their intervals and the error metrics stay in the label's own unit, so the experiment compares with the others as it is. Judge it by `mape` (below), and rank
the trials by it with `--metric mape`: `r_squared` and `rmse` are decided by the large rows again.

- Every label must be above zero; a row that is not is named and the run refused before it starts.
- An answer is nearer the median than the mean of what could happen, so a **sum** of answers comes out low. Where totals matter, train on the label itself.
- A prediction's interval is a factor around the answer (from the answer divided by 1.3 to the answer times 1.3, say), so it is as wide as the value is large and never
  reaches zero. The run's numbers for it are logarithms, under names of their own: `interval_log_half_width_90` of 0.26 is a factor of 1.3.
- The model cannot be exported to ONNX, so it is refused together with `portable`. `POST /train` takes `"labelTransform"`.

**`mape`** is the mean absolute error as a share of the label: 0.1 is ten per cent. Training and `evaluate` report it for a regression, weighted
when the run is. A label of zero has no such share, so it is left out then, and refused as `--metric`.

**Portable training** (`--portable`, or `portable: true` under the model in `mloop.yaml`) trains with
steps an ONNX runtime computes exactly, so `mloop export onnx` can export the model. The difference
is in text columns: instead of ML.NET's text featurizer (which has no ONNX form) each text column is
featurized as counts of character n-grams of lengths 1 to 4, case-sensitive — word tokenization and
text normalization do not reproduce exactly in ONNX Runtime. On the UCI SMS spam data (60 s) a
portable model scored accuracy 0.9848, AUC 0.9948 against 0.9865, 0.9874 for the default. Numeric
and category columns train the same either way. Binary classification, multiclass classification and
regression; the experiment records `portable: true`.

**Category columns** are one-hot encoded, one feature a value. In a regression the boosted trees (`FastTree`, `LightGbm`) can also divide a
category's values into two sets at one split, which reads a column of many values in fewer splits. The search tries both ways and records the one
a trial used among its settings (`CategoricalSplit`: `sets` or `one-value`); there is nothing to set.

**Ensemble training** is the default in binary and multiclass classification and regression when the time limit is 20 seconds or more
(`--ensemble`, or `ensemble: true` under the model in `mloop.yaml`, asks for it at any limit; `--no-ensemble`, or `ensemble: false`, keeps the single best trial).
It keeps the out-of-fold answers of the search's best ten trials, and of the
best two of each trainer, and looks for a weighted average of up to five of them that scores better, on the run's metric, than the
best trial alone. A regression without text columns also tries a small neural network (`NeuralNetwork`): alone it is often worse than
trees, and it is wrong in other places, which is what a blend gains from; and extra trees (`ExtraTrees`), a forest whose splits are drawn at random,
which is often the better model where the answer changes smoothly with the columns. It does not try the random forest (`FastForest`), which took a quarter of the time
and was seldom a member; `--trainers` with `FastForest` among the names brings it back. Such a regression on all its rows tries every trainer once, the cheapest first, and then the
one that leads at its next starting settings, before the search chooses trainers by what they gain. A binary classification without text columns tries extra trees too, not the network. When a blend scores better, the model is that blend — several models in one `model.zip`, which
`predict`, `serve` and `evaluate` read as any other; a classifier's probabilities are calibrated on the
blend's own out-of-fold answers. A multiclass blend averages the logarithms of the class probabilities, has to
beat the best trial with both calibrated, and is made for at most 30 classes. When none does, or no blend that does can be fitted in the time left, the single
best model stands and `metadata.json` says why (`result.ensemble.skippedBecause`). A blend costs: the
search stops when what is left of the time limit is what fitting the members takes (after 70 % of it at the earliest), the model file is larger and a single-row request to `serve` takes longer. Measured on six public tables of 1,000 to 37,000 rows
(20 seconds of training, Linux x64): the model file was 0.16 to 0.8 MB on four of them and 11 and 23 MB on the two large regressions, where the blend holds forests of extra trees, against under 0.2 MB
for the single model; the first answer after `serve` starts took 0.5 to 2.3 s against 0.4 to 0.6, and a later one 15 to 47 ms against 6 to 14. `mloop export onnx` writes a blend as one graph, its members (a neural network and extra trees too) and their average together; as with a
single model, a column of free text needs `--portable`, which combines with `--ensemble`. `POST /train` takes `"ensemble": true` or `false` for the same
(absent: `mloop.yaml` decides, then the time limit; `true` is refused with 400 for another task). A run that weighed a blend records
`ensemble: true` in `config.json` and, under `result.ensemble` in `metadata.json`, the members, their
weights and the out-of-fold score of the blend and of the best trial.

**A final fit on every row** (`--refit-full`, or `refit_full: true` under the model in `mloop.yaml`; the default with `split_time`, unless
`--no-refit-full` or `refit_full: false` says otherwise; binary classification, multiclass classification and regression). Training holds a share of the rows out to measure the model, so the saved model has
not learned from them. With this option the run measures the model as always, and then fits the same trainer, settings and
featurization once more on all the rows and saves that model. What it changes and what it does not:

- **The metrics are of the model fitted without the held-out rows, not of the saved one.** No row is left that the saved model has not
  seen, so its own score cannot be measured. `mloop train`, `report.md`, `mloop list` and `mloop compare` say so beside the metrics,
  and `result.refit.rows` in `metadata.json` (`refitRows` in `mloop list --json`) has the rows the saved model was fitted on.
- The probability calibration, a regression's prediction intervals and the quality gate come from the measured model too; metric
  scripts and post-train hooks are given that one.
- It takes one more fit, after the time limit. When that fit fails, or scores on the rows it learned far below what the search
  validated, the measured model is saved with a warning and `result.refit.skippedBecause` says why.
- With `--balance`, the held-out rows are added as they are, not balanced.
- A `mloop retrain` turn never lets a candidate learn the answers it is compared with production on: where they are the rows tested on, there is no final fit.

Use it when rows are few and the ones held out are worth learning from; to compare a saved model with another on new rows, use
`mloop evaluate --against` on a file neither was trained on. `POST /train` takes `"refitFull": true` or `false`.

**Input contract** (`--input-contract <name>`; `POST /train` takes `"inputContract"`). A model answers rows prepared
another way — a text column normalized differently, a token replaced by a placeholder — without an error, and answers
them wrongly. When your application prepares rows itself, name that preparation (`prep-v2`) when you train; the name is
kept in the experiment's `config.json` and returned by `mloop list --json`, `GET /experiments`, `GET /experiments/{id}`,
`GET /info` and the ONNX manifest. Name it again when you predict (`mloop predict --input-contract`,
`POST /predict?inputContract=`): rows named under another contract than the answering experiment's are refused (exit 1;
409 from the server) with both names, before anything is scored. When only one side names a contract — a model trained
before you started naming them, or a request that names none — the rows are answered, and the answer says the contract
was not checked: a warning, and `inputContractUnchecked` (`requested` · `trained`) in `--json` and the server's answer.
MLoop compares the two names exactly and reads nothing in them; at most 200 characters, no control characters.

**Automatic Features**:
- **Data File Formats**: besides CSV, `train`, `predict`, `evaluate`, `info`, `analyze` and `detect`
  take `.parquet`, `.xlsx`/`.xls`, `.json` (an array of objects) and `.tsv` files. A Parquet struct
  column becomes one column per leaf, named by its dotted path — a label stored as `labels.label` is
  passed as `--label labels.label` — and a list column becomes one column of JSON text, which training
  does not read as a feature (`info` shows it as `Excluded (Structured)`); unpack it into rows first.
  SVMlight / libsvm files (`label [qid:q] index:value …`, as learning-to-rank sets are published) are
  read too — by the `.svm`/`.svmlight`/`.libsvm` extensions or by their lines, so `rank.train` works —
  as `label`, `qid` and `f<index>` columns; a group-size file beside the data (`rank.train.query`)
  supplies `qid`. Train a ranking model on one with `--label label --group-column qid`.
  **A folder of data files** in one format is read as one table, rows in file-name order — the shape
  of exports that write a file per record (`mloop train readings/ --label temp`), which could not be
  listed one by one past the command line's length limit. Files of mixed formats or different columns
  are refused by name; other files in the folder (`.done` markers, notes) are left out. A folder laid
  out for image classification or object detection stays that task's input.
  A JSON file whose rows sit in a nested array takes `--records` with the dotted path to that array
  (`train`, `predict`, `evaluate`, `info`, `analyze`, `detect`): `--records data.paragraphs.qas.answers` reads each answer
  as a row, and a row also carries the fields of the items it sits in, named by their array
  (`paragraphs.context`, `qas.question`). Without it, such a file is refused with the paths that would
  read it.
- **Encoding Detection**: CP949/EUC-KR files auto-converted to UTF-8 (Korean text support); Hangul written as jamo (NFD, as macOS files often carry it) is read as the same text as syllables (NFC)
- **Schema Validation**: Same-schema files auto-detected for `--auto-merge`
- **Label Handling**: Missing labels auto-dropped for classification tasks
- **Data Quality Analysis**: Automatic class distribution and quality warnings
- **Numbers written for people**: a column whose values are numbers with a thousands separator, a percent sign or a
  currency sign (`"1,234.5"`, `12%`, `$3`) is read as text — the model sees the characters, not the size (a regression on
  a price written that way scored R² −0.004 where `1234.5` scored 0.9997) — so training warns, naming the column. Write the
  plain number in the file, or convert it in a preprocessing script (`.mloop/scripts/preprocess/`). `mloop info` warns of the same columns.
- **Text in a numeric column**: a column is typed from the first 10,000 lines of the file, so a column of numbers stays numeric when
  `N/A`, `--` or `unknown` turns up further down, and each such cell loads as a missing value — the model trains on that column with those rows
  missing, and nothing in the table showed it. Training and `mloop info` count the cells that are not numbers over every row and warn
  once they are five or half a percent of the rows (`info --json` carries `nonNumericCount`, `firstNonNumericLine` and `nonNumericExample` on the column).
  Leave a cell empty where the value is unknown, or declare the column's type in `mloop.yaml` (a declared column is not asked about).
- **Feature Exclusion**: Columns that cannot carry signal are dropped before training (see below)

**Output** (under `models/<name>/staging/exp-XXX/`):
- `model.zip` — the trained model
- `metadata.json`, `metrics.json`, `config.json` — what was trained, how it scored, how it was configured.
  The config carries `dataFileHash`, the SHA-256 of the training file as you have it, so you can
  check later which data an experiment actually saw. Classification metrics include `ece`, the
  expected calibration error of the model's probabilities (ten bins; 0 = a stated 0.8 is right 80% of
  the time) — read it before using a confidence as a threshold. It is reported, never optimized, and
  absent for a model without probabilities.
- `trials.ndjson`, `leaderboard.json` — every trial the search completed, in completion order and ranked (`direction` in `leaderboard.json` says which way is better — `unranked` for a table anomaly run without labels, whose one model has no score to be judged by).
  The model is not always the top-ranked trial: when the top trial's model is large (100,000 tree leaves or
  more — tens of megabytes), the search keeps the smallest model within one standard error of its score
  (across folds, or across slices of a large dataset's holdout) — trees × leaves, a linear model being the
  smallest — since two trials inside that margin cannot be told apart and the larger one costs time to save,
  load and score, and disk. That trial carries
  `"selected": true`, `mloop list --trials <exp-id>` marks it `(model)`, and the run says which it kept over which
- `report.md` — the experiment as a page: result, metrics, ranked trials, and each column's role (with
  the reason for any exclusion). A rendering of the files above for reading and sharing; no command
  reads it back
- A run you stop (Ctrl-C) or that fails keeps its experiment as a failed one, with the trials it had finished in the same files
  and no model; a stopped `mloop train` exits with 130
- First successful model auto-promoted to production. After that, a new model replaces production
  only when it passes the quality gate and beats production — on the same rows when the project has any
  ([how the two are compared](#how-a-new-model-is-compared-with-production)), else on the task's primary metric; a task
  that reports no primary metric is saved to staging and left for `mloop promote`

#### Which columns training drops, and how to change that

Before column inference runs, these kinds of column are removed from the feature set. Each removal is
reported once, as `Excluded from features (<reason>): <columns> — <what that means>` — as a warning on the terminal, and as a
`warning` event for a `--json` consumer — and recorded in the model's schema, so `predict` and
`evaluate` drop exactly the same columns from the data you hand them later.

| Reason | Rule | Why |
|---|---|---|
| `DateTime` | The values parse as dates or times (in classification and regression a date is read by its parts instead, below) | ML.NET would featurize the text into thousands of character n-grams |
| `Sparse` | More than 90% of the values are missing | Nothing to learn from, and a wide sparse text column can exhaust memory |
| `Constant` | Every row holds the same value (a column with one value in some rows and nothing in the others is kept — whether the value is there can be the signal) | Zero predictive signal |
| `Identifier` | A **text** column in which every row carries its own distinct, whitespace-free value — a customer id, an order number, a UUID | Pure noise as a feature, and a leak path whenever the id encodes something about the label |
| `Structured` | Every value is a JSON list or object — what a Parquet or JSON list column becomes in a table | Structure to unpack into rows or columns before training, not one value |

The identifier rule is deliberately narrow. Numeric columns are never identifiers (measurements are
distinct per row too); a value containing whitespace, a single repeated value, or a missing value
disqualifies the column; and fewer than 20 rows is not enough evidence. A strictly increasing integer
column is *not* removed — a day counter can be a real feature — but it is reported as a possible ID column, judged on the
whole file before the split, with the command to exclude it.

The decision is taken once, on the whole training file, and applied to every partition — so a
column that happens to be constant inside one split cannot give that split a different feature width.

**A date is read by its parts** in classification and regression: `sold_at` becomes `sold_at_Year`, `_Month`, `_Day`, `_Hour`, `_Minute`,
`_DayOfWeek` (0 is Sunday) and `_DayOfYear`, each where two rows differ in it. `mloop train` says so for each date column. They are the columns an `extract-date` step makes, and the
step is recorded with the model: `predict`, `evaluate` and the server take rows with the date as it is. An exported ONNX model takes the parts.
A date is read with the month first (`03/04/2025` is the 4th of March) unless the column has a day past the 12th that says otherwise; when nothing in it says, training warns, and a
step of your own with the `format:` settles it. Such a step also chooses the parts; `type: ignore` under `columns:` leaves a date out.

```yaml
prep:
  - type: extract-date
    column: sold_at
    format: d/M/yyyy                   # when the dates are not read without one
    features: [month, day_of_week]     # all of them when left out
```

A date can flatter a score: with rows split at random, a model may learn which days were unusual, which says nothing about days to come. If the model is meant for later
rows, split them by time (`--split-time sold_at`, above): training says so when it reads a date and the split did not look at time.

**To exclude a column yourself**, declare it in the project (this is policy, not a data change):

```bash
mloop features select --drop customerID,notes   # excluded from features
mloop features select --keep age,income,region  # everything else excluded
mloop features select --drop "visits_*"         # every column of that name pattern
mloop features select --reset                   # clear the policy
```

**String columns are either categories or text.** A string column is a **category**, and is one-hot
encoded, when it has at most 100 distinct values that each fill 20 rows or more on average, however
they are written (`Secondary or secondary special` as much as `INFO`), or when its values do not read
as language — short codes or levels such as `sex`, `workclass` — and it has at most 100 distinct
values (or distinct values on under a tenth of its rows). Any other string column is **text** and is featurized with word and character
n-grams (TF-IDF). Training prints which is which (`Categorical column(s): …`), the decision is made
once from the whole training file, and the saved schema records it. To decide yourself, declare the
column `type: categorical`, `type: text` or `type: answer-shares` below.

**Yes/no columns are read as 0/1.** A column whose every value is a yes/no word — `yes`/`no`,
`true`/`false`, `t`/`f`, `y`/`n` in any case — is a boolean feature in every task, including anomaly
detection, clustering and ranking. The saved schema records it as `Boolean`, and a prediction accepts
any of those spellings for it, or a JSON `true`/`false` (`mloop serve`); drift counts them by meaning,
not spelling. A column that holds `0`/`1` is a number, and one with a missing value or a third value is
a category.

This writes column overrides into `mloop.yaml` — the model's `columns:` lines only, so the rest of the file and its
comments stay as written — which you can also edit directly. An explicit type
override is honoured over inference, and — for the identifier rule — over the heuristic: a column
you declare as `text`, `categorical` or `numeric` is never dropped as an identifier, and neither is
a ranking `group_column` or a recommendation `user_column`/`item_column`.

```yaml
models:
  default:
    task: binary-classification
    label: Churn
    columns:
      customerID:
        type: ignore          # excluded from features
      notes:
        type: text            # free text — TF-IDF, never dropped as an identifier
      zip:
        type: categorical     # one-hot, even though it looks numeric
      review:
        type: text
        encoder: multilingual-minilm   # also read as a sentence vector (see below)
```

A column of whole numbers may be a code (a department, a shop). As a number it is read by its size, as `categorical` value by value, and which scores better is not
known before both are tried: on six public tables that were not used to form the advice, declaring a copy beside the number helped on three and hurt on three. To keep the number and add
the copy:

```yaml
prep:
  - type: add-column
    column: shop_code
    expression: copy:shop     # or concat:region,shop,- for two columns joined by a dash
columns:
  shop_code: { type: categorical }
```

**A column of thousands of values can be read by the answers each value had.** An address, a product code or a maker's name is neither a handful of
categories nor language. With `type: answer-shares` (binary and multiclass classification), each value becomes the share of each class among its training
rows, against the class's share of all rows, and how many rows those are:

```yaml
columns:
  address:
    type: answer-shares
```

The shares are counted on every training row, also when a large table is searched and fitted on a sample of it, and the features are a few numbers
instead of thousands of pieces of words, so more trials fit in the same time. That is where it helps: on four public tables of
90,000 to 825,000 training rows, in one or two minutes, the log-loss fell on each (0.060 to 0.039, 0.46 to 0.41, 0.30 to 0.24, 2.37 to 2.33), while on one of 25,000 rows it was level or a
little better. It is not a better
reading of every column - where parts of the value say something of their own, as in a description, text often does better - so compare the two runs. To
keep both readings, declare a copy made with `add-column` (above).

A training row never reads its own answer: its shares are counted without its part of the rows. Rows that belong together (one incident written as
several rows, one customer's orders) still tell about each other, and a split by row then scores too well; name what they share with `split_group:`. A
value training did not hold is read as one nothing is known of. Such a model is not exported to ONNX, and `portable: true` refuses it. So does
a split by time (`split_time:`): the shares count the answers of later rows too.

**A text column can also be read through a text encoder.** With `encoder:` (an installed text encoder — `mloop
encoder install multilingual-minilm` — which runs on ONNX Runtime, `mloop runtime install onnxruntime`; training refuses
to start, naming what is missing, until both are there), a `type: text` column keeps its word and character n-grams and gains its
sentence vector beside them (`<column>.embedding` — 384 numbers for `multilingual-minilm`): training embeds every
text once, and the trainers read both. The vector carries meaning across paraphrases and languages (Korean,
Japanese, Chinese, …) that n-grams do not; the n-grams carry the endings and style a sentence vector drops. On
Korean review snippets (three sentiment classes, 800 training rows, 200 held out) macro accuracy rose from 0.45
with n-grams alone to 0.68 with both (0.58 with the vector alone); on a Korean sentence-type set, where the
classes follow the endings, both scored as n-grams alone did (0.68 against 0.71) and the vector alone 0.54.
Two columns read through one encoder also gain the cosine of their vectors (`<first>~<second>.cosine`) — how close
the two texts are in meaning, which a pair of texts is usually asked about. A regression over two such columns is
a sentence-similarity model that reads Korean: on a Korean sentence-pair set (1,500 training pairs, 500 held out)
it reached R² 0.45, where the same regression over n-grams alone was below the mean (−0.14) and two vectors
without their cosine 0.08.
Binary classification, multiclass classification and regression only (`mloop validate` says so). The experiment keeps
the encoder's identity beside the model (`text-encoders.json`, copied on promote); predict, evaluate and `mloop serve`
read the column's text through the same encoder, and a model whose encoder is no longer installed — or has other
weights, another tokenizer or preprocessing — refuses to score and says which. A model that reads an encoded column
cannot be exported to ONNX or trained `portable:` — the graph would not carry the encoder.

**Text models read the columns you declare `text`.** Text classification and NER read one text
column, sentence similarity reads two (in declaration order: the first is sentence 1), and question
answering reads a passage and a question (the longer of the two is the passage). Undeclared, they take string columns whose values read as
language — several words, or long, or mostly distinct — and skip short codes such as a source tag or
a category, even when those come first in the file. If too few columns read as language, the rest
are filled from the remaining string columns and the choice is printed as a warning, with how to
declare it. `train` logs which columns it used (`Sentence similarity: s1='…', s2='…'`).

### Image Classification

Image classification reads a **directory of images** instead of a CSV file. Subfolder names are the
class labels (the `folder name = label` convention):

```
datasets/images/
├── OK/    img001.jpg  img002.jpg  ...
└── NG/    img101.jpg  img102.jpg  ...
```

Workflow:

```bash
# 1. Scaffold an image project (creates datasets/images/ + a README)
mloop init vision --task image-classification
cd vision

# 2. Drop images into datasets/images/<class>/

# 3. Install the TensorFlow CPU runtime once (~182MB, on-demand)
mloop runtime install tf

# 4. Train — the directory is auto-detected (or pass it explicitly)
mloop train --task image-classification
mloop train --task image-classification datasets/images

# 5. Predict a folder of new images (subfolders are searched too)
mloop predict new-photos/

# 6. Score the model on a labelled folder laid out like the training data
mloop evaluate exp-001 test-images/
```

Notes:
- The TensorFlow runtime image classification needs exists for Windows and Linux x64 only — its package carries no
  macOS library. `mloop runtime list` says which runtimes this machine can install.
- A served image model takes the images themselves: `POST /predict` with `{"images": ["<base64>", …]}` or files as
  multipart form data, as `POST /embed` does. In a multipart form every file part is an image, whatever its field name,
  in the order sent (`curl -F image=@a.jpg -F image=@b.jpg …`); the answers come back in that order. A JSON row naming a
  picture file is refused: the server opens no path a request names.
- `mloop info <folder>` counts the images in each class folder before you train.
- Training first runs every image through a pretrained network once — most of the time on a CPU —
  then trains for at most 200 epochs, stopping early once accuracy stops improving. The progress bar
  shows both. The time limit does not shorten it.
- A prediction CSV with an `ImagePath` column (one row per image) is read as well.
- Supported extensions: `.jpg .jpeg .png .bmp .gif`. Other files (e.g. `meta.json`) are ignored.
- Training stops before it starts when a class folder holds no picture (the model would never answer that class) or
  only one class has pictures. Folders whose name starts with `.` or `__` are not classes.
- `mloop train`, `mloop predict` and `mloop evaluate` read every picture first and stop on one that cannot be read, naming
  it. Training does so for image classification and image anomaly before it starts; for object detection it checks that each
  picture the annotations name is there and opens.
- The trainer uses TensorFlow transfer learning, so the `tf` runtime is required. Without it, training
  stops with a clear message pointing to `mloop runtime install tf`.
- CSV-only steps (encoding conversion, sampling, balancing, multi-line flattening) are skipped for image
  directories. The loader warns about severe class imbalance and about classes with very few pictures.

**Through an image encoder, without TensorFlow.** With `--encoder <id>` (or `encoder:` under the model in
`mloop.yaml`), training reads each picture once with an installed image encoder and fits a linear head on its vectors:
min-max scaling, then a softmax classifier fitted with L-BFGS. No TensorFlow runtime and no epochs — it runs wherever
ONNX Runtime does, macOS included.

```bash
mloop runtime install onnxruntime      # once
mloop encoder install dinov2-small     # once
mloop train datasets/images --task image-classification --encoder dinov2-small
mloop predict new-photos/              # pictures, as for the TensorFlow model
```

The encoder's identity is kept beside the model (`image-encoder.json`, copied on promote). `predict`, `evaluate` and
`mloop serve` read every picture through the same encoder, and refuse a model whose encoder is not installed or is
another (other weights, preprocessing or dimension) — `POST /predict` answers 409 — rather than score it with other
vectors. `--balance` copies pictures of the smaller classes in the training split, as for the TensorFlow model. Such a
model exports to ONNX as its head, with a manifest that names the encoder (see `mloop export`); the TensorFlow model does not.

### Text tasks and language

Text classification, sentence similarity, NER and question answering train ML.NET's pretrained English
models (NAS-BERT, RoBERTa), which read text through an English tokenizer that **drops every character above
U+00FF on the way in** ([dotnet/machinelearning#7858](https://github.com/dotnet/machinelearning/issues/7858)). Latin-1 text is read whole; Korean, Chinese, Japanese, Cyrillic and similar text
reaches the model as nothing — `음악을 들으면서` is read as one space — and the model learns from the digits,
Latin letters and punctuation left over. On Korean news, dialogue and sentence sets that was 82–89% of the
characters. Training warns, per text column, when more than 5% of its characters are dropped, with the share, and when
more than half are, it **refuses to start** — no experiment is made — and names what reads the text instead: for text
classification and sentence similarity the encoder route below, for NER and question answering that this version has no
model that reads it. `--allow-unread-text` (`"allowUnreadText": true` for `POST /train`) trains anyway, with the warning.

For classification, a tabular model reads such text: `--task multiclass-classification` (or
`binary-classification`) featurizes a text column by word and character n-grams over every character. On a
Korean four-class sentence-type set (800 training sentences, 200 held out) it scored a macro accuracy of 0.72
where text classification scored 0.25 — chance, and kept in staging by the quality gate. The warning for text
classification says so.

A text encoder reads such text: `multilingual-minilm` (`mloop encoder install multilingual-minilm`) turns Korean and
some fifty other languages into sentence vectors — `mloop embed --text`, `POST /embed` — whose cosine says how close
two texts are in meaning. Declared on a text column (`encoder:` — see Column overrides), a classification or
regression model reads those vectors beside the column's n-grams; for sentence similarity, a regression over the two
sentence columns, each with the encoder, learns from their cosine. The warnings for text classification and sentence
similarity say so. It gives one vector per text; NER and question answering, which answer per word, are not served
by it.

### Measured quality of the text tasks

What the four text tasks scored on public corpora, so a reader can weigh the warnings above against numbers. Every row is **one local run** — a fixed ten epochs where a transformer trains, the stated number of training rows and a sample of the corpus's held-out split — and **none of it is a claim about the quality of a model you should expect**: a larger sample, more epochs or another seed moves each figure.

| Task · corpus | Path | Held-out result |
|---|---|---|
| NER · Few-NERD (8 coarse types, BIO tags) | transformer, 800 training sentences | 200 sentences: `entity_f1` 0.007 → 0.433 and `micro_accuracy` 0.724 → 0.888 once the model's tags are read on the words they belong to (see below) |
| Question answering · SQuAD 1.1 | transformer, 1,000 training questions | 200 questions: `exact_match` 0.0067 → 0.135 and `char_f1` 0.337 → 0.450 once the whole answer is read |
| Sentence similarity · KLUE-STS | regression over the two sentence columns with the `multilingual-minilm` encoder, 2,000 pairs, 120 s budget | 3-fold validation R² 0.796 ± 0.012; 500 held-out pairs R² 0.490, RMSE 1.058, MAE 0.824 (training R² 0.815 — the run is flagged as possibly overfit) |
| Text classification · KLUE-YNAT (7 news topics) | multiclass over the title column with the encoder, 2,000 titles, 120 s budget | 500 held-out titles: macro accuracy 0.747, micro accuracy 0.670, log loss 0.994, ECE 0.066 |
| Text classification · NSMC (Korean movie reviews, positive / negative) | `text-classification` (transformer) | 500 test reviews, 2,000 training: `micro_accuracy` 0.5025 — chance; the quality gate refused to promote it |
| | `binary-classification` (text column through the tabular path) | same split: accuracy 0.665, AUC 0.756 |
| NER · KLUE-NER (Korean, tags folded from characters to space-separated words) | transformer, 800 training sentences, about 18 minutes | 200 held-out sentences: `entity_f1` 0.135 (precision 0.256, recall 0.092), `micro_accuracy` 0.772 against 0.774 for answering `O` everywhere, `macro_accuracy` 0.131 — training warned that 91 % of the characters never reach the model |

The rows say what the warnings above say: a Korean text reaches a transformer path as almost nothing, so NSMC at chance and KLUE-NER near the all-`O` baseline are what that path does, and the encoder or tabular routes are the supported ones for Korean classification and similarity. NER and question answering have no encoder route.

Corpora, as their distributors state them (the data's address and the notices read on each distributor's own page on 2 December 2026): [Few-NERD](https://aclanthology.org/2021.acl-long.248/) (Ding et al., ACL 2021; [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); data at <https://github.com/thunlp/Few-NERD>) · [SQuAD 1.1](https://arxiv.org/abs/1606.05250) (Rajpurkar et al., EMNLP 2016; [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); data at <https://rajpurkar.github.io/SQuAD-explorer/>, files `train-v1.1.json` and `dev-v1.1.json` under `dataset/`) · [KLUE](https://arxiv.org/abs/2105.09680) — STS, YNAT and NER (Park et al., 2021; [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); data at <https://github.com/KLUE-benchmark/KLUE>) · the Naver Sentiment Movie Corpus (NSMC) by Lucy Park, 2016, at <https://github.com/e9t/nsmc>, which its repository releases under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) while a mirror's dataset card says [cc-by-2.0](https://creativecommons.org/licenses/by/2.0/) (credit is given on the stricter terms). The four distributors' pages state the licence and carry no other copyright or warranty-disclaimer notice, so there is none to reproduce here. Only the scores above are published here — no text, example or model trained on the corpora is.

### Named Entity Recognition (NER)

NER tags every word of a sentence. The data is two columns: the sentence, and its tags — one per
word, separated by spaces, in the order the words appear. Words outside every entity are tagged `O`.

```csv
Sentence,Label
We meet tomorrow at 7 pm,O O B-DATE O B-TIME I-TIME
Alice lives in Paris,B-PER O O B-LOC
```

```bash
mloop init tagger --task ner
mloop train datasets/train.csv --label Label
mloop predict datasets/predict.csv      # a Sentence column; the answer is a Label-shaped tag string
mloop evaluate exp-001 datasets/test.csv
```

A sentence and its tags must have the same number of words — training refuses a table where a row does not, naming the
row, its words and its tags. The model's answer is written the same
way the label is read — `O B-DATE B-TIME I-TIME O` — so a prediction file can be compared with, or
fed back as, a training file. `macro_accuracy` — the primary metric — averages the share of words
tagged correctly over the tags that occur, so tagging everything `O` scores 1/N; `micro_accuracy` is
the plain share of words tagged correctly, which on most text is dominated by `O`. The quality gate
reads the label's classes as its tags, so a model that does no better than answering `O` stays in
staging.

Both count words, and a word can be right while its entity is not: `B-PER I-PER` answered `B-PER O` is half
the words and no person. `entity_precision`, `entity_recall` and `entity_f1` count whole entities — the same
words with the same type — as NER is usually reported (CoNLL). The tags are read as the IOB family is written:
`B-`/`I-`, `E-`/`S-` (BIOES), or a bare type repeated over the words of one entity.

### Question Answering

One row per question, with the answer and where it starts in the passage:

```csv
context,question,answer,answer_start
"Seoul is the capital of Korea.",What is the capital of Korea?,Seoul,0
```

- The **label** is the answer text (`label: answer` in `mloop.yaml`).
- The passage and the question are the two text columns besides it; the longer one is the passage.
- The start position is found by what it holds, not by its name: the numeric column where the passage,
  read from that character position, gives the answer on at least nine in ten rows. Without one,
  training refuses to start and says so — an extractive model learns *where* the answer is, and the position is
  that lesson.
- A SQuAD-format JSON file is read as published: `mloop train squad.json --label text --records
  data.paragraphs.qas.answers` gives one row per answer with its `paragraphs.context` and
  `qas.question`. If another text column it brings along is taken for the question, name the two
  with `type: text` in `mloop.yaml`.
- **Language**: ML.NET's question-answering model does not cut its answer out of the passage; it
  decodes it from English RoBERTa tokens, one byte per character. An answer outside Latin-1 —
  Korean, Chinese, Japanese, Cyrillic — comes out with those characters missing, so it can never
  match exactly. Training says how many answers are like that and where `exact_match` stops. The
  passage and the question lose the same characters on the way in (below).
- A prediction needs only the passage and the question. Its `predictedLabel` is the model's best answer
  and `score` that answer's model score (not a probability).

Training and `mloop evaluate` score the best answer against the expected one the way the KorQuAD
benchmark does: `char_f1`, the F1 of the characters the two answers share after normalization
(lowercase, quotes and punctuation removed), is the primary metric; `exact_match` is reported beside
it. Characters rather than words, because an answer is often part of a word — `서울에서` contains the
answer `서울` — and a word-level F1 would score that zero.

### `mloop predict`

Run predictions with trained models.

With no data file named, the commands read the project's default: `train` and `analyze` the file `data.train` of `mloop.yaml`
names, `evaluate` and `explain` `data.test`, `predict` `data.predict` - and, where `mloop.yaml` names none (or names a file that is not
there), `datasets/train.csv`, `datasets/test.csv` and `datasets/predict.csv`. Each is found on its own: a project kept for
scoring and predicting does not need `datasets/train.csv`. When neither exists the message names the key and the file it looked for.

```bash
# Auto-discovery mode (uses production model + datasets/predict.csv, or data.predict)
mloop predict

# Custom paths
mloop predict [data-file] [options]

# Options:
#   --name <model>               Model name (default: 'default')
#   --experiment <exp-id>        Predict with this experiment instead of production — a shadow
#                                prediction: a staging candidate answers the same rows, production
#                                does not move. --json names it in `experimentId`; --log records
#                                its rows under its own id, so `mloop drift` (production's rows)
#                                and feedback keep the two apart
#   --model <path>               Predict with a model file (its experiment record - beside it, or the experiment of a production slot - gives the training schema)
#   --input-contract <name>      How the rows were prepared, by the name given to `train --input-contract`:
#                                refused when the model was trained under another one, answered with a
#                                warning when only one of the two names a contract
#   --json                       Emit pure JSON to stdout (progress on stderr) — use this for
#                                machine/automation consumption. The default output mixes a
#                                human-readable summary into stdout.
#   --top-classes <n>            With --json, a classifier lists only its n most probable classes in each
#                                row's `probabilities` (the predicted label always among them); 0 leaves
#                                `probabilities` out. A label of hundreds of classes otherwise lists them all
#                                on every row. The log keeps the full answer. `POST /predict?topClasses=<n>`
#                                takes the same. Any other task, and a run without --json, refuses it.
#   --output <path>              Output file path
#   --include-features <bool>    Write the input columns beside the answers (default: true);
#                                `--include-features false` writes only the answer columns
#                                (default: predictions/<model>-predictions-TIMESTAMP.csv;
#                                 object detection writes <model>-detections-TIMESTAMP.json and
#                                 forecasting writes <model>-forecast-TIMESTAMP.csv)
#   --unknown-strategy <mode>    Handle categorical values the model was not trained on (v0.6.1+;
#                                the same in `--json` and in `POST /predict`, where only the default applies):
#                                'auto'               - Read as missing (no category on), and say how many rows
#                                                       held it — a row's answer does not depend on the rows
#                                                       around it; a share of 30 % or more is said as a likely
#                                                       data problem (default)
#                                'error'              - Fail on unknown values
#                                'use-most-frequent'  - Replace with most common value
#                                'use-missing'        - Same as 'auto'
#   --score-threshold <0-1>      Object detection: report only boxes with at least this confidence
#                                (default 0.5). A detector trained since 0.05 keeps every box
#                                down to 0.05, so `--score-threshold 0.3` (then lower) shows the boxes a
#                                not-yet-confident detector finds, many of them; a model trained before keeps
#                                only boxes of 0.5 and over, and a lower value shows no more of it.
#                                Any other task refuses the option. `POST /predict` takes the same
#                                as `?scoreThreshold=` or a `scoreThreshold` field beside `images`.
#   --save-images <folder>       Object detection and image anomaly: also write a copy of each picture, with what was
#                                found drawn on it, into this folder (outside the folder being read; the originals are
#                                not changed). Detection: each box with its label and score. Image anomaly: patches
#                                farther from normal than the held-out normal pictures ever were are tinted, the farthest
#                                one outlined, and the score written beside where normal ended — a picture within normal
#                                stays clear. Copies are PNG files named as the pictures (subfolders kept). Labels in
#                                letters other than ASCII need a font on the machine that has them; without one they are
#                                drawn as '?' (a bare Linux install has no fonts)
#   --log                        Enable prediction logging to DataStore

# Examples
mloop predict                                          # Auto mode
mloop predict data/test.csv --experiment exp-003      # Candidate's answers, production untouched
mloop predict data/test.csv --model ../other/model.zip   # the experiment record beside the file (its experiment folder, or a copy of it) gives the schema it was trained on; a bare model file is scored without it (a warning says so)
mloop predict --output results/forecast.csv
mloop predict --unknown-strategy use-most-frequent     # Handle unseen categorical values
```

**A number far past every one of training is said.** When a column of the rows holds a number farther past the training file's largest or smallest than those two are apart, `predict` warns with the
column, how many rows, the farthest value and what training had; `evaluate`, `POST /predict` and `POST /evaluate` say the same. The rows are answered: a tree answers them as the largest it knew, and a linear
model or a network - a member of a blend too - goes on in a straight line, so a column that had 0 to 138 and is given 3,600 can move the answer many times farther than any label. Look first for another
unit or a mistyped value; if the values are right, the model needs rows like them. It is rare on rows like those of training (one test file in fifteen held such a row, over 121 public tables), and a column that only
counts up (`trend` in `drift-profile.json`) is passed over. A model trained before its range was recorded says nothing.

### `mloop list`

List all experiments with status and metrics.

```bash
# List all successful experiments
mloop list

# Show all experiments including failed
mloop list --all

# Output (newest first — not ranked; `prod` marks the experiment production serves):
# ── All Experiments in my-ml-project ──
# ╭─────────┬─────────┬────────┬───────────┬──────────┬──────────────────┬───────╮
# │ Model   │   ID    │ When   │  Status   │ Trainer  │          Metric  │ Stage │
# │         │         │        │           │          │      (r_squared) │       │
# ├─────────┼─────────┼────────┼───────────┼──────────┼──────────────────┼───────┤
# │ default │ exp-003 │ 1m ago │ Completed │ FastTree │           0.9853 │   -   │
# │ default │ exp-002 │ 1m ago │ Completed │ FastTree │           0.9853 │   -   │
# │ default │ exp-001 │ 2m ago │ Completed │ FastTree │           0.9861 │ prod  │
# ╰─────────┴─────────┴────────┴───────────┴──────────┴──────────────────┴───────╯
# Metric is r_squared (↑ higher is better) — listed newest first, not ranked.
```

The `Metric` column is the metric the run is judged on — the one `list`, `status`, the quality gate and the promotion comparison read: the
metric `--metric` named, or with `auto` AUC for a binary task, macro accuracy for a multiclass one and the task's primary metric otherwise
(`r_squared` for regression). It is not always the metric the search maximized: `--metric auto` searches a multiclass task by log-loss, so its
trial lines say `log_loss=…` while this column says macro accuracy. Both numbers are in the training output and the experiment's `report.md`.
An experiment keeps the metric it was recorded with: one trained with `auto` by 0.57 or earlier is judged on accuracy.

### `mloop promote`

Manually promote an experiment to production — the only promotion target; an unpromoted experiment
already lives under `staging/`, so there is no separate "promote to staging" step.

A promotion copies the model and the record of its experiment (the columns it was trained on, its label and its metrics) into
`models/<name>/production/`, and `predict` and `serve` answer from there: to run the production model on another machine, take
`mloop.yaml`, `.mloop/` and `models/<name>/production/`; `staging/` is not needed. A slot promoted by 0.58 or earlier has no
`record/` folder and reads `staging/<experiment>/` — promote the model again to have one.

```bash
mloop promote <experiment-id>

# Examples
mloop promote exp-002              # Promote to production
mloop promote --latest             # Auto-select the most recent experiment
mloop promote --best               # Auto-select the best-scoring experiment
mloop promote exp-002 --force      # Promote even though the quality gate refuses it
mloop promote --history            # Every change of production so far (--json for machines)
mloop promote exp-002 --no-backup  # Skip the backup of the current production model
mloop promote --best --decide-only --json   # Report which experiment would be promoted; production does not move
```

`promote` applies the quality gate training applies before it promotes. A model no better than a
trivial baseline — no better by its metric than the best answer that reads no feature scored on the same test rows
(`baseline`, see "What a score is read against"; an accuracy must also beat guessing one class in N), or, where none was recorded or scored by that metric, at or below its
fixed floor (AUC 0.5, the accuracy of always answering the most common class, R² 0) — or a binary model that answers one class for every row and ranks no
better than chance (AUC 0.5 or below, or no AUC) — is refused with the reason, and the command exits
1. `--force` promotes it anyway and prints the reason as a warning. `--best` picks the best
experiment the gate accepts (with `--force`, the best of all of them), and `mloop train` says why it
left a model in staging. `--best` compares only experiments measured under one row weighting: when
weighted and unweighted experiments (or ones weighted by different columns) are both candidates it
refuses and lists them by weighting — score them on one evaluation set with
`mloop evaluate <experiment> <file> --weight <column>` and promote one by its ID. The same holds for
experiments tested on different kinds of rows (`--split-group` and not).

A binary model that **ranks the classes well but answers one class at its default decision
threshold** is not refused: its predicted labels carry no information, but its scores do, and a
consumer that decides by probability can use it. The gate passes it and says so as a warning —
`train` and `promote` print it, `promote --json` and `POST /promote` return it as `qualityWarning`.
This applies when the project's metric is a ranking one (`auc`, `auprc` — and `auto` for a binary task, which is judged on `auc`): a model that answers one
class sits on the floor of `accuracy` (the share of the most common class) and of `f1_score` (0), and
is refused on that metric as before.

The gate's floor for `accuracy` is a point estimate (what always answering the most common class scores), so a model a few points above it on a few hundred held-out rows passes the gate yet cannot be told from chance. `train` warns and `qualityWarning` carries the same sentence when the margin is under two standard errors of a proportion measured on the experiment's held-out rows (recorded as `result.testRows` in `metadata.json`); the model is still promoted — the warning is information, not a refusal.

`mloop list --json` carries each experiment's `metrics`, the gate's verdict as `qualityGate` (`null`
when it passes) and `qualityWarning` (`null` unless the gate passed it with the warning above).
`inputColumns` lists the columns a file needs for `predict` to answer its rows (`name`, `type`), as an unprepared file names them: a
column a prep step renamed or made is given as the one it comes from. It is `[]` for `forecasting`, which reads no file, and `null` for a
model of pictures. `GET /experiments` answers the same rows, without the fields that are `null`.
`POST /promote` applies the same gate and answers 422; send `"force": true` to override.

Promoting the experiment that is already in production changes nothing — `mloop promote` says so (`--json` reports `status: "unchanged"`), `POST /promote` answers 200 with `"unchanged": true`, and neither writes a backup or a history record; `--force` / `"force": true` promotes it again.

An explicit promote of a model that does not beat the one it replaces — compared as training compares them — still happens, because an explicit promote is the operator's act; but it says so. `mloop promote` prints `Note: automatic promotion would have left it in staging — it does not beat production (exp-001) on accuracy: 0.575 vs 0.8 …`, `promote --json` returns the reason as `notBetterThanProduction` (`null` when there is none), and `POST /promote` includes `notBetterThanProduction` in its answer (omitted when there is none).

#### How a new model is compared with production

Each model's recorded score is its score on the held-out part of the data *it* was trained on. Once the data has moved, the two
scores describe different data, and the model that stopped fitting keeps the better-looking number. So when the project has labeled
rows both models can answer, automatic promotion (`mloop train`, `POST /train`) scores both on them and promotes the new model only
when the 95% interval of the difference says it is clearly better; otherwise production stays, and the run says why with the numbers.
The rows are the first of these that has at least 30 effective rows:

1. **Production's own answers whose feedback recorded a weight** (`mloop feedback add --weight`, or a weight column with
   `--from-file`). Feedback without a weight is not used here: nothing says how those answers were chosen for review, and a sample
   that favours wrong answers favours the new model. Record a weight of 1 when every answer had the same chance of being reviewed.
2. **The test file `mloop.yaml` declares as `data.test`**, when it has the model's label.
3. **The rows both models held out**, when they are the same ones: the same training data, split the same way. Each run records how its model
   did on every held-out row (`held-out-losses.json` beside the model — right or wrong, or the squared error, and for a binary model chosen by
   `auc` or `auprc` its probability and the row's class; no other value of the data). Such models are compared by that metric. So
   training again on one file with more time replaces production only when the new model is clearly better, not when it happened to get one
   more row right. Other columns, trainers or time do not matter; other data, another `test_split`, `split_group` or weight column, or a
   threshold or calibration chosen since, mean the rows or the answers are no longer the same.

Rows the new model was trained on are left out, recognised by their input values — a retraining set made with `mloop sample create`
holds this very feedback, so it is the answers labeled since that judge. When the new model's training file can no longer be
read, or no source has enough rows, the recorded scores decide, and the run says that the difference may be chance. They also decide for forecasting, for image classification
(the pictures of a folder cannot be told from the ones a model was trained on) and for tasks `mloop evaluate --against`
cannot pair. Rows that exist but cannot be scored keep production in place. What an automatic promotion was decided by is kept in
`mloop promote --history` (`comparison` in `--json` and `GET /promotions`).

On feedback and on `data.test` the comparison counts wrong answers (squared errors for a number). Where one class is rare, two models can
answer almost every row alike and still rank the rows differently: a gain in `auc` alone does not show there. The run prints both
scores; `mloop promote <exp>` puts the new model in when that gain is what you want.

#### What a score is read against

A regression or a classification of a table also records what answers that read no feature score on the rows the model was tested on, as
`baseline`: each has the `answer`, the `value` for a regression, and its `metrics` under the names the model's have. The answers are taken
from the training rows — `mean` and `median` of the label, or `most_common_class` and, for a multiclass `log_loss`, `class_shares` — and count
rows by the weight column when there is one. `mloop train` prints the better one by the run's metric under its table (an answer that does not
rank has no `auc`, so its accuracy is said), and the result event of `train --json`, `compare --json`, `GET /jobs/{id}`,
`GET /experiments/{id}` and the experiment's `report.md` carry them all. A metric that is undefined for an answer is left out: a class no
training row has gives the class shares no `log_loss`.

The answers know no more of the test rows than the model does, so their R² is usually below 0, the score of the test rows' own mean. How far
below says how much the label moved between the rows trained on and the rows tested on.

#### What a score is read against

A regression or a classification of a table also records what answers that read no feature score on the rows the model was tested on, as
`baseline`: each has the `answer`, the `value` for a regression, and its `metrics` under the names the model's have. The answers are taken
from the training rows — `mean` and `median` of the label, its `latest` level when the rows are split by time (the mean label of the latest
time trained on), or `most_common_class` and, for a multiclass `log_loss`, `class_shares` — and count
rows by the weight column when there is one. `mloop train` prints the better one by the run's metric under its table (an answer that does not
rank has no `auc`, so its accuracy is said), and the result event of `train --json`, `compare --json`, `GET /jobs/{id}`,
`GET /experiments/{id}` and the experiment's `report.md` carry them all. A metric that is undefined for an answer is left out: a class no
training row has gives the class shares no `log_loss`.

The answers know no more of the test rows than the model does, so their R² is usually below 0, the score of the test rows' own mean. How far
below says how much the label moved between the rows trained on and the rows tested on.

#### A project's own gate policy

The fixed gate asks whether a model learned anything. A project can add its own rules under the
model in `mloop.yaml`, judged on an evaluation set at the moment of promotion — by `promote`, by a
training run, and by `POST /promote`:

```yaml
models:
  default:
    task: multiclass-classification
    label: risk
    gate:
      data: datasets/recheck.csv        # labeled rows the rules are judged on (for pictures, a folder of class subfolders)
      weight: inv_pi                    # optional; defaults as `evaluate --weight` does
      better_than_production: true      # refused unless clearly better than production on these rows
      limits:                           # classifiers: of the rows labeled `actual`,
        - actual: [high, critical]      # at most `max` may be answered `predicted`
          predicted: [low]
          max: 0.02
      slice_by: site                    # the limits hold in every slice with 30+ rows too
```

Every limit names its `max`; one without it cannot be judged, so `validate` reports an error and every promotion is refused.
A key `mloop.yaml` does not read — a misspelled `better_than_production` or `max`, for instance — is ignored, and `validate`
and every command that loads the file say so once, naming the nearest setting it does read.

`better_than_production` is the row-by-row comparison of `evaluate --against production`: refused
unless the whole 95% interval of the difference is on the new model's side (a first model has nothing to be compared with).
A model these rows cannot tell from production stays in staging, so use enough rows for the improvement you expect to show.
With it on, that comparison — not the recorded scores — decides whether a training run promotes: a
recorded score is a model's score on the held-out part of the data *it* was trained on, so after the data
has moved a model retrained on the new data can record a lower number than the one it should replace.
Point `data` at labeled rows of what the service sees now (for instance rows you reviewed from the
prediction log) and the retrained model is promoted when it is clearly better there. Without it, promotion compares the two
[as above](#how-a-new-model-is-compared-with-production); a model the recorded scores kept in staging says so and names `mloop evaluate <exp> <data> --against
production` to compare the two on the same rows.
Up to 0.57 this rule was `no_worse_than_production`, which let through a model the rows could not tell from production. A file
that still has that key is refused by name, at `validate` and at every promotion, until the key is renamed.
A limit reads the confusion matrix — of the rows labeled with one of `actual`, the share answered
with one of `predicted`. A refused model stays in staging with the rule that held it, `--force`
promotes it anyway, and the history records the promotion as `forced` with that rule. A rule that
cannot be judged — no `data`, a missing file, a class limit on a regressor or on a class the data has
no labeled row of, a production model trained for another label — refuses: a policy that passed whenever its data went missing would be
no policy. `mloop validate` checks the policy and its file. Class limits apply to every model that
answers with a class — binary, multiclass, text and image classification. An image classifier's `data`
is a folder of pictures laid out like its training folder (a subfolder per class); a folder has no column,
so `weight` and `slice_by` cannot be judged on it and refuse.

Every change of the production slot — `promote`, a training run promoting its own result,
`rollback`, and the same through the REST API — is recorded in `models/<name>/promotion-history.json`,
and `mloop promote --history` lists it: when, which experiment, how (`promote`, `auto-promote`,
`rollback`), the quality gate's outcome at that moment (`passed`, `forced` with the refusal, or
`not-applied` for a rollback) and the project metric's value. `--json` returns it as `promotions`,
each with the experiment it replaced (`previousExperimentId`); `GET /promotions?name=` returns the same. Entries written
before the gate was recorded carry `null` there.

The history also says **who** changed the slot (`by`) and **through which door** (`via`: `cli` or `http`).
`mloop promote --by <name>` and `mloop rollback --by <name>` record the name you give; the REST API records the `sub` of the calling
token, and a `POST /train` job records the `sub` of the token that started it. A change nobody was named for has no `by`:
the login name of the machine is never written on its own, because the project folder goes into git. Entries written before
this was recorded have neither field.

A promotion replaces the slot whole: it writes the new one beside it (`production.incoming/`, the pointer `metadata.json` last)
and swaps the two folders with two renames. A promotion stopped while it writes — Ctrl-C, a killed process — leaves production
as it was; one stopped between the two renames is finished by the next promotion, rollback or backup, or by the next read that
finds no slot. A file you put in `production/` by hand does not survive a promotion: the slot holds what the experiment has.
`mloop threshold` and `mloop calibrate` write the production copy of their file under the same lock, and only while production
still serves that experiment.

Each promotion also records the SHA-256 of the model it put in the slot (`modelSha256` in `production/metadata.json`), and of
the file that decides the model's answers (`fingerprint`: its `fileName` and `sha256` — `model.zip` for most models, the
patch bank for an image-anomaly one, whose `model.zip` is only a header). Every command that scores with the production model
compares the files with them when it loads it and says, once per load, that a file was changed after it was promoted (disk
damage, a file written over by hand, another tool). By default that is a
warning — the model still answers; `mloop promote <experiment-id>` puts a staged model there again and `mloop rollback`
returns to the previous one. A slot promoted before the hash was recorded has nothing to compare.

A project that never places models by hand can have the change refused instead:

```yaml
integrity:
  refuse_changed_model: true   # a production model that is not the file its promotion recorded is not loaded
```

Every command that loads the production slot's model (`predict`, `evaluate` without an experiment id, `serve`) then stops with the
message above and exits non-zero, and `POST /predict` answers `409` with it. The hash is a file in the same folder as the
model, so this catches damage and a model swapped without its pointer, not someone who rewrites both files — it is an integrity
check, not a signature.

A promotion replaces the slot while the server answers, and an answer is always of one model. When promotions follow one another so
closely that no read of several seconds was of one, `POST /predict` and `POST /evaluate` answer `503` with `Retry-After`: ask again.

To run the retraining loop from CI rather than from cron on the serving machine, [`docs/examples/pipeline`](examples/pipeline/README.md)
has a GitHub Actions workflow that runs one `mloop retrain` turn and keeps its result in the repository, and the script that
syncs the serving machine with it.

### `mloop threshold`

A binary classifier has a positive class: of two yes/no words (`yes`/`no`, `true`/`false`, `1`/`0`, `+1`/`-1`, `+`/`-`) the one that
means yes, and of any other two values the second in alphabetical order (`OK` of `NG`/`OK`). It answers that class from a probability of 0.5 unless told otherwise. When
a wrong positive costs more than a missed one, choose the threshold on labeled rows for the precision
you need: the lowest threshold that reaches it, which keeps the most recall.

The precision can be the **other** class's. When a «no» lets a row skip a check — «safe», «not a
defect» — a wrong «no» is the costly one, and the precision to reach is that class's: name it with
`--precision-of`. The threshold is then the highest one at which the rows answered «no» are right
that often, which keeps the most of their recall. Which class is positive is the training's
decision; `--precision-of` takes the label value either way.

```bash
mloop threshold --precision 0.95 --data datasets/recheck.csv           # the production model
mloop threshold exp-004 --precision 0.95 --data datasets/recheck.csv --weight inv_pi
mloop threshold --precision 0.99 --precision-of safe --data datasets/recheck.csv   # «safe» must be right 99%
mloop threshold --precision 0.9 --guarantee 0.05 --data datasets/recheck.csv       # certified, not just observed
mloop threshold                                                       # show the current one
mloop threshold --clear                                               # back to 0.5
```

| Option | Short | Description |
|--------|-------|-------------|
| `--name` | `-n` | Model name (default: `default`) |
| `--precision` | | Target precision of the positive class (or of `--precision-of`), above 0 and at most 1 |
| `--precision-of` | | The class whose precision `--precision` targets, by its label value (default: the positive class) |
| `--guarantee` | | Risk δ, above 0 and below 1 (e.g. `0.05`), with `--precision`: choose a threshold whose precision is *certified* to reach the target |
| `--data` | | Labeled evaluation file to choose on (required with `--precision`) |
| `--weight` | | Column that weights the rows (defaults as `evaluate --weight` does) |
| `--clear` | | Remove the threshold |
| `--json` | | Output as JSON |

**How much the file proves.** The threshold is the lowest one that reached the target *on that file*, so
the precision it shows is the luckiest reading of the rows it answers — new rows usually do a little
worse, and the fewer the rows, the more. `threshold` therefore also reports how many rows the threshold
answers as the class and the precision those rows *certify* at 95 % confidence (a one-sided Wilson
bound; weighted rows count as their effective number), and warns when that is more than five points
below the target. On a real binary set at a target of 0.9, about a hundred answered rows cross that line
and three hundred do not. The numbers are recorded in `decision-threshold.json` (`answered`,
`classRows`, `precisionLowerBound`); the threshold itself is chosen exactly as before.

**Certified instead of observed (`--guarantee δ`).** The warning above says how little a file may prove; `--guarantee`
makes the choice itself honest. Thresholds are tried from the strictest down, in the order of their score values, and each
is tested — an exact one-sided binomial test at risk δ — against «the true precision is below the target». The walk stops
at the first threshold it cannot reject and answers the one before it, so with probability at least 1 − δ the true precision
of the threshold it answers is at least the target (a fixed sequence of tests needs no correction for the number of
thresholds looked at). On scores that are calibrated by construction, the usual choice landed below its target in about
half of the files; the certified one in at most about δ of them. The price is recall — the certified threshold is never
lower than the usual one — and rows: at least `⌈ln δ / ln target⌉` answered rows, every one right (29 for 0.90 at δ = 0.05,
22 at δ = 0.10, 459 for 0.99 at δ = 0.01), and each wrong answer asks for more. On a real imbalanced binary set (AUC 0.98,
17 % positives), a target of 0.90 at δ = 0.10 was certified on 30 of 40 files of 300 rows and 39 of 40 files of 1,000, and a
target of 0.95 on none of the 300-row files and 38 of 40 of the 1,000-row ones; the usual choice fell below its target on
45–82 % of the same files, the certified one on few enough to be inside the risk once the measurement's own noise is allowed for. The guarantee
assumes the rows are independent draws from the data the model will see: rows from one batch or lot, or a file unlike
what is to come, can make it overconfident. When the file cannot carry it, the command
says so and writes nothing; a precision of 1 is never certified. `decision-threshold.json` then carries a `guarantee` block
(`delta`, `hits`, `rows`, and `lowerBound`, the one-sided Clopper–Pearson limit of the true precision, never below the
target); weighted rows count as their effective number. Without `--guarantee` nothing changes.

The threshold is written beside the model (`decision-threshold.json`, with the precision and recall
it reached and the file it was chosen on) — on the experiment, and on production too when the
experiment is in production. From then on every path that loads the model answers at it: `predict`
(CSV and `--json`), `mloop serve` (its model cache reloads), `evaluate` (accuracy, precision, recall,
`negative_precision`, `negative_recall`, F1 and the confusion matrix — AUC does not depend on it) and the gate policy. `promote` carries it
with the model, and a promoted model without one answers at 0.5 again. Rows of one probability are
answered alike, so a threshold never splits them — and it sits halfway between the last probability
answered one way and the next, never on a row's own probability, so the arithmetic of another runtime
(an exported ONNX graph differs in the seventh digit) keeps every row's answer; when not even the rows the model is most confident
about reach the precision, the command says so and changes nothing. A model whose trainer gives no
probability cannot be given one. The ONNX export does not apply it — the manifest names it, for the
consumer to apply.

### `mloop calibrate`

A classifier's probability is a promise: of the rows it calls 0.8, about 8 in 10 should be
right. `ece` (reported by `train` and `evaluate`) measures how far it is from keeping it. When a
confidence is used to skip a check, recalibrate it on labeled rows the model was not trained on —
without retraining — and every path answers with the calibrated probability.

A classifier arrives calibrated already: `train` fits a calibration on the search's out-of-fold
answers — each training row scored by the fold model that did not see it — and writes it beside the
model (`fitOn: "out-of-fold (training partition)"`): Platt for a binary model, a temperature for a
multiclass one. A trainer's own probability is not fitted to the data (FastTree's is a fixed sigmoid of
its score; a one-versus-all model normalizes several), so without it a model that ranks every row right
can still say 0.66. The run's metrics are the calibrated model's. `mloop calibrate` replaces it with one fitted
on your rows; `--clear` goes back to the trainer's probability (clearing the calibration training fitted warns: the recorded metrics are its,
and only retraining brings it back).

```bash
mloop calibrate --data datasets/recheck.csv                        # the production model, Platt
mloop calibrate exp-004 --data datasets/recheck.csv --method isotonic --weight inv_pi
mloop calibrate --name grade --data datasets/recheck.csv           # multiclass: temperature
mloop calibrate                                                    # show the current one
mloop calibrate --clear                                            # back to the model's own
```

| Option | Short | Description |
|--------|-------|-------------|
| `--name` | `-n` | Model name (default: `default`) |
| `--data` | | Labeled rows to fit on |
| `--method` | | Binary: `platt` (default — two parameters, steady on a few hundred rows) or `isotonic` (no shape assumed, needs more rows). Multiclass: `temperature` (default and only — one parameter; every class's log-probability is scaled by 1/T and renormalized, so each row's answer and order of classes stay) |
| `--weight` | | Column that weights the rows (defaults as `evaluate --weight` does) — `1/π` for a recheck sample |
| `--clear` | | Remove the calibration |
| `--json` | | Output as JSON |

The calibration is written beside the model (`calibration.json`, with the method, its parameters and
the ECE before and after on the rows it was fit on) — on the experiment, and on production too when
the experiment is in production. `predict` (the probabilities and the label, which answers at 0.5 of
the calibrated probability), `mloop serve`, `evaluate` (its `ece` and the answer-dependent metrics)
and the gate policy then read it; `promote` carries it. Both methods keep the order of the
probabilities, so AUC does not move; a multiclass model's answers do not change at all, only how
sure it says it is (its `ece` and `log_loss` move). The after-ECE is measured on the fit rows and is optimistic —
check it with `mloop evaluate` on other rows; when it is worse than before, the command says so.

A decision threshold (binary) is chosen on probabilities, so the order is **calibrate, then threshold**: the
command refuses a model that has a threshold, and a threshold chosen afterwards answers from the
calibrated probability. The ONNX export carries the trained model's own probability; the manifest
names the calibration for the consumer to apply.

### `mloop explain`

Which input columns a trained model relies on. The model scores a labeled file; then one feature column's values at a time are shuffled among
the rows and the file is scored again. The fall of the score is how much the model needs the column — *permutation importance* — in the units of
the metric `mloop evaluate` reports for the task, taken the way `evaluate` takes it (same loader, schema, weights).

```bash
mloop explain --data datasets/test.csv              # the production model
mloop explain exp-004 --data datasets/test.csv      # a staged candidate
mloop explain --data datasets/test.csv --repeats 5 --rows 5000 --seed 7 --json
mloop explain --group "visits=visits_*" --group "place=city,region"   # columns shuffled together
```

```
exp-001 on test.csv: 300 rows, accuracy 0.8433 (higher is better), 3 shuffle(s) per column
╭────────┬──────────────────┬────────╮
│ Column │ Fall in accuracy │   ± sd │
├────────┼──────────────────┼────────┤
│ age    │          +0.3311 │ 0.0347 │
│ noise  │          +0.0056 │ 0.0069 │
│ income │          +0.0022 │ 0.0051 │
╰────────┴──────────────────┴────────╯
```

The table lists the 20 columns the model relies on most and says how many it left out; `--json` carries every column. On a table of hundreds of columns the model relies on a handful and the rest fall the score by about nothing - the largest of 295 noise columns fell it by 0.007, the weakest of five real ones by 0.015 - so read the standard deviation beside a small fall before reading it as reliance. Every column costs `--repeats` scorings of the sample: 300 numeric columns at the defaults took about a minute on a laptop, 60 columns (40 of them categorical) about 13 seconds.

| Option | Description |
|--------|-------------|
| `[experiment-id]` | Experiment to explain (default: the production model) |
| `--data`, `-d` | The labeled file to score (default: `datasets/test.csv`); it needs the label column |
| `--name`, `-n` | Model name |
| `--weight` | Column that weights the rows (defaults as `evaluate --weight` does) |
| `--group` | Columns to shuffle together, as one: `name=columns`, by name, pattern or `@file` (as `features select`). Once a group; only the groups are then measured |
| `--repeats` | Shuffles per column; the importance is their mean (default 3) |
| `--rows` | Most rows scored (default 2,000); a larger file is sampled — every column costs `--repeats` scorings |
| `--seed` | Seed of the sample and the shuffles; the same seed gives the same numbers (default 1) |
| `--json` | `features` (`column`, `importance`, `standardDeviation`), or with `--group` `groups` (`group`, `columns`, `notRead`: columns of the group the model does not read, which were not shuffled, and the same two), `metric`, `higherIsBetter`, `baseline`, `rows`, `repeats`, `notShuffled` |

**Cost.** One scoring of 2,000 rows takes about a tenth of a second on a laptop, and the whole run is columns × `--repeats` of them: a table of 50 columns takes about 4 seconds with one shuffle each
(12 seconds at the default of three) and 150 columns about 13 seconds (40 at three). A progress bar shows where it is (with `--json`, a line on stderr at each tenth of a run of 300 scorings or more); lower `--rows` or `--repeats` for a very wide table.
A scoring also grows with the width of the table, so the cost climbs faster than the column count: 1,000 numeric columns on 1,000 rows take about 6 minutes at the default (0.13 s a scoring), and 47 seconds with `--repeats 1 --rows 200` (0.05 s a scoring). A column the model cannot use costs as much as one it relies on.

**Groups.** Columns that came from one source - the questions of a survey, the counts of one kind of event - often say nearly the same, and
each then falls the score by little while the model leans on the rest. `--group visits=visits_*` shuffles all of them in one order, so the rows of
the group stay whole, and measures what the model takes from them together; it costs one column's scorings, however many columns the group
has. A group may share columns with another. An entry that matches no column is refused. The fall is still this model's reliance: whether a
model *trained without* the group would do better is another question, answered by training one (`mloop features select --drop "visits_*"`) and
comparing the two.

**Reading it.** A column near zero is one the model does not use, however strongly it relates to the label; a column that carries the score
falls it by about what it carried. A negative fall is chance (shuffling happened to help) and is shown, not hidden — compare it with `± sd`.
This is the model's reliance, not the data's: two columns that say the same thing share what either would show alone (shuffle one and the model
leans on the other), so a small fall for each of a correlated pair does not mean neither matters. It is also not a cause — it says what the model
used, not what moves the outcome in the world. When a held-out score is suspiciously near-perfect (the training warning about a possible leaked
column), `explain` on the held-out file names the column that carries it. A copy of the label with a little noise stays under that warning, so
training also looks at each column alone, on the whole file: a classification column that removes at least three quarters of the errors of
guessing the most common class (each row predicted from the other rows with the same value, so an identifier cannot look like the label), or a
regression column that explains at least 95 % of the label's variance, is named with what it reaches. It is advice — the column is kept — and a
column that is simply very strong (a measurement the label is nearly a function of) is named too: the question to answer is whether it will exist,
with the same meaning, when the model is used; if not, `mloop features select --drop <column>`. A copy with enough noise, or on a label
where one class holds nearly every row, stays unnamed — the statistic cannot tell it from a weak column. `mloop analyze importance` is the other question: which columns relate to
the label in the data, before or without any model. Binary-classification, multiclass-classification and regression models are explained; the
columns the model did not read as features (excluded as an identifier, a date or a constant at training) are listed as not shuffled.

### `mloop rollback`

Returns production to the experiment it held before the current one, from the promotion history.
The current production is backed up first, and the rollback is recorded in the history, so a second
rollback undoes the first.

```bash
mloop rollback                     # back to what the current production replaced
mloop rollback --to exp-001        # back to a named experiment that has been production before
mloop rollback --json              # machine-readable result
```

| Option | Short | Description |
|--------|-------|-------------|
| `--name` | `-n` | Model name (default: `default`) |
| `--to` | | Experiment to return to; it must have been in production before |
| `--json` | | Output the result as JSON |

Only a former production experiment qualifies — promoting one that never served is a new decision,
which is `mloop promote`'s, quality gate included. `POST /rollback` (admin) does the same — its body (`{"name": …, "to": …}`) is optional, so a bare POST returns the default
model to its previous experiment — and answers 409 when there is nothing to return to.

### `mloop status`

Everything the project currently holds, on one screen: the configuration each model was defined
with, how many experiments it has, which one is in production, and when it last predicted.

```bash
mloop status                       # the overview
mloop status --verbose             # adds the per-file data section
mloop status --json                # machine-readable, on stdout
```

| Option | Short | Description |
|--------|-------|-------------|
| `--verbose` | `-v` | Show detailed status information |
| `--json` | | Output structured JSON instead of a console table |

```
── MLoop Project: demo ─────────────────────────────────────────────────────────

              Configuration (mloop.yaml)
╭─────────┬────────────┬───────┬────────────┬────────╮
│ Model   │ Task       │ Label │ Time Limit │ Metric │
├─────────┼────────────┼───────┼────────────┼────────┤
│ default │ regression │ Label │       auto │  rmse  │
╰─────────┴────────────┴───────┴────────────┴────────╯

                                Models Overview
╭─────────┬─────────────┬───────────┬────────────┬─────────────┬───────────────╮
│ Model   │ Experiments │ Completed │ Production │ Best Metric │  Last         │
│         │             │           │            │             │   Prediction  │
├─────────┼─────────────┼───────────┼────────────┼─────────────┼───────────────┤
│ default │      2      │     2     │ ✓ exp-001  │ 0.9564 rmse │      15m ago  │
╰─────────┴─────────────┴───────────┴────────────┴─────────────┴───────────────╯

── Summary ─────────────────────────────────────────────────────────────────────

Models: 1  Experiments: 2  Completed: 2  Production: 1
```

**`Best Metric`** is the best value among experiments **measured alike** — the same metric over the
same row weighting as the newest experiment. A weighted and an unweighted accuracy describe
different distributions, so neither outranks the other. When the best value is weighted, or some
experiments were measured differently and were left out, the cell carries a `*` and a note under
the table says which:

```
* default: accuracy, weighted by 'w' — best among experiments measured like the latest; 1 measured differently is not compared.
```

**`Last Prediction`** counts every kind of prediction output — scored rows, object-detection
results and forecasts alike — and is written as an age (`15m ago`, `3d ago`, `4mo ago`) rather
than a timestamp. The exact instant is in `--json`.

Under `--json` the document goes to **stdout** and the tables above go to stderr, so
`mloop status --json > status.json` gives a parseable file while you still see the summary:

```json
{
  "projectRoot": "/path/to/demo",
  "models": [
    {
      "modelName": "default",
      "totalExperiments": 2,
      "completedExperiments": 2,
      "hasProduction": true,
      "productionExperimentId": "exp-001",
      "bestMetric": 0.956375203955669,
      "bestMetricName": "rmse",
      "bestMetricWeightColumn": null,
      "bestExperimentId": "exp-002",
      "experimentsNotCompared": 0,
      "lastPredictionAt": null
    }
  ],
  "dataFiles": null,
  "summary": {
    "modelsCount": 1,
    "totalExperiments": 2,
    "completedExperiments": 2,
    "failedExperiments": 0,
    "productionCount": 1
  }
}
```

`dataFiles` is populated only with `--verbose`, where it lists each conventional data file and
whether it is present:

```json
"dataFiles": [
  { "type": "Train",   "path": "datasets/train.csv",   "exists": true },
  { "type": "Test",    "path": "datasets/test.csv",    "exists": true },
  { "type": "Predict", "path": "datasets/predict.csv", "exists": true }
]
```

---

### `mloop analyze`

Exploratory data analysis, one aspect per subcommand, so you ask for the answer you want rather
than reading a whole report. `mloop info --analyze` runs the lot (its feature ranking is the one `importance` gives, with the method in the header); these are the parts.

```bash
mloop analyze profile datasets/train.csv        # per-column statistics
mloop analyze correlation datasets/train.csv    # pairwise correlation
mloop analyze importance datasets/train.csv     # feature importance against the label
mloop analyze outliers datasets/train.csv       # outlier detection
mloop analyze distribution datasets/train.csv   # distribution shape per column
mloop analyze series sensor.csv --column temp   # a column read as an ordered series
```

| Subcommand | What it reports |
|------------|-----------------|
| `profile` | Per column: missing count and rate, approximate unique values, type, and mean/stddev/min/max |
| `correlation` | The full pairwise correlation matrix, label included |
| `importance` | Each numeric feature against the label (and each categorical one, see below) — permutation importance for a numeric label (the fall of a fitted model's score when the column is shuffled — it can exceed the model's own score for a column that carries nearly everything, and sits at zero for one that carries nothing; `data.metric` in `--json` names the score: `r2`), or, when the features nearly determine one another (a first, a last and their difference), each column's own Spearman correlation with the label (`spearman`, its size from 0 to 1) and a `permutation-importance-withheld` flag that says why, mutual information (or ANOVA F) for a class label; the table header names which. A categorical column is ranked in a table of its own beside it (`data.categorical` in `--json`, `null` when there is none): against a class label by its mutual information (`mutual-info-categorical`), against a numeric label by the share of the label's variance its values explain (`correlation-ratio-categorical`) — a different quantity on its own scale, never merged into the numeric scores; a table whose features are all categories has only this ranking. A text or constant column is not ranked, and the command says which (`not ranked: …`); `mloop explain` scores every column a trained model reads |
| `outliers` | How many rows are outliers - rows that at least two of isolation forest, local outlier factor and Mahalanobis distance flag - and the isolation forest score threshold used |
| `distribution` | Median, quartiles, IQR, skewness and kurtosis per column |
| `series` | One column as an ordered series: autocorrelation and partial autocorrelation with their bands, the ADF and KPSS stationarity tests read together at 5% (`stationary`, `non-stationary`, `unsettled`), and the dominant period. Evidence only — whether to difference or detrend is your call |

The local outlier factor that `outliers` and `info --analyze` run costs more the more rows and columns a file has (it grows with the square of the rows and with the columns: 1.5 seconds for the whole `outliers` command at 100,000 rows of four numeric columns, but minutes at 20,000 rows of 200), so a file larger than 100,000 rows of four columns - about 20,000 rows of 100 columns, 14,000 of 200 - leaves it out: the command says so in a warning (`warnings` with `--json`), and a row then counts as an outlier when isolation forest and Mahalanobis distance both flag it. The other subcommands take under a second on 50,000 rows and a few seconds on a million.

When an analysis cannot run - too few rows or numeric columns, or every value undefined - or leaves columns out because they are constant or empty, the command says so (a warning in the table output, and in `warnings` with `--json`); an empty result is then not a finding. Notes about the data itself, such as repeated rows, are not repeated here.

`profile` flags, besides constant and mostly-empty columns and likely indexes, a column that holds numbers but that the profile does not read as numbers (so it has no mean or range): `numbers-read-as-text: <column> (…)` when a few cells are not numbers (`N/A`, `--`), with their count and the first one's line, and `formatted-numbers: <column> (…)` when the numbers carry a thousands separator, a percent sign or a currency sign — the same two causes `train` and `info` warn of.

`unknown-code-candidate: <column> (…)` is a number that may stand for "unknown" or "not applicable" - `99` on a scale of 1 to 4, one far-off value that many rows share. It is read as a
number by every statistic and model until it is made missing, which the prep step `replace-values` does; the flag gives the cells as they are written. In the label it stands for rows without an answer, which `filter-rows` leaves out. It is a candidate: a true
value can be as far off, and nothing is changed for you.

`zero-heavy-label: <column> (…)` is a label of which half or more of the values are 0. Their median is 0, so a regression judged by `mae`
has answering 0 to every row as the answer to beat, and a model of amounts scores worse than it; `metric: rmse` judges amounts. It is raised
for the label of a model in `mloop.yaml` that is a regression judged by `mae`, and for a label given with `--label` alone when it holds more
than two different numbers (a label of two values is a class). `train` warns of it too.

Every subcommand takes the same arguments, except that `series` has no label and no model: it takes `--column` / `-c` (the series; optional when the CSV has one column), `--max-lag` and `--around-trend` (test around a linear trend instead of a constant level) in their place.

| Argument / Option | Short | Description |
|-------------------|-------|-------------|
| `<data-file>` | | Path to the CSV dataset to analyze (defaults to the project's `data.train` if omitted) |
| `--label` | `-l` | Label/target column name (overrides `mloop.yaml`) |
| `--name` | `-n` | Model name to read label configuration from `mloop.yaml` |
| `--json` | | Output structured JSON instead of a console table |

```
Profile: 3 column(s); 0 constant, 0 high-null, 0 likely-index.

── Data Statistics ─────────────────────────────────────────────────────────────

╭────────┬─────────┬─────────┬──────────┬──────┬─────────┬────────┬────────┬────────╮
│ Column │ Missing │ Missing │ Unique   │ Type │    Mean │ StdDev │    Min │    Max │
│        │         │       % │ (sample) │      │         │        │        │        │
├────────┼─────────┼─────────┼──────────┼──────┼─────────┼────────┼────────┼────────┤
│ x1     │       0 │   0.00% │     ~297 │ Num  │  5.2371 │ 2.8823 │ 0.0390 │ 9.9820 │
│ x2     │       0 │   0.00% │     ~291 │ Num  │  2.5251 │ 1.4540 │ 0.0040 │ 4.9620 │
│ Label  │       0 │   0.00% │     ~299 │ Num  │ 10.6740 │ 9.1006 │ -7.778 │ 29.602 │
╰────────┴─────────┴─────────┴──────────┴──────┴─────────┴────────┴────────┴────────╯
```

The unique count is approximate (`~297`) because it is taken from a sample — exact cardinality on
a large file costs a full pass for a number that is used as a hint.

---

### `mloop info`

Display dataset profiling information with automatic encoding detection.

```bash
mloop info <data-file> [options]

# Options (v0.5.0+):
#   --label, -l <column>   Specify label column for proper column inference
#   --name, -n <model>     Model name to read label from mloop.yaml (default: "default")
#   --sample-size <n>      Most rows read for the deep analysis of `--analyze` (default: 50000)

# Basic usage
mloop info datasets/train.csv

# With explicit label column
mloop info datasets/train.csv --label IsError

# Read label from mloop.yaml model configuration
mloop info datasets/train.csv --name fraud-detector

# Output:
# Analyzing: train.csv
# Info: Converted CP949 -> UTF-8    # (only when the file was not UTF-8 — automatic encoding conversion)
# Label column: price (from --label option)    # or "(from mloop.yaml (model: fraud-detector))"
#
# ── File Information ──          size, rows (excluding the header), last modified
# ── Column Information ──        # · Column Name · Data Type · Purpose (Numeric Feature, Categorical Feature, Label, ...)
# ── Data Statistics ──           per column: missing count and %, unique values, type, mean, standard deviation, min, max
# ── Label Statistics (Regression) ──   or the class balance for a classification label
```

**Label Column Resolution** (v0.5.0+):
1. `--label` option (explicit override)
2. `mloop.yaml` model configuration (if in project)
3. First column (fallback)

**Encoding Support**:
- Auto-detects CP949, EUC-KR, UTF-8, UTF-16 encodings
- Converts to UTF-8 with BOM for ML.NET compatibility
- Korean text displayed correctly (e.g., 설비명, 공정번호)

**Memory.** Profiling holds the file column by column: on a six-column CSV, `mloop info` and `mloop analyze profile`
peak at about 1.2 GB per million rows (osx-arm64; 2 million rows ≈ 2.3 GB), and `mloop train` on a million rows at
about 330 MB (the input checks stream). Wider files grow with the number of columns. For a file much larger than
memory allows, profile a sample (`mloop sample create --from <file> --rows 100000`, which streams the file — about
150 MB for a 2-million-row CSV) — training reads the whole file.

### Time series

A series is a file of one column of numbers (or a table whose `label:` column is the series). `forecasting` and
`time-series-anomaly` read it in order, so a missing point — an empty cell, or a blank line in a one-column file — is
refused by name rather than closed up; fill it first (`mloop prep plan --set fill-missing:forward --columns <series>`). That step fills
*empty* cells: a point written `NA`, `N/A` or `?` is a gap too (the refusal names its row) but is not empty to it, so clear those cells first.

The model never sees the dates beside the series, so `train`, `POST /train`, `validate` and `evaluate` read them: where the table has
one date column, rows that **go back in time** are refused (a file sorted newest first, shuffled rows, several series one after another), and
two things are said as warnings — **times that repeat** (several series, or a finer time in another column) and **steps longer than the usual
one** (a day left out; days of the week the series never has are not counted). Dates with the day or the month first are read the way that
puts the rows in order. With several date columns the rows are refused when they go back in every one of them, and a warning says so when they go back in
some (a column of one date throughout is not counted). With no date column, or a cell in the only one that is no date, the file is taken to be in order. Training
checks the table its prep steps made; `validate` leaves a model with `prep:` steps to training.

**Forecasting.** The model forecasts the `horizon` points after the end of the series it was trained on, and
`mloop predict` (and `POST /predict`) replay that series (kept beside the model, `series.csv`; a model trained before
that replays the training file, which has to stay in place) to read the forecast — retrain on the longer series to move the
forecast forward. `POST /predict` takes an empty JSON object (`{}`) for a forecasting model — the series is the one kept with it; a row, rows or other fields in the
request are not read, and `warnings` says so (only `horizon` can be set) — and answers the horizon's steps, each with `score`, `scoreLowerBound` and `scoreUpperBound`. `horizon` is fixed when the model is trained. `mloop evaluate` takes a
file whose last `horizon` rows are the values that followed: they are scored against the forecast made before them, and
two forecasters are compared (`evaluate --against`, a project `gate:`) on the squared error of those same steps.
Training also forecasts from up to 16 earlier points of the series and records how far those forecasts missed beside the last known value repeated (`backtest_mae`,
`last_value_mae`, over `backtest_origins` origins with at least three windows of past). Read them as a measurement of the past: on public series, fewer than half of the models that lost there lost on
later points too, so training warns about nothing and refuses nothing for them. To judge a model, score it on the values that followed (`mloop evaluate`).

**Many series (`panel-forecasting`).** A table of many series — a shop's sales a day, for every shop — is one model, not one forecaster a
series. `panel:` names the columns that name a series (`series`), the dates (`time`), the steps of one season (`season`, 7 unset) and the columns
whose values are known for the dates forecast (`known_ahead`, such as a planned promotion); every other column is not read. Training reads the table
into one row a series, a forecast origin and a step ahead (origins a season apart, back from the end): what is known at the origin — the value a
season before the target, the last value, means over the last 4 and 13 seasons, their spread — the calendar of the target date, and the known-ahead
cells of the target date, with the series' name, level and size. `long_season` (unset: none) adds the values one and two longer seasons
before the target: 364 for the year of daily data, a whole number of weeks so that a Monday is set against a Monday. Set it when the season of the year differs from series to
series and compare it with the model without (`mloop evaluate <history.csv> --against`): 112 days ahead it lowered the error by a third on generated tables
where it differs, and elsewhere changed it by -13 % to +14 %; training says when the table is long enough to try, `0` answers no ([benchmarks/panel-forecasting](../benchmarks/panel-forecasting/README.md)). A history to forecast from then has to reach that far back, and so do rows before the period tested (or `refit: true`): a longer season the model would not learn from is refused. The label is learned against the series' level, the mean of its last season at the origin: `label_form: scaled`
(unset) learns the value less the level over the series' size (the mean of its absolute values over the last 13 seasons, and at least a
quarter of that over its whole history up to the origin, so that a series starting again after a long stop does not outweigh the others), so a small series counts
as much as a large one; `difference` learns the value less the level in the series' unit, `ratio` the value over the level (refused for a series whose
level is 0 or less). The model's metrics are in the label's unit: with `scaled` an `mae` of 0.1 is a tenth of a series' size. One
regression learns from every series at once, so a series learns from the others' seasons. The latest origins are held out, by their date, from the
test split and the search alike, and a row whose target date falls in the period held out is trained on in neither part. The model kept is the one
measured that way, so its metrics are its own, and it has not learned the latest dates: with a horizon that is long against the table, the rows held out are a third or
more of it. `refit: true` under `panel:` fits its settings again on every row once it is measured, the latest dates included, and keeps that model; on generated tables that
changed the error by -6 % to +3 %, and by up to +17 % where the history was under five times the horizon ([benchmarks/panel-forecasting](../benchmarks/panel-forecasting/README.md)). The metrics and the width of the band then stay those of the model that had not seen the period tested;
`testPeriod.refitThrough` (in `train --json`, the experiment and its report) is the last date the kept one learned. The fit comes after the time budget. It is not made for
a blend, nor when a fit on every row would take too much of the time budget, so that the model kept is one of a sample (a search on a sample alone does not prevent it), and a fit that does not reproduce the validated score is given up with a warning.

`mloop predict history.csv` takes the series' values up to the day the forecast starts from — the last date any series has a value at — and the
rows of the dates after it with their known-ahead cells and no value. It answers `series, date, forecast, lower, upper`, `horizon` steps for each series.
With `--json` it answers the same as `predictions` of `series`, `date`, `score`, `scoreLowerBound` and `scoreUpperBound`. `POST /predict` takes the history as
its rows — `[{"date": "2024-05-01", "shop": "a", "sales": 12, "promo": 0}, …]`, the dates to forecast without `sales` — and answers alike; a history the
forecast cannot start from is a `400` that names the series and the date. Such forecasts are not logged (`--log` is refused): no row sent has an answer of its own.
`mloop evaluate <history.csv>` (and `POST /evaluate`) holds out the last `horizon` dates of a history, forecasts them from the date before, and scores them in the
series' own unit: `mae`, `rmse`, `wape` (the summed error over the summed values), `mase` (each series' error over that of repeating its last season, averaged
over the series; 1 is as good as repeating) and `interval_coverage` (the share of values inside the band, which aims at 0.9). Give it dates the model was not trained on: on dates
a refit model learned, a warning says so. The
training run's own metrics are in the unit of the label it learned, so they are not shown beside these. `--against` pairs the two models by series, one scaled
error each, since the dates of one series miss together; they may differ in `label_form`, `long_season`, `refit` and the columns known ahead, not in series, dates, horizon or season.
`--weight` and `--slice-by` are refused. Automatic promotion makes the same comparison on the history `data.test` names, when its last `horizon` dates
come after every date the new model was trained on and it has at least 10 series; otherwise the recorded scores decide, except after a change of `label_form` or
`horizon`: those scores are in different units, and the model stays in staging until it is promoted explicitly.

```yaml
models:
  default:
    task: panel-forecasting
    label: sales
    horizon: 14
    panel:
      series: [shop]
      time: date
      known_ahead: [promo]
```

On generated tables of 30 series over two years, forecast 14 days ahead from four later days (three seeds each,
[benchmarks/panel-forecasting](../benchmarks/panel-forecasting/README.md)), the absolute error summed over days and series was, as a share of the
values, 1.7 % on series whose level drifts (each series' mean of its last 7 days: 2.3 %), 7.5 % on series that grow by shares (18.0 %), 12.4 % on
series whose sizes lie up to four orders apart (20.5 %) and 36.7 % on small counts (42.8 %). On series that are mostly zeros no form was of use:
the error was larger than that of answering zero.

**Table anomaly (`anomaly-detection`).** The model learns what the rows of a table look like (their columns standardized, then the few
directions that carry 90 % of the variance) and scores a row by how far it lies from what those directions rebuild: `anomalyScore` is that squared
distance, larger for a stranger row, with no upper end. A row is anomalous (`isAnomaly: true`) when its score is above the point that `contamination`
of the training rows score above — 5 % unless you set it. So the answer is a statement about the data it was trained on: on a file like the training
one about 5 % of the rows are flagged, on a file with more unusual rows more are, and on a file of another kind most may be (the promotion gate refuses a
model that calls more than half of its held-out rows anomalous). Set `contamination` (above 0, below 0.5) under the model in `mloop.yaml` to the share of
unusual rows you expect; it is placed when the model is trained, so retrain to change it, and it lives beside the model in `anomaly-scoring.json`.
`confidence` is how far the score lies from the threshold, as a share of the threshold. A table with no structure to rebuild — columns that are mostly
independent, such as many yes/no flags — gives scores that are small noise: check the area under the curve on labeled rows before trusting it.

```yaml
models:
  default:
    task: anomaly-detection
    contamination: 0.02
```

**Time-series anomaly.** The detector judges a point against a window of the points before it (up to 64), so the first
rows of any file or request have no verdict: `isAnomaly` and `anomalyScore` are absent from those rows in `--json` and `POST /predict`,
the `PredictedLabel` and `Score` cells are empty in the prediction file, and a warning says how many. Send the series with
at least that many earlier rows in front of the ones you ask about.

How small a spike it finds: the detector flags a point when its spectral-residual score passes a fixed threshold (0.3, ML.NET's default).
What that catches depends on the shape of the series, not on its level (a series around 10, 100 or 1,000 behaves the same). On generated
series (noise of standard deviation 1, a spike every 100 points, three seeds each) the share of spikes flagged at 5 times the noise was
9 % on a monthly season of amplitude 10, 13 % on a yearly season, 76 % on a constant level and 79 % on a straight trend; at 8 times the noise,
47 % on the monthly season and 97 % on a constant level; at 40 times, 98 % (one series, one seed). Points that were not spikes were flagged
0 % of the time on the monthly season and 0.3 – 0.7 % on the others. A series with strong structure therefore hides spikes of a few times
its noise. A lower threshold finds more of them and flags ordinary points as well — on the monthly season, 0.2 flagged 56 % of the 5-times
spikes with 0.5 % of ordinary points, 0.1 flagged 97 % with 9 %, and no threshold tried found 80 % of the 5-times spikes with at most 1 % of ordinary points flagged on any of the four shapes.
The threshold is yours to set: `anomaly_threshold` under the model in `mloop.yaml` (above 0 and below 1; unset, it is 0.3). It is part of
the trained detector, so retrain to change it, and `mloop validate` refuses a value that is no score or a task that has no detector score.

```yaml
models:
  default:
    task: time-series-anomaly
    label: value
    anomaly_threshold: 0.2
```

`mloop detect`, whose `--threshold` is set on every call, scores a file without training a model when that suits the work better.

### Image anomaly

`image-anomaly` is for the case where only normal pictures are plentiful: a surface, a part, a screen that is normal
almost always and defective rarely, in ways nobody listed beforehand. It learns what normal looks like and scores a new
picture by how unlike it is — and where.

Pictures are read by an installed image encoder, which runs on ONNX Runtime. Install each once; training says which one
is missing before it starts:

```bash
mloop runtime install onnxruntime
mloop encoder install dinov2-small
mloop init line --task image-anomaly     # scaffolds datasets/normal/
```

```bash
mloop train datasets/normal --task image-anomaly [--encoder <id>] [--bank-size N]
mloop predict <image-or-folder> [--json] [--output scores.json] [--save-images <folder>]
mloop evaluate <exp-id> <folder> [--normal-class good] [--json]
```

**Training** embeds every picture with the installed image encoder — the code behind `mloop embed --patches` — and
keeps its patch vectors: all of them, or with `--bank-size N` (or `bank_size:` in `mloop.yaml`) a coreset of N — greedy
k-center, the choice PatchCore makes: each patch kept is the one farthest from those already kept, so a rare texture is kept
where a random subsample would likely lose it — chosen with a fixed seed, so the same folder gives the same model. (From more
patches than fit in memory at once, about 2 GiB of numbers, the N are a seeded random subsample, and the output says so;
`selection` in `image-anomaly.json` records which.) A tenth of the pictures (at least one, and only when there
are ten or more) are kept out of the bank and scored against it; their scores — median, 95th and 99th percentile, maximum —
are the experiment's metrics and the `baseline` in every answer. There is no label, no time budget and no trial search;
nothing grades the model, so the first one is promoted and later ones wait for `mloop promote`. The model is its
bank: `model.zip` is only the experiment's header, and `patch-bank.bin` and `image-anomaly.json` (the encoder's id, weights
checksum and preprocessing revision, the grid, the held-out scores) sit beside it and move together on promotion.

**Scoring.** A picture's `score` is the largest, over its patches, of the cosine distance to the nearest patch in the
bank. `distances` are those per-patch distances, row by row over `grid` (`dinov2-small`: 16 × 16), and `crop` is the part of
the picture the grid covers in its own pixels, so a heat map can be drawn over the original. A score has no unit: read it
against the `baseline`, and choose the threshold that suits the line (`evaluate` shows what each false-alarm rate costs).
Against a bank of 600 pictures (153,600 patches) one picture takes about 0.6 s on 30 cores; the cost grows with the bank
and with fewer cores, and `--bank-size` is the lever.

**Evaluating** takes a folder whose subfolders are the classes: the one named `normal`, `good` or `ok` (or `--normal-class`)
holds normal pictures, every other subfolder anomalous ones. It reports the AUROC and how many anomalous pictures are missed
when 5 % and 10 % of the normal pictures are allowed to raise a false alarm.

A model scores only with the encoder it was built with: another id, other weights or a changed preprocessing revision is
refused with what differs (train again, or install that encoder). `export onnx`, `threshold`, `calibrate` and `drift`
do not apply. Answers name the model by its bank: `modelSha256` is `patch-bank.bin`'s SHA-256 (the header is the same file in
every image-anomaly model), and a bank changed after its promotion is warned about or refused like any production model. In
`mloop serve`, `POST /predict` takes `{"images": ["<base64>", …]}` or image files as multipart form data (at most 64) and
answers each with `score`, `crop`, `distances` and `imageSha256`; the server logs each picture by that hash with its score and
answers with the `predictionId` it was logged under, as it does an image classifier's. Feedback can name that id, but the
model makes no normal-or-anomalous decision for it to be checked against: the score is read as a value, as a regression's is, so
`feedback metrics` reports no accuracy for it and `trigger check` shows `accuracy_threshold` as `– n/a` rather than a drop to 0 %
(feedback saying «anomalous» never equals a number). An encoder that is not installed or not the bank's is a 409.

### `mloop detect`

One-shot anomaly detection over a time series. No model, no training: hand it a CSV and it scores
every point, estimates the series' own period, and puts control limits around what it expected.

```bash
mloop detect data.csv                      # single-column CSV: the column is picked for you
mloop detect data.csv --column value       # name the column to monitor
mloop detect data.csv -c value --threshold 5      # only the sharper anomalies
mloop detect data.csv -c value --sensitivity 95   # wider band than 3 sigma
mloop detect data.csv -c value -o result.csv      # every point, with its limits
mloop detect data.csv -c value --json
```

| Argument / Option | Short | Default | Description |
|-------------------|-------|---------|-------------|
| `<data-file>` | | | Path to the CSV file containing the time series |
| `--column` | `-c` | | Value column to monitor (auto-selected when the CSV has a single column) |
| `--threshold` | | `3` | Score above which a point is an anomaly (> 0) |
| `--sensitivity` | | `99.73` | Coverage of the control limits in percent (0–100 exclusive; 99.73 = 3 sigma) |
| `--output` | `-o` | | Write the full per-point result to this CSV file |
| `--json` | | | Output the full result as JSON |

`Index` in the table, the CSV and the JSON is the point's 0-based position in the series: the first value is 0, so the value on the
file's second line (the first data row) is index 0.

```
── One-Shot Anomaly Detection - series.csv ─────────────────────────────────────

Column: value  Points: 200  Anomalies: 2  Period: 24

╭───────┬─────────┬────────┬──────────┬───────────────┬───────────────╮
│ Index │ Value   │ Score  │ Expected │ Control Lower │ Control Upper │
├───────┼─────────┼────────┼──────────┼───────────────┼───────────────┤
│ 60    │ 37.1846 │ 15.565 │ 24.6774  │ 24.2309       │ 25.124        │
│ 140   │ 34.9938 │ 12.310 │ 23.2817  │ 22.8352       │ 23.7283       │
╰───────┴─────────┴────────┴──────────┴───────────────┴───────────────╯
```

**`Score`** is the point's saliency — how far it stands out from the spectral residual of the
series — and `--threshold` is compared against it directly. **`Control Lower`/`Control Upper`** are
the band the series itself implies at the requested coverage, so a point outside them is unusual
for *this* series rather than unusual in the abstract. **`Period`** is estimated, not supplied, and
is `null` when the series has none.

An index marked **`*`** sits near an end of the series, where the score is least reliable: the
transform treats the series as circular, so its first and last few points are scored partly against
each other. The mark is a position, not a verdict — a real spike there is still an anomaly — but a
flag that appears only at an end is worth a second look. `--output` and `--json` carry it per point
as `NearEdge` / `nearEdge`.

The table lists only the anomalies. `--output` writes every point with its score, expected value
and limits — that is the file to chart. `--json` carries the same thing:

```json
{
  "column": "value",
  "totalPoints": 200,
  "anomalyCount": 2,
  "period": 24,
  "outputFile": null,
  "points": [
    {
      "index": 60,
      "value": 37.1846,
      "isAnomaly": true,
      "score": 15.565493686292202,
      "expectedValue": 24.677441826232204,
      "controlLower": 24.230905650284555,
      "controlUpper": 25.123978002179854,
      "nearEdge": false
    }
  ]
}
```

**Runs everywhere.** Detection is computed by the statistics engine MLoop already uses for
analysis, not by ML.NET's FFT native — so unlike `forecasting` and `time-series-anomaly` *training*
it needs no OpenMP runtime on Linux and works on Apple silicon.

> **Changed in the version after 0.32.0.** `--threshold` is now the score a point must exceed
> (greater than 0, default 3); it used to be a value in [0, 1] with a default of 0.3, on a
> different scale. `--sensitivity` is now the coverage of the control limits in percent. `--period`
> was removed — the score assumes no period, so supplying one could not change the result; passing
> it now explains that instead of failing to parse. Each point carries `score`, `expectedValue` and
> `controlLower`/`controlUpper`, where it used to carry `marginLower`/`marginUpper` and
> `residualSigma`.

---

### `mloop evaluate`

Evaluate model performance on test data.

```bash
mloop evaluate <experiment-id> <test-data>

# Example — the label column comes from the experiment's own training config, not an argument
mloop evaluate exp-003 datasets/test.csv

# Output:
# > Model: default
# > Using experiment: exp-003
# > Using test data: datasets/test.csv
# > Schema validation passed
# ── Evaluation Results ──
# ╭───────────┬────────────┬───────────┬────────────╮
# │ Metric    │ Training   │ Test      │ Difference │
# ├───────────┼────────────┼───────────┼────────────┤
# │ r_squared │ 0.9853     │ 0.9941    │ +0.0089    │
# │ rmse      │ 12612.2886 │ 8218.1028 │ -4394.1858 │
# │ mae       │ 10644.9850 │ 5638.7371 │ -5006.2479 │
# ╰───────────┴────────────┴───────────┴────────────╯   (the training column is the run's own held-out score)

# The same metrics for each value of a column of the test data
mloop evaluate exp-003 datasets/test.csv --slice-by site

# Rows weighted by a column of the test file (e.g. 1/π of a recheck sample)
mloop evaluate exp-003 datasets/rechecked.csv --weight inv_pi

# A staging candidate against production, on the same rows and weights
mloop evaluate exp-004 datasets/rechecked.csv --weight inv_pi --against production
```

**A small test file says how far its numbers can move.** Under the metrics table the task's main metric carries a 95% interval, found by resampling the test rows with replacement and recomputing the metric the way the reported value was computed (with `--weight`, each row keeps its weight). `--json` has the interval of every metric in `uncertainty`. Read it as the spread *this file's rows* leave for *this model* — on a few dozen rows a score can sit a long way from what other rows would give, and the interval says how far. It is not a guarantee (the measured coverage is a little under 95% at 40 rows and about 95% from 100), it is not the training-fold standard error `train` shows (a different question: how much the search's choice moved between folds), and promotion and the quality gate do not read it. Binary, multiclass and regression only; a file too large to resample cheaply says so, and a perfect score on a small file shows a note instead of an interval of zero width — every resample repeats it, which does not make it certain.

**The file the model was trained on is warned about.** Training records its data file's fingerprint
(`dataFileHash`, the SHA-256 of its content); evaluating a file with the same content — under any name —
says that most of its rows were in the training partition, so the test metrics overstate how the model
does on rows it has not seen. Only the same bytes are recognised: a reordered or re-saved copy is not.
Warnings are in `--json`'s `warnings` too (`POST /evaluate` answers the same list).

A classifier's evaluation — binary, multiclass, text or image classification — also shows its **confusion
matrix**: rows are the actual classes, columns the predicted ones, in the label's own words (the binary class
names the model was trained on, the label's values otherwise; an image classifier's are its class folders).
A folder of pictures has no column, so `--slice-by` refuses there. Each cell is a weighted sum under `--weight`. Above 10 classes it stays in
`--json`, which always carries it as `confusion` (`classes`, `counts[actual][predicted]`, `total`) —
for each slice too. Any class-set measure is read from it: of the rows labeled with one of a set of
classes, the share answered with one of another set — the rate at which a class that must be caught
is let through as a harmless one, without the evaluator knowing which classes those are.

`--weight <column>` counts each test row by that column, scored as weighted training scores its own
test rows. An experiment trained with a weight uses that column by default when the test file has
it; when the file does not, the test metrics are unweighted and `evaluate` says that the training and
test columns then describe different distributions. `--json` carries `weightColumn` (`null` when
unweighted); `--slice-by` slices are weighted the same way.

`--slice-by <column>` adds one row per value of that column (any column of the test file — it does not
have to be a feature). Each slice is evaluated as a test file of its own, so its numbers mean what the
overall ones mean; a slice under 30 rows is marked, because its metrics move a lot between samples.
A slice holding one class still gets accuracy, precision and recall from its counts — AUC is not
defined there and is shown as `-`. More than 50 values is refused. `--json` adds `sliceBy` and
`slices` (`value`, `rows`, `metrics`, `error`, `small`).

`--against <experiment|production>` scores a second model on the same rows, with the same weights,
and compares the two. Its metrics go beside the candidate's, and — for a classifier, of pictures too, or a regressor —
the two are paired row by row: each row's loss (a wrong class counts 1 — so does any answer about a class the model was never trained on;
a value its squared error, or its absolute error when the experiment was optimized for `mae`) under
both models, the weighted mean of each, their difference (candidate − baseline, so negative favors
the candidate) and a 95% paired bootstrap interval for it. Two models' metrics on one sample say how
good each is there; the interval says whether the gap between them is more than which rows happened
to be drawn. The verdict follows the interval:

```
Paired over 1,200 rows, by error rate: 0.0810 vs 0.0950 — difference -0.0140 (95% interval -0.0240 to -0.0042) — this experiment is better on these rows.
```

A model trained for another task or label is refused, as is the candidate itself. `--json` adds
`comparison` — `against`, `metrics`, and `paired` (`measure`, `rows`, `candidate`, `baseline`,
`difference`, `low`, `high`, `verdict`: `CandidateBetter`, `BaselineBetter` or `Indistinguishable`),
`null` with a reason in `notPaired` for tasks with no per-row loss.

`POST /evaluate` (admin) takes the same choices — `{ "testDataPath", "experimentId", "name", "weight",
"against", "sliceBy" }` — and prepares the file the same way: read as a table (Parquet, Excel, JSON, TSV), checked
against the experiment's schema (a file missing the model's columns is a `400` naming them in `missingColumns`), the
rows weighed the same way (the experiment's training weight by default, and a `warnings` entry when the file lacks
it). It returns `weightColumn`, `metrics`, `confusion`, `comparison`, and with `sliceBy` the per-value `slices`. A
relative `testDataPath` is the project's.

A picture model is evaluated on a folder, as `mloop evaluate <exp-id> <folder>` is — a folder dataset uploaded with
`POST /datasets`, its `dataFile` given as `testDataPath`. Image classification reads class subfolders and answers its
metrics and `confusion` (the classes are the folder names); object detection reads a COCO folder and answers mAP; image
anomaly reads one subfolder of normal pictures (`normal`, `good` or `ok`, or the one `normalClass` names — the body's
`--normal-class`) and the rest as anomalous, and answers its metrics with `normalClasses` and `anomalyClasses`. What a
folder cannot answer is a `400`: `weight` and `sliceBy` (a folder has no columns), and `against` for image anomaly (its
model is scored on the folder as a whole). `mloop evaluate` refuses `--weight`, `--slice-by` and, for image anomaly,
`--against` the same way.

### `mloop validate`

Validate `mloop.yaml` — task types, column types, metrics, and prep steps.

```bash
mloop validate

# Detailed results
mloop validate --verbose

# Output: a table of checks (config file, YAML syntax, task types, labels, data paths, prep steps, ...), then
# "Validation successful! Configuration is valid." (or "Validation passed with warnings." after a "Warnings (n):" list) — and for a mistyped task:
#   Errors (1):
#     ✗ models.default.task: Invalid task type 'regressoin'. Valid values: regression, binary-classification, ...
#   Error: Validation failed: 1 error(s) above — fix them and run mloop validate again.   (exit code 1)
```

A valid configuration can still carry warnings: a key `mloop` does not know (usually a typo), a key written twice in
one mapping (the last one is read), a data file that is not there yet. The exit code is non-zero for errors and 0 for
warnings. To fail a CI job on warnings too, read the structured result (`valid`, `errors`, `warnings`):

```bash
mloop validate --json | jq -e '.valid and (.warnings | length == 0)'
```

---

## Deployment Commands

### `mloop serve`

Start REST API server for model serving.

```bash
# Start server on default port (5000)
mloop serve

# Custom port
mloop serve --port 8080

# On an address other machines can reach, set a signing key first. The server refuses to start
# there with the default key: that key is public, and `mloop token` signs with it on any machine.
# (a key is at least 32 characters)
Jwt__Key=<your-key> mloop serve --port 8080 --host 0.0.0.0
mloop token -r admin --key <your-key>

# Run in background (prints the process id; stop it with `kill <pid>`, `taskkill /PID <pid> /F` on Windows).
# On Linux and macOS the server's own output goes to .mloop/temp/serve-<port>.log, not to the terminal.
mloop serve --detach

# API Endpoints:
# GET  /health              - Health check
# GET  /info                - Production model information
# GET  /models              - List all models
# POST /predict             - Make predictions (?experiment=<exp-id>: a candidate answers instead
#                              of production — a shadow prediction; production does not move;
#                              ?inputContract=<name>: refused with 409 when the answering experiment
#                              was trained under another one — see "Input contract").
#                              ?topClasses=<n>: a classifier's rows list only their n most probable
#                              classes, 0 none — see `mloop predict --top-classes`.
#                              An image-classification model takes the images themselves, as /embed does:
#                              {"images": ["<base64>", …]} or files as multipart form data (at most 64)
# POST /embed               - Images to vectors with a pretrained encoder (see `mloop embed`)
# POST /datasets            - Upload training data (admin): a table file, or a .zip of a directory dataset
# GET  /datasets            - The stored uploads;  DELETE /datasets/{id} removes one (admin)

# Authentication: every endpoint except /health requires a JWT bearer token. Mint one with the
# CLI (it signs with the same dev defaults the server validates out of the box), then attach it:
export MLOOP_TOKEN=$(mloop token --quiet)              # add --role admin for write endpoints
# A programmatic caller must issue/refresh this token itself — the server has no token endpoint.

# Example prediction request:
curl -X POST http://localhost:5000/predict \
  -H "Authorization: Bearer $MLOOP_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"feature1": 1.0, "feature2": 2.0}'

# Batch prediction:
curl -X POST http://localhost:5000/predict \
  -H "Authorization: Bearer $MLOOP_TOKEN" \
  -H "Content-Type: application/json" \
  -d '[
    {"feature1": 1.0, "feature2": 2.0},
    {"feature1": 3.0, "feature2": 4.0}
  ]'
# A call without the Authorization header returns 401 with a body hint pointing to `mloop token`.
```

**Features**:
- One server serves one project — the directory it starts in (or `MLOOP_PROJECT_ROOT`); several models in it by `?name=`.
  A second server started on the same project refuses to start and names the one that serves it (process, address, since
  when): its training jobs belong to the first
- Auto-loads production model from registry
- Training jobs (`POST /train` → `GET /jobs/{id}`) run one at a time in the background while predictions keep
  answering. Each job is recorded in `.mloop/jobs/`, so a restarted server still knows it: a job that was running when
  the server stopped reads `Failed` (interrupted), and a queued one is trained when the server starts again
- A job promotes its experiment as `mloop train` does — when it beats production and passes the gates — unless the
  request sends `"promote": false` (`--no-promote`), for an application that decides promotion itself and then calls
  `POST /promote`. The completed job says which: `promoted`, and `keptInStagingReason` when it stayed in staging (the
  quality gate, the gate policy, production as good or better, a post-train hook, or `"promote": false`). The job
  reads `Completed` only after that decision, so production is in place by the time a poller sees it
- `DELETE /jobs/{id}` (admin) cancels a job. A queued job is cancelled at once (`200`, status `Cancelled`); a running
  one answers `202` with `cancelRequestedAt` and stops at its next safe point — inside the fit it is running, for a
  trainer search and for a deep-learning fit alike — then reads `Cancelled`. Production is not changed; an experiment the
  job had begun stays in staging as a failed one, with the trials it had finished. A job that has finished training and is deciding its promotion
  answers `409` and completes; a job that already ended is answered as it stands. The data a cancelled job read stays
  protected from `DELETE /datasets/{id}` until the job has actually stopped. A job asked to stop when the server
  stopped reads `Cancelled` after a restart
- The completed job's `warnings` are the warnings `mloop train` prints and reports as `--json` warning events:
  about the data and the run (a row-number column, a column that alone or with one other nearly is the label, classes that differ only in letter case, many rows that are copies of others or nearly so, text the model cannot read, a class too small), then the
  performance diagnostics — a held-out score near-perfect on 500 rows or more (check for a leaked column), an
  accuracy that hides one class; an empty list when there are none
- **Request limit per caller**: each caller — the subject of its token (`mloop token --subject <name>`) — may make
  600 requests a minute; past that it gets `429` with `Retry-After` until the minute turns, while other callers go
  on. Services behind one address keep their own allowance; `/health` probes are not counted. Set it with
  `Serve:RateLimit:PermitsPerMinute` in `appsettings.json` or the environment (`Serve__RateLimit__PermitsPerMinute=3000`),
  `0` for no limit. (Before 0.46 the limit was per address — `IpRateLimiting`, 60 predictions a minute; that
  setting is no longer read and the server says so at startup.)
- **Training data over HTTP** (`POST /datasets`, admin): a client that trains through the server does not have to share its
  disk. The request body is the file itself — `curl -X POST --data-binary @train.csv -H "Authorization: Bearer $MLOOP_TOKEN"
  "http://localhost:5000/datasets?fileName=train.csv"` for a table (csv, tsv, xlsx, parquet, jsonl …), a `.zip` for a
  directory dataset (class subfolders of images, or a COCO annotations file with its images). It is kept under the
  project's `datasets/uploads/<id>/` and the answer's `dataFile` is the path `POST /train` takes as `dataFile` and `POST /evaluate` as `testDataPath` (`201`, and `Location`). The
  upload and the training request are two calls on purpose: the same data trains several experiments, and a retry repeats
  only the call that failed. Add `&task=image-classification` (any task) and the layout is checked on arrival, with the
  reason `POST /train` would give. What the server will not put on its disk is refused with nothing left behind (`400`): an
  entry that leaves the folder (absolute path, drive, `..`, backslash), a link, a file no dataset holds (images, `.json`,
  `.txt`, `.names`, `.yaml`, `.csv`, `.tsv`), a name that is not a plain file name. Limits (`413`), in `appsettings.json`
  or the environment: `Serve:Datasets:MaxUploadBytes` (2 GiB), `MaxExpandedBytes` (8 GiB, counted as a zip unpacks —
  its declared sizes are the sender's word), `MaxEntries` (100,000), and `MaxTotalBytes` (32 GiB — what the stored uploads add up to; an upload that would pass it is refused with the room that is left, and `DELETE /datasets/{id}` or the retention below frees some; it is a ceiling judged as each upload begins, not a quota between uploads in flight at once). `DELETE /datasets/{id}` refuses (`409`) while a queued or
  running job trains on the upload. Uploads are kept until deleted, unless `Serve:Datasets:RetentionDays` is set: then the server removes, once a day, the uploads older than that many days (by the time in their id; never one a queued or running job reads).
- **Errors are JSON**: every refusal (`4xx`) and failure (`5xx`) has a JSON body, also for a path that does not exist (`404`), a
  method (`405`) or content type (`415`) the endpoint does not take, a body that is not JSON (`400`, with the line and position), and
  a field the endpoint does not have (`400`, naming it: a misspelt field is refused, not ignored). The reason is always in `error`
- Swagger/OpenAPI documentation at `/swagger`
- Single and batch predictions
- JSON request/response format
- CORS enabled for web clients

### `mloop token`

Every endpoint of the served API except `/health` needs a bearer token, and the write endpoints
need one carrying the `admin` role. This issues one.

```bash
mloop token                                  # a caller token, 24h
mloop token --role admin --subject ci        # for promote/train/evaluate
mloop token --expires-hours 1                # short-lived
export MLOOP_TOKEN=$(mloop token -q)         # just the token, for scripts
```

| Option | Short | Description |
|--------|-------|-------------|
| `--role` | `-r` | Role claim — use `admin` for the write endpoints |
| `--subject` | `-s` | Subject (`sub`) claim identifying the caller |
| `--expires-hours` | | Token lifetime in hours |
| `--key` | | Override signing key (must match the server's `Jwt:Key`, ≥32 chars) |
| `--quiet` | `-q` | Print only the raw token |

```
JWT issued (subject=ci, role=admin, expires in 24h)

eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJjaSIsInJvbGUiOiJhZG1pbiIsIm5iZiI6...

Use it as a bearer token:
  curl -H "Authorization: Bearer <token>" http://localhost:5000/info
  export MLOOP_TOKEN=$(mloop token -q)   # for clients reading MLOOP_TOKEN
```

The signing key must be the one the server uses. In development that is the default key, so a
token issued here works against a locally started `mloop serve` with no further setup. The default
key is public, so the server accepts it on localhost only: bound to any other address
(`--host 0.0.0.0`, a port-only setting such as `ASPNETCORE_HTTP_PORTS`) it refuses to start until
`Jwt:Key` is set. Where `Jwt:Key` is set — any such address, and production — pass the same value
with `--key` or the server will reject the token it did not sign.

---

### `mloop compare`

Puts experiments side by side — every metric they recorded, plus the configuration that produced
them — and says which one wins on the metric the training actually optimized. A `Validated` row gives
each experiment's score on its training rows with its standard error (`r_squared 0.4316 ± 0.102`; `-` for an experiment
recorded before it existed): a difference between two experiments smaller than that spread is one a held-out split cannot tell from
the split, and `compare --json` carries it as `validated` per experiment.

```bash
mloop compare exp-001 exp-002      # two named experiments
mloop compare --name churn --best 3  # the top three for a model
mloop compare --name churn --metric rmse   # ranked by a metric you choose
```

| Argument / Option | Short | Description |
|-------------------|-------|-------------|
| `experiments` | | Experiment IDs to compare (e.g. `exp-001 exp-002`) |
| `--name` | `-n` | Model name (required when comparing all experiments) |
| `--best` | `-b` | Compare the top N experiments by metric (default: all completed) |
| `--metric` | `-m` | Sort by a specific metric (default: the metric the experiments optimized) |
| `--metrics-file` | | Rank and select from a JSON file of supplied metrics, with no local project |
| `--json` | | Output the result as JSON |

```
── Experiment Comparison ───────────────────────────────────────────────────────

╭────────────────────────┬─────────────────────────┬─────────────────────────╮
│ Metric                 │         exp-001         │         exp-002         │
│                        │      (Production)       │                         │
├────────────────────────┼─────────────────────────┼─────────────────────────┤
│ Model                  │         default         │         default         │
│ Task                   │       regression        │       regression        │
│ Status                 │        Completed        │        Completed        │
│ Timestamp              │ 2026-09-20 12:11 +09:00 │ 2026-09-20 12:12 +09:00 │
│ Label Column           │          Label          │          Label          │
│                        │                         │                         │
│ mae                    │         1.4643          │         1.4643          │
│ r_squared              │         0.9564          │         0.9564          │
│ rmse                   │         1.8352          │         1.8352          │
╰────────────────────────┴─────────────────────────┴─────────────────────────╯

Compared 2 experiments
Best experiment exp-001 is already in production (r_squared: 0.9564)
```

Which direction counts as better comes from the metric, not from the order of the columns — a
lower `rmse` wins and a higher `r_squared` wins, and the closing line names the metric it decided
on.

**`--metrics-file`** is for callers that hold the metrics themselves — a distributed run, or a
system of record outside this project. It ranks what it is given and reports the winner without
reading `.mloop/` at all, which is why it pairs with `--json`. The file is an array of candidates, each with an
`id` and its `metrics` (a candidate missing a metric the others have is ranked on the metrics they share):

```json
[{"id": "a", "metrics": {"macro_accuracy": 0.40, "entity_f1": 0.20}},
 {"id": "b", "metrics": {"macro_accuracy": 0.50}}]
```

```bash
mloop compare --metrics-file candidates.json --json     # → {"metric": "macro_accuracy", "best": "b", "ranking": [...], ...}
```

With `--json`, what could not be ranked is in `excluded` with its `reason`, and the exit code stays 0: an experiment that does not
exist (`not-found`) or one that has no value for the metric (`metric-missing`). When nothing could be ranked, `best` is `null`.
`GET /compare` compares exactly two, so it has no answer without one of them: an experiment that does not exist is a 404.

---

### `mloop logs`

What the served and local models have actually been predicting. Entries are written by
`mloop predict --log` and by the API.

```bash
mloop logs                          # most recent entries
mloop logs --limit 3                # fewer
mloop logs --from 2026-09-01 --to 2026-09-20
mloop logs --json
```

| Option | Short | Description |
|--------|-------|-------------|
| `--limit` | `-l` | Maximum number of entries to show |
| `--from` | | Start date filter (`yyyy-MM-dd`) |
| `--to` | | End date filter (`yyyy-MM-dd`) |
| `--json` | | Output in JSON format |

```
── Prediction Logs ─────────────────────────────────────────────────────────────

╭──────────────────┬─────────────┬─────────┬────────────┬─────────────┬────────╮
│ ID               │ Timestamp   │ Model   │ Experiment │ Input       │ Output │
│                  │ (+09:00)    │         │            │ (summary)   │        │
├──────────────────┼─────────────┼─────────┼────────────┼─────────────┼────────┤
│ 2869808376524814 │ 2026-10-21  │ default │ exp-001    │ x1=0.899    │ yes    │
│                  │ 21:45:51    │         │            │ (+1 more)   │        │
│ 8dc968cd6ec741b0 │ 2026-10-21  │ default │ exp-001    │ x1=0.846    │ yes    │
│                  │ 21:45:51    │         │            │ (+1 more)   │        │
╰──────────────────┴─────────────┴─────────┴────────────┴─────────────┴────────╯

Showing 2 entries
```

The ID column is the prediction's id — what `mloop feedback add --prediction-id` takes.

The timestamps are in your own zone, named once in the column heading rather than repeated on
every row. With nothing logged yet the command says so and exits 0:

```
No prediction logs found.
Use mloop predict --log to log predictions.
```

#### Retention — `mloop logs prune`

Logs and feedback are kept until something removes them. A service that logs every prediction should set a period
in `mloop.yaml`:

```yaml
retention:
  days: 30      # today (UTC) and the 30 days before it are kept
```

`mloop serve` then removes older days when it starts and once a day while it runs, and `mloop logs prune` does the
same on demand (for a schedule of your own, or a project that is not served):

```bash
mloop logs prune --dry-run          # what retention.days would remove
mloop logs prune --days 14          # a period of its own
mloop logs prune --json
```

Both stores are written one file per model per UTC day, so whole days leave and nothing is rewritten; files whose
name is not a day are left alone. Logs and feedback share the period, since a retraining set joins them — and
feedback is matched to its logged prediction, so the period is also how late feedback can arrive. Without `retention:` (or with `days` below 1, which `mloop validate` reports) nothing is removed.

Retention reaches only those two stores (`.mloop/logs/` and `.mloop/feedback/`). The experiments under `models/` — each run's metrics, `report.md`, data fingerprint, the promotion history (`mloop promote --history`) and the drift profile — are never removed by it, so keeping a record of how a model was trained, judged and promoted does not depend on this setting. If a deployment must keep its prediction logs for a fixed period, leave `retention:` unset or set `days` to at least that period.

Two things this setting does not decide for you. A removed day-file is deleted the way the file system deletes any
file (`File.Delete`); nothing is overwritten first, so where the logs must be erased beyond recovery, that is the
storage's job (an encrypted volume, a wiping tool), not this one. And the logs hold what each answer was made from
(each input row's values as given; a picture sent to `serve`
by its SHA-256, not its content): when those inputs include personal data that the deployment no longer needs, a period is how it is removed —
and when the deployment relies on these files as its record for an oversight or record-keeping duty of its own, the
period has to cover what that duty requires, and keeping such data apart from other records is the operator's to
arrange. MLoop cannot tell which of these applies; the default (no `retention:`) keeps everything.

---

### `mloop feedback`

Once the actual value of a logged prediction is known, record it. Feedback is what `mloop feedback
metrics` and `mloop trigger check` measure the model with, and what a retraining dataset is built from.

```bash
mloop feedback add --prediction-id 2869808376524814 --actual-value no --source reviewer-llm -w 4   # the actual value, where it came from, its weight
mloop feedback add --from-file labels.csv                                                           # many predictions at once, from a table
mloop feedback list [--name <model>] [--limit N] [--json]            # 20 entries unless --limit says more
mloop feedback metrics [--name <model>] [--experiment <id|all>] [--json]   # of the production experiment's answers unless told otherwise
```

| Option (`add`) | Short | Description |
|--------|-------|-------------|
| `--prediction-id` | | The prediction's id (the ID column of `mloop logs`) |
| `--actual-value` | | The actual value |
| `--source` | | Where the value came from — free text (`human`, `reviewer-llm`, …) |
| `--weight` | `-w` | How much the row counts in training and evaluation built from feedback: for a row reviewed with probability *p*, 1/*p*. Default 1; finite and not negative |
| `--from-file` | | A table (CSV, TSV, a workbook, …) with one row per prediction instead of `--prediction-id` / `--actual-value` (the two are not mixed) |
| `--id-column` · `--actual-column` | | With `--from-file`: the columns holding the prediction id and the actual value. Default `prediction_id` and `actual` |
| `--source-column` · `--weight-column` | | With `--from-file`: the columns holding each row's source and weight. Default `source` and `weight`, read when the file has them |

#### Feedback from a file

A reviewer rarely hands back one id at a time. Write a table with the prediction's id and the actual value in named
columns — the ids are what `predict --log --json` and `POST /predict` return as `predictionId` (and the ID column of `mloop logs`):

```csv
prediction_id,actual,source,weight
5b2bb66e9016461a,yes,human,
f530d218bd8447c7,no,reviewer-llm,4
```

```bash
mloop predict datasets/new.csv --log --json > answers.json       # the answers, each with its predictionId
jq -r '.predictions[].predictionId' answers.json                    # the ids, in the order of the rows of datasets/new.csv
                                                                    # Windows PowerShell, without jq: (Get-Content answers.json -Raw | ConvertFrom-Json).predictions.predictionId
mloop feedback add --from-file labels.csv                           # once the actual values are known
```

The columns are named, never guessed: a file whose columns are called something else says which it found, and
`--id-column` / `--actual-column` name them. `--source` and `--weight` on the command line fill the rows whose cells are
empty. A row that cannot be recorded — an id no log carries, an empty value, a weight that is not a number or is negative — is listed
by its row number (counted from 1 under the header) and the others are recorded; the command then exits 1, so a script
notices. `--json` lists every rejected row. A prediction named by more than one row stands as its last row (and the command says
so). Keep the id column as text in a spreadsheet: an id made only of digits, or one like `1e5…`, is turned into a number by a
spreadsheet and no longer matches.

Recording feedback again for the same prediction corrects it — the latest entry stands. When any entry
carries a weight, `feedback metrics` counts each prediction by its weight (`Accuracy (weighted)`, `weighted`
in `--json`): when some answers are checked more often than others, counting the checked rows alike misstates the
model's accuracy.

#### A regression's interval, checked against what happened

A regression answer states an interval around its value (`scoreLowerBound` · `scoreUpperBound` at the level the band was
fitted to, 90 % by default). Whether that level holds is only known once actual values come back, so each logged prediction
keeps the interval it stated (`interval` in `mloop logs --json`), and `feedback metrics` reads the predictions that stated
one as **interval coverage** instead of an accuracy:

```text
Accuracy:                N/A (a value answer is judged by its interval, below)
Interval coverage:       55.8% of the 90% the intervals stated (240 rows)
                         Below the stated level: even the best case of this share, 62.0% (95 % interval), is under 90% — the
                         intervals are narrower than they say.
```

`intervalCoverage` in `--json` carries `nominal` (the stated level), `observed` (the share inside, bounds included), `n`
(rows judged), `effectiveN` (what the share is worth as evidence when feedback carries weights) and `unjudged` (feedback
of the same model that was answered without an interval — logged before intervals were kept, or by a model that states none
— or with an actual value that is not a number). A share a little under the level on a few rows is not a finding; the
"below the stated level" line appears only when the best case of the share is below it. The value-match `accuracy` is `null`
for these predictions: two numbers are never equal, so it said `0 %` for every regression.

A model whose task answers a value but states **no** interval — sentence similarity — has no accuracy either: `feedback metrics`
prints `Accuracy: N/A (this model answers a value and its predictions stated no interval …)`, `accuracy` is `null`, `feedback list`
shows `no interval` in the Match column, and `trigger check` reports `Accuracy does not apply` instead of asking for retraining.
Its feedback is kept (it counts in `totalFeedback` and in the retraining sets); to judge the model on it, run `mloop evaluate` on rows
whose true value you know.

`feedback metrics` reads the answers of the experiment in production — the same answers `trigger check` judges — and says so on a `Scope:` line with how much feedback on other experiments it left out: after a promotion the replaced model's feedback is not the new model's accuracy, and a table that mixed them could call a healthy model's intervals too narrow. `--experiment <id>` reads another experiment's answers and `--experiment all` every one (`experimentId` is `null` in `--json` then); with nothing promoted the metrics are of every answer, as before.

A value model's feedback does have a distance from the truth, whether or not its answers stated an interval: `feedback metrics` prints
`Error, RMSE` — the root mean squared difference between answer and actual value on the production experiment's answers — next to the RMSE
that experiment made on the rows it held out at training (`2.64× the 1.845 it made on its held-out rows`), in red once the rise is established
(the 95% lower end at 1.25× or more, the `error_rise` retraining condition), and `--json` carries `valueError` (`rmse`, `meanSquaredError`, `n`,
`effectiveN`, `heldOutRmse`, `ratio`, `experimentId`; `heldOutRmse` and `ratio` are `null` for a model that recorded no RMSE, a ranking model).

Coverage is a check on the model, not a gate: nothing is promoted or refused by it. `mloop trigger check` reads it as a
retraining condition (`interval_coverage` — below the stated level less 5 points, established on at least 30 rows, as an
accuracy drop is) and, for feedback that has no accuracy, says why its accuracy row shows `-`. When it stays well under the stated level
on rows from the same distribution the band is too narrow for the model as it runs; when it falls only on a slice of rows, the
inputs moved (`mloop drift`).

---

### `mloop sample`

`mloop sample create --name <model>` turns the logged predictions and their feedback into a training file:

```bash
mloop sample create --name default --rows 1000 --strategy feedback-priority -o feedback.csv
mloop train --data datasets/train.csv feedback.csv --weight weight   # the original rows count 1
```

```
x1,x2,churn,weight
0.846,0.383,yes,1
0.899,0.925,no,4
0.373,0.749,,1
```

- The logged inputs are the features, and the actual value is written under the **model's label column** (from its
  production experiment, else `label:` in `mloop.yaml`). A row without feedback has an empty label, and training drops it.
- The model's own answer and the feedback source are **not** written. Every column in the file is a feature to the
  next training, and a model given its own previous answer learns to copy it.
- A weight column is written when the model trains weighted (its own column name), or when any feedback carries a
  weight (`weight`, or `feedback_weight` if an input already has that name). Train with `--weight <column>`.
- `train --data a.csv b.csv` merges the files. A file without the weight column counts its rows 1, so the original
  training data and weighted feedback merge without editing either file.
- Strategies: `random` (default), `recent`, `feedback-priority` (rows with feedback first), `stratified` (by the
  model's answer), `low-confidence` (the least confident answers — the rows most worth labeling next).
- Over HTTP (`mloop serve`): `POST /samples` `{"name": "default", "rows": 1000, "strategy": "feedback-priority"}` writes
  the same file and answers with its `path`, `labeledCount` and `weightColumn`; `POST /train` takes it in
  `additionalDataFiles`, merged after `dataFile` the same way. A job prepares its data as `mloop train` does — rows
  without a label dropped, `maxRows` applied, a classification on one class refused, `balance` (as `--balance`)
  balancing the train part after the test part is split off — and a request without `timeLimitSeconds` or
  `testSplit` leaves them to `mloop.yaml`; with no time limit in either, the budget is estimated from the data, as
  `mloop train` estimates it (no trial limit, a table). A `balance` the run cannot honour (not `auto`/`none`/a ratio, a task that
  is not classification, a weight column) is refused with 400 before a job exists.
- `mloop sample create --from <file>` samples a plain data file instead (`random`, `head`, `stratified --label <col>`) — a
  relative path is the project's, as for every command, and the current directory's outside a project. A CSV is
  streamed, so memory follows the sample, not the file (a 100,000-row sample of a 2-million-row CSV ≈ 150 MB); the
  sampled rows keep their file order, and `stratified` gives every class at least one row when the sample has room.
  The text is written composed (NFC): Hangul typed as jamo comes out as syllables, the same text every command reads.
  A file in another format (TSV, JSON — `--records` names the array of rows —, Excel, Parquet) is read as the table it holds
  and the sample is written as CSV, named `<file>_sampled.csv` when no `--output` is given.
  `mloop sample stats --name <model>` reports how many logged predictions have feedback.
- `--json` on `sample create`, `feedback add` and `init` prints one document on stdout (the narration goes to stderr); a failure is `{"error": …}` with exit 1.

---

### `mloop drift`

How far the production model's recent inputs — and its answers — have moved from the data it was
trained on. Training records each feature's distribution beside the model (`drift-profile.json` —
numeric columns by decile, categorical ones by their most common values, missing values apart), and,
for a classifier or a regressor, the distribution of the model's own answers over the same rows
(the predicted class, or the predicted value by decile). This compares the production model's own
logged predictions with both, by the population stability index (PSI). Nothing runs in the
background — it is computed when you ask. A free-text column is profiled through two descriptors,
reported as two more columns: `<column> (length)` (characters, by decile) and `<column> (unseen words)`
(the share of each value's words that training never saw — none, up to 10 %, 25 %, 50 %, 75 %, more).
The second is the one that moves when the text is about something new; it is measured against
training rows the vocabulary was not built from, so ordinary new text reads as stable. In a simulation of 300-row windows against 5,000 training rows, a window in which one word in ten is new read as moderate drift or worse every time, and one in twenty most of the time (less when the vocabulary is far larger than the training text), while windows with nothing changed almost never did. Words are runs
of letters and digits; Chinese, Japanese and Thai characters count one by one. A text task (text classification, sentence similarity, NER, question answering) reads its text columns and nothing else, so only those are profiled — a number in its training table, such as a question-answering table's answer position, is not an input and is never compared.

```bash
mloop drift                         # the most recent 5,000 logged predictions
mloop drift --rows 1000
mloop drift --slice-by site         # also per value of an input column
mloop drift --json
```

| Option | Short | Description |
|--------|-------|-------------|
| `--name` | `-n` | Model name |
| `--rows` | | How many of the most recent logged predictions to compare (at least 300) |
| `--slice-by` | | Report drift per value of this input column (values with 300+ predictions) |
| `--json` | | Output in JSON format |

```
   Input drift — default (exp-001, 400 predictions)
╭────────┬───────┬─────────────┬─────────────────────╮
│ Column │   PSI │    Level    │ Most moved          │
├────────┼───────┼─────────────┼─────────────────────┤
│ x      │ 0.781 │ significant │ > 13.629: 10% → 45% │
│ color  │ 0.200 │  moderate   │ red: 34% → 54%      │
│ flag   │ 0.001 │   stable    │ true: 54% → 52%     │
╰────────┴───────┴─────────────┴─────────────────────╯
                          By site
╭───────┬──────┬─────────┬─────────────┬───────────────────╮
│ Value │ Rows │ Max PSI │    Level    │ Most moved column │
├───────┼──────┼─────────┼─────────────┼───────────────────┤
│ A     │  300 │   4.745 │ significant │ x                 │
│ B     │  300 │   0.046 │   stable    │ x                 │
╰───────┴──────┴─────────┴─────────────┴───────────────────╯
Answers (default's own predictions): PSI 0.205 moderate — yes: 24% → 45%
PSI under 0.1 is stable, 0.1–0.25 moderate, 0.25+ significant.
```

**A column that only counts up is not drift.** A row counter, an id or a time rises through the training file, so every later window lies past its training range and its PSI is large however ordinary the window is. Training notes a numeric column that rose through the whole file in file order (at least 20 steps up over at least 100 rows) as a `trend` in `drift-profile.json`; `mloop drift` still lists it, with `trend` in the level cell and its PSI, but leaves it out of the overall level, the largest PSI, the past-the-range count and the retraining trigger (`--json`: `trend: true` on that column). The file's order is what shows it, so a shuffled training file shows no trend, and a model trained before this keeps the profile it had — retrain to get the marking.

Those thresholds are the reading for large samples, so the level is also read against what chance alone gives. A window of 300
rows against a profile of thousands, with nothing changed, has a PSI of about 0.03 in each column, and a bin that expects a handful of
rows (the missing values') can read 0.1 alone when a window holds none of them; across fifty columns that put one such window in five over
0.1, and across a thousand nearly every one. A column's level therefore needs its PSI over the larger of the usual threshold and the PSI that
a window of this size would stay under in about 95 % of windows across all the profile's columns (`noDriftBound` in `--json`, which grows with the
width of the table and shrinks with the window; the profile is a sample too, so in practice 2–10 % of unchanged windows still read moderate - about 10 % for two hundred columns against a profile of 5,000 rows), and the window's shares are counted with half a row more in every bin - the training profile's too, since a bin that held two or three training rows (2 % missing values over 150 rows) is not a share to compare against exactly. A move of half a standard
deviation in a column is still caught in every window of 300 rows; a move of 0.3 standard deviations is caught in six windows of ten rather than seven. The wider bound is the price of a wider table: a small move spread over many columns is caught less often as the table grows - twenty columns each moved by a fifth of a standard deviation read moderate in about 98 % of windows across fifty columns, 88 % across two hundred and 66 % across a thousand (a window of 300 rows, a profile of 5,000), while one column moved by half a standard deviation is caught in 99 % or more at all three widths; a table with a mix of numeric and categorical columns reads the same way (about 5–10 % of unchanged windows moderate). PSI compares how many values fall in each tenth of the training values, so it sees a column's centre or spread move and is nearly blind to a few extreme values: one column whose spread grows by half is caught in every window of 300 or 1,000 rows, by a quarter in about one window in three (300 rows; a PSI of 0.06 is under the 0.1 line, and a larger window does not help - one in five at 1,000), and with a tenth of its values thrown out to three times the spread (the values past the training range are counted in end bins) in about half; one in twenty is not seen. With a window of 1,000 rows none of a thousand unchanged windows read moderate (against about one in ten at 300). A training profile of fewer than 150 rows is itself a noisy sample: the answer then says that a "moderate" reading weighs little.

A larger window does not make the reading more sensitive: the PSI measures how far a distribution moved, not whether the move is real, so a move of 0.5 standard deviations in a column reads moderate or worse in every window from 300 to 5,000 rows, while a move of 0.2 in each of twenty columns, which a window of 300 rows can read as moderate through chance alone, stays stable from 1,000 rows up.

**Categorical columns.** A categorical column keeps its twenty commonest training values by name and counts every other value in one "other" bin, so what the PSI sees is a change in those shares. A value training never saw is read when it is a share of the column's values: with ten values and a new one in 5 % of the rows it read moderate or worse in every window of 300 and of 1,000 rows, at 1 % in about one window in four at 300 and almost never at 1,000. A value that grows from 0.5 % to 5 % is read in about three windows in four; one that falls from 10 % to 5 % is read in about one window in ten at 300 rows and not at 1,000. **A column with more than twenty distinct values is blind to new values**: with two hundred, new values in 5 % of the rows moved nothing (0 of 600 windows), because they fall in the "other" bin, whose share does not change. `mloop analyze profile` reports the approximate number of distinct values of each column.

**Values past the training range.** The PSI is nearly blind to a few extreme values, so `drift` also counts, for every numeric column, the window's values below the training minimum and above the training maximum, and says how likely that many would be if nothing had changed. For values drawn independently from one distribution the chance that at least `k` of `m` new values lie beyond the largest of `n` training values is exactly `C(m, k) / C(n + m, k)` (the `k` largest of the pooled values must all be the window's), whatever the distribution; ties make it larger. A column is reported when that chance, shared over both sides of every numeric column, is under 5 % - with nothing changed some column of the window was named in at most one window in a hundred at 200 columns (a profile of 5,000 rows; windows of 300 and 1,000 rows) and in about one in twenty at a thousand columns - the level it is set to - and a fifth of the cells empty changes nothing (empty cells are left out of both counts). The table prints a sentence under it, `--json` carries `range` on every column (`below`, `above`, `windowValues`, `referenceValues`, `p`, `notable`) and the names in `rangeNotable`, and the answer of `GET /drift` has the same fields. It is read apart from the PSI: it never changes a level, and the retraining trigger does not read it. What it finds that the PSI does not: with a tenth of one column's values drawn three times as far out it names the column in every window of 1,000 rows (the PSI reads it moderate in about half) and in two of three windows of 300; with a twentieth, in three of four windows of 1,000 (the PSI in none) and one of five at 300. What it does not see: anything inside the range - a centre that moves, a changed share of zeros - which is the PSI's to read; and it needs a window that is a good share of the training rows (a few hundred values against thousands) to find a small share of strays. A column with values tied at its maximum counts only the values past it. The chance assumes independent rows, as every number `drift` gives does: when rows arrive in blocks that share a cause (one machine, one shift), a block that sits high puts many values past the range for one reason. Weak blocks are survived: with blocks of 50 rows whose values share a fifth of their variance, the count named some column in 4-6 % of windows with nothing changed (300 and 1,000 rows), a window of 1,000 rows read moderate on the PSI in 83 % and a window of 300 rows always - and the retraining trigger, which reads significant, fired in 99 % of windows of 300 rows and none of 1,000; with blocks of 10 rows sharing a tenth of their variance a window of 1,000 rows read stable on everything and a third of the windows of 300 rows read moderate. Strong blocks break all of it: with blocks of 50 rows sharing half their variance the count named some column in 83-96 % of windows with nothing changed and the PSI read every one of those windows moderate or worse (significant at 300 rows). Rows logged one after another by a service are rarely that alike, but if `drift` keeps naming columns on a window you know is ordinary, suspect the order of the rows before the model. A trend leaves the range for good, which is drift.

**Answers** compares what the model said over the window with what it said over its training rows.
It is reported apart from the inputs and does not raise their level: answers that move while every
input holds still say something different — the mix of what the model is asked shifted inside the
ranges it knows, which the per-column PSI cannot see. In `--json` it is `drift.prediction` (the
same fields as a column, under the name `(prediction)`), `null` for a model trained before answers
were profiled or a task whose answer is not a class or a value. The reference is the model's
answers on rows it was trained on, so a model that memorized them reads slightly sharper there than
on new traffic.

**Most moved** is the bin whose share changed most — a decile range, a category, `(other)` for
values training never saw, `(missing)`, or, for a numeric column, `< min` / `> max` when rows left the
range the model was trained on (counted apart, against the share an unchanged window gives: a new value lies past the largest of n training values with probability 1 ÷ (n + 1)). Numbers are
compared as the model reads them, in single precision. Fewer than 300 logged predictions are too few
to compare: with ten bins per column an unchanged window of n rows has a PSI of about 9 ÷ n, so a
smaller window would read chance as drift. Only predictions of the model now in production count:
an earlier model's traffic describes another model. A model
trained before profiles were recorded has none — the command says so; retrain and promote to start. A task
that records no profile at all (time series, recommendation, image tasks) is told that there is no input to profile.

The same measurement is a retraining condition: `mloop trigger check` and `GET /trigger` report
`input_drift` (met when a column's PSI is at 0.25 or more and over what chance alone gives for that window and training set - the same bound the levels are read against; the details say when it was over the threshold but within the bound) with every column's PSI under `drift` in `--json`.
`GET /drift?name=&rows=&sliceBy=` returns what `mloop drift --json` does.

---

### `mloop trigger`

Asks whether the model should be retrained, from what production has seen since it was trained.

```bash
mloop trigger check                         # the default conditions for model 'default'
mloop trigger check --name churn --accuracy 0.8 --feedback 50
mloop trigger check --json                  # shouldRetrain, recommendedAction, conditions[]
```

| Condition | Met when | Measured from |
|-----------|----------|---------------|
| `accuracy_threshold` (`AccuracyDrop`) | accuracy on feedback is established below 70% (`--accuracy`): at least 30 rows of feedback, and the 95% interval's upper end below the threshold | `mloop feedback add` / `POST /feedback` |
| `interval_coverage` (`IntervalCoverage`) | the intervals a regression model states hold established less often than they say: at least 30 rows of feedback on predictions that stated an interval, and the 95% interval's upper end for the share inside below the stated level less 5 points | the same feedback (`mloop feedback metrics` shows the share) |
| `error_rise` (`ErrorRise`) | a model that answers a value (regression, sentence similarity, recommendation) is established further from the actual values than it was from the rows it held out at training: at least 30 rows of feedback whose answer and actual value are both numbers (stated an interval or not), and the 95% interval's lower end for the feedback RMSE at 1.25 times the RMSE the production experiment recorded or more | the same feedback, against the `rmse` in the production experiment's metrics |
| `error_change` (`ErrorChange`) | the error of a model that answers a value changed for the worse while it was in production: its feedback, read in the order the answers were given, through a change detector — at least 30 rows, and the most recent change the detector found was upward (a later change for the better clears it) | the same feedback, each row's squared error read on the scale of the production experiment's held-out RMSE |
| `feedback_count` (`FeedbackVolume`) | ≥ 100 feedback entries (`--feedback`) | the same feedback |
| `Scheduled Retraining` (`TimeBased`) | the model is older than 30 days | the production model's training time |
| `input_drift` (`DataDrift`) | PSI ≥ 0.25 on any input column and over what chance alone gives for the window (the answers' drift is reported apart and does not count) | logged predictions against the training profile (`mloop drift`) |

`error_rise` is the condition for the answers `accuracy_threshold` cannot judge: a number is never "the same value" as the actual one, so a value answer has distance, not accuracy. It is judged like the other two, on evidence — the feedback RMSE's 95% lower end, with weighted feedback counted by its effective rows — and a held-out error is read as optimistic: on fresh rows of the same distribution public regression models measured 0.87 to 1.18 times their held-out error, which is why the ratio is 1.25 and not 1 (one run, 27 table × seed cells; a model whose error doubled was caught on 100 rows every time, one whose error rose by half about half the time). Recommendation models on generated ratings measured 0.99 to 1.02 (three runs, no false alarm), and a Korean sentence-similarity regression (KLUE-STS, credited above; the encoder route, 2,000 training pairs, two runs) 0.87 and 0.95 on other pairs of its own split — and 1.23 and 1.29 on the corpus's validation split, whose pairs are harder (R² 0.49 against 0.77): the shift a feedback sample from another source brings, which is what the condition is there to notice. It does not apply to a class or a text answer, to a ranking model (its score is not on the scale of its labels, so it records no RMSE), nor to a forecasting model — and says so instead of reading as "no problem". For a classifier the same comparison — the feedback's error rate against the held-out one — was measured on six public binary tables (17 table × seed cells, 20-second searches, one machine; the rise was made by turning correct answers wrong) and neither form of it held. Against the held-out error rate itself, it would in the end fire with nothing changed on 6 of the 17 models once enough feedback had gathered: that rate came from 150 to 4,521 held-out rows, and where it was lucky the truth reads as a rise. Against the upper end of that rate's 95% interval it stayed quiet on all 17, but caught a doubled error rate on 100 rows only 73% of the time, under the 80% set beforehand. So a classifier is judged by `accuracy_threshold`, set to what the use needs, and by `mloop evaluate --against` on labeled rows. A feedback sample drawn with unequal probabilities needs its weights (`mloop feedback add --weight-column`): weighted, the mean squared error of a sample that favours large answers stayed within 3.3% of the whole pool in all 27 cells; unweighted, the median of 12 of those cells read 17% too high.

`error_change` reads the same error as a sequence. `error_rise` compares the feedback with training time, so it sees a gap that was there from the first answer but needs many rows after a change before the interval clears the ratio; a change detector sees the change itself and cannot see a gap that never changed. The two stand side by side. The detector is ADWIN2 (Bifet and Gavaldà, 2007; δ = 0.002, five buckets per capacity) over rows weighted by their feedback weight: each row is its squared error over nine times the held-out MSE, capped at 1, and the condition is met when at least 30 rows were read and the most recent change found was upward. Rows are ordered by when the answer was given — the time of its prediction log line, which feedback records since this version — not by when the label arrived; answers given at one instant (a file scored in one run) are ordered by a SHA-256 of their prediction ids, so a file sorted by anything related to the error does not read as a change. Feedback recorded before entries carried that time is left out, and the details count it. Measured on constructed streams over five public regression tables (25 table × seed cells, 30 labelled rows a day, the change from day 21): an abrupt change was found in 25 of 25 cells in a median of 2 days, where `error_rise` found 23 in 9; a ramp in 25 in 18 days (`error_rise` 15 in 33); a staircase in 25 in 17 (`error_rise` 16 in 30). Unchanged streams did not meet it — 0 of 25 over 50,000 rows each, 0 of 200 under labelling that favours large errors with its weights recorded — and labelling that changed partway, weights recorded, did not read as a change (0 of 25 in four ways of changing it). What it cannot see: **labelling that favours some answers without recording the weights that say so** (20 of 25 such streams read as a change) · **a kind of answer that stops being labelled at all** (22 of 25 — no weight can say a row was never drawn) · **a very thin weighted sample** (labelling one correct-looking answer in fifty with weight 50: a real change found in 2 of 25, `error_rise` 13). It applies where `error_rise` does, a value answer with a recorded held-out RMSE; a class answer's stream was never measured, and it shows `– n/a` there.

A condition about something the model does not do — accuracy of a model that answers a value, interval coverage or error of one that answers a class — shows `– n/a` in the status column and `applies: false` in `--json` and `GET /trigger`, not `✗ NOT MET`: nothing is wrong, nothing is being checked. A model with no feedback yet still applies; it is waiting for data. A forecasting model is the exception that proves it: a forecast is the horizon after the training series, it is not logged and carries no prediction id, so no feedback can name one (a trained forecasting model, checked: the prediction log stays empty and `feedback add` finds nothing to attach to) — all five feedback conditions show `– n/a` for it, and a forecast is judged with `mloop evaluate` on the series that followed. Giving forecasts ids would not by itself make `error_rise` fit them. It was read, as it reads feedback, on generated series of 2,000 points whose continuation came from the same generator, so that nothing had changed: on random walks forecast 30 or 100 points ahead it fired on 19% to 35% of the series (100 series at each horizon), whether the training-time error it compared with was the held-out one or one pooled over refits at earlier origins; on series with a season, a trend or a constant level it fired on 2% or fewer. And one version of a forecaster is answered by only `horizon` actual values, so with a horizon under 30 — the 10 that `mloop init` writes included — it never has the 30 rows the condition needs.

An accuracy drop is judged on evidence, not on the point estimate: with weighted feedback the count is the
effective number of rows (`effectiveSampleSize` in `mloop feedback metrics --json`), and the details say which
case holds — too few to judge, below on its face but not established, or below. Feedback is often reported
mostly for wrong answers; the minimum keeps a handful of them from reading as a collapse. The accuracy is the
production experiment's own: feedback names the experiment that answered (`experimentId`), so after a promotion
the replaced model's errors — or a shadow candidate's (`predict --experiment`) — are not counted against it.

Any condition met recommends retraining. A condition that could not be measured — no feedback yet, fewer
than 300 logged predictions — is not met and shows `-` (`currentValue: null` in `--json`): an accuracy
nobody measured is not 0%. `GET /trigger?name=` answers the same evaluation over HTTP; both read one set of
conditions (`RetrainingDefaults`).

### `mloop retrain`

One turn of the retraining loop, then exit — the line to put into a scheduler. It reads the labeled answers that arrived since the
last turn and decides, by the rules the commands above use by hand, whether to do nothing, to go back to the model production
replaced, or to train and promote a model that is clearly better. Then it records what it did.

```bash
# cron: every morning at 6 (the scheduler is yours; mloop runs one turn and exits)
# cron runs with a short PATH: name the tool by its full path (`which mloop` tells it; a dotnet tool sits in ~/.dotnet/tools)
0 6 * * *  cd /srv/churn && $HOME/.dotnet/tools/mloop retrain >> .mloop/retrain.log 2>&1

mloop retrain                      # one turn for model 'default' (--name for another)
mloop retrain --no-search          # train with production's trainer and hyperparameters, without searching again
mloop retrain --json               # the turn's record as one JSON document
mloop retrain --history [--json]   # every turn so far, newest last
```

**What it learns from** is feedback on production's answers: serve the model (`mloop serve`, or `mloop predict --log`), and record the
true value of answers as you learn them — `mloop feedback add --prediction-id <id> --actual-value <value> --weight 1`, or many at once
with `--from-file`. **Give every label a weight**: 1 when every answer is reviewed or the reviewed ones are picked at random, 1/p for an
answer reviewed with probability p. A label without a recorded weight is still learned from, but it does not decide between two models
(nothing says how it was chosen), and a turn says so when that leaves too few rows to decide on.

A turn, in order — each step only when the one before leaves something to do:

1. **One at a time.** A second turn of the same model while one runs says so, changes nothing and exits 0.
2. **New labels.** The window is the labeled answers since the last completed turn (and those of earlier turns that were too few to
   judge, below). None new → nothing is trained (`nothing-new`); when at
   least 300 answers were logged in the window, the turn also says whether their inputs moved from the training data (`input_drift`'s rule), so
   that a scheduler's log tells you labels are what is missing.
3. **Back.** The models production held before (up to five, newest first) are set against production on the window's labeled answers —
   rows newer than either model's training — and the best of those **clearly better** comes back (`rolled-back`): the paired comparison of
   `mloop evaluate --against`, the 95% interval of the difference entirely on its side. Nothing is trained in that turn.
4. **Worse?** Production's accuracy on its own answers in the window against the accuracy it made on its held-out rows: worse when the upper
   end of its 95% interval is more than 2 points below (at least 30 effective rows). A model that answers a number: `error_rise`'s rule, its
   feedback RMSE established at 1.25 times its held-out RMSE. Not worse → production stays and nothing is trained (`kept`). Fewer than 30
   rows' worth of weighted labels cannot tell either way: the turn says so, and the next turn that has a new label reads them again with its own, so a model that
   gets a few labels a day, or a week, is still judged. The first window that finds it worse marks where the change began.
5. **Train.** The labeled answers since the change are split by their prediction id: a fixed 40% is kept out of every training, to decide
   on, before anything is trained; they are also the test rows each model is measured on, so every other labeled answer is learned from
   (a project with `split_group:` or preprocessing scripts of its own splits off a test part of the rest as `mloop train` does). Two
   models are trained on the rest, each as `mloop train --no-promote` would (the `prep:` steps, hooks and checks of `mloop.yaml` included): on those rows alone, and on the project's training file (`data.train`, or `datasets/train.csv`)
   with those rows added. The training file is the world before the change, which the change can have made wrong — the first recipe is the
   one that can follow a change, the second the one that keeps what still holds. A recipe that cannot run (the training file is gone; fewer
   than 30 rows to learn from alone) is in the record with the reason, and the turn goes on with the other. While the answers kept out
   are worth fewer than 30 rows there is nothing to decide on yet, so nothing is trained (`kept`): they add up over the next turns.
6. **Decide.** Each model against production on the rows kept out. The clearly better one, past the quality gate and the project's own
   `gate:` rules, replaces production (`promoted`, recorded in `mloop promote --history` as an automatic promotion with `via: retrain`
   and the turn's name). A running `mloop serve` answers with it from the next request. Neither clearly better → production stays.
   The change stays open while a turn finds a model ahead of production, clearly or not: the next turn trains again on more rows. Two
   turns in a row that train and find none ahead, with production no longer worse, close it.

**Exit codes.** `nothing-new`, `kept`, `promoted`, `rolled-back` and `skipped` exit 0; only a turn that could not do its work exits 1
(`failed`) — so a scheduler that mails on failure mails only then. A failure names its cause and what to do; production answers as before in
every case, and the next turn starts over (no file to delete):

| Failure | What the turn says |
|---|---|
| no model in production | train and promote the first one |
| `mloop.yaml` cannot be read | the line it names; `mloop validate` checks the file |
| neither model could be trained (a file training refuses, for one) | why, and what to fix |
| the disk is full (also when it fills during training) | free space where the project is |

**The record** is `models/<name>/retrain-turns.jsonl` in the project folder, one JSON line when a turn starts and one when it ends; a turn
that was stopped (killed, or the machine went down) has a start and no end. `--history` shows it as one that did not finish and says
whether it had changed production before it stopped; the next turn writes that down as its end (`did-not-finish`). A turn's
record holds: when it ran; what it read (`evidence`: the window, the labeled answers, production's accuracy or RMSE with its interval and the
held-out score it was set against, whether that says worse, how many labels carry a recorded weight and what they are worth as rows);
where the change began (`changeSince`); what it trained (`trained`: each recipe, its experiment, its rows and files, the weight column it
counted rows by — or why it was not trained); every comparison it made (`compared`: the two models, the rows and where they came from, the
weight column and what the rows are worth, each model's mean loss, the difference and its interval, the verdict); and the outcome and why
(`reason`). The files a turn trained and decided on are kept under `.mloop/retrain/<name>/<turn>/` — `kept-out.csv` is exactly the rows a
promotion was decided on, so `mloop evaluate <candidate> .mloop/retrain/<name>/<turn>/kept-out.csv --against <production>` repeats it
(with `--weight <column>` when its labels carry weights).
`mloop retrain --history` prints the same account, a few lines per turn; `--json` gives the record itself.

What it does not do: schedule itself, send messages, or collect labels. It keeps **table models that answer a class or a number** learning
(binary and multiclass classification, regression); for other tasks it says so and exits 1. A world that changes faster than labels
arrive, or a change smaller than the labeled rows can show, leaves production as it is — and the record says why.

### `mloop export`

`mloop export onnx` writes a trained model as an [ONNX](https://onnx.ai) graph, for a runtime that cannot load ML.NET —
a Native AOT executable, an edge agent, another language (ONNX Runtime is available for most).

```bash
mloop export onnx                      # the production model
mloop export onnx exp-004 --name churn # a named experiment
mloop export onnx --data sample.csv    # read the input columns from another file
mloop export onnx -o ./edge --json     # write elsewhere; machine-readable result
mloop export onnx --verify             # run the graph and compare it with the model
mloop export onnx --annotation prep=v2 # write opaque key=value text into the manifest (repeatable)
```

Two files land in the experiment's directory (or `--output`):

- `model.onnx` — the graph. Its inputs are the model's input columns as ML.NET reads them: numeric
  columns arrive merged into one `float32` vector (`Features`), a string column as a `string` tensor.
  Its outputs are the prediction columns with `.output` appended (`PredictedLabel.output`,
  `Score.output`, `Probability.output`).
- `model.onnx.json` — the manifest: for each input, the data columns that fill it in slot order; the `prep:` steps to apply to a row before the graph
  reads it (`prepSteps`, where a `normalize` carries the `scale` it had in training: `from` the column's smallest and largest number `to` what they became, linear between and beyond);
  the outputs; the classes and how to read the answer (`label.decision`); the experiment's metrics and
  weight column; SHA-256 of the graph and of the `model.zip` it came from; and, when you gave any with
  `--annotation key=value`, an `annotations` object of them — opaque text mloop does not read (for
  instance the version of the preprocessing that feeds the graph), at most 32 pairs, keys to 64 and values to 1,024
  characters, written in key order. They are in the file, so a hash or signature over the manifest covers them.

A text cell is read before the model sees it: each line break (`\r\n`, `\n` or `\r`) is one space, then the white space at both ends
is removed — in training, in `predict` and in `serve` alike. The graph does not hold that step: it counts the characters it is given.
When the graph has a `string` input, the manifest states the rule (`textReading`), and a host applies it to every string before it
feeds the graph; a value with a line break or a padded value gets another answer otherwise.

The graph is the trained model. A calibration (`mloop calibrate`) and a decision threshold
(`mloop threshold`) beside it are not in the graph: the manifest carries them (`calibration`,
`decisionThreshold`) and `label.decision` says how to apply them, in the order `mloop predict` does —
calibrate the probability, then compare it with the threshold (a calibrated model without one answers
at 0.5). Binary without either: `PredictedLabel` true is the second class, `Score > 0`; multiclass:
`Score` per class in `classes` order.

The model was saved without an input schema, so the export reads one from data — by default the
experiment's training file, through the same loader prediction uses. A column the model does not read
(an identifier, a weight) is not an input. An input the graph declares but no output needs — a
multiclass label — is listed under `unusedInputs`: a runtime still requires it, so feed any value. The graph declares
no other input: `inputs` and `unusedInputs` together are every name a caller feeds.
[`examples/onnx-consumer`](../examples/onnx-consumer/) answers from the two files with ONNX Runtime
and numpy alone, as `mloop predict` answers.

**`--verify`** runs the graph in ONNX Runtime on up to 1,000 rows of the data and compares every
output with the model's: `Score` and `Probability` within 1e-4, `PredictedLabel` exactly. A regression's `Score` is held to 1e-4 of the
answer's size (of the median answer where that is larger, and of 1 where both are smaller): `verification.maxRelativeDifference`. When the
model has a calibration or a threshold, it also applies `label.decision`'s rule to the graph's outputs
and compares that with `mloop predict`'s answer (`verification.layered`). A graph that disagrees is deleted and the command exits 1; the manifest keeps the comparison under
`verification`. Use it: ML.NET's converter can report success and write a wrong graph — a text
n-gram step loaded from a saved model exports counting only its longest n-grams, which answered
differently on every row. ONNX Runtime's native library is not part of MLoop; install it once with
`mloop runtime install onnxruntime` (about 152 MB download).

Of table models, binary classification, multiclass classification and regression are supported. Numeric columns
and category columns (one-hot encoded) export; **a text column does not** — ML.NET's text
featurization (`FeaturizeText`) has no ONNX form — unless the model was trained **portable**
(`--portable`, see `mloop train`), which featurizes text with steps ONNX computes exactly. A model
that is not is refused with its string columns named, and nothing partial is written. If the column
actually holds codes or categories, declare it `type: categorical` under the model's `columns:` and
retrain; otherwise retrain with `--portable`.

**An image classifier trained through an image encoder** (`--encoder`) exports as its **head**: `model.onnx` reads the
encoder's vector of a picture (`embedding`, `float32[dimension]`) and gives `Score.output`, one probability per class in
`label.classes` order — scaling, a matrix product and a softmax, written with the default ONNX operator set only
(`Mul`, `MatMul`, `Add`, `Softmax`, opset 13; float tensors, no strings), so runtimes that read nothing but that set can
run it. The encoder is not in the export. The manifest says so with `manifestVersion` 2 (every other manifest is 1) and
an `encoder` object: its id, version, the SHA-256 of its graph file and where that file is downloaded from (absent for
an encoder added from a file), its license when its definition names one, the graph's input and output names, how a
vector is taken from the output (`pooling`: `first-token` or `none`), `normalization` (`l2`), and `preprocessing` — the
resize, the crop, the channel means and deviations, the name of that arithmetic (`revision`) and the steps in words.
A reader on a device does those steps, runs the encoder's graph, and feeds the vector to `model.onnx`.

So that such a reader can check its own steps, `encoder.conformance` holds two pictures made from a rule in whole
numbers (`pixels`, with `rgbSha256` of the picture's bytes) and what each step gives for them here:
`croppedRgbSha256` — the pixels after the resize and the crop, which are whole numbers and compare exactly —
`embedding`, the vector the head reads, and `score`, the head's answer for it (float results of a runtime: close, not
bit for bit). No picture of yours is in the manifest.
[`examples/onnx-consumer/image_head.py`](../examples/onnx-consumer/image_head.py) is such a reader: Pillow, numpy and
ONNX Runtime, nothing of MLoop.

The export needs the encoder installed (the one the model was trained with — another under its id is refused) and
ONNX Runtime, and no data. **`--verify`** starts from pictures: up to 256 of a folder (`--data <folder>`; default:
the folder the model was trained on), taken evenly through it, are read through the encoder and scored by the graph,
and the answers compared with the model's own — `Score` within 1e-4 and the answering class exactly. Both sides
preprocess with MLoop's code (`verification.covers` says so); an implementation elsewhere is checked by the
conformance samples. An image classifier trained with TensorFlow has no ONNX form and is refused.

**Over HTTP.** A service that trains and promotes through `mloop serve` has no command line beside it, so the same export is a
call: `POST /train` takes `"portable": true` (as `--portable`), and `POST /experiments/{id}/export/onnx?name=<model>` (admin)
writes `model.onnx` and `model.onnx.json` into that experiment's directory — the one exporter `mloop export onnx` uses, so the
files are the same. The body may be left out; `{"data": "datasets/sample.csv", "verify": true, "annotations": {"prep": "v2"}}` names a file within the project to read
the input columns from (default: the file the experiment trained on — an upload stays until it is deleted, so an experiment
whose file is gone is refused with `"data"` named as the field to pass) and runs `--verify`'s comparison, which needs ONNX Runtime
on the server (`409` without it). For an image classifier trained through an image encoder, `"data"` names a folder of pictures
within the project for `verify` (default: the folder it trained on), the server's own encoders are used, and an encoder that is
not installed or is another is `409`. The answer carries `manifestVersion` (2 for such a head, 1 otherwise), the SHA-256 of both files' bytes, the model's, and two URLs:
`GET /experiments/{id}/export/onnx/model.onnx` and `…/model.onnx.json` return the bytes. A model that cannot be exported
(a task without an ONNX form, a text encoder, a step ONNX cannot express) is `422` with the reason, and nothing is written; a graph
that disagrees with the model under `verify` is `422` too, and the manifest keeps the comparison. A call writes beside the experiment and
nowhere else, and two calls at once for one experiment run one after the other.

---

### `mloop docker` (v0.4.0+)

Generate Docker configuration files for containerized deployment.

```bash
# Generate all Docker files
mloop docker

# Generated files:
# - Dockerfile           Multi-stage build with MLoop API
# - docker-compose.yml   Complete service configuration
# - .dockerignore        Exclude unnecessary files

# Build and run. A container serves on every address, so it needs a signing key of its own:
# without Jwt__Key the server refuses to start (the built-in key is public).
docker build -t my-ml-model .
docker run -p 5000:5000 -e Jwt__Key=<random-secret-of-32-or-more-characters> my-ml-model

# Or use docker-compose. It serves in the Production environment and requires the key:
JWT_SIGNING_KEY=<random secret, 32+ characters> docker compose up -d
```

**How the generated image is put together**: the CLI is a dotnet tool, so the build stage exists
only to acquire it, and the runtime stage copies the installed tool across. Nothing installs a .NET
distribution — the `aspnet` image already carries the runtime the tool needs. Your model artifacts,
`.mloop/` and `mloop.yaml` are copied in, so the image serves without a mounted volume; the compose
file additionally mounts `models/` read-only so a promoted model can be picked up without rebuilding.

**Models that read text through an encoder** (a column with `encoder:`) cannot load without that encoder and ONNX
Runtime. When any model under `models/` was trained that way, `mloop docker` switches both on: the Dockerfile installs
ONNX Runtime and sets `MLOOP_ENCODERS=/encoders`, the compose file mounts `~/.mloop/encoders` read-only, and the
command lists the encoders to `mloop encoder install` on the host — the image never carries the encoders themselves.
Otherwise those lines stay commented, for `POST /embed` only.

**docker-compose.yml Features**:
- Health check that issues a GET (a HEAD-only probe is answered 405 by a GET route, which reads to
  the orchestrator as a dead container even while the service is healthy). A successful probe is
  logged at Verbose, so the probes do not fill the server's log; a failing one is an error
- Volume mounts for models
- Environment variables for API configuration, including the required signing key
- Restart policy for production

### `mloop runtime`

Deep-learning tasks and ONNX verification need native libraries that are not shipped with the tool; they
are downloaded on demand into the user's profile, once per machine.

```bash
mloop runtime list                  # each runtime, its size, whether it is installed, the tasks that need it
mloop runtime list --json
mloop runtime install tf            # TensorFlow CPU — image-classification (Windows, Linux x64)
mloop runtime install torch         # libtorch CPU — object-detection, text-classification, sentence-similarity, ner, question-answering
mloop runtime install onnxruntime   # ONNX Runtime CPU — image-anomaly, `mloop embed`, `mloop export onnx --verify`
mloop runtime remove tf
```

The package downloaded is compared with the SHA-512 MLoop records for its version, and refused when it differs.

A task whose runtime is missing stops before training with the `runtime install` line to run.

### `mloop encoder`

Pretrained encoders of images and of text — graphs MLoop runs but does not train — for `mloop embed` and
`POST /embed`. They are kept outside any project, in `~/.mloop/encoders/` (or the directory `MLOOP_ENCODERS` names),
one directory per encoder with its definition and its ONNX graph (and, for a text encoder, its tokenizer model). They
are not experiments: nothing promotes, gates or retrains them.

The catalog `mloop encoder install` knows:

| Encoder | Weights | License | Vector | Preprocessing |
|---|---|---|---|---|
| `dinov2-small` | DINOv2 ViT-S/14 as ONNX (88.5 MB), one pinned revision of `onnx-community/dinov2-small` | Apache-2.0 (`facebook/dinov2-small`) | 384, the class token | shortest edge 256 (bicubic), centre crop 224, ImageNet mean/std |
| `dinov2-base` | DINOv2 ViT-B/14 as ONNX (346.6 MB), one pinned revision of `onnx-community/dinov2-base` | Apache-2.0 (`facebook/dinov2-base`) | 768, the class token | as `dinov2-small` |
| `siglip-base-224` | the image tower of SigLIP ViT-B/16 at 224 pixels as ONNX (371.8 MB), one pinned revision of `Xenova/siglip-base-patch16-224` | Apache-2.0 (`google/siglip-base-patch16-224`) | 768, the tower's pooled output (no class token) | the whole image resized to a 224 square (aspect ratio given up, no crop), mean/std 0.5 |
| `multilingual-minilm` | paraphrase-multilingual-MiniLM-L12-v2 as ONNX (470 MB) and its SentencePiece model (5 MB), one pinned revision of `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Apache-2.0 | 384, the mean of the text's tokens | text, some fifty languages (Korean, Japanese, Chinese, …), at most 128 tokens |

The product ships no weights: `install` downloads them once, refuses a file whose SHA-256 is not the pinned one, and
installs them like `add` does. Their vectors match the encoders' own processors and the same weights run from Python
(cosine 1.000 — `dinov2-small` on photographs and screenshots, transparent ones included; `dinov2-base` and
`siglip-base-224` on images wider than tall, taller than wide and square, against Pillow and ONNX Runtime run from Python;
`multilingual-minilm` against sentence-transformers on Korean, Japanese and mixed-script text, an over-long text and an
empty one).

The three image encoders are two families — DINOv2 is trained on images alone, SigLIP to match images with text — so
running the same images through `dinov2-base` and `siglip-base-224` compares representations, and `dinov2-small` with
`dinov2-base` compares sizes of one. Vectors of different encoders are not comparable with each other; `embed` answers
with the encoder's id and SHA-256 so a stored vector says which space it is in.

```bash
mloop encoder install dinov2-small                  # download a catalog encoder; its SHA-256 is checked against the pin
mloop encoder add encoder.json --model model.onnx   # install your own; records the graph's SHA-256
mloop encoder add text.json --model model.onnx --tokenizer sentencepiece.bpe.model   # a text encoder: graph and tokenizer
mloop encoder list                                  # id, version, dimension, input size, license, SHA-256
mloop encoder list --json
mloop encoder remove my-encoder
```

The definition names the graph's input and output, the vector's length, how a vector is read from the output, and
the image preprocessing the encoder was trained with:

```json
{
  "id": "my-encoder",
  "version": "1",
  "dimension": 384,
  "preprocessing": { "shortestEdge": 256, "cropSize": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225] },
  "inputName": "pixel_values",
  "outputName": "last_hidden_state",
  "pooling": "first-token"
}
```

`pooling` is `first-token` for an output of `[images, tokens, dimension]` (a vision transformer's class token) or
`none` for `[images, dimension]`. An image is resized so its shortest edge is `shortestEdge` (bicubic, computed as
Pillow computes it — the resampling most published image processors use), cropped to a `cropSize` square at the
centre, scaled to [0, 1] and normalised per channel. An encoder trained to read the whole image at a fixed size
(SigLIP) says `"resize": "square"` inside `preprocessing`: both edges become `shortestEdge` — the side of the square, which
must equal `cropSize` — and nothing is cropped (`"resize": "shortest-edge"` is the default). Adding a `sha256` to the definition makes `add` refuse a graph
with other contents. An optional `license` (an SPDX identifier, `Apache-2.0`) is shown by `encoder list`; it is information
only and not part of the encoder's identity, so it changes no vector. Encoders run on ONNX Runtime (`mloop runtime install onnxruntime`).

A vision transformer's definition that should give patch vectors — `POST /embed?patches=true`, and every `image-anomaly`
model — also says `patchSize`, the side of one patch in crop pixels (14 for DINOv2); without it a patch request, or training
an `image-anomaly` model with that encoder, is refused and names the field. (`dinov2-small` and `dinov2-base` give patch vectors; `siglip-base-224`
does not — its pooled output has no tokens.) `outputName` may be any output of the graph, an
intermediate layer's among them: add that layer's tensor to the graph's outputs, give the new name as `outputName`, and
leave `url` and `sha256` out of a definition for a graph you made (`add` records the graph's own SHA-256). The vectors are
then that layer's, and the encoder's identity in answers is the id and SHA-256 of your graph.

An encoder that is not in the catalog is added from its ONNX graph and a definition read off its image processor
(`preprocessor_config.json`) — for CLIP ViT-B/32 (MIT), the image tower exported by `Xenova/clip-vit-base-patch32`
(`onnx/vision_model.onnx`, which takes `pixel_values` and returns `image_embeds`, `[images, 512]`):

```json
{
  "id": "clip-vit-base-patch32",
  "version": "1",
  "dimension": 512,
  "license": "MIT",
  "preprocessing": { "shortestEdge": 224, "cropSize": 224, "mean": [0.48145466, 0.4578275, 0.40821073], "std": [0.26862954, 0.26130258, 0.27577711] },
  "inputName": "pixel_values",
  "outputName": "image_embeds",
  "pooling": "none"
}
```

```bash
mloop encoder add clip.json --model vision_model.onnx
mloop embed photo.png --encoder clip-vit-base-patch32 --json
```

The input and output names, and whether the output is `[images, dimension]` (`pooling: none`) or `[images, tokens, dimension]`
(`first-token`), are the graph's — `add` opens the graph and refuses one that lacks the named input or output, or whose output
has another rank or width than `pooling` and `dimension` say, naming what the graph has instead (`add` skips this, and says so,
when ONNX Runtime is not installed — `embed` finds the same at its first use). `resize` and the mean and std come from the processor's `resample` (bicubic is
what `embed` computes), `size`, `crop_size`, `image_mean` and `image_std`. Its vectors matched the same graph run with
Pillow and ONNX Runtime from Python (cosine 1.000) on the three image shapes above.

A text encoder's definition says `"kind": "text"` and how text becomes its input instead of the image preprocessing
(a definition without `kind` is of images):

```json
{
  "id": "my-text-encoder",
  "version": "1",
  "dimension": 384,
  "kind": "text",
  "text": { "maxTokens": 128, "tokenIds": "xlm-roberta", "prefix": "" },
  "inputName": "input_ids",
  "outputName": "last_hidden_state",
  "pooling": "mean-of-tokens"
}
```

The tokenizer model is a SentencePiece `.model` file; `tokenIds` says how its pieces are numbered in the encoder's
vocabulary — `xlm-roberta` is fairseq's numbering (`<s>` 0, `<pad>` 1, `</s>` 2, `<unk>` 3, every other piece one
above its SentencePiece number), which XLM-RoBERTa and the sentence encoders built on its vocabulary use. A text is
`<s>`, its pieces, `</s>`, cut at `maxTokens`; `prefix` goes before every text (an encoder trained with one, such as
`query: `). The graph takes `input_ids` and `attention_mask` — and `token_type_ids`, all zeros, when it has that
input. `pooling` is `mean-of-tokens` (the mean of the output over the text's tokens, padding left out — a sentence
encoder's pooling), `first-token` or `none`. A `tokenizerSha256` in the definition pins the tokenizer as `sha256` pins
the graph.

### `mloop embed`

```bash
mloop embed a.png b.jpg                    # one vector per image (first values shown)
mloop embed a.png b.jpg --json             # {"encoder": {id, version, sha256, dimension, normalized, preprocessor}, "vectors": [[…], …]}
mloop embed *.png --encoder my-encoder     # when more than one encoder is installed
mloop embed a.png --patches --json         # also one vector per patch: "grid" and, per image, "patches": [{crop, vectors}]
mloop embed --text "배송이 빨라서 좋았어요" --text "The delivery was fast"   # one vector per text, with a text encoder
mloop embed --text-file reviews.txt --json # texts one per line; "truncated" counts those longer than the encoder reads
```

Vectors are L2-normalised, so the cosine similarity of two is their dot product. The encoder's id, SHA-256 and
`preprocessor` (the revision of the arithmetic that turns an image into the encoder's input, e.g. `pillow/2`) come with
every answer: vectors are comparable only when all three match, so whoever keeps vectors re-embeds when one changes.
At most 64 images per call. A text encoder's answer adds `kind` (`text`) and `tokenizerSha256` to the encoder —
the tokenizer belongs to the identity as the weights do — and `truncated`: how many texts were longer than the
encoder reads (their vectors are of their beginning; `mloop embed` warns). At most 256 texts per call. Without
`--encoder`, the one installed encoder of the kind asked is used — images go to an image encoder, texts to a text
encoder.

`--patches` (`?patches=true` on `POST /embed`) adds the encoder's patch vectors from the same run — for a vision
transformer, one per patch of the centre crop (`dinov2-small`: 16 × 16 patches of 14 pixels). One vector per image
averages a small local difference away under normal variation; a vector per patch keeps it, and says where it is.
The answer has `grid` (`rows`, `columns`, `patchSize`, `cropSize`) and, per image, `crop` — the part of the image the
grid covers, in the image's own pixels (`x0`, `y0`, `x1`, `y1`) — with `vectors`, row by row: patch *(r, c)* covers
the *r*-th of `rows` equal bands of the crop's height and the *c*-th of `columns` of its width. Each patch vector is
L2-normalised. A patch grid is large (`dinov2-small`: ~1 MB of JSON per image), so at most 8 images per call. An
encoder gives patches when its definition has `patchSize`; asking one without it is a 409. The same is served as `POST /embed` (`mloop serve`): a JSON body
`{"images": ["<base64>", …]}` or image files as multipart form data, `?encoder=` to choose one. It takes the images'
contents, not paths. An image that cannot be decoded is a 400 naming its position (`index`). A missing encoder or
runtime is a 409 saying how to install it. More than 64 images (8 with patches) is a 413. Texts come as
`{"texts": ["…", …]}` (at most 256 — 413) and go to a text encoder; images and texts in one body, texts that are not
strings or `?patches=true` with texts are a 400, and an encoder of the other kind is a 409.

In a container made by `mloop docker`, embedding is opt-in. The Dockerfile has a commented
`RUN mloop runtime install onnxruntime` line, and `docker-compose.yml` has a commented `MLOOP_ENCODERS` variable and a
mount of the host's encoders. The image carries neither the runtime nor any encoder until those lines are uncommented.

### `mloop update`

```bash
mloop update --check   # is a newer version published?
mloop update           # install it
```

The update keeps the kind of installation you have:

| Installed with | The latest version is read from | `mloop update` |
|---|---|---|
| `dotnet tool install --global mloop` | nuget.org | runs `dotnet tool update --global mloop` |
| `dotnet tool install --tool-path <folder> mloop` | nuget.org | runs `dotnet tool update --tool-path <folder> mloop` |
| the single-file binary of a release | the GitHub releases | downloads this platform's binary and puts it in place of the running one |
| the `-self-contained` archive of a release | the GitHub releases | changes nothing and says where the new archive is |
| a tool manifest (`dotnet tool install mloop`) | nuget.org | changes nothing and names the command to run beside the manifest |

A downloaded binary is compared with the SHA-256 its release states before it replaces the running one. When they differ, or the release
states none, nothing is replaced and the message names both values.

It ends with a non-zero exit code when the version could not be asked for or the new one is not in place afterwards; a failed
`dotnet tool update` passes its own exit code through.

With `--json` both forms answer one document — `currentVersion`, `latestVersion`, `updateAvailable`, `install` (`dotnet-tool`,
`dotnet-tool-path`, `dotnet-local-tool`, `binary` or `self-contained`), `command` (what updates this copy) and, without `--check`, `updated`.

A project made by the earlier version needs no change. What a program that reads MLoop's answers can rely on across an update is in
[AI-AGENTS.md](AI-AGENTS.md#what-a-program-can-rely-on).

---

## Data Preprocessing

MLoop integrates with **FilePrepper** for high-performance CSV preprocessing.

### `mloop prep` — preprocessing declared in `mloop.yaml`

Steps under a model's `prep:` run on every `mloop train`, in order. `prep plan` edits the declaration (no data
changes) — the model's `prep:` lines only, each step with the options it was given; the rest of `mloop.yaml` and its
comments stay as written — and `prep run` applies it to a file so you can look at the result.

```bash
mloop prep plan --set normalize:z-score --columns age,income   # add or replace a step
mloop prep plan --set fill-missing:mean --columns income
mloop prep plan --set replace-values --columns grade --values 98,99   # codes for "unknown" become missing
mloop prep plan --set filter-rows --columns work_day --operator gte --value 2026-08-01   # only the rows from that day on
mloop prep plan --remove normalize                             # remove steps of a type
mloop prep plan --list                                         # the plan, with each step's leakage class
mloop prep run --dry-run                                       # the steps that would run
mloop prep run -i datasets/train.csv -o datasets/train_prep.csv   # --input (any table format), --output (CSV)
```

Step types: `fill-missing` (mean · median · mode · constant · forward · backward), `normalize`, `scale`,
`remove-columns`, `rename-columns`, `replace-values`, `drop-duplicates`, `extract-date`, `parse-datetime`, `filter-rows`,
`add-column`, `parse-korean-time`, `parse-excel-date`, `rolling`, `resample`, `sample`, `explode`, `split-list`,
`join-aggregate`.

`rolling` and `resample` aggregate with `method:` `mean` (default) · `min` · `max` · `sum` · `count` · `std` · `var` · `median` · `first` · `last` (`std` and `var` divide by the window's own row count, as the window is the population described; a `rolling` window not yet full holds the rows so far); `filter-rows` compares with `operator:` `gt` · `gte` · `lt` · `lte` (the value must be a number or a date written year first, `2026-08-01`; a cell that is not one is dropped) or `eq` · `neq` · `contains` · `not-contains` (`contains` ignores case). `mloop validate` checks the method and the operator before anything runs.

`replace-values` replaces whole cells of `columns`. Surveys and registers often write "unknown" as a number (`99` in a
column of grades 1 to 4), which a model reads as the largest grade; replaced by nothing, the cell is missing. With `to` it unifies
spellings. A number in `values` stands for every spelling of it: `99` also finds `99.0`, as a program that keeps whole numbers with gaps as
decimals writes it. Text is compared as the file writes it, case included, and so is a number with a leading zero (`007` is a code, not 7).
The label column is refused: leave rows with an unknown answer out with `filter-rows`.
The options of `prep plan --set` are those of the step: `--operator` and `--value` (`filter-rows`), `--value` (`fill-missing:constant`, `add-column`), `--expression`
(`add-column`), `--format` (`parse-datetime`, `parse-excel-date`), `--map old:new` (`rename-columns`), `--window` (`rolling`, `resample`), `--time-column` (`resample`),
`--count` (`sample`). A step that lacks what it needs, or an option its type does not read, is refused and nothing is written.
`prep plan --set` keeps one step of a type for the same columns (of `filter-rows` one for each operator, so a column can be held from both sides), and of `replace-values` one for each `--to`: setting `98` to missing and then `x` to `other`
leaves both. A cell has one replacement, so a value given again with another `--to` leaves the step it was in.

A column made of the label is refused too - a `rolling` window over it, which holds the row's own answer, or an `add-column` that copies it - unless
a later step removes it or makes it the label: the model would learn the answer from it, and the rows it scores later do not have one.

```yaml
prep:
  - type: replace-values      # no `to`: the cell becomes missing
    columns: [grade, stage]
    values: ["98", "99"]
  - type: replace-values
    columns: [region]
    values: [N/A, unknown]
    to: none
```

`join-aggregate` adds columns from another table of the project that has several rows for one row of the training table: a customer's orders, a
machine's readings. Its rows are aggregated by the key `on`, a column both tables have under that name, and joined to the rows of the training table:

```yaml
prep:
  - type: join-aggregate
    file: datasets/orders.csv      # a path from the project's folder, in any table format
    on: customer
    aggregates:                    # column:function[:output]; without an output, amount_mean
      - amount:sum:total
      - amount:mean
      - order_id:count:orders
```

```bash
mloop prep plan --set join-aggregate --file datasets/orders.csv --on customer --aggregates amount:sum:total,amount:mean,order_id:count:orders
```

The functions are those of `rolling`. A row whose key the other table does not have gets missing values, and 0 for a `count`; keys are
compared as they are written (`7` is not `7.0`), and training stops when no row finds its key. When the model is used the table is read again from
the project, so new orders count and rows are given with the key alone; `predict`, `evaluate` and the server say when it is no longer the
file training read, and refuse when it is not there. **Only what is known when a prediction is made belongs in the other table**: MLoop does not know
when its rows were written, and an order placed after the customer left tells the model the answer in training and is not there in use.

`explode` and `split-list` reshape list columns — a list per cell, the way a Parquet or JSON list is read. A file
holding a group per row (a query with its documents' grades and feature vectors) becomes one row per document with
one column per feature:

```yaml
prep:
  - type: explode          # one row per element; the lists of a row are paired by position
    columns: [labels, features]
  - type: split-list       # features holding [0.5, 1] becomes features.0, features.1
    column: features
```

The **Leakage** column says where a step runs. A statistic learned from the data (`normalize`, `scale`,
`fill-missing:mean`) is fitted inside training on the training rows only, when the task supports it
(`✓ fold-safe`); otherwise it is applied to the whole file before the train/test split and the evaluation
keeps a leak (`⚠ leak`). Steps run in the order they are declared: when a later step of the file reads the column (a filter, a rename, a
copy), the statistic is applied to the file before it (`⚠ leak (order)`) — declare it after that step to have it fitted inside training. Steps that learn nothing (renames, filters, date parts) run on the CSV
(`ℹ csv-stage`). `POST /train` refuses a model whose `prep:` it would have to skip.

**When the model is used**, the same steps are applied to the rows it scores, by every command and by the server: give the data as it is before
preparation, not the output of `prep run` — a prepared value looks like any other, and a `normalize` would scale it once more. A file `prep run` wrote with a scale in it is refused, by training with those steps and by a model trained with them, naming the file it was made from; it is known by its bytes (`.mloop/prepared-files.jsonl`), so one saved again by another program is not. The experiment records the steps it was trained after, so a later change of `mloop.yaml` does not
change how an earlier model reads its rows, and a fill by a statistic uses the value, a `normalize` the scale, it had in the training file. Steps that choose rows
(`filter-rows`, `sample`, `drop-duplicates`) shape what is learned and are not applied here: every row asked about is answered. A row sent to
`POST /predict` is prepared on its own, so a step that reads the other rows of a file (`rolling`, `resample`, `explode`) is left out there, with a warning in the answer; so is the `normalize` of a model trained before its scale was recorded.

You do not need `normalize` or `scale` for the model's sake: the trainer search already scales the features ahead of
its linear trainers, and its trees do not need it. Declare them when the scaled values themselves matter to you.

**Missing numbers.** An empty numeric field is read as missing — never as zero, which would be a real value inside
most columns' range. The trainer search replaces a missing number by its column's mean, fitted on the training rows
only, and for every column that had missing values in training adds an indicator feature (`<column>.missing`, 1
where the value was missing), so a model can learn from the missingness itself; the saved model, `predict`,
`serve` and the ONNX export do the same. Clustering, anomaly detection and ranking replace a missing number by the
mean. A time series refuses a gap — dropping the row would close up the time around it — and names the column:
fill it first, e.g. `mloop prep plan --set fill-missing:forward --columns <series>`. Declare `fill-missing` yourself
when another fill (median, a constant) is the one you mean.

### `mloop features`

Declares which columns are features — policy in `mloop.yaml` (`features:`), no data change. The automatic exclusions
(dates, identifiers, constants — see `mloop train`) apply on top, and a column declared `type: ignore` under `columns:` is
excluded as well.

```bash
mloop features select --drop customerID,notes   # these are not features
mloop features select --keep age,income,region  # only these (and the label) are
mloop features select --drop "visits_*,@notes.txt"   # by pattern, and by a file of names
mloop features select --drop "visits_*" --all-models # for every model of the project, whatever they are called
mloop features select --reset                   # remove the selection, and every 'ignore' override
mloop features select --drop notes --name churn --json
```

An entry is a column's name; a pattern, where `*` is any run of characters and `?` is one (`\*` and `\?` are the characters
themselves, and upper and lower case differ — the reading FilePrepper gives a list of columns); or `@file`, a text file of names and
patterns, one a line, `#` starting a comment, found from the project's folder (or by a full path) and read in its own encoding, as a table is. A column whose own name starts with `@` is
written `\@name`. Quote a pattern, or the shell may expand it into file names.

The selection is kept as it was written:

```yaml
features:                # the project's: every model without a features: of its own
  drop:
  - visits_*
models:
  churn:
    task: binary-classification
    label: churned
    features:            # in place of the project's, not beside it
      keep:
      - age
      - visits_*
      drop:
      - visits_total     # taken out of what keep lists
```

**Training** reads it against the columns of its file, so a column that joins the data later is under the same policy, and an entry
that matches no column is said. The columns it came to are recorded with the experiment: `predict`, `evaluate` and `serve` read that
record, and a later change of the policy does not change how an earlier model reads its rows. The label, the weight and the group, user
and item columns are never features and no entry needs to spare them. `features: {}` on a model is no selection, whatever the project's is.

`--drop` adds to what is dropped already (for a model without a selection, to the project's) and `--keep` replaces what was kept. With
training data at hand, a name or pattern that matches none of its columns is skipped, saying so; without it the entry is recorded as given. A list
file is recorded whole, naming what it lists in vain, and a `--keep` that would leave no feature is refused.
Use one of the three at a time.

### Quick Examples

```bash
# DateTime feature extraction
fileprepper datetime -i data.csv -o out.csv -c "OrderDate" -m features -ft Year,Month,Day,Hour,DayOfWeek --header

# Expression calculations
fileprepper expression -i data.csv -o out.csv -e "total=price*quantity" --header

# Column removal
fileprepper remove-columns -i data.csv -o out.csv -c "notes,internal_id" --header

# Filtering
fileprepper filter-rows -i data.csv -o out.csv -c "price:GreaterThan:100" --header
```

### Performance

FilePrepper is not faster than pandas; it runs in the same order of magnitude, and its reason to be here is
that preprocessing needs no Python environment. Measured end to end (one process: read the file, apply the
step, write the result; median of three runs; pandas 2.3.3, one Apple-silicon laptop), on a generated file of
five columns:

| Operation | Rows | pandas | FilePrepper CLI |
|-----------|-----:|-------:|----------------:|
| DateTime features (5) | 10,000 | 0.26 s | 0.29 s |
| DateTime features (5) | 1,000,000 | 1.87 s | 4.13 s |
| Expression (`price*quantity`) | 1,000,000 | 1.52 s | 3.70 s |
| Row filter (`price>100`) | 1,000,000 | 1.12 s | 2.27 s |

Below about 10,000 rows the two are level (the CLI starts in about a tenth of a second); at a million rows
pandas is about twice as fast. Your machine and files will differ — measure before relying on either.

### Preprocessing Pipeline

Create sequential preprocessing scripts:

```
.mloop/scripts/preprocess/
├── 01_datetime.cs
├── 02_calculate.cs
└── 03_normalize.cs
```

Each script receives the output of the previous script as input.

**Example Script** (`01_datetime.cs`):
```csharp
using MLoop.Extensibility.Preprocessing;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

public class DateTimePreprocessor : IPreprocessingScript
{
    public async Task<string> ExecuteAsync(PreprocessContext context)
    {
        // Read input CSV
        var data = await context.Csv.ReadAsync(context.InputPath);

        // Add datetime features
        var processed = data.Select(row =>
        {
            var newRow = new Dictionary<string, string>(row);
            if (row.ContainsKey("OrderDate") && DateTime.TryParse(row["OrderDate"], out var dt))
            {
                newRow["Year"] = dt.Year.ToString();
                newRow["Month"] = dt.Month.ToString();
                newRow["DayOfWeek"] = ((int)dt.DayOfWeek).ToString();
            }
            return newRow;
        }).ToList();

        // Write output CSV
        var outputPath = Path.Combine(context.OutputDirectory, "01_datetime.csv");
        await context.Csv.WriteAsync(outputPath, processed);

        return outputPath;
    }
}
```

---

### `mloop preprocess`

Runs the C# preprocessing scripts of `.mloop/scripts/preprocess/` on a data file — the scripts `mloop train` also runs,
after the `prep:` steps of `mloop.yaml`. This is the place for logic the step types do not cover. The scripts run in
file-name order (`01_*.cs`, `02_*.cs`, …), each reading the previous one's output.

```csharp
using System.Globalization;
using System.Linq;
using System.Threading.Tasks;
using MLoop.Extensibility.Preprocessing;

public class DropLowA : IPreprocessingScript
{
    public async Task<string> ExecuteAsync(PreprocessContext context)
    {
        var rows = await context.Csv.ReadAsync(context.InputPath);
        var kept = rows.Where(r => double.Parse(r["a"], CultureInfo.InvariantCulture) >= 0.1).ToList();
        context.Logger.Info($"Kept {kept.Count} of {rows.Count} rows");
        return await context.Csv.WriteAsync(System.IO.Path.Combine(context.OutputDirectory, "01_out.csv"), kept);
    }
}
```

`ReadAsync` holds the whole file as dictionaries. For a large file, stream it: `ReadRowsAsync` gives each row as its
values in header order, and `WriteRowsAsync` writes such rows back — LINQ works on the stream as on a list.

```csharp
var header = await context.Csv.ReadHeadersAsync(context.InputPath);
var a = header.IndexOf("a");
var kept = context.Csv.ReadRowsAsync(context.InputPath)
    .Where(row => double.Parse(row[a], CultureInfo.InvariantCulture) >= 0.1);
return await context.Csv.WriteRowsAsync(System.IO.Path.Combine(context.OutputDirectory, "01_out.csv"), header, kept);
```

```bash
mloop preprocess                          # datasets/train.csv
mloop preprocess datasets/raw.csv -o datasets/clean.csv
```

```
✓ Auto-detected: datasets/train.csv
🔄 Running 1 preprocessing script(s)...
  📝 [1/1] 01_drop_low_a.cs
Kept 2688 of 3000 rows
    ✅ Output: 01_out.csv
✅ Preprocessing complete
✓ Output: .mloop/temp/preprocess/01_out.csv
✓ Copied to: datasets/clean.csv
```

Without `-o` the result stays in `.mloop/temp/preprocess/`. A script that does not compile, or has no public class
implementing `IPreprocessingScript`, is reported with the compiler's errors and stops the command (exit code 1) — as it
stops `mloop train`. The scripts run on the data before training only: `mloop predict`, `evaluate` and `serve` do not run
them, so give those commands rows already in the shape the scripts produce: `mloop preprocess new.csv -o new-prepared.csv`,
then `mloop predict new-prepared.csv`.

When the scripts changed values of the training file (a unit, a clip, a filled gap, a new column — not when they only left rows or
columns out), the experiment records their names and SHA-256, and a command that scores a file with that model warns that the scripts are not
run. A file `mloop preprocess` wrote is known by its contents and draws no warning, unless the scripts have changed since the
training; `mloop serve` cannot tell and writes one line to its log per model. Training on such a file runs the scripts on it again, and is
refused when that changes its values a second time.

## Extensibility

MLoop supports code-based extensibility through hooks and custom metrics.

> **Project scripts are code, and nothing asks before they run.** Every C# file under `.mloop/scripts/` — hooks, metrics,
> preprocessing — is compiled and run, with your user's permissions, by the command that uses it: `mloop train` (and
> `POST /train` on a server), `mloop prep run`, `mloop evaluate`. Training a cloned project is therefore running its
> scripts; the only sign is the line that names the hooks it executes. Read `.mloop/scripts/` of a project you did not
> write before you train it, the way you would read its Makefile.

### Hooks

Custom logic at four stages. A hook is a C# file in a folder named for its stage under `.mloop/scripts/hooks/`,
compiled when its command starts (and cached). Each stage is run by one command: `mloop train` and `POST /train`
run `pre-train` and `post-train` (the same hooks, each once), `mloop predict` runs `pre-predict`, `mloop evaluate`
runs `post-evaluate`. `mloop serve` — `POST /predict` and `POST /evaluate` — runs no hooks. A file directly in
`.mloop/scripts/hooks/` belongs to no stage and does not run — training warns and names it.

| Stage | Run by | What the hook gets | `HookResult.Abort` |
|-------|--------|--------------------|--------------------|
| `pre-train` | `mloop train` | `DataView` (the training data) · `Metadata["DataFile"]` · `LabelColumn` · `TaskType` · `ModelName` · `ExperimentId` | stops the run before training |
| `post-train` | `mloop train` | `Metrics` (name → value, as the run reports them) · `Model` · `Metadata["ModelPath"]` · `BestTrainer` | the model is saved but kept in staging — not promoted automatically; `mloop promote <exp-id>` promotes it anyway |
| `pre-predict` | `mloop predict` (a table; not forecasting or image folders) | `Metadata["DataFile"]` (the table about to be scored, as CSV) · `LabelColumn` · `TaskType` · `ModelName` · `ModelPath` · `ExperimentId` | nothing is scored; exit code 1 |
| `post-evaluate` | `mloop evaluate` | `Metrics` (name → value, as `evaluate` reports them) · `Metadata["DataFile"]` · `LabelColumn` · `TaskType` · `ModelName` · `ModelPath` · `ExperimentId` | the command fails with exit code 1 (the evaluation was printed; with `--json` stdout carries an `error` document instead of the result) |

A script that does not compile is reported with the compiler's errors and skipped.

### `mloop new`

Writes a hook from a template, in the folder for its stage:

```bash
mloop new hook row-guard pre-train                           # validation template
mloop new hook gate post-train --template performance-gate   # hold the model to a metric floor
```

| Template | Writes |
|----------|--------|
| `basic` | a hook that logs and continues — the place to start your own |
| `validation` | (pre-train) refuses data under 100 rows; elsewhere logs the model name |
| `logging` | logs every metric of the run |
| `performance-gate` | refuses a model whose `accuracy` (edit `Metric` · `Floor`) is under 0.70 |
| `deploy` | marks a model at or above a threshold as ready to deploy |

Without `--template`, a pre-train or pre-predict hook gets `validation` and a post-train or post-evaluate hook gets
`logging`. An unknown template name is refused with the list. The stages are `pre-train`, `post-train`,
`pre-predict` and `post-evaluate`; training runs the first two.

```
✅ Hook created successfully!

Name: row-guard
Type: pre-train
Template: validation
Path: .mloop/scripts/hooks/pre-train/row-guard.cs
```

During `mloop train`:

```
🔗 Executing 1 PreTrain hook(s)...
  🪝 [1/1] row-guard.cs
Dataset size: 3,000 rows
Validation passed
```

### Custom Metrics

Business metrics of your own, computed after training over the held-out rows the run's metrics were measured on,
and recorded with them — in `metrics.json`, the results table, `report.md`, `mloop list --json` and
`mloop compare`. A post-train hook sees them in `Metrics`. `mloop evaluate` (and `POST /evaluate`) computes them
again over the file it evaluates, beside the standard metrics.

**Script Location**: `.mloop/scripts/metrics/` — every `IMLoopMetric` in every file, files in name order.
Ready-made examples (profit, churn value, ROI) are in `docs/examples/metrics/`.

```csharp
using System.Threading.Tasks;
using MLoop.Extensibility.Metrics;

public class ProfitMetric : IMLoopMetric
{
    public string Name => "expected_profit";
    public string Description => "100 per true positive, -50 per false positive";

    public Task<MetricResult> CalculateAsync(MetricContext ctx)
    {
        var predicted = (bool[])ctx.Predictions;   // binary-classification
        var actual = (bool[])ctx.Labels;
        double profit = 0;
        for (var i = 0; i < predicted.Length; i++)
            if (predicted[i]) profit += actual[i] ? 100 : -50;
        return Task.FromResult(new MetricResult { Name = Name, Value = profit });
    }
}
```

| `ctx.TaskType` | `Predictions` / `Labels` | `Scores` |
|---|---|---|
| `binary-classification` | `bool[]` — the answers at the model's decision threshold | `float[]` — probability of the positive class (`null` for a model without probabilities) |
| `multiclass-classification` | `int[]` — class indices, in the order of the model's score slots | `float[][]` — each row's class probabilities, in the same order; `ctx.ClassNames[k]` names slot `k` |
| `regression` | `float[]` | `float[]` — the predicted values |

`Scores` are the probabilities the model serves — its calibration applied — so a script measuring log loss, a cost
curve or a top-k rate sees what `predict` and `serve` return. `ctx.Column("region")` gives any column of the file for the
same rows, as text — a segment to measure separately, or the amount an error costs — whether the model reads it or not
(a column that a `prep:` step removed is gone; a name the file does not have fails that script alone). Rows without a label are left out, so index `i` of every
array is the same row. Other tasks do not compute metric
scripts (training says so). A result whose name the run already reports (`accuracy`, `auc`, …) or whose value is
not finite is not recorded, with a warning; a script that fails to compile or throws is reported and skipped —
training goes on.

`ctx.OutOfFold` has the kept model's answers on the *training* rows, each given by a model that was fitted without that
row: many more rows than were held out, for a metric that needs them (a rare segment, a cost curve). They are other
rows, so it has its own `Predictions`, `Labels`, `Scores` and `Column(name)`, in the shapes above. It covers every
training row on a table validated in folds, the rows of the one validation part on a table of 15,000 training rows
or more, and those of the periods validated when rows are split by time. `Scores` carry the calibration the model serves, which was fitted on these same rows — measure a calibration
error on the held-out ones. It is `null` in `mloop evaluate`, which scores a finished model; a script made only of it
can return `double.NaN` there, and nothing is recorded.

### Validation

Training warns about a hook or metric script that does not compile and goes on without it; a preprocessing script that
does not compile, or has no class to run, stops it (the data it was meant to change would be trained on unchanged).
`mloop validate` compiles every hook (each stage folder), metric script and preprocessing script, warns about pattern
detectors, and reports what would not run:

```
Errors (2):
  ✗ .mloop/scripts/hooks/pre-train/nothing.cs: Compiles, but has no public class implementing IMLoopHook — nothing in it would run
  ✗ .mloop/scripts/metrics/broken.cs: Compilation failed:
  line 1, column 31: Invalid expression term ';'

Warnings (1):
  ⚠ .mloop/scripts/hooks/stray.cs: In .mloop/scripts/hooks/ itself, so it runs at no stage — move it into the folder of its stage (pre-train/, post-train/, …)
```

A script error fails validation (exit 1, `--json` lists it under `errors`). What compiles is cached, so the next
training run starts from it.

---

## Project Structure

### Convention over Configuration

MLoop uses intelligent defaults:

```
my-ml-project/
├── .mloop/                    # Project marker (like .git)
│   ├── config.json            # Optional project config
│   └── scripts/
│       ├── hooks/             # Lifecycle hooks (pre-train · post-train · pre-predict · post-evaluate)
│       ├── metrics/           # Custom metrics
│       └── preprocess/        # Preprocessing scripts
│
├── datasets/                  # Training and prediction data
│   ├── train.csv             # Required: training data
│   ├── validation.csv        # Optional: validation split
│   ├── test.csv              # Optional: test evaluation
│   └── predict.csv           # Optional: prediction input
│
├── models/
│   ├── staging/              # All trained experiments
│   │   ├── exp-001/
│   │   │   ├── model.zip     # Trained model
│   │   │   ├── metadata.json # Metrics and config
│   │   │   └── report.md     # The experiment as a readable page
│   │   └── exp-002/
│   └── production/           # The promoted model: copies, so it answers without staging/
│       ├── model.zip
│       ├── metadata.json     # Which experiment it is, and its metrics
│       └── record/           # That experiment's config.json, metadata.json and metrics.json
│
└── predictions/              # Prediction outputs
    └── default-predictions-20241110-143022.csv
```

### Auto-Discovery

**Training**:
- Reads: `datasets/train.csv`
- Generates: Unique experiment ID (`exp-001`, `exp-002`, ...)
- Saves to: `models/staging/exp-NNN/`
- Auto-promotes: First successful model → production

**Prediction**:
- Auto-discovers: Production model from registry
- Auto-discovers: `datasets/predict.csv` if no data file specified
- Auto-generates: Timestamped output in `predictions/`

**Manual Override**:
All paths can be explicitly specified when needed:
```bash
mloop predict data/custom.csv --model models/default/staging/exp-005/model.zip --output results.csv
```

---

## Best Practices

### Data Preparation

1. **Clean Data First**: MLoop expects preprocessed, clean CSV data
2. **Consistent Schema**: Ensure train/test/predict files have matching columns
3. **Label Column**: Must be numeric for regression, categorical for classification
4. **Missing Values**: An empty number is read as missing. Tables with gaps train as they are (see «Missing numbers» under `mloop prep`); a time series needs its gaps filled first

### Training Workflow

1. **Start Small**: Begin with short training times (60s) to validate
2. **Iterate**: Gradually increase time budget for better models
3. **Experiment**: Try different time budgets and metrics
4. **Track**: Use `mloop list` to compare experiments
5. **Promote**: Manually promote best model with `mloop promote`

### Model Management

```bash
# Typical workflow
mloop train datasets/train.csv --label price --time 60   # Experiment
mloop train datasets/train.csv --label price --time 120  # Improve
mloop train datasets/train.csv --label price --time 180  # Optimize

# Review results
mloop list

# Promote best
mloop promote exp-003

# Validate
mloop evaluate exp-003 datasets/test.csv

# Deploy
mloop predict
```

### Performance Tips

1. **Test Split**: Use 0.2 for small datasets, 0.1 for large datasets
2. **Time Budget**: 60s for prototyping, 300-600s for production
3. **Preprocessing**: Large CSVs preprocess in seconds with FilePrepper (about a million rows in a few seconds, see Performance above); no Python environment needed
4. **Parallelization**: Train multiple experiments in parallel (different terminals)

### Git Integration

MLoop is designed for version control:

```bash
# .gitignore recommendations
models/staging/*/model.zip    # Large model files (optional)
predictions/                   # Generated outputs
.mloop/temp/                  # Temporary files

# DO commit
.mloop/scripts/               # Custom hooks and metrics
.mloop/config.json            # Project configuration
models/staging/*/metadata.json # Experiment metadata (small)
```

### Troubleshooting

**Training fails with "Label column not found"**:
```bash
# Check column names
mloop info datasets/train.csv

# Use exact column name (case-sensitive)
mloop train datasets/train.csv --label Price  # If column is 'Price'
```

**Low model accuracy**:
1. Increase training time: `--time 300`
2. Verify data quality with `mloop info`
3. Try different metrics: `--metric f1_score` for classification
4. Check test split: `--test-split 0.1` for more training data

**Prediction output is wrong**:
1. Verify model: `mloop list` to check production model
2. Check schema: Input file must match training schema
3. Evaluate first: `mloop evaluate` on test data

---

## Exit Codes

Every command reports its outcome through the process exit code, so a script never has to parse
output to learn whether something worked.

| Code | Meaning |
|------|---------|
| `0` | The command did what was asked. |
| `1` | The command failed. A cause is on **stderr**. |
| `130` | `mloop train` was stopped with Ctrl-C; the experiment is kept as a failed one, with the trials it finished. |
| other | Only from `mloop serve` and `mloop update`, which pass through the exit code of the process they launched (the API server, `dotnet tool update`). |

Two rules hold across every command:

- **A non-zero exit always leaves a cause on stderr.** Reading stderr when the exit code is non-zero
  is enough; you never need stdout to find out what went wrong.
- **stdout carries the result, not the diagnostics.** Under `--json`, stdout is the document and
  nothing else — progress, warnings and errors go to stderr, so `mloop … --json > out.json` yields a
  parseable file even on the runs that print warnings. A warning is also in the document, as
  `warnings` (`evaluate`, `predict`, `calibrate`, `threshold`, `compare`, `info`, `analyze`, `validate`,
  `prep plan`, `features select`; `train`'s stream reports each as a `warning` event) — the data loaders'
  warnings too, a possible multi-row header among them — so a consumer reading only stdout still learns of it.

An outcome that is not a failure exits `0` even when nothing happened. `mloop evaluate` exits `0`
and reports `skipped` when the model has no production version yet — a pipeline that evaluates
opportunistically should not stop for that. `mloop update --check` exits `0` whether or not an
update exists; the finding is in the output, not the code.

```bash
# Fail the build on a bad config, and show why.
if ! mloop validate --json > validation.json 2> validation.err; then
    cat validation.err >&2
    exit 1
fi

# Distinguish "the server stopped cleanly" from "the server crashed".
mloop serve --port 5000
case $? in
    0) echo "server stopped" ;;
    *) echo "server failed with $?" >&2 ;;
esac
```

---

## Concurrent Job Management

MLoop follows the Unix philosophy: each command runs as an independent process that exits when complete. This design provides natural isolation but requires external tools for managing multiple concurrent training jobs.

### Problem: Resource Exhaustion

When running multiple training jobs simultaneously, system resources (CPU/memory) can be exhausted:

```bash
# ❌ All 3 jobs compete for CPU → system slowdown
$ mloop train dataset1.csv --label price --time 1800 &
$ mloop train dataset2.csv --label price --time 1800 &
$ mloop train dataset3.csv --label price --time 1800 &
```

### Solution 1: Sequential Wrapper Script (Recommended)

Use the provided `mloop-queue.sh` script for simple sequential execution:

```bash
# ✅ Jobs run one after another
$ examples/scripts/mloop-queue.sh \
    "train dataset1.csv --label price --time 1800" \
    "train dataset2.csv --label price --time 1800" \
    "train dataset3.csv --label price --time 1800"

# Output (each job's own output between the lines):
# Total jobs: 3
# Command: mloop train dataset1.csv --label price --time 1800
# ✅ Job 1 complete (30m 4s)
# Command: mloop train dataset2.csv --label price --time 1800
# ✅ Job 2 complete (30m 3s)
# Command: mloop train dataset3.csv --label price --time 1800
# ✅ Job 3 complete (30m 5s)
# Execution Summary — Total jobs: 3, Completed: 3, Total time: 1h 30m 12s
# 🎉 All jobs completed successfully!
```

**Features**:
- Sequential execution (one at a time)
- Progress tracking
- Error handling
- Total time reporting

### Solution 2: GNU Parallel (Advanced)

For advanced control, use [GNU Parallel](https://www.gnu.org/software/parallel/):

```bash
# Install GNU Parallel
$ sudo apt-get install parallel  # Ubuntu/Debian
$ brew install parallel           # macOS

# Run jobs with control
$ cat jobs.txt | parallel -j 1 --progress mloop {}

# jobs.txt:
# train dataset1.csv --label price --time 1800
# train dataset2.csv --label price --time 1800
# train dataset3.csv --label price --time 1800
```

**Advanced Options**:
```bash
# Limit to 2 concurrent jobs (if you have 2 GPUs)
$ parallel -j 2 mloop train {} ::: dataset1.csv dataset2.csv dataset3.csv

# Resume on failure
$ parallel --resume --joblog jobs.log -j 1 mloop train {} ::: dataset*.csv

# Different time budgets per job
$ parallel --colsep ',' mloop train {1} --label price --time {2} :::: jobs.csv

# jobs.csv:
# dataset1.csv,1800
# dataset2.csv,3600
# dataset3.csv,900
```

See `examples/scripts/mloop-parallel.sh` for complete examples.

### Solution 3: OS Job Control

Use standard Unix tools for background job management:

```bash
# Schedule jobs with 'at'
$ echo "mloop train dataset1.csv --label price --time 1800" | at now
$ echo "mloop train dataset2.csv --label price --time 1800" | at now + 30 minutes
$ echo "mloop train dataset3.csv --label price --time 1800" | at now + 60 minutes

# Monitor with screen/tmux
$ screen -S training1
$ mloop train dataset1.csv --label price --time 1800
# Ctrl+A, D to detach

$ screen -S training2
$ mloop train dataset2.csv --label price --time 1800
# Ctrl+A, D to detach

# List sessions
$ screen -ls

# Reattach
$ screen -r training1
```

### Solution 4: CI/CD Pipeline Orchestration

For production workflows, integrate with existing orchestration tools:

**GitHub Actions**:
```yaml
# .github/workflows/train-models.yml
jobs:
  train:
    strategy:
      matrix:
        dataset: [dataset1, dataset2, dataset3]
      max-parallel: 1  # Sequential execution
    steps:
      - name: Train model
        run: mloop train ${{ matrix.dataset }}.csv --label price --time 1800
```

**Kubernetes**:
```yaml
# k8s/training-job.yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: mloop-training
spec:
  parallelism: 1  # One job at a time
  completions: 3   # Total jobs
  template:
    spec:
      containers:
      - name: mloop
        image: mloop:latest
        command: ["mloop", "train"]
```

**Airflow**:
```python
# dags/mloop_training.py
from airflow import DAG
from airflow.operators.bash import BashOperator

dag = DAG('mloop_training', schedule_interval='@daily')

train1 = BashOperator(
    task_id='train_dataset1',
    bash_command='mloop train dataset1.csv --label price --time 1800',
    dag=dag
)

train2 = BashOperator(
    task_id='train_dataset2',
    bash_command='mloop train dataset2.csv --label price --time 1800',
    dag=dag
)

train1 >> train2  # Sequential execution
```

### Resource Monitoring

Monitor resource usage during training:

```bash
# CPU/Memory monitoring
$ watch -n 5 'ps aux | grep mloop'

# System resources
$ htop

# GPU usage (if applicable)
$ watch -n 1 nvidia-smi

# Disk I/O
$ iotop
```

### Best Practices

1. **Estimate Resource Needs**: Run one job first to measure CPU/memory usage
2. **Use Sequential Execution**: Default to sequential for safety (wrapper script)
3. **Enable Parallel Only When Safe**: If you have multiple GPUs or low CPU usage
4. **Monitor First Job**: Check resource usage before starting batch jobs
5. **Use Absolute Paths**: Avoid issues with working directory in background jobs
6. **Log Output**: Redirect stdout/stderr for debugging: `mloop train ... > job1.log 2>&1`

### Performance Tips

```bash
# Reduce CPU usage with nice (lower priority)
$ nice -n 19 mloop train dataset.csv --label price --time 1800

# Pin to specific CPU cores (Linux)
$ taskset -c 0-3 mloop train dataset.csv --label price --time 1800

# Set memory limits (Linux)
$ systemd-run --scope -p MemoryMax=4G mloop train dataset.csv --label price --time 1800
```

---

## Troubleshooting

Common issues and solutions when using MLoop.

### Encoding Issues (Korean/Chinese Text)

**Problem**: Garbled text like `㿀₩Ý¢Àà§°ü¬÷Àú¥ó` instead of Korean characters

**Solution**: MLoop automatically detects and converts encodings:
```bash
# Check encoding with mloop info
mloop info data.csv
# Output: Info: Converted CP949 -> UTF-8

# Train will also auto-convert
mloop train data.csv --label label --task regression
```

If still having issues:
1. Try saving your CSV as UTF-8 with BOM in Excel
2. Use a text editor that supports encoding conversion (VS Code, Notepad++)

### Multi-CSV Merge Failures

**Problem**: Schema mismatch error when merging multiple CSV files

**Solution**:
```bash
# Check schemas first
mloop info file1.csv
mloop info file2.csv

# If columns match, use --data to specify files
mloop train --data file1.csv file2.csv --label Target --task regression

# For auto-discovery, ensure files have identical columns. The joined rows are written to .mloop/merged/<model>.csv;
# train.csv (the project's own training file), validation.csv, test.csv and predict.csv are not joined and are never replaced
mloop train --auto-merge --label Target --task regression
```

### Missing Label Values

**Problem**: Training fails with "label column contains null values"

**Solution**: Rows with an empty label are dropped by default for every task whose label is a target
(classification, regression, ranking, recommendation, NER, question answering) — a row without a
target can neither teach the model nor score it. A time series keeps its rows. To keep them anyway,
pass `--drop-missing-labels false`:
```bash
# Explicit handling
mloop train data.csv --label label --task binary-classification --drop-missing-labels

# Check the output for dropped row count
# Output: "Warning: Dropped 113/800 rows with missing labels (14.1%)" — and, with the cleaned copy written beside the file, "Using cleaned data: …"
```

The commands that score a labeled file (`mloop evaluate`, `threshold`, `calibrate`, `explain`, `POST /evaluate`, the `gate:` data) leave
such rows out too: there is no answer to score them against. All but the gate say how many.

### Low Model Performance

**Problem**: R² < 0.5 or Accuracy < 0.7 after training

**Checklist**:
1. **Check data quality**: `mloop info data.csv` - look for missing values, outliers
2. **Increase training time**: `--time 300` or `--time 600`
3. **Check label column**: Ensure it's the correct target variable
4. **Check class imbalance**: MLoop shows distribution automatically for classification
5. **Consider preprocessing**: Add feature engineering scripts in `.mloop/scripts/preprocess/`

### Prediction Fails with "Unknown Categorical Values"

**Problem**: Prediction fails with "Categorical values in prediction data do not match training data"

This occurs when a text column was treated as categorical during training, and new prediction data contains values not seen in training.

**Solution** (v0.6.1+):
```bash
# Use unknown-strategy to handle unseen values
mloop predict --unknown-strategy use-most-frequent

# Or the default, auto: an unseen value is read as missing (no category on) in every row that holds it,
# whatever share of the file that is, and the warning says how many rows
mloop predict --unknown-strategy auto
```

**Note**: MLoop v0.6.1+ uses a composite heuristic to detect text columns more accurately (based on token count, string length, and cardinality), which prevents most cases of this error. If you still encounter it, consider retraining the model.

### Class Imbalance / AUC Calculation Error

**Problem**: Training fails with "AUC is not defined when there is no positive class"

This occurs when minority class samples are too few for cross-validation folds.

**Solution**:
```bash
# Use --balance option to oversample minority class
mloop train data.csv --label is_fraud --task binary-classification --balance auto

# For extreme imbalance (e.g., 50:1), use aggressive balancing
mloop train data.csv --label defect --task binary-classification --balance 5

# Alternative: use F1-score metric instead of AUC
mloop train data.csv --label is_fraud --task binary-classification --metric f1_score
```

**Class Imbalance Thresholds**:
- **Moderate** (5:1): Warning shown, training continues
- **High** (10:1): Strong warning, `--balance auto` recommended
- **Extreme** (20:1+): May require manual oversampling or `--balance` option
- **Critical** (50:1+): Cross-validation likely to fail without balancing

### Training Timeout

**Problem**: Training finishes but metrics are poor or "no valid model found"

**Solution**:
```bash
# Increase training time budget
mloop train data.csv --label label --time 600  # 10 minutes

# For complex datasets, try 30 minutes
mloop train data.csv --label label --time 1800
```

### Escape Codes in Captured Output (Colour and Bold)

**Problem**: A log or a captured output of `mloop` holds sequences such as `ESC[1m` or `ESC[38;5;2m`

**What `mloop` does**: output that is redirected to a file or a pipe, a terminal that declares itself dumb
(`TERM=dumb`) and a missing `TERM` all give plain text. `NO_COLOR=1` removes the colour and keeps bold.
`--json` writes the JSON document alone to stdout.

**In CI**: a runner that is known to render colour (`GITHUB_ACTIONS`, `TF_BUILD`) is treated as a colour terminal
even when the output is piped, so the human-readable output carries escape codes there — and so does the stderr
of a `--json` command. `NO_COLOR` and `TERM=dumb` do not remove them in that case. For plain text, unset the
variables for that one command; for a program to read, use `--json` and read stdout:

```bash
env -u GITHUB_ACTIONS -u TF_BUILD mloop validate > validate.txt
mloop status --json > status.json
```

### API Server Won't Start

**Problem**: `mloop serve` fails or can't connect

**Checklist**:
1. **Port in use**: Try different port `mloop serve --port 8080`
2. **No production model**: Promote a model first `mloop promote exp-001`
3. **Model corrupted**: Re-train and promote a new model

### Docker Build Fails

**Problem**: Dockerfile generation or build fails

**Solution**:
```bash
# Regenerate Docker files
mloop docker

# Ensure production model exists
ls models/production/current/

# Build with verbose output
docker build -t my-model . --progress=plain
```

---

## Next Steps

- **Architecture**: See [ARCHITECTURE.md](ARCHITECTURE.md) for technical details
- **Examples**: Check `examples/` directory for complete workflows
- **Concurrent Execution**: See `examples/scripts/` for job management scripts
- **Contributing**: Review development guidelines in [ARCHITECTURE.md](ARCHITECTURE.md)

---

**MLoop**: Clean Data In, Trained Model Out - That's It.
