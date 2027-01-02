# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Breaking for readers

- **`GET /jobs/{id}` and `DELETE /jobs/{id}` leave `ensemble` out when `POST /train` did not say.** It was `false` then, which now means that the request refused a blend. When the kept model is a blend, `bestTrainer` of the same answer is `Ensemble`.

### Added

- **`type: answer-shares` reads a column of thousands of values by the answers each value had.** An address or a product code becomes the share of each class among its training rows and
  how many those are, counted on every training row even when a large table is searched on a sample, and never with a row's own answer. Declared under `columns:` in `mloop.yaml`, for
  binary and multiclass classification; such a model is not exported to ONNX, and a split by time refuses the column, since its shares count later answers too. `PositionColumnView` in `MLoop.Search` is the view that adds such a column to the training rows.
- **`predict`, `evaluate`, `POST /predict` and `POST /evaluate` say when a number lies far past every one the model was trained on.** A column that had 0 to 138 in training and was given
  3,600 was answered with nothing said, and a blend with a linear member answered several times the largest label. The warning names the column, the rows, the farthest value and the range of training, when a value is
  farther past it than it is wide. Answers do not change. `drift-profile.json` has `fileMin` and `fileMax` for a column whose ends the profile's 20,000 sampled rows missed.
- **`forecasting` records how far its forecasts missed beside the last value repeated.** The forecasts from earlier points of the series that fit the width of the band are now also scored against
  the last known value: `backtest_mae`, `last_value_mae` and `backtest_origins` among the run's metrics, and both errors in the diagnostics. They are numbers to read, not a verdict: over some
  two thousand public series, fewer than half of the models that lost on earlier points lost on the later ones too, so nothing is warned about or refused for them.
- **`train --json` says that it is working.** One fit can take many minutes without a word, and a program that reads the events could not tell it from a run that hangs. A `working` event
  (`elapsedMs`) now comes when a minute passed without another and the process has been computing; one that waits for something that never comes stays silent.
- **`mloop export onnx` writes a blend (`--ensemble`).** The graph holds the members and the average that joins them, under the outputs a single model's graph has, for
  binary and multiclass classification and regression; it was refused. A small neural network is written too, alone or as a member, as operators of ONNX's default set: missing and
  infinite cells and values far outside the training rows are answered as the model answers them. `--ensemble` and `--portable` can be asked for together.
- **`train --ensemble` blends multiclass models too.** The blend is the normalized weighted geometric mean of the class probabilities of up to five of the
  search's best trials, in one `model.zip` that answers under the same class names; it is saved when it scores better out of fold than the best
  trial with both calibrated as they are served. Made for at most 30 classes. `ensemble: true` in `mloop.yaml` and `"ensemble": true` in `POST /train` ask for it as before.
- **Two image classifiers are compared picture by picture.** `mloop evaluate <folder> --against <experiment|production>` and `POST /evaluate` with
  `against` pair the two models' answers on one folder, with the 95% interval of the difference, where they gave the metrics alone. The gate rule
  `better_than_production` judges a picture model on a folder of labeled pictures, where it refused every one. What each model answers for a single
  picture is `POST /predict?experiment=`. A training run does not compare picture models by itself: it cannot tell a folder's pictures from the ones
  it was trained on.
- **`mloop train --settings-from <experiment>|production` trains an earlier run's trainer and hyperparameters without searching, and `mloop retrain --no-search`
  does so with those of the model in production.** The run is one validated trial and its refit; the promotion is decided as before. Refused, before the data is
  read, when the earlier run's trials are gone, when it was another task's, or together with an option that only a search reads.
- **`mloop train --trainers a,b` (`training.trainers` in `mloop.yaml`) searches among the trainers named.** Where a table's good trainer is known, as when it
  is trained again every month, the search need not pay for the others: one trainer and a small `--max-trials` are a few fits. A name the task does not have
  is refused with those it has, before anything is trained; so is the option on a task that searches no trainers.
- **`mloop train --present-rule "ng if pressure / temperature > 0.27"`** (`present_rule:` in `mloop.yaml`) scores the way an answer is decided today beside the model, on
  the rows held out of its training, and compares the two row by row. A model that is not clearly better does not pass the quality gate. For a regression the rule is the
  expression that gives the number. The `result` event of `--json` has the comparison as `presentRule`; `POST /train` takes the rule as `"presentRule"`,
  and `GET /jobs/{id}` and `GET /experiments/{id}` answer with the comparison under the same name.
- **`mloop prep plan --set` declares every step type**: `--operator`, `--value`, `--format`, `--expression`, `--map`, `--window`, `--time-column` and `--count` give what a
  `filter-rows`, `parse-datetime`, `add-column`, `rename-columns`, `rolling`, `resample` or `sample` step needs. Each step in `--json` has its options as `details`.
- **`filter-rows` compares dates**: `operator: gte` with `value: "2026-08-01"` keeps the rows from that day on. A date is written year first; before, only a number was taken.
- **A metric script reads the columns of the rows it scores: `ctx.Column("region")`.** Any column of the file, whether the model reads it or not, as text
  and in the order of `Predictions` - in training and in `evaluate` - so a script can measure a segment by itself, or weigh an error by
  an amount in the row.
- **A metric script reads out-of-fold answers: `ctx.OutOfFold`.** The kept model's answers on the training rows, each by a model fitted without that
  row, with their own `Labels`, `Scores` and `Column(name)` - in binary, multiclass and regression training; `null` in `evaluate`.
- **The task `panel-forecasting` forecasts many series with one model.** `panel: {series, time, season, long_season, known_ahead, label_form, refit}` and `horizon` say how a
  table of many series is read into rows of one series, one forecast origin and one step ahead, built from nothing after the origin, whose label is
  learned against the series' level and size (`label_form: scaled`; `difference` and `ratio` are the others); one regression is trained on those rows, split by origin,
  and the model measured is the one kept (`refit: true` fits it again on every row once measured; `testPeriod.refitThrough` is then the last date learned, and an evaluation on dates up to it warns).
  `long_season` is read only when asked for; training says when a daily table is long enough to try the year, and refuses it when only the period tested reaches that far back. A series'
  size is at least a quarter of its mean over its whole history, so that one starting again after a long stop does not outweigh the others; one with nothing but zeros so far is not
  learned from and is forecast as zero. The experiment records the recipe (`config.panel`),
  and `mloop predict <history.csv>` builds the rows of the last date with a value and answers `series, date, forecast, lower, upper`; `--json` and
  `POST /predict`, whose rows are then the history, answer the same as `series`, `date`, `score` and its band. `mloop evaluate` and
  `POST /evaluate` score the last `horizon` dates of a history in the series' own unit (`mae`, `rmse`, `wape`, `mase`, `interval_coverage`), and `--against`
  pairs two such models by series, as automatic promotion does on the history `data.test` names. Without such a history, a model whose `label_form` or
  `horizon` differs from production's is not promoted on recorded scores, which are then in different units. `predict` refuses a history
  in which a series has no value on the day the forecast starts from, or no known-ahead cell on a date forecast. Before, `forecasting` read one series a model, which learned from that
  series' history only.
- **`TrainingConfig.LabelTime`: rows whose label is known later than their own time.** With `SplitTime`, a row before the tested (or validated) period whose label
  is known inside it is trained on in neither part — a row that forecasts from one day what happens a week later would otherwise have learned the answer.
  `SearchRequest.LabelTime` does the same for the search's folds (`FoldPlan.Unused`).
- **A run records what an answer that reads no feature scores on its test rows** (`baseline`): the training rows' mean and median for a regression,
  their most common class (and their class shares, for `log_loss`) for a classification, weighted as the model's metrics are. `mloop train` prints the
  better one under its table; `train --json`, `compare --json`, `GET /jobs/{id}`, `GET /experiments/{id}` and `report.md` carry them. An error such
  as an `rmse` of 12 had nothing beside it to say whether it is small.
- **`mloop train --refit-full`, `refit_full:` in `mloop.yaml`, `"refitFull"` for `POST /train`: the saved model is fitted again on every row once it is
  measured.** The rows held out to measure a model were lost to it. With the option the same trainer, settings and featurization are fitted once
  more on all of them. The metrics stay those of the model fitted without the held-out rows - `train`, `list`, `compare` and `report.md` say so,
  and `refit` in `metadata.json`, `train --json`, `compare --json`, `GET /jobs/{id}` and `GET /experiments/{id}` (`refitRows` in `list --json`) has the
  rows the saved model learned - and so do its calibration, its prediction intervals and the gate. A fit that fails or does not reproduce
  the validated score leaves the measured model, with a warning. Binary and multiclass classification and regression.
  It is the default with a split by time, whose held-out rows are the latest: on 22 public tables with dates the model that had learned them answered the rows after them better on 15 and
  worse on one. `--no-refit-full`, `refit_full: false` or `"refitFull": false` saves the measured model instead. In `MLoop.Core`, `TrainingConfig.RefitFull` is a `bool?`.
  A `mloop retrain` turn makes no such fit on the answers it compares the models on.
- **A classifier's answer can list fewer classes**: `POST /predict?topClasses=<n>` and `mloop predict --json --top-classes <n>` keep each row's
  `n` most probable classes, the predicted label always among them; `0` leaves `probabilities` out. A label of a few hundred classes
  answered every row with all of them, about 10 KB a row.
- **A regression judged by `mae` whose labels are mostly 0 is told so before training.** Half or more of the labels at 0 make 0 their median, the
  answer absolute error is least for: answering 0 to every row is then what a model has to beat, and a model of amounts scores worse than it - the
  promotion gate refused such models with no word on why. Training warns, on every surface, and names `metric: rmse` for amounts
  (`ZeroHeavyLabel`). `mloop analyze profile` says it before a model is trained (`zero-heavy-label: <column> (…)`): for the label of a model in
  `mloop.yaml` judged that way, and for a label given with `--label` alone when it holds more than two different numbers.
- **The prep step `join-aggregate` adds columns from another table of the project** - a customer's orders, a machine's readings - aggregated by a key:
  `file`, `on` and `aggregates` (`amount:sum:total`). The table is read again wherever the model is used, `serve` included, so rows are sent with the key
  alone; a table that is no longer the one training read is said, and one that is missing is refused.
  `mloop prep plan --set join-aggregate --file datasets/orders.csv --on customer --aggregates amount:sum:total,amount:mean`.
- **`event:` in `mloop.yaml` declares that some rows were still being watched** - customers who have not left, machines that have not failed: `column` says whether
  it has happened, `time` how long the row was watched. Neither is a feature any longer, and training on such a table warns that it takes the time so
  far for the time it took. Labels and scores do not change.
- **Releases carry an archive that needs no .NET**: `mloop-<platform>-self-contained` is a folder with mloop, the server and the .NET runtime, for a machine
  that takes only the files brought to it. `mloop serve` works from it, which the one-file binary does not hold. `mloop update --json` names such a copy `self-contained`.
- **Split by time: `mloop train --split-time <column>`, `split_time:` in `mloop.yaml`, `"splitTime"` for `POST /train`.** A model that will be asked about
  later dates is tested, split by row, on days whose neighbours it was trained on, and the score does not hold on the next period. With the
  column declared, the latest rows are tested on, every row of one time goes to one side, and the search chooses its model on three later periods of
  the rows left, each answered by a model of the rows before it. Once measured, the
  model is fitted again on every row, the latest included, and that one is saved (below). The column holds dates or numbers and is never a feature (its parts, made by `extract-date`, can be). Training says the two
  periods, and the `result` event of `train --json` and the experiment's `metadata.json` carry them as `testPeriod`, as does `GET /experiments/{id}`. Binary and multiclass classification and regression; not
  together with `split_group`. A cell that is no time, or a period that holds one class of two, is refused before an experiment is made.
  A `mloop retrain` turn splits its training by the time too when the answers were logged with the column; when they were not, it tests on the rows it keeps for
  its decision and says so.
- **A regression can learn the logarithm of its label: `mloop train --label-transform log`, `label_transform: log` in `mloop.yaml`, `"labelTransform"` for
  `POST /train`.** On a label whose sizes lie orders of magnitude apart the large rows decide what is learned, and the small ones are answered badly as a
  share of their size. Predictions, their intervals and the error metrics stay in the label's own unit wherever the model is read. Every label must be above zero - a row that
  is not is named and the run refused - and the model cannot be exported to ONNX. An answer is nearer a median than a mean, so a sum of answers comes out low.
  A prediction's interval is a factor around the answer, not a distance: the same share of a small value as of a large one, and never below zero. `metrics` has it as
  `interval_log_half_width_<level>`, `norm_interval_log_q_<level>`, `interval_log_beta` and `interval_log_residual_std`, in place of the names without `log`.
- **Regression reports `mape`** (0.1 is ten per cent) in training and `evaluate`, weighted when the run is, and `--metric mape` ranks trials by it. It is left out when a label is
  zero, and refused as the metric then.
- Training says so when `extract-date` makes features of a date and the rows are split without looking at time.
- Scores on later rows are kept apart from scores by row as those on unseen groups are; `compare --json` and the HTTP answers that carry `splitGroup` carry `splitTime`.

### Changed

- **A regression that answers with a blend tries every trainer, and spends no time on the random forest.** The trainers were drawn by what they cost, so a run of 30 seconds
  could end without a trial of the neural network, which is several times better than the trees on some tables; and `FastForest` took a quarter of the time and was one member in fourteen
  of the blends. The search now tries every trainer once, then the leader's next starting settings, and leaves `FastForest` out. On 121 public tables over five splits not used while
  building it, the error was lower on 33 (by up to 38 %), level on 78 and higher on 10 (by up to 4 %). A table searched on a sample keeps its order of trials, and `panel-forecasting` is searched as before. *Migration:* `--trainers`
  with `FastForest` among the names, or `training.trainers`, searches it as before; a run that keeps the single best trial (`--no-ensemble`) still tries it. The same seed tries its trials in another order.
- **The classes of a multiclass model are listed in the order of their values, not of the rows they first appear in.** The folds of a search each began with another class, so what is taken over
  all of them by class - a blend's macro accuracy, the out-of-fold answers a metric script reads - could count one class as another. The probabilities keep their class names; only the order
  they are listed in changes, for models trained from now on.
- **A short search of a large table takes the trainer that leads through its larger settings first.** A search on a sample often has time for two to six trials, and spent them on
  the smallest model of each trainer, so a model of four trees could be what the table got. After its first success such a search now tries the leading trainer's next starting
  settings, while they fit the time left, before it opens another trainer. A search on all the rows is as before. A sampled search of the same seed tries its trials in another order.
- **A large table's model learns more of its rows.** When a fit on all the rows would take more than half of the time limit, the chosen settings were fitted on the sample the
  search ran on, and the rest of the time was left unspent; they are now fitted on that sample and as many more rows as the time left pays for. The warning says how many. A run
  on such a table takes nearer to its time limit than it did.
- **Breaking: training answers with a blend of the best trials by default.** What `--ensemble` asked for is now what `mloop train` and `POST /train` do in binary and multiclass
  classification and regression when the time limit is 20 seconds or more; the single best trial still stands where no blend scores better out of fold. On 25 public tables that were not
  used to build it, over five splits, the blend was better on 18, level on 7 and worse on none, in 20 seconds and in 60 alike.
  *It costs*: on six public tables the model file was 0.16 to 0.8 MB on four and 11 and 23 MB on two large regressions (the single model: under 0.2 MB), the first answer of a server took 0.5 to 2.3 s (0.4 to 0.6),
  and a later one 15 to 47 ms (6 to 14). *Migration:* `--no-ensemble`, `ensemble: false` in `mloop.yaml` or `"ensemble": false` in `POST /train` keep the single model.
  In `POST /train` `false` used to mean "left to `mloop.yaml`": leave the field out for that. In `MLoop.Core`, `TrainingConfig.Ensemble` is a `bool?`.
- **A date is read by its parts in classification and regression.** A date column was left out of the features, and with it the hour of the day and the season. `mloop train` and `POST /train` now
  read its year, month, day, hour, minute, day of the week and day of the year, where the rows differ in them, and say so; the steps are recorded with the model, so rows are scored with the
  date as it is. `type: ignore` under `columns:` leaves a date out, as before. Dates with the day first (`25/07/2015`, `25.07.2015 08:30`) and compact ones with a time (`20150725T083000`)
  are now seen as dates by every task; they were read as categories. An `extract-date` step takes a `format:`.
  The column `--split-time` names is read the same way. When the rows are split without looking at time, training says that the score is not one of later dates, as it does for a declared
  `extract-date`. *Migration:* rows to predict now need the dates the model read; leave a date out (`type: ignore`) when they will not have it.
- **A regression reads a category of many values better.** FastTree and LightGBM set one value apart from all the others at a split, so a category of hundreds of values took them many
  splits; they can now divide the values into two sets at one, and the search tries both ways on a table with a category column (`CategoricalSplit` among a trial's settings: `sets` or `one-value`).
  On 18 public tables that were not used to choose it, `--ensemble` erred less on nine and more on three, by 1.4 % less on average, and by up to 17 %. Neither way is the better one everywhere,
  which is why it is searched. A table without a category column is searched as before. `mloop export onnx` writes such trees itself: ML.NET's converter writes them wrongly.
- **`train --ensemble` on a binary classification also tries extra trees (`ExtraTrees`)**, MLoop's own trainer that a regression's blend already had. A leaf answers the share of the
  positive class among its rows, and the search sets the fewest rows a leaf holds as well (`MinimumExampleCountPerLeaf`). Measured in 60 s with five splits, against the blend before: on 35 public
  tables not used while building it the AUC was higher on 13, level on 19 and lower on 3 (by 0.0025 on average, by up to 0.019). On the 24 tables used while building it, it was higher on 5
  and lower on 5. Not tried on a table with a text column, nor in a run without a blend. `mloop export onnx` writes such a forest, alone or in a blend. The small neural network is not tried on
  classes.
- **`train --ensemble` on a regression also tries extra trees (`ExtraTrees`)**, a forest whose every tree reads all the rows and draws its thresholds at random. ML.NET has no such
  trainer; it is MLoop's own. The forest is part of the one `model.zip`, reads a missing value as one above every threshold, and is written by `mloop export onnx`. A tree has at most
  10,000 leaves and a forest 256 trees, which keeps the model file in the tens of megabytes. Not tried on a table with a text column, nor in a run without a blend.
- **`train --ensemble` uses the time limit it is given.** The search always stopped after 70 % of it, also when the members took a second or two to fit. It now goes on while
  the members could still be fitted, does not fit its own best model a second time as a member, and stops a trial that would leave no time to fit its model again. A blend too long
  to fit is chosen again without its costliest member, where the single best model was the answer; one whose members are all fitted is no longer given up.
- **A text column is read by its runs of one and two characters too**, beside its words and its runs of three, which were all it was read by. Most short Korean words are one or two syllables and
  were seen only inside a longer run. A model trained on text is up to half as large again, and a fit on long documents takes 1.5 to 2 times as long. Models trained before answer as they did.
- **Breaking: the quality gate holds a model to what an answer that reads no feature scores on the same test rows** (`baseline`), in place of R² 0 and
  the most common class's share of the whole table. Where the label moves between the rows trained on and those tested on, as with groups held out
  whole, R² 0 asked for the test rows' own mean, and a model much better than any constant was kept in staging. Error metrics and a multiclass
  `log_loss` are held to it too: a model with a larger `mae` than the training rows' median passed when its R² was above 0, and nothing held `log_loss`.
  Experiments recorded without a baseline are judged as before. A regression split by time is also held to the level of the latest rows trained on:
  where the label drifts, a model better than the mean of the whole past can be worse than answering that nothing will change.
- **Training again on the same file replaces production only when the new model is clearly better.** With no weighted feedback and no `data.test`, the recorded
  scores decided, so a retrained model could go in for one held-out row more. Each run now records how its model did on every held-out
  row (`held-out-losses.json`), and when both models held out the same rows the promotion pairs them — by `auc` or `auprc` when the binary models
  were chosen by it, else by wrong answers or squared errors; a smaller gain stays in staging, with the numbers. Where the rows differ the recorded scores still decide, and the run says the difference may be chance.
  `promote --history` keeps what decided (`comparison`, new in `--json` and `GET /promotions`).
- **Training starts sooner on a long table.** The checks before the search each read the whole file, made a string of every cell, and the one that decides which columns are
  left out wrote the table again for every kind of column it dropped. They now look at the cells where they stand in the line, decide the columns in one file, and count the
  values of text columns only: on 400,000 rows and 37 columns the checks took 16 s instead of 62, with the same answers.
- **A regression's test rows are scored fewer times after the search.** When they do not fit in memory, its metrics and interval widths each scored them again; the label
  and the score alone are now kept, which fit.
- **A first trial longer than `--time` is said while the run can still be stopped.** The probe of a large table that forecasts it says so before the
  search starts, and on any table a warning comes the moment the first trial passes `--time` without finishing. On 32,000 rows of 303 classes and
  `--time 600` that trial took 2,300 s, and the only sign was a warning at the end. The warning at the end now also says how long the fit of the
  chosen model on all the rows took after the trial — about as long again, the rest of the run's time — and no longer says the class count matters
  only for one-versus-all trainers.
- **A regression optimized for `mae` also tries its best settings fitted for the absolute error.** The trainers minimize the squared error whatever
  the metric, so a few rows with labels far from the rest decided what a model asked for the smallest mean absolute error learned. Up to five of
  the best trials are now fitted once more, each row weighted by one over its error, in at most a quarter of the time budget and beyond
  `--max-trials`; they are trials like the others (`AbsoluteError: true` among their parameters) and one becomes the model only when it scores better.
- **Two models of a regression optimized for `mae` are compared by the absolute error** — by `evaluate --against`, a `better_than_production` gate, and
  what decides whether a new model replaces production. They were compared by the squared error, so a model clearly better at the metric it was
  trained for could be refused for a few large errors. `measure` in `--json` is then `absolute_error`.

### Fixed

- **Multiclass LightGBM no longer diverges at the learning rate the search starts from.** From 50,000 rows, on a table with a rare class or ten classes and more, a few trees could
  score worse than answering with the classes' shares: a search on a sample then chose settings that failed when they were fitted on more rows, and the run ended with "No refit
  reproduced its validated score" or with a weaker trainer. What one tree adds to a score is now bounded (`max_delta_step` is 2 over the learning rate).
- **An x64 process on Apple silicon is told why time-series training cannot run in it.** It was told that no build of the library exists for the machine; the x64 library is there and lacks an OpenMP runtime beside it, and the message now says which file to put where.
- **`mloop validate` reads the `expression` of an `add-column` step.** One it does not know, or a `concat:` of one column, passed validation and stopped the run. The guide now shows both forms, `copy:` and `concat:`.
- **`retrain` and `sample create` follow a `prep:` step that makes or renames a column.** The labeled answers were written with the columns the steps had made and without the ones they were made
  from, so the file could not be merged with the training file, and a model trained on the answers alone had nothing to prepare. They are written as the training file has them. `predict --log`
  logs the rows as they were sent, as the server does; it logged them prepared, and a step that changes a column in place was applied twice to whatever was made of the log.
- A file without the column a `prep:` step reads is told that column's name, where it was told the names of the columns the step makes of it.
- A column an `extract-date` step made of a date named `...datetime` or `...timestamp` (`created_timestamp_Hour`) was taken for a date itself and left out of the features.
- **`train --ensemble` on a binary table weighs trials of every trainer.** `FastForest` gives a score and no probability, so its trials were left out of the
  blend and of the best single score a blend has to beat: where a forest was the best trial, a blend that scored worse than it out of fold could be
  saved in its place. Such a trial now enters with the calibrated probability it would be saved with, and its member serves the same one.
- **A paired comparison counts a row of a class a multiclass model was never trained on as one it gets wrong.** Such rows were left out for both
  models, so a candidate that had learned a new class gained nothing by it against the model that cannot answer it, in `evaluate --against`, the
  gate and promotion alike.
- **`mloop evaluate` warns when the file is the one the training data was prepared from.** After a `prep:` step or a merge of several files, the model was trained on
  a prepared copy, and evaluating on the original file gave no "trained on this file" warning: the overstated metrics read as a measurement on unseen rows.
  `POST /evaluate` answers with the same warning. Experiments recorded before this version do not have the original file's fingerprint and are not warned about.
- **A prep step without a `type` is refused with how to write one.** `- filter-rows:` in place of `- type: filter-rows` made `validate`, `train` and `prep plan` end with
  "Object reference not set to an instance of an object".
- **`mloop prep plan --set` refuses a step that cannot run.** `--set filter-rows --columns month` was written without its operator and value and answered as a success;
  the next `mloop train` failed. `drop-duplicates --columns` looked at whole rows, not at those columns.
- **`mloop update` of a release binary says when GitHub limits the requests of its network address**, instead of an HTTP 403 without a reason.
- **The best trial of a search is no longer given up because the rows it was not validated on are harder.** The model fitted again on the whole
  training partition has to reproduce the score that chose it, and was scored on every row it learned; it is now scored on the rows of that score. With one
  part held out — the latest period, when the rows are split by time — the two are different rows: a trial with an error of 0.15 on the latest period was
  replaced by one with 0.26, since the periods before it were harder.
- **A classification of many rare classes is no longer called near random for its macro accuracy alone.** The diagnostics after training read the score
  against always answering the most common class, and say which of the two a low average over classes is: a model that learned nothing, or one that
  answers most rows right and misses classes with few rows. A regression's are read against the mean the same way.

## [0.61.0] - 2027-01-04

### Breaking for readers

- `POST /predict` with pictures and `POST /embed` refuse a field they do not take, as every other endpoint does, naming it. A misspelt `scoreTreshold` was ignored and the answer came at the default, and
  `name`, `encoder` or `patches` in the body instead of the address was ignored too: the answer was the default model's. `scoreThreshold` in a JSON body is read whatever its case, as `images` is.
- **A metric that could not be measured is absent from `--json` and from the server's answers.** r² of a file with one row, or of a label that never varies,
  was answered as `-1.7976931348623157E+308`, the value the experiment's record keeps so that such a model never wins; a program read it as a measurement.
  `evaluate`, `compare`, `list`, `train` and `POST /evaluate`, `GET /experiments`, `GET /models` and `GET /jobs/{id}` leave the metric out, as every field without a value;
  `bestMetric` and the `value` of a `compare` ranking are `null`. `evaluate` and `POST /evaluate` name the metrics left out under `warnings`. The files under `models/` are unchanged.

### Added

- **A model remembers that preprocessing scripts changed its training values, and scoring says so.** `mloop train` runs the scripts in
  `.mloop/scripts/preprocess/`; `predict`, `evaluate`, `explain`, `threshold`, `calibrate` and `serve` do not. A script that added a column was noticed, as the
  column was missing; one that converted a unit or clipped a value left a model that answered raw values without a word. The commands
  now warn, naming the scripts, unless the file is what `mloop preprocess` wrote with the same ones; `serve` writes it to its log once a model. Training on
  a file `mloop preprocess` wrote is refused when the scripts would change its values a second time.

- **Scoring a file after a `rolling` step says which first rows read a shorter window.** `mloop predict` and `mloop evaluate` warn that the first
  `window_size - 1` rows' rolling columns read fewer rows than the window - right for a file that starts a series, wrong for one that continues earlier
  rows, which the file cannot tell - and how to give those rows. The rows are answered as before. `ScoringPrep.Apply` takes the `notes` to fill.

- **`mloop list --json` and `GET /experiments` say which columns a file needs for a prediction** (`experiments[].inputColumns`: `name`, `type`). They are the names the file has before
  the prep steps the model was trained after: a column a step renamed or made is given as the column it comes from, whose `type` is `null` when the step made others of it.
  `[]` for `forecasting`, which predicts without a file; `null` for a model of pictures. The columns `predict` asks for were only in its refusal.

- **`mloop train` says when a tenth of the rows or more are copies of another row**, the label included. Copies fall on both sides of the split, so the score is partly for rows the
  model was trained on: 300 rows of random labels written four times over scored an AUC of 0.98 and were promoted, and got 51 % of new rows right. Rows that differ only in a column the model
  does not read count as copies. A table whose few values repeat by themselves is not reported, nor is a run with `--split-group`. It is advice: no row is removed. Binary and multiclass
  classification and regression.

- **`mloop train` says when a quarter of the rows or more are nearly the same as others and share their label**: readings of one thing in a table with no column that names it. A set falls on
  both sides of the split: a table of 150 things with random labels, read eight times each, scored an AUC of 1.00, and 0.52 on other things. The warning gives the size of the sets and points to `--split-group`. It is not given
  with a split group declared, or where a column was already pointed out as the name of the things. Readings that differ about as much as the things do are not recognised.

- **`mloop train` says when two numeric columns together nearly are the label** and neither is alone: their difference or ratio, and for a number their sum or product. A reading before and after the
  outcome passed the check of single columns, and a model of a table with such a pair scored an AUC of 1.00 where it got 0.68 on rows without the later reading. The warning names the pair, what it reaches and what the
  better column reaches alone. The thresholds are the single-column check's. It is advice: training keeps both. Tables of more than 100 numeric columns are not looked at.

- **`mloop train` says when classes of a multiclass or text label differ only in letter case** (`Low`, `low`, `LOW`), with the rows of each and the command that writes them alike. Each spelling is a class of its
  own to a trainer: a label of three classes written three ways each was trained as nine, and scored a macro accuracy of 0.26 with nothing said. It is advice: the classes are kept apart, since some
  codes do mean two things by `a` and `A`. A binary label written this way was refused already.

### Changed

- **Breaking: a time series whose rows go back in time is refused.** `forecasting` and `time-series-anomaly` read the rows as they stand in the
  file and never saw the date beside them, so a file sorted newest first trained without a word, on an error that could look better than
  the right order's. `train`, `POST /train`, `validate` and `evaluate` now read the table's date column, name the first row that goes back, and
  warn of times that repeat and of steps longer than the usual one. With several date columns the rows are refused when they go back in every one, and
  a warning says so when they go back in some. *Migration:* sort the file by its date, and keep one series in it.
- **`--max-rows` keeps the latest rows of a time series.** It drew rows at random, which left holes the model read across as if no time had
  passed. `--sampling-strategy` is refused for these tasks.
- **Breaking: a `prep:` that leaves a column made of the label is refused** by `train`, `validate` and `prep run`: a `rolling` window over the label, which holds the
  row's own answer, or an `add-column` that copies it. Such a model scored well on a table of noise, was promoted, and then refused every file to predict, which has no
  answers to make the column of. A column that a later step removes, or makes the label, is taken.
- `analyze` and `info --analyze` say when an analysis read more than 5% of a column as its median because the values are missing (outliers, feature importance).
- A search no longer varies LightGBM's subsample fraction: it had no effect on a model, because ML.NET samples rows only when a frequency is given as well. A search of the same seed
  walks through other settings than before.
- **`train --ensemble` on a regression also tries a small neural network (`NeuralNetwork`), and the blend chooses from each trainer's best two trials beside the best ten.** Alone the network is
  often worse than trees; it is wrong on other rows, which is what a blend gains from. Measured in 60 s with five splits, against the blend before: on 25 public regression tables not used while building it the
  RMSE was lower on 19, level on 4 and higher on 2 (median -2 %; on five of them 27 to 88 %). Against FLAML on the same tables the blend went from ahead on 6 and behind on 12 to ahead on 15 and
  behind on 3. On six further tables it was no better on the whole (lower on 1, higher on 2). The network takes time from the trees: of four tables where 60 s left it worse, one still was at 240 s. The network has no other dependency and is saved in the same `model.zip`; it is not tried on a table with a text
  column, and `export onnx` refuses a model that holds one, as it refuses a blend. Without `--ensemble` nothing changes. A `model.zip` with a network in it is read by this version on, and with ML.NET
  alone only after `NetworkTrainer.Register(mlContext)`.
- **A search over a table with a text column makes more trials in the same time.** The features made from the text are kept in memory while a trainer is
  fitted; every pass of a trainer over the rows split all the text again. On 1,000 long documents of 20 classes a trial took 38 s instead of 62 s (L-BFGS) and
  7 s instead of 17 s (SDCA). A trial of the same settings scores the same.
- **A search on a label of fifty classes or more with a text column opens with the trainer measured cheapest there, SDCA maximum entropy.** The
  proposer went on from costs measured on two classes, and the first trial runs to its end whatever `--time` says. On 260 classes and 4,000 rows one
  fit took 6 s with it, 18 s with LightGBM, which opened before, and 119 s with L-BFGS maximum entropy, which opened where LightGBM has no build. In a
  60 s search of four such tables the accuracy on further rows went from 0.66-0.86 to 0.80-0.93. A search with the same seed tries other points than before
  on such a table; tables without text are searched as they were.
- **Where LightGBM is available, the same holds from ten classes.** On long texts LightGBM opened with a first trial that ran far past `--time`: with `--time 20` on
  1,000 and 2,000 documents of 10 and 20 classes it took from one minute to half an hour, and was the only trial. Opening with SDCA maximum entropy it takes 15 to 50 seconds, and the accuracy on
  further rows went from 0.45 to 0.61 (10 classes, 1,000 documents) and from 0.30 to 0.45 (20 classes). Where LightGBM has no build (macOS on Apple silicon) the order below fifty classes is
  unchanged: L-BFGS opens, passes a short budget too, and was the better model on 4,000 documents.

### Fixed

- **A large classification table with a text column that one class leaves empty trains a model that can be used.** The training share was written class after class, and the kinds of
  the columns are read from a file's first 10,000 rows: when the first class had more rows than that and no value in a column, its text was read as numbers, every cell
  of it was lost to the model, and `predict` and `evaluate` refused every file ("Feature vector dimension mismatch"). Both shares now keep the order of the file they are cut from; which
  rows are held out is as before, and a model trained again can differ a little from the one before, since its rows come in another order.
- **The probabilities of a weighted binary model are weighted when its trainer gives only a score.** With `weight:` or `--weight`, a `FastForest` learned the weights
  and was scored by them, and the calibrator that turns its score into a probability counted every row once: where the weights change how often a class occurs, the probabilities were
  those of the unweighted rows. The class answered did not change. Other trainers were calibrated by weight already. *Migration:* train such a model again (`bestTrainer: FastForest` with a weight column).
- **A regression search no longer keeps a model that answers no number.** A trial that could not be measured on a fold was scored by the mean of the folds that were left. On a table with a
  few far-out labels the fold without them is several times easier, so on one table of 517 rows a forest that had answered nothing on two folds of three won the search and `evaluate` had no metrics.
  Such a trial has no score now, and its `foldMetrics` say which folds were not answered.
- **A `normalize` step applied to the file scales the rows a model scores as it scaled the training rows.** For clustering, anomaly detection, ranking and
  recommendation the step was worked out anew from the file being scored, so a row's answer changed with the other rows - three rows of one cluster came back
  as three clusters - and `POST /predict` left it out. The experiment now records the scale (`scale` of the step, in the ONNX manifest too). *Breaking*: a model
  trained before this refuses a file and asks to be trained again.
- **`mloop train` keeps the declared order when a later `prep:` step reads a column that `normalize`, `scale` or `fill-missing: mean` changed.** Those steps moved
  inside training, after every step of the file: a mean fill followed by a filter on the column lost the rows it was to fill, a copy took the unscaled values, and a
  rename stopped the run. Such a step is now applied to the file where it stands, with a warning that the evaluation keeps a leak; `validate` and `prep plan` say so too.
- **`rename-columns` that gives a column the name of another one it renames keeps the values of both.** `mapping: {a: b, b: a}` left one of the two columns empty, and `{a: b, b: c}` lost the
  values of `b`, with nothing said; whether it did depended on the order of the entries. The names now change at once. *Breaking*: a new name that another column of the data has, or that is given twice, is
  refused; that column's values were replaced.
- **An output of `mloop prep run` is not scaled twice.** Given to `mloop train` with the same `normalize` step, or to a model trained with it, its values were scaled
  once more and nothing said so. Such a file is now refused, and the file to give instead is named. `prep run` notes what it wrote in `.mloop/prepared-files.jsonl`.
- `export onnx` reads the model's inputs from the copy training prepared as it is; it applied the `prep:` steps to that copy once more.
- **A label column named `Score` was reported as learned perfectly.** The model answers in a column of that name, which took the label's place, so every metric compared the answer with itself:
  r² 1 and RMSE 0 whatever the data. The same went for `Score`, `Probability` and `PredictedLabel` in binary classification. `train` and `evaluate` now refuse such a label for regression,
  ranking, recommendation, sentence similarity, binary and multiclass classification, and ask for the column to be renamed. `score` in lower case was and is fine. The metrics of a model trained on such a label say nothing; train it again.
- **`mloop predict` with a file says when a column the model reads has no value in any row, or in far more rows than in training** (a fifth of the rows more): a sensor that stopped. The file was
  answered with nothing said, where `--json` and `POST /predict` named the column; of 1,200 rows with one of five columns empty the model answered every one otherwise. The warning gives the share that was
  missing in training. A few gaps are still not reported.
- **A regression's blend no longer answers with an astronomical number on an unusual row.** One member may be a Poisson regression, whose answer is the exponential of a
  weighted sum: on a row a little outside the training rows it can be any size, and a twentieth of it was the whole answer. A blend that led out of fold had an
  RMSE of 10^17 on the held-out rows. That member's answer is held within the training labels' range and as much again on either side; the others answer as they did. Single models are unchanged, and a blend trained before answers as it did - train it again.
- **`mloop export onnx --verify` no longer refuses a regression because its answers are large.** The graph had to be within 0.0001 of the model whatever the label: a model of prices around
  30,000 was refused over a difference of 0.06, which is what two sums of the same numbers in another order differ by in single precision. The difference is measured against the size of the answers now, and
  the manifest and `--json` state it as `verification.maxRelativeDifference`. Answers below 1 are judged as before, and so are classifiers.
- **`mloop serve --detach` opens no window on Windows.** The server in the background had a console window of its own on the desktop, and closing it ended the server.
- **A label recorded while `mloop retrain` starts is in that turn or in the next one.** A label took its time before its line was written: a turn that started and read in between left it
  out, and the next turn read only labels later than that. The gap was milliseconds, and longer for a file of many labels or while another process was writing. A label now takes its time as it is
  written, and a turn waits for the labels being written before it reads.
- **A search over long texts keeps to `--time` where LightGBM is available.** A LightGBM trial after the first went on for minutes past the budget and was then dropped: LightGBM first
  bundles the features that never occur together, which on the hundreds of thousands of features long texts make takes minutes, and nothing can stop it there. From 100,000 features the
  bundles are not made: the data set of 500 documents took 3 s instead of 115 s, and the model is the same. And from ten classes with a text column LightGBM is not started when 15 times the opening
  trial, what it took in the middle of 40 such tables, does not fit the time left. With `--time 60` on 2,000 documents of ten classes, four searches that took 100 to 679 s take 72 to 76 s.
- **The commands say what they have to say with `TERM=linux` and no terminal attached**, as in a container, a service or an agent's shell. .NET states a width of -1 there and every line was cut to
  nothing or to `…`: `mloop train` showed neither its warnings nor its metrics, and ended with exit code 0. Such an output is written 80 columns wide, as any other that is not a terminal. `--json` answers were not affected.
- **`mloop features select --drop @notes.txt` reads the list file** also when it is all the option is given, or its first entry. The command line took an argument that starts with `@` for a file of
  further arguments: a list of two names or more was refused as "Unrecognized command or argument", and a list of one was written to `mloop.yaml` as that name. An argument that starts with `@` is
  now a value in every command.
- **`promote --best` and `compare` no longer rank `image-anomaly` models by how many pictures they were trained on.** The task records no score, and the first number of a run stood in
  for one: `promote --best` put the model of the most pictures into production, `compare` recommended it, and `list` and `status` showed the count as its metric. `--best` refuses now and
  `compare` says that none of the numbers tells which model is better. An index written before is read without the counts.
- **`compare` ranks runs whose metric is `auto` by the metric promotion judges the task on.** It took the first in alphabetical order - `accuracy` for a binary model promoted on `auc`.
- A ranking or recommendation file without the column named by `--item-column`, `--user-column` or `--group-column` is told what to do when the file has no such column at all.
- An image classifier's answers name their picture: `imagePath` in each row of `predict --json`, `imageSha256` in each of `POST /predict`, as a detector's do. The order was all there was.
- `POST /predict` refuses `scoreThreshold` for a model that is not a detector, as `mloop predict` does; it was ignored. In a row of a table model it is a column's name, as before.
- An annotations file for object detection that names no picture, or has no box on any of them, is refused before the run by `mloop train`, `POST /train` and `POST /datasets?task=`, as a missing picture is. The run started
  and failed when it read the file.
- `runtime list --json` has `usedBy`, what the table shows under each runtime: `requiredByTasks` is empty for ONNX Runtime, which image anomaly and the encoders use.
- `mloop retrain` removes the replaced model's copy (`production.retired`) that a run killed at the end of a promotion left; it stayed until the next promotion.
- A table left with only an index column (`Unnamed: 0`, or one without a name), alone or beside a date, is refused before the search, naming each. The index column, which every load removes,
  counted as a feature, so each trainer was run into the same failure and the refusal said that the trainers had failed.
- The time left that training a text or image model shows is worked out from the epochs, not from what came before them. The download of pretrained
  weights on a first run counted as part of the first epoch, so 12 minutes were announced as an hour and a quarter. The estimate now starts with the second one.
- **`mloop list` says how many experiments it leaves out.** Without `--all` it lists the completed ones; when a training had failed or was stopped it said
  "No experiments found", or counted "Failed: 0" beside the others.
- Training no longer puts a warning sign on a result it does not grade - the answer overlap of question answering, a detector's mAP, the scores of an
  image-anomaly bank's normal pictures. The numbers are stated; a warning still has its sign.
- On Linux and macOS the server no longer outlives a `mloop serve` that was killed outright (`kill -9`, the out-of-memory killer): it kept running, holding its port and its
  project, so the next `mloop serve` was refused. It now stops within seconds. A server started with `--detach` runs on, as before.
- `mloop update` of the standalone binary says when GitHub has stopped answering this network address for the hour, and when it will again. It said
  "did not answer with its versions (HTTP 403)" and to try again later.
- `promote --json` has `warnings`: what `--force` went past, and what the gate said of its evaluation data, were on stderr only.
- The report of a run whose task fits without a trainer search no longer states a time limit that nothing used.
- `runtime list` says that text and image encoders use ONNX Runtime, not the export check alone.
- A file whose weight column is 0 in every row is refused by `evaluate` without speaking of training.
- **A merge of several training files is written to `.mloop/merged/<model>.csv`**, not to `datasets/merged_train.csv`: `train --data a.csv b.csv`, `--auto-merge` and a turn of
  `mloop retrain` left a file in the user's data folder that every checkout showed as a change, and two models trained at once wrote the same one.
- **A regression on a label with values below zero no longer spends trials on `LbfgsPoissonRegression`**, which learns counts and failed each time.
- **An experiment names its training data from the project's root.** `dataFile` and `sourceDataFile` of `config.json` and `metadata.json` (and of `GET /experiments/{id}`) held
  full paths, so in a project that was cloned or moved - a CI checkout - the rows a model was trained on could not be found: automatic promotion did not compare a candidate with
  production on labeled rows, and `mloop export onnx` asked for `--data`. A file in the project is now written as `datasets/train.csv`; one outside it keeps its full path.
  Experiments recorded before keep what they have.
- **`mloop prep run --input` with a file that is not there fails in a project without `prep:` steps too** - it answered "no steps" and exit 0. A relative path is read from the
  project's root, as in the other commands.
- An error without specific advice no longer suggests to "review the full error message above", which a program reading `--json` does not have.

## [0.60.1] - 2026-12-29

### Changed

- Requires DataLens 0.30.1 (was 0.29.0).
- `isNormal` of `analyze distribution`, and the shape `info --analyze` prints, can change for a column: the Kolmogorov-Smirnov p-value accounts for the mean and the standard deviation being taken from
  the column itself, and passes fewer columns that are not normal.

### Fixed

- **`analyze outliers` and `info --analyze` count the rows that are outliers.** The marks of the three detectors stood at other rows than the ones they had found, so the rows several of them agree on
  were mostly missed: of 500 rows with 20 planted far from the rest it said 11, and says 30 now. `outlierCount`, `outlierPercentage` and the `high-outlier-rate` flag were wrong in earlier
  versions too; run the analysis again where a decision rests on them. Training does not read them.
- **On Windows, `mloop retrain` beside a server that is answering no longer reads the prediction log or the feedback as empty.** A file the server was adding a line to at that moment could not be opened, and that was
  taken for an empty file: the turn failed with `CSV file not found: ...kept-out.csv` (1 of 40 turns at ten requests a second), or could answer that no label had arrived and never read those labels again. The other way
  round, answers the server gave while a turn was reading were not logged, so feedback for them was refused (2 to 8 answers in 11 of 40 turns). Every command that reads the two stores is mended with it.
- **A prediction log, feedback file or turn record that cannot be read is an error that names it**, no longer an empty one. `mloop retrain` records a failed turn and the next one reads the same labels.
- **Labels too few to judge are no longer lost when the next turn finds no new one.** `mloop retrain` said the next turns would read them again, and a turn with nothing new in between closed their window: with labels every
  other day and a daily turn, a model right on 14 % of 120 labels was never judged.
- `mloop retrain` says so when the labeled answers to decide on have lost their inputs to `logs prune`, in place of failing on a file it had not written.

## [0.60.0] - 2026-12-28

### Breaking for readers

- **`POST /evaluate` answers `400`, and `mloop evaluate --json` an `error` with exit code 1, for a ranking file with rows whose query id cannot be
  read** by a model trained on numeric ids (`1,001`, `q7`). They were scored as one query. Send the ids as the plain numbers the training file has.
- **`POST /predict` can answer `503` with `Retry-After`** when production is replaced under every read for several seconds. It answered, and could name
  another experiment than the one whose model gave the scores. Send the request again after that many seconds.
- **`mloop analyze importance --json`: `data.method` can be `spearman`**, for features that nearly determine one another and a numeric label. A
  `ranking[].score` is then the size of a correlation, not a fall of the model's fit; read `method` before comparing scores of two tables.

### Added

- **`mloop retrain` — one turn of the retraining loop, for a scheduler.** Put it into cron, Task Scheduler or a CI job: each run reads the
  labeled answers that arrived since the last one, goes back to the model production replaced when that one is clearly better again on
  them, or — when production is established worse than on its held-out rows — trains on the labeled answers since the change (alone, and
  with the training file) and promotes the model that is clearly better on a fixed 40% of those answers kept out of every training. Then it
  exits: 0 for every outcome but a failure, which names its cause. Every turn is recorded in `models/<name>/retrain-turns.jsonl`
  (`mloop retrain --history [--json]`); a promotion or rollback it makes is in `mloop promote --history` with `via: retrain` and the
  turn's name. Table models that answer a class or a number. The loop the guide described before — `trigger check`, `sample create`,
  `train` on the training file and the sample — did not recover from a change in how the answers depend on the inputs: the original
  file outweighed the new rows, and every labeled row went into training, leaving none to compare the models on.
- **`mloop analyze profile` names numbers that may stand for "unknown"** (`unknown-code-candidate`, and `unknownCodes` of a column in `--json`), with the `replace-values` step that
  makes them missing - for the label, the `filter-rows` step that leaves those rows out.
- **`mloop explain --group name=columns` shuffles columns together** and reports the fall for the group: alike columns each fall the score by little, as the
  model leans on the others. Columns are given by name, pattern or `@file`, as for `features select`; `--json` has the groups under `groups`, each with the `columns` shuffled and those
  the model does not read (`notRead`), which the table names too.
- **Features can be selected by pattern and by a list file, for one model or all.** `mloop features select --drop "visits_*,@notes.txt"` (and `--keep`)
  writes the entries as given under a new key `features: {drop, keep}`, of a model or - with `--all-models` - of the project, whose selection holds
  for every model without its own. Training reads them against the columns of its file, says which entry matches none, and records the result
  with the experiment, which is what scoring reads. A list file is read in the encoding it is written in, the settings `train` shows name the
  selection, and one that would leave no feature is refused. A table of hundreds of like-named columns needed each name, in each model.
- **The prep step `replace-values`** replaces whole cells of its `columns`: `values` lists what they hold, a number standing for every spelling of it
  (`99` is also `99.0`), and `to` is what they become - without it the cell is missing. Surveys and registers often write "unknown" as a number (`99` in a column of grades 1 to 4),
  which a model reads as the largest grade. Like every step it is recorded with the experiment and applied to the rows the model scores. The label
  column is refused. `mloop prep plan --set replace-values --columns grade --values 98,99 [--to <text>]` declares one;
  a column has a step for each text it writes, and a cell named anew is taken out of the step that had it.
- `info --analyze --json` carries `profile.columns[].unknownCodes`: numbers at an end of a column, far from all the others, that may stand for
  "unknown" (`99` in a column of 1 to 4).
- **Split by group: `mloop train --split-group <column>`, `split_group:` in `mloop.yaml`, `"splitGroup"` for `POST /train`.** When a table has
  several rows of one lot, patient or machine, splitting row by row tests a model on things it has seen rows of, and the score does not hold
  on the next one. With the column declared, rows with one value are trained on together or tested on together, and the folds trainers are
  compared on, the rows probabilities are calibrated on and a regression's interval follow the same rule. The column is never a feature.
  Binary and multiclass classification and regression; training warns when few values, or few values of a class, are tested on.
- Scores on unseen groups are not compared with scores on unseen rows: training keeps a production model tested the other way and says so,
  `promote --best` refuses to choose between the two, `compare` warns. `compare --json` carries `splitsDiffer` and
  `experiments[].splitGroup`; `GET /experiments/{id}` (`config`) and training jobs carry `splitGroup`.

### Changed

- Requires DataLens 0.29 (with UInsight 0.44) and FilePrepper 0.18. The scores of `mloop analyze importance` differ from before: a score is the fall of a
  ridge regression whose penalty is chosen on the table by cross-validation.
- **`analyze importance` ranks features that nearly determine one another by each column's own correlation with a numeric label.** On a
  table with, say, a total beside its parts, permutation importance put columns that say nothing about the label first, with scores in
  the hundreds. Such a table is now ranked by `spearman`, and the flag `permutation-importance-withheld` says why. `--json` carries
  `data.metric`, what a permutation score is a fall of (`r2`).
- **`mloop features select` writes `features:`** where it wrote `type: ignore` under `columns:`, which is still read. `--keep` no longer needs the training data,
  nor fixes "all others" to the columns it had that day. In `--json`, `features` is the selection in force and `ignored` the columns it comes to.
- **The warning that one column alone predicts the label names `--split-group` when that column names things.** The other reading of such a
  column — a lot or a patient whose rows share their outcome — now comes with what to do about it.

### Fixed

- **The first requests to a server that has just started may arrive together.** With a model that needs a native runtime (pictures, text), requests to
  `POST /predict` that overlapped while the runtime was being loaded could fail, one of them with a `500` (`Operations that change non-concurrent
  collections must have exclusive access`). The first one loads it now and the others wait for it. The same holds for ONNX Runtime and the encoders of
  `POST /embed`.
- **`mloop evaluate` says when rows are of a class the model was never trained on.** The metrics and the confusion counts of a multiclass or picture
  model leave such rows out, so a model that knows three classes was measured at an accuracy of 1 on a file a quarter of which was a fourth one,
  with nothing said. A warning now gives the count and the names, in `--json` and `POST /evaluate` as `warnings`, and for the model named by
  `--against` too. The metrics are as they were.
- **`mloop evaluate` of a ranking file refuses rows whose query it cannot read.** A model trained on numeric query ids read `1,001` or `q7` as no id
  at all, and rows without an id were scored as one query - a whole file of them as a single list, whose NDCG was 1 for any model. The message says
  how many rows and which column. (`POST /evaluate` answers 400.)
- **`explain`, `calibrate` and `threshold` say which columns hold cells that are not numbers**, as `evaluate` does: `abc` in a numeric column was read as
  a missing value in silence.
- **A LightGBM trial that finds no split on a small table says so** - a fold has too few rows for two leaves - instead of `Value cannot be null. (Parameter 'items')`.
- **`mloop update` checks the binary it downloads before replacing the running one**, against the SHA-256 the release states. What arrived was
  put in place unchecked, so a damaged file, or a page a proxy answered with instead, became the program. A file with another digest, or a
  release that states none, is refused with both values named, and the program stays as it was. (An installation as a .NET tool was not affected.)
- **`mloop runtime install` checks the package it downloads** against the SHA-512 recorded for its version, and refuses another.
- **A clustering or anomaly detection model trained on yes/no columns, some complete and one with empty cells, can be used.** Training
  reads a complete yes/no column as a boolean and one with an empty cell as text, but without a label the saved schema recorded all of
  them as categories. With two or more complete ones, `mloop predict` then refused every file, the training file included ("Feature vector
  dimension mismatch"). The schema of a model without a label now records each column as training read it, as it does with a label.
  **Train such a model again**: the schema saved with it does not say how the columns were read. Training now warns, with the cause, when it
  has to record the columns from their values alone; that was silent.
- **Training clustering or anomaly detection warns of number columns with cells that are not numbers, and of numbers written for people**
  (`1,234`, `12%`), as training with a label does. Such cells load as missing values, and such a column is not in the model; nothing said so.
- **A `POST /predict` answer names the experiment whose model gave it also when promotions follow one another closely.** Two reads still
  passed as made of one promotion when they were not: one that began and ended in the moment a promotion has no slot in place, and one made
  after waiting a few seconds in vain for a promotion to finish. Both are checked now; when production is replaced under every read for
  several seconds, the request is refused with `503` and `Retry-After` instead of answered. `mloop predict` gives nothing in the first case, as when production changed.
  `MLoop.Core`: `ProductionSlot.State` and `ProductionSlot.Unchanged` in place of `ProductionSlot.Pointer`.
- **`mloop train` keeps to its time on rows that leave the metric undefined.** With a handful of rows no trial may be scorable (R² of one row has
  no value), and until one was, no trial was stopped at the time limit: on three rows lying on a line `--time 5` ran for over ten minutes.
  Once a trial has finished without a score, later ones stop at the limit. The refusal says that the metric has no value on these rows, and no
  longer advises more time.
- **An exported ONNX manifest says how a text cell is read** (`textReading`). Training and `predict` read a text cell with each line break as one space
  and without the white space at its ends; the graph counts the characters it is given. A host that fed a value with a line break or a padded value got
  another probability than `predict`, and nothing said so. A host applies the rule to every `string` input before the graph, as
  [`examples/onnx-consumer`](examples/onnx-consumer/) now does.
- A disk without room was taken for another process: a command waited 30 seconds and said `Another mloop process has held …`, and `mloop serve`
  said another server serves the project. The error now says at once that there is no space left, and every command says to free space
  where some answered with advice about something else.
- A prediction-log or feedback line cut short by a full disk swallowed the next line, which was then in no reading of the file. An append the disk
  cuts short is taken back, and a line left without its end is closed before the next one is written.
- **A promotion stopped right after it changed production is in the history.** The history file is written after the new model is in place; a
  process killed between the two left a change of production that `promote --history`, `rollback` and `GET /promotions` did not know. The
  entry is now part of what is put in place (`production/promotion.json`) and is read from there until the file has it.
- **The search's first SDCA trial reads the weak columns of a wide table.** A weight stays at zero until its column says more than L1 times L2,
  and from an L1 of 1 most did: on 60 columns of which 20 carry a little signal, two were read and the trial scored an AUC of 0.65 where 0.77 was within
  reach. The L1 penalty now starts at 0.1. A search with the same seed tries other points than before.
- **`predict` says when it reads an empty yes/no cell as a "no".** A yes/no column that was full in training has no missing value, so a later file's empty cell is
  answered as a "no". `predict` on a file was silent about it, and `predict --json` and `serve` called it a missing value.
- Rows that were already prepared keep the columns `extract-date`, `rolling` and `rename-columns` made in them when they are scored. The steps were applied again, so a window
  was worked out anew over the rows of that file.

## [0.59.2] - 2026-12-22

### Security

- **A `mloop.yaml` could end the process** (YamlDotNet's GHSA-r5w3-c3gf-w53h, fixed in the 18.1.2 now required). A list that holds itself, used as
  a key under a key MLoop does not know, overflowed the stack of whatever read the file: a command, or `mloop serve`. It takes someone who can
  write the project's `mloop.yaml`; no request to the server reaches it.

## [0.59.1] - 2026-12-20

### Changed

- Requires FilePrepper 0.17. A `drop-duplicates` prep step no longer drops a row that only looks like another once its cells are put together (`a|b`, `c` and `a`, `b|c` were one row).

### Fixed

- **A model trained on a yes/no column with empty cells can be used.** Training reads such a column as text, since a boolean has no
  missing value, but `predict`, `evaluate` and `serve` took its two words for a boolean: the model trained and was promoted, then
  refused every file and request with "Could not apply a map over type 'String' to column ... since it has type 'Boolean'". The schema
  now records that the column was read as text. Train the model again to use it.
- **An empty cell in a yes/no column no longer makes a model refuse the file.** A model trained on two or more yes/no columns without one
  failed with "Could not find input column 'BooleanFeatures'" on any later file that left such a cell empty. The cell is read as a "no",
  as a model with one such column already read it: training saw no empty cell there to learn from.
- **A training file with a row that has no input value still gives the model its answer profile.** One such row refused the scoring of all
  the sampled rows, so answer drift could not be measured for the model; the rows that cannot be answered are now left out.
- **The search's SDCA trials learn from weak signals.** Their L2 penalty started at 0.1 and could not go below 0.03125. SDCA penalizes the
  loss averaged over the rows, so on tables where no column says much alone every weight stayed at zero and the trial scored at chance.
  The penalty now starts at 0.01 and reaches 0.001. A search with the same seed tries other points than before.
- **The table of `analyze profile` prints distinct counts as they were counted.** Every row is read, yet a count was printed as an estimate
  (`~7`) under "Unique (sample)", and one that stopped at the limit as `~10001`. They now read `7` and `>10000`.

## [0.59.0] - 2026-12-19

### Changed

- **A string column with a short list of values is a category even when its values are phrases.** A column of at most 100 distinct
  values that each fill 20 rows or more on average is one-hot encoded; one whose values had three words or more was read as text, and
  its word n-grams tied together values that share a word. A model trained again on such a table has other features than before; a
  model already trained is read by the schema saved with it.

### Fixed

- **`analyze profile --json` says when a distinct count is where the counting stopped.** Distinct values are counted up to 10,001,
  and a column with more was reported as having exactly 10,001. Each column now carries `uniqueCountCapped`: `true` means the column
  has at least `uniqueCount` distinct values.
- The warning about an ID-like column printed the markup of its command (`[cyan]mloop features select --drop id[/]`) as text.
- **The production model answers without its experiment's folder.** A promotion now keeps the experiment's record - its `config.json`,
  `metadata.json` and `metrics.json` - in `production/record/`. The slot held only a pointer, so once `staging/` was gone (a project copied
  without it, an experiment cleaned up) a model trained with some columns left out failed with a message blaming the columns of the
  file, a classifier answered without its label names, and a regression lost its interval. `predict` and `POST /predict` say when the record of
  an older slot is missing, and the message about a feature vector of another size names that first.

## [0.58.0] - 2026-12-19

### Changed

- ***Breaking*: a binary model trained with `metric: auto` is recorded and judged on its AUC.** The search already chose models by AUC, but the experiment, the quality gate and a promotion's comparison read accuracy at the 0.5 threshold. On a table where the positive class is a minority, a model that ranks rows well and calls few or none of them positive at 0.5 scored about the majority share and was refused as no better than always answering the common class — with nothing to promote it but `--force`. Now `auto` means AUC for a binary task wherever a run is judged (its `config.json` `metric`, `list`, the gate's floor of 0.5, automatic promotion, `promote --best`, `compare`); accuracy is still reported and still leads `evaluate`. A multiclass run is unchanged (searched by log-loss, judged on macro accuracy). **To move**: an experiment trained before keeps the metric it was recorded with, so its gate still reads accuracy — train again, or promote it with `--force`. `promote --best` leaves out experiments the gate refuses, so an old one refused on accuracy is simply not a candidate; when an old one passes its gate, the two metrics are mixed and `--best` refuses to choose — pick one with `--latest` or by id, or name `metric: accuracy` in `mloop.yaml` to keep judging on accuracy (the search then optimizes accuracy too).
- ***Breaking*: the gate rule against production asks for a clearly better model, and is named for it — `gate.better_than_production`.** `gate.no_worse_than_production` refused a model only when the gate data proved production better, so a worse model the rows could not tell apart was promoted. The new rule promotes a model only when the whole 95% interval of the row-by-row difference is on its side, as automatic promotion already does without a gate. **To move**: rename the key in `mloop.yaml`. A file that still has the old key is refused by name — an error of `mloop validate`, and every promotion is refused until it is renamed (`--force` overrides) — because a key that is merely ignored would leave a gate that judges nothing.

- ***Breaking for readers*: `mloop predict` answers every row of the file.** A `filter-rows`, `sample` or `drop-duplicates` step of `prep:` chose the rows to learn from and, at `predict`, also dropped rows that were asked about. Such a step no longer runs when a model scores. A prep step that cannot be applied to the rows is now an error that names it (exit code 1); `predict` warned and answered the rows unprepared.

- **A column that holds one value in some rows and nothing in the others is no longer left out as constant.** Training excluded a column when its non-empty cells all agreed, so a column such as a test result written `0` where the test was run and left empty where it was not was dropped - with it the fact of whether the value is there, which the search turns into a missing-value indicator for a number column. Such a column is now read as a feature; a column with the same value in every row is excluded as before. `mloop analyze profile` flags `constant-column` by the same rule (`isConstant` is false for a column with gaps, and `high-null` applies to it), which is also what FilePrepper's `remove-constants` removes. A model trained before keeps the columns it recorded; training the same file again can read more columns than it did.

- Two search tests move a test clock instead of sleeping, and run with the default test set.

### Fixed

- **`train --ensemble` on a regression table with missing numbers no longer fails after the search.** The blend was chosen and fitted, and then the model of the per-row prediction interval read the numbers as loaded, gaps included; it drops a row with a gap, and when every row had one the run stopped with `All instances skipped due to missing features` after spending its time budget. That model now fills a gap with the column's mean, as fitted, and reads a row the same way when it predicts. If the per-row interval still cannot be fitted, the run warns and keeps the interval of one width instead of failing. A blend trained before on a table where only some rows had gaps fitted its per-row widths on the rows without one — train it again to fit them on every row.
- **`evaluate`, `threshold`, `calibrate`, `explain`, `promote` with a gate, `export onnx --verify` and `mloop serve` prepare the rows as training did.** `mloop train` applies the `prep:` steps of `mloop.yaml` to its file, and only `mloop predict` applied them again when the model was used. Everywhere else the model read the unprepared rows: after a `fill-missing` with a constant, a median or a mode, it met missing values where it had learned from filled ones, and the metrics - and the server's answers - were wrong with no warning; after a `rename-columns`, a file that `predict` answers was refused. Every version with `prep:` is concerned, for a step that `mloop prep plan --list` shows as `csv-stage`, or as `leak`. An experiment now records the steps it was trained after (`inputSchema.prepSteps` of its `config.json`; a median or a mode as the value it came to in the training file), and every command and endpoint that scores applies the record. An experiment made by an earlier version goes by the steps `mloop.yaml` declares now; evaluate it again to replace metrics measured before. Give the data as it is before preparation: rows that were already renamed are read as they are, but a step such as `normalize` would be applied twice.
- **`drift` compares the rows the server logged as training prepared them.** They are logged as they were sent, so a column that a prep step renames read as missing from the traffic, and a filled one as having gaps.
- **`explain` measures a column that a prep step renames or reads**, under the name it has in the file.
- **`explain` measures a column whose name is written over several lines of the header.** The model reads such a name on one line, so the column was listed as not read by the model, however much the model relied on it.

### Added

- **Metric scripts receive the model's scores**: `MetricContext.Scores` — binary, the positive-class probability; multiclass,
  each row's class probabilities; regression, the predicted values — and `MetricContext.ClassNames`, the class of each
  multiclass score slot. The probabilities are the served ones (calibration applied) and are aligned with `Predictions`
  and `Labels`. Both properties are optional, so a host that builds a `MetricContext` itself is unaffected.
- **The README says what the release binaries need and how to run one where .NET is not installed**: the .NET 10 runtime
  (`Microsoft.NETCore.App`), carried beside the binary through `DOTNET_ROOT` on a machine with no network. The binaries do not hold
  the server — `mloop serve` needs the tool package.
- **The ONNX manifest lists the `prep:` steps** (`prepSteps`) to apply to a row before it is given to the graph, when there are any.

## [0.57.4] - 2026-12-19

### Fixed

- **Project scripts compile in the release binaries.** The `mloop-<rid>` executables of a GitHub release are single files: the
  assemblies a script compiles against (`MLoop.Extensibility`, `MLoop.Core`, ML.NET) are inside the file, and the compiler
  looked for them on disk, did not find them and left them out — every preprocessing, hook and metric script failed with
  "The type or namespace name 'MLoop' could not be found". The `mloop` dotnet tool was not affected. Each release now
  compiles and runs a script with the Linux binary before it is published.
- **A preprocessing script that does not compile stops `mloop preprocess` and `mloop train`** (exit code 1, with the
  compiler's errors), as does one with no public class implementing `IPreprocessingScript`. Both were reported as a warning,
  after which the command said "Preprocessing complete" and went on with the data unchanged — `train` fitted a model to the
  file the script was meant to change. Hook and metric scripts still warn and are skipped.
- **`mloop validate` compiles the preprocessing scripts** too, as it did the hook and metric scripts.

## [0.57.3] - 2026-12-18

### Fixed

- **`POST /predict` answers a row once when one of its values holds a line break.** A row sent as JSON was answered once for each line of such a value - three predictions for a row whose text has three lines - each made from one line alone, and every later row's answer stood at another position than its row; `count` was more than the rows sent, and nothing else said so. A line break inside a value is now read as one space, as `mloop train` reads a quoted cell of a file that spans lines, so the model answers the text it was trained on. `mloop predict` on a file already read it that way.

## [0.57.2] - 2026-12-17

### Fixed

- **A running `mloop serve` answers with the model in production after a promotion or a rollback, whatever the files' times are.** The server reloaded a model only when the newest write time of its files changed. In a project whose files share one time - checked out, or copied without keeping the times - the promoted model has the time of the one it replaces, so the server went on answering with the previous model while the answer named the new experiment, with no warning. It now compares the name, time and length of every file of the model, with the record each promotion writes anew. The same holds for `modelSha256`, and for image-anomaly models. Every earlier version with `serve` is concerned; until you update, restart the server after a promotion in such a project.
- **`mloop predict` without `--json` says when a number of the file was read as infinite** (beyond 3.4e38, such as `1e400`). A tree model answers such a row like any other, and only `--json` and `POST /predict` named the row, the column and the value.

## [0.57.1] - 2026-12-17

The first version of 0.57 that can be installed as a tool: it holds everything listed under 0.57.0.

### Fixed

- **`dotnet tool install mloop` gets this version.** The tool package of 0.57.0 was over the size nuget.org takes (277 MB; the limit is 250 MB) and was refused, so the newest tool there stayed 0.56.0. The updated SkiaSharp brings debug symbols of its Windows libraries, which were packed with the tool. Debug symbols of native libraries are now left out, and the package is 211 MB.

### Changed

- **Release**: packing the tool fails when the package comes near that limit, and the tag and the GitHub release are made after the packages are on nuget.org.

## [0.57.0] - 2026-12-17

Published as the standalone binaries and as `MLoop.Core`, `MLoop.Extensibility` and `MLoop.Search`. The `mloop` tool package was refused for its size; install 0.57.1.

### Breaking for readers

No field of an answer was removed, renamed or given another type. These requests are newly refused, or answered by another model than before. A refusal is exit code 1 on the command line and, over HTTP, the status the entry names.

- **`--encoder` (and `encoder:` under a model in `mloop.yaml`) is refused for a task other than image-anomaly and image-classification** (exit code 1 · `POST /train`: 400). It was ignored. A text column is read through a text encoder with `encoder:` under that column.
- **An image-classification model with `encoder:` under it in `mloop.yaml` (or trained with `--encoder`) is now trained through that encoder**, a linear head on its vectors, not with TensorFlow: the option was ignored for this task. Remove it to train with TensorFlow.
- **`POST /predict` answers 409 when the model reads its input through an encoder the server cannot use** — a text encoder or an image encoder that is not installed or is another — as it does for an image-anomaly model. It answered 500. The text still names the encoder and what to install.

### Added

- **A model carries the name of how its input was prepared, and a prediction naming another one is refused.** `mloop train --input-contract <name>` (`POST /train` `"inputContract"`) keeps your name for your own preparation of the rows — the version of a normalization, a token replaced by a placeholder — with the experiment (`config.json`), and `mloop list --json`, `GET /experiments`, `GET /experiments/{id}`, `GET /info` and the ONNX manifest return it. `mloop predict --input-contract <name>` and `POST /predict?inputContract=<name>` are refused (exit 1; `409`) when the answering experiment was trained under another one, naming both, before anything is scored: such rows were answered without an error, and wrongly. When only one side names a contract — a model trained before you named them, or a request that names none — the rows are answered and the answer says so: a warning and `inputContractUnchecked` (`requested` · `trained`). MLoop compares the names exactly and reads nothing in them. `MLoop.Core`: `InputContract.Compare` · `Refusal` · `Normalize`, and `TrainingConfig.InputContract`.
- **An image classifier can be trained through an image encoder**: `mloop train --task image-classification --encoder <id>` (or `encoder:` under the model in `mloop.yaml`, which `POST /train` reads too). Each picture is read once by the installed encoder (`mloop encoder install dinov2-small`, which runs on ONNX Runtime) and a linear head — min-max scaling and a softmax classifier fitted with L-BFGS — is trained on the vectors. It needs no TensorFlow runtime, so it trains and answers where that runtime has no build (macOS), and it takes no epochs. `mloop predict`, `mloop evaluate` and `POST /predict` take pictures as they do for the TensorFlow model: the encoder's identity is kept beside the model (`image-encoder.json`, copied on promote), every way of scoring reads the pictures through the same encoder, and a model whose encoder is not installed or is another (other weights, preprocessing or dimension) is refused, naming it. `mloop docker` sets such a model up as one read through a text encoder: ONNX Runtime in the image, the encoders mounted. Without `--encoder` an image classifier is trained with TensorFlow as before. Such a model cannot be exported to ONNX yet. In the library: `ImageEncoding` (the record and the layer `ScoringModel.Load` puts in front of the model), `RuntimeManager.EnsureRuntimeForModel` and `ObstacleForModel` (the runtime a model needs, which for this one is not its task's), `ScoringModel.Load(…, encoders)` (the encoders a caller serves with), `EncoderIdentity.DifferenceFrom` and `EncoderUnavailableException`.
- **An image classifier trained through an image encoder exports to ONNX as its head** (`mloop export onnx`, `POST /experiments/{id}/export/onnx`). `model.onnx` reads the encoder's vector of a picture (`embedding`) and gives `Score.output`, one probability per class — written with the default ONNX operator set only (`Mul`, `MatMul`, `Add`, `Softmax`, opset 13; float tensors, no strings), for runtimes that read nothing else. The encoder's weights are not copied: the manifest names them (`encoder`: id, version, SHA-256, download address, license) and writes down every step from a picture to the vector (`preprocessing` with its `revision`, `pooling`, `normalization`), and it is `manifestVersion` 2 so that a reader of version 1 does not take the head for the whole model. `encoder.conformance` holds two pictures made from a rule with what each step gives for them — the pixels after the resize and the crop (exact), the vector and the score — for a reader elsewhere to check its own steps; [`examples/onnx-consumer/image_head.py`](examples/onnx-consumer/image_head.py) is such a reader. `--verify` starts from pictures (up to 256 of a folder, `--data <folder>`, default the training folder) and compares the graph's answers with the model's. The export needs the encoder the model was trained with installed (another under its id is refused; `409` over HTTP). An image classifier trained with TensorFlow is refused as before, now saying which kind exports. The answers of `mloop export onnx --json` and of the endpoint gain `manifestVersion`. `MLoop.Core`: `OnnxLinearHead`, `OnnxEncoderInfo`, `OnnxConformancePictures`, `OnnxVerification.CompareHead`, `ImagePreprocessor.CroppedPixels`; `OnnxExporter` takes the encoders to use.

### Changed

- **Build**: the repository builds with the .NET 11 SDK (`global.json`). The `mloop` tool, the server and the packages keep targeting `net10.0` — installing and running them still needs only .NET 10 — and CI tests them on the .NET 10 runtime.
- **ML.NET 5.0.1 → 6.0.0** (`Microsoft.ML.*` 6.0.0, the experimental line 0.24.0, `Microsoft.ML.Tokenizers` 3.0.0) **and, as it requires, SkiaSharp 2.88.8 → 3.119.2.** The TorchSharp, TensorFlow and LightGBM native versions are the same, so runtimes already installed with `mloop runtime install` stay valid. An in-process consumer of `MLoop.Core` that calls SkiaSharp itself moves to its 3.x API.

### Fixed

- **`mloop`, and the server `mloop serve` starts, run on a machine that has only a newer major .NET than 10.** The setting that allows it was written one level too deep in the runtime configuration and was not read, so on a machine with only .NET 11 the tool installed and then said ".NET must be installed or updated". Where .NET 10 is installed it is still the one used.
- **A recommendation request whose rows all lack the user or the item says which column has no value** (`POST /predict`: 400 · `mloop predict`: exit code 1), and names a key of the request the model has no column for. It said the item "is not in the data the model was trained on", though none was given. Beside rows that are answered, a row without one is no longer called unseen either, and `mloop predict` writing a file names its row and the column (`--json` and the server name the column).
- **A row whose first value starts with `//` or `#` in double quotes is no longer lost where a table is written again.** The quotes were dropped, and the row was then read as a note. Training on a file with some empty labels left such rows out (they are read once the unlabeled rows are dropped), as did training on several files merged into one; train such a model again. `mloop sample create` wrote them without the quotes. `mloop evaluate --slice-by` and `POST /evaluate` with `sliceBy` counted them in a slice's `rows` and left them out of its metrics without a word, and failed when the first column's name starts so; the figures of the whole file were right.

## [0.56.0] - 2026-12-14

### Breaking for readers

No field of an answer was removed, renamed or given another type. These requests are newly refused, or answered from other rows or columns than before. **What an entry says about a file holds for every command and endpoint that reads a table** (`mloop train`, `predict`, `evaluate`, `threshold`, `calibrate`, `explain`, `info`, `analyze`, `prep run`, `sample create --from` and `export onnx`, `gate:` and `data.test` files, `POST /train` and `POST /evaluate`), unless the entry names fewer. A refusal is exit code 1 on the command line, 400 over HTTP, a failed job after `POST /train`, and a refused promotion (exit code 1 · 422) for `gate:` data.

- **A file with no label in any row is refused where a model is scored against it** (`mloop evaluate`, `threshold`, `calibrate` and `explain`: exit code 1 · `POST /evaluate`: 400), and `gate:` data without labels refuses the promotion. It was answered with numbers that meant nothing. Send rows with their known answers in the label column; to answer rows that have none, use `mloop predict` or `POST /predict`.
- **Rows with an empty label are left out of the same commands' counts and metrics**, and `warnings` says how many: the totals of the confusion table and a slice's `rows` are the labeled rows. Compare with the labeled rows of the file, not with all of them. A binary model read an empty cell as its negative class; **where that was meant, write the class in those cells**. Left as they are, the file answers only what its labeled rows can: **any request that needs rows of a class, or more labeled rows than are left, is refused** (exit code 1 · 400) — for example `calibrate` with one class, `explain` with fewer than two rows, `threshold` for a class without rows or with too few for `--guarantee` — and a metric the labeled rows do not define is not in the answer (with one class `auc`, `auprc` and the precision or recall of the other), as it always was for a file without those rows.
- **`mloop predict` without `--json` refuses a row with no value in any of the model's input columns, and a text model's row without its text** (exit code 1, the rows named, nothing written), as `--json` and `POST /predict` already did. It answered them like any other row. A model whose `prep:` has a `fill-missing` (mean) step is now refused such a row by `--json` too (it filled the row from the file's other rows; `POST /predict` refused it). Leave such rows out of the file.
- **A `limits` rule of the `gate:` policy refuses the promotion when the gate data has no row labeled with its `actual` classes** (exit code 1 · 422), as every other rule that cannot be judged. It passed, so a file without such rows, or with their labels left empty, let any model through. Put labeled rows of that class in the gate data, or remove the limit.
- **A binary label with a value that is neither of the model's classes is refused** where a model is scored (`evaluate`, `threshold`, `calibrate`, `explain`: exit code 1 · `POST /evaluate`: 400 · `gate:` data: the promotion is refused, exit code 1 · 422), naming the values. A value is a class when it is written as in training, in either letter case, as the same number (`1.0` for `1`), or, for classes that say yes and no, as another such word: `yes` `true` `y` `t` `1` `+1` `+` and `no` `false` `n` `f` `0` `-1` `-`, no others (not `on` and `off`). Any other value was matched by alphabetical order: `yes` and `NA` as `yes` and no, `active` and `cancelled` for a `yes`/`no` model the wrong way round, `0` and `1` for a `bad`/`good` model the right way by luck; or the request failed with a library's message. Write the model's classes in those cells, or leave them empty where the answer is not known.
- **White space around a value or a column name is no part of it**, where a model is trained, in every way of asking, in the names and values `mloop info` and `analyze` show (except a name that only its white space tells apart from another: shown as written, below), and in the files `prep run` and `sample create --from` write. Only `predict` read it so: `evaluate` and the others took ` pro ` for a category the model had never seen, and training kept the spaces in the model while its answers were asked without them. A binary label `yes ` was read as the negative class. Files with such cells get other figures than before (they were wrong), and **a model trained on such a table should be trained again**. A question-answering table is read as it is written: its answers are positions in the text.
- **A row with too few or too many cells is answered, with a warning that counts such rows and names the first line**, by `mloop predict`, `evaluate`, `threshold`, `calibrate`, `explain` and `POST /evaluate`: a cell that is not there is read as empty, and what stands after the last column is not read. `predict --json` did so without a warning; the others refused the file (exit code 1 · 400) when the row was near its start and read it when it was not. A caller that relied on the refusal reads `warnings`. A short row without a label is left out of the metrics, as any other. `mloop train`, `POST /train` and `mloop info` read such rows in the same way.
- **Lines above the header are no part of a table**, whichever command or request reads the file: the separator line of a spreadsheet program (`sep=;`), comments (`# …`, `// …`) and blank lines. Some commands skipped some of them and others took the first line for the header. A header or a row whose first cell starts with `#` is read as the table's own; a `#` line as wide as the table that stands above the header (a line of units) is a comment. Such a file gets other figures from the commands that took a line above the header for the header or for a row (`mloop info`, `analyze`, `prep run` and others); to have such a line read, write it under the header.
- **A line that starts with `//` is a note wherever it stands in a table, not a row**, with a warning that counts such lines and names the first. Most requests skipped it without a word, but `explain`, `info`, `analyze`, `prep run`, `sample create --from` and the slices of `evaluate --slice-by` counted it as a row, `predict --json` did when the file's first column is one the model does not read, and `evaluate`, `threshold` and `calibrate` did with white space before the slashes. Write a first value that starts with `//` in double quotes (`"//server/share"`). Where most rows start with it, it is the first column's value and they are rows. A line that starts with `#` under the header stays a row.
- **A file in which most rows have more values than the header has names is refused** (exit code 1 · 400; a `POST /train` job fails), naming the first such line. `predict --json`, `predict` with `prep:` steps, `explain`, `analyze`, `prep run`, `sample create --from` and `gate:` data read it by giving the first value to the first name, which is wrong for every column when the missing name is the first one (a column of row numbers). Name every column in the header. Separators at the end of the rows with nothing after them are no values.
- **Training refuses a table with two columns whose names differ only in the white space around them** (`months` and ` months`), as it refuses two of one name. Such a copy of the label was trained on as an input. Rename one of them or delete it, and train such a model again. Where a model is asked, the column spelled as in training is read, whichever comes first, and the other is a column the model does not know; `mloop predict --json` could read the other.
- **`mloop explain`, `analyze` (`correlation`, `importance`, `outliers`), `sample create --from` and `gate:` data refuse a file with a quote that is never closed**, naming the line, as the other commands do. They read the rows above the quote as if they were the file, or copied the broken line. Close the quote; a quote that is part of the text is written `""` inside a quoted field.
- **`mloop drift --slice-by` and `GET /drift?sliceBy=` refuse a column that no logged prediction has** (exit code 1 · 400), naming the columns. They answered with one slice, `(missing)`. Name a column of the predicted rows.
- **`mloop sample create --name <model> --size` refuses a number below 1** (exit code 1), as it did with `--from`. It answered `"sampled": 0` and wrote no file. Give 1 or more, or leave the option out.
- **`mloop update` refuses a copy that belongs to a tool manifest (`dotnet-tools.json`) or is a build output** (exit code 1; for a build output `--check` too). It said it had updated them, and had updated or installed the global tool instead. Run `dotnet tool update mloop` in the manifest's folder; install the published tool in place of a build output.
- **`mloop predict` without `--json` refuses a model whose experiment record is damaged** (exit code 1, naming the file). It scored the rows without knowing the training columns. Restore the file.
- **Of two input columns whose names differ only in letter case (`plan` and `PLAN`), the one spelled as in training is read**, in every way of asking. `mloop predict --json` and `POST /predict` read the last one, and `mloop predict` the first or the exact one. Send each column once.
- **Training refuses a table with two columns whose names differ only in letter case** (`mloop train`: exit code 1 · a `POST /train` job fails), as it refuses two of one name. The model it made could not be given both columns: `mloop predict` failed and `--json` answered wrongly. Rename one of them, and train such a model again.
- **`mloop prep plan --set` refuses a step type there is none of** (exit code 1, naming the types). It was written to `mloop.yaml`, and the next training run failed on it.
- **With `integrity: refuse_changed_model`, an image-anomaly model whose patch bank changed after its promotion is refused** (exit code 1 · 409), as other models are. Promote the experiment again.
- **A labeled file in which every number column has another name than in training is refused by `mloop threshold`, `calibrate`, `explain` and `gate:` data** (exit code 1; the promotion is refused), naming the columns the model reads. These four read such a file by the position of its columns, and gave the figures of a file named as in training; they refused it already when only some of the columns, or a text column, had another name, and `predict` and `evaluate` refused it in every case. Name the columns as in the training data.
- **A value `//` in a cell or in a JSON row is a value**, in a file whose lines do not start with it and in `mloop predict --json` and `POST /predict` rows: such a row is answered. It was left out without a word. A recommendation model asked only about a user or an item it was not trained on — `//` among them — refuses the request as every such request now is (below).
- **A line of nothing but white space (spaces, tabs) inside a table or at its end is no row**, as a blank line is not. `evaluate`, `explain`, `info`, `sample create --from` and others counted it as a row of empty values (one row more than the file holds, and its empty cells among the figures).
- **A recommendation model asked only about users or items it was not trained on refuses the request as the caller's to change** (exit code 1 · `POST /predict` 400, was 500), naming the rows and whether the user or the item was not seen. It said "every defining output field came back null … a degenerate model". Where other rows are answered, those rows have no answer as before, and `warnings` now names them. Ask about users and items the model was trained on, or train again with rows for them.
- **`POST /train` and `mloop train` refuse a `testSplit` (`--test-split`, `test_split`) of 1 or more, or below 0, for a clustering or anomaly-detection model** (400 · exit code 1), as they refuse it for the other tasks. The job was accepted and failed with ML.NET's own text (`testFraction must be between 0 and 1 (exclusive). (Parameter 'testFraction')`). 0, holding nothing out, is still taken for these two tasks.
- **`POST /evaluate` on a file that holds no table — a zip of other files — is a 400**, naming the file. It was a 500 whose text carried the server's full path to the file.
- **`mloop predict` of a model whose `prep:` has a `normalize`, `scale` or `fill-missing` (mean) step answers each row from its own values**, as `POST /predict` answers it. Such a step is fitted inside the model, on the training rows, for binary and multiclass classification and regression; `predict` (with and without `--json`) also fitted it again on the file being scored, so a row's answer moved with the other rows of the file and the model scaled the scaled value once more, and the predictions file showed the changed values in place of the input. Answers to such files differ from before (they were wrong). A task that applies the step to its training file (clustering, anomaly detection) still has it applied to the file. The prepared copy is no longer written beside the input file (`<name>_prep.csv`, by `predict` and `train`). (0.55.2 already carried this fix.)
- **`mloop info` reads a yes/no column that is the only one of its kind as `Boolean`** (`columns[].dataType`, and the column table); it said `Numeric`. Of two columns whose names differ only in the white space around them, each is shown with its name as written (`" cancelled"`) and its own type, in `info` and in `analyze profile` (which listed one of them).

### Added

- **`docs/CONSTITUTION.md` states what MLoop is and is not**: its identity and scope, the order in which it trades qualities off (no silently wrong answer first), which changes are made and reported and which are discussed first, and where it is not going. The README and `docs/ARCHITECTURE.md` mission sentences now point to it.
- **An image-anomaly answer names its model, and the server logs it.** `modelSha256` is the patch bank's SHA-256 (in `mloop predict --json` and `POST /predict`) — an image-anomaly model's `model.zip` is a header every such model shares, so its hash named no model. In `mloop serve` each picture is answered with its `imageSha256` and the `predictionId` it was logged under (score as the output), as image-classification and object-detection answers are; a logging failure is a warning, never a failed answer. Feedback on those answers is not read as accuracy — a score is never «the same» as a word like `anomalous`, and the model makes no decision to compare with — so `feedback metrics` reports none and `trigger check` says `accuracy_threshold` does not apply, where 30 such entries would otherwise have read as an accuracy of 0 % and recommended retraining.
- **`production/metadata.json` records `fingerprint`** (`fileName`, `sha256`): the file that decides the model's answers as the promotion left it — `model.zip` for most models, `patch-bank.bin` for an image-anomaly one. `modelSha256` keeps meaning `model.zip`, so an earlier MLoop reading a new slot judges it as before; `GET /info` shows the new field. `MLoop.Core`: `ModelFingerprint.Of(modelPath)` returns that file and its hash, and `ModelIntegrity.Check(modelPath, warn)` is what every load does first — refuses a changed production model when the project asks, otherwise says so through `warn`.
- **`mloop trigger check` and `GET /trigger` have a seventh default condition, `error_change`: the error of a model that answers a value changed for the worse while it was in production.** `error_rise` compares the feedback error with the held-out error, so it needs many rows after a change before its interval clears the ratio; `error_change` reads the same feedback as a sequence, in the order the answers were given, through a change detector (ADWIN2 over rows weighted by their feedback weight), and is met while the most recent change it found is upward. On constructed streams over five public regression tables an abrupt change was found in a median of 2 days of feedback where `error_rise` took 9; unchanged streams of 50,000 rows did not meet it. It stands beside `error_rise`, which still sees a gap present from the first answer. What it cannot see — labelling that favours some answers without recording their weights, a kind of answer never labelled, a very thin weighted sample — is in the guide. It applies where `error_rise` does; for a class answer it shows `n/a`. In the library: `ConditionType.ErrorChange`, `RetrainingDefaults.ErrorChange()`, `MLoop.Ops.Services.ErrorChange` and `WeightedAdwin`.
- **Feedback records when its answer was given** (`predictedAt` in the feedback files, `mloop feedback list --json` and `GET /feedback`; `FeedbackEntry.PredictedAt`), read from the prediction's log line on both `mloop feedback add` and `--from-file` (and `POST /feedback`). Feedback recorded before has none; `error_change` leaves it out and says how many. `ValueError.Rows` carries the rows the feedback error is read from.

- **What a program can rely on between versions is written down** (`docs/AI-AGENTS.md`): a field of `--json`, HTTP and MCP answers keeps its name, type and meaning; one that has to change is listed under *Breaking for readers* in the release notes with what to read instead, and the build compares the recorded answers with the last published version.
- **`mloop update --json`**, with or without `--check`: `currentVersion`, `latestVersion`, `updateAvailable`, `install` (how this copy was installed), `command` (what updates it) and `updated`.
- **`GET /feedback` has `experimentId` and `interval`**, as `mloop feedback list --json` has.

### Security

- **The tool no longer ships `Microsoft.Bcl.Cryptography` 10.0.2** (GHSA-jhxf-6qff-p2jg / CVE-2026-128145, a .NET denial of service fixed in 10.0.16). It came in through the JWT token packages, which ask only for 10.0.2 or later; the package is now held at 10.0.16, and the ASP.NET Core and `Microsoft.Extensions` packages move to 10.0.16 with it. On .NET 10 that assembly forwards almost everything to the runtime, so the fix that matters is the runtime's: **update the .NET runtime that runs `mloop` to 10.0.16 or later** (`dotnet --list-runtimes`), whichever MLoop version you run.

### Changed

- **Automatic promotion compares the new model with production on the same rows when the project has any** (`mloop train`, `POST /train`): production's answers whose feedback recorded a weight, else the `data.test` file declared in `mloop.yaml` — at least 30 effective rows, without rows the new model was trained on. It is promoted only when it is clearly better there (95% interval); otherwise production stays, and `keptInStagingReason` gives the numbers. Before, each model's score on its own held-out rows decided, so after the data moved a retrained model that fitted it could be kept out by the old model's higher number. With no such rows, and for forecasting, the recorded scores decide as before; `gate.no_worse_than_production` is unchanged. A project that declares `data.test` may see a model stay in staging that a slightly higher recorded score used to promote; `mloop promote <exp-id>` promotes it.
- **`error_rise` says what judges a classifier instead** (`mloop trigger check`, `GET /trigger`): `accuracy_threshold`, and `mloop evaluate --against` on labeled rows. The condition still does not apply to a class answer; the GUIDE now gives the measurement behind that. No decision changes.
- **The architecture guide describes the server and the locks as they are.** `docs/ARCHITECTURE.md` §3.3 · §3.4 said `mloop serve` only listens and that commands in one project need no locks; they now say what the server does (logs answered rows, reloads a promoted model, runs training jobs one at a time), that a project has one server, and which writes in a project are kept whole by a lock. Experiment paths in the guide read `models/<name>/staging/`.
- **`mloop --help` lists the commands by where a project uses them** — start a project, look at the data, train and judge, put a model in production, answer with it, watch it and retrain, pretrained encoders, the tool itself — one line each within 80 columns; the banner of a bare `mloop` uses the same groups. `prep` and `preprocess` say how they differ (built-in steps declared in `mloop.yaml` · your own C# scripts), and `train` no longer says it uses AutoML. A command's own `--help` is unchanged.
- **`RuntimeDefinition` (MLoop.Core) declares its download size per platform**: `DownloadSizeMB` (runtime identifier → MB) is required, and `ApproximateSizeMB` is now read-only — the download on this machine's platform. Code that builds a `RuntimeDefinition` sets `DownloadSizeMB` instead of `ApproximateSizeMB`.
- **`MLoop.Core`: `ScoringModel.Load` takes a warning sink** (`Action<string> warn`, after the model path), and `ForecastReplayService.ComputeForecastAsync` takes one after the experiment id. The load says through it what must be said beside the answers — today, a production model that changed after its promotion. Migration: pass where your host reports warnings (a logger, a console); `_ => { }` keeps the old silence.
- **`MLoop.Core`: `ImageAnomalyScorer.Open` and `ImageAnomalyFolderEvaluation.Evaluate` take a warning sink** (`Action<string> warn`, after the model path), as `ScoringModel.Load` does. Migration: pass where your host reports warnings; `_ => { }` keeps the old silence.

### Fixed

- **Weighted binary metrics include `auprc`** (`mloop evaluate --weight`, `POST /evaluate` with `weight`, and the test metrics of training with a weight column): the weighted metrics left it out, so a weighted answer had one metric fewer than an unweighted one. Rows of one class leave it out, as they leave out `auc`. It is ML.NET's estimator with each row counting by its weight; on scores that tie, rows of one score are one step, where ML.NET's own number depends on the order it read them. `POST /evaluate` with a `weight` column the file lacks answers 400 naming the column, as `mloop evaluate` refuses it; it answered 500.

- **More failures name their cause in the caller's words.** `mloop compare exp-001 exp-001 --json` compares the experiment with itself, as without `--json` (it failed with `An item with the same key has already been added`). A JSON data file that does not parse says where it stops being JSON, and that one ending inside an object or array may be cut off, instead of the parser's text (`… LineNumber: 0 | BytePositionInLine: 24.`) — takes FilePrepper 0.15.2. `mloop predict` without `--json` names the row and the column of a number it cannot compute with when no row has an answer, as `--json` does; it reported a degenerate model. A `POST /train` job whose `labelColumn` (or user, item or weight column) is no column of the file fails naming the columns the file has.

- **A number column with `NA`, `N/A` or `?` in some cells is recorded as a number column.** Training read those cells as missing, but the model's record called the column text, so answers could be refused or warned about. Train such a model again to correct its record.
- **A text cell in a number column is read as missing by every model.** For a ranking model, and in a project with `prep:` steps, such a cell changed the width of the model's input and the request failed.
- **`mloop info` reads a file with two extra columns of one name**; it failed on it.
- **`mloop evaluate --against` with no row both models can be compared on says so**, in place of figures that are not numbers.
- **`mloop export onnx` leaves out a column that only its spelling tells from one of the model's** (`PLAN` beside `plan`); it became an input of the graph.
- **A number too large for the model is the caller's error when there is no answer for it** (`POST /predict`: `400` naming the row, the column and the value). It was a `500`. Beside rows that have an answer, `warnings` names it.
- **Refusals name your file and the next step**: a schema mismatch named a temporary copy of the file; an unknown experiment, job or rollback target, a request field there is none of, a weight column the file lacks, and a test file that is not there now say what lists them or where a path is looked for; a file that is no table, or has no rows, is described in MLoop's words; a damaged record or a changed model no longer comes with advice about YAML syntax.
- **`mloop predict` says when the preprocessing steps of `mloop.yaml` could not be applied** (an unknown step type, a parameter that is missing): the rows are answered as they are, as before, and `warnings` gives the step's fault. With a production model that changed after its promotion and an `mloop.yaml` that cannot be read, `mloop serve` says that it does not know whether such a model is to be refused.
- **A weight no trainer can use is refused before the search**, naming the row and what it holds, or the file's columns when the weight is none of them (`mloop train`, `POST /train`). Every trainer failed on it in its own terms. The same for a weight that is zero in every row, for a binary label that writes one class in two ways (`1` and `1.0`, `good` and `Good`, `yes` and `1`), and `mloop train --metric " "` is a metric not given.
- **A damaged file of the project is named over HTTP as by the commands**, and an `mloop.yaml` that cannot be read with its line: `GET /promotions`, `GET /drift`, `POST /rollback` and `POST /train` answered a `500` that named nothing. Neither adds the JSON or archive reader's own text any more.
- **`POST /evaluate` on a folder or workbook that cannot be read as a table, and a multipart request without its boundary, are the caller's error** (`400` with what to change). They were a `500`.
- **`mloop threshold`, `calibrate` and `explain` say where a relative path is looked for** when the data file is not found.
- **`mloop update` keeps the kind of installation it finds, and works on every platform the tool runs on.** It read the latest version from the release binaries whatever was installed, so on Linux arm64 and Apple silicon, which have no release binary, it always failed and blamed the network; it now asks nuget.org for a .NET tool. A copy installed with `--tool-path` was taken for a release binary and its launcher overwritten with one, while `dotnet tool list` went on naming the old version; it is now updated with `dotnet tool update --tool-path`. On Windows `dotnet tool update` ended in "The file exists" because `mloop` was running; it now succeeds. An update that leaves the old version in place, a tool of a manifest and a build output are reported with a non-zero exit code and what to do, and "no binary for this platform" is no longer reported as a network failure.
- **The error in `--json` output keeps names in square brackets.** `mloop predict --json` on a row without text said "… in ." where the terminal said "… in [Text].": the brackets were read as terminal markup.
- **What training, evaluation and the registry warn about reaches the program that asked.** A damaged state file (an unreadable production pointer or experiment index) was told to stderr only; it is now in the `warnings` of `--json` documents that have them, and the server writes it, with everything else the model lifecycle says, to its own log. A column name with square brackets in a warning is shown as written.
- **Rows to predict with no value in any input column are refused in a sentence that says so**, naming the rows and the columns, without advice about column names that are right. A `--json` error whose cause ends in a path closes it before the tip ("… none.csv. A relative path …"). `MLoop.Core`: the refusal is an `EmptyInputRowException` (an `ArgumentException`, as before), also for a text model's row without its text, and `InputRowCheck` is the rule.
- **Every refusal of the HTTP API has a JSON body.** A content type, method or path the server does not take was answered with a status and no body; `POST /train` without a body with a page of plain text and a stack trace; and outside development a request body with an unknown or mistyped field with a bare `400`. The message for a body that is not JSON gives the line and position instead of the parser's text, and a failure inside the server (`500`) points at the server's log instead of sending the stack trace.
- **`POST /predict` with no body, or with JSON that is not a row, is the caller's error**: `400` that names what was sent and what to send. It was a `500` with the JSON library's text.
- **A refusal the HTTP API writes as a problem document has its reason in `error` too**, beside `title`, `status` and `detail`, so one field gives the reason of every refusal.
- **Every failure under `--json` reaches stdout as a document.** `mloop analyze <aspect> --json` with no data file outside a project, and `mloop encoder install <unknown> --json`, wrote their reason to stderr only; `mloop train --json` with a failing `prep:` step and `mloop features select --json` without a change left nothing on stdout. `mloop info --json` has its reason in `error` too, beside `errors`.
- **An error names what is wrong in your terms.** An option given a value of another kind says what it takes (`--time takes a whole number, not 'abc'.`) instead of a .NET type; an `mloop.yaml` that cannot be read gives the line, the column and what belongs there instead of the YAML parser's text; `mloop serve --port` outside 0 to 65535 is refused before the server starts; a misspelt option is answered with the nearest one under `--json` too; and the HTTP `404` for an experiment names the request that lists them.
- **A promotion that cannot be recorded does not happen.** With a damaged promotion history `mloop promote`, `rollback` and `POST /promote` failed after production had already changed; the history is now read first.
- **A damaged record or state file is named**, with what to do, instead of the JSON reader's text (experiment records, the promotion history, the drift profile, the threshold and calibration beside a model). A workbook that cannot be read is named too.
- **`mloop train` ends when no trial's metric can be computed**: it tried on past its time budget and `--max-trials`, without end. A `prep:` step on a column training does not have is named at once, rather than as the failure of every trainer.
- **`gate:` data that cannot be scored refuses the promotion as any rule that cannot be judged** (exit code 1 · 422, `force` overrides it); `POST /promote` answered `500`.
- **`mloop drift`, `trigger check`, `GET /drift` and `GET /trigger` read a log in which a row has a column twice in different letter case.** One such row, answered and logged, made all four fail from then on.
- **More failures say what to change**: a file without a column the model reads, in `threshold`, `calibrate`, `explain` and `gate:` data (a file that names every number column otherwise is newly refused there — under *Breaking for readers*); `POST /feedback` without `predictionId` or `actualValue`; `sample create --rows` and `token --expires-hours` below 1; a weight column that does not hold numbers. `POST /evaluate` with a `weight` or `sliceBy` column the file lacks is a `400`, not a `500`. A failure no command expected prints its message, also in the `--json` document, instead of a stack trace.
- **A label column whose name is written in another letter case is found** by `evaluate`, `threshold`, `calibrate` and `explain`. A recommendation model is scored on a file whose ratings are all 0 or 1; `testMetrics` was empty.
- **`mloop predict` and `evaluate` find the model's input columns when a file writes their names in another letter case** (`Plan` for `plan`), as `--json` and `POST /predict` already did; `mloop predict` ended in "Could not find input column". A file with a header and no rows is answered with no rows there too: exit code 0, a warning and an empty output file.
- **A model loaded while a promotion replaces it is read whole.** The model and the files beside it (calibration, decision threshold) are read one after another; a promotion in between could pair one model with the other's threshold until the next load, or make the load fail while the folder was being renamed. A load that meets a promotion now reads again (`mloop predict`, `evaluate`, `serve`).
- **A `POST /predict` answer always names the experiment whose model gave it.** The request read which experiment production is, that experiment's record and the model one after another; a promotion in between answered with the new model under the previous experiment's id, input schema and hash. A forecast replayed one experiment's series through the other's model the same way. The reads are now made as one, and made again when a promotion comes between (`POST /predict`, `mloop predict` for a forecasting model). `mloop predict` reads production's experiment when it starts and its model only after the rows were read and checked: a promotion in between gave every answer of a run under the other experiment's name and hash (measured: 34 of 36 runs while promotions came every few milliseconds). A run whose production changed while it read now gives nothing — no file, no `--json` answer, nothing logged — and says so (exit 1); `--experiment` names the model and is not affected. `MLoop.Core`: `ProductionSlot.Pointer`. In `mloop serve`, a forecasting, object-detection or image-anomaly answer reads which experiment answers, its model and its hash as one in the same way (they were read one after another, as table rows were).
- **A training run that is stopped or fails keeps the trials it finished** (`trials.ndjson`, `leaderboard.json` and the ranked table of `report.md`). `mloop train` ended with Ctrl-C left an empty experiment folder that `mloop list --all` did not show; it now stops inside the fit, records the experiment as failed, says so and exits with 130. A cancelled or failed `POST /train` job recorded its experiment, but without its trials.
- **`mloop trigger check` describes `feedback_count` as what it counts** — every feedback entry recorded for the production model's answers, not only those since the last training as "new feedback entries" said (`GET /trigger` alike). The `MLoop.DataStore` and `MLoop.Ops` READMEs no longer show an installation command and examples for packages that are not published; they name the commands and endpoints that reach them.
- **A `POST /train` job with no time limit estimates its budget from the data, as `mloop train` does.** With no `timeLimitSeconds` in the request and none in `mloop.yaml`, the job spent the fixed default of 300 seconds — while `GET /status` reported the budget as "auto" and `mloop train` on the same project estimated it and finished in seconds (a 300-row table: 13 s by the CLI, 300 s as a job). Both now decide by one rule: no time limit, no trial limit, a table. The estimate ranges from 30 to 1,800 seconds by the table's size, so a large table without a limit can now train longer than the 300 seconds it used to stop at — give `timeLimitSeconds` to bound it.
- **A label with many values under `binary-classification` names the way to change the task where you are.** The refusal said the task is set by `mloop init --task` or `task:` in mloop.yaml; `mloop train` takes `--task` itself, and it now says `--task regression` (or `--task multiclass-classification`) on the command, and a `POST /train` job's refusal names the request's `task` field.
- **`mloop evaluate` on a file without the label column says so.** It printed "Schema validation passed", then "Specified label column 'price' was not found" with advice to change the label in mloop.yaml or run `mloop train --label` — advice for training, which changes what the model answers rather than what the file holds. It now says the file has no column `<label>`, the label the experiment was trained to answer, and points at `mloop predict` for rows without labels.
- **`mloop promote` suggests commands that run.** Its next steps named `mloop info --name <model>`, which takes a data file and no model name and failed with "Required argument missing"; it now suggests `mloop status`. A test parses every next step `train` and `promote` suggest against the CLI.
- **A bare `mloop` shows its banner and exits with 0.** It went on to report "Required command was not provided", print the same command list a second time and exit with 1.
- **The training settings of an image-anomaly run say what it does**: `Test Split` is the share of pictures held out of the bank (10%, none under 10 pictures) rather than the `test_split` it does not read, `Label Column` is "none" rather than `Label`, and `Metric` says nothing is searched for. A new image-anomaly model in `mloop.yaml` no longer gets `label: Label`. A table task that learns without labels (anomaly detection, clustering) shows "none" where it showed an empty label.
- **Runtime sizes are the download on your platform**: `mloop runtime list`, `runtime install` and the "requires … runtime" refusal said ~100 MB for libtorch everywhere (the package is 43 MB on an Apple-silicon Mac, 76 MB on Windows, 128 MB on Linux) and ~120 MB for ONNX Runtime (152 MB), and now say "download" beside the figure, which is not the size on disk.
- **`mloop runtime install tf` on a platform TensorFlow has no build for says where it runs and what runs here instead**, as `train` already did, rather than "is not available for osx-arm64".
- **The guide says how a multipart form carries pictures** to `POST /predict` and `POST /embed`: every file part is a picture, whatever its field name, in the order sent.
- **A production model that changed after its promotion is warned about on every path that scores with it** (when `integrity: refuse_changed_model` is off, as by default). Before, only `mloop predict` on a file and the server's model cache said so; `mloop predict --json` (its `warnings`), `mloop evaluate` of the production model, a forecasting model's predictions (on the command line and from the server) and an in-process `PredictionService` scoring a model file used the changed model without a word. The warning now comes from the load itself, as the refusal already did.
- **An image-anomaly production model whose bank changed after its promotion is warned about, or refused under `integrity: refuse_changed_model`.** Opening the bank did not pass the integrity check, and the check compared only `model.zip`, which an image-anomaly model does not answer with. Slots promoted before `fingerprint` was recorded are judged as before.
- **A row with an empty label is not scored** (`mloop evaluate`, `threshold`, `calibrate`, `explain`, `POST /evaluate`, the `gate:` data), as training does not learn from it. For a binary model the empty cell was read as the negative class and the row counted for or against the model, with nothing said. The commands now say how many rows they left out (a `warnings` line in `--json` and `POST /evaluate`), a slice's `rows` are the rows it was scored on, and a file with no label in any row is refused (*Breaking for readers*). Choose a threshold or a calibration again if its file had such rows.

## [0.55.2] - 2026-12-09

### Fixed

- **`mloop predict` on a file answered a model with `prep:` statistical steps (`normalize`, `scale`, `fill-missing` with `mean`) by the other rows of the file.** The model fits those steps itself on its training rows; `predict` fitted them again on the file being scored and the model then applied its own on top, so a row's answer changed with the rows around it and differed from `predict --json` and `POST /predict`. `predict` now applies only the steps training applied to its file. A model that took such a step into its training file (a task without in-model steps, or a model trained before them) still has it applied, as training did.
- **Two runs of `mloop predict` or `mloop train` on one file at the same time could read each other's half-written preprocessed copy** — some answered fewer rows than the file holds and exited 0, or failed. The copy was written beside the input file under one name; each run now writes its own temporary copy, and nothing is left beside the input.

## [0.55.1] - 2026-12-07

### Fixed

- **A binary model whose label is written `+1`/`-1` or `+`/`-` answered every row with the other class's name** (`mloop predict`, `--json`, `POST /predict`, the prediction log, `evaluate`'s confusion table, the ONNX manifest's `classes`; since 0.31.0). The model itself was right, and so were `evaluate`'s metrics, which do not read names — so nothing showed it. Such a label is read as a Boolean, in which `+1` is true, while the names were given in alphabetical order, in which it comes first and was taken for false; the same held for any pair of yes/no words on which the two disagree. The names now follow what the loader reads. **Models already trained answer correctly with this version, without retraining.** What was recorded under the swapped names stays as it was: predictions logged before the update (and the feedback accuracy computed from them), a threshold set with `--precision-of` naming one of the classes, a `gate:` class limit, and exported ONNX manifests — set or export those again.
- **A multiclass answer is written as the training data wrote the class** (`PredictedLabel`, the `Score.<class>` columns, the keys of `probabilities`, the confusion table, the ONNX manifest). A label of `1.0`/`2.0`/`3.0` was answered `1`/`2`/`3`, so an answer confirmed and added to the training data was a value the data did not hold. `1` and `1.0` are still one class, named by the spelling the data uses most. The spelling is recorded at training (`classSpellings` in the experiment's schema): a model trained before answers as it did until it is retrained.
- **A yes/no label written several ways (`yes`, `no` and a `YES`) is answered in the data's own words** — the usual spelling of the class — not `True`/`False`, which a retraining on confirmed answers then refused as extra classes.
- **The confusion table of a multiclass model with a numeric label names its classes** (`mloop evaluate`, `POST /evaluate`, `gate:` `limits`): they were `class_0`, `class_1`, …, in the trainer's order, which said nothing about which class was which.
- **A labeled file that holds only one of a binary model's classes is read by the model's own label values** (`mloop evaluate`, `threshold`, `calibrate`, `explain`), not by a rule that needed both classes in the file. `evaluate` refused such a file for a label like `on`/`off`; and for `+1`/`-1` one empty label cell was enough to score every row against the other class.
- **The ONNX manifest says what `PredictedLabel` holds for a numeric multiclass label**: the class itself, as a number. It said a position in `classes`, which is in the trainer's order — read that way, the graph's answer was another class.
- **A multiclass model whose classes are written as numbers has the promotion floor of one whose classes are words** (`mloop train`, `POST /train`, `mloop promote`). The number of classes and the share of the most common one were recorded only for a label read as text, so with classes `1`, `2`, `3` the floor was 0: a model that answered the most common class on every row (`macro_accuracy` 0.333) went to production by itself, where the same data with `a`, `b`, `c` kept it in staging. Counted when the model is trained — a model trained before keeps the old floor until it is trained again, so check one already in production with `mloop evaluate`.

## [0.55.0] - 2026-12-07

### Added

- **`DELETE /jobs/{id}` cancels a training job** (admin). A queued job is cancelled at once; a running one answers `202` and stops inside the fit it is running — a trainer search or a deep-learning fit — then reads the new status `Cancelled`, with production unchanged and any experiment it had begun kept in staging as a failed one. A job already deciding its promotion answers `409` and completes. Before, a job could only be stopped by stopping the server; each job now trains in its own ML.NET context, which a cancellation takes down without touching the next job.

### Changed

- **The GUIDE's public-corpus scores name where each corpus's data is distributed.** The source line under the text-task scores now gives the data address of Few-NERD, SQuAD 1.1, KLUE and NSMC, the author of NSMC, and that the distributors' pages carry the licence statement and no other copyright or disclaimer notice.
- **A text training run that cannot learn from its table is refused before it starts** (`mloop train`, `POST /train`; text classification, sentence similarity, NER, question answering), and no experiment is made: a column the model reads holding letters it cannot read for more than half of its characters (Korean, Chinese, Japanese, Cyrillic and similar text — the pretrained models read only Latin-1), a NER row whose tags do not match its words (named by its row number, with its words and tags), a question-answering table with no column saying where each answer starts, and a text column empty in every row. The refusal names what to do next — for Korean classification and similarity the multilingual encoder route, with the commands. Before, such text was warned about and trained for the fixed epochs — a Korean three-class table given to text classification trained on its punctuation and was promoted at 0.69 accuracy — a tag-count mismatch failed after the experiment was made with «Specified argument was out of the range of valid values», and an empty text column failed in the table reader with advice about commas. **A run that trained on such text before now needs `--allow-unread-text`** (`"allowUnreadText": true` in `POST /train`), which trains it as before, with the warning.
- **`POST /predict` refuses a row that carries none of the model's columns, and a row with no text for a text model** (text classification, sentence similarity, NER, question answering), with 400 naming the rows and the column. Such a row was answered when another row of the request carried the columns, with a warning that they were read as missing — a NER tag for a sentence of no words, an answer from a passage with no question, a class at confidence 1.0 from a classifier that reads one text column through an encoder. A row that carries some of a model's columns is read as before.
- **`POST /evaluate` evaluates a picture model on a folder**, as `mloop evaluate <exp-id> <folder>` does: `testDataPath` names a folder in the project (a folder dataset uploaded with `POST /datasets`). Image classification answers its metrics and confusion counts, object detection its mAP, and image anomaly its metrics with the new `normalClasses` and `anomalyClasses` fields (a new `normalClass` body field names the normal subfolder, as `--normal-class`). Before, a folder was a `400` "Test data file not found". A `weight` or `sliceBy` on a folder, and an `against` for image anomaly, are a `400`; `mloop evaluate` now refuses `--weight` on a picture folder and `--weight`, `--slice-by` and `--against` for image anomaly instead of ignoring them.
- **A table whose column is read through a text encoder is refused before the data is read when the encoder cannot run** (`mloop train`, `POST /train`): ONNX Runtime not installed, or the encoder named under the column not installed — the refusal names the columns and the commands to install what is missing. Before, the run made its experiment and failed when it first embedded the column.
- **The retraining loop names its next command.** `mloop sample create --name <model>` ends with the `mloop train --data <training file> <sample>` line that retrains on the sample together with the training file (with `--weight` when the sample is weighted) — it said only that the dataset was "ready for retraining", and plain `mloop train` reads the original file alone and reports the same model. `mloop train <file> <another file>` now says that several files go in `--data`, with the line to run. The comparison `mloop train` prints against production says that each model's scores are on its own held-out rows, not the same rows, and gives the `mloop evaluate <experiment> --against production` line that compares them on one file. `mloop trigger check` prints the reason under its table when a value is past its threshold and the condition is still not met (`69.8%` against `< 70%`, not met: the value's 95% interval reaches the other side) — the sentence was in `--json` only. `mloop feedback add` ends by naming `mloop feedback metrics`, `feedback metrics` names `mloop trigger check`, and `trigger check` names what to do when nothing calls for retraining yet (keep logging and recording feedback; `mloop sample create` to retrain anyway). `mloop evaluate <experiment> --against <other>` ends with the next step: `mloop promote <experiment>` when it is better on the rows, keeping the other when that is better (`mloop rollback --to` when the one evaluated is production), more labelled rows when they cannot be told apart. Output only; no decision changes.
- **The documentation says why a forecasting model has no feedback condition, and what its band held on random walks.** The GUIDE gives what `error_rise` did on generated series with nothing changed (it fired on 19% to 35% of random walks forecast 30 or 100 points ahead) and why a horizon under 30 can never be judged by it; `docs/PREDICT-RESPONSE.md` adds that the band stated at 0.95 held 0.89 of the points 100 ahead on 1,460 generated random walks. Nothing in the product changed.

### Fixed

- **Text and image classifiers report their confusion counts, and a gate's class limits judge them** (`mloop evaluate`, `--json` `confusion`, `gate:` `limits`, `mloop validate`). Their evaluation scored the metrics but always left `confusion` empty, so the rows of a class answered as another could not be read, and a class limit refused them as having no classes. An image classifier's gate set is a folder of pictures, as `evaluate` reads it; `--slice-by`, `gate.slice_by` and `gate.weight` refuse on a folder instead of failing on it.
- **A table converted from a workbook, Parquet, JSON, SVMlight or XML file gives its text in one Unicode form (NFC), as delimited text already did** — takes FilePrepper 0.15.1. A category or column name written as its letters (NFD, the form many files written on macOS hold) stayed in that form after conversion, so the same table read from such a file did not match itself read from CSV: `evaluate` of a model trained on the CSV scored R² −1.09 instead of 0.9997 on the same rows given as JSON, with no warning.
- **A deep-learning training whose pretrained weights ML.NET fails to download now fetches them itself and trains again** (text classification, sentence similarity, NER, question answering, object detection). ML.NET's downloader fails on large files with an abandoned-mutex error (dotnet/machinelearning#6980) — the 496 MB question-answering encoder on a clean Linux machine, even with nothing else running — and the run ended telling the user to fetch the file by hand. MLoop now downloads the file ML.NET named into the folder the trainer reads, and the remedy is printed only when that download fails too.
- **NER no longer learns the word after a short name as part of the name** (`mloop train --task ner`, `POST /train`). ML.NET's trainer widens a sentence's tags to one per token, and in a sentence of at most four tokens where a word is cut into several (`Oslo rocks`, `B-LOC O`: `Os` · `lo` · `rocks`) it read back the tags it had just written: the sentence trained as `B-LOC B-LOC B-LOC`, and the model answered `B-LOC B-LOC` for such sentences. Training now hands the trainer its tags already one per token, by the trainer's own rule, so the widening never runs. On synthetic two-word sentences (300 to train, 60 held out, six epochs) the word after a name cut into three or four tokens was tagged correctly in 0 of 40 held-out sentences before and in 40 of 40 now (entity F1 0.77 → 1.0 on the set made of such names); names cut into five or more tokens, names the tokenizer does not cut and longer sentences were tagged correctly before and still are. **A NER model trained on short sentences before this release should be trained again.**
- **A retraining sample built from logged predictions carries only the model's columns** (`mloop sample create --name`, `POST /samples`). A field a client sent that the model was not trained on was written as a column of its own, and the `mloop train --data` line the tool printed then refused the sample, whose columns no longer matched the training file's.
- **`mloop encoder install` says the size of the download** in its progress line once the server gives it (`Downloading multilingual-minilm (470 MB)`). The size was in a column a console that is not a terminal does not show, so a log or a container read only a percentage of several hundred megabytes.
- **Changing a model's production slot is one step at a time across processes** (`mloop promote`, `mloop rollback`, the automatic promotion at the end of `mloop train`, `POST /promote`, `POST /rollback`, and a training job's promotion). Promotion and the backup taken before it now run under a per-model lock (`.mloop/temp/locks/<model>-production.lock`), and the promotion history is replaced whole instead of rewritten in place. Before, eighteen `mloop promote` processes started together ended with four failures (the backup folder, named to the second, and a temporary file were used by two processes at once) and six of the fourteen successful promotions missing from `promote --history`; a process that died while writing the history left a cut file. A promotion that waits more than 30 seconds for another one stops and names the lock file.
- **A promotion stopped half way leaves production as it was** (`mloop promote`, `mloop rollback`, the automatic promotion of `mloop train`, `POST /promote`, `POST /rollback`). The slot was replaced file by file with its pointer last, so a Ctrl-C after the first file left the new model answering under the previous experiment's pointer, schema and calibration until the next promotion. The new slot is now written beside the old one (`models/<model>/production.incoming/`) and swapped in with two directory renames; a change stopped between them is finished by the next promotion, rollback or backup, or by the next read that finds no slot. A file put in `production/` by hand no longer survives a promotion. `mloop threshold` and `mloop calibrate` write the production copy of their file under the slot's lock and only while production still serves that experiment — before, one that ran during a promotion could leave its file beside the next model.
- **A second `mloop serve` on a project that already has a server refuses to start**, naming the server that holds it (process, address, since when), and exits with code 1. Before, it started: it marked the first server's running training job failed (interrupted) on disk, and both servers' runners took the queued jobs, so a job could train twice. A project has one server, claimed by a lock held for the server's life (`.mloop/temp/locks/serve.lock`, with `serve.json` beside it naming the holder); a server that stops or dies lets go, and the next one starts.
- **Prediction logs and feedback written by two processes at once no longer tear or lose lines.** `serve`, `mloop predict --log` and `mloop feedback add` append to the same day-files, each with a writer of its own, and .NET appends by seeking to the end once rather than with `O_APPEND`: two writers at once wrote over each other's bytes (measured on macOS: 24 of 9,600 log lines and 8 of 1,200 feedback lines torn, the rest of their bytes lost). Each append now holds a cross-process lock of its store (`.mloop/temp/locks/prediction-logs.lock`, `feedback.lock`), about 25 µs an append. Retention pruning is unchanged: it never removes today's or yesterday's file, which are the files appended to.
- **`evaluate` reads a file's categories in the spelling the model was trained on.** Hangul written as syllables (NFC) and as letters (NFD, the form files saved on macOS often take) is the same text in different bytes, and a model matches its categories by their bytes. `predict` already read a category written in the other form as the trained one; `evaluate` — and `threshold`, `calibrate`, `explain`, `evaluate --against` and `POST /evaluate`, which load a labeled file the same way — scored it as a category the model had never seen, so a model whose categories carried the signal fell from R² 0.995 to 0.002 on the same table in the other form, with no warning. Every reader that scores a file now writes its categorical values (and a label whose classes were recorded) in the model's spelling before scoring; a value the model never saw is left as it is. This covers a model trained on decomposed text by an earlier version as well.

## [0.54.1] - 2026-12-02

### Security

- **The server refuses the default signing key on an address another machine can reach.** `mloop serve --host 0.0.0.0` (any host but `localhost` or a loopback address) started with the built-in key and one warning in its log — and that key is public: `mloop token -r admin` signs with it on any machine, so anyone who could reach the address could train, promote, roll back and upload. The server now stops before it listens and says to set `Jwt:Key` (`Jwt__Key=<at least 32 characters>`); `mloop serve` says the same before starting it. Starting the API directly is held to the same rule (`--urls`, `ASPNETCORE_URLS`, the port-only `ASPNETCORE_HTTP_PORTS` / `HTTPS_PORTS`, `Kestrel:Endpoints`). `mloop serve` on localhost — the default — is unchanged and needs no setup. **If you serve on a network address without `Jwt:Key`, set one and issue tokens with `mloop token --key`.** That includes an image built from the Dockerfile `mloop docker` writes and started with plain `docker run`: it used to start on the built-in key and now needs `-e Jwt__Key=<secret>` (the generated compose file already required one). A server that fails to start now exits with a non-zero code (it exited 0, so `mloop serve` reported a clean run).

## [0.54.0] - 2026-11-30

### Added

- **`mloop predict <pictures> --save-images <folder>` writes a copy of each picture with what was found drawn on it** — an object detector's boxes with their labels and scores, or an image-anomaly model's distances as a heat map over the part of the picture the encoder read, tinted where they pass where the held-out normal pictures ended, the farthest patch outlined and the score written. A picture within normal stays clear. The originals are not changed, and a folder inside the one being read is refused. Drawn with SkiaSharp, already a dependency; ASCII labels use a built-in font, so a Linux install with no fonts draws them too (`MLoop.Core.Data.PictureOverlay`). Labels are placed so that none covers another, even when two boxes lie on the same object.

### Fixed

- **`mloop predict <picture>` scores one picture with an image-classification model.** A folder of pictures worked, but one picture file was taken for the data table itself: it was re-encoded as text and refused for a missing `ImagePath` column, with advice to add it to a temporary copy.
- **A folder whose name starts with `.` or `__` is not a class.** The guide said so, but the image-classification loader, `mloop info` and the class count read it as one, so pictures a tool had left there (a notebook's checkpoints, an archive's metadata) were trained as a class of their own.
- **`mloop train` trains a YOLO folder again.** Since 0.51.0 the check before a training run asked every object-detection folder for a COCO annotations file, so an `images/` + `labels/` dataset was refused («No COCO annotations file found») although the loader reads it. (`POST /train` and `POST /datasets` share the check.)
- **`mloop init --task image-anomaly` sets up an image-anomaly project.** It made an image-classification one — `datasets/images/<class>/` and a next step installing TensorFlow. It now makes `datasets/normal/` and names ONNX Runtime and an encoder; `mloop train` with no folder finds `datasets/normal/` (and no longer takes `datasets/` as a whole, where a labelled check folder would have been read as normal pictures). The README said image anomaly needs no runtime install; it needs ONNX Runtime.
- **`POST /predict` reads `scoreThreshold` from a multipart form.** A form field was ignored, so the answer came at the default threshold whatever it asked, and a value that selects no box was accepted. It is now used, or refused with 400.
- **`mloop predict` and `mloop evaluate` name a picture that cannot be read, and stop.** Image classification answered such a file with a class and a probability of zero, and object detection failed inside the run without saying which file it was. The pictures a CSV lists under `ImagePath` are checked the same way, and `predict` checks them before it loads the deep-learning runtime, so the refusal is all the screen shows.
- **`mloop export onnx` and `POST /experiments/{id}/export/onnx` work without a data file after a run whose data was prepared.** The experiment recorded the file the trainer read, which can be a copy made from the file you named — a composed copy of a table with decomposed Hangul, then split for `--balance` — outside the project or gone with the temp directory, and the export asked for `--data` / `"data"`. The experiment now also records the file the run was given before preparing it (`sourceDataFile` in its `config.json` — the file you named; for `mloop train` over several files, the file they were merged into), and the export reads the input columns from it when the training copy cannot be read and that file has every column the model reads. Experiments trained before this have no such record.
- **The README's Windows line for the standalone binary makes the folder it writes into.** `Invoke-WebRequest -OutFile "$HOME\tools\mloop.exe"` stopped on a machine with no `tools` folder; the line before it now creates the folder if it is missing.

### Changed

- **A picture training run that cannot succeed as meant is refused before it starts** (`mloop train`, `POST /train`): a runtime that is not installed or has no build for the platform (for a platform, the picture tasks that do run there are named), no ONNX Runtime or encoder for image anomaly, a class folder with no picture or pictures in one class only, a folder of normal pictures with none, a picture that cannot be read among the class folders or the normal pictures, and a COCO file that cannot be read as JSON (named with the line, where the run used to end in the parser's words and advice about CSV files), or that names a picture that is not there or a box that is empty or reaches more than 1.5 pixels outside its picture. No experiment is made. Before, an image classifier read a file it could not decode as nothing and said nothing — a class made of such files trained and promoted a model that never answered it — an empty class folder trained and promoted a model without that class, a wrong box was trained on as it was, one class ran to the end and failed in the trainer's words, and a missing runtime left a failed experiment. **A COCO set with missing pictures, which trained on the rest before, is now refused**; evaluation still skips them with a warning. `mloop runtime list` names what ONNX Runtime is used for.
- **`scripts/build-cli-local.ps1` takes its output directory as `-OutputDir` (or `MLOOP_LOCAL_BIN`).** It deployed to one fixed drive directory; with neither set it now writes to `artifacts/cli-local` inside the repository (ignored by git).
- **Training the same series twice on one x64 machine now stores the same prediction band: MLoop asks MKL for repeatable arithmetic before its first MKL call (`MKL_CBWR=AUTO`).** ML.NET's singular spectrum analysis runs on MKL, whose default gave the same input different low-order bits from one fit to the next (measured on two native Windows x64 machines, Intel and AMD, in a native Linux x64 container and in a translated one). On a series whose fit sits near a discontinuity this changed the forecast itself: on native Linux, trainings of one random walk stored a prediction-band scale of 0.5447 or 0.9070. **A forecasting model retrained after this change can store a different band than before** — on that series one Windows machine stored 0.5447 every time by default and 0.8708 now. The setting makes one machine repeatable; two different processors can still differ (set `MKL_CBWR=COMPATIBLE` if they must agree; that restricts MKL to its baseline instructions). A mode already named in the environment is left alone, and no value restores the previous behaviour: MKL reads a word it does not know as `AUTO`. Where there is no MKL build (arm64) nothing is set. A host process that has already used MKL before it first loads `MLoop.Core` is not affected by the setting. The setting covers every MKL computation in the process, time-series anomaly detection included; its results were not measured before and after. Speed: one forecasting training timed on an AMD and an Intel Windows machine showed no difference beyond run-to-run noise.

## [0.53.1] - 2026-11-26

### Security

- **`POST /predict` answers an image-classification model only for pictures sent by their contents.** A JSON row naming a picture (`ImagePath`) had the server open whatever file it named, with any token the server accepts. Such a request is now refused with 400, as object detection and image anomaly already refused it. Send the picture instead: base64 under `images`, or a file in a multipart form.

## [0.53.0] - 2026-11-23

### Added

- **`mloop trigger check` and `GET /trigger` judge a model that answers values by how far it is from the actual values.** A new retraining condition, `error_rise`, compares the RMSE of the feedback (answer against actual value, both numbers, weighted like the other feedback readings) with the RMSE the production experiment made on the rows it held out at training, and is met when the 95% lower end of the feedback RMSE is at 1.25 times that or more, on at least 30 effective rows. Regression, sentence-similarity and recommendation models had no feedback condition that read their error — `accuracy_threshold` says "does not apply" for them and `interval_coverage` reads only answers that stated an interval. A class or text model, a ranking model (which records no RMSE) get a line that says the condition does not apply. A forecasting model gets it for all four feedback conditions: its forecasts are not logged and carry no prediction id, so no feedback can name one, and `accuracy_threshold`, `interval_coverage` and `feedback_count` read `✗ NOT MET` for it before this change. The 1.25 comes from public regression tables: unchanged models read 0.87 to 1.18 times their held-out error on fresh rows, so a ratio of 1 would call a large unchanged feedback sample a rise. `FeedbackMetrics` gains `ValueError` (mean squared error, its spread, rows and effective rows) for the library. `mloop feedback metrics` prints the same error beside the held-out one (`Error, RMSE  2.64× the 1.845 it made on its held-out rows`, red once the rise is established) and `--json` gains `valueError`. `mloop trigger check --json` and `GET /trigger` list one more condition, and every condition gains `applies`: a condition about something the model does not do (accuracy of a value model, interval coverage or error of a class model) shows `– n/a` and `applies: false` instead of `✗ NOT MET`, which read as healthy.

### Fixed

- **`mloop feedback metrics` reads the answers of the experiment in production, as `mloop trigger check` does.** It counted the feedback of every experiment under the model name, so after a promotion the two commands told different stories about one model — a replaced model's drifted feedback could make the new model's intervals look too narrow in `feedback metrics` while `trigger check` found them holding (49.6% against 92.0% in a project we walked). The table now has a `Scope:` line naming the experiment and how much feedback on other experiments it left out; `--experiment <id>` reads another experiment's answers and `--experiment all` every one (`experimentId` is `null` then). With nothing promoted the metrics are of every answer, as before.
- **`mloop serve` on Windows no longer leaves its server listening when the process is killed outright.** The server runs as a child of the foreground command; a stop the command receives was already passed on, but `taskkill /F` or `Stop-Process` on the command gives it no chance to pass anything on, so the server stayed behind holding its port and its model files (and the next `serve --detach` on that port was refused). The server is now put in a Windows job object that the system ends when the command's handle on it closes, however the command ends. `serve --detach` is unchanged: its server is meant to outlive the command. A test starts a process that holds a child in the job, kills it outright and checks that the child goes with it (and that without the job the child stays), on Windows.

### Changed

- **`mloop info --analyze` and `mloop analyze` take DataLens 0.27.1** (was 0.27.0). The mutual information of a categorical column against a categorical target is corrected by the exact chance level, so a column that is independent of the target no longer outranks a real weak driver in `mloop analyze importance`; DataLens now reads data files through FilePrepper 0.15.
- **The README and GUIDE carry a Windows reader the whole way.** The standalone-binary section says the binary reuses the installed .NET runtime and gives the release file's fixed address (a PowerShell and a shell line); the Installation text names the step for a .NET runtime the launcher cannot find (`DOTNET_ROOT`, as with a per-user install); the feedback-from-a-file recipe has a PowerShell line for the ids where it used `jq`; `feedback list` shows its `--limit` (20 by default).
- **The GUIDE shows what the text tasks scored on public corpora.** A new section under «Text tasks and language» lists held-out scores for NER (Few-NERD, KLUE-NER), question answering (SQuAD 1.1), sentence similarity (KLUE-STS) and text classification (KLUE-YNAT, NSMC), each with its training size and the path it ran on, credits the corpora, and says that every figure is one local run — including the two that sit at chance or at the all-`O` baseline, which is what the warnings about Korean text on the transformer path predict.

## [0.52.0] - 2026-11-19

### Changed

- **A `403` names the route the caller reached.** The hint listed the endpoints that want the admin role, written by hand, and it had already fallen behind (the dataset uploads and deletes, among others, were not in it). It now starts with the method and route pattern — `POST /datasets needs the admin role` — taken from the route itself, so a new admin endpoint is right without anyone editing a list.
- **`mloop info --analyze` and `mloop analyze` take DataLens 0.26.0** (was 0.25.0). A table of more than 50,000 rows no longer gets a DBSCAN cluster report: the analysis skips it, as it already skipped HDBSCAN above its row threshold, and says so in the warnings it prints (DBSCAN's time grew about as the square of the rows whatever the columns — 31 s at 50,000 rows, 146 s at 100,000 on a synthetic five-cluster table). The local outlier factor now runs on tables of up to 12 numeric columns whatever the work (was 7), from a faster nearest-neighbour search in UInsight 0.43.1.

### Added

- **`mloop train` names a column that alone nearly is the label.** A column computed from the label, or recorded after it, scores like the label in the training data and is missing where the model is used; the near-perfect-score warning (held-out score ≥ 0.999) stays silent once such a copy carries a little noise (5 % of classes flipped: 0 of 16 planted copies warned). Training now reads each column alone on the whole file before the split: a classification column that removes at least 75 % of the errors of guessing the most common class (each row predicted from the other rows with the same value, so an identifier column cannot look like the label), or a regression column that explains at least 95 % of the label's variance (per-level correlation ratio, or squared rank correlation for a numeric column), is named in the training warnings (`--json` events and `POST /train` job `warnings` too) with what it reaches and `mloop features select --drop <column>`. It only warns: the column stays and no promotion rule reads it. Measured on 216 public tables, 3 of 111 classification tables and 1 of 67 regression tables name a genuinely strong column; planted copies are named in 39 of 57 noisy classification cases (not where one class holds nearly every row) and all regression ones.
- **`mloop analyze importance` ranks the categorical columns.** The ranking read numeric columns only, so a table whose features are all categories answered "No feature importance scores available", and a table with both kinds named its categorical columns as not ranked. A categorical column is scored against a categorical label by its mutual information (`method: "mutual-info-categorical"`, computed by DataLens on the contingency table with a bias correction, so a column with a distinct value on every row does not top the list) and against a numeric label by the share of its variance the column's values explain (`"correlation-ratio-categorical"`, adjusted for the levels used). When no numeric source has signal that is the ranking. The "not ranked" note says what the ranking covers, and the empty answer says what the analysis can score. A table with numeric features still ranks those, and its categorical columns get their own ranking beside it (`data.categorical` in `--json` — a different estimator on its own scale, so the two are never merged; `null` when there is none, and a second table in the console). Needs a DataLens release that carries `CategoricalMutualInfo`.

### Fixed

- **A question-answering model no longer reads as «significant drift» once its traffic is logged.** The drift profile of a text task (text classification, sentence similarity, NER, question answering) listed every numeric column of its training table as an input, and a question-answering table carries the answer's start position as a number — a column the model never reads and the traffic (a passage and a question) never has. From the 300th logged prediction on, `mloop drift` reported it as the largest drift there is (PSI 11.6, «missing 0 % → 100 %»), `input_drift` of `mloop trigger check` and `GET /trigger` was met for good, and retraining was recommended whatever the model did. A text task now profiles its text columns and nothing else, both when training writes the profile and when a profile is read — so a question-answering model trained earlier stops alarming without being retrained. The text columns' own drift (length, unseen words) is read as before, and a model that reads feature columns keeps a missing column as drift.
- **A model that answers a value no longer reads as «0 % accurate» when its predictions stated no interval, and `trigger check` stops asking for retraining because of it.** Feedback accuracy matched the answer to the actual value, and a number is never the same number as the actual one — a regression is judged by the interval it states, which is why a prediction that stated one was already left out of accuracy. A sentence-similarity model states none, so 63 feedback entries within 0.2 of the truth read as 0.0 % accuracy, `accuracy_threshold` was met, and `mloop trigger check` / `GET /trigger` recommended retraining for good — on a model with R² 0.94. A task whose answer is a value (regression, sentence-similarity, forecasting, recommendation, ranking — one list, `TaskMetadata.AnswersAreValues`) now has no accuracy for such an answer: `feedback metrics` shows `Accuracy: N/A` with the reason (`accuracy` is `null` in `--json`), `feedback list` says `no interval` in the Match column instead of `✗`, and the trigger condition says `Accuracy does not apply` and points to `mloop evaluate` on labeled rows. Intervals are read as before, and a classification task whose labels are numbers (`1`, `2`) is still matched.
- **A binary text label is announced as converted once per run, not once per partition.** `mloop train` printed `[Info] Converting label: 'benign' → False, 'malignant' → True` twice in a row — the loader reads the training and the test partition and said it each time. The GUIDE's `mloop list` section now says which metric its column shows (the task's primary one — not always the one the search maximized).
- **A column declared `type: categorical` or `type: text` in `columns:` of `mloop.yaml` now takes effect when it holds integers.** Inference reads a column of whole numbers as a number and folds it into the merged numeric vector, where a role is looked up by column name and finds none: the declaration reached no model, while the saved schema recorded the column as a category, so `evaluate` and `predict` loaded it as text and failed (`Feature vector dimension mismatch during evaluation`, or `Could not find input column 'Features'`). Training now takes a declared column out of the merged range and reads it as text, as every reader after it does. When taking a column out of a merged range (a declared column, an `ignore`d one, a weight) leaves a single member, that member is a scalar under its own name, as inference reads a group of one - it was left as a one-slot `Features` vector that no reader builds. When every numeric feature is declared a category, so that no numeric feature remains, `evaluate`, `predict` and `serve` now give each declared column its own column; they used to leave those columns inside the merged numeric vector and failed with `Could not find input column 'dept'`.
- **`mloop analyze` and `mloop info --analyze` no longer discard an analysis because a warning of DataLens has brackets in it.** The text of a DataLens warning (`features[4][0] is not a finite number`) was handed to the console as markup, the markup parser threw, and the catch around it reported `DataLens analysis failed: Unbalanced markup stack` and dropped the whole answer - so `analyze importance` printed an empty ranking with no reason. The warning is now written as text, and the reasons DataLens gave (here: a column with ten thousand missing values) are shown.
- **`mloop info --json` describes a continuous label instead of listing its values.** A label with more than 20 distinct values that are all numbers (the rule the table of the same report already used) had one `labelDistribution` entry per value - 14,620 entries for a 36,584-row table. It now omits `labelDistribution` and reports `labelStatistics` (`count`, `uniqueValues`, `min`, `max`, `mean`, `median`, `stdDev`); a label of classes keeps its distribution.
- **On Windows, `mloop` writes UTF-8 to the console for its run, and puts the console back after.** A Windows console writes the machine's OEM code page unless told otherwise (949 on Korean Windows), and a character outside it prints as `?`: `mloop status` showed `? exp-001` where the model is in production, most sentences with a dash read `?`, and a program that reads our output as UTF-8 (a Node process such as `mloop-mcp`, a PowerShell with UTF-8 output) received Korean column names as bytes it could not decode. Checked on Windows 11 with a Korean console (code page 949): the same `status` and `list` now print `✓` and `—`, the output of `mloop info` on a CP949 table is valid UTF-8 with its Korean headers, and the console is back at 949 when the command ends. `--json` was never affected (it escapes every non-ASCII character).
- **`POST /datasets?task=` refuses a task that is not one.** A misspelled task name was taken for a table task and checked nothing, so the upload was kept and the mistake showed only when `POST /train` named the task again. It answers `400` with the valid options, as `POST /train` does.
- **`POST /train` refusals for a missing task or label name the request's fields.** A body that named a new model without `task`, or a tabular model without `labelColumn`, was refused with «Use --task» / «Use the <label> argument» — words for the command line. The message now also says `task` / `labelColumn` in a POST /train body.
- **A forecasting or time-series anomaly run that cannot load its native library no longer prints the loader's list of paths.** Since 0.51.0 the failure text of a run carries the innermost exception's message, and for a missing OpenMP runtime that message is the loader's own: a dozen `.so` paths it probed and advice to use `strace`. The screen is the sentence written for the machine (the runtime, the install step, or the platform that cannot run it) and nothing under it.
- **`mloop detect` names a gap by its data row, counted from the first row below the header.** The message said "data row 151" for the empty cell in the 150th row of the file (it counted the header line), where `mloop train` says "data row 150" for the same file.
- **`mloop status` shows the last prediction of a model that is served.** The «Last Prediction» column (and `lastPredictionAt` in `--json`) read the `predictions/` output files only, so a model answering over `mloop serve` — which writes no file, only the prediction logs — read `-` however many rows it had answered. The later of the newest output file and the newest prediction log write counts now.
- The `pre-predict` and `post-evaluate` hook stages, which `mloop new hook` writes and the hook interface documents, never ran — only the two training stages did, so a gate written for `post-evaluate` blocked nothing. `mloop predict` now runs `pre-predict` hooks on the table it is about to score (`Metadata["DataFile"]`; a refusal scores nothing and exits 1) and `mloop evaluate` runs `post-evaluate` hooks with the metrics it measured (`Metrics`, name → value; a refusal fails the command, and `--json` answers with an `error` document). `mloop serve` still runs no hooks, and neither do forecasting or image-folder predictions. `HookContext` documents what each stage really gets (`DataView` is training only; `Model` is `post-train` only), and `mloop new hook` names the command that runs the stage it wrote.
- The README `mloop init` writes into `.mloop/scripts/hooks/` told the user to run `mloop new hook <name> --type pre-train`, a form the command rejects; it now shows `mloop new hook <name> pre-train` and lists all four stage folders.

### Added

- **A service can export a model to ONNX: `POST /experiments/{id}/export/onnx` (admin).** `mloop export onnx` was the only way to get `model.onnx` and `model.onnx.json`, so a consumer that trains and promotes through `mloop serve` and runs no command line had to open the project's files itself. The call writes both beside the experiment — through the same exporter the command now uses, so the files are the same — and answers with the SHA-256 of each file's bytes, the model's, and two URLs; `GET /experiments/{id}/export/onnx/model.onnx` and `…/model.onnx.json` return the bytes (any signed-in caller). The body may be left out; `data` names a file within the project to read the input columns from (default: the file the experiment trained on; one that is gone is refused with `data` named), `verify` runs `--verify`'s comparison (`409` when the server has no ONNX Runtime). A model with no ONNX form, a text encoder or a step ONNX cannot express is `422` with the reason and nothing written; the output place is not a request field, and two calls for one experiment run one after the other. The temporary graph file the command writes is now named per call.
- **An export can carry the caller's own text in its manifest: `mloop export onnx --annotation key=value` and the request's `annotations`.** A consumer that signs the manifest and feeds the graph from its own preprocessing had to rewrite the file to record which version of that preprocessing the graph belongs with, which left the hash it signed over no longer the file. The pairs are opaque text mloop does not read, written under `annotations` in key order (at most 32 pairs, keys to 64 and values to 1,024 characters; more is refused, `400` over HTTP), so the manifest's SHA-256 covers them. The manifest's `manifestVersion` stays 1: the field is added, and absent when there are none.
- **`POST /train` takes `portable`.** The request can ask for ONNX-expressible steps only, as `mloop train --portable` does; before, a service could train a portable model only when the project's `mloop.yaml` already said `portable: true` for it, and a request field it did not know was refused. The job answers with `portable`, and the experiment records it. A task with no ONNX form is refused when the job is asked for, as the command line refuses it.
- **`mloop drift` no longer reads a serial number as drift.** A column that rises through the whole training file - a row counter, an id, a time - is outside its training range in every later window, so its PSI was huge on a perfectly normal window, the level read "significant", and `mloop trigger check` (and `GET /trigger`) asked for a retraining every time. Training now records such a column as a trend in `drift-profile.json` (`trend`, written only when true; it rose in file order, with at least 20 steps over at least 100 rows, so a file sorted by a few group ids is not mistaken for one). `drift` still shows the column - its PSI, with the level cell reading `trend` - but leaves it out of the overall level, the largest PSI, the "past the training range" count and the retraining trigger, and says so under the table; `--json` marks it `trend: true`. A model trained before this keeps its profile as it was; retrain to get the marking. A training file that was shuffled has lost the order and shows no trend.
- **`mloop evaluate` says how far its metrics move with the rows of the test file.** A test file of a few dozen or a few hundred rows is one sample: the same model's R-squared can read 0.40 on one file and 0.00 on another from the same data, and the table printed a single number either way. Under the metrics table the task's main metric now carries a 95% interval (a seeded bootstrap that resamples the test rows and recomputes the metric by the same arithmetic that produced the reported value, so a `--weight` column keeps its meaning), and `--json` reports an interval for every metric in `uncertainty` (`rows`, `level`, `method`, `intervals`, `note`). It covers binary and multiclass classification and regression; other tasks print nothing, a file too large to resample cheaply says so instead of guessing, and a perfect score on a small file gets a note rather than an interval of zero width (every resample repeats it, which is not certainty). It is the spread this one file leaves for a fixed model, not the training-fold standard error `train` shows, and it does not enter promotion or the quality gate. On synthetic data the interval held the true value 92% of the time at 40 rows, 96% at 110 and 95% at 500.
- **`mloop trigger check` recommends retraining when a regression's stated interval is established broken.** A regression model had no feedback-quality condition: its accuracy is not defined for a value answer, so the trigger could only be met by the amount of feedback, the time since training or input drift — a «90 %» interval that held 56 % of the time on rows from a shifted distribution left `trigger check` silent until a hundred feedback entries had piled up. A new default condition, `interval_coverage` (type `IntervalCoverage`, in the table and in `GET /trigger`), is met when at least 30 rows of feedback on predictions that stated an interval show the share inside the interval established more than 5 points below the level they stated — the 95 % interval's upper end under the level less 5 points, the rule the accuracy condition uses, so a few rows or a share close to the level do not trigger it. The table also says why a condition that could not be measured shows `-` (no feedback yet, or an accuracy that does not apply to an answer with an interval); `--json` already carried it as `details`.
- **`mloop feedback metrics` says whether a regression's stated interval held.** A regression answer states an interval (`scoreLowerBound` · `scoreUpperBound` at a stated level, 90 % by default), and nothing could tell whether that level held once the model ran on rows it had not seen: the prediction logs kept only the point value, and `feedback metrics` compared the predicted value with the actual one for equality — which is `0 %` for every regression, so the command was useless for them and `trigger check` read it as an accuracy collapse. Predictions now log the interval they stated (`interval` — `lower`, `upper`, `confidence`; `POST /predict` and `predict --log` alike; lines written before have none), and the feedback recorded for a prediction carries it. `feedback metrics` reads the predictions that stated an interval as **interval coverage** — the share of actual values inside the interval next to the level it stated (`Interval coverage: 72.0% of the 90% the intervals stated (50 rows)`, by weight when feedback carries weights, `intervalCoverage` in `--json` with `nominal`, `observed`, `n`, `effectiveN`, `unjudged`) — and says when even the best case of that share (the 95 % Wilson upper bound) falls short of the stated level. Those predictions are no longer counted in `accuracy`, which is `null` when nothing else is left; a prediction without an interval (logged before, or from a model that states none) keeps its own accuracy and is counted as `unjudged`. `trigger check` then reports that accuracy does not apply to such feedback instead of an accuracy of 0 %. `mloop logs --json` and `GET /logs` show each line's `interval`, and `feedback list` says `inside` or `outside` in its Match column for such a prediction (`interval` in `--json`) instead of a ✗ for every one. Measured on a generated table: 88 % of a stated 90 % on rows from the training distribution, 56 % once the target shifted.
- **`POST /datasets` takes training data over HTTP.** `POST /train` read its data from a path inside the server's project, so a client on another host (an engine calling a training service) had to write the files into the server's `datasets/` itself. The body of `POST /datasets` (admin) is the file — a table (csv, tsv, xlsx, parquet, jsonl …) or a `.zip` of a directory dataset (image class folders, or COCO annotations with images) — and the server keeps it under `datasets/uploads/<id>/` and answers `201` with `dataFile`, the project-relative path `POST /train` takes (as `dataFile`) and `POST /evaluate` takes (as `testDataPath`). `?task=` checks the layout on arrival with the reasons `POST /train` gives. The server refuses what it will not put on its disk and leaves nothing behind: a zip entry that leaves the folder (absolute path, drive, `..`, backslash), a link, a file no dataset holds, a name that is not a plain file name; limits are `Serve:Datasets:MaxUploadBytes` (2 GiB), `MaxExpandedBytes` (8 GiB, counted as the zip unpacks), `MaxEntries` (100,000) and `MaxTotalBytes` (32 GiB — what the stored uploads add up to, so repeated uploads cannot fill the disk; the refusal names the room left), `413` beyond them. `GET /datasets` lists the uploads and `DELETE /datasets/{id}` removes one (`409` while a queued or running job trains on it). Uploads are kept until deleted; `Serve:Datasets:RetentionDays` (off by default) removes the ones older than that many days once a day, never one a queued or running job reads.
- **A `POST /train` job and `GET /experiments/{id}` carry the same `validated` score (`metric`, `value`, `standardError`, `folds`) that `train --json` reports.** 0.51.0 added the score to the train summary, `report.md`, `train --json` and `mloop compare`; the HTTP surface reads it from the same record, and an experiment recorded before has none.
- **The OpenAPI document also describes what the training, prediction and health endpoints answer with.** 0.51.0 named the answers of the experiment, model and monitoring endpoints; `POST /train`, `GET /jobs`, `GET /jobs/{id}`, `POST /predict` and `GET /health` (and the error bodies) were still declared as `object`. Each is now a named schema (`TrainStartResponse`, `JobListResponse`, `JobDetailResponse`, `PredictResponse`, `HealthResponse`, `ErrorResponse` / `ErrorHintResponse`); the response bodies themselves are unchanged. The field names and kinds of every HTTP answer and every `--json` output are now pinned by tests against a recorded baseline, so renaming one is deliberate.

## [0.51.0] - 2026-11-16

### Added

- **Training, prediction and evaluation read JSON Lines (`.jsonl`, `.ndjson`).** One JSON object per line is read as a table (null fields as empty cells), the same way a workbook is: the file is turned into a CSV copy at the one place a command settles its data path. A `.jsonl` file used to be read as delimited text, as one column headed by its first record. Takes FilePrepper 0.15.0.
- **`mloop train` shows what the model was validated at on the training rows, with its standard error.** The metrics table is one held-out split, and on a table of a few hundred rows a split can move a score a long way: the same model's R² can differ by tens of points between two held-out splits of one table, and nothing on the screen said so. The search already measured every trial over several folds and kept the spread, but only in `trials.ndjson`; the summary now prints `Validated on the training rows: R SQUARED 0.4316 ± 0.102 (standard error over 5 folds)` under the table, `report.md` has the same row under Result, and `train --json` carries it as `validated` (`metric`, `value`, `standardError`, `folds`) on the result event. Absent where a path scores one split. Nothing about promotion changes. `mloop compare` shows each experiment's validated score beside its held-out metrics (a `Validated` row, `r_squared 0.4316 ± 0.102`, and `validated` per experiment in `compare --json`), so a gap between two experiments can be read against the spread it has to clear; the experiment's `metadata.json` records it under `result.validated` (experiments recorded before have none and show `-`).
- **`mloop feedback add --from-file <table>` records feedback for many predictions at once.** Until now `feedback add` took one prediction id and one value per call, so a reviewer's labels came back as a loop of shell calls (and one search of the prediction logs per call). The file has one row per prediction — its id and the actual value in columns named `prediction_id` and `actual` (`--id-column` and `--actual-column` name others; `source` and `weight` columns are read when present, and `--source` / `--weight` fill empty cells). CSV, TSV and workbooks are read as tables; the logs are read once for the whole file. A row that cannot be recorded — an id no log carries, an empty value, a weight that is not a number or is negative — is listed by its row number and the others are recorded; the command then exits 1, and `--json` lists every rejected row. A prediction named by several rows stands as its last row. `--from-file` is not mixed with `--prediction-id` / `--actual-value`; without a file, `feedback add` still needs both of those, and says so. The GUIDE section on feedback shows how to build the file from `predict --json`.
- **`mloop analyze importance` says which columns it did not rank.** The ranking covers the columns read as numbers, so a text or category column was missing from the table with nothing said — two columns ranked read as «the third does not matter», while `mloop explain` showed the model relied on it most. The table (and `flags` in `--json`) now ends with `not ranked: <columns>` and names `mloop explain`; the guide says which method ranks a numeric label and which a class label.
- **`mloop info --analyze` ranks the features by what predicts the label.** Its «Feature Importance» table was the structural ranking (variance and collinearity, blind to the label): on a table where one column drove the label and another was noise, the noise column came first, the driver last, and the label itself was listed as a feature. It now shows the ranking `mloop analyze importance` shows — permutation for a numeric label, mutual information for a class label, the label never among its own features — with the method in the header, says when only the structural ranking exists, and names the columns it did not rank. The `--json` document is unchanged (it carries the analysis report as it is).
- **`mloop info` reports one standard deviation for the label.** For a numeric label the «Label Statistics» table divided by n while the StdDev column of the same report divided by n − 1, so one column showed two figures differing in the third digit; both are the sample standard deviation now.
- **`mloop detect --column` (and `analyze series --column`) with a column the file lacks names the file and the option.** The refusal said «Column 'x' not found. Available columns: …»; it now says which file it looked in and that the series is named with `--column`, as the refusal for a file of several columns without the option already did.
- **`POST /rollback` with no body rolls the default model back.** `mloop rollback` takes neither a name nor a target, but the endpoint demanded a body and a bare POST answered 400 (with a stack trace page while the server runs in development). Both fields are optional now, as the guide says.
- **`POST /promote` of the experiment already in production changes nothing, as `mloop promote` does.** The CLI answered «already the production model — nothing to change», but the endpoint backed the model up onto itself and wrote a history record, and a `rollback` after that «returned» production to the same experiment and recorded a rollback that moved nothing. The endpoint now answers 200 with `"unchanged": true` (send `"force": true` to promote it again), and the rollback target skips a record that replaced an experiment with itself, so it names what production really held before — or says there is nothing to return to.
- **A training run no longer names the files it merged as «not used».** After `mloop train --data a.csv --data b.csv` (or `--auto-merge`) the data-directory summary listed the merged files as unused — `train.csv`, the standard one, as «Standard data file(s) not used: train.csv» — beside a run that had just trained on it. The files a merge came from count as used; a file nothing read is still named.
- **`integrity: refuse_changed_model: true` in `mloop.yaml` makes a production model that was changed after its promotion a refusal instead of a warning.** Since 0.50.0 `predict` and `serve` say, once per load, that `production/model.zip` is not the file its promotion recorded; with the setting on, every command that loads the production slot's model (`predict`, `evaluate` without an experiment id, `serve`) stops with the same message and a non-zero exit code, and `POST /predict` answers `409 Conflict`. The setting is off by default, so a project that places models by hand behaves as before. The hash lives beside the model, so this guards against damage and a swapped file, not against someone who rewrites both. `mloop validate` and every command that loads the file report a misspelled `integrity:` key like any other unknown setting.
- **Two more image encoders in the catalog: `dinov2-base` and `siglip-base-224`.** `mloop encoder install dinov2-base` (DINOv2 ViT-B/14, 768 dimensions, Apache-2.0) is the size above `dinov2-small`, with the same patch grid; `siglip-base-224` (the image tower of SigLIP ViT-B/16 at 224 pixels, Apache-2.0, 768 dimensions) is another family — trained to match images with text rather than on images alone — so the same images can be embedded by two different representations and compared, not only by two sizes of one. Both are pinned downloads like `dinov2-small` (SHA-256 checked, nothing shipped); their vectors match the same graphs run with Pillow and ONNX Runtime from Python to within 1e-6. `siglip-base-224` gives no patch vectors (its pooled output has no tokens), so `--patches` and `image-anomaly` take the DINOv2 ones.
- **An image encoder's definition can say `"resize": "square"` in `preprocessing`**: the whole image is resized to a `shortestEdge` × `shortestEdge` square (bicubic, as Pillow computes it, aspect ratio given up) and nothing is cropped — how SigLIP's processor reads an image. `shortestEdge` is then the side and must equal `cropSize`. The default, `"shortest-edge"`, is the existing behaviour, so encoders added before this are read exactly as they were and no vector changes. `docs/GUIDE.md` shows how to add an encoder that is not in the catalog (CLIP ViT-B/32) from its processor's configuration.
- **`mloop encoder add` checks the graph against the definition.** A definition that names an input or output the graph does not have, or an output of another rank or width than `pooling` and `dimension` say, is refused when added — with the names the graph does have — instead of at the first `embed`; a file that is not an ONNX graph is refused too. With ONNX Runtime not installed the check is skipped and `add` says so.
- **`mloop encoder list` shows each encoder's license.** A definition can name it (`"license": "Apache-2.0"`, an SPDX identifier; `--json` carries it as `license`), and the catalog entries do; an encoder installed from the catalog before this shows the catalog's license for the same id and weights. It is information only — not part of an encoder's identity, so vectors and the compatibility of trained models are unchanged.
- **`mloop train` takes `--user-column` and `--item-column` for a recommendation model**, as it takes `--group-column` for a ranking one. They override `user_column` / `item_column` in `mloop.yaml` and are written back to it. Before, the only way to name the columns of your own table was to edit the placeholders `mloop init` writes (`user_id`, `item_id`), which the guide did not say; the guide and the README now show a ranking, a recommendation and a series start.

### Fixed

- **The metrics table `mloop train` prints starts with the metric the run was judged by.** The table (and the production comparison under it) was sorted by the number itself, highest first, so on a regression run the prediction-interval widths — in the label's units — stood above the R² the search had optimized, which sat last, and on a classifier a loss was ranked among accuracies. It now shows the ranking metric first, then the other scores highest first, then the errors and losses lowest first, then the interval numbers. The committed `report.md` keeps its alphabetical rows, so a row stays in place from one experiment to the next; `--json` is unchanged.
- **A blank `labelColumn` or `task` in a `POST /train` body (or a blank `--label` / `--task`) is read as «not given».** `"labelColumn": ""` named a column called «», and an image-task run failed with `Could not find input column ''`; the project's `mloop.yaml`, then the task (an image task makes its own label column), decides, as a blank `dataFile` already meant none.
- **`POST /train` refuses a body field it does not know — behavior change.** A request that said `modelName` where the model is `name` was accepted, ignored the field and trained the default model, with nothing to show that the field had done nothing. The six JSON request bodies (`/train`, `/evaluate`, `/promote`, `/rollback`, `/samples`, `/feedback`) now answer `400` with `Unknown field 'x' in the request body…`, and a body the endpoint cannot read at all answers `400` with the reason (outside development ASP.NET sent no text). The OpenAPI schema of `POST /train` no longer lists `modelName`, which was a derived value and never an input. A client that sends extra fields must stop sending them.
- **`GET /jobs` and `GET /jobs/{id}` answer in the project's paths.** `dataFile`, `additionalDataFiles`, `statusMessage`, `warnings` and `keptInStagingReason` carried the server's absolute paths; they are now relative to the project, as the request wrote them.
- **`mloop train` and `POST /train` refuse a directory of the wrong shape before the run is queued.** Image classification on a folder with no class subfolders, and object detection on a folder with no annotations file (or several), were accepted by `POST /train` (`202`) and failed a few seconds later inside the job; both now answer `400` at the door, with the same text the loaders use.
- **A failed training run's message carries the cause a library wrapped.** ML.NET reports a row that throws while its data is read as `Splitter/consolidator worker encountered exception while consuming source data` for every such failure; the message now continues with the innermost exception's text (`— cause: …`) in the CLI, the job record and the experiment record.
- **`mloop train` counts a numeric label's unique values the way its class distribution does.** A label column holding the same number in two spellings (`3` and `3.00`) was reported as «2 unique values» by the check printed before training, and the class distribution a line below folded the spellings into one class and refused the run («Only 1 class found») — two counts for one file. The check now folds numeric spellings as the distribution does (a label with a value that is not a number still counts each spelling), and it says «1 unique value» rather than «1 unique values».
- **A score that cannot be told from chance is said so.** The quality gate's floor for `accuracy` / `micro_accuracy` is the rate a model that always answers the most common class scores, and a model above it passed even when the margin was inside the noise of measuring a rate on its held-out rows (0.52 against 0.51 on 240 rows is ±0.063). `mloop train` now warns `Quality: on 240 held-out rows its micro_accuracy 0.5200 is within the noise of the 0.5100 a model that learned nothing scores (±0.0630), so it cannot be told from chance`, and `promote`, `list` and the promotion history carry the same sentence as `qualityWarning`. The promotion itself is unchanged. To judge it later, an experiment now records the held-out row count (`result.testRows` in `metadata.json`; kept by the tabular search paths and by image and text classification, absent on earlier experiments and on task paths that keep no held-out partition).
- **`mloop promote <experiment>` says when the model it puts into production does not beat the one it replaces.** Training keeps such a model in staging and names the metric (`it does not beat production (exp-001) on accuracy: 0.575 vs 0.8`), but an explicit promote made the same comparison silently: a model at accuracy 0.575 and AUC 0.57 replaced one at 0.80 and the only output was «This will replace the current production model». The promote now prints that reason as a note under the warning, with the `mloop evaluate … --against production` command and the `gate:` rule that make the comparison decide. The promotion still happens — an explicit promote is the operator's act. `mloop promote --json` and `POST /promote` return the same reason as `notBetterThanProduction` (`null` / omitted when the model beats production or there is nothing to compare with).
- **The extension examples, and the extension samples in three documents, compile again.** `examples/extensions` (a hook and two metrics), the `MLoop.Extensibility` package README, the architecture document and the hooks README that `mloop init` writes were written against an interface MLoop no longer has (`HigherIsBetter`, `Task<double>`, the namespace `MLoop.Extensibility`), so none of them compiled. The examples README also told the reader to copy a hook to `.mloop/scripts/hooks/pre-train.cs` (a hook outside a stage folder never runs), listed two example files that did not exist, and showed `--metric profit-metric.cs` (a custom metric is a report computed after training, not an optimization target; `--metric` takes a built-in name). All of them now match the current contract, and a test compiles every example and every documented script through the compiler a project's scripts go through.
- **A series with a missing point written as `NA`, `N/A` or `?` is refused for the gap, not for «Unable to split the file».** A one-column series file counted as a series only when every cell was a number, so a single `NA` among the readings sent it down the path for tables and ended in «Failed to parse CSV file: Unable to split the file provided into multiple, consistent columns» with advice about quoting commas. The file is read as a series, the refusal names the row («data row 61»), and the data check before training no longer says that row is «left out of training» (a series keeps its rows). The refusal also says that `fill-missing` fills empty cells only, so a cell written `NA` is cleared first — following the old advice left the file unchanged and the same refusal.
- **A forecasting series that is too short names what can actually change.** «Insufficient data: 300 rows with horizon=500 … or a smaller window_size» sent a user to the one setting that could not help (no window fits a horizon longer than the series). The refusal now gives the largest horizon the window allows and the largest window the horizon allows, each only when it exists. The warning before training no longer says a tiny series may leave an empty test set (a series is not split; it holds out its last `horizon` points).
- **The guide no longer lists `-p`, `-v` and `-s` as short options of `mloop feedback add`.** The command has only `-w` (for `--weight`); the guide's option table gave three short names that the command answers with «'-p' was not matched».
- **`POST /predict` for a forecasting model says when the request carried something the forecast does not read.** A forecast replays the series kept beside the model and a request can set only `horizon`; a body holding a row, rows or other fields was answered with the stored series' forecast and an empty `warnings` list, so a client that sent its own recent points got a confident forecast of another series. The response now carries a warning naming what was not used (and a `horizon` that is not a number). A body of `{}` or `{"horizon": N}` is answered as before, with no warning.
- **The warning and the guide for a time-series anomaly run say that a row without a verdict has no `isAnomaly` / `anomalyScore` field, as the response contract has it.** Both said the two fields are `null`; `mloop predict --json` and `POST /predict` leave the keys out (a field without a value is absent on both surfaces), so a consumer testing for `null` in a language that tells a missing key from a null one never matched. Wording only; the responses are unchanged.
- **Training a time series that has a gap ends with the gap's own message, without advice about column names.** The refusal already names the series, the rows and the fill that mends it; the screen then added «Verify the data file has the expected columns» and «Check if the label column name matches», because the message contains the word `--columns` (the fill's option). The refusal is now its own exception type (`SeriesGapException`, still an `InvalidOperationException`), and the suggestions rule answers it with nothing further to try.
- **The prediction summary of a time-series anomaly run no longer counts the rows the detector could not judge as a third answer.** The first rows of a series have no verdict (the detector needs a window of earlier points; the warning above the summary says how many), and their empty label was drawn as a blank bar beside `False` and `True` with its own share. The bars now count answered rows only, and a closing line gives the number of rows without an answer.
- **A search where every trainer fails the same way says the cause once.** The «stopped early» message listed `FastTree: <error>; FastForest: <error>; …` — the same sentence once per trainer, which reads as several problems. It now reads «Every trainer failed with the same error: <error> (FastTree, FastForest, …)»; different errors keep the one-line-per-trainer list.
- **A binary label written as decimals (`0.0` / `1.0` from a dataframe export, `1` / `2`) trains.** Such a label was inferred as a number, and no binary trainer takes one: every trainer failed its first trials and the run stopped with «expected Boolean, got Single» (the search message named neither the label nor the way out). It is read as its two spellings, as `OK` / `NG` are, and every reader after training reads it the same way — the saved schema records the two values, `predict` answers in them, and `evaluate` scores against the label as the data wrote it (the metrics of `evaluate` had read every actual label as the second class while its confusion table beside them was right).
- **`mloop export onnx --verify` no longer refuses a multiclass graph over a temperature above 1.** The calibration's rule raises each class probability to the power 1/T, which has no bound on how far it moves a near-zero probability: scores that agreed to 1e-9 (the graph's 0 and the model's 9.6e-10 for a class that is never the answer) came out 0.005 apart at T = 3.5, past the tolerance, and the graph was thrown away. The rule is now replayed on the model's own scores — the graph's agreement with the model is the comparison of the outputs themselves.
- **A multiclass search ranks trials by the probabilities the run will serve, not by the ones a trainer gives raw.** With `metric: auto` (log-loss since 0.49.0) the trials were ranked on their raw class probabilities, while the winner is served after a temperature is fitted to its out-of-fold answers. A one-versus-all tree's probabilities are normalized fixed sigmoids, far from how often it is right (top-label ECE 0.3 to 0.4), so on a many-class or imbalanced table it lost on raw log-loss to a linear model that was the far worse classifier — and the run served the worse one, which `--metric macro_accuracy` avoided. Each trial's validated part is now tempered before it is scored (`log_loss`, `log_loss_reduction` and `ece` are those of the calibrated model; accuracy and F1 do not move), by the same temperature fit that calibrates the served model. A trial's recorded `log_loss` is therefore the calibrated one, and a multiclass run's chosen model — and its metrics — can differ from 0.49.0 to 0.50.0 for the same data.
- **A table anomaly run without labels no longer reads as «optimized for detection_rate (higher is better)».** The one model is fitted once and the share of rows it flags is the threshold's doing, not a quality, so `report.md` now says nothing is optimized and nothing is ranked, and `mloop list --trials` says the trials are not ranked (`leaderboard.json` `direction` is `unranked`) instead of presenting more flagged rows as the better model.
- **`mloop status` and `mloop list` no longer show a result that was never measured.** A table anomaly model trained without a label has no area under the curve, but its experiment index line recorded the task's primary metric as `0` and `status` showed `0.0000 auc` as the model's best result (`status --json` `bestMetric: 0`). A primary metric the run did not record is now absent (`-`, `bestMetric: null`), as for any other run without a measurement.
- **Predictions of runs that overlap in time no longer replace each other.** The default output name (`predictions/<model>-predictions-<stamp>.csv`) was checked as free when a run started but the file was written when its prediction ended, so two runs started in the same second — parallel shards of one script — chose one name and the later writer replaced the earlier; the `-2` suffix only helped runs that did not overlap. The name is reserved, with an empty file created in one atomic step, the moment it is chosen: three parallel runs now write three files. A run that ends without writing leaves no empty file behind (the reservations still empty are removed when the process exits).
- **`mloop drift` for an object-detection or image-anomaly model says «an», not «a».** The notice that such a model reads no feature columns read «is a object-detection model»; the article follows the task's first letter now.
- **A question-answering model answers with the whole answer.** ML.NET trains the span of an answer with an inclusive last token and decodes it as if that token were exclusive, so every answer came back without its last token — a one-token answer as the empty string, `Tyrell` as `Ty` — and a model that found every span scored `exact_match` 0 and `char_f1` 0.26 on 60 held-out questions (33 answers empty, 27 a strict prefix of the right one). Training now tells the trainer the span reaches the first character of the token after the answer (a space has no token, so it reaches past the space to the next word), and every passage — in training and when a model scores — is read with one more word after its last, so an answer at the very end of a passage has a token after it too. The text of an answer in your data is untouched. On the same 300 questions the same trainer now scores `exact_match` 0.92 and `char_f1` 0.95 (held out: 0.93 and 0.96). A model trained before keeps answering without its last token and has to be trained again.
- **A NER model's tags land on the words they belong to.** The NER transformer ML.NET trains answers one position to the right — its first answer is the start token's own (always `O`), each word's slot holds the tag of the word before it, and the last word's tag is not written — so a model that tagged every word right scored as one that learned nothing: on a 300-sentence set the held-out `macro_accuracy` was 0.09 and `entity_f1` 0 (0.28 of the words right by position, 0.82 one position over), the quality gate kept the model in staging, and `predict` printed `O B-PER O O B-LOC` for `Alice lives in Paris`. Training's held-out score, `mloop evaluate`, `mloop predict` (file and `--json`) and `mloop serve` now read the model through one step that gives the sentence a successor word, drops the start token's answer and gives the sentence back as it was — the same model scores `macro_accuracy` 1.00 and answers `B-PER O O B-LOC`. The saved model file is not changed, so a NER model trained before is read right too; its recorded training metrics are the old, wrong ones — `mloop evaluate <experiment> <data>` shows the right ones, and `mloop promote --force` promotes a model the gate refused for them (or train again).
- **`mloop evaluate` no longer shows a metric the training run never recorded as `0.0000`.** The table's Training column read an unrecorded metric as zero and its Difference column compared the test value with that zero (a text classification model's `ece` of 0.0006 read as a rise of 0.0006, and a `log_loss_reduction` of 0.9994 as a rise of 0.9994, against nothing). Both cells now read `-`.
- **`--output` naming the data file a command reads is refused before anything is written.** `mloop predict data.csv -o data.csv` opened the output first, which emptied the input before it was read, and failed with `Stream reading encountered exception`, leaving a `data.csv` with a header and no rows; `mloop sample create --from data.csv -o data.csv` and `mloop detect data.csv -o data.csv` (and `mloop prep run`) wrote the sample or the per-point result over the data they had just read. They now say `--output is the input file` and stop. A link to the input counts as the input. Naming any other path, or none, behaves as before.
- **`mloop train --auto-merge` no longer replaces `datasets/train.csv`.** The joined rows were written to `train.csv`, a name the merge leaves out of its own sources, so a project with a `train.csv` of its own and two more same-schema files lost its `train.csv` — replaced, without a word, by the rows of the other two, which did not include it. The joined rows now go to `datasets/merged_train.csv` (the file the multi-file `--data` merge already wrote), which is also left out of the next merge so its rows are not counted twice, and the run says when a `train.csv` was left out and untouched. **A script that ran `--auto-merge` and then read `datasets/train.csv` must read `datasets/merged_train.csv`** (or name its files with `--data`); a `train.csv` an earlier run wrote is still left out of the merge, as before.
- **`anomaly-detection` on a table no longer depends on the units of its columns, and keeps fewer components than it has columns.** The model fitted a principal-component analysis on the raw columns, so the widest column was the model (a column in the billions next to one in the thousandths stopped the fit with `The learnt eigenvectors contained NaN values`, and where it trained the scores followed the units) and, on a table of 20 columns or fewer, kept as many components as there are columns — a rebuild with every column is exact, so the score was rounding noise (a five-column table scored an area under the curve of 0.44 against a rare class). The columns are now standardized inside the model, and the number of components is the fewest that carry 90 % of the variance (at most 20, always fewer than the columns); the training log says how many were kept. A row the model cannot score now answers `isAnomaly: null` with no `anomalyScore`, where it answered `isAnomaly: false` — a row that was not judged is not a row that was judged fine (a time series' unjudged rows already answered null). Read against the rarer class of six public tables, the area under the curve of one table rose from 0.44 to 0.94, the table that stopped the fit now trains, and the rows called anomalous fell on four tables (one from 99 % to 8 %); on the others the area is between 0.37 and 0.51 (one table scored 0.71 before and 0.47 after) — near or below chance, where the definition of the score (ML.NET's relative reconstruction error) and the fixed 0.5 threshold, not the components, are the limit and are not changed here. **Models trained before this release keep the old columns and rank** until retrained; a retrained model's scores are not comparable with the old model's.
- **`anomaly-detection` on a table scores by the distance from the rebuild and calls a chosen share of the training rows anomalous.** The score was ML.NET's relative reconstruction error (the squared distance divided by the row's own squared length, so a row near the centre scores high) and a row was anomalous above a fixed 0.5 that comes from no data: on public tables whose real anomalies were 1.5 – 6 % of the rows, 5 – 61 % were flagged. `anomalyScore` is now the squared distance of the standardized row from what the kept components rebuild, and `isAnomaly` means the score is above the point `contamination` of the training rows score above — 5 % unless `contamination` under the model in `mloop.yaml` says otherwise (above 0 and below 0.5; `mloop validate` and `mloop train` refuse another value, and the setting on another task). The threshold is kept beside the model (`anomaly-scoring.json`), moves with it on promote, and `predict`, `serve` and `evaluate` read it; the score is not a probability and has no upper end, so `confidence` is the distance from the threshold as a share of it (a row at the threshold has none, a row at 0 or at twice the threshold has all). Read against the rarer class of six public tables, the mean area under the curve was 0.66 against 0.54 for the relative score (Satellite 0.81 against 0.47, Taiwanese bankruptcy 0.64 against 0.37, wilt 0.93, seismic-bumps 0.63, sick 0.54, ozone 0.40), and the rows called anomalous were 5 % of each table. A table whose columns are mostly independent (many yes/no columns) has no low-rank structure to rebuild, the 90 % rule then keeps nearly every component, and the score is small noise there (sick, ozone): the area is near chance and the threshold still holds its 5 %. The promotion gate refuses a table anomaly model that calls more than half of the held-out rows anomalous. The training diagnosis no longer advises raising the number of components (it is chosen from the data) and names `contamination` where the held-out rate is well above the training share. **A model trained before this release has no `anomaly-scoring.json` and keeps ML.NET's relative score with its 0.5 until retrained**; retrain the table anomaly models you serve, and do not compare an old model's scores with a new one's.
- **`mloop drift` (and `GET /drift`, `trigger check`) no longer tells a recommendation, time-series or image model to retrain to start measuring drift.** Those tasks read no feature columns, so their production model never has a drift profile and retraining starts nothing; the answer said «Retrain and promote to start measuring drift» all the same. It now says the task reads no feature columns and there is no input to profile; a model trained before profiles were recorded keeps the retrain advice.
- **Asking an encoder that returns one pooled vector per image for patch vectors (`embed --patches`, `POST /embed?patches=true`, `image-anomaly` training) now says why it cannot and which encoders can.** The refusal told the user to add `patchSize` to the definition, which cannot help when the graph's output is `[images, dimension]` and has no tokens to tile; it now says so and names the catalog encoders that give patches.
- **A ranking run whose query identifiers are text compared its trainers on no queries.** The training partition's queries are split again, a fifth to compare the trainers on and the rest to fit them, and that second split hashed each query identifier with the same seed as the split that made the partition — so every query in it landed on the fitting side again and the comparison set was empty: each trial scored NDCG 0 and the trainer was chosen among equal zeros. A numeric query identifier was not affected. The second split now has its own seed, and a split that leaves either side without rows takes the first trainer that fits, as a partition with too few queries already did.
- **The documentation's examples are the ones the commands accept.** `mloop train data.csv price` (the label as a second argument) and `mloop evaluate models/staging/exp-001/model.zip data.csv` were still written in the guide, the scripts' README and `examples/scripts` — the first fails with "Unrecognized command or argument", the second with "Experiment not found"; they are now `mloop train data.csv --label price` and `mloop evaluate exp-001 data.csv`. The two example scripts are executable in the repository (`./mloop-queue.sh` was "permission denied"), and the guide's sample output of `train`, `list`, `info`, `evaluate`, `validate` and the queue script is what those commands print.
- **`mloop update` on a dotnet-tool install no longer ends in a stack trace when `dotnet` is not on `PATH`.** Starting the program threw instead of returning nothing, so the "Failed to start" message and its hint were never reached; the command now says it could not start `dotnet tool update -g mloop`, names the PATH as the thing to check, and exits non-zero.
- **`mloop predict` no longer replaces the file of an earlier run made in the same second.** The default output name (`predictions/<model>-predictions-<stamp>.csv`, and the forecast, detection and image-anomaly names) has the resolution of a second, so a script that ran `predict` twice quickly wrote one file and the second silently replaced the first (a 700-row output became a 60-row one). A name that is taken now gets `-2`, `-3`, ... before the extension; `--output` is unchanged, and `mloop logs` and the other readers find the suffixed files like any other.
- **The message for a missing time-series library no longer ends in advice about the data.** `forecasting` and `time-series-anomaly` training that cannot load ML.NET's MKL library already named the library and the fix, and then added generic tips ("check the columns", "check data quality") that pointed at a file that was fine; it now adds the one thing that helps, `mloop detect <data-file>`, which needs neither. The install command in the message and in the README is complete on a fresh image (`apt-get update` first; leave out `sudo` as root in a container) and says which way the `libiomp5.so` symlink points.
- **A ranking or recommendation file that lacks the column the project names is refused before any data is read, naming the file, the missing column, the columns the file has and the option to use.** The trainer's own refusal ("Group column 'query_id' not found in data.") named neither the file nor the way out; `mloop init` writes placeholder names that a table of your own rarely has. `mloop train` without a group column (ranking) or a user and item column (recommendation) now says which option names it.
- **Ranking training says that the test is held out by query**, beside the ranking line it prints (a query's rows are all in training or all in the test); the rule was only in the guide. Recommendation training no longer prints the matrix-factorization library's own iteration table (raw objective values in scientific notation) in the middle of the run.
- **The refusal for a missing time-series library gives the cause that applies to the machine.** On Linux x64 it is the OpenMP runtime and the install steps; on an arm64 machine (macOS on Apple silicon, Linux arm64) there is no build to load, so it says the platform cannot train forecasting or time-series anomaly models and to use a Linux x64 machine or container, or `mloop detect`, which needs none. One sentence carrying both told a Mac user to run `apt-get` first.
- **A series with a gap is refused with the data rows of the first gaps** (`has 1 missing value (data row 150)`), not only the count.
- **The first `mloop train` of a task that has no label (`time-series-anomaly`) no longer rewrites a `mloop.yaml` nobody changed.** `mloop init` writes an empty `label:`; the in-place edit took it for the start of a nested block, fell back to rewriting the whole file and warned that its comments were not kept.
- **A time-series-anomaly prediction file keeps the series value beside its verdict.** The detector's label is the series it judges; leaving it out of the merged file left a one-column series with a first column that had no name and no cells.

### Changed

- **`mloop analyze importance`, `analyze correlation`, `analyze series` and `info --analyze` take DataLens 0.25.0.** Its pairwise-work limit now also guards the local outlier factor, and a table of seven or fewer columns is never stopped by it (a k-d tree answers it). The DataLens option `LofWorkThreshold` is gone (`PairwiseWorkThreshold` replaces it), which only matters to code that sets it.

## [0.50.0] - 2026-11-09

### Added

- **`CsvDialect` (`MLoop.Core.Data`): how MLoop reads and writes a table with the CSV library, in one place.** `CsvDialect.Reader(hasHeader, separator, trim, refuseMalformedQuotes)` and `CsvDialect.Writer(separator)` return the CsvHelper 34 option records every reader and writer in MLoop uses, and `CsvDialect.Record(reader)` the cells of the current record. The library's own defaults are not ours (it detects the separator from the first lines, recovers from a malformed quote, and refuses a record of another width when writing); a comma file stays a comma file, a short row reads its missing cells as empty, and a row is written as it was given.
- **`docs/examples/pipeline` is a reference pipeline: a GitHub Actions workflow that retrains, compares the candidate with production on the same rows (`evaluate --against production`), promotes through the project's gate and names itself in the promotion history, a cron script that starts it when `mloop trigger check` says the served model should be retrained, and the page that explains the stages.** A test parses every `mloop` command in the three files against the real command tree and holds the JSON fields they read (`jq`) to the ones the tool writes.
- **The promotion history says who changed production and through which door, and a production model changed after its promotion is said so.** `mloop promote` and `mloop rollback` take `--by <name>`; `POST /promote` and `POST /rollback` record the `sub` of the calling token; `mloop train` and a `POST /train` job record the door, and a job its token's `sub`. Each row of `mloop promote --history --json` and `GET /promotions` gains `by` (absent when nobody was named — the login name of the machine is never picked up) and `via` (`cli` or `http`); rows written before have neither. A promotion also records the SHA-256 of the model it put in the slot (`modelSha256` in `production/metadata.json`); `mloop predict` and `mloop serve` compare `production/model.zip` with it when they load it and say, once per load, that the file was changed after it was promoted — a warning, the model still answers. A slot promoted before this has no record and is not compared. `IModelRegistry.PromoteAsync` and `AutoPromoteAsync` take an optional `PromotionOrigin` before the cancellation token.
- **`mloop validate` and every command that loads `mloop.yaml` say when a key is written twice in one mapping.** The file is read leniently and the later of two equal keys won without a word (`test:` twice under `data:` read the second), so an edit that added a line next to the old one left the old value in the file and the new one in force - or the other way round, as the reader saw it. The warning names the key and its line; the first repeated key is reported, and any other key problem is reported once the file has none.
- **`anomaly_threshold` under a `time-series-anomaly` model in `mloop.yaml` sets the score above which a point is flagged.** It was fixed at ML.NET's 0.3, which misses spikes of a few times the noise on a series with strong structure (the guide tabulates what each threshold finds and flags); unset, the model is the one trained before. The value must be above 0 and below 1, and a task other than `time-series-anomaly` is refused with the key named, by `mloop train`, `POST /train` and `mloop validate` alike. The threshold is part of the saved detector, so retrain to change it, and the run's trial records the one it used (`threshold` among the detector's parameters in `trials.ndjson`). `mloop init --task time-series-anomaly` writes the key into `mloop.yaml` as a comment, beside the default. The training diagnostics' advice for a detector that flags too many points or hardly any now names the key instead of a "confidence level" the SR-CNN detector does not have. `TrainingConfig.AnomalyThreshold` carries it.
- **A trial's record in `trials.ndjson` (and `GET /experiments/{id}`) keeps the metrics of each fold** — `validation.foldMetrics`, beside the folds' count, spread and standard error — for a trial validated over folds (a holdout has none, and the field is absent). The mean and the spread cannot say whether the first fold already told a bad trial from a good one, which is what a rule that stops a trial's remaining folds has to be built on.
- **A forecasting model keeps its series beside it** (`series.csv` in the experiment, copied on promote). A forecast is of the points after the series the model was trained on, and `mloop predict` and `POST /predict` replay that series to read it — from the file the training read, wherever it was: a file moved, edited or absent on the machine that serves the model (a container with only the project) changed the forecast or refused it. Models trained before this release keep replaying the file named by their config.
- **`TrainingConfig.Ensemble` (default off) answers a binary-classification or regression run with a blend of the search's best trials.** The search keeps the best ten trials' out-of-fold answers; when a weighted blend of up to five of them scores better than the best one on the run's metric, the run fits those members on the training partition, saves them as one chain (`Trainer.Name` is `Ensemble`, its parameters list the members and their counts), and calibrates a binary blend's probability on the blend's own out-of-fold answers. The trainer search is given 70 % of the time limit, and the members are fitted only if their estimated fit times, summed, fit in what is left. When no blend scores better, the members do not fit in the time left, the fit runs past the time limit (the clock is asked after each member), or the blend cannot be fitted, the single best model stands, and `TrainedModel.Ensemble` (`EnsembleOutcome`) says why. Another task ignores the setting. `report.md` gets an Ensemble section (the members with their counts and weights and the out-of-fold scores, or why the single model stands), and the trainer shown by `list` and `status` names the blend by trainer (`Ensemble (members=FastTree×6 + LbfgsLogisticRegression×3)`). `metadata.json` records the outcome under `result.ensemble` (members with their counts and weights, the blend's and the best single trial's out-of-fold score, or `skippedBecause`). The saved model is one file the scoring layers read as any other, and `export onnx` refuses it, saying it is an ensemble and how to train a single model. `mloop train --ensemble` (or `ensemble: true` under the model in `mloop.yaml`, which `POST /train` honours too) asks for it; `mloop validate` and the train command refuse it for another task and together with `--portable`, and the experiment's `config.json` records `ensemble: true`.
- **`POST /train` takes `ensemble`.** `"ensemble": true` asks for a blend as `mloop train --ensemble` does; absent or `false` leaves it to `ensemble:` in `mloop.yaml`. A task that has no blend, or a `portable` model, is refused with 400 before a job exists, and the job (`GET /jobs/{id}`) states `ensemble`.
- **`MLoop.Search` can choose a blend from the retained trials.** `EnsembleSelection.Choose` runs forward selection over the retained trials' out-of-fold answers (a binary classifier's probability or a regression's value), leaves out a trial whose answers are not on the same rows or that has no probability, keeps at most five distinct members (the ones counted most), returns the members with their counts, the blend's score against the best single trial's, and the blend's own out-of-fold answer (the weighted mean) — or `null` when there is nothing to blend or one member wins. The metric is the caller's.
- **`MLoop.Core` can fit a blend of a few members and join it in one saveable chain.** `EnsembleChain.Fit` takes members (a pipeline and the count `ForwardSelection` gave it), fits each on the raw training rows, keeps the columns a member rewrites under their own names (a normalization, a one-hot or text featurization) aside and puts them back after it — so every member reads the raw columns it was fitted on — and returns one `TransformerChain` that answers with the weighted mean of the members: `Probability` (with `PredictedLabel` at 0.5 and `Score` as its log-odds) for a binary classifier, `Score` for a regression. It saves and loads as one model file and uses public ML.NET API only; a blend holds at most five members, and — `Expression` having no ONNX graph — cannot be exported to ONNX.
- **`TrainingRunner` takes an optional `TimeProvider`.** It is the clock a blend asks about the time left of the run's limit (the system clock when omitted); a run that is not asked for a blend never reads it.
- **`MLoop.Search` can keep the answers of the best few trials, a regression's included.** `SearchRequest.KeepTopOutOfFold` (default 0; needs `KeepOutOfFold`) keeps the out-of-fold answers of the best N trials whatever their distance from the top, and `SearchResult.Retained` returns them best first with the pipeline that made each (`RetainedTrial`) — what a blend of the best trials is chosen and weighted on. `OutOfFoldScores.Read` reads a regression (`IsRegression`, `Target`, `Score` the predicted value) only when asked (`regression: true`); a request that asks for nothing new keeps and returns exactly what it did. `ForwardSelection.Select` chooses how often each of a few members is counted in an average of their answers — forward selection with replacement, keeping the prefix that scored best — from the members' out-of-fold answers and a metric the caller supplies (a probability per row or a predicted value; weighted or not).

### Changed

- **Reading a large table is about twice as fast.** `mloop sample create --from` over 1,000,000 rows of 8 columns (52 MB) takes 0.68 s where it took 1.4 s (the 0.15 s start-up included), with the same memory and the same output; the new CSV library reads with vector instructions.
- **BREAKING (0.x): CSV reading and writing move to CsvHelper 34 (and FilePrepper to the version built on it).** CsvHelper 34 is a rewrite of the library, so an application that references `MLoop.Core` and also uses CsvHelper 33 types must move to 34. What a file means does not change: the same 21 edge-case files (malformed quotes, blank lines, short and long rows, a byte order mark, quoted values with edge spaces, Korean text in CP949) give the same answers from `info`, `validate`, `evaluate --slice-by`, `explain`, `predict --log`, `sample` and the drift profile before and after, and a table written with a leading or trailing space is still quoted. Two writes differ: a one-column table row whose value is empty is now written as `""` (it was a blank line, which every reader skips, so the row was gone on the next read), and an empty file or a file whose header cannot be read says `No headers found in CSV`.
- **`mloop analyze importance`, `analyze correlation`, `analyze series` and `info --analyze` take DataLens 0.24.0, and wide tables and long series stop taking minutes.** On 20,000 rows by 200 numeric columns `analyze importance` went from about 10 minutes to 4 seconds, `analyze correlation` from about 2 minutes to 4 seconds and `info --analyze` from about 5 minutes to 10 seconds. `analyze series` reads a million-point series in 18 seconds and about 0.5 GB (the stationarity tests and the dominant period were quadratic in the length). The local outlier factor, which was nearly all of the time `info --analyze` took on that table, is now skipped by the work it costs - rows squared times columns - and not by the row count alone; a table that is too large for it says so in the same warning as before (at 100,000 rows the limit is four columns, at 20,000 about 100, at 14,000 about 200). Two values change: the importance score is now the drop in the score of one fitted model when a column is shuffled (as scikit-learn defines it) rather than a refit per column, so it differs where columns are correlated, and a column that is a copy of another, or constant, no longer turns every other column's variance inflation factor into 1.
- **The time-series prerequisite is stated for the platforms it is true on.** `forecasting` and `time-series-anomaly` need ML.NET's MKL library, which has no `linux-arm64` build (nor `osx-arm64`): the README and the message `train` prints say the OpenMP runtime fixes Linux x64 only and that Linux arm64 is unavailable, instead of leaving an arm64 reader to install a library that changes nothing. The README also says the deep-learning runtimes are downloaded only where one exists for the platform (`mloop runtime list` shows which; none for Linux arm64). The single-class refusal's tip now names `--label`.
- **Two refusals a first-time user meets now say what to change.** `mloop train` with a `--label` that is no column of the file adds the way out beside the list of columns (name one as the header spells it, `--label <column>`, or set the label in `mloop.yaml`); `mloop predict` and `POST /evaluate` on a file that lacks a column the model was trained on name that file in the tip instead of a generic reminder. The error lines themselves are unchanged.
- **`mloop predict --unknown-strategy` refuses a name that is not `auto`, `error`, `use-most-frequent` or `use-missing`.** Any other word was read as `auto`, so `--unknown-strategy errror` — a typo by someone who wanted the run to stop on a category training never saw — predicted past it, reading the value as missing. It now stops before the model is loaded and lists the four names.
- **`mloop train` refuses a `prep:` step that names a column the data does not have, before the search.** A `normalize`, `scale` or `fill-missing: mean` step on a missing column passed the preprocessing stage, and the first word of it came from the trainer search failing every trainer three times ("Could not find input column"), without saying the name came from `mloop.yaml`. The command now stops with the step's column names and the file's columns, and says when a name differs only in case.
- **`mloop train --sampling-strategy` refuses a name that is neither `random` nor `stratified`.** Any other word used to run as random sampling and print "random", so a typo such as `stratifed` bought the opposite of what it asked for: a sample that ignored the classes it was meant to keep. The option now stops with the two names to choose from before anything is sampled or trained.
- **`mloop train` for an image-anomaly model says when its bank is large.** Without `--bank-size` the bank keeps every patch of every normal image, held in memory while training and as large again on disk (a thousand 1280 x 960 pictures: 230,400 patches, 1.4 GB of memory, a 675 MB model). From about 2 GiB of patch vectors training now says so before the embedding starts and names `--bank-size`, which keeps a coreset (the same pictures with `--bank-size 20000`: a 29 MB model).
- **`mloop train`'s data summary calls the column count «Candidate features».** It is every column besides the label, counted before the exclusion rules and `type: ignore` take any out (those are reported in their own warnings right after), so «Features» read as the number the model would use.
- **The trainer search opens a label of five classes or more with a trainer that fits one model, not one per class.** The proposer's starting cost table was measured on two classes, so the one-versus-all trainers (FastTree, FastForest, L-BFGS and SDCA logistic regression) always came first on a multiclass label — and each of them fits a model per class: on 100 classes a fit of the smallest forest took 7.9 s on 4,000 rows and 7.7 s on 20,000 (the per-class setup dominates), where maximum-entropy L-BFGS took 0.9 s and 2.1 s. On a synthetic table of 80,000 training rows and 100 classes the first trial alone took 23 s of a 60 s budget, so the search stopped after one trial and returned a model of 0.027 macro accuracy. A per-class trainer's relative cost is now its table value times half the classes (`TrainerCandidate.CostFor`; two classes or fewer are unchanged). The cost is a prior known before any trial, so a seed still fixes the search; the trials a multiclass search tries first differ from this version on, on five classes or more.
- **A large table is searched on a sample of its rows when one trial on all of them would not leave the time budget room to search.** From 50,000 training rows the search runs its own first trial on a stratified sample of 10,000 rows and times it; when the first trial on all the rows would take more than a tenth of `--time`, the trials run on the largest sample of 10,000 × 2^k rows for which it would not (stratified by the label, and every class keeps at least five rows or all it has, so a model fitted on the sample knows every class), and the settings the search picks are fitted on all the rows — or, when that fit would take more than half of the budget, on the sample (the model is then what the time bought; a longer `--time` buys more rows). A warning says which. On a synthetic table of 800,000 training rows and 10 classes a 60 s search made one trial and scored a macro accuracy of 0.21; it makes 15 to 17 and scores 0.57. Tables below 50,000 training rows are searched as before. The probe itself is stopped after 1.5 tenths of the budget (a table so wide or a trainer so slow that 10,000 rows already pass the allowance), and the search then runs on 10,000 rows. The search reports `SearchResult.Sampling` (rows, search rows, refit rows, probe seconds) and `SearchRequest.SampleLargeTables` turns it off.
- **The trainer search averages three folds, not five, below 15,000 training rows.** A trial fits on 67 % of the rows instead of 80 % and costs about two thirds as much, so a search of the same time budget runs about 1.5 times the trials. On sixteen public tables, ten split seeds and a 60 s budget, scores were better on six tables and worse on none (the rest within the spread of the seeds). The held-out share at 15,000 rows and above is unchanged. A search is a different search from the previous version's at the same seed.
- **Object detection trains with a learning rate of 0.15, not 0.3, and a longer run no longer makes the detector worse.** At 0.3 the loss of a small set with small, cluttered objects turned up at the third to fifth epoch and ended above where it started to fall (`map_50` 0 in 10 and in 40 epochs), and on an easy set a run past a dozen epochs at the rate before the trainer's step down diverged. At 0.15 the loss fell every epoch on all the sets tried, for 10 and for 40 epochs, and 40 epochs scored at least as well as 10 (`map_50` 0.42 → 0.58 on the cluttered set). The trainer's own step down at epoch 6 is kept, not scaled with `--epochs`: it is what holds a longer run stable. The trainer keeps no best-epoch model and offers no hook to take one, so a rising loss is answered by the rate, not by choosing an epoch. Detectors trained with 0.49.0 can be retrained for a better result; the sets were synthetic, and 0.15 is the best of the rates tried (1.0, 0.3, 0.15, 0.1, 0.03), not a searched optimum.
- **BREAKING (0.x): a value the model was not trained on is read as missing — in a file, in `--json` and in `POST /predict` alike — and a row's answer no longer depends on the rows around it.** `mloop predict <file>` chose its rule by the share of unseen values in the whole file (under 5 % replaced with the most frequent category, 5–30 % read as missing, more refused), so the same row scored 1.3e-06 in one file and 1.1e-04 in another, and a one-row file — the shape a served request has — was refused. `--json` and `serve` always replaced the value with the most frequent category, and repeated the warning on every row. Replacing with the most frequent category states a fact the row never gave; missing says "none of the known categories". The default (`auto`, and `use-missing`) now reads an unseen value as missing everywhere and says it once per value with the number of rows (`unseen value 'X' in 3 rows read as missing`); a share of 30 % or more is added as "suggests the data is not what the model was trained on" and no longer refuses the file. **Scores of rows with an unseen value change** (most visibly the under-5 % case and every `serve` request); `--unknown-strategy error` keeps the refusal.
- **`predict --json` ignored `--unknown-strategy`.** `mloop predict data.csv --json --unknown-strategy error` answered every row. The option is passed to the structured path now: `error` refuses and names the values and their row counts, `use-most-frequent` replaces and says so.
- **The local outlier factor runs on files up to 100,000 rows, not 20,000.** The pin moves to DataLens 0.22.0, whose neighbour search is a k-d tree (about 50 times faster at 25,000 rows, the same scores): `mloop analyze outliers` on 100,000 rows with four numeric columns takes 1.5 s with the factor in. Above 100,000 rows it is still left out, with the same warning, and a row is then an outlier when isolation forest and Mahalanobis distance both flag it. The pin then moves on to DataLens 0.23.0, which takes the single-series algorithms from UAnalytics: change points of one column run at any row count (the exact answer, pruned by the segment mean), so `info --analyze` on 1,000,000 rows of four numeric columns takes about 9 s. Change points over several columns together stay skipped above 20,000 rows. The warning no longer says the cost grows with the square of the rows.
- **ONNX Runtime moves to 1.31.1.** The managed half that ships with `mloop` and the native half `mloop runtime install onnxruntime` downloads are both 1.31.1; a machine with 1.31.0 on disk is told to run the install again. `mloop export onnx --verify` on a binary model reports the same agreement as before (largest score difference under 4E-06, no label mismatch).
- **`mloop analyze importance` takes DataLens 0.23.1.** ANOVA feature results are named after their own column (they were named after their place in the p-value order), and rows without a target leave the feature matrix with their target instead of shifting the remaining targets onto the wrong rows (ANOVA, mutual information, permutation importance).
- **A time-series anomaly run fits SR-CNN and stops, instead of also fitting the SSA spike detector it never used.** The detectors are a fallback chain — the SSA spike detector is the model only where SR-CNN could not be fitted — but both were fitted every time and both were recorded as trials, so a run's trials listed the unused detector beside the chosen one (with a much higher alert rate, which read as a rejected candidate) and about half of the training time went to it. The model, its answers and the metrics of a run are unchanged; `trials` and `leaderboard.json` now list the one detector that was fitted.

### Fixed

- **`mloop serve` outside a project says so.** It reported the general start-up failure, whose advice is to look for `MLOOP_API_PATH`, to someone who was only in the wrong directory; it now gives the message every other command gives and points to `mloop init`.
- **A `normalize` step fitted inside training now produces the values its method names, and a method nothing names is refused.** `min-max` divided by the largest magnitude (ML.NET's scalers keep zero at zero by default) and `z-score` divided by the deviation without subtracting the mean, so the same step gave different numbers than it does on the file when a task cannot fit it inside training. `min-max` now maps onto 0 to 1 and `z-score` centres on the mean, matching the file path to three places. Models already trained keep the transform they were fitted with.
- **`normalize` and `fill-missing` read their `method:` from one table of spellings.** `zscore`, `standard` and any unknown word were fitted inside training as min-max while the file path read the first two as z-score; an unknown word is now a problem in `mloop validate` and in the config check, and a `fill-missing` with `average` or with no method is the mean fitted on the training rows (it was the whole file's mean, taken before the split).
- **The model a search returns now reproduces the score that chose it.** The best trial is scored on folds that train on a part of the rows and the model is the same pipeline fitted again on all of them, and nothing checked that the two agree. A linear multiclass trainer whose result moves with the row count broke it: on the 150-row Iris data the default 30-second run chose `SdcaMaximumEntropy` (validated at 0.97 on 80-row folds) and shipped a model that scored 0.67 on the very rows it was fitted on, mistaking 47 of 50 Virginica for Versicolor. The refit is now scored on the rows it learned; one that falls short of the validated score by more than four standard errors or a tenth of it does not stand, and the best trial of each other trainer is refit in its place (up to three, as the time allows; if none reproduces its score, the one that learned its rows best stands). The experiment says so under *Fallback* — `The refit of … scored … on the rows it learned, against … validated; the model is the refit of …` — and the leaderboard and trial records are unchanged. Costs one scoring pass over the training rows after the search, and further refits only in the rare case that the first falls short.
- **A clustering run no longer chooses `k` on the rows it then reports.** The search compared the Davies-Bouldin index of nine models on the test rows and reported the least of them, so the index in the result was better than the model by the margin of the choice. `k` is now chosen on the rows the models were fitted on (the index needs no label, so nothing is held out for it) and the test rows are scored once, by the chosen model; `trials.ndjson` records each `k`'s index on the fitted rows. The reported index can read a little higher than before; the chosen `k` is the same on well-separated data and can differ on data where the indices of neighbouring `k` are close.
- **A ranking run no longer chooses its trainer on the queries it then reports.** The two trainers (LightGBM and FastTree) were compared by NDCG on the test queries and the winner's same test score was the run's result, so the reported number was better than the model by the margin of the choice (a few thousandths on a hundred queries, more on fewer). The trainers are now compared on a fifth of the training share's queries, held out whole; the winner is fitted again on the whole training share and scored once on the test queries, and `trials.ndjson` records each trainer's score on the held-out training queries. A training share of fewer than ten queries has none to spare: the first trainer that fits is used and its test score is the only score.
- **`mloop predict --json` on an object-detection model answers on stdout, as the help says.** It wrote the detections to a file and printed the human summary (the flag only moved that text to stderr), so a caller reading stdout got nothing. It now prints the same envelope as other tasks (`model`, `experimentId`, `modelSha256`, `task`, `count`, `predictions` with each image's `detections`) and writes no file; `--output` beside `--json` is refused as it is for the other tasks.
- **A table with no column left to read as a feature is refused before the first trial, saying which column was excluded and why.** A text column whose every value is a JSON record is read as a structured value and dropped, which left no feature: each trainer failed the same way until the search gave up, with an error that named no column. The refusal now names each excluded column with its rule (and each column declared `type: ignore`) and the way to keep one — a type declared under the model's `columns:` in `mloop.yaml` (`text`, `categorical`, `numeric`) is never excluded, and `POST /train` reads the same file. `mloop train --analyze-data` reports the same finding as a critical issue (type `NoUsableFeatures` in its `--json` `analysis` event), so the preflight says what training would refuse.
- **A `POST /train` job on a file with no content, or with a header and no rows, says so.** The job's status message was the parser's "No header record was found." for an empty file and "No data rows found" from the end of a training run for a header-only one - neither names the file. The job now fails at once with the file's name and the cause, as `mloop train` does.
- **`mloop feedback add` (and `POST /feedback`) keep the label and not the white space that came with it.** A script reading labels from a file with Windows line ends handed over `yes\r`; stored as given it matched no prediction (`feedback list` showed every row as a mismatch, `feedback metrics` counted them wrong) and was a class of its own in a retraining set made from the feedback. Text values are trimmed when recorded, as category values are when a prediction asks for them.
- **`mloop init` tells a tabular project's next step as the command that trains it.** It said to edit `mloop.yaml` to set the label column and then run `mloop train` - two steps for what `mloop train --label <column>` does in one, and the `Label` it printed was the placeholder `init` writes, not a column of anyone's file. When `--label` was given to `init`, the step names that column. The README's Requirements list no longer names ML.NET as something to have installed.
- **`mloop train` on a file separated by semicolons, tabs or bars says so when the label is not found.** The header of such a file reads as one column (`x1;x2;y`), and the refusal listed that one name without saying why. It now adds that the header looks separated by a semicolon, tab or bar, and that a `.csv` is read as comma-separated (a tab-separated file as `.tsv`).
- **A column of numbers with one word in it no longer stops training.** `mloop train` lays the training and the test file out separately, each from its own rows: a column of numbers was numbers (inside the feature vector) in the file without the word and text in the file with it, and the model fitted on one failed on the other with "Could not find input column 'Features'" (or the column's name) before a single trial ran. The test file is now read with the training file's layout. A file whose columns differ from the training file's is laid out on its own, as before.
- **`mloop predict` keeps every row of a file whose text holds a quote, and the columns after it.** The splitter that `predict` (and the identifier, constant-column and categorical steps before it) read each line with opened a quoted field at any `"`: `12" pipe,11,1` came out as one field, so the row lost its other columns and rows after it were dropped (40 rows in, 36 predictions out). It takes a quote as text unless it starts a field, as the readers elsewhere do. A column name with an inch mark (`Pipe 5" long`) no longer folds the lines under the header into it either; a quoted column name that never closes is refused like a quoted value.
- **A quote inside a field no longer joins the rest of the file into one row, and a quoted field that never closes is refused instead of swallowing the file.** The step that folds quoted fields with line breaks counted every `"` and so took `12" pipe` - a quote inside an unquoted field, which CsvHelper and ML.NET read as text - for the start of a quoted field: a 40-row file read as 10 rows, the joined text became a label value (`'1 11'`, refused for a binary label only because it was a third class). A quote now opens a quoted field only at the start of a field, as the readers that follow take it; the delimiter is read from the file's first lines (comma, semicolon, tab or bar). A quoted field that opens at the start of a field and is still open at the end of the file (`"7,3,1` with no closing quote) used to be written out as one record - a 40-row file trained on 9 rows, with "Flattened 0 multi-line quoted field(s)" the only note; it is now refused naming the line it opens on and the number of lines it takes in (`mloop train`, `info`, `predict`, `evaluate`, `analyze` and the rest; `POST /evaluate` answers 400 and a `POST /train` job fails with that message).
- **`mloop train` on a table file that holds a header row and no data rows says so.** A `.csv` or `.tsv` file with only its header went on to count the label's values (0 rows, 0 unique values) and ended in "Cannot train a classifier with only one class" with advice about the label column - advice for a different problem. It is now refused first, naming the file and saying the data rows are missing, in the same one-screen shape as an empty file. Blank lines under the header are not rows; a header that spans lines inside quotes is one header. The same holds for a workbook or Parquet file (`mloop train` and `POST /train`): a sheet with a header and no rows, or with no cells at all, is refused naming that file - the workbook with no cells used to print its parser's state ("No header record was found", reader and parser offsets). A label that is not a column of a workbook (or a column name used twice) names the workbook in the refusal; it named an internal temporary table (`mloop_table_<id>.csv`), as did `mloop explain` on a workbook with too few rows or no label column. A workbook, Parquet or JSON file that holds no cells at all (or no bytes) is now refused once, where it is converted, as `<file> is empty` (`POST /evaluate` answers 400 for it) - `info`, `analyze`, `sample`, `detect` and `predict` printed the CSV parser's state for it.
- **`mloop serve --detach` on Linux and macOS no longer holds the caller's output open.** The server it started kept the standard output and error of the command that started it, so `mloop serve --detach | tee`, a script capturing the command's output, or a CI step reading it never saw the end of that output while the server ran — the command had returned and the caller still waited. The server now runs behind a shell that gives it a log (`.mloop/temp/serve-<port>.log`) for its output and nothing for its input; the command prints the log's path, and the "exited before it answered" message points to it. The process id printed is still the server's. Windows starts the server through the shell, which hands it none of the caller's handles, and is unchanged.
- **`mloop serve` refuses a port that something already accepts connections on, even when a bind to the loopback would succeed.** On macOS the AirPlay Receiver holds port 5000 on the any-address: `serve --detach` started its server, then waited a minute on a health check that reached the other listener and ended with a false "did not answer" warning, while clients of `localhost:5000` got the other process's 403. The port check now also tries to connect, so the command says at once that the port is taken and (on macOS, port 5000) why, and offers another port. The README names the clash.
- **`mloop predict` on a file that lacks trained columns no longer prints "Tip: Check: Ensure…".** The tip's own "Check:" prefix was doubled by the tip label.
- **`mloop train` on an empty data file says the file is empty.** A zero-byte file, or one holding only blank space, ended in the parser's own state dump ("No header record was found" with reader and parser offsets) and a list of advice about the label column. It is now refused first, naming the file and saying a header row and data rows are needed, with the same one-screen shape as the other refusals of a training input.
- **`POST /train` without a `name` trains the model `MLOOP_MODEL_NAME` names, as every other endpoint answers from it.** An image made by `mloop docker` for one model sets the variable so a request that names no model means that one; the training endpoint built the name itself and trained `default` instead, so a retrain from such an image fed a model nothing predicted from. `mloop init` now writes `models/*/experiment-index.json.corrupt-*` into the project's `.gitignore` (the damaged index kept beside a rebuilt one).
- **An experiment whose folder holds a readable record is listed even when the index lacks it, and a promotion that fails leaves no half backup behind.** A `train` that failed after writing its record but before the index update (a full disk, a kill) left a complete experiment marked `completed` that `mloop list` did not show; the same gap opens when two branches that each trained are merged and the index keeps one side's lines. The index is a list of the folders, so a folder with a readable `metadata.json` that it lacks is added when it is read, and its id is never given out again. A promotion that stopped while the current production model was being backed up (`models/<name>/backups/`) now removes the part it had copied, which looked like a whole backup.
- **A `production/metadata.json` or `model.zip` that cannot be read is no longer reported as "no production model" or as a bare zip error.** With garbage in `production/metadata.json`, `mloop predict` said "No production model found ... Train and promote a model first" and `mloop rollback` "There is no production model to roll back" while the model was there; following the advice retrained and promoted over a model a restore would have saved. A truncated or empty `model.zip` ended with "Failed to open a zip archive" and nothing else. Both now name the file, what is wrong with it and the way back (restore it from git; `mloop promote <experiment-id>` writes the pointer again or copies a staged model again; `mloop rollback` returns to the previous one). `mloop promote` goes on over an unreadable pointer, with a warning, since it is what writes it again; `mloop status` and the model list say which model's pointer was left out. `ProductionMetadata.ReadAsync` throws `UnreadableStateFileException` for a file that is there and unreadable and returns `null` only when it is absent (`TryReadAsync` hands the damage back as a value).
- **A damaged `experiment-index.json` is no longer reported as "no experiments".** With `{bad` in the file (or the conflict markers a merge of two branches that each trained leaves in it — the file is committed to git), `mloop list` said "No experiments found", `mloop status` "No models found", and `mloop train` failed with the JSON parser's text and the advice to check the data quality and use a smaller time limit. The index is only a list of the folders under `staging/`, so it is rebuilt from them: a reader (`list`, `status`, `GET /experiments`) uses the rebuilt list and prints one warning that names the file; a writer (`train`, a saved experiment) keeps the damaged file as `experiment-index.json.corrupt-<time>` beside it and writes the rebuilt index. An id whose folder exists, with or without a readable record, is never given out again.
- **Two `mloop train` processes on one project are no longer given the same experiment id.** The id was read from `experiment-index.json`, incremented and written back with nothing held in between, so two processes that read before either wrote both got `exp-001`: one then failed on the other's `model.zip`, and had they not overlapped there, the later writer would have overwritten the earlier experiment's `metadata.json`, `metrics.json` and `trials.ndjson` without a message. Reading and changing the index now happens under a lock between processes (`.mloop/temp/locks/`, released by the operating system if the process dies), for the id and for the experiment's entry in the index alike, and an id whose folder already exists is skipped whatever the index says (an index restored from git or merged can be behind the folders). A process waits up to 30 seconds for another to finish with the index, then names the lock it is waiting on.
- **A `--name` that cannot be a directory name is refused by every command, with the reason, and `mloop` exits 1.** The server's model-name gate (0.49.1) did not reach the command line: twenty places lower-cased the name by hand and none checked it, so `mloop list --name ../../other` answered "No experiments found" for a directory outside `models/` and `mloop sample create`/`feedback`/`trigger` joined the name into a path. They go through `ModelName.Resolve` (`Filter` where a blank name means every model) now, as the server does; a name in `MLOOP_MODEL_NAME` that breaks the rule is refused the same way, and a `serve` preload list entry that does is logged and skipped. A source scan (`ModelNameGateContractTests`) keeps a hand-written `ToLowerInvariant()` on a model name from coming back.
- **`mloop train` and `mloop analyze` name the training file `mloop.yaml` declares when they cannot find it.** With `data.train: datasets/fitt.csv` (a typo) and no `datasets/train.csv`, `train` said only that `datasets/train.csv` was not found and told the user to create it, and `analyze` said none was found and to set `data.train`; `evaluate`, `predict` and `preprocess` already named the declared file. Both now say which `data.train` value names a file that does not exist, and the tip points at fixing it.
- **`data.test` and `data.predict` in `mloop.yaml` are read, and `evaluate`, `explain` and `predict` find their conventional file without `datasets/train.csv`.** `mloop init` writes `data.train` and `data.test` as the project's default data paths, but only `train` and `analyze` read the first and nothing read the second: with `data.test: holdout.csv`, `mloop evaluate` printed `Auto-detected: datasets/test.csv` and scored that file (or refused when it was not there), and `data.predict` was never read. The same commands also looked for `datasets/test.csv` / `predict.csv` only when `datasets/train.csv` existed, so a project kept for scoring and predicting, its training data elsewhere, was told they were missing while they sat there. One resolver (`ProjectDataFiles`) now gives every command the same order - the file `data.*` names when it exists, else the conventional one - and a declared file that is not there is named, with its key, when nothing stands in for it. `mloop preprocess` follows it too.
- **`ensemble`, `portable` and `gate` in `mloop.yaml` were dropped before training read them.** The definition of a model was copied field by field when it was read out of the file and when two files defined the same model, and those three fields were left out of both copies: `ensemble: true` trained a single model and `portable: true` a model that could not be exported, with no message (only `--ensemble` and `--portable` on the command line took effect). The copy keeps every setting now (a second copy, for two files defining one model, was never called and is removed), and a test fills each setting of a definition and sends it through each copy so a field added later cannot be lost the same way. A project that had either key set and trained without noticing will now get what it asked for: a blend takes longer to fit and to score, and a blend that is also `portable` is refused.
- **Training scores the held-out rows once.** The rows a model is tested on were scored through a lazy view, and each step that read them — the metrics, the prediction-interval widths, the per-row spread model with its split, fit and calibration — scored them again through the model. With a regression model of 4,607 trees and 200,000 held-out rows each read took 8 s, and the steps after the search took 51 s of a run that took 131 s; they take 4 s now (the run 77 s), with the same model and the same metrics. A binary or multiclass run does the same for the calibrated scores its metrics read several times (the steps after the search: 2.2 s to 0.7 s on 800,000 training rows of two classes, 11.0 s to 4.0 s on ten). The scored rows are held in memory when they fit the search's cache limit (50 million cells) and read as before otherwise.
- **Forecasting a long series finishes, and no longer breaks on one.** The window of the singular spectrum analysis behind a forecasting model defaulted to a quarter of the series, whatever its length, and the cost of the analysis grows with the cube of the window: a series of 10,000 points took 38 s to train, one of 100,000 points did not finish in 30 minutes, and one of a million failed at once. A long window was not a better one either: on a series of 4,000 points with a season of 12, the default window (1,000) diverged on two of eight runs (forecast errors of 28 and 194,000 where the series' noise is 1). The default is now a quarter of the series up to 256 points, so a series of up to 1,024 points is read as before; on a Linux runner 10,000 points train in 1.1 s, 100,000 in 7 s and a million in 132 s (peak memory 395 MB), with forecast errors between 0.65 and 1.07. A window longer than 256 points is still available with `window_size` in `mloop.yaml`; a season longer than the default window does not need it (daily data with a yearly season is forecast to within the noise with the default, see the next entry).
- **A forecast of a series with a trend no longer comes out right for some noise and wrong for other.** ML.NET's singular spectrum analysis stabilizes its forecasting recurrence by finding the roots of a polynomial as long as the window and moving the ones outside the unit circle in; for a series with a trend those roots crowd at one, where the root finding is wrong by an amount that follows the noise, and the model forecast garbage without an error. On generated series on a Linux runner (a straight line, an exponential growth with a season of 12, and daily data with a yearly season and a weekly pattern; 16 series each, forecasting 10 and 100 points ahead) the stabilized model missed 6 of 16 series of each shape by more than five times the noise (a line forecast 100 points ahead missed by 4.2 to 4.6 where the noise is 0.8); with the stabilization off, 0, 0 and 1 of 16 did, and a textbook implementation forecast every one. Series with a season of 12 or a constant level were forecast the same to within 5 %. The model is now trained with the stabilization off. **A forecasting model trained with an earlier version keeps its stabilized recurrence; retrain it for the better forecast.** The stabilization guards against a recurrence that grows without bound; none of the shapes above, forecast up to 100 points ahead, showed one.
- **A tree trainer is no longer built with more leaves than the rows it is fitted on.** The search proposes a leaf count up to 32,768 whatever the table, and a trainer sizes its tree storage by the setting, so one trial of a forest of 78 trees of 32,768 leaves took 1.4 GB to fit a regression table of 3,000 rows (the peak memory of the whole `mloop train`: 1.5 GB, against 0.3 GB with the trial bounded). A tree cannot have more leaves than rows, so the tree is the same: the first 53 trials of that search scored exactly as before. What a trial records is still the point the tuner proposed; the trainer is built with at most as many leaves as the training rows (and never fewer than the space's 4).
- **The prediction band of a forecast holds the level it states.** ML.NET's singular spectrum analysis sets the band from the spread of the model's own fit, which is smaller than the error on points that follow the series: on generated series (a constant level, a season, a straight line, a random walk and others, 100 points ahead) a band asked for at 0.95 held 0.78 of the points that followed, 0.49 for a random walk. Training now also fits the same recipe on the points before each of several earlier origins (as many as give about 400 scored forecasts at the horizon, 4 to 16; the last ten windows before each, at least 2,000 points), scores the forecasts of what followed by how many native half-widths they missed by, and keeps the conformal quantile as `forecast-band.json` beside the model (copied on promote). The forecast replay scales the native band about the forecast by it, for `mloop predict`, `--json` and `POST /predict` alike; the forecast itself does not change. On the same generated series the bands held 0.96 (48 series of 1,000 points) and 0.98 (32 series of 10,000 and 100,000 points, a little wide because the backtest fits read fewer points than the model). Training takes 1 to 2 s longer on a series of 10,000 points and no more than a few percent longer on one of 100,000. A model trained before this keeps its native band (retrain it to have the calibrated one), and so does a model on a series too short to score twenty forecasts. See "Forecast bands" in `docs/PREDICT-RESPONSE.md`.
- **A forecasting window that is too long for the series is refused with the rows it needs.** ML.NET trains a window only when the training rows (all but the held-out horizon) are more than twice the window; the run's own check asked for less and the message read "need at least window + horizon + 1 rows", a count that was still not enough (a `window_size` of 60 on 100 rows with horizon 10 passed it and failed in ML.NET). The message now says the training rows must be more than twice the window and names the rows needed (`2 × window + horizon + 1`) or a smaller `window_size`.

- **Clustering a large file no longer takes time that grows faster than its rows.** The search over the number of clusters fits nine K-means models, and K-means goes over its rows many times for each; over the lazy view every pass read and parsed the file again. 100,000 rows took 66 s and 300,000 took 394 s (a million rows had not finished in twenty minutes) against a `--time` of 30; with the featurized rows kept in memory once, 100,000 rows take 4 s, 300,000 take 7 s and a million take 26 s, with the same clusters.
- **A search whose first trial is longer than the whole time budget says so.** A search always finishes its first trial so that it returns a model, and on a table of 300,000 rows and 210 classes the first one-versus-all trial alone took 62 s of a 30 s budget (a run of 140 s); nothing in the output explained a clock that ran four times past `--time`. The run now warns (a `warning` event with `--json`) with the trainer, the seconds the trial took and the ways out: a sample of the rows, fewer classes, or a larger `--time`. Measured on this machine, the first trial of that trainer costs about a microsecond per row and class: 5.8 s at 100,000 rows × 50 classes, 62 s at 300,000 × 210.
- **A classification task given a label whose values almost never repeat is refused at once, in a sentence, instead of after five minutes and a list of every value.** A label of 210,000 different values in 210,000 rows (a timestamp, a measurement, an identifier) took 340 s to fail on a 30 s budget: the class distribution drew a bar for every class and found the largest class again for each bar, and the sample-count checks counted each class by scanning every row. Both are single passes now, and the class distribution draws the twenty largest classes and counts the rest. When more than half of the rows carry a value that appears nowhere else, training stops with the number of values, what that looks like (a measurement, a time or an identifier) and the way out (regression for a number, another label column, grouping the values); the messages that named every class below the sample floor name five and count the rest.
- **A numeric label written two ways (`3` and `3.00`) is one class when the classes are counted.** The class count read the label as text, so a column that holds one value, some of it written `3.00`, passed the one-class refusal and the search ran for minutes before it stopped on "all identical values"; the trainers read such a label as numbers. A numeric label's classes are now counted by value (each keeps the spelling it was most often written with), and a label with a value that is not a number stays text.
- **A file given to a model with two columns of a name the model reads is refused instead of answered from the last of them.** `mloop predict`, `mloop evaluate` and the schema check of `POST /evaluate` said nothing and took the last column of that name — a model that reads `v` answered from whichever `v` came second. `mloop explain`, `mloop threshold` and `mloop calibrate` read such a file too, and listed `v` twice or answered from one of them. They now all stop with `'v' is columns 2, 3` and the way out. A repeated column the model does not read is still fine.
- **A table with two columns of one name is refused before the search, and a side artifact can no longer discard a trained model.** `mloop train` (and a `POST /train` job) now stops at once with the columns' names and positions (`'v' is columns 2, 3`) and the way out — rename one or delete the one you do not need. Before, the search ran to its end and the run was lost at its last step, writing the drift profile, with `An item with the same key has already been added`; the profile step now reports any failure as a warning (drift cannot be measured for that model) and keeps the model. Names are compared as the same text however composed, a name broken over two lines is read with a space, empty names (an index column) are not counted, and names stay case-sensitive.
- **A binary-classification task given a label of more than two values is refused before the search.** `mloop train` (and a `POST /train` job) now stops at once with the label's name, how many different values it holds and the way out — multiclass-classification when each value is a class, regression for a number, or a label cut to two values. Before, every trainer failed its first trials with `Schema mismatch for label column: expected Boolean` and the run gave up only after that whole round (on a table of millions of rows, minutes later). Values are counted ignoring case and composition, as the binary label is read: `Yes`/`yes`/`No` is still two classes.
- **`mloop predict --json` on a large file failed with "Arithmetic operation resulted in an overflow" and no answers.** The document was built as one string, and a file of a few hundred thousand rows answered with a probability for each of a few hundred classes is larger than the largest string .NET can make (about a billion characters). The document is now written to stdout as it is serialized, byte for byte what the string held (a 334,000-row file: 1.3 GB of JSON, written in 19 seconds).
- **Training on a table of millions of rows no longer fails at random with `If specified, must be non-negative (Parameter 'valuesCount')`.** The rows kept in memory for the search (and for scoring a classifier's answers) are now read only once they are completely filled: ML.NET fills its in-memory copy in the background while the first reader goes over it, and a reader that asked for a vector column in that window could see a row not yet written. On a six-million-row table the search died at its start in about three runs of five; with the fix none did. `MLoop.Search.RowCache.Of` is the one place rows are cached, and a contract test keeps `Data.Cache` out of the rest of the product.
- **`mloop evaluate` and `POST /evaluate` refused a file whose header has a cell broken over two lines, naming every column after the break as missing.** The schema check read the header as one physical line, so `"허용오차\n(상한값)"` was cut in two; training had flattened it to `허용오차 (상한값)` and `predict` flattened the file before it checked. The check reads the header as the first CSV record and names a broken cell the way the loader flattens it.
- **A CP949 file with a line break inside a quoted cell lost its Korean when it was trained on.** A spreadsheet export whose header has a cell broken over two lines (`"허용오차\n(상한값)"`) is flattened to one line before the loader reads it; the flattening read the file as UTF-8 and wrote the copy as UTF-8, so every Korean name and value in it became replacement characters (`train` then refused the label as not found, listing the columns as `�`). It reads the file in the encoding it is written in, for multi-line cells and for multi-line headers.
- **A model trained on a file saved from a dataframe with its index could not predict.** A first column with an empty name (pandas `to_csv()` without `index=False`) or `Unnamed: 0` is removed before training and before a file is scored, but the model's input schema still listed it as a feature: a column named "" could not be given to the model's schema, so `mloop predict` and `mloop evaluate` failed with "Name cannot be null or white space (Parameter 'Name')", and the run's own answer profile failed the same way ("Could not profile the model's answers" - answer drift could not be measured). The schema leaves such a column out, the profile scores the file without it, and the "Possible ID/index column" advice no longer names a column the run removes (it printed an empty name with `--drop` and nothing after it).
- **`POST /evaluate` answered 500 "Evaluation failed" for a test file the caller wrote wrongly.** A label written as numbers for people (`"1,234"`) or a file that does not split into consistent columns is refused by `mloop evaluate` before it measures anything; the endpoint let the same refusal fall into its catch-all and told the caller the server was broken. It answers 400 with the message now, as it already did for a missing column.
- **A Korean label name against a CP949 file was refused as "not found".** `mloop train data.csv --label 총주문잔량` on a file saved in CP949 (the usual spreadsheet export) stopped with "Label column not found" and listed the columns as replacement characters: the check read the header as UTF-8, so a label that is not plain ASCII never matched (a plain-ASCII label passed, which hid it). `mloop validate` read the header the same way and said the same. The header is read in the file's own encoding now (one reader, `EncodingDetector.OpenReader`), and a contract test runs every command once more on a project trained on CP949 files with Korean column names and class words.
- **BREAKING (0.x): the CSV reader returns a number written for people as written, so one file no longer trains or is refused by what else it holds.** `CsvHelperImpl` (the `Csv` helper of a preprocessing script, and the reader of every step that copies rows - dropping rows with an empty label, sampling, merging) rewrote `"1,234"` to `1234` - only when a step rewrote the file. The same data therefore trained when 6 % of its labels were empty (the dropping step rewrote it) and was refused as "numbers written for people" when none were, `predict` and `evaluate` read the very same cells as missing, and a decimal comma was read as a thousands separator (`"3,14"` became `314`, `"1,2,3"` became `123`). Nothing is rewritten now: the check that names such a column (`FormattedNumbers`; read by `train`, `info` and `analyze`) is the one answer, and a label written that way is refused before training, as it already was for a file that no step rewrote. A script that read its numbers cleaned reads them as written now and removes the separator itself.
- **A ranking, recommendation or sentence-similarity label that holds only 0 and 1 was refused as "read as text" — with "0 of N label values are not numbers".** The loader read a 0/1 column as yes/no and turned it into a string for every task but binary classification and regression, so a relevance judged only relevant or not (the common case in ranking data), or an implicit-feedback rating, could not be trained on. Every task whose label is a number reads it as a number.
- **`mloop drift` of a ranking model read every new batch of queries as the largest drift there is.** The query column (and a recommendation's user and item columns) was profiled as an input: new queries bring new ids, so a control batch from the same distribution measured a PSI above 10 and `Significant`, and the retraining trigger fired on it. Columns that name a group of rows are no longer profiled; a model trained before this release keeps its profile until it is retrained.
- **A recommendation model could not be compared with production row by row.** `mloop evaluate --against production` answered "recommendation has no per-row measure to pair", and a project `gate:` that asks `no_worse_than_production` could not judge one. A recommender is compared on the squared error of each rating, as a regression is.
- **A time-series anomaly prediction reported the rows its detector had no window for as "normal".** The detector judges a point against a window of the points before it (up to 64), so the first rows of a file — or the only row of a served request — come back with no alert and a score of exactly 0, which read as "nothing to see": a spike in the first window was missed without a word, and a request shorter than the window could never find one. Those leading rows say they were not judged: `isAnomaly` and `anomalyScore` are `null` in `--json` and `POST /predict`, the `PredictedLabel` and `Score` cells are empty in the prediction file, and a warning names how many rows and what to send (the series with that many earlier rows in front).
- **A missing point in a one-column series was skipped, and the time on either side closed up.** In a file of one column a missing point is a blank line, and the loader skips blank lines, so a forecasting or time-series-anomaly run trained on a series with a hole in it — the case the series commands refuse by name ("has N missing values … dropping a row would close up the time around it") when the hole is an empty cell in a wider table. A blank line inside such a file is a gap now, and training, `mloop evaluate` and the forecast replay refuse it the same way; blank lines after the last point are the end of the file.
- **A forecasting run scored its held-out points with the wrong forecast, and `mloop evaluate` did the same.** The last `horizon` rows were compared with the forecast made at the file's last row — a forecast of the points *beyond* the file — so a seasonal series reported its phase as an error: a generated series (period 12, noise 1, horizon 10) read a mean absolute error of 6.3 where the forecast made before the held-out stretch misses by 0.6. The forecast made at the row before the stretch is used now, so the recorded `mae`, `rmse` and `mape` of a forecasting model are lower, and a retrained model is compared with its predecessor on numbers that mean the same. Models trained before this release keep their old numbers until they are retrained.
- **The forecast a forecasting model answered with was the one made at the first row of its series, not the last.** `mloop predict` and `POST /predict` replay the training series on the saved model and read the forecast; the SSA forecast is a recurrence over the last window of values read, so only the end of the replay says what comes after the series. On a generated series the answer missed the values that followed by 2.9 and misses them by 1.0 now (what `evaluate` measures for the same stretch).
- **A candidate could not be forecast with.** `mloop predict --experiment <id>` and `POST /predict?experiment=<id>` of a forecasting model failed with "Value cannot be null (Parameter 'source')": the record of the series was looked for in `staging/staging/<id>`, and a model saved without an input schema was read as having columns. The record is found from the model file as everywhere else.
- **`mloop evaluate` (and `evaluate --against`) refused the one-column file a forecasting model was trained on** with "Unable to split the file provided into multiple, consistent columns". Training read a series through a branch of its own; the layout inference every other reader asks did not know one. A file of one column of numbers is a series, read as such by every reader.
- **A forecasting model could not be compared with production row by row.** `mloop evaluate --against production` printed no paired result for it, and a project whose `gate` asks `no_worse_than_production` could not judge a forecaster. A forecaster is compared on the squared error of the steps of its held-out stretch (the last `horizon` rows of the test file, each scored against the forecast made before them), the same steps for both models.

- **A text classification model could not be compared with production row by row.** `mloop evaluate --against production` printed "no per-row measure to pair", and a project whose `gate` asks `no_worse_than_production` refused every candidate of such a model (a rule that cannot be judged is refused). A text classifier is now paired by its misses on the class names, like a multiclass model: the same rows, a bootstrap interval of the difference, a verdict, and the gate can pass.
- **A text classification, sentence similarity, NER or question answering model had no drift profile, so `mloop drift` answered "no profile" for it.** These tasks read free text from a table and no other feature column, and a model whose task reads no feature columns recorded nothing. They now record the text columns' profile (length, share of unseen words) beside the model like any table's, and `mloop drift` and `GET /drift` read it: on a text walk, in-regime rows read as no drift and rows written with another vocabulary as significant, on the column that moved. Models trained before this still have no profile; retrain and promote to start measuring.
- **`mloop export onnx` of a blend that also reads free text named only the text.** The refusal gave the way out of the free-text reason (declare a category, train `--portable`) and never said the model is a blend, so a user who followed it was refused again for the blend. It now gives both reasons and the way out of each. BREAKING (0.x, `MLoop.Core`): `OnnxExport.FindNotExportable` returns every reason as a list (empty when nothing stops the export), not the first as a string or `null`.
- **A numeric label that the loader read as text is refused up front, naming the values.** A label column holding `12,000`, `1,234.5`, `12%` or a decimal comma (`1,5`) is read as text by the loader, so a regression or a recommendation failed in every trainer the same way (`Schema mismatch for label column: expected Single, got String`) with nothing about which values did it, and a ranking turned each such relevance grade into a missing one with a one-line warning and trained on. `train` now stops before the search for regression, forecasting, ranking, recommendation and sentence similarity with the column, how many label values in the training rows are affected, an example, and the fix: plain numbers for a separator or a percent sign, a point for a decimal comma, and for a word among the numbers a pointer to classification. The same refusal covers such a value further down the file than the loader looks when it types the column (its first 10,000 lines): there the column stays numeric, the value loads as a missing number and its row was dropped with a one-line warning — a linear 11,500-row file with 121 labels like `3,462.6` in its tail trained to R² 0.05 — so the values are now counted over every row of the file. The commands that score a labeled file — `evaluate` (and `POST /evaluate`), `explain`, `threshold` and `calibrate` — refuse such a file the same way before scoring it: a model fit on plain numbers scored R² 0.07 on a file with 121 labels like `3,462.6` and 0.9985 on the same rows written plainly, and the run said nothing about a label. `N/A`, `NA`, `NaN`, `?` and empty values are still read as missing numbers and train as before. The rows are not dropped instead: the large values are the ones that carry the separator, so the rows lost would be the biased ones.
- **`train` no longer calls a label with `N/A` cells "missing-free" and then "unparseable".** The label summary line said the column had no missing values when it counted only empty cells, and the next line called `N/A`, `NA`, `NaN` and `?` values numbers that "could not be parsed" although the loader reads them as missing numbers and the rows are left out of training. The summary now says "no empty values" and, for a task whose label is a number, the warning says what those cells are and what happens to their rows. A class label named `NA` is still a class.
- **An image task asked for a label column nobody could name, and accepted options that did nothing to it.** `mloop train --task object-detection` with no `label:` in `mloop.yaml` stopped with "Label not specified … Use <label> argument", though a directory task has no such argument and its loader makes the label column itself; and `--max-rows`, `--sampling-strategy`, `--seed`, `--records`, `--auto-merge`, `--drop-missing-labels`, `--analyze-data`, `--generate-script` and a second `--data` path were taken on an image task and silently ignored. An image task now needs no label (`TrainingRunner.LabelColumnMustBeNamed`; the column is `Label`, as `init` writes it, a name given is kept; `validate` agrees) and the table-only options are refused with their names — on `POST /train` too (`additionalDataFiles`, `maxRows`).
- **A control character in a query or path value of `mloop serve` (`?name=%00`) answered 500 ("Null character in path").** No model, experiment, job or date is named by one, and the file APIs behind the handlers throw on it; the request is now refused as a 400 before any handler runs (a body's text is not looked at). Every GET endpoint is sent paths as names, blank names, numbers below zero and not numbers, and malformed dates by a test; none answers 5xx.
- **`POST /promote` without an `experimentId` answered 500 ("Value cannot be null (Parameter 'paths')"), and an experiment id that is a path (`..`, `../..`, `a/b`) was looked up as a folder.** A missing or blank id is a 400 that says what to send; an id that is not a folder name is "not found" in every command and endpoint that takes one (`ExperimentLayout.IsFolderName`, the one test, which the record lookup behind `predict --model` already applied by hand). Every endpoint that takes a body is now sent nothing, `null`, `{}`, an array, malformed JSON and a wrong-shaped object by a test, and none answers 5xx.
- **Object-detection training, `mloop evaluate` and `POST /evaluate` failed with "The given key was not present in the dictionary" when the detector kept a box of a class that none of the held-out images contains.** ML.NET's mAP evaluator builds its per-class table from the held-out ground truth only and looks every predicted box up in it, so a false positive of a class absent from the held-out set (a small set, a detector that keeps boxes down to a score of 0.05) threw — after the training run had finished. Such boxes are now removed before the evaluation: a class with no ground truth has an average precision of 0 and is left out of the mean, so the score is the one the evaluator means to give.
- **`POST /train` could not start an image task, and answered a bad request with a 500 or a 202.** `mloop train` reads an image-classification or object-detection set as a directory (class subfolders; a COCO annotations file plus its images), named or found under `datasets/images` / `datasets/coco`; the server took a file only, so a directory was "Data file not found", an absent `dataFile` was a 500 with a stack trace, and a COCO `annotations.json` was read as a table and failed minutes into the job. The server now resolves the input with the command's own code (`TrainingInput.ResolveDirectoryDataset`): an image task takes a directory or the task's place under `datasets/`, trains it as the command does, and refuses what only a table can use (`additionalDataFiles`, `maxRows`) instead of ignoring it; a table task given a directory, or no `dataFile`, is a 400 that says so. A task no tool knows (`"task": "nonsense"` was a 202 for a job that trained something nobody asked for), a missing label, and the columns ranking, recommendation and forecasting need are refused up front by the same check `mloop train` makes (`TrainingInput.DefinitionRefusal`). A job records the task and label it resolved, not the blanks the request left.
- **A semicolon-, tab- or pipe-delimited file named `.csv` was read as one column.** `train` said "Label column 'label' not found … Available columns: x1;x2;label" and `predict` "Missing columns: x1, x2" for a file that held them all; every other command that names a column failed the same way. A file not named `.tsv` is now read with the delimiter its own first lines prove (FilePrepper 0.14.0: the header holds no comma outside quotes, holds `;`, a tab or `|`, and the first 50 lines hold it as often), converted once to a comma CSV like every other format. A decimal comma (`1,5`) stays text and gets the usual "numbers written for people" warning.
- **A value padded with spaces was a category training never saw when it arrived in a `POST /predict` row, and the same cell in a file was not.** A file's fields are trimmed when read (training and `mloop predict` both), so `" 서울 "` in a CSV is `서울`; in a served JSON row it was compared as written, replaced by the most frequent category with an "unknown value" warning, and the answer changed (24 of 100 rows in a check). A served row's categorical value is now trimmed before it is matched, as a file's is; a real unknown value is still replaced and said, as written.
- **Numbers written in full-width characters (`１７２４．３２`) were reported as "an identifier" instead of as numbers written for people.** A spreadsheet or form entered in an East Asian input mode writes digits, point and comma in full-width forms; the loader reads them as words, so the column was dropped as "a distinct value in every row" with no word about the digits, while the same column written with a thousands separator got the "numbers written for people" warning. The check (`FormattedNumbers`, read by `train`, `info` and `analyze`) now judges a value after compatibility composition (NFKC), so a full-width number gets the same warning and example; the cell itself is not changed (a number written for people is still not converted — write the plain number in the file).
- **A ranking model's test NDCG was a score for queries it had already seen.** A single-file ranking run held out rows at random, so a query had some documents in training and the rest in the test, and the reported NDCG was higher than the same model's NDCG on queries it had never met (on generated data, by about 0.03 with no query-specific signal and by about 0.08 with it). The held-out share is now held out by query — `--test-split` is a share of queries — and the reported score is for new queries. **Behaviour change:** a ranking retrained from the same file reports a lower, honest NDCG, and the partitions differ from before, so a gate that compares it with the production model's earlier figure compares unlike things; retrain the production model to compare like with like.
- **`mloop evaluate` (and `POST /evaluate`) scored a file of queries the ranking model had not seen as one single list.** The model's group key is fitted on the queries training saw, and an unseen query mapped to the missing key, so all of them landed in one group: NDCG came out 1.0000 and DCG far above what ten documents can give, and a partly seen file was scored partly as one list. The file's own queries are scored now, and the same rows give the same metrics whichever ids the model was trained on.

## [0.49.1] - 2026-11-06

### Security

- **`mloop serve` took a model name from the request and joined it into `models/<name>/` and `.mloop/logs/<name>/` without checking it.** A name with `..` in it (`?name=../../other`) made `GET /info`, `/models`, `/experiments`, `/logs` and the other endpoints that take `name` answer from any directory beside the project that is laid out like a model, with an ordinary token; and `POST /train`, which built the name from the request body itself, created its experiment folder wherever the `..` led (this one needs the `admin` role). A model name now has to be a valid model name (lowercase letters, digits and single hyphens, not a reserved word) wherever a request or a configured `MLOOP_MODEL_NAME` supplies one; anything else is answered `400` with the reason, on every endpoint, before a path is built.
- **`POST /train` and `POST /evaluate` kept their data files inside the project by comparing the spelling of the path**, so a symbolic link inside the project that points out of it passed, and the server read the file the link named. The check now follows links, and a link it cannot follow counts as outside.

## [0.49.0] - 2026-11-02

### Added

- **The object-detection training log shows the mean loss of each epoch.** It said how many epochs had finished and nothing of whether the loss was falling, so a detector that was learning could not be told from one that was not. The trainer logs the loss at every step it is asked to (every 50th by default, so a small set logged none); the loss of every step is now collected and each epoch's mean is written beside the epoch count (`Object detection (AutoFormerV2) epoch 3/10: loss 0.4399 (mean of 17 steps)`). Epoch 1 is mostly the first steps' loss falling from a large start; what reads is the epochs after it. On a noisy 60-image set the loss fell to 0.27 by epoch 4 and rose to about 1.2 from epoch 6 on. The other TorchSharp tasks do not log it yet.
- **`mloop predict --score-threshold` (and `scoreThreshold` on `POST /predict`) for object detection, and a mAP over the whole ranking.** The trainer drops every box below its score threshold when it scores, and that was 0.5 for everything — the model a user got, the mAP the quality gate judged, the boxes `predict` printed. A detector can rank boxes well and never be 0.5 confident: on a noisy 60-image set one scored `map_50` 0.06 after 10 epochs and 0.27 after 30 at a threshold of 0.05, and exactly 0 at 0.5 after both. Detectors are now trained to keep every box down to 0.05; `map_50` and `map_50_95` are scored on the boxes at or above the operating threshold (0.5 by default, what the gate judges and `predict` shows — the same values as before, to four decimals), and the new `map_50_ranked` and `map_50_95_ranked` on every box kept. `--score-threshold 0.3` (then lower) shows the boxes a not-yet-confident detector finds — on a 60-image set a detector with `map_50` 0 gave 1 box at 0.5, 187 at 0.3, 12,917 at 0.1 and 63,759 at 0.05 for about 270 objects. A model trained before keeps only boxes of 0.5 and over, so a lower threshold shows no more of it and its ranked metrics are its operating ones; any other task refuses the option.

- **`prep` `rolling` and `resample` take `var`, `median`, `first` and `last`, and `mloop validate` checks a step's `method` and `filter-rows` operator.** The aggregation names lived in the executor alone and an unknown one failed when the step ran; they are now one list shared with both validators (`PrepStepRules.AggregationMethods`), so `method: mode` is refused with the valid names before anything runs. A `filter-rows` operator that compares numbers (`gt` `gte` `lt` `lte`) with a value that is not a number says which step and value are wrong (it was a bare `FormatException` raised on the first row). Needs FilePrepper 0.13.2 for `var`, `median`, `first` and `last` to compute.

- **`mloop analyze profile` says why a column of numbers has no statistics.** The profile reads a column as text or categories when a few of its cells are not numbers
  (`N/A`, `--`) or when its numbers carry a thousands separator, a percent sign or a currency sign, and gave such a column no mean, no range and no word of the cause -
  while `train` and `info` already named both. The profile now adds a flag per column: `numbers-read-as-text` with the count, the first cell and its line
  (nine in ten non-empty cells numbers, at least one not), or `formatted-numbers` with an example. The flags are in `--json` and printed in the table's footer.
- **`mloop train` and `mloop info` count the cells in a numeric column that are not numbers.** A column is typed from the first 10,000 lines of the file, so a column of
  numbers stays numeric when `N/A` or `--` turns up further down, and each such cell loads as a missing value. A 14,000-row file with 785 of them reported no missing
  cell anywhere, `info` called the column numeric in one list and text in another, and the model trained on a column with 5.6 % of its rows gone (R² 0.948 where the same
  numbers without the strings scored 1.0). The count now runs over every row for each column the loader reads as numbers: `train` warns with the count, the share and the
  first cell's line and text, and `info` warns the same and adds `nonNumericCount`, `firstNonNumericLine` and `nonNumericExample` to the column in `--json`. A column needs five
  such cells or half a percent of the rows to be named; the label and a column the project declares a type for are not asked.
- **`mloop train` warns of a column of numbers written for people.** A feature column whose values are numbers with a thousands separator, a percent sign or a
  currency sign (`"1,234.5"`, `12%`, `$3`, `₩5,000`) is read as text, so the model gets its characters and not its size: a regression on a price written
  with its separator scored R² -0.004 where the plain number scored 0.9997, and the only trace was a quality gate refusing the model, with no word of why. The
  data check before training now names each such column, shows a value, and says to write the plain number in the file or convert it in a preprocessing
  script. A column is judged on its first thousand rows: at least five non-empty values, nine in ten of them numbers in a written form, at least one carrying
  the formatting. The label column and tasks that read no feature columns are not asked. `mloop info` warns of the same columns (a price whose values are all different
  also looks like an identifier, and is then dropped altogether), so it is known before a run.
- **`mloop train --epochs <n>`** (also `training.epochs` in `mloop.yaml`, and `epochs` in a `POST /train` request) sets how many epochs a deep-learning task
  trains for - text classification, sentence similarity, NER, question answering and object detection. Those fits run a fixed number of epochs and take no time
  budget, so `--time` cannot bound them, and the count was a constant 10: an object-detection epoch over a few hundred images takes minutes on a CPU. The
  default is still 10. A task that does not count epochs (image classification stops on its own once accuracy stops improving; tabular tasks search trainers)
  refuses the setting, as `--max-trials` refuses a task that runs no search, and `mloop validate` checks it. The training summary lists the count when it is set.
- **`mloop drift` counts the values past the training range as a signal of its own.** The PSI folds them into its two end bins and barely sees a share of a column's values leaving the range: with a tenth of them drawn three times as far out, a window of 1,000 rows reads moderate about half the time, and with a twentieth almost never. Every numeric column now carries how many of the window's values are below the training minimum and above the training maximum, and the exact chance of that many with nothing changed (`C(m, k) / C(n + m, k)` for independent draws from one distribution); the columns where it is under 5 % shared over both sides of every column are named under the table, in `range` / `rangeNotable` of `--json` and of `GET /drift`, and in the message of `trigger check`. With nothing changed some column was named in at most one window in a hundred at 200 columns (about one in twenty at a thousand); with a tenth of a column's values thrown out it is named in every window of 1,000 rows. Like every number `drift` gives it assumes independent rows: rows that arrive in blocks sharing a cause make it name columns far more often (and the PSI read those windows moderate or worse every time). It is read apart from the PSI: levels, the retraining trigger and exit codes are unchanged. Profiles written before the range was kept carry no signal. `FeatureDrift` has a new `Range` member (a constructor argument with a default, and one more value when deconstructed), and `DriftReport.RangeNotable` lists the named columns.
- **`mloop explain` shows which input columns a trained model relies on.** `mloop analyze importance` reads the data - how strongly each column relates to
  the label, whatever model is trained on it - and nothing so far read a model. `explain [experiment-id] --data <file>` scores the model on a labeled file, then
  shuffles one feature column's values among the rows at a time and scores again; the fall of the score is how much the model needs that column (permutation
  importance), in the units of the metric `mloop evaluate` reports for the task, mean and spread over `--repeats` shuffles (3), on at most `--rows` rows
  (2,000, sampled with `--seed`; the same seed gives the same numbers). `--json` writes a progress line to stderr at each tenth of a long run. A column the model did not read as a feature (excluded or ignored at training) is listed
  as not shuffled; the label and the weight column are not features. It is the question to ask when a score looks too good - which column carries it? - or a column
  is costly to collect - does the model use it? The training warning about a near-perfect held-out score, which said what to check but not where, now suggests it. Two correlated columns share what either would show alone. Binary, multiclass and regression models; `--json`
  carries `features` (`column`, `importance`, `standardDeviation`), the `metric`, its direction and the `baseline`. The table lists the 20 columns the model relies on most and says how many it left out (`--json` has every column) - on a table of hundreds of columns the rest fall the score by about nothing.

### Changed

- **Object detection trains with a learning rate of 0.3, not the trainer's 1.0.** At 1.0 the loss fell for four epochs and then rose, and the detector scored `map_50` 0 at the 0.5 score threshold: on a noisy 60-image synthetic set in three of three seeds (0, 0, 0.04; ranked over every box kept, 0.06, 0.00 and 0.34), and 0 on a second such set — a 0 that read as "learned nothing" and came from the setting, not from luck. At 0.3 the loss fell every epoch to about 0.16 and the same three seeds scored `map_50` 0.96, 0.94 and 0.96 (0.92 on the second set); 0.1 scored 0.78–0.87, 0.03 learned too slowly (0.10), and on a 20-image easy set 1.0 and 0.3 were alike. 0.3 is the best of the four rates tried, not a searched optimum, and the sets were synthetic. **A detector trained by an earlier version that scored 0 is worth training again.** The rate is not an option yet.
- **`mloop evaluate test.csv` scores production on that file.** The first of `evaluate`'s two positionals is the experiment, so a lone file name was looked up as an experiment and refused (`Experiment not found: test.csv`). An argument that is not an experiment but names an existing file or folder is now taken as the test data; `evaluate exp-001 test.csv` is unchanged.
- **`mloop calibrate --clear` says when it removes the calibration training fitted.** The file beside a classifier holds the calibration fitted on the search's out-of-fold answers,
  and the metrics recorded for the experiment are the calibrated model's; clearing it (it is also how a calibration you fitted is undone) leaves the trainer's own probabilities,
  which can be far from calibrated, and only retraining brings the fitted one back. The command still clears - that is what `--clear` is documented to do - and now warns
  when what it removed was training's, in the text and in `warnings` with `--json`. Clearing a calibration you fitted is silent.
- **`mloop predict --output <file> --json` is refused.** `--json` answers on stdout instead of writing the CSV, so a file named beside it was never written - the
  command exited 0 with the JSON and the path holding nothing. The two are alternatives (the command's description always said "`--json` or `--output`"); the pair
  now ends with an error that says so, before anything is predicted. A caller who passed both and read the file gets the error instead of an empty path.
- **`mloop analyze outliers` and `info --analyze` leave out the local outlier factor above 20,000 rows, and say so.** DataLens 0.21.1 skips the two analyses
  that are quadratic in the rows above a row threshold; `analyze outliers` on 50,000 rows takes 0.9 s instead of 43 s. The skip is reported as a warning
  (printed, and in `warnings` with `--json`) because the answer changes: with the local outlier factor out, a row is an outlier when isolation forest and Mahalanobis
  distance both flag it. Builds on DataLens 0.21.1 (the pin moves with this change).

- **`mloop drift` no longer reads a window of unchanged data as "moderate" because the table is wide or the window short.** The PSI levels (0.1, 0.25)
  are the reading for large samples. A window of 300 logged predictions against a training profile has a PSI of about 0.03 in each column with
  nothing changed, and a bin that expects a handful of rows - the missing values' - reads 0.1 on that bin alone when the window holds none of them; on
  a table of fifty columns one such window in five read "moderate", on two hundred one in two, and on a thousand nearly all (a thousand rows: none).
  The level of a column is now read against the larger of the usual threshold and `FeatureDrift.Bound` - the PSI that a window of its size would
  stay under in 95 % of windows across all the profile's columns (`DriftMeasure.NoDriftBound`; `noDriftBound` in the `--json` signal and the REST
  answer) - and the window's shares are counted with half a row more in every bin, so a bin that expects six rows and gets none is not a distribution that
  left. With nothing changed, 2-10 % of windows read "moderate" at any width - about 10 % for two hundred columns against a profile of 5,000 rows, about 4 % against one of 500 (the profile is itself a sample, which sets the rest); a move of half a
  standard deviation, a variance up by half, a strong shift in a category's shares or missing values going from 2 % to 10 % in one column is still caught in nearly
  every window of 300 rows (0.3 standard deviations: six in ten, from seven). The reported `psi` is the smoothed one and is a little under the old one on a column with
  empty bins; "significant" is unchanged in practice for a training profile of thousands of rows - it had no false alarms in the measurement (a small training set and the `input_drift` retraining condition: see Fixed).
  `FeatureDrift` has one more member (`Bound`).
- **A trainer that fails three times in a row without ever scoring is retired from the search, and a search whose every trainer is retired ends at once.**
  A run where nothing works - a native library that is not installed, a column no trainer can read - used to keep trying until the whole
  time budget was gone, and a trainer that could not run on this machine kept being proposed beside the ones that could. A trainer that has
  scored is never retired: its failures belong to the settings that failed, which the search already steers away from. The error that ends a
  search says it stopped early, names each retired trainer's failure, and no longer advises a longer time budget
  (`NoSuccessfulTrialException.AllTrainersFailed`).
- **The search keeps the top-scoring trial unless its model is very large.** It used to replace a top model of 100,000 leaves (trees × leaves) or more
  with the smallest model within one standard error of its score; an ordinary model of a few hundred trees reaches that, and on sixteen public
  tables the swap cost score (up to 0.0066 RMSE and 0.0063 AUC, twice the standard error on two tables, at 60 and 240 seconds) with no cost
  in time to give back. The rule now starts at 10 million leaves (about 200 MB on disk), where keeping the model is what costs. A model you
  trained before is unchanged; a new search can pick a larger model than it did, and `trials.ndjson` marks the trial the model was refit from.
- **`mloop analyze` and `info --analyze` say when an analysis did not run or left columns out.** DataLens answers an analysis it cannot run with an empty
  result and a warning of its own, and the empty result read as a finding: `analyze correlation` on a two-row file printed "No high-correlation pairs
  found", and on a file with one numeric column the same. The warnings that mean the analysis did not run (too few rows, too few numeric columns,
  every pair undefined, a failure), or ran on less (constant or empty columns set aside, named), are now printed and carried in `warnings` with `--json`.
  Warnings that describe the data rather than the analysis (repeated rows, a column pair that is one column, a covariance that may be singular) are not.
- **`prep` steps run on FilePrepper 0.13.2 (the pin moves with this change).** What a `prep` step now does that it did not: `fill-missing` with `mode`, `forward` or `backward`
  fills by those names instead of writing `0`; `extract-date` reads a value ending in `Z` or a UTC offset the same on every machine and counts the ISO week; a clock kept in
  a date is kept. A table written with decomposed Hangul (the form macOS gives many files) is read as the same text as the table written with syllables. Numbers are written
  in one form (no thousands separator, finite), so a column of `"1,234"` needs a `clean` step before it is a number. A file with no columns, or a header naming a column
  twice, is refused where it is read instead of being passed on with a column gone.

### Fixed

- **Training a deep-learning task twice on the same data gave a different model in every process.** The TorchSharp trainers (text classification, sentence similarity, NER, question answering, object detection) seed libtorch themselves, but the first fit of a process also drew from a generator nobody had seeded: on one 20-image set, four processes scored `map_50_95` 0, 0.19, 0.31 and 0.33 with the same images, settings and `MLContext` seed, while two fits in one process agreed. libtorch is now seeded (42, like every other MLoop seed) before each of these fits, so a process repeats the detector it trained before: three processes, one value (0.3167). The seed does not make a fit good, only repeatable; a detector that finds nothing now finds nothing every time.
- **An object detector that scored `map_50` 0 was reported as having "learned nothing" and advised to "train again".** `map_50` 0 means no box passed the trainer's score threshold (0.5) and matched an object, which is not the same: on a noisy 60-image set a detector ranked boxes with `map_50` 0.06 after 10 epochs and 0.27 after 30 (scored at a threshold of 0.05) and had 0 at 0.5 after both — it found the objects and was never 0.5 confident. The warning now says what was measured, and since training is repeatable the advice is to change something (more epochs with `--epochs`, more images) rather than to run it again.
- **Orders that were the machine's culture order are ordinal.** Hook scripts and preprocessing scripts run in file-name order, and the default string comparer sorts by the current culture, so names with mixed case or punctuation ran in a different order on different machines; the saved `CategoricalValues` of a schema, the order files are merged in, the unknown values in a prediction report, and the order of model and metric names in `status`, `compare` and `/status` were the same. Scripts, saved lists and merge order now sort ordinally (`01_a.cs` before `01_b.cs` before `02_Z.cs`, upper case before lower case), and names meant for reading sort ordinally ignoring case. A text comparison without a `StringComparison` is a build error under `src` and `tools` (CA1310).

- **The pre-train and pre-predict hook templates count rows without blank lines.** `mloop new hook` generates a row-count check that counted every line of the data file minus the header, so a file with trailing blank lines passed a minimum-rows check it should have failed.
- **`mloop evaluate --weight` (and `--against`, `explain`, `threshold`, `calibrate`) work when the weight column is one of the model's own inputs.** A model trained on a file that has a `w` column
  without `--weight w` reads `w` as a feature; counting the evaluation rows by `w` took the column out of the feature vector the model reads and the evaluation stopped with
  `Feature vector dimension mismatch`. The weight is now read a second time under its own name and the vector keeps its width. The same failure stopped `--against` whenever the baseline
  read the candidate's weight column as a feature, such as an experiment trained with `--weight` set against one trained without it, which is how to ask whether weighting helped. `explain --weight w` also left `w` out of the list although the model reads it, so the column a model relied on was the one never reported; it is now
  shuffled like the others while each row keeps its own weight.
- **`GET /compare` no longer recommends promoting a model that `POST /promote` refuses.** The verdict stays on the optimized metric (`candidateIsBetter`), but when the candidate is better and
  the quality gate or the project's gate policy would refuse it, `promotionRefusal` carries the reason and `recommendation` says `Do not promote …` where it said `Promote …`,
  as `mloop compare` already did for a model that answers one class for every row.
- **`mloop list`, `compare`, `status`, `promote` and an experiment's `report.md` show an undefined metric as `not measured`.** A metric the evaluator could not measure is stored as the worst
  value a double holds so that it never wins a ranking, and these tables printed that value as a 308-digit number (`train` and `evaluate` already said `not measured`). `compare` also
  no longer marks an undefined value as the best of its row. The `--json` outputs are unchanged.
- **`mloop evaluate` says why an r² cannot be given, and shows an undefined metric in words.** A file of a single row, or whose label never varies, has no spread to compare the error
  with: the evaluator answered a single row with an r² in the millions and a constant label with minus infinity, which was recorded as the worst value with no word of why.
  `evaluate` now warns (`The evaluated file's label never varies, so r_squared is undefined …`), keeps the errors, and the table (and the overfitting check) shows an undefined
  metric as `not measured` instead of a 308-digit number.
- **`mloop predict` and `mloop evaluate` answer a file whose columns are in another order the way they answer the same rows in the training order.** The loader merges a file's
  numeric columns into the model's feature vector by position, so a file that carried the same columns in a different order (an export from another system, the label moved
  to the front) fed every slot the wrong column and the model answered without a word: a regression model's answers differed from the original file's for 116 of 120 rows, and
  `evaluate` reported the damage as a model quality. The columns the model was trained on are now put back in its order before the file is read (the file's other columns
  follow); a file already in order is read as it is. The serving path (`predict --json`, `POST /predict`) reads rows by name and was not affected.
- **A clustering row's `clusterId` in `predict --json` and `POST /predict` counts from 0, like the file predict.** The structured answer gave ML.NET's cluster key (1 to k) while
  `mloop predict` wrote the same cluster as 0 to k-1, beside `Score.0`, `Score.1` and so on, and the `distances` array is indexed from 0: `distances[clusterId]` was the wrong
  centroid. The id is now the index into `distances` of the nearest centroid in both. **This changes the `clusterId` of every clustering answer from the served path**, and the
  cluster recorded in a prediction log from it: subtract 1 from `clusterId` values recorded before.
- **`mloop predict --json` and `mloop serve` answer a ranking model whose query id is a number.** The saved schema listed the group column as a plain numeric feature, and
  the paths that build the feature vector from the schema (`predict --json`, `POST /predict`) put it into the vector: a ranking model trained on `q,f0,f1,label` with `q`
  = 0, 1, 2... took 2 features and was given 3, and every request failed with `Feature vector dimension mismatch` while `mloop predict` to a CSV, which keeps the group column
  out of the range, worked. The group (ranking) and user and item (recommendation) columns are recorded as read by name when a model is trained, and the experiment
  store marks them so when it loads a record written before - existing experiments need no retraining.
- **`mloop evaluate` of a clustering model works.** A clustering project records an empty label, and `evaluate` looked for a column named "" in the file: every unlabeled
  clustering model failed with `Specified label column '' was not found`. The file is now read without a label for a task that has none.
- **A clustering run no longer reports metrics it could not compute as 0.** `normalized_mutual_information` (it needs a label; ML.NET answers NaN for the rows of an
  unlabeled clustering, which `train` and `evaluate` wrote as 0 into every such run) and `davies_bouldin_index` (ML.NET answers 0 when fewer than two clusters
  hold a test row - a 0 that reads as the best possible index, and that the K search already treated as unavailable) are left out of the result when they are not
  defined, in `train`, in `evaluate` and in the experiment's `metrics.json`; `average_distance` is unchanged. One mapping from ML.NET's clustering metrics to MLoop's names
  (`MetricReport`) serves both commands.
- **`mloop train` no longer reports scores for a regression test partition that cannot give one.** A file of four or five rows leaves a 20 % test partition with no row, and
  the evaluator answered it with `r_squared`, `rmse` and `mae` all 0 - a perfect error next to no explained variance - which `train` printed as measured; six rows leave one
  row, and `r_squared` came out as 17,940,886. Both are now recorded as undefined (the worst value of the metric's direction, as for a model that scores NaN), `train` says
  why, and the quality gate keeps the model out of production (`its r_squared could not be measured`). `r_squared` is also undefined, and recorded so, when the test rows share
  one label value. A metric recorded as undefined is shown as `not measured` in the `train` table and the diagnostics instead of a 308-digit number.
- **The Platt fit stays near the identity when the rows fix only one number, and a temperature is never worse than leaving the probabilities as they are.** When the
  rows a binary model is calibrated on all sit at one probability (a model that learned nothing, or one whose answers are all exactly 0 or 1) only
  `slope * logit(p) + intercept` is determined, and the fit wandered along the flat direction to a slope of 2e4 and an intercept of -3e5 - which maps every
  other probability to 0. The fit now carries a pull toward the identity worth a millionth of the weight (it moves a fit the rows pin by about that much), so
  such rows give the calibration nearest to leaving the probabilities alone. A multiclass temperature whose search ended on a loss that is flat below 1 (rows the
  model is sure of and right about) could land above 1 with a worse loss; it now falls back to 1 when the search does not beat it.
- **A binary model's probability calibration no longer runs away on a handful of rows, and its precision and F1 no longer contradict its recall.** The Platt fit
  (`mloop train`, `mloop calibrate --method platt`) took a full Newton step every iteration, which overshoots when few rows are fitted: on 24 out-of-fold rows of a
  model that ranked them perfectly (AUC 1.0) the slope went to -5e5, every calibrated probability became 0, and the model answered "no" to every row - recorded
  with `precision` 1.0 and `f1_score` 1.0 next to `recall` 0, because the metrics counted from the model's answers replaced only the ones they define
  (no row was predicted positive, so `precision` was undefined and the evaluator's own value, counted from the raw scores, stayed; the same in `mloop evaluate` of a
  model with a calibration or a threshold). The fit now halves the step until the loss falls, so it converges where it used to diverge and is unchanged where it did
  not; an answer-based metric the answers leave undefined is removed instead of kept, and `f1_score` is 0 (not absent) when the rows hold a positive and the model predicted
  none - so the performance diagnostics say that the model answers one class at its decision threshold. Calibrations fitted before this keep their coefficients; refit with
  `mloop calibrate`.
- **`train --test-split 0` (a negative share, `training.test_split: 0` or a `POST /train` request with `testSplit: 0`) is refused instead of reporting training scores as test scores.**
  A share that holds no rows out trained on every row and reported the scores of those same rows as its test metrics - accuracy 0.96 where a held-out 20 % gave 0.85 - with no
  warning, and the model could be promoted on them. A share outside 0 and 1 is now refused with the reason, as `mloop validate` already said of the file's value
  (a time series and a task without a label hold nothing out and are left alone). **This changes a run that passed 0 on purpose**: it must name a share between 0 and 1,
  or supply its own test file.
- **`train` names a classification label that is not a column of the file.** It was reported as "Cannot train a classifier with only one class", the failure of the next step; the
  message is now "Label column 'x' not found", with the columns the file has and the one that differs only in case.
- **`evaluate` and `predict` no longer warn that a numeric column "does not read as numeric" for a table whose every value is a number**, when a text column holds quoted line
  breaks: the check read the file line by line and took the second line of such a field for a row of its own ("50 of the first 200 rows do not read as that ... those values
  load as missing"). It reads CSV records.
- **`analyze profile` flags a strictly increasing id column in a table whose text column holds quoted line breaks**, as it does without them; the check read lines.
- **`prep run` reports the records of a table, not its lines.** Each line break inside a quoted field was counted as a row (403 records reported as 471 rows); the transformed file was
  right, the counts were not.
- **`evaluate --json` and `explain` name the file they were given.** When the file's Hangul was written as jamo and the text had to be composed first, they named the temporary copy
  (`testDataFile`, `data`).

- **A file with a numeric column the model was not trained on no longer fails with "Could not find input column".** `predict`, `evaluate` and every command that loads a
  data file folds the numeric columns of the file into one vector; a model trained on a single numeric feature reads a column named after it, and found none once a second
  numeric column (a weight, an id) made the vector. This was the case `evaluate --weight <column>` exists for - a test file whose weight column the model never saw -
  and it failed before reading the option. The vector the loader narrows to the trained feature now takes the name training gave it. A model trained on two or more
  numeric features, which read the vector, was not affected.
- **`mloop predict --model <file>` uses the experiment record of the model it is given.** The columns a model was trained on, its label and its task are in the
  experiment record beside it, not in the file. The command looked that record up by the name of the file's folder *in the current project*, so the file in a
  model's `production` slot (which holds a pointer, not the record) and a model kept with a copy of its experiment folder somewhere else were scored as the data reads: a
  classifier trained on `yes`/`no` answered `True`/`False` with a `Score` column in place of `RawScore` and no `Confidence`, and a categorical column or a changed column type
  could fail. The record is now found from the file's own location - the experiment folder it sits in (or a copy of one), or the experiment a production slot points at -
  and the answer is the one `mloop predict` gives. A record that is not an experiment of this project gives the schema, label and task but no experiment id (predictions
  are logged without one), and a folder of another project that shared an experiment id no longer takes this project's record. A bare model file still warns that its
  training schema is unknown.
- **`mloop predict --model <file>` says so when the file is not in an experiment folder.** A model file carries no record of the columns it was trained on - that sits in
  its experiment folder - so a model from anywhere else was scored with the data read as it comes, and a table whose categorical or changed columns read differently from
  training failed with "Feature vector dimension mismatch", a message about the data. It now warns first that the training schema is unknown and points to
  `--experiment <exp-id>`. The `--output` help also named a default file (`predictions/predictions.csv`) that the command has never written: it is
  `predictions/<model>-predictions-<timestamp>.csv`.
- **`sample create --from`, `prep run`, `preprocess`, `features select` and `validate` read a workbook, a Parquet or a JSON data file as the table it holds.** Each
  of them opened its data path as lines of text. `sample create --from rows.xlsx` took the zip's bytes for 57 rows and wrote a sample of binary garbage (a JSON file was
  refused as empty); `prep run` failed in the CSV parser, and `preprocess` handed its scripts the unreadable file; `features select --keep a,b` on a project whose
  training data is an Excel file wrote the first bytes of the archive into `mloop.yaml` as the name of an ignored column, and `--drop` skipped the column it was asked to
  drop as "not in the header"; `validate` reported the label missing from a header made of the same bytes. They now convert the file as `train`, `info` and `evaluate`
  do, and a sample or a prepared file is written as `.csv` whatever the input was. `sample create` takes `--records` for a JSON file whose rows sit in a nested array.
- **A served JSON row names its columns as text, not as bytes: decomposed Hangul (NFD) is the same column as composed Hangul (NFC).** `POST /predict` matched a row's
  keys to the model's columns by bytes (ignoring case only), so a client that writes `지역` as jamo got either a refusal - "none of the model's input columns", naming
  the same-looking columns it expected - when every key was in the other form, or a score made with those columns read as missing when only some were. Values were
  already matched as text; keys now take the model's spelling in the same way.
- **`evaluate`, `explain` and `predict` on a file no longer fail with `Could not find input column 'Features'` when a numeric column holds a few strings.** A file
  whose `reading` column carries `N/A` or `--` in some rows is read with that column as text, which left one numeric column - and a single column keeps its own name
  instead of forming the `Features` vector a model trained on two or more numeric features reads. The trained feature range was repaired only when inference had
  formed a vector at all. It is now rebuilt from the saved schema whenever the model expects one, so the strings load as missing values, as they did in training. A
  large file hid it (a column is typed from its first 10,000 lines), which is why the same data worked at 14,000 rows and failed when cut to a few hundred;
  `predict --json`, which scores rows, never failed.
- **Hangul written as jamo (NFD) is read as the same text as Hangul written as syllables (NFC).** A CSV saved on macOS, or exported by a tool that decomposes,
  carries `서울` as different bytes from the `서울` a model was trained on, and the two look identical. Compared as bytes, a category was a value training never
  saw - replaced by the most frequent one in `predict`, and silently scored as unknown in `evaluate` (R² 0.9997 became 0.48 on the same rows) - and a column
  `지역` was "missing" from a file that visibly has it. Every command that settles its data file now reads delimited text through one step: a UTF-8 file whose
  text is not composed is read from a temporary copy that is - the file you named is not touched, and line endings, a byte-order mark and quoting stay as they
  were. A file in another encoding is never rewritten. Served rows (`POST /predict`, `predict --json`) and the categorical check match a category as text too.
  A column named in the other form than the one the model was trained on is still refused, now with a message that says the two are the same text in
  different Unicode forms and how to compose the file. A model trained on a decomposed file keeps its spelling: a composed file is matched to it.

- **`mloop predict --output <file>` on a forecasting model wrote the forecast somewhere else.** The path was accepted and ignored: the forecast always went to the
  conventional `predictions/<model>-forecast-<time>.csv`, and the file named stayed absent. It now goes to the file named (relative to the project), and to the
  conventional name only when none is given.

- **`mloop train --analyze-data --generate-script <path>` says when it wrote no script.** The generator writes one only for a high or critical finding; with
  none, the command ended without a file and, under `--json`, without a word. It now warns "No preprocessing script was written: ...".

- **`mloop train --analyze-data --json` answered with nothing.** The data check is that run's whole job — it trains nothing — and it showed its findings
  only on the console, which `--json` silences, so a consumer read an empty stdout and a zero exit: the same as data with no findings. The findings are now
  one `analysis` event (`issues`, each with `type`, `severity`, `column`, `description` and `suggestedFix`; the list is empty when the check found nothing),
  and a script written by `--generate-script` is a `script` event with its path.

- **A file that does not split into columns says which line is the odd one.** "Unable to split the file provided into multiple, consistent columns ... check for
  a consistent number of columns" left the reader to find one short or long row in a file of thousands - in `train`, `info` and every command that reads the
  file's layout. The refusal now ends with the first such line - "Line 10 has 3 field(s) where the header has 4." Lines that belong to a quoted field spread over
  several lines, and blank lines, are not counted as short rows, and a file whose header is a single field (not comma-separated) gets no hint.
- **A table's blank line is not a row in the training-time checks either.** The size warnings ("only N rows", "N samples for M features"), the "no data rows"
  check and the row count the training-time estimate is made from counted a blank line as a row, while the loaders skip it: three trailing blank lines turned
  a critically small file of eight rows into one of eleven, and a file of a header and blank lines was reported as having no valid label values rather than
  no rows. They now ask the same question the loaders, `info`, `predict` and the training summary ask.
- **`mloop predict` reads a file of fewer than a hundred rows that has a blank line.** A prediction file has no label column, so predict wrote a copy with an
  empty one in front of every line - a blank line became `,`, a line of the wrong width, and among fewer than a hundred rows it failed the split of the file into
  columns ("unable to split the file into multiple, consistent columns", with no word about the blank line). Blank lines are left out of the copy, as everywhere
  else they are no row.
  `--include-features` wrote each row's features beside the prediction of the previous row from the first blank line on, because it paired the input with the
  predictions by line number and the blank line has no prediction; the blank line is now left out of the pairing too.
- **`mloop info` describes a file of one column, and `info`, `analyze profile` and the data summary `train` prints no longer count a table's blank lines as rows.** A one-column file (a series) failed with "unable to split the file into multiple columns" - the layout training splits a file by - although `analyze profile` and `detect` read it; `info` now reads such a file from its sample. Blank lines after or between the rows of a table were counted as rows with every value missing (3 rows and two blank lines reported 5 rows, a column 40% missing), while training and `sample create` skip them (the summary `train` prints said 303 rows for 300 and two blank lines, beside a label check that said 300); all three skip them too, by one rule. In a file of one column a blank line stays a missing value, the way the series commands read it.
- **`mloop detect` and `mloop analyze series` no longer close up a one-column file over a blank line.** The reader takes a blank line for nothing, so a series
  stored one reading per line with a reading missing came out shorter and every reading after the gap sat at the wrong row - `detect` named the wrong rows.
  A blank line inside a one-column file is now the same error as a non-numeric value: the series must be fully numeric with no gaps. (In a wider file the
  empty cell already failed.)

- **`mloop info --analyze` and `mloop analyze` no longer run change-point detection nobody reads.** DataLens switches on every analysis it has unless told otherwise, and change points - added in a later version than the code that builds the options - ran on each call, quadratic in the number of rows: `analyze correlation` took 10 seconds on 50,000 rows and about a quarter of an hour on a million, for four numeric columns, to show a correlation matrix. The options are now built in one place from everything off, naming what each command shows, so a switch added later stays off until it is asked for: `analyze correlation`, `distribution` and `importance` take 0.4 to 0.7 seconds on 50,000 rows and about 2.5 seconds on a million. `info --analyze` and `analyze outliers` still take seconds to minutes on large files because the local outlier factor DataLens runs there is itself quadratic in the rows (8 seconds at 25,000 rows, 34 seconds at 50,000).

- **A model trained on a few hundred rows no longer reads windows of unchanged data as drifted, and `input_drift` no longer asks for a retraining on the noise of a small
  training set.** Three things were wrong. The two bins past a numeric column's training range expected nothing, but a new draw lies past the largest (or under the
  smallest) of n training values with probability 1 / (n + 1) on each side - a window of 300 rows carries a stray value or two in most columns of a 500-row profile; the
  bins now expect that share. The training profile's shares were taken as exact, though a bin that held two or three training rows - 2 % missing values over 150 rows - or
  none, which counted as 0.0001, made a window with nothing changed read 0.1 on that bin alone; they are now counted with half a row more in every bin, as the window's
  already were (over thousands of rows this changes nothing). And the `input_drift` condition fired at the bare threshold; it now needs a column over the threshold *and*
  over the bound the levels are read against, and a condition that is over the threshold but within the bound says so in its details. Simulated, windows of 300 rows with
  nothing changed against 8 training profiles each, fifty columns: with 150 training rows 4 of 200 windows ask for a retraining (9 with 1 % categories; 0.48.0: all of 200
  in one simulation), with 500 rows none (0.48.0: 2 of 200, and 38 at two hundred columns); "moderate" or worse is read in 6 of 200 windows at 150 rows and 7 at 500
  (0.48.0: 134 at 500 rows). One column moved by a standard deviation is still caught in every window; by half a standard deviation in about as many as before (107 of 200
  against 120 at 150 rows, a count that included the false alarms). Weakest case measured: 100 training rows, two hundred columns, 1 % categories - 38 of 200 windows ask
  for a retraining. A drift answer over a training profile of fewer than 150 rows says so, and that a "moderate" reading is weak evidence.

## [0.48.0] - 2026-10-30

### Added

- **`mloop train --max-trials <n>`** (also `training.max_trials` in `mloop.yaml`, and `maxTrials` in a `POST /train` request) stops the trainer
  search after `n` trials, within the time budget. The time budget caps the clock and this caps the work; the search's seed is fixed, so with it
  set the search is the same on a fast machine and a slow one — a pipeline that trains in CI and on a laptop, or a test that must not depend on the
  runner's speed. A value below 1, or a task that runs no search (clustering, anomaly detection, recommendation, forecasting, deep learning,
  image anomaly), is refused with the reason; `validate` reports it. A trial limit replaces the automatic time estimate (which would run the
  same fixed-seed search twice): without `--time` the budget is the default ceiling, and `--auto-time` with a trial limit is refused. `TrainingConfig.SearchMaxTrials` was an internal property and is now the
  public `TrainingConfig.MaxTrials`.
- **Settings in `mloop.yaml` that nothing reads are reported.** The file has always been read leniently, so a misspelled key was dropped
  without a word — a `no_worse_than_prod` meant a promotion rule that was never judged, a `time_limit_secs` an automatic time budget. `validate`
  now lists each unknown key as a warning with its path and the nearest setting it does read, and every command that loads the file says so
  once per run. Model names, column names and other keys of your own are never reported.
- **`mloop analyze series <data> [--column <col>] [--max-lag N] [--around-trend]`** reads a numeric column as an ordered series
  and reports its structure for choosing a model order or a transform: the autocorrelation and partial autocorrelation functions
  with the white-noise band and Bartlett's limits, the augmented Dickey-Fuller test (H0: a unit root) and the KPSS test
  (H0: stationary) read together at 5% (`stationary`, `non-stationary`, or `unsettled` when the two disagree or neither rejects),
  and the dominant period. The tests are evidence, not advice: whether to difference, detrend or leave the series alone stays the
  caller's choice, so no step is proposed. `--around-trend` tests around a linear trend instead of a constant level. `--json`
  answers the usual analyze envelope; a series with fewer than 10 observations, a gap or a constant value is refused with the
  reason.
- **`mloop threshold --precision <p> --guarantee <δ>`** chooses a decision threshold whose precision is certified, not merely
  observed. The usual choice is the lowest threshold that reached the target on the file — the luckiest reading of its rows,
  whose true precision lands below the target in about half the files (measured on synthetic calibrated scores). With
  `--guarantee`, thresholds are tested from the strictest down with an exact one-sided binomial test at risk δ, the walk
  stops at the first it cannot reject, and the last rejected one is chosen: with probability at least 1 − δ its true precision
  reaches the target. It needs enough rows (29 right answers for 0.90 at δ = 0.05) and is refused, writing nothing, when the
  file cannot carry it; a precision of 1 is never certified. `decision-threshold.json` gains a `guarantee` block (`delta`,
  `hits`, `rows`, `lowerBound`). Without the option nothing changes.
- The guide's scripting section says plainly that the C# files under `.mloop/scripts/` run, with the user's permissions, whenever the
  command that uses them runs — training a project you cloned runs its scripts, and nothing asks first.
- Dependency updates: FilePrepper 0.13.0 → 0.13.1 and DataLens 0.20.0 → 0.21.0 (UInsight 0.38.0), which carry the series statistics above.

### Changed

- **The trainer search keeps the training rows in memory instead of parsing the file again on every read.** A trial fits its pipeline once per fold and each fit
  reads the rows several times; from a CSV every read parsed them again, so a linear, SDCA or forest trial that needed a fraction of a second of
  learning spent several on reading. On sixteen public tables the same minute holds 28 % more trials on average (up to 2×), with no table's score worse
  by more than its standard error's double; a gradient-boosted tree trial, whose cost is the learning, is unchanged. The rows are kept when
  rows × columns is at most 50 million cells (a few hundred megabytes); a larger table is read from its source as before.
- **`drift` and the retraining trigger compare from 300 logged predictions, not 100.** A column is cut in ten bins, and with no change at all the PSI of
  a window of n rows is about 9 ÷ n. At 100 rows ten columns read "moderate" in nearly every window and "significant" — the level the trigger acts on —
  in one window in twelve, thirty columns in one in four, a hundred columns in more than half (simulated, no drift); at 300 rows a hundred
  columns reach "moderate" in one window in fifteen and never "significant". A window or a slice under 300 rows now answers "not enough
  predictions" instead of a level.
- **A class limit in a `gate:` policy must name its `max`.** A limit written without one (or with the key misspelled) used to read as 0% and
  refuse every model without saying why. `validate` now reports it as an error, and a promotion judged against such a limit is refused with
  the reason stated.
- **LightGBM's search may try as few as 2 examples per leaf (was 20).** The lower bound of `MinimumExampleCountPerLeaf` was LightGBM's own default and the floor of the declaration this space was ported from; FastTree already searches down to 2. The starting value stays 20. On 16 public tables (3 splits, 60 s) the change left 14 tables unchanged and improved two (wine quality RMSE -1.3%, credit-g AUC +0.0025, both near the noise of three splits) and worsened none, so it is taken as a widening that costs nothing measured rather than a proven gain. A seeded search that picks LightGBM follows a different path from this version on.

- **A gate that sets the candidate against production on its own evaluation set (`gate.data` with `gate.no_worse_than_production`) now decides the promotion, in place of the comparison of recorded scores.** The recorded scores are each model's score on the held-out part of the data *it* was trained on; once the data has moved they describe different distributions, and the model that has stopped fitting keeps the better-looking number — a model retrained on the new data was kept in staging with `it does not beat production on accuracy: 0.855 vs 0.89` while the row-by-row comparison on the new data said the candidate was better (error rate 0.12 against 0.47). A project with such a gate is unaffected for a candidate production beats on the gate data (still refused, whatever it recorded) and gains the promotion of one it does not. A project without one keeps the recorded-score rule; the reason it prints (`keptInStagingReason`, `mloop train`) now says the two numbers are each model's own held-out score and names `mloop evaluate <exp> <data> --against production` and the gate as the way to compare them on the same rows.

- **⚠ Breaking: a binary classifier's prediction CSV calls the raw trainer score `RawScore`, not `Score`.** `Score` meant two
  values — `--json` and `POST /predict` answer the positive-class probability under `score`, while the CSV wrote the trainer's
  raw margin under `Score` (for example −3.43 beside a probability of 0.335) and the probability under `Probability`. The
  probability is still `Probability`; only the margin column is renamed, and it keeps its place between `PredictedLabel` and
  `Probability`. Migration: a script that reads `Score` from a binary classifier's CSV and wanted the probability should read
  `Probability` (or `score` from `--json`); one that wanted the margin should read `RawScore`. Other tasks are unchanged — a
  regression's `Score` is its prediction on every path, and multiclass `Score.<class>` columns are as before.
- The `docker-compose.yml` that `mloop docker` writes says why the `./models` mount exists and that its host folder must be one
  the Docker VM shares: an unshared folder mounts empty, hides the models the image was built with, and `/predict` answers
  "No production model found".
- Dependency patch updates: `Microsoft.Extensions.*` and ASP.NET Core packages 10.0.13 → 10.0.14, `System.CommandLine` 2.0.13 → 2.0.14.
- **`mloop train --task image-anomaly --bank-size N` keeps a coreset, not a random subsample.** The N patches are chosen greedily —
  each one the farthest from those already kept (PatchCore's k-center choice, measured after a random projection to 128 numbers) —
  so a texture seen on a few pictures survives a small bank where a random draw mostly loses it; `selection` in
  `image-anomaly.json` says `coreset` (models trained before keep `random` and are read as before). On synthetic textured pictures
  with three rare normal textures, a bank of 1,024 of 46,080 patches scored AUROC 0.975 as a coreset against 0.835 as a random
  subsample (all patches: 0.982); on pictures without rare textures the two were within one missed defect. Training costs more:
  138,240 patches down to 15,360 took 12 s end to end on 30 threads, 0.8 GB resident. From more patches than fit in memory at
  once (about 2 GiB of numbers) the bank is still a seeded random subsample, and training says so.
- **`mloop compare` with no experiment ids and no `--name` compares the default model's experiments** — as `list`, `feedback`,
  `trigger check`, `drift` and every other command that takes a model name already did; it used to refuse with "Model name
  is required". A project with no experiments answers an empty comparison, not an error.

- **`POST /predict` tells the caller what a row left unsaid.** A feature column a row does not carry, and a value in a numeric
  column that is not a number, were read as missing and the model answered as confidently as for a complete row. The response's
  `warnings` now names each such column once, with how many rows are affected (and an example of the unreadable value); the
  prediction is still made — a missing number stays a missing number.
- **`mloop promote` of the experiment already in production is a stated no-op** (`status: "unchanged"` under `--json`): no backup
  of the model onto itself, no new entry in the promotion history, no confirmation to answer. `--force` promotes it again.
- **`GET /status` no longer reports a time budget the project never set** — an unset `time_limit_seconds` is left out of the
  model's `config` entry (it was 300), as `mloop status` says "auto".

### Fixed

- **`drift` sees a column leave the range it was trained on.** A numeric column is cut in ten bins that are open at both ends, so values far past the
  training maximum sat in the end bin beside the rows that were there — and when the maximum was tied across many rows (a capped column), a window
  that had all moved past it changed that bin's share very little and read as moderate at most. The profile now keeps the training minimum and maximum
  (profiles written before read as they did) and counts the rows below and above the range as bins of their own, reported as `< min` / `> max`;
  a constant column that takes a new value drifts.
- **`drift` no longer reports a shift in inputs that did not move when a column's values differ only below single precision.** The model reads every
  number as a single-precision float, and the prediction log records that value — a training file's `0.999999993939` is the `1` in the log, and
  `15.0013` written as `15.001299999999999` is `15.0013`. The profile's cut points were compared in double precision, so rows drawn from the
  training data fell in other bins than the ones the profile counted them in: a wind speed in steps of two and a ratio column rounded to nine
  digits each read as significantly drifted (PSI 0.6 and 12), and the retraining trigger reads the same level. Values and cut points are now
  compared as the model reads them; profiles already on disk read the same way.
- **A model promoted while `mloop serve` answered could fail the requests in flight.** `promote`, `rollback` and `auto-promote` wrote the
  production files in place — `model.zip` was removed and rewritten, `metadata.json` truncated — so for the length of the copy a prediction found
  no model (HTTP 404 `No production model found`) or a missing file (500). Files other processes read (the production slot, the decision
  threshold, the calibration) are now replaced through a temporary file beside them and renamed over the old one, so a reader sees the old
  content or the new, never neither. Found by a new lifecycle check under load: sixteen clients at once, a promotion and a rollback while eight
  clients keep predicting.
- **`train` printed its "Removed excluded column(s)" line twice.** The training and test slices each load the file with the exclusions
  already decided, and each announced them again. The decision is announced once, where it is made.
- **`compare` recommended experiments that `promote` would refuse.** It ranks by metric, and a model that answers one class for every row can
  lead on accuracy; the recommendation named it anyway, and the `promote` it suggested was refused. The recommendation is now the best
  experiment the promotion gates accept (the fixed quality gate and the project's `gate:` policy), a line names each one ranked ahead that
  they refuse and why, and `--json` carries `recommended` and `held` beside `best` (the metric's first, unchanged). `promote --best` likewise
  sets aside a pick the project's `gate:` policy refuses and takes the next best, as it already did for the fixed gate.
- **A trial the time budget cut off could be recorded as a failed trial.** When a trainer's fit was stopped by the budget and the stop
  surfaced as an exception other than a cancellation, the search listed that trial with its error and no metrics (in `trials.ndjson`, the
  leaderboard and the trial events) as if the trainer could not fit. A failure after the budget has been cut is now the cut: the trial is
  dropped and the search ends with the best it has. A trainer that fails before the cut is still recorded as failed.
- **A binary trainer without a probability whose search kept no out-of-fold answers had its probability calibrator fitted on the test
  rows.** The reported metrics then came from rows the calibrator had been fitted on. The calibrator is now fitted on the training rows
  and a warning says so. The usual path — the calibrator fitted on the kept trial's out-of-fold answers — is unchanged.
- **The "no successful trial" error no longer names AutoML.** Its message now says the trainer search finished without completing a
  trial; the cause it names (budget too small, or every trial failed) is the same.
- **`mloop info` called a two-value string column "Text | Text Feature" while training one-hot encodes it.** Without `--label` the
  last column is handed to ML.NET's type inference as the label and left out of it, so that column was read from a 200-row
  sample instead. The type and purpose now come from the decision training makes (`Categorical Feature` for a category,
  `Text Feature` for language), asked of the whole file; a column the user named as the label, typed, or training drops is read
  as before.
- **`mloop docker` for an image-anomaly project left the container unable to score.** The generator switched on ONNX Runtime and the
  encoder mount only for models that read a text column through an encoder; a project holding an image-anomaly model got both
  lines commented out, and its container answered every picture with "Encoder … is not installed". It now reads the encoder
  each model needs from the record beside it, text and image alike, and turns the runtime install and the `/encoders` mount on
  (the usage text names the `mloop encoder install` lines to run on the host). Checked by building the generated image and
  scoring pictures through `POST /predict` in the container with the host's encoders mounted; without the mount it answers 409 naming the missing encoder.
  For an encoder the catalog does not list (one added with `mloop encoder add`), the usage text now says to add it, not to `install` it.
- **An embedding no longer leaves the server's cores busy after the answer is sent.** ONNX Runtime's intra-op threads spin while
  idle by default; every encoder session (`POST /embed`, `mloop embed`, image-anomaly scoring, text encoders) now turns that off
  (`session.intra_op.allow_spinning=0`, made in one place — `OnnxSessionOptions`). Measured on a 30-thread Apple-silicon machine
  with a small image encoder: the CPU time the server spent after the response fell from a median 145 ms to 18 ms per
  `/embed` request, against a median call time of 37 ms → 40 ms (patch mode 38 → 49 ms, post-response CPU already low there).
  A caller that uses the same machine right after the answer no longer competes with the server for the cores.
- **`mloop predict --log` logged no confidence.** The prediction log entry took `null` whatever the output file's `Confidence`
  column said (a served prediction's entry already held it); `mloop logs --json` now shows it.
- **The "no input column in common" refusal listed columns training had left out.** Its expected-column list and its overlap check
  now use the columns the model reads, not a timestamp or identifier it dropped — so a row carrying only such a column is refused,
  and the message no longer asks the caller to supply it.
- **The prediction preview's "not shown" note no longer says every column is in the saved file** — the label column of an input
  that had one is not (the prediction takes its place).
- **The Swagger UI is served at `/swagger`**, where the `serve` banner and the guide say it is (it was at `/`, and `/swagger`
  answered 404).
- **A valid token without the admin role gets a 403 that says what the endpoint needs** (the admin role, `mloop token --role
  admin`) instead of an empty body, as a missing token gets a 401 that says how to mint one.
- **`mloop docker` mounted encoders from `~/.mloop/encoders` whatever the host used.** The generated `docker-compose.yml`
  and the `docker run` line printed for a project whose models read text through an encoder now mount the directory the host
  keeps its encoders in: the compose file takes `${MLOOP_ENCODERS:-~/.mloop/encoders}` (so a host that moved its encoders
  with `MLOOP_ENCODERS` mounts them, and one that did not gets the same default as before), and the printed `docker run`
  line and install hint name the host's actual encoder directory. Before, such a host mounted an empty directory and the
  container refused to load the model.

## [0.47.0] - 2026-10-27

### Added

- **`image-anomaly`, a task for pictures of normal items alone.** `mloop train datasets/normal --task image-anomaly` keeps
  the patch vectors of the normal pictures (the vectors `mloop embed --patches` gives) as a bank — all of them, or
  `--bank-size N` of them as a seeded subsample — with the encoder's identity beside it, and scores held-out normal pictures
  against it for a baseline. `mloop predict <pictures>` gives each a score (its strangest patch's cosine distance to the
  nearest normal patch) and the 16 × 16 patch distances over the part of the picture the encoder reads, as JSON;
  `mloop evaluate <exp> <folder>` takes normal and anomalous subfolders and reports the AUROC and the anomalies missed at a
  5 % and a 10 % false-alarm rate; `POST /predict` answers pictures sent by content the same way. It needs no label, no
  time budget and no new runtime or package; a model refuses to score with another encoder than it was built with. The
  task count is 16.
- `benchmarks/engine-compare` and the `Engine compare` workflow (`workflow_dispatch`): MLoop's trainer search against
  FLAML and stand-alone LightGBM / XGBoost on 16 public OpenML tables, from the same train and test files, with the
  protocol and how to read it in the folder's README. Nothing is stored in the repository — the tables are fetched by
  OpenML data id.
- `--json` on `mloop init`, `mloop feedback add` and `mloop sample create` — the last commands that handed a caller
  prose. Stdout is one document at every exit (`init`: `project`, `path`, `model`, `task`, `label`, `kept`;
  `feedback add`: the recorded `predictionId`, `actualValue`, `source`, `weight`; `sample create`: `outputPath`,
  `sampled`, the totals and, from logs, `withFeedback` and the label/weight columns), a failure is `{"error": …}`
  with exit 1, and the narration goes to stderr.
- `NOTICE`, carrying the MIT notice of the ML.NET AutoML code the trainer search's tuner and schema proposer are
  ported from and the papers behind them. It ships in the `MLoop.Search` package.

### Changed

- `mloop threshold --precision` says how much the file proves. The threshold is the lowest one that reached the
  target on that very file, so its measured precision is the luckiest reading of the rows it answers; the output now
  adds how many rows it answers as the class and the precision they certify at 95 % confidence (one-sided Wilson
  bound, weighted rows counted as their effective number), and warns when that is more than five points below the
  target — about a hundred answered rows at a target of 0.9. `decision-threshold.json` and `--json` carry `answered`,
  `classRows` and `precisionLowerBound`; a threshold written before this release reads as without them. The
  threshold chosen is unchanged.
- **The trainer search tries a tree trainer's own defaults before it starts walking.** The search began every trainer
  at a deliberately cheap point (4 trees of 4 leaves) and walked outwards a tenth of the range at a time, so a trainer's
  library defaults were never tried: on a 1,000-row table the search ended at an RMSE of 6.0 after 240 seconds where
  ML.NET's own FastTree defaults give 3.8 in a fifth of a second. FastTree, FastForest and LightGBM now start from
  their defaults (100 trees; FastTree 20 leaves at rate 0.2, FastForest 20 leaves on 70% of the features, LightGBM 31
  leaves at rate 0.1) as the trials right after the cheap start — a quarter of the trees first, then all of them, so a search's first
  trial is still its cheapest and a slow machine, whose budget the whole defaults of a three-class one-versus-all
  trainer can fill, still gets the quarter — and the local search begins from the best of them (FLAML's
  `points_to_evaluate`). Over 16 public tables × 3 splits at a 60-second budget, against the search before the
  change: better on 9, equal on 6, worse on 1 (`benchmarks/engine-compare`); the regression tables gain most
  (RMSE 6.05 → 4.17 on concrete strength, 2.00 → 1.35 on airfoil noise, 595 → 546 on diamonds). The tuner's trace
  against ML.NET AutoML's is unchanged when no starting point is given.
- **A classifier's search optimizes a smooth score unless a metric is named.** With `metric: auto` (what `mloop init`
  now writes for binary and multiclass tasks, and what an absent `--metric` means) a binary search optimizes AUC and a
  multiclass one log-loss, where it optimized accuracy: accuracy at one threshold is flat between models that rank
  rows differently, and choosing by a smooth score found the better model by accuracy too (public tables, equal time
  budget: ahead on accuracy on 4 of 7, behind on none) as well as by AUC and log-loss (ahead on 6 of 10 against the
  accuracy search, behind on none). Promotion and the quality gate are unchanged — they still read the task's primary
  metric — so what a promotion compares does not move. A project that names `metric: accuracy` keeps optimizing it.
- **Breaking — a short option letter now means one long option across the whole CLI**, and `--model` means a model
  *file* wherever it appears. Before, `-f` was `--force`, `--from` or `--feedback`; `-l` a label, a limit or a log
  flag; `-m` a model name, a model path or a metric — so a letter learned on one command did something else on the
  next (`ShortOptionMeaningContractTests` now reads the live command tree and refuses a second meaning). Moving over:
  - the model *name* is `--name` / `-n` on every command: `feedback list|metrics`, `sample create|stats` and
    `trigger check` took `--model` (and `-m`) before — use `--name`. `--model` stays the path of `predict --model`
    and `encoder add --model`;
  - these long options lost their short letter (the long form is unchanged): `trigger check --accuracy|--feedback`,
    `list --all`, `info --analyze`, `train --balance|--metric`, `compare --best|--metric`, `update --check`,
    `serve --detach`, `sample create --from|--rows|--strategy`, `feedback list|add --limit|--prediction-id|--source|
    --actual-value`, `logs --limit`, `predict --log`, `token --subject`, `prep plan --columns`.
  Kept: `-n` name, `-o` output, `-l` label, `-t` task, `-m` model file, `-f` force, `-p` port, `-v` verbose, `-q` quiet,
  `-w` weight, `-e` experiment, `-d` data, `-c` column, `-i` input, `-r` role.

### Fixed

- A type override that names no column of the data — `columns: {typo_col: {type: ignore}}`, a misspelling or a column
  the file lost — was accepted without a word and had no effect. `mloop train` now warns, naming the columns, so an
  `ignore` that was meant to keep a column out of the model is not taken as having done so.
- `mloop train` ended with "Standard data file(s) not used: test.csv" in every project `mloop init` made — the file
  `data.test` declares and `mloop evaluate` reads. The files evaluate and predict read (`datasets/test.csv`,
  `datasets/predict.csv`, or where `data.test` / `data.predict` point) are no longer counted as unused.
- A numeric column declared `type: ignore` (or dropped with `mloop features select --drop`) was not ignored: the
  loader had folded it into the merged `Features` vector, so no column of its name existed for the ignore to apply
  to — the model read it, nothing said so, and the saved schema (which marks it excluded) made `mloop evaluate`,
  `predict`, `threshold`, `calibrate` and `export onnx` drop it from every file, so a model that trained and
  promoted could not be read afterwards (`Column 'Features' item type 'Vector<Single, N>' must be … the same size as
  … 'Vector<Single, N-1>'`). Since 0.40.0. An ignored column is now loaded as a column of its own, training logs it
  (`Ignored column(s) (override)`), and the model does not read it. A model trained with such a declaration before
  this release read the column and cannot be read by those commands: retrain it. A column that really carried the
  signal will no longer — the new model's scores can differ.
- A column a prep step declares — `normalize`, `scale` or `fill-missing` with `method: mean` — could not be read after
  training: `mloop evaluate`, `predict`, `threshold`, `calibrate` and `export onnx` failed with `Could not find input
  column 'a'`, and training warned that it could not profile the model's answers. The model's featurizer reads that
  column by name, so training loads it as a column of its own; nothing recorded that, and every reader loaded it as a
  slot of the merged feature vector. The saved schema now marks such a column (`readByName`), file readers and
  `POST /predict` read it as training did. A model trained before this release has no such mark: retrain it.

## [0.46.0] - 2026-10-26

### Added

- `mloop train --json` ends a run with a `promotion` event after `result`: `promoted`, and `keptInStagingReason` when
  the experiment stayed in staging (the quality gate, the gate policy, not beating production, a post-train hook,
  `--no-promote`) — the same facts, by the same judgment, a `POST /train` job reports. A stream consumer could not
  tell a promoted model from one held back before.
- Text encoders: a pretrained sentence encoder turns text — Korean and some fifty other languages — into one
  L2-normalised vector per text, through the encoder store image encoders use (`MLoop.Core.Embedding`:
  `TextEmbedder`, `TextPreprocessor`). An encoder definition says what it reads (`kind`: `image`, the default, or
  `text`); a text encoder keeps its SentencePiece tokenizer model (`tokenizer.model`) beside its graph, both
  SHA-256s recorded, and its vectors are the mean of the encoder's output over the text's tokens. The catalog gains
  `multilingual-minilm` (paraphrase-multilingual-MiniLM-L12-v2, Apache-2.0, 384 dimensions, 128 tokens), pinned
  to one revision of its repository. A text longer than the encoder reads is counted (`truncated`), not cut
  silently. Tokenization follows the encoder's own tokenizer, including one unknown piece for a run of characters
  the vocabulary lacks (`Microsoft.ML.Tokenizers` gives one per character).
  `mloop embed --text <text>` (repeatable) and `--text-file <file>` (one text per line) embed texts;
  `POST /embed` takes `{"texts": [...]}` (at most 256). `mloop encoder add` takes `--tokenizer` for a text
  encoder. The encoder in an answer carries `kind` and, for text, `tokenizerSha256`; a text answer carries
  `truncated`. Without `--encoder` / `?encoder=`, the one installed encoder of the kind asked is used, and an
  encoder of the other kind is refused (409).
- A text column can be trained on through a text encoder: `type: text` with `encoder: <id>` under the model's
  `columns:` in `mloop.yaml` (binary classification, multiclass classification, regression). Training embeds the
  column's texts once and the trainers read their sentence vectors (`<column>.embedding`) beside the column's own
  n-gram features, and two columns of one encoder also their cosine (`<first>~<second>.cosine`) — a regression over
  two such sentence columns is a sentence-similarity model for Korean and other non-Latin text. The text
  classification and sentence similarity warnings for unreadable text name this route. The experiment's `report.md`
  names each encoded column and its encoder. The experiment records the encoder
  beside its model (`text-encoders.json`, copied on promote), and predict, evaluate, calibrate, threshold and
  `mloop serve` read the column's text through the same encoder. A model whose encoder is missing, or installed with
  other weights, tokenizer or preprocessing, refuses to score and says which. `mloop validate` refuses an encoder on
  a column that is not `type: text` or for another task; `mloop export onnx` and `portable:` refuse such a model.
  `mloop docker` generates, for a project whose models read text through an encoder, the ONNX Runtime install, the
  encoder directory variable and its mount (commented otherwise), and names the encoders to install on the host.
- An experiment keeps the warnings its run raised — about the data, the run and the trained model, as `mloop train`
  printed them — as `warnings` in its `metadata.json` and a «Warnings» section of its `report.md`, failed runs
  included. Before, they were on the terminal and nowhere after.

- Training a text model (text classification, sentence similarity, NER, question answering) warns, per text column,
  when more than 5% of its characters are ones the model cannot read, with the share. ML.NET's text trainers read
  text through an English tokenizer that drops every character above U+00FF on the way in, so Korean, Chinese,
  Japanese or Cyrillic text reaches the model as nothing (82–89% of the characters on Korean news, dialogue and
  sentence sets) — the README said such text trained "from English sub-word pieces". Before, only question
  answering's answers were checked. For text classification the warning names the tabular classifier, which
  featurizes text by word and character n-grams over every character (on a Korean four-class sentence set: macro
  accuracy 0.72 against text classification's 0.25).

- `ICsvHelper.ReadRowsAsync` and `WriteRowsAsync` (preprocessing scripts' `context.Csv`): stream a CSV's rows as
  arrays in header order, under the reading rules `ReadAsync` has, and write them back — for a file too large to
  hold as `ReadAsync`'s list of dictionaries; scripts compile against `System.Linq.AsyncEnumerable`, so LINQ works on
  the stream (GUIDE, Data Preprocessing). A class implementing `ICsvHelper` itself must add both.
- `mloop evaluate` and `POST /evaluate` warn when the file is the one the experiment was trained on — the
  same content as its recorded `dataFileHash`, whatever the file is called: most of its rows were in the
  training partition, so the test metrics overstate how the model does on unseen rows.

- `mloop embed --patches` and `POST /embed?patches=true` add each image's patch vectors from the same encoder run —
  one unit vector per patch of the centre crop (`dinov2-small`: 16 × 16 patches of 14 pixels), row by row, with the
  grid and the crop the grid covers in the image's own pixels. One vector per image averages a small local difference
  away under normal variation; a vector per patch keeps it and locates it. At most 8 images per call with patches. An
  encoder definition declares its patch grid with `patchSize`; an installed catalog encoder without it takes the
  catalog's.

- The encoder identity in every `mloop embed --json` and `POST /embed` answer carries `preprocessor` — the revision of
  the arithmetic that turns an image into the encoder's input (`pillow/2`). The same weights give other vectors when it
  changes, as 0.45.0's handling of translucent pixels did under an unchanged `sha256`; vectors are comparable only when
  `id`, `sha256` and `preprocessor` all match.

- `predict --json` and `POST /predict` name the answering model by its content: `modelSha256`, the model file's
  SHA-256, beside `experimentId` — which is unique only inside one project. (`predict --json` for a forecasting model
  now carries `experimentId` too.)

- `POST /predict` answers an object-detection model: images by content (`{"images": [base64…]}` or a multipart form,
  as for image classification) in, and for each image its objects — label, score and box in pixels — named by the
  image's SHA-256 and logged under it with a `predictionId`. Rows sent to such a model are refused with how to send
  images.

- Each trial's record (`trials.ndjson`, `leaderboard.json`) carries `validation.standardError`: how far each metric's
  mean could move on other rows — the margin within which the search keeps a smaller model. A holdout's (one fold, no
  spread) comes from its slices.

### Changed

- FilePrepper 0.13.0 and DataLens 0.20.0: a table is held by column, so `mloop info` and `mloop analyze profile` on a
  million-row, six-column CSV peak at about 1.2 GB, and 2 million rows at about 2.3 GB. `docs/GUIDE.md` states the envelope and the sampling route for a file larger than memory allows.
- Feedback names the experiment that answered (`experimentId`, copied from the prediction log), and the accuracy
  retraining condition judges the production experiment's answers alone. Before, every answer under the model name
  counted: after a promotion the replaced model's errors were read as the new one's accuracy, and a shadow
  candidate's (`predict --experiment`) as production's. Feedback recorded before this release is read against its
  prediction's log line; only what no log line records any more (pruned) is left out, and the details count it. `feedback list --json` and `feedback metrics --json`
  carry `experimentId` (and `unattributedFeedback`).

- The accuracy retraining condition (`mloop trigger check`, `GET /trigger`) recommends retraining only when the
  drop is established: at least 30 rows of feedback, and the 95% Wilson interval's upper end below the threshold.
  Before, the point estimate decided — three answers with two wrong read as 33% accuracy and recommended
  retraining. The details say which case holds (too few to judge, below on its face but not established, below).
  Feedback metrics gain `effectiveSampleSize` — the row count, or Kish's (Σw)² ÷ Σw² with weights, which is the n
  the interval uses.

- **Breaking** — `mloop serve` limits requests **per caller** (the token's subject), not per address:
  `Serve:RateLimit:PermitsPerMinute`, default 600, `0` for none; `/health` is not counted; a refusal is `429` with
  `Retry-After` and an `error` naming the setting. Before, every caller behind one address shared 60 predictions and
  100 requests a minute, so a backend predicting faster than one image a second lost predictions to `429`; the
  address also came from a client-supplied `X-Real-IP` header. Migration: the `IpRateLimiting` section is no longer
  read (the server warns at startup when it is set) — set `Serve:RateLimit:PermitsPerMinute` instead. The
  `AspNetCoreRateLimit` dependency is gone; the limiter is ASP.NET Core's own.

- Dependencies: Spectre.Console 0.57.2, System.CommandLine 2.0.13, Microsoft.CodeAnalysis.CSharp (scripts) 5.9.0,
  Microsoft.Data.Analysis 0.23.1, Swashbuckle.AspNetCore 10.3.1, System.IdentityModel.Tokens.Jwt 8.23.0, DotNetEnv
  3.2.0, YamlDotNet 18.1.0 (mloop.yaml reads and writes as before), Microsoft.OpenApi 2.13.0 (the 2.x line
  Swashbuckle is built against — 3.x still breaks `/swagger/v1/swagger.json`).

- A binary model's probabilities are calibrated when it is trained. The search keeps the chosen trial's answers on the
  rows each fold model did not see, fits a Platt calibration to them and saves it beside the model
  (`calibration.json`, `fitOn: "out-of-fold (training partition)"`), where predict, serve, evaluate, threshold and
  export already apply one. A trainer's own probability is not fitted to the data — FastTree's is a fixed sigmoid of
  its score, so a model of a few trees that ranked every test row right answered 0.66 where it should have answered
  0.99, and a caller that routes on `confidence` read it as unsure. The ranking (AUC) is unchanged; the answer is the
  calibrated probability's at 0.5, and the run's metrics — accuracy, F1, log loss, ECE — are the calibrated model's.
  `mloop calibrate` refits it on rows of your own; `mloop calibrate --clear` returns to the trainer's probability.

- A multiclass model's class probabilities are calibrated the same way, by a temperature fitted on the out-of-fold
  answers. One-versus-all trainers normalize fixed per-class sigmoids, and their probabilities were far from how often
  they are right (top-label ECE around 0.4 where a maximum-entropy model scored under 0.001). A temperature keeps every
  row's answer and order of classes: accuracy does not move, the log loss and the ECE do.

- `mloop sample create --from` reads a relative path as the project's, as every other command does — it used the
  current directory, so the same `--from datasets/train.csv` found the file from the project root and not from
  `datasets/`. Outside a project, where it also works, a relative path is still the current directory's.

### Removed

- `mloop preprocess --incremental` (with `--skip-hitl` and `--auto-approve`) and the pattern detectors it read from
  `.mloop/scripts/detectors/` (`IPatternDetector`). Rule discovery never reached application — every rule type answered
  "not implemented", and a run that found rules wrote no cleaned data and exited 1. Transform data with a script in
  `.mloop/scripts/preprocess/` (`mloop preprocess`) or declare steps with `mloop prep plan` / `mloop prep run`; patterns
  in the data are reported by `mloop info --analyze` and `mloop analyze`. `mloop validate` warns when a detectors folder
  still holds scripts.
- `precision`, `recall` and `totalPredictions` from `mloop feedback metrics --json` (and `FeedbackMetrics`). The first
  two were never computed — always `null` — and `totalPredictions` repeated `totalFeedback`; the count of logged
  predictions is `mloop sample stats`. Per-class precision and recall on labeled rows are `mloop evaluate`.

### Fixed

- `mloop serve` says the server started only once it answers `/health`. It used to say so as soon as the server
  process launched: on a port another process already held, the new server exited moments later — after
  `--detach` had reported it running in the background with its PID and exited 0 — and in the meantime the other
  process answered requests in its place. A port in use is now refused before starting
  (`Port <n> is already in use`, exit 1), and a server that exits while starting fails `--detach` with its exit code.

- `mloop serve --host` takes only a host name or address (or `*`): the value is part of the API process's command line,
  so a host with spaces in it added arguments of its own — another `--urls`, a signing key.
- An error or warning naming a path or name the user gave with square brackets (`data[1].csv`) printed
  "Unbalanced markup stack" — or failed with an unhandled exception — instead of the message: the text was read
  as console markup. Every value interpolated into an error or warning line is now shown as given — the lines take
  their `$"…"` as markup in the literal and text in the values, so a new message cannot forget to escape one.
  Progress lines and tables that show the data's own names — column names in `mloop info`, the label, a data or
  output file, a class value — show them as given too: `mloop info` on a file with a column named `score[1]` stopped
  at "Encountered malformed markup tag".
- `mloop train <file>` with a file that does not exist said "No data file specified and datasets/train.csv not
  found"; it now says the file was not found, as `--data` does.
- An encoder's definition file no longer carries `grid`, which is derived from its patch size.

- A `POST /train` job's `warnings` carry every warning training raised, as `mloop train` prints them — about the
  data (a row-number column, text the model cannot read, a class too small) and the run — followed by the
  performance diagnostics'. The job reported only the diagnostics', so a client training through the API never
  saw the rest. Each job collects its own: a prediction served meanwhile adds nothing to it.

- `mloop logs` without `--name`, `GET /logs` without `name`, and every reader of more than one model's logs return
  the newest entries across models. Reading stopped at the first model directory that filled the limit, so another
  model's newer predictions were left out — which model depended on the order the directories were listed in.
- Prediction logs and feedback are read a line at a time and only the newest `limit` entries are held: `mloop logs`
  (default 20) read and parsed the whole day file, and recording feedback (`mloop feedback add`, `POST /feedback`)
  read every line of each day file to find one prediction. Measured on a model logging 80,000 predictions a day
  (20 MB day file): `logs --limit 5` 282 → 83 MB, `feedback add` 136 → 85 MB. `logs --json` writes its document as
  it is serialized.
- `mloop sample create --model`, `mloop sample stats` and `POST /samples` read the logged predictions as a stream and
  hold only the sample: every prediction over the retention period was held with its inputs parsed before the
  strategy chose its rows. Measured on 800,000 logged predictions (ten days of 80,000): 883 → 104 MB, 2.7 → 1.8 s,
  the same rows for `low-confidence`. `feedback-priority` draws uniformly among the rows with feedback when they
  outnumber the sample (it took whichever were read first), and `stratified` gives a slot its rounding left over to a
  class in proportion to its rows not yet picked — the distribution the earlier uniform fill had.

- `mloop train` held the whole data file as dictionaries to count its classes and missing labels before training
  (and again to drop the missing ones). Those passes stream now: training on a million-row, six-column CSV (27 MB)
  peaked at 1.6 GB and now peaks at about 330 MB, with the same model. Merging several files (`--auto-merge`,
  `additionalDataFiles` of `POST /train`) streams too: two 500,000-row files, 830 MB → 330 MB. `mloop detect` keeps only
  the series it reads and writes its `--json` document as it serializes it rather than as one string first
  (2 million rows: 4.5 GB → 1.5 GB, the same bytes).
- `mloop sample create --from` holds the sample, not the file: it read every row into memory first (1.6 GB for
  a 55 MB, 2-million-row CSV — sampling a file too large to profile was no way out) and now streams it (about
  150 MB for a 100,000-row sample of the same file). Random and stratified samples keep the rows in their file
  order (a random sample came out shuffled), and a stratified sample gives every class a row when the sample has
  room for one — rounding the largest classes first could leave a rare class with none.
- `mloop predict --json --log` logs: the JSON branch returned before logging, so `--log` did nothing under
  `--json`. Each row now carries the `predictionId` it was logged under, as `POST /predict` answers — the id
  `mloop feedback add` takes. `feedback metrics` shows `effectiveSampleSize` (and, weighted, the effective rows).

- A failing command always says why on stderr, and under `--json` answers with one `{"error": …}` document.
  `features select`, `prep plan`, `prep run`, `info` (empty file), `validate`, `preprocess` and the `predict` /
  `evaluate` schema check printed their error to stdout only, so the exit code was 1 with nothing on stderr;
  `prep plan --json` with an unknown model left stdout empty; `compare --metrics-file` wrote its error to the
  JSON document only; and a model name containing `[` crashed the message instead of printing it.

- `mloop train --task image-classification --balance <ratio>` balances: the trainer oversamples the smaller classes of
  its training split (after the split, so no copy of an image is among the held-out ones), and the configuration table
  shows the balance. The trainer's own early-stopping slice (10% of what it is given) is set aside per class before
  balancing and passed as its validation set, so no copy is both trained and validated on. Before, image
  classification accepted `--balance` and trained unbalanced without a word. The rule
  — which classes, by how many — is the same one the CSV classifiers use. `--balance` with object detection is refused
  as before (its classes are on boxes, not images).

- `mloop train`'s update of `mloop.yaml` (a label, task or ranking group given on the command line, or a
  model the file did not define), `mloop prep plan --set/--remove` and `mloop features select` rewrote the
  whole file from its settings, dropping every comment — the ones `mloop init` writes, the guide to
  `time_limit_seconds` among them — and the user's key order. They now change only their own lines (the
  label or task line, the model's `prep:` or `columns:` block) and append a new model to `models:`; a
  layout they cannot edit safely is rewritten as before, with a warning that its comments were not kept.
  A file with both CRLF and LF line endings is read as lines and written with CRLF.
- A prep step written to `mloop.yaml` carried every option of every step type — `remove_original: false`,
  `keep_first: true`, `window_size: 0`, `count: 0`, `seed: 42` under a `fill-missing` step. Options at their
  default are no longer written; a file that has them reads as before.

- `--json` documents left out the warnings their commands raised — a column that no longer reads as its
  trained type, a weight the file lacks, a calibration worse than the model's own probabilities — writing
  them only to stderr with the narration. `evaluate`, `predict`, `calibrate`, `threshold` and `compare`
  documents carry them as `warnings` (`evaluate`'s as `POST /evaluate` does); only `train`'s event stream
  had them before. So do `info`, `analyze`, `prep plan` and `features select`. The warnings the data loaders
  raise — a possible multi-row or missing header, a column holding lists, images or annotations skipped — were
  printed as plain lines even then (`mloop info --json` reported success with a multi-row header warning on
  stderr only); they now reach the document's `warnings` and a training run's `warning` events.

- `mloop validate --json` on a `mloop.yaml` in the old single-model format printed the format warning on stdout
  ahead of its document, which no JSON parser read, and reported no warnings. The warning is in `warnings`
  (path `mloop.yaml`) and on stderr.

- An exported binary or regression graph declared the label column as an input although no output
  reads it and the manifest did not list it: the label was dropped from a view over the data, while the
  converter declares a graph's inputs from the data's source. A caller feeding what the manifest names
  was refused by runtimes that require every declared input (ONNX Runtime's Python binding:
  `Required inputs (['y']) are missing`). The graph now declares exactly the manifest's `inputs` and
  `unusedInputs`. `examples/onnx-consumer` scores an exported model from the graph and the manifest
  alone, as `mloop predict` answers.

- `mloop serve` passes a stop it receives (SIGTERM, SIGINT, SIGQUIT) on to the server it runs. It used to exit alone:
  `docker stop` — which signals `mloop serve`, the container's first process — skipped the server's graceful shutdown,
  and outside a container the server went on running and held the port.

- Training an object-detection model recorded no metrics, so the quality gate had nothing to judge and no detector was
  promoted without `--force`; the diagnostics block printed an empty warning line. Training now scores the test images
  with mAP — `map_50_95` (COCO's, the task's metric when `metric: auto`) and `map_50` — and the gate refuses a detector
  whose boxes match nothing (mAP 0), saying so and suggesting another run — on CPU the same data and seed can give
  mAP 0 on one run and a working detector on the next. `mloop init --task object-detection` writes `metric: map_50_95`.

- `mloop predict` with an object-detection model read only an annotated dataset — a folder of new pictures stopped at
  «No COCO annotations file found». It now predicts over images alone: a folder at any depth, one image, or a
  dataset's pictures (its annotations unread). A model trained with a label column of its own name scored with the
  default name and failed.

- `GET /compare` averaged every metric's raw value — accuracies with RMSEs — and called the candidate better when it won
  on more than half of them; a metric one experiment lacked was read as 0, a win for any lower-is-better metric. It now
  judges on one metric, the one the candidate's run optimized (the task's primary metric for `auto`), in that metric's
  direction, as promotion does; the response names it (`metric`), `improvement` is positive when the candidate is
  better whichever way the metric points, and `metricDetails` lists only the metrics both experiments recorded.

- On a training partition of 15,000 rows or more the search validates on one holdout and measures its standard error
  on five slices of it. The slices were cut in the file's order, so a file sorted by its label gave slices of one
  class: the AUC's standard error was missing and the others measured the sort (accuracy's 0.02 on 17,000 rows
  instead of about 0.002), widening the margin within which a smaller model was kept. The slices are now stratified
  random shares of the holdout, dealt with it.

- A binary trainer that gives no probability (FastForest) had its Platt calibrator fitted on the test rows, so the
  probability metrics reported for it were measured on rows the calibrator had seen. It is now fitted on the search's
  out-of-fold answers.

- Platt calibration (`mloop calibrate --method platt`, and the calibration above) fitted labels of 1 and 0, which has no
  finite fit on rows the model separates: the slope grew until probabilities reached 0 and 1. It now fits Platt's
  targets, (N₊ + 1) / (N₊ + 2) and 1 / (N₋ + 2), and stays finite.

## [0.45.1] - 2026-10-25

### Security

- `POST /train` and `POST /evaluate` kept their data files inside the project by comparing the path with the
  project root as a string prefix, so a directory beside the project whose name begins with the root's
  (`/srv/proj-other` beside `/srv/proj`, reached as `../proj-other/train.csv`) passed, and the server trained
  on or evaluated a file outside the project. The check now compares path segments, with the file system's own
  case rule. Both endpoints require the `admin` role.

## [0.45.0] - 2026-10-23

### Added

- `POST /predict` takes an image-classification model's images by their contents — `{"images": ["<base64>", …]}` or
  files as multipart form data, at most 64, as `POST /embed` takes them. Rows with an image path still work where the
  server can read the path; content needs no shared disk. An image that cannot be decoded is a 400 naming its
  position, images sent to a model of another task a 400, more than 64 a 413. Served predictions of images are logged
  by each image's SHA-256 (`imageSha256`).

- `mloop encoder install <id>`: downloads an encoder from MLoop's catalog, checks its pinned SHA-256 and installs it.
  The first entry is `dinov2-small` (DINOv2 ViT-S/14, Apache-2.0, 384 dimensions). `EncoderCatalog` and
  `EncoderStore.InstallAsync` are the library side. A missing encoder's message now names the install command.

### Fixed

- A training that failed inside TensorFlow or TorchSharp ("… exception triggered while loading model") was followed by
  "Train a model first" and "Promote an experiment"; it now points at the runtime (`mloop runtime list`, reinstall).

- Text classification (NAS-BERT) reported the network's logits as class probabilities: `probabilities` held negative
  values that did not sum to one, `confidence` was near 0 for a confident answer, and the log loss recorded at training
  and by `mloop evaluate` was meaningless (15.7 at accuracy 1.0). A classifier that scores with logits now answers in
  probabilities (softmax) on every path — predict, serve, evaluate, training's metrics, calibration. Experiments trained
  earlier keep the log loss they recorded; `mloop evaluate` gives the right one.
- Text tasks on macOS failed to load TorchSharp's library ("Library not loaded: @rpath/libtorch.dylib"): the macOS
  runtime did not preload `libtorch.dylib`. It does now.

- **Image classification could not train on Linux or macOS**: it failed with "Tensorflow exception triggered while
  loading model". The runtime's libraries were preloaded from `~/.mloop/runtimes` by their full path, but a P/Invoke
  asks for `tensorflow` by name, and outside Windows nothing pointed the loader at that directory (an
  `LD_LIBRARY_PATH` set while the process runs is not read again). Preloaded runtime libraries are now handed to the
  imports that ask for them. Measured on Linux x64: training, `mloop serve` and `POST /predict` with image contents.

- The TensorFlow runtime (`mloop runtime install tf`, image classification) listed macOS and a Linux package that do
  not exist: TensorFlow's redistributable 2.16.0 carries Windows and Linux x64 libraries only, and the GPU package
  named for Linux has no 2.16.0. On macOS the install downloaded 182 MB, left 656 MB of other platforms' files behind
  and ended in a stack trace; on Linux it could not download at all. The runtime now lists the platforms its package
  has (Linux uses the same package, with `libtensorflow_framework.so.2`), an install that finds no library for the
  platform removes what it unpacked, `mloop runtime install` reports a failure as a message, `mloop runtime list` says
  "Not available for <platform>" (and `available` in `--json`), and a task whose runtime has no build for the platform
  says so instead of suggesting an install.

- `mloop embed` and `POST /embed` read an image with transparency premultiplied: every translucent pixel was darkened
  by its own alpha, so the vector differed from the one the encoder's own image processor gives (cosine 0.965 on a
  screenshot with a translucent layer). Images are now decoded unpremultiplied and the alpha dropped, as converting to
  RGB does.

## [0.44.0] - 2026-10-23

### Added

- `mloop embed <images…> [--encoder <id>] [--json]` and `POST /embed`: one L2-normalised vector per image from a
  pretrained image encoder. Every answer names the encoder — id, version, weights' SHA-256, dimension — since vectors
  from different weights are not comparable. `POST /embed` takes the images' contents, either a JSON body of base64
  strings or multipart files, never a path. At most 64 images per call. An undecodable image is a 400 naming its
  position, a missing encoder or ONNX Runtime a 409, too many images a 413.
- `mloop encoder add <encoder.json> --model <model.onnx> | list [--json] | remove <id>`: the encoders `embed` runs.
  They are kept outside any project in `~/.mloop/encoders/`, or the directory `MLOOP_ENCODERS` names. A definition
  gives the graph's input and output, the vector length, the pooling (`first-token` or `none`) and the preprocessing.
  `add` records the graph's SHA-256 and refuses a definition that cannot run, or a graph whose SHA-256 differs from
  one the definition pins. When only one encoder is installed, `--encoder` may be left out.
- `mloop docker` writes the lines a container needs to serve `POST /embed`, commented: an ONNX Runtime install in the
  Dockerfile, and the encoders' variable and mount in `docker-compose.yml`.
- `MLoop.Core.Embedding` (library): runs a pretrained image encoder in ONNX Runtime. `EncoderDefinition` describes
  which graph, its input and output names, its dimension and its preprocessing. `ImageEmbedder.Open(definition, path)`
  then `Embed(images)` returns one L2-normalised vector per encoded image (PNG, JPEG, …). `ImagePreprocessor` resizes
  the shortest edge, crops the centre and normalises per channel. It resamples bicubically in Pillow's fixed point, so
  its input is the one the encoder's own image processor computes. An undecodable image is reported by its position
  (`UnreadableImageException.Index`).

### Fixed

- **Yes/no feature columns** (`yes`/`no`, `true`/`false`, `t`/`f`, …) were lost on the way to a prediction:
  - With two or more of them, training never read them: the loader folds them into one boolean vector, and the
    trainer search gave that vector no role, so every model was fitted without those columns.
  - With one, training read it but every reader after it did not: the saved schema recorded the column as a
    category, `mloop predict`, `mloop evaluate` and `mloop serve` loaded it as text, and the model saw a missing
    value in every row. A model whose signal was that column gave one answer for every row — accuracy 1.0 at
    training, AUC 0.5 at evaluation, no error.

  The search now reads boolean vectors, the saved schema records such a column as `Boolean`, and serving folds
  the columns into the vector training read. Models trained by earlier versions with one yes/no column predict
  correctly without retraining (their schema's yes/no values identify the column); models with two or more
  should be retrained to use them.

- `mloop serve` logged every health probe twice at Information — the request line and a "Health check requested"
  line — so a container HEALTHCHECK (the one `mloop docker` writes) filled the log with probes. A successful
  `/health` request is now logged at Verbose, below every configured level; a failing one is still an error.

- `mloop drift` and `GET /drift` counted a yes/no column's values by spelling: a training file's `yes` and a JSON
  request's `true` (logged as `True`) fell in different bins, so a column whose values never changed read as
  drifted. In a yes/no column, values are now binned by what they mean.

- `mloop evaluate --slice-by` printed one table with every metric, and at 80 columns the numbers themselves wrapped
  (`0.862` on one line, `1` under it). The metrics are now split into tables that each fit the console, every
  table keeping the slice and row columns.

- Loading a data file no longer leaves full copies of it in the temp directory. Every preparing step — re-encoding to
  UTF-8, flattening quoted line breaks, removing index, excluded, date-time, sparse, constant and identifier columns,
  converting Excel or Parquet — wrote a copy that nothing deleted, up to one per step for every `train`, `predict` or
  `evaluate`. Now each copy is deleted as soon as the next step has written its own. The last one, which ML.NET reads
  lazily, is deleted when the process ends (`MLoop.Core.Data.ScratchFiles`).
- `mloop train` now warns about a column of strictly increasing integers (a likely row number). The check ran
  on the training partition after the stratified split had shuffled it, so the column no longer increased and the
  warning never fired: a 1..N id was trained on as a feature without a word. It is judged on the whole file now, and
  arrives as a warning event under `--json` too. Loading a file for `predict` or `evaluate` no longer prints it.
- Anomaly detection, clustering and ranking fit one pipeline and take no time budget. Under auto-time (`mloop train`
  without `--time`) they were trained twice, once as the probe and once as the main pass, and `mloop train` showed a
  "Time Limit" that nothing enforced.

### Changed

- Anomaly detection, clustering and ranking read yes/no feature columns as 0/1 in their feature vector; they used
  to warn that such columns were not used. A clustering model now carries its feature step with it (it held only
  the trainer), so it reads the loaded columns as every other model does. Retrain to include yes/no columns;
  models trained earlier keep predicting as before.

- **Breaking (library):** `OnnxVerification.Unavailable()` and `OnnxVerification.NativeLibraryPath()` moved to
  `MLoop.Core.Runtime.OnnxRuntimeNative`. Export verification and the image encoders run on the same ONNX Runtime and
  share one place that decides whether it can run.
- **Breaking (library):** the training runner is named for what it does. `MLoop.Core.AutoML` is now
  `MLoop.Core.Training`, `AutoMLRunner` is `TrainingRunner` and its result `AutoMLResult` is `TrainedModel`; the
  members are unchanged. The training runs MLoop's own trainer search, so the old names described a library it no
  longer uses. Migration: replace the namespace and the two type names — there are no aliases.

### Removed

- The `fellback` phase of `mloop train --json` and `TrainingPhase.ProbeFellBack`, and `TrainerFallbackKind`'s
  `MetricSubstituted` and `AutoMLUnavailable`: nothing has produced them since the trainer search replaced AutoML.

## [0.43.0] - 2026-10-23

### Added

- `explode` and `split-list` prep steps: list columns (a list per cell, as Parquet and JSON lists are read) become one
  row per element, and a list column of one length becomes one column per position (`features.0`, `features.1`, …).
  A file holding a group per row — a query with its documents' grades and feature vectors — can now be trained on.
- `TimestampKeys` (`MLoop.Core.Storage`): the times written into names a program reads back — the day-file name of a
  log or feedback entry (`Day`, `TryParseDay`, `DayFileCovers`) and a time to the second (`Stamp`,
  `yyyyMMdd-HHmmss`) — in the invariant culture and the Gregorian calendar. The prediction logger, the feedback
  collector and the retention pruner read one day format from it, where each had its own copy. A retraining sample
  written by `mloop sample create --model` / `POST /samples` is named `<model>_yyyyMMdd-HHmmss.csv` (was
  `_yyyyMMdd_HHmmss`).
- `ColumnLayout.FileColumns` and `ColumnLayout.FileColumn(name)` (`MLoop.Core.Data`): every column of the file by
  its own name, with the kind it loads as and its purpose — what a column folded into the `Features` vector was read
  as, which `ColumnLayout.Columns` says only of the vector. `ColumnLayout` takes it as a fourth constructor argument.
- `MLoop.Search` package, published with `MLoop.Core` at the same version and a dependency of it: the trainer
  search's own types — `ColumnRoles` (one role per column: numeric, categorical, text or ignored, and the label),
  `TrialResult` and `ITrialSink` (a finished trial and where it is reported), and `IMetricPolicy` (the metric trials
  are ranked by and which way is better). It depends on nothing else of MLoop. `MLoop.Core` supplies
  `RankingPolicy`, MLoop's metric names and directions as an `IMetricPolicy`.
- `MLoop.Search.Tuning`: the hyperparameter tuner MLoop's trainer search will run — `SearchSpace` and
  `SearchDimension` (ranges, log scales, choices, starting values), `CostFrugalTuner` (CFO / FLOW2) and
  `EciSchemaProposer` (estimated cost for improvement across trainers). A trial's cost is in whatever unit one
  search keeps to — the search passes each trainer's relative cost rather than measured seconds, so one seed
  proposes the same trials in the same order on a busy machine as on an idle one. Not used by training yet.
- A trial record (`TrialRecord`, a row of `trials.ndjson`) can carry `error` — a trial that failed, with no
  metrics, ranked below every trial that scored — and `validation` (`folds` and each metric's
  `standardDeviation`) when its metrics are a mean over folds. Both are absent where they say nothing, so
  existing rows keep their shape. The `train --json` `trial` event carries `error` and no `value` for such a
  trial, and it counts among the `trials` like any other. Only MLoop's own trainer search reports failures;
  AutoML's does not. `TrainingProgress.Error` carries it in process.
- `AutoMLResult.Search`: the seed and thread count MLoop's own trainer search ran with, recorded as `search` in
  the experiment's `config.json` — what repeats the run.
- `ColumnLayoutInference.Infer` (`MLoop.Core.Data`): the column layout of a delimited file with a header — the
  `TextLoader.Options` (separator, quoting, columns, numeric columns folded into one vector) and each loaded
  column's purpose (`ColumnLayout`). It gives the layout ML.NET AutoML's `InferColumns` gives, field for field,
  except that a file over 8 MB is sampled from fixed positions (the same file always gives the same layout) and no
  column is read as an image path. Every command reads its layout from it (`train`, `predict`, `evaluate`, `info`).
- `EciSchemaProposer.Propose(allowed)`: a proposal among the schemas a predicate admits (`null` when it admits
  none). `TrialRunner` uses it near the end of a budget — a schema whose last trial no longer fits the time left is
  passed over for one that does, instead of the search ending with the budget unspent.

### Changed

- When the top trial's model is large — 100,000 tree leaves (trees × leaves) or more — the trainer search keeps
  the smallest model within one standard error of its score (the one-standard-error rule). Measured on a 43,000-row
  regression: a forest of 1,135 trees of 1,510 leaves led one of 27 trees of 252 leaves by 0.006 R², inside its
  holdout's standard error; it was a 193 MB `model.zip` whose save took 10 s and ran a 60 s budget to 79 s. Now 1.0 MB, 62 s, R² 0.9677
  → 0.9645. The run says which trial it kept over which; that trial carries `"selected": true` in `trials.ndjson`
  and `leaderboard.json` (ranked by score as before), and `mloop list --trials` marks it `(model)`. A holdout's
  standard error is the spread of five slices of it.
- The search reserves the refit's time by the share of rows a trial fitted on — for a large dataset's holdout,
  nine tenths — where it reserved one fold-fit's time, so a refit on all the rows no longer runs past the budget.
- The trainer search one-hot encodes categorical columns and no longer also tries each trainer with its categories
  hashed (`OneHotHashEncoding`, 2¹⁶ slots) — a schema is a trainer, so a budget runs about twice the trials per
  trainer. The hashed vector is never the narrower one for a column MLoop calls a category, and on a 500-value
  category it scored AUC 0.60 against one-hot's 0.71. A trial's parameters no longer carry `CategoricalEncoding`.
- An empty numeric field is read as missing (NaN) by every loader — training, `predict`, `evaluate`, `serve` and the
  ONNX export's data — instead of as 0, ML.NET's default. A missing reading used to train and predict as a reading
  of zero. The trainer search now replaces a missing number by its column's mean (fitted on the training rows only)
  rather than by zero, and adds an indicator feature (`<column>.missing`) for each column that had missing values in
  training. Clustering, anomaly detection and ranking replace a missing number by the mean. Forecasting and
  time-series anomaly detection refuse a series with a gap, naming the column and the `fill-missing` step that
  fills it. A clustering, anomaly-detection or ranking model trained before this release reads a missing input as
  NaN — retrain it.
- The trainer search scales features to [0, 1] ahead of its linear trainers (L-BFGS and SDCA, every task); trees read
  them as before. Unscaled, a wide column next to narrow ones made those solvers crawl and learn little — on a
  16,730-row four-class table three linear trials took half of a 60-second budget at macro accuracy 0.25. Measured on
  six tabular sets at 60 s: four better (macro accuracy 0.80 → 0.97 on that table), the rest equal.
- `log_loss_reduction` can be the optimizing metric of multiclass classification. It was refused while ML.NET AutoML
  searched — AutoML minimized it although higher is better, and chose the model that had learned least; MLoop's
  search ranks it the right way.
- **MLoop no longer depends on ML.NET AutoML** (`Microsoft.ML.AutoML`). With it go the transitive TorchSharp,
  `Microsoft.ML.TorchSharp` and `Microsoft.ML.Vision` a tabular-only consumer of `MLoop.Core` used to receive —
  nothing to exclude any more (`docs/EMBEDDING.md`). **Breaking (in-process API):** `AutoMLRunner.BuildManualBinaryPipeline`
  is removed (it built the fallback that answered AutoML's AUC failure, which MLoop's search does not have);
  `WeightedResampling` is `RowWeights` — `RowWeights.Read` where you called `ReadWeights`, and `Resample` / `DrawRows`
  are removed (the search weights the trainers instead).
- **Binary classification, multiclass classification and regression train with MLoop's own trainer search**
  (`MLoop.Search`) instead of ML.NET AutoML's experiment. What a run records changes with it: each trial is scored
  as a mean over stratified folds (with its spread) and the best is refit on the whole training partition; a trial
  names its trainer (`LbfgsLogisticRegression`, `FastTree`) rather than an AutoML pipeline string; the seed and
  thread count go into `config.json`; a weight column weights the trainers instead of resampling rows; and the
  search spends its whole time budget. Saved models load and predict as before — the column layout is unchanged.
  Data with so few rows of one class that a fold holds none no longer falls back to a single SDCA fit: such a fold
  is scored with the metrics it defines.
- **Breaking (in-process API):** `MLoop.Core` no longer hands out ML.NET AutoML column types.
  `AutoMLRunner.BuildColumnInformation` is `AutoMLRunner.BuildColumnRoles` and returns a `ColumnRoles` for every
  table — read a role's columns with `roles.Of(ColumnRole.Text)` where you read `info.TextColumnNames`, and the label
  with `roles.Label`. It no longer returns null for a table of numeric columns: such a table is all
  `ColumnRole.Numeric`. `AutoMLRunner.BuildManualBinaryPipeline` and `PortableTextFeaturizer.FitAndApply` take and
  return `ColumnRoles`. `TrialProgressReporter<TMetrics>` is internal.
- **Breaking (in-process API):** `CsvDataLoader.ReconcileInferredSchemaForInference` and
  `CsvDataLoader.ApplyColumnPreservation` take the `TextLoader.Options` they adjust — pass `layout.Options` from
  `ColumnLayoutInference.Infer` where you passed an `InferColumns` result. No public member of `MLoop.Core` hands out
  an ML.NET AutoML type any more. A file whose layout cannot be inferred fails with `ColumnLayoutException`, with the
  messages it had.

- ONNX Runtime moves to 1.31.0 (from 1.23.2). `mloop export onnx --verify` needs the native library at the same
  version, so an installed 1.23.2 runtime now reads as needing reinstall: `mloop runtime list` shows the version on
  disk and the one needed, `--verify` says so, and `mloop runtime install onnxruntime` replaces it.
- `MLoop.Core` declares the ML.NET components it calls — FastTree, LightGbm, TimeSeries, Recommender, ImageAnalytics
  and the ONNX Runtime managed API — instead of receiving them only through `Microsoft.ML.AutoML`. An in-process
  consumer gets the same assemblies; the package's dependency list now names them.

- **Breaking (in-process API):** `TrialLedger.IsReportable` takes the search's `TrialResult` (a trial is
  recorded when it scored or failed with a reason) instead of AutoML's metrics object.

### Fixed

- The trainer search refits its chosen trial in an MLContext of its own. It reused the trial's context, and a trial
  that finished as the budget's cut arrived left that context stopped: the refit failed with "Operation was
  canceled" and the run with it — timing-dependent, seen on a CI runner.
- Numbers are read from text with the invariant culture everywhere, as ML.NET's loader reads a file — not the
  machine's. On a machine whose decimal separator is a comma, regression refused every label ("No valid numeric
  values found in label column"), and the saved schema judged the numeric columns folded into the feature vector by
  that parse — as text or categories, by how many values they had — so `serve` would load them as strings. The saved schema now takes such a column's type from the column layout,
  by its own name (`ColumnLayout.FileColumns`); prep's `filter-rows` comparisons and the data-quality checks parse
  the same way.
- Dates in file names are written and read in the Gregorian calendar whatever the machine's culture. Under a culture
  whose calendar differs (th-TH counts Buddhist years) the prediction-log and feedback day files were named `2569-…`,
  which `logs prune` — reading names with the invariant culture — took for a date five centuries ahead and never
  pruned; promotion backups, prediction outputs, `POST /train` job ids and retraining samples were named the same
  way. `GET /logs` `from` / `to`, the experiment record's timestamp and date detection in prep read dates with the
  invariant culture too.
- Auto-time (`mloop train` without `--time`) judges its probe by the search's validation score, not the test
  partition's: whether the probe has converged (score above 0.95), and whether the probe's model or the main run's is
  kept. Reading the test score let the score the run reported choose its own model. It also read an error metric
  (rmse, mae) as if higher were better — an rmse of 13,000 counted as "converged", and the worse of the two runs was
  kept. A run whose validation score is below 0.95 now goes on to main training where its test score once stopped it.
- `POST /predict` (and `PredictionService.Predict` in process) matches a row's fields to the model's columns ignoring
  case. A body whose keys differ in case from the columns — `x1` for `X1`, as a serializer with camelCase names
  writes them — passed the check that a row shares a column with the model, and then every one of its values was
  dropped: the row was scored as all zeros and answered with 200.
- **Clustering without a label could not train, and anomaly detection without a label could not predict** — on a
  file of plain numbers. A label-less file was loaded with its first column standing in as a label, set apart from
  the `Features` vector, while every prediction path rebuilt the vector with that column inside it: clustering failed
  at the end of training (`Incompatible features column type: Vector<Single, 2> vs Vector<Single, 3>`), anomaly
  detection at `mloop predict` (`expected Vector<Single, 3>, got Vector<Single, 4>`). A label-less file is now loaded
  without a label, so training and prediction read one vector. A yes/no column, which also failed the fit, is not
  read by these tasks (nor by ranking), and training names the ones it leaves out.
- `mloop prep run` and the prep step of `mloop predict` reported warnings straight to the console, so with
  `--json` they never became `warning` events; `mloop preprocess` and `mloop train` passed messages into console
  markup unescaped, so a message with a bracket in it (a file name such as `[train].csv`) threw instead of
  printing. Every command now logs through one console logger: information as narration, warnings through the
  warning channel, errors to stderr, each printed as written. `mloop train` no longer prints debug detail (a
  hook's metadata values, the clean-up of preprocessing files), as no other command did.
- A weighted run could report an unweighted `negative_precision` beside weighted metrics. When no row was
  predicted negative, the weighted value is undefined and the unweighted one stayed under the same name; it is now
  left out, as the other undefined weighted metrics are.
- `mloop export onnx`: the manifest's `label.decision` left out a calibration (`mloop calibrate`) — it called the
  graph's probability "calibrated" and, with a threshold, told the consumer to compare it directly — so a consumer
  following it answered differently from `mloop predict`. The sentence now gives the whole rule in `mloop predict`'s
  order (the calibration with its parameters, then the threshold, or 0.5 when there is none), and `--verify` applies
  that rule to the graph's outputs and compares it with `mloop predict`'s answer (`verification.layered`); a
  disagreement fails the export like any other.
- `mloop threshold` chose a threshold equal to a row's probability. Models with few distinct probabilities put many
  rows on that value and left their answer to the last float digit: an ONNX graph answered 39 of 300 rows the other
  way. The threshold now sits halfway between the last probability answered one way and the next, so in-sample
  answers are unchanged and another runtime's rounding keeps them. A threshold chosen before stays as written.
- `mloop runtime install` and every runtime check counted native libraries of any version as installed. A runtime
  is installed only at the version this mloop needs; reinstalling over another version replaces its files.
- **A multiclass file sorted by its class ids could fail at the end of training** with `Could not apply a map over
  type 'String' to column 'class' since it has type 'Single'`. Each partition of the split typed the label from its
  own first rows: the training partition, all class `0` there, read it as text; the test partition, reaching `1`
  and `2`, as a number. Every load of a run — both partitions, `mloop evaluate`, `mloop predict` — now types the
  label as the saved schema recorded it (`LabelKinds`).
- **`mloop train` showed its performance diagnostics only for a weak model**, so a warning about a strong one never
  appeared — and the training row count the diagnostics read was always 0, from a file-backed view that does not
  know its length. Both are fixed, and a new warning says when a held-out score is near-perfect on 500 rows or more
  (`r_squared`, `auc` or `macro_accuracy` ≥ 0.999): check that no feature is computed from the label or recorded
  after it.
- The performance diagnostics' warnings reached only a person at the terminal: a `--json` run now reports each as a
  `warning` event, and a `POST /train` job carries them as `warnings` (`GET /jobs/{id}`).
- **Each column dropped from the features was announced twice** during `mloop train`; it is announced once, with
  what the reason means (`Excluded from features (Identifier): customerID — a distinct value in every row`).
- **`mloop init .` replaced a project's own `mloop.yaml`, README and `.gitignore` with the template** — in a cloned
  repository, which carries those files but not the `.mloop/` marker, the first command run wiped the project's
  models, tasks and labels without a word. `init` now writes only files that are missing and lists the ones it kept;
  `--force` rebuilds `.mloop/` and leaves the project's files alone too. COCO annotations already under
  `datasets/coco/` are kept the same way.

### Removed

- The unpublished `agent/` package, the agent example and its prompt files, and documents describing the
  `mloop agent` command, which was removed earlier — AI agents use MLoop through [mloop-mcp](https://github.com/iyulab/mloop-mcp),
  the CLI or `mloop serve` ([docs/AI-AGENTS.md](docs/AI-AGENTS.md)). The `.env.example` now lists the variables
  MLoop reads.
- The equipment anomaly detection example. Its training file held one class, so it could not train, and its
  preparation script wrote a fixed sample instead of labeling the readings it copied.

## [0.42.0] - 2026-10-22

### Added

- NER models report `entity_precision`, `entity_recall` and `entity_f1` beside the word accuracies, in training
  and `mloop evaluate` — whole entities with their type, the score NER is usually reported by. A model that finds
  half of every entity no longer reads as half right. Tags are read as the IOB family (`B-`/`I-`, BIOES, bare types).

- `POST /train` takes `balance` — class balancing as `mloop train --balance` (`auto`, `none` or a target ratio):
  the test part is split off (stratified) first and only the train part is balanced. `GET /jobs/{id}` shows it, and
  a job notes what balancing did and a class imbalance in its status.
- `POST /train` takes `promote` — `false` keeps the experiment in staging, as `mloop train --no-promote`, for an
  application that decides promotion itself (its own gate, a review) and then calls `POST /promote`. A completed job
  reports `promoted` and, when the experiment stayed in staging, `keptInStagingReason` (`GET /jobs` lists `promoted`).
- `mloop validate` compiles the project's scripts — hooks in each stage folder, metric scripts, pattern detectors —
  and reports one that does not compile or implements nothing it would run as an error, and a hook outside every
  stage folder as a warning. The guide showed this output before any of it existed.
- Retention for prediction logs and feedback: `retention: days: N` in `mloop.yaml` keeps today (UTC) and the N days
  before it. `mloop serve` removes older days at start and once a day; `mloop logs prune [--days N] [--dry-run]
  [--json]` does it on demand. Whole day-files leave, logs and feedback together; nothing is removed without a period.
- `GET /experiments` rows are the rows of `mloop list --json`: each carries its `metrics`, `qualityGate`,
  `qualityWarning` and `isProduction`, and the answer names each model's `production` experiment — one call where a
  client used to fetch every experiment separately. Rows are newest first, as in the CLI; `mloop list --json` rows
  gain `labelColumn` and `trainingTimeSeconds`.

### Documentation

- The guide covers `mloop new` (templates, stages, what each writes) and `mloop preprocess` (scripts, order, `-o`,
  the incremental mode), and its Hooks section names the stage folders and what a hook gets at each stage — the old
  example used a namespace hooks are not in and a folder that runs a hook at both stages. Every command now has a
  section.
- The guide covers `mloop trigger`, `mloop prep` (plan · run · step types · where each step runs), `mloop features`,
  `mloop runtime` and `mloop update`.

### Changed

- Hooks run only from their stage folder (`hooks/pre-train/`, `hooks/post-train/`). A hook directly in
  `.mloop/scripts/hooks/` used to run at both stages, from a second discovery inside training; it no longer runs, and
  `mloop train` warns with its name and the folders to move it to. `AutoMLRunner` no longer takes a project root (it
  was used only for that discovery), and `ScriptDiscovery.DiscoverHooksAsync` / `GetHooksDirectory` are gone —
  `HookEngine` is where hooks are found and run.

- A training job reads `Completed` only after its promotion is decided; before, a client that polled to completion
  could read production before the job's experiment had been promoted.

- A post-train hook that returns `HookResult.Abort` keeps the model out of production: it is saved in staging and not
  promoted automatically, by `mloop train` and `POST /train` alike (the job's status says why). It used to be a
  warning while the model was promoted anyway, which made a performance-gate hook a no-op.
- `mloop serve` no longer takes `-h` for `--host`: `-h` is help on every command, and `mloop serve -h` failed with
  "Required argument missing for option: '-h'". Write `--host <address>`.

### Fixed

- Metric scripts in `.mloop/scripts/metrics/` were never computed — nothing ran them, although `mloop init` scaffolds
  the folder and the guide describes them. Training now computes each over the held-out rows and records it with the
  run's metrics (`metrics.json`, results table, `list --json`, post-train hooks), and `mloop evaluate` / `POST
  /evaluate` compute them over the evaluated file. A name the run already reports, or a non-finite value, is skipped
  with a warning. A script that did not compile used to vanish without a word when loaded through `ScriptDiscovery`;
  the compiler's message is reported now. The shipped examples (`docs/examples/metrics/`) did not compile
  (missing `using` directives) and checked a task name MLoop never passes (`BinaryClassification` →
  `binary-classification`); the guide's and `mloop init`'s examples showed an interface that does not exist.
- Warnings that carried their own sign read `Warning: ⚠ …` — the prefix and the sign saying the same thing. The
  warning seam drops a leading `⚠` (a severity colour such as `🟡` stays).
- A script's compile errors named their line and column counted from 0 (`0,30:`); they read `line 1, column 31:` now.
- What a hook or metric script logs (`ctx.Logger`) reached stdout under `--json`, ahead of the document — `mloop
  evaluate --json` with a metric script, `mloop train --json` with a hook that logs, could not be parsed. It goes
  where the command's other narration goes.
- The hooks README `mloop init` writes told users to put hooks in `.mloop/scripts/hooks/` itself; it names the stage
  folders now.

- Feedback for a prediction logged more than 7 days earlier was refused as "prediction not found" (`mloop feedback
  add`, `POST /feedback` 404) although the prediction was in the logs. Every logged day is searched now, newest
  first; how far back the logs reach is the retention period.
- `mloop preprocess` said "Running preprocessing scripts" twice and "Preprocessing complete" three times.
- `mloop new hook` wrote hooks that did not compile — every template, for every stage (`Exception` without
  `using System;`), and the validation template printed `{rowCount:N0}` instead of the count. The training engine then
  reported "No IMLoopHook implementations found", because script compile errors were never shown; they are now, for
  hooks, custom metrics and preprocessing scripts. A test compiles every template for every stage.
- With a pre-train hook, `mloop train` always failed with "Specified argument was out of the range of valid values.
  (Parameter 'Max')": hooks ran twice — once from the command, once from the training engine, whose data loader for
  the hook was invalid. They now run once, in the training engine, for `mloop train` and `POST /train` alike; a
  pre-train hook gets the training data as a `DataView` and its path as `Metadata["DataFile"]`.
- The `performance-gate` and `deploy` templates read metrics as ML.NET metric objects, which hooks never receive, so
  the gate always passed; they read the run's metric dictionary and name the metric they hold the model to.
- `mloop new hook --help` said the default template was `basic`; it is `validation` for pre-train and pre-predict and
  `logging` for post-train and post-evaluate. An unknown `--template` is refused instead of writing the basic template.
- `mloop train` checked the label (missing values, classes, a single class) on the file before the `prep:` steps of
  `mloop.yaml` ran, so a step that drops or reshapes rows was trained on after the raw file's classes had been reported.
  The steps now run first and the checks see the rows training gets.
- A ranking trainer whose native library does not load (LightGBM on osx-arm64) printed the loader's full search, dozens
  of lines; it now says in one line that the trainer was skipped and why, and training continues with the others.
- `mloop validate` refused a `sample` prep step that `mloop prep run` accepts and runs. The step names and what each
  step needs now come from one place (`PrepStepRules`) that the step runner and both validators read, and an unknown
  step type is reported with the full list everywhere.
- Training jobs survive a `mloop serve` restart. They were held in memory, so after a restart `GET /jobs/{id}` answered
  404 for a job whose experiment was on disk. Each job is now a JSON file under `.mloop/jobs/`. A job that was running
  when the server stopped reads as `Failed` with a message saying it was interrupted, and a job still queued is trained
  when the server starts again.
- `mloop init` writes `.mloop/temp/` and `.mloop/merged/` (copies of training data the API merges) to `.gitignore`.
- A `POST /train` job on classification data with one class failed inside training with an unhelpful error; it
  now fails with the reason, as `mloop train` does.
- `mloop trigger check` showed an accuracy nobody measured (no feedback yet) as `0.0%`, which reads as a model that
  failed; it shows `-`, and `currentValue` is `null` in `--json` and `GET /trigger` for every condition that could
  not be measured (no feedback, too few logged predictions, a condition the trigger does not evaluate).
- `mloop prep plan` showed a step's columns in doubled brackets (`columns: [[x]]`).
- The prep leakage warnings, a `validate` note and a `train` line were in Korean while the rest of the output is
  English; they are in English.
- `mloop runtime install` / `remove` help listed `tf, torch` and not `onnxruntime`; it lists what the registry knows.
- `mloop train --balance` with a value that is not `auto`, `none` or a positive ratio trained unbalanced after a
  grey note; it is now refused before training. So is `--balance` on a task that is not classification (it was a
  warning). A ratio reads the same in every locale (`2.5`).

## [0.41.0] - 2026-10-21

### Added

- `mloop feedback add --weight <w>` (and `weight` on `POST /feedback`) records how much the row counts — for a
  row reviewed with probability *p*, 1/*p*. Finite and not negative; absent counts 1. `feedback list` and
  `GET /feedback` show it, and `feedback metrics` counts each prediction by its weight when any entry has one
  (`weighted` in `--json`).
- `POST /samples` — a retraining set from logged predictions and feedback over HTTP, as `mloop sample create
  --model` (admin). `POST /train` takes `additionalDataFiles`, merged after `dataFile` as `mloop train --data a b`
  (a file without the weight column counts 1), and `weight` — the column that weights the rows, as `--weight` (the
  `weightColumn` `POST /samples` answers with); `GET /jobs/{id}` shows both. A relative path is the project's.
- `POST /evaluate` takes `sliceBy` — per-value metrics, as `mloop evaluate --slice-by`.
- `mloop sample create --model` strategies `stratified` and `low-confidence` — the sampler had both, the command
  did not accept them.

### Changed

- **`mloop sample create --model` writes a training file.** The feedback's actual value goes under the model's
  label column (from its production experiment, else `mloop.yaml`), with a weight column when the model trains
  weighted or any feedback carries a weight. The `Output` (the model's own answer) and `ActualValue` columns are
  gone: every column in the file is a feature to the next training, and a model given its previous answer learns
  to copy it. To migrate, train on the file with the model's label — no `--label ActualValue`, and no `Output`
  column to drop.
- `IFeedbackCollector.RecordFeedbackAsync` takes `weight` before the cancellation token; `FeedbackEntry` carries
  `Weight`; `IDataSampler.SampleAsync` takes the `RetrainingColumns` to write under.
- `ICsvMerger.MergeAsync` and `ValidateSchemaCompatibilityAsync` take `columnDefaults` — columns a file may lack,
  with the value its rows take — before the cancellation token.

### Fixed

- `mloop analyze` on numeric columns in a small unit (values near 1e-9) reported an infinite condition number and
  permutation importances of 0, and PCA, Mahalanobis and VIF read the columns as degenerate — fixed by depending on
  DataLens 0.19.2 (UInsight 0.36.2).

- A `POST /train` job trained on its file as given: `maxRows` was recorded and never applied, and rows with an empty
  label were trained on (an empty label a class of its own). A job now prepares its data as `mloop train` does —
  read as a table, sampled to `maxRows`, rows without a label dropped where the task drops them.
- `POST /evaluate` read the test file as CSV whatever it was and skipped the schema check `mloop evaluate` makes: a
  Parquet or JSON file was taken as text, and a file missing the model's columns failed as a server error (500). It now
  reads the file as a table and refuses a schema mismatch with `400`, naming the missing columns. A relative
  `testDataPath` is the project's, not the server's working directory.
- `POST /train` without `timeLimitSeconds` or `testSplit` used 300 s and 0.2 over what `mloop.yaml` set. Both are
  optional now, and an absent one is left to `mloop.yaml`, then the default — as an absent `--time` is.

- `mloop train --data a.csv b.csv --weight w` refused to merge when only some files had the weight column. A file
  without it is unweighted: its rows now count 1, so original training data and weighted feedback merge as they are.
- A column was excluded as constant when its first 200 rows agreed, and as sparse when its first 200 rows were
  mostly empty — even when the rest of the file said otherwise (rows appended after the original data). Both rules
  now read every row; the constant rule stops once each column has shown two values.
- A weight column of mostly 1s was removed from the data as a constant feature, and weighted training then failed
  with «The test data has no weight column». No feature-exclusion rule removes a column claimed for a role (weight,
  ranking group, recommendation user and item, pre-featurizer inputs, typed overrides) — before, only the
  structured and identifier rules respected that.
- MCP `mloop_feedback`, `mloop_sample`, `mloop_detect` and `mloop_prep` passed options the CLI does not have
  (`--value`, `--name`, a data-file positional, `--period`, `--config`), so those calls failed. They now pass the
  CLI's own options; `mloop_feedback` gains `source` and `weight`, `mloop_sample` `modelName`, `output` and `label`,
  `mloop_prep` `modelName`, `input`, `output` and `dryRun`, and `mloop_train` `additionalDataFiles`. The MCP server's
  `npm run check:cli` compares every tool's command lines with the CLI's own options.
- A retraining set wrote logged inputs as the client spelled them — `x1` from a JSON client of a model trained on
  `X1` — so it did not merge with the training data. Inputs are now written in the model's spelling.
- `mloop feedback list` printed the feedback's own text (prediction, actual value, source) as console markup — a
  `[` in a label broke the table.

## [0.40.0] - 2026-10-21

### Added

- `mloop predict --experiment <exp-id>` predicts with a given experiment — a staging candidate
  answers the same rows production would, and production does not move. Rows logged with `--log`
  carry the candidate's id, so `mloop drift` (which reads production's rows) and feedback keep the
  two apart.
- `mloop predict --json` names the model that answered in `experimentId` (production's experiment
  by default).
- `mloop calibrate [exp-id] --data <labeled> [--method platt|isotonic|temperature] [--weight <col>]` fits
  a classifier's probability calibration on labeled rows without retraining — binary by Platt (default)
  or isotonic, multiclass by temperature (its answers unchanged, the class names kept) — and every path that scores
  — predict, serve, evaluate (its `ece`) and a threshold chosen afterwards — reads the calibrated
  probability; `promote` carries `calibration.json` with the model, and the ONNX manifest names it.
  Refused while a decision threshold stands (calibrate first, then choose the threshold).
  MCP: `mloop_calibrate`.
- `POST /predict?experiment=<exp-id>` — the same shadow prediction over HTTP; logged rows carry the
  candidate's id. `404` for an unknown experiment or one without a trained model.
- `mloop threshold --precision-of <class>` targets the precision of a named class — the negative
  one included, for when a wrong «no» is the costly answer. The threshold is then the highest one at
  which that class's answers reach the precision; the class is recorded in `decision-threshold.json`
  (`precisionOf`; absent = the positive class, as before).
- `mloop drift` measures free-text columns: training profiles each text feature by its length and by
  the share of words its vocabulary never saw, reported as `<column> (length)` and
  `<column> (unseen words)` — so `input_drift` fires for a text classifier whose inputs change subject.
  Models trained earlier keep their profile and are measured as before; retrain to add the text columns.
- `mloop evaluate` reports `negative_precision` and `negative_recall` for binary models — the
  former was already a metric name `train --metric` accepted, but no evaluation reported it.

### Changed

- `--metric log_loss_reduction` and `--metric top_k_accuracy` (and `metric:` in `mloop.yaml`) are
  refused for training, with the reason. Neither ever optimized what its name says: the AutoML engine
  minimizes log-loss reduction although higher is better, so a run chose the model that learned
  least (trials reached 0.96, the result was 0.0); and top-k accuracy needs a K that trials are not
  scored with, so it was 0 for every model. **Migration:** use `log_loss` — on the same rows it ranks
  models exactly as its reduction does — and for top-k, `macro_accuracy` or `micro_accuracy`.
  `log_loss_reduction` is still reported for every multiclass model.

### Fixed

- A model whose only input is free text wrote no drift profile at all, so `mloop drift` said "no
  profile" and its answer distribution — the one drift signal it has — was never recorded. The
  answers are now profiled whenever they can be.
- `POST /evaluate` for an experiment without a trained model evaluated the production model and
  reported it under the experiment's id; it is now `404` with the reason.
- Commands and endpoints that take an experiment to score with (`predict --experiment`, `evaluate`,
  `export onnx`, `threshold`, `calibrate`, `POST /predict`, `POST /evaluate`) say the same thing when it
  does not exist or has no trained model — `evaluate` used to print the model file's absolute path.
- `log_loss_reduction` was read as lower-is-better wherever experiments are ranked or compared
  (its name contains "loss"); it is higher-is-better.
- A multiclass result did not carry `log_loss_reduction`; regression and multiclass results, like
  binary ones, now come from one mapping per task family.
- A binary model trained with `--metric auprc` or `--metric negative_precision` recorded no value for
  the metric it optimized: training reported neither (and `evaluate` did not report `auprc`). Every
  binary result — training, each trial, the small-data fallback and `evaluate` — now reports the same
  set, the metrics `train --metric` accepts for a binary model.
- The guide's `mloop predict` synopsis showed the model as a positional argument and a staging path
  without the model name; the model is named with `--experiment` or `--model`.

## [0.39.0] - 2026-10-21

### Added
- **`mloop drift` compares the model's answers too.** Training a classifier or a regressor now also
  records, in `drift-profile.json`, how the model's own answers were distributed over the sampled
  training rows — the predicted class, or the predicted value cut at its deciles — read the way a
  prediction log records them. `mloop drift`, `GET /drift` and the `input_drift` condition's `drift`
  object carry it as `prediction` (PSI, level, most moved bin), and the text output adds an
  **Answers** line. It is kept apart from the inputs' level, which still alone decides
  `input_drift`. `prediction` is `null` for models trained earlier and for tasks whose answer is
  neither a class nor a value.
- **`mloop evaluate --against <experiment|production>` compares two models on the same rows.** The
  other model is scored on the same test file with the same weights; its metrics are shown beside
  the candidate's, and a classifier or regressor is paired row by row — the weighted mean per-row
  loss (wrong class, or squared error) of each, their difference, and a 95% paired bootstrap
  interval with a verdict (`CandidateBetter`, `BaselineBetter`, `Indistinguishable`). `--json`
  carries it as `comparison`. A model trained for another task or label, and the candidate itself,
  are refused. `MLoop.Core.Evaluation.PairedComparison` holds the measure.
  `POST /evaluate` takes `against` too.
- **`mloop evaluate` shows a classifier's confusion matrix** — actual × predicted, in the label's own
  class names, each cell a weighted sum under `--weight`. `--json` carries it as `confusion`
  (`classes`, `counts`, `total`) overall and per slice, and so does `POST /evaluate`.
  `MLoop.Core.Evaluation.ConfusionCounts.ShareOf` reads any class-set measure from it — of the rows
  labeled with one of a set of classes, the share answered with one of another.
- **`mloop threshold` — a binary classifier's decision threshold for a target precision.**
  `mloop threshold [experiment] --precision 0.95 --data <labeled file> [--weight <column>]` chooses the
  lowest probability threshold whose positive precision reaches the target on those rows (keeping
  the most recall; rows of one probability are never split) and writes it beside the model as
  `decision-threshold.json` — on production too when the experiment is in production. Every path
  that loads the model then answers at it: `predict` (CSV and `--json`), `mloop serve` (its model
  cache reloads when the threshold changes), `evaluate` and the gate policy. `promote` carries it
  with the model; a promoted model without one answers at 0.5. Without `--precision` it shows the
  current threshold; `--clear` removes it. The ONNX graph keeps the trainer's own decision, and the
  manifest carries `decisionThreshold` and says to apply it to `Probability`.
- **A project's own gate policy** (`gate:` under a model in `mloop.yaml`): rules a model must also
  pass to be promoted, judged on an evaluation set (`data`, optional `weight`) when `promote`, a
  training run or `POST /promote` would promote it — `no_worse_than_production` (refused when the
  row-by-row comparison with production says production is better on those rows) and class
  `limits` (`actual`, `predicted`, `max`: of the rows labeled with one of `actual`, at most `max`
  answered with one of `predicted`), also per `slice_by` value with 30+ rows. A refusal names the
  rule; `--force` (or `"force": true`) overrides and the history records it as `forced`. A rule that
  cannot be judged refuses. `mloop validate` checks the policy.
- **`mloop promote --history` lists every change of production**, with what each one replaced, how
  it happened (`promote`, `auto-promote`, `rollback`) and the quality gate's outcome at that moment
  (`passed`, `forced` with the refusal, `not-applied`) beside the project metric's value. `--json`
  returns it as `promotions`, and `GET /promotions?name=` returns the same.

### Fixed
- **`evaluate` counts the answers a binary model gives.** ML.NET's binary evaluator re-derives each
  answer from the score at its own threshold and ignores the model's `PredictedLabel`; for a model
  answering at a chosen decision threshold, accuracy, precision, recall, negative recall and F1 are
  now counted from its answers, as the confusion matrix is. AUC does not depend on the threshold.
- **A model promoted by a training run is in the promotion history.** Only `promote`, `rollback`
  and their REST twins recorded an entry, so after `mloop train` (or `POST /train`) replaced the
  production model, `mloop rollback` answered that the history did not record what production held
  before. The production slot now records every change where it happens — the registry's
  promotion — so the history has no gaps.
- **`POST /evaluate` scores a weighted experiment by its weight.** It took no weight and evaluated
  every experiment unweighted — a model trained on weighted rows was judged on the distribution it
  was trained away from, and the response did not say so. It now takes `weight`, defaults to the
  experiment's training weight when the test file has that column, says in `warnings` when it does
  not, and returns `weightColumn` — the same choices `mloop evaluate` makes, from one place.

## [0.38.0] - 2026-10-21

### Added
- **A drift reference is saved with every model.** Training writes `drift-profile.json` beside
  `model.zip`: for each numeric, categorical and boolean feature, how the training inputs were
  distributed — numeric columns cut at their deciles (a repeated value stays in one bin),
  categorical ones by their 20 most common values plus an "other" bin, missing values in a bin of
  their own; built from a fixed-seed sample of up to 20,000 rows, so a large file costs flat memory
  and the same file gives the same profile. `promote` carries it to production (and drops the
  previous model's when the new one has none). `MLoop.Core.Monitoring` holds the profile and the
  population stability index (`DriftMeasure` — under 0.1 stable, 0.1–0.25 moderate, 0.25 and
  above significant), which reads logged JSON inputs the way the training file was read.
- **`mloop drift`** compares the production model's own logged predictions (the most recent 5,000
  by default, `--rows`) with that profile: each column's PSI, its level, and the bin that moved
  most (`> 13.6: 10% → 45%`, a category, `(other)`, `(missing)`); `--slice-by <column>` repeats it
  per value of an input column, so a moved site or device stands out from steady ones; `--json`
  and `GET /drift` give the same document. Computed when asked — nothing runs in between.
- **Input drift is a retraining condition.** `mloop trigger check` and `GET /trigger` evaluate
  `input_drift` (met at PSI ≥ 0.25 on any column) beside accuracy, feedback volume and age, and
  carry every column's PSI under `drift` in their JSON; a model with no profile, or too few logged
  predictions, is reported as not measured rather than as stable.

### Fixed
- **`mloop status` and `GET /status` ranked weighted and unweighted experiments against each other.**
  The best-metric value is now the best among experiments measured like the newest one — the same
  metric and the same row weighting. The table names the metric beside the value and notes the
  weighting and any experiments left out; `--json` adds `bestMetricName`, `bestMetricWeightColumn`,
  `bestExperimentId` and `experimentsNotCompared`. Experiments optimized for different metrics were
  compared too, and no longer are.
- `mloop compare --name <model> --best N` takes its N from experiments measured like the newest one
  first, rather than mixing weighted and unweighted values into one top-N.
- The experiment index records each experiment's weight column (index format 2). An older index is
  read by filling the column from each experiment's own record, so nothing needs migrating.

## [0.37.1] - 2026-10-21

### Fixed
- **`mloop export onnx --verify` crashed the process on Windows.** Windows carries its own, older
  `onnxruntime.dll` for Windows ML; the system's library search found it, and ONNX Runtime's managed
  half failed against it with an access violation — not an error message, the end of the process.
  The native library is now loaded only by explicit path: the one installed with
  `mloop runtime install onnxruntime` (or one shipped beside the application). Without either,
  `--verify` refuses with the install command before loading anything.

## [0.37.0] - 2026-10-21

### Added
- **`mloop export onnx [exp-id]`** writes a trained model as an ONNX graph (`model.onnx`) with a
  manifest (`model.onnx.json`): each graph input and the data columns behind it, the outputs, the
  classes and how to read the answer, the experiment's metrics and weight column, and SHA-256 of the
  graph and of the source `model.zip`. The input schema is read from data (default: the experiment's
  training file) through the loader prediction uses, so a column the model does not read is not an
  input. Binary classification, multiclass classification and regression. A model with a step ONNX
  cannot express — a string column featurized as free text — is refused with its string columns
  named and nothing is written.
  `MLoop.Core` carries the conversion (`MLoop.Core.Export.OnnxExport`, `OnnxManifest`).
- **`mloop export onnx --verify`** runs the exported graph in ONNX Runtime on up to 1,000 rows and
  compares it with the model (`Score` / `Probability` within 1e-4, `PredictedLabel` exactly); a graph
  that disagrees is not kept, and the manifest records the comparison. ONNX Runtime's native library
  is an on-demand runtime: `mloop runtime install onnxruntime` (`MLoop.Core.Export.OnnxVerification`).
- **Portable training** — `mloop train --portable`, or `portable: true` under the model in `mloop.yaml`:
  train only with steps an ONNX runtime computes exactly, so the model exports. Text columns are
  featurized as counts of character n-grams (lengths 1–4, case-sensitive) instead of ML.NET's text
  featurizer, fitted once on the training rows and saved in front of the model AutoML picks. On the
  UCI SMS spam data: accuracy 0.9848, AUC 0.9948, ECE 0.009 (default featurization 0.9865, 0.9874,
  0.009), and the exported graph agrees with the model to 1e-7. Binary classification, multiclass
  classification and regression; refused on other tasks. The experiment records `portable: true`.

### Changed
- **String columns of categories are one-hot encoded instead of featurized as text.** Every untyped
  string column used to go through text featurization (word and character n-grams), so a column
  like `sex` or a log level was read as a one-word document, while the saved schema called it
  `Categorical`. Now a string column whose values do not read as language and that has at most 100
  distinct values (or distinct values on under a tenth of its rows) is a category: one-hot encoded,
  printed as `Categorical column(s): …`, and recorded as `Categorical` in the schema; any other string
  column is text and recorded as `Text`. Decided once from the whole training file. A declared
  `type:` still wins. Measured on the UCI Adult census data (eight category columns, 32,561 training
  rows, 60 s): test AUC 0.9140 → 0.9171, accuracy 0.8683 → 0.8666, calibration error (ECE)
  0.088 → 0.017 — and the model now exports to ONNX. Retrain to get the new featurization; existing
  models are unchanged.
- ML.NET 5.0.1 (AutoML, TorchSharp 0.23.1); new dependency `Microsoft.ML.OnnxConverter` 0.23.1.

### Fixed
- Training states each column-role line (`Categorical column(s): …`, `Text column(s): …`) once per
  run; a run that retried with another metric and then fell back printed it once per attempt.
- The small-data fallback trainer (used when AutoML cannot score a binary run) now applies the
  preprocessing steps that run inside training (statistical `prep` steps); it trained without them.
- `mloop promote --best` no longer picks a "best" experiment across different row weightings —
  a weighted and an unweighted accuracy describe different distributions. It refuses, lists the
  candidates by weighting, and points to `mloop evaluate --weight` and an explicit promote.

## [0.36.0] - 2026-10-21

### Added
- **Weighted training** — `mloop train --weight <column>` or `weight: <column>` in `mloop.yaml`: each
  row counts by its weight (for a row sampled with probability π, 1/π). AutoML accepts a weight
  column but does not pass it to the trainers it builds, so the training rows are split into fit and
  selection rows, each resampled in proportion to the weight, and AutoML is given the selection rows
  as its validation set. The test metrics are weighted too (binary accuracy, precision, recall, F1,
  AUC, ECE; multiclass accuracy, log loss, F1, ECE; regression R², RMSE, MAE), the experiment records
  the weight column, and the weight is never a feature. A weight the run could not honour — another
  task, `--balance`, the label itself, a column declared a feature, missing / negative / all-zero
  values — is refused before training. Binary, multiclass and regression.
- **`mloop evaluate --weight <column>`** counts test rows by a column of the test file; a weighted
  experiment's column is the default when the file has it. `--json` carries `weightColumn`.
- Automatic promotion (training, `POST /train`) does not compare metrics weighted one way with a
  production model's measured another way — it leaves production unchanged and says why; an explicit
  `mloop promote` still decides. `mloop compare` warns about such a comparison and carries
  `weightsDiffer` and each experiment's `weightColumn` in `--json`.

### Fixed
- **`POST /train` trains under the project's model definition.** The API built its training
  configuration from the request alone, so the model's `mloop.yaml` entry — column overrides, the
  weight, the ranking group and recommendation user/item columns, the forecasting horizon — was never
  read: an `ignore`d column was a feature, and a weighted model would have trained unweighted. The
  request now stands where a `mloop train` command line stands, merged with `mloop.yaml` the same way,
  and one shared step turns the definition into the training configuration for both. What the
  definition asks for that the API cannot honour is refused with 400 before a job exists: a weight
  the task would not reach, and `prep` steps, which the API does not run.
- **The quality gate told a model that learned nothing from one that only sits on its decision
  threshold.** A binary model that answers one class for every row was refused as "predicts only one
  class" whatever its AUC — so a model that ranks the classes well but whose default 0.5 cut falls on
  one side (accuracy 0.969, F1 0, AUC 0.968) got the same verdict as one that ranks like chance
  (accuracy 0.991, F1 0, AUC 0.5). AUC does not depend on the threshold, so it now decides: at or
  below 0.5 (or not recorded) the model is refused as before; above it the gate passes the model and
  warns that its predicted labels carry no information while its scores do. `train` and `promote`
  print the warning; `promote --json`, `POST /promote` and `list --json` return it as
  `qualityWarning`. The floor of the project's own metric is unchanged — on `accuracy` or `f1_score`
  such a model sits on the floor and is still refused, so the warning applies to projects that
  optimize a ranking metric.
  Training's performance diagnostics read the same rule (`BinaryDecisionShape` in `MLoop.Core`), so
  they no longer call such a model "degenerate", and now also recognise a model that answers
  *positive* for every row.

## [0.35.0] - 2026-10-20

### Changed
- **`mloop promote` applies the quality gate** training applies before it promotes. A model no better
  than a trivial baseline — at or below its metric's floor, or one that predicts a single class (on
  0.6% positives: accuracy 0.993, F1 0) — is refused with the reason and exit code 1; `--force`
  promotes it and prints the reason as a warning. Before, an explicit promote put such a model in
  production without a word. `POST /promote` applies the same gate (422, `"force": true` to override).
- `mloop promote --best` picks the best experiment the quality gate accepts: on imbalanced data a
  single-class model's accuracy outranked every model that had learned.
- FilePrepper 0.11.1, DataLens 0.19.1 (Mahalanobis outliers are judged against the distance's exact
  law, so small samples flag more rows; a single-value column's standard deviation is absent rather
  than NaN), `Microsoft.*` 10.0.13.

### Added
- **`mloop evaluate --slice-by <column>`** reports the metrics for each value of a column of the test
  data, so a regression confined to one device or one log type is not averaged away. Each slice goes
  through the same evaluation as the whole file; small slices are marked.
- **Calibration error (`ece`) for classifiers.** Training and `mloop evaluate` report the expected
  calibration error of the probabilities (binary: the positive-class probability; multiclass: the top
  class's), over ten bins. Accuracy, AUC and F1 do not see calibration, so a confidence used as a skip
  threshold had nothing behind it. Reported only — not a metric to optimize.
- **`mloop rollback`** returns production to the experiment it held before the current one, from the
  promotion history; `--to <exp>` names a former production experiment. The current production is
  backed up and the rollback recorded, so a second rollback undoes the first. An experiment that never
  served is refused — that is a promotion. `POST /rollback` (admin) does the same (409 when there is
  nothing to return to). Promotion already kept backups; going back was a manual copy.
- **`mloop list --json` carries each experiment's `metrics` and the gate's verdict** (`qualityGate`,
  `null` when it passes), so a consumer deciding promotion no longer opens files in the experiment
  directory.
- **`MLoop.Core` and `MLoop.Extensibility` are published to NuGet.org** with each release, at the
  CLI's version. A host that calls the engine in process takes a `PackageReference` and receives the
  dependency floors through the package, which a `ProjectReference` to this repository never carried.
  The `MLoop.Core` README now shows the API that exists (`AutoMLRunner`, `PredictionService`).

### Fixed
- `mloop predict` and `mloop evaluate` on a file where a categorical feature holds only yes/no values
  failed with `Could not find input column '<name>'` when training saw that column with more values
  (ML.NET's column inference merges yes/no columns into one boolean vector). The saved schema records
  how many values the column had, and a column with more than two goes back to its own text column.
  A slice from `--slice-by` is exactly such a subset, which is how the release walk found it.
- `mloop evaluate` on binary test data holding a single class reports accuracy, precision and recall
  from the counts instead of failing: ML.NET computes AUC with everything else and throws when it is
  undefined.
- `mloop train` says why the gate left a model in staging when the reason is not its metric's floor
  (a single-class model with AUC 0.95 was saved to staging with no reason given), and a model sitting
  exactly on the floor gets the floor message the gate applied.
- `experiment-index.json` names the metric its `bestMetric` holds. A configured spelling the metrics
  file does not use (`f1` for `f1_score`) recorded the accuracy under the name `f1`.

### Security
- `System.Security.Cryptography.Pkcs` and `System.Security.Cryptography.Xml` resolve at 10.0.13
  (GHSA-846f-f764-76mx, GHSA-2fmv-rv2c-59x7, GHSA-7hqp-7c5m-4vq6, GHSA-r955-8q5j-3h83). 0.34.0 brought
  10.0.10 in through FilePrepper; FilePrepper 0.11.1 takes them at 10.0.13.

## [0.34.0] - 2026-10-01

### Added
- **`--records` reads a JSON file whose rows sit in a nested array** (`train`, `predict`, `evaluate`,
  `info`, `analyze`, `detect`). `--records data.paragraphs.qas.answers` reads each answer of a reading-comprehension file as
  a row that keeps its question and passage (`qas.question`, `paragraphs.context`), so such a file
  trains question answering as it is published. A JSON file that is not a table is refused with the
  paths that would read it; `--records` on a file that is not JSON is refused rather than ignored.
  This comes with FilePrepper 0.9.0 (now 0.10.0).
- **Question answering says when its answers cannot be written.** ML.NET's question-answering model
  decodes its answer one byte per character, so an answer in Korean, Chinese, Japanese or Cyrillic
  comes out with those characters missing. Training now counts such answers and says where
  `exact_match` stops; the guide's Question Answering section explains the limit.
- **An image-classification model predicts a folder of images.** `mloop predict new-photos/` scores
  every image under the folder, subfolders included; before, the images had to be listed by hand in a
  CSV with an `ImagePath` column (still read). After training, the suggested predict line names a
  folder for image models instead of `data.csv`.
- **A folder of data files is one table** for `train`, `predict`, `evaluate`, `info`, `analyze` and
  `detect`: every data file directly inside it, in file-name order, each read as it would be alone. An
  export that writes a file per record (one JSON object per measurement) could not be given at all
  before — several hundred paths on a command line exceed the operating system's length limit — and
  `info` refused a folder. Mixed formats or different columns are refused by name. This comes with
  FilePrepper 0.11.0.
- **SVMlight / libsvm data** — `label [qid:q] index:value …`, the format learning-to-rank sets are
  published in — is read by every command, under its own extensions or by its lines (`rank.train`).
  It becomes `label`, `qid` and one `f<index>` column per feature; a group-size file beside it
  (`rank.train.query`) supplies the groups. Such a file was read as one CSV column headed by its first
  row, and training went ahead on zero features. This comes with FilePrepper 0.11.0.
- **`mloop info <folder>` describes an image-classification folder** — images per class folder and
  each class's share — instead of reporting an existing folder as "File not found" with a tip about
  relative paths. Any other folder is named as a folder.

### Changed
- **Rows with an empty label are dropped by default wherever the label is a target** — regression,
  ranking, recommendation, NER and question answering, not only classification. A row without a
  target can neither teach a model nor score it: a recommendation set whose unrated visits (22% of
  rows) stayed in scored R² 0.54, and −0.64 once they were left out. A time series keeps its rows.
  `--drop-missing-labels false` keeps them.
- **A multiclass prediction CSV names each score column after its class** — `Score.cat`, `Score.dog`
  rather than `Score.0`, `Score.1` — the names `--json` already reported. The CSV said which slot
  scored highest but not which class that slot was. A model whose classes cannot be recovered keeps
  the numbered columns.

### Fixed
- **A column that holds a list in every row is not read as a feature.** A Parquet or JSON list column
  arrives as JSON text, and was featurized as text — TF-IDF over brackets and digits. It is now
  excluded like a constant or identifier column, with the reason `Structured` and a line saying it
  must be unpacked first. A label column of lists is refused with that reason instead of the advice
  to use classification.
- **`mloop info` shows the columns training will drop**, as `Excluded (Constant)`,
  `Excluded (Identifier)` and so on, from the same decision training uses. It called them features.
- **`train --group-column` is saved to `mloop.yaml`** with the label it was given alongside, so the
  next run groups the rows the same way; the scaffold's `query_id` stayed behind.
- **`predict` no longer shows an input column as the prediction distribution.** Without a predicted
  class the distribution counted the file's first column — a ranking file's query ids. It now
  appears only for a class answer. The ranking log counts feature values, not merged columns
  ("1 features" for 209).
- **`predict` no longer announces a strategy for unseen category values when there were none.** Every
  image-classification prediction printed "Low unknown value ratio (0.00%) - safely replacing with
  most frequent values"; the line now appears only when some value was actually unseen, and goes
  where the rest of the command's narration goes.
- **Image-classification training shows its progress.** The bar stood at 0% for the whole fit (ten
  minutes on 970 images on a CPU), because this trainer reports progress through a callback rather
  than its log. It now counts the images featurized, with the time left, and then the epochs, which
  are named as a cap of 200 since the trainer stops early once accuracy stops improving. `train --json`
  carries the same as `featurize` events (`step`, `steps`) and `epoch` events with `stopsEarly`.
- **Image-classification `train` and `evaluate` say what they loaded.** The image loader's count of
  images per class, and its warnings about empty or sparse class folders, a single class or severe
  imbalance, were written to no one.
- **A model no better than the mean is no longer promoted when it is judged on an error metric.**
  rmse, mae and mse have no floor of their own, so a recommendation model at R² −0.65 — worse than
  answering every row with the mean rating — reached production. R² at or below 0 now keeps such a
  model in staging, with the reason.
- **A failed training run no longer suggests what cannot help it.** The fallback advice offered
  `--time 30` to deep-learning and time-series runs, whose fit takes no time budget, and
  `mloop analyze profile` for an image directory. It now fits the task. An object-detection directory
  with neither layout also says that a YOLO dataset would be read, not only that no COCO file was found.
- **Training no longer advises about columns the model does not read.** For time-series tasks,
  recommendation and deep-learning tasks, the samples-per-feature rule ("300 samples for 35 features"),
  the suggestion to drop an index-like column and the announcements of excluded columns all counted
  columns the model never sees. They now apply only where the model reads the table's columns as
  features, and a time-series run shows its test split as not used, since a series keeps its order.
- **A time-series anomaly prediction CSV answers in two columns.** The detectors' one output vector
  matched none of the columns the CSV keeps, so the file held every input column twice, the loader's
  feature vector slot by slot, and the answer as three unnamed numbers; the preview collapsed into
  one-character columns. It now answers in `PredictedLabel` (anomaly or not) and `Score`, the columns
  anomaly detection uses, with the values `--json` reports as `isAnomaly` and `anomalyScore`.
- **Forecasting, time-series anomaly and recommendation training no longer run an auto-time probe.**
  Their fit takes no time budget, so the probe trained the model a second time (its warnings printed
  twice), a 2-second time-series fit was reported as a 19-second probe and a 114-second main pass, and
  a 2-second matrix factorization as "converged in probe phase (30s)" after a 143-second estimate. The
  "Time Limit" row now says the budget is not used and why.
- **A JSON file holding one object reads as a one-row table** (with FilePrepper 0.10.0), so a file per
  record — a sensor reading per timestamp — can be passed with `--data`. `--records` is suggested only
  when the file has rows under a path to give.
- **`mloop train --data a --data b` merges JSON, Parquet, Excel and TSV files.** The merge read every
  file as CSV text, so two JSON files of the same shape were refused as having no column in common,
  with each file's raw JSON listed as its columns. Each file is now read as a table first (with
  `--records` when given), and the merge report names the files as given.
- **`mloop info` without a label no longer calls a column the label.** ML.NET's type inference needs
  one, so `info` guesses (a common label name, else the last column) — and reported that guess as the
  column's purpose. A guessed column now shows the purpose its type gives it.
- **`mloop train` suggests a predict command that reads the data the same way.** After training on
  `--records`, the next steps said `mloop predict data.csv`; they now carry the record path.
- **A deep-learning task whose pretrained weights cannot be downloaded says how to fetch them.**
  ML.NET's downloader fails on large files (dotnet/machinelearning#6980), and its error named the URL
  but not where the file is expected; the advice after it pointed at listing and promoting models.
  Training now names the file, the folder it is looked for in (`mlnet` in the temp folder) and the
  command that fetches it, and suggests only that. A training error also no longer prints its cause a
  second time as an "Inner exception".
- **Question answering trains, predicts and evaluates.** The trainer was given only the passage and
  the question, so it read the answer and its position from columns that had to be named
  `TrainingAnswer` and `AnswerStart`; training reported no metric, so the quality gate had nothing to
  judge; `mloop predict` read the answer vector as a single number; and `mloop evaluate` refused the
  task. The answer is now the label, its start position is the column that locates it in the passage,
  the passage is the longer text column, and training and `evaluate` score the best answer with
  `char_f1` (primary) and `exact_match`, the KorQuAD rules. A prediction's `predictedLabel` is the
  answer — in the CSV as in `--json`, with its `Score`. The start position is found among any number
  of numeric columns: a file that also carries numeric ids keeps each column under its own name. See
  the guide's Question Answering section for the data format.

## [0.33.0] - 2026-10-01

### Added
- **NER works end to end.** No NER model could be trained: the data check refused a text label for
  any task that was not classification, and past it the trainer received one key per sentence where it
  needs one per word; prediction then rejected every answer as degenerate, and `evaluate` looked for a
  score column NER does not have. The label is now read as space-separated tags, one per word; the
  answer is written the same way (with the trainer's "no entity" answer written `O`); and training and
  `evaluate` score word by word with one shared rule. The data format is in the guide.
- **Deep-learning training shows how far along it is.** Text classification, NER, sentence
  similarity, question answering and object detection train for a fixed number of epochs in one
  call, and the progress bar sat at 0% for the whole of it — over four minutes on eleven thousand
  sentence pairs with nothing to say whether that was a tenth of the run or all of it. The bar now
  counts epochs (`Epoch 3/10 — about 9m left`), `train` says up front that the time limit does not
  shorten these tasks, and `--json` emits a `phase: "epoch"` event with `epoch` and `epochs` per epoch.
- **Data files in Parquet, Excel, JSON and TSV.** `train`, `predict`, `evaluate`, `info`, `analyze`
  and `detect` used to read every data file as comma-separated text, so a Parquet file reached the
  label check as binary noise listed as "available columns". Such a file is now read as the table it
  is — once per run, whichever step asks — and a Parquet struct column becomes one column per leaf
  named by its dotted path (`labels.label`). Comes with FilePrepper 0.8.0.
- **`mloop detect` marks an anomaly that sits near an end of the series.** The score is least
  reliable in the first and last few points, where the transform's boundary handling moves it most,
  and a flag seen only there used to look exactly like any other. The table now marks such an index
  with `*` and says why; `--output` gains a `NearEdge` column and `--json` a `nearEdge` field on
  every point.

### Fixed
- **`mloop trigger check`, `mloop feedback list`/`metrics` and `mloop sample` default to the `default`
  model** like every other command, instead of refusing to run without a model name.
- **Predictions served by `mloop serve` reach logs, feedback and retraining triggers.** `POST /predict`
  never logged what it answered, so `GET /logs`, feedback and triggers saw only batch predictions made
  with `mloop predict --log`, and nothing anywhere showed the id feedback needs. Served predictions are
  now logged (`Serve:LogPredictions`, on by default), each row carries its `predictionId`, and the id
  appears in `mloop logs` (an ID column and an `id` field in `--json`) and in `GET /logs`. A failure to
  log does not fail the prediction; the row comes back without an id and with a warning.
- **`POST /feedback` answers a caller's mistake as one.** An id no log holds returned 500; it is now
  404, and a request without an id or an actual value is 400. `mloop feedback add` names where ids are
  found. Recording feedback again for the same prediction is a correction: feedback accuracy now counts
  each prediction once, with its latest actual value, where it used to count every entry.
- **`mloop trigger check` and `GET /trigger` check the same conditions.** The CLI checked feedback
  accuracy and volume while the API checked only the time since training, so one model got two answers.
  Both now check all three by default, and `--accuracy`/`--feedback` replace the default they name
  instead of discarding the others.
- **`mloop preprocess --incremental` no longer reports cleaned data it did not write.** The workflow
  discovers rules with every detector, but most rule types have no application strategy yet. A run
  whose rules changed nothing still printed "Incremental preprocessing complete!" and a
  `cleaned_data.csv` path — a copy identical to the input, or a file that was never written when no
  rule was approved — and exited 0. Now a run that finds or approves no rule says so and exits 0; a
  run whose approved rules could not change the data writes no cleaned copy, says how many rules have
  no strategy yet, and exits 1. A run that did change rows reports how many.
- **Running `mloop` with no arguments lists every command.** The list was a hand-kept copy that had
  fallen six commands behind (`analyze`, `detect`, `features`, `token`, `new`, `runtime`) and it now
  comes from the command tree itself.
- **A NER model that tags every word `O` is no longer promoted.** NER's label cell holds a sentence of
  tags, and the quality gate counted the cells as classes: N was the number of distinct sentences, its
  1/N floor effectively zero, and on real data a model scoring the share of `O` (0.85 of words, 0.12
  averaged over tags) went to production. The label schema now records the tags as the classes, the
  gate's floors apply per tag, and NER's primary metric is the tag average (`macro_accuracy`).
- **Deep-learning training no longer talks about a time budget it does not use.** `train` printed an
  auto-time estimate ("⏱ Auto-time: 60s estimated") and a time limit for tasks that train a fixed
  number of epochs; the configuration table now says the limit is not used, and no estimate is shown.
- **Deep-learning training no longer runs twice under auto-time.** The probe phase is a short trial
  run for AutoML; a deep-learning fit ignores its budget, so the probe was a whole training thrown
  away before the real one (NER: 1,050 s → 719 s on the same data). These tasks now skip it.
- **Metric names say what they measure.** The image, text and NER trainers stored the class-averaged
  accuracy as `accuracy`; it is `macro_accuracy`, as it is for multiclass classification.
- **Error suggestions name commands that exist.** A failed `train` suggested `mloop experiments list`
  and `mloop experiments promote` (there is no such group — `mloop list`, `mloop promote`),
  `mloop analyze` without the aspect it requires, and `mloop init` without a project name; its
  "What you can try" list numbered every item `1.`; and a missing label column — whose message names
  the model — drew the suggestions for a missing model. Every `mloop …` a message suggests is now
  parsed against the real command tree by a test.
- **A text model reads the text, not the first string columns.** Text classification, NER,
  sentence similarity and question answering took the first string columns in the file. On a
  sentence-similarity set whose first column was a source tag, the model was trained on the tag and
  one sentence, never saw the second — and, the tag correlating with the label, scored well enough to
  be promoted. Columns declared `type: text` in `mloop.yaml` are now read first, in order; otherwise
  string columns that read as language are chosen over short codes, and a fallback pick is reported
  as a warning with how to declare it. The rule that decides "reads as language" is the one that
  already decided text featurization and `info`'s column purposes, now in one place.
- **A model with no metric to judge it by no longer replaces production.** Sentence similarity and
  NER had no primary metric, so `metric: auto` stayed unresolved; the quality gate had nothing to
  test and the production comparison nothing to compare, and promotion went ahead anyway — a model at
  R² −0.30 replaced one at 0.73, reported as "Better auto than exp-002". Both tasks now have a
  primary metric (R² and micro-accuracy), and any task still without one keeps its production model
  and says to promote explicitly. The first model of a project is still promoted.
- **`train` and `info` describe the file you named.** The file name and size in `train`'s data
  summary and configuration, and the size and modification time in `info`, came from whichever copy
  MLoop was reading at that moment — a UTF-8 conversion of a CP949 file, a flattened or split copy —
  so they could name a temporary file and report its size.
- **`mloop detect` finds the period of a series that is not a whole number of cycles long.** The
  estimate used to land a few steps short on such a series — 60 for a period of 63 over 300 points
  — because the autocorrelation it compared shrinks with the lag and nothing corrected for that.
  This comes with DataLens 0.18.0.
- **An image built by `mloop docker` for one model now serves that model.** The generated Dockerfile
  sets `MLOOP_MODEL_NAME`, and that variable existed precisely so an image serving a single model
  would not need it named on every request — but the only code reading it was in the CLI, and what
  the image runs is the API. The API worked out which model a request meant in eight places of its
  own, none of which looked at the environment, so an image built for `churn` answered any request
  without `?name=` from `default`. Which model a request means is now decided in one place, and the
  Dockerfile writes the variable name from that same place rather than spelling it again.
- **A header with a quoted comma, or in a legacy Korean encoding, no longer loses a column from the
  feature set.** The reader that supplies column names to the exclusion logic split on every comma
  and read every file as UTF-8. So `"Last, First",Age` became three names where ML.NET and every
  other reader in MLoop see two, and a CP949 header came back mojibake. That does not surface as a
  wrong list: the exclusion decision is computed by comparing these names before and after each
  removal step, and a name that does not match the real schema is skipped in silence by the code
  that applies exclusions — leaving training and prediction disagreeing about which columns are
  features. It now uses the same RFC 4180 parser the rest of the product uses, and detects the
  file's encoding the way the loader does. The removal chain's own second parser is gone with it.
- **A text classifier is now protected like the other classifiers.** Two different questions were
  being asked under one name — "does this model predict a class", and "can I count its classes in a
  column of the training file" — and the answers had drifted apart on `text-classification`. It
  counted as a classification task everywhere the first question was asked and nowhere the second
  was, so a text-classification run got an unsupervised split instead of a stratified one (a rare
  class can land entirely outside the test set, and every metric that needs it is then undefined),
  was described to the time estimator as having no classes, was sampled uniformly under
  `--max-rows`, and skipped the per-class minimum-sample check that rejects a provably untrainable
  set. It now gets all four. Tasks whose labels are directory names — image classification — still
  answer the first question and not the second, which is what they are.
- **One reading of the `task` field, instead of four.** Every part of MLoop that asks which task a
  model is normalized the string itself, and the normalizations disagreed: one accepted
  `binary_classification` and rejected a stray space, another did the reverse, a third accepted
  `BinaryClassification`, and a fourth compared without folding case at all. The visible result was
  a configuration that half the product accepted: `task: classification` — the spelling that
  predates `binary-classification` — was rejected by `mloop validate` while `train` and `evaluate`
  ran it as binary classification, and `task: binary_classification` split the other way. A task
  name is now folded in one place, tolerating surrounding space, any casing, underscores in place of
  hyphens, and the run-together spellings (`BinaryClassification`, `binary classification`). Those
  spellings are accepted, not advertised: the vocabulary shown in help and error messages is
  unchanged.
- **`mloop train` checks the task name.** It never had: `TaskTypes` was consulted there only for the
  `--task` help text, so `--task regresion` reached each predicate in turn, was answered "no" by all
  of them, and trained something nobody asked for. `init` and `validate` have always checked.
- **`mloop status` sees every kind of prediction, not just tabular ones.** Three commands write into
  `predictions/` — scored rows, per-image detections for object detection, and a forecast — and
  status looked for the first convention alone, so a project whose model does object detection or
  forecasting reported no predictions however often it had run. A second count in the same command
  had the mirror problem: it matched any `.csv` in the directory, missing detections while counting
  a stray file a user had left there. Both now ask one place what a prediction file is called, which
  is also what the writers ask, so a fourth kind cannot be added without the reader hearing about
  it. `docs/GUIDE.md` described a fifth convention, from before models were named
  (`predictions/predictions-TIMESTAMP.csv`, no model prefix); it now matches what is written.
- **`mloop evaluate`'s overfitting warning works for every task, and no longer fires backwards.** It
  resolved the metric to compare from a list of three tasks, so for the other eight — image and text
  classification, ranking, recommendation, clustering, anomaly detection, forecasting, time-series
  anomaly — it found nothing to compare and said nothing, which reads exactly like a clean model. It
  also compared the two scores by absolute difference, so a model that did *better* on the test data
  than on its training data was reported as possibly overfitting, which is the one thing that result
  cannot mean. Widening it was not a substitution: the threshold it used is only meaningful for
  metrics on a fixed scale like accuracy or R². A task scored by `rmse`, `mae` or `average_distance`
  carries the label's own units, where a fixed gap of 0.1 says more about the unit than the model —
  those are now compared as a proportion of the training score. The warning names the direction it
  found.

### Changed
- **DataLens 0.18.0** (from 0.14.3), on UInsight 0.24.0. Two of its changes reach `mloop analyze` and
  `mloop info --analyze` output: K-means and HDBSCAN clusters are numbered by first appearance (the
  grouping is unchanged; the numbers attached to it can differ from 0.32.0), and permutation
  importance no longer depends on column order or names, so its scores for the same data differ from
  earlier versions. An analysis step that fails is now reported as a warning instead of being
  dropped silently.
- **`mloop detect` runs on every platform, and finds what it used to miss.** Detection moved
  from ML.NET's SR-CNN to spectral residual scoring in the statistics engine MLoop already uses for
  analysis (through DataLens 0.15.0). The old path needed ML.NET's FFT native — absent on Apple
  silicon, and dependent on a system OpenMP runtime on Linux — so `detect` did not run there at all.
  It also scored poorly: on a period-7 sawtooth with one spike it flagged fifteen points around the
  spike, it missed a spike on a noisy sine and a level shift entirely, and given the true period of
  a seasonal series it reported 191 of 300 points as anomalies. On the same series the new path
  flags the one sawtooth spike, the sine spike, the shift, and exactly the four injected points.
  **Breaking for `detect` options and output**: `--threshold` is now the score a point must exceed,
  greater than 0 with a default of 3 (it was a value in [0, 1], default 0.3, on a different scale);
  `--sensitivity` is the coverage of the control limits in percent, default 99.73 (3 sigma);
  `--period` is removed — the score assumes no period, so a supplied one could not change the
  result, and passing it now explains that instead of failing to parse. The series' own period is
  reported (`period`, `null` when it has none). Each point carries `score`, `expectedValue` and
  `controlLower`/`controlUpper`; `marginLower`/`marginUpper` and `residualSigma` are gone — the
  margin was the old detector's decision gate and has no counterpart, and the control limits are now
  the engine's band at the requested coverage, the same robust residual scale MLoop used to compute
  itself.
- **`mloop list` and `mloop status` agree about how old something is.** Each had its own version:
  they switched from "9d ago" to a calendar date at different ages (a week against a month), only
  one of them said "just now", and — the one that made them contradict each other — one rendered its
  date in the reader's zone while the other rendered it in UTC, so the same file could be shown with
  two different dates depending on which command you asked. Ages are now rendered in one place and
  stay ages all the way out (`4mo ago`, `2y ago`) rather than becoming a date, which is what removes
  the zone question rather than managing it. The exact instant is still in `--json` and in the
  experiment report. `mloop sample stats` now says which zone its date range is in.
- **`mloop validate` now applies the model-name rule the rest of MLoop applies.** The rule existed
  in three places and one of them enforced almost none of it: `validate` accepted uppercase,
  underscores, a leading underscore, any length and every reserved name — while printing "must be
  lowercase alphanumeric with hyphens only", the rule it did not implement. A configuration naming
  a model `MyModel_v2` passed validation and then failed at the first training run, which is the
  one outcome validation exists to prevent. **A `mloop.yaml` that validated clean before may now
  report an error**; the name it names is one `mloop train` would have refused. Rejections say
  which rule was broken, so a reserved name (`staging`, `production`, `temp`, `cache`, `index`,
  `registry`) is told it is reserved rather than told a rule it already satisfies.
- **`mloop list` says which way its Metric column reads.** The trial leaderboard already said it;
  the experiment table named the metric and left the direction to be guessed, so a reader meeting
  `rmse` or `average_distance` for the first time had nothing to tell them the smallest number is
  the best one. A note under the table now gives the direction for each metric present, and says
  the list is ordered newest-first rather than ranked. A metric MLoop does not recognize is left
  unclaimed rather than assumed to be maximized.

### Removed
- **`mloop pipeline`.** It never ran a step: the handlers it dispatched to were placeholders that
  reported an experiment named `exp-pipeline-001`, a metric of 0.95 and a completed promotion without
  training or promoting anything, and the command exited 0. Each MLoop command already runs as its own
  process, so a shell script or CI job is the pipeline — `mloop train`, `mloop evaluate` and
  `mloop promote` in sequence, stopping on the first non-zero exit code.
- **`mloop extensions`.** It printed that listing extensions was not yet available. Scripts are found by
  where they are: `.mloop/scripts/hooks/`, `metrics/`, `preprocess/`, `detectors/`.

### Security
- **Build-time: `Microsoft.SourceLink.GitHub` 10.0.401** (from 10.0.301), which brings
  `Microsoft.Build.Tasks.Git` out of the range of GHSA-23fw-v26w-5fgq (CVE-2026-62900). The reference
  is build-only (`PrivateAssets="All"`) and never reached a consumer's package graph, but every build
  that included MLoop's projects reported the advisory as a warning.

## [0.32.0] - 2026-09-20

### Added
- **Every experiment records the fingerprint of the data it was trained on.** `config.json` (and
  the copy of it inside `metadata.json`) now carries `dataFileHash`, the SHA-256 of the training
  file's content written as `sha256:<hex>`, taken over the file as you have it — before any
  encoding conversion or split MLoop makes for its own use — so anyone holding the original can
  confirm that `exp-007` really was trained on it, and a regenerated `datasets/train.csv` can no
  longer pass for the one an experiment saw. The report shows it under `Data hash`, and
  `GET /experiments/{id}` returns it in the config block. Absent on experiments recorded before
  this version and on image-directory tasks, whose input is not one file.
- **Every experiment now leaves a `report.md` beside its model.** Training writes one Markdown page
  into `models/<name>/staging/exp-NNN/` that says what the JSON files in that directory say, in the
  order a person asks: status and data, the winning trainer and its pipeline, the metrics, every
  trial ranked as the leaderboard ranks it, and each input column with its role — including the
  reason a column was excluded. It renders in any Markdown viewer, including the repository host a
  project is pushed to. The page is written for failed experiments too, and it is only a rendering:
  no command reads it, so a missing or stale report breaks nothing, and a failure to write it costs
  a warning rather than the experiment. The training summary prints its path under `Model saved to:`,
  and the `--json` `result` event carries it as `reportPath` (omitted when no report was written).
  When binary classification had to optimize F1 because AUC was undefined on the data, the page's
  "Optimized for" line names the metric the search actually used and the one that was asked
  (`f1_score (accuracy was asked)`), rather than repeating the configuration.

### Fixed
- **`mloop train` could end with an unhandled exception instead of a model.** The progress bar's
  description is Spectre markup, and the trainer name was written into it unescaped. When AutoML
  cannot run and training falls back to a direct pipeline, that name carries a bracketed note
  (`SdcaLogisticRegression [manual fallback: AutoML AUC failure]`), which reads as an unknown style:
  `Could not find color or style 'manual'`, thrown on the progress refresh thread, which ends the
  process after the model was already trained. Whether a refresh landed on that description before
  training finished was a race, so it surfaced only on a slow machine. Every value the descriptions
  carry — trainer, metric, model name — is escaped now, and one place builds them.
- **The small-data fallback trainer gives the same model on every run.** When AutoML cannot run
  on a binary-classification dataset, MLoop trains an SDCA logistic regression directly. ML.NET runs
  that solver on several threads by default, and on the small data this fallback exists for it does
  not converge and its result varies between runs of the same seed. It now trains on one thread.
- **An auto-time run recorded a time limit it never ran under.** When the budget was left to
  auto-time — the default — the experiment's `config.json` and its `report.md` stated the
  configured default of 300 seconds, while the run was granted a short probe and, when it helped, a
  main pass. The record now holds the budget the run was actually granted (probe plus main) and
  says it was chosen automatically (`autoTime: true`; the report reads `auto — 77 s granted`). The
  flag also appears in `GET /experiments/{id}` and `mloop compare --json`. Experiments recorded by
  earlier versions keep the value they stored.
- **`mloop evaluate` echoed the test file with mixed separators** (`…\demo\datasets/train.csv`)
  when given a relative path; the resolved path is now normalized.
- **A training job started through `POST /train` was promoted on the wrong metric.** The job
  passed the first metric in its result to the promotion check — for binary classification that is
  always accuracy — so a job trained for AUC or F1 replaced production (or did not) by comparing
  accuracy. It now compares on the metric the job optimized, as `mloop train` does.
- **The multiclass performance diagnostic never showed a log loss.** It looked the metric up as
  `LogLoss` while the trainer writes `log_loss`; the two never met. The diagnostic now reads every
  metric by its canonical name under whatever spelling the dictionary carries, through the same
  vocabulary training uses, and its private lists of alternate spellings are gone.
- **The `mloop train` option reference in the guide named an option that does not exist
  (`--output`), gave `--time` a default it does not have, and omitted eleven options the command
  accepts** (`--name`, `--label`, `--task`, `--data`, `--max-rows`, `--sampling-strategy`, `--seed`,
  `--group-column`, `--analyze-data`, `--generate-script`, `--json`). The block is rewritten from
  the command's own option definitions.
- **A metric name the optimizer did not recognize was replaced by the task default without a
  word, and every record kept the name you wrote.** The optimizer knew `f1_score`, `f1`, `r2`;
  `mloop validate` accepted `rSquared`, `recall`, `log-loss`; the shipped examples wrote `F1Score`.
  Any spelling outside the optimizer's own short list fell through to accuracy (or macro accuracy,
  or R²) silently, so `metric: F1Score` — the churn example's own configuration — trained for
  accuracy while `config.json`, the experiment index and `mloop list` all said F1, and the index
  paired that label with the accuracy value. There is now one vocabulary (`MetricNames`), read the
  same way by training, `validate`, and the records: spelling, case and separators do not matter
  (`F1Score`, `f1-score` and `f1_score` are one name), the ML.NET enum names and the usual short
  forms are accepted, and `auto` resolves to the task's primary metric. **A name that is still
  unknown, or one the task cannot optimize (`auc` for regression), is refused before training
  starts** — by `mloop train` (exit 1, with the names the task accepts and a "did you mean" for a
  likely typo), by `POST /train` (400), and by `mloop validate` (an error, no longer a warning).
  Substituting the task default would have repeated the original defect for every typo: the run
  optimizes one metric while its records name another. `mape` joins the vocabulary, since
  forecasting reports it. The experiment config, the leaderboard and the index now
  record the canonical name of the metric that was actually optimized, so the index's score is the
  value of the metric it is labelled with. Index entries written by earlier versions are left as
  they are: their score was the metric that really was optimized, only the label was wrong, and
  rewriting them would pair old accuracy values with new F1 ones under one name. The examples now
  spell the metric `f1_score`.

### Changed
- **Identifier columns are no longer trained on.** A text column in which every row carries its
  own distinct, whitespace-free value — a customer id, an order number, a UUID — was being
  featurized as TF-IDF n-grams: ML.NET's column inference marked it as ignorable, and the training
  path then turned every text column back into a text feature, so the id column reached the
  trainer as noise, and as a leak path wherever the id encodes anything about the label. It now
  joins the DateTime, sparse and constant columns that training drops, is reported under
  `Excluded from features (Identifier)`, and is recorded in the model's schema so `predict` and
  `evaluate` drop it the same way. Numeric columns are never treated as identifiers (measurements
  are distinct per row too), a value with whitespace or a single repeated value disqualifies the
  column, fewer than 20 rows is not enough evidence, and a column you named as a ranking group,
  a recommendation user or item, or gave an explicit type in `mloop.yaml` is never dropped.
  A model trained on this version therefore has one fewer feature than the same data produced
  before; **models trained on earlier versions keep working**, because they replay their own
  recorded schema at prediction time — retrain when you want the id column gone from them.
- **`mloop serve` no longer writes fields that have no value.** Every response from the server —
  `POST /predict` rows and envelope included — now omits a field whose value would be `null`, the
  same rule every `--json` command in the CLI already applies. Until now the same prediction row had
  two shapes depending on which surface you asked: `{"predictedLabel":"cat",…,"confidence":0.5}`
  from the CLI and `{"predictedLabel":"cat",…,"score":null,"clusterId":null,"distances":null,…}`
  over HTTP, and the response contract had to tell readers to treat absent and `null` as the same
  thing. Now there is one shape. **Migration**: a consumer that tested a key's *presence* to decide
  whether a row carries a score, a cluster id or a band must test for the *value* instead — which
  `docs/PREDICT-RESPONSE.md` has asked for since the contract was written. A consumer that read
  `null` as "no value" is unaffected; one that reads responses from both this version and earlier
  ones should treat `null` as absent.
- **DataLens 0.14.3** (from 0.13.5), which follows UInsight 0.20.1. DataLens now routes on the file
  extension and refuses one it does not recognise (`.csv`, `.tsv`, `.json`, `.xlsx`, `.xls` are
  accepted); `mloop info --analyze` and `mloop analyze` report that refusal as the analysis being
  unavailable for that file, as they already did for any other DataLens failure, and the rest of the
  command runs unaffected.
- **The Jarque-Bera normality test now reports correct numbers.** It was computed from bias-adjusted
  skewness and kurtosis where the test uses the plain moment ratios, and its p-value lost the tail
  beyond a statistic of about 74. The corrected statistic and p-value appear in the distribution
  section of `mloop info --analyze` and in `mloop analyze distribution`; because a column is called
  normal only when no test rejects, a column near the significance level can now be reported with a
  different normality verdict and shape than before.
- **A converted temp file keeps its extension.** When a CP949/EUC-KR file is converted to UTF-8 the
  intermediate copy was named `.tmp`; it now carries the original extension, so anything downstream
  that routes on it sees a `.csv`.
- **The "possible ID column" hint named a flag that does not exist.** It suggested
  `mloop train ... --exclude <column>`; the command that declares a column excluded is
  `mloop features select --drop <column>`, and the hint now says so.

## [0.31.0] - 2026-09-11

### Fixed
- **Time-series commands failed on Linux and macOS with a message naming a type initializer.**
  Forecasting, time-series anomaly detection and `mloop detect` all route their FFT through ML.NET's
  MKL native library, and what that library ships is not the same everywhere: on Linux it expects an
  OpenMP runtime to already be installed on the system rather than bundling one, and for macOS on
  Apple silicon no build is published at all. What a user saw was
  `The type initializer for 'FftUtils' threw an exception` — which names neither the missing runtime
  nor a way to supply it. These commands now report which runtime is missing and how to install it
  where installing it is possible, and say plainly where it is not.
  The condition itself was already known to five separate copies of a probe in the test suites and to
  no part of the product; it now has one home that both consume, so a new call site cannot silently
  miss it. The prerequisite is documented in the README, and containers generated by `mloop docker`
  install the runtime themselves — previously an image built from this project could not train a
  forecasting or time-series-anomaly model at all.

- **A schema validation failure called itself a warning.** `predict` and `evaluate` printed the
  problem under a yellow `Warning:` label, directly below a red `Schema Validation Failed:` heading
  and directly above a non-zero exit — three answers to the question of whether the run had succeeded.
  The message now carries the severity the exit code does.

### Changed
- **`predict --json` and `evaluate --json` left stdout empty when the data did not match the
  model's schema.** The mismatch was rendered to the terminal in four parts and the command exited
  non-zero with nothing on stdout, so a consumer parsing that got the same failure as parsing prose
  — on the one failure these commands exist to report clearly. Both now emit the finding as a
  document at that exit. The check sits behind a successfully loaded production model, which is why
  the existing guard for this contract never reached it: it points its commands at a project with
  no model at all.
- **Schema validation printed its failure in one language and its advice in two.** The result
  carried a pair of message fields, and only one of them was ever rendered — so the sentence a user
  read was in Korean while the suggestions beneath it arrived in both Korean and English, one of
  them a duplicate of the other. Both `predict` and `evaluate` show this. The pair is now a single
  field, the surface is English throughout like the rest of the CLI, and the one hint that existed
  only in Korean was kept rather than dropped with its neighbours. `CONTRIBUTING.md` states the
  convention so the next surface does not have to rediscover it.
- **A generated Dockerfile pins the CLI version it installs.** It ran `dotnet tool install mloop`
  with no version, so the image was built against whatever happened to be newest on nuget.org at
  build time rather than the release that generated the file — a project on one version could
  produce an image serving another, and rebuilding an old directory would not reproduce the image
  that was tested. The generated file now carries `ARG CLI_VERSION` set to the generating CLI's
  own version, overridable with `--build-arg` for anyone who wants a different one.
- **`mloop list` marks the production row with `prod` rather than `Production`.** The whole-model
  view is tight at eighty columns and this cell spent ten of them to say one bit. The column is not
  removable: the ID cell distinguishes the production experiment by colour alone, which is absent
  under `NO_COLOR`, in a pipe, and for a reader with a colour vision deficiency — the word is that
  fact's only accessible channel, so it was shortened instead of dropped. A row whose trainer name
  is long still wraps; that width belongs to the trainer, not to this.
- **`mloop list` shows the trainer in the Trainer column, and the pipeline underneath the table.**
  What AutoML records is the whole pipeline it assembled
  (`ReplaceMissingValues=>Concatenate=>FastTreeBinary`), and printing that in a narrow column wrapped
  a single row across five lines in an eighty-column terminal, carrying every other cell of the row
  down with it. The column now shows the trainer — the last stage — and the full pipeline, together
  with the reason a fallback trainer stood in, is printed under the table keyed by the row it belongs
  to, so nothing is lost. The metric's name has likewise moved from every row into the column heading
  when all rows share one, which is what leaves the column enough width. A listing for a single model
  now fits one line per row.
- **A timestamp meant for a person now says which zone it is in.** Nine places rendered one in the
  reader's local time and none of them said so, while the directory and partition names written
  beside them are in UTC — so a single `promote` printed two times that differed by the length of a
  time zone, with nothing to indicate they were the same instant. Displayed timestamps now carry a
  numeric offset (`2026-09-09 15:36:17 +09:00`); in the dense listings the offset appears once in the
  column heading (`Timestamp (+09:00)`) rather than on every row, which keeps a row to one line in an
  eighty-column terminal. Names of files the product writes for you to find are unchanged and remain
  local, and storage keys remain UTC — the distinction is who reads the value, not whether it is a
  file name.

### Fixed
- **`mloop docker` generated a Dockerfile that could not be built.** The final stage added the
  Microsoft package feed for Debian 12 to a base image that is Ubuntu, then installed a full .NET
  SDK on top of a runtime image that already carries the runtime; `apt-get` could not resolve the
  result and the build stopped with exit code 100. The generated file now acquires the CLI in the
  SDK stage it already had and copies the tool into the runtime image, installing no .NET
  distribution at all. Nothing about this was visible from the generator's output — only from
  building it.
- **A container built from the generated files reported itself unhealthy while serving correctly.**
  The generated health probe used `wget --spider`, which issues HEAD, against an endpoint mapped for
  GET only — so every probe was answered 405 and the orchestrator saw a dead container, indefinitely.
  The probe now issues a GET, and `/health` additionally answers HEAD, so external probes and load
  balancers that use HEAD get the same answer as a browser.
- **`docker compose up` could not start the service at all.** The generated compose file selected the
  Production environment, where the API refuses to run on the default signing key, but supplied no
  key — leaving a container that crash-looped under its own restart policy. Compose now requires
  `JWT_SIGNING_KEY` and stops immediately with a message naming it, rather than starting something
  that cannot come up. A placeholder secret was rejected as the alternative: a known key in a
  generated file is worse than an absent one.
- The generated compose file no longer carries the obsolete `version:` key, which current Compose
  releases warn about.
- **`train` told the reader to promote a model it was about to promote itself.** The next steps are printed when the experiment is recorded, which is before automatic promotion runs, and the list always offered `mloop promote <exp>` — so read top to bottom the command asked for something the following lines reported as already done. The promotion step is now offered only when the command will not be taking it, which is what `--no-promote` asks for and where naming the experiment actually makes the line runnable.

- **`init` lined up its folder listing for one model name and no other.** The comment column was written into the strings, and two of the three paths carry the model's name — so `--name churn` moved every comment three characters out of line, and the default the padding was written for was one character out to begin with. The column is now computed from the widest path, which also keeps the object-detection and image-directory listings aligned.

- **The preview after a prediction showed the row that went in and not the answer that came out.** `predict` appends its answer columns to the row it was given, and the preview rendered every column of the result — so on a twenty-column dataset the table divided the terminal's width by twenty-four, elided every heading to an ellipsis, and ran each value down the page one character per line. The four columns that carried the prediction were the last four, and they were blank. The preview now keeps the appended columns unconditionally, fills the remaining width with the leading input columns so a row can still be told from the next one, and states how many columns it left out; the full row was always in the saved file and still is. A column counts as an answer when the input did not have it, so this stays correct as trainers change what they emit, and a file written without the original features loses nothing.

- **A binary model trained on `OK`/`NG` predicted correctly and then answered `1`/`0`.** ML.NET's
  binary classification takes a Boolean label, so a label written as words is converted before
  training — and nothing undid the conversion afterwards, so the class names the user wrote were
  absent from the answer. The two prediction paths did not even agree on what to put in their
  place: the CSV said `1`/`0` and the structured output (`--json`, `serve /predict`) said
  `True`/`False` for the same rows. Which value becomes the positive class is now one decision read
  from one place, by the conversion that makes it and by both paths that report it, so a prediction
  comes back in the vocabulary the model was trained on. The two orderings involved genuinely
  disagree — the conversion sorts case-insensitively while the schema's recorded value list sorts
  ordinally, which inverts a vocabulary like `a`/`B` — which is why reading the recorded list's
  first entry is not the same question and is not what happens. A model that recorded no vocabulary
  (an older experiment, or a label already Boolean in the data) still gets one answer from both
  paths, `True`/`False`. Binary probabilities are keyed by the same names, so a consumer can join a
  predicted label to its probability.

- **A multiclass prediction named its own classes in one field and numbered them in the next.**
  `predictedLabel` came back as `cat`, while the probability distribution beside it was keyed
  `class_0`/`class_1`/`class_2` — positions, whose meaning is the trainer's internal class order and
  appears nowhere in the answer. A consumer could not join the two without guessing, and the guess
  had no way to be checked. The scored model records which class each slot belongs to; that is now
  what names the keys, so the distribution reads `{"cat": …, "dog": …, "bird": …}` and every row's
  own predicted label is one of its own keys. Binary predictions were already keyed by class name,
  so the same consumer no longer meets a different rule per task type. Two annotations carry the
  vocabulary and both are read, because which one a model has depends on its label: a label written
  as words leaves per-slot names, while a label written as class ids (`0`/`1`/`2`) leaves none — only
  the training vocabulary — and reading just the first would have named the classes for one kind of
  label and silently kept positions for the other. A model carrying neither, or one whose recorded
  names do not cover its slots exactly and distinctly, keeps the positional keys it has always
  produced rather than being given invented names.

- **A schema that named a column's type the .NET way failed with a sentence about a different
  column.** A saved schema records each column's type in a small vocabulary of semantic names —
  `Numeric`, `Categorical`, `Text`, `Boolean` — and the prediction path builds a model's feature
  vector by selecting the numeric ones. A schema saying `Single` (the .NET type name) matched
  nothing, so no feature vector was built and the run died a step later on `Could not find feature
  column 'Features'`, which names neither the column at fault nor the value that was wrong. The
  failure now names them, lists the values that are recognized, and says the names are semantic
  rather than .NET types. One schema MLoop itself wrote had this defect — an object-detection
  model's bounding-box column — and it is corrected; models saved with it load exactly as before,
  since both spellings resolved to the same type on the way in.

- **`mloop predict` gave two different answers for the same input depending on `--json`.** Without
  the flag it failed (`Schema mismatch for feature column '__Features__': expected
  Vector<Single, 3>, got Vector<Single, 2>`); with it, the same file and model produced predictions
  and exited 0. The two take different paths — one infers a loader from the file, the other reads
  rows — and they disagreed about a file where a feature arrived as a different type than the one it
  was trained as. Column inference groups the columns it reads as numeric into one vector and leaves
  the rest beside it, so a numeric feature arriving as text drops out of the vector and the vector
  loses a slot; overriding the column's type, which the code already did, cannot move it back in.
  The reverse is the same defect: a feature trained as text arriving as digits is pulled into the
  vector, which then comes out one slot too wide. What the vector spans is a property of training,
  so it is now rebuilt from the saved schema rather than re-derived from the file being predicted,
  in both directions. Both paths now load the file and agree row for row. Files that already match
  are untouched.
  The same repair replaces a narrower one: label-less clustering had been putting its missing
  dimension back by re-concatenating a column in the predict path, for that one task. Rebuilding the
  range from the saved schema covers it — and covers every other task the same way — so the
  task-specific step is gone rather than left to double-count the column it restores.

### Added
- **Schema validation now reads values, not only the header.** It compared column names and never a
  field, so a column whose contents had changed type — a numeric feature arriving as `not-disclosed`
  — passed validation and the run failed later with `Schema mismatch for feature column
  '__Features__': expected Vector<Single, 3>, got Vector<Single, 2>`, a sentence that does not
  contain the name of the column that changed. The saved schema knew which column it was the whole
  time. `predict` and `evaluate` now say so first, naming the column, what it was trained as, how
  many of the sampled rows disagree and an example value. It is a warning, not a rejection: the
  loader coerces the values to the trained type and the run may still be what you want — the point
  is to know. Machine consumers receive it as a `warning` event like any other.

### Fixed
- **A path printed to the terminal was folded at the console width, inside the path.** `mloop
  promote` reported its backup location as `…/backups/exp-001-2` on one line and `0260908-064321`
  on the next; what a reader saw and copied was not a location that existed. Spectre lays every line
  out against the console width and breaks inside a token when the token has nowhere else to break —
  and the width it assumes whenever output is redirected is 80 columns, so the failure is worst
  exactly where output is captured and pasted from. Thirty-one call sites printed a path this way.
  A path (and any value a reader copies) is now written whole, at any width, while its label is
  still rendered; the value loses its colour, which is the trade: a value you have to retype is not
  decoration. Prose is untouched — a sentence reflows without harm.
- **Under `--auto-time`, a run that AutoML could not search was searched twice.** The probe phase
  exists to size the main phase; when it reports that AutoML could not run on the data at all and a
  direct pipeline stood in for it, the main phase has no more trials to buy — it takes the identical
  path, fails the identical way, and prints the identical fallback warnings a second time. Measured
  on a 50-row imbalanced binary set: four warnings for two passes, under a "Phase 2: Main training
  (130s)" line above a pass that spent ten seconds not searching. Main training is now skipped in
  that case, and the run says why instead of ending after Phase 1 with no explanation. The decision
  reads a typed signal on the trainer rather than the wording of its fallback message, so rephrasing
  a warning can no longer change what the engine does.
- **`serve`, `pipeline` and `update` exited 0 after reporting a failure.** All three had handlers
  that returned nothing, so no path through them could report anything but success — a pipeline file
  that did not exist, a pipeline run that ended `Failed`, an API assembly that could not be found, an
  API child process that crashed after starting, a self-update that did not install. Each printed a
  clear red line and then told its caller the run was clean. These are precisely the three commands
  written for a caller that reads nothing else: a scheduler, a supervisor, a provisioning script.
  All three now return an exit code, failures route to stderr rather than stdout, and the child
  API's own stderr stays stderr instead of being folded into the parent's stdout. A guard fails the
  build if a command handler is written that cannot report failure.

### Added
- **The exit-code contract is documented** (`docs/GUIDE.md` § Exit Codes). `0` means the command did
  what was asked — including outcomes that are not failures, like `evaluate` skipping a model with no
  production version. Non-zero means it failed and left a cause on stderr, and `serve`/`update` pass
  through the exit code of the process they launched. The rules were true in the code and written
  down nowhere, so a script had to discover them by experiment. Guards now assert both halves on real
  command lines: a failure exits non-zero with something on stderr, and under `--json` it still leaves
  a parseable document on stdout rather than nothing.

### Changed
- **The list of task types a project may declare is written once.** `init`'s scaffolding allowlist,
  `validate`'s config allowlist, and `train`'s `--task` help text each carried their own copy of the
  fifteen accepted values. They agreed, which is the state that makes duplication look harmless: the
  cost only appears at the next edit, and it appears asymmetrically — a task added to one and not the
  other scaffolds a project that fails its own validation, or is supported and named nowhere a user
  can find it. All three now read one list, and a guard fails the build if a fourth copy appears.
  Adding a task is one edit.
- **The changelog's comparison links stopped at `v0.6.1-alpha`.** Thirty releases were listed above
  a link block that described six, so `[Unreleased]` compared against a year-old tag and most
  headings resolved to nothing. Regenerated from the tags that actually exist; the release procedure
  now names adding the new version's link as a step, since a version's link cannot be written before
  its tag exists.

### Fixed
- **`mloop init --help` named five of the fifteen task types it accepts.** The option's description
  offered a handful as examples while the command validated against the full set, so the values a
  user could actually pass were discoverable only by guessing and reading the rejection message. Both
  `init` and `train` now list every accepted task, and the rejection message does too.
- **A deep-learning task with no runtime declaring it would have failed at native load rather than
  at the install prompt.** Which tasks need a native runtime is stated in two assemblies — the module
  that trains them and the registry that knows which runtime serves which task — with nothing
  connecting the two. They agree today; a guard now keeps them agreeing, in both directions.

### Fixed
- **`mloop evaluate --json` could not say that it had skipped.** Without a production model, evaluate
  reports that it is skipping and exits 0 — skipping is an outcome here, not a failure. The document
  it emitted, though, was every field null, which is also what an evaluation that ran and measured
  nothing looks like. The person watching the terminal was told which had happened and the consumer
  reading stdout was not. The document now carries `skipped`, naming the reason when no evaluation
  ran and `null` when one did. Human output is unchanged.

### Added
- **Published text is checked for tokens that only mean something inside the workspace it was
  written in.** This repository is public, and its changelog carried a hundred-odd work-item ids
  no reader could look up, links into a private notes tree, and absolute paths off one machine's
  disk. Two earlier passes by eye had each declared the tree clean and each missed most of it —
  the tokens look ordinary in every other context. A guard now reads every file git tracks and
  fails on an internal id, a drive-letter path in prose, a reference to the private working tree,
  or an internal cycle/sprint number; the tokens it found have been removed, and the descriptions
  that carried them now say what the class of defect was rather than pointing at a ticket. CI no
  longer skips documentation-only changes, which is what made the guard reachable at all.

- **`docs/RELEASING.md` — the release procedure, starting with a walk of the new-user path on the built binary.** `init → train → predict → train → list → promote → status` against a dataset from this repository, read as a user reads it: exit codes, whether training stayed inside the budget it printed, whether the promotion sentence is true for the situation, whether a path survives a copy from redirected output, whether stderr is empty on success. Doing this walk for the first time with the repository's own example dataset found the training hang fixed below — no test suite had. The rest of the document is what comes after the walk: suites run one project at a time, CI confirmed on the pushed commit before publishing, and how to trigger the release workflow when the version was already on `main`.
- **What a run trained is now carried in parts, not folded into one string.** `bestTrainer` was assembled by concatenation at sixteen task paths and had never been an identifier: it carries hyperparameters (`KMeans (k=3)`, `SsaForecasting (window=7, horizon=3)`, `MatrixFactorization (rank=32, iter=20)`), fallback notes (`SdcaLogisticRegression [manual fallback: AutoML AUC failure]`, `… [metric fallback: AreaUnderRocCurve→F1Score]`), or the whole assembled pipeline (`ReplaceMissingValues=>FeaturizeText=>Concatenate=>LightGbmRegression`) — a format never specified, differing per path, that a downstream consumer was parsing because it stamps the trainer into provenance. The parts exist at the moment the string is built, so they are what a run now carries: `trainer` (`name`, `params`, `fallbackReason`) appears beside `bestTrainer` in the `result` event, in `metadata.json`, and — where it matters most — on every row of `trials.ndjson` and `leaderboard.json`. A clustering leaderboard reads `KMeans (k=2)` … `KMeans (k=10)`, which as strings look like nine different trainers when they are one trainer at nine settings, and comparing a trainer across its settings is what a leaderboard is *for*. **Nothing a user or a stored experiment sees changes**: `bestTrainer` and `trainerName` are now derived from the parts by one composition, deliberately designed to reproduce every string the sixteen sites produced, with each of those seven shapes pinned character-for-character by test. Absent parts are omitted rather than blanked, matching the `phase` event's rule. The rendering itself is never serialized — writing it beside its own parts is how a display form and its parts drift apart.
- **`mloop list --trials <experiment-id>` shows the trial leaderboard a search produced.** Every AutoML search (and hand-rolled sweeps like clustering's K) has written `leaderboard.json` — trials ranked by the metric they were searched on — since 0.30.0, with no CLI surface to see it; a consumer had to read the file directly. Renders a ranked table (trainer, metric, runtime) and honors `--json` for the raw ranked data. Direction-aware: a `lower_is_better` metric like `davies_bouldin_index` ranks ascending, `higher_is_better` descending, matching the same `MetricDirection` authority the promotion gate uses — a clustering leaderboard now reads `KMeans (k=3)` before `KMeans (k=2)` when the former scores better, not just whichever ran first.
- **`mloop evaluate --json`.** `train` and `predict` have had `--json` since 0.30.0; `evaluate` — the third command that produces a result worth consuming programmatically — did not. Emits `{ model, experimentId, testDataFile, trainingMetrics, testMetrics, possibleOverfitting }` to stdout; all narration (the progress spinner, the schema-validation line, the human table) routes to stderr instead, the same reassignment `predict --json` already established for keeping stdout pure JSON.
- **`mloop validate --json`.** Emits `{ valid, errors: [{path, message}], warnings: [...] }` — the same findings the human report renders, collected once and either printed or serialized rather than computed twice. Exit code is unchanged (`1` on any error, `0` otherwise); a CI pipeline can now consume the structured reason instead of parsing the table.
- **`mloop status --json`.** Emits `{ projectRoot, models: [{modelName, totalExperiments, completedExperiments, hasProduction, productionExperimentId, bestMetric, lastPredictionAt}], dataFiles, summary }` — `dataFiles` is `null` unless `--verbose` is also passed, matching what the human report shows. `bestMetric` picks the same direction-aware best experiment the human table already displayed (a `davies_bouldin_index` clustering run isn't reported as "best" for scoring highest). All narration routes to stderr, same as `evaluate`/`validate --json`.
- **`mloop runtime list --json`.** Emits `{ runtimes: [{id, displayName, installed, sizeBytes, approximateSizeMB, requiredByTasks}] }` — `sizeBytes` is the actual on-disk size once installed, `null` otherwise (only `approximateSizeMB` is known before download).
- **`mloop prep run --json`.** Emits `{ model, dryRun, input, output, steps, errors, rowsBefore, rowsAfter }` — `steps` is the model's own `mloop.yaml` prep list serialized as-is (no separate view model to drift from it), `errors` covers every failure exit (unknown model, missing input file, step validation) with one shape, and `output`/`rowsBefore`/`rowsAfter` are omitted on a dry run since no file was written.
- **`mloop info --json`.** Emits `{ dataFile, labelColumn, labelSource, analyze, fileInfo, columns, labelDistribution, profile, analysis }` — `columns` reports the same per-column type/purpose classification the human table renders, as plain values (e.g. `"Numeric Feature"`); the human table's coloring is applied at render time from that same value rather than baked into it. `profile` is the always-on dataset profile, and `analysis` is the full `--analyze` deep-analysis result serialized as-is, present only when `--analyze` was passed.

### Fixed

- **A `--json` command could report success and hand back output that does not parse.** `mloop info --json` and every `mloop analyze … --json` sub-command began their stdout with `[Info] Removed index column(s): Unnamed: 0` whenever the data carried a column the loader drops, then printed the document after it and exited 0 — so a consumer's parse failed on a command that said it had succeeded. Two independent causes, both of which the earlier `--json` audit was structurally unable to see. First, `MLoop.Core` defaulted its diagnostic sink to `Console.WriteLine`: that is not the console a command's scope replaces, so the line went underneath the host's channel straight onto the stream reserved for the document. Core now writes nowhere without a sink — the host injects one and decides where these lines land — and the CLI's sink goes through its ambient console, so the scope a `--json` command installs governs Core's narration exactly as it governs the CLI's own. Second, `analyze` opened no output scope at all, for a flag all five of its sub-commands declare; the scope is now a property of running an analysis rather than something each handler remembers, so a sixth sub-command cannot ship without it. Human output is unchanged — the line still appears, on the stream a human reads. Three guards, each with its negative control verified: source-scanning (Core reaches for the process console again), fixture (a call site stops injecting the sink, and the message silently vanishes), and command-tree (a `--json` command loses its scope).
- **`mloop train` could run for minutes past its budget on a small dataset, and nothing could stop it.** On the repository's own `examples/customer-churn` data — 50 rows, twelve text columns — AutoML's internal AUC computation fails (the imbalance is such that a fold has no positive), the runner falls back to its manual SDCA pipeline, and that pipeline had no cache checkpoint between featurization and the trainer. ML.NET evaluates a pipeline lazily and SDCA makes many passes over its input, so every pass re-ran the whole text-featurization chain from the source rows: a 29-second probe sat in `SdcaTrainerBase.TrainCore` for five and a half minutes, then the main phase started the same fallback again. No time budget applies to the fallback, and the CLI passes no cancellation, so the only way out was to kill the process. The featurized rows are now cached once before the trainer, which is what ML.NET documents for every iterative trainer and is exactly the case the fallback exists for — small data that fits in memory. Measured on the same example: the whole `train` in 24 seconds, budget honoured, a calibrated model promoted. Pinned by counting how often training opens a cursor on the source data (37 with the checkpoint; the uncached fit did not finish in ten minutes), a bound that measures the code and not the machine.
- **A diagnostic that named a command to run folded that command across two lines.** `Error: No completed experiments found for model 'default'. Run 'mloop train --name default' first.` is longer than the 80 columns Spectre assumes when stderr is not a terminal, and it folds at the last space before the limit — inside the quoted command, so a user who copies the remedy from a log or a captured stream gets a broken one. Nothing written to the error console is a table or a panel that needs a width to lay out, so it now gets one no line reaches; a real terminal still wraps visually at its own edge, the text itself stays one line.
- **`mloop status` reported a `300s` time limit that neither the configuration nor training used.** The generated `mloop.yaml` leaves the budget unset so that training auto-estimates it from the data, and `train` says so (`auto (estimated from data size)`); `status` rendered the legacy default in its place. It now reads `auto`.
- **The text-featurization notice carried its icon twice** (`ℹ️  ℹ️  [Info] Text column(s): …`): the message added one and the logger added another. The logger owns the decoration.
- **One run reported its trial count three ways, and one of them disagreed.** In a run where AutoML failed and the manual SDCA fallback took over, `train --json` emitted one `trial` event and then summarised the window as `phase(complete)` with `trials: 0`, writing no `trials.ndjson` at all — so a consumer drawing trial nodes under a phase drew one node beneath a "0 trials" heading, and reported it. The cause was two counters for one fact, filled by different code: `complete.trials` read `AutoMLResult.Trials` while the events came from the progress channel. It was not limited to the fallback: of the **twelve** paths that report a trial, only three filled `Trials`, so every non-tabular task and all four reporting deep-learning handlers had the same disagreement. Worse, the leaderboard those paths *should* have kept was being discarded — clustering searches over K, ranking over trainers, time-series anomaly over detectors, and all three were classified as "single pipeline, no search" when the trial history landed. `trials` now means **the trials this run completed and reported**, with no per-task exemption: a reported trial always has a record, so the event count, the summary and the file count the same things by construction, and a zero-row leaderboard can no longer arise (a path that reports nothing records nothing — object detection and question answering measure no metric and so still write no files). Where the two productions cannot be merged — AutoML's `RunDetails` carries each trial's full metric set and its own runtime, which the live stream never sees — the rule that decides membership is single-sourced instead. Measured on the reported fixture: `trial n=1` with `complete.trials: 1` and a matching one-row `trials.ndjson`; and on a 240-row clustering run, nine trial events, `complete.trials: 9`, nine `trials.ndjson` rows, and a `leaderboard.json` ranked lower-is-better with `KMeans (k=3)` first on data built from three clusters — a nine-candidate leaderboard that used to be thrown away in full.
- **Warnings that said they were wired were not.** Three sources reached the terminal and never the event stream, so a `--json` consumer heard less than a human watching the same run. `AutoMLRunner` built its own console logger, which made it structurally impossible for any of its six warnings to reach the CLI's warning seam — including the entire AUC-fallback chain, so a run that fell back to the manual pipeline never said so as an event. `TrainCommandLogger.Warning` rendered straight to the ambient console, taking with it `LabelValueHandler`'s `Dropped N/M rows with missing labels` — a source listed as wired, and the one a downstream consumer specifically wanted for provenance. Two doc comments meanwhile asserted wiring that did not exist ("the one place Core warnings surface in the CLI", on a logger the runner never received; "Error/Warning go to stderr", on a warning that went to stdout). The runner now takes an injectable warning channel — only the warning channel, since info and debug are narration that machine mode discards by design and so have nowhere to arrive — and the command logger reports through the seam. Also new: **which columns featurization dropped, and why**, as a warning event (`Excluded from features (Constant): note`), raised from the structured exclusion decision rather than scraped out of the removal chain's prose, so a consumer no longer has to re-derive the post-exclusion schema to know what was trained on. And a classification run whose accuracy does not beat always predicting the most common class now says so even when the promotion gate does not stop it — the gate's `max(1/N, majority share)` floor only applies when accuracy is the metric being judged, so a run optimizing `f1_score` could promote with a meaningless accuracy figure. Measured on one 200-row run with three missing labels, two positives and a constant column: seven warning events, exit 0, stderr empty.
- **A summary line's value moved to the next line and read as missing.** `> Best Trainer: ` plus an assembled pipeline name is 84 characters against the 80 columns Spectre assumes when stdout is redirected, and the name is one unbreakable token, so the only wrap point was after the label — leaving it alone on its line. A downstream consumer reported it as a missing value; it never was, the name was on the line below. The summary now names the trainer that won (`LightGbmRegression`) rather than the pipeline that produced it, which is what a summary line should say; the assembled name is still carried in full by `--json`, `metadata.json` and `mloop list`.
- **The promotion gate measured classifiers against random guessing, which on imbalanced data is no opponent at all.** The floor for `accuracy` was `1/N` — the score of a coin flip — so a binary label that is 99.2% one class still only had to clear **0.5**. A model scoring 0.986 promoted cleanly despite being *worse than answering with the most common class every time*, and `IsClassificationDegenerateModel` did not catch it either: that check only fires on total collapse (`f1 ≈ 0`, or `negative_recall ≈ 0`), so a model that gets the minority right occasionally while still losing to a constant passed between the two checks. Reported downstream after it recurred across a real catalogue, where the consuming app had begun computing the baseline in its own display layer to compensate. The gate now compares against the stronger of the two trivial models, `max(1/N, majority-class share)`. That share was not recorded anywhere, so it is now measured during schema capture — the pass that already streams the whole file to collect categorical values counts occurrences instead of collecting a set, making it free — and stored as `MajorityClassRatio` on the label column. An experiment trained before this, or one with a numeric label, carries null and keeps the old `1/N` floor: null means "not measured", never zero. The change is deliberately confined to `accuracy`/`micro_accuracy`, because those are the two metrics a majority-class predictor actually scores; the **macro** metrics keep `1/N` and that is correct for them — always predicting one class yields recall 1 on that class and 0 on the others, so its macro accuracy is exactly `1/N` no matter how skewed the data is, and raising that floor would reject models that genuinely beat the trivial one. Blocking also explains itself now: the old advice was a flat "Model performance is near-random", which is the wrong diagnosis for a model far above chance that simply lost to a constant, and it was written to stdout where a `--json` consumer never saw it. Measured on a 500-row fixture with 4 minority rows: `majorityClassRatio: 0.992` in the schema, accuracy 0.990, and a warning event reading "below minimum threshold (0.9920) … always predicting the most common class scores 99.2% here" — with stderr still empty and exit 0.
- **A failure's guidance never reached the consumers that needed it most.** `ErrorConsole` documents that a tip is "part of the cause a machine consumer persists" — and then `Tip` wrote to stderr and returned, while only `Error` reported into the event stream. So every `--json` consumer was told *what* broke and never *what to do about it*, which is the half that resolves the failure. Sixteen call sites were affected, and eleven more had the guidance on **stdout** entirely (`AnsiConsole.MarkupLine("Run mloop init…")` after an `ErrorConsole.Error`), which also broke the other direction: a command could exit non-zero with its remedy sitting in the stream reserved for results. Fixed at the sink rather than call site by call site: `ErrorConsole.Error(cause, tip)` writes both lines to stderr and reports them as a **single** event, keeping "one failure ⇒ one error event" intact. The standalone `Tip` remains for guidance that stands on its own, now documented as terminal-only so the trap is visible where it is set. Every adjacent `Error`+`Tip` pair moved to the new shape; no call site writes a bare tip any more. Measured, running `mloop logs` outside a project: exit 1, **stdout empty**, stderr carrying both the cause and the remedy — previously the remedy was the one line on stdout.
- **Eleven commands each carried their own copy of "you are not in a project", and the copies had already drifted.** `ProjectDiscovery` throws with "Run 'mloop init' to create a new project, **or navigate to an existing project directory**"; the eleven commands that catch that exception printed only the first half, so the answer a user got depended on which command they happened to run. The wording is now stated once (`ProjectDiscovery.NotInsideProjectCause` / `NotInsideProjectGuidance`) and consumed by all twelve sites.
- **Smaller message defects of the same family.** `mloop runtime remove` rejected an unknown runtime without saying which ids exist, while `runtime install` — the sibling in the same file — listed them; both now share one rejection. The JWT key-length errors in `MLoop.API` and `mloop token` stated the constraint without naming the setting to change, unlike their neighbours; `mloop token` additionally rendered that error through `AnsiConsole`, putting a diagnostic on the stdout that `mloop token -q` reserves for the token itself and leaving stderr empty on a non-zero exit. `Model 'X' already exists.` now names both ways forward, matching the sibling rejection directly above it. And the label-not-found error folded its "Available columns:" line — the part that makes the failure fixable, and which the thrown exception has always carried — into the cause instead of an aside on stdout.
- **`mloop detect` promised control limits and shipped a band that cannot be one.** The command emitted SR-CNN's `UpperBound`/`LowerBound` under an "SPC bounds" heading, and on a 300-point sensor series **288 of 300 normal points plotted outside their own band** — charting normal operation as a wall of violations. The band was not miscalibrated; it was measuring the wrong quantity. Upstream builds it as `expected ± unit * factor(sensitivity)`, where `CalculateBoundaryUnit` derives `unit` from the series' level and trend, not its spread. Measured on one fixture and two variants of it: multiplying the noise by five left the median band width at 0.0151 → 0.0155 (**unchanged**), while shifting the level by +1000 with the spread held fixed widened it 0.0151 → 0.6151 (**~41x**). No `--sensitivity` value fixes that — the sweep only rescales a band blind to dispersion, and the settings where it *looks* right on a given file (80–90 here) are an accident of that file's level and spread happening to share a magnitude. The band also never decided anything: upstream uses it only to *clear* an anomaly flag the spectral-residual score already raised, so `IsAnomaly ⇒ outside` holds by construction and the converse does not — which is why 96% outside was never a detection defect. Both facts are now stated by the output rather than hidden by it. Each point carries two bands: `MarginLower/MarginUpper`, the detection gate that explains the verdict, and `ControlLower/ControlUpper`, real Shewhart limits at `expected ± 3σ̂`, with `σ̂` the robust dispersion (MAD × 1.4826) of the residuals with the flagged points excluded so a spike cannot inflate the band meant to exclude it. `ResidualSigma` is emitted alongside. On the same three fixtures the control band now scales exactly with the spread (σ̂ 0.2188 → 1.0938 at 5x noise), is invariant to the level, and holds **296 of 296 normal points inside** while placing exactly the four injected spikes outside. Control limits are computed in MLoop because ML.NET exposes no such surface to defer to. **Breaking for consumers of `--json` and `--output`**: the `upperBound`/`lowerBound` fields are replaced by the two named pairs above.
- **`mloop validate` crashed while listing the configuration problems it exists to report.** A finding's path and message are data, and both routinely contain square brackets — an indexed path reads `models.default.prep[0]`, and a note carries a literal `[info] ` prefix — but both were interpolated straight into a Spectre markup string, which parses brackets as style tags. The result was `Unbalanced markup stack. Did you forget to close a tag?` in place of the error list, in **human mode as well as `--json`**, on the most ordinary failure the command has: a config with an unknown prep step. `prep run` had the identical defect in its step-validation report. Both now escape the data at the display boundary. This also restored the `--json` payload on those paths: the crash happened before the emitter was reached, so `validate --json` and `prep run --json` had been exiting non-zero with an empty stdout.
- **A `--json` command could exit without ever emitting a document, and the exits where it happened were not reachable by fixing them one at a time.** `predict --json` had twelve error exits — "no production model", an unreadable data file, a schema it cannot use — each of which reported to stderr and returned, leaving stdout empty; `JSON.parse("")` fails exactly as prose does. The "you are not inside a project" exit is worse still: it belongs to shared resolution code, so no command owns the place a guard would go. Both are now covered by a scope a structured-output command opens once, which also takes over routing narration to stderr (a block that had been copied verbatim into thirteen places). The scope is a *guarantee*, not an interception: it asks at the end whether stdout received anything, and only then emits the failure that was reported. That ordering matters — a command like `info` reports the cause first and emits its own richer document second, and an intercepting sink would have written the poorer one first and left two documents on stdout. Deliberately narrow: an exit that reports no cause at all is left alone rather than given a fabricated one. `evaluate --json` separately gained the payload it never emitted when there was no production model to evaluate, with the same keys as the evaluated case and nothing measured.
- **`compare` accepted `--json`, described it as machine-readable, and then rendered the same table anyway.** The local-state path took the flag as a parameter and never read it, so `compare exp-001 exp-002 --json` returned a box-drawing comparison table on stdout — unparseable from the first byte — while the `--metrics-file` path had honored `--json` all along. It now emits the ranking decision (`metric`, `direction`, `directionSource`, `best`, `tie`, `ranking`, `excluded`) under **the same keys, computed by the same function**, as the `--metrics-file` output, so a consumer reads either without branching on which mode produced it; local state adds enrichment (`experiments[]` with task, status, timestamp, config, every metric, and the production pointer) rather than a second vocabulary for the same decision. An experiment ID that does not resolve is reported as an `excluded` entry with `reason: "not-found"` instead of a warning line on stdout, and the two states the human path stops at — nothing to compare, only one experiment — are reported as data (empty ranking with a null winner; a ranking of one) rather than prose, with exit codes unchanged. Human output is byte-identical.
- **Three `--json` commands exited on failure with nothing on stdout at all.** An error return is still an exit point, and `JSON.parse("")` fails exactly as `JSON.parse("Error: ...")` does — so "non-zero exit plus a sentence on stderr" is not a machine contract. `list --trials` (unknown experiment, and an experiment whose task ran no search so has no leaderboard) and `compare` (no model name given, and its top-level handler) now emit `{"error": "..."}` alongside the unchanged stderr diagnostic. The payload shape existed in three commands as a hand-written one-liner apiece; it is now named once so it cannot drift per command, and the error text and its tip travel together — a tip that resolves the failure is the half that a consumer receiving only the cause is missing.
- **Four commands answered `--json` with prose instead of a payload whenever there was nothing to report, and a fifth put its progress line on stdout ahead of the JSON.** `logs`, `feedback list`, `feedback metrics`, and `sample stats` each took an early return on the empty case — no logs, no feedback, no predictions yet — that printed a human hint (`No prediction logs found.` …) and never reached the `--json` branch at all, so a consumer parsing stdout got a parse error on the most ordinary state a fresh project has. They now emit the same payload shape as any other run, with the counts at zero and the collections empty; the human hint still prints when `--json` is not passed. `trigger check --json` separately wrote `Evaluating triggers for …` to stdout before its JSON, which made the document unparseable from the first byte — that narration now goes to stderr, the same routing the other `--json` commands use. Found by exercising each command's empty state through the real command tree, which is now covered by tests.
- **`mloop info` on an empty file reported the failure and then exited 0.** Every other input-rejection path in `info` (missing file, missing DataLens dependency for `--analyze`) reports the problem and exits `1`; the empty-file check printed "File is empty" and returned success anyway, so a script checking the exit code alone saw no failure.
- **`prep run` crashed instead of showing the pipeline whenever a step's column list (or the "no prep steps" example text) reached the terminal.** The steps table and one hint line embedded raw text like `columns: [pH, Temp]` in a Spectre markup string; unescaped square brackets are parsed as a style tag, so the CLI failed with `Could not find color or style 'pH, Temp'` instead of doing what `prep run --dry-run` exists to do — preview the pipeline. Reproducible on the simplest cases: any prep step with a `columns:` list (even a single column), and running `prep run` on a model with no `prep` section at all (the guidance text hit the same bug). Never caught before because the only existing coverage unit-tested the string-building helper directly, without ever rendering it through Spectre.
- **A missing file was named without saying where the CLI looked for it.** `analyze`, `info`, `prep run`, `predict`, `evaluate`, and `train --data` each reported "File/Data not found: {path}" with the resolved absolute path and nothing else — leaving a relative-path typo to guess whether that path was relative to the project, the shell's current directory, or something else. Every one of these resolves an explicit relative path by joining it against the project root before checking existence (`sample create --from` is the sole exception, resolving against the current directory instead) — now stated as a `Tip:` line alongside the error, so a user who passed a wrong-but-plausible relative path is told which base was actually used rather than left to reason about it from the absolute path alone.
- **Seven call sites across four commands had guidance that reached the terminal but not the machine channel.** `compare`, `sample create` (three call sites), `new hook` (two call sites), and `feedback add` each followed `ErrorConsole.Error(...)` with a plain `AnsiConsole.MarkupLine(...)` carrying the actual remedy — the same stdout-only leak `ErrorConsole.Error(cause, tip)` was built to close in 0.30.0, just reached through a call the earlier audit didn't search for (a raw markup line rather than a standalone `ErrorConsole.Tip`). A `--json` consumer saw the cause and never the fix. All seven now report through the combined overload, so the remedy is part of the same error event. `train --data` merging multiple files also gained two guidance lines it never had: a schema mismatch between files now lists which columns differ per file (the data already existed on the validation result and simply wasn't shown), and a merge or label-cleaning failure now says what to check next instead of stopping at the raw error.
- **`init`'s model-name rejection bypassed the stderr contract entirely, and named a rule the name could already be failing for a different reason.** Invalid task type used `ErrorConsole.Error` two lines above it; invalid model name instead wrote straight to `AnsiConsole` — stdout, not stderr, and never reported to the `--json` event stream, so a machine consumer saw no failure at all rather than an incomplete one. The message also named only the length/character rule, so a name rejected as reserved (`staging`, `production`, `temp`, `cache`, `index`, `registry`) was told a rule it already satisfied. Both fixed together: routed through `ErrorConsole.Error`, and the tip now names all three rules. `init`'s invalid-characters rejection also gained the specific characters found, rather than stating only that some existed.
- **Every command's shared top-level error handler dropped its own Suggestions block off the machine channel, and the dedicated training-failure path reported nothing to it at all.** `ErrorSuggestions.DisplayError` — what every command's outermost `catch` funnels through — called `MachineOutputScope.ReportError` with only `ex.Message`, before the Suggestions block a few lines below was even computed; a `--json` consumer got the cause and none of what resolves it, at the scale of the shared handler rather than one call site. `DisplayTrainingError` had no such call anywhere in it: a `train --json` failure reaching this path reported *no* error event at all. It also turned out to be unreachable — its own 0.28.0 changelog entry describes it as already wired into every top-level catch, but `train`'s actual `catch (Exception ex)` called the generic `DisplayError` instead, so the richer training diagnostic (model name in the heading, `mloop analyze`/`mloop status` hints) was built, tested, and never used. Both functions now report cause, inner exception, and suggestions as one combined event, and `train`'s top-level catch calls `DisplayTrainingError`, restoring the behavior its changelog entry already claimed.
- **The promotion gate's quality floor let a model that scored exactly at the floor through as if it had cleared it.** `R² > 0`, `AUC > 0.5`, and every other quality-gate threshold mean "must be better than a named trivial baseline" (mean-prediction, random guessing, the majority-class predictor) — but the comparison was a strict `<`, so a model scoring *exactly* the floor (`r_squared: 0.0`, `auc: 0.5`, …) sat exactly on the trivial baseline and was not blocked. Reported as `R² == 0.0` on a near-empty or degenerate test split — where the model has, by construction, learned nothing more than the trivial baseline it should have to beat. Changed to `<=`, uniformly across every metric this floor applies to (accuracy, F1, macro variants, R², AUC): equal to the floor is not better than the floor.
- **`docs/GUIDE.md` had seven examples the CLI would reject outright** (an earlier pass fixed 6 sites in README and 12 in this file in 0.30.0 — these seven were either missed then or drifted back since): `evaluate`/`predict` examples passed a `model.zip` path as a bare positional argument where those commands take an experiment ID or `--model <path>`; `promote --to staging` and `validate --type hooks`/`--type metrics` documented options neither command has ever had; one `train` example repeated the original defect itself, a positional label the CLI has never accepted. Each fix is verified against the CLI's real argument grammar, not just re-read. New: a test (`ReadmeCommandContractTests`) parses every concrete example in README.md and `docs/GUIDE.md` against that same grammar (`Program.BuildRootCommand`, the tree `Main` actually runs) on every build — the mechanical check the original issue's resolution asked for instead of relying on the next human reader to notice.

- **A command line that failed to parse wrote its usage text to stdout, and a caller asking for `--json` got that prose instead of a document.** An unrecognized option or command never enters a command's action, so none of the machinery that keeps stdout machine-readable is ever constructed — this was the last exit where `--json` could not be relied on. Usage and the parser's own messages now go to stderr, where diagnostics belong, leaving stdout carrying only what was asked for; when `--json` was requested, stdout receives `{"error": "..."}` naming every cause the parser found, not just the first. Explicitly requested help (`--help`, `--version`) is unaffected and stays on stdout: output asked for by name is the answer, not a diagnostic. Running `mloop` with no arguments is a parse failure, so its usage block moved to stderr as well — the banner and the exit code are unchanged.

- **A mistyped option was absorbed as a positional value, and the command then reported confidently about the wrong thing.** `promote --lastest` answered "Experiment '--lastest' not found" and `predict --jsn` answered "No production model found" — both non-zero, both naming a subject that was not the problem, sending the reader to look at their models over a typo in front of them. Any command with a positional argument accepted an unrecognized `--` token as that argument's value. The token stream is now checked once, after parsing, rather than by constraining fifteen arguments individually: an unrecognized `--` token bound as a value is reported as what it is, with the command's own `--help` as the next step. A single dash is untouched — it remains a value by convention, and one option already reads it as standard input — and everything after a bare `--` is a value by definition, which is the escape hatch for a value that really does begin with two dashes.

- **Schema validation claimed to check something it could not reach, and the check it would have run was wrong.** When an experiment records no input schema, validation fell back to comparing the prediction data against the model artifact's own schema. That path was unreachable — training records the schema unconditionally, and models are saved without one, so the fallback always returned early — and had it been reached it would have reported nonsense: the artifact's schema describes a featurized view where every feature column is folded into a single vector, so present columns read as missing, and it demands a label column that prediction data is not supposed to carry. Removed, leaving the recorded schema as the single authority for what a model was trained on; an experiment without one now says validation was skipped and why, instead of implying it passed. `SchemaValidator.ValidateAsync` no longer takes a model path, since it never read it.

- **The exit-code contract was never written down.** Every command returns `0` or `1`, and one case is easy to read as a bug without the reason: `evaluate` with no production model reports the skip, emits its usual document with nothing measured, and exits `0`, because having nothing to evaluate is an outcome rather than a failure — a caller tells the two apart by `experimentId` being `null`. README now states this alongside the stdout/stderr split and the `--` escape hatch, so a script author has the whole contract in one place. The doc-example check that keeps those snippets honest was widened to allow them: it now understands shell redirection, and lets an example document a failure instead of only ever showing the happy path.

- **Eight commands were absent from every user-facing document.** `status`, `logs`, `feedback`, `sample`, `trigger`, `token`, `preprocess` and `new` all shipped, several of them with the machine-readable output this release advertises, and a reader had no way to learn they exist. README now carries the full command list, pinned to the command tree by a test — a hand-kept list is what drifted in the first place.

- **Every number MLoop printed changed shape with the machine's locale.** The messages are English prose, but the figures inside them — an accuracy, a majority share, a row percentage, a duration — were formatted in whatever culture the host started in. On a machine set to a comma-decimal locale the same run reads `Accuracy 0,9750 does not beat always predicting the most common class (97,5 % of rows)`: English sentence, another locale's separators, and a percentage that grew a space. The same figures travel inside `--json` message fields, so a consumer parsing them got a different string depending on where the CLI happened to run — and a comparison of two runs on two machines showed differences that were not there. The formatting culture is now pinned once, at the entry point of both the CLI and the API server, to a single declared authority rather than to the host: the invariant culture, with percentages rendered the way English prose writes them (`97.5%`, not invariant's `97.5 %`) so that what users have been reading is exactly preserved. Output on an en-US or ko-KR machine is byte-identical to before; a comma-decimal machine now agrees with it instead of diverging. The test suites pin the same culture, so they assert what a user actually gets — previously they asserted the developer's locale, which is why a suite could be green on every developer machine and red on a runner.
- **`mloop serve` told the wrong thing to anyone not on Windows, and named a solution file that does not exist.** When the API assembly cannot be found, the guidance offered a `set VAR=...` command with a Windows drive-letter path — in a tool that runs on Linux and macOS — and then suggested building a solution file under a path the repository has not had. Both replaced with platform-neutral guidance and the solution file that is actually there.

- **A project's compiled scripts were cached wherever the shell happened to be, not in the project.** `.mloop/scripts/` is compiled once and cached as DLLs so later runs skip Roslyn — but the cache path was left relative, and the CLI never changes its working directory: it resolves the project root and passes it around. So `mloop train` run from a subdirectory found the scripts correctly (project root) and wrote their compiled output to `<that subdirectory>/.mloop/.cache/scripts` — a stray directory left in the user's tree, and a cache that missed on the next run from anywhere else, recompiling every script each time. Every one of the four call sites already held the project root and dropped it on the way to the loader. The path is now stated once, as `ScriptLoader.CacheDirectoryFor(projectRoot)`, and all four pass the root they have; a caller with no project root still gets the previous behaviour, now spelled out as the current directory rather than implied by a relative path.

- **The two environment variables MLoop's own generated Dockerfile sets were read by nothing.** `mloop docker` writes `ENV MLOOP_PROJECT_ROOT=/app` and `ENV MLOOP_MODEL_NAME=<model>` into the image, its compose file repeats the second, and `mloop serve` sets the first before starting the API — and no code anywhere read either one. The images worked by coincidence: the project root because the generated `WORKDIR` happened to be where the project was copied, so walking up from the working directory landed on it anyway, and the model because it happened to be named `default`. An image built for a differently-named model served `default` regardless, and moving the entry point or the working directory would have broken the first silently. Both are now read where the answer is decided, once each: an explicitly configured project root takes precedence over walking up from the working directory — which is what a server or a container has instead of a meaningful current directory — and a value naming something that is not a project fails saying so, and naming the variable, rather than falling back to whatever directory the process started in. It applies to every `mloop` command, not only the server: exporting it in a shell pins that shell's commands to the named project. `MLOOP_MODEL_NAME` supplies the model when a command does not name one; an explicit name still wins.
- **The API server started fine without a project and failed on the first request that needed one.** Six service registrations and three endpoints each resolved the project root for themselves, and five of those wrote `FindRoot() ?? Directory.GetCurrentDirectory()` — a fallback that could never run, since `FindRoot` throws rather than returning null. So there was no fallback: outside a project the server started cleanly and then answered a 500, from whichever endpoint first touched a service that needed the root, with the cause buried in a stack trace. The root is one fact for the life of the process, so what is registered is now the answer rather than the question: it is resolved once, before the first request, and logged. A deployment that cannot find its project says so while an operator is still watching the log, in the same wording the CLI uses — and nine repeated walks up the filesystem go with it.

- **The reason given for a promotion described a comparison that had not happened.** A project's very first training has no production model to beat, and the line printed under `Model promoted to production!` said `Better accuracy than current production model` regardless — among the first things a new user is shown, one command into their first project, and untrue for exactly that run. The presenter already received the production model, or its absence, and did not look at it. A first promotion now says so; a replacement names the experiment it displaced and shows both figures (`Better accuracy than exp-004: 0.7100 -> 0.8500`), so the claim can be checked rather than taken — the same rule the quality-gate messages already follow. Where the displaced model recorded no value for the metric, the experiment is still named and no numbers are invented.

- **The path to the model just trained was folded in half.** `Model saved to:` printed the absolute path, and an absolute path plus that label is longer than the 80 columns Spectre assumes when stdout is redirected — which is what a script, a CI log, or a piped terminal gets. There is no space to break at inside a path, so the fold landed mid-token and put `model.zip` on a line of its own: a user copying the value out gets a path that does not exist, with nothing to indicate the line continued. It now shows the path from the models directory down (`models/default/staging/exp-001/model.zip`) — the part that identifies the artifact, in the same vocabulary every command that takes an experiment already uses, and short enough to fit. A path that does not run through the project's layout is shown whole rather than guessed at, and the value is escaped, so a project living under a directory with a bracket in its name no longer breaks the summary the way `validate` and `prep run` used to break their own reports.

### Security

- **A central version pin is no longer mistaken for a way to ship a security floor.** Three separate advisories have now been answered by raising a `PackageVersion` in `Directory.Packages.props`, and twice that fixed only this repository's own restore: central package management governs restore here and is not part of the dependency graph a project hands to whoever references it, so a project-referencing consumer silently re-inherited the version the pin excluded. The rule was already written down for the one package it was first learned on, which is why the next package that needed it did not inherit the lesson. It is now enforced: every entry marked with a `Security:` comment must also be a direct dependency of a library under `src/`, or else be removed in favour of advancing the dependency whose own manifest carries the floor. A pin written for build coherence rather than for an advisory carries no such marker and is unaffected. `docs/EMBEDDING.md` states the mechanism in general terms rather than as a fact about one package.

- **The explicit `System.Security.Cryptography.Xml` override is gone — the floor it enforced is now carried by the dependency that needed it.** 0.30.0 shipped an interim `Directory.Packages.props` pin at 10.0.10 to clear four High advisories reaching MLoop transitively through `FilePrepper` → `EPPlus` (GHSA-cvvh-rhrc-wg4q, GHSA-g8r8-53c2-pm3f, GHSA-23rf-6693-g89p, GHSA-8q5v-6pqq-x66h against 10.0.7), because FilePrepper's own manifest at the time didn't carry the fix. FilePrepper 0.7.4 now declares that dependency directly at 10.0.10+, so the pin duplicated a floor the dependency already guarantees. Bumped `FilePrepper` 0.7.3→0.7.4 and `DataLens` 0.13.3→0.13.5 (both already published, MLoop had not caught up), removed the now-redundant override, and confirmed the resolved graph still lands `System.Security.Cryptography.Xml` at 10.0.10 with `dotnet list package --vulnerable --include-transitive` reporting zero vulnerable packages across all 15 projects in the solution.

## [0.30.0] - 2026-07-21

### Added
- **`mloop train --json` streams the run as newline-delimited JSON.** Every other long-running command already had `--json` (`analyze`, `compare`, `predict`, `list`, `logs`, `promote`); the one that takes minutes and most needs watching did not, so a consumer running mloop as a subprocess could show nothing between "started" and "finished". Measured on a 20-second run captured to a file: the rich output gave **one** line for the whole training (`Training model…: 0%`), while `--json` gave **nine trial events plus a result event**, each flushed as it happened. Events are `phase` (training-window boundaries), `trial`, `warning`, `result` and `error`. Phases share one vocabulary across budgeting modes, so a consumer never branches on how the run was scheduled: auto-time emits `probe` → `main` (or `converged`), a fixed `--time N` run emits `main` directly with its budget, and every successful run closes the stream of phases with `complete` (trial count as persisted in `trials.ndjson`, elapsed time) before the post-training steps — save, evaluate, promote — run. Fixed-budget runs originally emitted no phase at all, which a downstream consumer measured as "62 seconds of complete silence" in their tree UI; now both of their execution modes produce the same node structure. A phase event carries only the facts that boundary has — a fixed-budget run has no `probeTimeSec`, nothing has a `metric` before training starts — and omits the rest rather than zero-filling, so an absent value is never confusable with a measured zero. Warnings initially had no common seam the way failures have the stderr sink — they were raised from scattered render and log calls across three assemblies, all discarded in `--json` mode, so a machine consumer saw *fewer* warnings than a human at the terminal. One seam now exists (`WarningConsole`, hooked by the same scope that owns the stream), and the known sources report through it: data-quality findings (class imbalance, starved classes), the missing-label drop notice, the promotion quality gate blocking a model, a post-train hook abort, and Core's logger warnings including the undefined-metric sanitizer. Measured on an imbalanced fixture: the `--json` stream opens with `warning` events carrying the same imbalance findings the terminal shows, and a success still leaves stderr empty. Two channel contracts are kept by construction rather than by convention: stdout carries nothing but the event stream — a single scope silences Spectre rendering and plain narration for the duration, since `train` renders in some sixty places and narrates from three assemblies — and the 0.28.0 rule still holds, so a non-zero exit still leaves its cause on stderr *and* now reports it as an `error` event. Warnings carry no error code: MLoop has no such vocabulary, and inventing one per call site would give consumers a code they cannot rely on.
- **An experiment now keeps the leaderboard its search produced.** ML.NET hands back every trial's trainer, validation metrics and runtime on `ExperimentResult.RunDetails`; MLoop read `BestRun` off it and dropped the rest, so each run destroyed the only record of what else was tried and how it scored — the best trainer and its final metrics were the maximum resolution available afterwards. Searching tasks (binary classification, multiclass classification, regression) now write two files into `models/{model}/staging/{expId}/`: `trials.ndjson`, one JSON object per completed trial in completion order, and `leaderboard.json`, the same trials ranked by the metric the search actually optimized. Ranking direction comes from the `MetricDirection` authority rather than a local test — the same knowledge that, duplicated, once ranked the worst clustering model first — and a metric that authority does not recognize leaves the trials unranked and says so instead of guessing a direction. Tasks that fit a single explicit pipeline write neither file: an empty leaderboard would claim a search happened and found nothing.

### Fixed
- **Training progress on the three most common tasks was reported to nobody.** `AutoMLRunner`'s binary-classification, multiclass-classification and regression paths each accepted an `IProgress<TrainingProgress>`, threaded it down through every layer — and never called `Report` on it, while the six non-tabular tasks did. The user-visible result was a progress bar frozen at 0% for the whole run, an auto-time probe summary that always read `0 trials`, and a static `Training <model>…` line: three symptoms, one cause. Every completed trial is now forwarded (`TrialProgressReporter`), with the metric read from the ML.NET enum the experiment actually ranks by rather than from the requested metric string — binary classification switches to `F1Score` mid-run when AUC turns out to be undefined, so the two can disagree.
- **The unused-data warning named the file the run had just trained on.** Training with `--data data.csv` could end with `Standard data file(s) not used: data.csv`. The scan was right — the unused file was a *second copy* under `datasets/`, genuinely untouched — but every display path printed the bare file name, so two distinct files collapsed into one on screen and the message read as a contradiction. Unused files whose name is shared with a file the run used are now shown as a path (`datasets/data.csv`), and the warning says outright that a different file with that name was used. Names that are unambiguous stay bare: paths everywhere would be noise, and the collision is what justifies them. Fixed in the scanner rather than the renderer, so the warning text and the file list agree and any other consumer of the scan sees the same names.
- **A trial line could report a metric no trial had measured.** The seven task paths that fit one explicit pipeline instead of running AutoML — anomaly detection, clustering, ranking, forecasting, time-series anomaly, recommendation, the manual SDCA fallback — plus the six deep-learning handlers, each built their progress update by hand with `ElapsedSeconds = 0`, and most of them sent it *before* fitting with `Metric = 0`. That renders as `Trial 1: RandomizedPca - detection_rate=0.0000` on a bar that cannot move, because the CLI computes its percentage from `ElapsedSeconds`. All of them now report through a single `TrialProgressChannel` that owns the trial ordinal and the elapsed clock, once the trial has a result to report. A pipeline that produces no metric (object detection, question answering) reports nothing rather than reporting a zero.

## [0.29.2] - 2026-07-20

### Fixed
- **A run that completes no trial now explains itself, instead of being advised to shorten the time budget.** When AutoML ends without a single successful trial it throws ML.NET's own `TimeoutException` ("Training time finished without completing a successful trial"), wrapped in an `AggregateException` by its internal threading. That message contains neither "timeout" nor "memory", so every suggestion rule missed it and the generic training fallback answered with `Try with a smaller time limit first: mloop train --time 30` — advice that makes the very failure it is answering worse. The wrapper is now unwrapped where AutoML failures are already interpreted (`AutoMLRunner`, alongside the AUC-undefined recovery) and the condition is recognised **by exception type**, not by matching an ML.NET English string that a localization or wording change would break. The diagnosis deliberately names **two** causes — a budget too small, or trials that all died before finishing — because in this path MLoop genuinely cannot distinguish them: when no trial completes, AutoML's `progressHandler` reports nothing at all (measured against Microsoft.ML.AutoML 0.23.0). Naming only one would be a guess presented as a diagnosis. The suggestions cover both directions: raise `--time`, or reduce the work per trial with `--max-rows` / `mloop sample create` / fewer columns.
- **Out-of-memory failures reached the user with no memory advice at all.** The suggestion layer had a memory rule since early on, but it tested `ex is OutOfMemoryException` against the *wrapper*: AutoML wraps the failure in an `AggregateException` and the CLI wraps again as `Training failed for experiment {id}: …`, so the rule never fired on a real training run. Exception-type rules now walk the inner chain. Native trainers that report exhaustion in their own words (`bad allocation`, `bad_alloc` — LightGBM) are recognised too, for the cases where that text reaches a managed message.

### Known limitation
- A **native** out-of-memory crash (the trainer's own allocator aborting the process) still cannot be attributed: no managed exception is raised, so no MLoop code runs to diagnose it. Measured, for the record: LightGBM's native warnings go to **stdout (fd 1)**, bypassing `MLContext.Log` and managed `Console` redirection entirely — so they cannot be captured as a diagnostic signal without OS-level fd interception, and equally they do **not** break the "exit != 0 ⇒ stderr carries the cause" contract (stderr stayed empty across the measurements).

## [0.29.1] - 2026-07-19

### Fixed
- **Feature exclusion is decided once per run instead of per data slice.** Which columns featurization drops (DateTime / sparse / constant) is a *data-dependent* judgement, and it was being made independently in three places: the saved-schema capture (which carried its own mirror of the loader's constant/sparse rules), the training-partition load, and the test-partition load. A *near-constant* column — two distinct values across the file, the minority present in only a handful of rows — is genuinely constant inside one partition and not the other, so the partitions ended up with different feature widths and the pipeline fitted on one failed on the other with `Schema mismatch for feature column 'Features': expected Vector<Single, 30>, got Vector<Single, 29>`. Data that is perfectly trainable died on an internal inconsistency. The decision now has one authority, `CsvDataLoader.DetermineExcludedColumns`, computed once from the full dataset and handed to every consumer — both partitions and the saved schema that predict and evaluate replay. The authority derives the set by running the real removal chain and diffing headers rather than restating the rules, so a second implementation cannot drift from the first; the three mirror methods in `TrainingEngine` are gone. This also closes a quieter defect the same drift produced: the saved schema could describe a column as a `Feature` that the training partition had actually dropped, promising predict a column the model was never fitted on. Reported from downstream (a 357×48 set with 3 positives) against 0.29.0, and reproduced against the published 0.29.0 binary with a synthetic 357-row fixture carrying one numeric near-constant column: `expected Vector<Single, 7>, got Vector<Single, 8>`, exit 1 — the same run exits 0 here. (The column has to be *numeric* to reproduce it: `InferColumns` merges adjacent numeric columns into the ranged vector, so dropping a text column changes the column list without changing the vector width.)

This closes the **exclusion axis** of that error signature. A second, independent way to reach the same message remains: `LoadData` runs `InferColumns` separately per file, so a column inferred as numeric in one partition and text in the other still yields different vector widths. No such case has been observed, and addressing it means inferring the loader schema once and reusing it — a larger change than this one, deliberately not attempted here.
- **A training failure's diagnosis is no longer printed twice on stderr.** The wrapping site builds its message as `Training failed for experiment {id}: {inner.Message}`, and the display layer then printed the inner message again on an `Inner:` line. Both layers were individually reasonable, and while exception messages were one-liners the repeat was invisible; 0.29.0's untrainable-class diagnosis (class distribution plus remediation options) made it a duplicated block — 1375 bytes of stderr for roughly half that much information. The display layer now suppresses the `Inner:` line when the outer message already contains it, and still shows it when the inner exception adds something new.

### Changed
- `IDataProvider.LoadData` takes an optional `featureExclusions` argument — the decided exclusion set to apply verbatim, instead of re-deriving it from the file being loaded. Non-tabular loaders (image directories, COCO/YOLO) ignore it, as they already do `GetMergedColumnGroups`.
- When a model has **no recorded exclusion schema** (experiments trained before schema capture), predict and evaluate still reconstruct the exclusions from the inference data — there is no recorded decision to apply — but they now say so instead of doing it silently, since a reconstruction that disagrees with training surfaces only as an opaque feature-vector size mismatch.

## [0.29.0] - 2026-07-19

### Fixed
- **Classification train/test splitting is now stratified.** The general split path drew rows uniformly, so a rare class could land entirely on one side: with 3 positives in 357 rows, a 20% split produced a positive-free test partition about half the time, leaving every both-class metric (AUC, F1, precision/recall) undefined and sending the run through the AUC → F1 → manual-SDCA fallback chain — which swaps the *metric* axis and could therefore never address a *split* problem. `TrainingEngine` now routes binary/multiclass runs through the existing `CsvSplitter.StratifiedSplit` (which guarantees each class reaches both partitions) and hands the result to AutoML as a pre-split pair. The split files are written to a temp directory and deleted afterwards, so `datasets/` is not polluted; `--balance`, pre-split (`--test`), time-series, and directory-based tasks are untouched. Per-class counts are reported (`Stratified split: train=…, test=… ('A' 48/12, …)`) so the split is auditable. Note that ML.NET's `samplingKeyColumnName` is *grouping*, not stratification — passing the label there would force every positive onto one side; the fix deliberately does not use it.
- **Untrainable class shapes are rejected before training instead of failing deep inside ML.NET.** A class with fewer than 2 samples cannot appear in both partitions (provable from the split arithmetic). When removing such classes leaves **fewer than two classes to distinguish**, training now stops immediately with the class counts and the reason, rather than consuming the entire time budget and dying inside AutoML. Shapes that still have two or more viable classes (e.g. multiclass 80/80/1) continue to train with a warning naming the starved class — measured against the previous release, which trained and promoted that shape successfully, so the check does not remove working capability. The per-class minimum-sample check is no longer multiclass-only, so binary datasets now surface it too; its messages became task-neutral (`🔴 Multiclass training at risk` → `🔴 Training at risk`, `🟡 Multiclass training may be unstable` → `🟡 Training may be unstable`).
- **`TrainingConfig` silently lost fields when re-wrapped, disabling prep pre-featurizers on the default path.** Three hand-written copy sites dropped `TestDataFile`, `PreFeaturizer`, and `PreFeaturizerColumns`; two of them sit on the auto-time path taken whenever `--time` is omitted, so a run using `prep` without an explicit time budget could have its pre-featurizer silently discarded. `TrainingConfig` is now a `record` and the copies use `with`, making the omission structurally impossible rather than fixed one site at a time.

### Known limitation
- AutoML's **internal cross-validation remains unstratified**. Under extreme imbalance a run therefore still exhausts the time budget once before falling back to manual SDCA (results are correct; wall-clock is roughly doubled). Injecting a stratified validation set via `experiment.Execute(trainData, validationData, …)` would change validation for *every* classification run and is intentionally out of scope here.

## [0.28.0] - 2026-07-19

### Fixed
- **`exit != 0` now guarantees a non-empty stderr.** Domain errors were written entirely to stdout while stderr stayed empty, so a machine consumer following the POSIX convention (capture stderr on failure) recorded a blank cause even though the CLI had produced an excellent diagnostic — the parse errors it *did* see on stderr came from System.CommandLine, not from MLoop. This is fixed at the boundary rather than message by message: a new `ErrorConsole` (stderr `IAnsiConsole`) backs `ErrorSuggestions.DisplayError`/`DisplayTrainingError`, through which every command's top-level catch already passes, and the scattered early-exit `Error:`/`Tip:` lines across 18 command files were converged onto it. `TrainCommandLogger.Error` and `MLoop.Core`'s `ConsoleLogger.Error` also route to stderr; narration (Info/Warning/Debug) and the rich human-facing output stay on stdout. `promote` and `detect`, which used their own `WriteError` helper, mirror the cause to stderr while keeping the JSON envelope clean on stdout — so the contract holds in `--json` mode too. This makes the CLI obey a rule it had already written down for itself (D19, `Program.cs`: "Diagnostics must never pollute stdout").
- **A metric-selection sentinel was persisted as the metric's name.** Experiments recorded `metricName: "auto"` instead of the resolved metric, which broke metric provenance for consumers and defeated the 0.27.0 `directionSource` chain (an unrecognized name resolves to `default`, so the direction stamp is withheld). The discriminator was not `--name`, as first suspected, but whether the model had a `training.metric` entry in `mloop.yaml` — `init` writes a resolved name for the models it creates, so `train --name <unregistered-model>` (a form `init` itself recommends) produced the defect while the default model happened to work. `ConfigMerger` now resolves the sentinel through the `TaskMetadata` single authority at the one point where the task is known, so *any* path — registered or not — records the real metric; a yaml that already contains `metric: auto` recovers on the next training run with no manual edit. Tasks with no canonical primary metric (object-detection, unknown) keep `auto` and its deferred semantics. The promotion message no longer leaks the sentinel either (`Better auto than…` → `Better accuracy than…`), which also restores staging-reason messages that were silently vanishing when `result.Metrics["auto"]` failed to resolve. Optimization targets are unchanged — this is a provenance fix, and scores from before and after remain comparable.

## [0.27.1] - 2026-07-19

### Changed
- **CP949/EUC-KR encoding detection now delegates to FilePrepper (0.7.2 → 0.7.3), removing a duplicated implementation.** `MLoop.Core.Data.EncodingDetector` carried its own ~180-line copy of the byte-pattern detection (BOM / UTF-8 validity / Korean-pattern) that FilePrepper — the file-prep layer MLoop.Core already depends on — also implements. The two could drift; MLoop's convenience surface (`DetectionResult`, and the `ConvertToUtf8WithBom` policy ML.NET's TextLoader needs) is now a thin adapter over FilePrepper's single authority. Detection results are unchanged, verified by the existing detector tests (UTF-8 with/without BOM, UTF-16 LE/BE, CP949, and the KAMP-style Korean-header + ASCII-body case). FilePrepper 0.7.3 additionally fixes a boundary bug where a large UTF-8 file whose 64KB detection sample cut a multibyte character was misdetected as CP949 — MLoop inherits that fix.
- `DetectionResult.Confidence` removed (no consumer read it; the delegated authority reports a decided encoding, not a score). `HasBom` now recognizes UTF-16 LE/BE marks in addition to UTF-8.

## [0.27.0] - 2026-07-19

### Added
- **`mloop compare --metrics-file` now exposes judgment provenance** — three additive JSON fields so a consumer delegating best-selection can keep its own conservative policy instead of trusting a silent default:
  - `directionSource: "known" | "default"` — whether the `MetricDirection` authority actually recognized the metric's direction, or fell through to the `maximize` default. Previously an unrecognized *lower-is-better* custom metric was silently ranked as maximize, making the **worst** model "best" with no signal. Backed by a new `MetricDirection.IsKnown(metric)` on the single-source authority.
  - `excluded: [{"id","reason":"metric-missing"}]` — candidates lacking the requested metric are now reported explicitly rather than silently dropped from `ranking`, so a consumer can distinguish "won" from "was the only one left".
  - `tie: true|false` — set when the top two values are equal (best is otherwise input-order-dependent), letting a consumer apply its own tie policy (e.g. "keep champion").

  All three are additive (existing `metric`/`direction`/`best`/`ranking` unchanged). Addresses the empirical finding (All.Models TH-D4 adoption) that a provided-state judgment surface must expose provenance for a conservative consumer to delegate to it — a `maximize` default indistinguishable from an authoritative determination blocked full best-selection delegation.

## [0.26.0] - 2026-07-17

### Added
- **`mloop compare --metrics-file <path> --json`** — a provided-state comparison mode that ranks candidates and selects the direction-aware best from a supplied JSON array of metrics, **without a local `.mloop/` project**. Input `[{"id":"exp-a","metrics":{"r_squared":0.87}}, ...]` (use `-` for stdin); output `{"metric","direction","best","ranking":[...]}`. Distributed / external-SoR consumers — whose experiments live in their own database rather than a local `.mloop/` — can now delegate mloop's direction-aware best-selection (reusing the same `MetricDirection` authority the local path uses) instead of re-implementing it and risking semantic drift. `--metric` picks the ranking metric (inferred when candidates share exactly one). Read/decide only; no project state is touched. Addresses the empirical finding that `promote --decide-only` (0.24.0) can't serve a distributed consumer whose ephemeral checkout holds only a single experiment (no champion present locally to compare against).

## [0.25.0] - 2026-07-17

### Changed
- **The `init` → `train` project workflow now defaults to auto-time** (data-size-based estimation clamped to `[30, 1800]s`), exactly as `train --help` has always advertised. Two changes together deliver this: (1) `mloop init` no longer hardcodes `time_limit_seconds: 300` in the generated `mloop.yaml` — the key ships as a commented example; (2) the config merge now treats an **unspecified `time_limit_seconds` as auto-time (null)** rather than seeding a fixed 300s, so the auto-time gate is reachable through a project config. Previously the hardcoded 300s *and* the merge's 300s seed both made auto-time reachable only in the yaml-less single-file path; 0.24.0's `--auto-time` opt-in remains the way to force auto-time when a project *does* set an explicit `time_limit_seconds`. **Impact:** new projects get training time scaled to their data instead of a fixed 300s — set an explicit `time_limit_seconds` in `mloop.yaml` (or pass `--time`) to opt back into a fixed budget. Existing projects that already set `time_limit_seconds` are unaffected. Resolves the contract inconsistency where `--help` promised auto-time by default but `init` + the config merge silently defeated it. The fixed 300s remains the fallback only when auto-time is explicitly disabled (`--no-auto-time`).

## [0.24.0] - 2026-07-17

### Added
- **`mloop train --auto-time`** — an opt-in flag (the symmetric twin of `--no-auto-time`) that forces data-size-based automatic time estimation **even when `mloop.yaml` sets `time_limit_seconds`**. Previously auto-time was reachable only in the yaml-less single-file training path: the `mloop init` template hardcodes `time_limit_seconds: 300`, so any project-workflow train (`init` → `train`) silently used the fixed 300s and never the `TimeEstimator`, despite `--help` advertising auto-time as the default. A consumer (fire-and-forget distributed MLOps) that wanted "training time scaled to data size" through the project workflow had no way to request it without editing the yaml schema. `--auto-time` gives that opt-in without coupling the consumer to the yaml format. The training-config summary now shows `Time Limit: auto (estimated from data size)` when auto-time is active (previously it printed the yaml/default `300s` even while the engine estimated a different value — an honest record-vs-actual fix that also covers the pre-existing yaml-less auto-time path). Contradictory combinations (`--auto-time` with `--no-auto-time`, with an explicit `--time`, or on image/directory tasks) are rejected with an actionable error. **Note:** whether `mloop init` should stop hardcoding `time_limit_seconds` — making auto-time the project-workflow *default* and the `--help` statement literally true — is a separate product decision (it changes every new project's behavior from a predictable 300s to an adaptive 30–1800s) and is intentionally **not** changed here.
- **`mloop promote --decide-only`** — reports which experiment the direction-aware `--best`/`--latest` selection *would* promote **without moving the production pointer** (`applied: false` in `--json`; `wouldReplace` flags whether it would displace the current production). Lets a consumer that owns its own system-of-record delegate mloop's best-selection logic (rather than re-implementing direction-aware metric comparison, risking semantic drift) while applying the promotion in its own store. The decision reuses the existing `SelectExperiment` primitive; only the write side (backup / pointer move / history) is skipped.

## [0.23.2] - 2026-07-15

### Security
- **`Microsoft.Bcl.Memory` promoted to a direct `PackageReference` on `MLoop.Core` (pinned 9.0.14, clears CVE-2026-26127 / GHSA-73j8-2gch-69rq / NU1903).** The vulnerable 9.0.4 enters the graph *transitively* via the ML.NET stack; MLoop's repo build already overrode it to 9.0.14 through `CentralPackageTransitivePinningEnabled`, but **a CPM transitive pin is repo-build-scoped and does not cross a `ProjectReference` boundary** — a submodule / in-process consumer of `MLoop.Core` silently re-inherited the vulnerable 9.0.4 (confirmed by an external consumer whose NU1903 reappeared when it dropped its own workaround pin). Declaring the (CPM-versioned) reference *directly* makes 9.0.14 a resolved direct dependency so the fixed floor now propagates to every `ProjectReference` consumer automatically. NuGet consumers were already covered via the transitive-pin in the resolved dependency set; this closes the `ProjectReference` gap. Verified `dotnet list package --vulnerable --include-transitive` is clean across all projects. Consumers on ≥ 0.23.2 can drop any manual `Microsoft.Bcl.Memory 9.0.14` workaround pin.

### Documentation
- **New [`docs/EMBEDDING.md`](docs/EMBEDDING.md) — a durable guide for in-process consumers of `MLoop.Core`.** The tabular-slim DL-pruning `ExcludeAssets` recipe (previously only in the 0.23.0 changelog) now has a stable home, with two clarifications surfaced by a consumer: (1) the recipe must live in the **publishing** project (the executable), not an intermediate library — `ExcludeAssets` does **not** flow transitively through a `ProjectReference`, so a shared `.props` `<Import>`ed by each publishable entry point is the working pattern; (2) **non-CPM consumers** must specify versions explicitly (the versionless form fails NU1015), and should **derive** them via `dotnet list package --include-transitive` rather than freezing a hardcoded trio that drifts on every `Microsoft.ML.AutoML` bump. Linked from the README documentation index.

## [0.23.1] - 2026-07-15

### Security
- **Microsoft.OpenApi 2.4.1 → 2.10.0** clears the high-severity advisory **GHSA-v5pm-xwqc-g5wc (NU1903)** that `MLoop.API`/`MLoop.API.Tests` inherited transitively through Swashbuckle. The advisory is patched at 2.7.5 within the 2.x line, so the fix stays on the Swashbuckle-compatible 2.x major (3.x breaks Swagger with 500s on `/swagger/v1/swagger.json`) — no code change and no migration off Swashbuckle. Verified `dotnet list package --vulnerable` is clean across all projects and the existing Swagger endpoint tests (`SwaggerEndpoint_*`) still pass, confirming `Swashbuckle.AspNetCore 10.2.3` + `Microsoft.OpenApi 2.10.0` serve the document without regression.

### Changed
- **Dependency servicing (low-risk, .NET 10 train alignment):** `Microsoft.AspNetCore.Authentication.JwtBearer` 10.0.5 → 10.0.10, `Microsoft.AspNetCore.Mvc.Testing` 10.0.5 → 10.0.10, `Microsoft.Extensions.*` (Caching.Memory/DependencyInjection/Logging/Logging.Console) 10.0.5 → 10.0.10, `System.CommandLine` 2.0.5 → 2.0.10, `System.IdentityModel.Tokens.Jwt` 8.16.0 → 8.19.2, `Swashbuckle.AspNetCore` 10.1.7 → 10.2.3, `Microsoft.NET.Test.Sdk` 18.4.0 → 18.8.1, `Microsoft.SourceLink.GitHub` 10.0.201 → 10.0.301.
- **Ecosystem package bumps:** `DataLens` 0.13.1 → 0.13.3, `FilePrepper` 0.7.1 → 0.7.2 (both consumed transitively — DataLens 0.13.3 requires FilePrepper 0.7.2).
- **Deliberately frozen (not bumped):** ML.NET stack (`Microsoft.ML`/`AutoML`/`TorchSharp`/`Vision`, native-coupled), `Serilog 4.3.0` (D11 bundle skew), `Microsoft.Bcl.Memory 9.0.14` (CVE override), and the OpenApi 2.x / Swashbuckle compatibility pairing. Majors deferred to individual evaluation: YamlDotNet 17→18, coverlet 8→10, Spectre 0.55→0.57, Roslyn 5.3→5.6 (removal candidate via the tabular-slim scripting-split follow-up).

## [0.23.0] - 2026-07-15

### Added
- **New `MLoop.Core.DeepLearning` assembly** isolates all deep-learning task support (the six DL handlers — image-classification, text-classification, sentence-similarity, ner, object-detection, question-answering — plus `ObjectDetectionEvaluator`, `ObjectDetectionPredictor`, `ImageDirectoryLoader`, `ObjectDetectionDataLoader`) behind an `IDeepLearningModule` seam registered once at startup via `DeepLearningRegistry`. `MLoop.CLI`/`MLoop.API` reference the new assembly and register the module, so their DL behavior is unchanged. A tabular-only in-process consumer that references `MLoop.Core` alone gets an actionable "requires the MLoop.Core.DeepLearning package" error for DL tasks instead of a crash or silent success.

### Changed
- **`MLoop.Core` no longer carries a compile-time reference to `Microsoft.ML.TorchSharp` / `Microsoft.ML.Vision`.** The DL task handlers were extracted (see Added), the `AutoMLRunner.RunAsync` task switch and `DataLoaderFactory.Create` now dispatch DL tasks through `DeepLearningRegistry`, and the two `PackageReference`s were removed from `MLoop.Core.csproj`. `MLoop.Core.dll` is now **Torch/Vision-free at the IL level** — pinned by two boundary-guard regression tests (a referenced-assembly assert and a `MLoop.Core.csproj`-text assert). No behavior change for tabular tasks (binary/multiclass/regression, clustering, ranking, forecasting, time-series-anomaly, anomaly-detection, recommendation).
  - **Consumer note — pruning the transitive DL weight:** this split does **not** by itself shrink a tabular-only consumer's `dotnet publish --self-contained` output, because `Microsoft.ML.AutoML` (MLoop.Core's core engine, irremovable) transitively depends on `Microsoft.ML.TorchSharp` + `Microsoft.ML.Vision`. What the split delivers is that excluding those transitive DLLs is now **safe** (pre-split, `MLoop.Core.dll` referenced Torch types, so pruning the DLLs would crash Core on load). A tabular-only consumer prunes them by adding, to its own project:
    ```xml
    <PackageReference Include="Microsoft.ML.TorchSharp" ExcludeAssets="all" />
    <PackageReference Include="Microsoft.ML.Vision" ExcludeAssets="all" />
    <PackageReference Include="TorchSharp" ExcludeAssets="all" />
    ```
    Verified: the tabular self-contained publish then contains no TorchSharp/Vision/LibTorchSharp assemblies and tabular AutoML still runs.
- **A directory-based task (`image-classification`/`object-detection`) whose DL data loader is unavailable now throws an actionable error instead of silently falling back to the CSV loader** (`DataLoaderFactory.Create`) — closing a latent silent-wrong-loader trap surfaced during the split's final review.

## [0.22.1] - 2026-07-12

### Fixed
- **Degenerate all-NaN-scoring regression models no longer pass the quality gate or pollute predict output** (live repro: an 8-row perfectly-linear regression trained a FastForest that scored `NaN` for *every* input). Three compounding silent failures fixed at their roots:
  - **Train**: ML.NET's `Regression.Evaluate` silently filters non-finite-scored rows, so an all-NaN holdout yielded fabricated all-zero metrics — `r²=0` **and** `rmse=0`, a mathematically contradictory pair that sailed through the quality gate and got promoted. `AutoMLRunner` now detects the all-non-finite holdout directly (`AllScoresNonFinite`) and marks the core metrics `NaN`, so the existing `MetricSanitizer` funnel records them as direction-aware worst-sentinels (with its "too few samples" warning), and conformal calibration over meaningless residuals is skipped.
  - **Promotion gate**: `MetricSanitizer`'s contract says a worst-sentinel metric "must never pass the promotion gate", but the gate only enforced floor thresholds for higher-is-better metrics — a regression optimized on `rmse`/`mae`/`mse` had **no floor at all**, so even the honest `rmse = double.MaxValue` sentinel still auto-promoted as the first production model (verified live). `ShouldPromoteAsync` now rejects any experiment whose gate metric carries the direction-aware undefined-metric sentinel (`MetricPolicy.IsUndefinedMetricSentinel`), closing the gate for both metric directions.
  - **Predict (CSV)**: `SaveAsText` serialized the `NaN` scores as literal `?` into the user's output CSV with exit 0 — silent data pollution indistinguishable from real predictions downstream. The CSV path now runs the same all-degenerate guard as the `--json`/serve path (`PredictionService.RequireNonDegenerateScoredView`) before writing, failing fast with an actionable degenerate-model error (new `DegeneratePredictionException`, a `InvalidOperationException` subtype).
  - **Predict (`--json`/serve)**: non-finite signal values (`Score`, band bounds, `Probability`, per-class probabilities, cluster distances, anomaly scores) flowed into `PredictionRow` and crashed `System.Text.Json` ("infinity cannot be written as valid JSON", exit 1 with empty stdout). They are now scrubbed to `null` at the single row-materialization authority — the all-NaN case is caught honestly by the degeneracy guard, and partially-degenerate rows serialize as honest `null`s (their `Confidence` is `null` instead of a fabricated `0`).

## [0.22.0] - 2026-07-09

### Added
- **`mloop predict --output <file>` now carries a normalized `confidence` column**: the per-prediction confidence that `predict --json`/`serve` already expose (∈ [0,1], from the single `ConfidencePolicy` authority — classification max-prob, anomaly boundary-distance, regression band-width vs `residual_std`) was absent from the CSV output path, so a consumer wanting *both* a CSV file and confidence had to run `mloop predict` twice (once for `--output`, once for `--json`). Root cause was the two predict paths being separate engines: the structured path materialized `PredictionRow`s and filled `Confidence` via `ConfidencePolicy`, while the CSV path took the raw ML.NET `IDataView` straight to `SaveAsText` and never called the policy. Rather than re-implement the confidence rules a second time in ML.NET column space (which is exactly the drift `ConfidencePolicy`'s single-authority design exists to prevent), a new guard-free `PredictionService.ComputeRowConfidences(IDataView, taskType, interval)` seam reuses `ExtractRows` + `ConfidencePolicy`, and the CSV path appends an **additive trailing `Confidence` column** after `SaveAsText` (existing columns unchanged). For banded regression the confidence is derived from the actually-written `ScoreLowerBound`/`ScoreUpperBound` band, so the CSV `Confidence` matches the structured path row-for-row (heteroscedastic included). Tasks with no confidence signal (bare-point regression, clustering, ranking, recommendation, time-series-anomaly) omit the column entirely, and enrichment failure never breaks the core CSV (graceful degradation). Pinned by `ComputeRowConfidences` unit tests and `PredictConfidenceColumnTests` (CSV↔service parity).

### Fixed
- **`mloop predict --log` no longer logs a trailing enrichment column as the prediction**: `LogPredictionsAsync` selected the prediction from each output row by *position* (`dict.Values.LastOrDefault()`, "last column = prediction"). That was already latently wrong for banded regression (it logged `ScoreUpperBound`), and adding the additive `Confidence` column above made it log the *confidence* (e.g. `0.130759`) instead of the actual `Score` (e.g. `26.47`) for every confidence-bearing task — corrupting the prediction logs that feed feedback/trigger/drift. Fixed at the root by selecting the prediction column **by name** (`PredictCommand.SelectPredictionValue`): `PredictedLabel` (classification/clustering/anomaly-detection) → scalar `Score` (regression/ranking); when neither exists (time-series-anomaly emits a `Prediction` vector) the last-column fallback now **skips** the known enrichment columns (`Confidence`/`ScoreLowerBound`/`ScoreUpperBound`) so an appended enrichment is never mistaken for the prediction. As a deliberate consequence, classification now logs `PredictedLabel` (was `Probability`) and anomaly-detection logs the `PredictedLabel` verdict (was the continuous `Score`), both better matched to the "predicted-vs-actual" comparison the log feeds. Pinned by `PredictLogColumnSelectionTests`; verified end-to-end (`--log` now records `26.46964` not `0.130759`).

## [0.21.1] - 2026-07-08

### Fixed

- **`mloop train` (regression) no longer aborts with "Infinity cannot be written as valid JSON" on small datasets**: training a regression model whose test split is (near-)degenerate — a handful of rows, near-zero label variance — could produce a model that scored `NaN` on the holdout, which made the split-conformal *descriptive* stats (`residual_std`, `interval_half_width_{80,90,95}`) non-finite. `System.Text.Json` rejects `NaN`/`±Infinity`, so serializing `metrics.json` threw and the whole pipeline failed at save time (reported by an All.Models 0.21 subprocess smoke test: 8-row `y=2x` + `--test-split 0.2` → exit 1). Root cause was the conformal *uncertainty* metrics, not the ML.NET point metrics (ML.NET already clamps a degenerate R² to a finite 0). Two-part fix: (1) the conformal interval computations (`ComputeConformalIntervals` / `ComputeNormalizedConformal`) now **omit** any non-finite descriptive stat — absence is the honest "interval unavailable" signal, and predict/serve already fall back when the keys are missing; (2) a new single-authority `MLoop.Core.Evaluation.MetricSanitizer` normalizes any non-finite *optimization* metric (e.g. classification `log_loss` → +∞ when a class probability underflows to 0) to the **direction-aware worst** value (`double.MaxValue` for lower-is-better, `double.MinValue` for higher-is-better) resolved through the `MetricDirection` authority, so a broken measurement can never crash serialization, win best-model selection, nor pass the promotion gate. Both the training path (`AutoMLRunner.RunAsync`) and the evaluate path (`EvaluationEngine`) funnel their metric dicts through it, and the old inline `NaN → 0` guards across every path — regression, recommendation, and the deep-learning classification/regression heads (`NanSafe`) — which wrongly laundered a broken error metric (e.g. classification `log_loss`) into a perfect-looking 0, are removed in favor of the central authority. When a metric is sanitized, training now warns that the test split is likely too small. Pinned by `MetricSanitizerTests`; the reported repro now exits 0 with a valid `metrics.json`.

### Changed

- **`serve` now returns an actionable 401 body, and the JWT/machine-output contract is documented where callers look**: a programmatic caller embedding `mloop serve` (0.21 makes every endpoint except `/health` require a JWT) previously got a bare, empty 401 with no hint that a token was required nor how to mint one — the token-issuance surface is the CLI (`mloop token`), not the server, so it wasn't discoverable. The JwtBearer pipeline now has an `OnChallenge` handler that replaces the empty challenge with `{"error":"Unauthorized","hint":"… mloop token … Authorization: Bearer <token> …"}`. Alongside, the discoverability gaps are closed: `serve --help` now states the JWT requirement and points to `mloop token`; `predict --help` steers machine/automation consumers to `--json`/`--output` (the default stdout mixes a human summary); `docs/GUIDE.md` serve examples now include the `Authorization: Bearer` header and an `mloop token` step (they previously showed unauthenticated curls that would 401), and its predict options list documents `--json`; README's serve snippet shows the token flow. Pinned by `UnauthorizedChallengeTests` (real JwtBearer pipeline → 401 + hint). A `serve --anonymous` dev-bypass flag was considered and **declined** — it would reintroduce the auth regression 0.21 deliberately closed; the dev-key + Development-environment path already serves local use out of the box.

- **Dropped consumer-side `System.Security.Cryptography.Xml` transitive pin** — FilePrepper 0.7.1 raises its EPPlus floor to 8.5.4, which pulls the patched `Cryptography.Xml` 10.0.7. The upstream remediation makes MLoop's temporary pin (10.0.9, for GHSA-37gx-xxp4-5rgx / GHSA-w3x6-4m5h-cxqf) unnecessary; removed. Verified: `dotnet list package --vulnerable --include-transitive` reports no vulnerable packages and build emits 0 NU1903 after removal. **Requires FilePrepper 0.7.1 on nuget.org before restore.**

## [0.21.0] - 2026-07-07

### Added
- **`mloop detect` — one-shot time-series anomaly detection with SPC-chart bounds (no training required)**: SR-CNN whole-series detection is inherently a one-shot operation, but MLoop only exposed it through the train → save → predict pipeline — every fresh analysis paid a full training pass (10s+), unusable for near-real-time SPC monitoring. `mloop detect <data.csv> [--column <col>] [--threshold] [--sensitivity] [--period] [--output out.csv] [--json]` now runs `DetectEntireAnomalyBySrCnn` directly over the series — no model artifact, no MLoop project required, seasonality auto-detected via `DetectSeasonality` (override with `--period`, 0 = non-seasonal). Because the one-shot API is also the only SR-CNN surface with `AnomalyAndMargin` mode, every point comes back with the full SPC triple — `ExpectedValue`/`UpperBound`/`LowerBound` — plus the anomaly verdict and score, closing the long-standing bounds gap as well: the streaming `DetectAnomalyBySrCnn` transformer that trained time-series-anomaly models use emits only [alert, score, mag] and has no margin mode upstream, so bounds structurally cannot come from the trained-model predict path. The 7-slot output contract lives in one place (`MLoop.Core.Detection.SrCnnOneShotDetector` slot constants). Column selection is forgiving (case-insensitive, auto-selects a single-column CSV) and gaps fail fast with the offending row number instead of silently skipping. Pinned by `SrCnnOneShotDetectorTests` (spike detection, band coherence, index/value round-trip, option validation — MKL-guarded) and `DetectCommandTests` (column resolution, non-numeric rejection, parse surface).
- **`mloop list --json` and `mloop promote --json` — machine-readable output for the automation surface**: both commands only emitted Spectre.Console rich tables, so subprocess consumers (mloop-mcp foremost) had to scrape formatted text. `list --json` emits the experiments array (model, id, ISO timestamp, status, trainer, metric name/value, isProduction) plus the production map; `promote --json` emits the promotion result (model, experimentId, selectedBy, previousProduction, backupPath) and is non-interactive — it never prompts, matching the redirected-stdin behavior automation already relies on. Errors in JSON mode are emitted as `{"error": …}` with exit 1, keeping stdout parseable. (The OD `predict --json` gap noted above stays gated on D27 — an OD model can't be live-verified until real-data OD training stops crashing.)
- **`mloop promote --latest` / `--best` — auto-selecting the experiment to promote**: automation pipelines had to scrape `mloop list` output to find the newest experiment ID before promoting (post-`--no-promote` workflows). `--latest` picks the most recent completed experiment; `--best` picks the best-metric completed experiment, comparing through the `MetricDirection` authority so error metrics (rmse, mae, log-loss) select the *minimum* instead of naively maximizing, refusing (actionably) when experiments were optimized for different metric names — a cross-metric comparison would be meaningless — and breaking exact ties toward the newer experiment. Exactly one selector (explicit ID, `--latest`, `--best`) must be given; anything else fails with an actionable error. Pinned by seven new `PromoteCommandTests` cases covering direction-awareness, mixed-metric refusal, no-metric refusal, and tie-breaking.

## [0.20.0] - 2026-07-07

### Fixed
- **Normalized-conformal σ-model can no longer silently diverge into a constant-width band (also un-reds macOS CI)**: the heteroscedastic aux σ(x) model was a linear SDCA fit, and SDCA's async optimization trajectory is platform-/thread-sensitive on this small aux problem — it can outright *diverge* (observed: σ(x) ≈ −8.7×10⁷ on win-x64 single-threaded, and the same degeneracy on macos-arm64 CI's default fit, while win/linux multi-threaded happened to converge). Because the band formula floors σ at `max(σ,0)+β`, a diverged σ-model doesn't crash — every row silently gets the identical constant width while the experiment metadata still claims a heteroscedastic band, which is exactly why macos-latest CI had been red since 0.19.0 on the two per-row-band tests without anyone seeing a *wrong prediction*. The σ-model is now a FastForest (managed, no native deps): a forest predicts leaf averages of the |residual| target, so σ is structurally bounded to the training residual range — it cannot go negative or diverge — and it trains with `NumberOfThreads = 1` so conformal calibration is reproducible for the same data (as a bonus the aux fit dropped from ~90 s of grinding divergence to ~1 s in the affected tests). Alongside: `PredictionService`'s σ-scoring fallback now surfaces a warning naming the constant-width fallback instead of degrading silently (P-svc1's lesson), both band tests read the aux σ directly in their failure messages so a future regression reports whether the *fit* or the *serving path* degenerated, and `Predict_Multiclass_NumericLabel_MatchesTrainedSingleSchema` swaps its incidental LightGBM trainer for SdcaMaximumEntropy — GitHub's macos-latest runners are Apple silicon and lib_lightgbm ships no osx-arm64 native, which was the third red test (`DllNotFoundException`), and the pinned regression (serve-path label loading) is trainer-agnostic.

- **API integration-test factory no longer mutates the process-global working directory**: `TestWebApplicationFactory` pinned the API's project discovery to its temp root by assigning `Environment.CurrentDirectory` — process-global state. That was latent while a single test class consumed the factory, but xUnit runs test classes in parallel, and D21-A's `ForecastingApiTests` added a second factory instance: one factory's dispose could delete the directory another factory's `Program` startup was using as its working directory, killing the entry point before it built an `IHost` ("The entry point exited without ever building an IHost", 37 API tests failing on every OS). The factory now injects a fixed-root `IProjectDiscovery` stub instead of touching the CWD, so parallel factories stay isolated.

### Changed
- **Object-detection training now forces libtorch to a single thread (D27 defensive mitigation, unverified)**: real-data OD training intermittently dies with a native access violation (0xC0000005) inside libtorch, with the crash location varying between runs (`THSNN_Linear_forward`, `Tensor.backward`) — a signature upstream (dotnet/TorchSharp#1292) traces to native heap corruption whose failure point shifts with memory/thread pressure. `RunObjectDetectionAsync` now calls `TorchSharp.torch.set_num_threads(1)` before fitting, removing that pressure source. This is a defensive, no-downside change (the only cost is slower CPU training) applied unconditionally rather than gated on a confirmed fix — this investigation's development environment had ambient resource contention from concurrent unrelated workloads that prevented reliably re-triggering or clearing the crash to verify the mitigation directly (see the D27 issue for the full investigation). Full elastic thread-count tuning or an upstream TorchSharp fix remain open; this is a stopgap.

### Added
- **`POST /predict` now serves forecasting models with a horizon-based contract instead of rejecting every request (D21-A)**: forecasting was the only task where `POST /predict` always failed — SSA forecasting is stateful (it forecasts a fixed horizon ahead of its training series), so the row-based contract every other task uses cannot apply, and D21 made that rejection actionable rather than a silent all-null 200. `POST /predict` for a forecasting model now accepts an optional JSON body `{"horizon": N}` (an empty object `{}` uses the model's trained horizon — a body is still required, matching every other task's contract, but the `horizon` field itself is optional) and returns the forecast on the exact same `PredictionRow` schema `mloop predict --json` already used (`score`/`scoreLowerBound`/`scoreUpperBound`/`intervalConfidence`), so structured consumers (mloop-mcp) get one shape regardless of which surface they call. Because the saved SSA model's horizon is fixed at train time (`variableHorizon` is not enabled), a `horizon` that doesn't match the trained value fails fast with an actionable 400 naming the trained horizon, instead of silently ignoring the request or truncating/padding the result — full elastic (train-time-variable) horizon support is tracked separately as a proposal, since it would change the training contract for all future forecasting models. The replay computation (load model → replay training series from the experiment config → extract native forecast/confidence-band columns) was extracted from CLI-only `PredictCommand` into a new shared `MLoop.Core.Prediction.ForecastReplayService`, so the CLI (`mloop predict`/`--json`) and the API now share one computation and cannot drift on how a forecast is produced (the same lesson as the predict-path convergence). Pinned by new `PredictForecastingTests` (horizon-match/-mismatch) and a new `ForecastingApiTests` integration suite (empty body, matching horizon, mismatched horizon) that trains a real SSA model and seeds it as a production model end-to-end.

### Fixed
- **Label-less clustering's structured predict surfaces no longer hard-fail with a Features dimension mismatch (D24)**: `serve POST /predict` and `mloop predict --json` threw `"Schema mismatch for feature column 'Features': expected Vector<Single, 3>, got Vector<Single, 4>"` for every clustering model trained without a declared label (i.e. nearly all of them) — the CSV predict path worked by incidental shape-matching. Root cause: `CsvDataLoader` picks the first CSV column as a placeholder label so `InferColumns` can run on label-less data, excluding it from the merged `Features` vector at train time; the old `RunClusteringAsync` embedded a `Concatenate("Features", [placeholder, Features])` *inside* the fitted+saved pipeline, baking in that incidental shape. At predict time `PredictionService.EnsureFeaturesColumn` (D8) independently builds its own `Features` from every named non-excluded column (the placeholder included, since predict-time has no concept of "placeholder") — so the model's embedded `Concatenate` re-consumed that already-built 3-dim `Features` as one of *its own* two inputs, double-counting a dimension. `AutoMLRunner.RunClusteringAsync` now pre-featurizes before the K-search loop and fits only the trainer on the result, so the saved model's sole input contract is `Features` with no re-concatenation step left to collide with `EnsureFeaturesColumn`. The CLI CSV path (`PredictionEngine`) needed a matching, narrower fix: it now accepts the task type and, for label-less clustering specifically, re-concatenates `InferColumns`' placeholder-label column back into `Features` to match the new bare-trainer model's expectation. Non-destructive: pre-existing model.zip files trained under the old shape are unaffected (they keep their old embedded-concat behavior; only newly-trained clustering models get the corrected contract). Pinned by a new `ClusteringFeaturesContractTests` (RED confirmed against the pre-fix code — reproduces the exact reported error — then GREEN against the fix, covering both the row-based and CSV predict surfaces).
- **`PredictionService` now rejects a task/model mismatch instead of silently returning an all-null result (P-svc1)**: D20 (zero column overlap), D21 (stateless forecast), and D22 (unread TS-anomaly vector) were each fixed as one-off guards, but they share a single failure shape — a schema/taskType mismatch (a renamed output column, a model trained for a different task than the caller declared, an unhandled model shape) leaves every row's task-defining field null while `ExtractResults` still returns a row per input and the caller still gets a 200/success. `RequireNonDegenerateOutput` generalizes the backstop: after extraction, if there is at least one row and the task's defining output field (`PredictedLabel` for classification/clustering, `Score` for regression/ranking/recommendation, `IsAnomaly`+`AnomalyScore` for anomaly/TS-anomaly) is null on *every* row, it throws an actionable `InvalidOperationException` naming the declared task instead of fabricating an empty-looking "nothing to report" answer. A genuine all-boring-but-real result (e.g. "no anomalies detected", "cluster 0 for everyone") has non-null values and passes through untouched — only total column absence trips the guard. Pinned by four new `PredictionServiceTests` forcing real task/model mismatches (regression model declared as multiclass, ranking model declared as clustering, a bare featurizer declared as anomaly-detection/time-series-anomaly).

## [0.19.3] - 2026-07-05

### Fixed
- **Structured ranking prediction no longer fails with "Could not find input column 'Features'" (D26)**: `ranking` was missing from `PredictionService.RequiresFeaturesVectorInput`, so the structured surfaces (serve `POST /predict`, `mloop predict --json`) loaded the schema's named columns but never concatenated them into the `Features` vector the trained ranking model (embedded `MapValueToKey(GroupId)` + `Concatenate` + LightGbm/FastTree ranker) expects — every structured ranking predict hard-failed while the CSV path worked (found live on a synthetic LTR set; earlier checks had only exercised the CSV path). Adding ranking to the Features-vector task set fixes both surfaces; pinned by an end-to-end `PredictionServiceTests` FastTree-ranking round-trip mirroring the trainer's exact model shape.
- **Ranking/recommendation rows no longer fabricate a `confidence` (D25)**: `ConfidencePolicy` mapped "other scalar-score tasks" to `clamp(score)` — but a recommendation `Score` is a predicted **rating on the label's own scale** (a 1–5 rating clamps to a constant `1.0`, observed live: every MatrixFactorization row returned `confidence: 1`), and a ranking `Score` is an unbounded relative ranking score (clamping yields an arbitrary value). Both presented a fabricated "fully confident" signal to trust-loop consumers — the exact overclaim the confidence contract exists to prevent. Ranking/recommendation now honestly return `confidence: null` (per the policy's own documented semantics: "null when the model exposes no usable confidence signal") until a real order-uncertainty signal (top-k score margin) is designed and measured. The raw `score` stays on the row, so consumers deriving their own heuristics are unaffected.
- **Time-series-anomaly predictions are no longer dropped by the structured surfaces (D22)**: TS-anomaly models emit a single vector column (`Prediction` = [alert, raw score, detector-specific third slot]) instead of the `PredictedLabel`/`Score` columns every other task family produces — and `PredictionService`'s generic extraction read none of it, so `POST /predict` and `mloop predict --json` returned rows with **every field null** and success status (observed live: 5000 × `{}` with exit 0 on a KAMP sensor series — silent no-op, same family as D20/D21; the CSV predict path was unaffected since it dumps raw output columns). A dedicated extractor now surfaces the authoritative slots as `isAnomaly`/`anomalyScore`. The output contract (column name + slot meanings) is single-sourced in a new `TimeSeriesAnomalyOutput` authority consumed by the trainer chain and the extractor. Deliberately **no confidence** is derived: the raw score is a detector score (SrCnn spectral residual / SSA raw score), not a [0,1] probability with a 0.5 boundary, so `ConfidencePolicy`'s anomaly boundary-distance rule is now gated to `anomaly-detection` — running the TS raw score through it would fabricate a confidence (the TS-anomaly signal mapping is a separate, measured design). Pinned by an end-to-end `PredictionServiceTests` SrCnn round-trip (alert + raw score surfaced, spike alerts, confidence stays null) and a `ConfidencePolicyTests` fabrication guard.
- **`mloop predict --json` for time-series-anomaly no longer strips the series value column (D23)**: the structured CLI path excludes the configured label column from the input rows — correct for tabular tasks (the label is the unknown-to-predict, and stale CSV values must not leak), but for time-series tasks the "label" **is** the monitored series value column. Stripping it defaulted the entire series to zero, and the detector silently returned an all-normal fabrication (`isAnomaly: false, anomalyScore: 0` on all 5000 rows, exit 0) — a *plausible-looking wrong answer*, the worst member of the D20 silent-GIGO family. The exclusion is now task-aware (`AutoMLRunner.IsTimeSeriesTask` single source): time-series tasks keep the value column. Live-verified on the KAMP series: `--json` now reports the same 12 anomalies at the same indices with the same raw scores as the CSV path.
- **Forecasting predictions no longer fail silently on the structured surfaces (D21)**: posting rows to `POST /predict` for a forecasting model returned **200 with every field null** (`predictedLabel`/`score`/bounds/`confidence`) and `warnings: null` — the SSA forecaster is stateful (it forecasts a fixed horizon ahead of its training series), so the shared `PredictionService`'s stateless per-row `Transform` extracted nothing while the response still claimed success (silent no-op, same family as D20; observed live against a KAMP sensor time series). And `mloop predict --json` was **silently ignored** for forecasting: the horizon-based CLI branch returned before the `--json` handler, emitting zero bytes of JSON to stdout (with human output rerouted to stderr, structured consumers like mloop-mcp got nothing). Both surfaces now behave honestly: (1) `PredictionService` rejects row-based prediction for forecasting with an actionable `ArgumentException` naming the working path (`mloop predict`), which the API maps to **400** via the D20 caller-error handling — the horizon-based serve contract itself is a separate design decision and remains open; (2) `mloop predict --json` emits the horizon forecast as structured JSON on the **same payload/row schema as every other task** (`score` = forecasted value, `scoreLowerBound`/`scoreUpperBound` = the SSA native 95% band, `intervalConfidence` = its coverage level; row order = step order), sharing one computation with the CSV path; (3) the CLI forecasting path now returns **exit code 1 on failure** (missing training data, no forecast column, 0-value forecast) instead of printing an error and exiting 0. The SSA output contract (column names + confidence level) is single-sourced in `ForecastOutput` consts consumed by the trainer pipeline and the CLI predict path (drift guard). Pinned by two `PredictionServiceTests` (both overloads reject forecasting) and four `PredictForecastingTests` (real SSA model round-trip: horizon forecast with ordered bounds, actionable missing-data error, PredictionRow mapping).
- **The lazy update notice no longer pollutes machine-readable stdout (D19)**: every CLI invocation runs a lazy update check after the command completes, and the "A new version (vX.Y.Z) is available" notice was written to **stdout** via `AnsiConsole`. Any stdout-captured surface was corrupted when the notice fired: `mloop token -q` — whose own help text documents `export MLOOP_TOKEN=$(mloop token -q)` — returned `<jwt>\n\nA new version…`, producing a 401 on the very serve instance the token was minted for (observed live: a 272-char "token" = 204-char JWT + appended notice), and `mloop predict --json` risked trailing non-JSON garbage. The notice is diagnostics, not command output, so it now writes to **stderr** (a dedicated `AnsiConsoleOutput(Console.Error)` console) — fixing every current and future machine-readable surface at once rather than suppressing per command.
- **`/predict` silent garbage-in-garbage-out: input rows sharing no column with the trained schema are now rejected with an actionable error (D20)**: `PredictionService` filled *every* schema column with its default when the caller's rows contained none of them (e.g. posting the envelope `{"rows":[...]}` instead of the documented bare JSON array — the whole payload became one row with a single unknown "rows" column). The model then emitted an all-zero score vector whose argmax fabricated a plausible-looking label, returned as **200 with `warnings: null`, `confidence: 0`** — indistinguishable from a genuine low-confidence prediction and actively misleading for trust-loop consumers (observed live against an image-classification model: alphabetically-first class returned for arbitrary garbage input). `PredictionService.Predict` now throws an `ArgumentException` naming the expected vs. provided columns when the overlap is empty (partial overlap keeps the existing default-fill behavior — that is legitimate), and the API maps caller-error `ArgumentException` to **400** instead of the blanket 500. Pinned by two `PredictionServiceTests` (zero-overlap throws with actionable message; partial overlap still predicts).

## [0.19.2] - 2026-07-05

### Changed
- **Production pointer is now single-sourced in `production/metadata.json`; the duplicate `registry.json` write path was removed (drift guard, no behavior change)**: "which experiment is in production" (plus its promotion-time snapshot — metrics/task/trainer/label) was written to *two* artifacts by every promote — `production/metadata.json` and the `production` entry of a sibling `registry.json` — carrying the same fields. Three readers then split across them: the Ops `FilePromotionManager` read `metadata.json` while the CLI `ModelRegistry.GetProductionAsync` and `ModelNameResolver` (mloop list) read `registry.json`. Two artifacts holding one fact could silently diverge — the same cross-artifact drift class (promote silently skipping the production backup) came from. A new Core authority `MLoop.Core.Storage.ProductionMetadata` (a typed view of `production/metadata.json`, co-located with `model.zip`) is now the sole source: all three readers consume it, `promote` no longer writes `registry.json`, and `ExperimentLayout.RegistryFileName` is removed. `GetProductionAsync`'s `ModelInfo` contract is unchanged (every field it returned lives in `metadata.json`), so API/cache/CLI consumers are unaffected. Non-destructive: pre-existing on-disk `registry.json` files are left as harmless stale sidecars (no reader consults them). A consistency guard test pins that after a promote the CLI readers agree on the pointer and `registry.json` is not recreated; `ProductionMetadata` round-trip/casing is covered directly. (Follow-up to the predict-path convergence; supersedes the earlier registry-name single-sourcing.)
- **Heteroscedastic regression band width is now single-sourced across both predict paths (drift guard, no behavior change)**: the per-row conformal half-width `q·(max(σ(x),0)+β)` was implemented twice — `PredictionService.ExtractRegressionRows` (serve `/predict` + CLI `--json`) resolved it through the `RegressionInterval.WidthFor` primitive, while `PredictionEngine.ApplyConformalBand` (CLI `mloop predict` CSV path) re-inlined the same formula in its `CustomMapping`. The two produced identical bands today, but the inline copy could silently drift from `WidthFor` and make the CSV and the serve JSON disagree on the band while every other test still passed — exactly the cross-path drift class the Single-Source Authorities doctrine exists to prevent (the constant-width band was already single-sourced via `interval.HalfWidth`; only the heteroscedastic branch was duplicated). `ApplyConformalBand` now calls `interval.WidthFor(σ)` instead of re-deriving `q`/`β`, so `RegressionInterval.WidthFor` is the sole authority for the band width. A new cross-path equivalence test (`CrossPathConformalBandTests`) builds a real heteroscedastic model and pins that `mloop predict` (CSV) and `PredictionService` (rows) emit identical per-row bands for the same model+input, so the two can no longer drift undetected. The broader `PredictionEngine`↔`PredictionService` divergence (CSV-batch vs. structured output, `InferColumns` vs. schema-driven loading, ranking/recommendation preserve-columns) is a legitimate divergence and stays as-is (no concrete driver — YAGNI).

## [0.19.1] - 2026-07-05

### Fixed
- **In-process capture→predict round-trip: `RunAsync`'s captured schema is now directly consumable by `PredictionService` (upstream-008)**: the natural in-process API path — `AutoMLRunner.RunAsync` → `result.Schema` → `PredictionService.Predict(rows, schema, model, task, label)` — failed for every tabular task, reported by an embedded `MLoop.Core` consumer (Forge). Two producer-side defects: (1) **vocabulary drift** — `CaptureInputSchema` wrote raw .NET type names (`"Single"`, `"Double"`, `"Int32"`, …) into `ColumnSchema.DataType`, while the consumers (`PredictionService.MapDataTypeToDataKind`, `CsvDataLoader.MapTrainedTypeToDataKind`, `CategoricalMapper`, `EnsureFeaturesColumn`) only understand the semantic vocabulary the CLI schema writer produces (`"Numeric"`/`"Categorical"`/`"Text"`/`"Boolean"`), so every numeric feature fell through the `_ => String` fallback and `Transform` threw (`Type 'String' is not supported by NAReplaceTransform`). The same drift class; the predict-side `"String"` tolerance was a symptom patch of this root cause. The vocabulary is now single-sourced in **`MLoop.Core.Models.SchemaDataTypes`** (constants + producer-side `FromRawType` + consumer-side `ToDataKind` with legacy raw-name tolerance) and both producers (Core `CaptureInputSchema`, CLI `TrainingEngine`) and all consumers reference it. (2) **merged-vector capture** — `InferColumns` merges adjacent same-kind CSV columns into one ranged vector (`Features`), and the loaded IDataView carries *no SlotNames annotation* for it (verified empirically), so the captured schema was `{Features: VBuffer, label}` with the named columns row-based predict needs irrecoverably lost. A new `IDataProvider.GetMergedColumnGroups()` (default-interface-method, null by default) lets `CsvDataLoader` expose the merged-range→CSV-header mapping it alone knows, and `CaptureInputSchema` expands the merged vector back into named `Numeric` columns; the existing `EnsureFeaturesColumn` (D8/D12) reassembles the vector at predict time, so no schema format change was needed. Side fix: the in-process categorical-values capture was dead code (it keyed on `RawType.Name == "String"`, but text columns' RawType is `ReadOnlyMemory<char>`) — string feature columns now correctly capture distinct values and upgrade to `Categorical`. Pinned by `SchemaDataTypesTests` (18) and `SchemaRoundTripTests` (4 — regression and anomaly-detection round-trips reproduce the reporter's exact failure RED→GREEN). CLI/serve behavior unchanged (the CLI persists its own `CaptureInputSchemaEnhanced` schema; `autoMLResult.Schema` is the fallback).

### Changed
- **DL task handlers isolated into `AutoMLRunner.DeepLearning.cs` (upstream-007 stage 1, no behavior change)**: the six TorchSharp/TensorFlow-backed handlers (image-classification, text-classification, sentence-similarity, ner, object-detection, question-answering) moved into a dedicated partial so the `Microsoft.ML.TorchSharp`/`Microsoft.ML.Vision` usings are confined to that file plus `ObjectDetectionEvaluator`. This is preparation for an optional `MLoop.Core.DeepLearning` package (requested by embedded tabular-only consumers whose self-contained publishes carry the unused managed DL assemblies): the future extraction is now a mechanical file move. Native DL runtimes were already task-gated at run time by `RuntimeManager.EnsureRuntimeForTask`; the managed-layer split is tracked in the project's roadmap.
- **`ConfidencePolicy` documents the regression-confidence usage boundary (doc-only, no behavior change)**: the normalized regression confidence (and the band width it derives from) measures a prediction's **magnitude uncertainty**, not its **decision-boundary risk** — and the two are anti-correlated. On a live KAMP anodizing-thickness regression set the Pearson correlation between band width and the prediction's distance from a fixed pass/fail threshold T was ≈ +0.88 (heteroscedastic variance scales with magnitude, so wide-band rows sit *far* from a mid-range T, not near it). Ranking rows by lowest confidence / widest band to escalate a threshold (pass/fail) decision therefore routes confidently-far-from-line rows and misses the near-boundary rows where decision errors actually live (measured escalation precision 0.00 for width/confidence ranking vs. recall 0.91 for a band-straddles-T predicate). A new `<remarks>` block on `ConfidencePolicy` states this boundary and directs decision-escalation consumers to the band-straddles-T signal (`lower &lt; T &lt; upper`, which needs the domain threshold T as input) instead of the scalar confidence. Prevents consumers (such as HoneAI and mloop-mcp) from misapplying the confidence contract to threshold decisions. (Measured on a live reliability-loop run.)

## [0.19.0] - 2026-07-04

### Fixed
- **`mloop serve` now works out-of-the-box from the installed `dotnet tool` — the `mloop` package bundles `MLoop.API` (D11)**: `mloop serve` launches the REST API as a `dotnet MLoop.API.dll` subprocess, resolving the assembly via `ServeCommand.FindApiAssembly` (search path #2 = `AppContext.BaseDirectory/MLoop.API.dll`, "for bundled deployments"). But the `mloop` tool package never contained `MLoop.API.dll`, so a plain `dotnet tool install -g mloop` produced a `serve` that could not start without a manual `MLOOP_API_PATH` override or a from-source build (friction ①, re-confirmed by a consumer on 0.18.3). The fix is pure packaging: a new `BundleApiIntoTool` target in `MLoop.CLI.csproj` publishes `MLoop.API` and copies **only the files it adds over the CLI's own output** (a build-time set difference by relative path) into the tool's `tools/<tfm>/any/` directory — 22 files, ~2.3 MB (`MLoop.API.dll`/`.deps.json`/`.runtimeconfig.json`, `appsettings.json`, and the ASP.NET-specific managed DLLs: JwtBearer, Swashbuckle, Serilog.AspNetCore, OpenApi, IdentityModel.Protocols). The heavy `Microsoft.ML` native runtimes (~400 MB across all RIDs) and the shared `MLoop.Core`/`DataStore`/`Ops` managed DLLs are already in the tool output, so they are **not** duplicated (a full-publish subdir bundle would have doubled them and blown NuGet's package-size limit). The set difference compares against `$(OutputPath)` (never mutated by the copy) so repeated local `dotnet pack`s are deterministic, and the separate `dotnet publish` invocation breaks the `MLoop.API → MLoop.CLI` ProjectReference cycle. This surfaced a latent transitive-dependency skew — the CLI graph resolved `Serilog 4.0.0` (via `Serilog.Sinks.Console`) while the API graph resolved `Serilog 4.3.0` (via `Serilog.AspNetCore`); with `Serilog.dll` shared by name the bundled API child failed to bind `Serilog 4.3.0.0`. A central `Serilog 4.3.0` pin in `Directory.Packages.props` (with `CentralPackageTransitivePinningEnabled`) aligns both graphs, eliminating the skew at the source. `serve` runs the API framework-dependent, so the **ASP.NET Core 10 runtime must be installed on the host** (self-containing it would re-duplicate the ML natives). Verified end-to-end: a `--tool-path`-isolated install of the packed tool, run in a fresh project outside the source tree with no `MLOOP_API_PATH`, served `GET /health` → `200 {"status":"healthy"}` with the bundled API child starting cleanly.

### Added
- **Regression prediction intervals (split-conformal)**: regression models now carry a distribution-free uncertainty band, giving the regression trust-loop the signal that classification gets from its confidence probability. At train time, `AutoMLRunner.ComputeConformalIntervals` derives split-conformal half-widths from the absolute residuals of the held-out test predictions (the same holdout used for metrics) — the finite-sample empirical quantile of `|Label - Score|` for the 80/90/95% levels, giving a marginal-coverage guarantee `P(|y - ŷ| ≤ q) ≥ level`. It is **model-agnostic** (works with whatever trainer AutoML selects, unlike ML.NET's trainer-locked quantile-regression forests, which would break the free trainer sweep the quality gate depends on) and persists as flat scalars in `metrics.json` (`interval_half_width_{80,90,95}`, plus `residual_std`) with no schema change. At predict time both paths surface the primary 90% band as `[Score - q, Score + q]`: `POST /predict` adds `scoreLowerBound`/`scoreUpperBound`/`intervalConfidence` to each regression row, and `mloop predict` adds `ScoreLowerBound`/`ScoreUpperBound` columns to the CSV. A single source (`RegressionInterval.FromMetrics`) decides which band both paths expose, so serve and CLI never drift. Backward-compatible: models without a stored band emit point estimates only.
- **Heteroscedastic (per-row) regression intervals (normalized split-conformal)**: the constant-width band above cannot triage — every row gets the same half-width, so band width carries no per-row signal (measured: recall@10% of the largest-error rows = 0.10, i.e. random). MLoop now fits an auxiliary residual model σ(x) and calibrates a normalized quantile so each prediction's band is `ŷ ± q·(max(σ(x),0)+β)` — wide where the model is locally uncertain, narrow where it is confident (Papadopoulos/Lei normalized conformal). `AutoMLRunner.ComputeNormalizedConformal` splits the held-out test set into two folds (σ fit on C1, q calibrated on C2) so marginal coverage is preserved, uses an SDCA aux model over the pre-featurized `Features` vector (no new trainer dependency, captures linear heteroscedasticity), and a β floor (p10 of C1 residuals) prevents zero-width bands. It persists as `residual-model.zip` beside `model.zip` plus flat scalars `norm_interval_q_{80,90,95}` and `interval_beta` in `metrics.json`; `promote` copies the σ-model into production. `RegressionInterval.FromMetrics` auto-detects the normalized keys and switches both predict paths to per-row widths, falling back to the constant band when the σ-model or its metrics are absent (fully backward-compatible). Validated on a real KAMP plating dataset (n=431): 426/431 distinct per-row widths, **recall@10% of large-error rows 0.10 → 0.23 (2.3×)** while empirical 90% coverage stayed valid (93.3%). HoneAI's regression trust-loop consumes the band width as its escalation confidence (`1 − min(halfWidth/|Score|, 1)`) — narrow band = trust, wide band = escalate.
- **Normalized confidence contract + `mloop predict --json`**: which output field carries a prediction's uncertainty — and how it maps to a `[0,1]` confidence — is MLoop task-family knowledge, but two consumers were independently re-deriving it from raw `probabilities`/`score` and drifting apart (e.g. one mapped the anomaly boundary distance and the other did not). MLoop now owns it: `MLoop.Core.Prediction.ConfidencePolicy` is the single authority (classification → max class probability, anomaly → decision-boundary distance `|score−0.5|·2`, regression → conformal band width normalized by `residual_std`, ranking/recommendation → the score), and `PredictionService` fills a new nullable `confidence` field on every prediction row. `POST /predict` exposes it automatically (rows are serialized directly), so consumers stop re-deriving it. Normalizing regression by `residual_std` (which MLoop has and consumers don't) is more principled and dataset-scale-stable than a `|Score|` heuristic. Separately, `mloop predict --json` emits the full structured prediction rows (same schema as the API, including `confidence`) to stdout — progress goes to stderr — routed through the same `PredictionService` as the API so the two never drift. This unblocks `mloop-mcp` from propagating structured predictions (it parsed scraped console text before) and lets middleware consume the confidence contract instead of re-implementing it. Additive and backward-compatible: the `confidence` field is nullable, and models/servers without it are handled by consumer fallbacks.

## [0.18.4] - 2026-07-03

### Fixed
- **serve `/predict` for binary-classification (and multiclass/regression)**: two cascading defects made `mloop serve` `/predict` fail for every AutoML tabular classification/regression model (the CLI `predict` path was unaffected). (1) The saved model expects a single `Features` vector input (how AutoML's `InferColumns` loads features), but `PredictionService` only built one for anomaly/clustering/time-series-anomaly → `500 "Could not find input column 'Features'"`. `RequiresFeaturesVectorInput` now also covers classification/regression/forecasting (guarded: no-op when a `Features` column already exists or no numeric features). (2) Binary models output `PredictedLabel` as a raw `Boolean`, but `ExtractClassificationRows` always read it with a String getter → `500 "Invalid TValue: ReadOnlyMemory<Char>, expected Boolean"`. The getter is now chosen by column type, and binary predictions expose both class probabilities (`{True, False}`) so max-probability confidence is correct for either class. Regression test added.
- **serve `/predict` for multiclass models with a numeric-looking class label (D14)**: found with a three-class set (class ids `"0"`/`"1"`/`"2"`). Two cascading type mismatches, the same shape as D12/D13. (1) `ResolveDataKind` unconditionally loaded a multiclass label as `String`, but when the label happens to be numeric-looking, train-time schema inference records `DataType=Numeric` and AutoML's fitted pipeline embeds `MapValueToKey` over a `Single`-typed column — the mismatch made `model.Transform` throw `500 "Could not apply a map over type 'Single' to column '<label>' since it has type 'String'"`. The multiclass/text/image-classification branch now respects the trained `col.DataType` (via the existing `MapDataTypeToDataKind`) instead of forcing `String`. (2) With that fixed, the model's own `PredictedLabel` key restores (via `MapKeyToValue`) to the same `Single` type it was trained on, but `ExtractClassificationRows` only had getters for `Boolean` and `String` → `500 "Invalid TValue: ReadOnlyMemory<Char>, expected Single"`. A `Single`-typed getter branch was added, rendering the numeric label with invariant-culture `ToString()` (e.g. `0f` → `"0"`, matching the original CSV value). Two `BuildTextLoaderOptions` unit tests plus an end-to-end `Predict_Multiclass_NumericLabel_MatchesTrainedSingleSchema` regression test (trains a real `MapValueToKey` → `LightGbmMulti` pipeline on a `Single` label) pin both halves. Live-reverified against that set (30/30 `/predict` 200, correct labels).
- **`mloop train` could silently save an uncalibrated binary model, permanently zeroing its confidence signal (D15)**: found on a binary set — AutoML chose `FastForestBinary` as the best trainer, which (unlike SDCA/LightGBM) emits a `Score` column but no `Probability`. Training already falls back to `EvaluateNonCalibrated` so metrics still compute, but the *saved* model — the exact one `mloop predict` and `mloop serve` load — stayed uncalibrated. Every downstream consumer reading `probabilities`/`Probability` for a confidence signal (HoneAI's `ConfidenceOf`, any future consumer of the API's `probabilities` field) got nothing, and confidence permanently collapsed to 0. Live impact: **100% of a 30-row review-escalation loop in a consuming service was escalated to the LLM** (every row) instead of the expected handful — the entire confidence-gated dual-check design silently degraded to "always ask the LLM" for this model. `AutoMLRunner` now appends a Platt calibrator (fit on the already-computed test-set predictions, which carry the `Score` the calibrator needs) to the returned model whenever its output lacks a `Probability` column, for both the AutoML and manual-SDCA-fallback binary paths. Two tests pin the behavior (`EnsureCalibratedModel_UncalibratedTrainer_AppendsPlattCalibratorRestoringProbability` reproduces the exact FastForestBinary shape and asserts the composed model's `Probability` is in `[0, 1]`; a passthrough test confirms an already-calibrated model is returned unchanged). Live-reverified on that set: CLI predict now exposes `Probability` (e.g. `0.9396` for a `Score` of `742.7`), and the share of predictions a consuming service sent on for review dropped from 30/30 to 0/30 with realistic confidence values (0.72–0.99).
- **Quality gate's degenerate-model detector missed the "always predicts the majority class" pattern when that majority is the positive label (D16)**: found on a binary set — a 2.9:1-imbalanced ("Slightly Imbalanced" — the analyzer's own guidance for this tier says "should handle this naturally") binary set trained (with the default `accuracy` optimization metric) to a model that predicted the majority class (`OK`) for **100% of 12,069 holdout rows**, i.e. zero recall on the minority (`NG`) class — yet `accuracy=0.747`, `f1_score=0.855`, `auc=0.772` all looked healthy and the model auto-promoted to production. `MetricPolicy.IsClassificationDegenerateModel`'s existing check (`accuracy > 0.5 && f1_score ≈ 0`) only catches the mirror case (always predicts the *negative* class) — F1 is computed on the positive class, so an always-positive model's F1 stays high (`≈ 2·prevalence/(1+prevalence)`) precisely when the majority is the positive label, which is the common real-world convention for pass/fail, OK/NG, healthy/anomaly QC data. The gate now also blocks when `accuracy > 0.5 && negative_recall ≈ 0` (`BinaryClassificationMetrics.NegativeRecall`, newly threaded into `AutoMLRunner`'s metrics dict alongside the existing `precision`/`recall`, for both the calibrated and `EvaluateNonCalibrated` paths, and both the AutoML and manual-SDCA-fallback binary trainers). Three tests pin the new branch (the exact metric shape, a healthy control, and a genuinely-bad-but-not-degenerate control). Live-reverified: retraining that set with the fix reproduced the identical degenerate metrics (`negative_recall=0.0000`, now visible in `mloop train`'s own metrics table) but auto-promotion was correctly blocked (`Model saved to staging`, no "promoted to production" — contrast with the pre-fix run, which promoted).

## [0.18.3] - 2026-07-01

### Added
- **`mloop token` — issue a JWT bearer token for the local serve API (D7)**: `mloop serve` requires authentication on every endpoint except `/health`, but there was no way anywhere (API, CLI, docs, tests) to *obtain* a token — so a freshly served model was unreachable and any legitimate client (e.g. an in-house consumer calling `/predict`) was blocked. The new `mloop token` command issues an HS256 JWT (`--role` for admin/write endpoints, `--subject`, `--expires-hours`, `--key` override, `--quiet` for scripting). It signs with a new single-authority `MLoop.Core.Security.DevJwtDefaults` (key/issuer/audience) that the API now also validates against, so issued tokens validate out of the box and the issuer↔validator can't drift. The API reads claims verbatim (`MapInboundClaims=false`, `NameClaimType="sub"`, `RoleClaimType="role"`) so the short `sub`/`role` claims authorize correctly (admin role included). Not for production auth — a local-serving convenience; production sets its own `Jwt:Key`. (A consuming service could not call the served model at all.)

### Fixed
- **`mloop train` misdetected a sorted binary/multiclass label as single-class when the minority class first appeared past row 1000 (D2)**: two label-inference sites in `TrainingEngine` sampled only the first 1000 data rows. `CollectDataStats` counted label classes inside a `rowCount <= 1000` guard, and `CollectCompleteCategoricalValues` — the full-file scan added for ordered data (BUG-R2-06) — filtered to `Purpose == "Feature"`, so it *skipped the label column*. On manufacturing data sorted OK-first with the NG tail beyond row 1000, the schema recorded `label: CategoricalValues=["OK"], UniqueValueCount=1` and `classCount=1`; the promotion quality gate derives its 1/N accuracy threshold from the label's `UniqueValueCount`, so a single-class reading corrupts the gate (anomaly is unaffected — unsupervised). Class counting now scans the full file, and the complete-values scan now includes the label column (regression labels are `Numeric`, not `Categorical`, so they remain excluded); text-feature detection stays sampled (a heuristic). Three regression tests pin full-file class counting and label/feature completion past the 1000-row boundary. (Contrast with DataLens's full-column scan.)
- **`mloop promote` wrote `bestTrainer: null` into `production/metadata.json` and `registry.json`, losing the trainer identity (D5)**: `ExperimentStore.SaveAsync` persists a `result` block (`bestTrainer` + `trainingTimeSeconds`) into the staging `metadata.json`, but `ExperimentStore.LoadAsync` never reconstructed it — it built `ExperimentData` with `Result` left null. So `ModelRegistry.PromoteAsync`, which reads `experiment.Result?.BestTrainer` for both the production metadata and the registry entry, always recorded null (observed for anomaly's `RandomizedPca (rank=2)`), even though the staging metadata on disk had the correct value — a writer↔reader round-trip drift. `LoadAsync` now reconstructs the result via a `ParseResult` helper (an in-progress/failed experiment with no result block, or `"result": null`, keeps `Result` null — no fabricated trainer). Two round-trip tests pin trainer preservation and the null-result case; a live promote confirmed production/registry now carry the real trainer.
- **`mloop serve` loaded a stale Debug build of the API in development, hiding fixes built into Release (D9)**: `ServeCommand.FindApiAssembly` collected the dev-build `MLoop.API.dll` candidates in `{ "Debug", "Release" }` order and returned the *first existing* one, so whenever both configurations were built, the Debug assembly always won — even a freshly rebuilt Release was ignored. During live testing this loaded a stale Debug API that lacked the D8 fix, forcing a manual `MLOOP_API_PATH=Release` workaround. Resolution now prefers the *most recently built* dev assembly (newest last-write-time wins), so a fresh Release build is picked automatically; the `MLOOP_API_PATH` override and the fixed deployment-location paths keep their existing precedence (only the ambiguous dev-build search changed). The selection policy is extracted to a pure, unit-tested `ServeCommand.NewestExisting` (filesystem access injected) with four tests pinning newest-wins in both directions, missing-candidate skipping, and the none-exist case.
- **REST `/predict` returned 500 for anomaly-detection (and clustering / time-series-anomaly) models — "Could not find input column 'Features'" (D8)**: these tasks train via a manual `Concatenate("Features", featureCols) → trainer(featureColumnName: "Features")` pipeline, so the saved model expects a single `Features` vector input. The CLI predict path gets this for free (its TextLoader/InferColumns produces a `Features` vector), but the shared `PredictionService` (used by `mloop serve`) loads the schema's individual named columns and so the model could not find `Features`, failing every served anomaly/clustering prediction with a 500. `PredictionService` now concatenates the numeric (non-label) feature columns into `Features` before `Transform` for exactly these manual-pipeline tasks (`RequiresFeaturesVectorInput`), matching the single-vector shape they were trained on; AutoML tasks (binary/multiclass/regression), whose models featurize named columns internally, are untouched. The selection is driven by `DataType`/label (not `Purpose`, which can be absent when the schema is deserialized from `config.json`), mirroring how anomaly/clustering pick feature columns at train time. A regression test trains a real RandomizedPca model expecting a `Features` input and asserts `PredictionService.Predict` succeeds from individual columns. Seen when serving an anomaly model (`/predict` answered 500). This is a concrete instance of the PredictionEngine↔PredictionService divergence.
- **`mloop serve` exited immediately out of the box — default Production environment rejected the default JWT key (D6)**: `ServeCommand` launched the child `MLoop.API` process with no environment set, so it defaulted to Production, where the startup guard (correctly) refuses the default JWT key and throws `Cannot start in Production with default JWT key` — making `mloop serve` unusable without manual `ASPNETCORE_ENVIRONMENT`/`Jwt:Key` configuration. `serve` (a localhost serving convenience) now defaults the child API to the Development environment when `ASPNETCORE_ENVIRONMENT` is unset, where the default dev key is allowed with a warning; production deployments still set the environment and a real key themselves. Seen when `serve` died on launch. The default key/issuer/audience are now single-sourced in `MLoop.Core.Security.DevJwtDefaults` (shared by the API validator and `mloop token`).
- **`mloop promote` silently skipped backing up the current production model, risking irrecoverable loss of the previous model**: the CLI `promote` command (and the REST `/promote` endpoint), when not given `--no-backup`, called `FilePromotionManager.BackupProductionAsync` to preserve the outgoing production model before overwriting it. But that method read the production experiment id from `model-registry.json` — a file written only by `FilePromotionManager.UpdateRegistryAsync`, which was unwired dead code (CLI/REST promote actually persist production state through `ModelRegistry` → `registry.json`). So `model-registry.json` never existed on a real project, the id lookup returned null, and the backup was silently skipped; `ModelRegistry.PromoteAsync` then overwrote `production/` with no backup, permanently losing the prior model. The backup now triggers off the production *directory's* presence (not a registry file) and reads the experiment id from the production model's own `production/metadata.json` (the artifact `ModelRegistry` actually writes on promote), falling back to a timestamp-labelled backup when metadata is absent — so an existing production model is always preserved. The dead promotion/comparison methods that hardcoded `model-registry.json` (`IModelComparer.CompareWithProductionAsync`/`FindBestExperimentAsync`, `IPromotionManager.EvaluatePromotionAsync`/`PromoteAsync`/`RollbackAsync`/`GetHistoryAsync`) are removed; `model-registry.json` no longer appears anywhere in code. Regression tests pin that backup triggers off the production directory and is labelled with the metadata experiment id. Found via the registry-name reconciliation.

### Changed
- **Extracted the CLI promotion-gate metric policy out of `ModelRegistry` into a dedicated `MetricPolicy` (pure refactoring, no public API change)**: `ModelRegistry` — whose responsibility is filesystem production deployment (`PromoteAsync`, `GetProductionAsync`, `registry.json` I/O) — also hosted four `public static` metric-policy helpers (`ResolveMetricKey`, `ResolveCanonicalMetricKey`, `GetMinimumMetricThreshold`, `IsClassificationDegenerateModel`), and `CompareCommand`/`TrainCommand` reached into the deployment registry purely to resolve metric keys and thresholds — an SRP leak (a command sorting experiments by metric had to depend on the production registry). The helpers move verbatim to a new `MLoop.CLI.Infrastructure.ML.MetricPolicy`, beside the other ML infrastructure; `ModelRegistry.ShouldPromoteAsync` and the two commands now consume `MetricPolicy`. The split keeps this knowledge CLI-side by design (it is promotion-gate *policy* — alias spellings, 1/N-baseline floors, the degenerate-classifier heuristic — not the shared domain facts in `TaskMetadata`/`MetricDirection`, which it composes). A dead private `ResolveMetricKey(string, Dictionary)` overload with no caller is removed. Behavior is byte-for-byte identical; the metric-policy unit tests (alias resolution, thresholds, degenerate detection) relocate from `ModelRegistryTests` to a new `MetricPolicyTests` mirroring the SUT, while the `ShouldPromoteAsync` promotion tests stay (they exercise the policy through the gate). Closes the CLI metric-policy-extraction proposal (roadmap §4.1).
- **Single-sourced the production registry filename so the writer and reader cannot drift (no behavior change)**: `ModelRegistry` (writes `registry.json` on promote) and `ModelNameResolver` (reads it back when listing models) each hardcoded `RegistryFileName = "registry.json"` independently — the same writer↔reader filename-drift shape that produced the dead path. Both now delegate to a new `ExperimentLayout.RegistryFileName`, and the stray `model.zip`/`config.json` literals in `PredictCommand` are likewise pointed at the `ExperimentLayout` authority. Closes the registry-name divergence noted in the 0.18.2 layout-consolidation entry.

## [0.18.2] - 2026-06-29

### Changed
- **Converged ML-metric knowledge and the experiment filesystem layout into single `MLoop.Core` authorities (pure refactoring, no public API change)**: two classes of cross-cutting constants had each been hardcoded across the CLI/Ops/API assembly boundary, the exact drift shape behind the metric-direction bug and the `experiments/` vs `staging/` mistake. (1) `TaskMetadata` (task→canonical metric) moved from `MLoop.CLI` to `MLoop.Core.Evaluation` beside `MetricDirection`, so the metric *name* and *direction* halves share one home that both CLI and Ops consume; the promotion-gate threshold/alias helpers stay in CLI (single-consumer policy, not domain facts). (2) A new `MLoop.Core.Storage.ExperimentLayout` is the one authority for the on-disk layout (`models`/`staging`/`production`/`model.zip`/`metadata.json`/`metrics.json`/`config.json`/`experiment-index.json`); the interim `OpsStorage` is removed, and every writer (`ExperimentStore`, `InitCommand`, `ModelRegistry`) and reader (the three Ops services, `predict`/`evaluate`, the API, the model-cache preloader) now references it — the `model.zip` literal alone had been duplicated across 8+ sites. Behavior is identical (all converged values are byte-for-byte the same); the change makes the cross-assembly drift class unrepresentable. New `ExperimentLayoutTests` pin the canonical values. (The Ops `model-registry.json` read path remains a known divergence from the authoritative `registry.json` — unwired dead code, tracked separately.)

### Fixed
- **`mloop evaluate` mis-loaded `String`-typed features and comma-bearing quoted fields — a silent drift from `mloop predict`**: the inference schema reconciliation that runs after `InferColumns` (override each feature's type from the trained schema, enable RFC 4180 quoting, split preserved group/user/item columns out of the merged Features range) was reimplemented independently in `PredictionEngine` and `EvaluationEngine`. Two fixes had landed on the predict path but never reached evaluate: the `"String"` raw-type-name case (so evaluate could not restore a feature training fitted as String) and `AllowQuoting = true` (so a test CSV with `"[1, 2, 3]"`-style quoted fields split mid-row and the feature-vector width drifted from training). This is the same "fix one inference path, the other drifts" shape. Both engines now call one shared `CsvDataLoader.ReconcileInferredSchemaForInference`, with the trained-type→`DataKind` mapping further extracted to `CsvDataLoader.MapTrainedTypeToDataKind` so predict's label-type alignment (which evaluate deliberately omits) shares the same table. The label stays each engine's own responsibility — predict aligns it to the schema and converts Boolean→String, evaluate applies task-specific (multiclass→String / regression→Single / binary string→bool) handling — a legitimate divergence the shared helper leaves untouched. New unit tests pin the helper contract (String override, quoting, label-untouched, preserved-column split); the existing evaluate/predict task-family integration tests guard against regression. Found by the structural review of the drift.
- **`mloop docker` generated a Dockerfile that failed `docker build`**: the generated Dockerfile ran `dotnet tool install --global mloop --version *`, but in a Dockerfile `RUN` the shell glob-expands the unquoted `*` to the working-directory file list (`mloop.yaml .mloop …`), so the build aborted with an invalid `--version` argument. The generator now emits `dotnet tool install --global mloop` (latest stable), which is both correct and the simplest form. A regression test asserts the generated Dockerfile contains no `--version *`.
- **`mloop sample create --model` crashed when any prediction had feedback recorded more than once**: `FileDataSampler` joined predictions to feedback with `feedback.ToDictionary(f => f.PredictionId, …)`, which throws `ArgumentException: An item with the same key has already been added` if two feedback entries share a prediction id. Feedback is append-only (`RecordFeedbackAsync` adds a new entry each call), so a user correcting a label — recording feedback twice for the same prediction — made `sample create --model` (the retraining-dataset builder) abort outright. The join now groups by prediction id and keeps the most recently recorded value (feedback entries now carry their timestamp through the load step). A regression test records duplicate feedback and asserts sampling succeeds and uses the corrected value.
- **The whole MLoop.Ops layer read experiments from a non-existent `experiments/` directory instead of `staging/`**: `FileModelComparer` and `FilePromotionManager` (alongside `TimeBasedTrigger`) each hardcoded `models/{name}/experiments/{expId}/...`, but MLoop stores experiments under `models/{name}/staging/{expId}/` (`ExperimentStore`). The user-facing consequence: the REST `/compare` endpoint (which calls `FileModelComparer.CompareAsync` → reads `experiments/{expId}/metrics.json`) threw `FileNotFoundException` on every real project, since the metrics actually live under `staging/`. `FilePromotionManager`'s experiment-reading methods (`PromoteAsync`/`EvaluatePromotionAsync`/`LoadMetricsAsync`) had the same mistake (currently reachable only via its own contract — the API `/promote` promotes through `IModelRegistry`, which was already correct — but fixed for correctness). The three services' duplicated literals are converged into a shared `OpsStorage` constant (`StagingDirectory`/`MetadataFileName`/`MetricsFileName`) so they cannot drift again. The Ops test fixtures, which had fabricated the non-existent `experiments/` layout (so the tests passed while the code was broken), now write the real `staging/` layout and thus validate against reality.
- **The REST `/trigger` endpoint always reported "no training history → retrain" because `TimeBasedTrigger` read the wrong experiment path**: it looked for training history under `models/{name}/experiments/{expId}/experiment.json`, but MLoop stores experiments under `models/{name}/staging/{expId}/metadata.json` (the documented MLOps layout — `ExperimentStore`). That directory never exists on a real project, so `GetLastTrainingTimeAsync` always returned null and the time-based trigger unconditionally recommended retraining (`"No training history found"`) even moments after a successful train. The unit tests passed only because their fixture fabricated the non-existent `experiments/.../experiment.json` layout. `TimeBasedTrigger` now reads `staging/{expId}/metadata.json`, and the test fixture writes the real layout so it validates against reality (a recent completed experiment now correctly yields *no* retrain). (`FileModelComparer` and `FilePromotionManager` shared the same `experiments/` mistake — fixed together above.)
- **`mloop feedback metrics` reported 0% accuracy (and `feedback list` showed all ✗) for regression and numeric-label models**: a prediction's output is logged as a JSON number when the model emits a number (regression, numeric class labels), but the CLI's `feedback add --actual-value` is always a string. The comparer matched two numbers or two strings but had no cross-type case, so a predicted `1` never matched an actual `"1"` — every numeric-output model's feedback accuracy collapsed to 0 regardless of correctness. `FeedbackValueComparer.ValuesMatch` now compares numerically (with tolerance) whenever both sides represent a number, including the number-vs-numeric-string case, and falls back to a culture-invariant textual comparison (which also lets a boolean prediction match an actual `"true"`). Pure string labels still compare case-insensitively and stay distinct (`"01"` ≠ `"1"`). A new end-to-end `CalculateMetricsAsync` test logs numeric predictions and string actuals and pins the accuracy; `FeedbackValueComparerTests` cover the cross-type cases (a reproduction confirmed accuracy was 0.0 before the fix).
- **`mloop logs`/`mloop feedback list`/`mloop feedback metrics` date filters (`--from`/`--to`) were off by the machine's UTC offset**: each command converted the user's date with `new DateTimeOffset(date, TimeSpan.Zero)` — forcing the typed day to UTC midnight — while timestamps are stored in UTC but *displayed* in local time. So in a non-UTC timezone the filter window was shifted: in KST (UTC+9) `--from 2026-06-29` actually started at 2026-06-29T09:00 local, silently excluding the first nine hours of the requested local day and leaking in the tail of the previous one — contradicting the local-time column the user reads. The three call sites each had their own copy of the conversion (drift risk). They now share one `DateRangeFilter.ToFilterRange` helper that interprets a bare date as the user's *local* calendar day (`--to` covers the whole day), matching the display. New `DateRangeFilterTests` assert the local offset (machine-timezone-independent). The REST `/logs` and `/feedback` endpoints are unaffected — they use `DateTimeOffset.TryParse`, which already honors explicit offsets and treats a bare date as local.
- **`mloop feedback list`'s "Match" column always showed ✗, contradicting `mloop feedback metrics` accuracy**: the predicted-vs-actual comparison existed in two drifted copies — `FileFeedbackCollector.ValuesMatch` (used by accuracy, *correct*: normalizes `JsonElement`, numeric tolerance, case-insensitive labels) and `FeedbackCommand.ValuesMatch` (used by the list table, *naive*: no `JsonElement` handling). Feedback values round-trip through JSONL and System.Text.Json materializes `object` as `JsonElement`, so at runtime the list compared two `JsonElement` structs via `object.Equals` — never equal across documents — and every row rendered a red ✗ even when the metrics command reported 100% accuracy off the very same entries. The unit tests missed it because they only ever passed CLR primitives (`42`, `"OK"`), never the `JsonElement` the code actually receives. Fixed by converging both call sites on one public `FeedbackValueComparer.ValuesMatch` in MLoop.DataStore (the feedback domain owner), mirroring the proven-correct collector logic; the naive CLI copy and the duplicate private collector copy are deleted. New `FeedbackValueComparerTests` exercise the real `JsonElement`-sourced types (a reproduction confirmed the old CLI copy returned `false` for equal `"OK"`/`"OK"` and `42`/`42` elements).
- **`ExperimentSummary.BestMetric` was the insertion-order-first stored metric, not the metric the experiment optimized**: `ExperimentStore` recorded `BestMetric = Metrics.Values.FirstOrDefault()`, so the reported score depended on dictionary insertion order rather than the experiment's canonical primary metric. It happened to be correct only because the primary metric was usually stored first; for any experiment whose metrics dictionary led with a different metric (e.g. a clustering run storing `davies_bouldin_index` before `average_distance`), `BestMetric` disagreed with its own `MetricName` — so `ExperimentRanking`, which trusts `MetricName` for direction but ranks by `BestMetric`'s magnitude, compared apples to oranges. `BestMetric` is now resolved by a shared `TaskMetadata.ResolvePrimaryMetricValue(metrics, configuredMetric, task)` helper — the configured metric if present, else the task's canonical primary (`TaskMetadata` already owned the metric *names*; it now owns *value* resolution too), else the first available — so the stored score always matches `MetricName`. `TrainingEngine.GetPrimaryMetricValue` (the probe-vs-main comparison) now delegates to the same helper, so the two can never diverge. No schema change (value computation only); existing experiment indexes are unaffected (the fix applies on next save). New `TaskMetadataTests` pin the resolver and a new `ExperimentStoreTests` case pins that a non-first canonical metric is selected. Closes the follow-up noted below.
- **`mloop status` and `mloop compare` (and the REST status endpoint) reported the worst experiment as "best" for lower-is-better tasks**: the best-experiment selection sorted `BestMetric` *descending unconditionally* in three places (StatusCommand, CompareCommand, the API `/status` handler), so for clustering (`average_distance`), forecasting (`mae`), and recommendation (`rmse`) — whose canonical metric is lower-is-better — it picked the experiment with the *highest* (worst) metric as best, contradicting the promotion gate. `ExperimentSummary` already carried `MetricName`, so the fix is a shared `ExperimentRanking` helper that orders by quality using that name plus the `MetricDirection` single source of truth; all three callers delegate to it. (The companion `BestMetric` canonical-value fix above closes the remaining gap where `BestMetric` could disagree with `MetricName`.) New `ExperimentRankingTests` pin lower- and higher-is-better selection.
- **`mloop compare` and `mloop evaluate` mis-ranked clustering models — the worse model was reported as "best"**: a metric's optimization direction (lower-is-better for errors/distances, higher-is-better for accuracy/auc/r²/ndcg) was hardcoded in four places — `ModelRegistry.IsErrorMetric` (the only complete copy), `EvaluateCommand.IsLowerBetterMetric`, `CompareCommand` (three inline copies), and `FileModelComparer.IsLowerBetterMetric` — and the latter three had drifted: they recognized only `rmse`/`mae`/`mse`/`loss` and were missing clustering's `average_distance` (clustering's *canonical* metric) and `davies_bouldin_index`, plus `mape`. So `mloop compare` sorting clustering experiments by `average_distance` ranked them ascending-is-worse — picking the model with the *largest* average distance (the worst clustering) as best — and evaluate's train-vs-test diff coloring was inverted for those metrics. The promotion gate (`ModelRegistry`) was already correct, so compare/evaluate even contradicted what would actually be promoted. The direction logic is now a single source of truth, `MLoop.Core.Evaluation.MetricDirection.IsLowerBetter`, that all four sites delegate to (lives in Core so MLoop.CLI and MLoop.Ops share it — the same convergence done for task→metric). A drifted test that asserted `root_mean_squared_error` was *not* lower-better (it contains "error" → it is) was corrected to match. New `MetricDirectionTests` pin every direction.
- **`mloop evaluate` crashed outright on ranking and recommendation models with "Could not find input column"**: a ranking model's pipeline references the group column individually (`MapValueToKey("GroupId", group_column)`) and a recommendation model maps the user/item columns to keys, so those columns must stay individually addressable at evaluate time. But `EvaluationEngine.LoadTestData` ran `InferColumns` *without* the `ApplyColumnPreservation` step that the train (`CsvDataLoader`) and predict (`PredictionEngine`) paths apply — so `InferColumns` merged the standalone group/user/item columns into the Features range, the column vanished, and `model.Transform` threw before evaluation even started. This is the exact evaluate-path twin of the predict-path fix, which added the shared `CsvDataLoader.ApplyColumnPreservation` helper to train and predict but left evaluate behind. `EvaluateAsync` now threads the trained group/user/item columns through `LoadTestData`, which applies the same preservation, so ranking and recommendation evaluation works end-to-end (the CLI and the REST `/evaluate` endpoint both pass all three columns). A new integration test (`EvaluateAsync_Ranking_PreservesGroupColumn_ReturnsNdcg`) builds a ranking model on CsvDataLoader-loaded data (so the column structure matches evaluate's) and pins that NDCG metrics come back.
- **`mloop evaluate`'s overfitting warning never fired for classification models**: `EvaluateCommand.DetectOverfitting` matched the literal task string `"classification"` with the metric key `"accuracy"`, but trained models store the CLI-canonical task string — `"binary-classification"` or `"multiclass-classification"` (saved verbatim from `--task`, no normalization). So the `task == "classification"` branch was never taken for any real model, and the "Model may be overfitting" warning was silently dead for every classification evaluation — doubly so for multiclass, whose primary metric key is `"macro_accuracy"`, not `"accuracy"`. The check now resolves the metric key from the actual stored task (regression→`r_squared`, binary→`accuracy`, multiclass→`macro_accuracy`, with `"classification"` kept as a legacy binary alias) and compares train-vs-test on that key, so the warning works for binary and multiclass as it already did for regression. Three regression tests pin the binary/multiclass cases the prior `"classification"`-only tests had missed.
- **`mloop evaluate` always reported Davies-Bouldin Index 0 for clustering models**: `EvaluationEngine.EvaluateClustering` called `Clustering.Evaluate` with only `scoreColumnName: "Score"` and no `featureColumnName` — and ML.NET only computes the Davies-Bouldin Index when the feature column is supplied. So `mloop evaluate` on any clustering model reported a constant `davies_bouldin_index 0.0000`, giving the user no real cluster-quality signal. This is the exact evaluate-path twin of the predict-path fix, which fixed the identical omission in `AutoMLRunner`'s K-search (where the constant-0 DBI had silently disabled the optimal-K selection). The clustering pipeline concatenates features into `"Features"` (same as training), so passing `featureColumnName: "Features"` restores real DBI computation. Verified on synthetic 3-cluster data: DBI now reports a finite positive value (~0.3) and `cluster_count` is 3; a new regression test (`EvaluateAsync_Clustering_ComputesNonZeroDaviesBouldinIndex`) pins it.

## [0.18.1] - 2026-06-28

### Changed
- **Centralized the task→primary-metric mapping into a single `TaskMetadata` source of truth**: the canonical metric each ML.NET task optimizes was duplicated across three drifting switch statements — `ModelRegistry.DefaultMetricForTask` (promotion gate), `InitCommand`'s yaml template (`metricExample`), and `TrainingEngine.GetPrimaryMetricValue` (probe-vs-main selection) — plus a hand-maintained allowlist in `ValidateCommand.ValidMetrics`. That duplication let two defects through: init wrote `auto` for a task with a canonical metric, so the gate silently skipped, and validate's allowlist fell out of sync with init. They now all read from one `TaskMetadata` table; adding a task in one place keeps every consumer consistent. Converging the table also resolved latent drift in the more-correct direction: `init` now writes `metric: micro_accuracy` for `text-classification` (was `auto` — the same shape), the promotion gate now resolves a canonical metric for `clustering`/`ranking`/`forecasting`/`recommendation`/`time-series-anomaly` so production comparison uses the right metric (blocking is unchanged — those are error/threshold-less metrics), and `validate` accepts every task's canonical metric by deriving the allowlist from `TaskMetadata.AllPrimaryMetrics` so it can never drift again. Pure refactoring (no public API change); 28 new tests pin the converged behavior. (Track 1 tech-debt; roadmap §4 D4.)
- **Upgraded DataLens 0.13.0 → 0.13.1 — restores predictive feature importance for numeric targets**: DataLens 0.13.0's `FeatureAnalyzer` left the target column inside the permutation-importance feature matrix, so a model predicted the target from itself and zeroed every real feature's importance — forcing `mloop analyze importance` onto its honest structural fallback (`method=structural`) for numeric targets. The consumer-side guard kept the output non-misleading, but the true predictive signal was unavailable. DataLens 0.13.1 excludes the target from the matrix (fixed in-session per the local-submodule fast-dev-cycle), so numeric-target importance now reports `method=permutation`. Verified end-to-end on a numeric-target manufacturing set (target `M_X`): `method` flips `structural`→`permutation`, `KWh` correctly ranks ≈0 (matching the finding that dropping it left R² unchanged), 총도금시간/평균온도 rank top. The degenerate-fallback guard is retained as defense-in-depth. (.)
- **`mloop analyze <aspect>` data-file argument is now optional, defaulting to the project's configured train data**: every analyze subcommand required an explicit `<data-file>` positional, while the rest of the CLI (`train`, `info`) defaults to the project's `data.train` (else `datasets/train.csv` discovery) when omitted. The inconsistency was agent-hostile: in a live agent feature-engineering run the agent — instructed to always pass the project path — put the *project directory* in `dataFile` and burned five tool calls recovering before it found `datasets/train.csv`. `analyze` now reuses `TrainDataValidator.ResolveDataFileAsync` (the same resolver `train` uses), so `mloop analyze profile` with no path analyzes the project's train data; an explicit path still overrides. The MCP `mloop_analyze` bridge mirrors this — `dataFile` is no longer a required parameter (pass `projectPath` so the default resolves). Read-only contract unchanged.

### Fixed
- **`mloop predict` failed on ranking and recommendation models with "Could not find input column"**: a ranking model's pipeline starts with `MapValueToKey("GroupId", group_column)` and a recommendation model maps the user/item columns to keys, so those columns must stay individually addressable at predict time. But `InferColumns` (used by the predict loader) merges adjacent numeric columns into one ranged Features vector, so the standalone `query_id` / `user_id` / `item_id` columns vanished and `model.Transform` threw — every ranking and recommendation model's train→predict slice was broken. The training loader already guards against this by splitting preserved columns (group/user/item, preFeaturizer columns) back out of the merged range; that logic is now a shared `CsvDataLoader.ApplyColumnPreservation` helper, and the predict path calls it too — `PredictCommand` reads the trained group/user/item columns from the experiment config and threads them through `PredictionEngine`. The user/item columns are now also persisted in `ExperimentConfig` (the group column already was). Classification/clustering predict are unaffected (they pass no preserve columns). Verified end-to-end: ranking predict now emits per-row scores and recommendation predict emits per (user, item) rating scores.
- **Clustering's optimal-K auto-search was silently inert — it always picked the largest K, and reported Davies-Bouldin Index 0**: the K-search trains KMeans for `k=2..maxK` and is meant to select the K with the lowest Davies-Bouldin Index (which, unlike average-distance, balances cluster separation and cohesion to find the *natural* K). But `Clustering.Evaluate` was called with only `scoreColumnName: "Score"` and no `featureColumnName` — and ML.NET only computes the Davies-Bouldin Index when the feature column is supplied. So DBI came back a constant `0`, the `useDbi = dbi > 0` branch was never taken, and the search fell back to average-distance, which decreases monotonically with K and therefore *always* selected the search ceiling (e.g. k=10 for 3 obvious clusters). Users silently got an over-segmented model and a meaningless `DAVIES BOULDIN INDEX 0.0000` in the metrics. Passing `featureColumnName: "Features"` to `Clustering.Evaluate` restores real DBI computation and thus the intended K-search. Verified on synthetic 3-cluster data: `num_clusters` now selects 3 (was 10) and DBI reports a real value (~0.26); a new integration test (`ClusteringKSearchRegressionTests`) pins both.
- **`mloop predict` crashed on clustering models with "Metadata KeyValues does not exist"**: the predict path restores original class names by applying `MapKeyToValue` to a key-typed `PredictedLabel` — correct for classification (whose key, produced by `MapValueToKey`, carries a `KeyValues` annotation mapping ids back to label strings). But clustering's KMeans also emits `PredictedLabel` as a key (the cluster id 1..k) with **no** `KeyValues` annotation, so `MapKeyToValue` threw and `mloop predict` failed outright for every clustering model — the train→promote→predict slice was broken end-to-end. The guard now applies `MapKeyToValue` only when the column actually has a `KeyValues` annotation (new shared `PredictionService.HasKeyValues`). The exact same restore logic was duplicated in both predict paths — `PredictionService` (Core) and the CLI's `PredictionEngine` (what `mloop predict` runs) — and both had the bug; both now call the one shared guard so they cannot drift. Verified end-to-end: clustering predict now emits cluster ids, multiclass still restores class names (`High`/`Low`), binary is unaffected (its `PredictedLabel` is a boolean, never a key).
- **`mloop validate` did not check task-specific required fields that `train` mandates; a parallel orphan validator that did was dead and drifted**: the live `ValidateCommand` (what `mloop validate` runs) never validated that a `forecasting` model has a `horizon`, a `ranking` model has a `group_column`, or a `recommendation` model has `user_column`/`item_column` — all required at train time (`AutoMLRunner` throws without them), so a project missing them passed `validate` and then failed `train`. A *second* config validator, `ConfigValidator.Validate(MLoopConfig)` ("extracted from ValidateCommand for testability"), did contain these checks — but nothing in production ever called it; only its own tests did. Kept alive solely by tests, it had drifted from the live path: its task allowlist had lost the three NLP tasks (`sentence-similarity`/`ner`/`question-answering`), its unsupervised set had lost `time-series-anomaly`, and it still carried the label bug. The unique required-field checks were ported into the live `ValidateCommand` (with tests), and the orphan `Validate`/`ValidateModel`/`ValidateLabelInCsv`/`ValidTaskTypes` were removed — only the genuinely live `ConfigValidator.ValidatePrepSteps` (used by `PrepRunCommand`) remains. `init` writes a default for each field (`horizon: 10`, `group_column: query_id`, `user_column`/`item_column`), so a freshly-initialized project still validates clean; the new errors only fire when a field is removed. Found via the task-classification duplication audit that the fix motivated.
- **`mloop validate` errored "Label column is required" on valid unsupervised projects, and `mloop train` rejected label-less `time-series-anomaly` — a drifted task-set duplication**: the unsupervised, label-optional task set (`anomaly-detection`, `clustering`, `time-series-anomaly` — `CsvDataLoader` loads a dummy label when none is given so every column becomes a feature) was hardcoded as three separate inline `HashSet`s in `ConfigMerger`, `InitCommand`, and `TrainCommand`, and the sets had **already drifted**: `TrainCommand`'s copy omitted `time-series-anomaly`, so a label-less ts-anomaly project that `init`/merge accept failed `train`'s required-field guard. `ValidateCommand` had no notion of the concept at all and unconditionally required a label, so `mloop validate` reported a hard error on a perfectly valid label-less clustering/anomaly project that `mloop train` runs fine — the same train↔validate contradiction shape. All four now read one source of truth, `AutoMLRunner.RequiresLabel(task)` (sibling to `SupportsPreFeaturizer`/`IsTimeSeriesTask`; unknown tasks conservatively require a label), removing the three inline sets and both drift bugs. Supervised tasks (regression/binary/multiclass/forecasting/ranking/recommendation) still require a label.
- **`mloop validate` did not surface that `test_split` is silently ignored for time-series tasks**: forecasting and `time-series-anomaly` feed the full series to training and hold out the last `horizon` rows internally (a random split would break temporal order — `AutoMLRunner` ignores `config.TestSplit` for these tasks), yet `mloop init` writes a uniform `test_split: 0.2` into every project's yaml and `validate` reported "Training settings ✓" without comment. A user configuring forecasting reasonably expects a 20% holdout but gets `horizon` rows (e.g. 10 of 365) — a silent no-op the project's "no silent failures" principle forbids. `validate` now emits an informational warning for time-series tasks that `test_split` has no effect (they use a temporal `horizon` holdout instead), while still erroring on an out-of-range value (a real typo) and leaving tabular-task behavior unchanged. The `forecasting | time-series-anomaly` classification is centralized as `AutoMLRunner.IsTimeSeriesTask` (sibling to `SupportsPreFeaturizer`) and consumed by both the runner's split branch and `validate`, so the two cannot drift.
- **`mloop validate` flagged its own task-default metrics as "Unknown"**: `ValidateCommand.ValidMetrics` listed only user-facing aliases (`accuracy`, `auc`, `f1`, `r2`, `rmse`, …) and omitted the canonical metrics that `mloop init` writes and that AutoML / the promotion gate actually use — so `mloop validate` warned `Unknown metric 'macro_accuracy'` on a freshly `init`-ed multiclass project (and likewise `micro_accuracy` for image/text, `r_squared` for regression). `ModelRegistry.DefaultMetricForTask` returns exactly these (`multiclass→macro_accuracy`, `image/text→micro_accuracy`, `regression→r_squared`), so validate contradicted init/train — a false warning that, in a live agent feature-engineering run, the agent repeatedly dismissed as "a pre-existing config problem." `ValidMetrics` now also includes the canonical forms (`macro_accuracy`, `micro_accuracy`, `r_squared`, `log_loss`, `f1_score`); a Theory test pins every task-default metric as accepted so the two lists cannot silently diverge again. (The deeper fix — centralizing task→metric knowledge into one `TaskMetadata` source so the allowlist *derives* from it — was since done, see Changed above.)
- **`mloop analyze profile` did not surface ID/index columns that `train` already warns about**: `train` detects strictly-increasing integer columns (`CsvDataLoader.DetectMonotonicColumns`) and warns they are likely ID/index features causing leakage/overfitting — but `analyze profile`, the agent's "eye," was silent: its envelope reported only `uniqueCount`, and `importance` ranks such a column by mutual-info (a *keep* signal), so an LLM FE-loop agent had no basis to apply its "drop ID/index" rule. In a live agent multiclass run the agent received a clean EDA yet judged "no ID/index columns," missing `ncWorkCount` (uniqueCount = row-count, values 1..N). `MapProfile` now accepts the monotonic-column list (reusing the exact detector `train` uses, so the two stay consistent) and emits a `likely-index: <col> (strictly increasing integers; exclude to avoid leakage)` flag plus a `likely-index` count in the summary; the console renders it via the shared `env.Flags` path. Additive — `monotonicColumns` defaults to none, so callers and the JSON shape are unchanged otherwise. Verified E2E on that set: `1 likely-index` / `likely-index: ncWorkCount`.
- **`mloop features select --drop` silently recorded non-existent column names**: `--drop` passed its column list straight to `FeatureSelector.Drop`, which added an `ignore` override for *any* name — including a column that isn't in the data. So a typo, or an LLM agent's hallucinated column name, produced a *valid-looking but wrong* policy: the phantom override is a no-op at train time while the column the user/agent actually meant stays a feature. (`--keep` was already safe — it computes the complement against the real header.) Observed in a live agent binary feature-engineering run: the agent dropped `검사항기`/`검사항목` when the real columns were `검사호기`/`검사모드`, and the tool accepted both. `features select --drop` now validates requested columns against the train-data header (new pure `FeatureSelector.PartitionByHeader`, case-sensitive to match train-time override-key lookup): unknown columns are skipped with a warning (surfaced in the console and in the `--json` envelope's `warnings`), and only real columns are recorded. Best-effort — when no train data is resolvable, the prior unconditional behaviour is kept.
- **Experiment `metadata.json` recorded a hardcoded, stale MLoop version**: `ExperimentStore.SaveAsync` wrote `versions.mLoop = "0.2.0"` for every experiment regardless of the actual tool version (currently 0.18.0), so the experiment record — meant to make a run reproducible — misreported the very tool that produced it. It now records the real version via `UpdateChecker.GetCurrentVersion()` (the assembly informational version with the `+commitHash` suffix stripped, the same source `mloop --version` uses). The `mlNet = "5.0.0"` entry is accurate and unchanged.
- **`mloop analyze distribution` flagged low-cardinality/categorical columns as "highly-skewed"**: skewness is mathematically defined for any numeric column, but for a binary/categorical column stored as numbers (e.g. a 1/2 rectifier id) it merely reflects the class balance — not an actionable distribution shape. The flag (`highly-skewed: 정류기 (skew=-1.14)`) misled a downstream agent into reasoning about a meaningless transform (observed in a live agent run: the agent copied the false skew note into its EDA summary). `MapDistribution` now takes per-column cardinality (from MLoop's own `ComputeColumnStats`, the same scan `profile` uses) and suppresses the highly-skewed flag for columns with fewer than 3 distinct values; the per-column `skewness` value is still reported, only the actionable *flag* is gated. Backward compatible when cardinality is unavailable (flags any |skew|>1).
- **`mloop analyze importance --label <col>` ranked the label against itself and surfaced target-agnostic structural variance instead of predictive importance**: the command requires a label — implying a target-aware ranking — but mapped DataLens's target-agnostic `Features.Importance` (a variance/condition-number structural score computed over the *full* numeric matrix). Two consequences: (1) the label column appeared in its own ranking, usually at rank #1 (`top = M_X` where `M_X` is the target), and (2) features were ranked by structural variance, not predictive relevance — on a manufacturing set, `KWh` ranked #2 structurally yet contributed nothing to the model (dropping it left R² byte-identical at 0.9402), so an agent/user trusting the ranking would mis-prioritize feature engineering. `AnalyzeJson.RankImportance(FeatureReport, label)` now (a) **always excludes the label** from the ranking, (b) **prefers target-aware sources** — permutation (numeric target) → mutual-info → ANOVA-F (categorical target) — over structural, (c) falls back to structural with an honest `method` tag when the target-aware source is **degenerate** (all-zero among non-label features — DataLens currently leaves the target in the feature matrix, letting a model predict the target from itself and zeroing every real feature's permutation importance; tracked as a DataLens issue), and (d) emits a `method` field (`permutation`/`mutual-info`/`anova-f`/`structural`) so consumers know what the ranking means. Structural diagnostics (condition number, low-variance/high-correlation counts) are still surfaced. Both the `--json` envelope and the console table now share `RankImportance`, so they stay consistent (`InfoCommand`'s deep-analyze rendering is unchanged).

## [0.18.0] - 2026-06-26

### Added
- **`mloop prep plan` / `mloop features select` — declarative policy commands (Phase 2)**: record feature-engineering decisions in `mloop.yaml` without touching data. `prep plan --set type[:method] [--columns c1,c2] [--remove type] [--list] [--name model]` upserts prep steps (keyed by type+columns, idempotent) and shows each step's leakage category (✓ fold-safe / ⚠ leak / ℹ csv-stage); `features select --drop <cols> | --keep <cols> | --reset [--name model]` edits column include/exclude via `ColumnOverride{Type:"ignore"}` (`--keep` computes the complement against the train-data header, label always kept). Both commands accept `--json` for a structured envelope (each prep step reports its leakage `category`/`foldSafe`; features reports the resulting `ignored` columns) so AI agents can read the result programmatically. Statistical fit still happens fold-internally at train time; these commands only edit the config. `validate` now surfaces informational model-class context for scaling steps on tasks where AutoML uses the preFeaturizer (informational, not a hard gate). `mloop.yaml` saving now omits null fields for clean round-trips.

## [0.17.0] - 2026-06-25

### Fixed
- **`mloop validate` under-reported prep leakage on tasks that ignore the preFeaturizer (T-B)**: `InspectPrepLeakage` only flagged the always-leaky transforms (`median` fill, `rolling`, `resample`) and was task-agnostic, so it stayed silent on `normalize`/`scale`/`fill-mean` for tasks whose AutoML pipeline ignores the `preFeaturizer` (clustering, anomaly, ranking, recommendation). At train time those steps are CSV-baked globally — leaking test statistics — and `PrepRouter` already warns; `validate` now mirrors that task-aware routing (`AutoMLRunner.SupportsPreFeaturizer`) and emits the same `UnsupportedTaskLeakageWarning`, so `validate` and train agree. PreFeaturizer-category steps on binary/multiclass/regression remain correctly silent (fitted fold-internally). `ValidateModelConfig` passes the model's task through `ValidatePrepSteps`.
- **`mloop analyze` crashed serializing non-finite statistics (e.g. `importance` on multicollinear data)**: `AnalyzeJson.Serialize` used System.Text.Json's default number handling, which throws on `NaN`/`±Infinity`. The `importance` aspect's `conditionNumber` is infinite precisely when features are collinear — the very condition the aspect exists to diagnose — so `mloop analyze importance` (and any aspect emitting a non-finite double) exited with `positive and negative infinity cannot be written as valid JSON` instead of producing output. A new `FiniteDoubleConverter` (registered on the analyze serializer) writes non-finite doubles as JSON `null`, applied centrally to every `double`/`double?` field. Chosen over `JsonNumberHandling.AllowNamedFloatingPointLiterals`, which would emit `Infinity`/`NaN` tokens that are invalid JSON and break strict parsers such as the MCP bridge's `JSON.parse`. The human-readable `flags` entry still reports the infinite condition number, so the multicollinearity signal is preserved while the numeric field stays valid JSON.

### Added
- **`mloop analyze <aspect>` — granular, read-only EDA command group**: decomposes `mloop info --analyze`'s one-shot deep analysis into per-aspect subcommands — `profile` (types/null%/cardinality/constant columns), `correlation` (high-correlation pairs + multicollinearity), `importance` (feature ranking, requires a label), `outliers` (count/rate/isolation-forest threshold), and `distribution` (skewness/kurtosis/normality tests). Each aspect computes only its slice via DataLens `AnalysisOptions`, and `--json` emits a structured `{aspect, available, summary, data, flags}` envelope for agent/LLM consumption. Read-only: never mutates the data file or `mloop.yaml`. (Agent-driven data-enhancement roadmap, Phase 1.)

### Changed
- **Upgraded FilePrepper 0.6.0 → 0.7.0 and DataLens 0.4.0 → 0.13.0** (umbrella version-governance alignment). DataLens's `AnalysisOptions`/`AnalysisResult` surface is backward-compatible (additive); FilePrepper 0.7 adds auto encoding detection, skip-rows, and constant-column removal. Security transitive pins re-verified (0 vulnerable packages).

## [0.16.3] - 2026-06-25

### Fixed
- **`prep:` statistical transforms leaked test statistics into training**: a `mloop.yaml` `prep:` step that fits a statistic over the data (`normalize`, `scale`, `fill-mean`) was applied to the *entire* dataset and baked into the CSV before AutoML's train/validation split — so each cross-validation fold trained on parameters (min/max, mean, std) computed from rows it would later be evaluated against. The raw→AutoML path was always safe (ML.NET's built-in featurizers fit fold-internally), but adding `prep:` reintroduced leakage. Statistical transforms are now routed to ML.NET AutoML's `preFeaturizer` estimator, which the AutoML contract fits *inside* each fold, eliminating the leak. New `PrepStepClassifier` (classifies each step as preFeaturizer / csv-bake / unsupported), `PrepFeaturizerBuilder` (statistical step → ML.NET estimator), and `PrepRouter` (routing + shared leakage warning), wired through `TrainingConfig.PreFeaturizer` → `AutoMLRunner` (three injection sites, task-aware via `SupportsPreFeaturizer`) and `TrainCommand.ApplyPrepAsync`. Transforms ML.NET can't express fold-internally (`median`, `rolling`, `resample`) remain CSV-baked but now emit an explicit leakage warning, and `mloop validate` gained `InspectPrepLeakage` to surface residual-leakage steps ahead of training. Two compounding gaps were caught in review and fixed before release: preFeaturizer-produced columns were dropped by `InferColumns` merging (crashing real training until `preserveColumns` retention was added), and statistical prep was silently dropped on non-classification/regression tasks (now task-aware via `AutoMLRunner.SupportsPreFeaturizer`). Found via deep-research + code verification of the agent-driven feature-engineering design (V2 leakage hypothesis confirmed against MLoop source).
- **Global runtime cache mistaken for a project root, breaking relative paths under `$HOME`**: after `mloop runtime install` creates the global DL-runtime cache at `~/.mloop/runtimes`, the user-profile directory contains a `.mloop` directory. `ProjectDiscovery.FindRoot` identified a project root solely by the presence of a `.mloop` directory, so walking up from *any* directory under `$HOME` matched that cache and treated `$HOME` itself as the project root. Relative data paths were then resolved against `$HOME` — e.g. `mloop info data.csv` run in a folder that actually contains `data.csv` failed with a `File not found` naming a path under the home directory rather than the file the command was pointed at. `ProjectDiscovery` now excludes the runtime-cache root (the user-profile directory) from project detection — a directory impossible to use as a project anyway, since its `.mloop` would collide with the cache. The established "`.mloop` directory marks a project" contract is otherwise preserved.

## [0.16.2] - 2026-06-24

### Fixed
- **Misleading "Data file not found" when a directory is passed to `predict`**: pointing image-classification `predict` at a folder of images reported `Data file not found` even though the directory exists, because the path was only checked with `File.Exists`. It now diagnoses the directory honestly — `Expected a CSV file but got a directory` — and, for image classification, explains that predict consumes a CSV with an `ImagePath` column while a labelled image directory belongs to `evaluate`. (Full directory-input prediction remains a separate, demand-driven feature.)
- **Image-classification quality gate skipped, promoting non-converged models**: a non-converged image model (micro-accuracy below the 1/N random baseline) auto-promoted to production with only a warning, while tabular tasks were correctly blocked. Three compounding gaps: (1) `mloop init --task image-classification` wrote `metric: auto` (the init template's fallthrough), and `ShouldPromoteAsync` computed the threshold from the raw `auto`/alias string — which has no entry in the threshold table — so the gate branch was silently skipped; (2) the directory-based input schema never recorded the label's class count, so even a resolved metric had no 1/N floor; (3) degenerate-model detection keys off `f1_score`, which image classification doesn't emit (only `accuracy`/`micro_accuracy`/`log_loss`). Fixes: `init` now emits `micro_accuracy` for image classification; `ModelRegistry.ResolveCanonicalMetricKey(metric, task, keys)` falls back to the task's canonical metric when the project metric is `auto`, and the gate now derives both the threshold and the error-direction from the *resolved* canonical key (also closing a latent `auto`/alias inconsistency for tabular tasks); `BuildDirectoryInputSchema` populates the label's `UniqueValueCount` from the class-folder count via the new `ImageDirectoryLoader.CountClasses`. A binary image model at micro-accuracy 0.43 (< 0.5) is now blocked; a 6-class model at 0.90 (> 0.167) still promotes.
- **Metric-alias mismatch broke auto-promotion and `compare` sorting**: a non-default optimization metric alias — `--metric f1`, `r2`, `log-loss`, or multiclass `accuracy` — silently failed lookups against the stored metrics dictionary, which uses canonical keys (`f1_score`, `r_squared`, `log_loss`, `micro_accuracy`). Two symptoms shared one root cause:
  - **Auto-promotion**: `ModelRegistry.ShouldPromoteAsync` looked up `experiment.Metrics["f1"]`/`ContainsKey("f1")` and returned `false` at its first branch, so a quality-gate-passing model was left unpromoted with no error (only `mloop list` showing `Production: 0` revealed it).
  - **`mloop compare --sort f1`**: the alias wasn't in the metric-name set, so the sort and the "best experiment" recommendation silently fell back to the first metric (e.g. accuracy) instead of f1.

  A shared `ModelRegistry.ResolveMetricKey(metric, availableKeys)` normalizer now maps aliases to the stored key actually present (exact-match first, then `f1`→`f1_score`, `r2`→`r_squared`, `log-loss`→`log_loss`, `accuracy`→`micro_accuracy`/`macro_accuracy`), returning null when none match. `ShouldPromoteAsync` uses it for the quality gate and production comparison (falling back to promoting a quality-gated model when the key is absent on either side); `CompareCommand` uses it for `--sort`/config-metric resolution.

## [0.16.1] - 2026-06-23

### Fixed
- **`evaluate` encoding gap**: `mloop evaluate` read the test CSV as forced UTF-8 instead of running it through `EncodingDetector` like `train`/`predict`, so CP949/EUC-KR files (most KAMP data) with Korean column names were garbled — schema validation reported spurious "missing columns / not UTF-8", and `EvaluationEngine` could not find the label column even though training accepted the same file. Both `SchemaValidator` and `EvaluationEngine.LoadTestData` now delegate to `EncodingDetector.ConvertToUtf8WithBom`, matching the loaders.
- **`evaluate` feature-dimension mismatch**: `EvaluationEngine.LoadTestData` reimplemented test-data preprocessing and diverged from `train`/`predict` — it did not strip unnamed/index columns or the DateTime/constant/sparse columns the trained schema marks as `Exclude`, so the rebuilt feature vector was wider than the model (e.g. `expected Vector<Single,114> got 123`) and `Transform` threw. It now mirrors prediction: `CsvDataLoader.RemoveIndexColumns` + the new shared `CsvDataLoader.RemoveExcludedColumns`.

### Changed
- **Inference preprocessing unified (root cause of two predict/evaluate divergences)**: `predict` and `evaluate` each hand-rolled their test-data preprocessing and diverged from each other and from `train`. The sequence is now a single shared `InferenceDataPreprocessor.Prepare` (encoding → flatten multiline → remove index → schema-driven exclude / data-dependent fallback), which `PredictionEngine` and `EvaluationEngine` both call. This collapses the divergence that produced both and closes two gaps it had hidden: multiline-quoted-field flattening and constant-column removal were present in `train` but missing from both inference paths, and `predict`'s hand-rolled UTF-8 BOM check read CP949 as UTF-8 (the class survived in `predict` even after `evaluate` was fixed). `predict` now handles CP949 test files, multiline CSVs, and constant columns identically to `train`/`evaluate`.
- **`RemoveExcludedColumns` shared (DRY)**: the schema-driven excluded-column removal that `PredictionEngine` kept private is promoted to `CsvDataLoader.RemoveExcludedColumns(path, excludedNames)`, joining its sibling `Remove*` helpers; both the prediction and evaluation paths now call it.
- **Security: pinned transitive `System.Security.Cryptography.Xml`** to `10.0.9` via central-package transitive pinning, resolving the high-severity NU1903 advisories (GHSA-37gx-xxp4-5rgx, GHSA-w3x6-4m5h-cxqf) pulled in through `FilePrepper → EPPlus 8.5.0`.
- Doc-comment cref fix (`ObjectDetectionEvaluator`, CS1574) and de-flaked `PerformanceTests.ReproducibilityOverhead` (ratio-based threshold instead of an absolute ms-difference that was fragile under CPU contention).

## [0.16.0] - 2026-06-22

### Added
- **Object detection — `predict` (detections output)**: `mloop predict` on an object-detection model reads an image directory (COCO/YOLO, auto-detected) and emits per-image detections — class label, confidence score, and bounding box (`x0 y0 x1 y1`) — as JSON (`predictions/<model>-detections-<ts>.json`), with a per-class count and per-image preview. The new `ObjectDetectionPredictor` (Core) extracts detections from the scored data view, the structural twin of `ObjectDetectionEvaluator`.
- **Object detection — `evaluate` (mAP)**: `mloop evaluate` scores an object-detection model with mean Average Precision via ML.NET's built-in `EvaluateObjectDetection` (`ObjectDetectionEvaluator` → `map_50` / `map_50_95`), rather than a hand-rolled IoU/AP implementation. `EvaluationEngine` loads the image directory, transforms, and scores; `EvaluateCommand` accepts an image directory and skips CSV schema validation.
- **Image classification — `evaluate` over a directory**: `mloop evaluate` now evaluates an image-classification model over a labelled image directory (folder = label), reporting multiclass accuracy — previously evaluation only accepted a CSV. The directory-based evaluate path is generalized across image classification and object detection via `DataLoaderFactory`.

### Changed
- **`DataProviderBase` extraction**: the `SplitData` / `ValidateLabelColumn` / `GetSchema` / `GetRowCount` duplication across the five data loaders (`Csv`, `Image`, `Coco`, `Yolo`, `ObjectDetection`, ~220 lines) is unified into a `DataProviderBase` abstract class; each loader implements only `LoadData`. Directory-loader label matching is now `OrdinalIgnoreCase` (matching `CsvDataLoader`), and row counting falls back to a cursor when `GetRowCount` is null.
- Directory-dataset resolution for evaluate/predict is centralized in `DatasetDiscovery.FindDirectoryDataset` (object detection → `datasets/coco` → `datasets/yolo` → `datasets`; image classification → `datasets/images` → `datasets`), mirroring `train`'s convention.

## [0.15.0] - 2026-06-21

### Added
- **Image classification — end-to-end working**: `ImageDirectoryLoader` consumes a `datasets/images/<class>/` layout (folder name = label) with TensorFlow transfer learning (ResNet v2 50). `train` → `promote` → `predict` now complete on real data. `mloop init --task image-classification` scaffolds the directory layout. Verified e2e on a KAMP folder=label dataset (5/5 correct on the held-out test images).
- **Object detection — input path**: `CocoDataLoader` (COCO JSON, `bbox` → `x0 y0 x1 y1`) and `YoloDataLoader` (YOLO `images/` + `labels/*.txt`, normalized → absolute via image dimensions), dispatched by `ObjectDetectionDataLoader` with COCO/YOLO auto-detection. Wired through `RunObjectDetectionAsync` (LoadImages + MapValueToKey + bounding-box column) and the `train`/`init` CLI (`datasets/coco/`, `datasets/yolo/`). Evaluation honestly reports object-detection metrics as not-yet-supported (mAP pending) rather than mis-scoring.
- **On-demand DL runtime management**: `mloop runtime install/list/remove` for the TensorFlow (image) and libtorch (object detection / NLP) native runtimes, downloaded on demand and loaded transparently when a DL task runs.

### Fixed
- **DL runtime install/load chain**: `mloop runtime install` crashed on every path — a thread-affine `Mutex` released across `await` threw `ApplicationException` (and masked the real error), the torch version coordinate 404'd / mismatched the TorchSharp ABI, and TorchSharp's native wrapper (`LibTorchSharp.dll`) was not on the search path. Replaced the mutex with a cross-process file lock, pinned libtorch to the binding's `2.2.1.1`, and exposed both the runtime cache and the app's `runtimes/<rid>/native` directory to the native loader.
- **Native DL runtime not loaded on inference paths**: image/object-detection `predict`, `evaluate`, and `serve /predict` crashed with `DllNotFoundException` because the native runtime was registered only on the training path. ML.NET resolves the native library while deserializing the model, so a new shared `RuntimeManager.EnsureRuntimeForTask(taskType)` (no-op for tabular tasks) is now invoked before every model load — training, CLI predict, evaluate, serve, and model-cache preload.
- **Directory-schema label type**: the image/OD schema stored its label `dataType` as the raw `"String"`, which fell through `PredictionEngine`'s type-override default and was read as `Single`, breaking the model's `MapValueToKey` at predict time. The directory schema now uses MLoop's canonical vocabulary (`Text` for the image path, `Categorical` for the label), and `PredictionEngine` tolerates `"String"` defensively.
- **Misleading prediction/evaluation diagnostics**: "feature vector dimension mismatch" messages wrongly attributed the cause to text/value distribution drift. Saved transformers embed their fitted featurizers, so the real cause is a prediction-data column-structure/type mismatch; the four affected messages were corrected.

## [0.14.2] - 2026-06-19

### Fixed
- **IPreprocessingScript contract drift**: public preprocessing examples (`examples/preprocessing-scripts/01–07`), the tutorial/docs code blocks, and MLoop's own `PreprocessingScriptGenerator` referenced types that do not exist in the source — `PreprocessingResult`, `PreprocessingContext`, `context.GetTempPath()` — and the dead bare `MLoop.Extensibility` namespace. The authoritative contract is `Task<string> ExecuteAsync(PreprocessContext)` returning the produced CSV path. Root cause: none of these artifacts live in a csproj, so the build never compiled them and they drifted from the contract that `ScriptLoader` compiles standalone at runtime (no implicit/global usings). Generator-produced scripts therefore failed to compile/load, and copy-pasting the examples broke for consumers.
  - `PreprocessingScriptGenerator` now emits the real contract and accumulates `currentPath` so the returned path always exists (also fixes a latent missing-file return on the encoding-only path).
  - `PreprocessContext` gains null-safe `GetMetadata<T>`/`HasMetadata`, matching `HookContext`/`MetricContext`.
  - Examples 01–07 unified to the real contract; `04_data_cleaning` drops the external CsvHelper dependency in favor of the injected `ctx.Csv` (`ICsvHelper`).
- **`mloop preprocess --help`** now documents the two paths: the default path runs `IPreprocessingScript` files in `.mloop/scripts/preprocess/`, while `--incremental` runs the detector-based rule-discovery workflow.

### Added
- Regression guards that compile artifacts through the real `ScriptLoader`: generated scripts (`PreprocessingScriptGeneratorTests`) and the shipped example files (`ExampleScriptsCompilationTests`), making the examples first-class compile targets.

## [0.14.1] - 2026-06-19

### Fixed
- **ScriptLoader missing BCL references**: user scripts (detectors/hooks/metrics) referencing `Regex` failed to compile (`The type name 'Regex' could not be found ... add a reference`) because `System.Text.RegularExpressions` — a separate assembly, not `System.Private.CoreLib` — was absent from the compilation reference set. Added `System.Text.RegularExpressions` and `System.Text.Json` (with single-file-publish DLL fallbacks). Removed the dead `GetScriptOptions()` code path (the live path is `CompileAndCacheAsync`).
- **RuleApplier silent-success**: all 9 rule-application strategies were no-ops yet reported `Success=true`, so `mloop prep` emitted a "cleaned" dataset byte-for-byte identical to the input while claiming the rules were applied. Introduced `RuleApplicationStatus` (`Applied`/`NotImplemented`/`Failed`); unimplemented strategies now surface `NotImplemented` (`Success=false`) with a clear reason, and the incremental workflow warns when no rows were actually modified. (Built-in application strategies and any custom-apply extension remain backlog.)

## [0.14.0] - 2026-06-19

### Added
- **Pluggable pattern detectors**: `IPatternDetector` implementations can now be contributed by consumer apps via `.mloop/scripts/detectors/*.cs` (auto-discovery), mirroring the existing hooks/metrics extension mechanism. Detectors run alongside the built-in 7 in the incremental preprocessing rule-discovery engine — no core modification required.
  - `ScriptDiscovery.DiscoverDetectorsAsync()` + `GetDetectorsDirectory()`; `InitializeDirectories()` now also creates `detectors/`.
  - `RuleDiscoveryEngine` accepts optional injected custom detectors (DI), combined with the built-ins (backward compatible).
  - `ScriptLoader` exposes MLoop.Core + Microsoft.Data.Analysis to compiled scripts so detectors can reference `DataFrameColumn`, `DetectedPattern`, `PatternType`.
  - `mloop preprocess --incremental` wires discovered detectors into the engine (zero-overhead when the directory is absent).

## [0.11.0] - 2026-03-20

### Added
- **Auto-sampling for large datasets**: `mloop train --max-rows N` with task-aware strategy (stratified for classification, random for others)
- `--sampling-strategy` and `--seed` options for explicit sampling control
- `sample` step type in `mloop prep` pipeline (DataPipelineExecutor)
- Shared PredictionService engine (MLoop.Core.Prediction) used by both CLI and API
- API `/predict` endpoint with real prediction (replacing placeholder)
- SSA forecasting predict via model Transform

### Fixed
- EvaluateCommand Boolean/String label mismatch for multiclass
- PredictCommand fails for unsupervised tasks with empty label
- Spectre.Console markup escaping in ServeCommand output

### Changed
- FilePrepper dependency upgraded 0.5.0 → 0.6.0 (StripCarriageReturn support)
- ConfigureAwait(false) applied to all library async code
- CLI test coverage expanded (17/25 commands covered)

### Validated
- 89 KAMP datasets tested, 0 new bugs
- All 15 ML.NET task types implemented and verified
- 1,595 tests passing, 0 warnings, 0 errors

## [0.10.1] - 2026-03-15

### Fixed
- VectorDataViewType feature detection
- GetRowCount null handling with CountRows helper
- Unsupervised label skip in data validation
- InitCommand updated to allow all 15 task types
- DataQualityValidator updated for unsupervised learning

## [0.10.0] - 2026-03-12

### Added
- ML.NET full 15 task types: Anomaly Detection, Clustering, Ranking, Forecasting (SSA), Time-Series Anomaly, Recommendation, Image Classification, Object Detection, Text Classification, Sentence Similarity, NER, Question Answering
- `mloop runtime` command for on-demand DL runtime management (TorchSharp, TensorFlow)

## [0.6.1-alpha] - 2026-03-10

### Added
- Composite text-likeness heuristic (`LooksLikeText`) for column type detection: average token count, string length, and high-cardinality patterns prevent log messages from being misclassified as categorical
- Text-likeness reclassification in `mloop info` output for consistent info/train behavior
- MCP `mloop_predict`: `unknownStrategy` parameter (auto/error/use-most-frequent/use-missing)
- MCP `mloop_train`: `testSplit`, `noPromote`, `dropMissingLabels` parameters
- 7 unit tests for `LooksLikeText` covering log messages, short codes, numeric IDs, etc.

### Fixed
- Text columns with repeated values (low unique ratio) incorrectly classified as Categorical, causing OneHotEncoding instead of FeaturizeText and prediction failures on unseen text
- Training Configuration display showing "Test Split: 20%" when `--balance` pre-split already isolates test data (now shows "Pre-split (filename)")
- Hidden columns in prediction output selection
- Label inference heuristic and unused data scanner scope
- mloop-mcp submodule: DEP0190 warning, evaluate command, init fixes

### Changed
- Column type detection upgraded from simple 50% unique-ratio threshold to composite heuristic
- MCP-CLI parameter parity improved for predict and train tools

## [0.6.0-alpha] - 2026-02-27

### Added
- `mloop prep run` command for standalone YAML pipeline execution
- Prediction preview (first 5 rows) and distribution display in `mloop predict`
- Data summary and production model comparison in `mloop train`
- Trainer name, metric name, and relative timestamps in `mloop list`
- YAML prep pipeline integration in `mloop predict` (automatic preprocessing)
- Prep step validation and CSV label column check in `mloop validate`
- Centralized error suggestions across all CLI commands (ErrorSuggestions)
- 5 new DataPipelineExecutor operations: extract-date, parse-datetime, normalize, scale, fill-missing
- Pipeline tests for all 14 preprocessing step types
- `mloop status` command with config summary and latest prediction display
- Backup and promotion history in `mloop promote`
- FilePromotionManager for filesystem-based model promotion
- Phase 1 hook/metric extensibility in ScriptDiscovery and AutoMLRunner

### Fixed
- ServeCommand TFM discovery for .NET 10
- DataQualityAnalyzer bug with empty datasets
- PerformanceTests scalability test reliability
- TrainCommand nullable warnings
- Datetime columns auto-excluded from training features
- File I/O optimization in PredictCommand and InfoCommand
- HITL workflow session IDs now shared across decisions in a single workflow execution
- Version consistency: removed hard-coded version from MLoop.Extensibility

### Changed
- FilePrepper integrated via submodule with project reference
- Improved error messages with actionable suggestions and context
- Dead code cleanup and standardized Phase 1 TODO comments
- Assembly version used for accurate SemVer display

## [0.5.1-alpha] - 2025-12-20

### Added
- Self-update system (`mloop update`)
- YAML-based preprocessing pipeline configuration

### Fixed
- ARM64 build targets removed (unsupported by ML.NET)
- NuGet CLI tool publishing disabled in favor of GitHub Releases
- RuntimeIdentifiers conflict with dotnet pack

## [0.5.0-alpha] - 2025-12-15

### Added
- FilePrepper CLI integration for data preprocessing
- Class imbalance detection and `--balance` option
- Custom script extensibility (hooks, metrics, preprocessing)
- Roslyn-based script compilation with DLL caching

### Fixed
- Prediction CSV output formatting
- Cache directory creation for compiled DLLs

## [0.4.0] - 2025-11-01

### Added
- REST API server (`mloop serve`)
- Docker file generation (`mloop docker`)
- Feedback collection system (`mloop feedback`)
- Data sampling utilities (`mloop sample`)
- Retraining trigger evaluation (`mloop trigger check`)

## [0.3.0] - 2025-10-01

### Added
- Multi-model support with namespaced directories
- Experiment promotion workflow (`mloop promote`)
- Dataset profiling (`mloop info`)
- Prediction logging (JSONL)

## [0.1.0] - 2025-09-01

### Added
- Initial release
- ML.NET AutoML training (`mloop train`)
- Prediction with production model (`mloop predict`)
- Experiment management (`mloop list`)
- YAML configuration (`mloop.yaml`)
- Filesystem-based state management

[Unreleased]: https://github.com/iyulab/MLoop/compare/v0.59.1...HEAD
[0.59.1]: https://github.com/iyulab/MLoop/compare/v0.59.0...v0.59.1
[0.59.0]: https://github.com/iyulab/MLoop/compare/v0.58.0...v0.59.0
[0.58.0]: https://github.com/iyulab/MLoop/compare/v0.57.4...v0.58.0
[0.57.4]: https://github.com/iyulab/MLoop/compare/v0.57.3...v0.57.4
[0.57.3]: https://github.com/iyulab/MLoop/compare/v0.57.2...v0.57.3
[0.57.2]: https://github.com/iyulab/MLoop/compare/v0.57.1...v0.57.2
[0.57.1]: https://github.com/iyulab/MLoop/compare/v0.57.0...v0.57.1
[0.57.0]: https://github.com/iyulab/MLoop/compare/v0.56.0...v0.57.0
[0.56.0]: https://github.com/iyulab/MLoop/compare/v0.55.2...v0.56.0
[0.55.2]: https://github.com/iyulab/MLoop/compare/v0.55.1...v0.55.2
[0.55.1]: https://github.com/iyulab/MLoop/compare/v0.55.0...v0.55.1
[0.55.0]: https://github.com/iyulab/MLoop/compare/v0.54.1...v0.55.0
[0.54.1]: https://github.com/iyulab/MLoop/compare/v0.54.0...v0.54.1
[0.54.0]: https://github.com/iyulab/MLoop/compare/v0.53.1...v0.54.0
[0.53.1]: https://github.com/iyulab/MLoop/compare/v0.53.0...v0.53.1
[0.53.0]: https://github.com/iyulab/MLoop/compare/v0.52.0...v0.53.0
[0.52.0]: https://github.com/iyulab/MLoop/compare/v0.51.0...v0.52.0
[0.51.0]: https://github.com/iyulab/MLoop/compare/v0.50.0...v0.51.0
[0.50.0]: https://github.com/iyulab/MLoop/compare/v0.49.1...v0.50.0
[0.49.1]: https://github.com/iyulab/MLoop/compare/v0.49.0...v0.49.1
[0.49.0]: https://github.com/iyulab/MLoop/compare/v0.48.0...v0.49.0
[0.48.0]: https://github.com/iyulab/MLoop/compare/v0.47.0...v0.48.0
[0.47.0]: https://github.com/iyulab/MLoop/compare/v0.46.0...v0.47.0
[0.46.0]: https://github.com/iyulab/MLoop/compare/v0.45.1...v0.46.0
[0.45.1]: https://github.com/iyulab/MLoop/compare/v0.45.0...v0.45.1
[0.45.0]: https://github.com/iyulab/MLoop/compare/v0.44.0...v0.45.0
[0.44.0]: https://github.com/iyulab/MLoop/compare/v0.43.0...v0.44.0
[0.43.0]: https://github.com/iyulab/MLoop/compare/v0.42.0...v0.43.0
[0.42.0]: https://github.com/iyulab/MLoop/compare/v0.41.0...v0.42.0
[0.41.0]: https://github.com/iyulab/MLoop/compare/v0.40.0...v0.41.0
[0.40.0]: https://github.com/iyulab/MLoop/compare/v0.39.0...v0.40.0
[0.39.0]: https://github.com/iyulab/MLoop/compare/v0.38.0...v0.39.0
[0.38.0]: https://github.com/iyulab/MLoop/compare/v0.37.1...v0.38.0
[0.37.1]: https://github.com/iyulab/MLoop/compare/v0.37.0...v0.37.1
[0.37.0]: https://github.com/iyulab/MLoop/compare/v0.36.0...v0.37.0
[0.36.0]: https://github.com/iyulab/MLoop/compare/v0.35.0...v0.36.0
[0.35.0]: https://github.com/iyulab/MLoop/compare/v0.34.0...v0.35.0
[0.34.0]: https://github.com/iyulab/MLoop/compare/v0.33.0...v0.34.0
[0.33.0]: https://github.com/iyulab/MLoop/compare/v0.32.0...v0.33.0
[0.32.0]: https://github.com/iyulab/MLoop/compare/v0.31.0...v0.32.0
[0.31.0]: https://github.com/iyulab/MLoop/compare/v0.30.0...v0.31.0
[0.30.0]: https://github.com/iyulab/MLoop/compare/v0.29.1...v0.30.0
[0.29.1]: https://github.com/iyulab/MLoop/compare/v0.29.0...v0.29.1
[0.29.0]: https://github.com/iyulab/MLoop/compare/v0.27.1...v0.29.0
[0.27.1]: https://github.com/iyulab/MLoop/compare/v0.27.0...v0.27.1
[0.27.0]: https://github.com/iyulab/MLoop/compare/v0.26.0...v0.27.0
[0.26.0]: https://github.com/iyulab/MLoop/compare/v0.25.0...v0.26.0
[0.25.0]: https://github.com/iyulab/MLoop/compare/v0.24.0...v0.25.0
[0.24.0]: https://github.com/iyulab/MLoop/compare/v0.23.2...v0.24.0
[0.23.2]: https://github.com/iyulab/MLoop/compare/v0.23.0...v0.23.2
[0.23.0]: https://github.com/iyulab/MLoop/compare/v0.22.1...v0.23.0
[0.22.1]: https://github.com/iyulab/MLoop/compare/v0.22.0...v0.22.1
[0.22.0]: https://github.com/iyulab/MLoop/compare/v0.21.1...v0.22.0
[0.21.1]: https://github.com/iyulab/MLoop/compare/v0.21.0...v0.21.1
[0.21.0]: https://github.com/iyulab/MLoop/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/iyulab/MLoop/compare/v0.19.3...v0.20.0
[0.19.3]: https://github.com/iyulab/MLoop/compare/v0.19.2...v0.19.3
[0.19.2]: https://github.com/iyulab/MLoop/compare/v0.19.1...v0.19.2
[0.19.1]: https://github.com/iyulab/MLoop/compare/v0.19.0...v0.19.1
[0.19.0]: https://github.com/iyulab/MLoop/compare/v0.18.4...v0.19.0
[0.18.4]: https://github.com/iyulab/MLoop/compare/v0.18.3...v0.18.4
[0.18.3]: https://github.com/iyulab/MLoop/compare/v0.18.2...v0.18.3
[0.18.2]: https://github.com/iyulab/MLoop/compare/v0.18.1...v0.18.2
[0.18.1]: https://github.com/iyulab/MLoop/compare/v0.18.0...v0.18.1
[0.18.0]: https://github.com/iyulab/MLoop/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/iyulab/MLoop/compare/v0.16.3...v0.17.0
[0.16.3]: https://github.com/iyulab/MLoop/compare/v0.16.2...v0.16.3
[0.16.2]: https://github.com/iyulab/MLoop/compare/v0.16.1...v0.16.2
[0.16.1]: https://github.com/iyulab/MLoop/compare/v0.16.0...v0.16.1
[0.16.0]: https://github.com/iyulab/MLoop/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/iyulab/MLoop/compare/v0.14.2...v0.15.0
[0.14.2]: https://github.com/iyulab/MLoop/compare/v0.14.1...v0.14.2
[0.14.1]: https://github.com/iyulab/MLoop/compare/v0.14.0...v0.14.1
[0.14.0]: https://github.com/iyulab/MLoop/compare/v0.11.0...v0.14.0
[0.11.0]: https://github.com/iyulab/MLoop/compare/v0.6.1-alpha...v0.11.0
[0.6.1-alpha]: https://github.com/iyulab/MLoop/compare/v0.6.0-alpha...v0.6.1-alpha
[0.6.0-alpha]: https://github.com/iyulab/MLoop/compare/v0.5.1-alpha...v0.6.0-alpha
[0.5.1-alpha]: https://github.com/iyulab/MLoop/compare/v0.5.0-alpha...v0.5.1-alpha
[0.5.0-alpha]: https://github.com/iyulab/MLoop/releases/tag/v0.5.0-alpha
