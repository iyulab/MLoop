# panel-forecasting

How the ways `panel-forecasting` can write its label (`panel.label_form`) compare, through the product: `mloop train`, `mloop promote`, `mloop predict <history.csv>`. The tables are generated; nothing is downloaded.

```bash
dotnet publish tools/MLoop.CLI -c Release -o <folder>
python benchmarks/panel-forecasting/label_forms.py --mloop <folder>/mloop --jobs 5 --out results.csv
```

Needs Python with numpy. A cell (one table, one seed, one form) trains one model of ten trials and makes four forecasts, in about half a minute; the whole run takes about ten minutes with `--jobs 5`.

Each table has 30 series over 730 days with a known-ahead promotion. The model forecasts 14 days from each of four later days, given the values up to that day.

- **WAPE** - summed absolute error over summed values: the large series decide it.
- **MASE** - each series' mean absolute error over that of repeating the last week within its training rows, averaged over the series: every series counts alike.

## Results

Means of three seeds (`max_trials: 10`; `mae`, and `rmse` for the intermittent table), WAPE / MASE:

| table | mean of last 7 days | `scaled` | `difference` | `ratio` |
|---|---|---|---|---|
| drift - levels walk, similar sizes | 0.023 / 1.09 | 0.017 / 0.81 | 0.017 / 0.80 | 0.018 / 0.84 |
| growth - by shares, sizes 10 to 1000 | 0.180 / 2.16 | 0.075 / 0.88 | 0.099 / 1.17 | 0.075 / 0.90 |
| growth-closed - the same, some series closed for weeks | 0.179 / 2.07 | 0.081 / 0.94 | 0.089 / 1.18 | refused |
| shift - levels jump | 0.174 / 1.64 | 0.073 / 0.67 | 0.077 / 0.72 | 0.069 / 0.64 |
| sizes - 1 to 10,000, noise in proportion | 0.205 / 1.12 | 0.124 / 0.68 | 0.135 / 6.80 | 0.128 / 0.69 |
| counts - Poisson, mean 1 to 8 | 0.428 / 0.82 | 0.367 / 0.71 | 0.367 / 0.71 | refused for one seed of three |
| intermittent - mostly zeros | 1.467 / 0.98 | 1.427 / 0.97 | 1.406 / 0.95 | refused |

- `scaled` is the default: it is never refused, and where series differ in size it is as good as `ratio`. `difference` learns in the series' own unit, so the largest series decide what is learned: on `sizes` the small ones were forecast far worse than by their last week.
- What it costs: about 1 % more error than `difference` on `drift` and 2 % on `intermittent`; `ratio` was 5 % better on `shift`.
- On `intermittent` answering zero has a WAPE of 1.000: no form is of use there.
- Two more were measured and not kept. The value itself (no level) had 34 % more WAPE than `difference` over all tables. Dividing by the mean absolute change over a season instead of the mean absolute value was within 1 % of `scaled` over all tables, and is harder to read.

Limits: generated tables of one shape each, three seeds, a season of 7 and a horizon of 14.

## The season of the year (`long_season`)

`settings.py` compares `long_season: 0` with `long_season: 364`: 20 series, four later days to forecast from, ten trials, two seeds. `yearly` gives every series one pattern of the year, `yearly-phase` each its own, `none` and `drift` have none. WAPE:

| horizon | days of history | table | without | with | change by seed |
|---|---|---|---|---|---|
| 28 | 1000 | yearly | 0.083 | 0.088 | +8%, +3% |
| 28 | 1000 | yearly-phase | 0.113 | 0.112 | -13%, +14% |
| 28 | 1000 | none | 0.082 | 0.082 | -0%, +0% |
| 28 | 1000 | drift | 0.087 | 0.086 | -1%, +0% |
| 112 | 730 | yearly | 0.115 | 0.110 | -6%, -1% |
| 112 | 730 | yearly-phase | 0.188 | 0.130 | -30%, -31% |
| 112 | 730 | none | 0.084 | 0.084 | -0%, +0% |
| 112 | 730 | drift | 0.106 | 0.105 | +0%, -1% |
| 112 | 1000 | yearly | 0.092 | 0.097 | +6%, +5% |
| 112 | 1000 | yearly-phase | 0.190 | 0.128 | -39%, -26% |
| 112 | 1000 | none | 0.085 | 0.085 | +0%, -0% |
| 112 | 1000 | drift | 0.104 | 0.105 | +1%, -0% |

- 112 days ahead it lowered the error by 26 to 39 % in every cell where each series has its own phase. Where all series share the pattern the month of the target date already carries it, and the change ran from -6 % to +6 %. Without a season of the year it costs nothing.
- 28 days ahead, each series with its own phase, one seed gained 13 % and the other lost 14 %.
- From 560 days, 112 days ahead, only the period tested has a year before it: the model kept does not learn that period and the setting changed nothing, so it is refused there. With `refit: true`, which learns it, the error where each series has its own phase fell by 39 % and 43 %.
- It is not read unless asked for, since what it is worth depends on the table; training says when the history is long enough to try it.
- The mean of the last long season was measured as a third column and not kept: over six tables WAPE was 0.161 without it and 0.173 with it.

## Fitting again on every row (`refit`)

`settings.py --setting refit` compares the model that was measured (`refit: false`, the default) with the same settings fitted again on every row (`refit: true`): two seeds, the rest as above. WAPE:

| horizon | days of history | table | measured | fitted again | change by seed |
|---|---|---|---|---|---|
| 28 | 365 | yearly | 0.150 | 0.148 | -2%, -1% |
| 28 | 365 | yearly-phase | 0.121 | 0.120 | +3%, -5% |
| 28 | 365 | none | 0.083 | 0.083 | +1%, +0% |
| 28 | 365 | drift | 0.086 | 0.086 | -0%, +0% |
| 112 | 500 | yearly | 0.137 | 0.153 | +7%, +17% |
| 112 | 500 | yearly-phase | 0.244 | 0.251 | +2%, +3% |
| 112 | 500 | none | 0.086 | 0.087 | +1%, +1% |
| 112 | 500 | drift | 0.107 | 0.107 | -0%, +1% |
| 112 | 1000 | yearly | 0.092 | 0.091 | +1%, -3% |
| 112 | 1000 | yearly-phase | 0.190 | 0.180 | -6%, -4% |
| 112 | 1000 | none | 0.085 | 0.085 | -0%, +0% |
| 112 | 1000 | drift | 0.104 | 0.104 | +1%, -0% |

- From 1000 days of history, each series with its own phase of the year gained 4 % and 6 %, and nothing lost more than 1 %.
- It lost where 112 days were forecast from 500: 2 to 17 % on the tables with a season of the year.
- No rule on the length of the history separated the two: with fixed settings (scikit-learn, the same rows, six seeds) 28 and 56 days ahead, from histories as short, gained or lost less than 2 % on average, so none is built in.
- It is off unless asked for: the gain is small and not certain, and the metrics reported are then those of the model kept.

Limits: generated tables of one shape each, two seeds. A slow machine changes the result when the time budget forces the search onto a sample of the rows; the script gives it an hour.
