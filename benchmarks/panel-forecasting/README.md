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
