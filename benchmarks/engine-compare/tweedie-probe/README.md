# tweedie-probe

Whether `FastTreeTweedie` earns a place among the regression candidates on a label that is mostly 0 and otherwise a skewed amount
(a compound Poisson-gamma label). `Program.cs` runs the product's own search twice on the same rows and seed — the catalog's regression
candidates, and the same plus `FastTreeTweedie` on FastTree's space — ranked by rmse with a fixed number of trials, and scores each chosen
model on the same held-out rows. `gen.py` makes the tables: 6,000 training and 4,000 test rows, eight normal features, an event count from
a log-linear rate (with an interaction) and a gamma amount per event whose scale follows another feature.

```
python gen.py z70 2 z70-2
dotnet run -c Release -- z70-2-train.csv z70-2-test.csv y 600 2 20
```

A fixed trial count matters: a search that stops on the clock tries as many trials as the machine allows that minute, and two runs of
one arm differed by as much as the arms did (test rmse 16.7 and 18.7 on one table and seed). With 20 trials both arms repeat exactly.

## Result (20 trials, three zero shares × three seeds)

| zero share | seed | without: chosen · test rmse | with: chosen · test rmse | change |
|---|---|---|---|---|
| 0.38 | 1 | LightGbm 16.107 | LightGbm 16.107 | 0 |
| 0.38 | 2 | FastTree 14.161 | FastTree 14.044 | −0.8 % |
| 0.38 | 3 | LbfgsPoissonRegression 15.919 | LbfgsPoissonRegression 15.919 | 0 |
| 0.61 | 1 | LbfgsPoissonRegression 8.670 | LbfgsPoissonRegression 8.670 | 0 |
| 0.61 | 2 | LbfgsPoissonRegression 7.842 | FastTreeTweedie 8.674 | +10.6 % |
| 0.61 | 3 | LbfgsPoissonRegression 7.850 | LbfgsPoissonRegression 7.849 | 0 |
| 0.87 | 1 | LbfgsPoissonRegression 3.417 | LbfgsPoissonRegression 3.417 | 0 |
| 0.87 | 2 | LbfgsPoissonRegression 3.716 | LbfgsPoissonRegression 3.716 | 0 |
| 0.87 | 3 | LbfgsPoissonRegression 3.366 | LbfgsPoissonRegression 3.366 | 0 |

The search tried `FastTreeTweedie` 1 to 7 times per table and chose it once, where it scored 10.6 % worse on the held-out rows. The
log-link `LbfgsPoissonRegression` already in the catalog wins most such tables. `FastTreeTweedie` stays out of the catalog.
