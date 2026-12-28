# Class-cost probe

What one fit of each multiclass trainer costs on a label of many classes, at the settings a search tries it with first. The search's first
trial runs to its end whatever the time budget, so the trainer that opens it decides how far a short budget is passed; the costs in
`CandidateCatalog.ManyClassTextCosts` (used where a column is read as text, from 10 classes when LightGBM is among the trainers and from 50 when it is not) are the times of the table with text.

```bash
dotnet build -c Release
CAP=280 bash sweep.sh "260" "4000" "text numeric"            # every trainer, one process per cell, stopped at CAP seconds
bash sweep.sh "2 10 30 100" "4000" "text" "SdcaMaximumEntropy LightGbm"
dotnet bin/Release/net10.0/ClassCostProbe.dll csv 260 4000 text 4 1 codes.csv   # the same table as a file, for `mloop train`
```

The table is synthetic: class sizes fall as 1/rank, two numbers and two categories lean on the class, and `text` adds a column of 4 to 11
words of which a third are the class's own.

## Seconds of one fit, 260 classes, 4,000 rows

Three threads a fit, four fits at a time on a 16-thread machine. Accuracy is on 1,000 further rows, at those first settings only — it ranks
no trainer after a search.

| Trainer | text (38,058 features) | accuracy | no text (68 features) | accuracy |
|---|---|---|---|---|
| SdcaMaximumEntropy | 6.4 | 0.848 | 3.2 | 0.575 |
| LightGbm | 18.4 | 0.746 | 8.7 | 0.666 |
| SdcaLogisticRegressionOva | 17.0 | 0.560 | 13.5 | 0.364 |
| LbfgsLogisticRegressionOva | 32.0 | 0.864 | 20.0 | 0.581 |
| LbfgsMaximumEntropy | 119.0 | 0.861 | 11.4 | 0.590 |
| FastTreeOva | 168.4 | 0.674 | 32.8 | 0.594 |
| FastForestOva | 119.1 | 0.646 | 54.5 | 0.576 |

On 2 classes and the same text column every trainer took 0.4 to 5.1 s. From 2 to 260 classes L-BFGS maximum entropy grew 56-fold, SDCA
maximum entropy 15-fold and LightGBM 7-fold.

## What it changes in a search

`mloop train --time 60` on 4,000 rows, eight threads, scored on 2,000 further rows; two tables of each kind. Before, LightGBM opened; with these
costs, SDCA maximum entropy.

| Classes | Text | Accuracy before | after | Log loss before | after |
|---|---|---|---|---|---|
| 100 | yes | 0.843, 0.862 | 0.921, 0.928 | 0.77, 0.59 | 0.27, 0.25 |
| 260 | yes | 0.683, 0.665 | 0.803, 0.809 | 1.57, 1.72 | 0.90, 0.94 |
| 100 | no | 0.821, 0.840 | 0.816, 0.803 | 0.69, 0.61 | 0.71, 0.76 |
| 260 | no | 0.680, 0.702 | 0.622, 0.621 | 1.48, 1.46 | 1.83, 1.94 |

So the costs are used only where there is text (the runs without it used the mean of both columns above). The words of this table lean on the class
one by one, which suits a linear model; a text whose meaning lies in the order of its words may favour it less.
