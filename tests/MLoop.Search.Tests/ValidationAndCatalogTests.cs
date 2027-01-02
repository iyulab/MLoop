using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Validation;

namespace MLoop.Search.Tests;

/// <summary>
/// The validator's folds (stratified, seeded, averaged — or one holdout on large data) and the binary
/// candidate list: every trainer builds from its starting point and fits.
/// </summary>
public sealed class ValidationAndCatalogTests
{
    private sealed class Row
    {
        public bool Label { get; set; }

        [VectorType(2)]
        public float[] Features { get; set; } = [];
    }

    private static IDataView Data(MLContext ml, int n, double positiveShare = 0.3, int seed = 3)
    {
        var random = new Random(seed);
        var rows = Enumerable.Range(0, n).Select(_ =>
        {
            var positive = random.NextDouble() < positiveShare;
            var x = (float)(random.NextDouble() + (positive ? 0.8 : 0));
            return new Row { Label = positive, Features = [x, (float)random.NextDouble()] };
        }).ToList();
        return ml.Data.LoadFromEnumerable(rows);
    }

    [Fact]
    public void Folds_AreStratified_Even_AndSetByTheSeed()
    {
        var keys = Enumerable.Range(0, 103).Select(i => i % 10 < 2 ? "rare" : "common").ToArray();

        var folds = FoldPlan.Assign(keys, stratify: true, parts: 5, seed: 9);

        for (var f = 0; f < 5; f++)
        {
            var rows = Enumerable.Range(0, keys.Length).Where(i => folds[i] == f).ToList();
            Assert.InRange(rows.Count, 20, 21);
            Assert.InRange(rows.Count(i => keys[i] == "rare"), 4, 5);   // 21 rare rows over 5 folds
        }
        Assert.Equal(folds, FoldPlan.Assign(keys, stratify: true, parts: 5, seed: 9));
        Assert.NotEqual(folds, FoldPlan.Assign(keys, stratify: true, parts: 5, seed: 10));
    }

    [Fact]
    public void AHoldoutsSlices_AreStratifiedRandomShares_WhateverOrderTheFileIsIn()
    {
        // A file sorted by its label: every negative, then every positive.
        var ml = new MLContext(seed: 1);
        var rows = Enumerable.Range(0, FoldPlan.HoldoutThreshold).Select(i => new Row { Label = i >= 12_000, Features = [i, 0] }).ToList();
        var plan = FoldPlan.For(ml.Data.LoadFromEnumerable(rows), "Label", stratify: true, seed: 4);

        Assert.True(plan.IsHoldout);
        var holdout = Enumerable.Range(0, rows.Count).Where(i => plan.FoldOf[i] == 0).ToList();
        Assert.Equal(holdout.Count, plan.HoldoutSliceOf!.Count);
        for (var slice = 0; slice < Validator.HoldoutSlices; slice++)
        {
            var members = holdout.Where((_, k) => plan.HoldoutSliceOf[k] == slice).ToList();
            Assert.InRange(members.Count, 299, 301);                                 // 1,500 holdout rows over 5
            Assert.InRange(members.Count(i => rows[i].Label), 59, 61);               // a fifth of 300 positives in each
        }
    }

    [Fact]
    public void Validate_AveragesEveryFold_AndEachFoldScoresOnlyItsOwnRows()
    {
        var ml = new MLContext(seed: 1);
        var data = Data(ml, 200);
        var plan = FoldPlan.For(data, "Label", stratify: true, seed: 4);
        var candidate = CandidateCatalog.Binary().Single(c => c.Name == "LbfgsLogisticRegression");
        var pipeline = candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), new TrainerColumns("Label", "Features"), new SearchSettings());
        var scoredRows = 0;

        var score = Validator.Validate(ml, data, plan, pipeline, scored =>
        {
            scoredRows += scored.GetColumn<bool>("Label").Count();
            var m = ml.BinaryClassification.Evaluate(scored);
            return new Dictionary<string, double> { ["accuracy"] = m.Accuracy, ["auc"] = m.AreaUnderRocCurve };
        });

        Assert.Equal(FoldPlan.DefaultFolds, score.Folds);
        Assert.False(score.IsHoldout);
        Assert.Equal(200, scoredRows);                         // every row validated exactly once
        Assert.Equal(score.FoldMetrics.Average(f => f["auc"]), score.Mean["auc"], 12);
        Assert.True(score.Mean["auc"] > 0.7, $"auc {score.Mean["auc"]}");
        Assert.True(score.StandardDeviation["auc"] >= 0);
        Assert.Equal(score.StandardDeviation["auc"] / Math.Sqrt(FoldPlan.DefaultFolds), score.StandardError!["auc"], 12);
    }

    /// <summary>
    /// A holdout has no folds to spread over: its standard error is the spread of five equal slices of it over √5 —
    /// so the search can tell a real lead from noise on large data too.
    /// </summary>
    [Fact]
    public void AHoldoutsStandardError_IsTheSpreadOfItsSlices()
    {
        var ml = new MLContext(seed: 1);
        var data = Data(ml, FoldPlan.HoldoutThreshold);
        var plan = FoldPlan.For(data, "Label", stratify: true, seed: 4);
        var candidate = CandidateCatalog.Binary().Single(c => c.Name == "LbfgsLogisticRegression");
        var pipeline = candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), new TrainerColumns("Label", "Features"), new SearchSettings());
        var scoredRows = new List<int>();

        var score = Validator.Validate(ml, data, plan, pipeline, scored =>
        {
            scoredRows.Add(scored.GetColumn<bool>("Label").Count());
            return new Dictionary<string, double> { ["auc"] = ml.BinaryClassification.EvaluateNonCalibrated(scored).AreaUnderRocCurve };
        });

        Assert.True(score.IsHoldout);
        Assert.Equal(1, score.Folds);
        Assert.Equal(0, score.StandardDeviation["auc"]);
        // The holdout once, then each of its five slices.
        Assert.Equal([1500, 300, 300, 300, 300, 300], scoredRows);
        Assert.InRange(score.StandardError!["auc"], 1e-6, 0.05);
    }

    /// <summary>
    /// A host that rewrites a part's answers as the model will give them once served (a calibration fitted to the part) does it
    /// once for the part: the holdout and every slice of it are measured on that rewrite, and the answers kept for fitting
    /// a calibration are the part as the model gave it. Rewritten inside the metric, each slice fitted its own.
    /// </summary>
    [Fact]
    public void AScoredPartIsRewrittenOnce_ForTheHoldoutAndItsSlices_WhileTheKeptAnswersAreTheModelsOwn()
    {
        var ml = new MLContext(seed: 1);
        var data = Data(ml, FoldPlan.HoldoutThreshold);
        var plan = FoldPlan.For(data, "Label", stratify: true, seed: 4);
        var candidate = CandidateCatalog.Binary().Single(c => c.Name == "LbfgsLogisticRegression");
        var pipeline = candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), new TrainerColumns("Label", "Features"), new SearchSettings());
        var rewrites = 0;
        IDataView? given = null;
        IDataView? kept = null;
        var scored = 0;

        Validator.Validate(ml, data, plan, pipeline, view =>
        {
            scored++;
            return new Dictionary<string, double> { ["auc"] = ml.BinaryClassification.EvaluateNonCalibrated(view).AreaUnderRocCurve };
        }, scoredPart: part => kept = part, asServed: part =>
        {
            rewrites++;
            given = part;
            return ml.Data.Cache(part);   // a different view of the same answers
        });

        Assert.Equal(1, rewrites);
        Assert.Equal(6, scored);                       // the holdout, then its five slices - on the one rewrite
        Assert.Same(given, kept);                      // what was kept is what the model gave, not the rewrite
    }

    [Fact]
    public void TheSwitchThatStopsAFitInProgress_IsFound()
    {
        // ML.NET keeps it non-public; an upgrade that moves it must fail here rather than leave every
        // search stopping only between folds.
        Assert.True(FitCancellation.IsSupported);
    }

    [Fact]
    public void Validate_StopsAFitInProgress_WhenCancelled()
    {
        // A fit that cannot end on its own soon (UnendingSdcaLogisticRegression). Cancelled well before the
        // end, the fit itself must stop: a check between folds would let the first fold run on.
        var ml = new MLContext(seed: 1);
        var data = Data(ml, 60);
        var plan = FoldPlan.For(data, "Label", stratify: true, seed: 4);
        var pipeline = ml.BinaryClassification.Trainers.UnendingSdcaLogisticRegression();
        using var cut = new CancellationTokenSource(TimeSpan.FromMilliseconds(300));

        var scoredFolds = 0;

        Assert.ThrowsAny<OperationCanceledException>(() => Validator.Validate(ml, data, plan, pipeline, scored =>
        {
            scoredFolds++;
            return new Dictionary<string, double> { ["accuracy"] = ml.BinaryClassification.Evaluate(scored).Accuracy };
        }, cut.Token));
        Assert.Equal(0, scoredFolds);   // the first fold's fit was stopped, not waited out
    }

    [Fact]
    public void ALargePartition_IsScoredOnOneHoldoutOfATenth()
    {
        var ml = new MLContext(seed: 1);
        var data = Data(ml, FoldPlan.HoldoutThreshold);

        var plan = FoldPlan.For(data, "Label", stratify: true, seed: 4);

        Assert.True(plan.IsHoldout);
        Assert.Equal(1, plan.Folds);
        Assert.Equal(FoldPlan.HoldoutThreshold / 10, plan.FoldOf.Count(f => f == 0));
    }

    [Fact]
    public void EveryStartingPoint_IsAPointOfItsCandidatesSpace()
    {
        var all = CandidateCatalog.Binary().Concat(CandidateCatalog.Multiclass()).Concat(CandidateCatalog.Regression()).ToList();
        var withStarts = all.Where(c => c.StartingPoints.Count > 0).ToList();

        Assert.NotEmpty(withStarts);
        foreach (var candidate in withStarts)
            foreach (var start in candidate.StartingPoints)
                candidate.Space.PointOf(start);          // throws when a name or a value is not the space's
    }

    [Fact]
    public void TheTreeTrainers_StartAtTheirLibrarysDefaults_AndTheLinearOnesNeedNoStart()
    {
        // The documented defaults, written out: ML.NET's FastTree is 100 trees of 20 leaves at rate 0.2, its
        // FastForest the same with 70% of the features, and a change of them is a decision, not a surprise.
        var tree = CandidateCatalog.Binary().Single(c => c.Name == "FastTree").StartingPoints.Last();
        var forest = CandidateCatalog.Regression().Single(c => c.Name == "FastForest").StartingPoints.Last();
        // A quarter of the trees comes first: the whole may be more than a slow machine's budget can fit.
        var quarter = CandidateCatalog.Binary().Single(c => c.Name == "FastTree").StartingPoints.First();
        Assert.Equal((25d, 20d), (quarter["NumberOfTrees"], quarter["NumberOfLeaves"]));

        Assert.Equal((100d, 20d, 0.2), (tree["NumberOfTrees"], tree["NumberOfLeaves"], Math.Round(tree["LearningRate"], 6)));
        Assert.Equal((100d, 20d, 0.7), (forest["NumberOfTrees"], forest["NumberOfLeaves"], Math.Round(forest["FeatureFraction"], 6)));
        Assert.Equal(CandidateCatalog.Multiclass().Single(c => c.Name == "FastTreeOva").StartingPoints.Last(), tree);
        Assert.All(CandidateCatalog.Binary().Where(c => CandidateCatalog.LinearTrainers.Contains(c.Name)), c => Assert.Empty(c.StartingPoints));
    }

    [Fact]
    public void EveryBinaryCandidate_BuildsFromItsStartAndFits()
    {
        var ml = new MLContext(seed: 1);
        var data = Data(ml, 300);
        var columns = new TrainerColumns("Label", "Features");

        foreach (var candidate in CandidateCatalog.Binary())
        {
            var estimator = candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), columns, new SearchSettings());
            ITransformer model;
            try
            {
                model = estimator.Fit(data);
            }
            catch (Exception ex) when (candidate.Name == "LightGbm" && ex.GetBaseException() is DllNotFoundException)
            {
                continue;   // no native LightGBM on this platform (osx-arm64) — what isAvailable leaves out
            }
            // A start is cheap, not good, so only an answer no worse than chance is asked of it.
            var auc = ml.BinaryClassification.EvaluateNonCalibrated(model.Transform(data)).AreaUnderRocCurve;
            Assert.True(auc >= 0.5, $"{candidate.Name}: auc {auc}");
        }
        Assert.Equal(["FastTree", "FastForest", "LightGbm", "LbfgsLogisticRegression", "SdcaLogisticRegression", "ExtraTrees"],
            CandidateCatalog.Binary().Select(c => c.Name));
        Assert.DoesNotContain(CandidateCatalog.Binary(name => name != "LightGbm"), c => c.Name == "LightGbm");
    }

    private sealed class WeakSignalRow
    {
        public bool Flag { get; set; }
        public float Value { get; set; }
        public string Kind { get; set; } = "";

        [VectorType(12)]
        public float[] Features { get; set; } = [];
    }

    /// <summary>
    /// SDCA's penalty is on the loss averaged over the rows, so one that suits a trainer whose loss is summed is as much too strong as
    /// there are rows: where no column says much alone, the start set every weight to zero and answered every row the same.
    /// </summary>
    [Fact]
    public void AnSdcaStart_LearnsASignalSpreadOverManyColumns()
    {
        var ml = new MLContext(seed: 1);
        var random = new Random(21);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 3000).Select(_ =>
        {
            var x = Enumerable.Range(0, 12).Select(_ => (float)random.NextDouble()).ToArray();
            var signal = x.Take(6).Sum() - 3;
            var noisy = signal + (random.NextDouble() - 0.5) * 3;
            return new WeakSignalRow { Flag = noisy > 0.4, Value = (float)noisy, Kind = noisy > 0.4 ? "high" : noisy < -0.4 ? "low" : "mid", Features = x };
        }).ToList());

        ITransformer Start(IReadOnlyList<TrainerCandidate> candidates, string name, string label)
        {
            var candidate = candidates.Single(c => c.Name == name);
            return candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), new TrainerColumns(label, "Features"), new SearchSettings(Seed: 1, Threads: 1)).Fit(data);
        }

        var auc = ml.BinaryClassification.EvaluateNonCalibrated(
            Start(CandidateCatalog.Binary(), "SdcaLogisticRegression", "Flag").Transform(data), "Flag").AreaUnderRocCurve;
        Assert.True(auc > 0.75, $"binary: auc {auc}");
        var fit = ml.Regression.Evaluate(Start(CandidateCatalog.Regression(), "Sdca", "Value").Transform(data), "Value").RSquared;
        Assert.True(fit > 0.35, $"regression: r2 {fit}");
        foreach (var name in new[] { "SdcaMaximumEntropy", "SdcaLogisticRegressionOva" })
        {
            var accuracy = ml.MulticlassClassification.Evaluate(Start(CandidateCatalog.Multiclass(), name, "Kind").Transform(data), "Kind").MacroAccuracy;
            Assert.True(accuracy > 0.45, $"{name}: macro accuracy {accuracy}");
        }
    }

    private sealed class WideRow
    {
        public bool Flag { get; set; }

        [VectorType(60)]
        public float[] Features { get; set; } = [];
    }

    /// <summary>
    /// A weight stays at zero until its column says more than L1 times L2, so L1 decides with L2 how much of a wide table the first trial
    /// reads - often the only one SDCA gets. From 1 it kept two of the sixty columns here.
    /// </summary>
    [Fact]
    public void AnSdcaStart_ReadsTheWeakColumnsOfAWideTable()
    {
        var ml = new MLContext(seed: 1);
        var random = new Random(11);
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        var weights = Enumerable.Range(0, 60).Select(i => i % 3 == 0 ? Normal() * 0.25 : 0).ToArray();
        var raw = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 20000).Select(_ =>
        {
            var x = Enumerable.Range(0, 60).Select(_ => (float)Normal()).ToArray();
            var odds = -2.3 + x.Zip(weights, (a, b) => a * b).Sum();
            return new WideRow { Flag = random.NextDouble() < 1 / (1 + Math.Exp(-odds)), Features = x };
        }).ToList());
        var data = ml.Transforms.NormalizeMinMax("Features").Fit(raw).Transform(raw);

        var candidate = CandidateCatalog.Binary().Single(c => c.Name == "SdcaLogisticRegression");
        var model = candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), new TrainerColumns("Flag", "Features"), new SearchSettings(Seed: 1, Threads: 1)).Fit(data);

        var auc = ml.BinaryClassification.EvaluateNonCalibrated(model.Transform(data), "Flag").AreaUnderRocCurve;
        Assert.True(auc > 0.74, $"auc {auc}");
    }

    private sealed class ClassRow
    {
        public string Label { get; set; } = "";

        [VectorType(2)]
        public float[] Features { get; set; } = [];
    }

    [Fact]
    public void EveryMulticlassCandidate_BuildsFromItsStart_FitsAndAnswersWithTheLabelsValues()
    {
        var ml = new MLContext(seed: 1);
        var random = new Random(5);
        string[] classes = ["low", "mid", "high"];
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 300).Select(i =>
        {
            var k = i % 3;
            return new ClassRow { Label = classes[k], Features = [(float)(k + random.NextDouble()), (float)random.NextDouble()] };
        }).ToList());
        var columns = new TrainerColumns("Label", "Features");

        foreach (var candidate in CandidateCatalog.Multiclass())
        {
            var estimator = candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), columns, new SearchSettings());
            ITransformer model;
            try
            {
                model = estimator.Fit(data);
            }
            catch (Exception ex) when (candidate.Name == "LightGbm" && ex.GetBaseException() is DllNotFoundException)
            {
                continue;   // no native LightGBM on this platform (osx-arm64)
            }
            var scored = model.Transform(data);
            var predicted = scored.GetColumn<ReadOnlyMemory<char>>("PredictedLabel").Select(v => v.ToString()).ToHashSet();
            Assert.Subset(classes.ToHashSet(), predicted);
            // The label column comes out as the key the trainer read, so the evaluator reads it directly. A
            // start is cheap, not good, so the floor is chance among three.
            var accuracy = ml.MulticlassClassification.Evaluate(scored, "Label").MicroAccuracy;
            Assert.True(accuracy >= 1.0 / 3 - 1e-9, $"{candidate.Name}: accuracy {accuracy}");
        }
        Assert.Equal(["FastTreeOva", "FastForestOva", "LightGbm", "LbfgsMaximumEntropy", "SdcaMaximumEntropy",
                "LbfgsLogisticRegressionOva", "SdcaLogisticRegressionOva"],
            CandidateCatalog.Multiclass().Select(c => c.Name));
    }

    /// <summary>
    /// The models of a search's folds see the rows begin with different classes, and their answers are put together by the class's number: the number a class has
    /// must not depend on the rows' order.
    /// </summary>
    [Fact]
    public void AClassHasTheSameNumber_WhicheverRowComesFirst()
    {
        var ml = new MLContext(seed: 1);
        var random = new Random(5);
        string[] classes = ["low", "mid", "high"];
        var rows = Enumerable.Range(0, 90).Select(i =>
            new ClassRow { Label = classes[i % 3], Features = [(float)(i % 3 + random.NextDouble()), (float)random.NextDouble()] }).ToList();
        var candidate = CandidateCatalog.Multiclass().Single(c => c.Name == "LbfgsMaximumEntropy");

        string[] NumberedAfter(IEnumerable<ClassRow> order)
        {
            var data = ml.Data.LoadFromEnumerable(order.ToList());
            var scored = candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), new TrainerColumns("Label", "Features"), new SearchSettings()).Fit(data).Transform(data);
            VBuffer<ReadOnlyMemory<char>> names = default;
            scored.Schema["Score"].GetSlotNames(ref names);
            return [.. names.DenseValues().Select(n => n.ToString())];
        }

        Assert.Equal(["high", "low", "mid"], NumberedAfter(rows));
        Assert.Equal(["high", "low", "mid"], NumberedAfter(Enumerable.Reverse(rows)));
    }

    private sealed class WeightedClassRow
    {
        public string Label { get; set; } = "";
        public float W { get; set; }

        [VectorType(2)]
        public float[] Features { get; set; } = [];
    }

    /// <summary>
    /// Every multiclass candidate trains on the row weights — one-versus-all included, whose binary trainers
    /// carry the weight column. Each point appears once per class, so only the weights tell the classes apart.
    /// </summary>
    [Fact]
    public void EveryMulticlassCandidate_TrainsOnTheWeights()
    {
        var ml = new MLContext(seed: 1);
        var random = new Random(7);
        string[] classes = ["a", "b", "c"];
        var rows = new List<WeightedClassRow>();
        for (var i = 0; i < 300; i++)
        {
            var x = (float)random.NextDouble();
            var region = x < 1f / 3 ? 0 : x < 2f / 3 ? 1 : 2;
            foreach (var (label, k) in classes.Select((c, k) => (c, k)))
                rows.Add(new WeightedClassRow { Label = label, W = k == region ? 20f : 1f, Features = [x, (float)random.NextDouble()] });
        }
        var data = ml.Data.LoadFromEnumerable(rows);
        var probe = ml.Data.LoadFromEnumerable(new[]
        {
            new WeightedClassRow { Label = "a", Features = [0.1f, 0.5f] },
            new WeightedClassRow { Label = "a", Features = [0.9f, 0.5f] },
        });
        var columns = new TrainerColumns("Label", "Features", "W");

        foreach (var candidate in CandidateCatalog.Multiclass(name => name != "LightGbm" || LightGbmLoads()))
        {
            var model = candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), columns, new SearchSettings()).Fit(data);
            var answers = model.Transform(probe).GetColumn<ReadOnlyMemory<char>>("PredictedLabel").Select(v => v.ToString()).ToArray();
            Assert.True(answers is ["a", "c"], $"{candidate.Name}: answered {string.Join(", ", answers)} for the low and high regions");
        }
    }

    private static bool LightGbmLoads() => System.Runtime.InteropServices.NativeLibrary.TryLoad(
        "lib_lightgbm", typeof(Microsoft.ML.Trainers.LightGbm.LightGbmMulticlassTrainer).Assembly, null, out _);

    private sealed class ValueRow
    {
        public float Label { get; set; }

        [VectorType(2)]
        public float[] Features { get; set; } = [];
    }

    [Fact]
    public void EveryRegressionCandidate_BuildsFromItsStartAndFits()
    {
        var ml = new MLContext(seed: 1);
        var random = new Random(9);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 300).Select(_ =>
        {
            var x = (float)random.NextDouble();
            return new ValueRow { Label = 3 * x + 1 + (float)random.NextDouble() * 0.2f, Features = [x, (float)random.NextDouble()] };
        }).ToList());
        var columns = new TrainerColumns("Label", "Features");

        foreach (var candidate in CandidateCatalog.Regression(name => name != "LightGbm" || LightGbmLoads()))
        {
            var model = candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), columns, new SearchSettings()).Fit(data);
            var metrics = ml.Regression.Evaluate(model.Transform(data));
            // A start is cheap, not good — four trees — so only a finite score is asked of it.
            Assert.True(double.IsFinite(metrics.RootMeanSquaredError), $"{candidate.Name}: rmse {metrics.RootMeanSquaredError}");
        }
        Assert.Equal(["FastTree", "FastForest", "LightGbm", "Sdca", "LbfgsPoissonRegression", "NeuralNetwork", "ExtraTrees"],
            CandidateCatalog.Regression().Select(c => c.Name));
    }
}
