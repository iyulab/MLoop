using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Validation;

namespace MLoop.Search.Tests;

/// <summary>
/// <see cref="SearchSample"/> — searching a large table on a sample of its rows: the arithmetic that sizes the sample, the sample
/// itself, and the search that probes a table from <see cref="SearchSample.ProbeRows"/> rows and leaves a smaller one untouched.
/// </summary>
public sealed class SearchSampleTests
{
    // ---- the arithmetic ----

    [Fact]
    public void ATableBelowTheProbeThreshold_IsSearchedWhole_WhateverTheProbeSaid()
        => Assert.Equal(SearchSample.ProbeRows - 1, SearchSample.RowsToSearch(SearchSample.ProbeRows - 1, 60, probeSeconds: 1_000, SearchSample.ProbeSample));

    [Fact]
    public void TheFirstTrial_IsForecastFromTheProbeByTheRowsItFits()
    {
        // 10,000 rows fitted twice (three folds of two thirds) in 30 s: 1.5 ms a fitted row. A trial on 100,000 rows is a holdout that
        // fits 90,000 of them, 135 s; on the probe's own 10,000 it is the probe again.
        Assert.Equal(135, SearchSample.FirstTrialSeconds(100_000, probeSeconds: 30, SearchSample.ProbeSample), 9);
        Assert.Equal(30, SearchSample.FirstTrialSeconds(SearchSample.ProbeSample, probeSeconds: 30, SearchSample.ProbeSample), 9);
    }

    [Fact]
    public void AFirstTrialWithinATenthOfTheBudget_IsRunOnAllTheRows()
    {
        // 10,000 rows fitted twice in 0.2 s → 1e-5 s a fitted row; a first trial on 200,000 rows fits 180,000 of them → 1.8 s, inside 6 s.
        Assert.Equal(200_000, SearchSample.RowsToSearch(200_000, 60, probeSeconds: 0.2, SearchSample.ProbeSample));
    }

    [Fact]
    public void AFirstTrialOverATenthOfTheBudget_IsRunOnTheLargestStepOfSampleWhoseFirstTrialIsNot()
    {
        // 23 s for the cheapest first trial of 80,000 rows (measured): a probe of 4.6 s for 10,000 rows.
        var rows = SearchSample.RowsToSearch(100_000, budgetSeconds: 60, probeSeconds: 4.6, SearchSample.ProbeSample);
        Assert.Equal(20_000, rows);   // 28,985 rows would fit; the steps are 10,000 × 2^k
        var rate = SearchSample.SecondsPerFittedRow(4.6, SearchSample.ProbeSample);
        Assert.True(rate * SearchSample.FittedRows(rows) <= SearchSample.FirstTrialShare * 60 + 1e-9);
        Assert.True(rate * SearchSample.FittedRows(rows * 2) > SearchSample.FirstTrialShare * 60);
    }

    [Fact]
    public void TheSampleSize_DoesNotMoveWithSmallDifferencesInTheProbeTime()
        => Assert.Equal(
            SearchSample.RowsToSearch(1_000_000, 60, 4.0, SearchSample.ProbeSample),
            SearchSample.RowsToSearch(1_000_000, 60, 4.3, SearchSample.ProbeSample));

    [Fact]
    public void ATableTooBigForAnySampleTheBudgetAllows_IsSearchedOnTheProbeSample()
        => Assert.Equal(SearchSample.ProbeSample, SearchSample.RowsToSearch(1_000_000, budgetSeconds: 60, probeSeconds: 30, SearchSample.ProbeSample));

    [Fact]
    public void ABiggerBudget_BuysABiggerSample()
    {
        var small = SearchSample.RowsToSearch(1_000_000, 60, 3, SearchSample.ProbeSample);
        var large = SearchSample.RowsToSearch(1_000_000, 600, 3, SearchSample.ProbeSample);
        Assert.True(large > small, $"{large} vs {small}");
    }

    [Fact]
    public void AProbeThatTookNoTime_SearchesAllTheRows()
        => Assert.Equal(500_000, SearchSample.RowsToSearch(500_000, 60, probeSeconds: 0, SearchSample.ProbeSample));

    [Theory]
    [InlineData(1_000_000, 10_000, 1.0, 60.0, false)]   // 100x the rows: 100 s, over a 30 s share
    [InlineData(1_000_000, 10_000, 0.1, 60.0, true)]    // 10 s, inside it
    [InlineData(1_000_000, 10_000, 0.5, 60.0, false)]   // 50 s, over it
    [InlineData(1_000_000, 1_000_000, 500.0, 60.0, true)] // not sampled: nothing to scale
    public void ARefitOnAllTheRows_IsMadeWhenItsPredictionFitsHalfTheBudget(int rows, int sampleRows, double sampleSeconds, double budget, bool expected)
        => Assert.Equal(expected, SearchSample.RefitsOnAllRows(rows, sampleRows, sampleSeconds, budget));

    [Theory]
    [InlineData(1_000_000, 10_000, 1.0, 13.0, 100_000)]   // ten fits of the sample, each with a quarter to spare
    [InlineData(1_000_000, 10_000, 1.0, 1.0, 10_000)]     // not even one: the sample, as before
    [InlineData(1_000_000, 10_000, 1.0, -5.0, 10_000)]    // the search ran over
    [InlineData(25_000, 10_000, 1.0, 60.0, 25_000)]       // never more than there are
    public void ARefitOnPartOfTheRows_IsOnAsManyAsTheTimeLeftPaysFor(int rows, int sampleRows, double sampleSeconds, double left, int expected)
        => Assert.Equal(expected, SearchSample.RowsToRefit(rows, sampleRows, sampleSeconds, left));

    [Theory]
    [InlineData(45_000, 40_000)]   // the most whole samples under it
    [InlineData(5_000, 10_000)]    // the sample itself is never given up
    public void ARefitOnPartOfTheRows_TakesNoMoreThanMayBeKept(int most, int expected)
        => Assert.Equal(expected, SearchSample.RowsToRefit(1_000_000, 10_000, 1.0, 130, rows => rows <= most));

    [Fact]
    public void AWidenedSample_KeepsTheRowsItHad_AndEachClassesShare()
    {
        var keys = Enumerable.Range(0, 100_000).Select(i => (i % 10) switch { < 6 => "a", < 9 => "b", _ => "c" }).ToArray();
        var sample = SearchSample.Stratified(keys, stratify: true, 10_000, seed: 3);
        var wider = SearchSample.Widened(keys, stratify: true, sample, 40_000, seed: 3);

        Assert.Equal(40_000, wider.Count(k => k));
        Assert.DoesNotContain(Enumerable.Range(0, keys.Length), i => sample[i] && !wider[i]);
        Assert.InRange(keys.Where((_, i) => wider[i]).Count(k => k == "a"), 23_980, 24_020);
        Assert.InRange(keys.Where((_, i) => wider[i]).Count(k => k == "c"), 3_980, 4_020);
        Assert.All(SearchSample.Widened(keys, stratify: true, sample, keys.Length, seed: 3), Assert.True);
    }

    // ---- the sample ----

    [Fact]
    public void AStratifiedSample_KeepsEachClassesShare_AndTheSizeAsked()
    {
        var keys = Enumerable.Range(0, 100_000).Select(i => (i % 10) switch { < 6 => "a", < 9 => "b", _ => "c" }).ToArray();   // 60 / 30 / 10 %
        var keep = SearchSample.Stratified(keys, stratify: true, 10_000, seed: 3);
        Assert.Equal(10_000, keep.Count(k => k));
        // the shares, to within the floor each class is given first
        Assert.InRange(keys.Where((_, i) => keep[i]).Count(k => k == "a"), 5_990, 6_010);
        Assert.InRange(keys.Where((_, i) => keep[i]).Count(k => k == "b"), 2_990, 3_010);
        Assert.InRange(keys.Where((_, i) => keep[i]).Count(k => k == "c"), 990, 1_010);
    }

    [Fact]
    public void ARareClass_IsNeverLeftOutOfTheSample()
    {
        // 8 rows of 300,000 would be 0.3 of a row in a sample of 10,000: a model fitted on that sample would never know the class
        var keys = Enumerable.Range(0, 300_000).Select(i => i < 8 ? "rare" : (i % 2 == 0 ? "a" : "b")).ToArray();
        foreach (var seed in Enumerable.Range(0, 20))
        {
            var keep = SearchSample.Stratified(keys, true, 10_000, seed);
            Assert.Equal(10_000, keep.Count(k => k));
            Assert.Equal(SearchSample.MinPerClass, keys.Where((_, i) => keep[i]).Count(k => k == "rare"));
        }
    }

    [Fact]
    public void AClassWithFewerRowsThanTheFloor_KeepsAllOfThem()
    {
        var keys = Enumerable.Range(0, 50_000).Select(i => i < 3 ? "tiny" : "big").ToArray();
        var keep = SearchSample.Stratified(keys, true, 1_000, 1);
        Assert.Equal(3, keys.Where((_, i) => keep[i]).Count(k => k == "tiny"));
        Assert.Equal(1_000, keep.Count(k => k));
    }

    [Fact]
    public void MoreClassesThanTheFloorsFit_FallBackToPlainProportions()
    {
        // 400 classes × 5 rows = 2,000 > 1,000: the floors cannot all be given
        var keys = Enumerable.Range(0, 80_000).Select(i => (i % 400).ToString()).ToArray();
        var keep = SearchSample.Stratified(keys, true, 1_000, 1);
        Assert.Equal(1_000, keep.Count(k => k));
    }

    [Fact]
    public void ASample_IsTheSameForTheSameSeed_AndDiffersForAnother()
    {
        var keys = Enumerable.Range(0, 5_000).Select(i => (i % 3).ToString()).ToArray();
        Assert.Equal(SearchSample.Stratified(keys, true, 500, 1), SearchSample.Stratified(keys, true, 500, 1));
        Assert.NotEqual(SearchSample.Stratified(keys, true, 500, 1), SearchSample.Stratified(keys, true, 500, 2));
    }

    [Fact]
    public void ASampleOfARegression_IsDrawnAtRandom_NotFromTheFront()
    {
        var keys = Enumerable.Range(0, 5_000).Select(i => i.ToString()).ToArray();   // a label that never repeats
        var keep = SearchSample.Stratified(keys, stratify: false, 500, seed: 1);
        Assert.Equal(500, keep.Count(k => k));
        Assert.True(keep.Skip(2_500).Count(k => k) > 150, "the sample reaches the back half of the rows");
        Assert.True(keep.Take(2_500).Count(k => k) > 150, "and the front half");
    }

    [Fact]
    public void ASampleAsBigAsTheTable_KeepsEveryRow()
        => Assert.All(SearchSample.Stratified(["a", "b", "a"], true, 3, 1), Assert.True);

    [Fact]
    public void TheSampledRows_AreTheFlaggedOnes_InTheirOrder_WithoutExtraColumns()
    {
        var ml = new MLContext(seed: 1);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 20).Select(i => new Point { Id = i, Label = i % 2 == 0 }));
        var keep = Enumerable.Range(0, 20).Select(i => i % 3 == 0).ToArray();
        var view = SearchSample.Rows(ml, data, keep);
        Assert.Equal(data.Schema.Count, view.Schema.Count);
        Assert.Equal([0, 3, 6, 9, 12, 15, 18], view.GetColumn<int>("Id").ToArray());
        // a fold's view can be made on it: the holdout column of the sample's own is not in the way
        var holdout = new HoldoutView(view, Enumerable.Repeat(0, 7).ToArray(), 0);
        Assert.Equal(data.Schema.Count + 1, holdout.Schema.Count);
    }

    private sealed class Point
    {
        public int Id { get; set; }
        public bool Label { get; set; }
    }

    // ---- the search ----

    private sealed class Row
    {
        public bool Label { get; set; }
        public float X { get; set; }
        public float Z { get; set; }
    }

    private sealed record Auc(string Name = "auc", bool HigherIsBetter = true) : IMetricPolicy;

    private static (IDataView Data, ColumnRoles Roles) Table(MLContext ml, int n)
    {
        var random = new Random(11);
        var rows = Enumerable.Range(0, n).Select(_ =>
        {
            var x = (float)random.NextDouble();
            var z = (float)random.NextDouble();
            return new Row { Label = x + 0.5 * z + random.NextDouble() * 0.4 > 0.9, X = x, Z = z };
        }).ToList();
        return (ml.Data.LoadFromEnumerable(rows), new ColumnRoles("Label", [new("X", ColumnRole.Numeric), new("Z", ColumnRole.Numeric)]));
    }

    private static SearchRequest Request(MLContext ml, TimeSpan budget, bool sample, int? maxTrials = null) => new(
        CandidateCatalog.Binary(name => name is "FastTree" or "LbfgsLogisticRegression"),
        new Auc(),
        scored => new Dictionary<string, double> { ["auc"] = ml.BinaryClassification.EvaluateNonCalibrated(scored).AreaUnderRocCurve },
        budget,
        new SearchSettings(Seed: 3),
        MaxTrials: maxTrials,
        SampleLargeTables: sample);

    [Fact]
    public void ATableBelowTheThreshold_IsSearchedExactlyAsWithoutProbing()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Table(ml, 3_000);
        var probed = new TrialRunner(Request(ml, TimeSpan.FromSeconds(60), sample: true, maxTrials: 5)).Run(data, roles);
        var plain = new TrialRunner(Request(ml, TimeSpan.FromSeconds(60), sample: false, maxTrials: 5)).Run(data, roles);
        Assert.Null(probed.Sampling);
        Assert.Equal(plain.Trials.Select(t => t.Trainer), probed.Trials.Select(t => t.Trainer));
        Assert.Equal(plain.Trials.Select(t => t.Metrics!["auc"]), probed.Trials.Select(t => t.Metrics!["auc"]));
        Assert.Equal(plain.Trials.Select(t => string.Join(",", t.Parameters!.Select(p => p.Value))), probed.Trials.Select(t => string.Join(",", t.Parameters!.Select(p => p.Value))));
    }

    [Fact]
    public void ATableTooBigForItsBudget_IsSearchedOnASample_AndTheModelStillScoresEveryRow()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Table(ml, SearchSample.ProbeRows + 5_000);
        // A second is a tenth of a second for the first trial: no trial on a hundred thousand rows fits it, however fast the machine.
        var result = new TrialRunner(Request(ml, TimeSpan.FromSeconds(1), sample: true)).Run(data, roles);

        var sampling = Assert.IsType<SamplingOutcome>(result.Sampling);
        Assert.True(sampling.Sampled);
        Assert.Equal(SearchSample.ProbeRows + 5_000, sampling.Rows);
        Assert.InRange(sampling.SearchRows, SearchSample.ProbeSample, sampling.Rows - 1);
        Assert.Equal(sampling.SearchRows, result.Folds.FoldOf.Count);   // the folds are the sample's
        Assert.InRange(sampling.RefitRows, sampling.SearchRows, sampling.Rows);
        Assert.True(sampling.ProbeSeconds > 0);
        Assert.NotNull(sampling.FirstTrialSeconds);
        Assert.NotEmpty(result.Trials);
        Assert.Equal(sampling.Rows, result.Model.Transform(data).GetColumn<bool>("PredictedLabel").Count());
    }

    [Fact]
    public void TimeTheSearchLeaves_IsSpentOnMoreRowsThanItsSample()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Table(ml, SearchSample.ProbeRows + 10_000);
        // A fit takes 5 ms for every thousand rows, so 10,000 rows are searched. All 60,000 take 0.3 s at the least, over half of 0.5 s; the run's own minute has room, however slow the machine.
        var logistic = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        var fitted = new List<long>();
        var slow = logistic with { Build = (context, point, columns, settings) => new SlowByRows(logistic.Build(context, point, columns, settings), fitted) };

        // Two trials, and a blend's share of the time left over: the blend's own budget is the run's.
        var request = Request(ml, TimeSpan.FromSeconds(0.5), sample: true, maxTrials: 2) with { Candidates = [slow], BudgetWithBlend = TimeSpan.FromMinutes(1) };
        var result = new TrialRunner(request).Run(data, roles);

        var sampling = Assert.IsType<SamplingOutcome>(result.Sampling);
        Assert.True(sampling.Sampled);
        Assert.True(sampling.RefitRows > sampling.SearchRows, $"{sampling.RefitRows} of {sampling.SearchRows}");
        Assert.Equal(sampling.RefitRows, fitted[^1]);
        Assert.Equal(sampling.RefitRows, result.RefitRows);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ASearchOnASample_TakesItsLeaderThroughItsFirstSettings_BeforeAnotherTrainerOpens(bool sampled)
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Table(ml, sampled ? SearchSample.ProbeRows + 10_000 : 3_000);
        var candidates = CandidateCatalog.Binary(name => name is "FastTree" or "FastForest" or "LbfgsLogisticRegression")
            .Select(c => c with { Build = (context, point, columns, settings) => new SlowByRows(c.Build(context, point, columns, settings), []) }).ToList();

        var orders = Enumerable.Range(1, 4).Select(seed =>
        {
            var request = Request(ml, TimeSpan.FromSeconds(0.5), sample: true, maxTrials: 3) with
            {
                Candidates = candidates,
                BudgetWithBlend = TimeSpan.FromMinutes(1),
                Settings = new SearchSettings(Seed: seed),
            };
            var result = new TrialRunner(request).Run(data, roles);
            Assert.Equal(sampled, result.Sampling is { Sampled: true });
            return result.Trials.Select(t => (t.Trainer, Trees: t.Parameters!.FirstOrDefault(p => p.Key == "NumberOfTrees").Value)).ToArray();
        }).ToList();

        if (sampled)
            Assert.All(orders, trials => Assert.Equal([(trials[0].Trainer, "4"), (trials[0].Trainer, "25"), (trials[0].Trainer, "100")], trials));
        else
            Assert.Contains(orders, trials => trials.Select(t => t.Trainer).Distinct().Count() > 1);
    }

    [Fact]
    public void ASearchOnASample_HoldsALargerSettingToTheTreesTheTimeLeftPaysFor()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Table(ml, SearchSample.ProbeRows + 10_000);
        // The trees of every model the search set out to fit, whether or not the time limit let it finish.
        var trees = new List<int>();
        var request = Request(ml, TimeSpan.FromSeconds(0.5), sample: true, maxTrials: 2) with
        {
            BudgetWithBlend = TimeSpan.FromSeconds(12),
            Candidates = [.. CandidateCatalog.Binary(name => name == "FastTree").Select(c => c with
            {
                Build = (context, point, columns, settings) =>
                {
                    trees.Add(point.Int("NumberOfTrees"));
                    return new SlowByTrees(c.Build(context, point, columns, settings), point.Int("NumberOfTrees"));
                },
            })],
        };

        new TrialRunner(request).Run(data, roles);

        // By the first trial's time, a quarter of the trainer's hundred trees could take longer than the whole search.
        Assert.DoesNotContain(25, trees);
        Assert.Contains(trees, t => t is >= 8 and < 25);
    }

    private sealed class SlowByTrees(IEstimator<ITransformer> inner, int trees) : IEstimator<ITransformer>
    {
        public ITransformer Fit(IDataView input)
        {
            Thread.Sleep(trees * 60);
            return inner.Fit(input);
        }

        public SchemaShape GetOutputSchema(SchemaShape inputSchema) => inner.GetOutputSchema(inputSchema);
    }

    private sealed class SlowByRows(IEstimator<ITransformer> inner, List<long> fitted) : IEstimator<ITransformer>
    {
        public ITransformer Fit(IDataView input)
        {
            var rows = input.GetColumn<bool>("Label").LongCount();
            fitted.Add(rows);
            Thread.Sleep((int)(rows / 200));
            return inner.Fit(input);
        }

        public SchemaShape GetOutputSchema(SchemaShape inputSchema) => inner.GetOutputSchema(inputSchema);
    }

    [Fact]
    public void WhatProbingDecided_IsToldBeforeTheFirstTrial_AndNotForATableThatIsNotProbed()
    {
        var ml = new MLContext(seed: 1);
        var (large, roles) = Table(ml, SearchSample.ProbeRows + 5_000);
        var told = new List<(SamplingOutcome Sampling, int TrialsDone)>();
        var trials = 0;
        var sink = new CountingSink(() => trials++);
        var request = Request(ml, TimeSpan.FromSeconds(1), sample: true) with { Probed = s => told.Add((s, trials)) };

        var result = new TrialRunner(request, sink).Run(large, roles);

        var (sampling, trialsDone) = Assert.Single(told);
        Assert.Equal(0, trialsDone);
        Assert.Equal(result.Sampling!.SearchRows, sampling.SearchRows);

        told.Clear();
        var (small, smallRoles) = Table(ml, 3_000);
        new TrialRunner(Request(ml, TimeSpan.FromSeconds(60), sample: true, maxTrials: 1) with { Probed = s => told.Add((s, 0)) }).Run(small, smallRoles);
        Assert.Empty(told);
    }

    private sealed class CountingSink(Action completed) : ITrialSink
    {
        public void Completed(TrialResult trial, string rankingMetric) => completed();
    }

    [Fact]
    public void AFirstTrialPastTheBudget_IsToldOnce_WhileItRuns()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Table(ml, 3_000);
        // Every fit takes 400 ms: the first trial's three folds (1.2 s) pass a 0.5 s budget, and the search still finishes it.
        var logistic = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        var slow = logistic with { Build = (context, point, columns, settings) => new SlowFit(logistic.Build(context, point, columns, settings), TimeSpan.FromMilliseconds(400)) };
        var told = new List<(string Trainer, int TrialsDone)>();
        var trials = 0;
        var request = Request(ml, TimeSpan.FromSeconds(0.5), sample: true, maxTrials: 3) with
        {
            Candidates = [slow],
            FirstTrialPastBudget = trainer => told.Add((trainer, Volatile.Read(ref trials))),
        };

        var result = new TrialRunner(request, new CountingSink(() => Interlocked.Increment(ref trials))).Run(data, roles);

        var (trainer, trialsDone) = Assert.Single(told);
        Assert.Equal(slow.Name, trainer);
        Assert.Equal(0, trialsDone);   // said while the first trial was running
        Assert.NotEmpty(result.Trials);
    }

    [Fact]
    public void AFirstTrialWithinTheBudget_TellsNothing()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Table(ml, 3_000);
        var told = 0;
        new TrialRunner(Request(ml, TimeSpan.FromSeconds(60), sample: true, maxTrials: 2) with { FirstTrialPastBudget = _ => told++ }).Run(data, roles);
        Assert.Equal(0, told);
    }

    [Fact]
    public void ATableTooBigForItsBudget_IsSearchedWhole_WhenSamplingIsOff()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Table(ml, SearchSample.ProbeRows);
        var result = new TrialRunner(Request(ml, TimeSpan.FromSeconds(1), sample: false, maxTrials: 1)).Run(data, roles);
        Assert.Null(result.Sampling);
        Assert.Equal(SearchSample.ProbeRows, result.Folds.FoldOf.Count);
    }

    private sealed class SlowFit(IEstimator<ITransformer> inner, TimeSpan delay) : IEstimator<ITransformer>
    {
        public ITransformer Fit(IDataView input)
        {
            Thread.Sleep(delay);
            return inner.Fit(input);
        }

        public SchemaShape GetOutputSchema(SchemaShape inputSchema) => inner.GetOutputSchema(inputSchema);
    }

    [Fact]
    public void AProbeThatPassesItsCut_SizesTheSearchAtTheSmallestSample()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Table(ml, SearchSample.ProbeRows + 5_000);
        // Every fit takes 400 ms, so the probe's three folds take 1.2 s — over the cut of 1.5 × a tenth of a 4 s budget (0.6 s).
        var logistic = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        var slow = logistic with { Build = (context, point, columns, settings) => new SlowFit(logistic.Build(context, point, columns, settings), TimeSpan.FromMilliseconds(400)) };
        var request = Request(ml, TimeSpan.FromSeconds(4), sample: true) with { Candidates = [slow], KeepOutOfFold = true };

        var result = new TrialRunner(request).Run(data, roles);

        var sampling = Assert.IsType<SamplingOutcome>(result.Sampling);
        Assert.Equal(SearchSample.ProbeSample, sampling.SearchRows);
        Assert.True(sampling.ProbeSeconds >= SearchSample.ProbeCutShare * SearchSample.FirstTrialShare * 4);   // a lower bound: holds on any machine

        // The kept answers name rows of the whole table, not places in the sample: the label at each is the label kept.
        var labels = data.GetColumn<bool>("Label").ToArray();
        Assert.Equal(result.Folds.ValidatedRows().Count, result.OutOfFoldRows!.Distinct().Count());
        Assert.Contains(result.OutOfFoldRows!, row => row >= sampling.SearchRows);
        Assert.Equal(result.OutOfFoldRows!.Select(r => labels[r]), result.OutOfFold!.Label);
    }
}
