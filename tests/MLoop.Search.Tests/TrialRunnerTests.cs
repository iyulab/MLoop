using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Tuning;
using MLoop.Search.Validation;

namespace MLoop.Search.Tests;

/// <summary>
/// <see cref="TrialRunner"/> — the search loop: it always returns a model from its first trial,
/// records a failed trial and goes on, is the same search twice under one seed, stops at
/// once when the caller cancels, and refits the best on the whole partition.
/// </summary>
public sealed class TrialRunnerTests
{
    private sealed class Row
    {
        public bool Label { get; set; }
        public float X { get; set; }
        public float Z { get; set; }
        public string Colour { get; set; } = "";
    }

    private sealed record Auc(string Name = "auc", bool HigherIsBetter = true) : IMetricPolicy;

    private sealed class Sink : ITrialSink
    {
        public List<TrialResult> Seen { get; } = [];
        public void Completed(TrialResult trial, string rankingMetric) => Seen.Add(trial);
    }

    private static readonly string[] Colours = ["red", "green", "blue"];

    private static (IDataView Data, ColumnRoles Roles) Data(MLContext ml, int n = 240)
    {
        var random = new Random(11);
        var rows = Enumerable.Range(0, n).Select(_ =>
        {
            var colour = Colours[random.Next(3)];
            var x = (float)random.NextDouble();
            var positive = x + (colour == "red" ? 0.4 : 0) + random.NextDouble() * 0.5 > 0.9;
            return new Row { Label = positive, X = x, Z = (float)random.NextDouble(), Colour = colour };
        }).ToList();
        var roles = new ColumnRoles("Label", [new("X", ColumnRole.Numeric), new("Z", ColumnRole.Numeric), new("Colour", ColumnRole.Categorical)]);
        return (ml.Data.LoadFromEnumerable(rows), roles);
    }

    /// <summary>A clock that moves only when a test moves it: a trial takes the time its build says, on any machine.</summary>
    private sealed class SteppedTime : TimeProvider
    {
        private long _ticks;

        public TimeSpan Elapsed => TimeSpan.FromTicks(Interlocked.Read(ref _ticks));

        public override long TimestampFrequency => TimeSpan.TicksPerSecond;

        public override long GetTimestamp() => Interlocked.Read(ref _ticks);

        public void Advance(TimeSpan by) => Interlocked.Add(ref _ticks, by.Ticks);
    }

    [Theory]
    [InlineData(10, 10, null)]   // no blend: the budget is the search's
    [InlineData(10, 58, 60)]     // a blend whose members take no time to fit: nearly all of it
    [InlineData(10, 10, 12)]     // the search is never given less than its own budget
    public void ASearchWithABlendAfterIt_GoesOnWhileTheBlendCouldStillBeFitted(int budget, int about, int? withBlend)
    {
        var ml = new MLContext(seed: 1);
        var (data, _) = Data(ml);
        var time = new SteppedTime();
        var lbfgs = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        // A trial takes half a second of the search's clock.
        var timed = lbfgs with
        {
            Build = (context, point, columns, settings) =>
            {
                time.Advance(TimeSpan.FromSeconds(0.5));
                return lbfgs.Build(context, point, columns, settings);
            },
        };
        var request = Request(ml, TimeSpan.FromSeconds(budget), candidates: [timed]) with
        {
            KeepOutOfFold = true,
            KeepTopOutOfFold = 10,
            BudgetWithBlend = withBlend is { } whole ? TimeSpan.FromSeconds(whole) : null,
        };

        new TrialRunner(request, sink: null, time).Run(data, new ColumnRoles("Label", [new("X", ColumnRole.Numeric), new("Z", ColumnRole.Numeric)]));

        // Five members at 0.125 s each, a quarter more to be safe, and three hundredths of the whole: about a second and a half to three seconds.
        Assert.InRange(time.Elapsed.TotalSeconds, about - 2, about + 1);
    }

    /// <summary>
    /// A trial that takes the rest of the time leaves none to fit its model on every row, so with a blend after the search it is stopped early enough for
    /// that, and a quicker trainer goes on in what is left. The slow trainer waits for its cut here, as a fit that is stopped inside does.
    /// </summary>
    [Fact]
    public void ATrialThatLeavesNoTimeToFitItAgain_IsStopped_AndTheSearchGoesOn()
    {
        var ml = new MLContext(seed: 1);
        var (data, _) = Data(ml);
        var quick = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        var tree = CandidateCatalog.Binary(name => name == "FastTree").Single();
        var starts = 0;
        var slow = tree with
        {
            Build = (context, point, columns, settings) =>
            {
                // Quick once, so that it is proposed again; from then on longer than there is.
                if (starts++ > 0)
                    Thread.Sleep(TimeSpan.FromSeconds(4));
                return tree.Build(context, point, columns, settings);
            },
        };
        var request = Request(ml, TimeSpan.FromSeconds(3), candidates: [quick, slow]) with
        {
            KeepOutOfFold = true,
            KeepTopOutOfFold = 10,
            BudgetWithBlend = TimeSpan.FromSeconds(6),
        };

        var result = new TrialRunner(request, sink: null).Run(data, new ColumnRoles("Label", [new("X", ColumnRole.Numeric), new("Z", ColumnRole.Numeric)]));

        Assert.Equal(2, starts);
        Assert.Single(result.Trials, t => t.Trainer == "FastTree");
        Assert.Equal("LbfgsLogisticRegression", result.Trials[^1].Trainer);
    }

    private static SearchRequest Request(MLContext ml, TimeSpan budget, int? maxTrials = null, IReadOnlyList<TrainerCandidate>? candidates = null) => new(
        candidates ?? CandidateCatalog.Binary(name => name is "FastTree" or "LbfgsLogisticRegression"),
        new Auc(),
        scored => new Dictionary<string, double> { ["auc"] = ml.BinaryClassification.EvaluateNonCalibrated(scored).AreaUnderRocCurve },
        budget,
        new SearchSettings(Seed: 3),
        MaxTrials: maxTrials);

    [Fact]
    public void FixedHyperparameters_AreTheOneTrial_AndTheModel()
    {
        var ml = new MLContext(1);
        var (data, roles) = Data(ml);
        var searched = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 8)).Run(data, roles).Best;
        var candidate = CandidateCatalog.Binary().Single(c => c.Name == searched.Trainer);
        var point = candidate.Space.PointRecorded(searched.Parameters!.ToDictionary(p => p.Key, p => p.Value));

        var again = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), candidates: [candidate]) with { Fixed = point }).Run(data, roles);

        var trial = Assert.Single(again.Trials);
        Assert.Equal(searched.Parameters, trial.Parameters);
        Assert.Equal(searched.Metrics!["auc"], trial.Metrics!["auc"], 6);
        Assert.Throws<ArgumentException>(() => new TrialRunner(Request(ml, TimeSpan.FromMinutes(5)) with { Fixed = point }));
    }

    [Fact]
    public void ARecordedPoint_ReadsBackEveryTrainersValues_AndRefusesWhatIsNotItsOwn()
    {
        foreach (var candidate in CandidateCatalog.Binary().Concat(CandidateCatalog.Multiclass()).Concat(CandidateCatalog.Regression()))
        {
            var point = candidate.Space.PointAt([.. Enumerable.Repeat(0.37, candidate.Space.FeatureDim)]);
            var recorded = candidate.Space.Dimensions.ToDictionary(d => d.Name, d => d.Kind == DimensionKind.Choice
                ? point.Choice(d.Name) : point[d.Name].ToString("R", System.Globalization.CultureInfo.InvariantCulture));
            Assert.Equal(point.Values, candidate.Space.PointRecorded(recorded).Values);
            Assert.ThrowsAny<ArgumentException>(() => candidate.Space.PointRecorded(new Dictionary<string, string>(recorded) { ["NoSuchThing"] = "1" }));
        }
    }

    [Fact]
    public void ASearch_RanksTrialsByTheMetric_AndRefitsTheBest()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var sink = new Sink();

        var result = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 10), sink).Run(data, roles);

        Assert.Equal(10, result.Trials.Count);
        Assert.Equal(result.Trials, sink.Seen);
        Assert.Equal(result.Trials.Where(t => t.Succeeded).Max(t => t.Metrics!["auc"]), result.Best.Metrics!["auc"]);
        Assert.All(result.Trials, t => Assert.Contains(t.Trainer, new[] { "FastTree", "LbfgsLogisticRegression" }));
        // A schema is a trainer: the categories' encoding follows from their counts, it is not searched.
        Assert.All(result.Trials, t => Assert.DoesNotContain(t.Parameters!, p => p.Key == "CategoricalEncoding"));
        Assert.Equal(FoldPlan.DefaultFolds, result.BestValidation.Folds);
        // Each scored trial carries the standard error its folds give — what tells two trials' scores apart.
        Assert.All(result.Trials.Where(t => t.Succeeded), t => Assert.True(t.StandardError!["auc"] > 0));
        Assert.Equal(result.BestValidation.StandardError!["auc"], result.Best.StandardError!["auc"]);
        Assert.Null(result.FallbackReason);
        var auc = ml.BinaryClassification.EvaluateNonCalibrated(result.Model.Transform(data)).AreaUnderRocCurve;
        Assert.True(auc > 0.7, $"refit model auc {auc}");
    }

    [Fact]
    public void ATreeTrainer_IsTriedAtAQuarterOfItsLibrarysTreesAndThenAtTheDefaults_RightAfterTheCheapStart()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);

        var result = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 12), null).Run(data, roles);

        var trees = result.Trials.Where(t => t.Trainer == "FastTree").ToList();
        string Trees(int i) => trees[i].Parameters!.Single(p => p.Key == "NumberOfTrees").Value;
        Assert.Equal("4", Trees(0));      // the cheap start first
        Assert.Equal("25", Trees(1));     // then a quarter of the defaults' trees
        Assert.Equal("100", Trees(2));    // then the defaults
        Assert.Equal("20", trees[2].Parameters!.Single(p => p.Key == "NumberOfLeaves").Value);
    }

    [Fact]
    public void KeptOutOfFoldAnswers_AreTheBestTrialsOnEveryRowOnce()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);

        var result = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 6) with { KeepOutOfFold = true }).Run(data, roles);

        // Five folds validate every row of the partition once, each by the model fitted without its fold.
        var outOfFold = Assert.IsType<MLoop.Search.Validation.OutOfFoldScores>(result.OutOfFold);
        Assert.Equal(240, outOfFold.Count);
        Assert.Equal(240, outOfFold.Label.Count(l => l) + outOfFold.Label.Count(l => !l));
        Assert.All(outOfFold.Weight, w => Assert.Equal(1f, w));
        // Its answers are the kept trial's: their AUC over all the rows sits with the folds' mean.
        var positives = Enumerable.Range(0, outOfFold.Count).Where(i => outOfFold.Label[i]).Select(i => outOfFold.Score[i]).ToArray();
        var negatives = Enumerable.Range(0, outOfFold.Count).Where(i => !outOfFold.Label[i]).Select(i => outOfFold.Score[i]).ToArray();
        var pooled = positives.Sum(p => negatives.Count(n => n < p) + 0.5 * negatives.Count(n => n == p)) / ((double)positives.Length * negatives.Length);
        Assert.InRange(pooled, result.Best.Metrics!["auc"] - 0.05, result.Best.Metrics!["auc"] + 0.05);
        // Each answer names the partition's row it is of: every row once, and the label there is the label kept.
        var labels = data.GetColumn<bool>("Label").ToArray();
        Assert.Equal(Enumerable.Range(0, 240), result.OutOfFoldRows!.Order());
        Assert.Equal(result.OutOfFoldRows!.Select(r => labels[r]), outOfFold.Label);
        // Both candidates give a probability.
        Assert.Equal(240, outOfFold.Probability!.Count);
    }

    [Fact]
    public void AMulticlassSearch_KeepsEachRowsClassProbabilities_AndItsTrueSlot()
    {
        var ml = new MLContext(seed: 1);
        var (data, _) = Data(ml);
        var keyed = ml.Transforms.Conversion.MapValueToKey("Class", "Colour").Fit(data).Transform(data);
        var request = new SearchRequest(
            CandidateCatalog.Multiclass(name => name == "LbfgsMaximumEntropy"),
            new Auc("macro_accuracy"),
            scored => new Dictionary<string, double> { ["macro_accuracy"] = ml.MulticlassClassification.Evaluate(scored, "Class").MacroAccuracy },
            TimeSpan.FromMinutes(5), new SearchSettings(Seed: 3), MaxTrials: 2, KeepOutOfFold: true);
        var roles = new ColumnRoles("Class", [new("X", ColumnRole.Numeric), new("Z", ColumnRole.Numeric)]);

        var outOfFold = Assert.IsType<MLoop.Search.Validation.OutOfFoldScores>(new TrialRunner(request).Run(keyed, roles).OutOfFold);

        Assert.True(outOfFold.IsMulticlass);
        Assert.Equal(240, outOfFold.Count);
        Assert.All(outOfFold.ClassProbabilities, p => Assert.Equal(3, p.Length));
        Assert.All(outOfFold.Class, c => Assert.InRange(c, 0, 2));
    }

    [Fact]
    public void OutOfFoldAnswers_AreNotKept_UnlessAsked()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var binary = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 2)).Run(data, roles);
        Assert.Null(binary.OutOfFold);
        Assert.Null(binary.OutOfFoldRows);

        var (values, valueRoles, request) = RegressionSearch(ml, maxTrials: 2, keepTop: 0);
        Assert.Null(new TrialRunner(request with { KeepOutOfFold = false }).Run(values, valueRoles).OutOfFold);
    }

    // The ensemble's first step: the best few trials keep their answers, a regression's included, and come back with the pipelines
    // that made them. Asked for nothing, a search keeps what it always kept (the test above).
    private static (IDataView Data, ColumnRoles Roles, SearchRequest Request) RegressionSearch(MLContext ml, int maxTrials, int keepTop)
    {
        var (data, _) = Data(ml);
        var x = ml.Transforms.CopyColumns("Y", "X").Fit(data).Transform(data);
        var request = new SearchRequest(
            CandidateCatalog.Regression(name => name is "FastTree" or "LbfgsPoissonRegression" or "FastForest"),
            new Auc("rmse", HigherIsBetter: false),
            scored => new Dictionary<string, double> { ["rmse"] = ml.Regression.Evaluate(scored, "Y").RootMeanSquaredError },
            TimeSpan.FromMinutes(5), new SearchSettings(Seed: 3), Stratify: false, MaxTrials: maxTrials, KeepOutOfFold: true, KeepTopOutOfFold: keepTop);
        return (x, new ColumnRoles("Y", [new("Z", ColumnRole.Numeric), new("Colour", ColumnRole.Categorical)]), request);
    }

    // A trainer drawn by what it costs can go untried for a whole search when it is the dearest of them, and a blend cannot hold what was never tried.
    [Fact]
    public void ASearchThatOpensEveryTrainer_TriesEachOnceCheapestFirst_ThenItsLeadersNextSettings()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles, request) = RegressionSearch(ml, maxTrials: 5, keepTop: 0);
        var cheapestFirst = request.Candidates.OrderBy(c => c.InitialCost).Select(c => c.Name).ToArray();

        var orders = Enumerable.Range(1, 6).Select(seed => request with { Settings = new SearchSettings(Seed: seed) }).Select(seeded =>
            (Drawn: new TrialRunner(seeded).Run(data, roles).Trials, Opened: new TrialRunner(seeded with { OpenEveryTrainer = true }).Run(data, roles).Trials)).ToList();

        Assert.Contains(orders, o => o.Drawn.Take(3).Select(t => t.Trainer).Distinct().Count() < 3);
        Assert.All(orders, o =>
        {
            Assert.Equal(cheapestFirst, o.Opened.Take(3).Select(t => t.Trainer));
            var leader = o.Opened.Take(3).MinBy(t => t.Metrics!["rmse"])!.Trainer;
            if (leader != "LbfgsPoissonRegression")   // it has no starting settings to go through
                Assert.Equal(leader, o.Opened[3].Trainer);
        });
    }

    // The best so many by score, and the best two of each trainer beside them.
    private static void AssertTheBestAndEachTrainers(SearchResult result, int best, bool higherIsBetter = false)
    {
        double Loss(TrialResult t) => higherIsBetter ? -t.Metrics!["auc"] : t.Metrics!["rmse"];
        var ordered = result.Trials.Where(t => t.Succeeded).OrderBy(Loss).ToList();
        var expected = ordered.Take(best).Union(ordered.GroupBy(t => t.Trainer).SelectMany(g => g.Take(2))).OrderBy(Loss);
        Assert.Equal(expected, result.Retained!.Select(r => r.Trial));
    }

    [Fact]
    public void TheBestFewTrialsOfARegression_KeepTheirAnswers_BestFirst_WithTheirPipelines()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles, request) = RegressionSearch(ml, maxTrials: 6, keepTop: 3);

        var result = new TrialRunner(request).Run(data, roles);

        var retained = Assert.IsAssignableFrom<IReadOnlyList<RetainedTrial>>(result.Retained);
        AssertTheBestAndEachTrainers(result, 3);
        foreach (var kept in retained)
        {
            Assert.True(kept.OutOfFold.IsRegression);
            Assert.Equal(240, kept.OutOfFold.Count);
            Assert.Equal(240, kept.OutOfFold.Target.Count);
            Assert.Equal(240, kept.OutOfFold.Score.Count);
            Assert.NotNull(kept.Pipeline(new MLContext(seed: 1)));
        }
        // Best first: the rmse never goes down the list, and the first is the top-scoring trial.
        var rmse = retained.Select(r => r.Trial.Metrics!["rmse"]).ToArray();
        Assert.Equal(rmse.OrderBy(v => v), rmse);
        Assert.Equal(result.TopScoring.Metrics!["rmse"], rmse[0]);
        // The winner's own answers are among them.
        Assert.True(result.OutOfFold!.IsRegression);
    }

    [Fact]
    public void ARegression_KeepsTheWinnersAnswers_AndNoOthers_WhenOnlyThoseAreAsked()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles, request) = RegressionSearch(ml, maxTrials: 2, keepTop: 0);

        var result = new TrialRunner(request).Run(data, roles);

        var targets = data.GetColumn<float>("Y").ToArray();
        Assert.True(result.OutOfFold!.IsRegression);
        Assert.Equal(Enumerable.Range(0, 240), result.OutOfFoldRows!.Order());
        Assert.Equal(result.OutOfFoldRows!.Select(r => targets[r]), result.OutOfFold.Target);
        Assert.Null(result.Retained);
    }

    [Fact]
    public void ABinarySearch_KeepsTheAskedNumberOfTrials_EvenFarFromTheTop()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);

        var result = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 8) with { KeepOutOfFold = true, KeepTopOutOfFold = 4 }).Run(data, roles);

        var retained = result.Retained!;
        AssertTheBestAndEachTrainers(result, 4, higherIsBetter: true);
        Assert.All(retained, r => Assert.False(r.OutOfFold.IsRegression));
        var auc = retained.Select(r => r.Trial.Metrics!["auc"]).ToArray();
        Assert.Equal(auc.OrderByDescending(v => v), auc);
    }

    [Fact]
    public void TheRetentionRule_KeepsTheTopAndTheNearOnes_AndTheBestFewWhateverTheirDistance()
    {
        double[] values = [0.90, 0.50, 0.88, 0.30, 0.70];   // the top is trial 0; with a margin of 0.02 trial 2 is near it

        // Nothing asked: only what a calibration of the kept trial could need.
        Assert.Equal([true, false, true, false, false], TrialRunner.KeepsOutOfFold(values, 0, 0.02, higherIsBetter: true, keepTop: 0));
        // The best three by score: trial 4 (0.70) joins though it is far from the top; trial 1 (0.50) does not.
        Assert.Equal([true, false, true, false, true], TrialRunner.KeepsOutOfFold(values, 0, 0.02, higherIsBetter: true, keepTop: 3));
        // Each trainer's best two stay beside them: trials 1 and 3 are the only ones of theirs.
        Assert.Equal([true, true, true, true, true], TrialRunner.KeepsOutOfFold(values, 0, 0.02, higherIsBetter: true, keepTop: 3, ["a", "b", "a", "b", "a"]));
        // A trainer's third trial is not one of its best two.
        Assert.Equal([true, true, true, false, false], TrialRunner.KeepsOutOfFold(values, 0, 0.02, higherIsBetter: true, keepTop: 1, ["a", "b", "a", "a", "a"]));
        // More asked than there are trials: all of them.
        Assert.All(TrialRunner.KeepsOutOfFold(values, 0, 0.02, higherIsBetter: true, keepTop: 9), kept => Assert.True(kept));
        // A lower-is-better metric ranks the other way round.
        double[] errors = [1.0, 5.0, 1.1, 9.0, 3.0];
        Assert.Equal([true, false, true, false, false], TrialRunner.KeepsOutOfFold(errors, 0, 0.2, higherIsBetter: false, keepTop: 0));
        Assert.Equal([true, false, true, false, true], TrialRunner.KeepsOutOfFold(errors, 0, 0.2, higherIsBetter: false, keepTop: 3));
        // Between two of one score, far from the top, the earlier trial ranks first.
        Assert.Equal([true, true, true, false], TrialRunner.KeepsOutOfFold([0.9, 0.5, 0.5, 0.5], 0, 0, higherIsBetter: true, keepTop: 3));
    }

    [Fact]
    public void AskingForTheBestTrialsAnswers_NeedsTheAnswersKept_AndANonNegativeNumber()
    {
        var ml = new MLContext(seed: 1);

        Assert.Throws<ArgumentException>(() => new TrialRunner(Request(ml, TimeSpan.FromMinutes(1)) with { KeepTopOutOfFold = 2 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TrialRunner(Request(ml, TimeSpan.FromMinutes(1)) with { KeepOutOfFold = true, KeepTopOutOfFold = -1 }));
    }

    [Fact]
    public void TheFirstTrial_FinishesWhateverTheBudget()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);

        var result = new TrialRunner(Request(ml, TimeSpan.Zero)).Run(data, roles);

        Assert.Single(result.Trials);
        Assert.True(result.Best.Succeeded);
        Assert.Equal("FastTree", result.Best.Trainer);     // the cheapest by ECI goes first
    }

    [Fact]
    public void ASeed_IsTheSameSearch()
    {
        static string Run()
        {
            var ml = new MLContext(seed: 1);
            var (data, roles) = Data(ml);
            var result = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 8)).Run(data, roles);
            return string.Join("\n", result.Trials.Select(t =>
                $"{t.Trainer} {string.Join(",", t.Parameters!.Select(p => $"{p.Key}={p.Value}"))} {t.Metrics?["auc"]:R}"));
        }

        Assert.Equal(Run(), Run());
    }

    [Fact]
    public void ASeed_IsTheSameSearch_HoweverLongItsTrialsTake()
    {
        // A busy machine slows trials unevenly. Here one run's FastTree trials take far longer than the
        // other's; if the proposer read the clock, the schema it picks after the first trial would differ.
        static string Run(TimeSpan fastTreeDelay)
        {
            var ml = new MLContext(seed: 1);
            var (data, roles) = Data(ml);
            var candidates = CandidateCatalog.Binary(name => name is "FastTree" or "LbfgsLogisticRegression")
                .Select(c => c.Name != "FastTree" ? c : c with
                {
                    Build = (context, point, columns, settings) =>
                    {
                        Thread.Sleep(fastTreeDelay);
                        return c.Build(context, point, columns, settings);
                    },
                })
                .ToList();
            var result = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 8, candidates)).Run(data, roles);
            return string.Join("\n", result.Trials.Select(t =>
                $"{t.Trainer} {string.Join(",", t.Parameters!.Select(p => $"{p.Key}={p.Value}"))} {t.Metrics?["auc"]:R}"));
        }

        Assert.Equal(Run(TimeSpan.Zero), Run(TimeSpan.FromMilliseconds(400)));
    }

    /// <summary>
    /// The preprocessing steps are fitted inside each fold, on its training rows, and once more on the
    /// whole partition for the refit — never on the whole partition before a fold is scored.
    /// </summary>
    [Fact]
    public void PreprocessSteps_AreFittedOnEachFoldsTrainingRows_ThenOnTheWholePartition()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var recorder = new FitRecorder(ml.Transforms.NormalizeMinMax("X", "X"));

        var result = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 2) with { Preprocess = recorder }).Run(data, roles);

        var total = data.GetRowCount()!.Value;
        Assert.Equal(result.Trials.Count * result.BestValidation.Folds + 1, recorder.Rows.Count);
        Assert.All(recorder.Rows.Take(recorder.Rows.Count - 1), rows => Assert.InRange(rows, 1, total - 1));
        Assert.Equal(total, recorder.Rows[^1]);
        Assert.Contains("X", result.Model.Transform(data).Schema.Select(c => c.Name));
    }

    private sealed class FitRecorder(IEstimator<ITransformer> inner) : IEstimator<ITransformer>
    {
        public List<long> Rows { get; } = [];

        public ITransformer Fit(IDataView input)
        {
            long n = 0;
            using (var cursor = input.GetRowCursor([]))
                while (cursor.MoveNext())
                    n++;
            Rows.Add(n);
            return inner.Fit(input);
        }

        public SchemaShape GetOutputSchema(SchemaShape inputSchema) => inner.GetOutputSchema(inputSchema);
    }

    /// <summary>
    /// A trial whose schema's last trial took longer than the time left is not started — it could only run
    /// past the deadline and be dropped. Each trial here takes 2 s on the search's clock (the build moves it) under a
    /// 6 s budget: the second starts with about 3.4 s left before the refit, a third would start with about 1.4 s left.
    /// </summary>
    [Fact]
    public void ATrialThatCannotFinishInTheTimeLeft_IsNotStarted()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var builds = 0;
        var time = new SteppedTime();
        var lbfgs = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        var slow = lbfgs with
        {
            Build = (context, point, columns, settings) =>
            {
                builds++;
                time.Advance(TimeSpan.FromSeconds(2));
                return lbfgs.Build(context, point, columns, settings);
            },
        };
        // Numeric columns only — one schema, the one trainer.
        var numeric = new ColumnRoles("Label", [new("X", ColumnRole.Numeric), new("Z", ColumnRole.Numeric)]);

        var result = new TrialRunner(Request(ml, TimeSpan.FromSeconds(6), candidates: [slow]), sink: null, time).Run(data, numeric);

        Assert.Equal(2, result.Trials.Count);
        Assert.Equal(3, builds);   // the two trials, and the refit, which builds its pipeline in a context of its own
    }

    /// <summary>
    /// When the slow schema no longer fits the time left, the search goes on with the one that does, rather
    /// than end with budget unspent: on the search's clock the slow trainer takes 2 s a trial and the fast one a
    /// tenth, under a 6 s budget.
    /// </summary>
    [Fact]
    public void WhenOneSchemaNoLongerFits_TheTimeLeftGoesToOneThatDoes()
    {
        var ml = new MLContext(seed: 1);
        var (data, _) = Data(ml);
        var time = new SteppedTime();
        var lbfgs = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        var slow = lbfgs with
        {
            Name = "Slow",
            InitialCost = 0.1,   // the cheapest by estimate, so it is drawn first
            Build = (context, point, columns, settings) =>
            {
                time.Advance(TimeSpan.FromSeconds(2));
                return lbfgs.Build(context, point, columns, settings);
            },
        };
        var fast = lbfgs with
        {
            Build = (context, point, columns, settings) =>
            {
                time.Advance(TimeSpan.FromSeconds(0.1));
                return lbfgs.Build(context, point, columns, settings);
            },
        };
        var numeric = new ColumnRoles("Label", [new("X", ColumnRole.Numeric), new("Z", ColumnRole.Numeric)]);

        var result = new TrialRunner(Request(ml, TimeSpan.FromSeconds(6), candidates: [slow, fast]), sink: null, time).Run(data, numeric);

        var lastSlow = result.Trials.ToList().FindLastIndex(t => t.Trainer == "Slow");
        Assert.True(lastSlow >= 0);
        Assert.Contains(result.Trials.Skip(lastSlow + 1), t => t.Trainer == fast.Name);
        Assert.True(time.Elapsed < TimeSpan.FromSeconds(9), $"took {time.Elapsed.TotalSeconds:0.0} s");
    }

    /// <summary>
    /// A trainer the budget stops late is not started when what is known of it - so many times the opening trial - does not fit the time left. The opening
    /// trial takes 2 s on the search's clock and the late trainer is known to take ten times that: within 12 s it is never built, within 60 s it is.
    /// Without a text column nothing is known and it runs as any other.
    /// </summary>
    [Theory]
    [InlineData(12, true, false)]
    [InlineData(60, true, true)]
    [InlineData(12, false, true)]
    public void ATrainerTheBudgetStopsLate_IsStartedOnlyWhenItFits(int budget, bool withText, bool started)
    {
        var ml = new MLContext(seed: 1);
        var (data, _) = Data(ml);
        var time = new SteppedTime();
        var lbfgs = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        var lateBuilds = 0;
        var opener = lbfgs with
        {
            Name = "Opener",
            InitialCost = 0.1,
            Build = (context, point, columns, settings) =>
            {
                time.Advance(TimeSpan.FromSeconds(2));
                return lbfgs.Build(context, point, columns, settings);
            },
        };
        var late = lbfgs with
        {
            InitialCost = 0.11,
            ManyClassTextFrom = 2,
            ManyClassTextTrialsOfTheOpener = 10,
            Build = (context, point, columns, settings) =>
            {
                lateBuilds++;
                time.Advance(TimeSpan.FromSeconds(2));
                return lbfgs.Build(context, point, columns, settings);
            },
        };
        var roles = new ColumnRoles("Label", [new("X", ColumnRole.Numeric), new("Colour", withText ? ColumnRole.Text : ColumnRole.Categorical)]);

        new TrialRunner(Request(ml, TimeSpan.FromSeconds(budget), candidates: [opener, late]), sink: null, time).Run(data, roles);

        Assert.Equal(started, lateBuilds > 0);
    }

    [Fact]
    public void AFailedTrial_IsRecorded_AndTheSearchGoesOn()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var broken = new TrainerCandidate("Broken", new SearchSpace([SearchDimension.Integer("N", 1, 10, defaultValue: 1)]), 0.5,
            (_, _, _, _) => throw new InvalidOperationException("this trainer cannot fit"));
        var candidates = new[] { broken }.Concat(CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression")).ToList();

        var result = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 6, candidates)).Run(data, roles);

        var failed = Assert.Single(result.Trials.Where(t => t.Trainer == "Broken").Take(1));
        Assert.Equal("this trainer cannot fit", failed.Error);
        Assert.False(failed.Succeeded);
        Assert.Equal("LbfgsLogisticRegression", result.Best.Trainer);
    }

    [Fact]
    [Trait("Category", "Slow")]   // the cut is a wall-clock event, so the margins here measure the runner too
    public void AFailureAfterTheBudgetsCut_IsTheCut_NotAFailedTrial()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var lbfgs = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        // Runs past the budget and then fails with something other than OperationCanceledException,
        // as a trainer that loses or wraps the cancellation does.
        var late = new TrainerCandidate("Late", new SearchSpace([SearchDimension.Integer("N", 1, 10, defaultValue: 1)]), 100,
            (_, _, _, _) =>
            {
                Thread.Sleep(TimeSpan.FromSeconds(3));
                throw new InvalidOperationException("stopped mid-fit");
            });
        var sink = new Sink();

        var result = new TrialRunner(Request(ml, TimeSpan.FromSeconds(2), candidates: [lbfgs, late]), sink).Run(data, roles);

        Assert.DoesNotContain(result.Trials, t => t.Error == "stopped mid-fit");
        Assert.DoesNotContain(sink.Seen, t => t.Error == "stopped mid-fit");
        Assert.All(result.Trials, t => Assert.True(t.Succeeded));
    }

    [Fact]
    public void WhenEveryTrialFails_TheSearchSaysWhy()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var broken = new TrainerCandidate("Broken", new SearchSpace([SearchDimension.Integer("N", 1, 10)]), 1,
            (_, _, _, _) => throw new InvalidOperationException("no native library"));

        var ex = Assert.Throws<SearchFailedException>(() => new TrialRunner(Request(ml, TimeSpan.Zero, candidates: [broken])).Run(data, roles));

        Assert.Contains("Broken: no native library", ex.Message);
        Assert.NotEmpty(ex.Trials);
        Assert.False(ex.AllTrainersRetired);   // the budget ended the search, not the retirement
    }

    [Fact]
    public void ATrainerThatFailsEveryTry_IsRetiredAfterThreeFailures_AndTheOthersGoOn()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var broken = new TrainerCandidate("Broken", new SearchSpace([SearchDimension.Integer("N", 1, 10, defaultValue: 1)]), 0.5,
            (_, _, _, _) => throw new InvalidOperationException("no native library"));
        var candidates = new[] { broken }.Concat(CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression")).ToList();

        var result = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 12, candidates)).Run(data, roles);

        Assert.Equal(TrialRunner.FailuresToRetire, result.Trials.Count(t => t.Trainer == "Broken"));
        Assert.True(result.Trials.Count(t => t.Trainer == "LbfgsLogisticRegression") > 3);
        Assert.Equal("LbfgsLogisticRegression", result.Best.Trainer);
    }

    /// <summary>A trial that finishes with an undefined metric is no more a score than one that fails, and the search must end on either.</summary>
    [Fact]
    public void WhenNoTrialsMetricIsDefined_TheSearchEnds()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var request = Request(ml, TimeSpan.FromMinutes(5), maxTrials: 1, CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").ToList());

        var ex = Assert.Throws<SearchFailedException>(() => new TrialRunner(request with { Metric = new Auc("undefined") }).Run(data, roles));

        Assert.Equal(TrialRunner.FailuresToRetire, ex.Trials.Count);
        Assert.True(ex.AllTrainersRetired);
    }

    /// <summary>
    /// The first trial is let finish past the budget so that there is a model; once one has finished with an undefined metric, a later one
    /// is stopped at the budget like any other. SDCA runs all its passes on a few rows on a line, which took minutes of a budget of seconds.
    /// </summary>
    [Fact]
    public void WhenNoTrialsMetricIsDefined_ALongFitIsStoppedAtTheBudget()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var finished = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        var started = new List<MLContext>();
        var endless = new TrainerCandidate("Endless", new SearchSpace([SearchDimension.Integer("N", 1, 10, defaultValue: 1)]), 1000,
            (context, _, c, _) =>
            {
                started.Add(context);
                return context.BinaryClassification.Trainers.UnendingSdcaLogisticRegression(c.Label, c.Features);
            });
        var clock = System.Diagnostics.Stopwatch.StartNew();

        var ex = Assert.Throws<SearchFailedException>(() => new TrialRunner(
            Request(ml, TimeSpan.FromSeconds(3), candidates: [finished, endless]) with { Metric = new Auc("undefined") }).Run(data, roles));

        Assert.NotEmpty(started);
        Assert.All(ex.Trials, t => Assert.Equal(finished.Name, t.Trainer));   // the cut one is no result
        Assert.False(ex.AllTrainersRetired);
        Assert.True(clock.Elapsed < TimeSpan.FromSeconds(30), $"{clock.Elapsed}");
    }

    [Fact]
    public void WhenEveryTrainerIsRetired_TheSearchEndsAtOnce_NotAtTheEndOfTheBudget()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        TrainerCandidate Broken(string name, string reason) => new(name, new SearchSpace([SearchDimension.Integer("N", 1, 10, defaultValue: 1)]), 0.5,
            (_, _, _, _) => throw new InvalidOperationException(reason));

        var ex = Assert.Throws<SearchFailedException>(() =>
            new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), candidates: [Broken("A", "no native library"), Broken("B", "column unreadable")])).Run(data, roles));

        // Six failed trials and no more: a search that waited out the 300 s budget would still be trying.
        Assert.Equal(2 * TrialRunner.FailuresToRetire, ex.Trials.Count);
        Assert.True(ex.AllTrainersRetired);
        Assert.Contains("retired", ex.Message);
        Assert.Contains("A: no native library", ex.Message);
        Assert.Contains("B: column unreadable", ex.Message);
    }

    [Fact]
    public void ATrainerThatHasScored_IsNotRetiredByLaterFailures()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        var lbfgs = CandidateCatalog.Binary(name => name == "LbfgsLogisticRegression").Single();
        var builds = 0;
        // The first build works; the next six fail (settings that cannot fit); the refit's build, after them, works.
        var flaky = new TrainerCandidate("Flaky", lbfgs.Space, lbfgs.InitialCost, (context, point, columns, settings) =>
            ++builds is > 1 and <= 7 ? throw new InvalidOperationException("these settings cannot fit") : lbfgs.Build(context, point, columns, settings));

        var result = new TrialRunner(Request(ml, TimeSpan.FromMinutes(5), maxTrials: 7, candidates: [flaky])).Run(data, roles);

        Assert.Equal(6, result.Trials.Count(t => t.Error is not null));
        Assert.Equal("Flaky", result.Best.Trainer);
    }

    [Fact]
    public void TheCallersCancellation_StopsTheSearch()
    {
        var ml = new MLContext(seed: 1);
        var (data, roles) = Data(ml);
        using var cts = new CancellationTokenSource();
        var sink = new CancelAfterFirst(cts);

        Assert.ThrowsAny<OperationCanceledException>(() =>
            new TrialRunner(Request(ml, TimeSpan.FromMinutes(5)), sink).Run(data, roles, cts.Token));
        Assert.Single(sink.Seen);
    }

    private sealed class CancelAfterFirst(CancellationTokenSource cts) : ITrialSink
    {
        public List<TrialResult> Seen { get; } = [];

        public void Completed(TrialResult trial, string rankingMetric)
        {
            Seen.Add(trial);
            cts.Cancel();
        }
    }

    /// <summary>The training rows are kept in memory for the search while their weight fits the limit — a text cell weighs a kilobyte — and read from their source past it.</summary>
    [Theory]
    [InlineData(1_000, 20, 0, true)]
    [InlineData(1_000_000, 50, 0, true)]        // exactly the limit
    [InlineData(1_000_001, 50, 0, false)]
    [InlineData(5_000_000, 100, 0, false)]
    [InlineData(100_000, 3, 2, false)]          // a corpus: 100,000 rows of two documents is some 200 MB of text but 5,000 times its cell count
    [InlineData(10_000, 12, 2, true)]
    public void TheTrainingRows_AreKeptInMemoryWhileTheyFit(long rows, int columns, int textColumns, bool kept)
        => Assert.Equal(kept, TrialRunner.KeepsRowsInMemory(rows, columns, textColumns));

    /// <summary>
    /// The one-standard-error rule, from a large top model: the smallest model within the margin is kept, the better
    /// score between two of one size. Under the size it starts at, or without a margin, the top trial stands.
    /// </summary>
    [Fact]
    public void ALargeTopModel_GivesWayToTheSmallestWithinOneStandardError()
    {
        var auc = new Auc();
        var big = TrialRunner.LargeModelSize;
        (double, double)[] trials = [(0.80, 16), (0.952, 2 * big), (0.948, 40), (0.949, 40), (0.930, 1)];

        Assert.Equal(3, TrialRunner.Choose(trials, top: 1, margin: 0.005, auc));   // 0.949 and 0.948 both inside; 40 < 2·big, the better of the two
        Assert.Equal(1, TrialRunner.Choose(trials, top: 1, margin: 0, auc));       // no margin, no other trial inside
        (double, double)[] small = [(0.952, big - 1), (0.951, 1)];
        Assert.Equal(0, TrialRunner.Choose(small, top: 0, margin: 0.005, auc));    // a top model under the size stands
    }

    [Fact]
    public void ForALowerIsBetterMetric_TheMarginIsAbove()
    {
        var rmse = new Auc("rmse", HigherIsBetter: false);
        (double, double)[] trials = [(1.00, 3 * TrialRunner.LargeModelSize), (1.04, 10), (1.20, 1)];

        Assert.Equal(1, TrialRunner.Choose(trials, top: 0, margin: 0.05, rmse));
    }

    [Fact]
    public void AModelsSize_IsTreesTimesLeaves_AndOneForALinearModel()
    {
        var forest = CandidateCatalog.Binary().Single(c => c.Name == "FastForest");
        var linear = CandidateCatalog.Binary().Single(c => c.Name == "LbfgsLogisticRegression");

        Assert.Equal(16, TrainerCandidate.ModelSize(forest.Space.PointAt(forest.Space.Default)));   // 4 trees × 4 leaves
        Assert.Equal(1, TrainerCandidate.ModelSize(linear.Space.PointAt(linear.Space.Default)));
    }

    private static double Size(TrialResult trial) => trial.Parameters!
        .Where(p => p.Key is "NumberOfTrees" or "NumberOfLeaves")
        .Aggregate(1.0, (size, p) => size * double.Parse(p.Value, System.Globalization.CultureInfo.InvariantCulture));

    [Fact]
    public void ALightGbmTrialThatFindsNoSplit_SaysSo_AndOtherFailuresKeepTheirWords()
    {
        // The exception ML.NET throws on a tree without nodes; the native library does not run on every machine that tests this.
        var noSplit = new InvalidOperationException("fit failed", new ArgumentNullException("items"));

        Assert.StartsWith("no split was found", TrialRunner.WhyItFailed("LightGbmOva", noSplit), StringComparison.Ordinal);
        Assert.Contains("'items'", TrialRunner.WhyItFailed("FastTree", noSplit), StringComparison.Ordinal);
        Assert.Equal("other", TrialRunner.WhyItFailed("LightGbm", new InvalidOperationException("other")));
    }

    private sealed class FarOutRow
    {
        public float Marked { get; set; }
        public float Z { get; set; }
        public float Y { get; set; }
    }

    // Answers 2.5, and no number when its rows lack one of the two far-out ones: only a part without them is answered.
    private sealed class NeedsBothFarOutRows(MLContext ml, IEstimator<ITransformer> inner) : IEstimator<ITransformer>
    {
        public ITransformer Fit(IDataView input)
        {
            var answer = input.GetColumn<float>("Marked").Sum() == 2 ? "2.5" : "log(-1.0)";
            return inner.Append(ml.Transforms.Expression("Score", $"(s) => {answer} + 0 * s", "Score")).Fit(input);
        }

        public SchemaShape GetOutputSchema(SchemaShape inputSchema) => inner.GetOutputSchema(inputSchema);
    }

    /// <summary>
    /// A model that answers no number for a part has no score for the parts it does answer: here those without the two far-out labels are the easy ones,
    /// and the mean over them alone won the search.
    /// </summary>
    [Fact]
    public void ARegressionThatAnswersNoNumberOnAPart_IsNotJudgedByTheOthers()
    {
        var ml = new MLContext(1);
        var random = new Random(2);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 90).Select(i =>
        {
            var z = random.NextSingle();
            return i < 2 ? new FarOutRow { Marked = 1, Z = z, Y = 1000 } : new FarOutRow { Z = z, Y = 5 * z };
        }).ToArray());
        var honest = CandidateCatalog.Regression(name => name == "FastTree").Single();
        var silent = honest with
        {
            Name = "Silent",
            Build = (context, point, columns, settings) => new NeedsBothFarOutRows(context, honest.Build(context, point, columns, settings)),
        };
        var request = new SearchRequest([silent, honest], new Auc("rmse", HigherIsBetter: false),
            scored => scored.GetColumn<float>("Score").All(float.IsFinite)
                ? new Dictionary<string, double> { ["rmse"] = ml.Regression.Evaluate(scored, "Y").RootMeanSquaredError } : new Dictionary<string, double>(),
            TimeSpan.FromMinutes(5), new SearchSettings(Seed: 3), Stratify: false, MaxTrials: 6);

        var result = new TrialRunner(request).Run(data, new ColumnRoles("Y", [new("Z", ColumnRole.Numeric), new("Marked", ColumnRole.Numeric)]));

        var unanswered = result.Trials.Where(t => t.Trainer == "Silent").ToList();
        Assert.NotEmpty(unanswered);
        Assert.All(unanswered, t => Assert.Contains(t.FoldMetrics!, part => part.Count > 0));
        Assert.All(unanswered, t => Assert.Empty(t.Metrics!));
        Assert.Equal("FastTree", result.Best.Trainer);
    }
}
