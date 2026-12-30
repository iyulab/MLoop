using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Validation;

namespace MLoop.Search.Tests;

/// <summary>
/// A regression ranked by its mean absolute error also tries the chosen settings fitted for that error: the trainers minimize the squared one, so
/// a few rows with labels far from the rest decide what they learn. The second fit is kept only when it scores better on the same parts.
/// </summary>
public sealed class AbsoluteErrorFitTests
{
    private sealed class Row
    {
        public float X { get; set; }
        public float Weight { get; set; } = 1;
        public float Y { get; set; }
    }

    private sealed class Answer
    {
        public float Score { get; set; }
    }

    private sealed record Error(string Name) : IMetricPolicy
    {
        public bool HigherIsBetter => false;
    }

    private static readonly ColumnRoles Roles = new("Y", [new("X", ColumnRole.Numeric), new("Weight", ColumnRole.Ignored)]);

    // y = x with a little noise; every twentieth label is a hundred times the others.
    private static IDataView Rows(MLContext ml, bool outliers)
    {
        var rng = new Random(5);
        return ml.Data.LoadFromEnumerable(Enumerable.Range(0, 600).Select(i =>
        {
            var x = (float)rng.NextDouble();
            return new Row { X = x, Y = outliers && i % 20 == 0 ? 100 : x + 0.05f * (float)(rng.NextDouble() - 0.5) };
        }).ToArray());
    }

    private static SearchRequest Request(MLContext ml, bool tryIt, string? weight = null) => new(
        CandidateCatalog.Regression(name => name == "FastTree"), new Error("mae"),
        scored => new Dictionary<string, double> { ["mae"] = ml.Regression.Evaluate(scored, "Y").MeanAbsoluteError },
        TimeSpan.FromMinutes(5), new SearchSettings(Seed: 3), Weight: weight, Stratify: false, MaxTrials: 2, TryAbsoluteErrorFit: tryIt);

    private static bool IsAbsolute(TrialResult trial) => trial.Parameters!.Any(p => p.Key == TrialRunner.AbsoluteErrorParameter);

    [Theory]
    [InlineData(null)]
    [InlineData("Weight")]
    public void LabelsFarFromTheRest_AreAnsweredBetterByTheFitForTheAbsoluteError_AndItsModelIsKept(string? weight)
    {
        var ml = new MLContext(1);
        var data = Rows(ml, outliers: true);
        var plain = new TrialRunner(Request(ml, tryIt: false, weight)).Run(data, Roles);
        var result = new TrialRunner(Request(ml, tryIt: true, weight)).Run(data, Roles);

        Assert.DoesNotContain(plain.Trials, IsAbsolute);
        Assert.Equal(2, result.Trials.Count(IsAbsolute));      // both trials of the search, once more
        Assert.Equal(plain.Trials.Count + 2, result.Trials.Count);
        Assert.True(IsAbsolute(result.Best));
        // One label in twenty is 100 whatever X is, so no model errs by less than about 4.97: what can be learned is the error above that.
        const double unavoidable = 0.05 * 99.5;
        Assert.True(result.Best.Metrics!["mae"] - unavoidable < 0.5 * (plain.Best.Metrics!["mae"] - unavoidable), $"{result.Best.Metrics["mae"]} against {plain.Best.Metrics["mae"]}");

        // The model answers rows without the weights it was fitted with, and the same after it is saved.
        var ask = ml.Data.LoadFromEnumerable(new[] { new Row { X = 0.2f }, new Row { X = 0.8f } });
        float[] Answers(ITransformer model) => [.. ml.Data.CreateEnumerable<Answer>(model.Transform(ask), reuseRowObject: false).Select(a => a.Score)];
        using var file = new MemoryStream();
        ml.Model.Save(result.Model, data.Schema, file);
        file.Position = 0;
        Assert.Equal(Answers(result.Model), Answers(ml.Model.Load(file, out _)));
    }

    /// <summary>A run that trains recorded settings again fits them as they were fitted, once.</summary>
    [Fact]
    public void ItsRecordedSettings_AreFittedForTheAbsoluteErrorAgain()
    {
        var ml = new MLContext(1);
        var data = Rows(ml, outliers: true);
        var best = new TrialRunner(Request(ml, tryIt: true)).Run(data, Roles).Best;
        var candidate = CandidateCatalog.Regression(name => name == best.Trainer).Single();
        var point = candidate.Space.PointRecorded(best.Parameters!.Where(p => p.Key != TrialRunner.AbsoluteErrorParameter).ToDictionary(p => p.Key, p => p.Value));

        var again = Assert.Single(new TrialRunner(Request(ml, tryIt: false) with { Fixed = point, FixedAbsoluteError = true }).Run(data, Roles).Trials);

        Assert.Equal(best.Parameters!, again.Parameters!);
        Assert.Equal(best.Metrics!["mae"], again.Metrics!["mae"], 6);
    }

    /// <summary>The rows of no part - those before a gap in time - are neither fitted on nor scored.</summary>
    [Fact]
    public void AHoldoutView_TellsRowsOfNoPart()
    {
        var ml = new MLContext(1);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 3).Select(i => new Row { X = i }).ToArray());
        Assert.Equal([1f, 0f, 2f], new HoldoutView(data, [1, 0, FoldPlan.Unused], 1).GetColumn<float>(HoldoutView.ColumnName));
    }

    [Fact]
    public void WhereItDoesNotHelp_TheTrialTheSearchChoseIsKept()
    {
        var ml = new MLContext(1);
        var data = Rows(ml, outliers: false);
        var plain = new TrialRunner(Request(ml, tryIt: false)).Run(data, Roles);
        var result = new TrialRunner(Request(ml, tryIt: true)).Run(data, Roles);

        var tried = result.Trials.Where(IsAbsolute).ToArray();
        Assert.NotEmpty(tried);
        Assert.All(tried, t => Assert.True(t.Metrics!["mae"] > plain.TopScoring.Metrics!["mae"]));
        Assert.Equal(plain.Best.Parameters!, result.Best.Parameters!);
    }

    [Fact]
    public void AWeightIsOneOverTheResidual_NoSmallerThanTheMedianOne_AndTheirMeanIsTheRows()
    {
        var weights = AbsoluteErrorFit.OneOverResidual([0, 1, 2, 4, 200], null);
        Assert.Equal(1, weights.Average(), 5);
        Assert.Equal(weights[0], weights[2]);                 // both count as the median, 2
        Assert.Equal(weights[2] / 2, weights[3], 5);
        Assert.Equal(weights[2] / 100, weights[4], 5);

        // A row's own weight stays in it; rows with none stay out.
        var own = AbsoluteErrorFit.OneOverResidual([2, 2, 2, 4], [1, 3, 0, 1]);
        Assert.Equal(3 * own[0], own[1], 5);
        Assert.Equal(0, own[2]);
        Assert.Equal(5, own.Sum(), 4);
    }

    [Fact]
    public void RowsAnsweredExactly_OrWithNoResidual_KeepTheirWeights()
    {
        Assert.Equal([1f, 1f, 1f], AbsoluteErrorFit.OneOverResidual([0, 0, 5], null));
        Assert.Equal([2f, 1f], AbsoluteErrorFit.OneOverResidual([double.NaN, double.NaN], [2, 1]));
    }
}
