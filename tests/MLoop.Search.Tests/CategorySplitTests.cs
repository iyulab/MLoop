using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Validation;
using Xunit;

namespace MLoop.Search.Tests;

/// <summary>A tree trainer on a table with a category column: whether a split divides the values into two sets is part of the search.</summary>
public sealed class CategorySplitTests
{
    private const string Choice = TrainerCandidate.CategoricalSplit;

    private sealed record Rmse(string Name = "rmse", bool HigherIsBetter = false) : IMetricPolicy;

    private sealed class Row
    {
        public string Kind { get; set; } = "";
        public float Size { get; set; }
        public float Label { get; set; }
    }

    // A category of sixty values with an effect each, in no order.
    private static IDataView Table(MLContext ml, int rows, int seed)
    {
        var effects = Enumerable.Range(0, 60).Select(i => new Random(100 + i).NextSingle() * 10).ToArray();
        var random = new Random(seed);
        return ml.Data.LoadFromEnumerable(Enumerable.Range(0, rows).Select(_ =>
        {
            var (kind, size) = (random.Next(60), random.NextSingle());
            return new Row { Kind = $"k{kind}", Size = size, Label = effects[kind] * (1 + size) + random.NextSingle() };
        }).ToArray());
    }

    private static readonly ColumnRoles WithCategory = new("Label",
        [KeyValuePair.Create("Size", ColumnRole.Numeric), KeyValuePair.Create("Kind", ColumnRole.Categorical)]);

    private static readonly ColumnRoles WithoutCategory = new("Label", [KeyValuePair.Create("Size", ColumnRole.Numeric), KeyValuePair.Create("Kind", ColumnRole.Ignored)]);

    [Fact]
    public void ATreeTrainerOfARegression_IsTriedBothWays_AndTheOthersAreAsTheyWere()
    {
        foreach (var candidate in CandidateCatalog.Regression())
        {
            var searched = candidate.ForCategories();
            if (candidate.Name is not ("FastTree" or "LightGbm"))
            {
                Assert.Same(candidate, searched);
                continue;
            }
            Assert.Equal([Choice], searched.Space.Dimensions.Select(d => d.Name).Except(candidate.Space.Dimensions.Select(d => d.Name)));
            var ways = searched.StartingPoints.Select(p => searched.Space.PointOf(p).Choice(Choice)).ToArray();
            Assert.Equal([.. candidate.StartingPoints.Select(_ => TrainerCandidate.IntoSets), TrainerCandidate.OneValue], ways);
            Assert.Equal(TrainerCandidate.IntoSets, searched.Space.PointAt(searched.Space.Default).Choice(Choice));
        }
    }

    [Theory]
    [InlineData("FastTree")]
    [InlineData("LightGbm")]
    public void SplittingIntoSets_ReadsACategoryOfManyValuesBetter(string name)
    {
        Assert.SkipWhen(name == "LightGbm" && OperatingSystem.IsMacOS(), "LightGBM has no native library on this platform.");
        var ml = new MLContext(1);
        var (train, test) = (Table(ml, 4000, 1), Table(ml, 1000, 2));
        var candidate = CandidateCatalog.Regression().Single(c => c.Name == name).ForCategories();
        var last = candidate.Space.PointOf(candidate.StartingPoints[^1]);

        double Error(string way)
        {
            var point = last.With(Choice, candidate.Space.Dimensions.Single(d => d.Name == Choice).IndexOf(way));
            var pipeline = Featurizer.Build(ml, train.Schema, WithCategory)!.Append(candidate.Build(ml, point, new TrainerColumns("Label", "Features"), new SearchSettings()));
            return ml.Regression.Evaluate(pipeline.Fit(train).Transform(test)).RootMeanSquaredError;
        }

        var (sets, one) = (Error(TrainerCandidate.IntoSets), Error(TrainerCandidate.OneValue));
        Assert.True(sets < 0.9 * one, $"{sets} with sets, {one} with one value at a time");
    }

    /// <summary>LightGBM takes a value into a set only when a hundred rows have it, unless told otherwise: on a small table every row got the same answer.</summary>
    [Theory]
    [InlineData("FastTree")]
    [InlineData("LightGbm")]
    public void ACategoryOfASmallTable_IsRead(string name)
    {
        Assert.SkipWhen(name == "LightGbm" && OperatingSystem.IsMacOS(), "LightGBM has no native library on this platform.");
        var ml = new MLContext(1);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 160).Select(i => new Row { Kind = $"k{i % 4}", Size = 0, Label = i % 4 * 10 }).ToArray());
        var candidate = CandidateCatalog.Regression().Single(c => c.Name == name).ForCategories();
        var point = candidate.Space.PointOf(candidate.StartingPoints[^1]).With(Choice, candidate.Space.Dimensions.Single(d => d.Name == Choice).IndexOf(TrainerCandidate.IntoSets));

        var pipeline = Featurizer.Build(ml, data.Schema, WithCategory)!.Append(candidate.Build(ml, point, new TrainerColumns("Label", "Features"), new SearchSettings()));
        Assert.InRange(ml.Regression.Evaluate(pipeline.Fit(data).Transform(data)).RSquared, 0.9, 1);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheSearchRecordsTheWay_OnlyWhereATableHasACategory(bool category)
    {
        var ml = new MLContext(1);
        var request = new SearchRequest(
            CandidateCatalog.Regression(name => name == "FastTree"),
            new Rmse(),
            scored => new Dictionary<string, double> { ["rmse"] = ml.Regression.Evaluate(scored).RootMeanSquaredError },
            TimeSpan.FromMinutes(5), new SearchSettings(Seed: 3), Stratify: false, MaxTrials: 5);

        var trials = new TrialRunner(request).Run(Table(ml, 600, 1), category ? WithCategory : WithoutCategory).Trials;

        var ways = trials.Select(t => t.Parameters!.SingleOrDefault(p => p.Key == Choice).Value).Distinct().Order().ToArray();
        Assert.Equal(category ? [TrainerCandidate.OneValue, TrainerCandidate.IntoSets] : new string?[] { null }, ways);
    }
}
