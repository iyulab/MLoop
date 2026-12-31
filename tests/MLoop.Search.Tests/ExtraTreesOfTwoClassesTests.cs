using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Networks;
using MLoop.Search.Trees;
using Xunit;

namespace MLoop.Search.Tests;

/// <summary>A forest of extra trees on a label of two classes answers under the names a binary classifier does.</summary>
public sealed class ExtraTreesOfTwoClassesTests
{
    private sealed class Row
    {
        [VectorType(3)]
        public float[] Features { get; set; } = [];
        public bool Label { get; set; }
        public float Weight { get; set; } = 1;
    }

    private static readonly TrainerColumns Columns = new("Label", "Features");

    // The class turns with the sign of a product, which no one column tells, and one label in ten is wrong.
    private static List<Row> Corners(int rows, int seed)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, rows).Select(_ =>
        {
            var (a, b, c) = (random.NextSingle() * 2 - 1, random.NextSingle() * 2 - 1, random.NextSingle());
            return new Row { Features = [a, 1000 * b, c], Label = a * b > 0 != random.NextDouble() < 0.1 };
        })];
    }

    private static ITransformer Fit(MLContext ml, List<Row> rows, ExtraTreesOptions options, TrainerColumns? columns = null)
        => ExtraTreesTrainer.OfTwoClasses(ml, columns ?? Columns, options).Fit(ml.Data.LoadFromEnumerable(rows));

    [Fact]
    public void ItsProbabilityIsTheShareOfTheLeaves_ItsScoreTheLogOdds_ItsLabelTheLikelierClass()
    {
        var ml = new MLContext(1);
        var test = ml.Data.LoadFromEnumerable(Corners(1000, 2));
        var scored = Fit(ml, Corners(3000, 1), new ExtraTreesOptions(50, RowsPerLeaf: 8)).Transform(test);

        var metrics = ml.BinaryClassification.Evaluate(scored);
        Assert.InRange(metrics.AreaUnderRocCurve, 0.85, 1);
        Assert.InRange(metrics.LogLoss, 0, 0.7);
        var probability = scored.GetColumn<float>("Probability").ToArray();
        Assert.Equal(probability.Select(p => p >= 0.5f), scored.GetColumn<bool>("PredictedLabel"));
        Assert.All(probability.Zip(scored.GetColumn<float>("Score")), x => Assert.Equal(Math.Log(x.First / (1.0 - x.First)), x.Second, 1e-3));
    }

    [Fact]
    public void ALeafHoldsTheFewestRowsAskedFor()
    {
        var ml = new MLContext(1);
        var rows = Corners(400, 3);
        // One tree, read on the rows it was grown from: no share of a leaf of forty rows or more is told by fewer of them.
        var share = Fit(ml, rows, new ExtraTreesOptions(1, RowsPerLeaf: 40)).Transform(ml.Data.LoadFromEnumerable(rows)).GetColumn<float>("Probability").ToArray();

        var leaves = share.GroupBy(p => p).ToArray();
        Assert.InRange(leaves.Length, 2, 10);
        Assert.All(leaves, leaf => Assert.InRange(leaf.Count(), 40, 400));
    }

    [Fact]
    public void ItIsTheSameModelReadBack()
    {
        var ml = new MLContext(1);
        var test = ml.Data.LoadFromEnumerable(Corners(500, 2));
        var model = Fit(ml, Corners(800, 1), new ExtraTreesOptions(20));
        using var saved = new MemoryStream();
        ml.Model.Save(model, test.Schema, saved);

        var other = new MLContext(1);
        NetworkTrainer.Register(other);
        saved.Position = 0;
        var again = other.Model.Load(saved, out _).Transform(test);
        foreach (var column in new[] { "Score", "Probability" })
            Assert.Equal(model.Transform(test).GetColumn<float>(column), again.GetColumn<float>(column));
        Assert.Equal(model.Transform(test).GetColumn<bool>("PredictedLabel"), again.GetColumn<bool>("PredictedLabel"));
    }

    [Fact]
    public void RowsOfWeightAreCounted()
    {
        var ml = new MLContext(1);
        var rows = Enumerable.Range(0, 200).Select(i => new Row { Features = [0, 0, 0], Label = i % 2 == 0, Weight = i % 2 == 0 ? 3 : 1 }).ToList();
        var scored = Fit(ml, rows, new ExtraTreesOptions(5), Columns with { Weight = "Weight" }).Transform(ml.Data.LoadFromEnumerable(rows));

        Assert.All(scored.GetColumn<float>("Probability"), p => Assert.Equal(0.75f, p, 1e-4f));
    }
}
