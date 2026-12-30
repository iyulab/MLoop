using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Networks;
using MLoop.Search.Trees;
using MLoop.Search.Validation;
using Xunit;

namespace MLoop.Search.Tests;

/// <summary>The forest of extra trees: what it learns, that it is the same forest each time, and that it travels in a model file.</summary>
public sealed class ExtraTreesTrainerTests
{
    private sealed class Row
    {
        [VectorType(3)]
        public float[] Features { get; set; } = [];
        public float Label { get; set; }
        public float Weight { get; set; } = 1;
    }

    private static readonly TrainerColumns Columns = new("Label", "Features");

    // A surface of two inputs on very different scales, and one input that says nothing.
    private static List<Row> Surface(int rows, int seed)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, rows).Select(_ =>
        {
            var (a, b, c) = (random.NextSingle() * 6 - 3, random.NextSingle() * 6 - 3, random.NextSingle());
            return new Row { Features = [a, 1000 * b, c], Label = 50 + 10 * MathF.Sin(a) * b };
        })];
    }

    private static float[] Answers(ITransformer model, MLContext ml, IReadOnlyList<Row> rows)
        => [.. model.Transform(ml.Data.LoadFromEnumerable(rows)).GetColumn<float>("Score")];

    private static double Rmse(ITransformer model, MLContext ml, IReadOnlyList<Row> rows)
        => Math.Sqrt(rows.Zip(Answers(model, ml, rows), (r, s) => Math.Pow(r.Label - s, 2)).Average());

    private static ITransformer Fit(IReadOnlyList<Row> rows, ExtraTreesOptions options, TrainerColumns? columns = null)
    {
        var ml = new MLContext(1);
        return new ExtraTreesTrainer(ml, columns ?? Columns, options).Fit(ml.Data.LoadFromEnumerable(rows));
    }

    [Fact]
    public void LearnsASurface_AndGrownOutHoldsEveryRowItRead()
    {
        var ml = new MLContext(1);
        var rows = Surface(2000, 1);
        var model = Fit(rows, new ExtraTreesOptions(50));

        // The label's own spread is about 12.
        Assert.InRange(Rmse(model, ml, Surface(500, 2)), 0, 2.0);
        Assert.InRange(Rmse(model, ml, rows), 0, 1e-3);
    }

    [Fact]
    public void ATreeOfFewLeaves_TakesTheSplitsThatSayMost()
    {
        // A step of 100 on the first input, one of 1 on the second: two leaves are for the first.
        var random = new Random(1);
        var rows = Enumerable.Range(0, 1000).Select(_ => new Row { Features = [random.Next(2), random.Next(2), 0] }).ToList();
        rows.ForEach(r => r.Label = 100 * r.Features[0] + r.Features[1]);
        var ml = new MLContext(1);

        Assert.Equal(2, Answers(Fit(rows, new ExtraTreesOptions(1, Leaves: 2)), ml, rows).Distinct().Count());
        Assert.InRange(Rmse(Fit(rows, new ExtraTreesOptions(1, Leaves: 2)), ml, rows), 0, 0.6);
        Assert.InRange(Rmse(Fit(rows, new ExtraTreesOptions(1, Leaves: 4)), ml, rows), 0, 1e-3);
    }

    [Fact]
    public void ASeedGivesTheSameForest()
    {
        // Trees enough for every thread to grow several: which thread grew one says nothing.
        var rows = Surface(700, 1);
        float[] Answer(int seed) => Answers(Fit(rows, new ExtraTreesOptions(200, 30, 0.7, seed)), new MLContext(1), rows);

        Assert.Equal(Answer(1), Answer(1));
        Assert.NotEqual(Answer(1), Answer(2));
    }

    [Fact]
    public void AModelReadBackGivesTheSameAnswers()
    {
        var ml = new MLContext(1);
        var rows = Surface(500, 1);
        var data = ml.Data.LoadFromEnumerable(rows);
        var model = new ExtraTreesTrainer(ml, Columns, new ExtraTreesOptions(20)).Fit(data);
        using var file = new MemoryStream();
        ml.Model.Save(model, data.Schema, file);
        file.Position = 0;

        var other = new MLContext(2);
        NetworkTrainer.Register(other);

        Assert.Equal(Answers(model, ml, rows), Answers(other.Model.Load(file, out _), other, rows));
    }

    [Fact]
    public void MissingAndWildValuesAreAnsweredFromTheLabels_AndAMissingOneIsLearned()
    {
        var ml = new MLContext(1);
        var rows = Surface(600, 1);
        for (var i = 0; i < rows.Count; i += 3)
            (rows[i].Features[2], rows[i].Label) = (float.NaN, 200);
        rows[1].Features = [float.NegativeInfinity, float.PositiveInfinity, 1e30f];
        var model = Fit(rows, new ExtraTreesOptions(30));

        Row[] odd = [new() { Features = [float.NaN, float.NaN, float.NaN] }, new() { Features = [float.PositiveInfinity, -1e30f, 1e30f] }];
        Assert.All(Answers(model, ml, odd), a => Assert.InRange(a, rows.Min(r => r.Label), rows.Max(r => r.Label)));
        Assert.All(Answers(model, ml, rows.Where((_, i) => i % 3 == 0).ToList()), a => Assert.Equal(200, a, 0.01));
    }

    [Fact]
    public void ARowThatWeighsMoreIsFollowed_AndOneWithoutALabelIsNotRead()
    {
        // The same input with two answers: the forest gives their weighted mean.
        var rows = Enumerable.Range(0, 400).Select(i => new Row { Features = [i / 2 % 7, 0, 0], Label = i % 2 == 0 ? 0 : 10, Weight = i % 2 == 0 ? 1 : 9 }).ToList();
        rows.Add(new Row { Features = [1, 0, 0], Label = float.NaN });
        rows.Add(new Row { Features = [1, 0, 0], Label = 1e6f, Weight = 0 });

        Assert.All(Answers(Fit(rows, new ExtraTreesOptions(5), Columns with { Weight = "Weight" }), new MLContext(1), rows), a => Assert.Equal(9, a, 0.01));
    }

    [Fact]
    public void OneAnswerForAll_IsThatAnswer()
    {
        var rows = Surface(50, 1);
        rows.ForEach(r => r.Label = 7);

        Assert.All(Answers(Fit(rows, new ExtraTreesOptions(3)), new MLContext(1), rows), a => Assert.Equal(7, a));
    }

    [Fact]
    public void ACancelledContextStopsTheTraining()
    {
        var ml = new MLContext(1);
        using var stop = new CancellationTokenSource();
        using var registered = FitCancellation.Register(ml, stop.Token);
        stop.Cancel();

        Assert.ThrowsAny<OperationCanceledException>(() => new ExtraTreesTrainer(ml, Columns, new ExtraTreesOptions(100_000)).Fit(ml.Data.LoadFromEnumerable(Surface(300, 1))));
    }
}
