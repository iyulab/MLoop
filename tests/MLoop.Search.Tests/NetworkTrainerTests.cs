using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Networks;
using MLoop.Search.Validation;
using Xunit;

namespace MLoop.Search.Tests;

/// <summary>The small network: what it learns, that it is the same net each time, and that it travels in a model file.</summary>
public sealed class NetworkTrainerTests
{
    private sealed class Row
    {
        [VectorType(3)]
        public float[] Features { get; set; } = [];
        public float Label { get; set; }
        public float Weight { get; set; } = 1;
    }

    private static readonly TrainerColumns Columns = new("Label", "Features");

    // A smooth surface of two inputs on very different scales, and one input that says nothing.
    private static List<Row> Surface(int rows, int seed)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, rows).Select(_ =>
        {
            var (a, b, c) = (random.NextSingle() * 6 - 3, random.NextSingle() * 6 - 3, random.NextSingle());
            return new Row { Features = [a, 1000 * b, c], Label = 50 + 10 * MathF.Sin(a) * b };
        })];
    }

    private static double Rmse(ITransformer model, MLContext ml, IReadOnlyList<Row> rows)
    {
        var answers = model.Transform(ml.Data.LoadFromEnumerable(rows)).GetColumn<float>("Score").ToArray();
        return Math.Sqrt(rows.Zip(answers, (r, s) => Math.Pow(r.Label - s, 2)).Average());
    }

    [Fact]
    public void LearnsASmoothSurface()
    {
        var ml = new MLContext(1);
        var model = new NetworkTrainer(ml, Columns, new NetworkOptions(64, 2, Steps: 1500)).Fit(ml.Data.LoadFromEnumerable(Surface(2000, 1)));

        // The label's own spread is about 12.
        Assert.InRange(Rmse(model, ml, Surface(500, 2)), 0, 1.0);
    }

    [Fact]
    public void ASeedGivesTheSameNet()
    {
        var rows = Surface(700, 1);
        double Answer(int seed)
        {
            var ml = new MLContext(1);
            return Rmse(new NetworkTrainer(ml, Columns, new NetworkOptions(32, 2, Steps: 100, Seed: seed)).Fit(ml.Data.LoadFromEnumerable(rows)), ml, rows);
        }
        Assert.Equal(Answer(1), Answer(1));
        Assert.NotEqual(Answer(1), Answer(2));
    }

    [Fact]
    public void AModelReadBackGivesTheSameAnswers()
    {
        var ml = new MLContext(1);
        var rows = Surface(500, 1);
        var data = ml.Data.LoadFromEnumerable(rows);
        var model = new NetworkTrainer(ml, Columns, new NetworkOptions(32, 2, Steps: 200)).Fit(data);
        using var file = new MemoryStream();
        ml.Model.Save(model, data.Schema, file);
        file.Position = 0;

        var other = new MLContext(2);
        NetworkTrainer.Register(other);
        var read = other.Model.Load(file, out _);

        Assert.Equal(model.Transform(data).GetColumn<float>("Score").ToArray(), read.Transform(data).GetColumn<float>("Score").ToArray());
        Assert.DoesNotContain(read.GetOutputSchema(data.Schema), c => c.Name.StartsWith("Network", StringComparison.Ordinal));
    }

    [Fact]
    public void MissingAndWildValuesGiveAFiniteAnswerInsideTheLabels()
    {
        var ml = new MLContext(1);
        var rows = Surface(500, 1);
        rows[0].Features = [float.NaN, float.PositiveInfinity, 1e30f];
        var model = new NetworkTrainer(ml, Columns, new NetworkOptions(32, 2, Steps: 200)).Fit(ml.Data.LoadFromEnumerable(rows));

        Row[] odd = [new() { Features = [float.NaN, float.NaN, float.NaN] }, new() { Features = [1e30f, -1e30f, 1e30f] }, new() { Features = [0, float.NegativeInfinity, 0] }];
        foreach (var answer in model.Transform(ml.Data.LoadFromEnumerable(odd)).GetColumn<float>("Score"))
            Assert.InRange(answer, rows.Min(r => r.Label), rows.Max(r => r.Label));
    }

    [Fact]
    public void ARowThatWeighsMoreIsFollowed()
    {
        // The same input with two answers: the net settles on their weighted mean.
        var rows = Enumerable.Range(0, 400).Select(i => new Row { Features = [i % 7, 0, 0], Label = i % 2 == 0 ? 0 : 10, Weight = i % 2 == 0 ? 1 : 9 }).ToList();
        var ml = new MLContext(1);
        var data = ml.Data.LoadFromEnumerable(rows);
        var model = new NetworkTrainer(ml, Columns with { Weight = "Weight" }, new NetworkOptions(16, 1, Steps: 600)).Fit(data);

        Assert.InRange(model.Transform(data).GetColumn<float>("Score").Average(), 8.5f, 9.5f);
    }

    [Fact]
    public void ACancelledContextStopsTheTraining()
    {
        var ml = new MLContext(1);
        using var stop = new CancellationTokenSource();
        using var registered = FitCancellation.Register(ml, stop.Token);
        stop.Cancel();

        Assert.ThrowsAny<OperationCanceledException>(() => new NetworkTrainer(ml, Columns, new NetworkOptions(Steps: 1_000_000)).Fit(ml.Data.LoadFromEnumerable(Surface(300, 1))));
    }

    [Fact]
    public void ATableWithTextIsSearchedWithoutTheNetwork()
    {
        var ml = new MLContext(1);
        var random = new Random(1);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 200).Select(i => new Note { Said = $"word{i % 9} word{i % 5}", Size = random.NextSingle(), Label = i % 9 }).ToList());
        IReadOnlyCollection<string?> Tried(ColumnRole said) => [.. new TrialRunner(new SearchRequest(
                CandidateCatalog.Regression(name => name is "FastTree" or NetworkTrainer.Name), new ByRmse(),
                scored => new Dictionary<string, double> { ["rmse"] = ml.Regression.Evaluate(scored).RootMeanSquaredError },
                TimeSpan.FromMinutes(5), new SearchSettings(), Stratify: false, MaxTrials: 5))
            .Run(data, new ColumnRoles("Label", [new("Said", said), new("Size", ColumnRole.Numeric)])).Trials.Select(t => t.Trainer).Distinct()];

        Assert.Equal(["FastTree"], Tried(ColumnRole.Text));
        Assert.Contains(NetworkTrainer.Name, Tried(ColumnRole.Categorical));
    }

    private sealed class Note
    {
        public string Said { get; set; } = "";
        public float Size { get; set; }
        public float Label { get; set; }
    }

    private sealed class ByRmse : IMetricPolicy
    {
        public string Name => "rmse";
        public bool HigherIsBetter => false;
    }
}
