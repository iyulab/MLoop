using Microsoft.ML;
using MLoop.Core.Metrics;
using MLoop.Core.Tests;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Core.Tests.Metrics;

public class MetricEngineTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"mloop-metrics-{Guid.NewGuid():N}");
    private readonly Log _log = new();

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { }
    }

    private sealed class Log : ILogger
    {
        public List<string> Warnings { get; } = [];
        public void Info(string message) { }
        public void Warning(string message) => Warnings.Add(message);
        public void Error(string message) { }
        public void Error(string message, Exception exception) { }
        public void Debug(string message) { }
    }

    private sealed class Row
    {
        public float X { get; set; }
        public bool Label { get; set; }
    }

    private void Script(string file, string name, string value) => File.WriteAllText(
        Path.Combine(Directory.CreateDirectory(Path.Combine(_root, ".mloop", "scripts", "metrics")).FullName, file), $$"""
        using System.Threading.Tasks;
        using MLoop.Extensibility.Metrics;
        public class {{Path.GetFileNameWithoutExtension(file)}}Metric : IMLoopMetric
        {
            public string Name => "{{name}}";
            public string Description => "";
            public Task<MetricResult> CalculateAsync(MetricContext ctx)
                => Task.FromResult(new MetricResult { Name = Name, Value = {{value}} });
        }
        """);

    private static (MLContext, IDataView) Scored()
    {
        var ml = new MLContext(seed: 1);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 40).Select(i => new Row { X = i / 40f, Label = i >= 20 }));
        var model = ml.Transforms.Concatenate("Features", "X")
            .Append(ml.BinaryClassification.Trainers.SingleThreadSdcaLogisticRegression()).Fit(data);
        return (ml, model.Transform(data));
    }

    [Fact]
    public async Task AScriptsResult_IsAdded_ButNeverOverAMeasuredMetric_NorWhenNotFinite()
    {
        Script("Count.cs", "labeled_rows", "((bool[])ctx.Labels).Length");
        Script("Clash.cs", "accuracy", "0.0");
        Script("Nan.cs", "broken", "double.NaN");
        var metrics = new Dictionary<string, double> { ["accuracy"] = 0.9 };
        var (ml, scored) = Scored();

        var added = await new MetricEngine(_root, _log).AddToAsync(metrics, ml, scored, "binary-classification", "Label");

        Assert.Equal(["labeled_rows"], added);
        Assert.Equal(40, metrics["labeled_rows"]);
        Assert.Equal(0.9, metrics["accuracy"]);
        Assert.False(metrics.ContainsKey("broken"));
        Assert.Contains(_log.Warnings, w => w.Contains("'accuracy'") && w.Contains("already reports"));
        Assert.Contains(_log.Warnings, w => w.Contains("'broken'") && w.Contains("NaN"));
    }

    [Fact]
    public async Task A_script_reads_the_scores_of_the_rows_it_is_given()
    {
        // The mean positive-class probability, computed in the script, equals the one read from the scored rows.
        Script("MeanProbability.cs", "mean_probability", "System.Linq.Enumerable.Average((float[])ctx.Scores!)");
        var (ml, scored) = Scored();
        var metrics = new Dictionary<string, double>();

        await new MetricEngine(_root, _log).AddToAsync(metrics, ml, scored, "binary-classification", "Label");

        var expected = ml.Data.CreateEnumerable<Probability>(scored, reuseRowObject: false).Average(r => r.Value);
        Assert.Equal(expected, metrics["mean_probability"], 1e-6);
    }

    private sealed class Probability
    {
        [Microsoft.ML.Data.ColumnName("Probability")]
        public float Value { get; set; }
    }

    /// <summary>A column of other rows would read as an ordinary answer: a file whose labels are not the scored rows' own is refused.</summary>
    [Theory]
    [InlineData(0, 40, null)]
    [InlineData(1, 40, "do not line up")]
    [InlineData(0, 39, "do not line up")]
    public async Task A_column_is_read_only_from_the_scored_rows_own_file(int shift, int rows, string? refusal)
    {
        Script("Sum.cs", "sum", "System.Linq.Enumerable.Sum(ctx.Column(\"amount\"), v => double.Parse(v))");
        var (ml, scored) = Scored();
        var file = Path.Combine(_root, "rows.csv");
        File.WriteAllLines(file, ["amount,label", .. Enumerable.Range(shift, rows).Select(i => $"{i},{(i >= 20 ? "yes" : "no")}")]);
        var metrics = new Dictionary<string, double>();

        await new MetricEngine(_root, _log).AddToAsync(metrics, ml, scored, "binary-classification", "Label", file: new ScoredFile(() => file));

        if (refusal is null)
            Assert.Equal(780, metrics["sum"]);
        else
            Assert.Contains(refusal, Assert.Single(_log.Warnings));
        Assert.Equal(refusal is null, metrics.ContainsKey("sum"));
    }

    [Fact]
    public async Task Without_the_rows_file_a_column_is_not_available()
    {
        Script("Sum.cs", "sum", "ctx.Column(\"amount\").Count");
        var (ml, scored) = Scored();

        Assert.Empty(await new MetricEngine(_root, _log).AddToAsync(new(), ml, scored, "binary-classification", "Label"));
        Assert.Contains("not available here", Assert.Single(_log.Warnings));
    }

    [Fact]
    public async Task NoScripts_AddsNothing_AndSaysNothing()
    {
        var (ml, scored) = Scored();
        Assert.Empty(await new MetricEngine(_root, _log).AddToAsync(new(), ml, scored, "binary-classification", "Label"));
        Assert.Empty(_log.Warnings);
    }

    [Fact]
    public async Task ATaskTheContractDoesNotCover_IsSaidOnce()
    {
        Script("Count.cs", "labeled_rows", "1");
        var (ml, scored) = Scored();

        Assert.Empty(await new MetricEngine(_root, _log).AddToAsync(new(), ml, scored, "clustering", "Label"));
        Assert.Contains("clustering", Assert.Single(_log.Warnings));
    }
}
