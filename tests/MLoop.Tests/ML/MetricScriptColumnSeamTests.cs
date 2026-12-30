using System.Globalization;
using MLoop.Core.Metrics;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Extensibility.Preprocessing;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.Tests.ML;

/// <summary>
/// A metric script reads a column of the file for the rows it is given, in training and in <c>evaluate</c> alike — a column no model
/// reads too. <c>tag</c> repeats each row's own label, so a value of another row is a mistake the script counts.
/// </summary>
[Collection("FileSystem")]
public class MetricScriptColumnSeamTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-metric-columns", Guid.NewGuid().ToString("N"));

    public MetricScriptColumnSeamTests()
    {
        var scripts = Directory.CreateDirectory(Path.Combine(_root, ".mloop", "scripts", "metrics")).FullName;
        File.WriteAllText(Path.Combine(scripts, "Columns.cs"), """
            using System;
            using System.Globalization;
            using System.Linq;
            using System.Threading.Tasks;
            using MLoop.Extensibility.Metrics;
            public class OtherRows : IMLoopMetric
            {
                public string Name => "other_rows";
                public string Description => "";
                public Task<MetricResult> CalculateAsync(MetricContext ctx)
                {
                    var tag = ctx.Column("Tag");
                    var other = 0;
                    for (var i = 0; i < tag.Count; i++)
                    {
                        var said = tag[i].Substring(1);
                        var label = ctx.Labels.GetValue(i);
                        var same = label is bool b ? said == (b ? "yes" : "no")
                            : label is int k ? said == ctx.ClassNames[k]
                            : Math.Abs(float.Parse(said, CultureInfo.InvariantCulture) - (float)label) < 1e-4;
                        if (!same) other++;
                    }
                    var twice = tag.Count - ctx.Column("code").Distinct().Count();
                    var broken = ctx.Column("note").Count(n => n != "two lines");
                    return Task.FromResult(new MetricResult { Name = Name, Value = other + twice + broken + (tag.Count == ctx.Labels.Length ? 0 : 1000) });
                }
            }
            // The training rows' own labels and columns; none of them is a held-out row, and evaluate has no such answers.
            public class OutOfFold : IMLoopMetric
            {
                public string Name => "out_of_fold_wrong";
                public string Description => "";
                public Task<MetricResult> CalculateAsync(MetricContext ctx)
                {
                    if (ctx.OutOfFold == null)
                        return Task.FromResult(new MetricResult { Name = Name, Value = -1 });
                    var fold = ctx.OutOfFold;
                    var tag = fold.Column("tag");
                    var code = fold.Column("code");
                    var wrong = code.Count - code.Distinct().Count() + code.Intersect(ctx.Column("code")).Count();
                    wrong += Math.Abs(code.Count + ctx.Labels.Length - 400) + Math.Abs(fold.Predictions.Length - code.Count);
                    double error = 0;
                    for (var i = 0; i < tag.Count; i++)
                    {
                        var said = tag[i].Substring(1);
                        var label = fold.Labels.GetValue(i);
                        var answer = fold.Predictions.GetValue(i);
                        if (label is bool b)
                        {
                            if (said != (b ? "yes" : "no")) wrong++;
                            if (((float[])fold.Scores)[i] >= 0.5f != (bool)answer) wrong++;
                            error += (bool)answer == b ? 0 : 1;
                        }
                        else if (label is int k)
                        {
                            if (said != ctx.ClassNames[k]) wrong++;
                            if (Math.Abs(((float[][])fold.Scores)[i].Sum() - 1) > 1e-3) wrong++;
                            error += (int)answer == k ? 0 : 1;
                        }
                        else
                        {
                            if (Math.Abs(float.Parse(said, CultureInfo.InvariantCulture) - (float)label) > 1e-4) wrong++;
                            error += Math.Abs((float)answer - (float)label);
                        }
                    }
                    return Task.FromResult(new MetricResult { Name = Name, Value = wrong + (error / tag.Count < 0.35 ? 0 : 5000) });
                }
            }
            public class Rows : IMLoopMetric
            {
                public string Name => "column_rows";
                public string Description => "";
                public Task<MetricResult> CalculateAsync(MetricContext ctx)
                    => Task.FromResult(new MetricResult { Name = Name, Value = ctx.Column("code").Count });
            }
            public class Absent : IMLoopMetric
            {
                public string Name => "absent";
                public string Description => "";
                public Task<MetricResult> CalculateAsync(MetricContext ctx)
                    => Task.FromResult(new MetricResult { Name = Name, Value = ctx.Column("region").Count });
            }
            """);
    }

    public void Dispose()
    {
        if (Directory.Exists(_root))
            Directory.Delete(_root, true);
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

    private string Write(string name, string task, bool withGaps)
    {
        var random = new Random(5);
        using var file = new StreamWriter(Path.Combine(_root, name)) { NewLine = "\n" };
        file.WriteLine("a,b,code,tag,note,label");
        for (var i = 0; i < 400; i++)
        {
            double a = random.NextDouble(), b = random.NextDouble();
            var label = task switch
            {
                "regression" => (3 * a - b + 0.001 * i).ToString("F4", CultureInfo.InvariantCulture),
                "binary-classification" => a + 0.2 * random.NextDouble() > 0.6 ? "yes" : "no",
                _ => a > 0.66 ? "high" : a > 0.33 ? "middle" : "low",
            };
            // Rows without an answer are not scored, and blank lines are no rows: neither may shift the ones after it.
            if (withGaps && i % 9 == 4)
                file.WriteLine(FormattableString.Invariant($"{a:F4},{b:F4},x{i},t?,\"two\nlines\","));
            if (withGaps && i % 50 == 7)
                file.WriteLine();
            file.WriteLine(FormattableString.Invariant($"{a:F4},{b:F4},r{i},t{label},\"two\nlines\",{label}"));
        }
        return Path.Combine(_root, name);
    }

    [Theory]
    [InlineData("regression")]
    [InlineData("binary-classification")]
    [InlineData("multiclass-classification")]
    public async Task AColumnIsOfTheRowsThatWereScored_InTrainingAndInEvaluate(string task)
    {
        var log = new Log();
        var data = Write("train.csv", task, withGaps: false);
        var fs = new FileSystemManager();
        var store = new ExperimentStore(fs, new ProjectDiscovery(fs), _root);
        var result = await new TrainingEngine(fs, store, _root, log).TrainAsync(new TrainingConfig
        {
            ModelName = "columns",
            DataFile = data,
            LabelColumn = "label",
            Task = task,
            TimeLimitSeconds = 60,
            MaxTrials = 3,
        }, null, TestContext.Current.CancellationToken);

        Assert.Equal(0, result.Metrics["other_rows"]);
        Assert.Equal(0, result.Metrics["out_of_fold_wrong"]);
        Assert.InRange(result.Metrics["column_rows"], 40, 130);
        Assert.False(result.Metrics.ContainsKey("absent"));
        Assert.Contains(log.Warnings, w => w.Contains("no column 'region'") && w.Contains("a, b, code, tag, note, label"));

        var experiment = await store.LoadAsync("columns", result.ExperimentId, CancellationToken.None);
        var evaluated = await new EvaluationEngine().EvaluateAsync(result.ModelPath, Write("later.csv", task, withGaps: true), "label", task,
            TestContext.Current.CancellationToken, experiment.Config.InputSchema, metricScripts: new MetricEngine(_root, log));

        Assert.Equal(0, evaluated.Metrics["other_rows"]);
        Assert.Equal(-1, evaluated.Metrics["out_of_fold_wrong"]);
        Assert.Equal(400, evaluated.Metrics["column_rows"]);
    }
}
