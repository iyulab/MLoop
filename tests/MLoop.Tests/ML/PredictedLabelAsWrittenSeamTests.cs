using System.Globalization;
using MLoop.CLI.Infrastructure.FileSystem;
using MLoop.CLI.Infrastructure.ML;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;

namespace MLoop.Tests.ML;

/// <summary>
/// An answer is a value of the training data, and the right one: on rows a model has no trouble with, what every reader says is the label
/// the file holds. Compared by the text, row by row — a model whose classes carry each other's names scores perfectly in
/// <c>evaluate</c> (accuracy does not read names) and its confusion table is a clean diagonal.
/// </summary>
[Collection("FileSystem")]
public class PredictedLabelAsWrittenSeamTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), "mloop-label-as-written-tests", Guid.NewGuid().ToString("N"));

    public PredictedLabelAsWrittenSeamTests() => Directory.CreateDirectory(Path.Combine(_tempDir, ".mloop"));

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    [Theory]
    [InlineData("binary-classification", "-1", "+1")]
    [InlineData("binary-classification", "-", "+")]
    [InlineData("binary-classification", "no", "yes")]
    [InlineData("multiclass-classification", "1.0", "2.0", "3.0")]
    public async Task EveryReaderAnswersWithTheLabelTheFileHolds(string task, params string[] classes)
    {
        var csv = WriteTable(classes, odd: null);
        var (modelPath, schema) = await TrainAsync(csv, task);
        await AssertAnswersAsync(csv, modelPath, schema, task, classes, normalize: v => v);
    }

    [Theory]
    [InlineData("binary-classification", "YES", "yes", "no", "yes")]
    [InlineData("multiclass-classification", "2", "2.0", "1.0", "2.0", "3.0")]
    public async Task AClassWrittenTwoWaysIsAnsweredInItsUsualSpelling(string task, string odd, string usual, params string[] classes)
    {
        var csv = WriteTable(classes, (odd, usual));
        var (modelPath, schema) = await TrainAsync(csv, task);
        await AssertAnswersAsync(csv, modelPath, schema, task, classes, normalize: v => v == odd ? usual : v);
    }

    /// <summary>A graph of a numeric label answers the class's value; its place in the manifest's list is the trainer's order.</summary>
    [Fact]
    public void TheManifestDoesNotCallANumericAnswerAPosition()
    {
        Assert.DoesNotContain("index", OnnxExporter.PredictedClassReads("float32"));
        Assert.Contains("index", OnnxExporter.PredictedClassReads("uint32"));
    }

    private async Task AssertAnswersAsync(
        string csv, string modelPath, InputSchemaInfo schema, string task, string[] classes, Func<string, string> normalize)
    {
        var actual = File.ReadLines(csv).Skip(1).Select(l => normalize(l.Split(',')[^1])).ToList();

        // mloop predict, the file
        var output = Path.Combine(_tempDir, "out.csv");
        await new PredictionEngine().PredictAsync(modelPath, csv, output, schema,
            CategoricalMapper.UnknownValueStrategy.Auto, cancellationToken: default,
            labelColumnOverride: "label", preserveColumns: null, interval: null, taskType: task);
        var header = File.ReadLines(output).First().TrimStart('\uFEFF').Split(',');
        var index = Array.IndexOf(header, "PredictedLabel");
        AssertAgree(actual, [.. File.ReadLines(output).Skip(1).Select(l => l.Split(',')[index])], "the file");
        if (task == "multiclass-classification")
            Assert.Equal(classes.Select(c => $"Score.{c}").Order(StringComparer.Ordinal),
                header.Where(h => h.StartsWith("Score.", StringComparison.Ordinal)).Order(StringComparer.Ordinal));

        // mloop predict --json and POST /predict
        var rows = PredictionEngine.LoadCsvAsRows(csv, schema, "label");
        var structured = new PredictionEngine().PredictWithService(rows, schema, modelPath, task, "label");
        AssertAgree(actual, [.. structured.Rows.Select(r => r.PredictedLabel!)], "the structured answer");
        foreach (var row in structured.Rows)
        {
            Assert.Equal(classes.Order(StringComparer.Ordinal), row.Probabilities!.Keys.Order(StringComparer.Ordinal));
            Assert.Equal(row.PredictedLabel, row.Probabilities.MaxBy(p => p.Value).Key);
        }

        // mloop evaluate: each class's row of the table counts the rows the file gives that class
        var confusion = (await new EvaluationEngine().EvaluateAsync(modelPath, csv, "label", task, trainedSchema: schema)).Confusion!;
        Assert.Equal(classes.Order(StringComparer.Ordinal), confusion.Classes.Order(StringComparer.Ordinal));
        for (var i = 0; i < confusion.Classes.Count; i++)
            Assert.Equal(actual.Count(a => a == confusion.Classes[i]), confusion.Counts[i].Sum());
    }

    private static void AssertAgree(List<string> actual, List<string> answered, string reader)
    {
        Assert.Equal(actual.Count, answered.Count);
        var agreement = actual.Zip(answered).Count(p => string.Equals(p.First, p.Second, StringComparison.Ordinal)) / (double)actual.Count;
        Assert.True(agreement > 0.9, $"{reader} agrees with the label on {agreement:P0} of the rows");
    }

    /// <summary>Classes cut from one column at uneven places, so that no two have as many rows; every tenth row of a class may be written another way.</summary>
    private string WriteTable(string[] classes, (string Odd, string Usual)? odd)
    {
        var path = Path.Combine(_tempDir, "train.csv");
        var random = new Random(3);
        var lines = new List<string> { "a,b,label" };
        for (var i = 0; i < 400; i++)
        {
            var a = random.NextDouble();
            var label = classes.Length == 2 ? classes[a > 0.6 ? 1 : 0] : classes[a > 0.75 ? 2 : a > 0.45 ? 1 : 0];
            if (odd is { } o && label == o.Usual && i % 10 == 0)
                label = o.Odd;
            lines.Add(string.Join(",", a.ToString("F4", CultureInfo.InvariantCulture), random.NextDouble().ToString("F4", CultureInfo.InvariantCulture), label));
        }
        File.WriteAllLines(path, lines);
        return path;
    }

    private async Task<(string ModelPath, InputSchemaInfo Schema)> TrainAsync(string csv, string task)
    {
        var fs = new FileSystemManager();
        var store = new ExperimentStore(fs, new ProjectDiscovery(fs), _tempDir);
        var originalOut = Console.Out;
        Console.SetOut(new StringWriter());
        try
        {
            var result = await new TrainingEngine(fs, store).TrainAsync(new TrainingConfig
            {
                ModelName = "written",
                DataFile = csv,
                LabelColumn = "label",
                Task = task,
                TimeLimitSeconds = 60,
                MaxTrials = 4,
            }, progress: null, CancellationToken.None);
            return (Path.Combine(store.GetExperimentPath("written", result.ExperimentId), ExperimentLayout.ModelFileName), result.Schema!);
        }
        finally
        {
            Console.SetOut(originalOut);
        }
    }
}
