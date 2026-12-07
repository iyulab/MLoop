using System.Globalization;
using System.Text;
using MLoop.CLI.Infrastructure.FileSystem;
using MLoop.CLI.Infrastructure.ML;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;

namespace MLoop.Tests.ML;

/// <summary>
/// A category written as syllables (NFC) and as letters (NFD) is the same text in different bytes, and a model knows its
/// categories in the spelling it was trained on. Every reader that scores a file reads the file's categories in that spelling:
/// <c>predict</c> did, and <c>evaluate</c> (with <c>threshold</c>, <c>calibrate</c> and <c>explain</c>, which load through it) did
/// not — a model trained on decomposed text scored a composed file as if every category were one it had never seen, R² 0.9997
/// becoming 0.02, with no warning.
/// </summary>
[Collection("FileSystem")]
public class CategorySpellingSeamTests : IDisposable
{
    private static readonly string[] Cities = ["서울", "부산", "광주"];
    private static readonly double[] Effect = [0, 10, 30];

    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), "mloop-category-spelling-tests", Guid.NewGuid().ToString("N"));

    public CategorySpellingSeamTests() => Directory.CreateDirectory(Path.Combine(_tempDir, ".mloop"));

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    [Theory]
    [InlineData(NormalizationForm.FormD, NormalizationForm.FormC)]
    [InlineData(NormalizationForm.FormC, NormalizationForm.FormD)]
    public async Task Evaluate_reads_categories_in_the_spelling_the_model_was_trained_on(NormalizationForm trainedIn, NormalizationForm scoredIn)
    {
        var train = WriteTable("train.csv", trainedIn);
        var (modelPath, schema) = await TrainAsync(train, "regression", "y");

        // The premise: the model knows its categories in the training file's spelling.
        var known = schema.Columns.Single(c => c.Name == "city").CategoricalValues!;
        Assert.All(known, v => Assert.True(v.IsNormalized(trainedIn), $"'{v}' is not in the training file's form"));

        var sameForm = await new EvaluationEngine().EvaluateAsync(modelPath, train, "y", "regression", trainedSchema: schema);
        var otherForm = await new EvaluationEngine().EvaluateAsync(modelPath, WriteTable("other.csv", scoredIn), "y", "regression", trainedSchema: schema);

        Assert.True(sameForm.Metrics["r_squared"] > 0.9, $"same form: R² {sameForm.Metrics["r_squared"]:F4}");
        Assert.Equal(sameForm.Metrics["r_squared"], otherForm.Metrics["r_squared"], 6);
    }

    // The label's classes too: a classifier trained on decomposed class names is scored on a composed file (and the reverse)
    // as it is on its own — the actual labels are its classes, not values it never saw.
    [Theory]
    [InlineData("binary-classification", NormalizationForm.FormD, NormalizationForm.FormC)]
    [InlineData("binary-classification", NormalizationForm.FormC, NormalizationForm.FormD)]
    [InlineData("multiclass-classification", NormalizationForm.FormD, NormalizationForm.FormC)]
    [InlineData("multiclass-classification", NormalizationForm.FormC, NormalizationForm.FormD)]
    public async Task Evaluate_reads_the_label_in_the_spelling_the_model_was_trained_on(string task, NormalizationForm trainedIn, NormalizationForm scoredIn)
    {
        var classes = task == "binary-classification" ? new[] { "양품", "불량" } : new[] { "상급", "중급", "하급" };
        var train = WriteClasses("train.csv", classes, trainedIn);
        var (modelPath, schema) = await TrainAsync(train, task, "grade");

        var recorded = schema.Columns.Single(c => c.Purpose == "Label").CategoricalValues;
        Assert.NotNull(recorded);
        Assert.All(recorded!, v => Assert.True(v.IsNormalized(trainedIn), $"'{v}' is not in the training file's form"));

        var metric = task == "binary-classification" ? "accuracy" : "macro_accuracy";
        var sameForm = await new EvaluationEngine().EvaluateAsync(modelPath, train, "grade", task, trainedSchema: schema);
        var otherForm = await new EvaluationEngine().EvaluateAsync(modelPath, WriteClasses("other.csv", classes, scoredIn), "grade", task, trainedSchema: schema);

        Assert.True(sameForm.Metrics[metric] > 0.9, $"same form: {metric} {sameForm.Metrics[metric]:F4}");
        Assert.Equal(sameForm.Metrics[metric], otherForm.Metrics[metric], 6);
    }

    /// <summary>The class is the third of <c>x</c>'s range it falls in — a classifier learns it from <c>x</c> alone.</summary>
    private string WriteClasses(string name, IReadOnlyList<string> classes, NormalizationForm form)
    {
        var rnd = new Random(11);
        var lines = new List<string> { "x,grade" };
        for (var i = 0; i < 240; i++)
        {
            var c = i % classes.Count;
            var x = c + 0.1 + rnd.NextDouble() * 0.8;
            lines.Add(x.ToString("F3", CultureInfo.InvariantCulture) + "," + classes[c].Normalize(form));
        }
        var path = Path.Combine(_tempDir, name);
        File.WriteAllLines(path, lines, new UTF8Encoding(false));
        return path;
    }

    /// <summary><c>y = 2x + effect(city)</c> — the city carries most of the signal, so reading it as unknown shows.</summary>
    private string WriteTable(string name, NormalizationForm form)
    {
        var rnd = new Random(7);
        var lines = new List<string> { "x,city,y" };
        for (var i = 0; i < 240; i++)
        {
            var c = i % Cities.Length;
            var x = rnd.NextDouble() * 3;
            var y = 2 * x + Effect[c] + (rnd.NextDouble() - 0.5) * 0.2;
            lines.Add(string.Join(",",
                x.ToString("F3", CultureInfo.InvariantCulture),
                Cities[c].Normalize(form),
                y.ToString("F3", CultureInfo.InvariantCulture)));
        }
        var path = Path.Combine(_tempDir, name);
        File.WriteAllLines(path, lines, new UTF8Encoding(false));
        return path;
    }

    private async Task<(string ModelPath, InputSchemaInfo Schema)> TrainAsync(string csv, string task, string label)
    {
        var fs = new FileSystemManager();
        var store = new ExperimentStore(fs, new ProjectDiscovery(fs), _tempDir);
        var originalOut = Console.Out;
        Console.SetOut(new StringWriter());
        TrainingResult result;
        try
        {
            result = await new TrainingEngine(fs, store).TrainAsync(new TrainingConfig
            {
                ModelName = "spelling",
                DataFile = csv,
                LabelColumn = label,
                Task = task,
                TimeLimitSeconds = 30,
                MaxTrials = 6,
            }, progress: null, CancellationToken.None);
        }
        finally
        {
            Console.SetOut(originalOut);
        }

        return (Path.Combine(store.GetExperimentPath("spelling", result.ExperimentId), ExperimentLayout.ModelFileName), result.Schema!);
    }
}
