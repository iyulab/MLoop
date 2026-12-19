using System.Globalization;
using System.Text.Json;
using MLoop.Core.Models;
using MLoop.Core.Monitoring;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.Tests.ML;

/// <summary>
/// A real training run records the model's own answers beside its inputs, and records them the way a
/// prediction log does: scoring the training rows again through the serving path and comparing the
/// logged answers with the profile reads as no drift. A profile spelled differently from the log
/// (<c>True</c> where the log says <c>yes</c>) would put every answer in the "other" bin.
/// </summary>
[Collection("FileSystem")]
public class AnswerProfileTrainingTests : IDisposable
{
    private readonly string _tempDir;

    public AnswerProfileTrainingTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), "mloop-answer-profile-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path.Combine(_tempDir, ".mloop"));
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    [Fact]
    public async Task A_classifier_profiles_its_answers_in_the_labels_it_was_trained_on()
    {
        var csv = Path.Combine(_tempDir, "churn.csv");
        var rnd = new Random(7);
        var lines = new List<string> { "tenure,charges,churned" };
        for (var i = 0; i < 300; i++)
        {
            var tenure = rnd.Next(1, 60);
            lines.Add($"{tenure},{rnd.Next(20, 120)},{(tenure < 20 ? "yes" : "no")}");
        }
        await File.WriteAllLinesAsync(csv, lines);

        var (profile, experimentPath, schema) = await TrainAsync(csv, "churned", "binary-classification");

        Assert.NotNull(profile.Prediction);
        Assert.False(profile.Prediction!.IsNumeric);
        Assert.Equal(DriftProfile.PredictionColumn, profile.Prediction.Column);
        Assert.Subset(new HashSet<string>(["yes", "no"], StringComparer.OrdinalIgnoreCase),
            profile.Prediction.Categories!.ToHashSet(StringComparer.OrdinalIgnoreCase));
        Assert.Equal(1.0, profile.Prediction.Shares.Sum(), 6);

        AssertTheLoggedAnswersDoNotDrift(profile, experimentPath, schema, csv, "churned", "binary-classification");
    }

    [Fact]
    public async Task A_regressor_profiles_its_predicted_values()
    {
        var csv = Path.Combine(_tempDir, "price.csv");
        var rnd = new Random(11);
        var lines = new List<string> { "size,rooms,price" };
        for (var i = 0; i < 300; i++)
        {
            var size = rnd.Next(30, 200);
            var rooms = rnd.Next(1, 6);
            lines.Add(string.Create(CultureInfo.InvariantCulture, $"{size},{rooms},{size * 3.5 + rooms * 10 + rnd.NextDouble() * 5:F2}"));
        }
        await File.WriteAllLinesAsync(csv, lines);

        var (profile, experimentPath, schema) = await TrainAsync(csv, "price", "regression");

        Assert.NotNull(profile.Prediction);
        Assert.True(profile.Prediction!.IsNumeric);
        Assert.NotEmpty(profile.Prediction.Edges!);

        AssertTheLoggedAnswersDoNotDrift(profile, experimentPath, schema, csv, "price", "regression");
    }

    /// <summary>
    /// A file saved from a dataframe with its index (the first column has an empty name, or "Unnamed: 0") is trained with that column
    /// removed. The answer profile scored the sample's rows by the file's own header, so a row carried the unnamed column and the
    /// scoring failed ("Name cannot be null or white space"): the model had no answer profile and said so as a warning on every run.
    /// </summary>
    [Theory]
    [InlineData("")]
    [InlineData("Unnamed: 0")]
    public async Task A_file_with_an_unnamed_index_column_still_profiles_the_answers(string indexName)
    {
        var csv = Path.Combine(_tempDir, "indexed.csv");
        var rnd = new Random(13);
        var lines = new List<string> { $"{indexName},size,rooms,price" };
        for (var i = 0; i < 300; i++)
        {
            var size = rnd.Next(30, 200);
            var rooms = rnd.Next(1, 6);
            lines.Add(string.Create(CultureInfo.InvariantCulture, $"{i},{size},{rooms},{size * 3.5 + rooms * 10 + rnd.NextDouble() * 5:F2}"));
        }
        await File.WriteAllLinesAsync(csv, lines);

        var (profile, _, _) = await TrainAsync(csv, "price", "regression");

        Assert.NotNull(profile.Prediction);
        Assert.True(profile.Prediction!.IsNumeric);
    }

    /// <summary>
    /// A row with no value in any input column cannot be answered, and a request holding one is refused whole. The training file may
    /// hold such rows: one of them left the model without an answer profile, though every other row could be answered.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(40)]
    public async Task Rows_without_any_input_are_left_out_of_the_answer_profile(int emptyRows)
    {
        var csv = Path.Combine(_tempDir, "gaps.csv");
        var rnd = new Random(17);
        var lines = new List<string> { "size,rooms,price" };
        for (var i = 0; i < 300; i++)
        {
            var size = rnd.Next(30, 200);
            var rooms = rnd.Next(1, 6);
            var inputs = i < emptyRows ? "," : $"{size},{rooms}";
            lines.Add(string.Create(CultureInfo.InvariantCulture, $"{inputs},{size * 3.5 + rooms * 10 + rnd.NextDouble() * 5:F2}"));
        }
        await File.WriteAllLinesAsync(csv, lines);

        var (profile, _, _) = await TrainAsync(csv, "price", "regression");

        Assert.NotNull(profile.Prediction);
        Assert.True(profile.Prediction!.IsNumeric);
    }

    /// <summary>
    /// A model whose only input is free text has no column to profile; its answers are still recorded,
    /// since they are the one drift signal such a model has. The profile used to be skipped whole.
    /// </summary>
    [Fact]
    public async Task A_text_only_classifier_profiles_its_text_and_its_answers()
    {
        var csv = Path.Combine(_tempDir, "logs.csv");
        var rnd = new Random(5);
        string[] fine = ["disk ok", "service started normally", "heartbeat received", "backup completed fine"];
        string[] risky = ["disk failure detected", "service crashed with error", "heartbeat lost timeout", "backup failed corrupted"];
        var lines = new List<string> { "Content,Label" };
        for (var i = 0; i < 300; i++)
        {
            var risk = rnd.NextDouble() < 0.4;
            lines.Add($"\"{(risk ? risky : fine)[rnd.Next(4)]} id{i}\",{(risk ? 1 : 0)}");
        }
        await File.WriteAllLinesAsync(csv, lines);

        var (profile, experimentPath, schema) = await TrainAsync(csv, "Label", "binary-classification");

        Assert.Empty(profile.Features);
        var text = Assert.Single(profile.Texts!);
        Assert.Equal("Content", text.Column);
        Assert.Contains("heartbeat", text.Vocabulary);
        Assert.NotNull(profile.Prediction);
        AssertTheLoggedAnswersDoNotDrift(profile, experimentPath, schema, csv, "Label", "binary-classification");
    }

    private async Task<(DriftProfile Profile, string ExperimentPath, InputSchemaInfo Schema)> TrainAsync(string csv, string label, string task)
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
                ModelName = "answers",
                DataFile = csv,
                LabelColumn = label,
                Task = task,
                TimeLimitSeconds = 60,
                MaxTrials = 10,
            }, progress: null, CancellationToken.None);
        }
        finally
        {
            Console.SetOut(originalOut);
        }

        var experimentPath = store.GetExperimentPath("answers", result.ExperimentId);
        var json = await File.ReadAllTextAsync(Path.Combine(experimentPath, ExperimentLayout.DriftProfileFileName));
        var profile = JsonSerializer.Deserialize<DriftProfile>(json, new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
        return (profile, experimentPath, result.Schema!);
    }

    /// <summary>Scores the training file through the serving path, logs each answer as serve does, and compares.</summary>
    private static void AssertTheLoggedAnswersDoNotDrift(
        DriftProfile profile, string experimentPath, InputSchemaInfo schema, string csv, string label, string task)
    {
        var rows = PredictionEngine.LoadCsvAsRows(csv, schema, label);
        var result = new PredictionEngine().PredictWithService(rows, schema, Path.Combine(experimentPath, ExperimentLayout.ModelFileName), task, label);

        // As the logs read them back: a JSON round trip of the logged output.
        var answers = result.Rows
            .Select(r => (object?)JsonDocument.Parse(JsonSerializer.Serialize(PredictionLogOutput.Of(r))).RootElement.Clone())
            .ToList();
        var inputs = rows.Select(r => (IReadOnlyDictionary<string, object?>)r.ToDictionary(kv => kv.Key, kv => (object?)kv.Value)).ToList();

        var report = DriftMeasure.Compare(profile, inputs, answers);

        Assert.NotNull(report.Prediction);
        Assert.True(report.Prediction!.Psi < DriftMeasure.ModerateThreshold, $"answer PSI {report.Prediction.Psi} ({report.Prediction.MostChangedBin})");
    }
}
