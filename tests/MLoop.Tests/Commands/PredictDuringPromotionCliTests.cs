using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.ML;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>mloop predict</c> with production reads which experiment production is and that experiment's record when it starts, and loads
/// the model in the slot later, after the rows were read and checked. A promotion in between must not leave the answers of one
/// experiment's model under another experiment's name and hash: every answer names the experiment whose model gave it, or the run is
/// refused.
/// </summary>
[Collection("FileSystem")]
public sealed class PredictDuringPromotionCliTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-predict-promotion-" + Guid.NewGuid().ToString("N"));

    public PredictDuringPromotionCliTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private sealed class Point
    {
        public float X { get; set; }
        public float Y { get; set; }
    }

    [Fact]
    public async Task Every_answer_names_the_experiment_whose_model_gave_it()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression")).ExitCode);
        var root = Path.Combine(_workspace, "p");
        Directory.SetCurrentDirectory(root);
        // Enough rows that reading and checking them takes a while: the time between reading the pointer and loading the model.
        var rows = new StringBuilder("X\n");
        for (var i = 0; i < 3000; i++)
            rows.Append("5\n");
        await File.WriteAllTextAsync(Path.Combine(root, "datasets", "predict.csv"), rows.ToString());

        var fs = new FileSystemManager();
        var discovery = new ProjectDiscovery(fs);
        var store = new ExperimentStore(fs, discovery, root);
        var registry = new ModelRegistry(fs, discovery, store);
        // exp-001 answers about +50 for x = 5, exp-002 about -50: the sign of an answer says which model gave it.
        var shaOf = new Dictionary<string, string>
        {
            ["exp-001"] = await SeedAsync(store, "exp-001", slope: 10f),
            ["exp-002"] = await SeedAsync(store, "exp-002", slope: -10f),
        };
        foreach (var id in new[] { "exp-002", "exp-001" })
        {
            await registry.PromoteAsync("default", id, CancellationToken.None);
            Assert.Equal("whole", await AnswerAsync(shaOf));
        }

        var answers = new ConcurrentDictionary<string, int>();
        using var stop = new CancellationTokenSource();
        var promoted = 0;
        var promoting = Task.Run(async () =>
        {
            try
            {
                for (var i = 0; i < 80; i++)
                {
                    try
                    {
                        await registry.PromoteAsync("default", i % 2 == 0 ? "exp-002" : "exp-001", CancellationToken.None);
                        promoted++;
                    }
                    // Windows does not rename a folder a reader has a file of open; such a promotion is refused and changes nothing.
                    catch (Exception ex) when (OperatingSystem.IsWindows() && ex is (IOException or UnauthorizedAccessException))
                    {
                    }
                    await Task.Delay(5);
                }
            }
            finally
            {
                stop.Cancel();
            }
        }, TestContext.Current.CancellationToken);
        while (!stop.IsCancellationRequested)
            answers.AddOrUpdate(await AnswerAsync(shaOf), 1, (_, n) => n + 1);
        await promoting;

        Assert.True(promoted >= 10, $"{promoted} promotions went through: the runs met too few to say anything");
        var said = string.Join(" · ", answers.Select(a => $"{a.Key} {a.Value}"));
        // A run may be refused while the slot is replaced; what it may not do is answer under the wrong name.
        Assert.True(answers.Keys.All(k => k == "whole" || k.StartsWith("refused", StringComparison.Ordinal)), said);
        Assert.True(answers.Values.Sum() >= 5, $"only {said} ran while production moved: too few to say anything");
        // Refusing is for a production that moved: once it stays put, a run answers whole.
        Assert.Equal("whole", await AnswerAsync(shaOf));
    }

    private static async Task<string> AnswerAsync(IReadOnlyDictionary<string, string> shaOf)
    {
        var (exitCode, stdout, _) = await CliRunner.RunAsync("predict", "--json");
        if (exitCode != 0)
            return "refused";
        var root = JsonDocument.Parse(stdout).RootElement;
        var named = root.GetProperty("experimentId").GetString()!;
        var signs = root.GetProperty("predictions").EnumerateArray()
            .Select(p => p.GetProperty("score").GetDouble() > 0 ? "exp-001" : "exp-002").Distinct().ToList();
        if (signs.Count != 1)
            return "answered by both";
        if (signs[0] != named)
            return $"named {named}, answered by {signs[0]}";
        return root.GetProperty("modelSha256").GetString() == shaOf[named] ? "whole" : $"named {named}, hash of the other";
    }

    private static async Task<string> SeedAsync(ExperimentStore store, string id, float slope)
    {
        var directory = store.GetExperimentPath("default", id);
        Directory.CreateDirectory(directory);
        var ml = new MLContext(seed: 1);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 40).Select(i => new Point { X = i % 10, Y = slope * (i % 10) }));
        var featurized = ml.Transforms.Concatenate("Features", "X").Fit(data).Transform(data);
        var model = ml.Regression.Trainers.SingleThreadSdca(labelColumnName: "Y", featureColumnName: "Features").Fit(featurized);
        var modelFile = Path.Combine(directory, ExperimentLayout.ModelFileName);
        ml.Model.Save(model, featurized.Schema, modelFile);

        await store.SaveAsync("default", new ExperimentData
        {
            ModelName = "default",
            ExperimentId = id,
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "regression",
            Config = new ExperimentConfig
            {
                DataFile = "t.csv",
                LabelColumn = "Y",
                TimeLimitSeconds = 10,
                Metric = "r_squared",
                TestSplit = 0.2,
                InputSchema = new InputSchemaInfo
                {
                    CapturedAt = DateTime.UtcNow,
                    Columns =
                    [
                        new ColumnSchema { Name = "X", DataType = "Numeric", Purpose = "Feature" },
                        new ColumnSchema { Name = "Y", DataType = "Numeric", Purpose = "Label" },
                    ],
                },
            },
            Metrics = new Dictionary<string, double> { ["r_squared"] = 0.9 },
        }, CancellationToken.None);

        await using var file = File.OpenRead(modelFile);
        return Convert.ToHexStringLower(await SHA256.HashDataAsync(file));
    }
}
