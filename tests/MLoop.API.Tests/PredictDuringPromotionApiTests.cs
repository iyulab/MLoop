using System.Collections.Concurrent;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text.Json;
using AwesomeAssertions;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.ML;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;

namespace MLoop.API.Tests;

/// <summary>
/// <c>POST /predict</c> reads which experiment production is, that experiment's record (its input schema) and the model in the slot,
/// one after another. A promotion in between must not leave the answer of one experiment's model under another experiment's name,
/// record and hash: every answer names the experiment whose model gave it.
/// </summary>
public sealed class PredictDuringPromotionApiTests : IClassFixture<TestWebApplicationFactory>
{
    private const string Model = "flip";
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public PredictDuringPromotionApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private sealed class Point
    {
        public float X { get; set; }
        public float Y { get; set; }
    }

    [Fact]
    public async Task Every_answer_names_the_experiment_whose_model_gave_it()
    {
        var registry = _factory.Services.GetRequiredService<IModelRegistry>();
        var store = _factory.Services.GetRequiredService<IExperimentStore>();
        // exp-001 answers about +50 for x = 5, exp-002 about -50: the sign of an answer says which model gave it.
        var shaOf = new Dictionary<string, string>
        {
            ["exp-001"] = await SeedAsync(store, "exp-001", slope: 10f),
            ["exp-002"] = await SeedAsync(store, "exp-002", slope: -10f),
        };
        foreach (var id in new[] { "exp-002", "exp-001" })
        {
            await registry.PromoteAsync(Model, id, TestContext.Current.CancellationToken);
            Assert.Equal("whole", await AnswerAsync(shaOf));
        }

        var answers = new ConcurrentDictionary<string, int>();
        using var stop = new CancellationTokenSource();
        var promoted = 0;
        var promoting = Task.Run(async () =>
        {
            try
            {
                for (var i = 0; i < 60; i++)
                {
                    try
                    {
                        await registry.PromoteAsync(Model, i % 2 == 0 ? "exp-002" : "exp-001", CancellationToken.None);
                        promoted++;
                    }
                    // Windows does not rename a folder a reader has a file of open; such a promotion is refused and changes nothing.
                    catch (Exception ex) when (OperatingSystem.IsWindows() && ex is (IOException or UnauthorizedAccessException))
                    {
                    }
                }
            }
            finally
            {
                stop.Cancel();
            }
        }, TestContext.Current.CancellationToken);
        var asking = Enumerable.Range(0, 3).Select(_ => Task.Run(async () =>
        {
            while (!stop.IsCancellationRequested)
                answers.AddOrUpdate(await AnswerAsync(shaOf), 1, (_, n) => n + 1);
        }, TestContext.Current.CancellationToken)).ToList();
        await Task.WhenAll([promoting, .. asking]);

        Assert.True(promoted >= 10, $"{promoted} promotions went through: the requests met too few to say anything");
        // A request may be refused while the slot is replaced; what it may not do is answer under the wrong name.
        answers.Keys.Where(k => k != "whole" && !k.StartsWith("refused", StringComparison.Ordinal))
            .Should().BeEmpty(string.Join(" · ", answers.Select(a => $"{a.Key} {a.Value}")));
        answers.GetValueOrDefault("whole").Should().BeGreaterThan(0);
    }

    private async Task<string> AnswerAsync(IReadOnlyDictionary<string, string> shaOf)
    {
        var response = await _client.PostAsJsonAsync($"/predict?name={Model}", new[] { new { X = 5.0 } });
        var body = await response.Content.ReadAsStringAsync();
        if (!response.IsSuccessStatusCode)
            return $"refused {(int)response.StatusCode}";
        var root = JsonDocument.Parse(body).RootElement;
        var named = root.GetProperty("experimentId").GetString()!;
        var score = root.GetProperty("predictions")[0].GetProperty("score").GetDouble();
        var answeredBy = score > 0 ? "exp-001" : "exp-002";
        if (answeredBy != named)
            return $"named {named}, answered by {answeredBy}";
        return root.GetProperty("modelSha256").GetString() == shaOf[named] ? "whole" : $"named {named}, hash of the other";
    }

    private async Task<string> SeedAsync(IExperimentStore store, string id, float slope)
    {
        var directory = store.GetExperimentPath(Model, id);
        Directory.CreateDirectory(directory);
        var ml = new MLContext(seed: 1);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 40).Select(i => new Point { X = i % 10, Y = slope * (i % 10) }));
        var featurized = ml.Transforms.Concatenate("Features", "X").Fit(data).Transform(data);
        var model = ml.Regression.Trainers.SingleThreadSdca(labelColumnName: "Y", featureColumnName: "Features").Fit(featurized);
        var modelFile = Path.Combine(directory, ExperimentLayout.ModelFileName);
        ml.Model.Save(model, featurized.Schema, modelFile);

        await store.SaveAsync(Model, new ExperimentData
        {
            ModelName = Model,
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
