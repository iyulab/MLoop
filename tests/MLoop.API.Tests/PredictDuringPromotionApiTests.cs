using System.Collections.Concurrent;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text.Json;
using AwesomeAssertions;
using Microsoft.AspNetCore.TestHost;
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

    /// <summary>
    /// exp-001 is trained under input contract "v1" and exp-002 under "v2". A request naming "v1" passes against exp-001, and production
    /// becomes exp-002 right after its record was read: the contract holds against the model that answers, so it is refused.
    /// </summary>
    [Fact]
    public async Task A_contract_is_compared_with_the_model_that_answers_when_production_moves_after_the_first_look()
    {
        var registry = _factory.Services.GetRequiredService<IModelRegistry>();
        var store = _factory.Services.GetRequiredService<IExperimentStore>();
        await SeedAsync(store, "exp-001", slope: 10f);
        await SeedAsync(store, "exp-002", slope: -10f);
        await registry.PromoteAsync(Model, "exp-001", TestContext.Current.CancellationToken);

        using var moving = _factory.WithWebHostBuilder(builder => builder.ConfigureTestServices(services =>
            services.AddSingleton(StoreThatPromotesAfterTheFirstLoad.Over(store, () => registry.PromoteAsync(Model, "exp-002", CancellationToken.None)))));
        using var client = moving.CreateClient();

        var first = await client.PostAsJsonAsync($"/predict?name={Model}&inputContract=v1", new[] { new { X = 5.0 } }, TestContext.Current.CancellationToken);
        var body = await first.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);

        Assert.True(first.StatusCode == System.Net.HttpStatusCode.Conflict, body);
        Assert.Contains("exp-002 was trained under", body, StringComparison.Ordinal);
    }

    /// <summary>The store, with a promotion run once, right after the first experiment record is read from it.</summary>
    public class StoreThatPromotesAfterTheFirstLoad : System.Reflection.DispatchProxy
    {
        private IExperimentStore _store = null!;
        private Func<Task> _promote = null!;
        private int _loads;

        public static IExperimentStore Over(IExperimentStore store, Func<Task> promote)
        {
            var proxy = Create<IExperimentStore, StoreThatPromotesAfterTheFirstLoad>();
            ((StoreThatPromotesAfterTheFirstLoad)(object)proxy)._store = store;
            ((StoreThatPromotesAfterTheFirstLoad)(object)proxy)._promote = promote;
            return proxy;
        }

        protected override object? Invoke(System.Reflection.MethodInfo? method, object?[]? args)
        {
            var result = method!.Invoke(_store, args);
            return method.Name == nameof(IExperimentStore.LoadAsync) && Interlocked.Increment(ref _loads) == 1
                ? ThenPromoteAsync((Task<ExperimentData>)result!)
                : result;
        }

        private async Task<ExperimentData> ThenPromoteAsync(Task<ExperimentData> loading)
        {
            var record = await loading;
            await _promote();
            return record;
        }
    }

    /// <summary>Production that keeps being replaced under the read is no fault of the request or the server: the caller is told to ask again.</summary>
    [Theory]
    [InlineData("/predict?name=busy")]
    [InlineData("/evaluate")]
    public async Task Production_that_keeps_being_replaced_is_answered_with_ask_again(string path)
    {
        const string model = "busy";
        var registry = _factory.Services.GetRequiredService<IModelRegistry>();
        var store = _factory.Services.GetRequiredService<IExperimentStore>();
        await SeedAsync(store, "exp-001", slope: 10f, model);
        await registry.PromoteAsync(model, "exp-001", TestContext.Current.CancellationToken);
        using var busy = _factory.WithWebHostBuilder(builder => builder.ConfigureTestServices(services =>
            services.AddSingleton(StoreWhoseSlotKeepsBeingReplaced.Over(store))));
        using var client = busy.CreateClient();

        var answer = path.StartsWith("/predict", StringComparison.Ordinal)
            ? await client.PostAsJsonAsync(path, new[] { new { X = 5.0 } }, TestContext.Current.CancellationToken)
            : await client.PostAsJsonAsync(path, new { testDataPath = "t.csv", name = model }, TestContext.Current.CancellationToken);
        var body = await answer.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);

        Assert.True(answer.StatusCode == System.Net.HttpStatusCode.ServiceUnavailable, $"{answer.StatusCode} {body}");
        Assert.Equal(TimeSpan.FromSeconds(1), answer.Headers.RetryAfter?.Delta);
        Assert.Contains("replaced again and again", body, StringComparison.Ordinal);
    }

    /// <summary>The store, whose every record is refused as one of a slot replaced under each read.</summary>
    public class StoreWhoseSlotKeepsBeingReplaced : System.Reflection.DispatchProxy
    {
        private IExperimentStore _store = null!;

        public static IExperimentStore Over(IExperimentStore store)
        {
            var proxy = Create<IExperimentStore, StoreWhoseSlotKeepsBeingReplaced>();
            ((StoreWhoseSlotKeepsBeingReplaced)(object)proxy)._store = store;
            return proxy;
        }

        protected override object? Invoke(System.Reflection.MethodInfo? method, object?[]? args)
            => method!.Name == nameof(IExperimentStore.LoadAsync)
                ? Task.FromException<ExperimentData>(new ProductionKeepsBeingReplacedException("The production model is being replaced again and again."))
                : method.Invoke(_store, args);
    }

    /// <summary>The slot keeps the record of the experiment it serves: rows are answered when the experiment's own folder is gone.</summary>
    [Fact]
    public async Task Production_answers_without_its_experiments_folder_and_says_when_the_record_is_nowhere()
    {
        const string model = "alone";
        var registry = _factory.Services.GetRequiredService<IModelRegistry>();
        var store = _factory.Services.GetRequiredService<IExperimentStore>();
        await SeedAsync(store, "exp-001", slope: 10f, model);
        await registry.PromoteAsync(model, "exp-001", TestContext.Current.CancellationToken);
        Directory.Delete(store.GetExperimentPath(model, "exp-001"), recursive: true);

        var answered = await _client.PostAsJsonAsync($"/predict?name={model}&inputContract=v1", new[] { new { X = 5.0 } }, TestContext.Current.CancellationToken);
        var body = await answered.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        Assert.True(answered.IsSuccessStatusCode, body);
        Assert.Equal("exp-001", JsonDocument.Parse(body).RootElement.GetProperty("experimentId").GetString());

        Directory.Delete(Path.Combine(registry.GetProductionPath(model), ExperimentLayout.ProductionRecordDirectory), recursive: true);
        var refused = await _client.PostAsJsonAsync($"/predict?name={model}", new[] { new { X = 5.0 } }, TestContext.Current.CancellationToken);
        Assert.False(refused.IsSuccessStatusCode);
        Assert.Contains("Experiment record not found", await refused.Content.ReadAsStringAsync(TestContext.Current.CancellationToken), StringComparison.Ordinal);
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

    private async Task<string> SeedAsync(IExperimentStore store, string id, float slope, string model = Model)
    {
        var directory = store.GetExperimentPath(model, id);
        Directory.CreateDirectory(directory);
        var ml = new MLContext(seed: 1);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(0, 40).Select(i => new Point { X = i % 10, Y = slope * (i % 10) }));
        var featurized = ml.Transforms.Concatenate("Features", "X").Fit(data).Transform(data);
        var fitted = ml.Regression.Trainers.SingleThreadSdca(labelColumnName: "Y", featureColumnName: "Features").Fit(featurized);
        var modelFile = Path.Combine(directory, ExperimentLayout.ModelFileName);
        ml.Model.Save(fitted, featurized.Schema, modelFile);

        await store.SaveAsync(model, new ExperimentData
        {
            ModelName = model,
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
                InputContract = id == "exp-001" ? "v1" : "v2",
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
