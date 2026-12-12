using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using AwesomeAssertions;
using Microsoft.Extensions.DependencyInjection;
using MLoop.Core.Models;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.API.Tests;

/// <summary>
/// <c>POST /evaluate</c> with a weight on a model trained without one: a column the file lacks is the caller's error,
/// and a weighted binary answer carries the same metrics as an unweighted one.
/// </summary>
public class EvaluateWeightOfAnUnweightedModelApiTests : IClassFixture<TestWebApplicationFactory>, IAsyncLifetime
{
    private const string Model = "unweighted-text";
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;
    private string _plain = "";
    private string _withWeight = "";

    public EvaluateWeightOfAnUnweightedModelApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    public async ValueTask InitializeAsync()
    {
        var datasets = Path.Combine(_factory.TestProjectRoot, "datasets");
        _plain = Path.Combine(datasets, "text-plain.csv");
        _withWeight = Path.Combine(datasets, "text-weighted.csv");
        if (File.Exists(_withWeight))
            return;

        string[] good = ["fine work today", "all good here", "it runs well", "nice and quiet", "the line is clean"];
        string[] bad = ["broken seal again", "leak at the valve", "motor overheated", "alarm on line two", "jam in the feeder"];
        var plain = new StringBuilder("Content,Label\n");
        var weighted = new StringBuilder("Content,Label,SplitWeight\n");
        var rng = new Random(5);
        for (var i = 0; i < 160; i++)
        {
            var positive = i % 2 == 0;
            var text = (positive ? bad : good)[rng.Next(5)] + " " + i;
            plain.Append($"{text},{(positive ? "true" : "false")}\n");
            weighted.Append($"{text},{(positive ? "true" : "false")},{(i % 3 == 0 ? 2 : 1)}\n");
        }
        await File.WriteAllTextAsync(_plain, plain.ToString());
        await File.WriteAllTextAsync(_withWeight, weighted.ToString());

        var fs = _factory.Services.GetRequiredService<IFileSystemManager>();
        var store = _factory.Services.GetRequiredService<IExperimentStore>();
        await new TrainingEngine(fs, store).TrainAsync(new TrainingConfig
        {
            ModelName = Model,
            DataFile = _plain,
            LabelColumn = "Label",
            Task = "binary-classification",
            TimeLimitSeconds = 30,
            MaxTrials = 5,
        }, progress: null, CancellationToken.None);
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;

    private async Task<(HttpStatusCode Status, JsonElement Body)> EvaluateAsync(object request)
    {
        var response = await _client.PostAsJsonAsync("/evaluate", request);
        var text = await response.Content.ReadAsStringAsync();
        return (response.StatusCode, JsonDocument.Parse(text).RootElement.Clone());
    }

    [Fact]
    public async Task AWeightColumnTheFileLacks_IsRefusedByName()
    {
        var (status, body) = await EvaluateAsync(new { name = Model, experimentId = "exp-001", testDataPath = _plain, weight = "SplitWeight" });

        status.Should().Be(HttpStatusCode.BadRequest, body.ToString());
        body.GetProperty("error").GetString().Should().Contain("'SplitWeight'");
    }

    [Fact]
    public async Task AWeightedAnswer_CarriesTheMetricsOfAnUnweightedOne()
    {
        var (plainStatus, plain) = await EvaluateAsync(new { name = Model, experimentId = "exp-001", testDataPath = _withWeight });
        var (status, weighted) = await EvaluateAsync(new { name = Model, experimentId = "exp-001", testDataPath = _withWeight, weight = "SplitWeight" });

        plainStatus.Should().Be(HttpStatusCode.OK, plain.ToString());
        status.Should().Be(HttpStatusCode.OK, weighted.ToString());
        var names = weighted.GetProperty("metrics").EnumerateObject().Select(p => p.Name).ToHashSet();
        foreach (var name in plain.GetProperty("metrics").EnumerateObject().Select(p => p.Name))
            names.Should().Contain(name);
    }
}
