using System.Net;
using System.Net.Http.Json;
using AwesomeAssertions;
using Microsoft.Extensions.DependencyInjection;

namespace MLoop.API.Tests;

/// <summary>
/// <c>POST /promote</c> applies the quality gate. Its own fixture, because the experiment it writes
/// would otherwise show up in the suites that assert an empty project.
/// </summary>
public class PromoteQualityGateApiTests : IClassFixture<TestWebApplicationFactory>
{
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public PromoteQualityGateApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    [Fact]
    public async Task PromoteEndpoint_RefusesAModelTheQualityGateRefuses_UnlessForced()
    {
        // The gate training and `mloop promote` apply: a model answering one class to every row
        // (accuracy 0.993 on 0.6% positives, F1 0) is refused with the reason; force overrides.
        var store = _factory.Services.GetRequiredService<MLoop.CLI.Infrastructure.FileSystem.IExperimentStore>();
        var path = store.GetExperimentPath("gate", "exp-001");
        Directory.CreateDirectory(path);
        await File.WriteAllTextAsync(Path.Combine(path, "model.zip"), "model");
        await store.SaveAsync("gate", new MLoop.CLI.Infrastructure.FileSystem.ExperimentData
        {
            ModelName = "gate",
            ExperimentId = "exp-001",
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "binary-classification",
            Config = new MLoop.CLI.Infrastructure.FileSystem.ExperimentConfig
            {
                DataFile = "train.csv",
                LabelColumn = "y",
                Metric = "f1_score",
                TimeLimitSeconds = 60,
                TestSplit = 0.2,
            },
            Metrics = new Dictionary<string, double>
            {
                ["accuracy"] = 0.993,
                ["f1_score"] = 0,
                ["negative_recall"] = 1,
                ["auc"] = 0.95,
            },
        }, CancellationToken.None);

        var refused = await _client.PostAsJsonAsync("/promote", new { experimentId = "exp-001", name = "gate" });
        refused.StatusCode.Should().Be(HttpStatusCode.UnprocessableEntity);
        (await refused.Content.ReadAsStringAsync()).Should().Contain("quality gate").And.Contain("f1_score");

        var forced = await _client.PostAsJsonAsync("/promote", new { experimentId = "exp-001", name = "gate", force = true });
        forced.StatusCode.Should().Be(HttpStatusCode.OK);
    }

    [Fact]
    public async Task PromoteEndpoint_PassesAModelThatRanksButSitsOnOneClass_WithAQualityWarning()
    {
        // Ranks well (AUC 0.968) but answers one class at its default threshold: not refused on a
        // ranking metric, and the response says what its predicted labels are worth.
        var store = _factory.Services.GetRequiredService<MLoop.CLI.Infrastructure.FileSystem.IExperimentStore>();
        var path = store.GetExperimentPath("ranks", "exp-001");
        Directory.CreateDirectory(path);
        await File.WriteAllTextAsync(Path.Combine(path, "model.zip"), "model");
        await store.SaveAsync("ranks", new MLoop.CLI.Infrastructure.FileSystem.ExperimentData
        {
            ModelName = "ranks",
            ExperimentId = "exp-001",
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "binary-classification",
            Config = new MLoop.CLI.Infrastructure.FileSystem.ExperimentConfig
            {
                DataFile = "train.csv",
                LabelColumn = "y",
                Metric = "auc",
                TimeLimitSeconds = 60,
                TestSplit = 0.2,
            },
            Metrics = new Dictionary<string, double> { ["accuracy"] = 0.969, ["f1_score"] = 0, ["negative_recall"] = 1, ["auc"] = 0.968 },
        }, CancellationToken.None);

        var response = await _client.PostAsJsonAsync("/promote", new { experimentId = "exp-001", name = "ranks" });

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        (await response.Content.ReadAsStringAsync()).Should().Contain("\"qualityWarning\":\"it ranks the classes (auc 0.9680)");
    }

    [Fact]
    public async Task PromoteEndpoint_SaysWhenTheModelDoesNotBeatTheOneItReplaces_AndStillPromotes()
    {
        // Training keeps a model that does not beat production in staging and names the metric; an explicit promote used to
        // make the same comparison silently. The response carries the reason (the field is omitted when the candidate is better, as `qualityWarning` is).
        var store = _factory.Services.GetRequiredService<MLoop.CLI.Infrastructure.FileSystem.IExperimentStore>();
        async Task SaveAsync(string id, Dictionary<string, double> metrics)
        {
            var path = store.GetExperimentPath("beat", id);
            Directory.CreateDirectory(path);
            await File.WriteAllTextAsync(Path.Combine(path, "model.zip"), "model");
            await store.SaveAsync("beat", new MLoop.CLI.Infrastructure.FileSystem.ExperimentData
            {
                ModelName = "beat",
                ExperimentId = id,
                Timestamp = DateTime.UtcNow,
                Status = "Completed",
                Task = "binary-classification",
                Config = new MLoop.CLI.Infrastructure.FileSystem.ExperimentConfig
                {
                    DataFile = "train.csv",
                    LabelColumn = "y",
                    Metric = "f1_score",
                    TimeLimitSeconds = 60,
                    TestSplit = 0.2,
                },
                Metrics = metrics,
            }, CancellationToken.None);
        }

        await SaveAsync("exp-001", new() { ["accuracy"] = 0.91, ["f1_score"] = 0.88, ["negative_recall"] = 0.94, ["auc"] = 0.95 });
        await SaveAsync("exp-002", new() { ["accuracy"] = 0.575, ["f1_score"] = 0.61, ["negative_recall"] = 0.5, ["auc"] = 0.57 });
        await SaveAsync("exp-003", new() { ["accuracy"] = 0.95, ["f1_score"] = 0.92, ["negative_recall"] = 0.96, ["auc"] = 0.97 });

        var first = await _client.PostAsJsonAsync("/promote", new { experimentId = "exp-001", name = "beat" });
        first.StatusCode.Should().Be(HttpStatusCode.OK);
        (await first.Content.ReadAsStringAsync()).Should().NotContain("notBetterThanProduction");   // nothing to compare with; a null field is omitted

        var weaker = await _client.PostAsJsonAsync("/promote", new { experimentId = "exp-002", name = "beat" });
        weaker.StatusCode.Should().Be(HttpStatusCode.OK);   // the explicit act stands
        (await weaker.Content.ReadAsStringAsync()).Should()
            .Contain("\"notBetterThanProduction\":\"it does not beat production (exp-001) on f1_score: 0.61 vs 0.88");

        var stronger = await _client.PostAsJsonAsync("/promote", new { experimentId = "exp-003", name = "beat" });
        stronger.StatusCode.Should().Be(HttpStatusCode.OK);
        (await stronger.Content.ReadAsStringAsync()).Should().NotContain("notBetterThanProduction");
    }

    [Fact]
    public async Task CompareEndpoint_DoesNotRecommendPromotingAModelPromoteWouldRefuse()
    {
        // On accuracy the model answering one class for every row outranks the one that learned; `mloop compare` holds it
        // back with the gate's reason, and `GET /compare` said "Promote" for a model `POST /promote` then refused.
        var store = _factory.Services.GetRequiredService<MLoop.CLI.Infrastructure.FileSystem.IExperimentStore>();
        async Task SaveAsync(string id, Dictionary<string, double> metrics)
        {
            var path = store.GetExperimentPath("cmp", id);
            Directory.CreateDirectory(path);
            await File.WriteAllTextAsync(Path.Combine(path, "model.zip"), "model");
            await store.SaveAsync("cmp", new MLoop.CLI.Infrastructure.FileSystem.ExperimentData
            {
                ModelName = "cmp",
                ExperimentId = id,
                Timestamp = DateTime.UtcNow,
                Status = "Completed",
                Task = "binary-classification",
                Config = new MLoop.CLI.Infrastructure.FileSystem.ExperimentConfig
                {
                    DataFile = "train.csv",
                    LabelColumn = "y",
                    Metric = "accuracy",
                    TimeLimitSeconds = 60,
                    TestSplit = 0.2,
                },
                Metrics = metrics,
            }, CancellationToken.None);
        }

        await SaveAsync("exp-001", new() { ["accuracy"] = 0.91, ["f1_score"] = 0.88, ["negative_recall"] = 0.94, ["auc"] = 0.95 });
        await SaveAsync("exp-002", new() { ["accuracy"] = 0.993, ["f1_score"] = 0, ["negative_recall"] = 1, ["auc"] = 0.5 });

        var response = await _client.GetAsync("/compare?name=cmp&candidate=exp-002&baseline=exp-001");

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        var body = await response.Content.ReadAsStringAsync();
        body.Should().Contain("\"candidateIsBetter\":true");   // on the metric, as before
        body.Should().Contain("\"promotionRefusal\":\"it predicts only one class");
        body.Should().Contain("Do not promote exp-002");
        body.Should().NotContain("\"recommendation\":\"Promote");

        // A candidate the gate accepts keeps the plain recommendation and no refusal.
        await SaveAsync("exp-003", new() { ["accuracy"] = 0.95, ["f1_score"] = 0.92, ["negative_recall"] = 0.96, ["auc"] = 0.97 });
        var clean = await _client.GetAsync("/compare?name=cmp&candidate=exp-003&baseline=exp-001");
        var cleanBody = await clean.Content.ReadAsStringAsync();
        cleanBody.Should().Contain("\"candidateIsBetter\":true").And.Contain("\"recommendation\":\"Promote exp-003");
        cleanBody.Should().NotContain("promotionRefusal\":\"");
    }

    [Fact]
    public async Task RollbackEndpoint_ReturnsProductionToWhatItReplaced()
    {
        var store = _factory.Services.GetRequiredService<MLoop.CLI.Infrastructure.FileSystem.IExperimentStore>();
        foreach (var id in new[] { "exp-001", "exp-002" })
        {
            var path = store.GetExperimentPath("rb", id);
            Directory.CreateDirectory(path);
            await File.WriteAllTextAsync(Path.Combine(path, "model.zip"), "model");
            await store.SaveAsync("rb", new MLoop.CLI.Infrastructure.FileSystem.ExperimentData
            {
                ModelName = "rb",
                ExperimentId = id,
                Timestamp = DateTime.UtcNow,
                Status = "Completed",
                Task = "binary-classification",
                Config = new MLoop.CLI.Infrastructure.FileSystem.ExperimentConfig
                {
                    DataFile = "train.csv",
                    LabelColumn = "y",
                    Metric = "auc",
                    TimeLimitSeconds = 60,
                    TestSplit = 0.2,
                },
                Metrics = new Dictionary<string, double> { ["accuracy"] = 0.9, ["f1_score"] = 0.88, ["negative_recall"] = 0.9, ["auc"] = 0.95 },
            }, CancellationToken.None);
            (await _client.PostAsJsonAsync("/promote", new { experimentId = id, name = "rb" })).StatusCode.Should().Be(HttpStatusCode.OK);
        }

        var response = await _client.PostAsJsonAsync("/rollback", new { name = "rb" });

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        (await response.Content.ReadAsStringAsync()).Should().Contain("\"experimentId\":\"exp-001\"");

        var refused = await _client.PostAsJsonAsync("/rollback", new { name = "rb", to = "exp-009" });
        refused.StatusCode.Should().Be(HttpStatusCode.Conflict);

        // Every change is in the history, with how it happened and what the gate said.
        var history = System.Text.Json.JsonDocument.Parse(await _client.GetStringAsync("/promotions?name=rb")).RootElement
            .GetProperty("promotions").EnumerateArray().ToList();
        history.Select(p => p.GetProperty("action").GetString()).Should().Equal("promote", "promote", "rollback");
        history.Select(p => p.GetProperty("gate").GetString()).Should().Equal("passed", "passed", "not-applied");
        history[2].GetProperty("previousExperimentId").GetString().Should().Be("exp-002");
    }
}
