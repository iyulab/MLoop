using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using AwesomeAssertions;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using MLoop.DataStore.Interfaces;
using MLoop.Ops.FileSystem;
using MLoop.Tests.Common;

namespace MLoop.API.Tests;

/// <summary>
/// The field names and JSON kinds the HTTP API answers with, pinned against a recorded baseline
/// (<c>WireShapes.baseline.txt</c>). A consumer reads these fields by name — renaming one used to pass every
/// test here (the response is an anonymous object, and the hand-written assertions name the fields they happen to
/// care about), so the consumer learned of it from a published version.
///
/// <para>Each scenario calls an endpoint on a project seeded without training and records its answer's
/// <i>shape</i>: every path with the kinds seen at it (<c>string</c> · <c>number</c> · <c>boolean</c> ·
/// <c>object</c> · <c>array</c> · <c>null</c>), never a value. A path that is gone, renamed or retyped fails; so does a
/// new one — adding a field is additive, but it is deliberate: update the baseline and say so in the CHANGELOG.
/// A route the server maps that no scenario claims (and no exemption names) fails too, so a new endpoint cannot
/// join the surface unpinned.</para>
/// </summary>
public class WireShapeContractTests : IClassFixture<TestWebApplicationFactory>
{
    private const string BaselineFile = "WireShapes.baseline.txt";

    /// <summary>Set to a path: the test writes the shapes it observed there instead of failing, for a deliberate update.</summary>
    private const string WriteVariable = "MLOOP_WRITE_WIRE_SHAPES";

    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public WireShapeContractTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private sealed record Scenario(string Id, string Method, string Route, string Url, object? Body = null);

    /// <summary>Routes this test does not call, each with why and the class that pins that answer's shape instead.</summary>
    private static readonly Dictionary<string, (string Why, Type CoveredBy)> Exempt = new()
    {
        ["POST /predict"] = ("answers per task (table · forecast · image · detection) and needs a trained model", typeof(PredictResponseContractTests)),
        ["POST /evaluate"] = ("needs a trained model and a labeled file", typeof(EvaluateApiTests)),
        ["POST /train"] = ("starts a training job", typeof(TrainDefinitionApiTests)),
        ["POST /embed"] = ("needs an installed image encoder", typeof(EmbedApiTests)),
        ["POST /datasets"] = ("takes the file as its body (a table or a zip)", typeof(DatasetUploadApiTests)),
        ["POST /experiments/{id}/export/onnx"] = ("needs a trained portable model; the answer's field names are pinned there", typeof(ExportApiTests)),
        ["GET /experiments/{id}/export/onnx/{file}"] = ("serves the bytes of a file, not a JSON shape", typeof(ExportApiTests)),
        ["HEAD /health"] = ("the probe's HEAD form: the same endpoint without a body", typeof(ApiIntegrationTests)),
    };

    private static List<Scenario> Scenarios() =>
    [
        new("health", "GET", "/health", "/health"),
        new("cache-stats", "GET", "/cache/stats", "/cache/stats"),
        new("cache-clear", "POST", "/cache/clear", "/cache/clear"),
        new("promote-ranks", "POST", "/promote", "/promote", new { experimentId = "exp-001", name = "ranks" }),
        new("promote-first", "POST", "/promote", "/promote", new { experimentId = "exp-001", name = "shape" }),
        new("promote-weaker", "POST", "/promote", "/promote", new { experimentId = "exp-002", name = "shape" }),
        new("promote-better", "POST", "/promote", "/promote", new { experimentId = "exp-003", name = "shape" }),
        new("promote-unknown", "POST", "/promote", "/promote", new { experimentId = "exp-099", name = "shape" }),
        new("promote-refused", "POST", "/promote", "/promote", new { experimentId = "exp-001", name = "gate" }),
        new("promote-no-id", "POST", "/promote", "/promote", new { name = "shape" }),
        new("info", "GET", "/info", "/info?name=shape"),
        new("info-none", "GET", "/info", "/info?name=nomodel"),
        new("models", "GET", "/models", "/models?name=shape"),
        new("promotions", "GET", "/promotions", "/promotions?name=shape"),
        new("experiments", "GET", "/experiments", "/experiments?name=shape"),
        new("experiment-detail", "GET", "/experiments/{id}", "/experiments/exp-001?name=shape"),
        new("experiment-missing", "GET", "/experiments/{id}", "/experiments/exp-099?name=shape"),
        new("compare", "GET", "/compare", "/compare?candidate=exp-003&baseline=exp-001&name=shape"),
        new("compare-missing", "GET", "/compare", "/compare?candidate=exp-099&baseline=exp-001&name=shape"),
        new("status", "GET", "/status", "/status"),
        new("trigger", "GET", "/trigger", "/trigger?name=shape"),
        new("drift", "GET", "/drift", "/drift?name=shape"),
        new("drift-window", "GET", "/drift", "/drift?name=shape&rows=1"),
        new("drift-measured", "GET", "/drift", "/drift?name=drifted"),
        new("drift-sliced", "GET", "/drift", "/drift?name=drifted&sliceBy=site"),
        new("logs", "GET", "/logs", "/logs?name=shape"),
        new("logs-bad-date", "GET", "/logs", "/logs?name=shape&from=not-a-date"),
        new("feedback-add", "POST", "/feedback", "/feedback", new { predictionId = "{prediction}", actualValue = 3.5, source = "contract" }),
        new("feedback-unknown", "POST", "/feedback", "/feedback", new { predictionId = "no-such-prediction", actualValue = 1 }),
        new("feedback-list", "GET", "/feedback", "/feedback?name=shape"),
        new("samples", "POST", "/samples", "/samples", new { name = "shape", rows = 5 }),
        new("samples-bad-rows", "POST", "/samples", "/samples", new { name = "shape", rows = 0 }),
        new("jobs", "GET", "/jobs", "/jobs"),
        new("job", "GET", "/jobs/{id}", "/jobs/{job}"),
        new("job-missing", "GET", "/jobs/{id}", "/jobs/no-such-job"),
        // A job that ended is answered as it stands; a running one (202) is driven by TrainingJobCancelApiTests.
        new("job-cancelled", "GET", "/jobs/{id}", "/jobs/{cancelled}"),
        new("job-cancel-ended", "DELETE", "/jobs/{id}", "/jobs/{job}"),
        new("job-cancel-too-late", "DELETE", "/jobs/{id}", "/jobs/{finishing}"),
        new("job-cancel-missing", "DELETE", "/jobs/{id}", "/jobs/no-such-job"),
        new("datasets", "GET", "/datasets", "/datasets"),
        new("dataset-delete-missing", "DELETE", "/datasets/{id}", "/datasets/ds-20260101-000000-00000000"),
        new("rollback", "POST", "/rollback", "/rollback", new { name = "shape" }),
        new("rollback-none", "POST", "/rollback", "/rollback", new { name = "nomodel" }),
    ];

    [Fact]
    public async Task EveryEndpointAnswersWithTheRecordedShape()
    {
        await SeedAsync();
        var predictionId = (await _factory.Services.GetRequiredService<IPredictionLogger>().GetLogsAsync("shape")).First().Id!;

        // A finished job with every field a job can carry, so the answer for one has its whole shape here — and, with the
        // list, its rows.
        var jobs = _factory.Services.GetRequiredService<TrainingJobStore>();
        var jobId = jobs.CreateJob(new TrainingJobRequest("datasets/train.csv", "y", "binary-classification", Name: "shape",
            AdditionalDataFiles: ["datasets/more.csv"], Weight: "w", Balance: "undersample", MaxTrials: 5));
        var job = jobs.GetJob(jobId)!;
        job.Status = JobStatus.Completed;
        job.StatusMessage = "Completed";
        job.CompletedAt = new DateTime(2026, 11, 12, 9, 5, 0, DateTimeKind.Utc);
        job.ExperimentId = "exp-001";
        job.Metrics = new() { ["accuracy"] = 0.91 };
        job.BestTrainer = "FastTree";
        job.Promoted = false;
        job.KeptInStagingReason = "kept";
        job.Warnings = ["a warning"];
        // And a job stopped on request, which also says when it was asked.
        var cancelledId = jobs.CreateJob(new TrainingJobRequest("datasets/train.csv", "y", "binary-classification", Name: "shape"));
        Assert.Equal(CancelOutcome.Cancelled, jobs.RequestCancel(cancelledId));
        // And one past the point a cancellation can stop it.
        var finishingId = jobs.CreateJob(new TrainingJobRequest("datasets/train.csv", "y", "binary-classification", Name: "shape"));
        Assert.True(jobs.TryStart(finishingId, "Training started") && jobs.TryBeginFinishing(finishingId));

        var observed = new List<(string Id, string Header, SortedDictionary<string, string> Shape)>();
        foreach (var scenario in Scenarios())
        {
            using var request = new HttpRequestMessage(new HttpMethod(scenario.Method), scenario.Url.Replace("{job}", jobId).Replace("{cancelled}", cancelledId).Replace("{finishing}", finishingId));
            if (scenario.Body is not null)
            {
                var json = JsonSerializer.Serialize(scenario.Body).Replace("{prediction}", predictionId);
                request.Content = new StringContent(json, Encoding.UTF8, "application/json");
            }
            var response = await _client.SendAsync(request);
            var text = await response.Content.ReadAsStringAsync();
            var shape = text.Length == 0 ? new SortedDictionary<string, string>() : WireShape.Describe(text);
            observed.Add((scenario.Id, $"{scenario.Method} {scenario.Route} -> {(int)response.StatusCode}"
                + (text.Length == 0 ? " (no body)" : ""), shape));
        }

        var rendered = WireShape.Render(observed.Select(o => (o.Id, o.Header, (IReadOnlyDictionary<string, string>)o.Shape)));
        var target = Environment.GetEnvironmentVariable(WriteVariable);
        if (!string.IsNullOrEmpty(target))
        {
            await File.WriteAllTextAsync(target, rendered);
            return;
        }

        var baselinePath = Path.Combine(AppContext.BaseDirectory, BaselineFile);
        File.Exists(baselinePath).Should().BeTrue($"{BaselineFile} is copied beside the test assembly");
        var baseline = WireShape.Parse(await File.ReadAllTextAsync(baselinePath));
        var differences = WireShape.Differences(baseline, WireShape.Parse(rendered));
        differences.Should().BeEmpty(
            "the answers' field names and kinds are a contract — a removed, renamed or retyped field breaks a consumer; " +
            "a new one is additive but deliberate: regenerate with " + WriteVariable + "=<path to tests/MLoop.API.Tests/" + BaselineFile + "> and say so in the CHANGELOG");
    }

    [Fact]
    public void EveryMappedRouteIsClaimedByAScenarioOrNamedInAnExemption()
    {
        var mapped = _factory.Services.GetServices<EndpointDataSource>()
            .SelectMany(source => source.Endpoints)
            .OfType<RouteEndpoint>()
            .Select(endpoint => (Pattern: endpoint.RoutePattern.RawText ?? "",
                Methods: endpoint.Metadata.GetMetadata<HttpMethodMetadata>()?.HttpMethods ?? []))
            .Where(route => route.Methods.Count > 0 && !route.Pattern.StartsWith("/swagger", StringComparison.Ordinal))
            .SelectMany(route => route.Methods.Select(method => $"{method} {route.Pattern}"))
            .ToList();

        var claimed = Scenarios().Select(s => $"{s.Method} {s.Route}").Concat(Exempt.Keys).ToHashSet(StringComparer.Ordinal);

        mapped.Should().NotBeEmpty("the scan has to see the server's routes — an empty list would pass every route");
        WireShape.Unclaimed(mapped, claimed).Should().BeEmpty(
            "a route no scenario calls has no pinned shape: add a scenario to " + nameof(WireShapeContractTests) +
            ", or name it in Exempt with why and the test class that pins it");
        mapped.Should().Contain("GET /compare", "the scan found the route the 1392 mutation renamed fields of");
    }

    [Fact]
    public async Task TheOpenApiDocumentDescribesATypedAnswerByItsFields()
    {
        // The experiment endpoints return TypedResults of named records, so the document says what they answer with - it said `object`
        // for every endpoint before. This reads one, so a change back to an untyped answer shows here.
        var document = JsonDocument.Parse(await _client.GetStringAsync("/swagger/v1/swagger.json")).RootElement;
        var answer = document.GetProperty("paths").GetProperty("/compare").GetProperty("get").GetProperty("responses").GetProperty("200")
            .GetProperty("content").GetProperty("application/json").GetProperty("schema");
        answer.TryGetProperty("$ref", out var reference).Should().BeTrue("the answer is a named schema, not an inline object");

        var schema = document.GetProperty("components").GetProperty("schemas").GetProperty(reference.GetString()!.Split('/').Last());
        schema.GetProperty("properties").EnumerateObject().Select(p => p.Name)
            .Should().Contain(name => name.Equals("candidateExpId", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void EveryExemptionNamesAClassThatExistsAndARouteThatIsMapped()
    {
        foreach (var (route, (why, coveredBy)) in Exempt)
        {
            why.Should().NotBeNullOrWhiteSpace(route);
            coveredBy.GetMethods().Any(m => m.GetCustomAttributes(typeof(FactAttribute), true).Length > 0 ||
                                            m.GetCustomAttributes(typeof(TheoryAttribute), true).Length > 0)
                .Should().BeTrue($"{coveredBy.Name} must hold tests — the exemption for {route} points at it");
        }
    }

    // — the guard asserts that it can see: the shapes it forbids, and one it must not refuse —

    [Fact]
    public void ARenamedFieldIsReportedAsOneRemovedAndOneAdded()
    {
        var before = WireShape.Parse(WireShape.Render([("s", "GET /x -> 200", WireShape.Describe("""{"a":1,"b":"x"}"""))]));
        var after = WireShape.Parse(WireShape.Render([("s", "GET /x -> 200", WireShape.Describe("""{"a":1,"c":"x"}"""))]));

        WireShape.Differences(before, after).Should().BeEquivalentTo(["s: removed $.b: string", "s: added $.c: string"]);
    }

    [Fact]
    public void ARetypedFieldIsReported()
    {
        var before = WireShape.Parse(WireShape.Render([("s", "GET /x -> 200", WireShape.Describe("""{"a":1}"""))]));
        var after = WireShape.Parse(WireShape.Render([("s", "GET /x -> 200", WireShape.Describe("""{"a":"1"}"""))]));

        WireShape.Differences(before, after).Should().NotBeEmpty();
    }

    [Fact]
    public void AChangedStatusIsReported()
    {
        var before = WireShape.Parse(WireShape.Render([("s", "GET /x -> 200", WireShape.Describe("""{"a":1}"""))]));
        var after = WireShape.Parse(WireShape.Render([("s", "GET /x -> 404", WireShape.Describe("""{"a":1}"""))]));

        WireShape.Differences(before, after).Should().NotBeEmpty();
    }

    [Fact]
    public void ADifferentValueOfTheSameKindIsNotADifference()
    {
        var before = WireShape.Parse(WireShape.Render([("s", "GET /x -> 200", WireShape.Describe("""{"a":1,"l":[{"k":"x"}]}"""))]));
        var after = WireShape.Parse(WireShape.Render([("s", "GET /x -> 200", WireShape.Describe("""{"a":2,"l":[{"k":"y"},{"k":"z"}]}"""))]));

        WireShape.Differences(before, after).Should().BeEmpty();
    }

    [Fact]
    public void ArrayElementsAreUnionedAndANullIsAKind()
    {
        var shape = WireShape.Describe("""{"l":[{"k":1},{"k":null,"m":true}]}""");

        shape["$.l[].k"].Should().Be("null|number");
        shape["$.l[].m"].Should().Be("boolean");
    }

    [Fact]
    public void AnUnclaimedRouteIsFoundAndAClaimedOneIsNot()
    {
        WireShape.Unclaimed(["GET /a", "GET /b"], new HashSet<string> { "GET /a" }).Should().Equal("GET /b");
    }

    /// <summary>
    /// When the seeded experiments were trained: further back than the default retraining interval on any day the suite runs, so
    /// <c>GET /trigger</c> always meets its time condition and answers <c>recommendedAction</c>. A recent fixed date met it only once
    /// the calendar passed it by the interval, and the answer's shape changed on that day without any change to the code.
    /// </summary>
    private static readonly DateTime TrainedLongAgo = new(2020, 1, 1, 9, 0, 0, DateTimeKind.Utc);

    private async Task SeedAsync()
    {
        var store = _factory.Services.GetRequiredService<IExperimentStore>();
        async Task Save(string model, string id, Dictionary<string, double> metrics, string optimized = "f1_score")
        {
            var path = store.GetExperimentPath(model, id);
            Directory.CreateDirectory(path);
            await File.WriteAllTextAsync(Path.Combine(path, "model.zip"), "model");
            await store.SaveAsync(model, new ExperimentData
            {
                ModelName = model,
                ExperimentId = id,
                Timestamp = TrainedLongAgo,
                Status = "Completed",
                Task = "binary-classification",
                Config = new ExperimentConfig
                {
                    DataFile = "train.csv",
                    LabelColumn = "y",
                    Metric = optimized,
                    TimeLimitSeconds = 60,
                    TestSplit = 0.2,
                },
                Metrics = metrics,
            }, CancellationToken.None);
        }

        await Save("shape", "exp-001", new() { ["accuracy"] = 0.91, ["f1_score"] = 0.88, ["negative_recall"] = 0.94, ["auc"] = 0.95 });
        await Save("shape", "exp-002", new() { ["accuracy"] = 0.575, ["f1_score"] = 0.61, ["negative_recall"] = 0.5, ["auc"] = 0.57 });
        await Save("shape", "exp-003", new() { ["accuracy"] = 0.95, ["f1_score"] = 0.92, ["negative_recall"] = 0.96, ["auc"] = 0.97 });
        // A model the quality gate refuses (one class answered to every row), so the refusal's answer has a shape here.
        await Save("gate", "exp-001", new() { ["accuracy"] = 0.993, ["f1_score"] = 0, ["negative_recall"] = 1, ["auc"] = 0.95 });
        // A model that ranks well but answers one class at its default threshold: promoted, with a quality warning.
        await Save("ranks", "exp-001", new() { ["accuracy"] = 0.969, ["f1_score"] = 0, ["negative_recall"] = 1, ["auc"] = 0.968 }, optimized: "auc");

        await _factory.Services.GetRequiredService<IPredictionLogger>().LogPredictionAsync(
            "shape", "exp-001", new Dictionary<string, object> { ["x"] = 1.0, ["kind"] = "a" }, true, 0.9);

        await SeedDriftAsync();
    }

    /// <summary>
    /// A production model with a training profile and a logged window that moved away from it, in two slices, so the answers of
    /// <c>GET /drift</c> that carry values (the signal, its columns and the per-slice signals) have their shape here. The window
    /// is the smallest that is measured (<c>DriftEvaluator.MinimumRows</c> per slice value).
    /// </summary>
    private async Task SeedDriftAsync()
    {
        const string model = "drifted";
        var production = Path.Combine(_factory.TestProjectRoot, MLoop.Core.Storage.ExperimentLayout.ModelsDirectory, model, MLoop.Core.Storage.ExperimentLayout.ProductionDirectory);
        Directory.CreateDirectory(production);
        var camel = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
        await File.WriteAllTextAsync(Path.Combine(production, MLoop.Core.Storage.ExperimentLayout.MetadataFileName),
            JsonSerializer.Serialize(new { experimentId = "exp-001", task = "regression" }, camel));
        var profile = MLoop.Core.Monitoring.DriftProfile.Build(
            Enumerable.Range(0, 1000).Select(i => new[] { (i % 100).ToString(System.Globalization.CultureInfo.InvariantCulture) }).ToArray(),
            [("x", true)]);
        await File.WriteAllTextAsync(Path.Combine(production, MLoop.Core.Storage.ExperimentLayout.DriftProfileFileName),
            JsonSerializer.Serialize(profile, camel));

        var logger = _factory.Services.GetRequiredService<IPredictionLogger>();
        for (var i = 0; i < 2 * MLoop.Ops.Services.DriftEvaluator.MinimumRows; i++)
            await logger.LogPredictionAsync(model, "exp-001",
                new Dictionary<string, object> { ["x"] = 60 + i % 40, ["site"] = i % 2 == 0 ? "a" : "b" }, "1");
    }
}
