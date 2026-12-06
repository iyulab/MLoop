using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using AwesomeAssertions;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.API;
using MLoop.API.Caching;

namespace MLoop.API.Tests;

public class ApiIntegrationTests : IClassFixture<TestWebApplicationFactory>
{
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public ApiIntegrationTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    [Fact]
    public async Task CacheStatsEndpoint_InitiallyEmpty()
    {
        // A server of its own: the class fixture is shared, and the warm-path test below counts hits
        // on it — "initially" held only while the runner happened to order this test first.
        using var factory = new TestWebApplicationFactory();
        using var client = factory.CreateClient();

        var response = await client.GetAsync("/cache/stats");

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        var content = await response.Content.ReadAsStringAsync();
        var stats = JsonSerializer.Deserialize<JsonElement>(content);

        stats.GetProperty("cachedCount").GetInt32().Should().Be(0);
        stats.GetProperty("totalHits").GetInt64().Should().Be(0);
        stats.GetProperty("totalMisses").GetInt64().Should().Be(0);
        stats.GetProperty("maxCachedModels").GetInt32().Should().BeGreaterThan(0);
    }

    [Fact]
    public async Task CacheClearEndpoint_ReturnsNoContent()
    {
        var response = await _client.PostAsync("/cache/clear", content: null);
        response.StatusCode.Should().Be(HttpStatusCode.NoContent);
    }

    [Fact]
    public async Task CacheStatsEndpoint_ReflectsDirectCacheUsage_WarmPath()
    {
        // Train + save a tiny model so we can exercise the shared IModelCache singleton
        // that the /predict endpoint and /cache/stats endpoint both resolve.
        var ml = new MLContext(seed: 42);
        var data = ml.Data.LoadFromEnumerable(new[]
        {
            new Row { X = 1f, Y = 2f }, new Row { X = 2f, Y = 4f },
            new Row { X = 3f, Y = 6f }, new Row { X = 4f, Y = 8f },
            new Row { X = 5f, Y = 10f }
        });
        var pipe = ml.Transforms.Concatenate("Features", "X")
            .Append(ml.Regression.Trainers.SingleThreadSdca(labelColumnName: "Y"));
        var model = pipe.Fit(data);
        var tmpPath = Path.Combine(Path.GetTempPath(), $"warm-test-{Guid.NewGuid():N}.zip");
        try
        {
            ml.Model.Save(model, data.Schema, tmpPath);

            await _client.PostAsync("/cache/clear", content: null);

            var cache = _factory.Services.GetRequiredService<IModelCache>();
            var t1 = cache.GetOrLoad(tmpPath);
            var t2 = cache.GetOrLoad(tmpPath);
            t1.Should().BeSameAs(t2, "second GetOrLoad must return the cached ITransformer (warm path)");

            var response = await _client.GetAsync("/cache/stats");
            response.StatusCode.Should().Be(HttpStatusCode.OK);
            var stats = JsonSerializer.Deserialize<JsonElement>(await response.Content.ReadAsStringAsync());

            stats.GetProperty("cachedCount").GetInt32().Should().Be(1);
            stats.GetProperty("totalMisses").GetInt64().Should().Be(1);
            stats.GetProperty("totalHits").GetInt64().Should().BeGreaterThanOrEqualTo(2);
        }
        finally
        {
            try { File.Delete(tmpPath); } catch { }
        }
    }

    private sealed class Row
    {
        public float X { get; set; }
        public float Y { get; set; }
    }

    [Fact]
    public async Task CacheStatsEndpoint_ReflectsClearOperation()
    {
        // Clear has no direct side effect when cache is empty, but the endpoint must still
        // report totalEvictions accurately relative to cached count before/after.
        await _client.PostAsync("/cache/clear", content: null);

        var response = await _client.GetAsync("/cache/stats");
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        var stats = JsonSerializer.Deserialize<JsonElement>(content);
        stats.GetProperty("cachedCount").GetInt32().Should().Be(0);
        stats.GetProperty("models").GetArrayLength().Should().Be(0);
    }

    [Fact]
    public async Task HealthEndpoint_ReturnsHealthy()
    {
        // Act
        var response = await _client.GetAsync("/health");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        content.Should().Contain("healthy");
        content.Should().Contain("timestamp");
        content.Should().Contain("version");
    }

    [Fact]
    public async Task HealthEndpoint_AnswersHead_BecauseThatIsWhatProbesSend()
    {
        // A container HEALTHCHECK using `wget --spider`, and most load balancers, probe with HEAD.
        // A GET-only route answers those 405 while the service is perfectly healthy, which reads to
        // the orchestrator as a dead container. Measured: a generated compose deployment sat
        // `unhealthy` indefinitely against this endpoint returning 200 to every GET.
        using var request = new HttpRequestMessage(HttpMethod.Head, "/health");

        var response = await _client.SendAsync(request);

        response.StatusCode.Should().Be(HttpStatusCode.OK);
    }

    [Fact]
    public async Task InfoEndpoint_WithNoProductionModel_ReturnsNotFound()
    {
        // Act
        var response = await _client.GetAsync("/info");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.NotFound);

        var content = await response.Content.ReadAsStringAsync();
        content.Should().Contain("No production model found");
    }

    [Fact]
    public async Task ModelsEndpoint_ReturnsEmptyListInitially()
    {
        // Act
        var response = await _client.GetAsync("/models");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        var result = JsonSerializer.Deserialize<JsonElement>(content);

        result.GetProperty("count").GetInt32().Should().Be(0);
    }

    [Fact]
    public async Task PredictEndpoint_WithNoModel_ReturnsNotFound()
    {
        // Arrange
        var prediction = new
        {
            feature1 = 1.0,
            feature2 = 2.0
        };

        // Act
        var response = await _client.PostAsJsonAsync("/predict", prediction);

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task PredictEndpoint_WithBatchInput_AcceptsArray()
    {
        // Arrange
        var predictions = new[]
        {
            new { feature1 = 1.0, feature2 = 2.0 },
            new { feature1 = 3.0, feature2 = 4.0 }
        };

        // Act
        var response = await _client.PostAsJsonAsync("/predict", predictions);

        // Assert
        // Should return 404 since no model exists, but validates batch input handling
        response.StatusCode.Should().Be(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task SwaggerEndpoint_ReturnsSwaggerDocument()
    {
        // Act
        var response = await _client.GetAsync("/swagger/v1/swagger.json");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        content.Should().Contain("MLoop MLOps API");
        content.Should().Contain("/health");
        content.Should().Contain("/predict");
    }

    [Fact]
    public async Task SwaggerUIEndpoint_ReturnsHtml()
    {
        // Act — where the serve banner and the guide say the UI is
        var response = await _client.GetAsync("/swagger");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);
        response.Content.Headers.ContentType?.MediaType.Should().Be("text/html");
    }

    [Fact]
    public async Task CorsHeaders_ArePresent()
    {
        // Arrange
        var request = new HttpRequestMessage(HttpMethod.Options, "/health");
        request.Headers.Add("Origin", "http://localhost:3000");
        request.Headers.Add("Access-Control-Request-Method", "GET");

        // Act
        var response = await _client.SendAsync(request);

        // Assert
        response.Headers.Should().ContainKey("Access-Control-Allow-Origin");
    }

    [Fact]
    public async Task HealthEndpoint_ReturnsValidJsonStructure()
    {
        // Act
        var response = await _client.GetAsync("/health");
        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        // Assert
        json.GetProperty("status").GetString().Should().Be("healthy");
        json.TryGetProperty("timestamp", out _).Should().BeTrue();
        json.TryGetProperty("version", out _).Should().BeTrue();
    }

    [Fact]
    public async Task InfoEndpoint_WithNameParam_ReturnsNotFoundForMissingModel()
    {
        // Act
        var response = await _client.GetAsync("/info?name=nonexistent-model");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.NotFound);

        var content = await response.Content.ReadAsStringAsync();
        content.Should().Contain("nonexistent-model");
    }

    [Fact]
    public async Task ModelsEndpoint_WithNameFilter_ReturnsFilteredResult()
    {
        // Act
        var response = await _client.GetAsync("/models?name=nonexistent");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        json.GetProperty("count").GetInt32().Should().Be(0);
        json.GetProperty("filter").GetString().Should().Be("nonexistent");
    }

    [Fact]
    public async Task ModelsEndpoint_ReturnsValidJsonStructure()
    {
        // Act
        var response = await _client.GetAsync("/models");
        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        // Assert
        json.TryGetProperty("count", out _).Should().BeTrue();
        json.TryGetProperty("models", out var models).Should().BeTrue();
        models.ValueKind.Should().Be(JsonValueKind.Array);
    }

    [Fact]
    public async Task PredictEndpoint_WithNameParam_ReturnsNotFoundForMissingModel()
    {
        // Arrange
        var input = new { feature1 = 1.0 };

        // Act
        var response = await _client.PostAsJsonAsync("/predict?name=missing-model", input);

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task SwaggerEndpoint_ContainsAllEndpoints()
    {
        // Act
        var response = await _client.GetAsync("/swagger/v1/swagger.json");
        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        // Assert
        var paths = json.GetProperty("paths");
        paths.TryGetProperty("/health", out _).Should().BeTrue();
        paths.TryGetProperty("/info", out _).Should().BeTrue();
        paths.TryGetProperty("/predict", out _).Should().BeTrue();
        paths.TryGetProperty("/models", out _).Should().BeTrue();
    }

    [Fact]
    public async Task HealthEndpoint_ResponseContentTypeIsJson()
    {
        // Act
        var response = await _client.GetAsync("/health");

        // Assert
        response.Content.Headers.ContentType?.MediaType.Should().Be("application/json");
    }

    [Fact]
    public async Task ExperimentsEndpoint_ReturnsEmptyListInitially()
    {
        // Act
        var response = await _client.GetAsync("/experiments");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        json.GetProperty("count").GetInt32().Should().Be(0);
        json.TryGetProperty("experiments", out var experiments).Should().BeTrue();
        experiments.ValueKind.Should().Be(JsonValueKind.Array);
    }

    [Fact]
    public async Task ExperimentsEndpoint_WithNameFilter_ReturnsFilteredResult()
    {
        // Act
        var response = await _client.GetAsync("/experiments?name=nonexistent");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        json.GetProperty("count").GetInt32().Should().Be(0);
        json.GetProperty("filter").GetString().Should().Be("nonexistent");
    }

    [Fact]
    public async Task ExperimentDetailEndpoint_WithMissingExperiment_ReturnsNotFound()
    {
        // Act
        var response = await _client.GetAsync("/experiments/exp-999");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.NotFound);

        var content = await response.Content.ReadAsStringAsync();
        content.Should().Contain("exp-999");
    }

    [Fact]
    public async Task SwaggerEndpoint_ContainsExperimentsEndpoints()
    {
        // Act
        var response = await _client.GetAsync("/swagger/v1/swagger.json");
        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        // Assert
        var paths = json.GetProperty("paths");
        paths.TryGetProperty("/experiments", out _).Should().BeTrue();
        paths.TryGetProperty("/experiments/{id}", out _).Should().BeTrue();
    }

    [Fact]
    public async Task StatusEndpoint_ReturnsProjectStatus()
    {
        // Act
        var response = await _client.GetAsync("/status");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        json.TryGetProperty("project", out _).Should().BeTrue();
        json.TryGetProperty("summary", out var summary).Should().BeTrue();
        summary.GetProperty("totalModels").GetInt32().Should().Be(0);
        summary.GetProperty("totalExperiments").GetInt32().Should().Be(0);
        json.TryGetProperty("dataFiles", out _).Should().BeTrue();
        json.TryGetProperty("models", out var models).Should().BeTrue();
        models.ValueKind.Should().Be(JsonValueKind.Array);
    }

    [Fact]
    public async Task PromoteEndpoint_WithMissingExperiment_ReturnsNotFound()
    {
        // Arrange
        var request = new { experimentId = "exp-999", name = "default" };

        // Act
        var response = await _client.PostAsJsonAsync("/promote", request);

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.NotFound);

        var content = await response.Content.ReadAsStringAsync();
        content.Should().Contain("exp-999");
    }

    [Fact]
    public async Task SwaggerEndpoint_ContainsAllNewEndpoints()
    {
        // Act
        var response = await _client.GetAsync("/swagger/v1/swagger.json");
        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        // Assert - all endpoints present
        var paths = json.GetProperty("paths");
        paths.TryGetProperty("/health", out _).Should().BeTrue();
        paths.TryGetProperty("/info", out _).Should().BeTrue();
        paths.TryGetProperty("/predict", out _).Should().BeTrue();
        paths.TryGetProperty("/models", out _).Should().BeTrue();
        paths.TryGetProperty("/experiments", out _).Should().BeTrue();
        paths.TryGetProperty("/experiments/{id}", out _).Should().BeTrue();
        paths.TryGetProperty("/status", out _).Should().BeTrue();
        paths.TryGetProperty("/promote", out _).Should().BeTrue();
        paths.TryGetProperty("/compare", out _).Should().BeTrue();
        paths.TryGetProperty("/evaluate", out _).Should().BeTrue();
    }

    [Fact]
    public async Task CompareEndpoint_WithMissingExperiments_ReturnsError()
    {
        // Act
        var response = await _client.GetAsync("/compare?candidate=exp-001&baseline=exp-002");

        // Assert - should fail because no experiments exist
        response.StatusCode.Should().BeOneOf(HttpStatusCode.NotFound, HttpStatusCode.InternalServerError);
    }

    [Fact]
    public async Task EvaluateEndpoint_WithNoProductionModel_ReturnsSkipped()
    {
        // Arrange
        var request = new { testDataPath = "/nonexistent/data.csv", name = "default" };

        // Act
        var response = await _client.PostAsJsonAsync("/evaluate", request);

        // Assert - no production model returns 200 with skipped status
        var statusCode = (int)response.StatusCode;
        statusCode.Should().Be(200);
        var content = await response.Content.ReadAsStringAsync();
        content.Should().Contain("skipped");
    }

    [Fact]
    public async Task LogsEndpoint_ReturnsEmptyListInitially()
    {
        // Act
        var response = await _client.GetAsync("/logs");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        json.GetProperty("count").GetInt32().Should().Be(0);
    }

    [Fact]
    public async Task FeedbackGetEndpoint_ReturnsEmptyListInitially()
    {
        // Act
        var response = await _client.GetAsync("/feedback?name=default");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        json.GetProperty("count").GetInt32().Should().Be(0);
    }

    [Fact]
    public async Task FeedbackPostEndpoint_WithNonexistentPrediction_ReturnsError()
    {
        // Arrange - prediction ID that doesn't exist in logs
        var request = new { predictionId = "nonexistent-pred", actualValue = "positive", source = "api-test" };

        // Act
        var response = await _client.PostAsJsonAsync("/feedback", request);

        // Assert - the prediction was never logged: the caller named something that is not there
        response.StatusCode.Should().Be(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task TriggerEndpoint_ReturnsEvaluation()
    {
        // Act
        var response = await _client.GetAsync("/trigger?name=default");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        json.GetProperty("modelName").GetString().Should().Be("default");
        json.TryGetProperty("shouldRetrain", out _).Should().BeTrue();
        json.TryGetProperty("conditions", out _).Should().BeTrue();
    }

    [Fact]
    public async Task TrainEndpoint_WithMissingDataFile_ReturnsBadRequest()
    {
        // Arrange
        var request = new
        {
            dataFile = "/nonexistent/train.csv",
            labelColumn = "target",
            task = "regression"
        };

        // Act
        var response = await _client.PostAsJsonAsync("/train", request);

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
    }

    [Fact]
    public async Task TrainEndpoint_ADataFileInASiblingNamedLikeTheProject_IsRefused()
    {
        // `<root>-other` begins with the root's name: a prefix comparison took it for the project.
        var root = _factory.TestProjectRoot.TrimEnd(Path.DirectorySeparatorChar);
        var sibling = root + "-other";
        Directory.CreateDirectory(sibling);
        try
        {
            await File.WriteAllTextAsync(Path.Combine(sibling, "train.csv"), "x,target\n1,2\n", TestContext.Current.CancellationToken);

            var response = await _client.PostAsJsonAsync("/train", new
            {
                dataFile = $"../{Path.GetFileName(sibling)}/train.csv",
                labelColumn = "target",
                task = "regression",
            });

            response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
            (await response.Content.ReadAsStringAsync()).Should().Contain("must be within the project directory");
        }
        finally
        {
            Directory.Delete(sibling, recursive: true);
        }
    }

    [Fact]
    public async Task TrainEndpoint_WithUnknownMetric_ReturnsBadRequestNamingIt()
    {
        var request = new
        {
            dataFile = "/nonexistent/train.csv",
            labelColumn = "target",
            task = "binary-classification",
            metric = "F1Scoer"
        };

        var response = await _client.PostAsJsonAsync("/train", request);

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        var content = await response.Content.ReadAsStringAsync();
        content.Should().Contain("Unknown metric 'F1Scoer'").And.Contain("f1_score");
    }

    [Fact]
    public async Task JobsEndpoint_ReturnsEmptyListInitially()
    {
        // Act
        var response = await _client.GetAsync("/jobs");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.OK);

        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        json.GetProperty("count").GetInt32().Should().Be(0);
    }

    [Fact]
    public async Task JobDetailEndpoint_WithMissingJob_ReturnsNotFound()
    {
        // Act
        var response = await _client.GetAsync("/jobs/nonexistent-job");

        // Assert
        response.StatusCode.Should().Be(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task SwaggerEndpoint_ContainsTrainingEndpoints()
    {
        // Act
        var response = await _client.GetAsync("/swagger/v1/swagger.json");
        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        // Assert
        var paths = json.GetProperty("paths");
        paths.TryGetProperty("/train", out _).Should().BeTrue();
        paths.TryGetProperty("/jobs", out _).Should().BeTrue();
        paths.TryGetProperty("/jobs/{id}", out _).Should().BeTrue();
    }

    [Fact]
    public async Task SwaggerEndpoint_ContainsMonitoringEndpoints()
    {
        // Act
        var response = await _client.GetAsync("/swagger/v1/swagger.json");
        var content = await response.Content.ReadAsStringAsync();
        var json = JsonSerializer.Deserialize<JsonElement>(content);

        // Assert
        var paths = json.GetProperty("paths");
        paths.TryGetProperty("/logs", out _).Should().BeTrue();
        paths.TryGetProperty("/feedback", out _).Should().BeTrue();
        paths.TryGetProperty("/trigger", out _).Should().BeTrue();
    }
}
