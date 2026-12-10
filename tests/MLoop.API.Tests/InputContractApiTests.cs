using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using AwesomeAssertions;
using Microsoft.ML;

namespace MLoop.API.Tests;

/// <summary>
/// <c>POST /predict?inputContract=</c> against the answering experiment's contract: different → 409 naming both; only one
/// side → answered with <c>inputContractUnchecked</c> and a warning; the same, or neither → answered as before. The contract
/// is returned by <c>GET /experiments/{id}</c> and <c>GET /info</c> (and by <c>GET /experiments</c>, whose rows <c>mloop list --json</c> shares).
/// </summary>
public class InputContractApiTests : IClassFixture<TestWebApplicationFactory>
{
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public InputContractApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private sealed class Point
    {
        public float X1 { get; set; }
        public float X2 { get; set; }
        public float Y { get; set; }
    }

    /// <summary>A regression model in production under <paramref name="modelName"/>, its experiment trained under <paramref name="contract"/>.</summary>
    private void SeedProduction(string modelName, string? contract)
    {
        var modelsDir = Path.Combine(_factory.TestProjectRoot, "models", modelName);
        var stagingDir = Path.Combine(modelsDir, "staging", "exp-001");
        var productionDir = Path.Combine(modelsDir, "production");
        Directory.CreateDirectory(stagingDir);
        Directory.CreateDirectory(productionDir);

        var ml = new MLContext(seed: 1);
        var points = Enumerable.Range(0, 40).Select(i => new Point { X1 = i % 7, X2 = i % 3, Y = 2 * (i % 7) - (i % 3) }).ToList();
        var data = ml.Data.LoadFromEnumerable(points);
        var featurized = ml.Transforms.Concatenate("Features", "X1", "X2").Fit(data).Transform(data);
        var model = ml.Regression.Trainers.SingleThreadSdca(labelColumnName: "Y", featureColumnName: "Features").Fit(featurized);
        ml.Model.Save(model, featurized.Schema, Path.Combine(productionDir, "model.zip"));

        var json = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase, DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull };
        File.WriteAllText(Path.Combine(stagingDir, "config.json"), JsonSerializer.Serialize(new
        {
            dataFile = Path.Combine(stagingDir, "train.csv"),
            labelColumn = "Y",
            timeLimitSeconds = 10,
            metric = "r_squared",
            testSplit = 0.2,
            inputContract = contract,
            inputSchema = new
            {
                columns = new[]
                {
                    new { name = "X1", dataType = "Numeric", purpose = "Feature" },
                    new { name = "X2", dataType = "Numeric", purpose = "Feature" },
                    new { name = "Y", dataType = "Numeric", purpose = "Label" },
                },
                capturedAt = DateTime.UtcNow,
            },
        }, json));
        File.WriteAllText(Path.Combine(stagingDir, "metadata.json"), JsonSerializer.Serialize(new
        {
            modelName,
            experimentId = "exp-001",
            timestamp = DateTime.UtcNow,
            status = "Completed",
            task = "regression",
            result = new { bestTrainer = "Ols", trainingTimeSeconds = 1.0 },
        }, json));
        File.WriteAllText(Path.Combine(stagingDir, "metrics.json"), JsonSerializer.Serialize(new Dictionary<string, double> { ["r_squared"] = 1.0 }, json));
        File.WriteAllText(Path.Combine(productionDir, "metadata.json"), JsonSerializer.Serialize(new
        {
            modelName,
            experimentId = "exp-001",
            promotedAt = DateTime.UtcNow,
            metrics = new Dictionary<string, double> { ["r_squared"] = 1.0 },
            task = "regression",
            bestTrainer = "Ols",
            labelColumn = "Y",
        }, json));
    }

    private Task<HttpResponseMessage> PredictAsync(string modelName, string? contract)
        => _client.PostAsJsonAsync(
            $"/predict?name={modelName}" + (contract is null ? "" : $"&inputContract={Uri.EscapeDataString(contract)}"),
            new[] { new { X1 = 3.0, X2 = 1.0 } });

    private static async Task<JsonElement> BodyAsync(HttpResponseMessage response)
        => JsonSerializer.Deserialize<JsonElement>(await response.Content.ReadAsStringAsync());

    [Fact]
    public async Task Rows_prepared_under_another_contract_are_refused_naming_both()
    {
        SeedProduction("cdiff", "prep-v1");

        var response = await PredictAsync("cdiff", "prep-v2");

        response.StatusCode.Should().Be(HttpStatusCode.Conflict);
        var error = (await BodyAsync(response)).GetProperty("error").GetString();
        error.Should().Contain("'prep-v2'").And.Contain("'prep-v1'").And.Contain("exp-001");
    }

    [Fact]
    public async Task The_same_contract_is_answered_as_before()
    {
        SeedProduction("csame", "prep-v1");

        var response = await PredictAsync("csame", "prep-v1");

        response.StatusCode.Should().Be(HttpStatusCode.OK, await response.Content.ReadAsStringAsync());
        var body = await BodyAsync(response);
        body.GetProperty("count").GetInt32().Should().Be(1);
        body.TryGetProperty("inputContractUnchecked", out _).Should().BeFalse();
    }

    [Fact]
    public async Task A_contract_named_to_a_model_trained_without_one_is_answered_and_said()
    {
        // The reported accident: a model trained before contracts existed, fed rows of a new preparation.
        SeedProduction("cold", null);

        var response = await PredictAsync("cold", "prep-v2");

        response.StatusCode.Should().Be(HttpStatusCode.OK, await response.Content.ReadAsStringAsync());
        var body = await BodyAsync(response);
        var notChecked = body.GetProperty("inputContractUnchecked");
        notChecked.GetProperty("requested").GetString().Should().Be("prep-v2");
        notChecked.TryGetProperty("trained", out _).Should().BeFalse();
        body.GetProperty("warnings").EnumerateArray().Select(w => w.GetString())
            .Should().Contain(w => w!.Contains("Input contract not checked") && w.Contains("'prep-v2'"));
    }

    [Fact]
    public async Task A_model_with_a_contract_asked_without_one_is_answered_and_said()
    {
        SeedProduction("cnone", "prep-v1");

        var response = await PredictAsync("cnone", null);

        response.StatusCode.Should().Be(HttpStatusCode.OK, await response.Content.ReadAsStringAsync());
        (await BodyAsync(response)).GetProperty("inputContractUnchecked").GetProperty("trained").GetString().Should().Be("prep-v1");
    }

    [Fact]
    public async Task Neither_naming_a_contract_answers_as_before()
    {
        SeedProduction("cneither", null);

        var response = await PredictAsync("cneither", null);

        response.StatusCode.Should().Be(HttpStatusCode.OK, await response.Content.ReadAsStringAsync());
        var body = await BodyAsync(response);
        body.TryGetProperty("inputContractUnchecked", out _).Should().BeFalse();
        if (body.TryGetProperty("warnings", out var warnings) && warnings.ValueKind == JsonValueKind.Array)
            warnings.EnumerateArray().Select(w => w.GetString()).Should().NotContain(w => w!.Contains("Input contract"));
    }

    [Fact]
    public async Task An_empty_contract_is_refused_as_the_request_named_it()
    {
        SeedProduction("cempty", "prep-v1");

        var response = await PredictAsync("cempty", "  ");

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await BodyAsync(response)).GetProperty("error").GetString().Should().Contain("inputContract");
    }

    [Fact]
    public async Task The_contract_is_returned_wherever_the_experiment_is_read()
    {
        SeedProduction("cread", "prep-v1");

        var info = await BodyAsync(await _client.GetAsync("/info?name=cread"));
        info.GetProperty("inputContract").GetString().Should().Be("prep-v1");

        var detail = await BodyAsync(await _client.GetAsync("/experiments/exp-001?name=cread"));
        detail.GetProperty("config").GetProperty("inputContract").GetString().Should().Be("prep-v1");
        // GET /experiments rows are ExperimentListing's, as `mloop list --json` is: InputContractCliTests reads the field there,
        // from an experiment a real training recorded (this seed writes no experiment index for the listing to find).
    }

    [Fact]
    public async Task A_training_request_with_an_empty_contract_is_refused_before_a_job()
    {
        var response = await _client.PostAsJsonAsync("/train", new { dataFile = "datasets/train.csv", labelColumn = "Y", task = "regression", inputContract = " " });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await BodyAsync(response)).GetProperty("error").GetString().Should().Contain("inputContract");
    }
}
