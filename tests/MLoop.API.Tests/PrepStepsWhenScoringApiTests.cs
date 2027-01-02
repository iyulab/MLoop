using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;
using AwesomeAssertions;

namespace MLoop.API.Tests;

/// <summary>
/// A model trained after <c>prep:</c> steps is asked with the columns of its data, not those the steps made: the server applies the recorded steps
/// to the rows of <c>POST /predict</c> and to the file of <c>POST /evaluate</c>, as the command line does.
/// </summary>
public class PrepStepsWhenScoringApiTests : IClassFixture<TestWebApplicationFactory>
{
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public PrepStepsWhenScoringApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private void WriteTable(string name, string header, int seed)
    {
        var random = new Random(seed);
        File.WriteAllLines(Path.Combine(_factory.TestProjectRoot, "datasets", name), [header, .. Enumerable.Range(0, 200).Select(_ =>
        {
            var (x, c) = (random.NextDouble() * 10, random.NextDouble() * 10);
            return string.Create(CultureInfo.InvariantCulture, $"{x:F3},{c:F3},{5 * x + 10 * c:F3}");
        })]);
    }

    private async Task<JsonElement> PostAsync(string url, object body)
    {
        var response = await _client.PostAsJsonAsync(url, body);
        var text = await response.Content.ReadAsStringAsync();
        response.StatusCode.Should().BeOneOf([HttpStatusCode.OK, HttpStatusCode.Accepted], text);
        return JsonDocument.Parse(text).RootElement.Clone();
    }

    private async Task<double> ScoreAsync(object row) =>
        (await PostAsync("/predict?name=prepared", new[] { row })).GetProperty("predictions")[0].GetProperty("score").GetDouble();

    [Fact]
    public async Task Rows_and_files_are_prepared_by_the_steps_the_experiment_recorded()
    {
        WriteTable("prepared-train.csv", "x,c,y", 1);
        WriteTable("prepared-held.csv", "raw,c,y", 2);
        var job = await PostAsync("/train", new
        {
            dataFile = "datasets/prepared-train.csv",
            labelColumn = "y",
            task = "regression",
            name = "prepared",
            timeLimitSeconds = 60,
            maxTrials = 6,
        });
        (await JobWait.UntilCompletedAsync(_client, job.GetProperty("jobId").GetString())).GetProperty("promoted").GetBoolean().Should().BeTrue();
        var withZero = await ScoreAsync(new { x = 5, c = 0 });

        // A number far past every one of training is answered, and said to be.
        (await PostAsync("/predict?name=prepared", new[] { new { x = 5000, c = 0 } })).GetProperty("warnings").EnumerateArray().Select(w => w.GetString())
            .Should().Contain(w => w!.StartsWith("Column 'x' is far past every value the model was trained on in 1 of 1 row(s): 5000"));

        // What `mloop train` records for a model whose prep: renames raw to x and fills c with 0.
        var record = Directory.GetFiles(Path.Combine(_factory.TestProjectRoot, "models", "prepared", "staging"), "config.json", SearchOption.AllDirectories).Single();
        var config = JsonNode.Parse(await File.ReadAllTextAsync(record))!;
        config["inputSchema"]!["prepSteps"] = new JsonArray(
            new JsonObject { ["type"] = "rename-columns", ["mapping"] = new JsonObject { ["raw"] = "x" } },
            new JsonObject { ["type"] = "fill-missing", ["method"] = "constant", ["value"] = "0", ["columns"] = new JsonArray("c") });
        await File.WriteAllTextAsync(record, config.ToJsonString());

        (await ScoreAsync(new { raw = 5 })).Should().BeApproximately(withZero, 1e-4);
        var evaluated = await PostAsync("/evaluate", new { name = "prepared", testDataPath = "datasets/prepared-held.csv" });
        evaluated.GetProperty("metrics").GetProperty("r_squared").GetDouble().Should().BeGreaterThan(0.8);

        // A step that reads another table of the project: the row names the key alone.
        await File.WriteAllLinesAsync(Path.Combine(_factory.TestProjectRoot, "datasets", "parts.csv"), ["lot,x", "a,2", "a,3", "b,9"]);
        config["inputSchema"]!["prepSteps"] = new JsonArray(new JsonObject
        {
            ["type"] = "join-aggregate",
            ["file"] = "datasets/parts.csv",
            ["on"] = "lot",
            ["aggregates"] = new JsonArray("x:sum:x"),
        });
        await File.WriteAllTextAsync(record, config.ToJsonString());
        (await ScoreAsync(new { lot = "a", c = 0 })).Should().BeApproximately(withZero, 1e-4);
    }
}
