using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using AwesomeAssertions;

namespace MLoop.API.Tests;

/// <summary>
/// What the search validated the kept model at on the training rows, with its standard error, is on the job a client polls and
/// on the experiment it reads — the same numbers <c>mloop train</c> prints under its table.
/// </summary>
public class ValidatedScoreApiTests : IClassFixture<TestWebApplicationFactory>
{
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public ValidatedScoreApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    [Fact]
    public async Task ACompletedJob_AndItsExperiment_CarryTheValidatedScore()
    {
        var csv = new StringBuilder("a,b,y\n");
        var rng = new Random(21);
        for (var i = 0; i < 160; i++)
        {
            var a = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{a:F4},{rng.NextDouble():F4},{3 * a + rng.NextDouble():F4}\n");
        }
        await File.WriteAllTextAsync(Path.Combine(_factory.TestProjectRoot, "datasets", "validated.csv"), csv.ToString());

        var started = await _client.PostAsJsonAsync("/train", new
        {
            dataFile = "datasets/validated.csv",
            labelColumn = "y",
            task = "regression",
            name = "validated",
            timeLimitSeconds = 10,
            maxTrials = 4,
        });
        started.StatusCode.Should().Be(HttpStatusCode.Accepted, await started.Content.ReadAsStringAsync());
        var jobId = JsonDocument.Parse(await started.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();

        var job = await JobWait.UntilCompletedAsync(_client, jobId);

        var validated = job.GetProperty("validated");
        validated.GetProperty("metric").GetString().Should().Be("r_squared");
        validated.GetProperty("folds").GetInt32().Should().BeGreaterThan(0);
        validated.GetProperty("standardError").GetDouble().Should().BeGreaterThanOrEqualTo(0);
        validated.GetProperty("value").GetDouble().Should().BeInRange(-1, 1);

        var experimentId = job.GetProperty("experimentId").GetString();
        var experiment = JsonDocument.Parse(await _client.GetStringAsync($"/experiments/{experimentId}?name=validated")).RootElement;
        experiment.GetProperty("validated").GetRawText().Should().Be(validated.GetRawText(), "the job and the experiment say the same thing");

        var baseline = job.GetProperty("baseline");
        baseline.EnumerateArray().Select(a => a.GetProperty("answer").GetString()).Should().Equal("mean", "median");
        baseline[0].GetProperty("metrics").GetProperty("rmse").GetDouble().Should().BeGreaterThan(job.GetProperty("metrics").GetProperty("rmse").GetDouble(),
            "the label follows a feature the mean does not read");
        experiment.GetProperty("baseline").GetRawText().Should().Be(baseline.GetRawText(), "it is read back from the experiment's record");
    }
}
