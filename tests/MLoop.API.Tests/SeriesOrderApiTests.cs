using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using AwesomeAssertions;

namespace MLoop.API.Tests;

/// <summary><c>POST /train</c> refuses a time series whose rows go back in time, as <c>mloop train</c> does.</summary>
public class SeriesOrderApiTests : IClassFixture<TestWebApplicationFactory>
{
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public SeriesOrderApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    [Fact]
    public async Task AJobOnASeriesFromTheLatestToTheEarliest_FailsAtOnce_SayingSo()
    {
        var rows = Enumerable.Range(0, 120).Select(i => string.Create(CultureInfo.InvariantCulture,
            $"{new DateTime(2024, 12, 31).AddDays(-i):yyyy-MM-dd},{50 + 10 * Math.Sin(i):0.000}"));
        await File.WriteAllLinesAsync(Path.Combine(_factory.TestProjectRoot, "datasets", "backward.csv"), rows.Prepend("date,y"));

        var started = await _client.PostAsJsonAsync("/train", new { dataFile = "datasets/backward.csv", labelColumn = "y", task = "time-series-anomaly", name = "backward" });
        started.StatusCode.Should().Be(HttpStatusCode.Accepted, await started.Content.ReadAsStringAsync());
        var jobId = JsonDocument.Parse(await started.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();

        var job = await JobWait.UntilDoneAsync(_client, jobId);
        job.GetProperty("status").GetString().Should().Be("Failed", job.GetRawText());
        job.GetProperty("statusMessage").GetString().Should().Contain("not in the order of time").And.Contain("Sort the rows by 'date'");
    }
}
