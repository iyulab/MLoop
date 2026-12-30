using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using AwesomeAssertions;

namespace MLoop.API.Tests;

/// <summary>
/// <c>POST /predict</c> for a model of many series: the rows sent are the series' history — a row a series and a date, the dates to forecast
/// without a value — and the answer is one row a series and a date ahead, in the series' own unit.
/// </summary>
public class PanelForecastApiTests : IClassFixture<TestWebApplicationFactory>
{
    private const string Model = "shops";
    private static readonly DateTime Start = new(2023, 1, 2);
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public PanelForecastApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    // Three shops a day, a hundred times apart in size, with a weekly pattern and a promotion that is known ahead.
    private static IEnumerable<(string Date, string Shop, double Sales, int Promo)> Days(int from, int to)
    {
        for (var d = from; d < to; d++)
            for (var shop = 0; shop < 3; shop++)
            {
                var promo = (d + shop) % 9 == 0 ? 1 : 0;
                yield return (Start.AddDays(d).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), $"s{shop}",
                    Math.Pow(100, shop) * (10 + 3 * (d % 7 >= 5 ? 1 : 0) + 4 * promo + 0.2 * Math.Sin(d * (shop + 1.7))), promo);
            }
    }

    private static Dictionary<string, object>[] History(int days, int ahead) =>
        [.. Days(0, days + ahead).Select((r, i) =>
        {
            var row = new Dictionary<string, object> { ["date"] = r.Date, ["shop"] = r.Shop, ["promo"] = r.Promo };
            if (i < days * 3)
                row["sales"] = r.Sales;
            return row;
        })];

    private async Task TrainedAsync()
    {
        var train = Path.Combine(_factory.TestProjectRoot, "datasets", "shops.csv");
        if (File.Exists(train)) return;
        var csv = new StringBuilder("date,shop,sales,promo\n");
        foreach (var r in Days(0, 140))
            csv.Append(CultureInfo.InvariantCulture, $"{r.Date},{r.Shop},{r.Sales:F4},{r.Promo}\n");
        await File.WriteAllTextAsync(train, csv.ToString());
        await File.WriteAllTextAsync(Path.Combine(_factory.TestProjectRoot, "mloop.yaml"), $"""
            project: p
            models:
              {Model}:
                task: panel-forecasting
                label: sales
                horizon: 7
                panel:
                  series: [shop]
                  time: date
                  known_ahead: [promo]
                training:
                  metric: mae
                  max_trials: 3
                  time_limit_seconds: 60
            """);
        var started = await _client.PostAsJsonAsync("/train", new { dataFile = "datasets/shops.csv", name = Model });
        started.StatusCode.Should().Be(HttpStatusCode.Accepted, await started.Content.ReadAsStringAsync());
        var job = await JobWait.UntilCompletedAsync(_client, (await JsonOf(started)).GetProperty("jobId").GetString());
        job.GetProperty("promoted").GetBoolean().Should().BeTrue(job.ToString());
    }

    private static async Task<JsonElement> JsonOf(HttpResponseMessage response) =>
        JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.Clone();

    [Fact]
    public async Task AHistoryIsAnsweredWithEachSeriesNextDates_InTheSeriesOwnUnit()
    {
        await TrainedAsync();

        var response = await _client.PostAsJsonAsync($"/predict?name={Model}", History(147, ahead: 7));

        response.StatusCode.Should().Be(HttpStatusCode.OK, await response.Content.ReadAsStringAsync());
        var answer = await JsonOf(response);
        answer.GetProperty("task").GetString().Should().Be("panel-forecasting");
        answer.GetProperty("count").GetInt32().Should().Be(3 * 7);
        var rows = answer.GetProperty("predictions").EnumerateArray().ToList();
        var actual = Days(147, 154).ToDictionary(r => (r.Shop, r.Date), r => r.Sales);
        rows.Select(r => (r.GetProperty("series").GetString()!, r.GetProperty("date").GetString()!)).Should().BeEquivalentTo(actual.Keys);
        foreach (var row in rows)
        {
            var (score, lower, upper) = (row.GetProperty("score").GetDouble(), row.GetProperty("scoreLowerBound").GetDouble(), row.GetProperty("scoreUpperBound").GetDouble());
            var value = actual[(row.GetProperty("series").GetString()!, row.GetProperty("date").GetString()!)];
            score.Should().BeInRange(value * 0.5, value * 1.5);
            lower.Should().BeLessThan(score);
            upper.Should().BeGreaterThan(score);
            row.GetProperty("intervalConfidence").GetDouble().Should().Be(0.9);
            row.TryGetProperty("predictionId", out _).Should().BeFalse("no row sent has an answer of its own to give feedback on");
        }
    }

    [Fact]
    public async Task AHistoryTheForecastCannotStartFrom_Is400_WithTheReason()
    {
        await TrainedAsync();

        async Task<string> RefusedAsync(object body)
        {
            var response = await _client.PostAsJsonAsync($"/predict?name={Model}", body);
            var text = await response.Content.ReadAsStringAsync();
            response.StatusCode.Should().Be(HttpStatusCode.BadRequest, text);
            return JsonDocument.Parse(text).RootElement.GetProperty("detail").GetString()!;
        }

        (await RefusedAsync(History(147, ahead: 0))).Should().Contain("'s0'").And.Contain("promo").And.Contain("2023-05-29");
        (await RefusedAsync(new { date = "2023-01-02", sales = 1 })).Should().Be("Row 1 has no 'shop'.");
        (await RefusedAsync(History(147, ahead: 7).Where(r => !((string)r["shop"] == "s1" && (string)r["date"] == "2023-05-28")).ToArray()))
            .Should().Contain("'s1'").And.Contain("2023-05-28");
    }

    [Fact]
    public async Task AHistoryOfTheProject_IsEvaluatedOnItsLastDates_AndOneThatCannotBeIs400()
    {
        await TrainedAsync();
        async Task<HttpResponseMessage> EvaluateAsync(string file, IEnumerable<(string Date, string Shop, double Sales, int Promo)> days)
        {
            await File.WriteAllTextAsync(Path.Combine(_factory.TestProjectRoot, "datasets", file), "date,shop,sales,promo\n" + string.Concat(days.Select(r =>
                string.Create(CultureInfo.InvariantCulture, $"{r.Date},{r.Shop},{r.Sales:F4},{r.Promo}\n"))));
            return await _client.PostAsJsonAsync("/evaluate", new { testDataPath = "datasets/" + file, name = Model });
        }

        var response = await EvaluateAsync("later.csv", Days(0, 161));
        response.StatusCode.Should().Be(HttpStatusCode.OK, await response.Content.ReadAsStringAsync());
        var metrics = (await JsonOf(response)).GetProperty("metrics");
        metrics.GetProperty("wape").GetDouble().Should().BeInRange(0, 0.5);
        metrics.TryGetProperty("mase", out _).Should().BeTrue();

        var refused = await EvaluateAsync("stops.csv", Days(0, 161).Where(r => !(r.Shop == "s1" && r.Date == "2023-06-04")));
        refused.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await refused.Content.ReadAsStringAsync()).Should().Contain("s1").And.Contain("2023-06-04");
    }
}
