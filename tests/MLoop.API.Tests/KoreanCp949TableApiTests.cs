using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using AwesomeAssertions;

namespace MLoop.API.Tests;

/// <summary>
/// The usual Korean spreadsheet export - CP949, Korean column names and class words, a dataframe's index in front, a
/// header cell broken over two lines - must be read by the server's table entrances as the table it holds, the way the
/// command line reads it: <c>POST /train</c> takes the file, <c>POST /predict</c> takes rows keyed by the names the
/// model read, <c>POST /evaluate</c> takes a held-out file in the same shape.
/// </summary>
public class KoreanCp949TableApiTests : IClassFixture<TestWebApplicationFactory>
{
    private const string Model = "korean";
    private static readonly string[] HeaderCells = ["", "엑스", "제트", "\"더블\n유\"", "결과"];
    private static readonly string[] Classes = ["예", "아니오"];

    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public KoreanCp949TableApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    /// <summary>x decides the answer (with some noise); the other two are noise. The index is the row number.</summary>
    internal static string Rows(int rows, int seed, bool labelled)
    {
        var csv = new StringBuilder(string.Join(',', labelled ? HeaderCells : HeaderCells.Take(HeaderCells.Length - 1)) + "\n");
        var rng = new Random(seed);
        for (var i = 0; i < rows; i++)
        {
            var x = rng.NextDouble();
            var yes = rng.NextDouble() < (x > 0.5 ? 0.92 : 0.08);
            csv.Append(CultureInfo.InvariantCulture, $"{i},{x:F4},{rng.NextDouble():F4},{rng.NextDouble():F4}");
            if (labelled) csv.Append(',').Append(yes ? Classes[0] : Classes[1]);
            csv.Append('\n');
        }
        return csv.ToString();
    }

    private static Encoding Cp949()
    {
        Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
        return Encoding.GetEncoding(949);
    }

    private static async Task<JsonElement> JsonOf(HttpResponseMessage response) =>
        JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.Clone();

    /// <summary>Trains the Korean model once through the server (the class fixture is shared by the tests of this class).</summary>
    private async Task TrainedAsync()
    {
        var train = Path.Combine(_factory.TestProjectRoot, "datasets", "korean-train.csv");
        if (File.Exists(train)) return;
        await File.WriteAllTextAsync(train, Rows(300, 1, labelled: true), Cp949());
        await File.WriteAllTextAsync(Path.Combine(_factory.TestProjectRoot, "datasets", "korean-test.csv"), Rows(150, 2, labelled: true), Cp949());

        var started = await _client.PostAsJsonAsync("/train", new
        {
            dataFile = "datasets/korean-train.csv",
            labelColumn = "결과",
            task = "binary-classification",
            name = Model,
            timeLimitSeconds = 60,
            maxTrials = 10,
        });
        started.StatusCode.Should().Be(HttpStatusCode.Accepted, await started.Content.ReadAsStringAsync());
        var jobId = (await JsonOf(started)).GetProperty("jobId").GetString();

        var job = await JobWait.UntilCompletedAsync(_client, jobId);
        job.GetProperty("promoted").GetBoolean().Should().BeTrue(job.ToString());
    }

    [Fact]
    public async Task ATableInCp949WithKoreanNamesAnIndexAndABrokenHeaderCell_TrainsOverTheServer_AndAnswersRowsKeyedByTheNamesItRead()
    {
        await TrainedAsync();

        var response = await _client.PostAsJsonAsync($"/predict?name={Model}", new object[]
        {
            new Dictionary<string, object> { ["엑스"] = 0.95, ["제트"] = 0.4, ["더블 유"] = 0.5 },
            new Dictionary<string, object> { ["엑스"] = 0.05, ["제트"] = 0.4, ["더블 유"] = 0.5 },
        });

        response.StatusCode.Should().Be(HttpStatusCode.OK, await response.Content.ReadAsStringAsync());
        var body = await JsonOf(response);
        body.GetProperty("count").GetInt32().Should().Be(2);
        var answers = body.GetProperty("predictions").EnumerateArray().Select(p => p.GetProperty("predictedLabel").GetString()).ToArray();
        answers.Should().Equal(Classes[0], Classes[1]);
        body.TryGetProperty("warnings", out var warnings).Should().BeFalse($"nothing to warn about, got {warnings}");
    }

    // Not specific to the table: this class has a trained one, and what is refused here is refused only after the model is known.
    [Theory]
    [InlineData("", "The request has no body")]
    [InlineData("5", "The request body is a number, not a row")]
    [InlineData("null", "The request body is null, not a row")]
    [InlineData("\"x\"", "The request body is a text, not a row")]
    [InlineData("[1]", "Row 1 of the request body is a number, not a row")]
    [InlineData("[{\"엑스\":0.5},null]", "Row 2 of the request body is null, not a row")]
    [InlineData("[{\"엑스\":0.5},{\"엑스\":\"\"}]", "Row 2 has no value in the model's input columns")]
    public async Task ABodyThatIsNoRow_IsTheCallersError_AndSaysWhatToSend(string body, string says)
    {
        await TrainedAsync();

        var response = await _client.PostAsync($"/predict?name={Model}", new StringContent(body, Encoding.UTF8, "application/json"), TestContext.Current.CancellationToken);

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest, await response.Content.ReadAsStringAsync());
        var answer = await JsonOf(response);
        answer.GetProperty("error").GetString().Should().StartWith(says);
        answer.GetProperty("detail").GetString().Should().Be(answer.GetProperty("error").GetString());
        answer.TryGetProperty("traceId", out _).Should().BeFalse();
    }

    [Fact]
    public async Task AHeldOutFileInTheSameShape_IsEvaluatedAsTheTableItHolds()
    {
        await TrainedAsync();

        var response = await _client.PostAsJsonAsync("/evaluate", new { name = Model, testDataPath = "datasets/korean-test.csv" });

        response.StatusCode.Should().Be(HttpStatusCode.OK, await response.Content.ReadAsStringAsync());
        var body = await JsonOf(response);
        body.GetProperty("metrics").GetProperty("accuracy").GetDouble().Should().BeGreaterThan(0.7, body.ToString());
    }

    /// <summary>A file that holds no table - a zip of other files - is the caller's error (400), named by its file name: it was a 500 that
    /// carried the library's name and the server's full path.</summary>
    [Fact]
    public async Task AZipThatHoldsNoTable_IsTheCallersError()
    {
        await TrainedAsync();
        var zip = Path.Combine(_factory.TestProjectRoot, "datasets", "pictures.zip");
        using (var archive = System.IO.Compression.ZipFile.Open(zip, System.IO.Compression.ZipArchiveMode.Create))
            archive.CreateEntry("a.txt");

        var response = await _client.PostAsJsonAsync("/evaluate", new { name = Model, testDataPath = "datasets/pictures.zip" });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        var error = (await JsonOf(response)).GetProperty("error").GetString();
        error.Should().Contain("pictures.zip is a zip file that holds no workbook").And.NotContain("FilePrepper").And.NotContain(_factory.TestProjectRoot);
    }
}
