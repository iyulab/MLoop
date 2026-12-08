using System.Globalization;
using System.Text.Json;

namespace MLoop.Tests.ML;

/// <summary>
/// <c>mloop predict</c> applied every step of a model's <c>prep:</c> to the file it scored. A statistical step (a min-max <c>normalize</c>)
/// that training fits inside the model, on the training rows, was then fitted again on the rows being scored - a row's answer moved with
/// the other rows of the file, and the model scaled the scaled value once more - while <c>--json</c> and the server answered otherwise.
/// The prepared copy was written beside the user's file, where two runs on one file wrote and read one copy.
/// </summary>
[Collection("FileSystem")]
public sealed class PrepAtPredictTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), "mloop-prep-at-predict-tests", Guid.NewGuid().ToString("N"));
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();

    public PrepAtPredictTests() => Directory.CreateDirectory(_tempDir);

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    [Fact]
    public async Task A_row_is_answered_as_alone_whatever_the_other_rows_and_as_json_answers_it()
    {
        Directory.SetCurrentDirectory(_tempDir);
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression")).ExitCode);
        var project = Path.Combine(_tempDir, "p");
        Directory.SetCurrentDirectory(project);
        var random = new Random(3);
        File.WriteAllLines(Path.Combine(project, "datasets", "train.csv"),
            ["area,rooms,price", .. Enumerable.Range(0, 120).Select(_ =>
            {
                var area = 20 + random.NextDouble() * 180;
                var rooms = random.Next(1, 7);
                return string.Create(CultureInfo.InvariantCulture, $"{area:F2},{rooms},{3 * area + 20 * rooms:F2}");
            })]);
        var yaml = Path.Combine(project, "mloop.yaml");
        var text = File.ReadAllText(yaml);
        var at = text.IndexOf("    task: regression", StringComparison.Ordinal);
        File.WriteAllText(yaml, text.Insert(at, "    prep:\n      - type: normalize\n        method: min-max\n        columns: [area]\n"));
        var train = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "price", "--time", "10", "--max-trials", "3");
        Assert.True(train.ExitCode == 0, train.Stdout + train.Stderr);

        var asked = Path.Combine(_tempDir, "asked");
        Directory.CreateDirectory(asked);
        File.WriteAllText(Path.Combine(asked, "one.csv"), "area,rooms\n100,3\n");
        File.WriteAllText(Path.Combine(asked, "many.csv"), "area,rooms\n100,3\n20,1\n200,6\n150,2\n");

        string FirstScore(string output) => File.ReadLines(Path.Combine(project, output)).ElementAt(1).Split(',')[2];
        Assert.Equal(0, (await CliRunner.RunAsync("predict", Path.Combine(asked, "one.csv"), "-o", "one-out.csv")).ExitCode);
        Assert.Equal(0, (await CliRunner.RunAsync("predict", Path.Combine(asked, "many.csv"), "-o", "many-out.csv")).ExitCode);
        Assert.Equal(FirstScore("one-out.csv"), FirstScore("many-out.csv"));
        Assert.StartsWith("100,3,", File.ReadLines(Path.Combine(project, "one-out.csv")).ElementAt(1), StringComparison.Ordinal);

        var json = await CliRunner.RunAsync("predict", Path.Combine(asked, "one.csv"), "--json");
        var score = JsonDocument.Parse(json.Stdout).RootElement.GetProperty("predictions")[0].GetProperty("score").GetDouble();
        Assert.Equal(score, double.Parse(FirstScore("one-out.csv"), CultureInfo.InvariantCulture), 3);

        Assert.Equal(["many.csv", "one.csv"], Directory.GetFiles(asked).Select(Path.GetFileName).Order(StringComparer.Ordinal));
    }
}
