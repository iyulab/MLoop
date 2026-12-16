using System.Text.Json;

namespace MLoop.Tests.ML;

/// <summary>
/// A row of a recommendation request without its user or its item has no answer because the value is missing - not because the model
/// has not seen it. A file answered as CSV said the second, beside rows it answered, where <c>--json</c> and the server say the first.
/// </summary>
[Collection("FileSystem")]
public sealed class RecommendationMissingKeySeamTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), "mloop-missing-key-tests", Guid.NewGuid().ToString("N"));
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();

    public RecommendationMissingKeySeamTests() => Directory.CreateDirectory(_tempDir);

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    [Fact]
    public async Task A_row_without_its_item_beside_answered_rows_is_told_the_value_is_missing_as_csv_and_as_json()
    {
        Directory.SetCurrentDirectory(_tempDir);
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "recommendation")).ExitCode);
        var project = Path.Combine(_tempDir, "p");
        Directory.SetCurrentDirectory(project);
        File.WriteAllLines(Path.Combine(project, "datasets", "train.csv"),
            ["user,item,rating", .. Enumerable.Range(0, 240).Select(i => $"u{i % 12},i{i % 7},{(i % 5) + 1}")]);
        var train = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "rating",
            "--user-column", "user", "--item-column", "item", "--no-promote");
        Assert.True(train.ExitCode == 0, train.Stdout + train.Stderr);

        File.WriteAllText(Path.Combine(project, "asked.csv"), "user,item\nu1,i2\nu2,\nnobody,i3\n");

        var csv = await CliRunner.RunAsync("predict", "asked.csv", "--experiment", "exp-001", "-o", "out.csv");
        Assert.True(csv.ExitCode == 0, csv.Stdout + csv.Stderr);
        var said = Unwrapped(csv.Stdout + csv.Stderr);
        Assert.Contains("Row 2 has no answer: it has no value in 'item'", said, StringComparison.Ordinal);
        Assert.Contains(OfTheUnseen, said, StringComparison.Ordinal);

        var json = await CliRunner.RunAsync("predict", "asked.csv", "--experiment", "exp-001", "--json");
        Assert.True(json.ExitCode == 0, json.Stdout + json.Stderr);
        said = string.Join(" ", JsonDocument.Parse(json.Stdout).RootElement.GetProperty("warnings").EnumerateArray().Select(w => w.GetString()));
        Assert.Contains("Column 'item' is missing from 1 of 3 row(s)", said, StringComparison.Ordinal);
        Assert.Contains(OfTheUnseen, said, StringComparison.Ordinal);
    }

    private const string OfTheUnseen = "Row 3 has no answer: its user is not in the data";

    private static string Unwrapped(string text) => string.Join(" ", text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
}
