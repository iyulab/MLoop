using System.Globalization;

namespace MLoop.Tests.Commands;

/// <summary>`mloop train` reads a date by its parts, and a model reads the rows it scores the same way.</summary>
[Collection("FileSystem")]
public sealed class DatePartsTrainTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-dates-" + Guid.NewGuid().ToString("N"));

    public DatePartsTrainTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    [Fact]
    public async Task TheHourOfADate_IsLearned_AndReadAgainWhenRowsAreScored()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression", "--label", "sold")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        var rng = new Random(3);
        string Rows(int from, int count) => string.Concat(Enumerable.Range(from, count).Select(i =>
        {
            var at = new DateTime(2024, 1, 1).AddHours(i * 5);
            return string.Create(CultureInfo.InvariantCulture, $"{rng.NextDouble():F4},{at:dd/MM/yyyy HH:mm},{100 + (10 * at.Hour) + rng.NextDouble():F2}\n");
        }));
        await File.WriteAllTextAsync("datasets/train.csv", "a,created_datetime,sold\n" + Rows(0, 600));
        await File.WriteAllTextAsync("datasets/later.csv", "a,created_datetime,sold\n" + Rows(600, 100));

        var said = await RunAsync("train", "datasets/train.csv", "--label", "sold", "--time", "20", "--max-trials", "4");
        Assert.Contains("Date column 'created_datetime' is read by its parts: Month, Day, Hour, DayOfWeek, DayOfYear (written as d/M/yyyy H:m)", said, StringComparison.Ordinal);
        Assert.DoesNotContain("Excluded from features (DateTime)", said, StringComparison.Ordinal);
        Assert.DoesNotContain("Possible ID/index column", said, StringComparison.Ordinal);

        using var scored = System.Text.Json.JsonDocument.Parse((await CliRunner.RunAsync("evaluate", "exp-001", "datasets/later.csv", "--json")).Stdout);
        Assert.True(scored.RootElement.GetProperty("testMetrics").GetProperty("r_squared").GetDouble() > 0.8);

        // The date is in the answers as it was written: it is what a row is found by.
        await RunAsync("predict", "datasets/later.csv", "--experiment", "exp-001");
        var answers = await File.ReadAllLinesAsync(Directory.GetFiles("predictions", "*.csv").Single());
        Assert.Contains("created_datetime,", answers[0], StringComparison.Ordinal);
        Assert.Contains(",05/05/2024 00:00,", answers[1], StringComparison.Ordinal);

        // Left out on request, as before.
        var config = await File.ReadAllTextAsync("mloop.yaml");
        await File.WriteAllTextAsync("mloop.yaml", config.Insert(config.IndexOf("    label: sold", StringComparison.Ordinal), "    columns:\n      created_datetime:\n        type: ignore\n"));
        said = await RunAsync("train", "datasets/train.csv", "--label", "sold", "--time", "20", "--max-trials", "2");
        Assert.DoesNotContain("is read by its parts", said, StringComparison.Ordinal);
    }

    private static async Task<string> RunAsync(params string[] args)
    {
        var run = await CliRunner.RunAsync(args);
        Assert.Equal(0, run.ExitCode);
        return string.Join(' ', (run.Stdout + run.Stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));   // the console wraps lines
    }
}
