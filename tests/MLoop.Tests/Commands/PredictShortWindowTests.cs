using System.Globalization;
using System.Text;
using System.Text.Json;

namespace MLoop.Tests.Commands;

/// <summary>
/// A model trained after a <c>rolling</c> step scores a file whose first rows have fewer rows before them than the window: <c>predict</c> answers
/// them and says which rows, since a file that continues earlier rows gets other values there than training had.
/// </summary>
[Collection("FileSystem")]
public sealed class PredictShortWindowTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-short-window-" + Guid.NewGuid().ToString("N"));

    public PredictShortWindowTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static string Rows(int count)
    {
        var rng = new Random(2);
        var csv = new StringBuilder("x,b,y\n");
        for (var i = 0; i < count; i++)
        {
            var x = rng.NextDouble() * 10;
            csv.Append(CultureInfo.InvariantCulture, $"{x:F3},{rng.NextDouble():F3},{2 * x + rng.NextDouble():F3}\n");
        }
        return csv.ToString();
    }

    [Fact]
    public async Task TheFirstRowsOfAFile_AreAnsweredAndSaid_AndTheJsonAnswerStaysReadable()
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", Rows(300));
        var yaml = (await File.ReadAllTextAsync("mloop.yaml")).ReplaceLineEndings("\n");
        await File.WriteAllTextAsync("mloop.yaml", yaml.Replace("    task: regression\n",
            "    task: regression\n    prep:\n      - type: rolling\n        columns: [x]\n        window_size: 4\n        method: mean\n"));
        (exit, output, var error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "30", "--max-trials", "3");
        Assert.True(exit == 0, error + "\n---\n" + output);

        await File.WriteAllTextAsync("new.csv", Rows(10));
        (exit, output, error) = await CliRunner.RunAsync("predict", "new.csv", "--output", "p.csv");
        Assert.True(exit == 0, error + "\n---\n" + output);
        var said = string.Join(' ', $"{output} {error}".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        Assert.Contains("The first 3 rows' x_rolling read fewer than 4 rows", said);
        Assert.Equal(11, (await File.ReadAllLinesAsync("p.csv")).Length);

        (exit, output, error) = await CliRunner.RunAsync("predict", "new.csv", "--json");
        Assert.True(exit == 0, error + "\n---\n" + output);
        using var answer = JsonDocument.Parse(output);
        Assert.Equal(10, answer.RootElement.GetProperty("predictions").GetArrayLength());
    }
}
