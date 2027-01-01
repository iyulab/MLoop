using System.Globalization;
using System.Text;

namespace MLoop.Tests.Commands;

/// <summary>`mloop train` names a number column that reads like a code, and is quiet once its type is declared.</summary>
[Collection("FileSystem")]
public sealed class NumberedCodeTrainTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-code-" + Guid.NewGuid().ToString("N"));

    public NumberedCodeTrainTests()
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
    public async Task AShopWrittenAsANumber_IsNamed_UntilItsTypeIsDeclared()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "binary-classification", "--label", "label")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        var rng = new Random(7);
        var sells = Enumerable.Range(0, 100).Select(_ => rng.NextDouble()).ToArray();
        var text = new StringBuilder("a,shop,label\n");
        for (int i = 0; i < 1500; i++)
        {
            var shop = rng.Next(100);
            text.Append(CultureInfo.InvariantCulture, $"{rng.NextDouble():F4},{4000 + (shop * 3)},{(rng.NextDouble() < sells[shop] ? "yes" : "no")}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", text.ToString());

        var said = await Train();
        Assert.Contains("Column 'shop' is read as a number, but its 100 values tell the label better one by one than by their size", said, StringComparison.Ordinal);
        Assert.Contains("(`shop:` with `type: categorical`)", said, StringComparison.Ordinal);
        Assert.Contains("keep the run that scores better", said, StringComparison.Ordinal);

        foreach (var type in new[] { "categorical", "numeric" })
        {
            var config = await File.ReadAllTextAsync("mloop.yaml");
            var at = config.IndexOf("    label: label", StringComparison.Ordinal);
            await File.WriteAllTextAsync("mloop.yaml", config.Insert(at, $"    columns:\n      shop:\n        type: {type}\n"));
            Assert.DoesNotContain("is read as a number", await Train(), StringComparison.Ordinal);
            await File.WriteAllTextAsync("mloop.yaml", config);
        }
    }

    private static async Task<string> Train()
    {
        var train = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "label", "--time", "20", "--max-trials", "3");
        Assert.Equal(0, train.ExitCode);
        return string.Join(' ', (train.Stdout + train.Stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));   // the console wraps lines
    }
}
