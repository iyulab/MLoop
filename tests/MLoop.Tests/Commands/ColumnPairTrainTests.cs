using System.Globalization;
using System.Text;

namespace MLoop.Tests.Commands;

/// <summary>`mloop train` names two columns that hold the label between them, keeps both, and is quiet once one is not a feature.</summary>
[Collection("FileSystem")]
public sealed class ColumnPairTrainTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-pair-" + Guid.NewGuid().ToString("N"));

    public ColumnPairTrainTests()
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
    public async Task TwoColumnsThatTellTheLabel_AreNamed_UntilOneIsDropped()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "binary-classification", "--label", "label")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        var rng = new Random(7);
        var text = new StringBuilder("a,before,after,label\n");
        for (int i = 0; i < 400; i++)
        {
            bool yes = rng.Next(2) == 0;
            double before = 50 + (rng.NextDouble() * 40);
            text.Append(CultureInfo.InvariantCulture, $"{rng.NextDouble():F4},{before:F3},{before + (yes ? 3 : 0) + rng.NextDouble():F3},{(yes ? "yes" : "no")}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", text.ToString());

        var said = await Train();
        Assert.Matches("Two columns together name the label for (9[0-9]|100)% of rows \\(.before. - .after.;", said);   // a decile can hold both classes
        Assert.Contains("mloop features select --drop after", said, StringComparison.Ordinal);

        Assert.Equal(0, (await CliRunner.RunAsync("features", "select", "--drop", "after")).ExitCode);
        Assert.DoesNotContain("Two columns together", await Train(), StringComparison.Ordinal);
    }

    private static async Task<string> Train()
    {
        var train = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "label", "--time", "20", "--max-trials", "3");
        Assert.Equal(0, train.ExitCode);
        return string.Join(' ', (train.Stdout + train.Stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));   // the console wraps lines
    }
}
