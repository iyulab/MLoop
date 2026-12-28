using System.Globalization;
using System.Text;

namespace MLoop.Tests.Commands;

/// <summary>`mloop train` names the classes of a label that differ only in letter case, keeps them apart, and succeeds.</summary>
[Collection("FileSystem")]
public sealed class ClassSpellingTrainTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-spelling-" + Guid.NewGuid().ToString("N"));

    public ClassSpellingTrainTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    [Theory]
    [InlineData("Low", true)]
    [InlineData("low", false)]
    public async Task ClassesThatDifferOnlyInCase_AreSaid(string other, bool said)
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "multiclass-classification")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        var rng = new Random(5);
        var text = new StringBuilder("a,b,level\n");
        for (int i = 0; i < 240; i++)
        {
            var a = rng.NextDouble();
            var level = a < 0.33 ? (i % 2 == 0 ? "low" : other) : a < 0.66 ? "mid" : "high";
            text.Append(CultureInfo.InvariantCulture, $"{a:F5},{rng.NextDouble():F5},{level}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", text.ToString());

        var train = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "level", "--time", "20", "--max-trials", "3");
        var output = string.Join(' ', (train.Stdout + train.Stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));   // the console wraps lines

        Assert.Equal(0, train.ExitCode);
        Assert.Equal(said, output.Contains("Label 'level' has classes that differ only in letter case", StringComparison.Ordinal));
        Assert.Equal(said, output.Contains("4 classes, 3 without the case", StringComparison.Ordinal));
        Assert.Equal(said, output.Contains("fileprepper string -m lower -c level", StringComparison.Ordinal));
    }
}
