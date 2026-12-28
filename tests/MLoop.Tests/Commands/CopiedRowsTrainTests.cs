using System.Globalization;
using System.Text;

namespace MLoop.Tests.Commands;

/// <summary>
/// `mloop train` says so when many rows are copies of others: copies fall on both sides of the split, and a table of random labels written
/// several times over scored an AUC near 1 and was promoted with nothing said. It is advice: the rows are kept and the run succeeds.
/// </summary>
[Collection("FileSystem")]
public sealed class CopiedRowsTrainTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-copied-" + Guid.NewGuid().ToString("N"));

    public CopiedRowsTrainTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static string Table(int times)
    {
        var rng = new Random(11);
        var rows = Enumerable.Range(0, 200).SelectMany(i => Enumerable.Repeat(string.Create(CultureInfo.InvariantCulture,
            $"{rng.NextDouble():F5},{rng.NextDouble():F5},lot{i % 50},{(rng.Next(2) == 0 ? "no" : "yes")}"), times)).ToList();
        var text = new StringBuilder("a,b,lot,label\n");
        foreach (var row in rows.OrderBy(_ => rng.Next())) text.Append(row).Append('\n');
        return text.ToString();
    }

    [Theory]
    [InlineData(3, null, true)]
    [InlineData(1, null, false)]
    [InlineData(3, "lot", false)]   // held out whole already
    public async Task CopiedRows_AreSaid_UnlessNoneOrHeldOutTogether(int times, string? splitGroup, bool said)
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "binary-classification")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", Table(times));

        string[] args = ["train", "datasets/train.csv", "--label", "label", "--time", "20", "--max-trials", "3"];
        var train = await CliRunner.RunAsync(splitGroup is null ? args : [.. args, "--split-group", splitGroup]);
        var text = string.Join(' ', (train.Stdout + train.Stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));   // the console wraps lines

        Assert.Equal(0, train.ExitCode);
        Assert.Equal(said, text.Contains("600 of 600 rows (", StringComparison.Ordinal));
        Assert.Equal(said, text.Contains("are the same as another row in every column the model reads", StringComparison.Ordinal));
        Assert.Equal(said, text.Contains("fileprepper drop-duplicates", StringComparison.Ordinal));
    }
}
