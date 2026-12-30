using System.Globalization;
using System.Text;

namespace MLoop.Tests.Commands;

/// <summary>
/// A regression whose labels are mostly 0, judged by <c>mae</c>, is told before training that 0 to every row is the answer to beat, and which
/// metric judges amounts; judged by <c>rmse</c> it is not.
/// </summary>
[Collection("FileSystem")]
public sealed class TrainZeroHeavyLabelTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-zero-heavy-" + Guid.NewGuid().ToString("N"));

    public TrainZeroHeavyLabelTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    // A sale on one day in five, of 1 to 6 items.
    private static string Sales()
    {
        var rng = new Random(9);
        var csv = new StringBuilder("x,b,y\n");
        for (var i = 0; i < 400; i++)
        {
            var x = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{x:F3},{rng.NextDouble():F3},{(rng.NextDouble() < .2 ? 1 + (int)(6 * x) : 0)}\n");
        }
        return csv.ToString();
    }

    [Fact]
    public async Task ByMae_TheAnswerToBeatIsSaid_ByRmseNothingIs()
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", Sales());

        async Task<string> TrainAsync(string metric)
        {
            var (code, said, error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--metric", metric, "--time", "20", "--max-trials", "2", "--no-promote");
            Assert.True(code == 0, error + "\n---\n" + said);
            return string.Join(' ', $"{said} {error}".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        }

        var byMae = await TrainAsync("mae");
        Assert.Contains("of the labels are 0, so their median is 0", byMae);
        Assert.Contains("set metric: rmse", byMae);
        Assert.DoesNotContain("of the labels are 0", await TrainAsync("rmse"));
    }
}
