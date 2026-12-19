using System.Globalization;

namespace MLoop.Tests.Commands;

/// <summary>
/// The production model of a project whose <c>staging/</c> folder is gone - copied without it, or cleaned up. A model file does not say
/// which columns of a file it reads, so one trained with some left out needs its experiment's record: a promotion keeps it in the slot.
/// </summary>
[Collection("FileSystem")]
public sealed class ProductionWithoutStagingTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-slot-alone-" + Guid.NewGuid().ToString("N"));

    public ProductionWithoutStagingTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static string Table(int rows, bool labelled, int seed)
    {
        var rng = new Random(seed);
        var lines = new List<string> { "a,b,spare1,spare2" + (labelled ? ",y" : "") };
        for (var i = 0; i < rows; i++)
        {
            double a = rng.NextDouble(), b = rng.NextDouble();
            var label = labelled ? string.Create(CultureInfo.InvariantCulture, $",{2 * a - b + 0.05 * rng.NextDouble():F4}") : "";
            lines.Add(string.Create(CultureInfo.InvariantCulture, $"{a:F4},{b:F4},{rng.NextDouble():F4},{rng.NextDouble():F4}") + label);
        }
        return string.Join('\n', lines) + "\n";
    }

    [Fact]
    public async Task AModelTrainedWithColumnsLeftOut_AnswersTheSameWithoutItsExperiment_AndAnOlderSlotSaysWhatIsMissing()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression", "--label", "y")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", Table(300, labelled: true, seed: 1));
        await File.WriteAllTextAsync("datasets/test.csv", Table(60, labelled: true, seed: 2));
        await File.WriteAllTextAsync("ask.csv", Table(20, labelled: false, seed: 3));
        Assert.Equal(0, (await CliRunner.RunAsync("features", "select", "--drop", "spare1,spare2")).ExitCode);
        var trained = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "3");
        Assert.True(trained.ExitCode == 0, trained.Stdout + trained.Stderr);
        Assert.Equal(0, (await CliRunner.RunAsync("promote", "exp-001")).ExitCode);
        var whole = await CliRunner.RunAsync("predict", "ask.csv", "--output", "whole.csv");
        Assert.True(whole.ExitCode == 0, whole.Stdout + whole.Stderr);

        var staging = Path.Combine("models", "default", "staging");
        Directory.Move(staging, "put-aside");
        var alone = await CliRunner.RunAsync("predict", "ask.csv", "--output", "alone.csv");
        Assert.True(alone.ExitCode == 0, alone.Stdout + alone.Stderr);
        // the answers and the interval beside each of them, which is recorded with the experiment's metrics
        Assert.Equal(await File.ReadAllTextAsync("whole.csv"), await File.ReadAllTextAsync("alone.csv"));
        var evaluated = await CliRunner.RunAsync("evaluate", "datasets/test.csv", "--json");
        Assert.True(evaluated.ExitCode == 0, evaluated.Stdout + evaluated.Stderr);

        // A slot promoted before the record was kept reads its experiment's folder...
        Directory.Delete(Path.Combine("models", "default", "production", "record"), recursive: true);
        Directory.Move("put-aside", staging);
        var older = await CliRunner.RunAsync("predict", "ask.csv", "--output", "older.csv");
        Assert.True(older.ExitCode == 0, older.Stdout + older.Stderr);
        Assert.Equal(await File.ReadAllTextAsync("whole.csv"), await File.ReadAllTextAsync("older.csv"));

        // ...and without that folder says that the record is what is missing, not a column of the file.
        Directory.Move(staging, "put-aside");
        var refused = await CliRunner.RunAsync("predict", "ask.csv", "--output", "refused.csv");
        Assert.Equal(1, refused.ExitCode);
        var said = string.Join(' ', (refused.Stdout + " " + refused.Stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        Assert.Contains("record of the experiment in production", said, StringComparison.Ordinal);
        Assert.Contains("was not found, so every column of the file was given to the model", said, StringComparison.Ordinal);
    }
}
