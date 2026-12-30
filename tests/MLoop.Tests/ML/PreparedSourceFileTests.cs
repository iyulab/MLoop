using System.Globalization;
using System.Text.Json;

namespace MLoop.Tests.ML;

/// <summary>
/// What a model trained on a prepared copy says of the file it was prepared from, and what a step that names no type is answered with.
/// </summary>
[Collection("FileSystem")]
public sealed class PreparedSourceFileTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), "mloop-prepared-source-tests", Guid.NewGuid().ToString("N"));
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();

    public PreparedSourceFileTests() => Directory.CreateDirectory(_tempDir);

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    private async Task ProjectAsync(string prep)
    {
        Directory.SetCurrentDirectory(_tempDir);
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_tempDir, "p"));
        WriteTable("datasets/train.csv", 3);
        File.WriteAllText("mloop.yaml", $"project: p\nmodels:\n  default:\n    task: regression\n    label: y\n    prep:\n{prep}data:\n  train: datasets/train.csv\n");
    }

    private static void WriteTable(string path, int seed)
    {
        var random = new Random(seed);
        File.WriteAllLines(path, ["x,z,y", .. Enumerable.Range(0, 200).Select(_ =>
        {
            var (x, z) = (random.NextDouble() * 10, random.NextDouble() * 10);
            return string.Create(CultureInfo.InvariantCulture, $"{x:F3},{z:F3},{5 * x + z:F3}");
        })]);
    }

    private static async Task<string> WarningsAsync(string file)
    {
        var run = await CliRunner.RunAsync("evaluate", "exp-001", file, "--json");
        Assert.True(run.ExitCode == 0, run.Stdout + run.Stderr);
        return JsonDocument.Parse(run.Stdout).RootElement.GetProperty("warnings").ToString();
    }

    [Fact]
    public async Task Evaluating_on_the_file_the_training_data_was_prepared_from_warns()
    {
        await ProjectAsync("      - type: filter-rows\n        column: x\n        operator: gte\n        value: \"4\"\n");
        var train = await CliRunner.RunAsync("train", "--time", "60", "--max-trials", "3", "--no-promote");
        Assert.True(train.ExitCode == 0, train.Stdout + train.Stderr);
        WriteTable("datasets/fresh.csv", 4);

        Assert.Contains("prepared from", await WarningsAsync("datasets/train.csv"), StringComparison.Ordinal);
        Assert.DoesNotContain("trained on", await WarningsAsync("datasets/fresh.csv"), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("validate")]
    [InlineData("train", "--time", "60", "--max-trials", "3")]
    [InlineData("prep", "run")]
    [InlineData("prep", "plan", "--list")]
    [InlineData("prep", "plan", "--set", "fill-missing:mean", "--columns", "z")]
    public async Task A_step_without_a_type_is_never_an_internal_error(params string[] command)
    {
        await ProjectAsync("      - filter-rows:\n          column: x\n");

        var run = await CliRunner.RunAsync(command);

        var said = run.Stdout + run.Stderr;
        Assert.DoesNotContain("Object reference", said, StringComparison.Ordinal);
        Assert.DoesNotContain("cannot be null", said, StringComparison.Ordinal);
        if (command is not ["prep", "plan", ..])
        {
            Assert.NotEqual(0, run.ExitCode);
            Assert.Contains("type: filter-rows", string.Join(' ', said.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)), StringComparison.Ordinal);
        }
    }
}
