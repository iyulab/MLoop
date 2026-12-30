using System.Globalization;

namespace MLoop.Tests.ML;

/// <summary>
/// A code that stands for "unknown" (99 in a column of grades 1 to 4) declared as missing with <c>replace-values</c>: the model learns from
/// a missing cell, and a row scored with the code is answered as one with an empty cell.
/// </summary>
[Collection("FileSystem")]
public sealed class ReplaceValuesStepTests : IDisposable
{
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-replace-values-" + Guid.NewGuid().ToString("N"));
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();

    public ReplaceValuesStepTests()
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
    public async Task A_code_declared_missing_is_scored_as_an_empty_cell_and_the_label_is_refused()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression", "--label", "y")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        var rng = new Random(1);
        File.WriteAllLines("datasets/train.csv", ["grade,x,y", .. Enumerable.Range(0, 300).Select(_ =>
        {
            int grade = rng.Next(1, 5);
            var x = rng.NextDouble();
            return string.Create(CultureInfo.InvariantCulture, $"{(rng.Next(10) == 0 ? 99 : grade)},{x:F4},{3 * grade + x:F4}");
        })]);
        // The file to score may come from another program, which writes the same code as a decimal or with spaces around it.
        File.WriteAllText("coded.csv", "grade,x\n99,0.5\n2,0.5\n99.0,0.5\n\" 99 \",0.5\n");
        File.WriteAllText("empty.csv", "grade,x\n,0.5\n2,0.5\n,0.5\n,0.5\n");

        foreach (var refused in new[]
        {
            await CliRunner.RunAsync("prep", "plan", "--set", "replace-values", "--columns", "y", "--values", "99"),
            await CliRunner.RunAsync("prep", "plan", "--set", "replace-values", "--columns", "grade"),
            await CliRunner.RunAsync("prep", "plan", "--set", "normalize:z-score", "--columns", "grade", "--values", "99"),
        })
            Assert.Equal(1, refused.ExitCode);
        Assert.DoesNotContain("prep:", File.ReadAllText("mloop.yaml"), StringComparison.Ordinal);

        var planned = await CliRunner.RunAsync("prep", "plan", "--set", "replace-values", "--columns", "grade", "--values", "98,99");
        Assert.True(planned.ExitCode == 0, planned.Stdout + planned.Stderr);
        var trained = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "3");
        Assert.True(trained.ExitCode == 0, trained.Stdout + trained.Stderr);
        Assert.Equal(0, (await CliRunner.RunAsync("promote", "exp-001")).ExitCode);

        async Task<string[]> AnswersAsync(string file)
        {
            var output = file + ".out";
            var run = await CliRunner.RunAsync("predict", file, "--output", output);
            Assert.True(run.ExitCode == 0, run.Stdout + run.Stderr);
            return [.. File.ReadAllLines(output).Skip(1).Select(line => string.Join(',', line.Split(',').Skip(2)))];
        }
        var coded = await AnswersAsync("coded.csv");
        Assert.Equal(await AnswersAsync("empty.csv"), coded);
        Assert.NotEqual(coded[0], coded[1]);

        // Written by hand, the label is refused where the file is checked and where it is used.
        File.WriteAllText("mloop.yaml", File.ReadAllText("mloop.yaml").Replace("- grade", "- y", StringComparison.Ordinal));
        foreach (var run in new[] { await CliRunner.RunAsync("validate"), await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "10", "--max-trials", "1") })
        {
            Assert.NotEqual(0, run.ExitCode);
            Assert.Contains("does not change the label", run.Stdout + run.Stderr, StringComparison.Ordinal);
        }
    }

    [Fact]
    public async Task A_window_over_the_label_is_refused_where_it_is_checked_and_where_it_is_used()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression", "--label", "y")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        File.WriteAllLines("datasets/train.csv", ["x,y", .. Enumerable.Range(0, 100).Select(i => $"{i % 7},{i % 5}")]);
        File.WriteAllText("mloop.yaml", """
            project: p
            models:
              default:
                task: regression
                label: y
                prep:
                  - type: rolling
                    columns: [y]
                    window_size: 2
            """);

        foreach (var command in new string[][] { ["validate"], ["prep", "run", "--dry-run"], ["train", "datasets/train.csv", "--time", "10", "--max-trials", "1"] })
        {
            var run = await CliRunner.RunAsync(command);
            Assert.NotEqual(0, run.ExitCode);
            Assert.Contains("y_rolling", run.Stdout + run.Stderr, StringComparison.Ordinal);
        }
        Assert.False(Directory.Exists(Path.Combine("models", "default", "staging", "exp-001")));
    }
}
