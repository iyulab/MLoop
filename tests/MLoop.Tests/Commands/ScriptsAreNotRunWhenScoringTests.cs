using MLoop.CLI;

namespace MLoop.Tests.Commands;

/// <summary>
/// A model trained on values a preprocessing script changed says, where a file is scored, that scoring does not run the script
/// (<see cref="MLoop.Core.Preprocessing.PreprocessScripts"/>), and does not say it of a file the script has prepared.
/// </summary>
[Collection("FileSystem")]
public sealed class ScriptsAreNotRunWhenScoringTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-unrun-" + Guid.NewGuid());
    private readonly string _before = Directory.GetCurrentDirectory();

    public ScriptsAreNotRunWhenScoringTests()
    {
        Directory.CreateDirectory(Path.Combine(_root, ".mloop", "scripts", "preprocess"));
        Directory.CreateDirectory(Path.Combine(_root, "datasets"));
        Directory.SetCurrentDirectory(_root);
        File.WriteAllText("mloop.yaml", "project: test\nmodels:\n  default:\n    task: regression\n    label: y\n");
        File.WriteAllLines("datasets/train.csv", Enumerable.Range(0, 80).Select(i => $"{100 + i * 7 % 83},{i % 9},{3 * (i * 7 % 83) + i % 9}").Prepend("a,b,y"));
    }

    public void Dispose()
    {
        Directory.SetCurrentDirectory(_before);
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { }
    }

    private const string Convert = "foreach (var r in rows) r[\"a\"] = (double.Parse(r[\"a\"], CultureInfo.InvariantCulture) * 2).ToString(CultureInfo.InvariantCulture);";

    private static void Script(string body) => File.WriteAllText(".mloop/scripts/preprocess/01_step.cs", $$"""
        using System.Globalization;
        using System.Linq;
        using System.Threading.Tasks;
        using MLoop.Extensibility.Preprocessing;
        public class Step : IPreprocessingScript
        {
            public async Task<string> ExecuteAsync(PreprocessContext context)
            {
                var rows = (await context.Csv.ReadAsync(context.InputPath)).ToList();
                {{body}}
                return await context.Csv.WriteAsync(System.IO.Path.Combine(context.OutputDirectory, "01_out.csv"), rows);
            }
        }
        """);

    private static async Task<string> RunAsync(params string[] args)
    {
        var (exit, stdout, stderr) = await CliRunner.RunAsync(args);
        Assert.True(exit == 0, stderr);
        return string.Join(' ', (stdout + " " + stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
    }

    private static Task<string> TrainAsync() => RunAsync("train", "datasets/train.csv", "--time", "10", "--max-trials", "4", "--no-promote");

    [Fact]
    public async Task A_script_that_changed_values_is_named_unless_the_file_is_prepared()
    {
        Script(Convert);
        await TrainAsync();

        foreach (var command in new[] { "predict", "evaluate" })
        {
            string[] line = command == "predict" ? ["predict", "datasets/train.csv", "--experiment", "exp-001"] : ["evaluate", "exp-001", "datasets/train.csv"];
            Assert.Contains("01_step.cs", await RunAsync(line), StringComparison.Ordinal);
        }
        Assert.Contains("01_step.cs", await RunAsync("explain", "exp-001", "--data", "datasets/train.csv", "--repeats", "1"), StringComparison.Ordinal);

        await RunAsync("preprocess", "datasets/train.csv", "-o", "datasets/prepared.csv");
        Assert.DoesNotContain("scripts", await RunAsync("predict", "datasets/prepared.csv", "--experiment", "exp-001"), StringComparison.Ordinal);

        // Edited since: the prepared file is no longer what the model was trained on.
        Script(Convert.Replace("* 2", "* 3"));
        await RunAsync("preprocess", "datasets/train.csv", "-o", "datasets/prepared.csv");
        Assert.Contains("other scripts", await RunAsync("predict", "datasets/prepared.csv", "--experiment", "exp-001"), StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_script_that_only_leaves_rows_out_is_not_mentioned()
    {
        Script("rows = rows.Where(r => r[\"b\"] != \"4\").ToList();");
        await TrainAsync();
        Assert.DoesNotContain("01_step.cs", await RunAsync("predict", "datasets/train.csv", "--experiment", "exp-001"), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Training_on_a_prepared_file_does_not_convert_it_twice()
    {
        Script(Convert);
        await RunAsync("preprocess", "datasets/train.csv", "-o", "datasets/prepared.csv");
        var (exit, _, why) = await CliRunner.RunAsync("train", "datasets/prepared.csv", "--time", "10", "--max-trials", "4");
        Assert.Equal(1, exit);
        Assert.Contains("datasets/train.csv", why.ReplaceLineEndings(""), StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_prepared_file_a_second_run_leaves_alone_is_trained_on_and_remembered()
    {
        Script("foreach (var r in rows) if (double.Parse(r[\"a\"], CultureInfo.InvariantCulture) > 150) r[\"a\"] = \"150\";");
        await RunAsync("preprocess", "datasets/train.csv", "-o", "datasets/prepared.csv");
        await RunAsync("train", "datasets/prepared.csv", "--time", "10", "--max-trials", "4", "--no-promote");
        Assert.Contains("01_step.cs", await RunAsync("predict", "datasets/train.csv", "--experiment", "exp-001"), StringComparison.Ordinal);
    }
}
