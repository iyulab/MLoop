using MLoop.CLI.Commands.Policy;
using MLoop.Core.Preprocessing;
using MLoop.Tests.Common;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>mloop prep plan --set</c> writes a step only when the step can run: a filter without its condition was recorded as a success and failed the next training run.
/// </summary>
public sealed class PrepPlanDeclaresAnyStepTests : IDisposable
{
    private readonly string _workspace = Directory.CreateTempSubdirectory("mloop-prep-plan-").FullName;
    private readonly string _before = Directory.GetCurrentDirectory();

    public void Dispose()
    {
        Directory.SetCurrentDirectory(_before);
        Directory.Delete(_workspace, recursive: true);
    }

    private async Task InProjectAsync()
    {
        Directory.SetCurrentDirectory(_workspace);
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression", "--label", "y")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
    }

    // Every type the vocabulary has, so a new one is declared here or fails the count.
    private static readonly Dictionary<string, string[]> Declarations = new()
    {
        ["fill-missing"] = ["fill-missing:constant", "--columns", "a", "--value", "0"],
        ["normalize"] = ["normalize:z-score", "--columns", "a"],
        ["remove-columns"] = ["remove-columns", "--columns", "a"],
        ["rename-columns"] = ["rename-columns", "--map", "a:b,c:d"],
        ["replace-values"] = ["replace-values", "--columns", "a", "--values", "99"],
        ["drop-duplicates"] = ["drop-duplicates", "--columns", "a,b"],
        ["extract-date"] = ["extract-date", "--columns", "a"],
        ["parse-datetime"] = ["parse-datetime", "--columns", "a", "--format", "yyyy-MM-dd"],
        ["filter-rows"] = ["filter-rows", "--columns", "a", "--operator", "gte", "--value", "2026-08-01"],
        ["add-column"] = ["add-column", "--columns", "n", "--expression", "concat:a,b,-"],
        ["parse-korean-time"] = ["parse-korean-time", "--columns", "a"],
        ["parse-excel-date"] = ["parse-excel-date", "--columns", "a"],
        ["rolling"] = ["rolling:mean", "--columns", "a", "--window", "7"],
        ["resample"] = ["resample:mean", "--columns", "a", "--time-column", "t", "--window", "1H"],
        ["sample"] = ["sample", "--count", "100"],
        ["explode"] = ["explode", "--columns", "a"],
        ["split-list"] = ["split-list", "--columns", "a"],
        ["join-aggregate"] = ["join-aggregate", "--file", "o.csv", "--on", "a", "--aggregates", "b:sum:total"],
    };

    [Fact]
    public async Task EveryStepTypeCanBeDeclared_AndWhatWasDeclaredValidates()
    {
        Assert.Equal(PrepStepRules.CanonicalNames.Order(), Declarations.Keys.Order());
        await InProjectAsync();
        foreach (var (type, arguments) in Declarations)
        {
            var run = await CliRunner.RunAsync(["prep", "plan", "--set", .. arguments, "--json"]);
            Assert.True(run.ExitCode == 0, type + run.Stdout + run.Stderr);
        }
        var files = new MLoop.Ops.FileSystem.FileSystemManager();
        var config = await new MLoop.Ops.Configuration.ConfigLoader(files, new MLoop.Ops.FileSystem.ProjectDiscovery(files)).LoadUserConfigAsync();
        var prep = config.Models["default"].Prep!;
        Assert.Equal(Declarations.Count, prep.Count);
        Assert.Empty(prep.SelectMany(PrepStepRules.Problems));
        Assert.Equal(["a", "b"], prep.Single(s => s.Type == "drop-duplicates").KeyColumns);
        Assert.Equal(("a", "gte", "2026-08-01"), prep.Where(s => s.Type == "filter-rows").Select(s => (s.Column, s.Operator, s.Value)).Single());
        Assert.Equal("b", prep.Single(s => s.Type == "rename-columns").Mapping!["a"]);
        Assert.Equal(7, prep.Single(s => s.Type == "rolling").WindowSize);
    }

    [Theory]
    [InlineData("'filter-rows' requires 'operator'", "--set", "filter-rows", "--columns", "month")]
    [InlineData("'extract-date' requires 'column'", "--set", "extract-date")]
    [InlineData("works on one column", "--set", "filter-rows", "--columns", "a,b", "--operator", "gt", "--value", "1")]
    [InlineData("--operator belongs to --set filter-rows", "--set", "normalize", "--columns", "a", "--operator", "gt")]
    [InlineData("a number of rows", "--set", "rolling", "--columns", "a", "--window", "1H")]
    [InlineData("--map reads old:new", "--set", "rename-columns", "--map", "a")]
    [InlineData("give the step with --set", "--operator", "gt")]
    public async Task AStepThatCannotRun_IsRefusedAndNothingIsWritten(string says, params string[] arguments)
    {
        await InProjectAsync();
        var before = File.ReadAllText("mloop.yaml");
        var run = await CliRunner.RunAsync(["prep", "plan", .. arguments]);
        Assert.Equal(1, run.ExitCode);
        Assert.Contains(says, (run.Stdout + run.Stderr).ReplaceLineEndings(" "), StringComparison.Ordinal);
        Assert.Equal(before, File.ReadAllText("mloop.yaml"));
    }

    [Fact]
    public void AColumnIsHeldFromBothSides_AndTheSameComparisonAgainCorrectsIt()
    {
        List<PrepStep> steps = [];
        foreach (var (op, value) in new[] { ("gte", "1"), ("lt", "9"), ("gte", "2") })
            PrepPlanEditor.SetStep(steps, new PrepStep { Type = "filter-rows", Column = "a", Operator = op, Value = value });
        Assert.Equal(["gte 2", "lt 9"], steps.Select(s => $"{s.Operator} {s.Value}"));
    }
}
