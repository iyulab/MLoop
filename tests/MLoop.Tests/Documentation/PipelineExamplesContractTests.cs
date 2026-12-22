using System.Text.RegularExpressions;
using MLoop.CLI;
using MLoop.CLI.Commands;
using MLoop.Core.Models;
using MLoop.Ops.ML;
using YamlDotNet.RepresentationModel;

namespace MLoop.Tests.Documentation;

/// <summary>
/// The CI example in <c>docs/examples/pipeline</c> - a workflow, the serving machine's sync script and the page that explains them -
/// keeps its promises: the workflow is YAML, every <c>mloop</c> command in them parses against the real command tree, the JSON
/// fields the two files read with <c>jq</c> are the ones the tool writes, and the paths they commit and copy are where the tool
/// writes.
/// </summary>
/// <remarks>
/// The README and the guide hold their commands to the grammar in <see cref="ReadmeCommandContractTests"/>; these files live
/// elsewhere and wrap their commands in YAML and shell, so a command could be renamed or lose an option and the example
/// would go on being copied. The syntax is what this can check - that the example runs end to end is shown by running it,
/// and the part a parse cannot see is the shape of the JSON a step reads and the folders it moves, pinned below.
/// </remarks>
public class PipelineExamplesContractTests
{
    private static readonly string Directory = Path.Combine(RepoSourceTree.RepoRoot, "docs", "examples", "pipeline");

    /// <summary>The files that show <c>mloop</c> commands (the sync script runs none: it moves files).</summary>
    private static readonly string[] Files = ["README.md", "retrain.yml"];

    private static string[] Lines(string file) => File.ReadAllLines(Path.Combine(Directory, file));

    private static string Text(string file) => string.Join('\n', Lines(file));

    public static IEnumerable<object[]> Commands() =>
        Files
            .SelectMany(file => ReadmeCommandContractTests.ExtractCommands(Lines(file)).Select(command => (file, command)))
            .DistinctBy(x => x.command)
            .Select(x => new object[] { x.file, x.command });

    [Theory]
    [MemberData(nameof(Commands))]
    public void Example_parses_without_error(string file, string commandLine)
    {
        var args = ReadmeCommandContractTests.Tokenize(commandLine).Skip(1).ToArray();
        var result = Program.BuildRootCommand().Parse(args);

        Assert.True(result.Errors.Count == 0,
            $"{file} example \"{commandLine}\" failed to parse: " + string.Join("; ", result.Errors.Select(e => e.Message)));
    }

    [Fact]
    public void Every_file_shows_commands_and_the_scan_sees_them()
    {
        // A file reshaped so that no line begins with `mloop ` would leave every case above vacuously passing.
        foreach (var file in Files)
            Assert.True(ReadmeCommandContractTests.ExtractCommands(Lines(file)).Count > 0, $"{file}: no `mloop ...` command lines found.");
        Assert.Contains(ReadmeCommandContractTests.ExtractCommands(Lines("retrain.yml")), c => c.StartsWith("mloop retrain", StringComparison.Ordinal));
    }

    [Fact]
    public void The_check_catches_a_command_the_tool_does_not_have()
    {
        // The shape it polices: an option that was renamed away.
        var broken = Program.BuildRootCommand().Parse(ReadmeCommandContractTests.Tokenize("mloop retrain --model default").Skip(1).ToArray());
        Assert.NotEmpty(broken.Errors);
    }

    [Fact]
    public void The_workflow_is_yaml_with_a_job_that_has_steps()
    {
        var stream = new YamlStream();
        using (var reader = new StringReader(Text("retrain.yml")))
            stream.Load(reader);

        var root = Assert.IsType<YamlMappingNode>(stream.Documents[0].RootNode);
        var jobs = Assert.IsType<YamlMappingNode>(root.Children[new YamlScalarNode("jobs")]);
        var job = Assert.IsType<YamlMappingNode>(jobs.Children.Values.First());
        var steps = Assert.IsType<YamlSequenceNode>(job.Children[new YamlScalarNode("steps")]);
        Assert.True(steps.Children.Count >= 4);
    }

    [Fact]
    public void The_fields_the_workflow_reads_with_jq_are_the_ones_retrain_json_writes()
    {
        // `.outcome`, `.reason`, `.turn`: the turn's record, which `mloop retrain --json` prints.
        var fields = Lines("retrain.yml").Where(l => l.Contains("jq ", StringComparison.Ordinal))
            .SelectMany(l => Regex.Matches(l, "'(?<program>[^']*)'").Select(m => m.Groups["program"].Value))
            .SelectMany(program => Regex.Matches(program, @"\.(?<field>[A-Za-z]\w*)").Select(m => m.Groups["field"].Value))
            .Distinct().ToList();
        Assert.Superset(new HashSet<string> { "outcome", "reason", "turn" }, fields.ToHashSet());
        foreach (var field in fields)
            Assert.True(typeof(MLoop.Ops.Retraining.TurnRecord).GetProperties().Any(p => string.Equals(p.Name, field, StringComparison.OrdinalIgnoreCase)),
                $"retrain.yml reads .{field}, which a turn's record does not have");
    }

    [Fact]
    public void The_paths_the_two_files_move_are_where_the_tool_writes()
    {
        // The workflow commits the models and the turns' files; the sync script copies them back and the log and feedback up.
        var workflow = Text("retrain.yml");
        var turnFiles = MLoop.Ops.Retraining.RetrainingTurn.FilesRoot.Replace('\\', '/');
        Assert.Contains($"git add {MLoop.Core.Storage.ExperimentLayout.ModelsDirectory} {turnFiles}", workflow);

        var sync = Text("sync-serving.sh");
        Assert.Contains($"{turnFiles}/", sync);
        Assert.Contains($"/{MLoop.Core.Storage.ExperimentLayout.ModelsDirectory}/*/", sync);
        Assert.Contains($"production/{MLoop.Core.Storage.ExperimentLayout.MetadataFileName}", sync);
        // The swap is the slot's own protocol: the incoming and retired folders the next promotion recovers from.
        Assert.EndsWith(Path.GetFileName(MLoop.Core.Storage.ProductionSlot.IncomingPath("/p/production")), "production.incoming");
        Assert.EndsWith(Path.GetFileName(MLoop.Core.Storage.ProductionSlot.RetiredPath("/p/production")), "production.retired");
        Assert.Contains("production.incoming", sync);
        Assert.Contains("production.retired", sync);
        // `jq -r .experimentId`: the production pointer's field.
        Assert.Contains(".experimentId", sync);
        Assert.NotNull(typeof(MLoop.Core.Storage.ProductionMetadata).GetProperty("ExperimentId"));
    }
}
