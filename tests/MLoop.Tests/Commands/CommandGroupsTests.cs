using MLoop.CLI;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>mloop --help</c> lists the commands by where a project uses them (<see cref="CommandGroups"/>). A command registered without a
/// place in a group would be missing from that listing, so the groups are held to the command tree <c>Main</c> runs.
/// </summary>
public class CommandGroupsTests
{
    private static List<string> VisibleCommands() =>
        Program.BuildRootCommand().Subcommands.Where(c => !c.Hidden).Select(c => c.Name).ToList();

    [Fact]
    public void Every_command_has_one_place_and_every_place_names_a_command()
    {
        var placed = CommandGroups.All.SelectMany(g => g.Commands).ToList();

        Assert.Empty(placed.GroupBy(n => n).Where(g => g.Count() > 1).Select(g => g.Key));
        Assert.Empty(VisibleCommands().Except(placed));
        Assert.Empty(placed.Except(VisibleCommands()));
    }

    [Fact]
    public async Task The_root_help_lists_every_command_once_under_its_group_in_order()
    {
        var (exitCode, stdout, _) = await CliRunner.RunAsync("--help");

        Assert.Equal(0, exitCode);
        var lines = stdout.Split('\n').Select(l => l.TrimEnd('\r')).ToList();
        var headings = CommandGroups.All.Select(g => lines.IndexOf($"{g.Heading}:")).ToList();
        Assert.DoesNotContain(-1, headings);
        Assert.Equal(headings.OrderBy(i => i), headings);
        foreach (var (heading, commands) in CommandGroups.All)
        {
            var start = lines.IndexOf($"{heading}:");
            var rows = lines.Skip(start + 1).TakeWhile(l => l.StartsWith("  ", StringComparison.Ordinal))
                .Select(l => l.Trim().Split(' ')[0]).ToList();
            Assert.Equal(commands, rows);
        }
    }

    [Fact]
    public async Task The_root_help_keeps_each_command_to_one_80_column_line()
    {
        var (_, stdout, _) = await CliRunner.RunAsync("--help");

        Assert.DoesNotContain(stdout.Split('\n').Select(l => l.TrimEnd('\r')), l => l.Length > 80);
    }

    [Fact]
    public async Task A_commands_own_help_is_left_to_the_default()
    {
        var (exitCode, stdout, _) = await CliRunner.RunAsync("train", "--help");

        Assert.Equal(0, exitCode);
        Assert.Contains("train [<data-file>] [options]", stdout, StringComparison.Ordinal);
        Assert.DoesNotContain("Start a project:", stdout, StringComparison.Ordinal);
    }
}
