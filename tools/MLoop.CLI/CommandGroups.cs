using System.CommandLine;
using System.CommandLine.Help;
using System.CommandLine.Invocation;

namespace MLoop.CLI;

/// <summary>
/// The commands in the order a project uses them — from starting a project to retraining what production learned — which
/// <c>mloop --help</c> and the banner of a bare <c>mloop</c> list them by. One place, so the two listings cannot disagree, and a
/// command added without a place here fails its test instead of falling to the end of a flat list.
/// </summary>
internal static class CommandGroups
{
    public static readonly IReadOnlyList<(string Heading, string[] Commands)> All =
    [
        ("Start a project", ["init", "status", "validate"]),
        ("Look at the data", ["info", "analyze", "detect", "prep", "preprocess", "features"]),
        ("Train and judge", ["train", "list", "evaluate", "explain", "compare", "threshold", "calibrate"]),
        ("Put a model in production", ["promote", "rollback", "export", "docker"]),
        ("Answer with it", ["predict", "serve", "token"]),
        ("Watch it and retrain", ["logs", "feedback", "drift", "trigger", "retrain", "sample"]),
        ("Pretrained encoders", ["encoder", "embed"]),
        ("The tool itself", ["new", "runtime", "update"]),
    ];

    /// <summary>The root's visible commands, group by group, in <see cref="All"/>'s order.</summary>
    public static IEnumerable<(string Heading, IReadOnlyList<Command> Commands)> Of(Command root)
    {
        var byName = root.Subcommands.Where(c => !c.Hidden).ToDictionary(c => c.Name, StringComparer.Ordinal);
        foreach (var (heading, names) in All)
            yield return (heading, names.Where(byName.ContainsKey).Select(name => byName[name]).ToList());
    }

    /// <summary>
    /// Lists the root's commands by group in its <c>--help</c>; a command's own help is left to the default. The root's rows carry
    /// each command's first sentence, as the banner does — the whole description is in <c>mloop &lt;command&gt; --help</c>.
    /// </summary>
    public static void UseInHelpOf(RootCommand root)
    {
        if (root.Options.OfType<HelpOption>().FirstOrDefault() is not { Action: { } original } help)
            return;
        help.Action = new RootHelp(original);
    }

    /// <summary>The root's help, written here; any other command's goes to the action it had.</summary>
    private sealed class RootHelp(CommandLineAction original) : SynchronousCommandLineAction
    {
        // As the help action it replaces: asking for help is not a call that lacks its required arguments.
        public override bool ClearsParseErrors => original.ClearsParseErrors;

        public override int Invoke(ParseResult parseResult)
        {
            if (parseResult.CommandResult.Command is not RootCommand root)
                return original is SynchronousCommandLineAction synchronous
                    ? synchronous.Invoke(parseResult)
                    : ((AsynchronousCommandLineAction)original).InvokeAsync(parseResult).GetAwaiter().GetResult();
            Write(root, parseResult.InvocationConfiguration.Output);
            return 0;
        }
    }

    /// <summary>The root's help: what MLoop is, how to call it, its options, and its commands by group.</summary>
    public static void Write(RootCommand root, TextWriter output)
    {
        output.WriteLine("Description:");
        output.WriteLine($"  {root.Description}");
        output.WriteLine();
        output.WriteLine("Usage:");
        output.WriteLine($"  {root.Name} [command] [options]");
        output.WriteLine();
        var options = root.Options.Where(o => !o.Hidden)
            .Select(o => (Label: string.Join(", ", new[] { o.Name }.Concat(o.Aliases).Where(a => !a.StartsWith('/')).OrderBy(a => a.Length)), o.Description ?? ""))
            .ToList();
        var groups = Of(root).ToList();
        var width = Math.Max(options.Max(o => o.Label.Length), groups.SelectMany(g => g.Commands).Max(c => c.Name.Length)) + 2;
        output.WriteLine("Options:");
        foreach (var (label, description) in options)
            output.WriteLine($"  {label.PadRight(width)}{description}");
        output.WriteLine();
        foreach (var (heading, commands) in groups)
        {
            output.WriteLine($"{heading}:");
            foreach (var command in commands)
                output.WriteLine($"  {command.Name.PadRight(width)}{FirstSentence(command.Description)}");
            output.WriteLine();
        }
        output.WriteLine($"Run '{root.Name} [command] --help' for a command's arguments and options.");
    }

    /// <summary>A description's first sentence without its parenthetical: one line per command in a listing.</summary>
    public static string FirstSentence(string? description)
    {
        if (string.IsNullOrWhiteSpace(description))
            return string.Empty;
        var line = description.Split(Environment.NewLine.ToCharArray())[0].Trim();
        var end = line.IndexOf(". ", StringComparison.Ordinal);
        line = end > 0 ? line[..end] : line.TrimEnd('.');
        var aside = line.IndexOf(" (", StringComparison.Ordinal);
        return aside > 0 ? line[..aside] : line;
    }
}
