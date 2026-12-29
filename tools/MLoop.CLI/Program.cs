using System.CommandLine;
using DotNetEnv;
using MLoop.CLI.Commands;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.CLI.Infrastructure.Update;
using Spectre.Console;

namespace MLoop.CLI;

/// <summary>
/// MLoop CLI Entry Point
/// </summary>
internal class Program
{
    static int Main(string[] args)
    {
        // Numbers in messages and in --json are read by scripts and compared across machines.
        // Pin the formatting culture before anything is produced, so the host's locale is not
        // part of the output contract.
        MLoop.Core.Globalization.OutputCulture.Pin();

        // A Windows console writes its OEM code page (949 on Korean Windows), where «—» and «✓» are «?»: write UTF-8 for the run.
        using var consoleEncoding = MLoop.Core.Globalization.ConsoleEncoding.Utf8OnWindows();

        // Register the DeepLearning module for object-detection etc. tasks.
        // Production wiring: only apps that reference + register MLoop.Core.DeepLearning
        // get DL support; tabular-only consumers never pull it in.
        MLoop.Core.Training.DeepLearningRegistry.Register(new MLoop.Core.DeepLearning.DeepLearningModule());

        // Remove what an earlier update had to leave behind because it was running (Windows only)
        UpdateChecker.CleanupOldBinary();

        // Load .env file from the project root, when one is present.
        var projectRoot = FindProjectRoot();
        if (projectRoot != null)
        {
            var envPath = Path.Combine(projectRoot, ".env");
            if (File.Exists(envPath))
            {
                Env.Load(envPath);
            }
        }
        var rootCommand = BuildRootCommand();

        // A bare `mloop` shows the banner, which lists the commands as `--help` does; parsing an empty line
        // would add "Required command was not provided" and the same list again.
        int exitCode;
        if (args.Length == 0)
        {
            ConsoleWidth.OrDefault(AnsiConsole.Console);
            DisplayBanner();
            exitCode = 0;
        }
        else
        {
            exitCode = Execute(rootCommand, args);
        }

        // Lazy update check (skip for update command itself)
        var firstArg = args.Length > 0 ? args[0] : null;
        if (firstArg != "update")
        {
            try
            {
                var checkTask = Task.Run(() => UpdateChecker.CheckForUpdateAsync());
                if (checkTask.Wait(TimeSpan.FromSeconds(2)))
                {
                    var info = checkTask.Result;
                    if (info?.UpdateAvailable == true)
                    {
                        // Diagnostics must never pollute stdout: machine-readable outputs
                        // (`mloop token -q`, `mloop predict --json`) are consumed via stdout capture
                        // (e.g. the documented `export MLOOP_TOKEN=$(mloop token -q)`), and an update
                        // notice appended there corrupts the token/JSON. Route to stderr.
                        var stderr = ConsoleWidth.OrDefault(AnsiConsole.Create(new AnsiConsoleSettings
                        {
                            Out = new AnsiConsoleOutput(Console.Error)
                        }));
                        stderr.WriteLine();
                        stderr.MarkupLine($"[yellow]A new version (v{info.LatestVersion}) is available. Run 'mloop update' to upgrade.[/]");
                    }
                }
            }
            catch
            {
                // Silently ignore update check failures
            }
        }

        return exitCode;
    }

    /// <summary>
    /// A model name that cannot be a directory name — <c>--name ../x</c> — reaches here from whichever command resolved it
    /// (<see cref="MLoop.Core.Storage.ModelName.Resolve"/> is the gate and throws). One answer for all of them: the reason and
    /// the way out, not a stack trace.
    /// </summary>
    private static int ReportInvalidModelName(MLoop.Core.Storage.InvalidModelNameException ex)
    {
        Infrastructure.Diagnostics.ErrorConsole.Error(ex.Message, "Choose a name of lowercase letters, digits and single hyphens, e.g. --name my-model.");
        return 1;
    }

    /// <summary>What no command caught: its message, as every other failure is told. A run that was stopped says nothing more.</summary>
    private static int ReportUnexpected(Exception ex)
    {
        if (ex is not OperationCanceledException)
            Infrastructure.Diagnostics.ErrorSuggestions.DisplayError(ex);
        return 1;
    }

    /// <summary>
    /// How the command is run: `train` is given time to record its experiment after Ctrl-C; every other command keeps the library's two
    /// seconds, which a command that does not watch for the stop would otherwise only sit out.
    /// </summary>
    private static InvocationConfiguration InvocationFor(ParseResult parseResult)
    {
        // The library's own handler prints a stack trace, and --json would have no reason in its document.
        var configuration = new InvocationConfiguration { EnableDefaultExceptionHandler = false };
        if (parseResult.CommandResult.Command.Name == "train")
            configuration.ProcessTerminationTimeout = TrainCommand.StopGrace;
        return configuration;
    }

    /// <summary>
    /// An argument that starts with <c>@</c> is a value. By default the parser puts the lines of the file it names in its place, so
    /// <c>--drop @notes.txt</c>, the list file of <c>features select</c>, became the first column of the list and stray arguments.
    /// </summary>
    private static readonly ParserConfiguration ParserSettings = new() { ResponseFileTokenReplacer = null };

    /// <summary>
    /// Parses and dispatches, factored out for the same reason <see cref="BuildRootCommand"/> is:
    /// a test that reached for <c>Parse(args).Invoke()</c> directly would be exercising a
    /// hand-rolled copy of this dispatch, and the exit that only exists here — a command line that
    /// fails to parse, where no command action ever runs — would be the half the copy omits.
    /// </summary>
    internal static int Execute(RootCommand rootCommand, string[] args)
    {
        ConsoleWidth.OrDefault(AnsiConsole.Console);
        var parseResult = rootCommand.Parse(args, ParserSettings);

        if (ReportIfUnrunnable(parseResult, args) is { } refused)
            return refused;
        using var document = JsonDocumentFor(args);
        try
        {
            return JsonOutputScope.Ended(document, parseResult.Invoke(InvocationFor(parseResult)));
        }
        catch (MLoop.Core.Storage.InvalidModelNameException ex)
        {
            return ReportInvalidModelName(ex);
        }
        catch (Exception ex)
        {
            return ReportUnexpected(ex);
        }
    }

    /// <summary>
    /// The awaiting form of <see cref="Execute"/>. Both exist because <c>Main</c> is synchronous
    /// while a test that drives a command wants to await it; the decision they share is factored
    /// into <see cref="ReportIfUnrunnable"/> rather than written twice, since a difference between
    /// the two would be a difference between what tests exercise and what users run.
    /// </summary>
    internal static async Task<int> ExecuteAsync(RootCommand rootCommand, string[] args)
    {
        ConsoleWidth.OrDefault(AnsiConsole.Console);
        var parseResult = rootCommand.Parse(args, ParserSettings);

        if (ReportIfUnrunnable(parseResult, args) is { } refused)
            return refused;
        using var document = JsonDocumentFor(args);
        try
        {
            return JsonOutputScope.Ended(document, await parseResult.InvokeAsync(InvocationFor(parseResult)));
        }
        catch (MLoop.Core.Storage.InvalidModelNameException ex)
        {
            return ReportInvalidModelName(ex);
        }
        catch (Exception ex)
        {
            return ReportUnexpected(ex);
        }
    }

    /// <summary>
    /// With <c>--json</c>, every failure a command reports reaches stdout as a document, also one it reports before opening a scope
    /// of its own (an unknown id, no data file). A command that wrote a document of its own is left as it is.
    /// </summary>
    private static JsonOutputScope? JsonDocumentFor(string[] args) => JsonError.WasRequested(args) ? new JsonOutputScope() : null;

    /// <summary>
    /// The exits decided before any command action starts: a line the parser rejected, and a line
    /// it accepted that says something the caller did not write. Returns the exit code for those,
    /// or null when the command line is the one the caller meant and should simply run.
    /// </summary>
    private static int? ReportIfUnrunnable(ParseResult parseResult, string[] args)
    {
        if (parseResult.Errors.Count > 0)
            return ParseFailureReport.Report(parseResult, args);

        var optionLike = OptionLikeArgumentCheck.Find(parseResult);

        return optionLike is null
            ? null
            : OptionLikeArgumentCheck.Report(parseResult, args, optionLike);
    }

    /// <summary>
    /// The full command tree, factored out so tests parse the exact same tree <c>Main</c> runs
    /// against rather than a hand-maintained copy that could drift from it (see
    /// <c>ReadmeCommandContractTests</c>).
    /// </summary>
    internal static RootCommand BuildRootCommand()
    {
        var root = new RootCommand("MLoop - A modern CLI tool for ML.NET with filesystem-based MLOps")
        {
            // Phase 1 Commands (MVP)
            InitCommand.Create(),
            TrainCommand.Create(),
            PredictCommand.Create(),
            PreprocessCommand.Create(),
            ListCommand.Create(),
            LogsCommand.Create(),
            FeedbackCommand.Create(),
            SampleCommand.Create(),
            TriggerCommand.Create(),
            DriftCommand.Create(),
            CompareCommand.Create(),
            PromoteCommand.Create(),
            RollbackCommand.Create(),
            RetrainCommand.Create(),
            ThresholdCommand.Create(),
            CalibrateCommand.Create(),
            ExplainCommand.Create(),
            ExportCommand.Create(),
            InfoCommand.Create(),
            AnalyzeCommand.Create(),
            DetectCommand.Create(),
            EvaluateCommand.Create(),
            ValidateCommand.Create(),
            NewCommand.Create(),
            StatusCommand.Create(),

            // Phase 2 Commands
            new ServeCommand(),
            new TokenCommand(),  // Issue JWT bearer tokens for the serve API
            new PrepCommand(),  // Data preprocessing pipeline
            new FeaturesCommand(),  // Feature selection policy (mloop.yaml)

            // Phase 4: Production Deployment
            DockerCommand.Create(),

            // Runtime Management
            RuntimeCommand.Create(),

            // Pretrained encoders
            EncoderCommand.Create(),
            EmbedCommand.Create(),

            // Utility
            UpdateCommand.Create(),
        };
        CommandGroups.UseInHelpOf(root);
        return root;
    }

    private static void DisplayBanner()
    {
        AnsiConsole.Write(
            new FigletText("MLoop")
                .LeftJustified()
                .Color(Color.Blue));

        AnsiConsole.MarkupLine($"[grey]v{MLoop.Ops.MLoopVersion.Current} - ML.NET CLI Tool[/]");
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("[yellow]Clean Data In, Trained Model Out - That's It.[/]");
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("Usage: [blue]mloop[/] [[command]] [[options]]");
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("Commands:");

        // Listed from the command tree itself, so the banner cannot advertise a command that is not
        // registered or leave out one that is; grouped as `mloop --help` groups them.
        var groups = CommandGroups.Of(BuildRootCommand()).ToList();
        var width = groups.SelectMany(g => g.Commands).Max(c => c.Name.Length) + 2;
        foreach (var (heading, commands) in groups)
        {
            AnsiConsole.MarkupLine($"[yellow]{Markup.Escape(heading)}[/]");
            foreach (var command in commands)
            {
                AnsiConsole.MarkupLine(
                    $"  [green]{command.Name.PadRight(width)}[/]{Markup.Escape(CommandGroups.FirstSentence(command.Description))}");
            }
        }
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("Use [blue]mloop [[command]] --help[/] for more information about a command.");
    }

    /// <summary>
    /// Find project root by looking for .env or .git directory
    /// </summary>
    private static string? FindProjectRoot()
    {
        var current = Directory.GetCurrentDirectory();
        while (current != null)
        {
            if (File.Exists(Path.Combine(current, ".env")) ||
                Directory.Exists(Path.Combine(current, ".git")))
            {
                return current;
            }

            var parent = Directory.GetParent(current);
            current = parent?.FullName;
        }
        return null;
    }
}
