using System.CommandLine;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.Preprocessing;
using MLoop.Core.Scripting;
using MLoop.Core.Storage;
using MLoop.Extensibility;
using MLoop.Extensibility.Preprocessing;
using MLoop.Ops;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop preprocess - Executes preprocessing scripts on data
/// </summary>
public static class PreprocessCommand
{
    public static Command Create()
    {
        var inputFileArg = new Argument<string?>("input-file")
        {
            Description = "Path to input data file (defaults to datasets/train.csv if omitted)",
            Arity = ArgumentArity.ZeroOrOne
        };

        var outputOption = new Option<string?>("--output", "-o")
        {
            Description = "Output path for preprocessed data (defaults to .mloop/temp/preprocess/)"
        };

        var labelOption = new Option<string?>("--label", "-l")
        {
            Description = "Label column name (optional, passes to preprocessing context)"
        };

        var command = new Command(
            "preprocess",
            "Run your own C# preprocessing scripts. They live in .mloop/scripts/preprocess/, implement IPreprocessingScript and run "
            + "in name order, each on the last one's output; for built-in steps without code, use prep.");
        command.Arguments.Add(inputFileArg);
        command.Options.Add(outputOption);
        command.Options.Add(labelOption);

        command.SetAction((parseResult) =>
        {
            var inputFile = parseResult.GetValue(inputFileArg);
            var output = parseResult.GetValue(outputOption);
            var labelColumn = parseResult.GetValue(labelOption);
            return ExecuteAsync(inputFile, output, labelColumn);
        });

        return command;
    }

    private static async Task<int> ExecuteAsync(
        string? inputFile,
        string? output,
        string? labelColumn)
    {
        try
        {
            // Initialize components
            var fileSystem = new FileSystemManager();
            var projectDiscovery = new ProjectDiscovery(fileSystem);

            // Find project root
            string projectRoot;
            try
            {
                projectRoot = projectDiscovery.FindRoot();
            }
            catch (InvalidOperationException)
            {
                ErrorConsole.Error(
                    ProjectDiscovery.NotInsideProjectCause,
                    ProjectDiscovery.NotInsideProjectGuidance);
                return 1;
            }

            return await ExecuteScriptsAsync(projectRoot, inputFile, output, labelColumn);
        }
        catch (InvalidOperationException ex)
        {
            ErrorConsole.Error(Markup.Escape(ex.Message));
            return 1;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "preprocessing");
            return 1;
        }
    }

    private static async Task<int> ExecuteScriptsAsync(
        string projectRoot,
        string? inputFile,
        string? output,
        string? labelColumn)
    {
        // Initialize preprocessing engine
        var logger = new NoticeLogger();
        var preprocessingEngine = new PreprocessingEngine(projectRoot, logger);

        // Check if preprocessing scripts exist
        if (!preprocessingEngine.HasPreprocessingScripts())
        {
            AnsiConsole.MarkupLine("[yellow]No preprocessing scripts found[/]");
            ValueLine.Write("[grey]Create scripts in: [/]", preprocessingEngine.GetPreprocessingDirectory());
            AnsiConsole.MarkupLine("[grey]Scripts should be named: 01_*.cs, 02_*.cs, etc.[/]");
            return 0;
        }

        // Resolve input file path (Convention: datasets/train.csv)
        var fileSystem = new FileSystemManager();
        string resolvedInputFile;

        if (string.IsNullOrEmpty(inputFile))
        {
            // data.train of mloop.yaml, else datasets/train.csv
            var found = ProjectDataFiles.Resolve(
                DatasetRole.Train, await new ConfigLoader(fileSystem, new ProjectDiscovery(fileSystem)).LoadUserConfigAsync(), projectRoot, new DatasetDiscovery(fileSystem));

            if (found.Path == null)
            {
                ErrorConsole.Error(
                    Markup.Escape(found.NotFoundMessage(DatasetRole.Train, "input file")),
                    "Create datasets/train.csv, set data.train in mloop.yaml, or specify a file: mloop preprocess <input-file>");
                return 1;
            }

            resolvedInputFile = found.Path;
            ValueLine.Write("[green]✓[/] Auto-detected: ", Path.GetRelativePath(projectRoot, resolvedInputFile));
        }
        else
        {
            // Validate explicit input file
            resolvedInputFile = ProjectPaths.Resolve(inputFile, projectRoot);

            if (!TabularDataFile.Exists(resolvedInputFile))
            {
                ErrorConsole.Error($"Input file not found: {resolvedInputFile}", ErrorConsole.PathNotFoundTip(projectRoot));
                return 1;
            }

            ValueLine.Write("[green]✓[/] Using input file: ", Path.GetRelativePath(projectRoot, resolvedInputFile));

            // A data file in another format (Excel, Parquet, JSON, TSV) is read as a table by the scripts.
            resolvedInputFile = await TabularDataFile.AsCsvAsync(resolvedInputFile);
        }

        AnsiConsole.WriteLine();

        // The engine narrates each script and the end of the run; a spinner around it only repeated
        // that ("Running preprocessing scripts..." and "Preprocessing complete!" twice over).
        var outputPath = await preprocessingEngine.ExecuteAsync(resolvedInputFile, labelColumn);

        ValueLine.Write("[green]✓[/] Output: ", Path.GetRelativePath(projectRoot, outputPath));

        // Copy to specified output location if provided
        if (!string.IsNullOrEmpty(output))
        {
            var resolvedOutput = ProjectPaths.Resolve(output, projectRoot);

            var outputDir = Path.GetDirectoryName(resolvedOutput);
            if (!string.IsNullOrEmpty(outputDir))
            {
                Directory.CreateDirectory(outputDir);
            }

            File.Copy(outputPath, resolvedOutput, overwrite: true);
            outputPath = resolvedOutput;
            ValueLine.Write("[green]✓[/] Copied to: ", Path.GetRelativePath(projectRoot, resolvedOutput));
        }

        // Known by what it holds, so a command that scores it does not say its rows still need the scripts.
        await PreparedFiles.RecordScriptsAsync(projectRoot, resolvedInputFile, outputPath);

        AnsiConsole.WriteLine();

        return 0;
    }
}

