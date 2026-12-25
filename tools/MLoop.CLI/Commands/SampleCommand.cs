using System.CommandLine;
using System.CommandLine.Parsing;
using System.Text.Json;
using MLoop.CLI.Infrastructure;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.Storage;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;
using MLoop.Ops.Configuration;
using MLoop.Ops.Display;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// CLI command for sampling data.
/// Two modes: prediction log sampling (--name) and general CSV sampling (--from).
/// </summary>
public static class SampleCommand
{
    public static Command Create()
    {
        var command = new Command("sample", "Sample data from CSV files or prediction logs");

        command.Subcommands.Add(CreateCreateCommand());
        command.Subcommands.Add(CreateStatsCommand());

        return command;
    }

    private static Command CreateCreateCommand()
    {
        var nameOption = new Option<string?>("--name", "-n")
        {
            Description = "Model name to sample from (prediction log mode)"
        };

        var fromOption = new Option<string?>("--from")
        {
            Description = "Data file to sample from (general-purpose mode): CSV, TSV, JSON, Excel or Parquet; the sample is written as CSV"
        };

        var recordsOption = DataFileOptions.Records();

        var sizeOption = new Option<int>("--rows")
        {
            Description = "Number of rows to sample",
            DefaultValueFactory = _ => 1000
        };
        sizeOption.Aliases.Add("--size");
        sizeOption.AtLeastOne();

        var strategyOption = new Option<string>("--strategy")
        {
            Description = "Sampling strategy: random, head, stratified (CSV) / random, recent, feedback-priority, stratified, low-confidence (logs)",
            DefaultValueFactory = _ => "random"
        };

        var outputOption = new Option<string?>("--output", "-o")
        {
            Description = "Output CSV file path"
        };

        var labelOption = new Option<string?>("--label", "-l")
        {
            Description = "Label column for stratified sampling"
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Emit the sampling result as JSON to stdout (narration goes to stderr)"
        };

        var command = new Command("create", "Create a sampled dataset from CSV file or prediction logs");
        command.Options.Add(nameOption);
        command.Options.Add(fromOption);
        command.Options.Add(recordsOption);
        command.Options.Add(sizeOption);
        command.Options.Add(strategyOption);
        command.Options.Add(outputOption);
        command.Options.Add(labelOption);
        command.Options.Add(jsonOption);

        command.SetAction((parseResult) =>
        {
            var json = parseResult.GetValue(jsonOption);
            var modelName = parseResult.GetValue(nameOption);
            var fromPath = parseResult.GetValue(fromOption);
            var size = parseResult.GetValue(sizeOption);
            var strategy = parseResult.GetValue(strategyOption)!;
            var output = parseResult.GetValue(outputOption);
            var label = parseResult.GetValue(labelOption);
            var records = parseResult.GetValue(recordsOption);

            if (!string.IsNullOrEmpty(fromPath))
                return ExecuteFromCsvAsync(fromPath, size, strategy, output, label, json, records);

            if (!string.IsNullOrEmpty(modelName))
                return ExecuteCreateAsync(modelName, size, strategy, output, json);

            using var missingSource = json ? new JsonOutputScope() : null;
            ErrorConsole.Error(
                "Either --from <csv-file> or --name <model> is required.",
                "Examples: mloop sample create --from train.csv --rows 100, or mloop sample create --name default --rows 500");
            return Task.FromResult(1);
        });

        return command;
    }

    private static Command CreateStatsCommand()
    {
        var nameOption = new Option<string>("--name", "-n")
        {
            Description = "Model name",
            DefaultValueFactory = _ => ConfigDefaults.DefaultModelName
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Output in JSON format"
        };

        var command = new Command("stats", "Show sampling statistics for a model");
        command.Options.Add(nameOption);
        command.Options.Add(jsonOption);

        command.SetAction((parseResult) =>
        {
            var modelName = parseResult.GetValue(nameOption)!;
            var json = parseResult.GetValue(jsonOption);
            return ExecuteStatsAsync(modelName, json);
        });

        return command;
    }

    private static async Task<int> ExecuteFromCsvAsync(
        string fromPath,
        int rows,
        string strategyName,
        string? outputPath,
        string? labelColumn,
        bool jsonOutput,
        string? records = null)
    {
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;
        try
        {
            var csvStrategy = ParseCsvStrategy(strategyName);
            if (csvStrategy == null)
            {
                ErrorConsole.Error($"Unknown strategy '{strategyName}'", "Valid strategies for CSV: random, head, stratified");
                return 1;
            }

            // The project's, as every command's — or the working directory's outside a project, where this one also works.
            var projectRoot = ProjectRootOrNull();
            var resolvedInput = ProjectPaths.Resolve(fromPath, projectRoot);
            if (!TabularDataFile.Exists(resolvedInput))
            {
                ErrorConsole.Error($"File not found: {resolvedInput}",
                    projectRoot is null ? ErrorConsole.PathNotFoundTipCwd() : ErrorConsole.PathNotFoundTip(projectRoot));
                return 1;
            }

            if (OutputFileGuard.Refuses(resolvedInput, outputPath, null))   // written where the sampler is told to: relative to the working directory
                return 1;

            // Generate default output path if not provided. The sample is CSV: beside a file in another format
            // (Excel, JSON, Parquet, TSV) it is named for that file, with the extension of what it holds.
            if (string.IsNullOrEmpty(outputPath))
            {
                var dir = Path.GetDirectoryName(resolvedInput) ?? ".";
                var name = Path.GetFileNameWithoutExtension(resolvedInput);
                var ext = TabularDataFile.NeedsConversion(resolvedInput) ? ".csv" : Path.GetExtension(resolvedInput);
                outputPath = Path.Combine(dir, $"{name}_sampled{ext}");
            }

            // A data file in another format is read as a table from here on.
            resolvedInput = await ScoringTable.OpenAsync(resolvedInput, task: null, WarningConsole.WarnText, records);

            var sampler = new CsvSampler();

            CsvSamplingResult? result = null;
            await AnsiConsole.Status()
                .StartAsync($"Sampling {rows} rows from {Path.GetFileName(fromPath)}...", async ctx =>
                {
                    result = await sampler.SampleAsync(
                        resolvedInput,
                        outputPath,
                        rows,
                        csvStrategy.Value,
                        labelColumn);
                });

            OutputCsvResult(result!);
            if (jsonOutput)
                EmitJson(new
                {
                    source = "csv",
                    outputPath = result!.OutputPath,
                    sampled = result.SampledCount,
                    totalRows = result.TotalRows,
                    strategy = result.StrategyUsed.ToString(),
                    warnings = JsonOutputScope.Warnings
                });
            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "sample");
            return 1;
        }
    }

    private static async Task<int> ExecuteCreateAsync(
        string modelName,
        int sampleSize,
        string strategyName,
        string? outputPath,
        bool jsonOutput)
    {
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;
        try
        {
            var projectRoot = FindProjectRoot();
            if (projectRoot == null) return 1;

            var strategy = FeedbackSamples.ParseStrategy(strategyName);
            if (strategy == null)
            {
                ErrorConsole.Error($"Unknown strategy '{strategyName}'",
                    FeedbackSamples.StrategyGuidance);
                return 1;
            }

            var fileSystem = new FileSystemManager();
            var columns = await FeedbackSamples.ColumnsAsync(fileSystem, new ProjectDiscovery(fileSystem), MLoop.Core.Storage.ModelName.Require(modelName));
            if (columns is null)
            {
                ErrorConsole.Error(Markup.Escape(FeedbackSamples.NoLabelError(modelName)), FeedbackSamples.NoLabelGuidance);
                return 1;
            }

            // Generate default output path if not provided
            if (string.IsNullOrEmpty(outputPath))
                outputPath = FeedbackSamples.DefaultPath(projectRoot, modelName);

            var sampler = new FileDataSampler(projectRoot);
            SamplingResult? created = null;

            await AnsiConsole.Status()
                .StartAsync($"Sampling {sampleSize} entries from {modelName}...", async ctx =>
                {
                    var result = await sampler.SampleAsync(
                        MLoop.Core.Storage.ModelName.Require(modelName),
                        sampleSize,
                        strategy.Value,
                        outputPath,
                        columns);

                    created = result;
                });
            // After the status line, which is written when it closes where the console cannot redraw it.
            OutputCreateResult(created!);

            // The sample is half of a retraining set: the other half is the file the model was trained on. `mloop train`
            // alone reads only that file again and reports the same model, so the line that reads both is said here.
            if (created is not null)
            {
                var trainFile = ProjectDataFiles.Resolve(
                    DatasetRole.Train, await new ConfigLoader(fileSystem, new ProjectDiscovery(fileSystem)).LoadUserConfigAsync(),
                    projectRoot, new DatasetDiscovery(fileSystem)).Path;
                AnsiConsole.MarkupLine("[grey]To retrain on it together with the training file:[/]");
                ValueLine.Write("  ", RetrainCommandLine(projectRoot, trainFile, created.OutputPath, created.WeightColumn, modelName));
            }

            if (jsonOutput && created is not null)
                EmitJson(new
                {
                    source = "logs",
                    outputPath = created.OutputPath,
                    sampled = created.SampledCount,
                    withFeedback = created.LabeledCount,
                    totalAvailable = created.TotalAvailable,
                    strategy = created.StrategyUsed.ToString(),
                    labelColumn = created.LabelColumn,
                    weightColumn = created.WeightColumn,
                    createdAt = created.CreatedAt,
                    warnings = JsonOutputScope.Warnings
                });

            return 0;
        }
        catch (InvalidOperationException ex) when (ex.Message.Contains("No predictions"))
        {
            ErrorSuggestions.DisplayError(ex, "sample");
            return 1;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "sample");
            return 1;
        }
    }

    private static async Task<int> ExecuteStatsAsync(string modelName, bool jsonOutput)
    {
        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;

        try
        {
            var projectRoot = FindProjectRoot();
            if (projectRoot == null) return 1;

            var sampler = new FileDataSampler(projectRoot);
            var stats = await sampler.GetStatisticsAsync(MLoop.Core.Storage.ModelName.Require(modelName));

            // Same as logs: an empty history is an ordinary state, and --json must still report it
            // as a payload (all-zero stats) instead of prose on stdout.
            if (stats.TotalPredictions == 0 && !jsonOutput)
            {
                AnsiConsole.MarkupLine($"[yellow]No predictions found for model '[cyan]{modelName}[/]'.[/]");
                AnsiConsole.MarkupLine("[grey]Log predictions using [blue]mloop predict --log[/] first.[/]");
                return 0;
            }

            if (jsonOutput)
            {
                OutputStatsAsJson(stats);
            }
            else
            {
                OutputStatsAsPanel(stats);
            }

            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "sample");
            return 1;
        }
    }

    internal static CsvSamplingStrategy? ParseCsvStrategy(string name)
    {
        return name.ToLowerInvariant() switch
        {
            "random" => CsvSamplingStrategy.Random,
            "head" => CsvSamplingStrategy.Head,
            "stratified" => CsvSamplingStrategy.Stratified,
            _ => null
        };
    }

    private static void EmitJson(object document) =>
        Console.WriteLine(JsonSerializer.Serialize(document, new JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull
        }));

    /// <summary>
    /// The <c>mloop train</c> line that reads the training file and the sample together. Paths inside the project are
    /// written relative to it, as the command is run there; a project with no training file found gets a placeholder.
    /// </summary>
    internal static string RetrainCommandLine(string projectRoot, string? trainFile, string samplePath, string? weightColumn, string modelName)
    {
        string Shown(string path)
        {
            var shown = ProjectPaths.IsWithin(path, projectRoot) ? Path.GetRelativePath(projectRoot, path).Replace('\\', '/') : path;
            return shown.Contains(' ') ? $"\"{shown}\"" : shown;
        }

        var line = $"mloop train --data {(trainFile is null ? "<training-file>" : Shown(trainFile))} {Shown(samplePath)}";
        if (weightColumn is not null)
            line += $" --weight {(weightColumn.Contains(' ') ? $"\"{weightColumn}\"" : weightColumn)}";
        if (!string.Equals(modelName, MLoop.Core.Storage.ModelName.Default, StringComparison.Ordinal))
            line += $" --name {modelName}";
        return line;
    }

    private static void OutputCsvResult(CsvSamplingResult result)
    {
        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule("[cyan]CSV Sampling Complete[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var grid = new Grid();
        grid.AddColumn();
        grid.AddColumn();

        grid.AddRow("[grey]Output File:[/]", $"[white]{Markup.Escape(result.OutputPath)}[/]");
        grid.AddRow("[grey]Rows Sampled:[/]", $"[green]{result.SampledCount:N0}[/]");
        grid.AddRow("[grey]Total Rows:[/]", $"[white]{result.TotalRows:N0}[/]");
        grid.AddRow("[grey]Strategy:[/]", $"[yellow]{result.StrategyUsed}[/]");

        AnsiConsole.Write(grid);
        AnsiConsole.WriteLine();
    }

    private static void OutputCreateResult(SamplingResult result)
    {
        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule("[cyan]Sampling Complete[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var grid = new Grid();
        grid.AddColumn();
        grid.AddColumn();

        grid.AddRow("[grey]Output File:[/]", $"[white]{Markup.Escape(result.OutputPath)}[/]");
        grid.AddRow("[grey]Samples Created:[/]", $"[green]{result.SampledCount:N0}[/]");
        grid.AddRow("[grey]With Feedback:[/]", $"[white]{result.LabeledCount:N0}[/]");
        grid.AddRow("[grey]Total Available:[/]", $"[white]{result.TotalAvailable:N0}[/]");
        grid.AddRow("[grey]Strategy Used:[/]", $"[yellow]{result.StrategyUsed}[/]");
        if (result.LabelColumn is not null)
            grid.AddRow("[grey]Label Column:[/]", $"[white]{Markup.Escape(result.LabelColumn)}[/]");
        if (result.WeightColumn is not null)
            grid.AddRow("[grey]Weight Column:[/]", $"[white]{Markup.Escape(result.WeightColumn)}[/]");
        grid.AddRow("[grey]Created At:[/]", $"[grey]{TimestampDisplay.Local(result.CreatedAt)}[/]");

        AnsiConsole.Write(grid);
        AnsiConsole.WriteLine();
        ValueLine.Write("[green]✓[/] Dataset ready for retraining at ", result.OutputPath);
        if (result.LabeledCount < result.SampledCount)
            AnsiConsole.MarkupLine(
                $"[grey]{result.SampledCount - result.LabeledCount:N0} rows have no feedback yet — their label is empty, and training drops them.[/]");
        if (result.WeightColumn is not null)
            AnsiConsole.MarkupLine(
                $"[grey]Rows are weighted: train with [blue]--weight {Markup.Escape(result.WeightColumn)}[/] (or `weight:` in mloop.yaml) so they count as recorded.[/]");
    }

    private static void OutputStatsAsJson(SamplingStatistics stats)
    {
        var options = new JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        Console.WriteLine(JsonSerializer.Serialize(new
        {
            stats.ModelName,
            stats.TotalPredictions,
            stats.PredictionsWithFeedback,
            stats.LowConfidenceCount,
            FeedbackPercentage = stats.TotalPredictions > 0
                ? (double)stats.PredictionsWithFeedback / stats.TotalPredictions
                : 0,
            OldestEntry = stats.OldestEntry != DateTimeOffset.MinValue
                ? stats.OldestEntry.ToString("o")
                : null,
            NewestEntry = stats.NewestEntry != DateTimeOffset.MinValue
                ? stats.NewestEntry.ToString("o")
                : null
        }, options));
    }

    private static void OutputStatsAsPanel(SamplingStatistics stats)
    {
        AnsiConsole.Write(new Rule($"[cyan]Sampling Statistics - {stats.ModelName}[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var grid = new Grid();
        grid.AddColumn();
        grid.AddColumn();

        grid.AddRow("[grey]Total Predictions:[/]", $"[white]{stats.TotalPredictions:N0}[/]");
        grid.AddRow("[grey]With Feedback:[/]", $"[green]{stats.PredictionsWithFeedback:N0}[/]");

        if (stats.TotalPredictions > 0)
        {
            var percentage = (double)stats.PredictionsWithFeedback / stats.TotalPredictions;
            grid.AddRow("[grey]Feedback Coverage:[/]", $"[yellow]{percentage:P1}[/]");
        }

        grid.AddRow("[grey]Low Confidence:[/]", $"[white]{stats.LowConfidenceCount:N0}[/]");

        if (stats.OldestEntry != DateTimeOffset.MinValue)
        {
            grid.AddRow("[grey]Date Range:[/]",
                // Two dates, one zone: said once at the end rather than twice inline, the same
                // trade the column headings make.
                $"[grey]{TimestampDisplay.ZoneHeading($"{TimestampDisplay.LocalDate(stats.OldestEntry)} to {TimestampDisplay.LocalDate(stats.NewestEntry)}")}[/]");
        }

        AnsiConsole.Write(grid);
        AnsiConsole.WriteLine();
    }

    // The project root when the working directory is inside one; null outside, without an error — `--from`
    // samples any CSV.
    private static string? ProjectRootOrNull()
    {
        try
        {
            return new ProjectDiscovery(new FileSystemManager()).FindRoot();
        }
        catch (InvalidOperationException)
        {
            return null;
        }
    }

    private static string? FindProjectRoot()
    {
        var fileSystem = new FileSystemManager();
        var projectDiscovery = new ProjectDiscovery(fileSystem);

        try
        {
            return projectDiscovery.FindRoot();
        }
        catch (InvalidOperationException)
        {
            ErrorConsole.Error(
                ProjectDiscovery.NotInsideProjectCause,
                ProjectDiscovery.NotInsideProjectGuidance);
            return null;
        }
    }
}
