using System.CommandLine;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.Preprocessing;
using MLoop.Core.Storage;
using MLoop.Extensibility.Preprocessing;
using MLoop.Ops;
using MLoop.Ops.Configuration;
using MLoop.Ops.ML;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop prep run - Execute YAML-defined preprocessing pipeline independently.
/// Allows previewing and debugging prep steps without running full training.
/// </summary>
public static class PrepRunCommand
{
    public static Command Create()
    {
        var inputOption = new Option<string?>("--input", "-i")
        {
            Description = "Input data file path: CSV, TSV, JSON, Excel or Parquet (defaults to data.train, else datasets/train.csv)"
        };

        var outputOption = new Option<string?>("--output", "-o")
        {
            Description = "Output CSV file path (defaults to <input>_prep.csv)"
        };

        var modelOption = new Option<string?>("--name", "-n")
        {
            Description = "Model name to use prep steps from (defaults to 'default')"
        };

        var dryRunOption = new Option<bool>("--dry-run")
        {
            Description = "Show pipeline steps without executing",
            DefaultValueFactory = _ => false
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Emit the pipeline result as JSON to stdout instead of the human report. " +
                          "Progress and narration go to stderr."
        };

        var command = new Command("run", "Execute YAML preprocessing pipeline");
        command.Options.Add(inputOption);
        command.Options.Add(outputOption);
        command.Options.Add(modelOption);
        command.Options.Add(dryRunOption);
        command.Options.Add(jsonOption);

        command.SetAction((parseResult) =>
        {
            var input = parseResult.GetValue(inputOption);
            var output = parseResult.GetValue(outputOption);
            var modelName = parseResult.GetValue(modelOption);
            var dryRun = parseResult.GetValue(dryRunOption);
            var json = parseResult.GetValue(jsonOption);
            return ExecuteAsync(input, output, modelName, dryRun, json);
        });

        return command;
    }

    private static async Task<int> ExecuteAsync(
        string? inputPath,
        string? outputPath,
        string? modelName,
        bool dryRun,
        bool jsonOutput = false)
    {
        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;

        var resolvedModelName = modelName ?? ConfigDefaults.DefaultModelName;

        try
        {
            var ctx = CommandContext.TryCreate();
            if (ctx == null) return 1;

            // Load config
            var config = await ctx.ConfigLoader.LoadUserConfigAsync();

            // Resolve model name
            if (!config.Models.TryGetValue(resolvedModelName, out var modelDef))
            {
                ErrorConsole.Error($"Model '{resolvedModelName}' not found in mloop.yaml.",
                    $"Available models: {string.Join(", ", config.Models.Keys)}");
                EmitJson(resolvedModelName, dryRun, null, null, null,
                    [$"Model '{resolvedModelName}' not found in mloop.yaml"], null, null, jsonOutput);
                return 1;
            }

            var steps = modelDef.Prep ?? [];

            // Resolve input path
            var resolvedInput = ProjectPaths.Resolve(
                !string.IsNullOrEmpty(inputPath) ? inputPath
                    : !string.IsNullOrEmpty(config.Data?.Train) ? config.Data.Train
                    : Path.Combine(ProjectLayout.DatasetsDirectory, ProjectLayout.TrainFileName),
                ctx.ProjectRoot);
            var namedAndMissing = !string.IsNullOrEmpty(inputPath) && !TabularDataFile.Exists(resolvedInput);

            // Check prep steps. A file the caller named that is not there is said first: "no steps" would pass for "nothing to do to it".
            if (!namedAndMissing && steps.Count == 0)
            {
                AnsiConsole.MarkupLine($"[yellow]No prep steps defined for model '{resolvedModelName}'.[/]");
                AnsiConsole.MarkupLine("[grey]Add a 'prep' section to your mloop.yaml model definition.[/]");
                AnsiConsole.MarkupLine("[grey]Example:[/]");
                AnsiConsole.MarkupLine("[grey]  prep:[/]");
                AnsiConsole.MarkupLine("[grey]    - type: fill-missing[/]");
                // Literal brackets in Spectre markup must be doubled ("[[" / "]]") or they're
                // parsed as a style tag (same class of defect as the table-cell fix above).
                AnsiConsole.MarkupLine("[grey]      columns: [[pH, Temp]][/]");
                AnsiConsole.MarkupLine("[grey]      method: mean[/]");
                EmitJson(resolvedModelName, dryRun, null, null, [], null, null, null, jsonOutput);
                return 0;
            }

            // Validate prep steps
            JoinedTable.Locate(steps, ctx.ProjectRoot);
            var validationErrors = ConfigValidator.ValidatePrepSteps(steps, modelDef.Label);
            if (validationErrors.Count > 0)
            {
                // Same display-boundary rule as the validate report: a validation message carries
                // user data (step index, column names) and must not be parsed as markup.
                ErrorConsole.Error($"Prep step validation failed: {validationErrors.Count} error(s).");
                var err = ErrorConsole.Out;
                foreach (var error in validationErrors)
                    err.MarkupLine($"  [red]✗[/] {Markup.Escape(error)}");
                EmitJson(resolvedModelName, dryRun, null, null, steps, validationErrors, null, null, jsonOutput);
                return 1;
            }

            if (!TabularDataFile.Exists(resolvedInput))
            {
                ErrorConsole.Error($"Input file not found: {resolvedInput}",
                    "Use --input to specify the data file path.");
                EmitJson(resolvedModelName, dryRun, resolvedInput, null, steps,
                    [$"Input file not found: {resolvedInput}"], null, null, jsonOutput);
                return 1;
            }

            // Display pipeline info
            AnsiConsole.WriteLine();
            AnsiConsole.Write(new Rule($"[bold]Prep Pipeline: {resolvedModelName}[/]").LeftJustified());
            AnsiConsole.WriteLine();

            var stepsTable = new Table()
                .Border(TableBorder.Rounded)
                .BorderColor(Color.Grey);

            stepsTable.AddColumn(new TableColumn("[bold]#[/]").Centered());
            stepsTable.AddColumn(new TableColumn("[bold]Type[/]"));
            stepsTable.AddColumn(new TableColumn("[bold]Details[/]"));

            for (int i = 0; i < steps.Count; i++)
            {
                var step = steps[i];
                var details = GetStepDetails(step);
                stepsTable.AddRow($"{i + 1}", $"[cyan]{step.Type}[/]", details);
            }

            AnsiConsole.Write(stepsTable);
            AnsiConsole.WriteLine();

            AnsiConsole.MarkupLineInterpolated($"[grey]Input:  {resolvedInput}[/]");

            if (dryRun)
            {
                AnsiConsole.MarkupLine("[yellow]Dry run mode — no changes made.[/]");
                AnsiConsole.WriteLine();
                EmitJson(resolvedModelName, dryRun, resolvedInput, null, steps, null, null, null, jsonOutput);
                return 0;
            }

            if (OutputFileGuard.Refuses(resolvedInput, outputPath, null))   // written where the pipeline is told to: relative to the working directory
                return 1;

            // Resolve output path
            var resolvedOutput = outputPath;
            if (string.IsNullOrEmpty(resolvedOutput))
            {
                var dir = Path.GetDirectoryName(resolvedInput) ?? ".";
                var name = Path.GetFileNameWithoutExtension(resolvedInput);
                // The output is CSV: beside a workbook or a Parquet file it takes the extension of what it holds.
                var ext = TabularDataFile.NeedsConversion(resolvedInput) ? ".csv" : Path.GetExtension(resolvedInput);
                resolvedOutput = Path.Combine(dir, $"{name}_prep{ext}");
            }

            AnsiConsole.MarkupLineInterpolated($"[grey]Output: {resolvedOutput}[/]");
            AnsiConsole.WriteLine();

            // Execute pipeline
            var logger = new NoticeLogger();
            var executor = new DataPipelineExecutor(logger);

            // A data file in another format (Excel, Parquet, JSON, TSV) is read as a table from here on.
            var pipelineInput = await ScoringTable.OpenAsync(resolvedInput, modelDef.Task, WarningConsole.WarnText);

            await AnsiConsole.Status()
                .Spinner(Spinner.Known.Dots)
                .StartAsync("Running preprocessing pipeline...", async ctx =>
                {
                    await executor.ExecuteAsync(pipelineInput, steps, resolvedOutput);
                });

            await PreparedFiles.RecordAsync(ctx.ProjectRoot, resolvedInput, resolvedOutput, steps);

            // Show result summary
            var rowsBefore = await TableRows.CountAsync(pipelineInput);
            var rowsAfter = await TableRows.CountAsync(resolvedOutput);

            AnsiConsole.MarkupLine("[green]Pipeline executed successfully![/]");
            AnsiConsole.MarkupLine($"[grey]  Rows: {rowsBefore} → {rowsAfter}[/]");
            AnsiConsole.MarkupLineInterpolated($"[grey]  Output: {resolvedOutput}[/]");
            AnsiConsole.WriteLine();

            EmitJson(resolvedModelName, dryRun, resolvedInput, resolvedOutput, steps, null,
                rowsBefore, rowsAfter, jsonOutput);
            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "preprocessing");
            return 1;
        }
    }

    /// <summary>
    /// The <c>--json</c> counterpart to the human report above — same data (the resolved paths and
    /// the model's own <see cref="PrepStep"/> list, already fully structured — no separate view model
    /// needed), machine shape. No-op when <paramref name="jsonOutput"/> is false so every exit point
    /// can call it unconditionally rather than repeating the branch (the <c>validate --json</c>
    /// pattern). <paramref name="errors"/> covers every failure exit (model/steps/input not found,
    /// validation failures) with one shape rather than a separate one per case.
    /// </summary>
    private static void EmitJson(
        string modelName,
        bool dryRun,
        string? input,
        string? output,
        List<PrepStep>? steps,
        List<string>? errors,
        int? rowsBefore,
        int? rowsAfter,
        bool jsonOutput)
    {
        if (!jsonOutput)
            return;

        var payload = new
        {
            Model = modelName,
            DryRun = dryRun,
            Input = input,
            Output = output,
            Steps = steps,
            Errors = errors,
            RowsBefore = rowsBefore,
            RowsAfter = rowsAfter
        };
        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(payload, new System.Text.Json.JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.CamelCase,
            DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull
        }));
    }

    /// <summary>The step's details as Spectre markup — user data escaped, ready for a table cell; do not escape it again.</summary>
    internal static string GetStepDetails(PrepStep step) =>
        // User data (column names etc.) may hold raw "[...]", which Spectre would read as a style tag; the sentinel for "nothing" is markup.
        PlainStepDetails(step) is { Length: > 0 } details ? Markup.Escape(details) : "[grey]-[/]";

    /// <summary>The options a step was given, as plain text; empty when it has none.</summary>
    internal static string PlainStepDetails(PrepStep step)
    {
        var parts = new List<string>();

        if (step.Columns is { Count: > 0 })
            parts.Add($"columns: [{string.Join(", ", step.Columns)}]");
        if (!string.IsNullOrEmpty(step.Column))
            parts.Add($"column: {step.Column}");
        if (!string.IsNullOrEmpty(step.Method))
            parts.Add($"method: {step.Method}");
        if (!string.IsNullOrEmpty(step.Format))
            parts.Add($"format: {step.Format}");
        if (step.Values is { Count: > 0 })
            parts.Add($"values: [{string.Join(", ", step.Values)}] → {(string.IsNullOrEmpty(step.To) ? "missing" : step.To)}");
        if (step.Mapping is { Count: > 0 })
            parts.Add($"mapping: {string.Join(", ", step.Mapping.Select(m => $"{m.Key} → {m.Value}"))}");
        if (!string.IsNullOrEmpty(step.File))
            parts.Add($"file: {step.File}, on: {step.On}, aggregates: [{string.Join(", ", step.Aggregates ?? [])}]");
        if (!string.IsNullOrEmpty(step.Operator))
            parts.Add($"op: {step.Operator} {step.Value}");
        else if (!string.IsNullOrEmpty(step.Value))
            parts.Add($"value: {step.Value}");
        if (!string.IsNullOrEmpty(step.Expression))
            parts.Add($"expression: {step.Expression}");
        if (step.KeyColumns is { Count: > 0 })
            parts.Add($"key columns: [{string.Join(", ", step.KeyColumns)}]");
        if (step.WindowSize > 0)
            parts.Add($"window: {step.WindowSize}");
        if (!string.IsNullOrEmpty(step.Window))
            parts.Add($"window: {step.Window}");
        if (!string.IsNullOrEmpty(step.TimeColumn))
            parts.Add($"time: {step.TimeColumn}");
        if (step.RemoveOriginal)
            parts.Add("remove_original");
        if (step.Count > 0)
            parts.Add($"count: {step.Count}");
        if (step.Seed != 42 && step.Count > 0) // Only show non-default seed for sample steps
            parts.Add($"seed: {step.Seed}");

        return string.Join(", ", parts);
    }
}
