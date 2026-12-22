using System.CommandLine;
using MLoop.CLI.Commands.Policy;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;
using MLoop.Ops.Configuration;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop features select — declare which columns are features, under <c>features:</c> in mloop.yaml, as written: training reads
/// the names, patterns and list files against its file. Records policy only; never changes data.
/// </summary>
public sealed class FeaturesCommand : Command
{
    public FeaturesCommand() : base("features", "Feature selection policy (mloop.yaml only)")
    {
        this.Add(CreateSelectCommand());
    }

    private static Command CreateSelectCommand()
    {
        var dropOption = new Option<string?>("--drop") { Description = "Columns to exclude from features, comma-separated: names, patterns (visits_*) or @file with one a line" };
        var keepOption = new Option<string?>("--keep") { Description = "The only columns to keep as features, written as for --drop" };
        var resetOption = new Option<bool>("--reset") { Description = "Remove the selection, and every 'ignore' override" };
        var nameOption = new Option<string>("--name", "-n") { Description = "Model name", DefaultValueFactory = _ => ConfigDefaults.DefaultModelName };
        var allModelsOption = new Option<bool>("--all-models") { Description = "Declare it for the project: every model without a selection of its own" };
        var jsonOption = new Option<bool>("--json") { Description = "Output the resulting selection as structured JSON instead of console text" };

        var cmd = new Command("select", "Include/exclude features in mloop.yaml (policy only, no data change)");
        cmd.Options.Add(dropOption);
        cmd.Options.Add(keepOption);
        cmd.Options.Add(resetOption);
        cmd.Options.Add(nameOption);
        cmd.Options.Add(allModelsOption);
        cmd.Options.Add(jsonOption);

        cmd.SetAction(parseResult => ExecuteAsync(
            parseResult.GetValue(dropOption),
            parseResult.GetValue(keepOption),
            parseResult.GetValue(resetOption),
            parseResult.GetValue(nameOption)!,
            parseResult.GetValue(allModelsOption),
            parseResult.GetValue(jsonOption)));

        return cmd;
    }

    private static async Task<int> ExecuteAsync(string? dropCsv, string? keepCsv, bool reset, string modelName, bool allModels, bool json)
    {
        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = json ? new JsonOutputScope() : null;

        try
        {
            var ctx = CommandContext.TryCreate();
            if (ctx == null) return 1;

            var config = await ctx.ConfigLoader.LoadUserConfigAsync();
            if (!config.Models.TryGetValue(modelName, out var model) && allModels)
            {
                // The project's selection belongs to no one model; the answer shows what it comes to for the first.
                (modelName, model) = config.Models.Count > 0 ? config.Models.First() : new(modelName, new ModelDefinition { Task = "", Label = "" });
            }
            if (model is null)
            {
                ErrorConsole.Error($"Model '{modelName}' not found in mloop.yaml.",
                    $"Available models: {string.Join(", ", config.Models.Keys)}");
                return 1;
            }

            // Mutual exclusion: at most one of --reset, --drop, --keep may be set.
            var modeCount = (reset ? 1 : 0)
                + (!string.IsNullOrWhiteSpace(dropCsv) ? 1 : 0)
                + (!string.IsNullOrWhiteSpace(keepCsv) ? 1 : 0);
            if (modeCount > 1)
            {
                ErrorConsole.Error("Specify only one of --drop, --keep, or --reset.");
                return 1;
            }

            FeaturesApplied? applied;
            var warnings = new List<string>();
            var written = allModels ? config.Features : model.Features;
            var columns = await TrainColumnsAsync(ctx, config);
            string?[] roles = [model.Label, .. ModelTrainingConfig.From(model, modelName, "", 0, 0).RoleColumns];

            if (reset)
            {
                var count = (written?.Drop?.Count ?? 0) + (written?.Keep?.Count ?? 0);
                written = null;
                if (!allModels && model.Columns is not null)
                {
                    count += FeatureSelector.Reset(model.Columns);
                    // Drop an empty overrides map so OmitNull keeps `columns:` out of mloop.yaml.
                    if (model.Columns.Count == 0) model.Columns = null;
                    if (!await ctx.ConfigLoader.SaveModelKeyAsync(config, modelName, "columns", m => m.Columns))
                        WarningConsole.Warn(ConfigLoader.RewrittenWarning);
                }

                applied = new FeaturesApplied("reset", Columns: null, ResetCount: count);
                if (!json) AnsiConsole.MarkupLine($"[green]Removed {count} exclusion(s).[/]");
                if (!allModels && config.Features is not null)
                    warnings.Add("The project's own `features:` now applies to this model; --reset --all-models removes it.");
            }
            else if ((dropCsv ?? keepCsv) is { } csv && !string.IsNullOrWhiteSpace(csv))
            {
                var dropping = !string.IsNullOrWhiteSpace(dropCsv);
                if (!dropping) csv = keepCsv!;
                var entries = SplitCsv(csv);
                if (entries.Count == 0)
                {
                    ErrorConsole.Error($"{(dropping ? "--drop" : "--keep")} names no column.");
                    return 1;
                }
                foreach (var entry in entries)
                {
                    if (FeatureSelection.ListFile(entry, ctx.ProjectRoot) is { } file && !File.Exists(file))
                    {
                        ErrorConsole.Error($"The list of columns '{entry}' is not there.", $"Looked for {file}; a list is named from the project's folder.");
                        return 1;
                    }
                }

                // A name that is no column (an agent dropping "검사항기" when the column is "검사호기") is said and not recorded: the real
                // column would stay a feature under a policy that seems to exclude it. Without training data the entry is
                // taken as it is, and training says what matched nothing.
                if (columns is not null)
                {
                    var unknown = entries.Where(entry => FeatureSelection.ListFile(entry, ctx.ProjectRoot) is null
                        && new FeatureSelection { Drop = [entry] }.Read(columns, ctx.ProjectRoot, []).Unmatched.Count > 0).ToList();
                    if (unknown.Count > 0)
                        warnings.Add($"Not found in train data header, skipped: {string.Join(", ", unknown)}");
                    entries = [.. entries.Except(unknown, StringComparer.Ordinal)];
                    // A list is kept whole, as a file is the user's to correct: what it names in vain is said.
                    if (new FeatureSelection { Drop = [.. entries.Where(entry => FeatureSelection.ListFile(entry, ctx.ProjectRoot) is not null)] }
                            .Read(columns, ctx.ProjectRoot, []).Unmatched is { Count: > 0 } listed)
                        warnings.Add($"Not found in train data header, listed in vain: {string.Join(", ", listed)}");
                }

                // A model's selection stands in place of the project's, so it starts from it: dropping one more column must not bring back the rest.
                var start = written ?? (allModels ? null : config.Features);
                written = new FeatureSelection
                {
                    Drop = dropping ? [.. (start?.Drop ?? []).Union(entries, StringComparer.Ordinal)] : start?.Drop,
                    Keep = dropping ? start?.Keep : entries,
                };
                if (written.Drop is { Count: 0 }) written.Drop = null;
                if (!dropping && columns is not null
                    && (entries.Count == 0 || LeavesNoFeature(written, columns, ctx.ProjectRoot, roles)))
                {
                    ErrorConsole.Error(
                        entries.Count == 0 || LeavesNoFeature(new FeatureSelection { Keep = entries }, columns, ctx.ProjectRoot, roles)
                            ? "--keep names no feature of the train data, which would leave none."
                            : $"What --keep names is also dropped ({string.Join(", ", written.Drop!)}), which would leave no feature. Start anew with --reset.",
                        $"Columns: {string.Join(", ", columns.Take(20))}");
                    return 1;
                }
                if (written is { Drop: null, Keep: null }) written = null;

                applied = new FeaturesApplied(dropping ? "drop" : "keep", entries, ResetCount: null);
                if (!json)
                {
                    AnsiConsole.MarkupLine(entries.Count == 0
                        ? "[grey]No matching columns to exclude.[/]"
                        : $"[green]{(dropping ? "Excluded:" : "Kept:")}[/] {Spectre.Console.Markup.Escape(string.Join(", ", entries))}");
                }
            }
            else
            {
                ErrorConsole.Error("Nothing to change: specify --drop <columns>, --keep <columns> or --reset.");
                return 1;
            }

            if (allModels)
                config.Features = written;
            else
                model.Features = written;
            if (!(allModels
                    ? await ctx.ConfigLoader.SaveProjectFeaturesAsync(config)
                    : await ctx.ConfigLoader.SaveModelKeyAsync(config, modelName, "features", m => m.Features)))
                WarningConsole.Warn(ConfigLoader.RewrittenWarning);

            var effective = allModels ? written : written ?? config.Features;
            var ignored = (model.Columns ?? [])
                .Where(kv => string.Equals(kv.Value.Type, "ignore", StringComparison.OrdinalIgnoreCase))
                .Select(kv => kv.Key)
                .Union(columns is null || effective is null
                    ? []
                    : effective.Read(columns, ctx.ProjectRoot, roles).Excluded)
                .ToList();
            if (!json)
            {
                foreach (var w in warnings)
                    AnsiConsole.MarkupLine($"[yellow]Warning:[/] {Spectre.Console.Markup.Escape(w)}");
            }

            if (json)
            {
                var env = new FeaturesSelectEnvelope("features select", modelName, applied, effective, ignored, Warnings: [.. warnings, .. JsonOutputScope.Warnings ?? []]);
                Console.WriteLine(PolicyJson.Serialize(env));
            }
            else
            {
                if (columns is null && effective is not null)
                    AnsiConsole.MarkupLine("[grey]No train data to read it against yet; training does.[/]");
                else
                    PrintIgnored(ignored);
            }
            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "features select");
            return 1;
        }
    }

    /// <summary>Reads the CSV header column names without mutating the file (encoding-aware).</summary>
    internal static IReadOnlyList<string> ReadHeaderColumns(string csvPath)
    {
        var (converted, _) = EncodingDetector.ConvertToUtf8WithBom(csvPath);
        var flattened = CsvDataLoader.FlattenMultiLineHeaders(converted, CoreNarration.Sink);
        try
        {
            using var reader = new StreamReader(flattened, System.Text.Encoding.UTF8, true);
            var header = reader.ReadLine();
            return string.IsNullOrEmpty(header)
                ? Array.Empty<string>()
                : CsvFieldParser.ParseFields(header);
        }
        finally
        {
            // Best-effort cleanup of temp files (delete flattened first; it may derive from converted).
            TryDeleteTemp(flattened, csvPath);
            TryDeleteTemp(converted, csvPath);
        }
    }

    private static void TryDeleteTemp(string path, string original)
    {
        if (!string.Equals(path, original, StringComparison.OrdinalIgnoreCase))
        {
            try { if (File.Exists(path)) File.Delete(path); } catch { /* best-effort temp cleanup */ }
        }
    }

    /// <summary>The columns of the project's training data, or <c>null</c> when it has none yet.</summary>
    private static async Task<IReadOnlyList<string>?> TrainColumnsAsync(CommandContext ctx, MLoopConfig config)
    {
        var path = ResolveTrainPath(ctx, config);
        // The header of a workbook or a Parquet file is read from the table it holds, not from its bytes.
        return path is not null && TabularDataFile.Exists(path)
            ? [.. ReadHeaderColumns(await TabularDataFile.AsCsvAsync(path)).Select(column => column.Trim())]
            : null;
    }

    private static string? ResolveTrainPath(CommandContext ctx, MLoopConfig config) =>
        !string.IsNullOrEmpty(config.Data?.Train)
            ? ctx.FileSystem.CombinePath(ctx.ProjectRoot, config.Data.Train)
            : ctx.FileSystem.CombinePath(ctx.ProjectRoot, ProjectLayout.DatasetsDirectory, ProjectLayout.TrainFileName);

    private static bool LeavesNoFeature(FeatureSelection selection, IReadOnlyList<string> columns, string projectRoot, IReadOnlyList<string?> roles)
    {
        var excluded = selection.Read(columns, projectRoot, roles).Excluded.ToHashSet(StringComparer.Ordinal);
        return columns.All(column => excluded.Contains(column) || roles.Contains(column, StringComparer.OrdinalIgnoreCase));
    }

    private static List<string> SplitCsv(string csv) =>
        csv.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();

    private static void PrintIgnored(IReadOnlyList<string> ignored)
    {
        AnsiConsole.MarkupLine(ignored.Count == 0
            ? "[grey]No columns excluded.[/]"
            : $"[grey]Excluded columns ({ignored.Count}): {Spectre.Console.Markup.Escape(string.Join(", ", ignored))}[/]");
    }
}
