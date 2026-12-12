using System.CommandLine;
using MLoop.CLI.Commands.Policy;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;
using MLoop.Ops.Configuration;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop features select — declare feature include/exclude in mloop.yaml via
/// ColumnOverride (Type:"ignore"). Records policy only; never changes data.
/// </summary>
public sealed class FeaturesCommand : Command
{
    public FeaturesCommand() : base("features", "Feature selection policy (mloop.yaml only)")
    {
        this.Add(CreateSelectCommand());
    }

    private static Command CreateSelectCommand()
    {
        var dropOption = new Option<string?>("--drop") { Description = "Comma-separated columns to exclude from features" };
        var keepOption = new Option<string?>("--keep") { Description = "Comma-separated columns to keep (all others excluded)" };
        var resetOption = new Option<bool>("--reset") { Description = "Remove all 'ignore' overrides" };
        var nameOption = new Option<string>("--name", "-n") { Description = "Model name", DefaultValueFactory = _ => ConfigDefaults.DefaultModelName };
        var jsonOption = new Option<bool>("--json") { Description = "Output the resulting selection as structured JSON instead of console text" };

        var cmd = new Command("select", "Include/exclude features in mloop.yaml (policy only, no data change)");
        cmd.Options.Add(dropOption);
        cmd.Options.Add(keepOption);
        cmd.Options.Add(resetOption);
        cmd.Options.Add(nameOption);
        cmd.Options.Add(jsonOption);

        cmd.SetAction(parseResult => ExecuteAsync(
            parseResult.GetValue(dropOption),
            parseResult.GetValue(keepOption),
            parseResult.GetValue(resetOption),
            parseResult.GetValue(nameOption)!,
            parseResult.GetValue(jsonOption)));

        return cmd;
    }

    private static async Task<int> ExecuteAsync(string? dropCsv, string? keepCsv, bool reset, string modelName, bool json)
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
            if (!config.Models.TryGetValue(modelName, out var model))
            {
                ErrorConsole.Error($"Model '{modelName}' not found in mloop.yaml.",
                    $"Available models: {string.Join(", ", config.Models.Keys)}");
                return 1;
            }
            model.Columns ??= new Dictionary<string, ColumnOverride>();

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

            if (reset)
            {
                var n = FeatureSelector.Reset(model.Columns);
                applied = new FeaturesApplied("reset", Columns: null, ResetCount: n);
                if (!json) AnsiConsole.MarkupLine($"[green]Reset {n} ignore override(s).[/]");
            }
            else if (!string.IsNullOrWhiteSpace(dropCsv))
            {
                var requested = SplitCsv(dropCsv);
                // Validate against the data header so a hallucinated/typo'd column name (an agent
                // dropping "검사항기" when the real column is "검사호기") is flagged and skipped rather
                // than silently recorded as a phantom ignore while the real column stays a feature.
                // Best-effort: when no train data is resolvable, keep the prior unconditional behaviour.
                var dropTrainPath = ResolveTrainPath(ctx, config);
                List<string> dropped;
                if (dropTrainPath != null && TabularDataFile.Exists(dropTrainPath))
                {
                    // The header of a workbook or a Parquet file is read from the table it holds, not from its bytes.
                    var (known, unknown) = FeatureSelector.PartitionByHeader(
                        requested, ReadHeaderColumns(await TabularDataFile.AsCsvAsync(dropTrainPath)));
                    if (unknown.Count > 0)
                        warnings.Add($"Not found in train data header, skipped: {string.Join(", ", unknown)}");
                    dropped = known.ToList();
                }
                else
                {
                    dropped = requested;
                }

                FeatureSelector.Drop(model.Columns, dropped);
                applied = new FeaturesApplied("drop", dropped, ResetCount: null);
                if (!json)
                {
                    foreach (var w in warnings)
                        AnsiConsole.MarkupLine($"[yellow]Warning:[/] {Spectre.Console.Markup.Escape(w)}");
                    AnsiConsole.MarkupLine(dropped.Count > 0
                        ? $"[green]Excluded:[/] {Spectre.Console.Markup.Escape(string.Join(", ", dropped))}"
                        : "[grey]No matching columns to exclude.[/]");
                }
            }
            else if (!string.IsNullOrWhiteSpace(keepCsv))
            {
                var trainPath = ResolveTrainPath(ctx, config);
                if (trainPath == null || !TabularDataFile.Exists(trainPath))
                {
                    ErrorConsole.Error("--keep requires train data to compute the complement.",
                        "Expected datasets/train.csv or data.train in mloop.yaml.");
                    return 1;
                }
                var kept = SplitCsv(keepCsv);
                var allColumns = ReadHeaderColumns(await TabularDataFile.AsCsvAsync(trainPath));
                FeatureSelector.ApplyKeep(model.Columns, allColumns, kept, model.Label);
                applied = new FeaturesApplied("keep", kept, ResetCount: null);
                if (!json) AnsiConsole.MarkupLineInterpolated($"[green]Kept:[/] {keepCsv} [grey](+ label {model.Label}); others excluded[/]");
            }
            else
            {
                ErrorConsole.Error("Nothing to change: specify --drop <columns>, --keep <columns> or --reset.");
                return 1;
            }

            var ignored = model.Columns
                .Where(kv => string.Equals(kv.Value.Type, "ignore", StringComparison.OrdinalIgnoreCase))
                .Select(kv => kv.Key)
                .ToList();

            // Drop an empty overrides map so OmitNull keeps `columns:` out of mloop.yaml.
            if (model.Columns is { Count: 0 }) model.Columns = null;
            if (!await ctx.ConfigLoader.SaveModelKeyAsync(config, modelName, "columns", m => m.Columns))
                WarningConsole.Warn(ConfigLoader.RewrittenWarning);

            if (json)
            {
                var env = new FeaturesSelectEnvelope("features select", modelName, applied, ignored, Warnings: [.. warnings, .. JsonOutputScope.Warnings ?? []]);
                Console.WriteLine(PolicyJson.Serialize(env));
            }
            else
            {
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

    private static string? ResolveTrainPath(CommandContext ctx, MLoopConfig config) =>
        !string.IsNullOrEmpty(config.Data?.Train)
            ? ctx.FileSystem.CombinePath(ctx.ProjectRoot, config.Data.Train)
            : ctx.FileSystem.CombinePath(ctx.ProjectRoot, ProjectLayout.DatasetsDirectory, ProjectLayout.TrainFileName);

    private static List<string> SplitCsv(string csv) =>
        csv.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();

    private static void PrintIgnored(IReadOnlyList<string> ignored)
    {
        AnsiConsole.MarkupLine(ignored.Count == 0
            ? "[grey]No columns excluded.[/]"
            : $"[grey]Excluded columns ({ignored.Count}): {string.Join(", ", ignored)}[/]");
    }
}
