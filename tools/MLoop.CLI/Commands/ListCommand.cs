using System.CommandLine;
using System.Text.Json;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.Configuration;
using MLoop.Ops.Display;
using MLoop.Ops.FileSystem;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop list - Lists all experiments with their status and metrics
/// </summary>
public static class ListCommand
{
    public static Command Create()
    {
        var nameOption = new Option<string?>("--name", "-n")
        {
            Description = "Filter by model name (shows all models if omitted)"
        };

        var allOption = new Option<bool>("--all")
        {
            Description = "Show all experiments including failed ones (default: completed only)",
            DefaultValueFactory = _ => false
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Output in JSON format (machine-readable)"
        };

        var trialsOption = new Option<string?>("--trials")
        {
            Description = "Show the trial leaderboard for one experiment (e.g. clustering's K=2..10 " +
                          "search) instead of the experiment overview. The data already exists in " +
                          "leaderboard.json — this is just a CLI surface for it."
        };

        var command = new Command("list", "List all experiments");
        command.Options.Add(nameOption);
        command.Options.Add(allOption);
        command.Options.Add(jsonOption);
        command.Options.Add(trialsOption);

        command.SetAction((parseResult) =>
        {
            var name = parseResult.GetValue(nameOption);
            var showAll = parseResult.GetValue(allOption);
            var json = parseResult.GetValue(jsonOption);
            var trialsExperimentId = parseResult.GetValue(trialsOption);
            return trialsExperimentId != null
                ? ExecuteTrialsAsync(name, trialsExperimentId, json)
                : ExecuteAsync(name, showAll, json);
        });

        return command;
    }

    /// <summary>
    /// Renders one experiment's <c>leaderboard.json</c> — the trial history a search produced
    /// (e.g. clustering's K=2..10 sweep) that until now had no CLI surface, only the file itself.
    /// </summary>
    private static async Task<int> ExecuteTrialsAsync(string? modelName, string experimentId, bool jsonOutput)
    {
        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;

        try
        {
            var ctx = CommandContext.TryCreate();
            if (ctx == null) return 1;

            var resolvedModelName = MLoop.Core.Storage.ModelName.Resolve(modelName);

            if (!ctx.ExperimentStore.ExperimentExists(resolvedModelName, experimentId))
            {
                var tip = "Run mloop list --name " + resolvedModelName + " to see available experiment IDs.";
                ErrorConsole.Error($"Experiment not found: {resolvedModelName}/{experimentId}", tip);
                // Under --json the scope turns this report into the document, so stdout is never empty.
                return 1;
            }

            var experimentPath = ctx.ExperimentStore.GetExperimentPath(resolvedModelName, experimentId);
            var leaderboardPath = ctx.FileSystem.CombinePath(experimentPath, ExperimentLayout.LeaderboardFileName);

            if (!ctx.FileSystem.FileExists(leaderboardPath))
            {
                var tip = "Only tasks AutoML searches over (e.g. binary/multiclass/regression, or a hand-rolled " +
                          "sweep like clustering's K) produce one; a single fixed-pipeline run has nothing to rank.";
                ErrorConsole.Error($"No trial leaderboard for experiment '{experimentId}'.", tip);
                return 1;
            }

            var leaderboard = await ctx.FileSystem.ReadJsonAsync<LeaderboardFile>(leaderboardPath);

            if (jsonOutput)
            {
                Console.WriteLine(JsonSerializer.Serialize(leaderboard, new JsonSerializerOptions
                {
                    WriteIndented = true,
                    PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
                    Converters = { new MLoop.Core.Evaluation.MeasuredMetricsJsonConverter() }
                }));
                return 0;
            }

            AnsiConsole.WriteLine();
            AnsiConsole.Write(new Rule($"[bold]Trial leaderboard — {experimentId}[/]").LeftJustified());
            AnsiConsole.WriteLine();

            if (leaderboard.Metric == null)
            {
                AnsiConsole.MarkupLine(
                    "[yellow]Ranked by an unrecognized metric — trials are listed in completion order, not ranked.[/]");
            }
            else if (leaderboard.Direction == "unranked")
            {
                AnsiConsole.MarkupLine(
                    $"[grey]Trials are listed in completion order, not ranked — without labels nothing tells one model from another ([cyan]{Markup.Escape(leaderboard.Metric)}[/] is the share of rows flagged).[/]");
            }
            else
            {
                var arrow = leaderboard.Direction == "lower_is_better" ? "↓ lower is better" : "↑ higher is better";
                AnsiConsole.MarkupLine($"[grey]Ranked by [cyan]{Markup.Escape(leaderboard.Metric)}[/] ({arrow})[/]");
            }
            AnsiConsole.WriteLine();

            var table = new Table().Border(TableBorder.Rounded).BorderColor(Color.Grey);
            table.AddColumn(new TableColumn("[bold]Rank[/]").Centered());
            table.AddColumn(new TableColumn("[bold]Trainer[/]"));
            table.AddColumn(new TableColumn("[bold]" + (leaderboard.Metric ?? "Metric") + "[/]").RightAligned());
            table.AddColumn(new TableColumn("[bold]Runtime[/]").RightAligned());

            var rank = 0;
            var trialNotes = new List<string>();
            // The model is rank 1 unless the search kept a smaller model within the top score's standard error.
            var selected = leaderboard.Trials.FirstOrDefault(t => t.Selected) ?? leaderboard.Trials.FirstOrDefault(t => t.Error is null);
            foreach (var trial in leaderboard.Trials)
            {
                rank++;
                var metricDisplay = trial.Error is not null
                    ? "[yellow]failed[/]"
                    : leaderboard.Metric != null && trial.Metrics.TryGetValue(leaderboard.Metric, out var v)
                    ? MetricSanitizer.Display(leaderboard.Metric, v)
                    : "[grey]-[/]";
                var rankDisplay = ReferenceEquals(trial, selected) ? $"[green bold]{rank}[/]" : rank.ToString();

                var note = TrainerDisplay.Footnote($"[{rank}]", trial.Trainer, trial.Error);
                if (note != null)
                    trialNotes.Add(note);

                table.AddRow(
                    rankDisplay,
                    $"[cyan]{Markup.Escape(TrainerDisplay.Short(trial.Trainer))}[/]" + (ReferenceEquals(trial, selected) && trial.Selected ? " [green](model)[/]" : ""),
                    metricDisplay,
                    $"{trial.RuntimeSeconds:F1}s");
            }

            AnsiConsole.Write(table);
            WriteTrainerNotes(trialNotes);
            AnsiConsole.WriteLine();
            AnsiConsole.MarkupLine($"[grey]{leaderboard.TrialCount} trial(s)[/]");
            if (selected is { Selected: true })
                AnsiConsole.MarkupLine("[grey](model) — the smallest model within one standard error of the top score; the one the experiment kept.[/]");
            AnsiConsole.WriteLine();

            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "list");
            return 1;
        }
    }

    /// <summary>Mirrors the anonymous shape <c>ExperimentStore.SaveTrialsAsync</c> writes.</summary>
    private sealed class LeaderboardFile
    {
        public string? Metric { get; init; }
        public string? Direction { get; init; }
        public int TrialCount { get; init; }
        public List<TrialRecord> Trials { get; init; } = [];
    }

    private static async Task<int> ExecuteAsync(string? modelName, bool showAll, bool jsonOutput = false)
    {
        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;

        try
        {
            var ctx = CommandContext.TryCreate();
            if (ctx == null) return 1;

            var resolvedModelName = CommandContext.ResolveOptionalModelName(modelName);

            if (jsonOutput)
            {
                // Each experiment's own metrics and the gate's verdict, so a consumer that decides
                // promotion reads them here instead of opening files in the experiment layout.
                var (rows, production) = await ExperimentListing.ListAsync(
                    ctx.ExperimentStore, ctx.ModelRegistry, resolvedModelName, completedOnly: !showAll, CancellationToken.None);
                OutputAsJson(resolvedModelName, rows, production);
                return 0;
            }

            // Get experiments (filtered by model if specified)
            var experiments = await ctx.ExperimentStore.ListAsync(resolvedModelName, CancellationToken.None);
            var experimentsList = experiments.ToList();

            // Get production models for display
            var productionModels = await ctx.ModelRegistry.ListAsync(null, CancellationToken.None);
            var productionDict = productionModels.ToDictionary(m => m.ModelName, m => m.ExperimentId);

            // Filter if needed
            var found = experimentsList.Count;
            if (!showAll)
            {
                experimentsList = experimentsList
                    .Where(e => e.Status.Equals("Completed", StringComparison.OrdinalIgnoreCase))
                    .ToList();
            }

            // Sort by timestamp (newest first) — the order ExperimentListing gives --json.
            experimentsList = experimentsList.OrderByDescending(e => e.Timestamp).ToList();

            // What the filter took out is said: a training that failed or stopped left an experiment, and "none" sent the reader looking for it.
            var hidden = found - experimentsList.Count;
            if (!experimentsList.Any())
            {
                if (hidden > 0)
                {
                    var of = resolvedModelName is null ? "" : $" for model '[cyan]{Markup.Escape(resolvedModelName)}[/]'";
                    AnsiConsole.MarkupLine($"[yellow]No completed experiments{of}: {hidden} did not complete.[/]");
                    AnsiConsole.MarkupLine($"[grey]Run [blue]mloop list{(resolvedModelName is null ? "" : $" --name {Markup.Escape(resolvedModelName)}")} --all[/] to see {(hidden == 1 ? "it" : "them")}.[/]");
                }
                else if (resolvedModelName != null)
                {
                    AnsiConsole.MarkupLine($"[yellow]No experiments found for model '[cyan]{resolvedModelName}[/]'.[/]");
                    AnsiConsole.MarkupLine($"[grey]Run [blue]mloop train --name {resolvedModelName}[/] to create an experiment.[/]");
                }
                else
                {
                    AnsiConsole.MarkupLine("[yellow]No experiments found.[/]");
                    AnsiConsole.MarkupLine("[grey]Run [blue]mloop train[/] to create your first experiment.[/]");
                }
                return 0;
            }

            AnsiConsole.WriteLine();

            var title = resolvedModelName != null
                ? $"[bold]Experiments for model '[cyan]{resolvedModelName}[/]'[/]"
                : $"[bold]All Experiments in {Path.GetFileName(ctx.ProjectRoot)}[/]";

            AnsiConsole.Write(new Rule(title).LeftJustified());
            AnsiConsole.WriteLine();

            // Create table
            var table = new Table()
                .Border(TableBorder.Rounded)
                .BorderColor(Color.Grey);

            // Add model column only when showing all models
            if (resolvedModelName == null)
            {
                table.AddColumn(new TableColumn("[bold]Model[/]"));
            }

            table.AddColumn(new TableColumn("[bold]ID[/]").Centered());
            table.AddColumn(new TableColumn("[bold]When[/]"));
            table.AddColumn(new TableColumn("[bold]Status[/]").Centered());
            table.AddColumn(new TableColumn("[bold]Trainer[/]"));
            // When every listed experiment optimized the same metric, its name belongs in the
            // heading rather than repeated down the column. Saying it once per table instead of once
            // per row is what leaves the Trainer column enough width to hold a trainer.
            var distinctMetrics = experimentsList
                .Select(e => e.MetricName)
                .Where(m => !string.IsNullOrEmpty(m))
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToList();
            var metricHeading = distinctMetrics.Count == 1 ? $"Metric ({distinctMetrics[0]})" : "Metric";
            table.AddColumn(new TableColumn($"[bold]{Markup.Escape(metricHeading)}[/]").RightAligned());
            table.AddColumn(new TableColumn("[bold]Stage[/]").Centered());

            var experimentNotes = new List<string>();
            foreach (var exp in experimentsList)
            {
                var expModelName = exp.ModelName ?? ConfigDefaults.DefaultModelName;
                var isProduction = productionDict.TryGetValue(expModelName, out var prodExpId) && exp.ExperimentId == prodExpId;

                var id = isProduction
                    ? $"[green bold]{exp.ExperimentId}[/]"
                    : $"[cyan]{exp.ExperimentId}[/]";

                var when = FormatRelativeTime(exp.Timestamp);

                var status = exp.Status.Equals("Completed", StringComparison.OrdinalIgnoreCase)
                    ? "[green]Completed[/]"
                    : exp.Status.Equals("Failed", StringComparison.OrdinalIgnoreCase)
                        ? "[red]Failed[/]"
                        : $"[yellow]{exp.Status}[/]";

                var note = TrainerDisplay.Footnote($"[{exp.ExperimentId}]", exp.Trainer);
                if (note != null)
                    experimentNotes.Add(note);
                if (exp.RefitRows is { } refitRows)
                    experimentNotes.Add($"[{exp.ExperimentId}] fitted again on all {refitRows:N0} rows; the metric is of the model fitted without the held-out ones");

                var trainer = !string.IsNullOrEmpty(exp.BestTrainer)
                    ? $"[cyan]{Markup.Escape(exp.Trainer is not null
                        ? TrainerDisplay.Short(exp.Trainer)
                        : TrainerDisplay.Short(exp.BestTrainer))}[/]"
                    : "[grey]-[/]";

                var metricDisplay = FormatMetric(exp, nameInHeading: distinctMetrics.Count == 1);

                // Abbreviated rather than dropped. The ID column marks the production row in colour
                // only, and colour is gone under NO_COLOR, in a pipe, and for a reader with a colour
                // vision deficiency (WCAG 1.4.1) — so this word is that fact's only accessible
                // channel, not a duplicate of the colour. Shortening it gives the width back to the
                // columns that carry more than one value — a long trainer name can still wrap a row
                // on its own — while removing it would trade a wrapped row for an unreadable one.
                var stage = isProduction
                    ? "[green bold]prod[/]"
                    : "[grey]-[/]";

                if (resolvedModelName == null)
                {
                    table.AddRow($"[blue]{expModelName}[/]", id, when, status, trainer, metricDisplay, stage);
                }
                else
                {
                    table.AddRow(id, when, status, trainer, metricDisplay, stage);
                }
            }

            AnsiConsole.Write(table);
            WriteTrainerNotes(experimentNotes);
            WriteMetricDirectionNote(distinctMetrics);
            AnsiConsole.WriteLine();

            // Show summary
            var totalCount = experimentsList.Count;
            var completedCount = experimentsList.Count(e => e.Status.Equals("Completed", StringComparison.OrdinalIgnoreCase));
            var failedCount = experimentsList.Count(e => e.Status.Equals("Failed", StringComparison.OrdinalIgnoreCase));

            AnsiConsole.MarkupLine(showAll
                ? $"[grey]Total: {totalCount} | Completed: [green]{completedCount}[/] | Failed: [red]{failedCount}[/][/]"
                : $"[grey]Completed: [green]{completedCount}[/]{(hidden > 0 ? $" | Not completed, not shown: {hidden} ([blue]--all[/] shows them)" : "")}[/]");

            // Show production info
            if (resolvedModelName != null)
            {
                // Single model - show its production status
                if (productionDict.TryGetValue(resolvedModelName, out var prodId))
                {
                    AnsiConsole.MarkupLine($"[grey]Production model: [green]{prodId}[/][/]");
                }
                else
                {
                    AnsiConsole.MarkupLine($"[grey]No production model for '{resolvedModelName}'. Use [blue]mloop promote <exp-id> --name {resolvedModelName}[/][/]");
                }
            }
            else
            {
                // All models - show all production models
                var distinctModels = experimentsList.Select(e => e.ModelName ?? ConfigDefaults.DefaultModelName).Distinct().ToList();
                var prodCount = distinctModels.Count(m => productionDict.ContainsKey(m));
                AnsiConsole.MarkupLine($"[grey]Models: {distinctModels.Count} | Production: {prodCount}[/]");
            }

            AnsiConsole.WriteLine();

            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "list");
            return 1;
        }
    }

    private static void OutputAsJson(
        string? modelFilter,
        IReadOnlyList<ExperimentListRow> rows,
        IReadOnlyDictionary<string, string> productionByModel)
    {
        var options = new JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            Converters = { new MLoop.Core.Evaluation.MeasuredMetricsJsonConverter() }
        };

        var payload = new
        {
            Model = modelFilter,
            Experiments = rows,
            Production = productionByModel,
        };

        Console.WriteLine(JsonSerializer.Serialize(payload, options));
    }

    /// <summary>
    /// Prints what the Trainer column could not hold: the whole pipeline, and the reason a fallback
    /// stood in. Below the table rather than inside it, because a row is one line and these are not.
    /// </summary>
    private static void WriteTrainerNotes(IReadOnlyList<string> notes)
    {
        if (notes.Count == 0)
            return;

        foreach (var note in notes)
            AnsiConsole.MarkupLine($"[grey]{Markup.Escape(note)}[/]");
    }

    /// <summary>
    /// Says which way the Metric column reads. The heading names the metric but not its direction,
    /// so a reader meeting <c>rmse</c> or <c>average_distance</c> for the first time has nothing to
    /// tell them that the smallest number is the best one — the trial leaderboard above already
    /// says it for its own ranking (<c>Ranked by … (↓ lower is better)</c>) and this table did not.
    /// </summary>
    /// <remarks>
    /// <para>Written as a note under the table rather than an arrow in the heading: in a table
    /// header an arrow reads as the sort direction, and this table is sorted by time, not by the
    /// metric. The note says that too, so "newest first" is not mistaken for "best first".</para>
    /// <para>Every distinct metric present gets its direction, not just the single shared one. A
    /// list whose rows optimized different metrics is where the confusion actually bites — an
    /// <c>rmse</c> of 1.83 sits directly above an <c>r_squared</c> of 0.96, and the row that looks
    /// larger is the worse one. Restricting the note to the single-metric case would have skipped
    /// exactly that reader.</para>
    /// <para>Direction comes from <see cref="MetricDirection"/>, the same authority the leaderboard
    /// writer resolves before storing its own direction. An unrecognized metric gets no claim —
    /// <see cref="MetricDirection.IsLowerBetter"/> answers <c>false</c> both for "higher is better"
    /// and for "never heard of it", and only <see cref="MetricDirection.IsKnown"/> tells them
    /// apart.</para>
    /// </remarks>
    private static void WriteMetricDirectionNote(IReadOnlyList<string?> distinctMetrics)
    {
        var note = MetricDirectionNote(distinctMetrics);
        if (note != null)
            AnsiConsole.MarkupLine(note);
    }

    /// <summary>The note's text, or <c>null</c> when there is nothing it could truthfully say.
    /// Separated from the writing so the sentence can be asserted without a console.</summary>
    internal static string? MetricDirectionNote(IReadOnlyList<string?> distinctMetrics)
    {
        // Past a handful the note would out-length the table it annotates, and a list mixing that
        // many metrics is not being read row-against-row anyway.
        const int MaxNamedMetrics = 3;

        var described = distinctMetrics
            .Where(m => !string.IsNullOrWhiteSpace(m) && MetricDirection.IsKnown(m))
            .Select(m => $"[cyan]{Markup.Escape(m!)}[/] ({(MetricDirection.IsLowerBetter(m!) ? "↓ lower is better" : "↑ higher is better")})")
            .ToList();

        if (described.Count == 0 || described.Count > MaxNamedMetrics)
            return null;

        var subject = described.Count == 1 ? "Metric is" : "Metrics:";
        return $"[grey]{subject} {string.Join(", ", described)} — listed newest first, not ranked.[/]";
    }

    internal static string FormatRelativeTime(DateTime timestamp)
        => $"[grey]{TimestampDisplay.Relative(timestamp)}[/]";

    /// <summary>
    /// The metric value, and its name when the caller has not already put that in the heading.
    /// </summary>
    internal static string FormatMetric(MLoop.Ops.FileSystem.ExperimentSummary exp, bool nameInHeading = false)
    {
        if (!exp.BestMetric.HasValue)
            return "[grey]-[/]";

        var value = MetricSanitizer.Display(exp.MetricName ?? string.Empty, exp.BestMetric.Value);
        var name = !nameInHeading && !string.IsNullOrEmpty(exp.MetricName)
            ? $" [grey]({exp.MetricName})[/]"
            : "";
        return $"[yellow]{value}[/]{name}";
    }
}
