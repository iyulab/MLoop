using System.CommandLine;
using System.Text.Json;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Evaluation;
using MLoop.Ops.Configuration;
using MLoop.Ops.Display;
using MLoop.Ops.FileSystem;
using MLoop.Ops.Interfaces;
using MLoop.Ops.Services;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop promote - Manually promotes an experiment to production
/// </summary>
public static class PromoteCommand
{
    public static Command Create()
    {
        var experimentIdArg = new Argument<string?>("experiment-id")
        {
            Description = "Experiment ID to promote (e.g., exp-003); omit when using --latest/--best",
            Arity = ArgumentArity.ZeroOrOne
        };

        var nameOption = new Option<string?>("--name", "-n")
        {
            Description = $"Model name (default: '{ConfigDefaults.DefaultModelName}')"
        };

        var latestOption = new Option<bool>("--latest")
        {
            Description = "Promote the most recent completed experiment",
            DefaultValueFactory = _ => false
        };

        var bestOption = new Option<bool>("--best")
        {
            Description = "Promote the completed experiment with the best metric (direction-aware)",
            DefaultValueFactory = _ => false
        };

        var forceOption = new Option<bool>("--force", "-f")
        {
            Description = "Skip confirmation when replacing the production model, and promote a model the quality gate refuses",
            DefaultValueFactory = _ => false
        };

        var noBackupOption = new Option<bool>("--no-backup")
        {
            Description = "Skip backup of current production model before promotion",
            DefaultValueFactory = _ => false
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Output the result as JSON (machine-readable, non-interactive)"
        };

        var decideOnlyOption = new Option<bool>("--decide-only")
        {
            Description = "Report which experiment would be promoted (direction-aware best/latest selection) without moving the production pointer; pairs with --json for external-SoR consumers",
            DefaultValueFactory = _ => false
        };

        var historyOption = new Option<bool>("--history")
        {
            Description = "List every change of the production slot — what took it, what it replaced, how, and the quality gate's outcome — instead of promoting",
            DefaultValueFactory = _ => false
        };

        var byOption = new Option<string?>("--by")
        {
            Description = "Who is changing production, recorded in the promotion history (a name or an account; nothing is recorded when it is not given)"
        };

        var command = new Command("promote", "Promote an experiment to production");
        command.Arguments.Add(experimentIdArg);
        command.Options.Add(nameOption);
        command.Options.Add(latestOption);
        command.Options.Add(bestOption);
        command.Options.Add(forceOption);
        command.Options.Add(noBackupOption);
        command.Options.Add(jsonOption);
        command.Options.Add(decideOnlyOption);
        command.Options.Add(historyOption);
        command.Options.Add(byOption);

        command.SetAction((parseResult) =>
        {
            var experimentId = parseResult.GetValue(experimentIdArg);
            var name = parseResult.GetValue(nameOption);
            var latest = parseResult.GetValue(latestOption);
            var best = parseResult.GetValue(bestOption);
            var force = parseResult.GetValue(forceOption);
            var noBackup = parseResult.GetValue(noBackupOption);
            var json = parseResult.GetValue(jsonOption);
            var decideOnly = parseResult.GetValue(decideOnlyOption);
            if (parseResult.GetValue(historyOption))
                return experimentId != null || latest || best || force || decideOnly
                    ? Task.FromResult(HistoryConflict(json))
                    : ShowHistoryAsync(name, json);
            return ExecuteAsync(experimentId, name, latest, best, force, noBackup, json, decideOnly, parseResult.GetValue(byOption));
        });

        return command;
    }

    private static async Task<int> ExecuteAsync(
        string? experimentId,
        string? modelName,
        bool latest,
        bool best,
        bool force,
        bool noBackup,
        bool jsonOutput,
        bool decideOnly,
        string? by = null)
    {
        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;

        try
        {
            // Exactly one selector: an explicit ID, --latest, or --best.
            var selectorCount = (experimentId != null ? 1 : 0) + (latest ? 1 : 0) + (best ? 1 : 0);
            if (selectorCount != 1)
            {
                ErrorConsole.Error(Markup.Escape(selectorCount == 0
                    ? "Specify an experiment: an explicit ID, --latest, or --best."
                    : "Use only one of: an explicit experiment ID, --latest, --best."));
                return 1;
            }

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
                ErrorConsole.Error(Markup.Escape("Not inside a MLoop project. Run 'mloop init' to create a new project."));
                return 1;
            }

            // Resolve model name (defaults to "default")
            var resolvedModelName = MLoop.Core.Storage.ModelName.Resolve(modelName);

            var experimentStore = new ExperimentStore(fileSystem, projectDiscovery);
            var modelRegistry = new ModelRegistry(fileSystem, projectDiscovery, experimentStore);

            // Resolve --latest/--best to a concrete experiment ID.
            string? autoSelectionReason = null;
            if (experimentId == null)
            {
                var candidates = (await experimentStore.ListAsync(resolvedModelName, CancellationToken.None)).ToList();

                // --best chooses among the models the gate accepts (--force widens it to all of them);
                // the gate reads each experiment's own record.
                Dictionary<string, string>? refusals = null;
                if (best && !force)
                {
                    refusals = [];
                    foreach (var candidate in candidates.Where(c => c.Status.Equals("Completed", StringComparison.OrdinalIgnoreCase)))
                    {
                        var data = await experimentStore.LoadAsync(resolvedModelName, candidate.ExperimentId, CancellationToken.None);
                        if (ModelRegistry.QualityGateRefusal(data, data.Config?.Metric) is { } why)
                            refusals[candidate.ExperimentId] = why;
                    }
                }

                var (selected, reason, error) = SelectExperiment(candidates, resolvedModelName, best, refusals);

                // The project's own gate policy scores an experiment on its evaluation set, so it is asked only of the
                // one --best would pick: a refused pick is set aside and the next best is chosen, as the fixed gate does.
                while (best && !force && refusals is not null && selected != null
                       && await modelRegistry.GatePolicyRefusalAsync(resolvedModelName, selected, CancellationToken.None) is { } pickRefusal)
                {
                    refusals[selected] = pickRefusal;
                    (selected, reason, error) = SelectExperiment(candidates, resolvedModelName, best, refusals);
                }

                if (selected == null)
                {
                    ErrorConsole.Error(Markup.Escape(error!));
                    return 1;
                }
                experimentId = selected;
                autoSelectionReason = reason;
            }

            // Verify experiment exists for this model
            if (!experimentStore.ExperimentExists(resolvedModelName, experimentId))
            {
                ErrorConsole.Error(Markup.Escape($"Experiment '{experimentId}' not found for model '{resolvedModelName}'. " +
                           $"Run 'mloop list --name {resolvedModelName}' to see all experiments."));
                return 1;
            }

            // Load experiment to show details
            var experiment = await experimentStore.LoadAsync(resolvedModelName, experimentId, CancellationToken.None);

            // Check if experiment is completed
            if (!experiment.Status.Equals("Completed", StringComparison.OrdinalIgnoreCase))
            {
                ErrorConsole.Error(Markup.Escape($"Cannot promote experiment with status '{experiment.Status}'. " +
                           "Only completed experiments can be promoted."));
                return 1;
            }

            // The gate training applies before it promotes: a model no better than a trivial
            // baseline does not reach production by an explicit promote either, unless forced.
            var refusal = ModelRegistry.QualityGateRefusal(experiment, experiment.Config?.Metric);
            if (refusal != null)
            {
                if (!force)
                {
                    ErrorConsole.Error(Markup.Escape($"'{experimentId}' does not pass the quality gate: {refusal}. "
                               + "Use --force to promote it anyway."));
                    return 1;
                }

                // Under --json, narration is routed to stderr, so the warning never breaks the document.
                AnsiConsole.MarkupLineInterpolated(
                        $"[yellow]Warning:[/] promoting despite the quality gate (--force): {refusal}.");
            }

            // The project's own gate policy (mloop.yaml `gate:`), judged on its evaluation set.
            var policyRefusal = await modelRegistry.GatePolicyRefusalAsync(resolvedModelName, experimentId, CancellationToken.None);
            if (policyRefusal != null)
            {
                if (!force)
                {
                    ErrorConsole.Error(Markup.Escape($"'{experimentId}' does not pass the gate policy: {policyRefusal}. "
                               + "Use --force to promote it anyway."));
                    return 1;
                }
                AnsiConsole.MarkupLineInterpolated(
                        $"[yellow]Warning:[/] promoting despite the gate policy (--force): {policyRefusal}.");
            }

            // Passes the gate, but its predicted labels are not what it is good for.
            var gateWarning = ModelRegistry.QualityGateWarning(experiment);
            if (gateWarning != null)
            {
                AnsiConsole.MarkupLineInterpolated($"[yellow]Warning:[/] {gateWarning}.");
            }

            if (!jsonOutput)
                ShowPromotionDetails(resolvedModelName, experiment, autoSelectionReason);

            // Check if replacing existing production model
            var currentProduction = await modelRegistry.GetProductionOrNoneAsync(resolvedModelName, CancellationToken.None);

            // --decide-only: report the selection verdict without moving the production pointer.
            // Lets a consumer with its own system-of-record delegate mloop's direction-aware
            // best/latest selection (SelectExperiment) while applying the promotion in its own store.
            if (decideOnly)
            {
                if (jsonOutput)
                    OutputDecisionAsJson(resolvedModelName, experimentId, autoSelectionReason, currentProduction?.ExperimentId);
                else
                    ShowDecision(resolvedModelName, experimentId, autoSelectionReason, currentProduction?.ExperimentId);
                return 0;
            }

            // Promoting what is already in production changes nothing: no backup of the model onto itself, no new record in the
            // history, no confirmation to answer. --force still promotes it again.
            if (currentProduction != null && !force
                && currentProduction.ExperimentId.Equals(experimentId, StringComparison.OrdinalIgnoreCase))
            {
                if (jsonOutput)
                    OutputUnchangedAsJson(resolvedModelName, experimentId, autoSelectionReason);
                else
                    AnsiConsole.MarkupLineInterpolated($"[green]✓[/] '{experimentId}' is already the production model of '{resolvedModelName}' — nothing to change (--force promotes it again).");
                return 0;
            }

            // Training would have kept this model in staging when it does not beat production. The gate and the gate policy were
            // answered above (and printed under --force); what is left is the comparison with production, which an explicit
            // promote otherwise makes without a word about which model scores better. The reason is the one training reports.
            string? notBetterThanProduction = null;
            if (currentProduction != null && refusal == null && policyRefusal == null
                && !currentProduction.ExperimentId.Equals(experimentId, StringComparison.OrdinalIgnoreCase))
            {
                notBetterThanProduction = await modelRegistry.NotBeatingProductionReasonAsync(
                    resolvedModelName, experimentId, experiment.Config?.Metric ?? string.Empty, CancellationToken.None);
            }

            if (currentProduction != null && !jsonOutput)
            {
                AnsiConsole.MarkupLine($"[yellow]Warning:[/] This will replace the current production model: [cyan]{currentProduction.ExperimentId}[/]");
                if (notBetterThanProduction != null)
                    AnsiConsole.MarkupLineInterpolated($"[yellow]Note:[/] automatic promotion would have left it in staging — {notBetterThanProduction}.");
                AnsiConsole.WriteLine();

                // --json is a non-interactive automation surface: never prompt there.
                if (!force && !Console.IsInputRedirected)
                {
                    if (!AnsiConsole.Confirm("Continue with promotion?"))
                    {
                        AnsiConsole.MarkupLine("[grey]Promotion cancelled.[/]");
                        return 0;
                    }
                }
            }

            // Create promotion manager for backup + history
            var promotionManager = new FilePromotionManager(projectRoot);
            var origin = new PromotionOrigin(PromotionVia.Cli, by);

            // Backup current production before promotion
            string? backupPath = null;
            if (!noBackup && currentProduction != null)
            {
                backupPath = await promotionManager.BackupProductionAsync(resolvedModelName);
            }

            if (jsonOutput)
            {
                await modelRegistry.PromoteAsync(resolvedModelName, experimentId, PromotionActions.Promote, policyRefusal, origin, CancellationToken.None);
            }
            else
            {
                // Promote with progress indicator
                await AnsiConsole.Status()
                    .Spinner(Spinner.Known.Dots)
                    .StartAsync("[yellow]Promoting to production...[/]", async ctx =>
                    {
                        await modelRegistry.PromoteAsync(resolvedModelName, experimentId, PromotionActions.Promote, policyRefusal, origin, CancellationToken.None);
                        ctx.Status("[green]Promotion complete![/]");
                    });
            }

            if (jsonOutput)
            {
                OutputAsJson(resolvedModelName, experimentId, autoSelectionReason,
                    currentProduction?.ExperimentId, backupPath, gateWarning, notBetterThanProduction);
            }
            else
            {
                ShowPromotionResult(resolvedModelName, experimentId, backupPath);
            }

            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "promote");
            return 1;
        }
    }

    /// <summary>
    /// Picks the newest (--latest) or best-metric (--best) completed experiment. Metric comparison
    /// is direction-aware via <see cref="MetricDirection"/> (rmse-style = lower wins).
    /// </summary>
    /// <param name="gateRefusals">
    /// For --best: experiments the quality gate refuses, with the reason. They are not candidates —
    /// the best experiment is the best one that may go to production, not the highest number. An
    /// accuracy of 0.993 from a model answering one class outranked every model that had learned.
    /// </param>
    internal static (string? ExperimentId, string? Reason, string? Error) SelectExperiment(
        IReadOnlyList<ExperimentSummary> candidates, string modelName, bool best,
        IReadOnlyDictionary<string, string>? gateRefusals = null)
    {
        var experiments = candidates
            .Where(e => e.Status.Equals("Completed", StringComparison.OrdinalIgnoreCase))
            .ToList();

        if (experiments.Count == 0)
            return (null, null,
                $"No completed experiments found for model '{modelName}'. Run 'mloop train --name {modelName}' first.");

        if (!best)
        {
            var newest = experiments.OrderByDescending(e => e.Timestamp).First();
            return (newest.ExperimentId, "latest", null);
        }

        var scored = experiments.Where(e => e.BestMetric.HasValue && !string.IsNullOrEmpty(e.MetricName)).ToList();
        if (scored.Count == 0)
            return (null, null,
                $"No completed experiment for model '{modelName}' has a recorded metric — cannot select --best. " +
                "Use --latest or an explicit experiment ID.");

        if (gateRefusals is { Count: > 0 })
        {
            var refused = scored.Where(e => gateRefusals.ContainsKey(e.ExperimentId)).ToList();
            scored = [.. scored.Except(refused)];
            if (scored.Count == 0)
                return (null, null,
                    $"No completed experiment for model '{modelName}' passes the quality gate — "
                    + string.Join("; ", refused.Select(e => $"{e.ExperimentId}: {gateRefusals[e.ExperimentId]}"))
                    + ". Promote one explicitly with --force to override.");
        }

        // Comparing across different metric names is meaningless; require a single metric.
        var metricNames = scored.Select(e => e.MetricName!.ToLowerInvariant()).Distinct().ToList();
        if (metricNames.Count > 1)
            return (null, null,
                $"Experiments for model '{modelName}' were optimized for different metrics ({string.Join(", ", metricNames)}) — " +
                "--best cannot compare across them. Use --latest or an explicit experiment ID.");

        // The same metric name over differently weighted rows is not one scale either: a metric
        // weighted toward rare, re-checked cases and an unweighted one describe different
        // distributions, so "best" between them is not a judgement --best can make.
        // Promotion is an act, so a mix is refused rather than narrowed the way status narrows it.
        {
            var groups = scored
                .GroupBy(e => Weighting.Of(e.WeightColumn))
                .ToList();
            if (groups.Count > 1)
                return (null, null,
                    $"Experiments for model '{modelName}' were measured with different row weights ("
                    + string.Join("; ", groups.Select(g =>
                        $"{string.Join(", ", g.Select(e => e.ExperimentId))}: {g.Key}"))
                    + ") — --best cannot compare across them. Score the candidates on one evaluation set "
                    + "(mloop evaluate <experiment> <file> --weight <column>) and promote one by its ID.");

            // Nor is a score on groups the model has not seen one scale with a score on more rows of the groups it has.
            var splits = scored.GroupBy(e => HeldOut.By(e.SplitGroup)).ToList();
            if (splits.Count > 1)
                return (null, null,
                    $"Experiments for model '{modelName}' were measured on different kinds of test rows ("
                    + string.Join("; ", splits.Select(g => $"{string.Join(", ", g.Select(e => e.ExperimentId))}: {g.Key}"))
                    + ") — --best cannot compare across them. Score the candidates on one evaluation set none was trained on "
                    + "(mloop evaluate <experiment> <file> --against <experiment>) and promote one by its ID.");
        }

        var lowerIsBetter = MetricDirection.IsLowerBetter(metricNames[0]);
        var winner = (lowerIsBetter
                ? scored.OrderBy(e => e.BestMetric!.Value)
                : scored.OrderByDescending(e => e.BestMetric!.Value))
            .ThenByDescending(e => e.Timestamp) // deterministic tie-break: newer wins
            .First();

        return (winner.ExperimentId, $"best {metricNames[0]}={MetricSanitizer.Display(metricNames[0], winner.BestMetric!.Value)}", null);
    }

    private static void ShowPromotionDetails(string modelName, ExperimentData experiment, string? autoSelectionReason)
    {
        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule($"[bold]Promoting to Production[/]").LeftJustified());
        AnsiConsole.WriteLine();

        if (autoSelectionReason != null)
            AnsiConsole.MarkupLineInterpolated($"[grey]Auto-selected ({autoSelectionReason})[/]");

        var table = new Table()
            .Border(TableBorder.Rounded)
            .BorderColor(Color.Grey);

        table.AddColumn("[bold]Property[/]");
        table.AddColumn("[bold]Value[/]");

        table.AddRow("Model", $"[cyan]{modelName}[/]");
        table.AddRow("Experiment ID", $"[cyan]{experiment.ExperimentId}[/]");
        table.AddRow("Task", $"[yellow]{experiment.Task}[/]");
        table.AddRow("Timestamp", TimestampDisplay.Local(experiment.Timestamp));

        if (experiment.Metrics != null && experiment.Metrics.Any())
        {
            var metricsStr = string.Join(", ", experiment.Metrics.Select(m => $"{m.Key}={MetricSanitizer.Display(m.Key, m.Value)}"));
            table.AddRow("Metrics", $"[yellow]{metricsStr}[/]");
        }

        if (experiment.Result != null)
        {
            table.AddRow("Best Trainer", $"[green]{Markup.Escape(experiment.Result.BestTrainer)}[/]");
            table.AddRow("Training Time", $"{experiment.Result.TrainingTimeSeconds:F2}s");
        }

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();
    }

    private static void ShowPromotionResult(string modelName, string experimentId, string? backupPath)
    {
        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule("[green]Promotion Complete![/]").LeftJustified());
        AnsiConsole.WriteLine();

        AnsiConsole.MarkupLine($"[green]>[/] Model: [cyan]{modelName}[/]");
        AnsiConsole.MarkupLine($"[green]>[/] Experiment: [cyan]{experimentId}[/]");
        AnsiConsole.MarkupLine($"[green]>[/] Status: [green bold]production[/]");
        if (backupPath != null)
        {
            ValueLine.Write("[green]>[/] Backup: ", backupPath);
        }
        AnsiConsole.WriteLine();

        AnsiConsole.MarkupLine("[yellow]Next steps:[/]");
        foreach (var step in NextStepsAfterPromotion(modelName))
            AnsiConsole.MarkupLine($"  {Markup.Escape(step)}");
        AnsiConsole.WriteLine();
    }

    /// <summary>
    /// What to run once a model is in production: answer with it, and see the project as it now stands. Every line is a command the CLI
    /// accepts as written — the second one was <c>mloop info --name</c>, which takes a data file and no model name, and failed.
    /// </summary>
    internal static string[] NextStepsAfterPromotion(string modelName) =>
        [$"mloop predict --name {modelName}", "mloop status"];

    private static void OutputAsJson(
        string modelName, string experimentId, string? autoSelectionReason,
        string? previousProduction, string? backupPath, string? qualityWarning, string? notBetterThanProduction)
    {
        var options = new JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        Console.WriteLine(JsonSerializer.Serialize(new
        {
            Model = modelName,
            ExperimentId = experimentId,
            Status = "promoted",
            SelectedBy = autoSelectionReason ?? "explicit",
            PreviousProduction = previousProduction,
            BackupPath = backupPath,
            QualityWarning = qualityWarning,
            NotBetterThanProduction = notBetterThanProduction,
        }, options));
    }

    /// <summary>The experiment asked for is the one in production already: <c>status: "unchanged"</c>, nothing moved, nothing backed up.</summary>
    private static void OutputUnchangedAsJson(string modelName, string experimentId, string? autoSelectionReason)
    {
        var options = new JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        Console.WriteLine(JsonSerializer.Serialize(new
        {
            Model = modelName,
            ExperimentId = experimentId,
            Status = "unchanged",
            SelectedBy = autoSelectionReason ?? "explicit",
            PreviousProduction = experimentId,
            BackupPath = (string?)null,
            QualityWarning = (string?)null,
        }, options));
    }

    /// <summary>
    /// --decide-only JSON: the promotion verdict only (which experiment, how it was selected,
    /// whether it would replace the current production), with the pointer left untouched
    /// (<c>applied: false</c>) so an external-SoR consumer applies it in its own store.
    /// </summary>
    private static void OutputDecisionAsJson(
        string modelName, string experimentId, string? autoSelectionReason, string? currentProduction)
    {
        var options = new JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        Console.WriteLine(JsonSerializer.Serialize(new
        {
            Model = modelName,
            ExperimentId = experimentId,
            Status = "decided",
            SelectedBy = autoSelectionReason ?? "explicit",
            CurrentProduction = currentProduction,
            WouldReplace = currentProduction != null && currentProduction != experimentId,
            Applied = false,
        }, options));
    }

    private static void ShowDecision(
        string modelName, string experimentId, string? autoSelectionReason, string? currentProduction)
    {
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine($"[grey]Decision only — production pointer not moved.[/]");
        AnsiConsole.MarkupLine($"[green]>[/] Would promote: [cyan]{experimentId}[/]" +
            (autoSelectionReason != null ? $" [grey]({autoSelectionReason})[/]" : ""));
        if (currentProduction != null && currentProduction != experimentId)
            AnsiConsole.MarkupLine($"[green]>[/] Would replace current production: [cyan]{currentProduction}[/]");
        else if (currentProduction == experimentId)
            AnsiConsole.MarkupLine($"[green]>[/] Already in production.");
        AnsiConsole.MarkupLine($"[grey]  Run without [blue]--decide-only[/] to apply.[/]");
        AnsiConsole.WriteLine();
    }

    private static int HistoryConflict(bool jsonOutput)
    {
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;
        ErrorConsole.Error(Markup.Escape("--history lists the promotions and changes nothing: it takes no experiment, --latest, --best, --force or --decide-only."));
        return 1;
    }

    /// <summary>
    /// <c>promote --history</c>: the production slot's changes, oldest first — the history
    /// <c>rollback</c> reads, with the quality gate's outcome at each change.
    /// </summary>
    private static async Task<int> ShowHistoryAsync(string? modelName, bool jsonOutput)
    {
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;
        string projectRoot;
        try
        {
            projectRoot = new ProjectDiscovery(new FileSystemManager()).FindRoot();
        }
        catch (InvalidOperationException)
        {
            ErrorConsole.Error(Markup.Escape("Not inside a MLoop project. Run 'mloop init' to create a new project."));
            return 1;
        }

        var name = CommandContext.ResolveModelName(modelName);
        var history = await new FilePromotionManager(projectRoot).GetHistoryAsync(name);
        if (jsonOutput)
        {
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                modelName = name,
                promotions = PromotionHistoryView.Rows(history),
                // The rows are a named record: its properties are written as the options name them (camelCase, as the other answers of this command).
            }, new JsonSerializerOptions { WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.CamelCase }));
            return 0;
        }

        if (history.Count == 0)
        {
            AnsiConsole.MarkupLineInterpolated($"[grey]No promotion recorded for '{name}'.[/]");
            return 0;
        }
        // What each change replaced is the row above it, so the table leaves it to --json
        // (previousExperimentId) — with it the rows no longer fit 80 columns.
        // One metric for the whole history is the usual case: it goes in the heading, and the cells keep
        // only values — with the name in every cell the table outgrew 80 columns and rows split in two.
        var metrics = history.Select(r => r.Metric).Where(m => m is not null).Distinct().ToList();
        var oneMetric = metrics.Count == 1 ? metrics[0] : null;
        var table = new Table().Border(TableBorder.Rounded)
            .Title($"[bold]Promotions — {Markup.Escape(name)}[/]")
            .AddColumn(Markup.Escape(TimestampDisplay.ZoneHeading("When")))
            .AddColumn("Experiment")
            .AddColumn("How")
            .AddColumn("Gate")
            .AddColumn(new TableColumn(Markup.Escape(oneMetric ?? "Metric")).RightAligned());
        foreach (var r in history)
            table.AddRow(
                Markup.Escape(TimestampDisplay.LocalWithoutZone(r.Timestamp)),
                Markup.Escape(r.ExperimentId),
                Markup.Escape(r.Action),
                r.Gate switch
                {
                    PromotionGate.Forced => "[red]forced[/]",
                    PromotionGate.Passed when r.GateDetail is not null => "[yellow]passed*[/]",
                    PromotionGate.Passed => "[green]passed[/]",
                    PromotionGate.NotApplied => "[grey]not applied[/]",
                    _ => "[grey]-[/]",
                },
                Markup.Escape((oneMetric is null && r.Metric is not null ? r.Metric + " " : "")
                    + (r.MetricValue?.ToString("0.0000", System.Globalization.CultureInfo.InvariantCulture) ?? "-")));
        AnsiConsole.Write(table);
        foreach (var r in history.Where(r => r.GateDetail is not null))
            AnsiConsole.MarkupLineInterpolated($"[grey]{r.ExperimentId}: {r.GateDetail}[/]");
        foreach (var r in history.Where(r => r.Comparison is not null))
            AnsiConsole.MarkupLineInterpolated($"[grey]{r.ExperimentId}: {r.Comparison}[/]");
        return 0;
    }

}
