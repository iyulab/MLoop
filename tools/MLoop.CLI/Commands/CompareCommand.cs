using System.CommandLine;
using System.Text.Json;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Evaluation;
using MLoop.Ops.Configuration;
using MLoop.Ops.Display;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop compare - Compare experiments side by side
/// </summary>
public static class CompareCommand
{
    public static Command Create()
    {
        var experimentsArgument = new Argument<string[]>("experiments")
        {
            Description = "Experiment IDs to compare (e.g., exp-001 exp-002)",
            Arity = ArgumentArity.ZeroOrMore
        };

        var nameOption = new Option<string?>("--name", "-n")
        {
            Description = "Model name (defaults to 'default'; used when comparing all experiments)"
        };

        var bestOption = new Option<int?>("--best")
        {
            Description = "Compare top N experiments by metric (default: all completed)"
        };

        var metricOption = new Option<string?>("--metric")
        {
            Description = "Sort by specific metric (default: best metric from training)"
        };

        var metricsFileOption = new Option<string?>("--metrics-file")
        {
            Description = "Provided-state mode: rank candidates and select the best from a JSON file of " +
                          "candidate metrics, without a local .mloop/ project (for distributed/external-SoR " +
                          "consumers). Use '-' to read from stdin. Implies --json. " +
                          "Input: [{\"id\":\"exp-a\",\"metrics\":{\"r_squared\":0.87}}, ...]"
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Output the result as JSON (machine-readable)"
        };

        var command = new Command("compare", "Compare experiments side by side");
        command.Arguments.Add(experimentsArgument);
        command.Options.Add(nameOption);
        command.Options.Add(bestOption);
        command.Options.Add(metricOption);
        command.Options.Add(metricsFileOption);
        command.Options.Add(jsonOption);

        command.SetAction((parseResult) =>
        {
            var experiments = parseResult.GetValue(experimentsArgument) ?? [];
            var name = parseResult.GetValue(nameOption);
            var best = parseResult.GetValue(bestOption);
            var metric = parseResult.GetValue(metricOption);
            var metricsFile = parseResult.GetValue(metricsFileOption);
            var json = parseResult.GetValue(jsonOption);
            return ExecuteAsync(experiments, name, best, metric, metricsFile, json);
        });

        return command;
    }

    private static async Task<int> ExecuteAsync(
        string[] experimentIds,
        string? modelName,
        int? bestCount,
        string? sortMetric,
        string? metricsFile,
        bool jsonOutput)
    {
        // Provided-state mode: rank/select from supplied metrics with no local .mloop/ project.
        // Read/decide only — never touches project state — so distributed consumers (external SoR)
        // can delegate mloop's direction-aware best-selection instead of re-implementing it.
        if (metricsFile != null)
            return await ExecuteProvidedStateAsync(metricsFile, sortMetric);

        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;

        try
        {
            var ctx = CommandContext.TryCreate();
            if (ctx == null) return 1;

            // Determine which experiments to compare
            List<ExperimentData> experimentsToCompare;

            // Requested IDs that failed to load. The human path says so in a warning line; the JSON
            // path reports them as `excluded` entries, so a consumer can tell "this one lost" from
            // "this one was never in the running".
            var notFound = new List<string>();

            // Support comma-separated experiment IDs (e.g., "exp-001,exp-002")
            experimentIds = experimentIds
                .SelectMany(id => id.Split(',', StringSplitOptions.RemoveEmptyEntries))
                .Select(id => id.Trim())
                .ToArray();

            if (experimentIds.Length > 0)
            {
                // Specific experiments provided
                var resolvedModelName = CommandContext.ResolveModelName(modelName);

                experimentsToCompare = [];
                foreach (var expId in experimentIds)
                {
                    try
                    {
                        var exp = await ctx.ExperimentStore.LoadAsync(resolvedModelName, expId, CancellationToken.None);
                        experimentsToCompare.Add(exp);
                    }
                    catch (FileNotFoundException)
                    {
                        notFound.Add(expId);
                        AnsiConsole.MarkupLine($"[yellow]Warning:[/] Experiment '{expId}' not found for model '{resolvedModelName}'");
                    }
                }
            }
            else
            {
                // Compare all experiments for the model (the default model when none is named, as everywhere else)
                var resolvedModelName = CommandContext.ResolveModelName(modelName);
                var summaries = await ctx.ExperimentStore.ListAsync(resolvedModelName, CancellationToken.None);
                // rank best-first by metric direction (not unconditionally descending), so
                // lower-is-better tasks aren't ordered worst-first.
                var completedSummaries = ExperimentRanking.OrderByQuality(
                        summaries.Where(s => s.Status.Equals("Completed", StringComparison.OrdinalIgnoreCase)))
                    .ToList();

                if (bestCount.HasValue && bestCount.Value > 0)
                {
                    completedSummaries = completedSummaries.Take(bestCount.Value).ToList();
                }

                experimentsToCompare = [];
                foreach (var summary in completedSummaries)
                {
                    var exp = await ctx.ExperimentStore.LoadAsync(resolvedModelName, summary.ExperimentId, CancellationToken.None);
                    experimentsToCompare.Add(exp);
                }
            }

            if (jsonOutput)
            {
                var production = await ctx.ModelRegistry.ListAsync(null, CancellationToken.None);
                return await EmitLocalComparisonJsonAsync(
                    experimentsToCompare,
                    notFound,
                    production.ToDictionary(m => m.ModelName, m => m.ExperimentId),
                    sortMetric,
                    ctx.ModelRegistry);
            }

            if (experimentsToCompare.Count == 0)
            {
                AnsiConsole.MarkupLine("[yellow]No experiments to compare.[/]");
                return 0;
            }

            if (experimentsToCompare.Count == 1)
            {
                AnsiConsole.MarkupLine("[yellow]Only one experiment found. Need at least 2 experiments to compare.[/]");
                return 0;
            }

            // Get production model for highlighting
            var productionModels = await ctx.ModelRegistry.ListAsync(null, CancellationToken.None);
            var productionDict = productionModels.ToDictionary(m => m.ModelName, m => m.ExperimentId);

            // Collect all metrics across experiments
            var allMetricNames = experimentsToCompare
                .Where(e => e.Metrics != null)
                .SelectMany(e => e.Metrics!.Keys)
                .Distinct()
                .OrderBy(m => m, StringComparer.OrdinalIgnoreCase)
                .ToList();

            // Sort experiments by metric: --metric flag, or optimizing metric from config
            var effectiveSortMetric = sortMetric;
            if (string.IsNullOrEmpty(effectiveSortMetric))
            {
                effectiveSortMetric = experimentsToCompare
                    .Select(e => e.Config.Metric)
                    .Where(m => !string.IsNullOrEmpty(m))
                    .FirstOrDefault();
            }

            // Resolve user-facing alias (e.g. "f1") to the canonical stored key ("f1_score")
            // so --sort / config metric isn't silently ignored when the alias differs.
            var sortKey = string.IsNullOrEmpty(effectiveSortMetric)
                ? null
                : MetricPolicy.ResolveMetricKey(effectiveSortMetric, allMetricNames);
            if (sortKey != null)
            {
                var sortLowerBetter = MLoop.Core.Evaluation.MetricDirection.IsLowerBetter(sortKey);

                experimentsToCompare = experimentsToCompare
                    .OrderBy(e => sortLowerBetter
                        ? (e.Metrics?.GetValueOrDefault(sortKey, 0) ?? 0)
                        : -(e.Metrics?.GetValueOrDefault(sortKey, 0) ?? 0))
                    .ToList();
            }

            // Display comparison
            AnsiConsole.WriteLine();
            var title = $"[bold]Experiment Comparison[/]";
            AnsiConsole.Write(new Rule(title).LeftJustified());
            AnsiConsole.WriteLine();

            // Create comparison table
            var table = new Table()
                .Border(TableBorder.Rounded)
                .BorderColor(Color.Grey);

            // Add metric column
            table.AddColumn(new TableColumn("[bold]Metric[/]").LeftAligned());

            // Add experiment columns
            foreach (var exp in experimentsToCompare)
            {
                var isProduction = productionDict.TryGetValue(exp.ModelName, out var prodExpId)
                    && exp.ExperimentId == prodExpId;

                var header = isProduction
                    ? $"[green bold]{exp.ExperimentId}[/]\n[green](Production)[/]"
                    : $"[cyan]{exp.ExperimentId}[/]";

                table.AddColumn(new TableColumn(header).Centered());
            }

            // Add basic info rows
            AddComparisonRow(table, "Model", experimentsToCompare, e => $"[blue]{e.ModelName}[/]");
            AddComparisonRow(table, "Task", experimentsToCompare, e => e.Task);
            AddComparisonRow(table, "Status", experimentsToCompare, e =>
                e.Status.Equals("Completed", StringComparison.OrdinalIgnoreCase)
                    ? "[green]Completed[/]"
                    : $"[yellow]{e.Status}[/]");
            AddComparisonRow(table, "Timestamp", experimentsToCompare,
                e => TimestampDisplay.LocalToMinutes(e.Timestamp));
            AddComparisonRow(table, "Time Limit", experimentsToCompare,
                e => $"{e.Config.TimeLimitSeconds}s");
            AddComparisonRow(table, "Label Column", experimentsToCompare,
                e => e.Config.LabelColumn ?? "-");
            var weightsDiffer = WeightsDiffer(experimentsToCompare);
            if (weightsDiffer)
                AddComparisonRow(table, "Weight", experimentsToCompare,
                    e => string.IsNullOrEmpty(e.Config.WeightColumn) ? "-" : Markup.Escape(e.Config.WeightColumn));
            var splitsDiffer = SplitsDiffer(experimentsToCompare);
            if (splitsDiffer)
                AddComparisonRow(table, "Split by", experimentsToCompare,
                    e => Markup.Escape(!string.IsNullOrEmpty(e.Config.SplitGroup) ? e.Config.SplitGroup : !string.IsNullOrEmpty(e.Config.SplitTime) ? $"{e.Config.SplitTime} (latest)" : "row"));

            // What each model was validated at on its training rows, beside the held-out numbers below: a difference between two
            // experiments that is smaller than these spreads is not one a held-out split can tell from the split.
            if (experimentsToCompare.Any(e => e.Result?.Refit?.Rows is not null))
                AddComparisonRow(table, "Saved model", experimentsToCompare,
                    e => e.Result?.Refit?.Rows is { } rows ? $"refit on all {rows:N0} rows" : "the measured one");
            if (experimentsToCompare.Any(e => e.Result?.Validated is not null))
                AddComparisonRow(table, "Validated", experimentsToCompare,
                    e => e.Result?.Validated is { } v ? Markup.Escape(ValidatedCell(v)) : "[grey]-[/]");

            // Add separator
            table.AddEmptyRow();

            // Add metrics rows with highlighting for best values
            if (allMetricNames.Count > 0)
            {
                foreach (var metricName in allMetricNames)
                {
                    var values = experimentsToCompare
                        .Select(e => e.Metrics?.GetValueOrDefault(metricName))
                        .ToList();

                    // Find best value (handle both higher-is-better and lower-is-better)
                    var isLowerBetter = MLoop.Core.Evaluation.MetricDirection.IsLowerBetter(metricName);

                    double? bestValue = null;
                    if (values.Any(v => v.HasValue))
                    {
                        var nonNullValues = values.Where(v => v.HasValue).Select(v => v!.Value);
                        bestValue = isLowerBetter ? nonNullValues.Min() : nonNullValues.Max();
                        // Every value being "not measured" leaves nothing to call the best.
                        if (MetricSanitizer.IsUndefinedSentinel(metricName, bestValue.Value))
                            bestValue = null;
                    }

                    var row = new List<string> { $"[bold]{metricName}[/]" };
                    foreach (var value in values)
                    {
                        if (value.HasValue)
                        {
                            var isBest = bestValue.HasValue && Math.Abs(value.Value - bestValue.Value) < 0.0001;
                            var formatted = MetricSanitizer.Display(metricName, value.Value);
                            row.Add(isBest ? $"[green bold]{formatted}[/]" : $"[yellow]{formatted}[/]");
                        }
                        else
                        {
                            row.Add("[grey]-[/]");
                        }
                    }

                    table.AddRow(row.ToArray());
                }
            }
            else
            {
                table.AddRow("[grey]No metrics available[/]");
            }

            AnsiConsole.Write(table);
            if (weightsDiffer)
                WarningConsole.Warn("These experiments' metrics were not measured the same way — rows weighted by different columns, " +
                                    "or some weighted and some not — so the best values above are not a ranking. Score them on one " +
                                    "evaluation set: mloop evaluate <experiment> <file> --weight <column>.");
            if (splitsDiffer)
                WarningConsole.Warn("These experiments were tested on different kinds of rows — groups held out whole, the latest rows, or rows held out one by one, which " +
                                    "also scores what a model remembers of the groups and the period it was trained on — so the best values above are not a ranking. Compare " +
                                    "two on an evaluation set neither was trained on: mloop evaluate <experiment> <file> --against <experiment>.");
            AnsiConsole.WriteLine();

            // Summary
            AnsiConsole.MarkupLine($"[grey]Compared {experimentsToCompare.Count} experiments[/]");

            // Recommendation: find the experiment with the best primary metric
            if (allMetricNames.Count > 0)
            {
                if (MetricToCompareBy(sortMetric, experimentsToCompare, allMetricNames) is not { } primaryMetric)
                {
                    AnsiConsole.MarkupLine($"[grey]None of these numbers says which model is better. Score each on labeled data: [blue]mloop evaluate <experiment> <data>[/][/]");
                    AnsiConsole.WriteLine();
                    return 0;
                }

                var isLowerBetter = MLoop.Core.Evaluation.MetricDirection.IsLowerBetter(primaryMetric);

                var rankedExperiments = experimentsToCompare
                    .Where(e => e.Metrics?.ContainsKey(primaryMetric) == true)
                    .OrderBy(e => isLowerBetter ? e.Metrics![primaryMetric] : -e.Metrics![primaryMetric])
                    .ToList();

                if (rankedExperiments.Count > 0)
                {
                    // The ranking is by metric; what may go to production is what the gates accept.
                    var (recommended, held) = await PromotionAdvice.ChooseAsync(rankedExperiments, productionDict, ctx.ModelRegistry);
                    foreach (var h in held)
                        WarningConsole.Warn($"{h.ExperimentId} ranks higher on {primaryMetric} but would not be promoted: {h.Reason}");

                    var recommendedExp = recommended is null ? null : rankedExperiments.First(e => e.ExperimentId == recommended);
                    var bestExp = rankedExperiments.First();
                    var isProduction = productionDict.TryGetValue(bestExp.ModelName, out var prodExpId)
                        && bestExp.ExperimentId == prodExpId;

                    if (recommendedExp is not null)
                    {
                        AnsiConsole.MarkupLine($"[grey]Recommendation: Consider promoting [cyan]{recommendedExp.ExperimentId}[/] to production (best {primaryMetric}: {MetricSanitizer.Display(primaryMetric, recommendedExp.Metrics![primaryMetric])})[/]");
                        AnsiConsole.MarkupLine($"[grey]  Run: [blue]mloop promote {recommendedExp.ExperimentId} --name {recommendedExp.ModelName}[/][/]");
                    }
                    else if (isProduction)
                    {
                        AnsiConsole.MarkupLine($"[grey]Best experiment [cyan]{bestExp.ExperimentId}[/] is already in production ({primaryMetric}: {MetricSanitizer.Display(primaryMetric, bestExp.Metrics![primaryMetric])})[/]");
                    }
                    else if (held.Count > 0)
                    {
                        AnsiConsole.MarkupLine("[grey]No compared experiment ahead of production passes the promotion gates — nothing to recommend.[/]");
                    }
                }
            }

            AnsiConsole.WriteLine();
            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "compare");
            return 1;
        }
    }

    /// <summary>
    /// The <c>--json</c> rendering of a local-state comparison.
    /// <para>
    /// The decision half — which metric, which direction, who won, was it a tie, who was left out —
    /// carries the <b>same keys as <see cref="ProvidedCompareResult"/></b> and is computed by the same
    /// function, so a consumer that already reads <c>--metrics-file</c> output reads this without
    /// branching on which mode produced it. What local state adds is enrichment (<c>experiments</c>:
    /// task, status, timestamp, config, every metric, production pointer), not a second vocabulary for
    /// the same decision.
    /// </para>
    /// <para>
    /// The two count guards the human path stops at ("no experiments", "need at least 2") are not
    /// error states, so this reports them as data rather than repeating the prose: zero experiments
    /// yields an empty ranking with a null winner, and one yields a ranking of one — the reading
    /// <see cref="CompareProvidedMetrics"/> already gives a single candidate. Exit code is unchanged
    /// from the human path in both cases.
    /// </para>
    /// </summary>
    private static bool WeightsDiffer(IReadOnlyCollection<ExperimentData> experiments)
        => Weighting.Differ(experiments.Select(e => Weighting.Of(e.Config.WeightColumn)));

    private static bool SplitsDiffer(IReadOnlyCollection<ExperimentData> experiments)
        => HeldOut.Differ(experiments.Select(e => HeldOut.By(e.Config.SplitGroup, e.Config.SplitTime)));

    private static async Task<int> EmitLocalComparisonJsonAsync(
        List<ExperimentData> experiments,
        IReadOnlyList<string> notFound,
        Dictionary<string, string> productionByModel,
        string? sortMetric,
        IModelRegistry registry)
    {
        var excluded = notFound
            .Select(id => new ProvidedExcludedEntry(id, "not-found"))
            .ToList();

        var allMetricNames = experiments
            .Where(e => e.Metrics != null)
            .SelectMany(e => e.Metrics!.Keys)
            .Distinct()
            .OrderBy(m => m, StringComparer.OrdinalIgnoreCase)
            .ToList();

        string? metric = null;
        string? direction = null;
        string? directionSource = null;
        string? best = null;
        var tie = false;
        IReadOnlyList<ProvidedRankEntry> ranking = [];

        if (experiments.Count > 0 && allMetricNames.Count > 0 && MetricToCompareBy(sortMetric, experiments, allMetricNames) is { } primaryMetric)
        {
            // Handed over explicitly: passing a resolved key keeps the provided-state default policy — which requires one metric
            // common to every candidate — out of a local comparison, where a partially-populated metric set is ordinary.
            var decision = CompareProvidedMetrics(
                experiments
                    .Select(e => new ProvidedCandidate(e.ExperimentId, e.Metrics ?? []))
                    .ToList(),
                primaryMetric);

            metric = decision.Metric;
            direction = decision.Direction;
            directionSource = decision.DirectionSource;
            best = decision.Best;
            tie = decision.Tie;
            ranking = decision.Ranking;
            // An experiment that loaded but never recorded the primary metric is excluded for a
            // different reason than one that never loaded — both are named, neither vanishes.
            excluded.AddRange(decision.Excluded);
        }

        // `best` is the metric's first; `recommended` is the first the promotion gates accept (null when
        // production already is, or none is), and `held` names each ranked ahead of it that they refuse.
        // An experiment named twice (`compare exp-001 exp-001`) is compared with itself, as without --json: one record per id here.
        var byId = experiments.GroupBy(e => e.ExperimentId).ToDictionary(g => g.Key, g => g.First());
        var advice = await PromotionAdvice.ChooseAsync(
            ranking.Where(r => byId.ContainsKey(r.Id)).Select(r => byId[r.Id]), productionByModel, registry);

        var payload = new
        {
            // The ranking below compares metrics measured over different distributions when true.
            weightsDiffer = WeightsDiffer(experiments),
            splitsDiffer = SplitsDiffer(experiments),
            warnings = JsonOutputScope.Warnings,
            metric,
            direction,
            directionSource,
            best,
            recommended = advice.Recommended,
            held = advice.Held.Select(h => new { id = h.ExperimentId, reason = h.Reason }).ToList(),
            tie,
            ranking = ranking.Select(r => new { id = r.Id, value = MetricSanitizer.Measured(metric, r.Value) }).ToList(),
            excluded,
            experiments = experiments
                .Select(e => new
                {
                    id = e.ExperimentId,
                    model = e.ModelName,
                    task = e.Task,
                    status = e.Status,
                    timestamp = e.Timestamp,
                    timeLimitSeconds = e.Config.TimeLimitSeconds,
                    autoTime = e.Config.AutoTime,
                    labelColumn = e.Config.LabelColumn,
                    weightColumn = e.Config.WeightColumn,
                    splitGroup = e.Config.SplitGroup,
                    splitTime = e.Config.SplitTime,
                    bestTrainer = e.Result?.BestTrainer,
                    isProduction = productionByModel.TryGetValue(e.ModelName, out var prodExpId)
                        && prodExpId == e.ExperimentId,
                    metrics = e.Metrics ?? [],
                    validated = e.Result?.Validated,
                    baseline = e.Result?.Baseline,
                    refit = e.Result?.Refit
                })
                .ToList()
        };

        Console.WriteLine(JsonSerializer.Serialize(payload, ProvidedJsonOptions));
        return 0;
    }

    /// <summary>
    /// The metric <paramref name="experiments"/> are ranked by: <c>--metric</c>, else the one the runs optimized (<c>auto</c> is what promotion
    /// judges the task on), else the first there is. <c>null</c> when nothing they recorded is a score and none was asked for: an
    /// <c>image-anomaly</c> run counts its pictures, and ranked by such a count the model of the most pictures was recommended.
    /// </summary>
    private static string? MetricToCompareBy(string? sortMetric, IReadOnlyList<ExperimentData> experiments, IReadOnlyCollection<string> recorded)
    {
        if (!string.IsNullOrEmpty(sortMetric))
            return MetricPolicy.ResolveMetricKey(sortMetric, recorded) ?? recorded.First();
        if (experiments.Any(e => TaskMetadata.IsUnjudged(e.Task, e.Config.LabelColumn)))
            return null;
        var first = experiments.FirstOrDefault(e => !string.IsNullOrEmpty(e.Config.Metric));
        return (first is null ? null : MetricPolicy.ResolveCanonicalMetricKey(first.Config.Metric, first.Task, recorded)) ?? recorded.First();
    }

    // ---- Provided-state comparison (no local .mloop/) ----

    /// <summary>A candidate to rank, supplied by an external caller (its own SoR).</summary>
    public sealed record ProvidedCandidate(string Id, Dictionary<string, double> Metrics);

    public sealed record ProvidedRankEntry(string Id, double Value);

    /// <summary>A candidate dropped from ranking, with why — never silently omitted.</summary>
    public sealed record ProvidedExcludedEntry(string Id, string Reason);

    public sealed record ProvidedCompareResult(
        string Metric,
        string Direction,
        string DirectionSource,
        string Best,
        bool Tie,
        IReadOnlyList<ProvidedRankEntry> Ranking,
        IReadOnlyList<ProvidedExcludedEntry> Excluded);

    private static readonly JsonSerializerOptions ProvidedJsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        Converters = { new MLoop.Core.Evaluation.MeasuredMetricsJsonConverter() }
    };

    /// <summary>
    /// Direction-aware ranking/best-selection over caller-supplied metrics — the same authority
    /// (<see cref="MetricDirection"/>) the local-state path uses, so a distributed consumer gets
    /// identical semantics without re-implementing them. Pure; no filesystem/project state.
    /// </summary>
    internal static ProvidedCompareResult CompareProvidedMetrics(
        IReadOnlyList<ProvidedCandidate> candidates, string? metric)
    {
        if (candidates.Count == 0)
            throw new ArgumentException("No candidates provided.");

        var allKeys = candidates.SelectMany(c => c.Metrics.Keys).Distinct().ToList();

        string metricKey;
        if (!string.IsNullOrWhiteSpace(metric))
        {
            metricKey = MetricPolicy.ResolveMetricKey(metric, allKeys)
                ?? throw new ArgumentException(
                    $"Metric '{metric}' not found in provided candidates. Available: {string.Join(", ", allKeys)}");
        }
        else
        {
            // Comparing across different metrics is meaningless; require a single shared metric.
            var common = allKeys.Where(k => candidates.All(c => c.Metrics.ContainsKey(k))).ToList();
            if (common.Count != 1)
                throw new ArgumentException(common.Count == 0
                    ? "No metric is present on all candidates; specify --metric."
                    : $"Multiple metrics present ({string.Join(", ", common)}); specify --metric.");
            metricKey = common[0];
        }

        var scored = candidates.Where(c => c.Metrics.ContainsKey(metricKey)).ToList();
        if (scored.Count == 0)
            throw new ArgumentException($"No candidate has metric '{metricKey}'.");

        // Candidates lacking the requested metric are excluded explicitly (with a reason) rather
        // than vanishing silently — a delegating consumer must be able to tell "won" from
        // "was the only one left".
        var excluded = candidates
            .Where(c => !c.Metrics.ContainsKey(metricKey))
            .Select(c => new ProvidedExcludedEntry(c.Id, "metric-missing"))
            .ToList();

        var lowerBetter = MetricDirection.IsLowerBetter(metricKey);
        var ranked = (lowerBetter
                ? scored.OrderBy(c => c.Metrics[metricKey])
                : scored.OrderByDescending(c => c.Metrics[metricKey]))
            .ToList();

        // Best is order-dependent only when the top values tie; surface that so a consumer can
        // apply its own tie policy (e.g. "keep champion") instead of relying on input order.
        var tie = ranked.Count >= 2
            && ranked[0].Metrics[metricKey] == ranked[1].Metrics[metricKey];

        return new ProvidedCompareResult(
            metricKey,
            lowerBetter ? "minimize" : "maximize",
            MetricDirection.IsKnown(metricKey) ? "known" : "default",
            ranked[0].Id,
            tie,
            ranked.Select(c => new ProvidedRankEntry(c.Id, c.Metrics[metricKey])).ToList(),
            excluded);
    }

    private sealed class CandidateDto
    {
        public string? Id { get; set; }
        public Dictionary<string, double>? Metrics { get; set; }
    }

    internal static IReadOnlyList<ProvidedCandidate> ParseCandidates(string json)
    {
        var dtos = JsonSerializer.Deserialize<List<CandidateDto>>(json,
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new ArgumentException("Metrics input did not parse to a candidate array.");

        var result = new List<ProvidedCandidate>();
        for (var i = 0; i < dtos.Count; i++)
        {
            var d = dtos[i];
            if (string.IsNullOrWhiteSpace(d.Id))
                throw new ArgumentException($"Candidate at index {i} is missing 'id'.");
            if (d.Metrics == null || d.Metrics.Count == 0)
                throw new ArgumentException($"Candidate '{d.Id}' is missing 'metrics'.");
            result.Add(new ProvidedCandidate(d.Id, d.Metrics));
        }
        return result;
    }

    private static async Task<int> ExecuteProvidedStateAsync(string metricsFile, string? metric)
    {
        // This mode answers only in JSON: the scope keeps stdout for the document and turns a reported
        // failure into one, while the cause also reaches stderr.
        using var machineOutput = new JsonOutputScope();
        try
        {
            string content;
            if (metricsFile == "-")
            {
                content = await Console.In.ReadToEndAsync();
            }
            else if (File.Exists(metricsFile))
            {
                content = await File.ReadAllTextAsync(metricsFile);
            }
            else
            {
                ErrorConsole.Error(Markup.Escape($"Metrics file not found: {metricsFile}"));
                return 1;
            }

            var result = CompareProvidedMetrics(ParseCandidates(content), metric);
            Console.WriteLine(JsonSerializer.Serialize(result, ProvidedJsonOptions));
            return 0;
        }
        catch (Exception ex) when (ex is ArgumentException or JsonException or IOException)
        {
            ErrorConsole.Error(Markup.Escape(ex.Message));
            return 1;
        }
    }

    /// <summary>The validated score as one cell: <c>r_squared 0.4316 ± 0.102</c> — the metric, its mean over the validation folds and the standard error.</summary>
    internal static string ValidatedCell(MLoop.Core.Models.ValidatedScore validated) =>
        $"{validated.Metric} {MetricSanitizer.Display(validated.Metric, validated.Value)} ± "
        + validated.StandardError.ToString("G3", System.Globalization.CultureInfo.InvariantCulture);

    private static void AddComparisonRow(
        Table table,
        string label,
        List<ExperimentData> experiments,
        Func<ExperimentData, string> valueSelector)
    {
        var row = new List<string> { $"[bold]{label}[/]" };
        row.AddRange(experiments.Select(valueSelector));
        table.AddRow(row.ToArray());
    }
}
