using System.Text.Json;
using System.Text.Json.Serialization;
using DataLens.Models;

namespace MLoop.CLI.Commands;

/// <summary>
/// Serializes non-finite doubles (NaN, ±Infinity) as JSON null instead of crashing or
/// emitting the invalid <c>NaN</c>/<c>Infinity</c> tokens. Statistical aspects such as
/// <c>importance</c> can produce an infinite condition number on multicollinear data — the
/// very case the aspect is meant to diagnose — and named-literal output would break strict
/// JSON parsers (e.g. the MCP bridge's <c>JSON.parse</c>). System.Text.Json routes
/// <see cref="Nullable{Double}"/> through this converter too, so both <c>double</c> and
/// <c>double?</c> stay valid, parseable JSON.
/// </summary>
internal sealed class FiniteDoubleConverter : JsonConverter<double>
{
    public override double Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
        => reader.GetDouble();

    public override void Write(Utf8JsonWriter writer, double value, JsonSerializerOptions options)
    {
        if (double.IsFinite(value))
            writer.WriteNumberValue(value);
        else
            writer.WriteNullValue();
    }
}

/// <summary>Structured JSON envelope for `mloop analyze` aspects (LLM-consumable).</summary>
public sealed record AnalyzeEnvelope(
    string Aspect,
    bool Available,
    string Summary,
    object? Data,
    IReadOnlyList<string> Flags,
    IReadOnlyList<string>? Warnings = null);

/// <summary>Maps DataLens reports to the analyze JSON envelope.</summary>
public static class AnalyzeJson
{
    private static readonly JsonSerializerOptions Options = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        Converters = { new FiniteDoubleConverter() }
    };

    public static string Serialize(AnalyzeEnvelope env) => JsonSerializer.Serialize(env, Options);

    public static AnalyzeEnvelope Unavailable(string aspect) => new(
        aspect, false,
        "DataLens is not available; install the DataLens NuGet package to enable analysis.",
        null, Array.Empty<string>());

    /// <summary>
    /// The distinct values of a column are counted until one more than this is seen: the count of a column that has more is where
    /// the counting stopped, not how many there are, and the profile says so (<c>uniqueCountCapped</c>).
    /// </summary>
    internal const int DistinctCountStopsAfter = 10_000;

    public static AnalyzeEnvelope MapProfile(
        ProfileReport? report,
        Dictionary<string, (long MissingCount, int UniqueCount)> stats,
        int rowCount,
        IReadOnlyCollection<string>? monotonicColumns = null,
        IReadOnlyCollection<string>? numberLikeTextFlags = null,
        string? label = null)
    {
        var profileLookup = new Dictionary<string, ColumnProfile>();
        if (report?.Columns != null)
            foreach (var c in report.Columns) profileLookup[c.Name] = c;

        var monotonicSet = monotonicColumns is { Count: > 0 }
            ? new HashSet<string>(monotonicColumns, StringComparer.OrdinalIgnoreCase)
            : null;

        var columns = new List<object>();
        var flags = new List<string>();

        foreach (var kvp in stats)
        {
            var name = kvp.Key;
            var missing = kvp.Value.MissingCount;
            var unique = kvp.Value.UniqueCount;
            var missingPct = rowCount > 0 ? missing / (double)rowCount * 100 : 0;
            // An empty cell is a value like any other, as training's exclusion rule reads it: one value beside gaps varies.
            var isConstant = unique == 1 && missing == 0;

            profileLookup.TryGetValue(name, out var p);
            columns.Add(new
            {
                name,
                dataType = p?.DataType ?? "unknown",
                missingCount = missing,
                missingPercent = Math.Round(missingPct, 2),
                uniqueCount = unique,
                uniqueCountCapped = unique > DistinctCountStopsAfter,
                isConstant,
                mean = p?.Mean,
                stdDev = p?.StdDev,
                min = p?.Min,
                max = p?.Max,
                unknownCodes = (p?.UnknownCodes ?? []).Select(code => new { value = code.Value, count = code.Count, spellings = code.Spellings })
            });

            if (isConstant) flags.Add($"constant-column: {name}");
            else if (missingPct > 30) flags.Add($"high-null: {name} ({missingPct:F1}%)");

            if (p?.UnknownCodes is { Count: > 0 } codes)
            {
                flags.Add($"unknown-code-candidate: {name} ({string.Join(", ", codes.Select(code => $"{code.Spellings[0]} in {code.Count} rows"))}, far from every other value; " +
                    (name.Equals(label, StringComparison.OrdinalIgnoreCase)
                        ? "if it stands for \"unknown\", those rows have no answer to learn from: leave them out with the prep step filter-rows, operator neq)"
                        : $"if it stands for \"unknown\", the prep step replace-values makes it missing: --columns {name} --values {string.Join(",", codes.SelectMany(code => code.Spellings))})"));
            }

            // strictly-increasing integer columns are likely ID/index — using them as
            // features causes leakage/overfitting. train already warns (CsvDataLoader.DetectMonotonicColumns);
            // surface the same signal here so the agent's FE loop can drop them (decision rule "ID/index").
            if (monotonicSet?.Contains(name) == true)
                flags.Add($"likely-index: {name} (strictly increasing integers; exclude to avoid leakage)");
        }

        // Columns the profile reads as text that are numbers to a reader: it gives them no statistics, and says nothing of why.
        if (numberLikeTextFlags is { Count: > 0 })
            flags.AddRange(numberLikeTextFlags);

        var summary = $"{columns.Count} column(s); "
            + $"{flags.Count(f => f.StartsWith("constant-column", StringComparison.Ordinal))} constant, "
            + $"{flags.Count(f => f.StartsWith("high-null", StringComparison.Ordinal))} high-null, "
            + $"{flags.Count(f => f.StartsWith("likely-index", StringComparison.Ordinal))} likely-index.";

        return new AnalyzeEnvelope("profile", true, summary, new { columns }, flags);
    }

    public static AnalyzeEnvelope MapCorrelation(CorrelationReport? report)
    {
        if (report == null)
            return new AnalyzeEnvelope("correlation", true, "No numeric columns to correlate.",
                new { highPairs = Array.Empty<object>(), multicollinearity = false }, Array.Empty<string>());

        var pairs = report.HighCorrelationPairs
            .OrderByDescending(p => p.AbsValue)
            .Select(p => new { column1 = p.Column1, column2 = p.Column2, pearson = Math.Round(p.Value, 4) })
            .ToList();

        bool multicollinearity = report.HighCorrelationPairs.Any(p => p.AbsValue >= 0.8);

        var flags = report.HighCorrelationPairs
            .Where(p => p.AbsValue >= 0.9)
            .OrderByDescending(p => p.AbsValue)
            .Select(p => $"duplicate-feature-candidate: {p.Column1}~{p.Column2} (r={p.Value:F2})")
            .ToList();

        var summary = pairs.Count == 0
            ? "No high-correlation pairs found among numeric columns."
            : $"{pairs.Count} high-correlation pair(s); multicollinearity {(multicollinearity ? "likely" : "unlikely")}.";

        return new AnalyzeEnvelope("correlation", true, summary,
            new { highPairs = pairs, multicollinearity }, flags);
    }

    /// <summary>
    /// Maps DataLens feature analysis into the importance envelope.
    /// <para>
    /// The <c>analyze importance</c> command always carries a label, so it must surface
    /// <em>target-aware</em> predictive importance (permutation for numeric targets,
    /// mutual-info/ANOVA for categorical) rather than the target-agnostic structural
    /// (variance/condition-number) ranking — structural importance over-ranks features that
    /// the model never uses (seen on a real manufacturing set: KWh ranked high structurally yet predictively inert).
    /// </para>
    /// <para>
    /// In every case the label column itself is excluded: DataLens computes importance over
    /// the full numeric matrix (target included), so the target self-references at rank #1
    /// unless filtered here. Structural diagnostics (condition number, low-variance /
    /// high-correlation counts) are still surfaced as supplementary signal.
    /// </para>
    /// </summary>
    /// <summary>One ranked feature: its name and the score under the chosen importance method.</summary>
    public readonly record struct RankedFeature(string Feature, double Score);

    /// <summary>The method name of a ranking built from the categorical columns (mutual information with a categorical label).</summary>
    public const string CategoricalMethod = "mutual-info-categorical";

    /// <summary>The method name of a ranking of the categorical columns against a numeric label (the share of its variance their values explain).</summary>
    public const string CategoricalRatioMethod = "correlation-ratio-categorical";

    /// <summary>True for either ranking of the categorical columns — the one built from them rather than from the numeric analyses.</summary>
    public static bool IsCategoricalMethod(string? method) => method == CategoricalMethod || method == CategoricalRatioMethod;

    /// <summary>
    /// The scores of the categorical columns and the name of the method that made them: mutual information against a categorical label,
    /// the correlation ratio against a numeric one (DataLens fills exactly one of the two, by the label's kind).
    /// </summary>
    private static (string Method, List<(string Name, double Score)> Items)? CategoricalSource(FeatureReport? features)
    {
        if (features?.CategoricalMutualInfo is { Features.Count: > 0 } mi)
            return (CategoricalMethod, mi.Features.Select(f => (f.Name, f.Mi)).ToList());
        if (features?.CategoricalCorrelationRatio is { Features.Count: > 0 } ratio)
            return (CategoricalRatioMethod, ratio.Features.Select(f => (f.Name, f.Ratio)).ToList());
        return null;
    }

    /// <summary>
    /// True when a candidate importance source has at least one finite, non-zero score among the
    /// non-label features — i.e. it actually discriminates. Guards against degenerate all-zero
    /// rankings (see RankImportance) before that source is preferred over structural.
    /// </summary>
    private static bool HasSignal(IEnumerable<(string Name, double Score)>? scores, string? label)
    {
        if (scores == null) return false;
        return scores
            .Where(s => string.IsNullOrEmpty(label) || !string.Equals(s.Name, label, StringComparison.Ordinal))
            .Any(s => double.IsFinite(s.Score) && Math.Abs(s.Score) > 1e-9);
    }

    /// <summary>
    /// Selects the importance ranking from a DataLens feature report: target-aware source first
    /// (permutation → mutual-info → ANOVA), structural variance last; the label column is always
    /// excluded. Shared by the JSON envelope and the console renderer so both stay consistent.
    /// Returns method = null with an empty list when no scores are available.
    /// </summary>
    public static (string? Method, IReadOnlyList<RankedFeature> Ranking) RankImportance(
        FeatureReport? features, string? label)
    {
        var structural = features?.Importance;

        // Choose the ranking source: target-aware first, structural as last resort.
        // A target-aware source is only used when it carries signal among the non-label
        // features — DataLens currently leaves the target column in the feature matrix, so a
        // model can predict the target from itself and leave every real feature at importance 0
        // (degenerate). When that happens we fall back to structural rather than surface a
        // useless all-zero ranking. (See DataLens issue: target not excluded from matrix.)
        List<(string Name, double Score)>? raw = null;
        string? method = null;

        if (HasSignal(features?.Permutation?.Features.Select(f => (f.Name, f.Importance)), label))
        {
            raw = features!.Permutation!.Features.Select(f => (f.Name, f.Importance)).ToList();
            method = "permutation";
        }
        else if (features?.Univariate is { Features.Count: > 0 } univariate)
        {
            // Permutation importance is not given for features that nearly determine one another: each column's own
            // association with the label is the ranking then, and not the structural scores, which do not look at the label.
            raw = univariate.Features.Select(f => (f.Name, Math.Abs(f.Rho))).ToList();
            method = "spearman";
        }
        else if (HasSignal(features?.MutualInfo?.Features.Select(f => (f.Name, f.Mi)), label))
        {
            raw = features!.MutualInfo!.Features.Select(f => (f.Name, f.Mi)).ToList();
            method = "mutual-info";
        }
        else if (HasSignal(features?.Anova?.Features.Select(f => (f.Name, f.FStatistic)), label))
        {
            raw = features!.Anova!.Features.Select(f => (f.Name, f.FStatistic)).ToList();
            method = "anova-f";
        }
        else if (CategoricalSource(features) is { } categoricalSource && HasSignal(categoricalSource.Items, label))
        {
            // The numeric sources read a numeric matrix only, so a table whose features are all categories has none of
            // them. Categorical features are scored against a categorical label on their contingency table.
            raw = categoricalSource.Items;
            method = categoricalSource.Method;
        }
        else if (structural is { Scores.Count: > 0 })
        {
            raw = structural.Scores.Select(s => (s.Name, s.Score)).ToList();
            method = "structural";
        }
        else if (CategoricalSource(features) is { } zeroed)
        {
            // Every categorical column scored zero (none relates to the label): that is an answer — a ranking of zeros —
            // and not "no scores".
            raw = zeroed.Items;
            method = zeroed.Method;
        }

        if (raw == null || raw.Count == 0)
            return (null, Array.Empty<RankedFeature>());

        var ranking = raw
            .Where(r => string.IsNullOrEmpty(label) || !string.Equals(r.Name, label, StringComparison.Ordinal))
            .OrderByDescending(r => r.Score)
            .Select(r => new RankedFeature(r.Name, RoundScore(r.Score)))
            .ToList();

        return (method, ranking);
    }

    /// <summary>
    /// A score to four places. A permutation score is the fall of the model's own score, so a column the model
    /// does not use can sit a few millionths below zero; rounded, that is negative zero, which prints as "-0.0000".
    /// </summary>
    private static double RoundScore(double score)
    {
        var rounded = Math.Round(score, 4);
        return rounded == 0 ? 0.0 : rounded;
    }

    /// <summary>
    /// The categorical columns scored against a categorical label, strongest first — the second ranking beside a numeric one. The two
    /// are different estimators (a contingency table's mutual information against the numeric analyses') and are not one scale, so a
    /// table with both gets both rankings and neither is merged into the other. Empty when the numeric method <em>is</em> the categorical
    /// one (it is then the main ranking), or when there is nothing to rank.
    /// </summary>
    public static (string? Method, IReadOnlyList<RankedFeature> Ranking) RankCategorical(FeatureReport? features, string? label, string? method)
    {
        if (IsCategoricalMethod(method) || CategoricalSource(features) is not { } source)
            return (null, Array.Empty<RankedFeature>());
        var ranking = source.Items
            .Where(f => string.IsNullOrEmpty(label) || !string.Equals(f.Name, label, StringComparison.Ordinal))
            .OrderByDescending(f => f.Score)
            .Select(f => new RankedFeature(f.Name, RoundScore(f.Score)))
            .ToList();
        return (ranking.Count == 0 ? null : source.Method, ranking);
    }

    /// <summary>
    /// The file's feature columns that the ranking does not hold — in file order. Importance is scored on the
    /// columns the analysis reads as numbers, so a text or category column is not ranked; without this a reader
    /// sees two columns ranked and concludes the third does not matter (a model may rely on it most).
    /// </summary>
    public static IReadOnlyList<string> NotRanked(IReadOnlyList<string>? fileColumns, string? label, IReadOnlyList<RankedFeature> ranking)
    {
        if (fileColumns is null) return Array.Empty<string>();
        var ranked = ranking.Select(r => r.Feature).ToHashSet(StringComparer.Ordinal);
        return fileColumns
            .Where(c => !string.IsNullOrWhiteSpace(c) && !string.Equals(c, label, StringComparison.Ordinal) && !ranked.Contains(c))
            .ToList();
    }

    /// <summary>The sentence that says which columns were not ranked and where to look instead.</summary>
    public static string NotRankedNote(IReadOnlyList<string> notRanked, string? method = null, bool categoricalRankedSeparately = false)
    {
        var covers = IsCategoricalMethod(method)
            ? "importance here covers the categorical columns, scored against the label (numeric columns are left out)"
            : categoricalRankedSeparately
                ? "importance here covers the columns read as numbers, and the categorical columns are ranked beside it (text and constant columns are left out)"
                : "importance here covers the columns read as numbers (text, category and constant columns are left out)";
        return $"not ranked: {string.Join(", ", notRanked)} — {covers}; `mloop explain` on a trained model scores every column the model reads";
    }

    public static AnalyzeEnvelope MapImportance(FeatureReport? features, string? label, IReadOnlyList<string>? fileColumns = null)
    {
        var structural = features?.Importance;
        var (method, rankedFeatures) = RankImportance(features, label);

        if (method == null)
            return new AnalyzeEnvelope("importance", true,
                "No feature importance scores available (numeric columns are scored against any label, categorical columns against a categorical label; this table has no column the analysis can score).",
                new { method = (string?)null, metric = (string?)null, ranking = Array.Empty<object>(), categorical = (object?)null, lowVarianceCount = 0, highCorrPairsCount = 0, conditionNumber = 0.0 },
                Array.Empty<string>());

        var ranking = rankedFeatures
            .Select(r => new { feature = r.Feature, score = r.Score })
            .ToList();
        var (categoricalMethod, categoricalRanked) = RankCategorical(features, label, method);
        var categorical = categoricalRanked.Count == 0
            ? null
            : new { method = categoricalMethod, ranking = categoricalRanked.Select(r => new { feature = r.Feature, score = r.Score }).ToList() };

        var conditionNumber = structural?.ConditionNumber ?? 0.0;
        var lowVariance = structural?.LowVarianceCount ?? 0;
        var highCorrPairs = structural?.HighCorrPairsCount ?? 0;

        var flags = new List<string>();
        var notRanked = NotRanked(fileColumns, label, [.. rankedFeatures, .. categoricalRanked]);
        if (notRanked.Count > 0)
            flags.Add(NotRankedNote(notRanked, method, categoricalRanked.Count > 0));
        if (features?.PermutationWithheld is { } withheld)
            flags.Add($"permutation-importance-withheld: {withheld}");
        if (conditionNumber > 1000)
            flags.Add($"multicollinearity-suspected (condition number {conditionNumber:F0})");
        if (lowVariance > 0)
            flags.Add($"low-variance-features: {lowVariance}");
        if (highCorrPairs > 0)
            flags.Add($"high-correlation-pairs: {highCorrPairs}");

        var top = ranking.Count > 0 ? ranking[0].feature : "(none)";
        var summary = $"{ranking.Count} feature(s) ranked by {method}; top = {top}."
            + (categoricalRanked.Count > 0 ? $" {categoricalRanked.Count} categorical column(s) ranked beside it by {categoricalMethod}." : "");

        return new AnalyzeEnvelope("importance", true, summary, new
        {
            method,
            // What the permutation scores are a fall of; the other methods name their unit themselves.
            metric = method == "permutation" ? PermutationSummary.Metric : null,
            ranking,
            categorical,
            lowVarianceCount = lowVariance,
            highCorrPairsCount = highCorrPairs,
            conditionNumber = Math.Round(conditionNumber, 2)
        }, flags);
    }

    /// <summary>
    /// A "highly-skewed" flag is only actionable for continuous columns. A low-cardinality column
    /// (e.g. a binary 1/2 rectifier id) has a mathematically-defined skewness that is really just its
    /// class balance — flagging it as skewed misleads a downstream agent into proposing a meaningless
    /// transform (observed in a live agent run). When per-column cardinality is supplied, the
    /// skew flag is suppressed at/below this distinct-value count.
    /// </summary>
    private const int SkewFlagMinCardinality = 3;

    public static AnalyzeEnvelope MapDistribution(
        DescriptiveReport? desc,
        DistributionReport? dist,
        IReadOnlyDictionary<string, (long MissingCount, int UniqueCount)>? stats)
    {
        var skew = new Dictionary<string, (double? Skewness, double? Kurtosis)>();
        if (desc?.Columns != null)
            foreach (var c in desc.Columns) skew[c.Name] = (c.Skewness, c.Kurtosis);

        var names = new List<string>();
        var byName = new Dictionary<string, ColumnDistribution>();
        if (dist?.Columns != null)
            foreach (var c in dist.Columns) { byName[c.Name] = c; names.Add(c.Name); }
        foreach (var n in skew.Keys) if (!byName.ContainsKey(n)) names.Add(n);

        var columns = new List<object>();
        var flags = new List<string>();
        foreach (var name in names)
        {
            skew.TryGetValue(name, out var s);
            byName.TryGetValue(name, out var d);
            columns.Add(new
            {
                name,
                skewness = s.Skewness,
                kurtosis = s.Kurtosis,
                isNormal = d?.IsNormal,
                sampleSize = d?.SampleSize,
                shapiroWilkP = d?.SwPValue,
                jarqueBeraP = d?.JbPValue,
                andersonDarlingP = d?.AdPValue
            });
            var lowCardinality = stats != null
                && stats.TryGetValue(name, out var st)
                && st.UniqueCount < SkewFlagMinCardinality;
            if (s.Skewness.HasValue && Math.Abs(s.Skewness.Value) > 1 && !lowCardinality)
                flags.Add($"highly-skewed: {name} (skew={s.Skewness.Value:F2})");
        }

        var summary = columns.Count == 0
            ? "No numeric columns to analyze for distribution."
            : $"{columns.Count} numeric column(s); {flags.Count} highly skewed.";

        return new AnalyzeEnvelope("distribution", true, summary, new { columns }, flags);
    }

    public static AnalyzeEnvelope MapOutliers(OutlierReport? report)
    {
        if (report == null)
            return new AnalyzeEnvelope("outliers", true, "No outlier analysis available (requires numeric columns).",
                new { outlierCount = 0, totalRows = 0, outlierPercentage = 0.0, isolationForestThreshold = (double?)null },
                Array.Empty<string>());

        var flags = new List<string>();
        if (report.OutlierPercentage > 10)
            flags.Add($"high-outlier-rate ({report.OutlierPercentage:F1}%)");

        var summary = $"{report.OutlierCount} / {report.TotalRows} rows are outliers ({report.OutlierPercentage:F2}%).";

        return new AnalyzeEnvelope("outliers", true, summary, new
        {
            outlierCount = report.OutlierCount,
            totalRows = report.TotalRows,
            outlierPercentage = Math.Round(report.OutlierPercentage, 2),
            isolationForestThreshold = report.IsolationForest != null
                ? Math.Round(report.IsolationForest.Threshold, 4) : (double?)null
        }, flags);
    }

    /// <summary>The significance level the series verdict reads both stationarity tests at.</summary>
    private const double SeriesLevel = 0.05;

    internal static string Invariant(FormattableString text) => text.ToString(System.Globalization.CultureInfo.InvariantCulture);

    /// <summary>Lags (numbered from <paramref name="firstLag"/>) whose value lies outside ±<paramref name="threshold"/>;
    /// lag 0 of an ACF is 1 by definition and is never listed.</summary>
    internal static IReadOnlyList<int> SignificantLags(IReadOnlyList<double> values, double threshold, int firstLag)
    {
        var lags = new List<int>();
        for (var i = 0; i < values.Count; i++)
        {
            var lag = firstLag + i;
            if (lag > 0 && Math.Abs(values[i]) > threshold) lags.Add(lag);
        }
        return lags;
    }

    private static bool Rejects(IReadOnlyList<TestLevel> levels) =>
        levels.FirstOrDefault(l => Math.Abs(l.Level - SeriesLevel) < 1e-9)?.Rejected ?? false;

    internal static string AdfReading(UnitRootTest adf) => Rejects(adf.Levels)
        ? "unit root rejected at 5% (looks stationary)"
        : "unit root not rejected at 5%";

    internal static string KpssReading(StationarityTest kpss) => Rejects(kpss.Levels)
        ? "stationarity rejected at 5% (looks non-stationary)"
        : "stationarity not rejected at 5%";

    /// <summary>
    /// What the two tests say together, read at 5%: the pair is opposite-null by design, so
    /// agreement is the finding and disagreement is a result in itself. How many differences (or
    /// what trend removal) to apply is the caller's policy — this reports the evidence, not a step.
    /// </summary>
    internal static string StationarityVerdict(SeriesStationarity stationarity)
    {
        var adfRejects = Rejects(stationarity.Adf.Levels);
        var kpssRejects = Rejects(stationarity.Kpss.Levels);
        return (adfRejects, kpssRejects) switch
        {
            (true, false) => "stationary",
            (false, true) => "non-stationary",
            _ => "unsettled"
        };
    }

    public static AnalyzeEnvelope MapSeries(
        string column,
        SeriesAutocorrelation autocorrelation,
        SeriesStationarity stationarity,
        SeriesPeriod period)
    {
        var verdict = StationarityVerdict(stationarity);
        var acfLags = SignificantLags(autocorrelation.Acf, autocorrelation.AcfThreshold, firstLag: 0);
        var pacfLags = SignificantLags(autocorrelation.Pacf, autocorrelation.PacfThreshold, firstLag: 1);
        var around = stationarity.AroundTrend ? "a linear trend" : "a constant level";

        var flags = new List<string>();
        switch (verdict)
        {
            case "non-stationary":
                flags.Add($"non-stationary: {column} (ADF keeps a unit root, KPSS rejects stationarity around {around}; "
                    + "differencing or detrending is a policy for the caller to choose)");
                break;
            case "unsettled":
                flags.Add($"stationarity-unsettled: {column} (ADF and KPSS do not point the same way at 5% around {around}; "
                    + "neither test settles it alone)");
                break;
        }
        if (period.Period is { } p)
            flags.Add($"seasonal-period: {column} repeats about every {p} observations");

        var summary = Invariant($"{column}: {autocorrelation.SampleSize} observations; {verdict} around {around}; ")
            + (period.Period is { } found ? Invariant($"dominant period {found}.") : "no dominant period.");

        return new AnalyzeEnvelope("series", true, summary, new
        {
            column,
            sampleSize = autocorrelation.SampleSize,
            stationarity = new
            {
                verdict,
                aroundTrend = stationarity.AroundTrend,
                adf = new
                {
                    statistic = stationarity.Adf.Statistic,
                    lags = stationarity.Adf.Lags,
                    observations = stationarity.Adf.Observations,
                    levels = stationarity.Adf.Levels.Select(l => new { level = l.Level, criticalValue = l.CriticalValue, rejected = l.Rejected })
                },
                kpss = new
                {
                    statistic = stationarity.Kpss.Statistic,
                    lags = stationarity.Kpss.Lags,
                    pValue = stationarity.Kpss.PValue,
                    pValueBound = stationarity.Kpss.PValueBound,
                    levels = stationarity.Kpss.Levels.Select(l => new { level = l.Level, criticalValue = l.CriticalValue, rejected = l.Rejected })
                }
            },
            autocorrelation = new
            {
                acf = autocorrelation.Acf,
                acfThreshold = autocorrelation.AcfThreshold,
                acfBartlettLimits = autocorrelation.AcfBartlettLimits,
                pacf = autocorrelation.Pacf,
                pacfThreshold = autocorrelation.PacfThreshold,
                significantAcfLags = acfLags,
                significantPacfLags = pacfLags
            },
            period = new
            {
                period = period.Period,
                candidates = period.Candidates.Select(c => new { period = c.Period, acf = c.Acf, powerShare = c.PowerShare })
            }
        }, flags);
    }
}
