using FilePrepper.Pipeline;
using FilePrepper.Tasks.NormalizeData;
using FilePrepper.Tasks.WindowOps;

namespace MLoop.Core.Preprocessing;

/// <summary>
/// The prep step vocabulary and what each step needs — read by the executor that runs the steps
/// and by both validators (<c>mloop validate</c>, <c>mloop prep run</c>).
/// </summary>
/// <remarks>
/// The step names used to live in three lists — the executor's dispatch and a copy in each
/// validator — and they had drifted: <c>mloop validate</c> refused a <c>sample</c> step that
/// <c>mloop prep run</c> accepted and ran.
/// </remarks>
public static class PrepStepRules
{
    private static readonly Dictionary<string, string> Aliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["scale"] = "normalize",
        ["data-sampling"] = "sample",
    };

    // The aggregation methods of rolling and resample, by every spelling a config may use: the executor reads them here and both
    // validators check them here, so a method the executor cannot run is refused before it is run.
    private static readonly Dictionary<string, AggregationMethod> AggregationSpellings = new(StringComparer.OrdinalIgnoreCase)
    {
        ["mean"] = AggregationMethod.Mean,
        ["average"] = AggregationMethod.Mean,
        ["avg"] = AggregationMethod.Mean,
        ["min"] = AggregationMethod.Min,
        ["max"] = AggregationMethod.Max,
        ["sum"] = AggregationMethod.Sum,
        ["count"] = AggregationMethod.Count,
        ["std"] = AggregationMethod.Std,
        ["stdev"] = AggregationMethod.Std,
        ["var"] = AggregationMethod.Var,
        ["variance"] = AggregationMethod.Var,
        ["median"] = AggregationMethod.Median,
        ["first"] = AggregationMethod.First,
        ["last"] = AggregationMethod.Last,
    };

    /// <summary>The aggregation methods <c>rolling</c> and <c>resample</c> take (<c>method:</c>), in their canonical spelling.</summary>
    public static IReadOnlyList<string> AggregationMethods { get; } =
        ["mean", "min", "max", "sum", "count", "std", "var", "median", "first", "last"];

    /// <summary>Reads a <c>method:</c> of <c>rolling</c> or <c>resample</c>; false when it is not one of <see cref="AggregationMethods"/> (or an alias).</summary>
    public static bool TryParseAggregation(string? name, out AggregationMethod method)
    {
        method = default;
        return name is not null && AggregationSpellings.TryGetValue(name.Trim(), out method);
    }

    // The methods of `normalize` and `fill-missing`, by every spelling a config may use. Three places read them — the executor that
    // runs a step on the file, the builder that fits it inside training, and both validators — and the builder's own switch ended in
    // a default arm: `zscore` and `standard`, which the executor reads as z-score, were fitted inside training as min-max, and so was
    // any other word. One table, and a word that is not in it is a problem, not a default.
    private static readonly Dictionary<string, NormalizationMethod> NormalizationSpellings = new(StringComparer.OrdinalIgnoreCase)
    {
        ["min-max"] = NormalizationMethod.MinMax,
        ["min_max"] = NormalizationMethod.MinMax,
        ["minmax"] = NormalizationMethod.MinMax,
        ["z-score"] = NormalizationMethod.ZScore,
        ["z_score"] = NormalizationMethod.ZScore,
        ["zscore"] = NormalizationMethod.ZScore,
        ["standard"] = NormalizationMethod.ZScore,
        ["robust"] = NormalizationMethod.Robust,
    };

    private static readonly Dictionary<string, FillMethod> FillSpellings = new(StringComparer.OrdinalIgnoreCase)
    {
        ["mean"] = FillMethod.Mean,
        ["average"] = FillMethod.Mean,
        ["median"] = FillMethod.Median,
        ["mode"] = FillMethod.Mode,
        ["forward"] = FillMethod.Forward,
        ["ffill"] = FillMethod.Forward,
        ["backward"] = FillMethod.Backward,
        ["bfill"] = FillMethod.Backward,
        ["constant"] = FillMethod.Constant,
    };

    /// <summary>The methods <c>normalize</c> takes (<c>method:</c>), in their canonical spelling; none given means <c>min-max</c>.</summary>
    public static IReadOnlyList<string> NormalizationMethods { get; } = ["min-max", "z-score", "robust"];

    /// <summary>The methods <c>fill-missing</c> takes (<c>method:</c>), in their canonical spelling; none given means <c>mean</c>.</summary>
    public static IReadOnlyList<string> FillMethods { get; } = ["mean", "median", "mode", "forward", "backward", "constant"];

    /// <summary>Reads a <c>method:</c> of <c>normalize</c>; none given is <c>min-max</c>, a word that is not one of <see cref="NormalizationMethods"/> (or a spelling of it) is false.</summary>
    public static bool TryParseNormalization(string? name, out NormalizationMethod method)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            method = NormalizationMethod.MinMax;
            return true;
        }
        method = default;
        return NormalizationSpellings.TryGetValue(name.Trim(), out method);
    }

    /// <summary>Reads a <c>method:</c> of <c>fill-missing</c>; none given is <c>mean</c>, a word that is not one of <see cref="FillMethods"/> (or a spelling of it) is false.</summary>
    public static bool TryParseFill(string? name, out FillMethod method)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            method = FillMethod.Mean;
            return true;
        }
        method = default;
        return FillSpellings.TryGetValue(name.Trim(), out method);
    }

    // The filter-rows operators, by every spelling: the first four compare numbers, the rest text.
    private static readonly HashSet<string> NumericFilterOperators = new(StringComparer.OrdinalIgnoreCase)
    {
        "gt", ">", "gte", ">=", "lt", "<", "lte", "<=",
    };

    private static readonly HashSet<string> TextFilterOperators = new(StringComparer.OrdinalIgnoreCase)
    {
        "eq", "==", "neq", "!=", "contains", "not-contains", "not_contains",
    };

    /// <summary>Whether <paramref name="op"/> is a <c>filter-rows</c> operator.</summary>
    public static bool IsFilterOperator(string? op) =>
        op is not null && (NumericFilterOperators.Contains(op.Trim()) || TextFilterOperators.Contains(op.Trim()));

    /// <summary>Whether <paramref name="op"/> compares numbers (<c>gt</c> <c>gte</c> <c>lt</c> <c>lte</c> and their symbols), so its value must be one.</summary>
    public static bool IsNumericFilterOperator(string? op) => op is not null && NumericFilterOperators.Contains(op.Trim());

    // Year first: a date written another way (03/04/2026) is one day to one reader and another to the next.
    private static readonly string[] DateForms =
    [
        "yyyy-M-d", "yyyy/M/d", "yyyy.M.d", "yyyy-M-d H:m", "yyyy/M/d H:m", "yyyy.M.d H:m", "yyyy-M-d H:m:s", "yyyy/M/d H:m:s", "yyyy.M.d H:m:s",
        "yyyy-M-d'T'H:m", "yyyy-M-d'T'H:m:s", "yyyy-M-d H:m:s.FFFFFFF", "yyyy-M-d'T'H:m:s.FFFFFFF",
    ];

    /// <summary>Reads a date or a time of a day as <c>filter-rows</c> compares them: written year first, without a zone.</summary>
    public static bool TryReadDate(string? text, out DateTime date) =>
        DateTime.TryParseExact(text?.Trim(), DateForms, System.Globalization.CultureInfo.InvariantCulture, System.Globalization.DateTimeStyles.None, out date);

    /// <summary>The step types, by their canonical names.</summary>
    public static IReadOnlyList<string> CanonicalNames { get; } =
    [
        "fill-missing", "normalize", "remove-columns", "rename-columns", "replace-values", "drop-duplicates",
        "extract-date", "parse-datetime", "filter-rows", "add-column", "parse-korean-time",
        "parse-excel-date", "rolling", "resample", "sample", "explode", "split-list", "join-aggregate",
    ];

    /// <summary>
    /// The canonical name of <paramref name="type"/> — case-insensitive, <c>_</c> read as <c>-</c>,
    /// aliases resolved (<c>scale</c> is <c>normalize</c>, <c>data-sampling</c> is <c>sample</c>) —
    /// or <c>null</c> when it is not a step type.
    /// </summary>
    public static string? Canonical(string? type)
    {
        if (string.IsNullOrWhiteSpace(type))
            return null;
        var name = type.Trim().ToLowerInvariant().Replace('_', '-');
        if (Aliases.TryGetValue(name, out var target))
            name = target;
        return CanonicalNames.Contains(name) ? name : null;
    }

    /// <summary>The message for a step whose type is absent or not one of <see cref="CanonicalNames"/>.</summary>
    public static string UnknownType(string type) => string.IsNullOrWhiteSpace(type)
        ? "Step type is required: write a prep step as '- type: filter-rows' with its options as keys beside 'type'. " +
          $"Valid types: {string.Join(", ", CanonicalNames)}"
        : $"Unknown prep step type '{type}'. Valid types: {string.Join(", ", CanonicalNames)}";

    /// <summary>
    /// Why <paramref name="step"/> cannot be declared for a model that learns <paramref name="label"/>, or <c>null</c>. <c>replace-values</c>
    /// on the label would change the answers a model is measured against: an unknown answer is a row to leave out, not a value to change.
    /// </summary>
    public static string? LabelProblem(PrepStep step, string? label) =>
        !string.IsNullOrEmpty(label) && Canonical(step.Type) == "join-aggregate"
        && JoinedTable.Outputs(step).Append(step.On ?? "").Contains(label, StringComparer.OrdinalIgnoreCase)
            ? $"'join-aggregate' cannot match rows by the label column '{label}' or write it: a row to predict has no label"
            :
        !string.IsNullOrEmpty(label) && Canonical(step.Type) == "replace-values"
        && (step.Columns is { Count: > 0 } ? step.Columns : [step.Column ?? ""]).Contains(label, StringComparer.OrdinalIgnoreCase)
            ? $"'replace-values' does not change the label column '{label}': leave the rows whose answer is unknown out with 'filter-rows' (operator neq)"
            : null;

    /// <summary>
    /// Why <paramref name="steps"/> together cannot be declared for a model that learns <paramref name="label"/>, or <c>null</c>: a step makes a
    /// column of the label (a <c>rolling</c> window over it, which holds the row's own answer, or an <c>add-column</c> that copies it) and
    /// the column is still there after the last step. A model learns the answer from it, scores well, and then cannot score a row whose
    /// answer is not known yet. A column that is removed again, or that becomes the label, is no feature.
    /// </summary>
    public static string? LabelProblem(IReadOnlyList<PrepStep> steps, string? label)
    {
        ArgumentNullException.ThrowIfNull(steps);
        if (string.IsNullOrEmpty(label))
            return null;

        static bool Same(string? a, string? b) => string.Equals(a, b, StringComparison.OrdinalIgnoreCase);
        static IReadOnlyList<string> Columns(PrepStep step) => step.Columns is { Count: > 0 } columns ? columns : [step.Column ?? ""];

        // What the label is called in the file, before the steps.
        var original = label;
        foreach (var step in steps.Reverse())
        {
            original = Canonical(step.Type) switch
            {
                "rename-columns" => step.Mapping?.FirstOrDefault(m => Same(m.Value, original)).Key,
                "rolling" => Columns(step).FirstOrDefault(c => Same(DataPipelineExecutor.RollingColumn(step, c), original)),
                _ => null,
            } ?? original;
        }

        // The columns that hold the answer after each step, with the step that made them; none made the label itself.
        var answers = new Dictionary<string, PrepStep?>(StringComparer.OrdinalIgnoreCase) { [original] = null };
        foreach (var step in steps)
        {
            switch (Canonical(step.Type))
            {
                case "rolling":
                    foreach (var column in Columns(step).Where(answers.ContainsKey).ToList())
                        answers[DataPipelineExecutor.RollingColumn(step, column)] = step;
                    break;
                case "add-column" when step.Column is { Length: > 0 } made && DataPipelineExecutor.ColumnsRead(step).Any(answers.ContainsKey):
                    answers[made] = step;
                    break;
                case "remove-columns":
                    foreach (var column in Columns(step))
                        answers.Remove(column);
                    break;
                case "rename-columns":
                    var renamed = (step.Mapping ?? []).Where(m => answers.ContainsKey(m.Key)).Select(m => (m.Key, m.Value, By: answers[m.Key])).ToList();
                    renamed.ForEach(m => answers.Remove(m.Key));
                    renamed.ForEach(m => answers[m.Value] = m.By);
                    break;
            }
        }

        return answers.Where(a => a.Value is not null && !Same(a.Key, label))
            .Select(a => $"'{a.Value!.Type}' makes '{a.Key}' from the label column '{label}': the model would read the answer it is asked for, and rows scored later " +
                "do not have it. Remove the column again with 'remove-columns', or give the data a column made of earlier rows only")
            .FirstOrDefault();
    }

    /// <summary>
    /// What <paramref name="step"/> lacks for its type, one message each (empty when it has what it
    /// needs or its type is unknown — <see cref="UnknownType"/> reports that).
    /// </summary>
    public static IEnumerable<string> Problems(PrepStep step)
    {
        var type = Canonical(step.Type);
        var hasColumns = step.Columns is { Count: > 0 } || !string.IsNullOrEmpty(step.Column);
        switch (type)
        {
            case "fill-missing":
            case "normalize":
            case "remove-columns":
            case "explode":
            case "split-list":
            case "replace-values":
                if (!hasColumns)
                    yield return $"'{step.Type}' requires 'columns' or 'column'";
                if (type == "normalize" && !TryParseNormalization(step.Method, out _))
                    yield return $"'{step.Type}' method '{step.Method}' is not one of: {string.Join(", ", NormalizationMethods)}";
                if (type == "fill-missing" && !TryParseFill(step.Method, out _))
                    yield return $"'{step.Type}' method '{step.Method}' is not one of: {string.Join(", ", FillMethods)}";
                if (type == "replace-values" && step.Values is not { Count: > 0 })
                    yield return "'replace-values' requires 'values', the cells to replace (and 'to', what they become; without it they become missing)";
                else if (type == "replace-values" && step.Values!.Any(v => v is null))
                    yield return "'replace-values' has an empty entry in 'values': quote a text such as \"null\" or \"~\", and fill empty cells with 'fill-missing'";
                break;

            case "rename-columns":
                if (step.Mapping is not { Count: > 0 })
                    yield return "'rename-columns' requires 'mapping'";
                break;

            case "extract-date":
            case "parse-korean-time":
            case "parse-excel-date":
                if (string.IsNullOrEmpty(step.Column))
                    yield return $"'{step.Type}' requires 'column'";
                break;

            case "parse-datetime":
                if (string.IsNullOrEmpty(step.Column))
                    yield return "'parse-datetime' requires 'column'";
                if (string.IsNullOrEmpty(step.Format))
                    yield return "'parse-datetime' requires 'format'";
                break;

            case "filter-rows":
                if (string.IsNullOrEmpty(step.Column))
                    yield return "'filter-rows' requires 'column'";
                if (string.IsNullOrEmpty(step.Operator))
                    yield return "'filter-rows' requires 'operator'";
                if (string.IsNullOrEmpty(step.Value))
                    yield return "'filter-rows' requires 'value'";
                if (!string.IsNullOrEmpty(step.Operator) && !IsFilterOperator(step.Operator))
                    yield return $"'filter-rows' operator '{step.Operator}' is not one of: gt, gte, lt, lte, eq, neq, contains, not-contains (or > >= < <= == !=)";
                else if (IsNumericFilterOperator(step.Operator) && !string.IsNullOrEmpty(step.Value)
                    && !double.TryParse(step.Value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out _)
                    && !TryReadDate(step.Value, out _))
                    yield return $"'filter-rows' operator '{step.Operator}' compares numbers or dates, but value '{step.Value}' is neither (a date is written year first, 2026-08-01)";
                break;

            case "add-column":
                if (string.IsNullOrEmpty(step.Column))
                    yield return "'add-column' requires 'column'";
                if (string.IsNullOrEmpty(step.Value) && string.IsNullOrEmpty(step.Expression))
                    yield return "'add-column' requires 'value' or 'expression'";
                else if (string.IsNullOrEmpty(step.Value) && DataPipelineExecutor.ExpressionProblem(step.Expression!) is { } problem)
                    yield return $"'add-column' {problem}";
                break;

            case "rolling":
                if (step.WindowSize < 1)
                    yield return "'rolling' requires 'window_size' > 0";
                if (!hasColumns)
                    yield return "'rolling' requires 'columns'";
                if (!TryParseAggregation(step.Method ?? "mean", out _))
                    yield return $"'rolling' method '{step.Method}' is not one of: {string.Join(", ", AggregationMethods)}";
                break;

            case "resample":
                if (string.IsNullOrEmpty(step.TimeColumn))
                    yield return "'resample' requires 'time_column'";
                if (string.IsNullOrEmpty(step.Window))
                    yield return "'resample' requires 'window'";
                if (!hasColumns)
                    yield return "'resample' requires 'columns'";
                if (!TryParseAggregation(step.Method ?? "mean", out _))
                    yield return $"'resample' method '{step.Method}' is not one of: {string.Join(", ", AggregationMethods)}";
                break;

            case "join-aggregate":
                if (string.IsNullOrWhiteSpace(step.File))
                    yield return "'join-aggregate' requires 'file', the other table, by its path from the project's folder";
                if (string.IsNullOrWhiteSpace(step.On))
                    yield return "'join-aggregate' requires 'on', the column both tables are matched by";
                if (step.Aggregates is not { Count: > 0 })
                    yield return "'join-aggregate' requires 'aggregates', the columns to add: [\"amount:sum:total\", \"amount:mean\"]";
                else if (step.Aggregates.FirstOrDefault(a => JoinedTable.Parse(a) is null) is { } unread)
                    yield return $"'join-aggregate' reads each of 'aggregates' as column:function[:output], and '{unread}' is not that. Functions: {string.Join(", ", AggregationMethods)}";
                else if (JoinedTable.Outputs(step).Append(step.On ?? "").GroupBy(o => o, StringComparer.OrdinalIgnoreCase).FirstOrDefault(g => g.Count() > 1) is { } twice)
                    yield return $"'join-aggregate' would add '{twice.Key}' twice, or over the column it matches by: name one anew, column:function:<name>";
                break;

            case "sample":
                if (step.Count <= 0)
                    yield return "'sample' requires 'count' > 0";
                var method = (step.Method ?? "random").ToLowerInvariant();
                if (method is not ("random" or "stratified"))
                    yield return "'sample' method must be 'random' or 'stratified'";
                if (method == "stratified" && string.IsNullOrEmpty(step.Column))
                    yield return "'sample' with stratified method requires 'column'";
                break;
        }
    }
}
