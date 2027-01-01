using FilePrepper.Pipeline;
using FilePrepper.Tasks.NormalizeData;
using FilePrepper.Tasks.WindowOps;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Core.Preprocessing;

/// <summary>
/// Executes a sequence of PrepSteps using FilePrepper's DataPipeline API.
/// Transforms CSV data through a fluent pipeline without intermediate file I/O.
/// </summary>
public class DataPipelineExecutor
{
    private readonly ILogger _logger;

    public DataPipelineExecutor(ILogger logger)
    {
        _logger = logger;
    }

    /// <summary>
    /// Executes preprocessing steps defined in mloop.yaml on the input CSV file.
    /// Returns the path to the preprocessed output file. <paramref name="learned"/>, when given, receives the steps as
    /// they are to be applied to rows scored later (<see cref="ScoringPrep.ApplyLearning"/>).
    /// </summary>
    public async Task<string> ExecuteAsync(
        string inputPath,
        List<PrepStep> steps,
        string outputPath,
        ICollection<PrepStep>? learned = null)
    {
        _logger.Info($"Running {steps.Count} preprocessing step(s) via DataPipeline...");

        var pipeline = await DataPipeline.FromCsvAsync(inputPath).ConfigureAwait(false);
        var originalRowCount = pipeline.RowCount;

        for (int i = 0; i < steps.Count; i++)
        {
            var step = steps[i];
            _logger.Info($"  [{i + 1}/{steps.Count}] {step.Type}");

            if (PrepStepRules.Canonical(step.Type) == "join-aggregate")
            {
                var before = pipeline;
                pipeline = Apply(pipeline, step);
                if (JoinedTable.NothingJoins(before, step) is { } apart)
                    throw new InvalidOperationException($"'join-aggregate': {apart}");
                learned?.Add(JoinedTable.Recorded(step));
                continue;
            }
            pipeline = learned is null ? Apply(pipeline, step) : ScoringPrep.ApplyLearning(pipeline, step, learned);
        }

        await pipeline.ToCsvAsync(outputPath).ConfigureAwait(false);

        _logger.Info($"Preprocessing complete: {originalRowCount} rows -> {pipeline.RowCount} rows");
        return outputPath;
    }

    /// <summary><paramref name="pipeline"/> after <paramref name="step"/>.</summary>
    internal static DataPipeline Apply(DataPipeline pipeline, PrepStep step)
    {
        return PrepStepRules.Canonical(step.Type) switch
        {
            "fill-missing" => ApplyFillMissing(pipeline, step),
            "normalize" => ApplyNormalize(pipeline, step),
            "remove-columns" => ApplyRemoveColumns(pipeline, step),
            "rename-columns" => ApplyRenameColumns(pipeline, step),
            "replace-values" => ApplyReplaceValues(pipeline, step),
            "drop-duplicates" => ApplyDropDuplicates(pipeline, step),
            "extract-date" => ApplyExtractDate(pipeline, step),
            "parse-datetime" => ApplyParseDatetime(pipeline, step),
            "filter-rows" => ApplyFilterRows(pipeline, step),
            "add-column" => ApplyAddColumn(pipeline, step),
            "parse-korean-time" => ApplyParseKoreanTime(pipeline, step),
            "parse-excel-date" => ApplyParseExcelDate(pipeline, step),
            "rolling" => ApplyRolling(pipeline, step),
            "resample" => ApplyResample(pipeline, step),
            "sample" => ApplySample(pipeline, step),
            "explode" => pipeline.Explode(ResolveColumns(step)),
            "split-list" => pipeline.SplitList(ResolveColumns(step)),
            "join-aggregate" => JoinedTable.Join(pipeline, step),
            _ => throw new InvalidOperationException(PrepStepRules.UnknownType(step.Type))
        };
    }

    private static DataPipeline ApplyFillMissing(DataPipeline pipeline, PrepStep step)
    {
        var columns = ResolveColumns(step);
        var method = ParseFillMethod(step.Method ?? "mean");

        pipeline.FillMissing(columns, method, step.Value);
        return pipeline;
    }

    private static DataPipeline ApplyNormalize(DataPipeline pipeline, PrepStep step)
    {
        var columns = ResolveColumns(step);
        if (step.Scale is { } scale)
        {
            foreach (var column in columns)
                pipeline.AddColumn(column, row => row.GetValueOrDefault(column, "") is var text && TryReadNumber(text, out var value)
                    ? scale.Of(value).ToString(System.Globalization.CultureInfo.InvariantCulture)
                    : text);
            return pipeline;
        }

        pipeline.Normalize(columns, ParseNormalizationMethod(step.Method ?? "min-max"));
        return pipeline;
    }

    /// <summary>Reads a cell as FilePrepper's normalization does: one that is not a finite number is left as it is.</summary>
    internal static bool TryReadNumber(string? text, out double value) =>
        double.TryParse(text, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out value) && double.IsFinite(value);

    private static DataPipeline ApplyRemoveColumns(DataPipeline pipeline, PrepStep step)
    {
        var columns = ResolveColumns(step);
        pipeline.RemoveColumns(columns);
        return pipeline;
    }

    private static DataPipeline ApplyRenameColumns(DataPipeline pipeline, PrepStep step)
    {
        if (step.Mapping == null || step.Mapping.Count == 0)
        {
            throw new InvalidOperationException("rename-columns step requires 'mapping' parameter");
        }

        // The names change at once: in {a: b, b: c} the first b is the column the second entry speaks of, whichever entry comes first. One
        // after the other, a took the place of b before b had moved, and the values of b were gone.
        var renames = step.Mapping.Where(m => m.Key != m.Value).ToList();
        var moving = renames.Select(m => m.Key).ToHashSet(StringComparer.Ordinal);
        if (renames.GroupBy(m => m.Value, StringComparer.Ordinal).FirstOrDefault(g => g.Count() > 1) is { } twice)
            throw new InvalidOperationException($"rename-columns gives the name '{twice.Key}' to {string.Join(" and ", twice.Select(m => $"'{m.Key}'"))}: each column needs a name of its own.");
        if (renames.FirstOrDefault(m => !moving.Contains(m.Value) && pipeline.ColumnNames.Contains(m.Key, StringComparer.Ordinal) && pipeline.ColumnNames.Contains(m.Value, StringComparer.Ordinal)) is { Key: { } renamed, Value: { } taken })
            throw new InvalidOperationException($"rename-columns cannot rename '{renamed}' to '{taken}': the data has a column '{taken}'. Rename or remove that column first.");

        var exchanged = renames.Any(m => moving.Contains(m.Value));
        if (exchanged)
            foreach (var (oldName, _) in renames)
                pipeline.RenameColumn(oldName, Between(oldName));
        foreach (var (oldName, newName) in renames)
            pipeline.RenameColumn(exchanged ? Between(oldName) : oldName, newName);
        return pipeline;

        // No header has a control character in it: it is read as text of one line.
        static string Between(string name) => "\u0001" + name;
    }

    private static DataPipeline ApplyReplaceValues(DataPipeline pipeline, PrepStep step)
    {
        if (step.Values is not { Count: > 0 } values)
            throw new InvalidOperationException("replace-values step requires 'values' parameter");

        return pipeline.ReplaceValues(ResolveColumns(step), values.Distinct(StringComparer.Ordinal).ToDictionary(v => v, _ => step.To ?? "", StringComparer.Ordinal));
    }

    private static DataPipeline ApplyDropDuplicates(DataPipeline pipeline, PrepStep step)
    {
        var keyColumns = step.KeyColumns?.ToArray();
        return pipeline.DropDuplicates(keyColumns, step.KeepFirst);
    }

    private static DataPipeline ApplyExtractDate(DataPipeline pipeline, PrepStep step)
    {
        var column = step.Column
            ?? throw new InvalidOperationException("extract-date step requires 'column' parameter");

        var features = ParseDateFeatures(step.Features);

        if (string.IsNullOrEmpty(step.Format))
            return pipeline.ExtractDateFeatures(column, features, step.RemoveOriginal);

        // Read in the form named, and left as it was written: the column is the caller's.
        var written = column + " as written";
        pipeline.AddColumn(written, row => row.GetValueOrDefault(column, ""));
        pipeline.ParseDateTime(column, step.Format);
        pipeline.ExtractDateFeatures(column, features, step.RemoveOriginal);
        if (!step.RemoveOriginal)
            pipeline.AddColumn(column, row => row.GetValueOrDefault(written, ""));
        return pipeline.RemoveColumns(written);
    }

    private static DataPipeline ApplyParseDatetime(DataPipeline pipeline, PrepStep step)
    {
        var column = step.Column
            ?? throw new InvalidOperationException("parse-datetime step requires 'column' parameter");

        var format = step.Format
            ?? throw new InvalidOperationException("parse-datetime step requires 'format' parameter");

        pipeline.ParseDateTime(column, format);
        return pipeline;
    }

    private static DataPipeline ApplyFilterRows(DataPipeline pipeline, PrepStep step)
    {
        var column = step.Column
            ?? throw new InvalidOperationException("filter-rows step requires 'column' parameter");
        var op = step.Operator
            ?? throw new InvalidOperationException("filter-rows step requires 'operator' parameter");
        var value = step.Value
            ?? throw new InvalidOperationException("filter-rows step requires 'value' parameter");

        // A number operator compares with a number, or with a date when the value is one; the value is read once, and one that is neither says so by step.
        double threshold = 0;
        if (PrepStepRules.IsNumericFilterOperator(op) && PrepStepRules.TryReadDate(value, out var date))
            return pipeline.FilterRows(row => PrepStepRules.TryReadDate(row.GetValueOrDefault(column), out var cell) && op.ToLowerInvariant() switch
            {
                "gt" or ">" => cell > date,
                "gte" or ">=" => cell >= date,
                "lt" or "<" => cell < date,
                _ => cell <= date,
            });
        if (PrepStepRules.IsNumericFilterOperator(op)
            && !double.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out threshold))
        {
            throw new InvalidOperationException($"filter-rows operator '{op}' compares numbers or dates, but value '{value}' is neither");
        }

        static bool Cell(Dictionary<string, string> row, string column, out double cell) =>
            double.TryParse(row.GetValueOrDefault(column), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out cell);

        Func<Dictionary<string, string>, bool> predicate = op.ToLowerInvariant() switch
        {
            "gt" or ">" => row => Cell(row, column, out var v) && v > threshold,
            "gte" or ">=" => row => Cell(row, column, out var v) && v >= threshold,
            "lt" or "<" => row => Cell(row, column, out var v) && v < threshold,
            "lte" or "<=" => row => Cell(row, column, out var v) && v <= threshold,
            "eq" or "==" => row => row.GetValueOrDefault(column) == value,
            "neq" or "!=" => row => row.GetValueOrDefault(column) != value,
            "contains" => row => row.GetValueOrDefault(column)?.Contains(value, StringComparison.OrdinalIgnoreCase) == true,
            "not-contains" or "not_contains" => row => row.GetValueOrDefault(column)?.Contains(value, StringComparison.OrdinalIgnoreCase) != true,
            _ => throw new InvalidOperationException($"Unknown filter operator: '{op}'")
        };

        return pipeline.FilterRows(predicate);
    }

    private static DataPipeline ApplyAddColumn(DataPipeline pipeline, PrepStep step)
    {
        var columnName = step.Column
            ?? throw new InvalidOperationException("add-column step requires 'column' parameter");

        if (!string.IsNullOrEmpty(step.Value))
        {
            // Constant value
            var constantValue = step.Value;
            pipeline.AddColumn(columnName, _ => constantValue);
        }
        else if (!string.IsNullOrEmpty(step.Expression))
        {
            // Simple expression: "concat:col1,col2,separator" or "copy:col_name" (ColumnsRead names the same columns)
            var expr = step.Expression;
            if (ExpressionProblem(expr) is { } problem)
                throw new InvalidOperationException($"add-column {problem}");
            if (expr.StartsWith("copy:", StringComparison.Ordinal))
            {
                var sourceCol = expr["copy:".Length..];
                pipeline.AddColumn(columnName, row => row.GetValueOrDefault(sourceCol, ""));
            }
            else
            {
                var parts = expr["concat:".Length..].Split(',');
                var separator = parts.Length > 2 ? parts[^1] : "";
                var colNames = parts.Length > 2 ? parts[..^1] : parts;
                pipeline.AddColumn(columnName, row =>
                    string.Join(separator, colNames.Select(c => row.GetValueOrDefault(c.Trim(), ""))));
            }
        }
        else
        {
            throw new InvalidOperationException(
                "add-column step requires 'value' (constant) or 'expression' parameter");
        }

        return pipeline;
    }

    /// <summary>What keeps an <c>add-column</c> expression from being read, or null; <c>mloop validate</c> and the step itself ask the same question.</summary>
    internal static string? ExpressionProblem(string expression) =>
        expression.StartsWith("copy:", StringComparison.Ordinal) ? null
        : !expression.StartsWith("concat:", StringComparison.Ordinal) ? $"expression '{expression}' is not one of: copy:<col>, concat:<col1>,<col2>[,<separator>]"
        : expression.Contains(',') ? null
        : $"expression '{expression}' names one column; concat needs at least two";

    /// <summary>The columns an <c>add-column</c> expression reads; none for a constant.</summary>
    internal static IReadOnlyList<string> ColumnsRead(PrepStep step)
    {
        if (!string.IsNullOrEmpty(step.Value) || step.Expression is not { Length: > 0 } expression)
            return [];
        if (expression.StartsWith("copy:", StringComparison.Ordinal))
            return [expression["copy:".Length..]];
        if (!expression.StartsWith("concat:", StringComparison.Ordinal))
            return [];
        var parts = expression["concat:".Length..].Split(',');
        return [.. (parts.Length > 2 ? parts[..^1] : parts).Select(c => c.Trim())];
    }

    private static DataPipeline ApplyParseKoreanTime(DataPipeline pipeline, PrepStep step)
    {
        var column = step.Column
            ?? throw new InvalidOperationException("parse-korean-time step requires 'column' parameter");
        var outputColumn = step.OutputColumn ?? $"{column}_parsed";

        pipeline.ParseKoreanTime(column, outputColumn);
        return pipeline;
    }

    private static DataPipeline ApplyParseExcelDate(DataPipeline pipeline, PrepStep step)
    {
        var column = step.Column
            ?? throw new InvalidOperationException("parse-excel-date step requires 'column' parameter");
        var format = step.Format ?? "yyyy-MM-dd";

        pipeline.ParseExcelDate(column, format);
        return pipeline;
    }

    private static DataPipeline ApplyRolling(DataPipeline pipeline, PrepStep step)
    {
        if (step.WindowSize < 1)
            throw new InvalidOperationException("rolling step requires 'window_size' > 0");

        var columns = ResolveColumns(step);
        var method = ParseAggregationMethod(step.Method ?? "mean");
        var suffix = step.OutputSuffix ?? RollingSuffix;

        pipeline.Rolling(step.WindowSize, method, columns, suffix);
        return pipeline;
    }

    private static DataPipeline ApplyResample(DataPipeline pipeline, PrepStep step)
    {
        var timeColumn = step.TimeColumn
            ?? throw new InvalidOperationException("resample step requires 'time_column' parameter");
        var window = step.Window
            ?? throw new InvalidOperationException("resample step requires 'window' parameter");

        var columns = ResolveColumns(step);
        var method = ParseAggregationMethod(step.Method ?? "mean");

        return pipeline.Resample(timeColumn, window, method, columns);
    }

    private static DataPipeline ApplySample(DataPipeline pipeline, PrepStep step)
    {
        var count = step.Count;
        if (count <= 0)
            throw new InvalidOperationException("sample step requires 'count' > 0");

        if (pipeline.RowCount <= count)
            return pipeline; // No sampling needed

        var method = (step.Method ?? "random").ToLowerInvariant();
        var seed = step.Seed;
        var random = new Random(seed);
        var totalRows = pipeline.RowCount;

        if (method == "stratified")
        {
            var stratifyColumn = step.Column;
            if (string.IsNullOrEmpty(stratifyColumn))
                throw new InvalidOperationException("sample step with stratified method requires 'column' parameter");

            // Two passes: the rows of each group first, then the sample of them.
            var groups = new Dictionary<string, List<int>>();
            foreach (var (index, group) in pipeline.GetColumn(stratifyColumn).Index())
            {
                if (!groups.TryGetValue(group, out var members))
                    groups.Add(group, members = []);
                members.Add(index);
            }

            // Select indices proportionally from each group
            var ratio = (double)count / totalRows;
            var selected = new HashSet<int>();
            foreach (var group in groups.Values)
            {
                var groupSampleSize = Math.Max(1, (int)(group.Count * ratio));
                foreach (var idx in group.OrderBy(_ => random.NextDouble()).Take(groupSampleSize))
                    selected.Add(idx);
            }

            int filterIndex = 0;
            return pipeline.FilterRows(_ => selected.Contains(filterIndex++));
        }
        else // random
        {
            // Pre-select random indices
            var selected = new HashSet<int>();
            var allIndices = Enumerable.Range(0, totalRows).ToArray();
            for (int i = totalRows - 1; i >= 0 && selected.Count < count; i--)
            {
                int j = random.Next(i + 1);
                (allIndices[i], allIndices[j]) = (allIndices[j], allIndices[i]);
                selected.Add(allIndices[i]);
            }

            int filterIndex = 0;
            return pipeline.FilterRows(_ => selected.Contains(filterIndex++));
        }
    }

    private static string[] ResolveColumns(PrepStep step)
    {
        if (step.Columns is { Count: > 0 })
            return step.Columns.ToArray();

        if (!string.IsNullOrEmpty(step.Column))
            return [step.Column];

        throw new InvalidOperationException(
            $"Step '{step.Type}' requires 'columns' (list) or 'column' (single) parameter");
    }

    private static FillMethod ParseFillMethod(string method) =>
        PrepStepRules.TryParseFill(method, out var parsed)
            ? parsed
            : throw new InvalidOperationException(
                $"Unknown fill method: '{method}'. Valid methods: {string.Join(", ", PrepStepRules.FillMethods)}");

    private static NormalizationMethod ParseNormalizationMethod(string method) =>
        PrepStepRules.TryParseNormalization(method, out var parsed)
            ? parsed
            : throw new InvalidOperationException(
                $"Unknown normalization method: '{method}'. Valid methods: {string.Join(", ", PrepStepRules.NormalizationMethods)}");

    private static AggregationMethod ParseAggregationMethod(string method) =>
        PrepStepRules.TryParseAggregation(method, out var parsed)
            ? parsed
            : throw new InvalidOperationException(
                $"Unknown aggregation method: '{method}'. Valid methods: {string.Join(", ", PrepStepRules.AggregationMethods)}");

    private const string RollingSuffix = "_rolling";

    /// <summary>The column a <c>rolling</c> step makes of <paramref name="column"/>.</summary>
    internal static string RollingColumn(PrepStep step, string column) => column + (step.OutputSuffix ?? RollingSuffix);

    /// <summary>The parts of a date an <c>extract-date</c> step makes, each a column <c>{column}_{part}</c>.</summary>
    internal static IEnumerable<string> DateParts(PrepStep step)
    {
        var features = ParseDateFeatures(step.Features);
        return Enum.GetValues<DateFeatures>().Where(f => f is not (DateFeatures.None or DateFeatures.All) && features.HasFlag(f)).Select(f => f.ToString());
    }

    private static DateFeatures ParseDateFeatures(List<string>? features)
    {
        if (features == null || features.Count == 0)
            return DateFeatures.All;

        DateFeatures result = 0;
        foreach (var feature in features)
        {
            result |= feature.ToLowerInvariant() switch
            {
                "year" => DateFeatures.Year,
                "month" => DateFeatures.Month,
                "day" => DateFeatures.Day,
                "hour" => DateFeatures.Hour,
                "minute" => DateFeatures.Minute,
                "day_of_week" or "dayofweek" or "day-of-week" => DateFeatures.DayOfWeek,
                "day_of_year" or "dayofyear" or "day-of-year" => DateFeatures.DayOfYear,
                "week_of_year" or "weekofyear" or "week-of-year" => DateFeatures.WeekOfYear,
                "quarter" => DateFeatures.Quarter,
                "all" => DateFeatures.All,
                _ => throw new InvalidOperationException($"Unknown date feature: '{feature}'")
            };
        }
        return result;
    }
}
