using System.Globalization;
using Microsoft.ML.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Prediction;

/// <summary>
/// What a served row leaves unsaid to the model: a feature column the row does not carry, and a value in a numeric column that
/// is not a number. Both are read as missing — the product's contract for a missing number, not an error; in a yes/no column, as "no" — so the model still
/// answers, and without this the answer reads as confidently as one for a complete row. The caller is told which columns and how
/// many rows, once per column, and the prediction is not refused.
/// </summary>
public static class ServedRowAudit
{
    /// <summary>Warnings for <paramref name="rows"/> (already matched to the schema's column names) against <paramref name="schema"/>.</summary>
    public static IReadOnlyList<string> Describe(IReadOnlyCollection<Dictionary<string, object>> rows, InputSchemaInfo schema)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(schema);
        var warnings = new List<string>();
        if (rows.Count == 0)
            return warnings;

        foreach (var column in schema.Columns.Where(c => c.Purpose.Equals("Feature", StringComparison.OrdinalIgnoreCase)))
        {
            var numeric = IsNumeric(SchemaDataTypes.FeatureLoadKind(column, DataKind.String));
            var missing = 0;
            var unreadable = 0;
            string? example = null;
            foreach (var row in rows)
            {
                if (!row.TryGetValue(column.Name, out var value) || Text(value) is not { Length: > 0 } text)
                {
                    missing++;
                    continue;
                }
                if (numeric && !double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out _))
                {
                    unreadable++;
                    example ??= text;
                }
            }

            if (missing > 0)
                warnings.Add(Missing(column, missing, rows.Count));
            if (unreadable > 0)
                warnings.Add($"Column '{column.Name}' holds a value that is not a number in {unreadable} of {rows.Count} row(s) (for example '{Clip(example!)}'); it is read as a missing value.");
        }
        return warnings;
    }

    /// <summary>How far above training's share of missing values a file's column has to be to be worth a word: a file has gaps, and so had the training table.</summary>
    internal const double MissingShareAhead = 0.2;

    /// <summary>Fewest rows without a value that are worth a word in a column that has some.</summary>
    internal const int FewestMissing = 5;

    /// <summary>Columns named one by one; the further ones are counted.</summary>
    internal const int ColumnsNamed = 5;

    /// <summary>
    /// Warnings for a file to predict. Its gaps are missing values, which the model was trained on or has a place for, so a few of them are not
    /// reported as <see cref="Describe"/> reports a served row's. Two things are: a yes/no column with an empty cell, which has no missing
    /// value and gets the answer of a "no"; and a column with no value in any row, or with far fewer than in training - a sensor that
    /// stopped - on which every answer rests less than the model's score says.
    /// </summary>
    /// <param name="rows">The rows of the file, read once.</param>
    /// <param name="schema">The columns the model was trained on.</param>
    /// <param name="trainedMissing">Share of the training rows without a value, by column (<see cref="Monitoring.DriftProfile.MissingShares"/>);
    /// without it, or for a column it does not have, only a column with no value at all is reported.</param>
    public static IReadOnlyList<string> DescribeFile(
        IEnumerable<Dictionary<string, object>> rows, InputSchemaInfo schema, IReadOnlyDictionary<string, double>? trainedMissing = null)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(schema);
        var columns = schema.Columns.Where(c => c.Purpose.Equals("Feature", StringComparison.OrdinalIgnoreCase)).ToList();
        if (columns.Count == 0)
            return [];

        var numeric = columns.Select(c => IsNumeric(SchemaDataTypes.FeatureLoadKind(c, DataKind.String))).ToArray();
        var missing = new int[columns.Count];
        var count = 0;
        foreach (var row in rows)
        {
            count++;
            for (var i = 0; i < columns.Count; i++)
            {
                if (!row.TryGetValue(columns[i].Name, out var value) || Text(value) is not { } text || HoldsNoValue(text, numeric[i]))
                    missing[i]++;
            }
        }

        var warnings = new List<string>();
        var further = 0;
        for (var i = 0; i < columns.Count; i++)
        {
            if (missing[i] == 0)
                continue;
            if (IsYesNo(columns[i]))
            {
                warnings.Add(Missing(columns[i], missing[i], count));
                continue;
            }
            double? trained = trainedMissing is not null && trainedMissing.TryGetValue(columns[i].Name, out var share) ? share : null;
            if (!FarFromTraining(missing[i], count, trained))
                continue;
            if (further++ >= ColumnsNamed)
                continue;
            warnings.Add(Missing(columns[i], missing[i], count) +
                (trained is { } t ? $" In training it was missing from {(t * 100).ToString("F0", CultureInfo.InvariantCulture)}% of the rows." : ""));
        }
        if (further > ColumnsNamed)
            warnings.Add($"{further - ColumnsNamed} more column(s) are missing from far more rows than in training.");
        return warnings;
    }

    /// <summary>
    /// Whether <paramref name="missing"/> of <paramref name="rows"/> is news against <paramref name="trained"/>. A column with no value at all is,
    /// unless training's share makes so few rows without one unremarkable.
    /// </summary>
    private static bool FarFromTraining(int missing, int rows, double? trained) =>
        missing == rows
            ? trained is not { } share || Math.Pow(share, rows) < 0.05
            : trained is { } known && missing >= FewestMissing && (double)missing / rows - known >= MissingShareAhead;

    /// <summary>An empty cell, and in a column of numbers also what the loader reads as a missing one (<c>NA</c>, <c>?</c>, <c>NaN</c>).</summary>
    private static bool HoldsNoValue(string text, bool numeric) =>
        string.IsNullOrWhiteSpace(text)
        || (numeric && Training.NumericLabelCheck.ReadsAsNumberOrMissing(text.AsSpan().Trim())
            && (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var number) || double.IsNaN(number)));

    /// <summary>What an empty cell of <paramref name="column"/> is to the model: the "no" of a yes/no column, <paramref name="otherwise"/> in any other.</summary>
    internal static string EmptyReadsAs(ColumnSchema column, string otherwise) => IsYesNo(column) ? $"read as \"{NoWord(column)}\"" : $"read as {otherwise}";

    private static string Missing(ColumnSchema column, int missing, int rows) =>
        $"Column '{column.Name}' is missing from {missing} of {rows} row(s); it is {EmptyReadsAs(column, "a missing value")}.";

    private static bool IsYesNo(ColumnSchema column) => SchemaDataTypes.FeatureLoadKind(column, DataKind.String) == DataKind.Boolean;

    private static string NoWord(ColumnSchema column) =>
        column.CategoricalValues?.FirstOrDefault(v => v is ['n' or 'N' or 'f' or 'F', ..]) ?? "no";

    private static string? Text(object? value) => value switch
    {
        null => null,
        float f => f.ToString(CultureInfo.InvariantCulture),
        double d => d.ToString(CultureInfo.InvariantCulture),
        decimal m => m.ToString(CultureInfo.InvariantCulture),
        int i => i.ToString(CultureInfo.InvariantCulture),
        long l => l.ToString(CultureInfo.InvariantCulture),
        bool b => b ? "1" : "0",
        _ => value.ToString(),
    };

    private static bool IsNumeric(DataKind kind) => kind is DataKind.Single or DataKind.Double or DataKind.Int16 or DataKind.Int32
        or DataKind.Int64 or DataKind.UInt16 or DataKind.UInt32 or DataKind.UInt64 or DataKind.SByte or DataKind.Byte;

    private static string Clip(string text) => text.Length <= 24 ? text : text[..24] + "…";
}
