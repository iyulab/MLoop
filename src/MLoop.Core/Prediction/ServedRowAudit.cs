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

    /// <summary>
    /// Warnings for the yes/no columns of <paramref name="rows"/> that some row leaves empty. A file's other gaps are missing values, which
    /// the model was trained on or has a place for; a yes/no column has none, so an empty cell gets the answer of a "no".
    /// </summary>
    public static IReadOnlyList<string> DescribeEmptyYesNo(IEnumerable<Dictionary<string, object>> rows, InputSchemaInfo schema)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(schema);
        var columns = schema.Columns.Where(c => c.Purpose.Equals("Feature", StringComparison.OrdinalIgnoreCase) && IsYesNo(c)).ToList();
        if (columns.Count == 0)
            return [];

        var missing = new int[columns.Count];
        var count = 0;
        foreach (var row in rows)
        {
            count++;
            for (var i = 0; i < columns.Count; i++)
            {
                if (!row.TryGetValue(columns[i].Name, out var value) || string.IsNullOrWhiteSpace(Text(value)))
                    missing[i]++;
            }
        }
        return [.. columns.Select((c, i) => (c, i)).Where(p => missing[p.i] > 0).Select(p => Missing(p.c, missing[p.i], count))];
    }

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
