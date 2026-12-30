using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLoop.Core.Evaluation;

/// <summary>
/// The labeled rows whose class a classifier was never taught. It can only answer them wrong, and a multiclass evaluation leaves them out
/// (their label is no key of the model): a model that knows two of three classes was measured at an accuracy of 1 on a file that holds
/// all three. The metrics are of the classes it knows, and this is what says so.
/// </summary>
public static class UntaughtClasses
{
    private const int MostNamed = 5;

    /// <summary>How many rows each class unknown to the model has, by the name the data gives it, in the order they are met.</summary>
    /// <param name="data">The rows as they were read, before the model.</param>
    /// <param name="labelColumn">Their label.</param>
    /// <param name="scored">The same rows, in the same order, as the model answered them.</param>
    /// <param name="keyColumn">The column of <paramref name="scored"/> that holds the label as a class key (<see cref="ConfusionCounts.ScoredLabelColumn"/>).</param>
    public static IReadOnlyList<(string Name, int Rows)> Count(IDataView data, string labelColumn, IDataView scored, string keyColumn)
    {
        ArgumentNullException.ThrowIfNull(data);
        ArgumentNullException.ThrowIfNull(scored);
        if (data.Schema.GetColumnOrNull(labelColumn) is not { } label || scored.Schema.GetColumnOrNull(keyColumn) is not { } key
            || key.Type is not KeyDataViewType { RawType: var raw } || raw != typeof(uint))
            return [];

        using var rows = data.GetRowCursor([label]);
        if (NameOf(rows, label) is not { } name)
            return [];
        using var answers = scored.GetRowCursor([key]);
        var getKey = answers.GetGetter<uint>(key);
        var order = new List<string>();
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        uint k = default;
        while (answers.MoveNext() && rows.MoveNext())
        {
            getKey(ref k);
            if (k != 0 || name() is not { Length: > 0 } written)
                continue;
            if (counts.TryAdd(written, 0))
                order.Add(written);
            counts[written]++;
        }
        return [.. order.Select(n => (n, counts[n]))];
    }

    /// <summary>The sentence an evaluation adds to its metrics, or <c>null</c> when the model knows every class.</summary>
    public static string? Note(IReadOnlyList<(string Name, int Rows)> unknown)
    {
        ArgumentNullException.ThrowIfNull(unknown);
        if (unknown.Count == 0)
            return null;
        var named = string.Join(", ", unknown.OrderByDescending(u => u.Rows).Take(MostNamed).Select(u => $"'{u.Name}' {u.Rows}"));
        var rest = unknown.Count > MostNamed ? $" and {unknown.Count - MostNamed} more" : "";
        return $"{unknown.Sum(u => u.Rows)} row(s) are of a class the model was not trained on ({named}{rest}). It cannot answer them right, and the metrics leave them out: "
            + "they say how it does on the classes it knows. Train on data that has the class, or correct the label if it is misspelled.";
    }

    /// <summary>Reads a label as the name its class has in the data; <c>null</c> for a column that holds no such name.</summary>
    internal static Func<string?>? NameOf(DataViewRow row, DataViewSchema.Column column)
    {
        if (column.Type is TextDataViewType)
        {
            var get = row.GetGetter<ReadOnlyMemory<char>>(column);
            ReadOnlyMemory<char> text = default;
            return () => { get(ref text); return text.ToString().Trim(); };
        }
        if (column.Type == NumberDataViewType.Single)
        {
            var get = row.GetGetter<float>(column);
            float number = default;
            return () => { get(ref number); return float.IsNaN(number) ? null : number.ToString(CultureInfo.InvariantCulture); };
        }
        return null;
    }
}
