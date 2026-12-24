using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;

namespace MLoop.Core.Metrics;

/// <summary>
/// The file the scored rows were read from, for a metric script that asks for one of its columns
/// (<c>MetricContext.Column</c>). The scored rows themselves cannot answer: the loader folds the numeric features into one
/// vector and the columns no model reads are gone before it. So the value is read from the file, for the same rows.
/// </summary>
/// <param name="Path">Gives the file, as the project's <c>prep:</c> steps left it and before any column was taken out. Asked for only when a script reads a column.</param>
/// <param name="RowIds">
/// Where each scored row lies among the file's rows, in scored order. Null when the scored rows are all of the file's, in its order.
/// </param>
public sealed record ScoredFile(Func<string> Path, Func<IReadOnlyList<long>>? RowIds = null)
{
    /// <summary>The place in its file of each row of <paramref name="view"/>, a part of the rows one text loader read.</summary>
    public static IReadOnlyList<long> IdsOf(IDataView view)
    {
        ArgumentNullException.ThrowIfNull(view);
        var ids = new List<long>();
        using var cursor = view.GetRowCursor([]);
        var get = cursor.GetIdGetter();
        DataViewRowId id = default;
        while (cursor.MoveNext())
        {
            get(ref id);
            ids.Add(checked((long)id.Low));
        }
        return ids;
    }

    /// <summary>A reader of the file's columns for the rows <paramref name="inputs"/> holds; each column is read once.</summary>
    internal Func<string, IReadOnlyList<string>> For(CustomMetricInputs.Inputs inputs, string labelColumn)
    {
        var read = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal);
        string? path = null;
        int[]? rows = null;
        return name =>
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(name);
            if (read.TryGetValue(name, out var known))
                return known;
            path ??= Path();
            var (values, labels) = Read(path, name, labelColumn);
            rows ??= RowsOf(inputs, values.Count);
            RequireSameRows(inputs, rows, labels, labelColumn);
            return read[name] = Array.ConvertAll(rows, r => values[r]);
        };
    }

    private int[] RowsOf(CustomMetricInputs.Inputs inputs, int fileRows)
    {
        var ids = RowIds?.Invoke();
        if (ids is null ? inputs.Scanned != fileRows : ids.Count != inputs.Scanned || ids.Any(i => i < 0 || i >= fileRows))
            throw NotTheSameRows();
        return ids is null ? [.. inputs.Rows] : [.. inputs.Rows.Select(r => (int)ids[r])];
    }

    private static (IReadOnlyList<string> Values, IReadOnlyList<string>? Labels) Read(string path, string name, string labelColumn)
    {
        int column = -1, label = -1;
        var values = new List<string>();
        var labels = new List<string>();
        void Find(IReadOnlyList<string> header)
        {
            column = IndexOf(header, name);
            label = IndexOf(header, labelColumn);
            if (column < 0)
                throw new ArgumentException($"The rows have no column '{name}'. Columns: {string.Join(", ", header)}.", nameof(name));
        }
        var reader = new CsvHelperImpl().ReadRowsAsync(path, Find).GetAsyncEnumerator();
        try
        {
            while (reader.MoveNextAsync().AsTask().GetAwaiter().GetResult())
            {
                values.Add(LineBreaks.AsOneLine(reader.Current[column]));
                if (label >= 0)
                    labels.Add(reader.Current[label]);
            }
        }
        finally
        {
            reader.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
        return (values, label >= 0 ? labels : null);
    }

    private static int IndexOf(IReadOnlyList<string> header, string name)
    {
        var wanted = CanonicalText.Nfc(name.Trim());
        var names = header.Select(h => CanonicalText.Nfc(h.Trim())).ToList();
        var exact = names.FindIndex(h => h.Equals(wanted, StringComparison.Ordinal));
        return exact >= 0 ? exact : names.FindIndex(h => h.Equals(wanted, StringComparison.OrdinalIgnoreCase));
    }

    // A column of other rows would read as an ordinary answer, so the pairing is checked on the one column both sides hold: a number
    // is the label's number, and a class is written one way or another but never stands for two classes.
    private static void RequireSameRows(CustomMetricInputs.Inputs inputs, int[] rows, IReadOnlyList<string>? labels, string labelColumn)
    {
        if (labels is null)
            return;
        if (inputs.Labels is float[] numbers)
        {
            for (var i = 0; i < rows.Length; i++)
                if (float.TryParse(labels[rows[i]], NumberStyles.Float, CultureInfo.InvariantCulture, out var written)
                    && Math.Abs(written - numbers[i]) > 1e-5f * Math.Max(1, Math.Abs(numbers[i])))
                    throw NotTheSameRows();
            return;
        }
        var classOf = new Dictionary<string, object>(StringComparer.Ordinal);
        for (var i = 0; i < rows.Length; i++)
        {
            var answer = inputs.Labels.GetValue(i)!;
            if (!classOf.TryAdd(labels[rows[i]], answer) && !classOf[labels[rows[i]]].Equals(answer))
                throw NotTheSameRows();
        }
    }

    private static InvalidOperationException NotTheSameRows()
        => new("The file's rows do not line up with the scored rows, so a column cannot be read for them.");
}

/// <summary>A search's answers on training rows it did not fit, for a metric script (<c>MetricContext.OutOfFold</c>).</summary>
/// <param name="Answers">The answers, their labels and which rows of the training partition they are.</param>
/// <param name="File">The file the training partition was read from.</param>
public sealed record OutOfFoldRows(CustomMetricInputs.Inputs Answers, ScoredFile? File = null);
