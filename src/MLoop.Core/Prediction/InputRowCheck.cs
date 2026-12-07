using MLoop.Core.Models;

namespace MLoop.Core.Prediction;

/// <summary>
/// Whether rows to predict hold something to answer from. A row of nothing is scored like any other and answered with
/// confidence, so it is refused instead, by the same rule whichever way it came: a file, <c>--json</c> or a request.
/// Part of a model's columns missing stays legitimate (read as missing).
/// </summary>
public static class InputRowCheck
{
    /// <summary>The tasks whose model reads whole texts through a pretrained text model, and nothing else.</summary>
    private static readonly HashSet<string> TextModelTasks =
        new(StringComparer.OrdinalIgnoreCase) { "text-classification", "sentence-similarity", "ner", "question-answering" };

    /// <summary>The check for rows as a file spells their columns; reads them once, keeping none.</summary>
    /// <returns>How many rows there are.</returns>
    /// <exception cref="ArgumentException">As <see cref="Require"/>.</exception>
    public static int RequireOfFile(IEnumerable<Dictionary<string, object>> rows, InputSchemaInfo schema, string taskType)
    {
        var names = PredictionService.SchemaNamesByText(schema);
        return Require(rows.Select(row => PredictionService.ByColumnName(row, names)), schema, taskType);
    }

    /// <param name="rows">Rows whose fields are found by column name ignoring case.</param>
    /// <param name="schema">The schema the model was trained on.</param>
    /// <param name="taskType">The model's task.</param>
    /// <returns>How many rows there are.</returns>
    /// <exception cref="EmptyInputRowException">A row has no value in any column the model reads.</exception>
    /// <exception cref="ArgumentException">No row has a column of the model, or a text model's row has no text.</exception>
    internal static int Require(IEnumerable<Dictionary<string, object>> rows, InputSchemaInfo schema, string taskType)
    {
        // The columns the model reads: not the label, and not the ones training left out (a timestamp, an identifier) —
        // listing those as "expected" sends the caller to supply what the model would drop.
        var features = schema.Columns.Where(c => string.Equals(c.Purpose, "Feature", StringComparison.OrdinalIgnoreCase)).ToList();
        var inputColumns = features.Select(c => c.Name).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var textColumns = TextModelTasks.Contains(taskType)
            ? features.Where(c => string.Equals(c.DataType, "Text", StringComparison.OrdinalIgnoreCase)).Select(c => c.Name).ToList()
            : [];

        var count = 0;
        var anyColumn = false;
        var empty = new RowNumbers();
        var withoutText = textColumns.ConvertAll(_ => new RowNumbers());
        var provided = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var row in rows)
        {
            count++;
            anyColumn = anyColumn || row.Keys.Any(inputColumns.Contains);
            if (!anyColumn && provided.Count < 8)
                provided.UnionWith(row.Keys);
            if (!row.Any(field => inputColumns.Contains(field.Key) && !IsBlank(field.Value)))
                empty.Add(count);
            for (var t = 0; t < textColumns.Count; t++)
            {
                if (!row.TryGetValue(textColumns[t], out var value) || IsBlank(value))
                    withoutText[t].Add(count);
            }
        }
        if (count == 0)
            return 0;

        if (inputColumns.Count > 0 && !anyColumn)
        {
            throw new ArgumentException(
                $"Input rows contain none of the model's input columns. " +
                $"Expected columns like [{string.Join(", ", inputColumns.Take(8))}] but got [{string.Join(", ", provided.Take(8))}]. " +
                $"If calling the API, POST a bare JSON array of row objects (e.g. [{{\"col\":1}}]) — not an envelope like {{\"rows\":[...]}}.");
        }
        if (inputColumns.Count > 0 && empty.Count > 0)
        {
            throw new EmptyInputRowException(
                $"{empty} no value in the model's input columns [{string.Join(", ", inputColumns.Take(8))}], so there is nothing to answer from. " +
                "Give every row a value there, or leave the row out.");
        }
        for (var t = 0; t < textColumns.Count; t++)
        {
            if (withoutText[t].Count > 0)
            {
                throw new EmptyInputRowException(
                    $"{withoutText[t]} no text in '{textColumns[t]}': a {taskType} model reads that text and cannot answer without it. " +
                    $"Send every row with its '{textColumns[t]}' text, or leave the row out.");
            }
        }
        return count;
    }

    private static bool IsBlank(object? value) => value is null || (value is string text && string.IsNullOrWhiteSpace(text));

    /// <summary>How many rows, and the first of them by number: "Row 3 has" · "12 rows (1, 2, …) have".</summary>
    private sealed class RowNumbers
    {
        private readonly List<int> _first = [];

        public int Count { get; private set; }

        public void Add(int row)
        {
            Count++;
            if (_first.Count < 10)
                _first.Add(row);
        }

        public override string ToString() => Count == 1
            ? $"Row {_first[0]} has"
            : $"{Count} rows ({string.Join(", ", _first)}{(Count > 10 ? ", …" : "")}) have";
    }
}
