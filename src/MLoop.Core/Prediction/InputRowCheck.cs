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
        var (features, inputColumns, textColumns) = InputsOf(schema, taskType);

        var schemaColumns = schema.Columns.Select(c => c.Name).ToHashSet(StringComparer.OrdinalIgnoreCase);

        var count = 0;
        var anyColumn = false;
        var empty = new RowNumbers();
        var withoutText = textColumns.ConvertAll(_ => new RowNumbers());
        var keys = KeyColumns(features, taskType);
        var withoutKey = new RowNumbers();
        var absentKeys = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var unknown = new SortedSet<string>(StringComparer.Ordinal);
        var provided = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var row in rows)
        {
            count++;
            anyColumn = anyColumn || row.Keys.Any(inputColumns.Contains);
            if (!anyColumn && provided.Count < 8)
                provided.UnionWith(row.Keys);
            if (!HasAnInput(row, inputColumns))
                empty.Add(count);
            var absent = keys.FindAll(k => !row.TryGetValue(k, out var key) || IsBlank(key));
            if (absent.Count > 0)
            {
                withoutKey.Add(count);
                absentKeys.UnionWith(absent);
                if (unknown.Count < 8)
                    unknown.UnionWith(row.Keys.Where(k => !schemaColumns.Contains(k)));
            }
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
        // Only when no row can be answered: beside rows that have both, a row without one is answered with nothing and a warning.
        if (withoutKey.Count == count)
        {
            var names = string.Join(" and ", keys.Where(absentKeys.Contains).Select(k => $"'{k}'"));
            throw new EmptyInputRowException(
                $"{withoutKey} no value in {names}: a recommendation model answers for a user and an item together ({string.Join(", ", keys)}). " +
                (unknown.Count == 0 ? "" : $"The model has no column named {string.Join(", ", unknown.Take(8).Select(k => $"'{k}'"))}. ") +
                "Give every row both.");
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

    /// <summary>
    /// The rows of a file that can be answered: those with a value in a column the model reads, and for a text model with its text. For
    /// a caller that scores rows of its own choosing, where one that cannot be answered is left out instead of refusing the others.
    /// </summary>
    public static IEnumerable<Dictionary<string, object>> AnswerableOfFile(
        IEnumerable<Dictionary<string, object>> rows, InputSchemaInfo schema, string taskType)
    {
        var names = PredictionService.SchemaNamesByText(schema);
        var (_, inputColumns, textColumns) = InputsOf(schema, taskType);
        return rows.Where(read =>
        {
            var row = PredictionService.ByColumnName(read, names);
            return (inputColumns.Count == 0 || HasAnInput(row, inputColumns))
                && textColumns.TrueForAll(column => row.TryGetValue(column, out var text) && !IsBlank(text));
        });
    }

    private static (List<ColumnSchema> Features, HashSet<string> Columns, List<string> Texts) InputsOf(InputSchemaInfo schema, string taskType)
    {
        var features = schema.Columns.Where(c => string.Equals(c.Purpose, "Feature", StringComparison.OrdinalIgnoreCase)).ToList();
        return (features, features.Select(c => c.Name).ToHashSet(StringComparer.OrdinalIgnoreCase), TextModelTasks.Contains(taskType)
            ? features.Where(c => string.Equals(c.DataType, "Text", StringComparison.OrdinalIgnoreCase)).Select(c => c.Name).ToList()
            : []);
    }

    private static bool HasAnInput(Dictionary<string, object> row, HashSet<string> inputColumns)
        => row.Any(field => inputColumns.Contains(field.Key) && !IsBlank(field.Value));

    /// <summary>
    /// The rows (1-based) of a recommendation request without a value for the user or the item. The model has no answer for them, and
    /// not because it has not seen the value.
    /// </summary>
    internal static IReadOnlySet<int> RowsWithoutAKey(IReadOnlyList<Dictionary<string, object>> rows, InputSchemaInfo schema, string taskType)
    {
        var keys = KeyColumns([.. schema.Columns.Where(c => string.Equals(c.Purpose, "Feature", StringComparison.OrdinalIgnoreCase))], taskType);
        var found = new HashSet<int>();
        for (var r = 0; keys.Count > 0 && r < rows.Count; r++)
        {
            if (keys.Exists(k => !rows[r].TryGetValue(k, out var value) || IsBlank(value)))
                found.Add(r + 1);
        }
        return found;
    }

    /// <summary>
    /// What a file's rows say about the ones without a value for the user or the item: which rows (1-based), and the columns that have
    /// none in them. Both empty when every row has both, and for any other task.
    /// </summary>
    public static (IReadOnlySet<int> Rows, IReadOnlyList<string> Columns) KeylessRowsOfFile(
        IEnumerable<Dictionary<string, object>> rows, InputSchemaInfo schema, string taskType)
    {
        var names = PredictionService.SchemaNamesByText(schema);
        var keys = KeyColumns([.. schema.Columns.Where(c => string.Equals(c.Purpose, "Feature", StringComparison.OrdinalIgnoreCase))], taskType);
        var found = new HashSet<int>();
        var absent = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (keys.Count == 0)
            return (found, []);
        var number = 0;
        foreach (var read in rows)
        {
            number++;
            var row = PredictionService.ByColumnName(read, names);
            foreach (var key in keys.Where(k => !row.TryGetValue(k, out var value) || IsBlank(value)))
            {
                found.Add(number);
                absent.Add(key);
            }
        }
        return (found, [.. keys.Where(absent.Contains)]);
    }

    // The user and item columns of a recommendation model: the two it reads by name, or the only two it has. Empty when the schema
    // does not tell them from other columns, and for every other task.
    private static List<string> KeyColumns(List<ColumnSchema> features, string taskType)
    {
        if (TaskTypes.Canonical(taskType) != "recommendation")
            return [];
        var byName = features.Where(c => c.ReadByName).ToList();
        var keys = byName.Count > 0 ? byName : features;
        return keys.Count == 2 ? keys.ConvertAll(c => c.Name) : [];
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
