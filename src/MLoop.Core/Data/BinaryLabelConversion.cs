using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Data;

/// <summary>
/// A binary label loaded as text, turned into the Boolean ML.NET's binary trainers and evaluators take — the one
/// conversion training and every command that scores a labeled file use. What each value means is
/// <see cref="BinaryLabelVocabulary"/>'s answer.
/// </summary>
public static class BinaryLabelConversion
{
    /// <summary>
    /// <paramref name="data"/> with its text label as a Boolean; unchanged, with no meanings, when the label's values
    /// are not two classes.
    /// </summary>
    /// <param name="mlContext">The context the mapping is built in.</param>
    /// <param name="data">The loaded rows.</param>
    /// <param name="labelColumn">The label's column name; its type is text.</param>
    /// <param name="trainedValues">The label values the model was trained on; <c>null</c> when this is the training load.</param>
    public static (IDataView Data, IReadOnlyDictionary<string, bool>? Meanings) ToBoolean(
        MLContext mlContext, IDataView data, string labelColumn, IReadOnlyCollection<string>? trainedValues = null)
    {
        ArgumentNullException.ThrowIfNull(mlContext);
        ArgumentNullException.ThrowIfNull(data);

        // As written, spaces around a value included: the mapping below finds a cell by exactly that.
        var written = new HashSet<string>(StringComparer.Ordinal);
        var values = new HashSet<string>(StringComparer.Ordinal);
        var column = data.Schema[labelColumn];
        using (var cursor = data.GetRowCursor([column]))
        {
            var getter = cursor.GetGetter<ReadOnlyMemory<char>>(column);
            ReadOnlyMemory<char> value = default;
            while (cursor.MoveNext())
            {
                getter(ref value);
                var raw = value.ToString();
                var text = raw.Trim();
                if (text.Length == 0 || !written.Add(raw))
                    continue;
                // Three values are two classes only when all of them are yes/no words, or a model's own classes written several ways.
                if (values.Add(text) && values.Count > 2 && trainedValues is null && !BinaryLabelVocabulary.AreYesNoWords(values))
                    return (data, null);
            }
        }

        if (values.Count == 0 || BinaryLabelVocabulary.Meanings(values, trainedValues) is not { } meanings)
            return (data, null);
        // A training load of one class is not a binary label; a labeled file of one class is, for a model that knows both.
        if (trainedValues is null && meanings.Values.Distinct().Count() < 2)
            return (data, null);

        var lookup = mlContext.Data.LoadFromEnumerable(written.Select(raw => new Meaning { Key = raw, Value = meanings[raw.Trim()] }).ToArray());
        var converted = mlContext.Transforms.Conversion
            .MapValue(labelColumn, lookup, lookup.Schema[nameof(Meaning.Key)], lookup.Schema[nameof(Meaning.Value)], labelColumn)
            .Fit(data).Transform(data);
        return (converted, meanings);
    }

    private sealed class Meaning
    {
        public string Key { get; set; } = "";
        public bool Value { get; set; }
    }
}
