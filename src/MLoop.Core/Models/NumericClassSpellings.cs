using System.Globalization;

namespace MLoop.Core.Models;

/// <summary>
/// How a class that the model holds as a number is written: as the training data wrote it.
/// </summary>
/// <remarks>
/// A multiclass label of class numbers is loaded as numbers, so <c>1</c> and <c>1.0</c> are one class — and the model, asked for its
/// answer, has only the number. Written back as a number it is <c>1</c> whatever the data said, a value a data set of
/// <c>1.0</c>/<c>2.0</c>/<c>3.0</c> does not hold; an answer confirmed and added to the training data then put two spellings of one class
/// into it. The saved schema keeps the spelling (<see cref="ColumnSchema.ClassSpellings"/>), found by the number's value, never by its
/// position: the order of the classes is the trainer's (<see cref="MulticlassScoreVocabulary"/>). A class with no recorded
/// spelling — a model trained before they were recorded — is written as the number, invariant.
/// </remarks>
public sealed class NumericClassSpellings
{
    private readonly Dictionary<float, string> _byValue;

    private NumericClassSpellings(Dictionary<float, string> byValue) => _byValue = byValue;

    /// <summary>No spelling recorded: every class is written as its number.</summary>
    public static NumericClassSpellings None { get; } = new([]);

    /// <summary>The spellings a saved schema recorded for its label.</summary>
    public static NumericClassSpellings Of(InputSchemaInfo? schema)
    {
        var label = schema?.Columns.FirstOrDefault(c => c.Purpose == "Label");
        if (label?.ClassSpellings is not { Count: > 0 } spellings)
            return None;
        var byValue = new Dictionary<float, string>();
        foreach (var spelling in spellings)
            if (TryRead(spelling, out var value))
                byValue.TryAdd(value, spelling);
        return new NumericClassSpellings(byValue);
    }

    /// <summary>Whether any class has a recorded spelling.</summary>
    public bool Any => _byValue.Count > 0;

    /// <summary>The class <paramref name="value"/> as the data wrote it.</summary>
    public string Render(float value)
        => _byValue.TryGetValue(value, out var spelling) ? spelling : value.ToString(CultureInfo.InvariantCulture);

    /// <summary>
    /// The classes in <paramref name="counts"/>, in the order of their values: the most common spelling of each, and its rows however they
    /// spell it (<c>1</c> and <c>1.0</c> are one class). Values that are not numbers name no class and are left out.
    /// </summary>
    public static IReadOnlyList<(string Spelling, int Rows)> Classes(IReadOnlyDictionary<string, int> counts)
    {
        ArgumentNullException.ThrowIfNull(counts);
        return [.. counts
            .Select(c => (Spelling: c.Key, Count: c.Value, Reads: TryRead(c.Key, out var value), Value: value))
            .Where(c => c.Reads)
            .GroupBy(c => c.Value)
            .OrderBy(g => g.Key)
            .Select(g => (g.OrderByDescending(c => c.Count).ThenBy(c => c.Spelling, StringComparer.Ordinal).First().Spelling, g.Sum(c => c.Count)))];
    }

    private static bool TryRead(string text, out float value)
        => float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out value) && float.IsFinite(value);
}
