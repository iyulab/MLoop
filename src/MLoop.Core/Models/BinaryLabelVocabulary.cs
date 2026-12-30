using System.Globalization;
using MLoop.Core.Data;

namespace MLoop.Core.Models;

/// <summary>
/// Which of a binary label's two original values <c>false</c> means, and which <c>true</c> means.
/// </summary>
/// <remarks>
/// <para>
/// ML.NET's binary classification takes a Boolean label, so a label written as <c>OK</c>/<c>NG</c>
/// is converted before training — and the conversion has to decide which value becomes the positive
/// class. That decision is the whole content of this type: it is made once here, and both the
/// conversion and everything that renders a prediction afterwards read it from the same place.
/// </para>
/// <para>
/// Before this existed, the rule lived only in the converter and nothing undid it. A model trained
/// on <c>OK</c>/<c>NG</c> predicted correctly and then reported <c>1</c>/<c>0</c> in CSV and
/// <c>True</c>/<c>False</c> in JSON — the class names the user wrote were absent from both answers,
/// and the two answers did not even agree with each other. The saved schema had the vocabulary all
/// along.
/// </para>
/// <para>
/// The ordering is case-insensitive, which is what the converter has always used; the schema's own
/// <c>CategoricalValues</c> list is sorted by a different comparer, so reading position 0 out of it
/// is not the same question and would disagree on a vocabulary like <c>a</c>/<c>B</c>. Comparing
/// against a recorded model's meaning is exactly why the rule cannot be restated in two places.
/// </para>
/// <para>
/// A label whose every value is a yes/no word (<c>yes</c>, <c>T</c>, <c>+1</c>, …) is not converted: the
/// loader reads it as a Boolean, and which value is <c>true</c> is the loader's reading, not the
/// alphabet's. The two agree on <c>no</c>/<c>yes</c> and disagree on <c>+1</c>/<c>-1</c>, where naming
/// the classes by the alphabet gave every answer the name of the other class.
/// </para>
/// </remarks>
public static class BinaryLabelVocabulary
{
    /// <summary>
    /// The two values in the order training assigns them: negative (<c>false</c>) first.
    /// Null when the values are not a binary vocabulary. Yes/no words are placed by what the loader reads
    /// them as, and may be more than two (<c>no</c>, <c>yes</c>, <c>YES</c>): a class written several ways is
    /// named by the first of them in <paramref name="values"/>.
    /// </summary>
    public static (string Negative, string Positive)? Order(IEnumerable<string>? values)
    {
        if (values == null)
            return null;

        var distinct = Distinct(values);
        if (AreYesNoWords(distinct))
        {
            var negative = distinct.FirstOrDefault(v => !Reads(v));
            var positive = distinct.FirstOrDefault(Reads);
            return negative is null || positive is null ? null : (negative, positive);
        }

        if (distinct.Length != 2)
            return null;
        var ordered = distinct.OrderBy(v => v, StringComparer.OrdinalIgnoreCase).ToArray();
        return (ordered[0], ordered[1]);
    }

    /// <summary>The same, read off a saved schema's label column.</summary>
    public static (string Negative, string Positive)? Of(InputSchemaInfo? schema)
    {
        var label = schema?.Columns.FirstOrDefault(c => c.Purpose == "Label");
        // The spellings the data used most come first, so that a class written several ways is named by the usual one.
        return Order(label?.ClassSpellings is { Count: > 0 } usual ? usual.Concat(label.CategoricalValues ?? []) : label?.CategoricalValues);
    }

    /// <summary>
    /// What each of <paramref name="values"/> — a labeled file's label values — means to a model, or null when they cannot be read as
    /// its two classes: by the model's own classes (<paramref name="trainedValues"/>, <see cref="ClassOf"/>) when they are known, so that
    /// a file holding one class only is read as training read it; else by the rule training applies to the values themselves.
    /// </summary>
    public static IReadOnlyDictionary<string, bool>? Meanings(IEnumerable<string> values, IEnumerable<string>? trainedValues = null)
    {
        ArgumentNullException.ThrowIfNull(values);
        var present = Distinct(values);
        var trained = Distinct(trainedValues ?? []);
        if (Order(trained) is not null)
        {
            var read = new Dictionary<string, bool>(StringComparer.Ordinal);
            foreach (var value in present)
            {
                if (ClassOf(value, trained) is not { } meaning)
                    return null;
                read[value] = meaning;
            }
            return read;
        }
        if (AreYesNoWords(present))
            return present.ToDictionary(v => v, Reads, StringComparer.Ordinal);
        return Order(present) is { } own
            ? new Dictionary<string, bool>(StringComparer.Ordinal) { [own.Negative] = false, [own.Positive] = true }
            : null;
    }

    /// <summary>
    /// Which class of a model trained on <paramref name="trainedValues"/> a label value is, or null when it is neither: the class written
    /// the same; else in another letter case or Unicode form; else as the same number (<c>1.0</c> for <c>1</c>); else, for classes that are
    /// yes/no words (0 and 1 too), another such word. Nothing is guessed from the order of the values: two that the model never saw may stand either way round.
    /// </summary>
    public static bool? ClassOf(string value, IReadOnlyCollection<string> trainedValues)
    {
        ArgumentNullException.ThrowIfNull(value);
        ArgumentNullException.ThrowIfNull(trainedValues);
        if (Order(trainedValues) is not { } classes)
            return null;
        var text = CanonicalText.Nfc(value.Trim());
        var words = AreYesNoWords(trainedValues);
        bool Positive(string trained) => words ? Reads(trained.Trim()) : trained.Trim() == classes.Positive;
        bool? Only(Func<string, bool> same)
        {
            var found = trainedValues.Where(t => !string.IsNullOrWhiteSpace(t) && same(CanonicalText.Nfc(t.Trim()))).Select(Positive).Distinct().ToArray();
            return found.Length == 1 ? found[0] : null;
        }

        if (Only(t => t == text) is { } exact)
            return exact;
        if (Only(t => t.Equals(text, StringComparison.OrdinalIgnoreCase)) is { } inAnotherCase)
            return inAnotherCase;
        if (TryReadNumber(text, out var number) && Only(t => TryReadNumber(t, out var trained) && trained == number) is { } sameNumber)
            return sameNumber;
        return YesNo(text) is { } word && trainedValues.All(t => string.IsNullOrWhiteSpace(t) || YesNo(t.Trim()) is not null) ? Only(t => YesNo(t) == word) : null;
    }

    /// <summary>What a yes/no word says, the numbers 1, 0 and -1 included however they are written (<c>1.0</c>); null for anything else.</summary>
    internal static bool? YesNo(string text)
        => ColumnLayoutValues.TryReadBoolean(text, out var word) ? word
            : TryReadNumber(text, out var number) && (number is 1 or 0 or -1) ? number == 1
            : null;

    private static bool TryReadNumber(string text, out double number)
        => double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out number) && double.IsFinite(number);

    /// <summary>
    /// The most common spelling of each class among yes/no words written several ways (<paramref name="counts"/>: a label's values and how
    /// often each occurs), or null when the values are not that.
    /// </summary>
    public static List<string>? MostCommon(IReadOnlyDictionary<string, int> counts)
    {
        ArgumentNullException.ThrowIfNull(counts);
        if (counts.Count <= 2 || !AreYesNoWords([.. counts.Keys]))
            return null;
        return [.. counts.GroupBy(c => Reads(c.Key)).OrderBy(g => g.Key)
            .Select(g => g.OrderByDescending(c => c.Value).ThenBy(c => c.Key, StringComparer.Ordinal).First().Key)];
    }

    /// <summary>Whether every value is a yes/no word the loader reads as a Boolean — such a label is loaded, not converted.</summary>
    public static bool AreYesNoWords(IReadOnlyCollection<string>? values)
        => values is { Count: > 0 } && values.All(v => ColumnLayoutValues.TryReadBoolean(v, out _));

    private static bool Reads(string value) => ColumnLayoutValues.TryReadBoolean(value, out var read) && read;

    private static string[] Distinct(IEnumerable<string> values)
        => [.. values.Where(v => !string.IsNullOrWhiteSpace(v)).Select(v => v.Trim()).Distinct(StringComparer.Ordinal)];

    /// <summary>
    /// How a predicted Boolean should read. Falls back to <c>True</c>/<c>False</c> when the model
    /// carries no vocabulary — an older experiment, or a label that was already Boolean in the data
    /// — so that the two prediction paths still render a Boolean the same way as each other.
    /// </summary>
    public static string Render(bool predicted, (string Negative, string Positive)? vocabulary) =>
        vocabulary is { } v
            ? (predicted ? v.Positive : v.Negative)
            : (predicted ? "True" : "False");
}
