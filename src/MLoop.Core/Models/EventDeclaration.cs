using MLoop.Core.Data;

namespace MLoop.Core.Models;

/// <summary>
/// That a table records whether something has happened to each row yet, and how long the row was watched (<c>event:</c> in <c>mloop.yaml</c>):
/// a customer who has not left, a machine that has not failed. Such a row's time is the time so far, not the time it took.
/// Neither column is a feature - each says something of the answer - and a model of either as a plain label is trained with a warning.
/// </summary>
public sealed record EventDeclaration
{
    /// <summary>The column that says whether the event has happened.</summary>
    public string? Column { get; init; }

    /// <summary>The column that says how long the row was watched: until the event, or until now.</summary>
    public string? Time { get; init; }

    /// <summary>The two columns, without the label.</summary>
    public IEnumerable<string> ColumnsBeside(string? label)
        => new[] { Column, Time }.OfType<string>().Select(c => c.Trim())
            .Where(c => c.Length > 0 && !string.Equals(c, label?.Trim(), StringComparison.OrdinalIgnoreCase));

    /// <summary>What a model of <paramref name="label"/> trained on every row as if its answer were final has to be read with.</summary>
    public string Caution(string label)
    {
        bool IsLabel(string? column) => string.Equals(column?.Trim(), label.Trim(), StringComparison.OrdinalIgnoreCase);
        var consequence =
            IsLabel(Time) ? $"A row whose '{Column}' has not happened holds the time so far, which is learned as the time it took: the predicted times are too short."
            : IsLabel(Column) ? $"A row watched for a short '{Time}' without the event is learned as one it does not happen to: the predicted chance is too low, and is not the chance by any stated time."
            : $"If '{label}' is made of '{Column}' and '{Time}', a row still being watched is learned with an answer that may yet change.";
        return $"Trained as if every row had been watched to its end, which `event:` says is not so. {consequence} The score is of the same kind of answer. " +
            $"The other column of `event:` is not a feature: {string.Join(", ", ColumnsBeside(label).Select(c => $"'{c}'"))}.";
    }
}
