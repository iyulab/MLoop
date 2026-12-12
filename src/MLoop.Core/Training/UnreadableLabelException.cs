namespace MLoop.Core.Training;

/// <summary>
/// Label values that cannot be read — not a number where one is needed (<see cref="NumericLabelCheck"/>), or none of the model's classes —
/// refused before the file is scored. A type of its own so the command that reports it can tell it apart from a missing column and say
/// what to do about the values — a message that mentions a label and a column is otherwise answered with advice about column names.
/// </summary>
public sealed class UnreadableLabelException(string message, bool ofClass = false) : InvalidOperationException(message)
{
    /// <summary>The label is a class, not a number.</summary>
    public bool OfClass { get; } = ofClass;
}
