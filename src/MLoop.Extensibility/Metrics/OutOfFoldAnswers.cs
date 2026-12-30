namespace MLoop.Extensibility.Metrics;

/// <summary>
/// The kept model's answers on training rows, each given by a model that was fitted without that row
/// (<see cref="MetricContext.OutOfFold"/>). They are other rows than the held-out ones of <see cref="MetricContext"/>, so they
/// have their own labels and columns: index <c>i</c> of everything here is one training row.
/// </summary>
/// <remarks>
/// The shapes are those of <see cref="MetricContext.Predictions"/>, <see cref="MetricContext.Labels"/> and
/// <see cref="MetricContext.Scores"/>; a multiclass index is named by <see cref="MetricContext.ClassNames"/>.
/// </remarks>
public sealed class OutOfFoldAnswers
{
    /// <summary>The answers.</summary>
    public required Array Predictions { get; init; }

    /// <summary>The labels of the same rows.</summary>
    public required Array Labels { get; init; }

    /// <summary>
    /// The scores of the same rows, with the calibration the model is served with. It was fitted on these rows — one or two numbers
    /// for all of them — so a calibration error measured here reads slightly low; measure that on the held-out rows. Null for a
    /// binary model that gives no probability.
    /// </summary>
    public Array? Scores { get; init; }

    /// <summary>The values of a column for the same rows, as <see cref="MetricContext.Column"/> gives them for the held-out ones.</summary>
    /// <exception cref="ArgumentException">The rows have no such column.</exception>
    /// <exception cref="InvalidOperationException">The host did not provide the rows' file.</exception>
    public IReadOnlyList<string> Column(string name)
        => (ColumnReader ?? throw new InvalidOperationException("The columns of the training rows are not available here."))(name);

    /// <summary>What answers <see cref="Column"/>; set by the host.</summary>
    public Func<string, IReadOnlyList<string>>? ColumnReader { get; init; }
}
