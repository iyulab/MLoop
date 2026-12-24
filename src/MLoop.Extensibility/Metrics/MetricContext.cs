using Microsoft.ML;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Extensibility.Metrics;

/// <summary>
/// Execution context for custom business metric calculation.
/// Provides model predictions, ground truth labels, and metadata.
/// </summary>
public class MetricContext
{
    /// <summary>
    /// ML.NET context for accessing ML operations.
    /// </summary>
    public required MLContext MLContext { get; init; }

    /// <summary>
    /// Model predictions for the evaluation dataset, one entry per labeled row.
    /// For binary classification: bool[] (the answers at the model's decision threshold)
    /// For multiclass: int[] (predicted class indices — score slots, see <see cref="ClassNames"/>)
    /// For regression: float[] (predicted values)
    /// </summary>
    public required Array Predictions { get; init; }

    /// <summary>
    /// Ground truth labels from the evaluation dataset.
    /// Same format as Predictions based on task type; index <c>i</c> is the row of <c>Predictions[i]</c>.
    /// </summary>
    public required Array Labels { get; init; }

    /// <summary>
    /// The model's scores for the same rows, as it serves them (its probability calibration applied).
    /// For binary classification: float[] (probability of the positive class), or null when the model gives no probability.
    /// For multiclass: float[][] (each row's class probabilities, in score-slot order).
    /// For regression: float[] (the predicted values, as in <see cref="Predictions"/>).
    /// Null when the host did not provide scores.
    /// </summary>
    public Array? Scores { get; init; }

    /// <summary>
    /// Multiclass: the class of each score slot (the names the model was trained on), so
    /// <c>ClassNames[Predictions[i]]</c> is the predicted class of row <c>i</c>. Null for other tasks,
    /// or when the model does not name its slots.
    /// </summary>
    public IReadOnlyList<string>? ClassNames { get; init; }

    /// <summary>
    /// The values of a column for the same rows, as text: <c>Column("region")[i]</c> is of the row of <c>Predictions[i]</c>. They are the
    /// file's own — any of its columns, one the model does not read included — as the project's <c>prep:</c> steps left them; an empty
    /// cell is <c>""</c>. A name is matched as it is written, then without regard to letter case.
    /// </summary>
    /// <exception cref="ArgumentException">The rows have no such column.</exception>
    /// <exception cref="InvalidOperationException">The host did not provide the rows' file.</exception>
    public IReadOnlyList<string> Column(string name)
        => (ColumnReader ?? throw new InvalidOperationException("The columns of the scored rows are not available here."))(name);

    /// <summary>What answers <see cref="Column"/>; set by the host.</summary>
    public Func<string, IReadOnlyList<string>>? ColumnReader { get; init; }

    /// <summary>
    /// The kept model's answers on training rows it was not fitted on, from the search's validation — many more rows than were held
    /// out, for a metric that needs them. Every training row once on a table the search validates in folds, and the rows of its one
    /// validation part on a large one. Null where there are none: in <c>evaluate</c>, which scores a finished model, and for a model
    /// no search chose.
    /// </summary>
    public OutOfFoldAnswers? OutOfFold { get; init; }

    /// <summary>
    /// The model's task as the project names it: <c>binary-classification</c>, <c>multiclass-classification</c>
    /// or <c>regression</c> — the tasks metric scripts are computed for.
    /// </summary>
    public required string TaskType { get; init; }

    /// <summary>
    /// Model name for identification and logging.
    /// </summary>
    public string? ModelName { get; init; }

    /// <summary>
    /// Experiment ID if available.
    /// </summary>
    public string? ExperimentId { get; init; }

    /// <summary>
    /// Logger for progress reporting and debugging.
    /// </summary>
    public required ILogger Logger { get; init; }

    /// <summary>
    /// Additional metadata from configuration or pipeline context.
    /// </summary>
    private readonly Dictionary<string, object> _metadata = new();

    /// <summary>
    /// Sets metadata value by key.
    /// </summary>
    public void SetMetadata<T>(string key, T value) where T : notnull
    {
        _metadata[key] = value;
    }

    /// <summary>
    /// Gets metadata value by key with optional default.
    /// </summary>
    public T GetMetadata<T>(string key, T defaultValue = default!) where T : notnull
    {
        if (_metadata.TryGetValue(key, out var value) && value is T typedValue)
        {
            return typedValue;
        }
        return defaultValue;
    }
}
