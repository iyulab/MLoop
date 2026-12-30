using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Preprocessing;
using MLoop.Core.Training;

namespace MLoop.Ops.ML;

/// <summary>
/// Which rows of a labeled file can be scored: those that hold an answer. Training drops a row with an empty label
/// (<see cref="TrainingInput.DropsMissingLabelsByDefault"/>); read here instead, the empty cell of a binary label was the negative
/// class, and the row counted for or against the model.
/// </summary>
public static class LabeledRows
{
    /// <summary>
    /// How many rows of <paramref name="csvPath"/> have an empty label; 0 for a task whose rows are kept without one. With the model's
    /// <paramref name="schema"/>, a file whose label a <c>prep:</c> step renames is read by the name it has there.
    /// </summary>
    public static async Task<int> CountUnlabeledAsync(
        string csvPath, string? labelColumn, string? task, InputSchemaInfo? schema = null, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrEmpty(labelColumn) || !TrainingInput.DropsMissingLabelsByDefault(task))
            return 0;
        // The file may write the label's name in another letter case; the model is scored against it all the same.
        var asWritten = ScoringPrep.ColumnIn(schema, SchemaValidator.HeaderOf(csvPath) ?? [], labelColumn) ?? labelColumn;
        return (await Handler().AnalyzeLabelColumnAsync(csvPath, asWritten, cancellationToken).ConfigureAwait(false)).MissingCount;
    }

    /// <summary>What a command that scores <paramref name="csvPath"/> says about the rows it leaves out, or <c>null</c> when there are none.</summary>
    public static async Task<string?> NoteAsync(
        string csvPath, string? labelColumn, string? task, InputSchemaInfo? schema = null, CancellationToken cancellationToken = default)
        => await CountUnlabeledAsync(csvPath, labelColumn, task, schema, cancellationToken).ConfigureAwait(false) is > 0 and var unlabeled
            ? $"{unlabeled} row(s) have no value in the label column '{labelColumn}' and are left out: there is no answer to score them against."
            : null;

    /// <summary>
    /// <paramref name="csvPath"/> without the rows whose label is empty: the same path when there are none, else a temporary copy
    /// added to <paramref name="tempFiles"/>. A file with no label in any row is refused.
    /// </summary>
    /// <exception cref="MissingLabelsException">Every row's label is empty.</exception>
    internal static string Only(string csvPath, string? labelColumn, string? task, List<string> tempFiles)
    {
        var unlabeled = CountUnlabeledAsync(csvPath, labelColumn, task).GetAwaiter().GetResult();
        if (unlabeled == 0)
            return csvPath;

        var labeled = Path.Combine(Path.GetTempPath(), $"mloop-labeled-{Guid.NewGuid():N}.csv");
        var result = Handler().DropMissingLabelsAsync(csvPath, labeled, labelColumn!).GetAwaiter().GetResult();
        if (result.Success)
        {
            tempFiles.Add(labeled);
            return labeled;
        }
        if (result.FinalRowCount == 0)
            throw new MissingLabelsException(
                $"No row has a value in the label column '{labelColumn}': there is no answer to score the model against. " +
                "Give the rows their known answers in that column; rows without them are for a prediction.");
        throw new IOException(result.Error);
    }

    private static LabelValueHandler Handler() => new(new CsvHelperImpl(), SilentLogger.Instance);
}
