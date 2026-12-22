using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Preprocessing;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Ops.ML;

/// <summary>
/// Rows a caller set apart before training, as the test partition of that training: <c>mloop retrain</c> keeps a share of the labeled
/// answers out of every training to decide on, and a training that set apart a share of its own again would learn from fewer rows and
/// measure itself on a few dozen.
/// </summary>
public static class HeldOutRows
{
    /// <summary>
    /// A copy of <paramref name="heldOutFile"/> prepared as the training file was and in its columns: <paramref name="appliedSteps"/> are the
    /// <c>prep:</c> steps training applied to its file, <paramref name="trainingFile"/> is the file as training reads it. A column the
    /// held-out rows lack is empty (1 when it is the weight), as it is for the same answers inside a merged training file.
    /// </summary>
    public static async Task<string> ForTrainingAsync(
        string heldOutFile, string trainingFile, IReadOnlyList<PrepStep> appliedSteps, string label, string? weightColumn, string task,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(appliedSteps);
        var schema = new InputSchemaInfo
        {
            Columns = [new ColumnSchema { Name = label, DataType = "Unknown", Purpose = "Label" }],
            CapturedAt = DateTime.UtcNow,
            PrepSteps = [.. appliedSteps],
        };
        var prepared = ScoringPrep.Apply(heldOutFile, schema, task, weightColumn is null ? null : [weightColumn]);
        var csv = new CsvHelperImpl();
        var rows = await csv.ReadAsync(prepared);
        cancellationToken.ThrowIfCancellationRequested();
        var columns = SchemaValidator.HeaderOf(trainingFile)
            ?? throw new InvalidDataException($"The training file has no header: {trainingFile}");
        var output = ScratchFiles.New("mloop_heldout_", ".csv");
        await csv.WriteAsync(output, [.. rows.Select(row =>
            columns.ToDictionary(c => c, c => row.TryGetValue(c, out var value) ? value : c == weightColumn ? "1" : "", StringComparer.Ordinal))]);
        return output;
    }
}
