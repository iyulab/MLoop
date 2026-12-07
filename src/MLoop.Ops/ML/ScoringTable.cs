using MLoop.Core.Data;

namespace MLoop.Ops.ML;

/// <summary>The file a model is scored on, opened once for everything that reads it: the checks before the model and the model itself.</summary>
public static class ScoringTable
{
    /// <summary>
    /// <paramref name="path"/> as comma-separated text (<see cref="TabularDataFile.AsCsvAsync"/>) with its cells as the model reads them
    /// (<see cref="PlainCells.Fitted"/>); <paramref name="warn"/> is told of rows that do not have the header's cells.
    /// </summary>
    public static async Task<string> OpenAsync(string path, string? task, Action<string> warn, string? records = null)
    {
        ArgumentNullException.ThrowIfNull(warn);
        var csv = PlainCells.Fitted(await TabularDataFile.AsCsvAsync(path, records).ConfigureAwait(false), task, out var uneven);
        if (uneven is not null)
            warn(uneven);
        return csv;
    }
}
