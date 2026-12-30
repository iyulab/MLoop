namespace MLoop.Core.Data;

/// <summary>
/// A time series that cannot be read in order: a missing value in its column (<see cref="MissingNumbers.RefuseGapsInSeries"/>), or
/// rows that go back in time (<see cref="SeriesOrder"/>). A type of its
/// own so the command that reports it can tell it from a missing column: the message names the series column and the
/// <c>--columns</c> option of the fill that mends it, and a keyword rule reading "column" in that text answered with advice about
/// column names - the wrong thing to check in a file whose columns are fine.
/// </summary>
public sealed class SeriesGapException(string message) : InvalidOperationException(message)
{
}
