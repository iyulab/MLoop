using System.Security.Cryptography;
using System.Text;
using MLoop.DataStore.Interfaces;

namespace MLoop.Ops.Services;

/// <summary>
/// The reading behind <c>error_change</c>: the feedback error of a model that answers values, in the order the answers were given, through a
/// change detector (<see cref="WeightedAdwin"/>). The condition is met when at least <see cref="MinimumRows"/> rows were read and the most
/// recent change the detector found was upward — the stretch since is worse than the one before it. A later downward change clears it.
/// </summary>
/// <remarks>
/// <para>
/// A row enters as x = min(e² ÷ (9·b²), 1), with e the answer's error and b the RMSE the model made on the rows it held out at training:
/// an error of three held-out RMSEs or more counts as the worst. Each row counts by its feedback weight (a row reviewed with probability π
/// counts 1/π), so a change in <em>which</em> answers get labelled — recorded in the weights — does not read as a change in the model.
/// </para>
/// <para>
/// The order is the time each answer was given (<see cref="FeedbackEntry.PredictedAt"/>), not the time its label arrived. Answers given at
/// one instant — a file scored in one run — are put in the order of a SHA-256 of their prediction ids: owing nothing to the file, so a file
/// sorted by anything related to the error does not read as a change. Feedback recorded before entries carried the prediction's time is left
/// out and counted. The reading is recomputed from all of the feedback at each check: late labels land in the middle of the stream, and a
/// change can disappear when they fill in around it.
/// </para>
/// <para>
/// What it cannot see, by construction: a gap present from the first answer (no stretch was better — <c>error_rise</c> sees that);
/// labelling that favours one kind of answer without recording the weights that say so; a kind of answer that is never labelled; and a
/// weighted sample so thin that a few heavy rows carry it.
/// </para>
/// </remarks>
public static class ErrorChange
{
    /// <summary>The rows the stream needs before it can be judged.</summary>
    public const int MinimumRows = RetrainingDefaults.MinimumAccuracyFeedback;

    /// <summary>Reads <paramref name="rows"/> against the held-out RMSE <paramref name="heldOutRmse"/>.</summary>
    public static ErrorChangeReading Read(IReadOnlyList<ValueErrorRow> rows, double heldOutRmse, double delta = RetrainingDefaults.ErrorChangeDelta)
    {
        ArgumentNullException.ThrowIfNull(rows);
        if (!(heldOutRmse > 0) || double.IsInfinity(heldOutRmse))
            throw new ArgumentOutOfRangeException(nameof(heldOutRmse), heldOutRmse, "The held-out RMSE is a finite number above zero.");

        var ordered = InAnswerOrder(rows);
        var untimed = rows.Count - ordered.Count;
        var scale = 9 * heldOutRmse * heldOutRmse;
        var detector = new WeightedAdwin(delta);
        ChangeDirection? last = null;
        DateTimeOffset? lastAt = null;
        foreach (var row in ordered)
        {
            if (row.Weight <= 0)
                continue;
            if (detector.Add(Math.Min(row.SquaredError / scale, 1.0), row.Weight) is { } direction)
            {
                last = direction;
                lastAt = row.PredictedAt;
            }
        }

        return new ErrorChangeReading(ordered.Count, untimed, last, lastAt);
    }

    /// <summary>The rows that carry the time of their answer, in that order; rows of one instant in the order of SHA-256 of their ids.</summary>
    public static IReadOnlyList<ValueErrorRow> InAnswerOrder(IReadOnlyList<ValueErrorRow> rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        return [.. rows
            .Where(r => r.PredictedAt is not null)
            .Select(r => (Row: r, Key: Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(r.PredictionId)))))
            .OrderBy(r => r.Row.PredictedAt!.Value.UtcTicks)
            .ThenBy(r => r.Key, StringComparer.Ordinal)
            .Select(r => r.Row)];
    }
}

/// <summary>What the change detector made of the error stream.</summary>
/// <param name="Rows">The rows read, in the order the answers were given.</param>
/// <param name="Untimed">Rows left out because their feedback was recorded before it carried the time of its answer.</param>
/// <param name="LastChange">The direction of the most recent change found, or null when none was.</param>
/// <param name="LastChangeAt">When the answer at which that change was found was given.</param>
public sealed record ErrorChangeReading(int Rows, int Untimed, ChangeDirection? LastChange, DateTimeOffset? LastChangeAt)
{
    /// <summary>Whether the stream can be judged: enough rows read.</summary>
    public bool Judged => Rows >= ErrorChange.MinimumRows;

    /// <summary>Whether the condition is met: judged, and the most recent change was upward.</summary>
    public bool Rose => Judged && LastChange == ChangeDirection.Up;
}
