namespace MLoop.Core.Training;

/// <summary>
/// Thrown when a trainer search ends without a single completed trial — the search reports it as
/// <c>MLoop.Search.SearchFailedException</c>, which this wraps with the run's time budget.
/// </summary>
/// <remarks>
/// A dedicated type, so callers that need to recognise the condition — the CLI's suggestion layer above
/// all — test the type rather than match a message.
/// <para>
/// The message names <b>two</b> possible causes — a budget too small for one trial, and trials that all
/// failed — because the run here does not tell them apart. Naming only one would be a guess presented as
/// a diagnosis.
/// </para>
/// Derives from <see cref="InvalidOperationException"/> so existing handlers keep working — the same
/// reasoning as <c>DegeneratePredictionException</c>.
/// </remarks>
public sealed class NoSuccessfulTrialException : InvalidOperationException
{
    /// <summary>The experiment's time budget in seconds, so callers can echo it back to the user.</summary>
    public int TimeLimitSeconds { get; }

    /// <summary>
    /// True when the search stopped early because every trainer failed its first trials, so the time budget was not the
    /// cause and a longer one would change nothing. False when the cause is not known (the budget ended with nothing scored).
    /// </summary>
    public bool AllTrainersFailed { get; }

    /// <summary>True when trials ran and finished, and none of them could be scored on the rows it was checked on: neither time nor memory was short.</summary>
    public bool MetricUndefined { get; }

    public NoSuccessfulTrialException(int timeLimitSeconds, Exception? innerException)
        : base(BuildMessage(timeLimitSeconds, innerException as MLoop.Search.SearchFailedException), innerException)
    {
        TimeLimitSeconds = timeLimitSeconds;
        AllTrainersFailed = innerException is MLoop.Search.SearchFailedException { AllTrainersRetired: true };
        MetricUndefined = NoneCouldBeScored(innerException as MLoop.Search.SearchFailedException);
    }

    private static bool NoneCouldBeScored(MLoop.Search.SearchFailedException? search)
        => search is { Trials.Count: > 0 } && search.Trials.All(t => t.Error is null);

    private const string Undefined = "no trial's metric could be computed on the rows it was checked on. " +
        "Very few rows, a class with very few rows, or a label that is the same in nearly every row leaves it undefined - look at the label with `mloop info <data-file>`.";

    private static string BuildMessage(int timeLimitSeconds, MLoop.Search.SearchFailedException? search)
    {
        if (search is not { AllTrainersRetired: true })
        {
            if (NoneCouldBeScored(search))
                return $"The trainer search ended with its time budget ({timeLimitSeconds}s): {Undefined}";
            return $"The trainer search finished without completing a single successful trial (time budget: {timeLimitSeconds}s). " +
                "Either the budget was too small for this dataset, or every trial failed before finishing " +
                "(most often memory exhaustion on wide or large data).";
        }

        var failed = search.Trials.Where(t => t.Error is not null).ToList();
        if (failed.Count == 0)
            return $"The trainer search stopped early: {Undefined}";
        var errors = failed.Select(t => t.Error!).Distinct(StringComparer.Ordinal).ToList();
        // One cause hitting every trainer is said once, with who it hit: the same sentence once per trainer reads as four problems.
        var why = errors.Count == 1 && failed.Select(t => t.Trainer).Distinct(StringComparer.Ordinal).Count() > 1
            ? $"Every trainer failed with the same error: {errors[0]} ({string.Join(", ", failed.Select(t => t.Trainer).Distinct(StringComparer.Ordinal))})"
            : string.Join("; ", failed.Select(t => $"{t.Trainer}: {t.Error}").Distinct(StringComparer.Ordinal).Take(5));
        return $"The trainer search stopped early: every trainer failed {MLoop.Search.TrialRunner.FailuresToRetire} times in a row without completing a trial, " +
            $"so the time budget ({timeLimitSeconds}s) was not the cause. {why}";
    }
}
