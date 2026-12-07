using MLoop.Core.Models;

namespace MLoop.CLI.Infrastructure.ML;

/// <summary>
/// Keeps the trials a run reports as they finish, and passes every report on. A run's result carries its trials, so a run that fails or is
/// cancelled — and has no result — is recorded from here.
/// </summary>
internal sealed class FinishedTrials(IProgress<TrainingProgress>? next) : IProgress<TrainingProgress>
{
    private readonly Lock _gate = new();
    private readonly List<TrialRecord> _trials = [];
    private string? _rankingMetric;
    private bool _nextSearch;

    /// <summary>The trials of the search that is running, or of the one before it until a trial of this one finishes.</summary>
    public IReadOnlyList<TrialRecord> Trials
    {
        get { lock (_gate) return [.. _trials]; }
    }

    /// <summary>The metric the trials are ranked by; null when none finished.</summary>
    public string? RankingMetric
    {
        get { lock (_gate) return _rankingMetric; }
    }

    /// <summary>A new search begins, numbering its trials from one: one run's record holds one search's trials.</summary>
    public void NextSearch()
    {
        lock (_gate) _nextSearch = true;
    }

    public void Report(TrainingProgress value)
    {
        if (value.Record is { } trial)
        {
            lock (_gate)
            {
                if (_nextSearch)
                    _trials.Clear();
                _nextSearch = false;
                _trials.Add(trial);
                _rankingMetric = value.MetricName;
            }
        }
        next?.Report(value);
    }
}
