using System.Globalization;
using MLoop.Core.Models;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// Holds the state the training progress bar needs between events: which time budget the
/// percentage is currently measured against, and how a trial should be named on one line.
/// </summary>
/// <remarks>
/// Extracted from <c>TrainCommand</c>'s progress callback so it can be tested. It was the
/// untested half of a defect that survived for a long time — the three mainstream tabular tasks
/// never reported a trial at all, so the bar sat at 0% and nothing went red.
/// </remarks>
public sealed class TrainingProgressTracker
{
    private double _budgetSeconds;
    private (TrainingPhase? Phase, int Done, double Elapsed) _firstOfPhase;

    /// <param name="configuredTimeLimitSeconds">
    /// The <c>--time</c> budget. Under auto-time this is only the starting value: the probe and
    /// main phases announce their own budgets and <see cref="EnterPhase"/> switches to them.
    /// </param>
    public TrainingProgressTracker(int configuredTimeLimitSeconds)
    {
        _budgetSeconds = configuredTimeLimitSeconds;
    }

    /// <summary>The budget the percentage is currently measured against.</summary>
    public double BudgetSeconds => _budgetSeconds;

    /// <summary>
    /// Absorbs an auto-time phase marker. Trials report elapsed-since-their-own-experiment-start,
    /// so each phase has to be measured against its own budget — using the configured limit for
    /// both would stall the bar through the probe and then send it backwards into main training.
    /// </summary>
    public void EnterPhase(TrainingProgress phaseEvent)
    {
        ArgumentNullException.ThrowIfNull(phaseEvent);

        switch (phaseEvent.Phase)
        {
            case TrainingPhase.ProbeStart:
                _budgetSeconds = phaseEvent.ProbeTimeSeconds;
                break;
            case TrainingPhase.ProbeComplete:
            case TrainingPhase.MainStart:
                _budgetSeconds = phaseEvent.FinalTimeSeconds;
                break;
                // ProbeConverged and Complete end training; the budget they would
                // switch to is never used.
        }
    }

    /// <summary>
    /// Percentage to show for a trial update, or <c>null</c> when no budget is known and any
    /// number would be invented. Capped just below 100 so the bar completes only when training does.
    /// </summary>
    public double? PercentFor(TrainingProgress trial)
    {
        ArgumentNullException.ThrowIfNull(trial);

        if (_budgetSeconds <= 0)
            return null;

        return Math.Clamp(trial.ElapsedSeconds / _budgetSeconds * 100, 0, 99);
    }

    /// <summary>
    /// AutoML names a trial by its whole pipeline
    /// ("ReplaceMissingValues=&gt;Concatenate=&gt;FastTreeBinary"); only the trainer at the end
    /// differs between trials, and the prefix would crowd the metric off the line.
    /// </summary>
    public static string ShortTrainerName(string? trainerName)
    {
        if (string.IsNullOrWhiteSpace(trainerName))
            return "(unknown)";

        return MLoop.Ops.Display.TrainerDisplay.Short(trainerName);
    }

    // The progress bar's descriptions are Spectre markup, rendered on the progress refresh thread.
    // Every value that comes from data or a trainer is escaped here: a fallback trainer is named
    // "SdcaLogisticRegression [manual fallback: …]", and read as markup that bracket is an unknown
    // style — an exception on a background thread, which ends the process. Whether a refresh caught
    // that description before training finished was a race, so it crashed only on slow machines.

    /// <summary>The progress description when training starts.</summary>
    public static string StartDescription(string modelName) =>
        $"[green]Training {Markup.Escape(modelName)}...[/]";

    /// <summary>The progress description for a phase boundary, or <c>null</c> to keep the current one.</summary>
    public string? PhaseDescription(TrainingProgress p, string modelName) => p.Phase switch
    {
        TrainingPhase.ProbeStart => $"[cyan]Phase 1:[/] Probe ({p.ProbeTimeSeconds}s)...",
        TrainingPhase.ProbeComplete => $"[cyan]Phase 2:[/] Main training ({p.FinalTimeSeconds}s)...",
        TrainingPhase.ProbeConverged => "[green]Converged[/] in probe phase",
        TrainingPhase.Complete => $"[green]Finalizing {Markup.Escape(modelName)}...[/]",
        TrainingPhase.Featurize when p.Steps > 0 =>
            $"[green]Featurizing {p.Step}/{p.Steps}[/]{RemainingSuffix(p, p.Step, p.Steps)}",
        // An early-stopping fit usually ends well before its cap, so the cap would predict a
        // remaining time many times too long — it is named as a cap instead.
        TrainingPhase.Epoch when p.MaxEpochs > 0 && p.StopsEarly =>
            $"[green]Epoch {p.Epoch}[/] (at most {p.MaxEpochs}; stops early once accuracy stops improving)",
        TrainingPhase.Epoch when p.MaxEpochs > 0 =>
            $"[green]Epoch {p.Epoch}/{p.MaxEpochs}[/]{RemainingSuffix(p, p.Epoch, p.MaxEpochs)}",
        _ => null
    };

    /// <summary>
    /// Percentage for a deep-learning fit event (featurization or an epoch), or <c>null</c> for any
    /// other event. Such a fit runs a fixed amount of work, so the share done — not time spent
    /// against the budget — is how far along it is. Each phase fills the bar on its own, the way the
    /// probe and main phases do. Capped below 100: evaluation and saving still follow.
    /// </summary>
    public static double? FitPercent(TrainingProgress p)
    {
        ArgumentNullException.ThrowIfNull(p);
        var (done, total) = p.Phase switch
        {
            TrainingPhase.Featurize => (p.Step, p.Steps),
            TrainingPhase.Epoch => (p.Epoch, p.MaxEpochs),
            _ => (0, 0)
        };
        if (total <= 0)
            return null;
        return Math.Clamp((double)done / total * 100, 0, 99);
    }

    // Units of one phase take about the same time, so the ones done since the phase was first heard of predict the ones left. The
    // clock started earlier: a first run's download of pretrained weights was counted into the first epoch, and 12 minutes were
    // announced as an hour and a quarter.
    private string RemainingSuffix(TrainingProgress p, int done, int total)
    {
        if (_firstOfPhase.Phase != p.Phase || done < _firstOfPhase.Done)
            _firstOfPhase = (p.Phase, done, p.ElapsedSeconds);
        var units = done - _firstOfPhase.Done;
        var seconds = p.ElapsedSeconds - _firstOfPhase.Elapsed;
        if (units <= 0 || done >= total || seconds <= 0)
            return "";
        var remaining = TimeSpan.FromSeconds(seconds / units * (total - done));
        return $" — about {FormatDuration(remaining)} left";
    }

    /// <summary>A rough duration for a person: <c>40s</c>, <c>12m</c>, <c>1h 05m</c>.</summary>
    public static string FormatDuration(TimeSpan span) => span.TotalSeconds switch
    {
        < 60 => $"{Math.Max(1, (int)Math.Round(span.TotalSeconds))}s",
        < 3600 => $"{(int)Math.Round(span.TotalMinutes)}m",
        _ => $"{(int)span.TotalHours}h {span.Minutes:00}m"
    };

    /// <summary>The progress description for a completed trial.</summary>
    public static string TrialDescription(TrainingProgress p) => p.Error is { } error
        ? $"[yellow]Trial {p.TrialNumber}:[/] {Markup.Escape(ShortTrainerName(p.TrainerName))} - failed: {Markup.Escape(error)}"
        : $"[green]Trial {p.TrialNumber}:[/] {Markup.Escape(ShortTrainerName(p.TrainerName))} - "
          + $"{Markup.Escape(p.MetricName ?? "")}={p.Metric.ToString("F4", CultureInfo.InvariantCulture)}";
}
