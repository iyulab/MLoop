using MLoop.Search;
using MLoop.Search.Ensemble;

namespace MLoop.Core.Training;

/// <summary>
/// How a run asked for a blend (<see cref="Models.TrainingConfig.Ensemble"/>) keeps to its time budget: the trainer search is given
/// a share of it - and what fitting the members will not need of the rest - and the members are fitted on the whole partition only if the estimated time of fitting them all fits in
/// what is left; when they do not, the costliest is left out and the blend chosen again. A run never spends time it was not given on a blend — the single best model is the answer instead.
/// </summary>
internal static class EnsembleBudget
{
    /// <summary>The share of the time budget the trainer search is given at the least when a blend is asked for (<see cref="SearchRequest.BudgetWithBlend"/>).</summary>
    public const double SearchShare = 0.7;

    /// <summary>
    /// Why the members cannot be fitted in the time left, or <see langword="null"/> when they can. The estimates are the
    /// search's own for refitting a trial on the whole partition (<see cref="RetainedTrial.FitSeconds"/>), summed — the
    /// members are fitted one after another. <paramref name="fitted"/> is the one the search has fitted already, if it is among them.
    /// </summary>
    public static string? Shortfall(IReadOnlyList<RetainedTrial> members, TimeSpan left, RetainedTrial? fitted = null)
    {
        var needed = TimeSpan.FromSeconds(members.Where(m => !ReferenceEquals(m, fitted)).Sum(m => m.FitSeconds));
        return needed > left
            ? $"fitting the {members.Count} members needs about {needed.TotalSeconds:0} s and {Math.Max(left.TotalSeconds, 0):0} s of the time budget are left"
            : null;
    }

    /// <summary>
    /// <paramref name="plan"/> when its members can be fitted in the time <paramref name="left"/>. When they cannot, the costliest to fit is left out of
    /// <paramref name="pool"/> and <paramref name="choose"/> asked for a blend of the rest, until one fits - or, with none that still beats the best
    /// trial alone, null and why <paramref name="plan"/> did not fit.
    /// </summary>
    public static (EnsemblePlan? Plan, string? Shortfall) Affordable(
        EnsemblePlan plan, IReadOnlyList<RetainedTrial> pool, Func<IReadOnlyList<RetainedTrial>, EnsemblePlan?> choose, bool higherIsBetter,
        Func<TimeSpan> left, RetainedTrial? fitted = null)
    {
        if (Shortfall(plan.Members, left(), fitted) is not { } why)
            return (plan, null);
        var rest = pool.ToList();
        var smaller = plan;
        do
        {
            rest.Remove(smaller.Members.Where(m => !ReferenceEquals(m, fitted)).MaxBy(m => m.FitSeconds)!);
            if (choose(rest) is not { } next || !(higherIsBetter ? next.Score > plan.BestSingleScore : next.Score < plan.BestSingleScore))
                return (null, why);
            smaller = next;
        }
        while (Shortfall(smaller.Members, left(), fitted) is not null);
        return (smaller with { BestSingleScore = plan.BestSingleScore }, null);
    }
}
