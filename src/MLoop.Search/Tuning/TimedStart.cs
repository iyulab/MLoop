namespace MLoop.Search.Tuning;

/// <summary>
/// A starting point of a tree trainer held to the trees that the time left pays for. A trial the budget cuts answers nothing, and on a large table
/// one such trial can be half of a search.
/// </summary>
internal static class TimedStart
{
    private const string Trees = "NumberOfTrees";
    private const string Leaves = "NumberOfLeaves";
    private const string Rate = "LearningRate";

    /// <summary>The fewest trees held to while only the cheap default has been timed: what part of its time is not the trees' is not known yet, so the estimate is the most it can take.</summary>
    internal const int FewestTrees = 8;

    /// <summary>How much longer than the line through two timed trials the next one is allowed to take.</summary>
    internal const double Slack = 1.25;

    /// <summary>The most a learning rate is raised to make up for the trees left out.</summary>
    internal const double HighestRate = 0.3;

    /// <summary>A start with fewer trees than this times the last trial's is not worth its time.</summary>
    internal const double WorthGrowing = 1.5;

    /// <summary>What the trees of <paramref name="point"/> cost, in trees times the depth of a balanced one; null when it has none.</summary>
    internal static double? Work(SearchPoint point)
        => Has(point, Trees) && Has(point, Leaves) ? point.Int(Trees) * Depth(point) : null;

    /// <summary>
    /// <paramref name="start"/> as it is when it fits <paramref name="secondsLeft"/>, with fewer trees and a learning rate raised to match when it does not, or
    /// null when what fits is hardly larger than the last trial. <paramref name="timed"/> are the trainer's finished trials, in order.
    /// </summary>
    internal static SearchPoint? Within(SearchPoint start, IReadOnlyList<(SearchPoint Point, double Seconds)> timed, double secondsLeft)
    {
        if (Work(start) is not { } whole || timed.Count == 0 || Work(timed[0].Point) is not { } first || Work(timed[^1].Point) is not { } last)
            return start;

        var oneTimed = last <= first;
        var most = oneTimed
            ? last * secondsLeft / Math.Max(timed[^1].Seconds, 1e-6)
            : last + (secondsLeft / Slack - timed[^1].Seconds) / Math.Max((timed[^1].Seconds - timed[0].Seconds) / (last - first), 1e-9);
        if (whole <= most)
            return start;

        var trees = Math.Min(Math.Max((int)Math.Min(most / Depth(start), int.MaxValue), oneTimed ? FewestTrees : 0), start.Int(Trees));
        if (trees < WorthGrowing * timed[^1].Point.Int(Trees))
            return null;

        var held = start.With(Trees, trees);
        return Has(start, Rate) ? held.With(Rate, Math.Max(start[Rate], Math.Min(start[Rate] * start.Int(Trees) / trees, HighestRate))) : held;
    }

    private static double Depth(SearchPoint point) => Math.Log2(Math.Max(point.Int(Leaves), 2));

    private static bool Has(SearchPoint point, string name) => point.Space.Dimensions.Any(d => d.Name == name);
}
