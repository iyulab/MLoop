using MLoop.Search.Validation;

namespace MLoop.Search.Ensemble;

/// <summary>A blend chosen from a search's retained trials: who is in it, how often each counts, and what it answered out of fold.</summary>
/// <param name="Members">The trials the blend counts, in the order they were retained (best first); every one counts at least once.</param>
/// <param name="Counts">How many times each member was added — the weights once divided by their sum.</param>
/// <param name="Score">The metric of the blend on the out-of-fold answers.</param>
/// <param name="BestSingleScore">The metric of the best retained trial alone on the same answers — what the blend has to beat.</param>
/// <param name="OutOfFold">
/// The blend's own answer for every row: a probability for a binary classifier and a value for a regression, the weighted mean
/// of its members' out-of-fold answers; for a multiclass one every class's probability, row after row, the weighted geometric
/// mean of its members' (<see cref="EnsembleSelection.LogProbabilities"/>). What a calibration of the blend is fitted on.
/// </param>
/// <param name="Reference">One member's rows: the labels or targets and the weights every member's answers are lined up with.</param>
public sealed record EnsemblePlan(
    IReadOnlyList<RetainedTrial> Members,
    IReadOnlyList<int> Counts,
    double Score,
    double BestSingleScore,
    float[] OutOfFold,
    OutOfFoldScores Reference)
{
    /// <summary>The blend's own rows (<see cref="OutOfFoldScores.Blended"/>) — what its calibration is fitted on.</summary>
    public OutOfFoldScores Blended { get; } = OutOfFoldScores.Blended(Reference, OutOfFold);

    /// <summary>How many additions were kept — the sum of <see cref="Counts"/>.</summary>
    public int Steps => Counts.Sum();
}

/// <summary>
/// Chooses a blend from the trials a search retained (<see cref="SearchRequest.KeepTopOutOfFold"/>): forward selection
/// (<see cref="ForwardSelection"/>) over their out-of-fold answers, then at most <see cref="DefaultMaxMembers"/> distinct
/// members — the number the blend was measured with. Pure: the metric is the caller's, so the host's own metric authority
/// (weights included) scores the blend as it scores a trial.
/// </summary>
public static class EnsembleSelection
{
    /// <summary>The most distinct members a blend holds.</summary>
    public const int DefaultMaxMembers = 5;

    /// <summary>
    /// Chooses the blend, or returns <see langword="null"/> when there is none to make: fewer than two trials whose answers
    /// can be blended, or a selection that ends on one member (the plain model is the answer then).
    /// </summary>
    /// <param name="retained">The retained trials, best first.</param>
    /// <param name="metric">Scores a blended answer for every row, given the rows' labels or targets and weights (the first argument).</param>
    /// <param name="higherIsBetter">Whether a larger metric is better.</param>
    /// <param name="maxMembers">The most distinct members.</param>
    /// <param name="steps">How many additions forward selection tries.</param>
    public static EnsemblePlan? Choose(
        IReadOnlyList<RetainedTrial> retained,
        Func<OutOfFoldScores, double[], double> metric,
        bool higherIsBetter,
        int maxMembers = DefaultMaxMembers,
        int steps = ForwardSelection.DefaultSteps)
    {
        ArgumentNullException.ThrowIfNull(retained);
        ArgumentNullException.ThrowIfNull(metric);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxMembers, 2);

        var eligible = Blendable(retained);
        if (eligible.Count < 2)
            return null;
        var reference = eligible[0].OutOfFold;
        var answers = eligible.Select(t => AnswerOf(t.OutOfFold)).ToArray();
        double Metric(double[] blended) => metric(reference, reference.IsMulticlass ? Normalized(blended, reference.Classes) : blended);

        var selection = ForwardSelection.Select(answers, Metric, higherIsBetter, steps);
        if (selection.Members > maxMembers)
        {
            // More members counted than a blend holds: keep the ones counted most (ties to the better trial) and select again among them.
            var keep = Enumerable.Range(0, eligible.Count)
                .Where(i => selection.Counts[i] > 0)
                .OrderByDescending(i => selection.Counts[i]).ThenBy(i => i)
                .Take(maxMembers).Order().ToArray();
            eligible = [.. keep.Select(i => eligible[i])];
            answers = [.. keep.Select(i => answers[i])];
            selection = ForwardSelection.Select(answers, Metric, higherIsBetter, steps);
        }
        if (selection.IsSingle)
            return null;

        var counted = Enumerable.Range(0, eligible.Count).Where(i => selection.Counts[i] > 0).ToArray();
        var blend = new float[answers[0].Length];
        foreach (var i in counted)
            for (var r = 0; r < blend.Length; r++)
                blend[r] += selection.Counts[i] * answers[i][r];
        for (var r = 0; r < blend.Length; r++)
            blend[r] /= selection.Steps;
        if (reference.IsMulticlass)
            blend = [.. Normalized([.. blend.Select(v => (double)v)], reference.Classes).Select(v => (float)v)];

        var bestSingle = higherIsBetter ? selection.SingleScores.Where(double.IsFinite).DefaultIfEmpty(double.NaN).Max()
            : selection.SingleScores.Where(double.IsFinite).DefaultIfEmpty(double.NaN).Min();
        return new EnsemblePlan(
            [.. counted.Select(i => eligible[i])], [.. counted.Select(i => selection.Counts[i])], selection.Score, bestSingle, blend, reference);
    }

    // The trials whose answers line up with the best one's: the same kind, the same rows in the same order, and an answer a
    // blend can average — a binary classifier's probability (a trainer with none is left out), a regression's value, the
    // probabilities of the same classes.
    private static List<RetainedTrial> Blendable(IReadOnlyList<RetainedTrial> retained)
    {
        var kept = new List<RetainedTrial>();
        foreach (var trial in retained)
        {
            var rows = trial.OutOfFold;
            if (rows.Count == 0 || (rows.IsMulticlass ? rows.Classes < 2 : !rows.IsRegression && rows.Probability is null))
                continue;
            if (kept.Count > 0 && !SameRows(kept[0].OutOfFold, rows))
                continue;
            kept.Add(trial);
        }
        return kept;
    }

    private static bool SameRows(OutOfFoldScores a, OutOfFoldScores b)
        => a.IsRegression == b.IsRegression && a.IsMulticlass == b.IsMulticlass && a.Count == b.Count && a.Classes == b.Classes
           && (a.IsMulticlass ? a.Class.SequenceEqual(b.Class)
               : a.IsRegression ? a.Target.SequenceEqual(b.Target) : a.Label.SequenceEqual(b.Label))
           && a.Weight.SequenceEqual(b.Weight);

    private static float[] AnswerOf(OutOfFoldScores rows)
        => rows.IsMulticlass ? [.. rows.ClassProbabilities.SelectMany(LogProbabilities)]
            : [.. rows.IsRegression ? rows.Score : rows.Probability!];

    /// <summary>The smallest probability a blend of class probabilities reads: a tree model can say exactly zero, and the logarithm of it would let one member rule a class out for all.</summary>
    public const double SmallestProbability = 1e-6;

    /// <summary>
    /// What a multiclass blend averages: the logarithm of each class's probability. The weighted mean of these, normalized, is the
    /// weighted geometric mean of the members. Measured on six tables with both calibrated, it beat the best single trial on five; the arithmetic mean did on four.
    /// </summary>
    public static IEnumerable<float> LogProbabilities(float[] probabilities)
        => probabilities.Select(p => (float)Math.Log(Math.Max(p, SmallestProbability)));

    // Rows of mean log-probabilities, each turned back into probabilities that sum to one.
    private static double[] Normalized(double[] logs, int classes)
    {
        var probabilities = new double[logs.Length];
        for (var start = 0; start < logs.Length; start += classes)
        {
            var top = double.NegativeInfinity;
            for (var i = start; i < start + classes; i++)
                top = Math.Max(top, logs[i]);
            var total = 0.0;
            for (var i = start; i < start + classes; i++)
                total += probabilities[i] = Math.Exp(logs[i] - top);
            for (var i = start; i < start + classes; i++)
                probabilities[i] /= total;
        }
        return probabilities;
    }
}
