using System.Globalization;
using System.Text.RegularExpressions;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLoop.Core.Training;

/// <summary>What an <see cref="EnsembleChain"/> blends: a binary classifier's probability, a multiclass one's probabilities or a regression's value.</summary>
public enum EnsembleKind
{
    /// <summary>A binary classifier — the blend is the weighted mean of the members' <c>Probability</c>.</summary>
    Binary,

    /// <summary>A regression — the blend is the weighted mean of the members' <c>Score</c>.</summary>
    Regression,

    /// <summary>A multiclass classifier — the blend is the normalized weighted geometric mean of the members' class probabilities (<c>Score</c>).</summary>
    Multiclass,
}

/// <summary>The fit of a blend was stopped between members because the caller's time was up.</summary>
public sealed class EnsembleOverBudgetException(int fitted, int total)
    : Exception($"the time budget ran out after fitting {fitted} of the {total} members")
{
    /// <summary>How many members were fitted.</summary>
    public int Fitted { get; } = fitted;
}

/// <summary>One member of a blend: how to build its pipeline and how often the blend counts it.</summary>
/// <param name="Pipeline">Builds the member's whole pipeline (featurizer and trainer) in a context.</param>
/// <param name="Count">How many times the forward selection added the member — its weight is this over the sum of all counts.</param>
/// <param name="AnswersAnExponential">
/// Whether the member answers the exponential of a weighted sum (a Poisson regression): on a row a little outside the training rows that can be any
/// number at all, so a blend holds it near the labels. A tree never leaves them, and a linear member is right to go past them.
/// </param>
/// <param name="Fitted">The pipeline fitted on the training rows already, by the search that chose it; null to fit it here.</param>
public sealed record EnsembleMember(Func<MLContext, IEstimator<ITransformer>> Pipeline, int Count, bool AnswersAnExponential = false, ITransformer? Fitted = null);

/// <summary>
/// Fits the members of a blend (<c>ForwardSelection</c>'s counts) and joins them in <em>one</em> transformer chain that
/// saves as one <c>model.zip</c> and answers with the weighted mean: members and their answers in turn
/// (<c>CopyColumns</c> keeps each member's answer under its own name), then one <c>Expression</c> over them that writes the
/// answer under the names every scoring path reads (<c>Probability</c> · <c>PredictedLabel</c> · <c>Score</c> — the log-odds
/// of the probability — for a binary classifier, <c>Score</c> for a regression). Public API only — no format of ML.NET's own is relied on.
/// </summary>
/// <remarks>
/// <c>Expression</c> reads one vector at most, so the class probabilities of a multiclass blend are joined by <see cref="MulticlassHead"/>.
/// Each member is fitted on the raw training rows and reads the raw columns when the chain scores: the chain keeps the table's
/// columns under other names ahead of the first member and puts them back under their own after every member. A step that
/// rewrites a column in place (a normalization, a one-hot or text featurization under the column's own name) would otherwise
/// leave the next member a vector where it was fitted on a string. <c>Expression</c> has no ONNX
/// form, so an export writes that arithmetic itself (<see cref="MLoop.Core.Export.OnnxExport"/>). The weights go in as integer counts over their sum, and
/// a range as decimals of no culture's, so none can change it.
/// </remarks>
public static class EnsembleChain
{
    private const string RawPrefix = "RawColumn_";

    /// <summary>What the columns that hold the members' answers are named by, ahead of the member's number.</summary>
    internal const string MemberPrefix = "Member";

    /// <summary>How far a probability is held off 0 and 1 for its log-odds.</summary>
    internal const float ProbabilityEdge = 0.000001f;

    /// <summary>The most members one blend holds: <c>Expression</c> reads at most five columns, and 5 is as far as the blend was measured.</summary>
    public const int MaxMembers = 5;

    /// <summary>The probability at which a blend of probabilities answers the positive class — what a binary classifier answers at before a calibration.</summary>
    public const float DecisionPoint = 0.5f;

    /// <summary>
    /// Fits the members that count and returns the chain.
    /// </summary>
    /// <param name="mlContext">The context the members are fitted in.</param>
    /// <param name="members">The members; one whose <see cref="EnsembleMember.Count"/> is 0 is left out.</param>
    /// <param name="train">The training partition every member is fitted on.</param>
    /// <param name="kind">What the blend is of.</param>
    /// <param name="label">
    /// The label column. Needed for <see cref="EnsembleKind.Multiclass"/>, whose members turn it into the key the classes are numbered by.
    /// With a regression's (a <c>Single</c>) a member that <see cref="EnsembleMember.AnswersAnExponential"/> goes no further past the labels
    /// of <paramref name="train"/> than they are apart: its share of an astronomical number would be the blend's whole answer.
    /// Null: every member's answer is taken as it is.
    /// </param>
    /// <param name="giveUp">Asked after each member is fitted while there is another to fit; when it says so, the fit stops (<see cref="EnsembleOverBudgetException"/>) — the caller's time is up.</param>
    /// <exception cref="EnsembleOverBudgetException"><paramref name="giveUp"/> said so after a member was fitted.</exception>
    /// <exception cref="ArgumentException">No member counts, or more than <see cref="MaxMembers"/> do.</exception>
    public static TransformerChain<ITransformer> Fit(
        MLContext mlContext, IReadOnlyList<EnsembleMember> members, IDataView train, EnsembleKind kind, Func<bool>? giveUp = null, string? label = null)
    {
        ArgumentNullException.ThrowIfNull(mlContext);
        if (kind == EnsembleKind.Multiclass)
            ArgumentException.ThrowIfNullOrEmpty(label);
        ArgumentNullException.ThrowIfNull(members);
        ArgumentNullException.ThrowIfNull(train);
        var counted = members.Where(m => m.Count > 0).ToArray();
        if (counted.Length == 0)
            throw new ArgumentException("A blend needs at least one member that counts.", nameof(members));
        if (counted.Length > MaxMembers)
            throw new ArgumentException($"A blend holds at most {MaxMembers} members; {counted.Length} count.", nameof(members));

        var answer = kind == EnsembleKind.Binary ? "Probability" : "Score";
        var total = counted.Sum(m => m.Count);
        var steps = new List<ITransformer>();
        var names = new List<string>();
        var backups = new List<string>();
        IDataView Seen() => steps.Count == 0 ? train : new TransformerChain<ITransformer>(steps.ToArray()).Transform(train);
        void Add(IEstimator<ITransformer> step) => steps.Add(step.Fit(Seen()));
        for (var i = 0; i < counted.Length; i++)
        {
            // Every member reads the raw columns, as it was fitted on them. A step that rewrites a column under its own name (a
            // normalization, a one-hot or text featurization) leaves the next member a vector where it was fitted on a string, so
            // the columns this member rewrites are kept under other names ahead of it and put back under their own after it. A
            // member sees the raw columns either way, so it is fitted on the training rows themselves: fitted on the chain's output
            // every pass of its trainer would run the members before it again.
            var member = counted[i].Fitted ?? counted[i].Pipeline(mlContext).Fit(train);
            if (counted.Skip(i + 1).Any(m => m.Fitted is null) && giveUp?.Invoke() == true)
                throw new EnsembleOverBudgetException(i + 1, counted.Length);
            var rewritten = RewrittenColumns(train.Schema, member.GetOutputSchema(train.Schema));
            var kept = rewritten.Select(name => $"{RawPrefix}{i}_{name}").ToArray();
            for (var c = 0; c < rewritten.Length; c++)
                Add(mlContext.Transforms.CopyColumns(kept[c], rewritten[c]));
            steps.Add(member);
            var name = $"{MemberPrefix}{i}";
            names.Add(name);
            Add(kind == EnsembleKind.Multiclass
                ? mlContext.Transforms.Expression(name, MulticlassHead.ShareOfLog(counted[i].Count, total), answer)
                : mlContext.Transforms.CopyColumns(name, answer));
            // The label stays the key the last member made of it: what scores a multiclass model reads the true class as one.
            for (var c = 0; c < rewritten.Length; c++)
                if (rewritten[c] != label || i < counted.Length - 1)
                    Add(mlContext.Transforms.CopyColumns(rewritten[c], kept[c]));
            backups.AddRange(kept);
        }

        if (kind == EnsembleKind.Multiclass)
        {
            Add(mlContext.Transforms.Concatenate(MulticlassHead.Input, [.. names]));
            steps.Add(MulticlassHead.Fit(mlContext, Seen().Schema[label!], counted.Length));
            Add(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));
            Add(mlContext.Transforms.DropColumns([.. names, .. backups, MulticlassHead.Input]));
            return new TransformerChain<ITransformer>(steps.ToArray());
        }

        var counts = counted.Select(m => m.Count).ToArray();
        var withAnswers = new TransformerChain<ITransformer>(steps.ToArray()).Transform(train);
        var held = counted.Select(m => m.AnswersAnExponential).ToArray();
        var range = kind == EnsembleKind.Regression && label is not null && held.Contains(true) ? AnswerRange(train, label) : null;
        steps.Add(mlContext.Transforms.Expression(answer, WeightedMean(counts, range, held), [.. names]).Fit(withAnswers));
        if (kind == EnsembleKind.Binary)
        {
            var blended = new TransformerChain<ITransformer>(steps.ToArray()).Transform(train);
            steps.Add(mlContext.Transforms.Expression("PredictedLabel", $"(p) => p >= {DecisionPoint.ToString("R", CultureInfo.InvariantCulture)}", "Probability").Fit(blended));
            blended = new TransformerChain<ITransformer>(steps.ToArray()).Transform(train);
            steps.Add(mlContext.Transforms.Expression("Score", LogitLambda, "Probability").Fit(blended));
        }
        var finished = new TransformerChain<ITransformer>(steps.ToArray()).Transform(train);
        steps.Add(mlContext.Transforms.DropColumns([.. names, .. backups]).Fit(finished));
        return new TransformerChain<ITransformer>(steps.ToArray());
    }

    /// <summary>
    /// The log-odds of a probability — what a binary classifier's raw <c>Score</c> is for a logistic model, and zero where the
    /// probability is <see cref="DecisionPoint"/>. A probability of exactly 0 or 1 (a mean of members that all say so) is held
    /// off the edge so the score stays finite.
    /// </summary>
    internal const string LogitLambda = "(p) => log(max(p, 0.000001) / max(1 - p, 0.000001))";

    // The visible columns a step left under their own names but made new: the output holds the name once more than the input, the old
    // column hidden behind the new one. A later index alone says nothing - a column made new moves every column after it, the label and any
    // other the rows to answer need not have.
    private static string[] RewrittenColumns(DataViewSchema input, DataViewSchema output)
        => [.. input.Where(c => !c.IsHidden)
            .Where(c => output.Count(o => o.Name == c.Name) > input.Count(i => i.Name == c.Name))
            .Select(c => c.Name)];

    /// <summary>The log-odds of <paramref name="probability"/> as <see cref="LogitLambda"/> computes them, for rows built outside the chain.</summary>
    public static float LogOdds(float probability)
        => MathF.Log(Math.Max(probability, ProbabilityEdge) / Math.Max(1 - probability, ProbabilityEdge));

    // The labels' range, and as much again on either side; null when it is not a range of numbers.
    private static (float Low, float High)? AnswerRange(IDataView train, string labelColumn)
    {
        float low = float.PositiveInfinity, high = float.NegativeInfinity;
        foreach (var y in train.GetColumn<float>(labelColumn))
        {
            if (float.IsFinite(y))
                (low, high) = (Math.Min(low, y), Math.Max(high, y));
        }
        var (from, to) = (low - (high - low), high + (high - low));
        return low <= high && float.IsFinite(from) && float.IsFinite(to) ? (from, to) : null;
    }

    /// <summary>
    /// The lambda of a weighted mean over integer counts: <c>(a, b) =&gt; (2 * a + 3 * b) / 5</c>; with a range, the values
    /// <paramref name="held"/> marks are held inside it.
    /// </summary>
    public static string WeightedMean(IReadOnlyList<int> counts, (float Low, float High)? range = null, IReadOnlyList<bool>? held = null)
    {
        // Written out in full, whatever the culture: the expression does not read an exponent.
        static string Number(float value) => value.ToString("0.0###############", CultureInfo.InvariantCulture);
        string Value(int i) => range is { } r && held?[i] == true ? $"min(max(x{i}, {Number(r.Low)}), {Number(r.High)})" : $"x{i}";
        var args = string.Join(", ", counts.Select((_, i) => $"x{i}"));
        var sum = string.Join(" + ", counts.Select((c, i) => $"{c.ToString(CultureInfo.InvariantCulture)} * {Value(i)}"));
        return $"({args}) => ({sum}) / {counts.Sum().ToString(CultureInfo.InvariantCulture)}";
    }

    private const string NumberPattern = @"-?\d+(?:\.\d+)?";
    private const string TermPattern = $@"(?<count>\d+) \* (?:x\d|min\(max\(x\d, (?<low>{NumberPattern})\), (?<high>{NumberPattern})\))";

    /// <summary>What a lambda of <see cref="WeightedMean"/> looks like.</summary>
    internal const string WeightedMeanPattern = $@"\(x0(?:, x\d)*\) => \((?:{TermPattern})(?: \+ {TermPattern})*\) / (?<total>\d+)";

    /// <summary>The weight of each value in a lambda <see cref="WeightedMean"/> wrote, and the range it is held in; null for any other text.</summary>
    internal static IReadOnlyList<(float Weight, (float Low, float High)? Range)>? ReadWeightedMean(string lambda)
    {
        if (Regex.Match(lambda, $"^{WeightedMeanPattern}$") is not { Success: true } whole)
            return null;
        static float Number(Group group) => float.Parse(group.Value, CultureInfo.InvariantCulture);
        var total = Number(whole.Groups["total"]);
        var terms = Regex.Matches(lambda[lambda.IndexOf("=>", StringComparison.Ordinal)..], TermPattern)
            .Select(term => (Number(term.Groups["count"]) / total,
                term.Groups["low"].Success ? (Number(term.Groups["low"]), Number(term.Groups["high"])) : ((float, float)?)null))
            .ToArray();
        return total > 0 ? terms : null;
    }
}
