using System.Globalization;
using System.Text.Json.Serialization;
using Microsoft.ML;
using MLoop.Core.Metrics;
using MLoop.Core.Models;

namespace MLoop.Core.Evaluation;

/// <summary>Whether a model or the rule used today answers the same rows better. Serialized by name.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<PresentRuleVerdict>))]
public enum PresentRuleVerdict
{
    /// <summary>The interval of the difference holds zero: these rows do not tell the two apart.</summary>
    Indistinguishable = 0,

    /// <summary>The model's loss is clearly lower.</summary>
    ModelBetter = 1,

    /// <summary>The rule's loss is clearly lower.</summary>
    RuleBetter = 2,

    /// <summary>The two could not be compared; <see cref="PresentRuleComparison.NotCompared"/> says why.</summary>
    NotCompared = 3,
}

/// <summary>
/// The model against the way the answer is decided today (<see cref="PresentRule"/>), row by row on the rows held out of its training
/// (<see cref="PairedComparison"/>). A project that declares its rule wants a model only where it is clearly better: the quality gate holds back one that is not.
/// </summary>
/// <param name="Rule">The rule, as declared.</param>
/// <param name="Verdict">Which of the two is better.</param>
/// <param name="Measure">What a row's loss is: <c>error_rate</c>, or <c>squared_error</c> for a regression (<c>absolute_error</c> for one optimized for <c>mae</c>).</param>
/// <param name="Rows">The held-out rows both answer.</param>
/// <param name="Model">The model's mean loss there.</param>
/// <param name="Present">The rule's mean loss there.</param>
/// <param name="Difference">Model − rule; negative favours the model.</param>
/// <param name="Low">Lower end of the difference's 95% interval.</param>
/// <param name="High">Upper end of it.</param>
/// <param name="NotCompared">Why there is no comparison.</param>
public sealed record PresentRuleComparison(
    string Rule,
    PresentRuleVerdict Verdict,
    string? Measure = null,
    int? Rows = null,
    double? Model = null,
    double? Present = null,
    double? Difference = null,
    double? Low = null,
    double? High = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? NotCompared = null)
{
    /// <summary>Scores <paramref name="rule"/> on the rows of <paramref name="scored"/>, which hold the model's answers, and compares the two.</summary>
    /// <param name="rule">The rule, as declared.</param>
    /// <param name="scored">The held-out rows as the saved model answers them.</param>
    /// <param name="task">The model's task.</param>
    /// <param name="labelColumn">The label.</param>
    /// <param name="weightColumn">The column the run weighted its rows by.</param>
    /// <param name="file">The file the scored rows were read from.</param>
    /// <param name="metric">The metric the run chose its model by, which decides a regression's loss.</param>
    public static PresentRuleComparison Of(string rule, IDataView scored, string task, string labelColumn, string? weightColumn, ScoredFile file, string? metric = null)
    {
        ArgumentNullException.ThrowIfNull(scored);
        ArgumentNullException.ThrowIfNull(file);
        if (!PresentRule.TryParse(rule, task, out var present, out var problem))
            return None(rule, problem);
        var columns = new Data.CsvHelperImpl().ReadHeadersAsync(file.Path()).GetAwaiter().GetResult();
        if (present.Problem(columns) is { } missing)
            return None(rule, missing);
        if (PairedComparison.MeasureOf(task, metric) is not { } measure || PairedComparison.RowLosses(scored, task, labelColumn, metric) is not { } model
            || CustomMetricInputs.Of(scored, task, labelColumn) is not { } inputs || inputs.Scanned != model.Length)
            return None(rule, "the model's answers could not be read row by row");

        var read = file.For(inputs, labelColumn);
        var cells = present.Reads(columns).ToDictionary(c => c, c => read(c), StringComparer.Ordinal);
        var rows = Enumerable.Range(0, inputs.Rows.Count)
            .Select(i => cells.ToDictionary(c => c.Key, c => c.Value[i], StringComparer.Ordinal)).ToList();
        var answered = present.Losses(rows, read(labelColumn));
        var losses = Enumerable.Repeat(double.NaN, model.Length).ToArray();
        for (var i = 0; i < answered.Length; i++)
            losses[inputs.Rows[i]] = measure == PairedComparison.AbsoluteError ? Math.Sqrt(answered[i]) : answered[i];

        var weights = string.IsNullOrEmpty(weightColumn) ? null : Data.RowWeights.Read(scored, weightColumn);
        var paired = PairedComparison.Compare(measure, model, losses, weights);
        return paired.Rows == 0
            ? None(rule, "no held-out row has an answer of both: the cells the rule reads are empty or not numbers")
            : new PresentRuleComparison(rule, paired.Verdict switch
            {
                PairedVerdict.CandidateBetter => PresentRuleVerdict.ModelBetter,
                PairedVerdict.BaselineBetter => PresentRuleVerdict.RuleBetter,
                _ => PresentRuleVerdict.Indistinguishable,
            }, measure, paired.Rows, paired.Candidate, paired.Baseline, paired.Difference, paired.Low, paired.High);
    }

    /// <summary>A rule that was declared and could not be compared.</summary>
    public static PresentRuleComparison None(string rule, string reason) => new(rule, PresentRuleVerdict.NotCompared, NotCompared: reason);

    /// <summary>The comparison in a sentence.</summary>
    public string Describe()
    {
        if (Verdict == PresentRuleVerdict.NotCompared)
            return $"The model could not be compared with the present rule '{Rule}': {NotCompared}";
        var says = Verdict switch
        {
            PresentRuleVerdict.ModelBetter => "The model is clearly better than the present rule",
            PresentRuleVerdict.RuleBetter => "The present rule is clearly better than the model",
            _ => "The model is not clearly better than the present rule",
        };
        return string.Create(CultureInfo.InvariantCulture,
            $"{says} '{Rule}' on the {Rows} rows held out: {Measure} {Model:0.0000} vs {Present:0.0000}, difference {Difference:+0.0000;-0.0000;0.0000} (95% interval {Low:+0.0000;-0.0000;0.0000} to {High:+0.0000;-0.0000;0.0000})");
    }

    /// <summary>Why the quality gate holds the model back, or <c>null</c> when it is clearly better than the rule.</summary>
    public string? Refusal()
    {
        if (Verdict == PresentRuleVerdict.ModelBetter)
            return null;
        var text = Describe();
        return char.ToLowerInvariant(text[0]) + text[1..];
    }
}
