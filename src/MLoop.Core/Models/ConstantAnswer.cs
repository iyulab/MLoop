namespace MLoop.Core.Models;

/// <summary>
/// What an answer that reads no feature scores on the rows a run was tested on: it is taken from the rows trained on, so it knows no more of
/// the test rows than the model does. A score reads against it — an error of 12 is small or large only beside what the mean would have made.
/// </summary>
/// <param name="Answer">What every row is answered with: <see cref="Mean"/> or <see cref="Median"/> of the label, its <see cref="Latest"/> level, <see cref="MostCommonClass"/>, or <see cref="ClassShares"/>.</param>
/// <param name="Value">The number answered, for a regression.</param>
/// <param name="Metrics">Its metrics on the test rows, by the names the model's have. One that is undefined is left out, never replaced.</param>
public sealed record ConstantAnswer(
    string Answer,
    [property: System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)] double? Value,
    IReadOnlyDictionary<string, double> Metrics)
{
    /// <summary>The mean of the training rows' label.</summary>
    public const string Mean = "mean";

    /// <summary>The median of the training rows' label, which an absolute error favours where the label is skewed.</summary>
    public const string Median = "median";

    /// <summary>
    /// The mean label of the training rows of the latest time, in a run split by time: where the label drifts, the mean of all of them lies behind it,
    /// and a model can be better than that and still worse than answering that nothing will change.
    /// </summary>
    public const string Latest = "latest";

    /// <summary>The class most training rows have.</summary>
    public const string MostCommonClass = "most_common_class";

    /// <summary>Each class with the share of the training rows it has, as a probability.</summary>
    public const string ClassShares = "class_shares";

    /// <summary>The answer in words, as a sentence about the test rows names it.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public string Described => Answer switch
    {
        Mean => "the training rows' mean",
        Median => "the training rows' median",
        Latest => "the mean of the latest rows trained on",
        MostCommonClass => "the training rows' most common class",
        ClassShares => "the training rows' class shares",
        _ => Answer,
    };
}
