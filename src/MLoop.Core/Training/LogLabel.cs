using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLoop.Core.Training;

/// <summary>
/// A regression that learns the logarithm of its label (<c>label_transform: log</c>): the squared error the trainers reduce is then one of
/// ratios, so rows of 5 and of 5,000 count alike. The logarithm is a column beside the label that only the trainers read, and the model ends in
/// the step that undoes it - its <c>Score</c> is in the label's own unit wherever the model is read, and so are its errors and the
/// bounds of its intervals; only the widths those bounds are made of are stored as logarithms (<see cref="Prediction.RegressionInterval.Ratio"/>).
/// </summary>
public static class LogLabel
{
    /// <summary>The value of <c>label_transform</c> that asks for it.</summary>
    public const string Name = "log";

    /// <summary>The column the trainers learn.</summary>
    internal const string Column = "__LogLabel";

    // The largest exponent of a Single is 88.7: an answer far outside the rows learned from is a large number, not infinity.
    internal const string Undo = "(s) => exp(min(s, 88))";

    /// <summary><paramref name="data"/> with the logarithm of <paramref name="labelColumn"/> beside it.</summary>
    /// <exception cref="InvalidOperationException">A label is not above zero.</exception>
    internal static IDataView Add(MLContext mlContext, IDataView data, string labelColumn)
    {
        var label = data.Schema[labelColumn];
        using (var cursor = data.GetRowCursor([label]))
        {
            var get = cursor.GetGetter<float>(label);
            float y = 0;
            while (cursor.MoveNext())
            {
                get(ref y);
                if (!(y > 0))
                    throw new InvalidOperationException($"The label '{labelColumn}' holds {y}, which has no logarithm: label_transform: log needs every label above zero.");
            }
        }
        return mlContext.Transforms.Expression(Column, "(y) => log(y)", labelColumn).Fit(data).Transform(data);
    }

    /// <summary>The step after a trainer that puts its answer back in the label's unit.</summary>
    internal static IEstimator<ITransformer> Answer(MLContext mlContext) => mlContext.Transforms.Expression("Score", Undo, "Score");
}
