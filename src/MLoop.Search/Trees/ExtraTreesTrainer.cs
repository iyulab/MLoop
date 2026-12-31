using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Networks;

namespace MLoop.Search.Trees;

/// <summary>Trains a forest of extra trees for a regression, which ML.NET has no trainer for, as a step it can chain, save and load.</summary>
/// <remarks>The forest travels as a network does: <see cref="RowModelSteps"/>.</remarks>
public sealed class ExtraTreesTrainer(MLContext context, TrainerColumns columns, ExtraTreesOptions options) : IEstimator<ITransformer>
{
    /// <summary>The trainer's name in a search.</summary>
    public const string Name = "ExtraTrees";

    /// <summary>The most features a forest is trained on, which it reads all of into memory.</summary>
    public const int MostFeatures = NetworkTrainer.MostFeatures;

    /// <summary>
    /// Trains the forest on a label of two classes: <c>Probability</c> is the mean share of the positive class in the leaves a row comes to, <c>Score</c> its log-odds.
    /// </summary>
    public static IEstimator<ITransformer> OfTwoClasses(MLContext context, TrainerColumns columns, ExtraTreesOptions options)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(columns);
        return new ExtraTreesTrainer(context, columns, options) { _logOdds = true }
            .Append(context.BinaryClassification.Calibrators.Platt(slope: -1, offset: 0))
            .Append(context.Transforms.Expression("PredictedLabel", "(p) => p >= 0.5", "Probability"));
    }

    private bool _logOdds;

    /// <inheritdoc/>
    public ITransformer Fit(IDataView input)
    {
        ArgumentNullException.ThrowIfNull(input);
        var rows = RowModelSteps.Read(input, columns, "forest of extra trees", MostFeatures);
        return RowModelSteps.Of(context, input, rows.Width,
            ExtraTreesForest.Train(rows.X, rows.Width, rows.Y, rows.Weights, options, MLoop.Search.Validation.FitCancellation.TokenOf(context), _logOdds));
    }

    /// <inheritdoc/>
    public SchemaShape GetOutputSchema(SchemaShape inputSchema) => context.Transforms.Conversion.ConvertType("Score", columns.Label, DataKind.Single).GetOutputSchema(inputSchema);
}
