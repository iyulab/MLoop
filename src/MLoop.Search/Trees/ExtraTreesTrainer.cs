using Microsoft.ML;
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

    /// <inheritdoc/>
    public ITransformer Fit(IDataView input)
    {
        ArgumentNullException.ThrowIfNull(input);
        var rows = RowModelSteps.Read(input, columns, "forest of extra trees", MostFeatures);
        return RowModelSteps.Of(context, input, rows.Width,
            ExtraTreesForest.Train(rows.X, rows.Width, rows.Y, rows.Weights, options, MLoop.Search.Validation.FitCancellation.TokenOf(context)));
    }

    /// <inheritdoc/>
    public SchemaShape GetOutputSchema(SchemaShape inputSchema) => context.Transforms.CopyColumns("Score", columns.Label).GetOutputSchema(inputSchema);
}
