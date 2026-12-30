using Microsoft.ML;
using MLoop.Search.Candidates;
using MLoop.Search.Validation;

namespace MLoop.Search.Networks;

/// <summary>Trains a <see cref="DenseNet"/> for a regression, as a step ML.NET can chain, save and load.</summary>
/// <remarks>
/// ML.NET has no network for a table. The net is part of the one model file (<see cref="RowModelSteps"/>); reading that back takes <see cref="Register"/>
/// first, because a custom mapping is found by its name.
/// </remarks>
public sealed class NetworkTrainer(MLContext context, TrainerColumns columns, NetworkOptions options) : IEstimator<ITransformer>
{
    /// <summary>The trainer's name in a search.</summary>
    public const string Name = "NeuralNetwork";

    /// <summary>The most features a net is trained on: past that its first layer alone is larger than what it can learn from in a trial.</summary>
    public const int MostFeatures = 2_000;

    /// <summary>Lets <paramref name="context"/> read back a model with a net in it.</summary>
    public static void Register(MLContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        context.ComponentCatalog.RegisterAssembly(typeof(NetworkTrainer).Assembly);
    }

    /// <inheritdoc/>
    public ITransformer Fit(IDataView input)
    {
        ArgumentNullException.ThrowIfNull(input);
        var rows = RowModelSteps.Read(input, columns, "network", MostFeatures);
        return RowModelSteps.Of(context, input, rows.Width, DenseNet.Train(rows.X, rows.Width, rows.Y, rows.Weights, options, FitCancellation.TokenOf(context)));
    }

    /// <inheritdoc/>
    public SchemaShape GetOutputSchema(SchemaShape inputSchema) => context.Transforms.CopyColumns("Score", columns.Label).GetOutputSchema(inputSchema);
}
