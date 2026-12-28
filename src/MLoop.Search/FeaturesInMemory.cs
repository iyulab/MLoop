using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;

namespace MLoop.Search;

/// <summary>
/// A featurization and the trainer that reads it, with the features kept in memory between the two while the trainer is fitted.
/// </summary>
/// <remarks>
/// A fitted featurization is a view: every pass a trainer makes over its rows makes the features again. For numbers that is a copy; for text
/// it is splitting every document into words and characters, and an iterative trainer makes tens or hundreds of passes. The model is the one
/// the plain chain gives - the same steps in the same order, fitted on the same rows - and holds nothing of the copy.
/// </remarks>
internal sealed class FeaturesInMemory(
    MLContext context, IEstimator<ITransformer> featurizer, IEstimator<ITransformer> trainer, TrainerColumns columns, int rows) : IEstimator<ITransformer>
{
    /// <summary>Rows read to tell how many features a row holds.</summary>
    private const int RowsToMeasure = 200;

    public ITransformer Fit(IDataView input)
    {
        var features = featurizer.Fit(input);
        var made = features.Transform(input);
        if (made.Schema[columns.Features].Type is VectorDataViewType { Size: >= LightGbmBundling.WideFrom })
            LightGbmBundling.TurnOff(trainer);
        var fitted = trainer.Fit(Fits(made) ? RowCache.Of(context, Read(made)) : made);
        return new TransformerChain<ITransformer>([.. features is TransformerChain<ITransformer> steps ? steps : (IEnumerable<ITransformer>)[features], fitted]);
    }

    public SchemaShape GetOutputSchema(SchemaShape inputSchema) => trainer.GetOutputSchema(featurizer.GetOutputSchema(inputSchema));

    // Only what a trainer reads: the texts the features were made from would double the copy.
    private IDataView Read(IDataView made)
        => context.Transforms.SelectColumns([.. new[] { columns.Label, columns.Features, columns.Weight }.OfType<string>().Distinct(StringComparer.Ordinal)]).Fit(made).Transform(made);

    // A feature kept is its position and its value: two cells of the search's limit.
    private bool Fits(IDataView made)
    {
        var column = made.Schema[columns.Features];
        using var cursor = made.GetRowCursor([column]);
        var get = cursor.GetGetter<VBuffer<float>>(column);
        VBuffer<float> value = default;
        long held = 0, read = 0;
        for (; read < RowsToMeasure && cursor.MoveNext(); read++)
        {
            get(ref value);
            held += value.GetValues().Length;
        }
        return read == 0 || 2.0 * held / read * rows <= TrialRunner.CacheCellLimit;
    }
}
