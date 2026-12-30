using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Validation;

namespace MLoop.Search.Candidates;

/// <summary>
/// Fits a regression trainer twice: as it is, then with each row weighted by one over its absolute residual, so that the squared error the
/// trainer minimizes adds up to about the absolute error. One step of iteratively reweighted least squares.
/// </summary>
/// <remarks>
/// ML.NET's regression trainers minimize the squared error whatever metric a search ranks by (LightGBM's objective is set by the library), so
/// a few rows with labels far from the rest decide the fit of a model asked for the smallest mean absolute error.
/// </remarks>
internal sealed class AbsoluteErrorFit(Func<TrainerColumns, IEstimator<ITransformer>> trainer, TrainerColumns columns) : IEstimator<ITransformer>
{
    internal const string WeightColumn = "__MLoopResidualWeight";

    public ITransformer Fit(IDataView input)
    {
        var first = Trainer(input, columns).Fit(input);
        var weights = Weights(first.Transform(input));
        return Trainer(input, columns with { Weight = WeightColumn }).Fit(new PositionValueView(input, WeightColumn, row => weights[row]));
    }

    public SchemaShape GetOutputSchema(SchemaShape inputSchema) => trainer(columns).GetOutputSchema(inputSchema);

    // Made here, where the step that keeps features in memory (FeaturesInMemory) cannot turn off what is slow on many of them.
    private IEstimator<ITransformer> Trainer(IDataView input, TrainerColumns read)
    {
        var made = trainer(read);
        if (input.Schema[columns.Features].Type is VectorDataViewType { Size: >= LightGbmBundling.WideFrom })
            LightGbmBundling.TurnOff(made);
        return made;
    }

    private float[] Weights(IDataView scored)
    {
        var residuals = scored.GetColumn<float>(columns.Label).Zip(scored.GetColumn<float>("Score"), (y, score) => Math.Abs((double)y - score)).ToArray();
        var own = columns.Weight is { } weight ? scored.GetColumn<float>(weight).ToArray() : null;
        return OneOverResidual(residuals, own);
    }

    /// <summary>
    /// Each row's weight: one over its residual, a residual under the median one counting as the median. The half of the rows answered best
    /// weigh alike, so a row the first fit happens to answer exactly does not outweigh the others - which it does where the fit has learned its
    /// rows by heart (measured on eleven public tables, where lower floors raised the error more often). Times its <paramref name="own"/> when the
    /// rows have one. Scaled to the mean the rows had, so that a trainer's settings that read the summed weight of a leaf keep their meaning.
    /// A row without a finite residual keeps its own.
    /// </summary>
    internal static float[] OneOverResidual(IReadOnlyList<double> residuals, IReadOnlyList<float>? own)
    {
        float Own(int row) => own is null ? 1 : own[row];
        var finite = residuals.Where(double.IsFinite).Order().ToArray();
        var floor = finite.Length == 0 ? 0 : finite[finite.Length / 2];
        if (!(floor > 0))
            return [.. residuals.Select((_, row) => Own(row))];     // half the rows are answered exactly
        var raw = residuals.Select((r, row) => double.IsFinite(r) ? Own(row) / Math.Max(r, floor) : double.NaN).ToArray();
        var scale = raw.Select((w, row) => (w, own: Own(row))).Where(x => double.IsFinite(x.w)).Aggregate((w: 0.0, own: 0.0), (sum, x) => (sum.w + x.w, sum.own + x.own));
        return [.. raw.Select((w, row) => double.IsFinite(w) && scale.w > 0 ? (float)(w * scale.own / scale.w) : Own(row))];
    }
}
