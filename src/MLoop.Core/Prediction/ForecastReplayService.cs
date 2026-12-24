using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;
using MLoop.Core.Detection;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Core.Training;

namespace MLoop.Core.Prediction;

/// <summary>
/// single source for replaying an SSA forecasting model's training series and extracting its
/// horizon forecast — shared by the CLI (<c>mloop predict</c>/<c>--json</c>) and the API
/// (<c>POST /predict</c>) so the two surfaces can never drift on how the forecast is computed
///. SSA forecasting is stateful (it forecasts a fixed horizon
/// ahead of its training series), so — unlike every other task — a row-based <c>Transform</c> extracts
/// nothing; this class replays the original training series read from the experiment's config
/// (<c>dataFile</c>) and reads the model's native forecast/confidence-band columns instead.
/// </summary>
public static class ForecastReplayService
{
    /// <summary>
    /// Runs the stateful SSA forecast: loads the model, replays the original training series
    /// (resolved from the experiment config), and extracts the horizon forecast with its native
    /// confidence bounds. Pure computation shared by the CSV, --json, and serve presenters —
    /// returns either the forecast or an actionable error message, never both.
    /// </summary>
    /// <param name="mlContext">Context used to load the model and replay the training series.</param>
    /// <param name="modelPath">Path to the saved SSA model (<c>model.zip</c>).</param>
    /// <param name="experimentId">
    /// The staging experiment id whose <c>config.json</c> carries the original <c>dataFile</c>/
    /// <c>labelColumn</c>; <c>null</c> resolves the config sitting next to <paramref name="modelPath"/>
    /// instead (e.g. a promoted model's own <c>production/config.json</c>).
    /// </param>
    /// <param name="warn">What to say beside the forecast (a production model changed after its promotion — <see cref="Models.ScoringModel"/>).</param>
    /// <param name="requestedHorizon">
    /// Optional horizon override (<c>POST /predict</c> body <c>{"horizon":N}</c>). The saved
    /// SSA model's horizon is fixed at train time (<c>variableHorizon</c> is not enabled), so a
    /// mismatched override cannot be honored — it fails fast with an actionable error naming the
    /// trained horizon rather than silently ignoring the request or truncating/padding the result.
    /// <c>null</c> (the field omitted from the request body) always uses the trained horizon.
    /// </param>
    public static async Task<(ForecastOutput? Forecast, string? Error)> ComputeForecastAsync(
        MLContext mlContext, string modelPath, string? experimentId, Action<string> warn, int? requestedHorizon = null)
    {
        // SSA model needs data with the correct value column to transform.
        // The record the model was trained under says which file and column: it is found from the model file itself
        // (the experiment's own folder, or the one a production slot points at) — the folder two levels above a
        // candidate's model.zip is `staging`, and building the record's path from there looked for it in
        // `staging/staging/<id>`, so a candidate could not be forecast with at all.
        // The model and the record are read as one: a promotion between the two would replay one experiment's series through
        // another's model (ProductionSlot.ReadWholeAsync). What the load has to say is said once, for the read that counts.
        var said = new List<string>();
        var (model, modelSchema, record) = await ProductionSlot.ReadWholeAsync(modelPath, async () =>
        {
            said.Clear();
            var loaded = Models.ScoringModel.Load(mlContext, modelPath, said.Add, out var schema);
            return (loaded, schema, await ExperimentRecordLocation.FindAsync(modelPath).ConfigureAwait(false));
        }).ConfigureAwait(false);
        said.ForEach(warn);
        var modelBaseDir = Path.GetDirectoryName(Path.GetDirectoryName(modelPath))!; // models/default/
        var configPath = record is not null
            ? Path.Combine(record.Directory, ExperimentLayout.ConfigFileName)
            : experimentId != null
                ? Path.Combine(modelBaseDir, ExperimentLayout.StagingDirectory, experimentId, ExperimentLayout.ConfigFileName)
                : Path.Combine(Path.GetDirectoryName(modelPath)!, ExperimentLayout.ConfigFileName);
        string? trainDataPath = null;
        string? valueColName = null;

        if (File.Exists(configPath))
        {
            var configJson = await File.ReadAllTextAsync(configPath).ConfigureAwait(false);
            var configDoc = System.Text.Json.JsonDocument.Parse(configJson);
            trainDataPath = configDoc.RootElement.TryGetProperty("dataFile", out var df) ? df.GetString() : null;
            // Recorded from the project's root, which holds the models folder this record is in.
            var models = new DirectoryInfo(Path.GetDirectoryName(Path.GetFullPath(configPath))!);
            while (models is not null && models.Name != ExperimentLayout.ModelsDirectory)
                models = models.Parent;
            if (trainDataPath is { Length: > 0 } && models?.Parent is { } root)
                trainDataPath = ProjectPaths.Resolve(trainDataPath, root.FullName);
            valueColName = configDoc.RootElement.TryGetProperty("labelColumn", out var lc) ? lc.GetString() : null;
        }

        // The series the model was trained on is kept beside it; a model trained before it was keeps the file the config names.
        // A slot promoted before the series was copied on promote has it only in the experiment's folder.
        var kept = new[] { Path.GetDirectoryName(modelPath), record?.ExperimentDirectory }
            .OfType<string>().Select(folder => Path.Combine(folder, ExperimentLayout.SeriesFileName)).FirstOrDefault(File.Exists);
        if (kept is not null)
        {
            trainDataPath = kept;
            valueColName = File.ReadLines(kept).FirstOrDefault()?.TrimStart('\uFEFF').Trim() is { Length: > 0 } keptName ? keptName : valueColName;
        }

        if (string.IsNullOrEmpty(valueColName))
        {
            // Fallback: find from model schema
            // a model saved without its input schema (the trainer saves none) has no columns to name
            valueColName = modelSchema?
                .Where(c => !c.IsHidden && c.Type == NumberDataViewType.Single)
                .Select(c => c.Name)
                .FirstOrDefault(n => n != ForecastOutput.ForecastColumnName
                                  && n != ForecastOutput.LowerBoundColumnName
                                  && n != ForecastOutput.UpperBoundColumnName)
                ?? "Value";
        }

        if (string.IsNullOrEmpty(trainDataPath) || !File.Exists(trainDataPath))
        {
            return (null, "Original training data not found for forecasting predict. " +
                          "Forecasting models need the training data to generate forecasts.");
        }

        // Load training data with just the value column — find its index in the CSV header first.
        var headerLine = File.ReadLines(trainDataPath, System.Text.Encoding.UTF8).First();
        var headers = CsvFieldParser.ParseFields(headerLine);
        var colIdx = Array.FindIndex(headers, h => h.Equals(valueColName, StringComparison.OrdinalIgnoreCase));
        if (colIdx < 0) colIdx = headers.Length - 1; // fallback to last column

        var columnOptions = new TextLoader.Options
        {
            Columns = [new TextLoader.Column(valueColName, DataKind.Single, colIdx)],
            HasHeader = true,
            Separators = [','],
            AllowQuoting = true,
            MissingRealsAsNaNs = true,
        };

        var textLoader = mlContext.Data.CreateTextLoader(columnOptions);
        // a series is replayed with its gaps where training saw them (a blank line of a one-column file is skipped by the loader)
        var trainData = textLoader.Load(ColumnLayoutInference.WithGapsMarked(trainDataPath));
        try
        {
            MissingNumbers.RefuseGapsInSeries(trainData, valueColName);
        }
        catch (InvalidOperationException gap)
        {
            // the file the model was trained on has changed under it: a replay over a gap would answer NaN
            return (null, gap.Message);
        }


        // SSA replay runs the FFT native; without it this is where forecasting predict fails.
        var predictions = TimeSeriesNativeSupport.Guard(() => model.Transform(trainData));
        var forecastCol = predictions.Schema.GetColumnOrNull(ForecastOutput.ForecastColumnName);
        var lowerCol = predictions.Schema.GetColumnOrNull(ForecastOutput.LowerBoundColumnName);
        var upperCol = predictions.Schema.GetColumnOrNull(ForecastOutput.UpperBoundColumnName);

        if (!forecastCol.HasValue)
        {
            return (null, $"Model does not produce {ForecastOutput.ForecastColumnName} column.");
        }

        // The transform above is lazy, so the FFT actually runs while this cursor is read — the
        // guard has to span the read, not just the call that produced the view.
        var (forecastBuf, lowerBuf, upperBuf) = TimeSeriesNativeSupport.Guard(() =>
        {
            using var cursor = predictions.GetRowCursor(predictions.Schema);
            var forecastGetter = cursor.GetGetter<VBuffer<float>>(forecastCol.Value);
            var lowerGetter = lowerCol.HasValue ? cursor.GetGetter<VBuffer<float>>(lowerCol.Value) : null;
            var upperGetter = upperCol.HasValue ? cursor.GetGetter<VBuffer<float>>(upperCol.Value) : null;

            // The forecast of the series is the one made at its last row: the SSA forecast is a recurrence over the last
            // window of values read, so only the end of the replay can say what comes after the series. The first row's
            // forecast looked ahead from the series' first point joined to whatever the saved state held.
            VBuffer<float> f = default, l = default, u = default;
            while (cursor.MoveNext())
            {
                forecastGetter(ref f);
                lowerGetter?.Invoke(ref l);
                upperGetter?.Invoke(ref u);
            }

            return (f, l, u);
        });

        var forecast = new ForecastOutput
        {
            ForecastedValues = forecastBuf.DenseValues().ToArray(),
            LowerBound = lowerBuf.DenseValues().ToArray(),
            UpperBound = upperBuf.DenseValues().ToArray(),
        };

        if (forecast.ForecastedValues.Length == 0)
        {
            return (null, "Forecast produced 0 values.");
        }

        // The band SSA gives is narrower than the error on points past the series; the width this model was fitted to is
        // beside it. A model trained before it, or on a series too short to fit one, keeps the native band.
        if (ForecastBandCalibration.ReadBeside(modelPath) is { } band)
            forecast = band.Apply(forecast);

        if (requestedHorizon.HasValue && requestedHorizon.Value != forecast.ForecastedValues.Length)
        {
            return (null,
                $"This model was trained with a fixed horizon of {forecast.ForecastedValues.Length} and does not " +
                $"support a different runtime horizon ({requestedHorizon.Value}). Omit 'horizon' to use the " +
                "trained default, or retrain the model with the desired horizon.");
        }

        return (forecast, null);
    }

    /// <summary>
    /// Maps a horizon forecast onto the shared structured-prediction row schema (the same
    /// PredictionRow the /predict API and tabular --json emit): Score = forecasted value,
    /// ScoreLowerBound/Upper = the band (SSA's, scaled by the model's fitted width when it has one), IntervalConfidence = the level it is fitted to.
    /// Row order is the step order — step = index + 1, matching the CSV output's Step column.
    /// </summary>
    public static List<PredictionRow> BuildForecastRows(ForecastOutput forecast)
    {
        var rows = new List<PredictionRow>(forecast.ForecastedValues.Length);
        for (int i = 0; i < forecast.ForecastedValues.Length; i++)
        {
            rows.Add(new PredictionRow
            {
                Score = forecast.ForecastedValues[i],
                ScoreLowerBound = i < forecast.LowerBound.Length ? forecast.LowerBound[i] : null,
                ScoreUpperBound = i < forecast.UpperBound.Length ? forecast.UpperBound[i] : null,
                IntervalConfidence = ForecastOutput.ConfidenceLevel,
            });
        }
        return rows;
    }
}
