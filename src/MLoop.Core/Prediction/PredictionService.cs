using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Runtime;
using MLoop.Core.Storage;
using MLoop.Core.Training;

namespace MLoop.Core.Prediction;

/// <summary>
/// Shared prediction engine used by both CLI and API.
/// Handles the full pipeline: categorical mapping → CSV → TextLoader → model.Transform → result extraction.
/// </summary>
public class PredictionService
{
    private readonly MLContext _mlContext;

    public PredictionService(MLContext? mlContext = null)
    {
        _mlContext = mlContext ?? new MLContext(seed: 42);
    }

    /// <summary>
    /// Runs prediction on in-memory row data using a saved ML.NET model file.
    /// Loads the model from disk on every call — use the <see cref="Predict(Dictionary{string, object}[], InputSchemaInfo, ITransformer, string, string?, RegressionInterval?, ITransformer?, CategoricalMapper.UnknownValueStrategy)"/>
    /// overload with a pre-loaded model for warm-path scenarios (e.g. API serve with model caching).
    /// </summary>
    public PredictionResult Predict(
        Dictionary<string, object>[] rows,
        InputSchemaInfo schema,
        string modelPath,
        string taskType,
        string? labelColumn = null,
        RegressionInterval? interval = null,
        CategoricalMapper.UnknownValueStrategy unknownStrategy = CategoricalMapper.UnknownValueStrategy.Auto)
    {
        RejectRowBasedForecasting(taskType);

        if (rows.Length == 0)
        {
            return new PredictionResult
            {
                TaskType = taskType,
                Rows = new List<PredictionRow>(),
                Warnings = new List<string> { "No input rows provided." }
            };
        }

        // Runtime ensured and decision threshold applied — the answer predict, serve and evaluate all give.
        var loadWarnings = new List<string>();
        var model = ScoringModel.Load(_mlContext, modelPath, loadWarnings.Add, taskType);

        // ② regression wave (heteroscedastic): the sibling σ-model for per-row band widths, when the
        // interval carries the normalized-conformal parameters and the file was promoted alongside.
        var residualModel = interval?.IsHeteroscedastic == true ? ScoringModel.LoadResidual(_mlContext, modelPath) : null;

        var result = Predict(rows, schema, model, taskType, labelColumn, interval, residualModel, unknownStrategy);
        if (loadWarnings.Count == 0)
            return result;
        // What the load said comes first: it is about the model every answer below came from.
        return new PredictionResult
        {
            TaskType = result.TaskType,
            Rows = result.Rows,
            Metadata = result.Metadata,
            Warnings = [.. loadWarnings, .. result.Warnings ?? []],
        };
    }

    /// <summary>
    /// Runs prediction using a pre-loaded <see cref="ITransformer"/>. Enables the caller to cache
    /// model instances across requests (e.g. mloop serve model cache).
    /// </summary>
    /// <remarks>
    /// <see cref="ITransformer.Transform"/> is thread-safe, and so is sharing one <see cref="MLContext"/>
    /// across concurrent calls here — <c>mloop serve</c> answers every request through a single registered
    /// context (as Microsoft's ASP.NET guidance does), checked by
    /// <c>Concurrent_predictions_answer_exactly_as_one_at_a_time</c>. A <c>PredictionEngine</c> is the
    /// thing that is not thread-safe, and this service does not use one.
    /// </remarks>
    public PredictionResult Predict(
        Dictionary<string, object>[] rows,
        InputSchemaInfo schema,
        ITransformer model,
        string taskType,
        string? labelColumn = null,
        RegressionInterval? interval = null,
        ITransformer? residualModel = null,
        CategoricalMapper.UnknownValueStrategy unknownStrategy = CategoricalMapper.UnknownValueStrategy.Auto)
    {
        ArgumentNullException.ThrowIfNull(model);

        RejectRowBasedForecasting(taskType);

        if (rows.Length == 0)
        {
            return new PredictionResult
            {
                TaskType = taskType,
                Rows = new List<PredictionRow>(),
                Warnings = new List<string> { "No input rows provided." }
            };
        }

        var warnings = new List<string>();

        // A row's fields are matched to the schema's columns ignoring case, everywhere below — the
        // overlap guard always did, the value lookup did not, so a camelCase JSON body (`x1` for `X1`)
        // passed the guard and then every one of its values was dropped and scored as missing. A name written
        // in another Unicode form (decomposed Hangul) is the same name: it takes the schema's spelling here.
        var schemaNames = SchemaNamesByText(schema);
        rows = Array.ConvertAll(rows, row => ByColumnName(row, schemaNames));

        // Rows of nothing are refused, not scored: no column of the model in any row, a row with none of them, a text model's row without its text.
        InputRowCheck.Require(rows, schema, taskType);

        // A column a row leaves out, or a value that is not a number, is read as missing and the model answers anyway:
        // say so, so the answer is not mistaken for one made from a complete row.
        warnings.AddRange(ServedRowAudit.Describe(rows, schema));

        MapCategoricalValues(rows, schema, warnings, unknownStrategy);

        bool needsDummyLabel = IsLabelRequiredForTransform(taskType);
        using var csvStream = CsvStreamBuilder.Build(rows, schema, injectDummyLabel: needsDummyLabel);
        var dataSource = new StreamDataSource(csvStream);

        var loaderOptions = BuildTextLoaderOptions(schema, taskType, labelColumn);
        var textLoader = _mlContext.Data.CreateTextLoader(loaderOptions);
        var dataView = textLoader.Load(dataSource);

        // The manual-pipeline tasks (anomaly/clustering/time-series-anomaly) train on data loaded as a
        // single "Features" vector, so their saved model expects a "Features" input column (D8). The CLI
        // predict path gets this for free from InferColumns, but here we load the schema's individual
        // named columns — so concatenate them into "Features" before Transform, or the model throws
        // "Could not find input column 'Features'". Tasks whose model featurizes named columns internally
        // (AutoML binary/multiclass/regression) are left untouched.
        var transformInput = EnsureFeaturesColumn(dataView, schema, taskType, labelColumn);
        transformInput = FoldYesNoColumns(transformInput, schema, labelColumn);

        IDataView predictions;
        try
        {
            predictions = model.Transform(transformInput);
        }
        catch (Exception ex) when (ex.Message.Contains("Schema mismatch") ||
                                   ex.Message.Contains("Vector<Single"))
        {
            throw new InvalidOperationException(
                $"Feature vector dimension mismatch during prediction. " +
                $"The prediction data's columns don't match the schema the model was trained on " +
                $"(a feature column may be missing, renamed, or have a different type). The saved model " +
                $"embeds its fitted featurizers, so this is a column-structure mismatch, not a text/value " +
                $"distribution issue. Ensure the prediction data has the same columns (names and types) as " +
                $"the training data. Original error: {ex.Message}", ex);
        }

        // ② regression wave (heteroscedastic): the σ-model reads the "Features" column the main model
        // just produced, so score it here (before RestoreOriginalLabels touches label columns) and
        // materialize the per-row σ in the same row order the result cursor will iterate. A failure
        // (e.g. a missing Features column) degrades gracefully to the constant-width band.
        IReadOnlyList<double>? perRowSigma = null;
        if (residualModel != null && interval?.IsHeteroscedastic == true)
        {
            try { perRowSigma = ComputeResidualSigma(residualModel, predictions); }
            catch (Exception ex)
            {
                // Graceful degradation, but not silent: the caller should know the
                // band fell back to constant width instead of assuming per-row σ was applied.
                perRowSigma = null;
                warnings.Add($"Residual σ-model scoring failed; using constant-width interval instead: {ex.Message}");
            }
        }

        predictions = RestoreOriginalLabels(predictions);

        PredictionResult result;
        try
        {
            result = ExtractResults(predictions, taskType, interval, perRowSigma,
                BinaryLabelVocabulary.Of(schema), NumericClassSpellings.Of(schema), InputRowCheck.RowsWithoutAKey(rows, schema, taskType));
        }
        catch (DegeneratePredictionException) when (UnusableNumber(rows, schema) is { } cause)
        {
            throw new UnusableInputValueException(cause);
        }

        // One answer for each row sent, in the order sent: a caller matches them by position, so another count is no answer to any row.
        if (result.Rows.Count != rows.Length)
            throw new InvalidOperationException(
                $"{rows.Length} row(s) were sent and the model's table held {result.Rows.Count}, so the answers cannot be matched to the rows. " +
                "This is a defect in MLoop, not in the request: please report it with the row that holds unusual characters.");

        if (NumberReadAsInfinite(rows, schema) is { } readAsInfinite)
            warnings.Add(readAsInfinite);

        // the rows a series detector had no window for are not "normal" rows; they say they were not judged
        if (Models.TaskTypes.Canonical(taskType) == "time-series-anomaly")
        {
            var (judged, notJudged) = TimeSeriesAnomalyWarmup.Mark(result.Rows);
            if (notJudged is not null)
            {
                warnings.Add(notJudged);
                result = new PredictionResult { TaskType = result.TaskType, Rows = judged, Metadata = result.Metadata, Warnings = result.Warnings };
            }
        }

        if (warnings.Count > 0)
        {
            result = new PredictionResult
            {
                TaskType = result.TaskType,
                Rows = result.Rows,
                Metadata = result.Metadata,
                Warnings = (result.Warnings ?? new List<string>()).Concat(warnings).ToList()
            };
        }

        return result;
    }

    /// <summary>
    /// Settles, in place, the categorical values a row holds that training never saw — one rule for a served row and a
    /// <c>--json</c> row alike, and a function of the row and the model alone (the file path's <c>auto</c> chose by the
    /// share of such values in the whole file, so a row's answer moved with its neighbours).
    /// </summary>
    /// <remarks>
    /// The default (<see cref="CategoricalMapper.UnknownValueStrategy.Auto"/> and <c>UseMissing</c>) reads an unseen value as
    /// missing — "none of the known categories" — and says so once per value, with how many rows held it: the row never
    /// said it was the most frequent category, and replacing it with that one states a fact nobody gave.
    /// <c>UseMostFrequent</c> replaces it, as the option asks; <c>Error</c> refuses the request and names the values.
    /// A value padded with white space is the value (a file's fields are trimmed when read), and the same text in another
    /// Unicode form is the value training saw.
    /// </remarks>
    public static void MapCategoricalValues(
        Dictionary<string, object>[] rows,
        InputSchemaInfo schema,
        List<string> warnings,
        CategoricalMapper.UnknownValueStrategy strategy = CategoricalMapper.UnknownValueStrategy.Auto)
    {
        var categoricalColumns = schema.Columns
            .Where(c => c.CategoricalValues != null && c.CategoricalValues.Count > 0)
            .ToList();

        if (categoricalColumns.Count == 0) return;

        var refused = new List<string>();
        foreach (var col in categoricalColumns)
        {
            var knownValues = new HashSet<string>(col.CategoricalValues!);
            var knownByNfc = CanonicalText.LookupByNfc(col.CategoricalValues!);
            var fallbackValue = col.CategoricalValues![0]; // Most frequent value
            var unseen = new Dictionary<string, int>(StringComparer.Ordinal);

            foreach (var row in rows)
            {
                if (!row.TryGetValue(col.Name, out var rawValue) || rawValue == null)
                    continue;

                // A file's fields are trimmed when read (training and `predict` both); a served row's value is the same cell and
                // is judged the same way — " 서울 " is 서울, not a value training never saw.
                var written = rawValue.ToString() ?? "";
                var strValue = written.Trim();
                if (strValue != written && knownValues.Contains(strValue))
                    row[col.Name] = strValue;
                if (string.IsNullOrEmpty(strValue) || knownValues.Contains(strValue))
                    continue;

                // The same text in another Unicode form (decomposed Hangul) is the value training saw, not a new one.
                if (CanonicalText.Resolve(knownValues, knownByNfc, strValue) is { } trained)
                {
                    row[col.Name] = trained;
                    continue;
                }

                unseen[strValue] = unseen.GetValueOrDefault(strValue) + 1;
                if (strategy == CategoricalMapper.UnknownValueStrategy.UseMostFrequent)
                    row[col.Name] = fallbackValue;
                else if (strategy != CategoricalMapper.UnknownValueStrategy.Error)
                    row[col.Name] = ""; // missing: no category is on
            }

            foreach (var (value, count) in unseen.OrderBy(u => u.Key, StringComparer.Ordinal))
            {
                var rowsText = count == 1 ? "1 row" : $"{count} rows";
                switch (strategy)
                {
                    case CategoricalMapper.UnknownValueStrategy.Error:
                        refused.Add($"'{col.Name}' = '{value}' ({rowsText})");
                        break;
                    case CategoricalMapper.UnknownValueStrategy.UseMostFrequent:
                        warnings.Add($"Column '{col.Name}': unseen value '{value}' in {rowsText} replaced with '{fallbackValue}'");
                        break;
                    default:
                        warnings.Add($"Column '{col.Name}': unseen value '{value}' in {rowsText} {ServedRowAudit.EmptyReadsAs(col, "missing")}");
                        break;
                }
            }
        }

        if (refused.Count > 0)
            throw new ArgumentException(
                $"Categorical values the model was not trained on: {string.Join("; ", refused)}. " +
                "Send a value it was trained on, or choose --unknown-strategy use-missing (read as missing) or use-most-frequent.");
    }

    /// <summary>
    /// Why no row has an answer when a number the model cannot compute with explains it - the first value of a number column beyond what
    /// the model's numbers hold (<see cref="float"/>), named by its row, its column and what was written - or <c>null</c>. Every way of
    /// asking says it in these words: <c>--json</c> and the server from the rows they were sent, <c>mloop predict</c> from the rows of its file.
    /// </summary>
    public static string? UnusableNumber(IEnumerable<Dictionary<string, object>> rows, InputSchemaInfo schema)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(schema);
        return NumberOutOfRange(rows, schema) is { } found
            ? $"Row {found.Row} holds a number the model cannot compute with in '{found.Column}' ({found.Value}), so there is no answer. Send a number between -3.4e38 and 3.4e38, or leave the value out."
            : null;
    }

    /// <summary>
    /// What to say beside answers when a number of the rows is beyond what the model's numbers hold: some models (a decision tree) answer a
    /// row whose number was read as infinite like any other, so the answer alone does not show it. <c>null</c> when every number fits.
    /// Said in these words by every way of asking, as <see cref="UnusableNumber"/> is.
    /// </summary>
    public static string? NumberReadAsInfinite(IEnumerable<Dictionary<string, object>> rows, InputSchemaInfo schema)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(schema);
        return NumberOutOfRange(rows, schema) is { } found
            ? $"Row {found.Row} holds a number beyond the model's range in '{found.Column}' ({found.Value}). It was read as infinite, and the row may have no answer. Send a number between -3.4e38 and 3.4e38, or leave the value out."
            : null;
    }

    /// <summary>The first value of a number column that is beyond what the model's numbers hold (<see cref="float"/>).</summary>
    private static (int Row, string Column, string Value)? NumberOutOfRange(IEnumerable<Dictionary<string, object>> rows, InputSchemaInfo schema)
    {
        var i = -1;
        foreach (var row in rows)
        {
            i++;
            foreach (var column in schema.Columns)
            {
                if (!row.TryGetValue(column.Name, out var value) || value is null)
                    continue;
                var text = Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture) ?? "";
                if (column.CategoricalValues is not { Count: > 0 }
                    && double.TryParse(text, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var number)
                    && !double.IsNaN(number) && !float.IsFinite((float)number))
                    return (i + 1, column.Name, text);
            }
        }
        return null;
    }

    /// <summary>
    /// Builds TextLoader.Options from the trained schema, handling task-specific label type requirements.
    /// </summary>
    public TextLoader.Options BuildTextLoaderOptions(
        InputSchemaInfo schema,
        string taskType,
        string? labelColumn)
    {
        var activeColumns = schema.Columns
            .Where(c => !c.Purpose.Equals("Exclude", StringComparison.OrdinalIgnoreCase))
            .ToList();

        var textColumns = new List<TextLoader.Column>();

        for (int i = 0; i < activeColumns.Count; i++)
        {
            var col = activeColumns[i];
            var dataKind = ResolveDataKind(col, taskType, labelColumn);

            textColumns.Add(new TextLoader.Column(col.Name, dataKind, i));
        }

        return new TextLoader.Options
        {
            Columns = textColumns.ToArray(),
            HasHeader = true,
            AllowQuoting = true,
            Separators = new[] { ',' },
            MissingRealsAsNaNs = true,
        };
    }

    /// <summary>
    /// Resolves the ML.NET DataKind for a column, applying task-specific label type rules.
    /// Use schema dataType, NOT InferColumns.
    /// Label type depends on task type.
    /// </summary>
    /// <summary>
    /// Throws when the input rows contain none of the trained schema's non-label input columns —
    /// with zero overlap every column is missing and the model returns a fabricated prediction with
    /// 200/no-warning (silent garbage-in-garbage-out). Partial overlap is legitimate (a column a row
    /// leaves out is read as missing) and stays untouched.
    /// </summary>
    /// <summary>
    /// Throws for forecasting models: the SSA forecaster is stateful (it forecasts a fixed horizon
    /// ahead of its training series), so a stateless per-row Transform extracts nothing — every
    /// output field comes back null while the response still reports success (silent no-op —
    /// the same silent-failure family as the zero-overlap guard). Fail fast with the working path
    /// instead of fabricating an all-null 200.
    /// </summary>
    private static void RejectRowBasedForecasting(string taskType)
    {
        if (Models.TaskTypes.Canonical(taskType) == Forecasting.PanelRows.Task)
        {
            throw new ArgumentException(
                "A model of many series answers the rows made from each series' history (PanelRows.ForecastRows), as the regression it was trained by: " +
                "ask it with 'mloop predict <history.csv>' or POST /predict, which make them.");
        }
        if (Models.TaskTypes.Canonical(taskType) == "forecasting")
        {
            throw new ArgumentException(
                "Forecasting models do not support row-based prediction: the SSA forecaster is stateful and " +
                "forecasts a fixed horizon ahead of its training series, so transforming posted rows yields no output. " +
                "Use 'mloop predict' (optionally with --json) to generate the horizon forecast with confidence bounds.");
        }
    }

    // Of fields that differ only in case, the one spelled as trained is the column; without it the last is, as a JSON object's last duplicate
    // key. A file is read by the same rule (HeaderSpelling).
    internal static Dictionary<string, string> SchemaNamesByText(InputSchemaInfo schema)
    {
        var byText = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var column in schema.Columns)
            byText.TryAdd(CanonicalText.Nfc(column.Name), column.Name);
        return byText;
    }

    internal static Dictionary<string, object> ByColumnName(Dictionary<string, object> row, IReadOnlyDictionary<string, string> schemaNames)
    {
        var byName = new Dictionary<string, object>(row.Count, StringComparer.OrdinalIgnoreCase);
        foreach (var (name, value) in row)
        {
            // White space around a name or a value is no part of it, as in a file (PlainCells); a model trained before that was so may have it in a name.
            // A line break inside a value is one space, as in a file's quoted cell (LineBreaks): written out as it came, the table the rows
            // become would hold one line per line of the value, and the row would be answered once for each.
            var trained = schemaNames.TryGetValue(CanonicalText.Nfc(name), out var schemaName)
                || schemaNames.TryGetValue(CanonicalText.Nfc(name.Trim()), out schemaName) ? schemaName : name;
            if (name == trained || !row.Keys.Contains(trained, StringComparer.Ordinal))
                byName[trained] = value is string text ? LineBreaks.AsRead(text) : value;
        }
        return byName;
    }

    private static DataKind ResolveDataKind(ColumnSchema col, string taskType, string? labelColumn)
    {
        bool isLabel = labelColumn != null &&
                       col.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase);

        if (isLabel)
            return LabelKinds.For(taskType, col.DataType);

        return SchemaDataTypes.FeatureLoadKind(col, fallback: DataKind.String);
    }

    /// <summary>
    /// For classification tasks, restores original label values from Key type using MapKeyToValue.
    /// </summary>
    internal IDataView RestoreOriginalLabels(IDataView predictions)
    {
        var predictedLabelCol = predictions.Schema.GetColumnOrNull("PredictedLabel");
        // Only classification keys carry a KeyValues mapping back to the original label strings.
        // Clustering's PredictedLabel is also a key (the cluster id 1..k) but has NO KeyValues
        // annotation — applying MapKeyToValue to it throws "Metadata KeyValues does not exist", which
        // broke `mloop predict` for clustering. Guard on the annotation actually being present.
        if (predictedLabelCol.HasValue && predictedLabelCol.Value.Type is KeyDataViewType
            && HasKeyValues(predictedLabelCol.Value))
        {
            var keyToValue = _mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel");
            predictions = keyToValue.Fit(predictions).Transform(predictions);
        }
        return predictions;
    }

    /// <summary>
    /// Whether a key-typed column carries a <c>KeyValues</c> annotation (the map from key id back to
    /// the original value). Classification's PredictedLabel has it; clustering's cluster-id key does
    /// not, so a MapKeyToValue caller must skip it for the latter (else ML.NET throws
    /// "Metadata KeyValues does not exist"). Shared by <see cref="RestoreOriginalLabels"/> and the
    /// CLI's PredictionEngine so the guard cannot drift between the two predict paths.
    /// </summary>
    public static bool HasKeyValues(DataViewSchema.Column column)
        => column.Annotations.Schema.GetColumnOrNull("KeyValues") is not null;

    /// <summary>
    /// Eagerly materializes all prediction rows from the IDataView using cursor iteration.
    /// </summary>
    internal static PredictionResult ExtractResults(IDataView predictions, string taskType, RegressionInterval? interval = null, IReadOnlyList<double>? perRowSigma = null, (string Negative, string Positive)? labelVocabulary = null, NumericClassSpellings? classSpellings = null, IReadOnlySet<int>? rowsWithoutAKey = null)
    {
        var rows = ExtractRows(predictions, taskType, interval, perRowSigma, labelVocabulary, classSpellings);

        RequireNonDegenerateOutput(rows, taskType, predictions, rowsWithoutAKey);
        var unseen = UnseenEntityWarning(predictions, rowsWithoutAKey);

        // Single authority for the normalized per-row confidence — computed once here so every consumer
        // of PredictionService (serve, CLI) gets the same value and none re-derives it (ConfidencePolicy).
        ApplyConfidence(rows, taskType, interval, MLoop.Core.Models.AnomalyScoring.ThresholdOf(predictions.Schema));

        return new PredictionResult
        {
            TaskType = taskType,
            Rows = rows,
            Warnings = unseen is null ? null : [unseen],
        };
    }

    /// <summary>
    /// Per-row normalized confidence ∈ [0,1] (or null) for an already-scored view, reusing the SAME
    /// materialization (<see cref="ExtractRows"/>) and rule authority (<see cref="ConfidencePolicy"/>)
    /// as <see cref="ExtractResults"/>. This is the seam the CLI CSV writer uses so its <c>Confidence</c>
    /// column carries exactly the value the <c>--json</c>/serve path would — without re-deriving the rule
    /// in ML.NET column space (the drift <see cref="ConfidencePolicy"/> exists to prevent). Unlike
    /// <see cref="ExtractResults"/> it deliberately skips <see cref="RequireNonDegenerateOutput"/>: it is a
    /// read-only enrichment over a view the caller has already chosen to serialize, so it must never turn a
    /// writable prediction into a throw. When the view already carries the conformal band columns
    /// (<c>ScoreLowerBound</c>/<c>ScoreUpperBound</c>), the regression confidence is derived from those
    /// actual per-row bounds, so it stays consistent with the band written to the CSV.
    /// </summary>
    /// <returns>One entry per input row, in the same order the view cursors.</returns>
    public static IReadOnlyList<double?> ComputeRowConfidences(IDataView predictions, string taskType, RegressionInterval? interval = null)
    {
        var rows = ExtractRows(predictions, taskType, interval);
        ApplyConfidence(rows, taskType, interval, MLoop.Core.Models.AnomalyScoring.ThresholdOf(predictions.Schema));
        return rows.Select(r => r.Confidence).ToList();
    }

    /// <summary>
    /// Runs the all-degenerate guard (<see cref="RequireNonDegenerateOutput"/>) over an already-scored
    /// view, using the SAME materialization (<see cref="ExtractRows"/>) as the structured result path.
    /// This is the seam the CLI CSV writer uses before <c>SaveAsText</c>: that path serializes the raw
    /// IDataView (never a <see cref="PredictionResult"/>), so without this call an all-NaN-scoring
    /// degenerate model wrote a CSV of literal '?' values with exit 0 — silent data pollution in the
    /// user's ledger, the same silent-failure family the guard exists to stop. Throws
    /// <see cref="InvalidOperationException"/> when EVERY row's defining output is null/non-finite;
    /// a partially-degenerate result passes through untouched.
    /// </summary>
    /// <param name="predictions">The scored view the answers are read from.</param>
    /// <param name="taskType">The model's task.</param>
    /// <param name="interval">The regression band, when the model has one.</param>
    /// <param name="scored">The whole scored view, when <paramref name="predictions"/> keeps only the answer columns: what it says about
    /// the rows (a user the model was not trained on) is read there.</param>
    /// <param name="keylessRows">The rows of the file without a user or an item, and the columns that lack a value. Asked for only when a
    /// row has no key the model knows: the view reads a value that was not given and one it has not seen as the same.</param>
    /// <returns>What to say beside the rows: the rows of a recommendation model without a user or an item, and the ones whose user or
    /// item it was not trained on.</returns>
    /// <remarks>A view does not say which written value a number came from; a caller with the rows names an unusable number itself
    /// (<see cref="UnusableNumber"/>).</remarks>
    public static IReadOnlyList<string> RequireNonDegenerateScoredView(IDataView predictions, string taskType, RegressionInterval? interval = null, IDataView? scored = null,
        Func<(IReadOnlySet<int> Rows, IReadOnlyList<string> Columns)>? keylessRows = null)
    {
        var view = scored ?? predictions;
        var (keyless, columns) = keylessRows is not null && UnseenEntities(view, null).Count > 0 ? keylessRows() : (new HashSet<int>(), []);
        RequireNonDegenerateOutput(ExtractRows(predictions, taskType, interval), taskType, view, keyless);

        var said = new List<string>();
        if (keyless.Count > 0)
        {
            int[] rows = [.. keyless.Order()];
            said.Add($"{Rows(rows)} {(rows.Length == 1 ? "has no answer: it has" : "have no answer: they have")} no value in " +
                $"{string.Join(" or ", columns.Select(c => $"'{c}'"))}. A recommendation model answers for a user and an item together.");
        }
        if (UnseenEntityWarning(view, keyless) is { } unseen)
            said.Add(unseen);
        return said;
    }

    // The key columns a recommendation model maps its user and item to (TrainingRunner's pipeline); a value it was not trained on
    // maps to key 0, the missing key, and matrix factorization scores it NaN.
    private static readonly (string Column, string Entity)[] RecommendationKeys = [("UserKey", "user"), ("ItemKey", "item")];

    /// <summary>
    /// The rows of a scored recommendation view whose user or item the model was not trained on, by row number (1-based), with what was
    /// not seen. Empty for any other view. <paramref name="rowsWithoutAKey"/> are left out: a value that was not given is the missing
    /// key too, and is not a value the model has not seen.
    /// </summary>
    private static List<(int Row, string Entity)> UnseenEntities(IDataView scored, IReadOnlySet<int>? rowsWithoutAKey)
    {
        var found = new List<(int, string)>();
        var keys = RecommendationKeys
            .Select(k => (k.Entity, Column: scored.Schema.GetColumnOrNull(k.Column)))
            .Where(k => k.Column is { Type: KeyDataViewType { RawType: var raw } } && raw == typeof(uint))
            .Select(k => (k.Entity, Column: k.Column!.Value))
            .ToList();
        if (keys.Count == 0)
            return found;
        using var cursor = scored.GetRowCursor(keys.Select(k => k.Column));
        var getters = keys.Select(k => (k.Entity, Get: cursor.GetGetter<uint>(k.Column))).ToList();
        var row = 0;
        while (cursor.MoveNext())
        {
            row++;
            if (rowsWithoutAKey?.Contains(row) == true)
                continue;
            foreach (var (entity, get) in getters)
            {
                uint key = 0;
                get(ref key);
                if (key == 0)
                    found.Add((row, entity));
            }
        }
        return found;
    }

    private static string? UnseenEntityWarning(IDataView scored, IReadOnlySet<int>? rowsWithoutAKey = null)
    {
        var unseen = UnseenEntities(scored, rowsWithoutAKey);
        if (unseen.Count == 0)
            return null;
        var rows = unseen.Select(u => u.Row).Distinct().ToList();
        return $"{Rows(rows)} {(rows.Count == 1 ? "has" : "have")} no answer: {UnseenWhat(unseen)} not in the data the model was trained on. " +
            "A recommendation model answers only for users and items it was trained on; train again with rows for them.";
    }

    private static string Rows(IReadOnlyList<int> rows)
        => (rows.Count == 1 ? "Row " : "Rows ") + string.Join(", ", rows.Take(10)) + (rows.Count > 10 ? $" and {rows.Count - 10} more" : "");

    private static string UnseenWhat(List<(int Row, string Entity)> unseen)
    {
        var entities = unseen.Select(u => u.Entity).Distinct().ToList();
        return (entities.Count == 1 ? "its " + entities[0] + " is" : "its user or item is");
    }

    /// <summary>
    /// What the scored view itself says about why no row has an answer, as a sentence for the caller, or <c>null</c> when it says
    /// nothing: a recommendation model asked only about users or items it was not trained on.
    /// </summary>
    private static string? CauseOfNoAnswers(IDataView scored, IReadOnlySet<int>? rowsWithoutAKey)
    {
        var unseen = UnseenEntities(scored, rowsWithoutAKey);
        if (unseen.Count == 0)
            return null;
        var rows = unseen.Select(u => u.Row).Distinct().ToList();
        return $"No row could be answered: in {Rows(rows).ToLowerInvariant()} {UnseenWhat(unseen)} not in the data the model was trained on. " +
            "A recommendation model answers only for users and items it was trained on; ask about those, or train again with rows for these.";
    }

    /// <summary>Fills each row's <see cref="PredictionRow.Confidence"/> via the single ConfidencePolicy authority.</summary>
    private static void ApplyConfidence(List<PredictionRow> rows, string taskType, RegressionInterval? interval, double? anomalyThreshold = null)
    {
        double? residualStd = interval?.ResidualStd;
        for (int r = 0; r < rows.Count; r++)
            rows[r] = rows[r] with { Confidence = ConfidencePolicy.Compute(rows[r], taskType, residualStd, anomalyThreshold) };
    }

    /// <summary>
    /// Materializes prediction rows from a scored view via the task-appropriate extractor — the single
    /// materialization shared by <see cref="ExtractResults"/> (full result + degeneracy guard) and
    /// <see cref="ComputeRowConfidences"/> (confidence-only enrichment). No guard, no confidence here.
    /// </summary>
    private static List<PredictionRow> ExtractRows(IDataView predictions, string taskType, RegressionInterval? interval, IReadOnlyList<double>? perRowSigma = null, (string Negative, string Positive)? labelVocabulary = null, NumericClassSpellings? classSpellings = null)
    {
        var schema = predictions.Schema;

        var predictedLabelCol = schema.GetColumnOrNull("PredictedLabel");
        var scoreCol = schema.GetColumnOrNull("Score");
        var probabilityCol = schema.GetColumnOrNull("Probability");

        using var cursor = predictions.GetRowCursor(schema);

        if (IsClassificationTask(taskType))
            return ExtractClassificationRows(cursor, predictedLabelCol, scoreCol, probabilityCol, labelVocabulary, classSpellings);
        var task = Models.TaskTypes.Canonical(taskType);
        if (task is "regression" or "forecasting")
            return ExtractRegressionRows(cursor, scoreCol, interval, perRowSigma,
                schema.GetColumnOrNull("ScoreLowerBound"), schema.GetColumnOrNull("ScoreUpperBound"));
        if (task == "clustering")
            return ExtractClusteringRows(cursor, predictedLabelCol, scoreCol);
        if (task == "anomaly-detection")
            return ExtractAnomalyRows(cursor, predictedLabelCol, scoreCol);
        if (task == "time-series-anomaly")
            return ExtractTimeSeriesAnomalyRows(cursor, schema);
        if (task == "ner")
            return ExtractTagSequenceRows(cursor, predictedLabelCol);
        if (task == "question-answering")
            return ExtractAnswerRows(cursor, schema.GetColumnOrNull(Evaluation.AnswerOverlap.PredictedAnswerColumn), scoreCol);

        // ranking, recommendation, etc. — just score (no conformal band; interval is regression-only)
        return ExtractRegressionRows(cursor, scoreCol);
    }

    /// <summary>
    /// Generalizes that family — each task-specific extractor above reads the scored
    /// schema for that task's defining output column(s), but a schema/taskType mismatch (a renamed
    /// column, a model trained for a different task than the caller declared, an unhandled model shape)
    /// leaves every row's defining field null while the extractor still returns a row per input and the
    /// caller still gets 200/success. That silent all-null result is indistinguishable from "nothing to
    /// report" and is exactly the zero-column-overlap / stateless-forecast / unread TS-anomaly
    /// vector) failure shape, generalized to a single backstop instead of one bespoke guard per bug. Only
    /// trips when EVERY row is degenerate — a genuine "no anomalies"/"cluster 0 for everyone" result has
    /// non-null (if boring) values and passes through untouched.
    /// </summary>
    private static void RequireNonDegenerateOutput(List<PredictionRow> rows, string taskType, IDataView scored, IReadOnlySet<int>? rowsWithoutAKey = null)
    {
        if (rows.Count == 0) return;

        bool allDegenerate = Models.TaskTypes.Canonical(taskType) switch
        {
            _ when IsClassificationTask(taskType) => rows.All(r => r.PredictedLabel is null),
            "regression" or "forecasting" => rows.All(r => r.Score is null),
            "clustering" => rows.All(r => r.ClusterId is null),
            "anomaly-detection" or "time-series-anomaly" =>
                rows.All(r => r.IsAnomaly is null && r.AnomalyScore is null),
            "ner" or "question-answering" => rows.All(r => r.PredictedLabel is null),
            _ => rows.All(r => r.Score is null), // ranking, recommendation, etc.
        };

        if (!allDegenerate) return;

        // A caller's input that explains it is the caller's to change, and is said as such - not as a broken model.
        if (CauseOfNoAnswers(scored, rowsWithoutAKey) is { } cause)
            throw new UnusableInputValueException(cause);

        throw new DegeneratePredictionException(
            $"Prediction for task '{taskType}' produced {rows.Count} row(s) but every defining output " +
            "field came back null. Either the scored model's schema doesn't carry the output this task " +
            "type expects (a missing, renamed, or differently-shaped column — likely a task/model " +
            "mismatch), or the model scored a non-finite value (NaN/Infinity) for every row — a " +
            "degenerate model, typically one trained on too little data. Returning this as a successful " +
            "result would silently fabricate an empty-looking 'nothing to report' answer (the silent-" +
            "failure family). Verify the model was trained for task '" + taskType + "' with enough data " +
            "and that its saved schema matches.");
    }

    private static List<PredictionRow> ExtractClassificationRows(
        DataViewRowCursor cursor,
        DataViewSchema.Column? predictedLabelCol,
        DataViewSchema.Column? scoreCol,
        DataViewSchema.Column? probabilityCol,
        (string Negative, string Positive)? labelVocabulary = null, NumericClassSpellings? classSpellings = null)
    {
        var rows = new List<PredictionRow>();

        ValueGetter<ReadOnlyMemory<char>>? labelGetter = null;
        ValueGetter<bool>? boolLabelGetter = null;
        ValueGetter<float>? singleLabelGetter = null;
        ValueGetter<VBuffer<float>>? scoreGetter = null;
        ValueGetter<float>? probGetter = null;

        // PredictedLabel type varies by classification family: multiclass/text/image map their Key back
        // to the type MapValueToKey was originally fit on (String for categorical labels, but Single for
        // a numeric-looking label like class ids "0"/"1"/"2"), while binary-classification
        // outputs a raw Boolean (True=positive). Reading a column with the wrong getter throws
        // "Invalid TValue: <actual>, expected <requested>" — the crash that made serve /predict fail for
        // every binary model and every numeric-labeled multiclass model; the CLI predict path
        // renders the label itself and so never hit this. Pick the getter by the actual column type.
        if (predictedLabelCol.HasValue)
        {
            if (predictedLabelCol.Value.Type is BooleanDataViewType)
                boolLabelGetter = cursor.GetGetter<bool>(predictedLabelCol.Value);
            else if (predictedLabelCol.Value.Type == NumberDataViewType.Single)
                singleLabelGetter = cursor.GetGetter<float>(predictedLabelCol.Value);
            else
                labelGetter = cursor.GetGetter<ReadOnlyMemory<char>>(predictedLabelCol.Value);
        }
        if (scoreCol.HasValue && scoreCol.Value.Type is VectorDataViewType)
            scoreGetter = cursor.GetGetter<VBuffer<float>>(scoreCol.Value);
        if (probabilityCol.HasValue)
            probGetter = cursor.GetGetter<float>(probabilityCol.Value);

        // Which class each Score slot belongs to — a property of the scored schema, so it is read once
        // here rather than per row. Null when the model carries no usable annotation, which is what
        // keeps older models on the positional keys they have always produced.
        var scoreSlotNames = scoreCol is { Type: VectorDataViewType scoreVector } && scoreVector.Size > 0
            ? MulticlassScoreVocabulary.Of(scoreCol, scoreVector.Size, classSpellings)
            : null;

        while (cursor.MoveNext())
        {
            string? label = null;
            Dictionary<string, double>? probabilities = null;
            double? probability = null;

            if (labelGetter != null)
            {
                ReadOnlyMemory<char> labelValue = default;
                labelGetter(ref labelValue);
                label = labelValue.ToString();
            }
            else if (boolLabelGetter != null)
            {
                bool boolValue = false;
                boolLabelGetter(ref boolValue);
                label = BinaryLabelVocabulary.Render(boolValue, labelVocabulary);
            }
            else if (singleLabelGetter != null)
            {
                float singleValue = 0f;
                singleLabelGetter(ref singleValue);
                label = (classSpellings ?? NumericClassSpellings.None).Render(singleValue);
            }

            if (scoreGetter != null)
            {
                VBuffer<float> scoreBuffer = default;
                scoreGetter(ref scoreBuffer);
                var scores = scoreBuffer.DenseValues().ToArray();
                // A distribution containing NaN/±∞ is no distribution — emitting it crashes JSON
                // serialization (--json/serve) and fabricates a confidence. Omit it wholesale; a
                // partially-scrubbed dict would misrepresent the class distribution.
                if (scores.All(float.IsFinite))
                {
                    // Name the slots after the classes the model was trained on, so a multiclass answer
                    // reads in the same alphabet as its own PredictedLabel — and as a binary answer's
                    // keys. A row whose width disagrees with the schema's falls back to positional keys
                    // rather than pairing a name with a slot it may not belong to.
                    var names = scoreSlotNames is not null && scoreSlotNames.Count == scores.Length
                        ? scoreSlotNames
                        : null;
                    probabilities = new Dictionary<string, double>();
                    for (int i = 0; i < scores.Length; i++)
                    {
                        probabilities[MulticlassScoreVocabulary.KeyFor(names, i)] = scores[i];
                    }
                }
            }

            if (probGetter != null)
            {
                float prob = 0;
                probGetter(ref prob);
                if (float.IsFinite(prob))
                    probability = prob;
            }

            // binary-classification returns a single scalar Probability = P(positive/True), not a
            // per-class Score vector (that path only fires for multiclass, where Score is a vector).
            // Expose both class probabilities so consumers reading a probability distribution
            // (e.g. confidence = max class probability) compute it correctly for the negative class too —
            // otherwise a confident "False" (P(True)≈0.02) would read as low confidence.
            if (boolLabelGetter != null && probabilities is null && probability.HasValue)
            {
                probabilities = new Dictionary<string, double>
                {
                    [BinaryLabelVocabulary.Render(true, labelVocabulary)] = probability.Value,
                    [BinaryLabelVocabulary.Render(false, labelVocabulary)] = 1.0 - probability.Value,
                };
            }

            rows.Add(new PredictionRow
            {
                PredictedLabel = label,
                Probabilities = probabilities,
                Score = probability
            });
        }

        return rows;
    }

    private static List<PredictionRow> ExtractRegressionRows(
        DataViewRowCursor cursor,
        DataViewSchema.Column? scoreCol,
        RegressionInterval? interval = null,
        IReadOnlyList<double>? perRowSigma = null,
        DataViewSchema.Column? lowerCol = null,
        DataViewSchema.Column? upperCol = null)
    {
        var rows = new List<PredictionRow>();

        ValueGetter<float>? scoreGetter = null;
        if (scoreCol.HasValue)
            scoreGetter = cursor.GetGetter<float>(scoreCol.Value);

        // When the scored view already carries the conformal band columns — the CLI CSV path applies the
        // band (ApplyConformalBand) before extracting confidence — read the actual per-row bounds instead
        // of recomputing from the interval. This keeps the confidence derived here consistent with the band
        // already written to the CSV, including heteroscedastic per-row widths. The serve/--json path scores
        // named columns with no band columns present, so it falls through to the compute-from-interval path.
        ValueGetter<float>? lowerGetter = lowerCol.HasValue ? cursor.GetGetter<float>(lowerCol.Value) : null;
        ValueGetter<float>? upperGetter = upperCol.HasValue ? cursor.GetGetter<float>(upperCol.Value) : null;
        bool readBounds = lowerGetter != null && upperGetter != null;

        int i = 0;
        while (cursor.MoveNext())
        {
            // A non-finite score (NaN/±∞) is not a prediction: a degenerate model (e.g. FastForest
            // fitted on a handful of rows) scores NaN for EVERY input, and letting that value through
            // poisoned both sinks — System.Text.Json rejects non-finite numbers (--json/serve crash)
            // and SaveAsText writes the literal '?' into the user's CSV with exit 0. Map it to null
            // ("no point estimate"), which the all-degenerate guard below then catches honestly.
            double? score = null;
            if (scoreGetter != null)
            {
                float scoreValue = 0;
                scoreGetter(ref scoreValue);
                if (float.IsFinite(scoreValue))
                    score = scoreValue;
            }

            // ② regression wave: wrap Score in the conformal band when the model carries one. The width
            // is per-row (q·σ(x)) when the heteroscedastic σ-model scored this row, else constant.
            double? lower = null, upper = null, confidence = null;
            if (readBounds)
            {
                float lo = 0, up = 0;
                lowerGetter!(ref lo);
                upperGetter!(ref up);
                if (float.IsFinite(lo) && float.IsFinite(up))
                {
                    lower = lo;
                    upper = up;
                    confidence = interval?.Confidence;
                }
            }
            else if (score.HasValue && interval != null)
            {
                double half = perRowSigma != null && i < perRowSigma.Count
                    ? interval.WidthFor(perRowSigma[i])
                    : interval.HalfWidth;
                lower = score.Value - half;
                upper = score.Value + half;
                confidence = interval.Confidence;
            }

            rows.Add(new PredictionRow
            {
                Score = score,
                ScoreLowerBound = lower,
                ScoreUpperBound = upper,
                IntervalConfidence = confidence
            });
            i++;
        }

        return rows;
    }

    /// <summary>
    /// ② regression wave (heteroscedastic): scores the σ(x) residual model over the main model's output
    /// (which carries the "Features" column the σ-model reads) and materializes the raw σ per row, in the
    /// same order a later cursor over <paramref name="scoredByMainModel"/> iterates. The σ-model appends
    /// its own "Score" column (the predicted residual magnitude), which shadows the main model's Score in
    /// the transformed view — that latest "Score" is exactly what we read here.
    /// </summary>
    private List<double> ComputeResidualSigma(ITransformer residualModel, IDataView scoredByMainModel)
    {
        var sigmaView = residualModel.Transform(scoredByMainModel);
        var sigmaCol = sigmaView.Schema.GetColumnOrNull("Score")
            ?? throw new InvalidOperationException("Residual σ-model produced no Score column.");
        var sigmas = new List<double>();
        using var cursor = sigmaView.GetRowCursor(new[] { sigmaCol });
        var getter = cursor.GetGetter<float>(sigmaCol);
        float v = 0;
        while (cursor.MoveNext())
        {
            getter(ref v);
            sigmas.Add(v);
        }
        return sigmas;
    }

    /// <summary>
    /// NER predicts one tag per word. The answer is written the way the label is read at training
    /// — the tags joined by spaces, one per word of the sentence — so a prediction file can be
    /// compared with, or fed back as, a training file. Without this the vector fell through to the
    /// score extractor, which found no score, and every prediction was refused as degenerate.
    /// </summary>
    private static List<PredictionRow> ExtractTagSequenceRows(
        DataViewRowCursor cursor, DataViewSchema.Column? predictedLabelCol)
    {
        var rows = new List<PredictionRow>();
        ValueGetter<VBuffer<ReadOnlyMemory<char>>>? tagsGetter =
            predictedLabelCol is { Type: VectorDataViewType { ItemType: TextDataViewType } } column
                ? cursor.GetGetter<VBuffer<ReadOnlyMemory<char>>>(column)
                : null;

        VBuffer<ReadOnlyMemory<char>> tags = default;
        while (cursor.MoveNext())
        {
            string? label = null;
            if (tagsGetter != null)
            {
                tagsGetter(ref tags);
                label = TagSequence.Render(tags.DenseValues().Select(t => t.ToString()));
            }
            rows.Add(new PredictionRow { PredictedLabel = label });
        }

        return rows;
    }

    /// <summary>
    /// A question-answering row: the trainer writes its answers best first, with a score each. The row
    /// carries the best one — its text as the predicted label and its score (a model score, not a
    /// probability).
    /// </summary>
    private static List<PredictionRow> ExtractAnswerRows(
        DataViewRowCursor cursor, DataViewSchema.Column? answerCol, DataViewSchema.Column? scoreCol)
    {
        var rows = new List<PredictionRow>();
        ValueGetter<VBuffer<ReadOnlyMemory<char>>>? answerGetter =
            answerCol is { Type: VectorDataViewType { ItemType: TextDataViewType } } a
                ? cursor.GetGetter<VBuffer<ReadOnlyMemory<char>>>(a)
                : null;
        ValueGetter<VBuffer<float>>? scoreGetter =
            scoreCol is { Type: VectorDataViewType { ItemType: NumberDataViewType { RawType: var raw } } } s && raw == typeof(float)
                ? cursor.GetGetter<VBuffer<float>>(s)
                : null;

        VBuffer<ReadOnlyMemory<char>> answers = default;
        VBuffer<float> scores = default;
        while (cursor.MoveNext())
        {
            string? answer = null;
            double? score = null;
            if (answerGetter != null)
            {
                answerGetter(ref answers);
                if (answers.Length > 0)
                    answer = answers.GetItemOrDefault(0).ToString();
            }
            if (scoreGetter != null)
            {
                scoreGetter(ref scores);
                if (scores.Length > 0)
                    score = scores.GetItemOrDefault(0);
            }
            rows.Add(new PredictionRow { PredictedLabel = answer, Score = score });
        }

        return rows;
    }

    private static List<PredictionRow> ExtractClusteringRows(
        DataViewRowCursor cursor,
        DataViewSchema.Column? predictedLabelCol,
        DataViewSchema.Column? scoreCol)
    {
        var rows = new List<PredictionRow>();

        ValueGetter<uint>? labelGetter = null;
        ValueGetter<VBuffer<float>>? scoreGetter = null;

        if (predictedLabelCol.HasValue)
            labelGetter = cursor.GetGetter<uint>(predictedLabelCol.Value);
        if (scoreCol.HasValue && scoreCol.Value.Type is VectorDataViewType)
            scoreGetter = cursor.GetGetter<VBuffer<float>>(scoreCol.Value);

        while (cursor.MoveNext())
        {
            int? clusterId = null;
            double[]? distances = null;

            if (labelGetter != null)
            {
                uint labelValue = 0;
                labelGetter(ref labelValue);
                // ML.NET's cluster key runs 1..k (0 is "missing"); the file predict writes it from 0, like the Score.<i>
                // columns it sits beside, and `distances` is indexed from 0 - the id is the index into it.
                clusterId = labelValue == 0 ? null : (int)labelValue - 1;
            }

            if (scoreGetter != null)
            {
                VBuffer<float> scoreBuffer = default;
                scoreGetter(ref scoreBuffer);
                var values = scoreBuffer.DenseValues().ToArray();
                // Same non-finite scrub as the other extractors: NaN distances crash JSON serialization.
                if (values.All(float.IsFinite))
                    distances = values.Select(v => (double)v).ToArray();
            }

            rows.Add(new PredictionRow { ClusterId = clusterId, Distances = distances });
        }

        return rows;
    }

    internal static List<PredictionRow> ExtractAnomalyRows(
        DataViewRowCursor cursor,
        DataViewSchema.Column? predictedLabelCol,
        DataViewSchema.Column? scoreCol)
    {
        var rows = new List<PredictionRow>();

        ValueGetter<bool>? labelGetter = null;
        ValueGetter<float>? scoreGetter = null;

        if (predictedLabelCol.HasValue)
            labelGetter = cursor.GetGetter<bool>(predictedLabelCol.Value);
        if (scoreCol.HasValue)
            scoreGetter = cursor.GetGetter<float>(scoreCol.Value);

        while (cursor.MoveNext())
        {
            bool? isAnomaly = null;
            double? anomalyScore = null;

            if (labelGetter != null)
            {
                bool labelValue = false;
                labelGetter(ref labelValue);
                isAnomaly = labelValue;
            }

            if (scoreGetter != null)
            {
                float scoreValue = 0;
                scoreGetter(ref scoreValue);
                if (float.IsFinite(scoreValue))
                    anomalyScore = scoreValue;
                else
                    isAnomaly = null;   // a row that has no score is not "not anomalous": the model could not judge it (the time series' rows without a judgment answer null the same way)
            }

            rows.Add(new PredictionRow { IsAnomaly = isAnomaly, AnomalyScore = anomalyScore });
        }

        return rows;
    }

    /// <summary>
    /// Time-series anomaly models emit a single vector column (<c>Prediction</c> = [alert, raw score,
    /// detector-specific third slot]) instead of PredictedLabel/Score — the generic score-based
    /// extraction read none of it and returned all-null rows with a 200/exit-0 (silent no-op,
    /// the same family as the guards above). Map the authoritative slots onto the anomaly row fields.
    /// </summary>
    private static List<PredictionRow> ExtractTimeSeriesAnomalyRows(
        DataViewRowCursor cursor, DataViewSchema schema)
    {
        var rows = new List<PredictionRow>();

        var predCol = schema.GetColumnOrNull(TimeSeriesAnomalyOutput.PredictionColumnName);
        ValueGetter<VBuffer<double>>? predGetter = predCol.HasValue
            ? cursor.GetGetter<VBuffer<double>>(predCol.Value)
            : null;

        while (cursor.MoveNext())
        {
            bool? isAnomaly = null;
            double? rawScore = null;

            if (predGetter != null)
            {
                VBuffer<double> pred = default;
                predGetter(ref pred);
                var values = pred.DenseValues().ToArray();
                if (values.Length > TimeSeriesAnomalyOutput.AlertSlot)
                    isAnomaly = values[TimeSeriesAnomalyOutput.AlertSlot] != 0;
                if (values.Length > TimeSeriesAnomalyOutput.RawScoreSlot
                    && double.IsFinite(values[TimeSeriesAnomalyOutput.RawScoreSlot]))
                    rawScore = values[TimeSeriesAnomalyOutput.RawScoreSlot];
            }

            rows.Add(new PredictionRow { IsAnomaly = isAnomaly, AnomalyScore = rawScore });
        }

        return rows;
    }

    // The rule lives in TrainingRunner.IsClassification, beside RequiresLabel. This copy compared
    // ordinally against un-folded literals, so a task string that had not been through the config
    // merge — `Binary-Classification`, say — answered "not a classification task" and the rows
    // were read as if the model had produced a regression score.
    private static bool IsClassificationTask(string taskType) =>
        Training.TrainingRunner.IsClassification(taskType);

    private static bool IsLabelRequiredForTransform(string taskType) =>
        IsClassificationTask(taskType) || taskType == "ranking";

    /// <summary>
    /// Tasks whose saved model expects a single <c>Features</c> vector input rather than the raw named
    /// feature columns. This covers two groups: (1) the manually-built pipelines
    /// (<c>Concatenate("Features", …) → trainer(featureColumnName:"Features")</c>) for
    /// anomaly/clustering/time-series-anomaly (D8); and (2) AutoML tabular tasks
    /// (binary/multiclass/regression), whose <c>InferColumns</c> loads all numeric features into one
    /// <c>Features</c> vector at train time — so the fitted model's first transform reads <c>Features</c>,
    /// not the individual columns. The CLI predict path gets <c>Features</c> for free from
    /// <c>InferColumns</c>; serve loads named scalar columns and so must build it (otherwise binary
    /// serve <c>/predict</c> throws "Could not find input column 'Features'"). The
    /// <see cref="EnsureFeaturesColumn"/> guard no-ops when a <c>Features</c> column already exists, so
    /// models that instead featurize named columns internally are unaffected.
    /// </summary>
    private static bool RequiresFeaturesVectorInput(string taskType) =>
        Models.TaskTypes.Canonical(taskType)
            is "anomaly-detection" or "clustering" or "time-series-anomaly"
            or "regression" or "forecasting" or "ranking"
        || IsClassificationTask(taskType);

    /// <summary>
    /// Folds the yes/no feature columns into the one boolean vector training's loader read them as, when there
    /// are two or more (<see cref="Data.ColumnLayoutInference.FoldedName"/>) — rows arrive as named columns, and
    /// a model trained on the folded vector cannot find it otherwise. One yes/no column keeps its own name, as
    /// it did in training.
    /// </summary>
    private IDataView FoldYesNoColumns(IDataView data, InputSchemaInfo schema, string? labelColumn)
    {
        var yesNo = schema.Columns
            .Where(c => !c.Purpose.Equals("Exclude", StringComparison.OrdinalIgnoreCase)
                     && !c.Purpose.Equals("Label", StringComparison.OrdinalIgnoreCase)
                     && (labelColumn is null || !c.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase))
                     && SchemaDataTypes.FeatureLoadKind(c, DataKind.String) == DataKind.Boolean)
            .Select(c => c.Name)
            .ToArray();
        if (yesNo.Length < 2)
            return data;

        var name = Data.ColumnLayoutInference.FoldedName(yesNo, DataKind.Boolean);
        if (data.Schema.GetColumnOrNull(name) is not null)
            return data;
        return _mlContext.Transforms.Concatenate(name, yesNo).Fit(data).Transform(data);
    }

    /// <summary>
    /// For models that expect a single <c>Features</c> vector input (see <see cref="RequiresFeaturesVectorInput"/>),
    /// concatenates the schema's numeric feature columns into <c>Features</c> when the loaded view doesn't
    /// already have one — matching the single-vector shape the model was trained on (D8). No-op for other tasks.
    /// </summary>
    private IDataView EnsureFeaturesColumn(IDataView data, InputSchemaInfo schema, string taskType, string? labelColumn)
    {
        if (!RequiresFeaturesVectorInput(taskType)) return data;
        if (data.Schema.GetColumnOrNull("Features") is not null) return data;

        // Select numeric, non-label columns — mirroring how RunAnomalyDetection/RunClustering pick
        // feature columns at train time. Driven by DataType (not Purpose), since Purpose may be absent
        // when the schema was deserialized from config.json, whereas DataType is always populated.
        var featureColumns = schema.Columns
            .Where(c => c.DataType.Equals(SchemaDataTypes.Numeric, StringComparison.OrdinalIgnoreCase)
                     && !c.Purpose.Equals("Exclude", StringComparison.OrdinalIgnoreCase)
                     // A column the model's own featurizer names stays a column of its own, as training loaded it.
                     && !c.ReadByName
                     && (labelColumn is null || !c.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase)))
            .Select(c => c.Name)
            .ToArray();

        if (featureColumns.Length == 0)
        {
            // Nothing to concatenate, and the model is about to fail on a "Features" column that was
            // never built. Say why here, while the cause is still in hand: the selection above matches
            // one name out of a fixed vocabulary, so a schema written with a name outside it — a .NET
            // type name like "Single" instead of "Numeric" — selects nothing and the run dies further
            // down with "Could not find feature column 'Features'", a sentence that names the symptom
            // and not one of the columns responsible.
            var unknown = schema.Columns
                .Where(c => !SchemaDataTypes.IsKnown(c.DataType))
                .Select(c => $"'{c.Name}' (DataType '{c.DataType}')")
                .ToArray();

            if (unknown.Length > 0)
            {
                throw new InvalidOperationException(
                    $"The saved schema names no feature column this model can read, because " +
                    $"{unknown.Length} column(s) declare a DataType outside the recognized vocabulary: " +
                    string.Join(", ", unknown) + ". Recognized values are " +
                    string.Join(", ", SchemaDataTypes.All) + " — these are semantic names, not .NET " +
                    "type names, so a column of numbers is 'Numeric' rather than 'Single' or 'Double'. " +
                    "Fix the experiment's config.json, or retrain the model so the schema is captured " +
                    "again.");
            }

            return data;
        }

        return _mlContext.Transforms.Concatenate("Features", featureColumns).Fit(data).Transform(data);
    }
}
