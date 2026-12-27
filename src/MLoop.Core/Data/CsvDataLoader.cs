using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Diagnostics;
using MLoop.Core.Models;

namespace MLoop.Core.Data;

/// <summary>
/// CSV data loader implementation using ML.NET
/// </summary>
public class CsvDataLoader : DataProviderBase, Contracts.IDataProvider
{
    /// <summary>
    /// Where a diagnostic goes when the caller supplied no sink: nowhere.
    /// </summary>
    /// <remarks>
    /// A library does not own the process's output streams. This used to default to
    /// <see cref="Console.WriteLine(string)"/>, which put these messages on <b>stdout</b> from
    /// underneath every channel the host had established — so <c>mloop info --json</c> emitted
    /// <c>[Info] Removed index column(s): …</c> ahead of its document and exited 0, handing a
    /// consumer prose where a parseable document was promised. The host's own scope could not
    /// prevent it: it governs the console it owns, not this one. A host that wants these messages
    /// passes a sink and decides where they land; a host that passes none has decided they land
    /// nowhere.
    /// </remarks>
    internal static readonly Action<string> NoLog = _ => { };

    private IReadOnlyDictionary<string, string[]>? _mergedColumnGroups;
    // The layout the last load read its file with, and the columns it read - what the next load shares when it is asked to.
    private (TextLoader.Options Options, string[] Headers)? _lastLayout;
    private bool _shareLayout;
    private readonly HashSet<string> _announcedOnce = new(StringComparer.Ordinal);

    public CsvDataLoader(MLContext mlContext, Action<string>? log = null)
        : base(mlContext, log)
    {
    }

    /// <summary>
    /// Merged-vector-to-source-names mapping from the most recent <see cref="LoadData"/> call
    /// (see <see cref="Contracts.IDataProvider.GetMergedColumnGroups"/>). InferColumns merges
    /// adjacent same-kind CSV columns into one ranged vector column; the loaded IDataView
    /// loses the source names, so schema capture recovers them here.
    /// </summary>
    public override IReadOnlyDictionary<string, string[]>? GetMergedColumnGroups() => _mergedColumnGroups;

    public override IDataView LoadDataSharingLayout(string filePath, string? labelColumn = null, string? taskType = null,
        IEnumerable<string>? preserveColumns = null, IReadOnlyCollection<string>? featureExclusions = null,
        DataKind? labelKind = null)
    {
        _shareLayout = _lastLayout is not null;
        try
        {
            return LoadData(filePath, labelColumn, taskType, preserveColumns, featureExclusions, labelKind);
        }
        finally
        {
            _shareLayout = false;
        }
    }

    public override IDataView LoadData(string filePath, string? labelColumn = null, string? taskType = null,
        IEnumerable<string>? preserveColumns = null, IReadOnlyCollection<string>? featureExclusions = null,
        DataKind? labelKind = null)
        => LoadDataWithColumnKinds(filePath, labelColumn, taskType, preserveColumns, featureExclusions, labelKind, columnKinds: null);

    /// <inheritdoc cref="Contracts.IDataProvider.LoadDataWithColumnKinds"/>
    public IDataView LoadDataWithColumnKinds(string filePath, string? labelColumn, string? taskType,
        IEnumerable<string>? preserveColumns, IReadOnlyCollection<string>? featureExclusions,
        DataKind? labelKind, IReadOnlyDictionary<string, DataKind>? columnKinds)
    {
        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"Data file not found: {filePath}");
        }

        _mergedColumnGroups = null;

        // Each step writes its own copy when it changes anything (ScratchFiles); the copy before it is released as the
        // next appears, and the last one — which TextLoader reads lazily — when the process ends.
        // Ensure UTF-8 BOM for ML.NET compatibility (ML.NET's InferColumns relies on BOM detection)
        string mlnetCompatiblePath = EnsureUtf8Bom(filePath);

        // Flatten multi-line quoted fields in data rows (ML.NET TextLoader doesn't support RFC 4180 multiline)
        mlnetCompatiblePath = ScratchFiles.Advance(mlnetCompatiblePath, FlattenMultiLineQuotedFields(mlnetCompatiblePath, _log), filePath);

        // Flatten multi-line quoted headers (ML.NET doesn't support them)
        mlnetCompatiblePath = ScratchFiles.Advance(mlnetCompatiblePath, FlattenMultiLineHeaders(mlnetCompatiblePath, _log), filePath);

        // Remove unnamed/index columns (e.g., pandas default index, "Unnamed: 0")
        mlnetCompatiblePath = ScratchFiles.Advance(mlnetCompatiblePath, RemoveIndexColumns(mlnetCompatiblePath, _log), filePath);

        // A blank line in a file of one column is a missing point, which the loader would skip and close the time up over
        mlnetCompatiblePath = ScratchFiles.Advance(mlnetCompatiblePath, ColumnLayoutInference.WithGapsMarked(mlnetCompatiblePath), filePath);

        // Warn if CSV appears to have no header row
        WarnIfHeaderless(mlnetCompatiblePath);

        // Column removals are announced only where the model reads feature columns; elsewhere a dropped
        // column was never going to be read.
        var narrateExclusions = Training.TrainingRunner.ReadsFeatureColumns(taskType) ? _log : null;

        if (featureExclusions is not null)
        {
            // The caller already decided — apply that decision verbatim. Re-deriving it from this
            // file would let a train/test partition disagree with the rest of the run about the
            // feature width (see DetermineExcludedColumns).
            // The decision was announced where it was made; narrating it again for each slice (train and test
            // load separately) printed the same line twice.
            mlnetCompatiblePath = ScratchFiles.Advance(mlnetCompatiblePath, RemoveExcludedColumns(mlnetCompatiblePath, featureExclusions), filePath);
        }
        else
        {
            // Pre-InferColumns: Remove DateTime columns from CSV.
            // ML.NET treats datetime strings as text and applies FeaturizeText,
            // creating tens of thousands of character n-gram features.
            // Removing from CSV ensures InferColumns never sees them.
            // Pre-InferColumns: Remove columns holding a JSON list or object in every row (a Parquet or
            // JSON list column). Read as text they became TF-IDF over brackets and digits. First in the
            // chain, so the identifier rule never claims one under the wrong reason.
            mlnetCompatiblePath = ScratchFiles.Advance(mlnetCompatiblePath, RemoveStructuredColumns(mlnetCompatiblePath, labelColumn, preserveColumns, narrateExclusions), filePath);
            mlnetCompatiblePath = ScratchFiles.Advance(mlnetCompatiblePath, RemoveDateTimeColumns(mlnetCompatiblePath, labelColumn, narrateExclusions, preserveColumns), filePath);

            // Pre-InferColumns: Remove sparse columns (>90% missing) from CSV.
            // ML.NET may combine sparse columns into a "Features" vector, preventing
            // post-InferColumns detection. Pre-removing prevents OOM from FeaturizeText.
            mlnetCompatiblePath = ScratchFiles.Advance(mlnetCompatiblePath, RemoveSparseColumns(mlnetCompatiblePath, labelColumn, log: narrateExclusions, protectedColumns: preserveColumns), filePath);

            // Pre-InferColumns: Remove constant columns (all identical values) from CSV.
            // Constant columns provide zero predictive signal and waste compute resources.
            mlnetCompatiblePath = ScratchFiles.Advance(mlnetCompatiblePath, RemoveConstantColumns(mlnetCompatiblePath, labelColumn, narrateExclusions, preserveColumns), filePath);

            // Pre-InferColumns: Remove identifier columns (a distinct value in every row) from CSV.
            // InferColumns marks them Ignore, but BuildColumnInformation turns every text column
            // back into a text feature, so an id column became TF-IDF noise — and a leak path.
            mlnetCompatiblePath = ScratchFiles.Advance(mlnetCompatiblePath, RemoveIdentifierColumns(mlnetCompatiblePath, labelColumn, preserveColumns, narrateExclusions), filePath);
        }

        // Pre-InferColumns: Warn about mixed-type columns (mostly numeric with some text).
        // InferColumns may classify these as Text, causing TF-IDF featurization and schema mismatches.
        WarnMixedTypeColumns(mlnetCompatiblePath, labelColumn, _log);

        // A file of one column of numbers (a univariate series) is read by the layout authority like every other file.
        var csvHeaders = ReadCsvHeaders(mlnetCompatiblePath);

        // The second file of a pre-split run is read with the layout of the first (LoadDataSharingLayout) - when it has the same columns.
        var sharedLayout = _shareLayout && _lastLayout is { } last && last.Headers.SequenceEqual(csvHeaders, StringComparer.Ordinal)
            ? last.Options
            : null;

        // Infer columns from the file
        TextLoader.Options loaderOptions = sharedLayout!;
        if (sharedLayout is null)
        {
            try
            {
                // A task without a label (clustering, anomaly detection) gets a layout without one, so every
                // numeric column is in the Features vector — the vector the prediction path rebuilds from the
                // saved schema. Standing in a column as the label set that column apart, and the trained
                // vector no longer matched the one a prediction was made from.
                loaderOptions = ColumnLayoutInference.Infer(_mlContext, mlnetCompatiblePath,
                    string.IsNullOrEmpty(labelColumn) ? null : labelColumn).Options;
            }
            catch (ColumnLayoutException ex) when (ex.Message.Contains("split") || ex.Message.Contains("consistent columns"))
            {
                throw new InvalidOperationException(
                    $"Failed to parse CSV file: {ex.Message}\n\n" +
                    "If your data contains commas within fields, ensure they are properly quoted (RFC 4180):\n" +
                    "  WRONG:  app-18,Data hash table of /run/log/journal, suggesting rotation.\n" +
                    "  RIGHT:  app-18,\"Data hash table of /run/log/journal, suggesting rotation.\"\n\n" +
                    "Fields containing commas, double quotes, or newlines must be wrapped in double quotes.\n" +
                    "Double quotes inside a field must be escaped as \"\" (two double quotes).", ex);
            }
        }

        // Fix InferColumns misdetecting multiclass label as Boolean.
        // When label column only has 0/1 in early rows, InferColumns infers Boolean,
        // but fails when encountering values like 2. Override Boolean label to String
        // so MapValueToKey can handle any discrete class values.
        // Skip this conversion for binary-classification — ML.NET binary
        // classification pipeline expects Boolean labels and will fail with String.
        // Skip this conversion for regression — regression pipeline expects
        // numeric (Single) labels. Boolean 0/1 should become Single, not String.
        var isBinaryTask = string.Equals(taskType, "binary-classification", StringComparison.OrdinalIgnoreCase)
                        || string.Equals(taskType, "BinaryClassification", StringComparison.OrdinalIgnoreCase);
        // Every task whose label is a number — regression, forecasting, ranking, recommendation, sentence similarity —
        // reads a 0/1 column as numbers; only a task that maps the label to classes reads it as a string.
        var isRegressionTask = string.Equals(taskType, "regression", StringComparison.OrdinalIgnoreCase)
                            || string.Equals(taskType, "Regression", StringComparison.OrdinalIgnoreCase)
                            || (taskType is not null && Training.NumericLabelCheck.HasNumericLabel(taskType));

        if (sharedLayout is null && !isBinaryTask && !isRegressionTask && !string.IsNullOrEmpty(labelColumn) && loaderOptions.Columns != null)
        {
            foreach (var col in loaderOptions.Columns)
            {
                if (col.Name != null &&
                    col.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase) &&
                    col.DataKind == DataKind.Boolean)
                {
                    col.DataKind = DataKind.String;
                }
            }
        }

        // For regression, override Boolean label to Single.
        // InferColumns may detect 0/1 numeric labels as Boolean, but regression needs Single.
        if (sharedLayout is null && isRegressionTask && !string.IsNullOrEmpty(labelColumn) && loaderOptions.Columns != null)
        {
            foreach (var col in loaderOptions.Columns)
            {
                if (col.Name != null &&
                    col.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase) &&
                    col.DataKind == DataKind.Boolean)
                {
                    col.DataKind = DataKind.Single;
                }
            }
        }

        // A binary label written as numbers other than 0/1 (0.0 / 1.0 from a pandas export, 1 / 2) is inferred as a number, and
        // no binary trainer takes one ("expected Boolean, got Single"). Reading it as text sends it through the same
        // two-spellings conversion as OK / NG (ConvertStringLabelToBoolean below), which refuses nothing a number did not.
        if (sharedLayout is null && isBinaryTask && !string.IsNullOrEmpty(labelColumn) && loaderOptions.Columns != null)
        {
            foreach (var col in loaderOptions.Columns)
            {
                if (col.Name != null &&
                    col.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase) &&
                    col.DataKind is DataKind.Single or DataKind.Double)
                {
                    col.DataKind = DataKind.String;
                }
            }
        }

        // The run's decision overrides every inference above: the partitions of one split type the
        // label alike, as the saved schema recorded it (LabelKinds).
        if (sharedLayout is null && labelKind is { } decidedLabelKind && !string.IsNullOrEmpty(labelColumn) && loaderOptions.Columns != null)
        {
            foreach (var col in loaderOptions.Columns)
            {
                if (col.Name != null && col.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase))
                    col.DataKind = decidedLabelKind;
            }
        }

        // Ensure preserved columns (group_column, user_column, item_column, and the
        // statistical-prep columns referenced by a preFeaturizer) are not merged into a
        // Features vector by InferColumns. If InferColumns merged them into a multi-column
        // range, split them back out as individual columns.
        //
        // The split-out column inherits the DataKind of the range it was extracted from
        // (e.g. Single for a merged numeric Features vector). This is essential for prep
        // columns: a preFeaturizer like NormalizeMinMax requires a numeric input, so forcing
        // String here would break it. Columns already defined individually keep their own
        // inferred kind untouched.
        //
        // Question answering keeps every column by its name. Its trainer reads the passage and
        // the question by name and no feature vector at all, and the answer's start position is
        // found by what it does (AnswerStartColumn) — merged into a vector beside the other numeric
        // columns a file carries (a record path brings the enclosing items' ids along), it has no
        // name left to be found by.
        if (TaskTypes.Canonical(taskType) == "question-answering")
            preserveColumns = csvHeaders.Concat(preserveColumns ?? []);
        if (sharedLayout is null)
            ApplyColumnPreservation(loaderOptions, mlnetCompatiblePath, preserveColumns);
        // A column the project declared as text or a category is read as text, as it is read after training: the saved schema records
        // it so, and a reader loads it so. Inference reads a column of integers as numbers and folds it into the merged vector, where no
        // role can name it. The test file reads with this layout (sharedLayout), so only the first load decides.
        if (sharedLayout is null && columnKinds is { Count: > 0 })
            ApplyDeclaredColumnKinds(loaderOptions, mlnetCompatiblePath, columnKinds);
        _lastLayout = (loaderOptions, csvHeaders);

        // Record which source columns each merged range spans — the loaded IDataView
        // carries no slot names, so this mapping is what lets schema capture expand the
        // merged vector back into named columns.
        _mergedColumnGroups = ComputeMergedColumnGroups(
            loaderOptions, ReadCsvHeaders(mlnetCompatiblePath));

        // Create text loader with inferred schema
        // Ensure RFC 4180 compliance: handle commas inside quoted fields
        loaderOptions.AllowQuoting = true;
        var loader = _mlContext.Data.CreateTextLoader(loaderOptions);
        var dataView = loader.Load(mlnetCompatiblePath);

        // Note: Do NOT delete temp file here - ML.NET may lazily load data
        // Temp files will be cleaned up by OS temp directory cleanup

        // Validate label column if specified
        if (!string.IsNullOrEmpty(labelColumn))
        {
            if (!ValidateLabelColumn(dataView, labelColumn))
            {
                throw new InvalidOperationException(
                    $"Label column '{labelColumn}' not found in the data. " +
                    $"Available columns: {string.Join(", ", GetColumnNames(dataView))}");
            }
        }

        // For binary classification with String label, convert to Boolean.
        // ML.NET binary classification requires Boolean labels.
        // String labels like "OK"/"NG", "Pass"/"Fail" are common in manufacturing data.
        if (isBinaryTask && !string.IsNullOrEmpty(labelColumn))
        {
            var labelSchema = dataView.Schema.GetColumnOrNull(labelColumn);
            if (labelSchema.HasValue && labelSchema.Value.Type is TextDataViewType)
            {
                dataView = ConvertStringLabelToBoolean(dataView, labelColumn);
            }
        }

        return dataView;
    }

    private IEnumerable<string> GetColumnNames(IDataView data)
    {
        return data.Schema.Select(col => col.Name);
    }

    /// <summary>
    /// The column names on a CSV file's first line.
    /// </summary>
    /// <remarks>
    /// <para>Two things here were wrong in the same way — both assumed a simpler file than the
    /// product accepts, and both failed silently.</para>
    /// <para>It split on every comma, so a header like <c>"Last, First",Age</c> gave three names
    /// where every other reader in the product and ML.NET itself give two. That matters more than
    /// a wrong list: <see cref="DetermineExcludedColumns"/> computes its whole answer by diffing
    /// the output of this method across the removal chain, and an exclusion named from a
    /// mis-split header does not match the real schema, so the caller that applies exclusions
    /// skips it without a word and training and prediction disagree about the feature set.</para>
    /// <para>And it read the bytes as UTF-8 whatever they were. Most callers hand over a file the
    /// encoding conversion has already produced, but the exclusion fallback in
    /// <c>TrainingRunner</c> passes the user's own file — where a CP949 header, the case this
    /// product converts for everywhere else, would come back mojibake and produce exclusion names
    /// that match nothing.</para>
    /// </remarks>
    private static string[] ReadCsvHeaders(string filePath)
    {
        var encoding = EncodingDetector.DetectEncoding(filePath).Encoding;
        using var reader = new StreamReader(filePath, encoding, detectEncodingFromByteOrderMarks: true);
        var headerLine = reader.ReadLine();
        if (string.IsNullOrEmpty(headerLine)) return [];
        return Prediction.CsvFieldParser.ParseFields(headerLine);
    }

    /// <summary>
    /// The names among <paramref name="declared"/> that are no column of the CSV file at
    /// <paramref name="filePath"/> — a column the project's configuration names (a type override) that the data does
    /// not have, almost always a misspelling. Names compare as the column roles compare them: trimmed, ignoring case.
    /// </summary>
    public static IReadOnlyList<string> UnmatchedColumns(string filePath, IEnumerable<string> declared)
    {
        var headers = ReadCsvHeaders(filePath).Select(h => h.Trim()).ToHashSet(StringComparer.OrdinalIgnoreCase);
        return headers.Count == 0
            ? []
            : declared.Where(name => !headers.Contains(name.Trim())).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
    }

    /// <summary>
    /// The columns of the CSV file at <paramref name="filePath"/> a model could still read as features once the
    /// label, the columns the exclusion rules removed (<paramref name="excluded"/>) and the columns whose role is
    /// not a feature (<paramref name="otherNonFeatures"/>: an <c>ignore</c> override, the weight, a group / user /
    /// item column) are set aside. Empty when the file's header cannot be read.
    /// </summary>
    /// <remarks>
    /// A table that reaches the trainer search with none left cannot train: every trial fails the same way. A
    /// caller that finds <paramref name="excluded"/> non-empty and this empty can say so before the first trial,
    /// naming what was removed, instead of letting the search discover it.
    /// </remarks>
    public static IReadOnlyList<string> FeatureColumnsLeft(
        string filePath, string? labelColumn, IEnumerable<string> excluded, IEnumerable<string> otherNonFeatures)
    {
        var apart = new HashSet<string>(excluded.Concat(otherNonFeatures).Select(n => n.Trim()), StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrEmpty(labelColumn)) apart.Add(labelColumn.Trim());
        return ReadCsvHeaders(filePath)
            .Select(h => h.Trim())
            .Where(h => h.Length > 0 && !apart.Contains(h))
            .ToList();
    }

    /// <summary>
    /// The columns of the CSV file at <paramref name="filePath"/> every load removes as a row index
    /// (<see cref="IsLikelyIndexColumn"/>), one without a name as <c>(no name)</c>.
    /// </summary>
    public static IReadOnlyList<string> IndexColumns(string filePath) =>
        ReadCsvHeaders(filePath).Where(IsLikelyIndexColumn)
            .Select(h => string.IsNullOrWhiteSpace(h) ? "(no name)" : h.Trim()).ToList();

    /// <summary>
    /// The single inference schema-reconciliation step that predict and evaluate both run
    /// after <see cref="ColumnLayoutInference"/>. It (1) overrides each non-label column's inferred <c>DataKind</c> to
    /// the type training fitted on — the inferred layout can misdetect types when the inference data is
    /// sparse — including the raw "String" type name; (2) enables RFC 4180 quoting so fields
    /// containing commas load as one column; and (3) splits preserved group/user/item columns
    /// out of any merged Features range via <see cref="ApplyColumnPreservation"/>.
    ///
    /// The label column is intentionally left untouched: predict (dummy-label injection, Boolean→String)
    /// and evaluate (task-specific multiclass→String / regression→Single / binary string→bool) each
    /// apply their own label handling afterward. That divergence is legitimate; the non-label
    /// reconciliation above is what must stay identical, which is why it lives here rather than being
    /// reimplemented per engine, which is where that drift came from.
    /// </summary>
    public static void ReconcileInferredSchemaForInference(
        TextLoader.Options options,
        InputSchemaInfo? trainedSchema,
        string? labelColumn,
        string csvPath,
        IEnumerable<string>? preserveColumns,
        IEnumerable<string>? alsoReadByName = null)
    {
        // 1. Override each non-label column's inferred kind with the type training fitted on.
        //    InferColumns can misdetect types (e.g. "0"/"1" as Boolean) when the inference data is
        //    sparse. The label is left to the caller's task-specific handling.
        if (trainedSchema != null && options.Columns != null)
        {
            var schemaLookup = trainedSchema.Columns.ToDictionary(c => c.Name);
            foreach (var col in options.Columns)
            {
                if (col.Name == null)
                    continue;
                if (labelColumn != null && col.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase))
                    continue;

                if (schemaLookup.TryGetValue(col.Name, out var trained))
                {
                    var expectedKind = SchemaDataTypes.FeatureLoadKind(trained, col.DataKind);
                    if (col.DataKind != expectedKind)
                        col.DataKind = expectedKind;
                }
            }
        }

        // 1b. Put back into the merged feature range any column inference pulled out of it.
        //     Overriding a column's DataKind (step 1) does not move it back: InferColumns groups
        //     the columns it reads as numeric into one vector and leaves the rest as their own
        //     columns, so a numeric feature that arrives as text in this file becomes a separate
        //     String column and the vector loses a slot. The model then rejects the load with a
        //     width it cannot explain — Vector<Single, 3> expected, Vector<Single, 2> got — while
        //     the saved schema knew all along which column left. What the vector spans is a
        //     property of training, not of this file.
        RestoreTrainedFeatureRange(options, trainedSchema, labelColumn, csvPath);

        // 1c. The same for the boolean group: InferColumns also merges every column that reads as
        //     yes/no into one BooleanFeatures vector, so a categorical feature that happens to hold
        //     only two such values in this file disappears into it — no column of its name, and a
        //     vector one slot wider than training's.
        ReleaseFromBooleanGroup(options, trainedSchema, labelColumn, csvPath);

        // 1d. And the other way round: a yes/no column training folded into that vector is text to inference once this file leaves
        //     one of its cells empty, and the vector is narrower or not there at all.
        RestoreTrainedBooleanGroup(options, trainedSchema, labelColumn, csvPath);

        // 2. Enable RFC 4180 quoting so fields containing commas (bbox "[1, 2, 3]", attribute
        //    dicts) load as a single column rather than splitting the row.
        options.AllowQuoting = true;

        // 3. Split preserved group/user/item columns back out of any merged Features range — and the columns the
        //    model's own featurizers name, which the saved schema records: the caller does not know them.
        ApplyColumnPreservation(options, csvPath,
            (preserveColumns ?? []).Concat(trainedSchema?.ReadByNameColumns ?? []));

        // 4. Columns the caller reads by name that the model also reads as features (an evaluation weight that is
        //    one of the model's own inputs): they stay in the feature range, so the vector keeps training's width,
        //    and gain a column of their own over the same field.
        ApplyColumnOverlap(options, csvPath, alsoReadByName);
    }

    /// <summary>
    /// Gives each named column a definition of its own without taking it out of the range it sits in. The twin of
    /// <see cref="ApplyColumnPreservation"/> for a column the model reads twice — once inside the merged feature
    /// vector, once by the caller under its own name. A TextLoader reads one field under two names.
    /// </summary>
    public static void ApplyColumnOverlap(TextLoader.Options options, string csvPath, IEnumerable<string>? columns)
    {
        if (columns == null || options.Columns is null) return;
        var headers = ReadCsvHeaders(csvPath);
        foreach (var name in new HashSet<string>(columns.Where(c => !string.IsNullOrEmpty(c)), StringComparer.OrdinalIgnoreCase))
        {
            var headerIdx = Array.FindIndex(headers, h => h.Equals(name, StringComparison.OrdinalIgnoreCase));
            if (headerIdx < 0) continue;

            var existsIndividually = options.Columns.Any(c =>
                c.Name.Equals(name, StringComparison.OrdinalIgnoreCase) &&
                c.Source.Length == 1 && c.Source[0].Min == headerIdx && c.Source[0].Max == headerIdx);
            if (existsIndividually) continue;

            var kind = options.Columns
                .Where(c => c.Source.Any(s => s.Min <= headerIdx && (s.Max ?? s.Min) >= headerIdx))
                .Select(c => c.DataKind)
                .DefaultIfEmpty(DataKind.String)
                .First();
            options.Columns = options.Columns.Append(new TextLoader.Column(name, kind, headerIdx)).ToArray();
        }
    }

    /// <summary>The names of the numeric feature columns training read, as the saved schema spells them.</summary>
    private static List<string> TrainedNumericFeatureNames(InputSchemaInfo trainedSchema, string? labelColumn) =>
        trainedSchema.Columns
            .Where(c => c.Purpose == "Feature"
                     && SchemaDataTypes.ToDataKind(c.DataType, DataKind.String) == DataKind.Single
                     && (labelColumn == null || !c.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase)))
            .Select(c => c.Name)
            .ToList();

    /// <summary>
    /// Rebuilds the merged numeric feature range so it spans the columns training merged, rather
    /// than the ones this file happens to read as numeric.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Measured: training a three-feature set produced one <c>Features</c> column over source
    /// <c>0..2</c>. Re-inferring on a prediction file where one of those three carried text
    /// produced <c>Features</c> over <c>0..0, 2..2</c> plus a separate <c>String</c> column — the
    /// vector two slots wide instead of three. The run then failed inside the pipeline naming a
    /// vector width, which tells the user nothing about which column changed, while the same
    /// command with <c>--json</c> took the row-based path and succeeded: one command, two answers,
    /// depending on an output flag.
    /// </para>
    /// <para>
    /// Only the repairable case is touched — a saved feature column that training loaded as a
    /// number, that this file has, and that inference left outside the range. Files that already
    /// agree are untouched, and a task whose training never merged anything has no range to
    /// restore. The label keeps its own column: each engine applies its own label handling after
    /// this.
    /// </para>
    /// <para>
    /// A column the range now covers keeps its own definition as well. Overlapping sources are
    /// what a <c>TextLoader</c> is for — the same field read twice under two names — and at least
    /// one path depends on it: label-less clustering builds its feature vector by concatenating the
    /// named columns, so dropping them made the loaded view unable to answer for <c>pH</c> at all
    /// (measured — <c>Could not find input column 'pH'</c> from the model's concatenator, in place
    /// of a working predict). Widening the range is the repair; removing anything was an
    /// assumption about who reads the view, and this authority is not in a position to make it.
    /// </para>
    /// </remarks>
    private static void RestoreTrainedFeatureRange(
        TextLoader.Options options,
        InputSchemaInfo? trainedSchema,
        string? labelColumn,
        string csvPath)
    {
        if (trainedSchema == null || options.Columns == null)
            return;

        // One such column, not several: measured, non-contiguous numeric columns come back as a
        // single column carrying two ranges (0..0, 2..2) rather than as two columns.
        var merged = options.Columns.FirstOrDefault(c => c.Source is { Length: > 0 }
                                                      && c.DataKind == DataKind.Single
                                                      && SpansMoreThanOneSource(c));

        var headers = ReadCsvHeaders(csvPath);
        if (headers.Length == 0)
            return;

        var trainedNumericFeatures = trainedSchema.Columns
            .Where(c => c.Purpose == "Feature"
                     && SchemaDataTypes.ToDataKind(c.DataType, DataKind.String) == DataKind.Single)
            .Select(c => Array.FindIndex(headers,
                h => h.Equals(c.Name, StringComparison.OrdinalIgnoreCase)))
            .Where(i => i >= 0)
            .Where(i => labelColumn == null
                     || !headers[i].Equals(labelColumn, StringComparison.OrdinalIgnoreCase))
            .Order()
            .ToArray();

        if (trainedNumericFeatures.Length == 0)
        {
            // Training read no numeric feature at all - every one was text, or a column the project declared a category. The vector
            // inference built is one the model never reads, but the columns it does read are inside it: give each its own column.
            if (merged != null)
                GiveTextFeaturesTheirOwnColumns(options, trainedSchema, headers, inside: merged);
            return;
        }

        var desired = ToRanges(trainedNumericFeatures);

        if (merged == null)
        {
            // No vector at all: inference left at most one column numeric, and a group of one keeps its
            // header name — so a model trained on several numeric features finds no 'Features' to read.
            // Training folded two or more, so the name is the vector's (ColumnLayoutInference.FoldedName).
            // With one trained feature there is nothing folded and the column's own name is right.
            if (trainedNumericFeatures.Length < 2
                || options.Columns.Any(c => string.Equals(c.Name, ColumnLayoutInference.NumericVectorName, StringComparison.OrdinalIgnoreCase)))
                return;

            options.Columns = [.. options.Columns, new TextLoader.Column(ColumnLayoutInference.NumericVectorName, DataKind.Single, desired)];
        }
        else
        {
            // What the range is called is a property of training too: one numeric feature keeps its own header name, two or more fold into
            // the vector. A file with a numeric column training did not read (a weight, an id) makes inference fold it together with the
            // trained one, and a model trained on one numeric feature then finds no column of that name - "Could not find input column".
            var folded = ColumnLayoutInference.FoldedName(TrainedNumericFeatureNames(trainedSchema, labelColumn), DataKind.Single);
            if (SameRanges(merged.Source!, desired) && string.Equals(merged.Name, folded, StringComparison.Ordinal))
                return;

            merged.Source = desired;
            merged.Name = folded;
        }

        // Narrowing the range can leave a column with nothing to read it: a feature training loaded
        // as text, arriving here as digits, is inside the range inference built and outside the one
        // training used. Give it its own column back, at the type the schema records.
        GiveTextFeaturesTheirOwnColumns(options, trainedSchema, headers);
    }

    /// <summary>
    /// Gives every feature training loaded as text its own column, at the type the schema records, where the file's own inference left it
    /// inside a merged range (or nowhere).
    /// </summary>
    /// <param name="options">The loader options being repaired.</param>
    /// <param name="trainedSchema">The schema training saved.</param>
    /// <param name="headers">The file's header names.</param>
    /// <param name="inside">When given, only the features this merged column's ranges cover (the ones inference swallowed).</param>
    private static void GiveTextFeaturesTheirOwnColumns(TextLoader.Options options, InputSchemaInfo trainedSchema, string[] headers,
        TextLoader.Column? inside = null)
    {
        if (options.Columns == null)
            return;

        foreach (var column in trainedSchema.Columns.Where(c => c.Purpose == "Feature"))
        {
            var kind = SchemaDataTypes.FeatureLoadKind(column, DataKind.String);
            if (kind == DataKind.Single)
                continue;

            var index = Array.FindIndex(headers,
                h => h.Equals(column.Name, StringComparison.OrdinalIgnoreCase));
            if (index < 0)
                continue;

            if (inside != null && !(inside.Source ?? []).Any(r => r.Min <= index && index <= r.Max))
                continue;

            if (options.Columns.Any(c => c.Source is { Length: 1 } own
                                      && own[0].Min == index && own[0].Max == index))
                continue;

            options.Columns = [.. options.Columns, new TextLoader.Column(column.Name, kind, index)];
        }
    }

    /// <summary>
    /// Takes out of a merged boolean range every column that cannot have been boolean in training,
    /// and gives it back its own column at the type the schema records.
    /// </summary>
    /// <remarks>
    /// Measured: a churn model trained where <c>MultipleLines</c> held three values
    /// (<c>No</c>, <c>Yes</c>, <c>No phone service</c>); predicting or evaluating on the twelve
    /// two-year-contract rows, where it held only <c>No</c>/<c>Yes</c>, failed with
    /// <c>Could not find input column 'MultipleLines'</c>. The saved schema knows the column had
    /// three distinct values, and a column with more than two cannot have been in training's boolean
    /// group, nor can one training read as text — that is the whole test, so only that case is touched. A file that already agrees with
    /// training, and a column training may well have read as boolean, are left as inference built them.
    /// </remarks>
    private static void ReleaseFromBooleanGroup(
        TextLoader.Options options,
        InputSchemaInfo? trainedSchema,
        string? labelColumn,
        string csvPath)
    {
        if (trainedSchema == null || options.Columns == null)
            return;

        var groups = options.Columns
            .Where(c => c.Source is { Length: > 0 } && c.DataKind == DataKind.Boolean && SpansMoreThanOneSource(c))
            .ToList();
        if (groups.Count == 0)
            return;

        var headers = ReadCsvHeaders(csvPath);
        if (headers.Length == 0)
            return;

        var neverBoolean = trainedSchema.Columns
            .Where(c => (c.UniqueValueCount > 2 || c.ReadAsText)
                     && SchemaDataTypes.FeatureLoadKind(c, DataKind.String) != DataKind.Boolean
                     && (labelColumn == null || !c.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase)))
            .ToDictionary(c => c.Name, StringComparer.OrdinalIgnoreCase);
        if (neverBoolean.Count == 0)
            return;

        foreach (var group in groups)
        {
            var indices = group.Source!
                .SelectMany(r => Enumerable.Range(r.Min, (r.Max ?? r.Min) - r.Min + 1))
                .ToList();
            var released = indices
                .Where(i => i < headers.Length && neverBoolean.ContainsKey(headers[i]))
                .ToList();
            if (released.Count == 0)
                continue;

            var kept = indices.Except(released).Order().ToArray();
            if (kept.Length > 0)
            {
                group.Source = ToRanges(kept);
                // One column left is not a group: training read it by its own name.
                group.Name = ColumnLayoutInference.FoldedName([.. kept.Select(i => headers[i])], DataKind.Boolean);
            }
            else
                options.Columns = [.. options.Columns.Where(c => !ReferenceEquals(c, group))];

            foreach (var index in released)
            {
                var trained = neverBoolean[headers[index]];
                options.Columns = [.. options.Columns,
                    new TextLoader.Column(trained.Name, SchemaDataTypes.ToDataKind(trained.DataType, DataKind.String), index)];
            }
        }
    }

    /// <summary>
    /// Makes the boolean vector span the yes/no columns training folded into it, as <see cref="RestoreTrainedFeatureRange"/> does for
    /// numbers: the columns the file holds keep their own definitions too. One yes/no column is not folded and keeps its own name.
    /// </summary>
    private static void RestoreTrainedBooleanGroup(
        TextLoader.Options options,
        InputSchemaInfo? trainedSchema,
        string? labelColumn,
        string csvPath)
    {
        if (trainedSchema == null || options.Columns == null)
            return;

        var headers = ReadCsvHeaders(csvPath);
        var trained = trainedSchema.Columns
            .Where(c => c.Purpose == "Feature" && SchemaDataTypes.FeatureLoadKind(c, DataKind.String) == DataKind.Boolean
                     && (labelColumn == null || !c.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase)))
            .Select(c => Array.FindIndex(headers, h => h.Equals(c.Name, StringComparison.OrdinalIgnoreCase)))
            .Where(i => i >= 0)
            .Order()
            .ToArray();
        if (trained.Length < 2)
            return;

        var desired = ToRanges(trained);
        var group = options.Columns.FirstOrDefault(c => string.Equals(c.Name, ColumnLayoutInference.BooleanVectorName, StringComparison.Ordinal));
        if (group == null)
            options.Columns = [.. options.Columns, new TextLoader.Column(ColumnLayoutInference.BooleanVectorName, DataKind.Boolean, desired)];
        else if (!SameRanges(group.Source!, desired))
            group.Source = desired;
    }

    private static bool SpansMoreThanOneSource(TextLoader.Column column) =>
        column.Source!.Length > 1 || column.Source[0].Min != column.Source[0].Max;

    /// <summary>Contiguous indices collapse into one range, the way InferColumns writes them.</summary>
    private static TextLoader.Range[] ToRanges(int[] sortedIndices)
    {
        var ranges = new List<TextLoader.Range>();
        var start = sortedIndices[0];
        var previous = start;

        foreach (var index in sortedIndices.Skip(1))
        {
            if (index != previous + 1)
            {
                ranges.Add(new TextLoader.Range(start, previous));
                start = index;
            }

            previous = index;
        }

        ranges.Add(new TextLoader.Range(start, previous));
        return [.. ranges];
    }

    private static bool SameRanges(TextLoader.Range[] left, TextLoader.Range[] right) =>
        left.Length == right.Length
        && left.Zip(right).All(pair => pair.First.Min == pair.Second.Min
                                    && pair.First.Max == pair.Second.Max);

    /// <summary>
    /// Maps a trained-schema <c>DataType</c> name to the <c>TextLoader</c> <see cref="DataKind"/>
    /// inference must load it as. Shared by the non-label reconciliation in
    /// <see cref="ReconcileInferredSchemaForInference"/> and predict's label-type alignment so the two
    /// type tables cannot drift (the predict-only "String" case was exactly such a drift).
    /// Returns <paramref name="fallback"/> for unknown type names so the inferred kind is kept.
    /// </summary>
    public static DataKind MapTrainedTypeToDataKind(string dataType, DataKind fallback) =>
        SchemaDataTypes.ToDataKind(dataType, fallback);

    /// <summary>
    /// Splits preserved columns (group_column, user_column, item_column, and the statistical-prep
    /// columns a preFeaturizer references) back out of any merged Features range that
    /// <c>InferColumns</c> produced, so per-column model transforms can still find them by name —
    /// e.g. ranking's <c>MapValueToKey("GroupId", group_column)</c> and recommendation's user/item
    /// key maps. Shared by the training loader (<see cref="LoadData"/>) and the prediction path
    /// (PredictionEngine) so both keep these columns individually addressable; without it
    /// <c>mloop predict</c> on a ranking/recommendation model threw "Could not find input column"
    /// because InferColumns had merged the group/user/item column into the feature vector.
    /// </summary>
    public static void ApplyColumnPreservation(
        TextLoader.Options options, string csvPath, IEnumerable<string>? preserveColumns)
    {
        if (preserveColumns == null) return;
        var preserveSet = new HashSet<string>(preserveColumns, StringComparer.OrdinalIgnoreCase);
        preserveSet.RemoveWhere(string.IsNullOrEmpty);
        if (preserveSet.Count == 0) return;

        // Read CSV headers to find column indices
        var headers = ReadCsvHeaders(csvPath);

        foreach (var colName in preserveSet)
        {
            var headerIdx = Array.FindIndex(headers, h =>
                h.Equals(colName, StringComparison.OrdinalIgnoreCase));
            if (headerIdx < 0) continue;

            if (options.Columns is null) continue;

            // A column that has a definition of its own already (a number column with a text cell in this file) keeps it, and is still taken out
            // of the merged range the trained layout put it back into: left in both, the vector is one slot wider than the model's.
            var own = options.Columns.FirstOrDefault(c =>
                c.Name.Equals(colName, StringComparison.OrdinalIgnoreCase) &&
                c.Source.Length == 1 && c.Source[0].Min == headerIdx && c.Source[0].Max == headerIdx);
            if (own is not null && !options.Columns.Any(c => c != own && c.Source.Any(s => s.Min <= headerIdx && (s.Max ?? s.Min) >= headerIdx))) continue;

            // Remove this index from any existing column ranges that include it,
            // capturing the DataKind of the merged range so the split-out column
            // keeps its original (typically numeric) type rather than defaulting to String.
            var splitKind = Microsoft.ML.Data.DataKind.String;
            var newColumns = new List<Microsoft.ML.Data.TextLoader.Column>();
            foreach (var existingCol in options.Columns)
            {
                if (existingCol == own)
                    continue;
                var newSources = new List<Microsoft.ML.Data.TextLoader.Range>();
                foreach (var src in existingCol.Source)
                {
                    if (src.Min <= headerIdx && (src.Max ?? src.Min) >= headerIdx)
                    {
                        splitKind = existingCol.DataKind;
                        // Split this range, excluding headerIdx
                        if (src.Min < headerIdx)
                            newSources.Add(new(src.Min, headerIdx - 1));
                        if ((src.Max ?? src.Min) > headerIdx)
                            newSources.Add(new(headerIdx + 1, src.Max ?? headerIdx + 1));
                    }
                    else
                    {
                        newSources.Add(src);
                    }
                }
                if (newSources.Count > 0)
                {
                    existingCol.Source = newSources.ToArray();
                    newColumns.Add(existingCol);
                }
            }

            // A merged column that is left with one column is that column, as inference reads a group of one: a scalar named by the member
            // (ColumnLayoutInference.FoldedName). Left as a one-slot 'Features' vector, the model is saved to read a column no reader builds
            // (every reader names the lone feature by its header and loads it as a scalar) and fails on "Could not find input column 'Features'".
            for (var k = 0; k < newColumns.Count; k++)
            {
                var left = newColumns[k];
                if (left.Source is { Length: 1 } one && one[0].Min == (one[0].Max ?? one[0].Min) && one[0].Min < headers.Length
                    && (string.Equals(left.Name, ColumnLayoutInference.NumericVectorName, StringComparison.Ordinal)
                        || string.Equals(left.Name, ColumnLayoutInference.BooleanVectorName, StringComparison.Ordinal)))
                    newColumns[k] = new Microsoft.ML.Data.TextLoader.Column(headers[one[0].Min], left.DataKind, one[0].Min);
            }

            // Add as individual column, inheriting the merged range's DataKind.
            newColumns.Add(own ?? new Microsoft.ML.Data.TextLoader.Column(colName, splitKind, headerIdx));
            options.Columns = newColumns.ToArray();
        }
    }

    /// <summary>
    /// Takes each declared column out of any merged range and loads it as the declared kind (see
    /// <see cref="Contracts.IDataProvider.LoadDataWithColumnKinds"/>).
    /// Names match as the declaration is looked up elsewhere: trimmed, ignoring case. A name the file does not have is left alone — training says so.
    /// </summary>
    public static void ApplyDeclaredColumnKinds(
        TextLoader.Options options, string csvPath, IReadOnlyDictionary<string, DataKind> columnKinds)
    {
        if (options.Columns is null || columnKinds.Count == 0) return;
        ApplyColumnPreservation(options, csvPath, columnKinds.Keys.Select(k => k.Trim()));
        foreach (var (name, kind) in columnKinds)
        {
            var wanted = name.Trim();
            foreach (var column in options.Columns)
            {
                if (column.Name is not null
                    && column.Name.Trim().Equals(wanted, StringComparison.OrdinalIgnoreCase)
                    && column.Source is { Length: 1 } own && own[0].Min == (own[0].Max ?? own[0].Min))
                    column.DataKind = kind;
            }
        }
    }

    /// <summary>
    /// Maps each TextLoader column that spans more than one source index (a merged range
    /// InferColumns produced) to the CSV header names it covers, in slot order.
    /// Returns null when no column is merged.
    /// </summary>
    private static IReadOnlyDictionary<string, string[]>? ComputeMergedColumnGroups(
        TextLoader.Options options, string[] headers)
    {
        if (options.Columns is null) return null;

        Dictionary<string, string[]>? groups = null;
        foreach (var col in options.Columns)
        {
            if (col.Name is null || col.Source is null) continue;

            var indices = new List<int>();
            foreach (var src in col.Source)
            {
                for (int i = src.Min; i <= (src.Max ?? src.Min); i++)
                    indices.Add(i);
            }
            if (indices.Count <= 1) continue;
            if (indices.Any(i => i < 0 || i >= headers.Length)) continue;

            (groups ??= new Dictionary<string, string[]>(StringComparer.OrdinalIgnoreCase))[col.Name] =
                indices.Select(i => headers[i]).ToArray();
        }
        return groups;
    }

    /// <summary>
    /// Detects datetime-like columns and moves them to IgnoredColumnNames.
    /// Prevents ML.NET from applying FeaturizeText to datetime strings,
    /// which would create thousands of useless character n-gram features.
    /// </summary>
    /// <summary>The columns no exclusion rule removes: the label, and those the run claimed for a role.</summary>
    private static HashSet<string> ProtectedSet(string? labelColumn, IEnumerable<string>? protectedColumns)
    {
        var set = new HashSet<string>(protectedColumns ?? [], StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrEmpty(labelColumn)) set.Add(labelColumn);
        return set;
    }

    /// <summary>
    /// Pre-InferColumns step: removes DateTime columns from the CSV file.
    /// Returns a new file path without the DateTime columns, or the original path if none detected.
    /// </summary>
    public static string RemoveDateTimeColumns(
        string filePath,
        string? labelColumn,
        Action<string>? log = null,
        IEnumerable<string>? protectedColumns = null)
    {
        var keep = ProtectedSet(labelColumn, protectedColumns);
        var write = log ?? NoLog;
        try
        {
            string? headerLine;
            string[] headers;
            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                headerLine = reader.ReadLine();
                if (headerLine == null) return filePath;
                headers = ParseCsvLine(headerLine);
            }

            if (headers.Length <= 1) return filePath;

            // Sample values to detect DateTime columns
            const int sampleRows = 10;
            var columnValues = new Dictionary<string, List<string>>();
            foreach (var h in headers)
                columnValues[h] = new List<string>();

            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                reader.ReadLine(); // skip header
                int count = 0;
                string? line;
                while ((line = reader.ReadLine()) != null && count < sampleRows)
                {
                    count++;
                    var fields = ParseCsvLine(line);
                    for (int i = 0; i < headers.Length && i < fields.Length; i++)
                    {
                        if (!string.IsNullOrWhiteSpace(fields[i]))
                            columnValues[headers[i]].Add(fields[i]);
                    }
                }
            }

            // Detect DateTime columns
            var dateTimeIndices = new HashSet<int>();
            for (int i = 0; i < headers.Length; i++)
            {
                // Never the label or a column claimed for a role
                if (keep.Contains(headers[i].Trim()))
                    continue;

                columnValues.TryGetValue(headers[i], out var values);
                if (DateTimeDetector.IsDateTimeColumn(headers[i], values))
                {
                    dateTimeIndices.Add(i);
                }
            }

            if (dateTimeIndices.Count == 0) return filePath;

            // Create new CSV without DateTime columns
            var tempPath = ScratchFiles.New("mloop_nodt_", Path.GetExtension(filePath));
            var keepIndices = Enumerable.Range(0, headers.Length).Except(dateTimeIndices).ToArray();

            WriteColumns(filePath, tempPath, keepIndices);

            foreach (var idx in dateTimeIndices)
            {
                write($"[Info] DateTime column '{headers[idx]}' excluded from features (use FilePrepper to extract date features if needed)");
            }

            return tempPath;
        }
        catch
        {
            return filePath; // Non-critical, continue with original
        }
    }

    /// <summary>
    /// Pre-InferColumns step: removes columns with >threshold missing values from the CSV file.
    /// Returns a new file path without the sparse columns, or the original path if none are sparse.
    /// The rate is over every row: a head sample misjudged a file whose rows are ordered — data
    /// appended later (feedback merged after the original training rows) filling a column the first
    /// rows left empty.
    /// </summary>
    public static string RemoveSparseColumns(
        string filePath,
        string? labelColumn,
        double threshold = 0.90,
        Action<string>? log = null,
        IEnumerable<string>? protectedColumns = null)
    {
        var write = log ?? NoLog;
        var keep = ProtectedSet(labelColumn, protectedColumns);
        try
        {

            string? headerLine;
            string[] headers;
            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                headerLine = reader.ReadLine();
                if (headerLine == null) return filePath;
                headers = ParseCsvLine(headerLine);
            }

            if (headers.Length <= 1) return filePath;

            // Count missing values per column
            var missingCounts = new int[headers.Length];
            int totalRows = 0;

            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                reader.ReadLine(); // skip header
                string? line;
                while ((line = reader.ReadLine()) != null)
                {
                    totalRows++;
                    var fields = ParseCsvLine(line);
                    for (int i = 0; i < headers.Length; i++)
                    {
                        if (i >= fields.Length || string.IsNullOrWhiteSpace(fields[i]))
                        {
                            missingCounts[i]++;
                        }
                    }
                }
            }

            if (totalRows == 0) return filePath;

            // Identify sparse columns (skip label column)
            var sparseIndices = new HashSet<int>();
            for (int i = 0; i < headers.Length; i++)
            {
                double missingRate = (double)missingCounts[i] / totalRows;
                if (missingRate >= threshold)
                {
                    // Never the label or a column claimed for a role
                    if (keep.Contains(headers[i].Trim()))
                        continue;

                    sparseIndices.Add(i);
                }
            }

            if (sparseIndices.Count == 0) return filePath;

            // Create new CSV without sparse columns
            var tempPath = ScratchFiles.New("mloop_nosparse_", Path.GetExtension(filePath));
            var keepIndices = Enumerable.Range(0, headers.Length).Except(sparseIndices).ToArray();

            WriteColumns(filePath, tempPath, keepIndices);

            var removedNames = sparseIndices.Select(i => headers[i]);
            foreach (var name in removedNames)
            {
                write(CoreMessage.Warning($"Sparse column '{name}' excluded (>{threshold:P0} missing values)"));
            }

            return tempPath;
        }
        catch
        {
            return filePath; // Non-critical, continue with original
        }
    }

    /// <summary>
    /// Removes constant columns (all values identical) from CSV before InferColumns.
    /// Constant columns provide zero predictive signal and waste compute resources.
    /// Returns original path if no constant columns found.
    /// An empty cell is a value like any other: a column that holds one value in some rows and nothing in the
    /// rest varies — whether the value is there can be the signal, and the search adds a missing-value indicator
    /// for such a column. A column with no value at all is not this rule's (the sparse rule reads it).
    /// «All values» means every row: the first rows of an ordered file can agree on a column the rest
    /// varies (data appended after the original training rows), and a head sample threw that column's
    /// signal away. The scan stops as soon as every column has shown two values.
    /// </summary>
    public static string RemoveConstantColumns(
        string filePath, string? labelColumn, Action<string>? log = null, IEnumerable<string>? protectedColumns = null)
    {
        // Two values, or one value and an empty cell: the column is not constant, and no later row can make it so.
        static bool Varies(HashSet<string> values, bool hasGap) => values.Count >= 2 || (values.Count == 1 && hasGap);

        var write = log ?? NoLog;
        var keep = ProtectedSet(labelColumn, protectedColumns);
        try
        {

            string? headerLine;
            string[] headers;
            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                headerLine = reader.ReadLine();
                if (headerLine == null) return filePath;
                headers = ParseCsvLine(headerLine);
            }

            if (headers.Length <= 1) return filePath;

            // Track unique values per column — two are enough to rule a column out, and an empty cell beside a value is one
            var uniqueValues = new HashSet<string>[headers.Length];
            var hasGap = new bool[headers.Length];
            for (int i = 0; i < headers.Length; i++)
                uniqueValues[i] = new HashSet<string>();

            int totalRows = 0;
            int varying = 0;

            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                reader.ReadLine(); // skip header
                string? line;
                while (varying < headers.Length && (line = reader.ReadLine()) != null)
                {
                    // A blank line of a table is not a row, so it is not a row of empty cells either.
                    if (!TableRows.IsRow(line, headers.Length))
                        continue;

                    totalRows++;
                    var fields = ParseCsvLine(line);
                    for (int i = 0; i < headers.Length; i++)
                    {
                        if (Varies(uniqueValues[i], hasGap[i]))
                            continue;

                        // A row that ends before this column leaves its cell empty.
                        var value = i < fields.Length ? fields[i].Trim() : string.Empty;
                        if (string.IsNullOrEmpty(value))
                            hasGap[i] = true;
                        else
                            uniqueValues[i].Add(value);

                        if (Varies(uniqueValues[i], hasGap[i]))
                            varying++;
                    }
                }
            }

            if (totalRows == 0) return filePath;

            // Identify constant columns (the same value in every row; skip label & missing-only columns)
            var constantIndices = new HashSet<int>();
            for (int i = 0; i < headers.Length; i++)
            {
                if (uniqueValues[i].Count == 1 && !hasGap[i])
                {
                    // Never the label or a column claimed for a role
                    if (keep.Contains(headers[i].Trim()))
                        continue;

                    constantIndices.Add(i);
                }
            }

            if (constantIndices.Count == 0) return filePath;

            // Create new CSV without constant columns
            var tempPath = ScratchFiles.New("mloop_noconst_", Path.GetExtension(filePath));
            var keepIndices = Enumerable.Range(0, headers.Length).Except(constantIndices).ToArray();

            WriteColumns(filePath, tempPath, keepIndices);

            var removedNames = constantIndices.Select(i => headers[i]);
            foreach (var name in removedNames)
            {
                write(CoreMessage.Warning($"Constant column '{name}' excluded (all values identical)"));
            }

            return tempPath;
        }
        catch
        {
            return filePath; // Non-critical, continue with original
        }
    }

    /// <summary>
    /// Removes columns whose every non-empty value is a JSON list or object — the form a Parquet or
    /// JSON list column takes in a table. Such a column was read as text and featurized as TF-IDF
    /// over brackets and digits (or, distinct and without spaces, called an identifier); it is
    /// neither. Its contents need unpacking into rows or columns before a model can read them.
    /// </summary>
    /// <param name="filePath">The CSV to read.</param>
    /// <param name="labelColumn">The label, never removed here (a structured label is refused with its own message).</param>
    /// <param name="protectedColumns">Columns claimed for a purpose of their own; never removed.</param>
    /// <param name="log">Where each removal is announced.</param>
    /// <returns>A temp copy without the structured columns, or <paramref name="filePath"/> when there are none.</returns>
    public static string RemoveStructuredColumns(
        string filePath, string? labelColumn, IEnumerable<string>? protectedColumns = null, Action<string>? log = null)
    {
        var write = log ?? NoLog;
        try
        {
            string[] headers;
            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                var headerLine = reader.ReadLine();
                if (headerLine == null) return filePath;
                headers = ParseCsvLine(headerLine);
            }

            var protectedSet = new HashSet<string>(protectedColumns ?? [], StringComparer.OrdinalIgnoreCase);
            if (!string.IsNullOrEmpty(labelColumn)) protectedSet.Add(labelColumn);

            // Candidate until a value disqualifies it; it qualifies only if it carried some value.
            var candidate = headers.Select(h => !protectedSet.Contains(h.Trim())).ToArray();
            var sawValue = new bool[headers.Length];

            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                reader.ReadLine(); // skip header
                string? line;
                while ((line = reader.ReadLine()) != null && candidate.Any(c => c))
                {
                    var fields = ParseCsvLine(line);
                    for (int i = 0; i < headers.Length; i++)
                    {
                        if (!candidate[i]) continue;
                        var value = i < fields.Length ? fields[i] : string.Empty;
                        if (string.IsNullOrWhiteSpace(value)) continue;
                        if (StructuredValue.Is(value)) sawValue[i] = true;
                        else candidate[i] = false;
                    }
                }
            }

            var structured = Enumerable.Range(0, headers.Length).Where(i => candidate[i] && sawValue[i]).ToList();
            if (structured.Count == 0) return filePath;

            var tempPath = WriteWithoutColumns(filePath, structured, "mloop_nostruct_");
            foreach (var idx in structured)
                write(CoreMessage.Warning($"Column '{headers[idx]}' holds a list or record in every row and is not read as a feature — unpack it into rows or columns first"));
            return tempPath;
        }
        catch
        {
            return filePath; // Non-critical, continue with original
        }
    }

    /// <summary>
    /// Fewer data rows than this and identifier detection does not run: with a handful of rows every
    /// categorical column is all-distinct, so the rule has nothing to say yet.
    /// </summary>
    public const int IdentifierDetectionMinimumRows = 20;

    /// <summary>
    /// Removes identifier columns from CSV before InferColumns: text columns in which every row
    /// carries its own distinct, whitespace-free value — a customer id, an order number, a UUID.
    /// Returns the original path when nothing qualifies.
    /// </summary>
    /// <remarks>
    /// <para>
    /// ML.NET's own purpose inference already classifies such a column as <c>Ignore</c> (a text
    /// column at ≥ 0.9 cardinality with no spaces), but <c>TrainingRunner.BuildColumnInformation</c>
    /// declares every text column a text feature, so the id was featurized as TF-IDF n-grams: pure
    /// noise on a real dataset, and a leak path whenever the id encodes anything about the label.
    /// Dropping it here, in the same chain as DateTime/sparse/constant, keeps the decision on the
    /// one authority every slice consumes (<see cref="DetermineExcludedColumns"/>).
    /// </para>
    /// <para>
    /// The rule is deliberately narrow. A numeric column is never an identifier here — measurements
    /// are routinely distinct per row, and sequential integer ids are reported by the monotonic
    /// warning instead. A value containing whitespace disqualifies the column: free text is
    /// distinct per row too, and it is a feature. A single duplicate disqualifies it: "one row per
    /// entity" is the property being detected, not high cardinality. And the whole file is read, not
    /// a sample — the first 200 rows of a sorted file can be all-distinct in a column that repeats
    /// further down.
    /// </para>
    /// <para>
    /// <paramref name="protectedColumns"/> names columns the caller has claimed for a purpose of
    /// its own — a ranking group, a recommendation user/item, a column the user typed an explicit
    /// override for. Those are never dropped: an explicit intent outranks a heuristic.
    /// </para>
    /// </remarks>
    public static string RemoveIdentifierColumns(
        string filePath, string? labelColumn, IEnumerable<string>? protectedColumns = null, Action<string>? log = null)
    {
        var write = log ?? NoLog;
        try
        {
            string[] headers;
            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                var headerLine = reader.ReadLine();
                if (headerLine == null) return filePath;
                headers = ParseCsvLine(headerLine);
            }

            if (headers.Length <= 1) return filePath;

            var protectedSet = new HashSet<string>(protectedColumns ?? [], StringComparer.OrdinalIgnoreCase);
            if (!string.IsNullOrEmpty(labelColumn)) protectedSet.Add(labelColumn);

            // A null entry means the column is out of the running — protected, or disqualified by a
            // value it carried. A live entry accumulates the distinct values seen so far.
            var distinct = new HashSet<string>?[headers.Length];
            for (int i = 0; i < headers.Length; i++)
            {
                distinct[i] = protectedSet.Contains(headers[i].Trim()) ? null : new HashSet<string>(StringComparer.Ordinal);
            }

            int totalRows = 0;
            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                reader.ReadLine(); // skip header
                string? line;
                while ((line = reader.ReadLine()) != null)
                {
                    totalRows++;
                    var fields = ParseCsvLine(line);
                    for (int i = 0; i < headers.Length; i++)
                    {
                        var seen = distinct[i];
                        if (seen is null) continue;

                        var value = i < fields.Length ? fields[i].Trim() : string.Empty;
                        if (value.Length == 0
                            || value.Any(char.IsWhiteSpace)
                            || double.TryParse(value, System.Globalization.NumberStyles.Float,
                                               System.Globalization.CultureInfo.InvariantCulture, out _)
                            || !seen.Add(value))
                        {
                            distinct[i] = null;
                        }
                    }
                }
            }

            if (totalRows < IdentifierDetectionMinimumRows) return filePath;

            var identifierIndices = Enumerable.Range(0, headers.Length)
                .Where(i => distinct[i] is { } seen && seen.Count == totalRows)
                .ToList();

            if (identifierIndices.Count == 0) return filePath;

            var tempPath = WriteWithoutColumns(filePath, identifierIndices, "mloop_noid_");

            foreach (var idx in identifierIndices)
            {
                write(CoreMessage.Warning($"Identifier column '{headers[idx]}' excluded (distinct in every row)"));
            }

            return tempPath;
        }
        catch
        {
            return filePath; // Non-critical, continue with original
        }
    }

    /// <summary>
    /// Writes <paramref name="filePath"/> to a fresh UTF-8 BOM temp file with the given column
    /// indices dropped from every line, and returns that temp path.
    /// </summary>
    private static string WriteWithoutColumns(string filePath, IReadOnlyCollection<int> dropIndices, string tempPrefix)
    {
        var tempPath = ScratchFiles.New(tempPrefix, Path.GetExtension(filePath));
        var headerCount = ParseCsvLine(File.ReadLines(filePath, System.Text.Encoding.UTF8).First()).Length;
        var keepIndices = Enumerable.Range(0, headerCount).Except(dropIndices).ToArray();

        WriteColumns(filePath, tempPath, keepIndices);

        return tempPath;
    }

    /// <summary>
    /// Detects columns where the majority of values are numeric but a minority contain text.
    /// InferColumns may classify these as Text, leading to TF-IDF featurization and schema mismatches.
    /// Emits warnings suggesting column_overrides for affected columns.
    /// </summary>
    public static List<string> WarnMixedTypeColumns(string filePath, string? labelColumn, Action<string>? log = null)
    {
        var mixedColumns = new List<string>();

        try
        {
            using var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            var headerLine = reader.ReadLine();
            if (headerLine == null) return mixedColumns;

            var headers = ParseCsvLine(headerLine);
            var labelLower = labelColumn?.Trim().ToLowerInvariant();

            var numericCount = new int[headers.Length];
            var textCount = new int[headers.Length];
            var totalCount = 0;
            const int maxScanRows = 2000;

            string? line;
            while ((line = reader.ReadLine()) != null && totalCount < maxScanRows)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                var fields = ParseCsvLine(line);
                totalCount++;

                for (int i = 0; i < Math.Min(fields.Length, headers.Length); i++)
                {
                    var value = fields[i].Trim();
                    // NA, N/A, ? and NaN load as missing numbers, as an empty cell does
                    if (string.IsNullOrEmpty(value) || value is "?" || value.ToUpperInvariant() is "NA" or "N/A" or "NAN") continue;

                    // Try parse as number (handles "1000", "3.14", "-5", etc.)
                    if (double.TryParse(value, System.Globalization.NumberStyles.Any,
                        System.Globalization.CultureInfo.InvariantCulture, out _))
                    {
                        numericCount[i]++;
                    }
                    else
                    {
                        textCount[i]++;
                    }
                }
            }

            if (totalCount < 10) return mixedColumns;

            var write = log ?? NoLog;

            for (int i = 0; i < headers.Length; i++)
            {
                var header = headers[i].Trim();
                if (string.IsNullOrEmpty(header)) continue;
                if (labelLower != null && header.ToLowerInvariant() == labelLower) continue;

                var total = numericCount[i] + textCount[i];
                if (total < 10) continue;

                var numericRatio = (double)numericCount[i] / total;

                // "Mostly numeric" = >80% numeric AND has some text values
                if (numericRatio > 0.80 && numericRatio < 1.0 && textCount[i] >= 2)
                {
                    mixedColumns.Add(header);
                    write(CoreMessage.Warning($"Column '{header}' is {numericRatio:P0} numeric with {textCount[i]} text values — " +
                          $"may cause type misdetection. Consider adding column_overrides: {{ {header}: numeric }}"));
                }
            }
        }
        catch
        {
            // Non-critical diagnostic, don't fail the pipeline
        }

        return mixedColumns;
    }

    /// <summary>
    /// Simple CSV line parser that handles quoted fields.
    /// </summary>
    /// <summary>
    /// Converts a String label column to Boolean for binary classification.
    /// Maps unique label values alphabetically: first → false, second → true.
    /// e.g., "NG"/"OK" → NG=false, OK=true; "Fail"/"Pass" → Fail=false, Pass=true
    /// </summary>
    private IDataView ConvertStringLabelToBoolean(IDataView dataView, string labelColumn)
    {
        var (converted, meanings) = BinaryLabelConversion.ToBoolean(_mlContext, dataView, labelColumn);
        if (meanings is null)
            return dataView; // Not binary, return as-is

        // One loader reads both partitions of a run: the statement is about the file's label, so it is made once.
        var said = string.Join(", ", meanings.OrderBy(m => m.Value).Select(m => $"'{m.Key}' → {m.Value}"));
        if (_announcedOnce.Add($"label|{said}"))
            _log($"[Info] Converting label: {said}");
        return converted;
    }

    /// <summary>
    /// One CSV line's fields. Delegates to <see cref="Prediction.CsvFieldParser"/> so the removal
    /// chain reads a row exactly the way the rest of the product does — this was a second
    /// quote-aware parser, agreeing with the first on every well-formed line and differing only on
    /// a stray mid-field quote, which is the kind of difference nobody finds until it matters.
    /// </summary>
    private static string[] ParseCsvLine(string line) => Prediction.CsvFieldParser.ParseFields(line);

    /// <summary>
    /// Writes <paramref name="source"/> to <paramref name="target"/> keeping only the columns at
    /// <paramref name="keepIndices"/> — the one way every removal rule here rewrites a file, a line at a time.
    /// </summary>
    private static void WriteColumns(string source, string target, int[] keepIndices)
    {
        using var writer = new StreamWriter(target, false, new System.Text.UTF8Encoding(true));
        foreach (var line in File.ReadLines(source, System.Text.Encoding.UTF8))
        {
            var fields = ParseCsvLine(line);
            writer.WriteLine(Prediction.CsvFieldParser.FormatLine(keepIndices.Where(idx => idx < fields.Length).Select(idx => fields[idx])));
        }
    }

    /// <summary>
    /// Ensures the CSV file has UTF-8 BOM for ML.NET compatibility.
    /// ML.NET's InferColumns doesn't have encoding parameters and relies on BOM detection.
    /// Detects encoding (UTF-8, CP949, EUC-KR) and converts to UTF-8 with BOM if needed.
    /// </summary>
    private string EnsureUtf8Bom(string filePath)
    {
        var (convertedPath, detection) = EncodingDetector.ConvertToUtf8WithBom(filePath);

        if (detection.WasConverted && detection.EncodingName != "UTF-8")
        {
            _log($"[Info] Converted {detection.EncodingName} → UTF-8: {Path.GetFileName(filePath)}");
        }

        return convertedPath;
    }

    /// <summary>
    /// Warns if the CSV file appears to have no header row (first row looks like data).
    /// Detection heuristic: all fields in the first row are numeric.
    /// </summary>
    private void WarnIfHeaderless(string filePath)
    {
        if (IsLikelyHeaderless(filePath))
        {
            _log(CoreMessage.Warning("Possible headerless CSV detected: first row appears to be data (all numeric values)."));
            _log(CoreMessage.Warning("ML.NET will treat the first row as column names, which may cause incorrect results."));
            _log("[Info] Solution: Add a header row with column names (e.g., Feature1,Feature2,...,Label).");
        }
    }

    /// <summary>
    /// Determines if a CSV file likely has no header row.
    /// Returns true if all fields in the first row are numeric (int/float/double).
    /// </summary>
    public static bool IsLikelyHeaderless(string filePath)
    {
        try
        {
            string? firstLine;
            string? secondLine;
            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                firstLine = reader.ReadLine();
                secondLine = reader.ReadLine();
            }

            if (string.IsNullOrEmpty(firstLine)) return false;

            var fields = ParseCsvLine(firstLine);
            if (fields.Length < 2) return false; // Too few fields to judge

            // Check if ALL fields in the first row are numeric
            var allNumeric = fields.All(f =>
                !string.IsNullOrWhiteSpace(f) && double.TryParse(f.Trim(), System.Globalization.NumberStyles.Any,
                    System.Globalization.CultureInfo.InvariantCulture, out _));

            if (!allNumeric) return false;

            // Additional check: if second row exists and has same pattern, more confident
            if (string.IsNullOrEmpty(secondLine)) return true; // Only one row, but all numeric = suspicious

            var secondFields = ParseCsvLine(secondLine);

            // If both rows have same field count and both all-numeric, very likely headerless
            return secondFields.Length == fields.Length;
        }
        catch
        {
            return false;
        }
    }

    public static string RemoveIndexColumns(string filePath, Action<string>? log = null)
    {
        var write = log ?? NoLog;
        try
        {
            string? firstLine;
            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                firstLine = reader.ReadLine();
            }

            if (string.IsNullOrEmpty(firstLine)) return filePath;

            var headers = ParseCsvLine(firstLine);
            var indexColumns = new List<int>();

            for (int i = 0; i < headers.Length; i++)
            {
                if (IsLikelyIndexColumn(headers[i]))
                {
                    indexColumns.Add(i);
                }
            }

            if (indexColumns.Count == 0) return filePath;

            // Create temp file without the index columns
            var tempPath = ScratchFiles.New("mloop_noidx_", Path.GetExtension(filePath));
            var keepIndices = Enumerable.Range(0, headers.Length).Except(indexColumns).ToArray();

            WriteColumns(filePath, tempPath, keepIndices);

            var removedNames = indexColumns.Select(i => string.IsNullOrWhiteSpace(headers[i]) ? "(empty)" : headers[i]);
            write($"[Info] Removed index column(s): {string.Join(", ", removedNames)}");
            return tempPath;
        }
        catch
        {
            return filePath; // Non-critical, continue with original
        }
    }

    /// <summary>
    /// Removes columns the trained schema marked as "Exclude" (DateTime / constant / sparse) from a
    /// prediction or evaluation CSV. Deterministic — driven by the training-time analysis passed in
    /// <paramref name="excludedColumnNames"/>, not by the current file's data — so predict and evaluate
    /// reproduce the same feature set the model was fitted on (avoids the dimension-mismatch class).
    /// Returns the original path when nothing is excluded, otherwise a UTF-8 BOM temp file.
    /// </summary>
    public static string RemoveExcludedColumns(string filePath, IEnumerable<string> excludedColumnNames, Action<string>? log = null)
    {
        var excluded = new HashSet<string>(excludedColumnNames, StringComparer.OrdinalIgnoreCase);
        if (excluded.Count == 0) return filePath;

        var write = log ?? NoLog;
        try
        {
            string? firstLine;
            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                firstLine = reader.ReadLine();
            }
            if (string.IsNullOrEmpty(firstLine)) return filePath;

            var headers = ParseCsvLine(firstLine);
            var excludeIndices = new List<int>();
            for (int i = 0; i < headers.Length; i++)
            {
                if (excluded.Contains(headers[i].Trim()))
                    excludeIndices.Add(i);
            }
            if (excludeIndices.Count == 0) return filePath;

            var tempPath = ScratchFiles.New("mloop_noexcl_", Path.GetExtension(filePath));
            var keepIndices = Enumerable.Range(0, headers.Length).Except(excludeIndices).ToArray();

            WriteColumns(filePath, tempPath, keepIndices);

            write($"[Info] Removed excluded column(s): {string.Join(", ", excludeIndices.Select(i => headers[i]))}");
            return tempPath;
        }
        catch
        {
            return filePath; // Non-critical, continue with original
        }
    }

    /// <summary>
    /// Puts the columns of a prediction or evaluation file in the order the model was trained on. The loader merges the
    /// file's numeric columns into one feature vector by position, so a file that carries the same columns in another
    /// order (an export from another system, a column moved to the front) fed every slot the wrong column and the model
    /// answered without a word - 116 of 120 rows different from the same rows in the training order. The columns the
    /// schema names come first, in its order; the file's other columns follow in theirs. Returns the original path when
    /// the schema's columns already stand in its order (or fewer than two are in the file), otherwise a UTF-8 BOM temp file.
    /// </summary>
    public static string ReorderColumnsToSchema(string filePath, IReadOnlyList<string> schemaOrder, Action<string>? log = null)
    {
        var write = log ?? NoLog;
        try
        {
            string? firstLine;
            using (var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
                firstLine = reader.ReadLine();
            if (string.IsNullOrEmpty(firstLine)) return filePath;

            var headers = ParseCsvLine(firstLine).Select(h => h.Trim()).ToArray();
            var inSchemaOrder = new List<int>();
            var taken = new HashSet<int>();
            foreach (var name in schemaOrder)
            {
                var index = Array.FindIndex(headers, h => h.Equals(name, StringComparison.OrdinalIgnoreCase));
                if (index >= 0 && taken.Add(index))
                    inSchemaOrder.Add(index);
            }
            if (inSchemaOrder.Count < 2 || inSchemaOrder.SequenceEqual(inSchemaOrder.Order()))
                return filePath;

            var keep = inSchemaOrder.Concat(Enumerable.Range(0, headers.Length).Where(i => !taken.Contains(i))).ToArray();
            var tempPath = ScratchFiles.New("mloop_reorder_", Path.GetExtension(filePath));
            WriteColumns(filePath, tempPath, keep);
            write($"[Info] Reordered the columns to the order the model was trained on: {string.Join(", ", inSchemaOrder.Select(i => headers[i]))}");
            return tempPath;
        }
        catch
        {
            return filePath; // Non-critical, continue with original
        }
    }

    /// <summary>
    /// The single authority for "which columns does featurization drop?" — DateTime, sparse,
    /// constant, and identifier, in the exact order and with the exact semantics
    /// <see cref="LoadData"/> applies them.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The decision is data-dependent, so recomputing it per data slice is unsound: a near-constant
    /// column (two distinct values across the full file, one of them in only a handful of rows) is
    /// constant inside one train/test partition and not the other. Each slice then produces a
    /// different feature width, and the pipeline fitted on one width fails on the other with
    /// "Schema mismatch for feature column 'Features': expected Vector&lt;Single, N&gt;, got
    /// Vector&lt;Single, N-1&gt;". The cure is to decide once, here, and hand the result to every
    /// downstream slice — training partitions via <see cref="LoadData"/>'s
    /// <c>featureExclusions</c> argument, prediction/evaluation via the saved schema and
    /// <see cref="RemoveExcludedColumns"/>.
    /// </para>
    /// <para>
    /// Implemented by running the real removal chain and diffing headers rather than by
    /// re-deriving the rules: a second implementation of "what counts as constant" is exactly the
    /// drift this method exists to remove.
    /// </para>
    /// </remarks>
    /// <param name="filePath">The full training file — the deciding slice.</param>
    /// <param name="labelColumn">The label, which no rule ever drops.</param>
    /// <param name="log">Where the chain narrates each drop; null discards the narration.</param>
    /// <param name="protectedColumns">
    /// Columns the caller has claimed for a purpose of its own (ranking group, recommendation
    /// user/item, the weight, an explicit column override). No rule removes one: each is a heuristic
    /// about features, and a stated role outranks a guess about the data.
    /// </param>
    /// <returns>Excluded column names paired with the reason, in removal order. Empty when nothing is dropped.</returns>
    public static IReadOnlyList<ExcludedColumn> DetermineExcludedColumns(
        string filePath, string? labelColumn, Action<string>? log = null, IEnumerable<string>? protectedColumns = null)
    {
        var temps = new List<string>();
        try
        {
            var beforeStructured = ReadCsvHeaders(filePath);

            var afterStructuredPath = Track(RemoveStructuredColumns(filePath, labelColumn, protectedColumns, log));
            var beforeDateTime = ReadCsvHeaders(afterStructuredPath);

            var afterDateTimePath = Track(RemoveDateTimeColumns(afterStructuredPath, labelColumn, log, protectedColumns));
            var afterDateTime = ReadCsvHeaders(afterDateTimePath);

            var afterSparsePath = Track(RemoveSparseColumns(afterDateTimePath, labelColumn, log: log, protectedColumns: protectedColumns));
            var afterSparse = ReadCsvHeaders(afterSparsePath);

            var afterConstantPath = Track(RemoveConstantColumns(afterSparsePath, labelColumn, log, protectedColumns));
            var afterConstant = ReadCsvHeaders(afterConstantPath);

            var afterIdentifierPath = Track(RemoveIdentifierColumns(afterConstantPath, labelColumn, protectedColumns, log));
            var afterIdentifier = ReadCsvHeaders(afterIdentifierPath);

            var excluded = new List<ExcludedColumn>();
            excluded.AddRange(Dropped(beforeStructured, beforeDateTime, SchemaDataTypes.ExcludedStructured));
            excluded.AddRange(Dropped(beforeDateTime, afterDateTime, SchemaDataTypes.ExcludedDateTime));
            excluded.AddRange(Dropped(afterDateTime, afterSparse, SchemaDataTypes.ExcludedSparse));
            excluded.AddRange(Dropped(afterSparse, afterConstant, SchemaDataTypes.ExcludedConstant));
            excluded.AddRange(Dropped(afterConstant, afterIdentifier, SchemaDataTypes.ExcludedIdentifier));
            return excluded;

            string Track(string path)
            {
                if (path != filePath && !temps.Contains(path)) temps.Add(path);
                return path;
            }

            static IEnumerable<ExcludedColumn> Dropped(string[] before, string[] after, string reason)
            {
                var kept = new HashSet<string>(after, StringComparer.Ordinal);
                return before.Where(name => !kept.Contains(name))
                             .Select(name => new ExcludedColumn(name, reason));
            }
        }
        catch
        {
            // Non-critical: an unreadable file simply means "nothing decided here" — LoadData's own
            // guarded passes will surface the real failure.
            return Array.Empty<ExcludedColumn>();
        }
        finally
        {
            foreach (var temp in temps)
                ScratchFiles.Release(temp);
        }
    }

    /// <summary>
    /// Determines if a column name is likely an auto-generated index column.
    /// Matches: empty/whitespace names, "Unnamed: N" (pandas), "Unnamed".
    /// Does NOT match common feature names like "id", "index" as they may be intentional.
    /// </summary>
    public static bool IsLikelyIndexColumn(string columnName)
    {
        // Pattern 1: Empty or whitespace-only name (pandas df.to_csv() with index=True default)
        if (string.IsNullOrWhiteSpace(columnName))
            return true;

        // Pattern 2: Pandas "Unnamed: 0", "Unnamed: 1", etc.
        if (columnName.StartsWith("Unnamed:", StringComparison.OrdinalIgnoreCase) ||
            columnName.Equals("Unnamed", StringComparison.OrdinalIgnoreCase))
            return true;

        return false;
    }

    /// <summary>
    /// Detects columns that are strictly monotonically increasing integers.
    /// These are likely ID/index columns that would cause overfitting if used as features.
    /// Samples up to first 100 data rows for performance.
    /// </summary>
    public static List<string> DetectMonotonicColumns(string filePath, string? labelColumn)
    {
        var result = new List<string>();
        const int minRows = 5;
        const int maxSampleRows = 100;

        try
        {
            // Records, not lines: a quoted field with line breaks is one row, whether or not the file was folded first.
            var records = TableRows.ReadRecords(filePath, maxSampleRows, includeHeader: true).ToList();
            if (records.Count < minRows + 1) return result; // Need header + at least minRows data

            var headers = records[0];
            var dataRows = records.Skip(1).ToList();

            for (int col = 0; col < headers.Length; col++)
            {
                var colName = headers[col].Trim();

                // An index column of a dataframe (empty name, "Unnamed: 0") is removed before training, so it is not read as a feature -
                // naming it with advice to drop it said the opposite of what the run then did, and printed an empty name.
                if (IsLikelyIndexColumn(colName))
                    continue;

                // Skip label column
                if (!string.IsNullOrEmpty(labelColumn) &&
                    colName.Equals(labelColumn, StringComparison.OrdinalIgnoreCase))
                    continue;

                // Check if all values are integers and strictly increasing
                bool isMonotonic = true;
                long? prevValue = null;

                foreach (var fields in dataRows)
                {
                    if (col >= fields.Length || !long.TryParse(fields[col].Trim(), System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var value))
                    {
                        isMonotonic = false;
                        break;
                    }

                    if (prevValue.HasValue && value <= prevValue.Value)
                    {
                        isMonotonic = false;
                        break;
                    }
                    prevValue = value;
                }

                if (isMonotonic && prevValue.HasValue)
                {
                    result.Add(colName);
                }
            }
        }
        catch
        {
            // Non-critical, return empty
        }

        return result;
    }

    /// <summary>
    /// Flattens multi-line quoted fields in CSV data by replacing newlines with spaces.
    /// ML.NET's TextLoader treats physical newlines as record boundaries even inside
    /// RFC 4180 quoted fields. This normalizes such fields to single-line representation.
    /// Uses a quick-check scan: if no line ends inside a quoted field, returns the original path. The file is read in the encoding it is
    /// written in (a CP949 export keeps its Korean) and the copy is UTF-8.
    /// </summary>
    /// <remarks>
    /// A quote opens a quoted field only where a field starts - at the start of a record or right after a delimiter - as the readers
    /// that follow (CsvHelper, ML.NET's TextLoader) take it; a quote inside an unquoted field (<c>12" pipe</c>) is part of the text.
    /// Counting every quote took such a text for the start of a quoted field and joined the rest of the file into one record.
    /// </remarks>
    /// <param name="filePath">The file to read - possibly a converted or composed copy of what the user gave.</param>
    /// <param name="log">Where the narration goes.</param>
    /// <param name="reportedAs">The file the user gave when <paramref name="filePath"/> is a copy made of it, for the refusal's message.</param>
    /// <exception cref="UnterminatedQuoteException">A quoted field opens and the file ends inside it.</exception>
    public static string FlattenMultiLineQuotedFields(string filePath, Action<string>? log = null, string? reportedAs = null)
    {
        var write = log ?? NoLog;

        // Quick check: does any physical line end inside a quoted field? If none does, there are no multiline quoted fields.
        // A quote still open at the end of the file is a field that never closes: refused, not joined into one record.
        bool hasMultiLine = false;
        using (var reader = EncodingDetector.OpenReader(filePath))
        {
            string? line;
            var inQuote = false;
            var fieldStart = true;
            var delimiter = FileDelimiter(filePath);
            long lineNumber = 0, recordStartLine = 1;
            while ((line = reader.ReadLine()) != null)
            {
                lineNumber++;
                if (!inQuote)
                {
                    recordStartLine = lineNumber;
                    fieldStart = true;
                }
                AdvanceQuoteState(line, delimiter, ref inQuote, ref fieldStart, lineNumber == 1);
                if (inQuote)
                    hasMultiLine = true;
            }
            if (inQuote)
                throw new UnterminatedQuoteException(
                    $"{Path.GetFileName(reportedAs ?? filePath)}: the quoted field that opens on line {recordStartLine} is never closed, so it takes in " +
                    $"the {lineNumber - recordStartLine} line(s) after it, to the end of the file. Close the quote - a quote that is part of the text " +
                    "is written as \"\" inside a quoted field.");
        }

        if (!hasMultiLine) return filePath;

        // Multiline quoted fields detected — rebuild CSV with flattened fields.
        var tempPath = ScratchFiles.New("mloop_flatdata_", Path.GetExtension(filePath));
        int flattenedCount = 0;

        using (var reader = EncodingDetector.OpenReader(filePath))
        using (var writer = new StreamWriter(tempPath, false, new System.Text.UTF8Encoding(true)))
        {
            var lineBuilder = new System.Text.StringBuilder();
            bool inQuote = false;
            bool fieldStart = true;
            bool firstLine = true;
            var delimiter = FileDelimiter(filePath);

            string? physicalLine;
            while ((physicalLine = reader.ReadLine()) != null)
            {
                if (!inQuote)
                {
                    lineBuilder.Clear();
                    lineBuilder.Append(physicalLine);
                }
                else
                {
                    // Continuation of a multiline quoted field: the line break is read as one space (LineBreaks)
                    lineBuilder.Append(LineBreaks.Joiner);
                    lineBuilder.Append(physicalLine);
                }

                // Track quote state across this physical line
                if (!inQuote)
                    fieldStart = true;
                AdvanceQuoteState(physicalLine, delimiter, ref inQuote, ref fieldStart, firstLine);
                firstLine = false;

                if (!inQuote)
                {
                    if (lineBuilder.Length > physicalLine.Length)
                    {
                        flattenedCount++;
                    }
                    writer.WriteLine(lineBuilder.ToString());
                }
            }

            // (A quote still open at the end of the file was refused above.)
        }

        write($"[Info] Flattened {flattenedCount} multi-line quoted field(s) in CSV data: {Path.GetFileName(filePath)}");
        return tempPath;
    }

    /// <summary>
    /// The delimiter a file separates its fields with, read from its first lines (a header may itself span lines): whichever of comma,
    /// semicolon, tab and bar they hold most of (a tie is the comma), or none for lines that hold none of them - a file of one column,
    /// where a field starts only at the start of a line.
    /// </summary>
    private static char FileDelimiter(string filePath)
    {
        var counts = new Dictionary<char, int> { [','] = 0, [';'] = 0, ['\t'] = 0, ['|'] = 0 };
        using var reader = EncodingDetector.OpenReader(filePath);
        for (var i = 0; i < 5 && reader.ReadLine() is { } line; i++)
        {
            foreach (var c in line)
            {
                if (counts.ContainsKey(c))
                    counts[c]++;
            }
        }
        var best = counts.MaxBy(kv => kv.Value);
        return best.Value > 0 ? best.Key : '\0';
    }

    /// <summary>
    /// Moves the quote state over one physical line. A quote opens a quoted field only at the start of a field (white space in front
    /// of it is skipped, as a reader that trims does); inside a quoted field a doubled quote is a quote of the text and a single one
    /// closes it, after which the rest of the field is plain text.
    /// </summary>
    private static void AdvanceQuoteState(string line, char delimiter, ref bool inQuote, ref bool fieldStart, bool firstLine)
    {
        for (var i = 0; i < line.Length; i++)
        {
            var c = line[i];
            if (inQuote)
            {
                if (c != '"')
                    continue;
                if (i + 1 < line.Length && line[i + 1] == '"')
                    i++; // an escaped quote
                else
                {
                    inQuote = false;
                    fieldStart = false;
                }
                continue;
            }
            if (c == '"' && fieldStart)
            {
                inQuote = true;
                continue;
            }
            if (c == '\uFEFF' && firstLine && i == 0)
                continue; // a byte-order mark is not part of the first field
            if (c is ' ' or '\t' && fieldStart)
                continue; // leading white space: the field has not started yet
            fieldStart = c == delimiter;
        }
    }

    /// <summary>
    /// Detects and normalizes multi-line quoted headers in CSV files.
    /// ML.NET's TextLoader and InferColumns do not support multi-line quoted headers.
    /// If newlines are found within quoted header fields, they are replaced with spaces.
    /// Returns the original path if no multi-line header is detected, or a temp file path otherwise.
    /// </summary>
    public static string FlattenMultiLineHeaders(string filePath, Action<string>? log = null)
    {
        var write = log ?? NoLog;
        // Quick check: read first line and see if quotes are unbalanced
        string? firstLine;
        using (var reader = EncodingDetector.OpenReader(filePath))
        {
            firstLine = reader.ReadLine();
        }

        if (string.IsNullOrEmpty(firstLine)) return filePath;

        // Does the first line end inside a quoted field? A quote opens one only at the start of a field (AdvanceQuoteState): a name
        // with an inch mark (Pipe 5" long) is text, and counting its quote took the lines under it for the rest of the header.
        var delimiter = FileDelimiter(filePath);
        var headerInQuote = false;
        var headerFieldStart = true;
        AdvanceQuoteState(firstLine, delimiter, ref headerInQuote, ref headerFieldStart, true);
        if (!headerInQuote)
        {
            // BUG-R2-07: Detect possible multi-row header pattern
            // Row1 has many duplicate values = likely category headers, not real column names
            DetectMultiRowHeaderPattern(filePath, firstLine, write);
            return filePath;
        }

        // Multi-line header detected - need to flatten
        var tempPath = ScratchFiles.New("mloop_flat_", Path.GetExtension(filePath));

        using (var reader = EncodingDetector.OpenReader(filePath))
        using (var writer = new StreamWriter(tempPath, false, new System.Text.UTF8Encoding(true)))
        {
            // Read and flatten the header (may span multiple physical lines)
            var headerBuilder = new System.Text.StringBuilder();
            bool inQuote = false;
            bool fieldStart = true;
            bool firstHeaderLine = true;
            long headerLines = 0;

            while (true)
            {
                var line = reader.ReadLine();
                if (line == null) break;
                headerLines++;

                if (headerBuilder.Length > 0) headerBuilder.Append(' ');
                headerBuilder.Append(line);

                AdvanceQuoteState(line, delimiter, ref inQuote, ref fieldStart, firstHeaderLine);
                firstHeaderLine = false;

                if (!inQuote) break;
            }

            if (inQuote)
                throw new UnterminatedQuoteException(
                    $"{Path.GetFileName(filePath)}: a quoted column name in the header row is never closed, so it takes in the {headerLines - 1} line(s) " +
                    "after it, to the end of the file. Close the quote - a quote that is part of the name is written as \"\" inside a quoted name.");

            writer.WriteLine(headerBuilder.ToString());

            // Copy remaining data lines as-is
            string? dataLine;
            while ((dataLine = reader.ReadLine()) != null)
            {
                writer.WriteLine(dataLine);
            }
        }

        write($"[Info] Flattened multi-line CSV headers: {Path.GetFileName(filePath)}");
        return tempPath;
    }

    /// <summary>
    /// Detects multi-row header pattern where Row 1 contains category names
    /// and Row 2 contains actual column names (common in Excel exports).
    /// Warns the user if detected.
    /// </summary>
    private static void DetectMultiRowHeaderPattern(string filePath, string firstLine, Action<string> write)
    {
        try
        {
            var row1Fields = ParseCsvLine(firstLine);
            if (row1Fields.Length < 3) return;

            var uniqueRow1 = new HashSet<string>(row1Fields, StringComparer.OrdinalIgnoreCase);

            // If Row1 has very few unique values relative to total columns,
            // it's likely a category header row (e.g., "Process, Process, Sensor, Sensor, Defects")
            var uniqueRatio = (double)uniqueRow1.Count / row1Fields.Length;
            if (uniqueRatio >= 0.5) return; // More than half unique — probably a real header

            // Read Row 2 to compare
            using var reader = new StreamReader(filePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            reader.ReadLine(); // skip Row 1
            var secondLine = reader.ReadLine();
            if (string.IsNullOrEmpty(secondLine)) return;

            var row2Fields = ParseCsvLine(secondLine);
            var uniqueRow2 = new HashSet<string>(row2Fields, StringComparer.OrdinalIgnoreCase);

            // If Row2 has significantly more unique values than Row1, confirm multi-row header
            if (uniqueRow2.Count > uniqueRow1.Count * 2)
            {
                write(CoreMessage.Warning($"Possible multi-row header detected: Row 1 has only {uniqueRow1.Count} unique values across {row1Fields.Length} columns."));
                write(CoreMessage.Warning($"Row 1 may be category headers (e.g., '{string.Join("', '", uniqueRow1.Take(3))}')."));
                write("[Info] MLoop expects a single header row. Please preprocess your CSV:");
                write("[Info]   1. Remove the first row manually, or");
                write("[Info]   2. Use: mloop prep run --drop-rows 1 --input data.csv --output clean.csv");
            }
        }
        catch
        {
            // Non-critical detection — ignore errors
        }
    }
}
