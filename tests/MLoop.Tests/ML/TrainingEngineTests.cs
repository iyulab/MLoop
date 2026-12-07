using System.Text.Json;
using MLoop.CLI.Infrastructure.FileSystem;
using MLoop.CLI.Infrastructure.ML;
using MLoop.Core.Models;
using MLoop.Core.Runtime;

namespace MLoop.Tests.ML;

public class TrainingEngineTests : IDisposable
{
    private readonly string _tempDir;

    public TrainingEngineTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), "mloop-te-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path.Combine(_tempDir, ".mloop"));
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    [Fact]
    public void Constructor_NullFileSystem_Throws()
    {
        var fs = new FileSystemManager();
        var discovery = new ProjectDiscovery(fs);
        var experimentStore = new ExperimentStore(fs, discovery, _tempDir);

        Assert.Throws<ArgumentNullException>(() =>
            new TrainingEngine(null!, experimentStore));
    }

    [Fact]
    public void Constructor_NullExperimentStore_Throws()
    {
        Assert.Throws<ArgumentNullException>(() =>
            new TrainingEngine(new FileSystemManager(), null!));
    }

    [Fact]
    public void Constructor_ValidArgs_DoesNotThrow()
    {
        var fs = new FileSystemManager();
        var discovery = new ProjectDiscovery(fs);
        var store = new ExperimentStore(fs, discovery, _tempDir);

        var engine = new TrainingEngine(fs, store);

        Assert.NotNull(engine);
    }

    #region CollectDataStats

    [Fact]
    public void CollectDataStats_BasicCsv_ReturnsCorrectCounts()
    {
        var csv = "Feature1,Feature2,Label\n1,2,A\n3,4,B\n5,6,C\n";
        var path = CreateCsv("basic.csv", csv);

        var (rowCount, colCount, hasText, classCount) = TrainingEngine.CollectDataStats(path, "Label", "multiclass-classification");

        Assert.Equal(3, rowCount);
        Assert.Equal(3, colCount);
        Assert.False(hasText);
        Assert.Equal(3, classCount); // A, B, C
    }

    [Fact]
    public void CollectDataStats_BlankLinesInATable_AreNotRows()
    {
        // The loaders skip a table's blank line, so the row count the time estimate is made from skips it too.
        var csv = "Feature1,Feature2,Label\n1,2,A\n\n3,4,B\n5,6,C\n\n\n";
        var path = CreateCsv("blank-lines.csv", csv);

        var (rowCount, _, _, classCount) = TrainingEngine.CollectDataStats(path, "Label", "multiclass-classification");

        Assert.Equal(3, rowCount);
        Assert.Equal(3, classCount);
    }

    [Fact]
    public void CollectDataStats_BinaryClassification_CountsClasses()
    {
        var csv = "Feature1,Label\n1,Positive\n2,Negative\n3,Positive\n";
        var path = CreateCsv("binary.csv", csv);

        var (_, _, _, classCount) = TrainingEngine.CollectDataStats(path, "Label", "binary-classification");

        Assert.Equal(2, classCount); // Positive, Negative
    }

    [Fact]
    public void CollectDataStats_MinorityClassBeyondFirst1000Rows_CountsAllClasses()
    {
        // D2: sorted data whose minority class appears only after row 1000. Class counting
        // must scan the full file, not just the first 1000 rows — otherwise a binary label is
        // misdetected as single-class (Label=["OK"]), corrupting time estimation and the
        // promotion quality gate's 1/N threshold.
        var sb = new System.Text.StringBuilder();
        sb.Append("Feature1,Label\n");
        for (int i = 0; i < 1200; i++) sb.Append($"{i},OK\n");
        for (int i = 0; i < 30; i++) sb.Append($"{i},NG\n");
        var path = CreateCsv("sorted-tail-minority.csv", sb.ToString());

        var (rowCount, _, _, classCount) = TrainingEngine.CollectDataStats(path, "Label", "binary-classification");

        Assert.Equal(1230, rowCount);
        Assert.Equal(2, classCount); // OK + NG — NG must not be missed despite being past row 1000
    }

    [Fact]
    public void CollectDataStats_Regression_ClassCountIsZero()
    {
        var csv = "Feature1,Label\n1,0.5\n2,1.5\n3,2.5\n";
        var path = CreateCsv("regression.csv", csv);

        var (_, _, _, classCount) = TrainingEngine.CollectDataStats(path, "Label", "regression");

        Assert.Equal(0, classCount); // regression has no classes
    }

    [Fact]
    public void CollectDataStats_TextFeatures_DetectsTextColumn()
    {
        // Long text with spaces in non-label columns triggers hasTextFeatures
        var longText = "This is a very long text description with multiple words";
        var csv = $"Feature1,Label\n\"{longText}\",A\n\"{longText}\",B\n";
        var path = CreateCsv("text.csv", csv);

        var (_, _, hasText, _) = TrainingEngine.CollectDataStats(path, "Label", "binary-classification");

        Assert.True(hasText);
    }

    [Fact]
    public void CollectDataStats_EmptyFile_ReturnsZeros()
    {
        var path = CreateCsv("empty.csv", "");

        var (rowCount, colCount, hasText, classCount) = TrainingEngine.CollectDataStats(path, "Label", "binary-classification");

        Assert.Equal(0, rowCount);
        Assert.Equal(0, colCount);
        Assert.False(hasText);
        Assert.Equal(0, classCount);
    }

    [Fact]
    public void CollectDataStats_HeaderOnly_ReturnsZeroRows()
    {
        var path = CreateCsv("header-only.csv", "Feature1,Feature2,Label\n");

        var (rowCount, colCount, _, _) = TrainingEngine.CollectDataStats(path, "Label", "binary-classification");

        Assert.Equal(0, rowCount);
        Assert.Equal(3, colCount);
    }

    #endregion

    #region Classes of a label

    /// <summary>The promotion floor reads a label's class count and majority share; how the classes are written does not change either.</summary>
    [Theory]
    [InlineData("a", "b", "c", "a")]
    [InlineData("1", "2", "3", "1.0")]
    public void A_label_has_the_same_shape_in_words_and_in_numbers(string common, string second, string third, string commonAgain)
    {
        var path = Path.Combine(_tempDir, "shape.csv");
        string[] labels = [.. Enumerable.Repeat(common, 5), commonAgain, second, second, third, ""];
        File.WriteAllLines(path, ["x,Label", .. labels.Select((l, i) => $"{i},{l}")]);
        string[] names = ["x", "Label"];
        var columns = new List<ColumnSchema>
        {
            new() { Name = "x", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
            new() { Name = "Label", DataType = common == "1" ? SchemaDataTypes.Numeric : SchemaDataTypes.Categorical, Purpose = "Label" },
        };

        TrainingEngine.CollectCompleteCategoricalValues(path, columns, names);
        TrainingEngine.RecordValueClasses(path, columns, names, "multiclass-classification");

        Assert.Equal(3, columns[1].UniqueValueCount);
        Assert.Equal(6 / 9.0, columns[1].MajorityClassRatio!.Value, 10);
    }

    [Fact]
    public void A_regression_label_has_no_classes_to_count()
    {
        var path = Path.Combine(_tempDir, "regression.csv");
        File.WriteAllLines(path, ["Label", "1", "1", "2"]);
        var columns = new List<ColumnSchema> { new() { Name = "Label", DataType = SchemaDataTypes.Numeric, Purpose = "Label" } };

        TrainingEngine.RecordValueClasses(path, columns, ["Label"], "regression");

        Assert.Null(columns[0].UniqueValueCount);
        Assert.Null(columns[0].MajorityClassRatio);
    }

    #endregion

    #region CollectCompleteCategoricalValues

    [Fact]
    public void CollectCompleteCategoricalValues_LabelColumn_ScansFullFileNotHeadSample()
    {
        // D2: the label's categorical values/count must reflect the full file. The 1000-row
        // head sample sees only "OK", so the label schema is seeded single-class; the complete
        // scan must correct it to {OK, NG} once "NG" appears later in sorted data — otherwise
        // the promotion quality gate derives a wrong 1/N threshold from UniqueValueCount.
        var sb = new System.Text.StringBuilder();
        sb.Append("Feature1,Label\n");
        for (int i = 0; i < 1200; i++) sb.Append($"{i},OK\n");
        for (int i = 0; i < 30; i++) sb.Append($"{i},NG\n");
        var path = CreateCsv("label-complete.csv", sb.ToString());

        var columns = new List<ColumnSchema>
        {
            new() { Name = "Feature1", DataType = "Numeric", Purpose = "Feature" },
            // Simulates the head-sample result: label seen as single-class "OK".
            new() { Name = "Label", DataType = "Categorical", Purpose = "Label",
                    CategoricalValues = new List<string> { "OK" }, UniqueValueCount = 1 },
        };

        TrainingEngine.CollectCompleteCategoricalValues(path, columns, new[] { "Feature1", "Label" });

        var label = columns.Single(c => c.Name == "Label");
        Assert.Equal(2, label.UniqueValueCount);
        Assert.Equal(new[] { "NG", "OK" }, label.CategoricalValues);
    }

    [Fact]
    public void CollectCompleteCategoricalValues_FeatureColumn_StillScannedFully()
    {
        // Regression guard: extending the scan to the label must not stop it covering
        // categorical feature columns (the original BUG-R2-06 behavior).
        var sb = new System.Text.StringBuilder();
        sb.Append("Zone,Label\n");
        for (int i = 0; i < 1200; i++) sb.Append($"A,OK\n");
        sb.Append("B,NG\n");
        var path = CreateCsv("feature-complete.csv", sb.ToString());

        var columns = new List<ColumnSchema>
        {
            new() { Name = "Zone", DataType = "Categorical", Purpose = "Feature",
                    CategoricalValues = new List<string> { "A" }, UniqueValueCount = 1 },
            new() { Name = "Label", DataType = "Categorical", Purpose = "Label",
                    CategoricalValues = new List<string> { "OK" }, UniqueValueCount = 1 },
        };

        TrainingEngine.CollectCompleteCategoricalValues(path, columns, new[] { "Zone", "Label" });

        var zone = columns.Single(c => c.Name == "Zone");
        Assert.Equal(2, zone.UniqueValueCount);
        Assert.Equal(new[] { "A", "B" }, zone.CategoricalValues);
    }

    #endregion

    #region GetPrimaryMetricValue

    [Fact]
    public void GetPrimaryMetricValue_ExactMatch_ReturnsValue()
    {
        var metrics = new Dictionary<string, double> { { "accuracy", 0.92 } };

        var result = TrainingEngine.GetPrimaryMetricValue(metrics, "accuracy", "binary-classification");

        Assert.Equal(0.92, result);
    }

    [Fact]
    public void GetPrimaryMetricValue_BinaryFallback_ReturnsAccuracy()
    {
        var metrics = new Dictionary<string, double> { { "accuracy", 0.88 } };

        var result = TrainingEngine.GetPrimaryMetricValue(metrics, "nonexistent", "binary-classification");

        Assert.Equal(0.88, result);
    }

    [Fact]
    public void GetPrimaryMetricValue_MulticlassFallback_ReturnsMacroAccuracy()
    {
        var metrics = new Dictionary<string, double> { { "macro_accuracy", 0.75 } };

        var result = TrainingEngine.GetPrimaryMetricValue(metrics, "nonexistent", "multiclass-classification");

        Assert.Equal(0.75, result);
    }

    [Fact]
    public void GetPrimaryMetricValue_RegressionFallback_ReturnsRSquared()
    {
        var metrics = new Dictionary<string, double> { { "r_squared", 0.82 } };

        var result = TrainingEngine.GetPrimaryMetricValue(metrics, "nonexistent", "regression");

        Assert.Equal(0.82, result);
    }

    [Fact]
    public void GetPrimaryMetricValue_MissingMetric_ReturnsZero()
    {
        var metrics = new Dictionary<string, double> { { "rmse", 0.5 } };

        var result = TrainingEngine.GetPrimaryMetricValue(metrics, "nonexistent", "binary-classification");

        Assert.Equal(0.0, result);
    }

    #endregion

    #region LooksLikeText

    [Fact]
    public void LooksLikeText_HighUniqueRatio_ReturnsTrue()
    {
        // 10 unique values in 10 lines = 100% unique ratio (> 50%)
        var lines = Enumerable.Range(0, 10)
            .Select(i => $"value_{i}")
            .ToArray();

        Assert.True(TrainingEngine.LooksLikeText(0, lines, 10));
    }

    [Fact]
    public void LooksLikeText_ShortCategoricalCodes_ReturnsFalse()
    {
        // Short codes like OK/NG/HIGH/LOW — few unique, short strings, single token
        var values = new[] { "OK", "NG", "OK", "HIGH", "LOW", "OK", "NG", "OK", "LOW", "OK" };
        var lines = values.Select(v => v).ToArray();

        Assert.False(TrainingEngine.LooksLikeText(0, lines, 4));
    }

    [Fact]
    public void LooksLikeText_LongLogMessages_ReturnsTrue()
    {
        // Log messages with 3+ tokens and long strings — should be text
        var lines = new[]
        {
            "\"Application started successfully on port 8080\",INFO",
            "\"Database connection pool initialized with 20 connections\",INFO",
            "\"User authentication failed for admin@example.com\",ERROR",
            "\"Memory usage threshold exceeded at 95 percent\",WARNING",
            "\"Application started successfully on port 8080\",INFO",
            "\"Database connection pool initialized with 20 connections\",INFO",
            "\"Cache invalidation completed for session store\",INFO",
            "\"Application started successfully on port 8080\",INFO",
        };

        // 5 unique values in 8 lines = 62.5% unique — but even with lower unique ratio
        // the text heuristic (avgTokens >= 3) should catch it
        Assert.True(TrainingEngine.LooksLikeText(0, lines, 5));
    }

    [Fact]
    public void LooksLikeText_RepeatedLogMessages_LowUniqueRatio_ReturnsTrue()
    {
        // Simulates sim-17 scenario: log messages with low unique ratio (~32%)
        // but still text-like (long strings, multiple tokens)
        var templates = new[]
        {
            "[arp_up] _> start /clusterplex/script/lin/mysql/arp_up.sh",
            "[arp_up] ... ARPING 10.68.40.1 from 10.68.40.173 ens192",
            "[Data_Mirror] Synchronization completed successfully"
        };
        var lines = new string[20];
        for (int i = 0; i < 20; i++)
            lines[i] = templates[i % templates.Length];

        // 3 unique in 20 = 15% unique ratio — below 50% threshold
        // but avgTokens >= 3 should trigger text classification
        Assert.True(TrainingEngine.LooksLikeText(0, lines, 3));
    }

    [Fact]
    public void LooksLikeText_NumericIds_ReturnsFalse()
    {
        // Numeric-like IDs that happen to be strings
        var lines = new[] { "001", "002", "001", "003", "002", "001", "003", "001", "002", "001" };

        Assert.False(TrainingEngine.LooksLikeText(0, lines, 3));
    }

    [Fact]
    public void LooksLikeText_EmptyLines_ReturnsFalse()
    {
        Assert.False(TrainingEngine.LooksLikeText(0, Array.Empty<string>(), 0));
    }

    [Fact]
    public void LooksLikeText_HighCardinality_ModerateUniqueRatio_ReturnsTrue()
    {
        // 250 unique values in 1000 lines = 25% unique ratio
        // uniqueCount > 200 AND uniqueRatio > 10% → criterion 4
        var lines = new string[1000];
        for (int i = 0; i < 1000; i++)
            lines[i] = $"log entry {i % 250}";

        Assert.True(TrainingEngine.LooksLikeText(0, lines, 250));
    }

    #endregion

    #region Cleanup when preparation fails

    // PrepareInputAsync records what it must clean up on a holder as it is made, so the finally block in
    // TrainAsync still sees the converted copy when a later preparation step throws.
    [Fact]
    public async Task TrainAsync_FailingAfterAnEncodingConversion_LeavesNoConvertedCopy()
    {
        System.Text.Encoding.RegisterProvider(System.Text.CodePagesEncodingProvider.Instance);
        var cp949 = System.Text.Encoding.GetEncoding(949);

        // A CP949 table whose label column is not in it: the data-quality check fails after the conversion.
        var csv = new System.Text.StringBuilder("이름,나이,결과\n");
        for (var i = 0; i < 40; i++)
            csv.Append($"홍길동{i},{20 + i},합격\n");
        var path = Path.Combine(_tempDir, "cp949.csv");
        File.WriteAllBytes(path, cp949.GetBytes(csv.ToString()));

        // The scan has to be able to see the copy: the same file, converted on its own, makes one.
        var (probe, detection) = MLoop.Core.Data.EncodingDetector.ConvertToUtf8WithBom(path);
        Assert.True(detection.WasConverted, "the fixture must be re-encoded, or the test checks nothing");
        Assert.Contains(probe, Directory.GetFiles(Path.GetTempPath(), "mloop_utf8_*"));
        MLoop.Core.Data.ScratchFiles.Release(probe);

        var before = Directory.GetFiles(Path.GetTempPath(), "mloop_utf8_*");
        var engine = NewEngine();

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => engine.TrainAsync(new TrainingConfig
        {
            ModelName = "cp949",
            DataFile = path,
            LabelColumn = "Label",
            Task = "binary-classification",
            TimeLimitSeconds = 60,
            MaxTrials = 10
        }));

        Assert.Contains("Label", ex.Message);
        Assert.Empty(Directory.GetFiles(Path.GetTempPath(), "mloop_utf8_*").Except(before));
    }

    #endregion

    #region Image classification (directory bypass)

    [Fact]
    public async Task TrainAsync_ImageClassification_BypassesCsvAndReachesRuntimeGate()
    {
        // With the TF runtime installed, training would actually run (slow) — skip then.
        var runtime = RuntimeRegistry.GetRequiredByTask("image-classification");
        Assert.SkipWhen(runtime != null && new RuntimeManager().IsInstalled(runtime),
            "The runtime is installed here, so training would run past the gate this test checks.");

        var imageDir = Path.Combine(_tempDir, "images");
        CreateImageClass(imageDir, "OK", 4);
        CreateImageClass(imageDir, "NG", 4);

        var engine = NewEngine();
        var config = new TrainingConfig
        {
            ModelName = "img",
            DataFile = imageDir,
            LabelColumn = "Label",
            Task = "image-classification",
            TimeLimitSeconds = 5
        };

        // Reaching the runtime gate proves the CSV preprocessing pipeline was bypassed
        // and the image directory loaded successfully, rather than failing on CSV parsing.
        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => engine.TrainAsync(config));

        Assert.Contains("runtime", ex.Message, StringComparison.OrdinalIgnoreCase);
        // The gate names the runtime: how to install it, or — where it has no build — where it runs.
        Assert.Contains(runtime!.DisplayName, ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("CSV", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task TrainAsync_ImageClassification_MissingDirectory_FailsWithDirectoryMessage()
    {
        var engine = NewEngine();
        var config = new TrainingConfig
        {
            ModelName = "img",
            DataFile = Path.Combine(_tempDir, "no-such-image-dir"),
            LabelColumn = "Label",
            Task = "image-classification",
            TimeLimitSeconds = 5
        };

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => engine.TrainAsync(config));

        Assert.Contains("directory", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void BuildDirectoryInputSchema_ImageClassification_UsesCanonicalVocabulary()
    {
        // the directory schema must use MLoop's canonical dataType vocabulary
        // (Categorical/Text/Numeric/Boolean), NOT the raw .NET "String". A classification label
        // typed "String" falls through PredictionEngine's type-override default and is read as
        // Single, which then breaks the model's MapValueToKey at predict time. The label must be
        // categorical (→ DataKind.String) and the image path a text feature.
        var schema = TrainingEngine.BuildDirectoryInputSchema("Label", "image-classification");

        var imagePath = schema.Columns.Single(c => c.Name == "ImagePath");
        var label = schema.Columns.Single(c => c.Name == "Label");

        Assert.Equal("Text", imagePath.DataType);
        Assert.Equal("Feature", imagePath.Purpose);
        Assert.Equal("Categorical", label.DataType);
        Assert.Equal("Label", label.Purpose);
        Assert.DoesNotContain(schema.Columns, c => c.DataType == "String");
    }

    [Fact]
    public void BuildDirectoryInputSchema_WithClassCount_PopulatesLabelUniqueValueCount()
    {
        // the promotion quality gate derives its 1/N threshold from the label's
        // UniqueValueCount. Directory-based tasks must populate it (folder count) so the gate
        // can reject non-converged image models (micro_accuracy < 1/N) instead of silently
        // promoting them.
        var schema = TrainingEngine.BuildDirectoryInputSchema("Label", "image-classification", classCount: 6);

        var label = schema.Columns.Single(c => c.Name == "Label");
        Assert.Equal(6, label.UniqueValueCount);
    }

    [Fact]
    public void BuildDirectoryInputSchema_WithoutClassCount_LeavesUniqueValueCountNull()
    {
        var schema = TrainingEngine.BuildDirectoryInputSchema("Label", "image-classification");

        var label = schema.Columns.Single(c => c.Name == "Label");
        Assert.Null(label.UniqueValueCount);
    }

    [Fact]
    public void BuildDirectoryInputSchema_ObjectDetection_AddsBoundingBoxVector()
    {
        // Object detection carries a categorical label vector plus a numeric bounding-box vector.
        var schema = TrainingEngine.BuildDirectoryInputSchema("Label", "object-detection");

        var label = schema.Columns.Single(c => c.Name == "Label");
        var bbox = schema.Columns.Single(c => c.Name == "BoundingBoxes");

        // Both pin the SchemaDataTypes vocabulary rather than a literal, because this is the
        // product's own output and the producer is required to speak that vocabulary. The
        // bounding-box assertion used to read "Single" — the .NET type name — and it passed for as
        // long as the producer wrote the same out-of-vocabulary value, so the defect had a green
        // test standing behind it and correcting the producer read as breaking the contract.
        Assert.Equal(SchemaDataTypes.Categorical, label.DataType);
        Assert.Equal(SchemaDataTypes.Numeric, bbox.DataType);
        Assert.True(SchemaDataTypes.IsKnown(bbox.DataType));
        Assert.Equal("Label", bbox.Purpose);
    }

    #endregion

    #region Object detection (COCO directory bypass)

    [Fact]
    public async Task TrainAsync_ObjectDetection_BypassesCsvAndReachesRuntimeGate()
    {
        // With the TorchSharp runtime installed, training would actually run (slow) — skip then.
        var runtime = RuntimeRegistry.GetRequiredByTask("object-detection");
        Assert.SkipWhen(runtime != null && new RuntimeManager().IsInstalled(runtime),
            "The runtime is installed here, so training would run past the gate this test checks.");

        var cocoDir = Path.Combine(_tempDir, "coco");
        CreateCocoDataset(cocoDir);

        var engine = NewEngine();
        var config = new TrainingConfig
        {
            ModelName = "od",
            DataFile = cocoDir,
            LabelColumn = "Label",
            Task = "object-detection",
            TimeLimitSeconds = 5
        };

        // Reaching the runtime gate proves the CSV preprocessing pipeline was bypassed and the
        // COCO annotations loaded successfully, rather than failing on CSV parsing.
        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => engine.TrainAsync(config));

        Assert.Contains("runtime", ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("install", ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("CSV", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task TrainAsync_ObjectDetection_MissingDirectory_FailsWithDirectoryMessage()
    {
        var engine = NewEngine();
        var config = new TrainingConfig
        {
            ModelName = "od",
            DataFile = Path.Combine(_tempDir, "no-such-coco-dir"),
            LabelColumn = "Label",
            Task = "object-detection",
            TimeLimitSeconds = 5
        };

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => engine.TrainAsync(config));

        Assert.Contains("directory", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    #endregion

    private static void CreateCocoDataset(string dir)
    {
        Directory.CreateDirectory(dir);
        for (var i = 1; i <= 4; i++)
            File.WriteAllBytes(Path.Combine(dir, $"img{i}.jpg"), new byte[] { 0xFF, 0xD8, 0xFF });

        var images = string.Join(",", Enumerable.Range(1, 4).Select(i => $"{{\"id\":{i},\"file_name\":\"img{i}.jpg\"}}"));
        var annotations = string.Join(",", Enumerable.Range(1, 4).Select(i => $"{{\"image_id\":{i},\"category_id\":{(i % 2) + 1},\"bbox\":[0,0,10,10]}}"));
        var json = $"{{\"images\":[{images}],\"annotations\":[{annotations}]," +
                   "\"categories\":[{\"id\":1,\"name\":\"car\"},{\"id\":2,\"name\":\"person\"}]}";
        File.WriteAllText(Path.Combine(dir, "annotations.json"), json);
    }

    /// <summary>
    /// Auto-time's probe summary counted trials by watching the progress stream, and the three
    /// mainstream tabular tasks never reported one — so "N trials" was structurally always 0 and no
    /// test noticed. This pins the counter to the stream it is derived from.
    /// </summary>
    [Fact]
    public async Task TrainAsync_AutoTime_ProbeSummaryCountsTheTrialsItObserved()
    {
        var csv = Path.Combine(_tempDir, "train.csv");
        var lines = new List<string> { "age,income,score,label" };
        var rnd = new Random(7);
        for (int i = 0; i < 2000; i++)
        {
            var age = rnd.Next(20, 70);
            var income = rnd.Next(1000, 9000);
            var score = rnd.NextDouble();
            // Cleanly separable, so the probe converges and main training is skipped.
            lines.Add($"{age},{income},{score:F4},{(income + age * 50 + score * 1000 > 6500 ? 1 : 0)}");
        }
        await File.WriteAllLinesAsync(csv, lines);

        var config = new TrainingConfig
        {
            ModelName = "autotime",
            DataFile = csv,
            LabelColumn = "label",
            Task = "binary-classification",
            UseAutoTime = true
        };

        var events = new List<TrainingProgress>();
        var progress = new InlineProgress(p => { lock (events) events.Add(p); });

        await NewEngine().TrainAsync(config, progress, CancellationToken.None);

        List<TrainingProgress> seen;
        lock (events) seen = [.. events];

        var trials = seen.Where(p => p.Phase is null).ToList();
        Assert.NotEmpty(trials);

        var summary = seen.LastOrDefault(p =>
            p.Phase is TrainingPhase.ProbeConverged or TrainingPhase.ProbeComplete);
        Assert.NotNull(summary);
        Assert.True(summary!.TrialNumber > 0,
            "the probe summary reported 0 trials while the progress stream carried " +
            $"{trials.Count} — the counter is no longer fed by the stream");
    }

    /// <summary>
    /// The saved schema records a number folded into the Features vector as Numeric whatever the machine's culture.
    /// It once judged such a column by its values with the current culture's number parser, so on a machine whose
    /// decimal separator is a comma "1.5" did not read as a number, and the column was recorded as text or a category
    /// for <c>serve</c> to load as a string where the model expects a number. (On such a machine regression also
    /// refused every label as non-numeric, before any schema was written.)
    /// </summary>
    [Fact]
    public async Task TheSavedSchema_RecordsAFoldedNumberAsNumeric_UnderACommaDecimalCulture()
    {
        var csv = Path.Combine(_tempDir, "culture.csv");
        var rnd = new Random(5);
        var lines = new List<string> { "width,height,price" };
        for (var i = 0; i < 200; i++)
        {
            var w = rnd.NextDouble() * 10;
            var h = rnd.NextDouble() * 5;
            lines.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{w:F3},{h:F3},{w * 2 + h:F3}"));
        }
        await File.WriteAllLinesAsync(csv, lines);
        var config = new TrainingConfig { ModelName = "culture", DataFile = csv, LabelColumn = "price", Task = "regression", TimeLimitSeconds = 60, MaxTrials = 10 };

        var before = System.Globalization.CultureInfo.CurrentCulture;
        System.Globalization.CultureInfo.CurrentCulture = new System.Globalization.CultureInfo("fr-FR");
        TrainingResult result;
        try { result = await NewEngine().TrainAsync(config, null, CancellationToken.None); }
        finally { System.Globalization.CultureInfo.CurrentCulture = before; }

        var schema = result.Schema!;
        Assert.Equal("Numeric", schema.Columns.Single(c => c.Name == "width").DataType);
        Assert.Equal("Numeric", schema.Columns.Single(c => c.Name == "height").DataType);
    }

    /// <summary>
    /// End-to-end pin for the trial history: a real training run has to leave the search's
    /// leaderboard on disk. The collection and the writing are each covered on their own, so what
    /// this adds is the wiring between them — the one thing a silently-dropped property breaks
    /// without any other test noticing (the schema-capture rewrap did exactly that).
    /// </summary>
    [Fact]
    public async Task TrainAsync_LeavesTheSearchesTrialHistoryInTheExperimentDirectory()
    {
        var csv = Path.Combine(_tempDir, "history.csv");
        var lines = new List<string> { "age,income,score,label" };
        var rnd = new Random(11);
        for (int i = 0; i < 1500; i++)
        {
            var age = rnd.Next(20, 70);
            var income = rnd.Next(1000, 9000);
            var score = rnd.NextDouble();
            lines.Add($"{age},{income},{score:F4},{(income + age * 50 + score * 1000 > 6500 ? 1 : 0)}");
        }
        await File.WriteAllLinesAsync(csv, lines);

        var config = new TrainingConfig
        {
            ModelName = "history",
            DataFile = csv,
            LabelColumn = "label",
            Task = "binary-classification",
            TimeLimitSeconds = 60,
            MaxTrials = 10
        };

        var result = await NewEngine().TrainAsync(config, progress: null, CancellationToken.None);

        var experimentPath = Path.Combine(
            _tempDir, "models", "history", "staging", result.ExperimentId);

        var trialsPath = Path.Combine(experimentPath, "trials.ndjson");
        Assert.True(File.Exists(trialsPath), "the run left no trials.ndjson behind");
        Assert.NotEmpty(await File.ReadAllLinesAsync(trialsPath));
        Assert.True(File.Exists(Path.Combine(experimentPath, "leaderboard.json")));
    }

    /// <summary>
    /// A metric written the way the shipped examples wrote it (<c>F1Score</c>) must be optimized as
    /// F1 and recorded as <c>f1_score</c> everywhere: the experiment config, the leaderboard's
    /// ranking metric, and the index entry — whose score must be the F1 value, not the accuracy the
    /// silent fall-through used to substitute while the label kept saying F1.
    /// </summary>
    [Fact]
    public async Task TrainAsync_RecordsTheCanonicalMetricNameAndItsOwnValue()
    {
        var csv = Path.Combine(_tempDir, "vocab.csv");
        var lines = new List<string> { "age,income,score,label" };
        var rnd = new Random(23);
        for (int i = 0; i < 1500; i++)
        {
            var age = rnd.Next(20, 70);
            var income = rnd.Next(1000, 9000);
            var score = rnd.NextDouble();
            lines.Add($"{age},{income},{score:F4},{(income + age * 50 + score * 1000 > 6500 ? 1 : 0)}");
        }
        await File.WriteAllLinesAsync(csv, lines);

        var config = new TrainingConfig
        {
            ModelName = "vocab",
            DataFile = csv,
            LabelColumn = "label",
            Task = "binary-classification",
            TimeLimitSeconds = 60,
            MaxTrials = 10,
            Metric = "F1Score"
        };

        var result = await NewEngine().TrainAsync(config, progress: null, CancellationToken.None);

        var modelDir = Path.Combine(_tempDir, "models", "vocab");
        var experimentPath = Path.Combine(modelDir, "staging", result.ExperimentId);

        var savedConfig = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(experimentPath, "config.json"))).RootElement;
        Assert.Equal("f1_score", savedConfig.GetProperty("metric").GetString());

        // Sharing this run rather than paying for another: the config also pins the fingerprint of
        // the data as the user had it, so the experiment can say which file it saw.
        Assert.Equal(
            await MLoop.Core.Data.DataFingerprint.ComputeAsync(csv),
            savedConfig.GetProperty("dataFileHash").GetString());

        var leaderboard = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(experimentPath, "leaderboard.json"))).RootElement;
        Assert.Equal("f1_score", leaderboard.GetProperty("metric").GetString());

        var index = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(modelDir, "experiment-index.json"))).RootElement;
        var entry = index.GetProperty("experiments").EnumerateArray()
            .Single(e => e.GetProperty("experimentId").GetString() == result.ExperimentId);
        Assert.Equal("f1_score", entry.GetProperty("metricName").GetString());
        Assert.Equal(result.Metrics["f1_score"], entry.GetProperty("bestMetric").GetDouble(), precision: 6);
    }

    /// <summary>
    /// A fixed-budget run has to announce its training window the way auto-time announces its
    /// phases: MainStart before any trial, Complete after the last one. Without these a consumer
    /// capturing the event stream of a <c>--time N</c> run gets no phase at all — the gap the
    /// downstream tree UI reported as "62 seconds of complete silence".
    /// </summary>
    [Fact]
    public async Task TrainAsync_FixedBudget_BoundsTheTrainingWindowWithPhaseEvents()
    {
        var csv = Path.Combine(_tempDir, "fixed-budget.csv");
        var lines = new List<string> { "age,income,score,label" };
        var rnd = new Random(23);
        for (int i = 0; i < 1500; i++)
        {
            var age = rnd.Next(20, 70);
            var income = rnd.Next(1000, 9000);
            var score = rnd.NextDouble();
            lines.Add($"{age},{income},{score:F4},{(income + age * 50 + score * 1000 > 6500 ? 1 : 0)}");
        }
        await File.WriteAllLinesAsync(csv, lines);

        var config = new TrainingConfig
        {
            ModelName = "fixedbudget",
            DataFile = csv,
            LabelColumn = "label",
            Task = "binary-classification",
            TimeLimitSeconds = 60,
            MaxTrials = 10
        };

        var events = new List<TrainingProgress>();
        var progress = new InlineProgress(p => { lock (events) events.Add(p); });

        await NewEngine().TrainAsync(config, progress, CancellationToken.None);

        List<TrainingProgress> seen;
        lock (events) seen = [.. events];

        var start = Assert.Single(seen, p => p.Phase == TrainingPhase.MainStart);
        Assert.Equal(config.TimeLimitSeconds, start.FinalTimeSeconds);
        Assert.Equal(0, seen.IndexOf(start));

        var complete = Assert.Single(seen, p => p.Phase == TrainingPhase.Complete);
        Assert.Equal(seen.Count - 1, seen.IndexOf(complete));
        Assert.True(complete.ElapsedSeconds > 0, "Complete reported no elapsed time");

        var trials = seen.Where(p => p.Phase is null).ToList();
        Assert.NotEmpty(trials);
        Assert.Equal(trials.Count, complete.TrialNumber);
    }

    /// <summary>
    /// One run reports its trials three ways — the live <c>trial</c> events, the count on
    /// <c>phase(complete)</c>, and the rows of <c>trials.ndjson</c> — and they have to be the same
    /// number. They were not once: <c>complete</c> read the result's trials while the events came from
    /// the progress channel, and a path that filled only one of them summarised a run that emitted a
    /// trial as "0 trials" and wrote no file. A downstream tree UI drew one node under a "0 trials"
    /// heading and reported it. The disagreement only exists once a real run has both a channel and a
    /// persisted result, so a unit test on the emitter cannot see it.
    /// </summary>
    /// <remarks>
    /// Two positives in 150 rows — the data that sent ML.NET AutoML to its manual SDCA fallback, the path
    /// where the two productions came apart (still pinned on that engine in <c>TabularTrialProgressTests</c>).
    /// MLoop's search runs it as any other.
    /// </remarks>
    [Fact]
    public async Task TrainAsync_ExtremeImbalance_ReportedTrialsAgreeWithSummaryAndFile()
    {
        var csv = Path.Combine(_tempDir, "fallback-ledger.csv");
        var lines = new List<string> { "f1,f2,label" };
        for (int i = 0; i < 150; i++)
            lines.Add($"{i % 37},{i % 17},{(i is 40 or 90 ? 1 : 0)}");
        await File.WriteAllLinesAsync(csv, lines);

        var config = new TrainingConfig
        {
            ModelName = "ledger",
            DataFile = csv,
            LabelColumn = "label",
            Task = "binary-classification",
            TimeLimitSeconds = 60,
            MaxTrials = 10
        };

        var events = new List<TrainingProgress>();
        var progress = new InlineProgress(p => { lock (events) events.Add(p); });

        var result = await NewEngine().TrainAsync(config, progress, CancellationToken.None);

        List<TrainingProgress> seen;
        lock (events) seen = [.. events];

        var reported = seen.Where(p => p.Phase is null).ToList();
        Assert.NotEmpty(reported);

        var complete = Assert.Single(seen, p => p.Phase == TrainingPhase.Complete);
        Assert.Equal(reported.Count, complete.TrialNumber);

        var experimentPath = Path.Combine(_tempDir, "models", "ledger", "staging", result.ExperimentId);
        var trialsPath = Path.Combine(experimentPath, "trials.ndjson");
        Assert.True(File.Exists(trialsPath), "a reported trial left no row in trials.ndjson");
        Assert.Equal(reported.Count, (await File.ReadAllLinesAsync(trialsPath)).Length);

        // A leaderboard the search can be ranked by: the run's metric is one MetricDirection knows, so
        // "unknown" here would mean the ranking metric went unrecorded.
        var leaderboard = JsonDocument.Parse(
            await File.ReadAllTextAsync(Path.Combine(experimentPath, "leaderboard.json")));
        Assert.Equal(reported.Count, leaderboard.RootElement.GetProperty("trialCount").GetInt32());
        Assert.Equal("higher_is_better", leaderboard.RootElement.GetProperty("direction").GetString());
    }

    /// <summary>Reports on the calling thread so assertions do not race Progress&lt;T&gt;'s thread pool hand-off.</summary>
    private sealed class InlineProgress(Action<TrainingProgress> onReport) : IProgress<TrainingProgress>
    {
        public void Report(TrainingProgress value) => onReport(value);
    }

    private TrainingEngine NewEngine()
    {
        var fs = new FileSystemManager();
        var discovery = new ProjectDiscovery(fs);
        var store = new ExperimentStore(fs, discovery, _tempDir);
        return new TrainingEngine(fs, store);
    }

    private static void CreateImageClass(string root, string label, int count)
    {
        var dir = Path.Combine(root, label);
        Directory.CreateDirectory(dir);
        for (var i = 0; i < count; i++)
            File.WriteAllBytes(Path.Combine(dir, $"{label}_{i}.jpg"), new byte[] { 0xFF, 0xD8, 0xFF });
    }

    private string CreateCsv(string fileName, string content)
    {
        var path = Path.Combine(_tempDir, fileName);
        File.WriteAllText(path, content, System.Text.Encoding.UTF8);
        return path;
    }
}
