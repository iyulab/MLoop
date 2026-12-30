using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;
using MLoop.Ops;
using MLoop.Ops.ML;

namespace MLoop.Tests.Infrastructure.ML;

public class EvaluationEngineTests : IDisposable
{
    private readonly string _testDir;
    private readonly EvaluationEngine _engine;
    private readonly MLContext _mlContext;

    public EvaluationEngineTests()
    {
        _testDir = Path.Combine(Path.GetTempPath(), "mloop-eval-test-" + Guid.NewGuid());
        Directory.CreateDirectory(_testDir);
        _engine = new EvaluationEngine();
        _mlContext = new MLContext(seed: 42);
    }

    public void Dispose()
    {
        if (Directory.Exists(_testDir))
        {
            try { Directory.Delete(_testDir, recursive: true); } catch { }
        }
    }

    #region ConvertStringLabelToBoolean

    [Fact]
    public void ConvertStringLabelToBoolean_WithTwoUniqueValues_ConvertsToBool()
    {
        // Arrange: OK/NG labels → should map NG=false, OK=true (alphabetical)
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new StringLabelRow { Label = "OK", Feature1 = 1f },
            new StringLabelRow { Label = "NG", Feature1 = 2f },
            new StringLabelRow { Label = "OK", Feature1 = 3f },
            new StringLabelRow { Label = "NG", Feature1 = 4f },
        });

        // Act
        var result = _engine.ConvertStringLabelToBoolean(data, "Label");

        // Assert: Label column should now be Boolean type
        var labelCol = result.Schema["Label"];
        Assert.Equal(typeof(bool), labelCol.Type.RawType);

        // Verify mapping: NG (first alphabetically) → false, OK → true
        var values = ReadBoolColumn(result, "Label");
        Assert.Equal(new[] { true, false, true, false }, values);
    }

    [Fact]
    public void ConvertStringLabelToBoolean_WithMoreThanTwoValues_ReturnsOriginal()
    {
        // Arrange: 3 unique values → not binary, should return original
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new StringLabelRow { Label = "A", Feature1 = 1f },
            new StringLabelRow { Label = "B", Feature1 = 2f },
            new StringLabelRow { Label = "C", Feature1 = 3f },
        });

        // Act
        var result = _engine.ConvertStringLabelToBoolean(data, "Label");

        // Assert: Label column should still be String type (unchanged)
        var labelCol = result.Schema["Label"];
        Assert.Equal(typeof(ReadOnlyMemory<char>), labelCol.Type.RawType);
    }

    [Fact]
    public void ConvertStringLabelToBoolean_WithOneUniqueValue_ReturnsOriginal()
    {
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new StringLabelRow { Label = "OK", Feature1 = 1f },
            new StringLabelRow { Label = "OK", Feature1 = 2f },
        });

        var result = _engine.ConvertStringLabelToBoolean(data, "Label");

        var labelCol = result.Schema["Label"];
        Assert.Equal(typeof(ReadOnlyMemory<char>), labelCol.Type.RawType);
    }

    [Fact]
    public void ConvertStringLabelToBoolean_OneClassOfAKnownModel_IsReadByTheModelsValues()
    {
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new StringLabelRow { Label = "OK", Feature1 = 1f },
            new StringLabelRow { Label = "OK", Feature1 = 2f },
        });

        var result = _engine.ConvertStringLabelToBoolean(data, "Label", ["NG", "OK"]);

        Assert.Equal(new[] { true, true }, ReadBoolColumn(result, "Label"));
    }

    [Fact]
    public void ConvertStringLabelToBoolean_AlphabeticalOrder_FirstIsFalse()
    {
        // "Fail" < "Pass" alphabetically → Fail=false, Pass=true
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new StringLabelRow { Label = "Pass", Feature1 = 1f },
            new StringLabelRow { Label = "Fail", Feature1 = 2f },
            new StringLabelRow { Label = "Pass", Feature1 = 3f },
        });

        var result = _engine.ConvertStringLabelToBoolean(data, "Label");

        var values = ReadBoolColumn(result, "Label");
        Assert.Equal(new[] { true, false, true }, values);
    }

    [Fact]
    public void ConvertStringLabelToBoolean_CaseInsensitive_StillTwoValues()
    {
        // "ok" and "OK" are distinct strings but should still be detected as 2 values
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new StringLabelRow { Label = "ok", Feature1 = 1f },
            new StringLabelRow { Label = "OK", Feature1 = 2f },
            new StringLabelRow { Label = "NG", Feature1 = 3f },
        });

        var result = _engine.ConvertStringLabelToBoolean(data, "Label");

        // 3 unique string values (ok, OK, NG) → not binary, returns original
        var labelCol = result.Schema["Label"];
        Assert.Equal(typeof(ReadOnlyMemory<char>), labelCol.Type.RawType);
    }

    #endregion

    #region EvaluateAsync

    [Fact]
    public async Task EvaluateAsync_UnsupportedTaskType_ThrowsNotSupportedException()
    {
        var modelPath = Path.Combine(_testDir, "dummy.zip");
        var dataPath = CreateBomCsv("unsup.csv", "Feature1,Label\n1,A\n2,B\n");

        // Create a minimal model to satisfy Load
        var trainData = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new NumericRow { Feature1 = 1f, Label = 1f },
            new NumericRow { Feature1 = 2f, Label = 2f },
        });
        var pipeline = _mlContext.Transforms.Concatenate("Features", "Feature1");
        var model = pipeline.Fit(trainData);
        _mlContext.Model.Save(model, trainData.Schema, modelPath);

        var ex = await Assert.ThrowsAsync<NotSupportedException>(() =>
            _engine.EvaluateAsync(modelPath, dataPath, "Label", "unsupported-type"));

        Assert.Contains("unsupported-type", ex.Message);
    }

    // A file whose label never varies has no spread to compare the error with: r-squared is undefined (the sanitizer already
    // recorded the evaluator's -infinity as the worst value, silently; one row gives a number in the millions instead). The
    // evaluation says why, and the errors, which are defined, stay.
    [Theory]
    [InlineData("1,3;4,3")]
    [InlineData("1,3;4,3;7,3")]
    public async Task EvaluateAsync_Regression_FileThatCannotGiveAnRSquared_SaysWhy_AndKeepsTheErrors(string rows)
    {
        var (modelPath, _) = TrainSimpleRegressionModel();
        var testPath = CreateBomCsv("regression_degenerate.csv", BuildCsv("Feature1,Label", rows.Split(';')));

        using var collected = MLoop.Ops.Notices.Collect();
        var metrics = (await _engine.EvaluateAsync(modelPath, testPath, "Label", "regression")).Metrics;

        Assert.Equal(double.MinValue, metrics["r_squared"]);
        Assert.InRange(metrics["rmse"], 0, 1000);
        Assert.Contains(collected.Warnings, w => w.Contains("label never varies", StringComparison.Ordinal));
    }

    // A label the loader cannot read loads as a missing number; the metrics would be computed on what is left of the rows (or on
    // a label it made up) with nothing said. Every command that scores a labeled file loads it through this engine.
    [Fact]
    public async Task Regression_LabelValuesTheLoaderCannotRead_AreRefusedByEveryScoringPath_NotScored()
    {
        var (modelPath, _) = TrainSimpleRegressionModel();
        var testPath = CreateBomCsv("regression_formatted_label.csv", BuildCsv(
            "Feature1,Label", ["1,3", "2,5", "3,7", "4,\"1,234.5\"", "5,11", "6,13"]));

        var evaluate = await Assert.ThrowsAsync<MLoop.Core.Training.UnreadableLabelException>(
            () => _engine.EvaluateAsync(modelPath, testPath, "Label", "regression"));
        var losses = await Assert.ThrowsAsync<MLoop.Core.Training.UnreadableLabelException>(
            () => _engine.RowLossesAsync(modelPath, testPath, "Label", "regression", trainedSchema: null));

        foreach (var ex in new[] { evaluate, losses })
        {
            Assert.Contains("1 of the 6 label values in the file", ex.Message, StringComparison.Ordinal);
            Assert.Contains("'1,234.5'", ex.Message, StringComparison.Ordinal);
        }
    }

    [Fact]
    public async Task EvaluateAsync_Regression_ReturnsRegressionMetrics()
    {
        // Train a simple regression model
        var (modelPath, testDataPath) = TrainSimpleRegressionModel();

        var metrics = (await _engine.EvaluateAsync(modelPath, testDataPath, "Label", "regression")).Metrics;

        Assert.Contains("r_squared", metrics.Keys);
        Assert.Contains("rmse", metrics.Keys);
        Assert.Contains("mae", metrics.Keys);
        Assert.Contains("mse", metrics.Keys);
        Assert.Contains("mape", metrics.Keys);
        Assert.Equal(5, metrics.Count);
    }

    [Fact]
    public async Task EvaluateAsync_GivesTheConfusionCounts_FromTheSameScoring()
    {
        // One scoring for both — and the counts it gives are the ones a separate confusion pass gives.
        var (modelPath, testDataPath) = TrainSimpleBinaryModel();

        var evaluation = await _engine.EvaluateAsync(modelPath, testDataPath, "Label", "binary-classification");
        var separately = await _engine.ConfusionAsync(modelPath, testDataPath, "Label", "binary-classification", trainedSchema: null);

        Assert.NotNull(evaluation.Confusion);
        Assert.Equal(System.Text.Json.JsonSerializer.Serialize(separately), System.Text.Json.JsonSerializer.Serialize(evaluation.Confusion));
    }

    [Fact]
    public async Task EvaluateAsync_ARegressor_HasNoConfusionCounts()
    {
        var (modelPath, testDataPath) = TrainSimpleRegressionModel();

        Assert.Null((await _engine.EvaluateAsync(modelPath, testDataPath, "Label", "regression")).Confusion);
    }

    [Fact]
    public async Task EvaluateAsync_BinaryClassification_ReturnsMetrics()
    {
        var (modelPath, testDataPath) = TrainSimpleBinaryModel();

        var metrics = (await _engine.EvaluateAsync(modelPath, testDataPath, "Label", "binary-classification")).Metrics;

        Assert.Contains("accuracy", metrics.Keys);
        Assert.Contains("auc", metrics.Keys);
        Assert.Contains("f1_score", metrics.Keys);
        Assert.Contains("precision", metrics.Keys);
        Assert.Contains("recall", metrics.Keys);
        Assert.Contains("auprc", metrics.Keys);
        Assert.Contains("negative_precision", metrics.Keys);
        Assert.Contains("negative_recall", metrics.Keys);
        Assert.Contains("ece", metrics.Keys); // the fixture's model outputs probabilities
        Assert.Equal(9, metrics.Count);
    }

    [Fact]
    public async Task EvaluateAsync_BinaryTestDataWithOneClass_ReportsTheCountsInsteadOfThrowing()
    {
        // A slice of the data (one device, one log type) often holds one class. AUC is undefined
        // there and ML.NET's evaluator throws with it; the rows the model got wrong are still countable.
        var (modelPath, _) = TrainSimpleBinaryModel();
        var onlyPositives = CreateBomCsv("positives.csv", BuildCsv("Feature1,Label", ["9.1,true", "8.2,true", "1.5,true"]));

        var metrics = (await _engine.EvaluateAsync(modelPath, onlyPositives, "Label", "binary-classification")).Metrics;

        Assert.DoesNotContain("auc", metrics.Keys);
        Assert.DoesNotContain("negative_recall", metrics.Keys); // no negatives: undefined, not 0
        Assert.Equal(2.0 / 3, metrics["recall"], precision: 5);
        Assert.Equal(2.0 / 3, metrics["accuracy"], precision: 5);
    }

    [Fact]
    public async Task EvaluateAsync_MulticlassClassification_ReturnsMetrics()
    {
        var (modelPath, testDataPath) = TrainSimpleMulticlassModel();

        var metrics = (await _engine.EvaluateAsync(modelPath, testDataPath, "Label", "multiclass-classification")).Metrics;

        Assert.Contains("macro_accuracy", metrics.Keys);
        Assert.Contains("micro_accuracy", metrics.Keys);
        Assert.Contains("log_loss", metrics.Keys);
        Assert.Contains("log_loss_reduction", metrics.Keys);
        Assert.Contains("ece", metrics.Keys);
        Assert.Equal(5, metrics.Count);
    }

    [Fact]
    public async Task EvaluateAsync_Regression_Cp949TestData_KoreanLabel_FindsLabelAndReturnsMetrics()
    {
        // evaluate must run the test CSV through EncodingDetector (like train/predict),
        // not force UTF-8. A CP949-encoded file with a Korean label column (e.g. '출력값') was
        // garbled into mojibake, so the label column "could not be found" even though training
        // accepted the same data. Guards both LoadTestData and the schema read against regression.
        System.Text.Encoding.RegisterProvider(System.Text.CodePagesEncodingProvider.Instance);
        const string korFeature = "입력값";
        const string korLabel = "출력값";

        // Train a tiny regression model whose schema uses Korean column names (UTF-8 training file).
        var trainCsv = Path.Combine(_testDir, "train_kor.csv");
        var rng = new Random(42);
        File.WriteAllText(trainCsv, BuildCsv(
            $"{korFeature},{korLabel}",
            Enumerable.Range(0, 50).Select(_ => { var f = (float)rng.NextDouble() * 10; return $"{f},{f * 2 + 1}"; })),
            new System.Text.UTF8Encoding(true));

        var loaderColumns = new[]
        {
            new TextLoader.Column(korFeature, DataKind.Single, 0),
            new TextLoader.Column(korLabel, DataKind.Single, 1),
        };
        var trainData = _mlContext.Data.CreateTextLoader(loaderColumns, hasHeader: true, separatorChar: ',').Load(trainCsv);
        var pipeline = _mlContext.Transforms.Concatenate("Features", korFeature)
            .Append(_mlContext.Regression.Trainers.SingleThreadSdca(labelColumnName: korLabel, featureColumnName: "Features"));
        var model = pipeline.Fit(trainData);
        var modelPath = Path.Combine(_testDir, "regression_kor.zip");
        _mlContext.Model.Save(model, trainData.Schema, modelPath);

        // Test data written in CP949 (the pre-fix code read it as UTF-8 → garbled Korean header).
        var testCsv = Path.Combine(_testDir, "test_kor_cp949.csv");
        File.WriteAllText(testCsv, BuildCsv(
            $"{korFeature},{korLabel}",
            Enumerable.Range(0, 10).Select(_ => { var f = (float)rng.NextDouble() * 10; return $"{f},{f * 2 + 1}"; })),
            System.Text.Encoding.GetEncoding(949));

        // Act + Assert: label is found, metrics returned (pre-fix this threw "label not found").
        var metrics = (await _engine.EvaluateAsync(modelPath, testCsv, korLabel, "regression")).Metrics;
        Assert.Contains("r_squared", metrics.Keys);
        Assert.Contains("mape", metrics.Keys);
        Assert.Equal(5, metrics.Count);
    }

    [Fact]
    public async Task EvaluateAsync_Clustering_ComputesNonZeroDaviesBouldinIndex()
    {
        // EvaluateClustering must pass featureColumnName to Clustering.Evaluate, else ML.NET
        // cannot compute the Davies-Bouldin Index and reports it as 0 — the exact evaluate-path twin
        // of the K-search fix (the same omission, in TrainingRunner). Three well-separated
        // clusters must yield a finite, positive DBI plus the cluster-distribution metrics.
        var (modelPath, testDataPath) = TrainSimpleClusteringModel();

        var metrics = (await _engine.EvaluateAsync(modelPath, testDataPath, "Feature1", "clustering")).Metrics;

        Assert.Contains("davies_bouldin_index", metrics.Keys);
        Assert.True(metrics["davies_bouldin_index"] > 0,
            $"DBI must be positive when featureColumnName is supplied; got {metrics["davies_bouldin_index"]}");
        Assert.Contains("average_distance", metrics.Keys);
        Assert.Contains("cluster_count", metrics.Keys);
        Assert.Equal(3, metrics["cluster_count"]);
    }

    private sealed class FeaturesRow
    {
        [Microsoft.ML.Data.VectorType(2)]
        public float[] Features { get; set; } = [];
    }

    [Fact]
    public async Task EvaluateAsync_ClusteringWithoutALabel_EvaluatesAndReportsNoMutualInformation()
    {
        // A clustering project records an empty label. Evaluate looked for a column named "" in the file and failed with
        // "Specified label column '' was not found" - on every unlabeled clustering model. With no label ML.NET has no
        // mutual information (NaN), which was reported as 0. The model reads "Features", as one trained through
        // MLoop does (the loader merges the file's numeric columns into it).
        var rng = new Random(42);
        (float X, float Y)[] centers = { (0f, 0f), (10f, 10f), (20f, 0f) };
        var rows = Enumerable.Range(0, 60).Select(i => (X: centers[i % 3].X + (float)rng.NextDouble(), Y: centers[i % 3].Y + (float)rng.NextDouble())).ToList();
        var trainData = _mlContext.Data.LoadFromEnumerable(rows.Select(r => new FeaturesRow { Features = [r.X, r.Y] }));
        var model = _mlContext.Clustering.Trainers.KMeans(featureColumnName: "Features", numberOfClusters: 3).Fit(trainData);
        var modelPath = Path.Combine(_testDir, "clustering_unlabeled.zip");
        _mlContext.Model.Save(model, trainData.Schema, modelPath);
        var testDataPath = Path.Combine(_testDir, "clustering_unlabeled.csv");
        File.WriteAllText(testDataPath, BuildCsv("f0,f1", rows.Take(30).Select(r => FormattableString.Invariant($"{r.X},{r.Y}"))));

        var metrics = (await _engine.EvaluateAsync(modelPath, testDataPath, "", "clustering")).Metrics;

        Assert.Contains("average_distance", metrics.Keys);
        Assert.DoesNotContain("normalized_mutual_information", metrics.Keys);
    }

    [Fact]
    public async Task EvaluateAsync_Ranking_PreservesGroupColumn_ReturnsNdcg()
    {
        // the evaluate path (LoadTestData) did not apply ApplyColumnPreservation — the predict-side fix
        // that keeps a ranking model's group column individually addressable so the GroupId key
        // transform can find it. InferColumns merged the numeric group column into the Features range,
        // so model.Transform threw "Could not find input column", which EvaluateRanking's catch{}
        // silently swallowed into an empty metric dict — the silent evaluate twin of that.
        var (modelPath, testDataPath) = TrainSimpleRankingModel();

        var metrics = (await _engine.EvaluateAsync(modelPath, testDataPath, "Label", "ranking",
            groupColumn: "QueryId")).Metrics;

        Assert.NotEmpty(metrics);
        Assert.Contains("ndcg", metrics.Keys);
    }

    [Fact]
    public async Task EvaluateAsync_Ranking_CountsTheQueriesOfTheFile_NotTheOnesTheModelSaw()
    {
        // The model's group key is fitted on the queries it trained on; a query it never saw maps to the missing key, so a
        // file of held-out queries was scored as ONE list of all its rows. The same rows under ids the model never saw must
        // be scored exactly as under the ids it did - the metrics describe the file's queries, not the model's memory of ids.
        var (modelPath, seenPath) = TrainSimpleRankingModel();
        var unseenPath = Path.Combine(_testDir, "ranking_test_unseen.csv");
        var lines = File.ReadAllLines(seenPath, new System.Text.UTF8Encoding(true));
        File.WriteAllLines(unseenPath, lines.Select((l, i) => i == 0 ? l : $"{1000 + int.Parse(l.Split(',')[0], System.Globalization.CultureInfo.InvariantCulture)}{l[l.IndexOf(',')..]}"));

        var seen = (await _engine.EvaluateAsync(modelPath, seenPath, "Label", "ranking", groupColumn: "QueryId")).Metrics;
        var unseen = (await _engine.EvaluateAsync(modelPath, unseenPath, "Label", "ranking", groupColumn: "QueryId")).Metrics;

        Assert.Equal(seen.Keys.OrderBy(k => k, StringComparer.Ordinal), unseen.Keys.OrderBy(k => k, StringComparer.Ordinal));
        foreach (var (name, value) in seen)
            Assert.True(Math.Abs(value - unseen[name]) < 1e-9, $"{name}: {value} for the ids the model saw, {unseen[name]} for ids it did not");
    }

    [Theory]
    [InlineData("every id", 0)]
    [InlineData("one id", 5)]
    public async Task EvaluateAsync_Ranking_RefusesRowsWhoseQueryItCannotRead(string which, int onlyRow)
    {
        // An id the model's number column cannot read is the missing key, and rows that share it were scored as one query: a file
        // of such ids alone was a single list of all its rows, with an NDCG of 1.
        var (modelPath, readable) = TrainSimpleRankingModel();
        var path = Path.Combine(_testDir, $"ranking_{which.Replace(' ', '_')}.csv");
        var lines = File.ReadAllLines(readable, new System.Text.UTF8Encoding(true));
        File.WriteAllLines(path, lines.Select((l, i) => i == 0 || (onlyRow > 0 && i != onlyRow) ? l : $"q{l}"));

        var schema = new MLoop.Core.Models.InputSchemaInfo
        {
            CapturedAt = DateTime.UnixEpoch,
            Columns = [.. new[] { "QueryId", "Feature1", "Feature2", "Label" }.Select(name => new MLoop.Core.Models.ColumnSchema
            {
                Name = name, DataType = "Numeric", Purpose = name == "Label" ? "Label" : "Feature", ReadByName = name == "QueryId",
            })],
        };
        var refusal = await Assert.ThrowsAsync<MLoop.Core.Data.UnusableColumnException>(
            () => _engine.EvaluateAsync(modelPath, path, "Label", "ranking", trainedSchema: schema, groupColumn: "QueryId"));

        Assert.StartsWith($"{(onlyRow > 0 ? 1 : lines.Length - 1)} of {lines.Length - 1} rows have no query id in 'QueryId'", refusal.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task EvaluateAsync_Recommendation_PreservesUserItemColumns_ReturnsMetrics()
    {
        // The user/item half: a recommendation model maps the user and item columns to keys
        // individually (MapValueToKey), so evaluate must keep them addressable — the same root cause
        // and fix as the ranking group column. This pins that EvaluateAsync threads user/item through
        // to ApplyColumnPreservation so MatrixFactorization evaluation works end-to-end.
        var (modelPath, testDataPath) = TrainSimpleRecommendationModel();

        var metrics = (await _engine.EvaluateAsync(modelPath, testDataPath, "Rating", "recommendation",
            userColumn: "UserId", itemColumn: "ItemId")).Metrics;

        Assert.NotEmpty(metrics);
        Assert.Contains("rmse", metrics.Keys);
    }

    [Fact]
    public async Task EvaluateAsync_AnomalyDetection_ReturnsCountMetrics()
    {
        // Anomaly detection (RandomizedPca, unsupervised) has no group/user/item columns, so it is
        // immune to the column-merge crash — this pins that the evaluate path returns its
        // manual-count metrics (the AnomalyDetection.Evaluate AUC path falls back to counting when the
        // label isn't a bool, which is the common unsupervised case). Guards the evaluate slice's
        // last tabular task family against regression.
        var (modelPath, testDataPath) = TrainSimpleAnomalyModel();

        var metrics = (await _engine.EvaluateAsync(modelPath, testDataPath, "Label", "anomaly-detection")).Metrics;

        Assert.NotEmpty(metrics);
        Assert.Contains("total_count", metrics.Keys);
        Assert.True(metrics["total_count"] > 0);
    }

    #endregion

    #region Helpers

    private string CreateBomCsv(string fileName, string content)
    {
        var path = Path.Combine(_testDir, fileName);
        File.WriteAllText(path, content, new System.Text.UTF8Encoding(true));
        return path;
    }

    private (string modelPath, string testDataPath) TrainSimpleRegressionModel()
    {
        var data = new List<NumericRow>();
        var rng = new Random(42);
        for (int i = 0; i < 50; i++)
        {
            var f = (float)rng.NextDouble() * 10;
            data.Add(new NumericRow { Feature1 = f, Label = f * 2 + 1 });
        }

        var trainData = _mlContext.Data.LoadFromEnumerable(data);
        var pipeline = _mlContext.Transforms.Concatenate("Features", "Feature1")
            .Append(_mlContext.Regression.Trainers.SingleThreadSdca(labelColumnName: "Label", featureColumnName: "Features"));

        var model = pipeline.Fit(trainData);

        var modelPath = Path.Combine(_testDir, "regression.zip");
        _mlContext.Model.Save(model, trainData.Schema, modelPath);

        // Create test data CSV
        var testPath = CreateBomCsv("regression_test.csv", BuildCsv(
            "Feature1,Label",
            data.Take(10).Select(r => $"{r.Feature1},{r.Label}")));

        return (modelPath, testPath);
    }

    private (string modelPath, string testDataPath) TrainSimpleBinaryModel()
    {
        var data = new List<BinaryRow>();
        var rng = new Random(42);
        for (int i = 0; i < 50; i++)
        {
            var f = (float)rng.NextDouble() * 10;
            data.Add(new BinaryRow { Feature1 = f, Label = f > 5 });
        }

        var trainData = _mlContext.Data.LoadFromEnumerable(data);
        var pipeline = _mlContext.Transforms.Concatenate("Features", "Feature1")
            .Append(_mlContext.BinaryClassification.Trainers.SingleThreadSdcaLogisticRegression(
                labelColumnName: "Label", featureColumnName: "Features"));

        var model = pipeline.Fit(trainData);

        var modelPath = Path.Combine(_testDir, "binary.zip");
        _mlContext.Model.Save(model, trainData.Schema, modelPath);

        var testPath = CreateBomCsv("binary_test.csv", BuildCsv(
            "Feature1,Label",
            data.Take(10).Select(r => $"{r.Feature1},{(r.Label ? "true" : "false")}")));

        return (modelPath, testPath);
    }

    private (string modelPath, string testDataPath) TrainSimpleMulticlassModel()
    {
        var data = new List<MulticlassRow>();
        var rng = new Random(42);
        string[] classes = { "A", "B", "C" };
        for (int i = 0; i < 60; i++)
        {
            var classIdx = i % 3;
            var f = (float)(classIdx * 10 + rng.NextDouble() * 3);
            data.Add(new MulticlassRow { Feature1 = f, Label = classes[classIdx] });
        }

        var trainData = _mlContext.Data.LoadFromEnumerable(data);
        var pipeline = _mlContext.Transforms.Conversion.MapValueToKey("Label")
            .Append(_mlContext.Transforms.Concatenate("Features", "Feature1"))
            .Append(_mlContext.MulticlassClassification.Trainers.SingleThreadSdcaMaximumEntropy(
                labelColumnName: "Label", featureColumnName: "Features"))
            .Append(_mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

        var model = pipeline.Fit(trainData);

        var modelPath = Path.Combine(_testDir, "multiclass.zip");
        _mlContext.Model.Save(model, trainData.Schema, modelPath);

        var testPath = CreateBomCsv("multiclass_test.csv", BuildCsv(
            "Feature1,Label",
            data.Take(15).Select(r => $"{r.Feature1},{r.Label}")));

        return (modelPath, testPath);
    }

    private (string modelPath, string testDataPath) TrainSimpleClusteringModel()
    {
        // Three well-separated 2D clusters so the Davies-Bouldin Index is small but clearly positive.
        var data = new List<ClusterRow>();
        var rng = new Random(42);
        (float X, float Y)[] centers = { (0f, 0f), (10f, 10f), (20f, 0f) };
        for (int i = 0; i < 60; i++)
        {
            var c = centers[i % 3];
            data.Add(new ClusterRow
            {
                Feature1 = c.X + (float)rng.NextDouble(),
                Feature2 = c.Y + (float)rng.NextDouble(),
            });
        }

        var trainData = _mlContext.Data.LoadFromEnumerable(data);
        var pipeline = _mlContext.Transforms.Concatenate("Features", "Feature1", "Feature2")
            .Append(_mlContext.Clustering.Trainers.KMeans(featureColumnName: "Features", numberOfClusters: 3));

        var model = pipeline.Fit(trainData);

        var modelPath = Path.Combine(_testDir, "clustering.zip");
        _mlContext.Model.Save(model, trainData.Schema, modelPath);

        // Test rows span all three clusters (5 per cluster) so PredictedLabel yields cluster_count == 3.
        var testRows = new List<ClusterRow>();
        for (int cluster = 0; cluster < 3; cluster++)
            testRows.AddRange(data.Where((_, idx) => idx % 3 == cluster).Take(5));

        var testPath = CreateBomCsv("clustering_test.csv", BuildCsv(
            "Feature1,Feature2",
            testRows.Select(r => $"{r.Feature1},{r.Feature2}")));

        return (modelPath, testPath);
    }

    private (string modelPath, string testDataPath) TrainSimpleRankingModel()
    {
        // Ranking: a numeric query_id (group) + 2 features + a 0-4 relevance label. The group column
        // is numeric and adjacent to the features, so InferColumns merges it into the Features range
        // unless preserved — the exact predict-side shape, now on the evaluate path. We build the model
        // on data loaded through CsvDataLoader (same InferColumns + group-preservation as evaluate),
        // so the model's feature columns line up with what EvaluationEngine.LoadTestData produces.
        var rng = new Random(42);
        var dataRows = new List<string>();
        for (int q = 0; q < 12; q++)
            for (int d = 0; d < 5; d++)
                dataRows.Add($"{q},{rng.NextDouble():F4},{rng.NextDouble():F4},{rng.Next(0, 5)}");

        var trainCsv = CreateBomCsv("ranking_train.csv", BuildCsv("QueryId,Feature1,Feature2,Label", dataRows));

        var loader = new CsvDataLoader(_mlContext);
        var trainData = loader.LoadData(trainCsv, "Label", "ranking", new[] { "QueryId" });

        var featureColumns = trainData.Schema
            .Where(c => !c.IsHidden && c.Name != "QueryId" && c.Name != "Label")
            .Select(c => c.Name)
            .ToArray();

        var pipeline = _mlContext.Transforms.Conversion.ConvertType("Label", outputKind: DataKind.Single)
            .Append(_mlContext.Transforms.Conversion.MapValueToKey("GroupId", "QueryId"))
            .Append(_mlContext.Transforms.Concatenate("Features", featureColumns))
            .Append(_mlContext.Ranking.Trainers.FastTree(
                labelColumnName: "Label", featureColumnName: "Features", rowGroupColumnName: "GroupId"));

        var model = pipeline.Fit(trainData);

        var modelPath = Path.Combine(_testDir, "ranking.zip");
        _mlContext.Model.Save(model, trainData.Schema, modelPath);

        var testPath = CreateBomCsv("ranking_test.csv", BuildCsv(
            "QueryId,Feature1,Feature2,Label", dataRows.Take(20)));

        return (modelPath, testPath);
    }

    private (string modelPath, string testDataPath) TrainSimpleRecommendationModel()
    {
        // UserId, ItemId (mapped to keys) + a 1-5 rating. user/item are numeric and adjacent, so
        // InferColumns merges them into the Features range unless preserved — the user/item half of
        // The same, built on CsvDataLoader-loaded data so the column structure matches evaluate's.
        var rng = new Random(42);
        var dataRows = new List<string>();
        for (int u = 0; u < 15; u++)
            for (int it = 0; it < 8; it++)
                dataRows.Add($"{u},{it},{rng.Next(1, 6)}");

        var trainCsv = CreateBomCsv("rec_train.csv", BuildCsv("UserId,ItemId,Rating", dataRows));

        var loader = new CsvDataLoader(_mlContext);
        var trainData = loader.LoadData(trainCsv, "Rating", "recommendation", new[] { "UserId", "ItemId" });

        var pipeline = _mlContext.Transforms.Conversion.MapValueToKey("UserKey", "UserId")
            .Append(_mlContext.Transforms.Conversion.MapValueToKey("ItemKey", "ItemId"))
            .Append(_mlContext.Recommendation().Trainers.MatrixFactorization(
                labelColumnName: "Rating",
                matrixColumnIndexColumnName: "UserKey",
                matrixRowIndexColumnName: "ItemKey",
                numberOfIterations: 20,
                approximationRank: 8));

        var model = pipeline.Fit(trainData);

        var modelPath = Path.Combine(_testDir, "recommendation.zip");
        _mlContext.Model.Save(model, trainData.Schema, modelPath);

        var testPath = CreateBomCsv("rec_test.csv", BuildCsv("UserId,ItemId,Rating", dataRows.Take(30)));

        return (modelPath, testPath);
    }

    private (string modelPath, string testDataPath) TrainSimpleAnomalyModel()
    {
        // Two features with a few obvious outliers + a 0/1 anomaly label. RandomizedPca is
        // unsupervised (ignores the label at train); evaluate uses PredictedLabel for the count metrics.
        var rng = new Random(42);
        var dataRows = new List<string>();
        for (int i = 0; i < 80; i++)
        {
            bool anomaly = i % 10 == 0;
            var f1 = anomaly ? 50 + rng.NextDouble() * 5 : rng.NextDouble() * 5;
            var f2 = anomaly ? 50 + rng.NextDouble() * 5 : rng.NextDouble() * 5;
            dataRows.Add($"{f1:F3},{f2:F3},{(anomaly ? 1 : 0)}");
        }

        var trainCsv = CreateBomCsv("anomaly_train.csv", BuildCsv("F1,F2,Label", dataRows));

        var loader = new CsvDataLoader(_mlContext);
        var trainData = loader.LoadData(trainCsv, "Label", "anomaly-detection", null);

        var featureColumns = trainData.Schema
            .Where(c => !c.IsHidden && c.Name != "Label")
            .Select(c => c.Name)
            .ToArray();

        var pipeline = _mlContext.Transforms.Concatenate("Features", featureColumns)
            .Append(_mlContext.AnomalyDetection.Trainers.RandomizedPca(
                featureColumnName: "Features", rank: 1, oversampling: 20));

        var model = pipeline.Fit(trainData);

        var modelPath = Path.Combine(_testDir, "anomaly.zip");
        _mlContext.Model.Save(model, trainData.Schema, modelPath);

        var testPath = CreateBomCsv("anomaly_test.csv", BuildCsv("F1,F2,Label", dataRows.Take(30)));

        return (modelPath, testPath);
    }

    private static string BuildCsv(string header, IEnumerable<string> rows)
    {
        return header + "\n" + string.Join("\n", rows) + "\n";
    }

    private bool[] ReadBoolColumn(IDataView data, string columnName)
    {
        var col = data.Schema[columnName];
        var values = new List<bool>();
        using var cursor = data.GetRowCursor(new[] { col });
        var getter = cursor.GetGetter<bool>(col);
        while (cursor.MoveNext())
        {
            bool val = default;
            getter(ref val);
            values.Add(val);
        }
        return values.ToArray();
    }

    private sealed class StringLabelRow
    {
        public string Label { get; set; } = "";
        public float Feature1 { get; set; }
    }

    private sealed class NumericRow
    {
        public float Feature1 { get; set; }
        public float Label { get; set; }
    }

    private sealed class BinaryRow
    {
        public float Feature1 { get; set; }
        public bool Label { get; set; }
    }

    private sealed class MulticlassRow
    {
        public float Feature1 { get; set; }
        public string Label { get; set; } = "";
    }

    private sealed class ClusterRow
    {
        public float Feature1 { get; set; }
        public float Feature2 { get; set; }
    }


    #endregion
}
