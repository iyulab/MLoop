using MLoop.Ops.ML;

namespace MLoop.Tests.Infrastructure.ML;

/// <summary>
/// Unit tests for <see cref="MetricPolicy"/> — the CLI promotion-gate metric policy
/// (alias/canonical resolution, quality-gate thresholds, degenerate-model detection).
/// Extracted from ModelRegistryTests alongside the helpers themselves (SRP).
/// </summary>
public class MetricPolicyTests
{
    [Theory]
    [InlineData("f1", "f1_score")]            // alias → canonical
    [InlineData("F1", "f1_score")]            // case-insensitive
    [InlineData("f1_score", "f1_score")]      // exact match
    [InlineData("r2", "r_squared")]
    [InlineData("log-loss", "log_loss")]      // hyphen normalized
    [InlineData("accuracy", "accuracy")]      // binary keeps accuracy
    [InlineData("auc", "auc")]
    // spellings the shipped examples and ML.NET use — read through MetricNames, the one vocabulary,
    // rather than an alias switch of this policy's own
    [InlineData("F1Score", "f1_score")]
    [InlineData("RSquared", "r_squared")]
    [InlineData("AreaUnderRocCurve", "auc")]
    public void ResolveMetricKey_MapsAliasToStoredKey(string input, string expected)
    {
        var available = new[] { "accuracy", "auc", "f1_score", "precision", "recall", "r_squared", "log_loss" };
        Assert.Equal(expected, MetricPolicy.ResolveMetricKey(input, available));
    }

    [Fact]
    public void ResolveMetricKey_MulticlassAccuracy_FallsBackToMicroMacro()
    {
        // Multiclass stores macro/micro_accuracy, not plain "accuracy".
        var available = new[] { "macro_accuracy", "micro_accuracy", "log_loss" };
        Assert.Equal("micro_accuracy", MetricPolicy.ResolveMetricKey("accuracy", available));
    }

    [Fact]
    public void ResolveMetricKey_UnknownMetric_ReturnsNull()
    {
        var available = new[] { "accuracy", "f1_score" };
        Assert.Null(MetricPolicy.ResolveMetricKey("nonsense", available));
    }

    [Theory]
    [InlineData("r_squared", 0.0)]
    [InlineData("auc", 0.5)]
    [InlineData("accuracy", 0.0)]
    [InlineData("f1_score", 0.0)]
    [InlineData("map_50", 0.0)]
    [InlineData("map_50_95", 0.0)]
    public void GetMinimumMetricThreshold_ReturnsExpectedValues(string metric, double expected)
    {
        var threshold = MetricPolicy.GetMinimumMetricThreshold(metric);
        Assert.NotNull(threshold);
        Assert.Equal(expected, threshold.Value);
    }

    [Theory]
    [InlineData("mae")]
    [InlineData("rmse")]
    [InlineData("mse")]
    public void GetMinimumMetricThreshold_ErrorMetrics_ReturnsNull(string metric)
    {
        var threshold = MetricPolicy.GetMinimumMetricThreshold(metric);
        Assert.Null(threshold);
    }

    [Theory]
    [InlineData("accuracy", 2, 0.5)]     // Binary: 1/2
    [InlineData("accuracy", 3, 0.3333)]  // 3-class: 1/3
    [InlineData("accuracy", 10, 0.1)]    // 10-class: 1/10
    [InlineData("macro_accuracy", 5, 0.2)] // 5-class: 1/5
    public void GetMinimumMetricThreshold_WithClassCount_ReturnsDynamicThreshold(
        string metric, int classCount, double expected)
    {
        var threshold = MetricPolicy.GetMinimumMetricThreshold(metric, classCount);
        Assert.NotNull(threshold);
        Assert.Equal(expected, threshold.Value, 3); // precision to 3 decimal places
    }

    [Fact]
    public void GetMinimumMetricThreshold_AccuracyWithoutClassCount_ReturnsZero()
    {
        var threshold = MetricPolicy.GetMinimumMetricThreshold("accuracy");
        Assert.NotNull(threshold);
        Assert.Equal(0.0, threshold.Value);
    }

    [Fact]
    public void GetMinimumMetricThreshold_AccuracyWithClassCount_HigherThanWithout()
    {
        var withoutClass = MetricPolicy.GetMinimumMetricThreshold("accuracy");
        var withClass = MetricPolicy.GetMinimumMetricThreshold("accuracy", 3);
        Assert.True(withClass > withoutClass);
    }

    [Fact]
    public void Accuracy_floor_rises_to_the_majority_class_on_imbalanced_data()
    {
        // The case this exists for, measured downstream: a binary label 99.2% of one class, and a
        // model scoring 0.986 — worse than answering with a constant, yet clearing the 1/N = 0.5
        // floor with room to spare.
        var floor = MetricPolicy.GetMinimumMetricThreshold("accuracy", classCount: 2, majorityClassRatio: 0.992);

        Assert.NotNull(floor);
        Assert.Equal(0.992, floor.Value, 3);
        Assert.True(0.986 < floor.Value, "a model below the no-information rate must not clear the gate");
    }

    [Fact]
    public void Accuracy_floor_keeps_the_random_baseline_when_the_majority_class_is_weaker()
    {
        // Balanced 4-class data: the majority class is ~1/4, so neither trivial model dominates and
        // the floor must not *drop* to the smaller of the two.
        var floor = MetricPolicy.GetMinimumMetricThreshold("accuracy", classCount: 4, majorityClassRatio: 0.26);

        Assert.Equal(0.26, floor!.Value, 3);
        Assert.True(floor.Value >= 1.0 / 4);
    }

    [Fact]
    public void An_unmeasured_majority_ratio_leaves_the_random_baseline_untouched()
    {
        // Experiments trained before the ratio was recorded, and numeric labels, carry null. Null is
        // "not measured" — reading it as 0 would be a fabricated baseline.
        Assert.Equal(
            MetricPolicy.GetMinimumMetricThreshold("accuracy", classCount: 3),
            MetricPolicy.GetMinimumMetricThreshold("accuracy", classCount: 3, majorityClassRatio: null));
    }

    [Theory]
    [InlineData("macro_accuracy")]
    [InlineData("macro_f1")]
    public void Macro_metrics_keep_the_random_baseline_because_that_is_what_a_constant_model_scores(string metric)
    {
        // Not an oversight: always predicting one class gives recall 1 on that class and 0 on every
        // other, so its macro accuracy is exactly 1/N however imbalanced the data is. Raising these
        // to the majority ratio would reject models that genuinely beat the trivial one.
        var floor = MetricPolicy.GetMinimumMetricThreshold(metric, classCount: 5, majorityClassRatio: 0.9);

        Assert.Equal(0.2, floor!.Value, 3);
    }

    [Theory]
    [InlineData("auto", "image-classification", "micro_accuracy")]
    [InlineData("auto", "regression", "r_squared")]
    [InlineData("auto", "binary-classification", "auc")]
    [InlineData("auto", "multiclass-classification", "macro_accuracy")]
    [InlineData("auto", "anomaly-detection", "auc")]
    [InlineData("f1", "binary-classification", "f1_score")]   // explicit metric still wins
    [InlineData("auto", "object-detection", "map_50_95")]
    [InlineData("auto", "no-such-task", null)]
    [InlineData("auto", null, null)]
    public void ResolveCanonicalMetricKey_FallsBackToTaskDefault(string metric, string? task, string? expected)
    {
        var available = new[]
        {
            "accuracy", "micro_accuracy", "macro_accuracy", "log_loss",
            "auc", "f1_score", "r_squared", "map_50", "map_50_95"
        };
        Assert.Equal(expected, MetricPolicy.ResolveCanonicalMetricKey(metric, task, available));
    }

    [Fact]
    public void ResolveCanonicalMetricKey_TaskDefaultAbsentFromMetrics_ReturnsNull()
    {
        // regression default r_squared, but the metrics dict lacks it → null (no false threshold).
        var available = new[] { "mae", "rmse" };
        Assert.Null(MetricPolicy.ResolveCanonicalMetricKey("auto", "regression", available));
    }

    [Theory]
    // After converging on the shared TaskMetadata source of truth, the gate resolves a
    // canonical metric for tasks the old DefaultMetricForTask switch left as null (clustering,
    // forecasting, ranking, recommendation, time-series-anomaly). Blocking is unaffected (these
    // are error/threshold-less metrics) but production comparison now uses the right metric.
    [InlineData("forecasting", "mae", "mae")]
    [InlineData("clustering", "average_distance", "average_distance")]
    [InlineData("ranking", "ndcg", "ndcg")]
    [InlineData("recommendation", "rmse", "rmse")]
    [InlineData("time-series-anomaly", "detection_rate", "detection_rate")]
    [InlineData("text-classification", "micro_accuracy", "micro_accuracy")]
    public void ResolveCanonicalMetricKey_ResolvesConvergedTaskMetrics(string task, string availableMetric, string expected)
    {
        var available = new[] { availableMetric, "log_loss" };
        Assert.Equal(expected, MetricPolicy.ResolveCanonicalMetricKey("auto", task, available));
    }

    #region IsClassificationDegenerateModel

    [Fact]
    public void IsClassificationDegenerateModel_BinaryHighAccZeroF1_ReturnsTrue()
    {
        var metrics = new Dictionary<string, double>
        {
            ["accuracy"] = 0.95,
            ["f1_score"] = 0.0
        };

        Assert.True(MetricPolicy.IsClassificationDegenerateModel(metrics));
    }

    [Fact]
    public void IsClassificationDegenerateModel_MulticlassHighAccZeroF1_ReturnsTrue()
    {
        var metrics = new Dictionary<string, double>
        {
            ["macro_accuracy"] = 0.80,
            ["macro_f1"] = 0.0
        };

        Assert.True(MetricPolicy.IsClassificationDegenerateModel(metrics));
    }

    [Fact]
    public void IsClassificationDegenerateModel_NormalMetrics_ReturnsFalse()
    {
        var metrics = new Dictionary<string, double>
        {
            ["accuracy"] = 0.85,
            ["f1_score"] = 0.78
        };

        Assert.False(MetricPolicy.IsClassificationDegenerateModel(metrics));
    }

    [Fact]
    public void IsClassificationDegenerateModel_LowAccZeroF1_ReturnsFalse()
    {
        // Low accuracy + zero F1 = just a bad model, not degenerate
        var metrics = new Dictionary<string, double>
        {
            ["accuracy"] = 0.3,
            ["f1_score"] = 0.0
        };

        Assert.False(MetricPolicy.IsClassificationDegenerateModel(metrics));
    }

    [Fact]
    public void IsClassificationDegenerateModel_RegressionMetrics_ReturnsFalse()
    {
        var metrics = new Dictionary<string, double>
        {
            ["r_squared"] = 0.9,
            ["rmse"] = 0.5
        };

        Assert.False(MetricPolicy.IsClassificationDegenerateModel(metrics));
    }

    [Fact]
    public void IsClassificationDegenerateModel_MulticlassNearZeroF1_ReturnsTrue()
    {
        // macro_f1 = 0.0005 (below 0.001 threshold) with decent macro_accuracy
        var metrics = new Dictionary<string, double>
        {
            ["macro_accuracy"] = 0.85,
            ["macro_f1"] = 0.0005
        };

        Assert.True(MetricPolicy.IsClassificationDegenerateModel(metrics));
    }

    [Fact]
    public void IsClassificationDegenerateModel_MulticlassLowButNotZeroF1_ReturnsFalse()
    {
        // macro_f1 = 0.05 (above 0.001 threshold) — poor but not degenerate
        var metrics = new Dictionary<string, double>
        {
            ["macro_accuracy"] = 0.6,
            ["macro_f1"] = 0.05
        };

        Assert.False(MetricPolicy.IsClassificationDegenerateModel(metrics));
    }

    [Fact]
    public void IsClassificationDegenerateModel_BinaryAlwaysPositiveZeroNegativeRecall_ReturnsTrue()
    {
        // model always predicts the (majority) positive class — recall=1, F1 stays
        // high (2*prevalence/(1+prevalence)) since F1 is computed on the positive class,
        // so accuracy/f1_score/auc alone look healthy. negative_recall=0 is the only
        // signal that the model never once predicted the negative class. Reproduces the
        // A live case: accuracy=0.747, f1_score=0.855, negative_recall=0.
        var metrics = new Dictionary<string, double>
        {
            ["accuracy"] = 0.7468,
            ["f1_score"] = 0.8550,
            ["recall"] = 1.0,
            ["negative_recall"] = 0.0
        };

        Assert.True(MetricPolicy.IsClassificationDegenerateModel(metrics));
    }

    [Fact]
    public void IsClassificationDegenerateModel_BinaryHealthyNegativeRecall_ReturnsFalse()
    {
        var metrics = new Dictionary<string, double>
        {
            ["accuracy"] = 0.85,
            ["f1_score"] = 0.78,
            ["recall"] = 0.80,
            ["negative_recall"] = 0.88
        };

        Assert.False(MetricPolicy.IsClassificationDegenerateModel(metrics));
    }

    [Fact]
    public void IsClassificationDegenerateModel_LowAccZeroNegativeRecall_ReturnsFalse()
    {
        // Low accuracy + zero negative_recall = just a bad model, not the degenerate pattern
        var metrics = new Dictionary<string, double>
        {
            ["accuracy"] = 0.4,
            ["f1_score"] = 0.3,
            ["negative_recall"] = 0.0
        };

        Assert.False(MetricPolicy.IsClassificationDegenerateModel(metrics));
    }

    [Theory]
    [InlineData(0.5)]   // ranks like chance — the floor itself
    [InlineData(0.42)]  // ranks worse than chance
    public void IsClassificationDegenerateModel_OneClassAndNoRanking_ReturnsTrue(double auc)
    {
        var metrics = new Dictionary<string, double> { ["accuracy"] = 0.991, ["f1_score"] = 0, ["negative_recall"] = 1, ["auc"] = auc };

        Assert.True(MetricPolicy.IsClassificationDegenerateModel(metrics));
        Assert.Null(MetricPolicy.SingleClassAtThreshold(metrics));
    }

    [Fact]
    public void OneClassAtThresholdButRanksWell_IsAWarningNotDegenerate()
    {
        var metrics = new Dictionary<string, double> { ["accuracy"] = 0.969, ["f1_score"] = 0, ["negative_recall"] = 1, ["auc"] = 0.968 };

        Assert.False(MetricPolicy.IsClassificationDegenerateModel(metrics));
        var warning = MetricPolicy.SingleClassAtThreshold(metrics)!;
        Assert.Contains("auc 0.9680", warning);
        Assert.Contains("answers negative", warning);
    }

    [Fact]
    public void AlwaysPositiveButRanks_IsAWarningThatNamesThePositiveClass()
    {
        var metrics = new Dictionary<string, double> { ["accuracy"] = 0.7468, ["f1_score"] = 0.855, ["negative_recall"] = 0, ["auc"] = 0.772 };

        Assert.False(MetricPolicy.IsClassificationDegenerateModel(metrics));
        Assert.Contains("answers positive", MetricPolicy.SingleClassAtThreshold(metrics));
    }

    [Theory]
    [InlineData(0.85, 0.78, 0.88, 0.9)]   // healthy
    [InlineData(0.95, 0.0, 1.0, double.NaN)] // no auc recorded — degenerate, not a warning
    public void SingleClassAtThreshold_OtherShapes_ReturnsNull(double acc, double f1, double negRecall, double auc)
    {
        var metrics = new Dictionary<string, double> { ["accuracy"] = acc, ["f1_score"] = f1, ["negative_recall"] = negRecall };
        if (!double.IsNaN(auc)) metrics["auc"] = auc;

        Assert.Null(MetricPolicy.SingleClassAtThreshold(metrics));
    }

    #endregion

    #region GetMinimumMetricThreshold

    [Theory]
    [InlineData("r_squared", null, 0.0)]
    [InlineData("auc", null, 0.5)]
    [InlineData("f1_score", null, 0.0)]
    public void GetMinimumMetricThreshold_KnownMetrics_ReturnsThreshold(string metric, int? classCount, double expected)
    {
        var result = MetricPolicy.GetMinimumMetricThreshold(metric, classCount);
        Assert.NotNull(result);
        Assert.Equal(expected, result!.Value, precision: 4);
    }

    [Fact]
    public void GetMinimumMetricThreshold_AccuracyWithClassCount_ReturnsDynamic()
    {
        // 5 classes → threshold = 1/5 = 0.2
        var result = MetricPolicy.GetMinimumMetricThreshold("accuracy", 5);
        Assert.NotNull(result);
        Assert.Equal(0.2, result!.Value, precision: 4);
    }

    [Fact]
    public void GetMinimumMetricThreshold_UnknownMetric_ReturnsNull()
    {
        var result = MetricPolicy.GetMinimumMetricThreshold("custom_metric");
        Assert.Null(result);
    }

    [Fact]
    public void GetMinimumMetricThreshold_ErrorMetric_ReturnsNull()
    {
        var result = MetricPolicy.GetMinimumMetricThreshold("rmse");
        Assert.Null(result);
    }

    [Theory]
    [InlineData("f1_score", 2, 0.5)]
    [InlineData("f1_score", 3, 0.3333)]
    [InlineData("f1_score", 5, 0.2)]
    [InlineData("f1", 10, 0.1)]
    [InlineData("macro_f1", 4, 0.25)]
    [InlineData("macro_f1", 2, 0.5)]
    public void GetMinimumMetricThreshold_F1WithClassCount_ReturnsDynamic(string metric, int classCount, double expected)
    {
        var result = MetricPolicy.GetMinimumMetricThreshold(metric, classCount);
        Assert.NotNull(result);
        Assert.Equal(expected, result!.Value, precision: 4);
    }

    [Theory]
    [InlineData("f1_score")]
    [InlineData("f1")]
    [InlineData("macro_f1")]
    public void GetMinimumMetricThreshold_F1WithoutClassCount_ReturnsZero(string metric)
    {
        var result = MetricPolicy.GetMinimumMetricThreshold(metric);
        Assert.NotNull(result);
        Assert.Equal(0.0, result!.Value);
    }

    #endregion

    // MetricSanitizer records an undefined (NaN/∞) metric as the direction-aware worst-case
    // sentinel; its contract says such a value must never pass the promotion gate. The floor
    // gate only covers higher-is-better metrics, so this predicate is what blocks an
    // all-NaN-scoring degenerate regression (rmse = MaxValue) from auto-promoting.
    #region IsUndefinedMetricSentinel

    [Theory]
    [InlineData("rmse", double.MaxValue, true)]     // lower-better sentinel
    [InlineData("mae", double.MaxValue, true)]
    [InlineData("log_loss", double.MaxValue, true)]
    [InlineData("r_squared", double.MinValue, true)] // higher-better sentinel
    [InlineData("accuracy", double.MinValue, true)]
    [InlineData("rmse", double.MinValue, false)]     // wrong-direction extreme is not the sentinel
    [InlineData("r_squared", double.MaxValue, false)]
    [InlineData("rmse", 123.4, false)]               // ordinary values pass
    [InlineData("r_squared", -0.5, false)]           // bad-but-real values are the floor gate's job
    [InlineData("accuracy", 0.0, false)]
    public void IsUndefinedMetricSentinel_DetectsDirectionAwareWorstCase(string metric, double value, bool expected)
    {
        Assert.Equal(expected, MetricPolicy.IsUndefinedMetricSentinel(metric, value));
    }

    #endregion

    [Theory]
    // The class most training rows had is rare, or absent, among the test rows: guessing one class in N is the harder thing to beat.
    [InlineData("accuracy", 2, 0.10, 0.5)]
    [InlineData("micro_accuracy", 3, 0.0, 1.0 / 3)]
    [InlineData("macro_accuracy", 3, 0.0, 1.0 / 3)]
    // It is common: always answering it is.
    [InlineData("micro_accuracy", 3, 0.7, 0.7)]
    public void FloorOf_AnAccuracy_IsNeverBelowAGuess(string metric, int classes, double constant, double floor)
    {
        MLoop.Core.Models.ConstantAnswer[] baseline =
            [new(MLoop.Core.Models.ConstantAnswer.MostCommonClass, null, new Dictionary<string, double> { [metric] = constant })];

        // The whole table's share (0.9) is not asked for: it is not of the rows the model was tested on.
        var held = MetricPolicy.FloorOf(metric, classes, 0.9, baseline)!;

        Assert.Equal(floor, held.Value, 9);
        Assert.Equal(constant >= floor, held.SetBy is not null);
        Assert.True(held.Refuses(floor));
        Assert.False(held.Refuses(floor + 0.01));
    }

    #region IndistinguishableFromTheFloor

    /// <summary>
    /// A text classifier at accuracy 0.52 on 240 held-out rows (the most common class is 0.51) was promoted without a word: the gate's
    /// floor is a point estimate, and ±0.063 is what measuring a rate on 240 rows gives.
    /// </summary>
    [Fact]
    public void IndistinguishableFromTheFloor_SaysSo_WhenTheScoreIsWithinTheNoiseOfTheFloor()
    {
        var said = MetricPolicy.IndistinguishableFromTheFloor("micro_accuracy", 0.52, 0.51, 240);

        Assert.NotNull(said);
        Assert.Contains("240 held-out rows", said, StringComparison.Ordinal);
        Assert.Contains("0.5200", said, StringComparison.Ordinal);
        Assert.Contains("cannot be told from chance", said, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("accuracy", 0.80, 0.51, 240L)]        // far above the floor on 240 rows: a real model
    [InlineData("accuracy", 0.55, 0.51, 6000L)]       // the same few points on 6,000 rows is outside the noise (±0.013)
    [InlineData("accuracy", 0.51, 0.51, 240L)]        // at the floor: the gate refuses it, this says nothing
    [InlineData("accuracy", 0.40, 0.51, 240L)]        // below it: same
    [InlineData("auc", 0.52, 0.5, 240L)]              // not a rate a constant answer scores
    [InlineData("macro_accuracy", 0.52, 0.5, 240L)]
    public void IndistinguishableFromTheFloor_IsSilent_WhereTheScoreIsPlainlyAboveOrNotJudgedHere(string metric, double score, double floor, long rows)
        => Assert.Null(MetricPolicy.IndistinguishableFromTheFloor(metric, score, floor, rows));

    [Theory]
    [InlineData(null)]   // an experiment recorded before the row count, or a path that keeps no held-out partition
    [InlineData(0L)]
    public void IndistinguishableFromTheFloor_IsSilent_WithoutARowCount(long? rows)
        => Assert.Null(MetricPolicy.IndistinguishableFromTheFloor("accuracy", 0.52, 0.51, rows));

    #endregion
}
