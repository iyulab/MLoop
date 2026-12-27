using MLoop.Core.Evaluation;

namespace MLoop.Core.Tests.Evaluation;

/// <summary>
/// Locks the converged task→primary-metric source of truth. Previously this mapping was
/// duplicated across InitCommand, ModelRegistry, and TrainingEngine and drifted, producing
/// two defects: a silently skipped promotion gate and a falsely "Unknown" metric. These tests assert the single canonical answer per task. Co-located with
/// <see cref="MetricDirectionTests"/> in Core now that the metric-name half of metric knowledge
/// moved to <c>MLoop.Core.Evaluation</c> beside its direction half.
/// </summary>
public class TaskMetadataTests
{
    [Theory]
    [InlineData("binary-classification", "accuracy")]
    [InlineData("multiclass-classification", "macro_accuracy")]
    [InlineData("image-classification", "micro_accuracy")]
    [InlineData("text-classification", "micro_accuracy")]
    [InlineData("sentence-similarity", "r_squared")]
    [InlineData("ner", "macro_accuracy")]
    [InlineData("question-answering", "char_f1")]
    [InlineData("regression", "r_squared")]
    [InlineData("anomaly-detection", "auc")]
    [InlineData("clustering", "average_distance")]
    [InlineData("ranking", "ndcg")]
    [InlineData("forecasting", "mae")]
    [InlineData("time-series-anomaly", "detection_rate")]
    [InlineData("recommendation", "rmse")]
    [InlineData("object-detection", "map_50_95")]
    public void PrimaryMetric_ReturnsCanonicalMetricPerTask(string task, string expected)
    {
        Assert.Equal(expected, TaskMetadata.PrimaryMetric(task));
    }

    [Theory]
    [InlineData("unknown-task")]
    [InlineData(null)]
    public void PrimaryMetric_NoCanonicalMetric_ReturnsNull(string? task)
    {
        Assert.Null(TaskMetadata.PrimaryMetric(task));
    }

    [Theory]
    [InlineData("  regression  ", "r_squared")]   // trimmed
    [InlineData("Binary-Classification", "accuracy")]  // case-insensitive
    public void PrimaryMetric_NormalizesInput(string task, string expected)
    {
        Assert.Equal(expected, TaskMetadata.PrimaryMetric(task));
    }

    [Fact]
    public void PrimaryMetricOrAuto_FallsBackToAuto_WhenNoCanonicalMetric()
    {
        Assert.Equal("auto", TaskMetadata.PrimaryMetricOrAuto("unknown-task"));
        Assert.Equal("auto", TaskMetadata.PrimaryMetricOrAuto(null));
        Assert.Equal("r_squared", TaskMetadata.PrimaryMetricOrAuto("regression"));
    }

    [Fact]
    public void AllPrimaryMetrics_ContainsEveryCanonicalMetric_Distinct()
    {
        var all = TaskMetadata.AllPrimaryMetrics.ToList();

        // image and text both map to micro_accuracy → must appear once.
        Assert.Equal(all.Count, all.Distinct().Count());
        Assert.Contains("micro_accuracy", all);
        Assert.Contains("macro_accuracy", all);
        Assert.Contains("r_squared", all);
        Assert.Contains("detection_rate", all);
        Assert.Contains("ndcg", all);
        Assert.Contains("average_distance", all);
    }

    [Theory]
    [InlineData("f1", "f1_score", 0.0)]     // an alias resolves to the stored key, never to accuracy
    [InlineData("auto", "auc", 0.95)]       // a binary run's auto is the AUC it searched, not the 0.5-threshold accuracy
    [InlineData("auc", "auc", 0.95)]
    public void ResolvePrimaryMetric_NamesTheMetricItsValueCameFrom(string configured, string name, double value)
    {
        var metrics = new Dictionary<string, double> { ["accuracy"] = 0.99, ["f1_score"] = 0.0, ["auc"] = 0.95 };

        Assert.Equal((name, value), TaskMetadata.ResolvePrimaryMetric(metrics, configured, "binary-classification"));
    }

    [Theory]
    [InlineData("binary-classification", "auc")]
    [InlineData("multiclass-classification", "macro_accuracy")]
    [InlineData("regression", "r_squared")]
    [InlineData("object-detection", "map_50_95")]
    [InlineData("no-such-task", null)]
    [InlineData(null, null)]
    public void AutoMetric_IsTheBinarySearchTarget_AndThePrimaryMetricOtherwise(string? task, string? expected)
    {
        Assert.Equal(expected, TaskMetadata.AutoMetric(task));
    }

    [Fact]
    public void AutoMetric_LeavesTheHeadlineMetricAlone()
    {
        // evaluate, explain and the overfitting check still lead a binary model with accuracy.
        Assert.Equal("accuracy", TaskMetadata.PrimaryMetric("binary-classification"));
    }

    [Fact]
    public void ResolvePrimaryMetricValue_PrefersExplicitMetricName()
    {
        var metrics = new Dictionary<string, double> { ["rmse"] = 1.2, ["mae"] = 0.8 };
        Assert.Equal(0.8, TaskMetadata.ResolvePrimaryMetricValue(metrics, "mae", "forecasting"));
    }

    [Fact]
    public void ResolvePrimaryMetricValue_FallsBackToTaskCanonical_IgnoringInsertionOrder()
    {
        // davies_bouldin_index is first, but clustering's canonical primary is average_distance —
        // resolution must return the canonical value, not the insertion-order-first one.
        var metrics = new Dictionary<string, double>
        {
            ["davies_bouldin_index"] = 0.9,
            ["average_distance"] = 0.3
        };
        Assert.Equal(0.3, TaskMetadata.ResolvePrimaryMetricValue(metrics, "auto", "clustering"));
    }

    [Fact]
    public void ResolvePrimaryMetricValue_PrimaryDefinedButAbsent_ReturnsZero()
    {
        var metrics = new Dictionary<string, double> { ["rmse"] = 0.5 };
        Assert.Equal(0.0, TaskMetadata.ResolvePrimaryMetricValue(metrics, "nonexistent", "binary-classification"));
    }

    [Fact]
    public void ResolvePrimaryMetricValue_NoCanonicalPrimary_ReturnsFirstAvailable()
    {
        var metrics = new Dictionary<string, double> { ["mAP"] = 0.42 };
        Assert.Equal(0.42, TaskMetadata.ResolvePrimaryMetricValue(metrics, "auto", "unknown-task"));
    }

    [Theory]
    [InlineData(null)]
    public void ResolvePrimaryMetricValue_NullMetrics_ReturnsNull(IReadOnlyDictionary<string, double>? metrics)
    {
        Assert.Null(TaskMetadata.ResolvePrimaryMetricValue(metrics, "accuracy", "binary-classification"));
    }

    [Fact]
    public void ResolvePrimaryMetricValue_EmptyMetrics_ReturnsNull()
    {
        Assert.Null(TaskMetadata.ResolvePrimaryMetricValue(
            new Dictionary<string, double>(), "accuracy", "binary-classification"));
    }

    [Theory]
    [InlineData("anomaly-detection", null, true)]
    [InlineData("anomaly-detection", "", true)]
    [InlineData("Anomaly-Detection ", "  ", true)]
    [InlineData("anomaly-detection", "IsFault", false)]
    [InlineData("time-series-anomaly", null, false)]
    [InlineData("clustering", null, false)]
    [InlineData("image-anomaly", null, true)]
    [InlineData("image-anomaly", "Label", true)]
    [InlineData(null, null, false)]
    public void IsUnjudged_is_an_anomaly_run_without_labels(string? task, string? label, bool expected)
    {
        Assert.Equal(expected, TaskMetadata.IsUnjudged(task, label));
    }

    [Fact]
    public void A_count_of_pictures_is_not_the_score_of_an_image_anomaly_run()
        => Assert.Null(TaskMetadata.ResolvePrimaryMetric(new Dictionary<string, double> { ["images"] = 30, ["bank_patches"] = 6912 }, "auto", "image-anomaly"));
}
