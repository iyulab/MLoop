using MLoop.Core.Diagnostics;
using MLoop.Core.Models;

namespace MLoop.Core.Tests.Diagnostics;

/// <summary>
/// Tests for PerformanceDiagnostics - model performance analysis.
/// </summary>
public class PerformanceDiagnosticsTests
{
    private readonly PerformanceDiagnostics _diagnostics;

    public PerformanceDiagnosticsTests()
    {
        _diagnostics = new PerformanceDiagnostics();
    }

    [Fact]
    public void Analyze_ObjectDetection_StatesTheMapItWasScoredOn()
    {
        var result = _diagnostics.Analyze("object-detection",
            new Dictionary<string, double> { ["map_50"] = 0.8333, ["map_50_95"] = 0.775 });

        Assert.Equal(PerformanceLevel.Unknown, result.OverallAssessment);
        Assert.Contains("mAP@0.5:0.95 0.7750", result.Summary);
        Assert.Contains("mAP@0.5 0.8333", result.Summary);
        Assert.Empty(result.Warnings);
    }

    [Fact]
    public void Analyze_ObjectDetection_UnderConfident_SaysItFindsObjectsAndHowToSeeThem()
    {
        // map_50 0 at the operating threshold, above 0 over the ranking: found, but never 0.5 confident.
        var result = _diagnostics.Analyze("object-detection", new Dictionary<string, double>
        {
            ["map_50"] = 0,
            ["map_50_95"] = 0,
            ["map_50_ranked"] = 0.27,
            ["map_50_95_ranked"] = 0.13
        });

        Assert.Equal(PerformanceLevel.Poor, result.OverallAssessment);
        var warning = Assert.Single(result.Warnings);
        Assert.Contains("not confident enough", warning, StringComparison.Ordinal);
        Assert.Contains("0.2700", warning, StringComparison.Ordinal);
        Assert.DoesNotContain("learned nothing", warning, StringComparison.Ordinal);
        Assert.Contains("--score-threshold", Assert.Single(result.Suggestions), StringComparison.Ordinal);
    }

    [Fact]
    public void Analyze_ObjectDetection_NothingAtAnyConfidence_SaysSoAndDoesNotAdviseTrainingAgain()
    {
        var result = _diagnostics.Analyze("object-detection", new Dictionary<string, double>
        {
            ["map_50"] = 0,
            ["map_50_95"] = 0,
            ["map_50_ranked"] = 0,
            ["map_50_95_ranked"] = 0
        });

        var warning = Assert.Single(result.Warnings);
        Assert.Contains("at any confidence", warning, StringComparison.Ordinal);
        var suggestion = Assert.Single(result.Suggestions);
        Assert.Contains("--epochs", suggestion, StringComparison.Ordinal);
        Assert.DoesNotContain("Train again:", suggestion, StringComparison.Ordinal);
    }

    [Fact]
    public void Analyze_ObjectDetection_WithoutRankedMetric_DoesNotClaimNothingWasFoundAtAnyScore()
    {
        // A model trained before the ranked metric kept only boxes of 0.5 and over: nothing can be said of lower ones.
        var result = _diagnostics.Analyze("object-detection",
            new Dictionary<string, double> { ["map_50"] = 0, ["map_50_95"] = 0 });

        Assert.Equal(PerformanceLevel.Poor, result.OverallAssessment);
        var warning = Assert.Single(result.Warnings);
        Assert.Contains("score threshold", warning, StringComparison.Ordinal);
        Assert.DoesNotContain("at any", warning, StringComparison.Ordinal);
        Assert.DoesNotContain("learned nothing", warning, StringComparison.Ordinal);
    }

    [Fact]
    public void Analyze_ObjectDetection_WithoutMap_SaysSoRatherThanNothing()
    {
        var result = _diagnostics.Analyze("object-detection", new Dictionary<string, double>());

        Assert.False(string.IsNullOrWhiteSpace(result.Summary));
    }

    [Theory]
    [InlineData(0.95, PerformanceLevel.Excellent)]
    [InlineData(0.85, PerformanceLevel.Good)]
    [InlineData(0.65, PerformanceLevel.Moderate)]
    [InlineData(0.40, PerformanceLevel.Low)]
    [InlineData(0.20, PerformanceLevel.Poor)]
    public void Analyze_Regression_ReturnsCorrectLevel(double rSquared, PerformanceLevel expected)
    {
        // Arrange
        var metrics = new Dictionary<string, double> { ["RSquared"] = rSquared };

        // Act
        var result = _diagnostics.Analyze("Regression", metrics);

        // Assert
        Assert.Equal(expected, result.OverallAssessment);
        Assert.Equal("R²", result.PrimaryMetric);
        Assert.Equal(rSquared, result.PrimaryMetricValue);
    }

    [Theory]
    [InlineData(0.98, PerformanceLevel.Excellent)]
    [InlineData(0.90, PerformanceLevel.Good)]
    [InlineData(0.78, PerformanceLevel.Moderate)]
    [InlineData(0.65, PerformanceLevel.Low)]
    [InlineData(0.52, PerformanceLevel.Poor)]
    public void Analyze_BinaryClassification_ReturnsCorrectLevel(double auc, PerformanceLevel expected)
    {
        // Arrange
        var metrics = new Dictionary<string, double> { ["AreaUnderRocCurve"] = auc };

        // Act
        var result = _diagnostics.Analyze("BinaryClassification", metrics);

        // Assert
        Assert.Equal(expected, result.OverallAssessment);
        Assert.Equal("AUC", result.PrimaryMetric);
    }

    [Theory]
    [InlineData(0.92, PerformanceLevel.Excellent)]
    [InlineData(0.80, PerformanceLevel.Good)]
    [InlineData(0.65, PerformanceLevel.Moderate)]
    [InlineData(0.45, PerformanceLevel.Low)]
    [InlineData(0.30, PerformanceLevel.Poor)]
    public void Analyze_MulticlassClassification_ReturnsCorrectLevel(double accuracy, PerformanceLevel expected)
    {
        // Arrange
        var metrics = new Dictionary<string, double> { ["MacroAccuracy"] = accuracy };

        // Act
        var result = _diagnostics.Analyze("MulticlassClassification", metrics);

        // Assert
        Assert.Equal(expected, result.OverallAssessment);
    }

    [Fact]
    public void Analyze_LowPerformance_ProvidesSuggestions()
    {
        // Arrange
        var metrics = new Dictionary<string, double> { ["RSquared"] = 0.35 };

        // Act
        var result = _diagnostics.Analyze("Regression", metrics);

        // Assert
        Assert.True(result.NeedsAttention);
        Assert.NotEmpty(result.Suggestions);
        Assert.NotEmpty(result.Warnings);
    }

    [Fact]
    public void Analyze_ExcellentPerformance_NoSuggestionsNeeded()
    {
        // Arrange
        var metrics = new Dictionary<string, double> { ["RSquared"] = 0.95 };

        // Act
        var result = _diagnostics.Analyze("Regression", metrics);

        // Assert
        Assert.False(result.NeedsAttention);
        Assert.Equal(PerformanceLevel.Excellent, result.OverallAssessment);
    }

    [Fact]
    public void Analyze_UnknownTaskType_ReturnsUnknownLevel()
    {
        // Arrange
        var metrics = new Dictionary<string, double> { ["SomeMetric"] = 0.85 };

        // Act
        var result = _diagnostics.Analyze("UnknownTask", metrics);

        // Assert
        Assert.Equal(PerformanceLevel.Unknown, result.OverallAssessment);
    }

    [Fact]
    public void Analyze_WithDataCharacteristics_AddsDataBasedSuggestions()
    {
        // Arrange - low samples-to-features ratio
        var metrics = new Dictionary<string, double> { ["RSquared"] = 0.70 };

        // Act
        var result = _diagnostics.Analyze("Regression", metrics, featureCount: 100, rowCount: 50);

        // Assert
        Assert.Contains(result.Warnings, w => w.Contains("samples-to-features ratio"));
        Assert.Contains(result.Warnings, w => w.Contains("Small dataset"));
    }

    [Fact]
    public void Analyze_BinaryClassification_HighAccuracyLowAuc_WarnsImbalance()
    {
        // Arrange - high accuracy but low AUC suggests class imbalance
        var metrics = new Dictionary<string, double>
        {
            ["AreaUnderRocCurve"] = 0.65,
            ["Accuracy"] = 0.95
        };

        // Act
        var result = _diagnostics.Analyze("BinaryClassification", metrics);

        // Assert
        Assert.Contains(result.Warnings, w => w.Contains("class imbalance"));
    }

    [Fact]
    public void Analyze_Regression_CollectsSecondaryMetrics()
    {
        // Arrange
        var metrics = new Dictionary<string, double>
        {
            ["RSquared"] = 0.85,
            ["RootMeanSquaredError"] = 1.5,
            ["MeanAbsoluteError"] = 1.2
        };

        // Act
        var result = _diagnostics.Analyze("Regression", metrics);

        // Assert
        Assert.True(result.SecondaryMetrics.ContainsKey("RMSE"));
        Assert.True(result.SecondaryMetrics.ContainsKey("MAE"));
        Assert.Equal(1.5, result.SecondaryMetrics["RMSE"]);
    }

    [Fact]
    public void Analyze_HighFeatureCount_SuggestsFeatureSelection()
    {
        // Arrange
        var metrics = new Dictionary<string, double> { ["RSquared"] = 0.70 };

        // Act
        var result = _diagnostics.Analyze("Regression", metrics, featureCount: 100, rowCount: 1000);

        // Assert
        Assert.Contains(result.Suggestions, s => s.Contains("feature selection") || s.Contains("feature count"));
    }

    #region Degenerate Model Detection

    [Fact]
    public void Analyze_BinaryHighAccuracyZeroF1_DetectsDegenerate()
    {
        var metrics = new Dictionary<string, double>
        {
            ["accuracy"] = 0.95,
            ["f1_score"] = 0.0,
            ["auc"] = 0.5
        };

        var result = _diagnostics.Analyze("binary-classification", metrics);

        Assert.Equal(PerformanceLevel.Poor, result.OverallAssessment);
        Assert.Contains(result.Warnings, w => w.Contains("only predicts the negative class"));
    }

    [Fact]
    public void Analyze_BinaryOneClassButRanksWell_IsAThresholdWarningNotDegenerate()
    {
        // Same reading as the promotion gate: AUC above chance means the scores carry the ranking.
        var metrics = new Dictionary<string, double>
        {
            ["accuracy"] = 0.969,
            ["f1_score"] = 0.0,
            ["negative_recall"] = 1.0,
            ["auc"] = 0.968
        };

        var result = _diagnostics.Analyze("binary-classification", metrics);

        Assert.Equal(PerformanceLevel.Excellent, result.OverallAssessment);
        Assert.DoesNotContain("Degenerate", result.Summary);
        Assert.Contains(result.Warnings, w => w.Contains("threshold"));
    }

    [Fact]
    public void Analyze_MulticlassHighAccuracyZeroF1_DetectsDegenerate()
    {
        var metrics = new Dictionary<string, double>
        {
            ["macro_accuracy"] = 0.80,
            ["micro_accuracy"] = 0.80,
            ["macro_f1"] = 0.0,
            ["log_loss"] = 1.5
        };

        var result = _diagnostics.Analyze("multiclass-classification", metrics);

        Assert.Equal(PerformanceLevel.Poor, result.OverallAssessment);
        Assert.Contains(result.Warnings, w => w.Contains("majority class"));
    }

    [Theory]
    [InlineData(0.85, "85.0 % of the rows are answered right, against 42.7 %", PerformanceLevel.Low)]
    [InlineData(0.50, "50.0 % of the rows are answered right, against 42.7 %", PerformanceLevel.Poor)]
    [InlineData(0.40, "no better than answering every row with the training rows' most common class", PerformanceLevel.Poor)]
    public void Analyze_MulticlassOfManyRareClasses_IsReadAgainstTheMostCommonClass(double rowsRight, string said, PerformanceLevel level)
    {
        var metrics = new Dictionary<string, double> { ["macro_accuracy"] = 0.23, ["micro_accuracy"] = rowsRight };
        ConstantAnswer[] baseline = [new(ConstantAnswer.MostCommonClass, null, new Dictionary<string, double> { ["micro_accuracy"] = 0.427 })];

        var result = _diagnostics.Analyze("multiclass-classification", metrics, baseline: baseline);

        Assert.Contains(result.Warnings, w => w.Contains(said));
        Assert.DoesNotContain(result.Warnings, w => w.Contains("near random"));
        Assert.Equal(level, result.OverallAssessment);
    }

    [Theory]
    [InlineData(-3.0, "explain little")]
    [InlineData(-9.0, "no better than answering every row with the training rows' mean")]
    public void Analyze_RegressionBelowZero_IsReadAgainstTheMean(double rSquared, string said)
    {
        ConstantAnswer[] baseline = [new(ConstantAnswer.Mean, 4, new Dictionary<string, double> { ["r_squared"] = -8.0 })];

        var result = _diagnostics.Analyze("regression", new Dictionary<string, double> { ["r_squared"] = rSquared }, baseline: baseline);

        Assert.Contains(result.Warnings, w => w.Contains(said));
        Assert.DoesNotContain(result.Warnings, w => w.Contains("near random"));
    }

    [Fact]
    public void Analyze_MulticlassGoodF1_NoDegenerate()
    {
        var metrics = new Dictionary<string, double>
        {
            ["macro_accuracy"] = 0.85,
            ["micro_accuracy"] = 0.87,
            ["macro_f1"] = 0.82,
            ["log_loss"] = 0.5
        };

        var result = _diagnostics.Analyze("multiclass-classification", metrics);

        Assert.NotEqual(PerformanceLevel.Poor, result.OverallAssessment);
        Assert.DoesNotContain(result.Warnings, w => w.Contains("majority class"));
    }

    /// <summary>
    /// The trainer writes <c>log_loss</c>; the diagnostic looked it up as <c>LogLoss</c> and so had
    /// never shown a multiclass log loss. Metrics are read by canonical name now, under whatever
    /// spelling the dictionary carries.
    /// </summary>
    [Theory]
    [InlineData("log_loss")]
    [InlineData("LogLoss")]
    [InlineData("log-loss")]
    public void Analyze_Multiclass_ShowsLogLossUnderAnySpelling(string key)
    {
        var metrics = new Dictionary<string, double>
        {
            ["macro_accuracy"] = 0.85,
            [key] = 0.42
        };

        var result = _diagnostics.Analyze("multiclass-classification", metrics);

        Assert.Equal(0.42, result.SecondaryMetrics["LogLoss"]);
    }

    /// <summary>A diagnostic-only key that is not a metric name is still read by its exact name.</summary>
    [Fact]
    public void Analyze_AnomalyDetection_StillReadsDiagnosticOnlyKeysExactly()
    {
        var metrics = new Dictionary<string, double>
        {
            ["detection_rate"] = 0.05,
            ["anomaly_count"] = 5,
            ["total_count"] = 100
        };

        var result = _diagnostics.Analyze("anomaly-detection", metrics);

        Assert.Equal("Detection Rate", result.PrimaryMetric);
        Assert.Equal(0.05, result.PrimaryMetricValue);
    }

    #endregion

    #region Anomaly Detection

    [Fact]
    public void Analyze_AnomalyDetection_HighAuc_ReturnsExcellent()
    {
        var metrics = new Dictionary<string, double> { ["auc"] = 0.97 };

        var result = _diagnostics.Analyze("anomaly-detection", metrics);

        Assert.Equal(PerformanceLevel.Excellent, result.OverallAssessment);
        Assert.Equal("AUC", result.PrimaryMetric);
    }

    [Fact]
    public void Analyze_AnomalyDetection_LowAuc_ReturnsLow()
    {
        var metrics = new Dictionary<string, double> { ["auc"] = 0.55 };

        var result = _diagnostics.Analyze("anomaly-detection", metrics);

        Assert.Equal(PerformanceLevel.Low, result.OverallAssessment);
        Assert.True(result.Suggestions.Count > 0);
    }

    [Fact]
    public void Analyze_AnomalyDetection_NoAuc_UsesDetectionRate()
    {
        var metrics = new Dictionary<string, double>
        {
            ["detection_rate"] = 0.05,
            ["anomaly_count"] = 50,
            ["total_count"] = 1000
        };

        var result = _diagnostics.Analyze("anomaly-detection", metrics);

        Assert.Equal("Detection Rate", result.PrimaryMetric);
        Assert.Equal(PerformanceLevel.Good, result.OverallAssessment);
    }

    [Fact]
    public void Analyze_AnomalyDetection_HighDetectionRate_WarnsOversensitive()
    {
        var metrics = new Dictionary<string, double>
        {
            ["detection_rate"] = 0.65,
            ["anomaly_count"] = 650,
            ["total_count"] = 1000
        };

        var result = _diagnostics.Analyze("anomaly-detection", metrics);

        Assert.Equal(PerformanceLevel.Low, result.OverallAssessment);
        Assert.Contains(result.Warnings, w => w.Contains("anomalous"));
    }

    [Fact]
    public void Analyze_AnomalyDetection_ModerateAuc_AdvisesOnlyWhatTheUserCanChange()
    {
        var result = _diagnostics.Analyze("anomaly-detection", new Dictionary<string, double> { ["auc"] = 0.75 });

        Assert.Equal(PerformanceLevel.Moderate, result.OverallAssessment);
        // The number of components is chosen from the data (the fewest that carry 90 % of the variance), not set by the user.
        Assert.DoesNotContain(result.Suggestions, s => s.Contains("PCA rank", StringComparison.Ordinal));
        Assert.NotEmpty(result.Suggestions);
    }

    [Fact]
    public void Analyze_AnomalyDetection_AucWithMostRowsFlagged_StillWarns()
    {
        var result = _diagnostics.Analyze("anomaly-detection", new Dictionary<string, double> { ["auc"] = 0.9, ["detection_rate"] = 0.62 });

        Assert.Contains(result.Warnings, w => w.Contains("More than half", StringComparison.Ordinal));
    }

    [Fact]
    public void Analyze_AnomalyDetection_RateAboveTheTrainingShare_NamesContamination()
    {
        var moderate = _diagnostics.Analyze("anomaly-detection", new Dictionary<string, double> { ["detection_rate"] = 0.2 });
        Assert.Equal(PerformanceLevel.Moderate, moderate.OverallAssessment);
        Assert.Contains(moderate.Suggestions, s => s.Contains("contamination", StringComparison.Ordinal));

        var high = _diagnostics.Analyze("anomaly-detection", new Dictionary<string, double> { ["detection_rate"] = 0.7 });
        Assert.Contains(high.Suggestions, s => s.Contains("contamination", StringComparison.Ordinal));
    }

    [Fact]
    public void Analyze_AnomalyDetection_NoMetrics_ReturnsUnknown()
    {
        var metrics = new Dictionary<string, double>();

        var result = _diagnostics.Analyze("anomaly-detection", metrics);

        Assert.Equal(PerformanceLevel.Unknown, result.OverallAssessment);
    }

    #endregion

    #region Clustering

    [Fact]
    public void Analyze_Clustering_LowDBI_ReturnsExcellent()
    {
        var metrics = new Dictionary<string, double>
        {
            ["davies_bouldin_index"] = 0.3,
            ["average_distance"] = 1.5
        };

        var result = _diagnostics.Analyze("clustering", metrics);

        Assert.Equal(PerformanceLevel.Excellent, result.OverallAssessment);
        Assert.Equal("Davies-Bouldin Index", result.PrimaryMetric);
    }

    [Fact]
    public void Analyze_Clustering_ModerateDBI_ReturnsModerate()
    {
        var metrics = new Dictionary<string, double>
        {
            ["davies_bouldin_index"] = 1.5,
            ["average_distance"] = 5.0
        };

        var result = _diagnostics.Analyze("clustering", metrics);

        Assert.Equal(PerformanceLevel.Moderate, result.OverallAssessment);
        Assert.True(result.Suggestions.Count > 0);
    }

    [Fact]
    public void Analyze_Clustering_HighDBI_ReturnsLow()
    {
        var metrics = new Dictionary<string, double>
        {
            ["davies_bouldin_index"] = 3.0,
            ["average_distance"] = 10.0
        };

        var result = _diagnostics.Analyze("clustering", metrics);

        Assert.Equal(PerformanceLevel.Low, result.OverallAssessment);
        Assert.True(result.Suggestions.Count >= 2);
    }

    [Fact]
    public void Analyze_Clustering_NoDBI_UsesAverageDistance()
    {
        var metrics = new Dictionary<string, double>
        {
            ["average_distance"] = 2.0
        };

        var result = _diagnostics.Analyze("clustering", metrics);

        Assert.Equal("Average Distance", result.PrimaryMetric);
        Assert.Equal(PerformanceLevel.Moderate, result.OverallAssessment);
    }

    [Fact]
    public void Analyze_Clustering_NoMetrics_ReturnsUnknown()
    {
        var metrics = new Dictionary<string, double>();

        var result = _diagnostics.Analyze("clustering", metrics);

        Assert.Equal(PerformanceLevel.Unknown, result.OverallAssessment);
    }

    [Fact]
    public void Analyze_Clustering_ImbalancedClusters_WarnsImbalance()
    {
        var metrics = new Dictionary<string, double>
        {
            ["davies_bouldin_index"] = 0.8,
            ["average_distance"] = 2.0,
            ["largest_cluster_ratio"] = 0.9,
            ["cluster_count"] = 3
        };

        var result = _diagnostics.Analyze("clustering", metrics);

        Assert.Equal(PerformanceLevel.Good, result.OverallAssessment);
        Assert.Contains(result.Warnings, w => w.Contains("imbalance"));
    }

    [Fact]
    public void Analyze_Clustering_GoodDBI_ReturnsGood()
    {
        var metrics = new Dictionary<string, double>
        {
            ["davies_bouldin_index"] = 0.7,
            ["average_distance"] = 3.0,
            ["normalized_mutual_information"] = 0.85,
            ["num_clusters"] = 5
        };

        var result = _diagnostics.Analyze("clustering", metrics);

        Assert.Equal(PerformanceLevel.Good, result.OverallAssessment);
        Assert.True(result.SecondaryMetrics.ContainsKey("NMI"));
        Assert.True(result.SecondaryMetrics.ContainsKey("Number of Clusters"));
    }

    #endregion

    #region Ranking

    [Fact]
    public void Analyze_Ranking_HighNDCG_ReturnsExcellent()
    {
        var metrics = new Dictionary<string, double> { ["ndcg"] = 0.95 };

        var result = _diagnostics.Analyze("ranking", metrics);

        Assert.Equal(PerformanceLevel.Excellent, result.OverallAssessment);
        Assert.Equal("NDCG", result.PrimaryMetric);
    }

    [Fact]
    public void Analyze_Ranking_GoodNDCG_ReturnsGood()
    {
        var metrics = new Dictionary<string, double>
        {
            ["ndcg"] = 0.75,
            ["ndcg_at_1"] = 0.6,
            ["ndcg_at_3"] = 0.7,
            ["ndcg_at_5"] = 0.72
        };

        var result = _diagnostics.Analyze("ranking", metrics);

        Assert.Equal(PerformanceLevel.Good, result.OverallAssessment);
        Assert.True(result.SecondaryMetrics.ContainsKey("NDCG@1"));
    }

    [Fact]
    public void Analyze_Ranking_ModerateNDCG_ReturnsModerate()
    {
        var metrics = new Dictionary<string, double> { ["ndcg"] = 0.55 };

        var result = _diagnostics.Analyze("ranking", metrics);

        Assert.Equal(PerformanceLevel.Moderate, result.OverallAssessment);
        Assert.True(result.Suggestions.Count > 0);
    }

    [Fact]
    public void Analyze_Ranking_LowNDCG_ReturnsLow()
    {
        var metrics = new Dictionary<string, double> { ["ndcg"] = 0.3 };

        var result = _diagnostics.Analyze("ranking", metrics);

        Assert.Equal(PerformanceLevel.Low, result.OverallAssessment);
        Assert.True(result.Suggestions.Count >= 2);
    }

    [Fact]
    public void Analyze_Ranking_NoMetrics_ReturnsUnknown()
    {
        var metrics = new Dictionary<string, double>();

        var result = _diagnostics.Analyze("ranking", metrics);

        Assert.Equal(PerformanceLevel.Unknown, result.OverallAssessment);
    }

    #endregion

    #region Forecasting

    [Theory]
    [InlineData(12.0, 10.0, true)]
    [InlineData(8.0, 10.0, false)]
    [InlineData(0.001, 0.0, false)]   // a constant series: the last value is the answer, and the forecast gives it
    public void Forecasting_ThatMissesByMoreThanTheLastValue_IsWarnedAboutWhateverItsPercentage(double forecast, double lastValue, bool warned)
    {
        var result = _diagnostics.Analyze("forecasting", new Dictionary<string, double>
        {
            ["mape"] = 0.02,
            ["mae"] = 1,
            ["backtest_mae"] = forecast,
            ["last_value_mae"] = lastValue,
            ["backtest_origins"] = 17
        });

        Assert.Equal(warned, result.Warnings.Any(w => w.Contains("17 earlier points", StringComparison.Ordinal)));
        Assert.Equal(warned ? PerformanceLevel.Low : PerformanceLevel.Excellent, result.OverallAssessment);
    }

    [Fact]
    public void Analyze_Forecasting_LowMAPE_ReturnsExcellent()
    {
        var metrics = new Dictionary<string, double>
        {
            ["mape"] = 0.03,
            ["mae"] = 1.5,
            ["rmse"] = 2.0,
            ["horizon"] = 10
        };

        var result = _diagnostics.Analyze("forecasting", metrics);

        Assert.Equal(PerformanceLevel.Excellent, result.OverallAssessment);
        Assert.Equal("MAPE", result.PrimaryMetric);
    }

    [Fact]
    public void Analyze_Forecasting_GoodMAPE_ReturnsGood()
    {
        var metrics = new Dictionary<string, double> { ["mape"] = 0.10 };

        var result = _diagnostics.Analyze("forecasting", metrics);

        Assert.Equal(PerformanceLevel.Good, result.OverallAssessment);
    }

    [Fact]
    public void Analyze_Forecasting_HighMAPE_ReturnsLow()
    {
        var metrics = new Dictionary<string, double> { ["mape"] = 0.45 };

        var result = _diagnostics.Analyze("forecasting", metrics);

        Assert.Equal(PerformanceLevel.Low, result.OverallAssessment);
        Assert.True(result.Suggestions.Count >= 2);
    }

    [Fact]
    public void Analyze_Forecasting_NoMAPE_UsesMAE()
    {
        var metrics = new Dictionary<string, double> { ["mae"] = 5.0 };

        var result = _diagnostics.Analyze("forecasting", metrics);

        Assert.Equal("MAE", result.PrimaryMetric);
        Assert.Equal(PerformanceLevel.Moderate, result.OverallAssessment);
    }

    [Fact]
    public void Analyze_Forecasting_NoMetrics_ReturnsUnknown()
    {
        var metrics = new Dictionary<string, double>();

        var result = _diagnostics.Analyze("forecasting", metrics);

        Assert.Equal(PerformanceLevel.Unknown, result.OverallAssessment);
    }

    #endregion

    #region Time Series Anomaly

    [Fact]
    public void Analyze_TimeSeriesAnomaly_GoodRate_ReturnsGood()
    {
        var metrics = new Dictionary<string, double>
        {
            ["detection_rate"] = 0.05,
            ["anomaly_count"] = 50,
            ["total_count"] = 1000
        };

        var result = _diagnostics.Analyze("time-series-anomaly", metrics);

        Assert.Equal(PerformanceLevel.Good, result.OverallAssessment);
        Assert.Equal("Detection Rate", result.PrimaryMetric);
    }

    [Fact]
    public void Analyze_TimeSeriesAnomaly_HighRate_ReturnsLow()
    {
        var metrics = new Dictionary<string, double>
        {
            ["detection_rate"] = 0.6,
            ["anomaly_count"] = 600,
            ["total_count"] = 1000
        };

        var result = _diagnostics.Analyze("time-series-anomaly", metrics);

        Assert.Equal(PerformanceLevel.Low, result.OverallAssessment);
        Assert.Contains(result.Warnings, w => w.Contains("anomalous"));
        Assert.Contains(result.Suggestions, s => s.Contains("Raise anomaly_threshold", StringComparison.Ordinal));
    }

    [Fact]
    public void Analyze_TimeSeriesAnomaly_VeryLowRate_SuggestsLowerThreshold()
    {
        var metrics = new Dictionary<string, double>
        {
            ["detection_rate"] = 0.0005,
            ["anomaly_count"] = 1,
            ["total_count"] = 2000
        };

        var result = _diagnostics.Analyze("time-series-anomaly", metrics);

        Assert.Equal(PerformanceLevel.Moderate, result.OverallAssessment);
        Assert.Contains(result.Suggestions, s => s.Contains("Lower anomaly_threshold", StringComparison.Ordinal));
    }

    [Fact]
    public void Analyze_TimeSeriesAnomaly_GoodRate_PointsAtNoKnob()
        => Assert.Empty(_diagnostics.Analyze("time-series-anomaly",
            new Dictionary<string, double> { ["detection_rate"] = 0.05, ["anomaly_count"] = 50, ["total_count"] = 1000 }).Suggestions);

    [Fact]
    public void Analyze_TimeSeriesAnomaly_NoMetrics_ReturnsUnknown()
    {
        var metrics = new Dictionary<string, double>();

        var result = _diagnostics.Analyze("time-series-anomaly", metrics);

        Assert.Equal(PerformanceLevel.Unknown, result.OverallAssessment);
    }

    #endregion

    #region Recommendation

    [Fact]
    public void Analyze_Recommendation_LowRMSE_ReturnsExcellent()
    {
        var metrics = new Dictionary<string, double>
        {
            ["rmse"] = 0.4,
            ["mae"] = 0.3,
            ["r_squared"] = 0.85
        };

        var result = _diagnostics.Analyze("recommendation", metrics);

        Assert.Equal(PerformanceLevel.Excellent, result.OverallAssessment);
        Assert.Equal("RMSE", result.PrimaryMetric);
    }

    [Fact]
    public void Analyze_Recommendation_HighRMSE_ReturnsLow()
    {
        var metrics = new Dictionary<string, double> { ["rmse"] = 2.0 };

        var result = _diagnostics.Analyze("recommendation", metrics);

        Assert.Equal(PerformanceLevel.Low, result.OverallAssessment);
        Assert.True(result.Suggestions.Count >= 2);
    }

    [Fact]
    public void Analyze_Recommendation_ModerateRMSE_ReturnsModerate()
    {
        var metrics = new Dictionary<string, double> { ["rmse"] = 1.2 };

        var result = _diagnostics.Analyze("recommendation", metrics);

        Assert.Equal(PerformanceLevel.Moderate, result.OverallAssessment);
    }

    [Fact]
    public void Analyze_Recommendation_NoMetrics_ReturnsUnknown()
    {
        var metrics = new Dictionary<string, double>();

        var result = _diagnostics.Analyze("recommendation", metrics);

        Assert.Equal(PerformanceLevel.Unknown, result.OverallAssessment);
    }

    #endregion

    #region Near-perfect held-out score

    [Theory]
    [InlineData("regression", "r_squared", 0.9998)]
    [InlineData("binary-classification", "auc", 1.0)]
    [InlineData("multiclass-classification", "macro_accuracy", 0.9995)]
    public void Analyze_NearPerfectOnEnoughRows_WarnsOfALeak(string task, string metric, double value)
    {
        var result = _diagnostics.Analyze(task, new Dictionary<string, double> { [metric] = value }, rowCount: 1628);

        Assert.Contains(result.Warnings, w => w.Contains("Near-perfect on held-out rows") && w.Contains("computed from the label"));
        // …and says where to look next: the command that names the column the score rests on.
        Assert.Contains(result.Suggestions, x => x.Contains("mloop explain"));
    }

    [Fact]
    public void Analyze_NearPerfectOnAHandfulOfRows_IsOrdinary()
    {
        // Fifty rows leave ten to test; getting all ten right is not evidence of anything.
        var result = _diagnostics.Analyze("binary-classification", new Dictionary<string, double> { ["auc"] = 1.0 }, rowCount: 50);

        Assert.DoesNotContain(result.Warnings, w => w.Contains("Near-perfect"));
        Assert.DoesNotContain(result.Suggestions, x => x.Contains("mloop explain"));
    }

    [Fact]
    public void Analyze_AStrongButImperfectScore_IsNotALeak()
    {
        var result = _diagnostics.Analyze("regression", new Dictionary<string, double> { ["r_squared"] = 0.99 }, rowCount: 93_509);

        Assert.DoesNotContain(result.Warnings, w => w.Contains("Near-perfect"));
    }

    #endregion
}
