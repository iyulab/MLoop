using MLoop.Core.Evaluation;
using MLoop.Core.Models;

namespace MLoop.Core.Diagnostics;

/// <summary>
/// Analyzes model performance and provides diagnostic information.
/// Part of T4.4 - Low Performance Diagnostics feature.
/// </summary>
public class PerformanceDiagnostics
{
    /// <summary>
    /// Analyzes model performance metrics and returns diagnostic results.
    /// </summary>
    /// <param name="taskType">ML task type (regression, binaryclassification, etc.)</param>
    /// <param name="metrics">Dictionary of metric name to value</param>
    /// <param name="featureCount">Number of features used</param>
    /// <param name="rowCount">Number of training rows</param>
    /// <param name="baseline">What answers that read no feature score on the same rows, when the run recorded it: a low score is read against them.</param>
    /// <returns>Performance diagnostic result</returns>
    public PerformanceDiagnosticResult Analyze(
        string taskType,
        Dictionary<string, double> metrics,
        int featureCount = 0,
        int rowCount = 0,
        IReadOnlyList<ConstantAnswer>? baseline = null)
    {
        var result = new PerformanceDiagnosticResult
        {
            TaskType = taskType,
            Metrics = metrics,
            FeatureCount = featureCount,
            RowCount = rowCount
        };

        // Analyze based on task type
        // Was a fourth normalization form of its own (lowercase with spaces and hyphens deleted),
        // which is where the run-together spellings the alias map now carries came from. The
        // canonical name is hyphenated, so the switch below reads the vocabulary as written.
        var normalizedTask = Models.TaskTypes.Canonical(taskType);

        switch (normalizedTask)
        {
            case "regression":
            // Many series are forecast by a regression of rows of one series, origin and step: its metrics are that regression's.
            case "panel-forecasting":
                AnalyzeRegression(result, baseline);
                break;
            case "binary-classification":
                AnalyzeBinaryClassification(result);
                break;
            case "multiclass-classification":
                AnalyzeMulticlassClassification(result, baseline);
                break;
            case "anomaly-detection":
                AnalyzeAnomalyDetection(result);
                break;
            case "clustering":
                AnalyzeClustering(result);
                break;
            case "ranking":
                AnalyzeRanking(result);
                break;
            case "forecasting":
                AnalyzeForecasting(result);
                break;
            case "time-series-anomaly":
                AnalyzeTimeSeriesAnomaly(result);
                break;
            case "recommendation":
                AnalyzeRecommendation(result);
                break;
            case "object-detection":
                // A detector is graded by mAP, not by a class accuracy it never reports — reading
                // macro_accuracy here left the diagnostics block an empty warning line. No band is
                // established for mAP the way R² or AUC have one, so this states the numbers.
                result.OverallAssessment = PerformanceLevel.Unknown;
                result.Summary = result.Metrics.TryGetValue("map_50_95", out var map5095)
                    ? $"Detection: mAP@0.5:0.95 {map5095:F4}, mAP@0.5 {result.Metrics.GetValueOrDefault("map_50"):F4} on the test images"
                    : "Detection: no mAP — no test image could be scored";
                // map_50 0 says no box at or above the operating threshold (0.5) matched an object. map_50_ranked scores every
                // box the detector kept (down to 0.05): above 0 there means it finds objects and is not confident enough, 0 there
                // means it found none at any score the detector keeps. A model trained before the ranked metric existed kept only
                // boxes of 0.5 and over, so for it "no box at all" cannot be told from "none confident enough" and is not claimed.
                // On a noisy 60-image set a detector had map_50 0 at 0.5 after 10 and 30 epochs and 0.06 and 0.27 over its ranking.
                // Training is repeatable (the first fit used to draw from an unseeded generator), so "train again" is not advice.
                if (result.Metrics.TryGetValue("map_50", out var map50) && map50 <= 0)
                {
                    result.OverallAssessment = PerformanceLevel.Poor;
                    if (result.Metrics.TryGetValue("map_50_ranked", out var ranked) && ranked > 0)
                    {
                        result.Warnings.Add($"No box reached the score threshold (0.5) and matched an object in the test images, but the boxes the detector found score map_50 {ranked:F4} when ranked by confidence — it finds objects and is not confident enough yet");
                        result.Suggestions.Add("See what it finds with a lower threshold (mloop predict --score-threshold 0.3, then lower; it keeps boxes down to 0.05, and a detector that is not confident yet keeps a great many of them), and train longer for more confidence (--epochs; the default is 10)");
                    }
                    else if (result.Metrics.ContainsKey("map_50_ranked"))
                    {
                        result.Warnings.Add("No box matched an object in the test images at any confidence the detector keeps — it has not learned to find them yet");
                        result.Suggestions.Add("Training again with the same data and settings gives the same detector; change something: more epochs (--epochs; the default is 10, a short run for real images), more training images, or a training set whose boxes look like the test ones");
                    }
                    else
                    {
                        result.Warnings.Add("No box passed the score threshold (0.5) and matched an object in the test images — the detector has not learned to find them yet, or finds them with less than 0.5 confidence");
                        result.Suggestions.Add("Training again with the same data and settings gives the same detector; change something: more epochs (--epochs; the default is 10), more training images, or a training set whose boxes look like the test ones");
                    }
                }
                break;
            case "image-classification":
            case "text-classification":
            case "ner":
                AnalyzeMulticlassClassification(result);
                break;
            case "image-anomaly":
                // The bank is built from normal images alone, so nothing here is graded; what it states is where
                // normal ends — the scores the held-out normal images got, which a new image is read against.
                result.OverallAssessment = PerformanceLevel.Unknown;
                result.Summary = result.Metrics.TryGetValue("normal_score_p95", out var normalP95)
                    ? $"Held-out normal images scored up to {result.Metrics.GetValueOrDefault("normal_score_max"):F4} " +
                      $"(median {result.Metrics.GetValueOrDefault("normal_score_median"):F4}, p95 {normalP95:F4}) against a bank of " +
                      $"{result.Metrics.GetValueOrDefault("bank_patches"):N0} patches — an image scoring well above that is unlike the normal ones"
                    : "No normal image was held out to score, so there is no baseline: " +
                      $"a bank of {result.Metrics.GetValueOrDefault("bank_patches"):N0} patches, ungraded";
                break;
            case "question-answering":
                // No band is established for answer overlap the way R² or AUC have one, so this states
                // the numbers rather than grading them. It used to read `macro_accuracy`, a key QA never has.
                result.OverallAssessment = PerformanceLevel.Unknown;
                result.Summary = $"Answer overlap: character F1 {result.Metrics.GetValueOrDefault("char_f1"):F4}, "
                    + $"exact match {result.Metrics.GetValueOrDefault("exact_match"):F4}";
                break;
            case "sentence-similarity":
                AnalyzeRegression(result);
                break;
            default:
                result.OverallAssessment = PerformanceLevel.Unknown;
                result.Summary = $"Unknown task type: {taskType}";
                break;
        }

        WarnIfNearPerfect(result, normalizedTask);

        // Add general suggestions based on data characteristics
        AddDataBasedSuggestions(result);

        return result;
    }

    /// <summary>The held-out score past which a model is more likely reading the answer than learning it.</summary>
    internal const double NearPerfectScore = 0.999;

    /// <summary>Rows below which a perfect held-out score is ordinary — a handful of test rows is easy to get all right.</summary>
    internal const int NearPerfectMinimumRows = 500;

    /// <summary>
    /// A held-out score at the ceiling, on enough rows, is the signature of a leak: a feature computed
    /// from the label, or recorded after it. Such a model scores the same on its own test rows and fails
    /// on new data, where the leaked column is not there yet — so the warning is raised before promotion,
    /// not after. It cannot tell a leak from a genuinely deterministic process; it says what to check.
    /// </summary>
    private static void WarnIfNearPerfect(PerformanceDiagnosticResult result, string? task)
    {
        if (result.RowCount < NearPerfectMinimumRows)
            return;

        var metric = task switch
        {
            "regression" => "r_squared",
            "binary-classification" => "auc",
            "multiclass-classification" => "macro_accuracy",
            _ => null,
        };
        if (metric is null || !TryMetric(result.Metrics, metric, out var value) || value < NearPerfectScore)
            return;

        result.Warnings.Add($"Near-perfect on held-out rows ({metric} {value:F4}) — check that no feature is computed " +
            "from the label or recorded after it: a leaked column scores like this and is missing from new data");
        // The warning says what to check, not where: the column that carries a leaked score is the one the model leans on most.
        result.Suggestions.Add("Find the column that carries the score: `mloop explain --data <labeled file>` ranks the input columns by how much the model relies on them");
    }

    /// <summary>
    /// The value of the metric named <paramref name="canonical"/>, under whatever spelling the
    /// dictionary carries it — <c>r_squared</c>, <c>RSquared</c> and <c>R2</c> are one key here.
    /// </summary>
    /// <remarks>
    /// The spellings are <see cref="MetricNames"/>' knowledge. This class once looked each metric
    /// up under two or three literals of its own, and the literals had drifted from what the
    /// trainer writes: the multiclass log loss was looked up as <c>LogLoss</c> and never found.
    /// Keys the vocabulary does not know (diagnostic-only counts such as <c>anomaly_count</c>) are
    /// still read by their exact name; they are not metric names a user would write.
    /// </remarks>
    private static bool TryMetric(IReadOnlyDictionary<string, double> metrics, string canonical, out double value)
    {
        foreach (var (key, v) in metrics)
        {
            if (key == canonical || MetricNames.Canonical(key) == canonical)
            {
                value = v;
                return true;
            }
        }

        value = 0;
        return false;
    }

    private void AnalyzeRegression(PerformanceDiagnosticResult result, IReadOnlyList<ConstantAnswer>? baseline = null)
    {
        var metrics = result.Metrics;

        // Check R-Squared (primary metric)
        if (TryMetric(metrics, "r_squared", out var rSquared))
        {
            result.PrimaryMetric = "R²";
            result.PrimaryMetricValue = rSquared;

            if (rSquared >= 0.9)
            {
                result.OverallAssessment = PerformanceLevel.Excellent;
                result.Summary = $"Excellent model fit (R² = {rSquared:F4})";
            }
            else if (rSquared >= 0.7)
            {
                result.OverallAssessment = PerformanceLevel.Good;
                result.Summary = $"Good model fit (R² = {rSquared:F4})";
            }
            else if (rSquared >= 0.5)
            {
                result.OverallAssessment = PerformanceLevel.Moderate;
                result.Summary = $"Moderate model fit (R² = {rSquared:F4})";
                result.Suggestions.Add("Consider adding more relevant features");
                result.Suggestions.Add("Try feature engineering or polynomial features");
            }
            else if (rSquared >= 0.3)
            {
                result.OverallAssessment = PerformanceLevel.Low;
                result.Summary = $"Low model fit (R² = {rSquared:F4})";
                result.Warnings.Add("Model explains less than 50% of variance");
                result.Suggestions.Add("Review feature selection - current features may not be predictive");
                result.Suggestions.Add("Check for data quality issues (outliers, missing values)");
                result.Suggestions.Add("Consider collecting additional training data");
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Poor;
                result.Summary = $"Poor model fit (R² = {MetricSanitizer.Display("r_squared", rSquared)})";
                // "Near random" is a claim about an answer that reads no feature: made against the one that was scored, where there is one.
                if (ConstantAnswers.Best(baseline, "r_squared") is not { } constant)
                    result.Warnings.Add("Model performance is near random");
                else if (rSquared <= constant.Score)
                    result.Warnings.Add($"The model is no better than answering every row with {constant.Answer.Described} (R² = {MetricSanitizer.Display("r_squared", constant.Score)})");
                else
                    result.Warnings.Add($"The features explain little of the label here: answering every row with {constant.Answer.Described} has R² = {MetricSanitizer.Display("r_squared", constant.Score)}");
                result.Suggestions.Add("Verify label column is correct");
                result.Suggestions.Add("Check if the problem is actually predictable with available features");
                result.Suggestions.Add("Consider if the target variable has high natural variance");
            }
        }

        // Check RMSE/MAE for additional context
        if (TryMetric(metrics, "rmse", out var rmse))
        {
            result.SecondaryMetrics["RMSE"] = rmse;
        }

        if (TryMetric(metrics, "mae", out var mae))
        {
            result.SecondaryMetrics["MAE"] = mae;
        }
    }

    private void AnalyzeBinaryClassification(PerformanceDiagnosticResult result)
    {
        var metrics = result.Metrics;

        // Check AUC (primary metric for binary classification)
        if (TryMetric(metrics, "auc", out var auc))
        {
            result.PrimaryMetric = "AUC";
            result.PrimaryMetricValue = auc;

            if (auc >= 0.95)
            {
                result.OverallAssessment = PerformanceLevel.Excellent;
                result.Summary = $"Excellent classification (AUC = {auc:F4})";
            }
            else if (auc >= 0.85)
            {
                result.OverallAssessment = PerformanceLevel.Good;
                result.Summary = $"Good classification (AUC = {auc:F4})";
            }
            else if (auc >= 0.75)
            {
                result.OverallAssessment = PerformanceLevel.Moderate;
                result.Summary = $"Moderate classification (AUC = {auc:F4})";
                result.Suggestions.Add("Consider feature engineering to improve discrimination");
            }
            else if (auc >= 0.6)
            {
                result.OverallAssessment = PerformanceLevel.Low;
                result.Summary = $"Low classification performance (AUC = {auc:F4})";
                result.Warnings.Add("Model has weak discriminative ability");
                result.Suggestions.Add("Check for class imbalance and consider resampling");
                result.Suggestions.Add("Review feature relevance to the classification task");
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Poor;
                result.Summary = $"Poor classification (AUC = {auc:F4})";
                result.Warnings.Add("Model performance is near random (AUC ≈ 0.5)");
                result.Suggestions.Add("Verify positive/negative class labels are correct");
                result.Suggestions.Add("Check if classes are separable with current features");
            }
        }

        // Also check accuracy for context
        if (TryMetric(metrics, "accuracy", out var accuracy))
        {
            result.SecondaryMetrics["Accuracy"] = accuracy;

            // Warn if accuracy is misleadingly high (possible class imbalance)
            if (accuracy > 0.9 && result.OverallAssessment <= PerformanceLevel.Moderate)
            {
                result.Warnings.Add($"High accuracy ({accuracy:P1}) but low AUC suggests class imbalance");
            }
        }

        // Check F1 Score
        if (TryMetric(metrics, "f1_score", out var f1))
        {
            result.SecondaryMetrics["F1"] = f1;

        }

        // One class for every row. Whether that is "learned nothing" or "sits on its threshold" is the
        // ranking's call — the same reading the promotion gate makes (BinaryDecisionShape).
        if (BinaryDecisionShape.AnswersOneClass(metrics) is { } answers)
        {
            var accVal = metrics["accuracy"];
            if (BinaryDecisionShape.RanksAboveChance(metrics))
            {
                result.Summary = $"Answers {answers} for every row at its default threshold: Accuracy = {accVal:F4}, AUC = {metrics["auc"]:F4}";
                result.Warnings.Add($"⚠ Predicted labels are all {answers}, but the scores rank the classes — decide by probability with a threshold of your own");
                result.Warnings.Add("High accuracy is misleading due to class imbalance");
                result.Suggestions.Add("Choose a decision threshold for the class you need, or balance the dataset");
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Poor;
                result.Summary = $"Degenerate model: Accuracy = {accVal:F4} but it answers {answers} for every row";
                result.Warnings.Add($"⚠ Model only predicts the {answers} class and ranks no better than chance");
                result.Warnings.Add("High accuracy is misleading due to class imbalance");
                result.Suggestions.Add("Check class distribution and consider balancing the dataset");
            }
        }
    }

    private static string Share(double rate) => rate.ToString("P1", System.Globalization.CultureInfo.InvariantCulture);

    private void AnalyzeMulticlassClassification(PerformanceDiagnosticResult result, IReadOnlyList<ConstantAnswer>? baseline = null)
    {
        var metrics = result.Metrics;

        // Check MacroAccuracy or MicroAccuracy
        double? primaryMetricValue = null;
        string primaryMetricName = "";

        if (TryMetric(metrics, "macro_accuracy", out var macroAcc))
        {
            primaryMetricValue = macroAcc;
            primaryMetricName = "Macro Accuracy";
        }
        else if (TryMetric(metrics, "micro_accuracy", out var microAcc))
        {
            primaryMetricValue = microAcc;
            primaryMetricName = "Micro Accuracy";
        }
        else if (TryMetric(metrics, "accuracy", out var acc))
        {
            primaryMetricValue = acc;
            primaryMetricName = "Accuracy";
        }

        if (primaryMetricValue.HasValue)
        {
            result.PrimaryMetric = primaryMetricName;
            result.PrimaryMetricValue = primaryMetricValue.Value;

            if (primaryMetricValue >= 0.9)
            {
                result.OverallAssessment = PerformanceLevel.Excellent;
                result.Summary = $"Excellent multiclass classification ({primaryMetricName} = {primaryMetricValue:F4})";
            }
            else if (primaryMetricValue >= 0.75)
            {
                result.OverallAssessment = PerformanceLevel.Good;
                result.Summary = $"Good multiclass classification ({primaryMetricName} = {primaryMetricValue:F4})";
            }
            else if (primaryMetricValue >= 0.6)
            {
                result.OverallAssessment = PerformanceLevel.Moderate;
                result.Summary = $"Moderate multiclass classification ({primaryMetricName} = {primaryMetricValue:F4})";
                result.Suggestions.Add("Consider if some classes are too similar");
                result.Suggestions.Add("Review per-class performance for weak classes");
            }
            else if (primaryMetricValue >= 0.4)
            {
                result.OverallAssessment = PerformanceLevel.Low;
                result.Summary = $"Low multiclass classification ({primaryMetricName} = {primaryMetricValue:F4})";
                result.Warnings.Add("Classification accuracy is below acceptable threshold");
                result.Suggestions.Add("Check for severe class imbalance");
                result.Suggestions.Add("Consider hierarchical classification or class grouping");
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Poor;
                result.Summary = $"Poor multiclass classification ({primaryMetricName} = {primaryMetricValue:F4})";
                if (!TryMetric(metrics, "micro_accuracy", out var rowsRight) || ConstantAnswers.Best(baseline, "micro_accuracy") is not { } constant)
                {
                    result.Warnings.Add("Model performance is near random");
                    result.Suggestions.Add("Verify class labels and data quality");
                }
                else if (rowsRight <= constant.Score)
                {
                    result.Warnings.Add($"The model is no better than answering every row with {constant.Answer.Described}, which is right for {Share(constant.Score)} of them");
                    result.Suggestions.Add("Verify class labels and data quality");
                }
                else
                {
                    // A macro average counts a class of one row as much as the largest: many rare classes keep it low in a model that answers most rows right.
                    if (rowsRight >= 0.6)
                    {
                        result.OverallAssessment = PerformanceLevel.Low;
                        result.Summary = $"Uneven multiclass classification (Micro Accuracy = {rowsRight:F4}, {primaryMetricName} = {primaryMetricValue:F4})";
                    }
                    result.Warnings.Add($"{Share(rowsRight)} of the rows are answered right, against {Share(constant.Score)} by always answering {constant.Answer.Described}; the average over classes is low, so classes with few rows are often missed");
                    result.Suggestions.Add("Give the classes with few rows more rows, or group those too rare to learn");
                }
            }
        }

        // Check Macro F1 for degenerate model detection
        if (metrics.TryGetValue("macro_f1", out var macroF1))
        {
            result.SecondaryMetrics["Macro F1"] = macroF1;

            if (primaryMetricValue.HasValue && primaryMetricValue > 0.5 && macroF1 < 0.001)
            {
                result.OverallAssessment = PerformanceLevel.Poor;
                result.Summary = $"Degenerate model: {primaryMetricName} = {primaryMetricValue:F4} but Macro F1 = 0";
                result.Warnings.Add("⚠ Model only predicts the majority class (F1 = 0)");
                result.Warnings.Add("High accuracy is misleading due to class imbalance");
                result.Suggestions.Add("Check class distribution and consider balancing the dataset");
                result.Suggestions.Add("Try using F1-score as optimization metric: --metric f1_score");
            }
        }

        // Check Log Loss for additional context. Looked up by canonical name: the literal this
        // once used ("LogLoss") never matched the key the trainer writes ("log_loss"), so the
        // multiclass diagnostic had never shown a log loss.
        if (TryMetric(metrics, "log_loss", out var logLoss))
        {
            result.SecondaryMetrics["LogLoss"] = logLoss;
        }
    }

    private void AnalyzeAnomalyDetection(PerformanceDiagnosticResult result)
    {
        var metrics = result.Metrics;

        // Check AUC if available (requires labeled anomaly data)
        if (metrics.TryGetValue("auc", out var auc) && auc > 0)
        {
            result.PrimaryMetric = "AUC";
            result.PrimaryMetricValue = auc;

            if (auc >= 0.95)
            {
                result.OverallAssessment = PerformanceLevel.Excellent;
                result.Summary = $"Excellent anomaly detection (AUC = {auc:F4})";
            }
            else if (auc >= 0.85)
            {
                result.OverallAssessment = PerformanceLevel.Good;
                result.Summary = $"Good anomaly detection (AUC = {auc:F4})";
            }
            else if (auc >= 0.7)
            {
                result.OverallAssessment = PerformanceLevel.Moderate;
                result.Summary = $"Moderate anomaly detection (AUC = {auc:F4})";
                result.Suggestions.Add("Add columns that carry the unusual behavior, and train on rows that are mostly normal");
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Low;
                result.Summary = $"Low anomaly detection (AUC = {auc:F4})";
                result.Suggestions.Add("Review feature selection — current features may not capture anomaly patterns");
                result.Suggestions.Add("Consider using more training data of normal behavior");
            }

            // The area says how well the score ranks; the rate says what the answers are. A model that calls most of the rows
            // it was not fitted on anomalous (its threshold leaves only the `contamination` share of its own training rows
            // above it) is describing a change in the data, not anomalies.
            if (metrics.TryGetValue("detection_rate", out var labeledRate) && labeledRate > 0.5)
                result.Warnings.Add("More than half of data flagged as anomalous");
        }
        else
        {
            // No AUC — use detection rate as descriptive metric
            if (metrics.TryGetValue("detection_rate", out var detRate))
            {
                result.PrimaryMetric = "Detection Rate";
                result.PrimaryMetricValue = detRate;

                if (detRate > 0.5)
                {
                    result.OverallAssessment = PerformanceLevel.Low;
                    result.Summary = $"High anomaly rate ({detRate:P1}) — these rows differ from the rows the model was trained on";
                    result.Warnings.Add("More than half of data flagged as anomalous");
                    result.Suggestions.Add("The threshold leaves only the `contamination` share of the training rows above it (5 % unless set): check that this file is the same kind of data as the training file, and train again on rows like it");
                }
                else if (detRate > 0.1)
                {
                    result.OverallAssessment = PerformanceLevel.Moderate;
                    result.Summary = $"Anomaly detection rate: {detRate:P1}";
                    result.Suggestions.Add("A rate well above `contamination` (5 % unless set under the model in mloop.yaml) means these rows differ from the training rows; if it is the share of unusual rows you expect, raise `contamination` and train again");
                }
                else
                {
                    result.OverallAssessment = PerformanceLevel.Good;
                    result.Summary = $"Anomaly detection rate: {detRate:P1}";
                }
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Unknown;
                result.Summary = "Anomaly detection completed (no evaluation metrics available)";
            }
        }

        if (metrics.TryGetValue("anomaly_count", out var anomalyCount))
            result.SecondaryMetrics["Anomaly Count"] = anomalyCount;
        if (metrics.TryGetValue("total_count", out var totalCount))
            result.SecondaryMetrics["Total Count"] = totalCount;
    }

    private void AnalyzeRecommendation(PerformanceDiagnosticResult result)
    {
        var metrics = result.Metrics;

        // Primary metric: RMSE (lower = better, typical rating scale 1-5)
        if (metrics.TryGetValue("rmse", out var rmse) && rmse > 0)
        {
            result.PrimaryMetric = "RMSE";
            result.PrimaryMetricValue = rmse;

            if (rmse < 0.5)
            {
                result.OverallAssessment = PerformanceLevel.Excellent;
                result.Summary = $"Excellent recommendation accuracy (RMSE = {rmse:F4})";
            }
            else if (rmse < 1.0)
            {
                result.OverallAssessment = PerformanceLevel.Good;
                result.Summary = $"Good recommendation accuracy (RMSE = {rmse:F4})";
            }
            else if (rmse < 1.5)
            {
                result.OverallAssessment = PerformanceLevel.Moderate;
                result.Summary = $"Moderate recommendation accuracy (RMSE = {rmse:F4})";
                result.Suggestions.Add("Consider increasing training iterations or approximation rank");
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Low;
                result.Summary = $"Low recommendation accuracy (RMSE = {rmse:F4})";
                result.Suggestions.Add("Check data quality — ensure user/item/rating columns are correct");
                result.Suggestions.Add("Consider normalizing ratings or filtering sparse users/items");
            }
        }
        else
        {
            result.OverallAssessment = PerformanceLevel.Unknown;
            result.Summary = "Recommendation completed (no evaluation metrics available)";
        }

        if (metrics.TryGetValue("mae", out var mae))
            result.SecondaryMetrics["MAE"] = mae;
        if (metrics.TryGetValue("r_squared", out var r2))
            result.SecondaryMetrics["R²"] = r2;
    }

    private void AnalyzeTimeSeriesAnomaly(PerformanceDiagnosticResult result)
    {
        var metrics = result.Metrics;

        if (metrics.TryGetValue("detection_rate", out var detRate))
        {
            result.PrimaryMetric = "Detection Rate";
            result.PrimaryMetricValue = detRate;

            if (detRate > 0.5)
            {
                result.OverallAssessment = PerformanceLevel.Low;
                result.Summary = $"High anomaly rate ({detRate:P1}) — detector may be oversensitive";
                result.Warnings.Add("More than half of data flagged as anomalous");
                result.Suggestions.Add("Raise anomaly_threshold under the model in mloop.yaml (default 0.3; a higher value flags fewer points) and train again");
            }
            else if (detRate > 0.2)
            {
                result.OverallAssessment = PerformanceLevel.Moderate;
                result.Summary = $"Moderate anomaly rate ({detRate:P1})";
                result.Suggestions.Add("Review detected anomalies for false positives");
            }
            else if (detRate > 0.001)
            {
                result.OverallAssessment = PerformanceLevel.Good;
                result.Summary = $"Anomaly detection rate: {detRate:P1}";
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Moderate;
                result.Summary = $"Very low anomaly rate ({detRate:P2}) — may be too conservative";
                result.Suggestions.Add("Lower anomaly_threshold under the model in mloop.yaml (0.2 finds smaller spikes and also flags more ordinary points; the guide's Time series section tabulates the trade) and train again");
            }
        }
        else
        {
            result.OverallAssessment = PerformanceLevel.Unknown;
            result.Summary = "Time series anomaly detection completed (no metrics available)";
        }

        if (metrics.TryGetValue("anomaly_count", out var count))
            result.SecondaryMetrics["Anomaly Count"] = count;
        if (metrics.TryGetValue("total_count", out var total))
            result.SecondaryMetrics["Total Count"] = total;
    }

    private void AnalyzeForecasting(PerformanceDiagnosticResult result)
    {
        var metrics = result.Metrics;

        // Primary metric: MAPE (Mean Absolute Percentage Error) — most interpretable
        if (metrics.TryGetValue("mape", out var mape) && mape > 0)
        {
            result.PrimaryMetric = "MAPE";
            result.PrimaryMetricValue = mape;

            if (mape < 0.05)
            {
                result.OverallAssessment = PerformanceLevel.Excellent;
                result.Summary = $"Excellent forecast accuracy (MAPE = {mape:P1})";
            }
            else if (mape < 0.15)
            {
                result.OverallAssessment = PerformanceLevel.Good;
                result.Summary = $"Good forecast accuracy (MAPE = {mape:P1})";
            }
            else if (mape < 0.30)
            {
                result.OverallAssessment = PerformanceLevel.Moderate;
                result.Summary = $"Moderate forecast accuracy (MAPE = {mape:P1})";
                result.Suggestions.Add("Consider increasing training data or adjusting window size");
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Low;
                result.Summary = $"Low forecast accuracy (MAPE = {mape:P1})";
                result.Suggestions.Add("Reduce forecast horizon or increase training data");
                result.Suggestions.Add("Check for seasonality patterns and adjust window_size accordingly");
            }
        }
        else if (metrics.TryGetValue("mae", out var mae))
        {
            // Fallback to MAE (no universal threshold — depends on scale)
            result.PrimaryMetric = "MAE";
            result.PrimaryMetricValue = mae;
            result.OverallAssessment = PerformanceLevel.Moderate;
            result.Summary = $"Forecasting completed (MAE = {mae:F4})";
            result.Suggestions.Add("Compare MAE against data scale to assess quality");
        }
        else
        {
            result.OverallAssessment = PerformanceLevel.Unknown;
            result.Summary = "Forecasting completed (no evaluation metrics available)";
        }

        // How good a percentage is depends on the series; whether the model is worth having does not: repeating the last value needs none.
        if (metrics.TryGetValue("backtest_mae", out var backtest) && metrics.TryGetValue("last_value_mae", out var lastValue)
            && lastValue > 0 && backtest > lastValue)
        {
            result.OverallAssessment = PerformanceLevel.Low;
            result.Summary = "The forecasts missed by more than the last value repeated";
            result.Warnings.Add(
                $"Forecast from {metrics.GetValueOrDefault("backtest_origins"):F0} earlier points of the series, the model missed by {backtest:G4} on average and the last known value "
                + $"repeated by {lastValue:G4}: for its middle values this model is worse than no model");
            result.Suggestions.Add("Set window_size to the length of the season in rows, or train on a longer series; until the forecast wins, use the last value");
        }

        // Secondary metrics
        if (metrics.TryGetValue("mae", out var maeVal))
            result.SecondaryMetrics["MAE"] = maeVal;
        if (metrics.TryGetValue("rmse", out var rmse))
            result.SecondaryMetrics["RMSE"] = rmse;
        if (metrics.TryGetValue("horizon", out var horizon))
            result.SecondaryMetrics["Horizon"] = horizon;
        if (metrics.TryGetValue("window_size", out var windowSize))
            result.SecondaryMetrics["Window Size"] = windowSize;
    }

    private void AnalyzeRanking(PerformanceDiagnosticResult result)
    {
        var metrics = result.Metrics;

        // Primary metric: NDCG (highest level available, typically NDCG@10)
        if (metrics.TryGetValue("ndcg", out var ndcg) && ndcg > 0)
        {
            result.PrimaryMetric = "NDCG";
            result.PrimaryMetricValue = ndcg;

            if (ndcg >= 0.9)
            {
                result.OverallAssessment = PerformanceLevel.Excellent;
                result.Summary = $"Excellent ranking quality (NDCG = {ndcg:F4})";
            }
            else if (ndcg >= 0.7)
            {
                result.OverallAssessment = PerformanceLevel.Good;
                result.Summary = $"Good ranking quality (NDCG = {ndcg:F4})";
            }
            else if (ndcg >= 0.5)
            {
                result.OverallAssessment = PerformanceLevel.Moderate;
                result.Summary = $"Moderate ranking quality (NDCG = {ndcg:F4})";
                result.Suggestions.Add("Consider adding more features or tuning hyperparameters");
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Low;
                result.Summary = $"Low ranking quality (NDCG = {ndcg:F4})";
                result.Suggestions.Add("Review feature selection and relevance labels");
                result.Suggestions.Add("Ensure group column correctly identifies query contexts");
            }
        }
        else
        {
            result.OverallAssessment = PerformanceLevel.Unknown;
            result.Summary = "Ranking completed (no evaluation metrics available)";
        }

        // Secondary metrics: NDCG@1, NDCG@3, NDCG@5
        foreach (var key in new[] { "ndcg_at_1", "ndcg_at_3", "ndcg_at_5" })
        {
            if (metrics.TryGetValue(key, out var val) && val > 0)
                result.SecondaryMetrics[key.ToUpperInvariant().Replace("_AT_", "@")] = val;
        }

        // DCG at highest level
        if (metrics.TryGetValue("dcg_at_10", out var dcg10) && dcg10 > 0)
            result.SecondaryMetrics["DCG@10"] = dcg10;
    }

    private void AnalyzeClustering(PerformanceDiagnosticResult result)
    {
        var metrics = result.Metrics;

        // Primary metric: Davies-Bouldin Index (lower = better, 0 = perfect)
        if (metrics.TryGetValue("davies_bouldin_index", out var dbi) && dbi > 0)
        {
            result.PrimaryMetric = "Davies-Bouldin Index";
            result.PrimaryMetricValue = dbi;

            if (dbi < 0.5)
            {
                result.OverallAssessment = PerformanceLevel.Excellent;
                result.Summary = $"Excellent cluster separation (DBI = {dbi:F4})";
            }
            else if (dbi < 1.0)
            {
                result.OverallAssessment = PerformanceLevel.Good;
                result.Summary = $"Good cluster separation (DBI = {dbi:F4})";
            }
            else if (dbi < 2.0)
            {
                result.OverallAssessment = PerformanceLevel.Moderate;
                result.Summary = $"Moderate cluster separation (DBI = {dbi:F4})";
                result.Suggestions.Add("Consider adjusting the number of clusters or feature selection");
            }
            else
            {
                result.OverallAssessment = PerformanceLevel.Low;
                result.Summary = $"Poor cluster separation (DBI = {dbi:F4})";
                result.Suggestions.Add("Clusters are poorly separated — try different k values or feature engineering");
                result.Suggestions.Add("Consider normalizing features before clustering");
            }
        }
        else if (metrics.TryGetValue("average_distance", out var avgDist))
        {
            // Fallback to average distance (no universal threshold, lower = tighter clusters)
            result.PrimaryMetric = "Average Distance";
            result.PrimaryMetricValue = avgDist;
            result.OverallAssessment = PerformanceLevel.Moderate;
            result.Summary = $"Clustering completed (Average Distance = {avgDist:F4})";
            result.Suggestions.Add("Compare with different k values to find optimal clustering");
        }
        else
        {
            result.OverallAssessment = PerformanceLevel.Unknown;
            result.Summary = "Clustering completed (no evaluation metrics available)";
        }

        // Secondary metrics
        if (metrics.TryGetValue("average_distance", out var dist))
            result.SecondaryMetrics["Average Distance"] = dist;
        if (metrics.TryGetValue("normalized_mutual_information", out var nmi) && nmi > 0)
            result.SecondaryMetrics["NMI"] = nmi;
        if (metrics.TryGetValue("num_clusters", out var numClusters))
            result.SecondaryMetrics["Number of Clusters"] = numClusters;
        if (metrics.TryGetValue("cluster_count", out var clusterCount))
            result.SecondaryMetrics["Observed Clusters"] = clusterCount;

        // Cluster imbalance warning
        if (metrics.TryGetValue("largest_cluster_ratio", out var ratio) && ratio > 0.8)
        {
            result.Warnings.Add($"Cluster imbalance: largest cluster contains {ratio:P0} of data");
            result.Suggestions.Add("Data may have a dominant group — consider increasing k or preprocessing");
        }
    }

    private void AddDataBasedSuggestions(PerformanceDiagnosticResult result)
    {
        // Suggestions based on data characteristics
        if (result.RowCount > 0 && result.FeatureCount > 0)
        {
            var ratio = (double)result.RowCount / result.FeatureCount;

            if (ratio < 10)
            {
                result.Warnings.Add($"Low samples-to-features ratio ({ratio:F1}:1) - risk of overfitting");
                result.Suggestions.Add("Consider reducing features or collecting more data");
            }

            if (result.RowCount < 100)
            {
                result.Warnings.Add($"Small dataset ({result.RowCount} rows) - results may not generalize");
            }

            if (result.FeatureCount > 50)
            {
                result.Suggestions.Add($"High feature count ({result.FeatureCount}) - consider feature selection");
            }
        }
    }
}

/// <summary>
/// Result of performance diagnostics analysis.
/// </summary>
public class PerformanceDiagnosticResult
{
    /// <summary>
    /// ML task type analyzed.
    /// </summary>
    public string TaskType { get; set; } = "";

    /// <summary>
    /// Original metrics provided for analysis.
    /// </summary>
    public Dictionary<string, double> Metrics { get; set; } = new();

    /// <summary>
    /// Number of features in the model.
    /// </summary>
    public int FeatureCount { get; set; }

    /// <summary>
    /// Number of training rows.
    /// </summary>
    public int RowCount { get; set; }

    /// <summary>
    /// Overall performance assessment.
    /// </summary>
    public PerformanceLevel OverallAssessment { get; set; } = PerformanceLevel.Unknown;

    /// <summary>
    /// Primary metric name used for assessment.
    /// </summary>
    public string PrimaryMetric { get; set; } = "";

    /// <summary>
    /// Primary metric value.
    /// </summary>
    public double PrimaryMetricValue { get; set; }

    /// <summary>
    /// Additional metrics for context.
    /// </summary>
    public Dictionary<string, double> SecondaryMetrics { get; set; } = new();

    /// <summary>
    /// Human-readable summary of performance.
    /// </summary>
    public string Summary { get; set; } = "";

    /// <summary>
    /// Warning messages about potential issues.
    /// </summary>
    public List<string> Warnings { get; set; } = new();

    /// <summary>
    /// Actionable suggestions for improvement.
    /// </summary>
    public List<string> Suggestions { get; set; } = new();

    /// <summary>
    /// Whether the result is worth a reader's attention: low performance, or any warning. A warning on a
    /// high score — a near-perfect one that may be a leak, an accuracy that hides one class — is the case
    /// a reader most needs to see and least expects, so it is not held back by the score.
    /// </summary>
    public bool NeedsAttention => OverallAssessment <= PerformanceLevel.Low || Warnings.Count > 0;
}

/// <summary>
/// Performance level classification.
/// </summary>
public enum PerformanceLevel
{
    Unknown = 0,
    Poor = 1,
    Low = 2,
    Moderate = 3,
    Good = 4,
    Excellent = 5
}
