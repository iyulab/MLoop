using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Training;

using MLoop.Search;

namespace MLoop.Core.Tests.Training;

public class TrainingRunnerTests
{
    private readonly MLContext _mlContext = new MLContext(seed: 42);

    #region BuildColumnRoles Tests

    // The loader folds two or more yes/no columns into one boolean vector; the search must read it.
    [Fact]
    public void BuildColumnRoles_ABooleanVector_IsNumeric()
    {
        var csv = Path.Combine(Path.GetTempPath(), $"roles-{Guid.NewGuid():N}.csv");
        File.WriteAllLines(csv, ["x,a,b,Label", "1,yes,no,true", "2,no,yes,false"]);
        try
        {
            var data = _mlContext.Data.CreateTextLoader(
                [new TextLoader.Column("x", DataKind.Single, 0), new TextLoader.Column("BooleanFeatures", DataKind.Boolean, 1, 2),
                 new TextLoader.Column("Label", DataKind.Boolean, 3)], separatorChar: ',', hasHeader: true).Load(csv);

            var result = TrainingRunner.BuildColumnRoles(data, "Label");

            Assert.Equal(["x", "BooleanFeatures"], result.Of(ColumnRole.Numeric));
        }
        finally
        {
            File.Delete(csv);
        }
    }

    // A column no rule reads is left out of the model — said, not silent.
    [Fact]
    public void BuildColumnRoles_AColumnOfAnUnreadType_IsReported()
    {
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new WithDate { When = new DateTime(2026, 1, 1), Feature1 = 1f, Label = true },
            new WithDate { When = new DateTime(2026, 1, 2), Feature1 = 2f, Label = false },
        });
        var said = new List<string>();

        var result = TrainingRunner.BuildColumnRoles(data, "Label", said.Add);

        Assert.Equal(["Feature1"], result.Of(ColumnRole.Numeric));
        Assert.Contains(said, line => line.StartsWith("[Warning]") && line.Contains("When"));
    }

    private sealed class WithDate
    {
        public DateTime When { get; set; }
        public float Feature1 { get; set; }
        public bool Label { get; set; }
    }

    [Fact]
    public void BuildColumnRoles_TextOnlyDataset_ReturnsWithTextColumns()
    {
        // Arrange: text-only dataset (Content + Label)
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new TextBinaryData { Content = "This is a positive review", Label = true },
            new TextBinaryData { Content = "This is a negative review", Label = false },
            new TextBinaryData { Content = "Another positive text", Label = true },
        });

        // Act
        var result = TrainingRunner.BuildColumnRoles(data, "Label");

        // Assert
        Assert.NotNull(result);
        Assert.Equal("Label", result.Label);
        Assert.Contains("Content", result.Of(ColumnRole.Text));
        Assert.Empty(result.Of(ColumnRole.Numeric));
        Assert.Empty(result.Of(ColumnRole.Ignored));
    }

    [Fact]
    public void BuildColumnRoles_NumericOnlyDataset_AllNumeric_AndAutoMLInfersTheRest()
    {
        // Arrange: numeric-only dataset
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new NumericData { Feature1 = 1.0f, Feature2 = 2.0f, Label = true },
            new NumericData { Feature1 = 3.0f, Feature2 = 4.0f, Label = false },
        });

        // Act
        var result = TrainingRunner.BuildColumnRoles(data, "Label");

        // Assert: every column numeric
        Assert.Equal(["Feature1", "Feature2"], result.Of(ColumnRole.Numeric));
    }

    [Fact]
    public void BuildColumnRoles_MixedTextAndNumeric_ReturnsBothClassified()
    {
        // Arrange: mixed dataset
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new MixedData { Description = "Good product", Price = 29.99f, Label = true },
            new MixedData { Description = "Bad product", Price = 9.99f, Label = false },
        });

        // Act
        var result = TrainingRunner.BuildColumnRoles(data, "Label");

        // Assert
        Assert.NotNull(result);
        Assert.Contains("Description", result.Of(ColumnRole.Text));
        Assert.Contains("Price", result.Of(ColumnRole.Numeric));
        Assert.Equal("Label", result.Label);
    }

    [Fact]
    public void BuildColumnRoles_LabelColumnExcluded_NotInAnyFeatureList()
    {
        // Arrange
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new TextBinaryData { Content = "text", Label = true },
        });

        // Act
        var result = TrainingRunner.BuildColumnRoles(data, "Label");

        // Assert
        Assert.NotNull(result);
        Assert.DoesNotContain("Label", result.Of(ColumnRole.Text));
        Assert.DoesNotContain("Label", result.Of(ColumnRole.Numeric));
        Assert.DoesNotContain("Label", result.Of(ColumnRole.Ignored));
    }

    [Fact]
    public void BuildColumnRoles_MultipleTextColumns_AllClassified()
    {
        // Arrange: multiple text columns
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new MultiTextData { Title = "Great", Body = "Detailed review text", Label = true },
            new MultiTextData { Title = "Bad", Body = "Short negative review", Label = false },
        });

        // Act
        var result = TrainingRunner.BuildColumnRoles(data, "Label");

        // Assert
        Assert.NotNull(result);
        Assert.Contains("Title", result.Of(ColumnRole.Text));
        Assert.Contains("Body", result.Of(ColumnRole.Text));
        Assert.Equal(2, result.Of(ColumnRole.Text).Count);
    }

    [Fact]
    public void BuildColumnRoles_CaseInsensitiveLabelMatch()
    {
        // Arrange
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new TextBinaryData { Content = "text", Label = true },
        });

        // Act — label column name case doesn't match property name exactly
        var result = TrainingRunner.BuildColumnRoles(data, "label");

        // Assert: Label should still be excluded from features
        Assert.NotNull(result);
        Assert.Single(result.Of(ColumnRole.Text));
        Assert.Contains("Content", result.Of(ColumnRole.Text));
    }

    #endregion

    #region ColumnOverride Tests

    [Fact]
    public void BuildColumnRoles_WithTextOverride_ForcesTextClassification()
    {
        // Arrange: numeric-only dataset, but override Feature1 as text
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new NumericData { Feature1 = 1.0f, Feature2 = 2.0f, Label = true },
        });
        // Note: ML.NET loads float as NumberDataViewType, but override should still add to correct list
        var overrides = new Dictionary<string, string> { ["Feature1"] = "text" };

        // Act
        var result = TrainingRunner.BuildColumnRoles(data, "Label", columnOverrides: overrides);

        // Assert: non-null because override was applied
        Assert.NotNull(result);
        Assert.Contains("Feature1", result.Of(ColumnRole.Text));
        Assert.Contains("Feature2", result.Of(ColumnRole.Numeric));
    }

    [Fact]
    public void BuildColumnRoles_WithIgnoreOverride_ExcludesColumn()
    {
        // Arrange: text dataset, but override Content as ignore
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new TextBinaryData { Content = "some text", Label = true },
        });
        var overrides = new Dictionary<string, string> { ["Content"] = "ignore" };

        // Act
        var result = TrainingRunner.BuildColumnRoles(data, "Label", columnOverrides: overrides);

        // Assert
        Assert.NotNull(result);
        Assert.DoesNotContain("Content", result.Of(ColumnRole.Text));
        Assert.Contains("Content", result.Of(ColumnRole.Ignored));
    }

    [Fact]
    public void BuildColumnRoles_WithCategoricalOverride_ClassifiesAsCategorical()
    {
        // Arrange: text dataset, but override Content as categorical
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new TextBinaryData { Content = "category_A", Label = true },
        });
        var overrides = new Dictionary<string, string> { ["Content"] = "categorical" };

        // Act
        var result = TrainingRunner.BuildColumnRoles(data, "Label", columnOverrides: overrides);

        // Assert
        Assert.NotNull(result);
        Assert.DoesNotContain("Content", result.Of(ColumnRole.Text));
        Assert.Contains("Content", result.Of(ColumnRole.Categorical));
    }

    [Fact]
    public void BuildColumnRoles_WithNumericOverride_ClassifiesAsNumeric()
    {
        // Arrange: text dataset, but override Description as numeric
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new MixedData { Description = "text", Price = 10.0f, Label = true },
        });
        var overrides = new Dictionary<string, string> { ["Description"] = "numeric" };

        // Act
        var result = TrainingRunner.BuildColumnRoles(data, "Label", columnOverrides: overrides);

        // Assert: Description forced to numeric — no text column remains, so AutoML is left to
        // infer the columns itself (it handles numeric ones fine)
        Assert.Equal(ColumnRole.Numeric, result.RoleOf("Description"));
    }

    [Fact]
    public void BuildColumnRoles_WithMixedOverrides_AllClassifiedCorrectly()
    {
        // Arrange: dataset with text + numeric, apply mixed overrides
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new MultiTextData { Title = "title", Body = "body text", Label = true },
        });
        var overrides = new Dictionary<string, string>
        {
            ["Title"] = "categorical",  // force text → categorical
            // Body stays as text (no override)
        };

        // Act
        var result = TrainingRunner.BuildColumnRoles(data, "Label", columnOverrides: overrides);

        // Assert
        Assert.NotNull(result);
        Assert.Contains("Title", result.Of(ColumnRole.Categorical));
        Assert.Contains("Body", result.Of(ColumnRole.Text));
        Assert.DoesNotContain("Title", result.Of(ColumnRole.Text));
    }

    [Fact]
    public void BuildColumnRoles_NoOverrides_BehavesAsOriginal()
    {
        // Arrange
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new NumericData { Feature1 = 1.0f, Feature2 = 2.0f, Label = true },
        });

        // Act: pass empty overrides
        var result = TrainingRunner.BuildColumnRoles(data, "Label", columnOverrides: new Dictionary<string, string>());

        // Assert: same as no overrides — numeric only, AutoML infers
        Assert.Empty(result.Of(ColumnRole.Text));
    }

    #endregion

    #region EnsureCalibratedModel Tests

    [Fact]
    public void EnsureCalibratedModel_AlreadyCalibrated_ReturnsSameModel()
    {
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new NumericData { Feature1 = 1f, Feature2 = 1f, Label = true },
            new NumericData { Feature1 = 5f, Feature2 = 5f, Label = false },
        });
        var featurized = _mlContext.Transforms.Concatenate("Features", "Feature1", "Feature2").Fit(data).Transform(data);
        var model = _mlContext.BinaryClassification.Trainers
            .SingleThreadSdcaLogisticRegression(labelColumnName: "Label", featureColumnName: "Features").Fit(featurized);
        var predictions = model.Transform(featurized);

        var result = TrainingRunner.EnsureCalibratedModel(_mlContext, model, predictions, "Label", hasProbability: true);

        Assert.Same(model, result);
    }

    [Fact]
    public void EnsureCalibratedModel_UncalibratedTrainer_AppendsPlattCalibratorRestoringProbability()
    {
        // Reproduces a live finding: a forest binary trainer (AutoML's chosen "best trainer")
        // emits Score but no Probability. Uncalibrated, a confidence-gated caller reads no
        // probabilities/score signal and falls back to 0 for every row, escalating all of them.
        // The saved model must carry a calibrated Probability so downstream
        // predict/serve consumers get a real confidence signal.
        var data = _mlContext.Data.LoadFromEnumerable(Enumerable.Range(0, 40).Select(i => new NumericData
        {
            Feature1 = i < 20 ? 1f + i * 0.05f : 5f + i * 0.05f,
            Feature2 = i < 20 ? 1f + i * 0.05f : 5f + i * 0.05f,
            Label = i < 20,
        }));
        var featurized = _mlContext.Transforms.Concatenate("Features", "Feature1", "Feature2").Fit(data).Transform(data);
        var model = _mlContext.BinaryClassification.Trainers
            .FastForest(labelColumnName: "Label", featureColumnName: "Features").Fit(featurized);
        var predictions = model.Transform(featurized);

        // Precondition: FastForestBinary alone genuinely produces no Probability column.
        Assert.Null(predictions.Schema.GetColumnOrNull("Probability"));

        var calibrated = TrainingRunner.EnsureCalibratedModel(_mlContext, model, predictions, "Label", hasProbability: false);
        var calibratedPredictions = calibrated.Transform(featurized);

        var probCol = calibratedPredictions.Schema.GetColumnOrNull("Probability");
        Assert.NotNull(probCol);

        using var cursor = calibratedPredictions.GetRowCursor(calibratedPredictions.Schema);
        var getter = cursor.GetGetter<float>(probCol.Value);
        var sawAny = false;
        while (cursor.MoveNext())
        {
            float p = default;
            getter(ref p);
            Assert.InRange(p, 0f, 1f);
            sawAny = true;
        }
        Assert.True(sawAny);
    }

    #endregion

    #region ComputeConformalIntervals Tests (② regression wave — prediction interval)

    [Fact]
    public void ComputeConformalIntervals_KnownResiduals_ProducesFiniteSampleQuantiles()
    {
        // Residuals |Label - Score| = {1,2,...,10} (n=10): Label=0, Score={1..10}.
        // Split-conformal rank = ceil((n+1)*level): level .80 -> ceil(8.8)=9 -> 9th smallest = 9;
        // level .90 -> ceil(9.9)=10 -> 10; level .95 -> ceil(10.45)=11 > n -> clamp to max = 10.
        var data = _mlContext.Data.LoadFromEnumerable(
            Enumerable.Range(1, 10).Select(i => new RegressionScored { Label = 0f, Score = i }));

        var intervals = TrainingRunner.ComputeConformalIntervals(data, "Label");

        Assert.Equal(9.0, intervals["interval_half_width_80"], 6);
        Assert.Equal(10.0, intervals["interval_half_width_90"], 6);
        Assert.Equal(10.0, intervals["interval_half_width_95"], 6); // clamped (level too high for n=10)
        // residual_std = sqrt((1+4+...+100)/10) = sqrt(38.5)
        Assert.Equal(Math.Sqrt(38.5), intervals["residual_std"], 6);
    }

    [Fact]
    public void ComputeConformalIntervals_EmpiricalCoverage_MeetsTargetLevel()
    {
        // The conformal guarantee: the fraction of holdout residuals within ±q must be ≥ the level.
        var data = _mlContext.Data.LoadFromEnumerable(
            Enumerable.Range(0, 200).Select(i => new RegressionScored { Label = 0f, Score = (i % 100) * 0.1f }));

        var intervals = TrainingRunner.ComputeConformalIntervals(data, "Label");
        var residuals = Enumerable.Range(0, 200).Select(i => Math.Abs((i % 100) * 0.1)).ToList();

        foreach (var (pct, level) in new[] { (80, 0.80), (90, 0.90) })
        {
            double q = intervals[$"interval_half_width_{pct}"];
            double coverage = residuals.Count(r => r <= q + 1e-9) / (double)residuals.Count;
            Assert.True(coverage >= level, $"coverage {coverage} < level {level} for {pct}%");
        }
        // Higher confidence => wider (never narrower) band.
        Assert.True(intervals["interval_half_width_95"] >= intervals["interval_half_width_90"]);
        Assert.True(intervals["interval_half_width_90"] >= intervals["interval_half_width_80"]);
    }

    [Fact]
    public void ComputeConformalIntervals_MissingScoreColumn_ReturnsEmpty()
    {
        // Graceful: a data view with no Score column yields no band (never throws).
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new NumericData { Feature1 = 1f, Feature2 = 1f, Label = true },
        });

        var intervals = TrainingRunner.ComputeConformalIntervals(data, "Label");

        Assert.Empty(intervals);
    }

    #endregion

    // ML.NET's Regression.Evaluate silently filters non-finite-scored rows, so an all-NaN-scoring
    // degenerate model (live repro: FastForest on 8 rows) yields fabricated all-zero metrics —
    // r²=0 AND rmse=0, which passes the r²≥0 quality gate. AllScoresNonFinite is the direct
    // detector RunRegressionAsync uses to mark those metrics NaN (→ MetricSanitizer worst-sentinel
    // → gate blocks).
    #region AllScoresNonFinite Tests (degenerate-model holdout detection)

    [Fact]
    public void AllScoresNonFinite_AllNaN_ReturnsTrue()
    {
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new RegressionScored { Label = 1f, Score = float.NaN },
            new RegressionScored { Label = 2f, Score = float.PositiveInfinity },
        });

        Assert.True(TrainingRunner.AllScoresNonFinite(data));
    }

    [Fact]
    public void AllScoresNonFinite_AnyFiniteScore_ReturnsFalse()
    {
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new RegressionScored { Label = 1f, Score = float.NaN },
            new RegressionScored { Label = 2f, Score = 3.5f },
        });

        Assert.False(TrainingRunner.AllScoresNonFinite(data));
    }

    [Fact]
    public void AllScoresNonFinite_EmptyView_ReturnsFalse()
    {
        var data = _mlContext.Data.LoadFromEnumerable(Array.Empty<RegressionScored>());

        Assert.False(TrainingRunner.AllScoresNonFinite(data));
    }

    [Fact]
    public void AllScoresNonFinite_MissingScoreColumn_ReturnsFalse()
    {
        // Graceful: never claims degeneracy it cannot measure.
        var data = _mlContext.Data.LoadFromEnumerable(new[]
        {
            new NumericData { Feature1 = 1f, Feature2 = 1f, Label = true },
        });

        Assert.False(TrainingRunner.AllScoresNonFinite(data));
    }

    #endregion

    #region ComputeNormalizedConformal Tests (② regression wave — heteroscedastic per-row band)

    // Residual magnitude grows linearly with X: |Label - Score| = 0.5*X. A per-row σ(X) model should
    // therefore recover width ∝ X, so the widest bands land on the largest-error rows.
    private static IEnumerable<HeteroScored> HeteroData(int n) =>
        Enumerable.Range(0, n).Select(i =>
        {
            float x = (i % 50) + 1;                                   // X in [1,50]
            float signedResid = 0.5f * x * ((i % 2 == 0) ? 1 : -1);  // |Label - Score| = 0.5*X
            return new HeteroScored { X = x, Label = 0f, Score = signedResid };
        });

    // width = q * (max(σ_raw, 0) + β) per row, paired with the true |residual|.
    private List<(double width, double absResid)> PerRowWidths(
        NormalizedConformalResult result, IEnumerable<HeteroScored> eval, int pct = 90)
    {
        var rows = eval.ToList();
        var view = _mlContext.Data.LoadFromEnumerable(rows);
        var scored = result.AuxModel.Transform(view);
        var col = scored.Schema["Score"];
        double q = result.Metrics[$"norm_interval_q_{pct}"];
        double beta = result.Metrics["interval_beta"];
        var widths = new List<(double, double)>();
        using var cursor = scored.GetRowCursor(new[] { col });
        var getter = cursor.GetGetter<float>(col);
        int i = 0;
        float sigmaRaw = 0;
        while (cursor.MoveNext())
        {
            getter(ref sigmaRaw);
            double width = q * (Math.Max(sigmaRaw, 0.0) + beta);
            widths.Add((width, Math.Abs(rows[i].Label - rows[i].Score)));
            i++;
        }
        return widths;
    }

    [Fact]
    public void ComputeNormalizedConformal_HeteroscedasticData_WidthRanksLargeErrorRows()
    {
        // The defect: a constant-width band cannot rank the review-worthy (large-error) rows —
        // its recall equals random. The per-row band must rank them well above random.
        var data = _mlContext.Data.LoadFromEnumerable(HeteroData(200));

        var result = TrainingRunner.ComputeNormalizedConformal(_mlContext, data, "Label", new[] { "X" });

        Assert.NotNull(result);
        Assert.True(result!.Metrics.ContainsKey("norm_interval_q_90"));
        Assert.True(result.Metrics.ContainsKey("interval_beta"));

        var eval = PerRowWidths(result, HeteroData(200));
        int n = eval.Count, k = Math.Max(1, n / 10);
        var worst = eval.Select((e, i) => (e.absResid, i)).OrderByDescending(t => t.absResid)
            .Take(k).Select(t => t.i).ToHashSet();
        var widest = eval.Select((e, i) => (e.width, i)).OrderByDescending(t => t.width)
            .Take(k).Select(t => t.i).ToHashSet();
        double recall = widest.Count(worst.Contains) / (double)worst.Count;
        Assert.True(recall >= 0.5, $"per-row width recall {recall:F2} of large-error rows should beat random (~0.1)");
    }

    [Fact]
    public void ComputeNormalizedConformal_EmpiricalCoverage_MeetsTargetLevel()
    {
        // Normalized-conformal guarantee: fraction of rows with |resid| ≤ q·σ(x) must be ≥ the level.
        var data = _mlContext.Data.LoadFromEnumerable(HeteroData(200));

        var result = TrainingRunner.ComputeNormalizedConformal(_mlContext, data, "Label", new[] { "X" });

        Assert.NotNull(result);
        foreach (var pct in new[] { 80, 90 })
        {
            var eval = PerRowWidths(result!, HeteroData(200), pct);
            double coverage = eval.Count(e => e.absResid <= e.width + 1e-6) / (double)eval.Count;
            Assert.True(coverage >= pct / 100.0 - 0.05, $"coverage {coverage:F2} < {pct}% level");
        }
    }

    [Fact]
    public void ComputeNormalizedConformal_HomoscedasticData_WidthNearlyConstant()
    {
        // Backward-safe: when the error does not depend on the features, σ(x) degenerates toward a
        // constant and the per-row band collapses to (near) constant width.
        var homo = Enumerable.Range(0, 200).Select(i =>
            new HeteroScored { X = (i % 50) + 1, Label = 0f, Score = ((i % 2 == 0) ? 3f : -3f) }); // |resid|=3 always
        var data = _mlContext.Data.LoadFromEnumerable(homo);

        var result = TrainingRunner.ComputeNormalizedConformal(_mlContext, data, "Label", new[] { "X" });

        Assert.NotNull(result);
        var widths = PerRowWidths(result!, homo).Select(e => e.width).ToList();
        double mean = widths.Average();
        double spread = (widths.Max() - widths.Min()) / mean;
        Assert.True(spread < 0.20, $"homoscedastic width spread {spread:F2} should be small (near-constant)");
    }

    [Fact]
    public void ComputeNormalizedConformal_ThroughRealModelTransform_ProducesAuxModel()
    {
        // Mirrors the production path: a fitted regression model's Transform output (raw feature
        // columns + "Features" + "Score") is what RunRegressionAsync passes in. Guards the wiring
        // assumption that the raw numeric columns survive the transform for the σ-model to read.
        var rows = Enumerable.Range(0, 200).Select(i =>
        {
            float f1 = (i % 50) + 1;
            return new RealReg { F1 = f1, F2 = i % 7, MX = 2f * f1 + 0.5f * f1 * ((i % 2 == 0) ? 1 : -1) };
        }).ToList();
        var data = _mlContext.Data.LoadFromEnumerable(rows);
        var split = _mlContext.Data.TrainTestSplit(data, 0.3, seed: 1);
        var pipeline = _mlContext.Transforms.Concatenate("Features", "F1", "F2")
            .Append(_mlContext.Regression.Trainers.SingleThreadSdca(labelColumnName: "MX", featureColumnName: "Features"));
        var model = pipeline.Fit(split.TrainSet);
        var scored = model.Transform(split.TestSet);

        var result = TrainingRunner.ComputeNormalizedConformal(_mlContext, scored, "MX", new[] { "F1", "F2" });

        Assert.NotNull(result);
        Assert.True(result!.Metrics.ContainsKey("norm_interval_q_90"));
    }

    [Fact]
    public void ComputeNormalizedConformal_FeaturesWithAGapInEveryRow_FitsTheBandOnEveryRow()
    {
        // The features the σ-model reads are not always the main model's own filled-in ones (a blend leaves the columns as
        // they were read). The forest leaves out a row with a missing feature, so with a gap in every row it had no row
        // to fit and the run failed; with a gap in some rows it was fitted on the others only.
        static IEnumerable<GappedScored> Rows(int n) => Enumerable.Range(0, n).Select(i =>
        {
            float x = (i % 50) + 1;
            return new GappedScored
            {
                A = i % 2 == 0 ? x : float.NaN,
                B = i % 2 == 0 ? float.NaN : x,
                Empty = float.NaN,   // a column with no value at all has no mean to fill its gaps with
                Label = 0f,
                Score = 0.5f * x * (i % 4 < 2 ? 1 : -1),
            };
        });
        var data = _mlContext.Data.LoadFromEnumerable(Rows(400));

        var result = TrainingRunner.ComputeNormalizedConformal(_mlContext, data, "Label", new[] { "A", "B", "Empty" });

        Assert.NotNull(result);
        Assert.True(result!.Metrics.ContainsKey("norm_interval_q_90"));
        var sigma = result.AuxModel.Transform(_mlContext.Data.LoadFromEnumerable(Rows(400))).GetColumn<float>("Score").ToArray();
        Assert.Equal(400, sigma.Length);
        Assert.All(sigma, value => Assert.True(float.IsFinite(value)));
        // The band still follows the error: the rows with the largest features get a wider one than the rows with the smallest.
        var rows = Rows(400).ToArray();
        double Mean(Func<float, bool> of) => rows.Select((row, i) => (X: float.IsNaN(row.A) ? row.B : row.A, Sigma: sigma[i])).Where(r => of(r.X)).Average(r => r.Sigma);
        Assert.True(Mean(x => x > 40) > 2 * Mean(x => x <= 10), $"σ {Mean(x => x > 40):F2} against {Mean(x => x <= 10):F2}");
    }

    [Fact]
    public void ComputeNormalizedConformal_MissingScoreOrNoNumericFeature_ReturnsNull()
    {
        // Graceful: no Score column, or no usable numeric feature → null (caller uses constant-width).
        var noScore = _mlContext.Data.LoadFromEnumerable(new[] { new NumericData { Feature1 = 1f, Label = true } });
        Assert.Null(TrainingRunner.ComputeNormalizedConformal(_mlContext, noScore, "Label", new[] { "Feature1" }));

        var noFeature = _mlContext.Data.LoadFromEnumerable(HeteroData(50));
        Assert.Null(TrainingRunner.ComputeNormalizedConformal(_mlContext, noFeature, "Label", new[] { "Nonexistent" }));
    }

    #endregion

    #region Test Data Classes

    private class RegressionScored
    {
        public float Label { get; set; }
        public float Score { get; set; }
    }

    private class HeteroScored
    {
        public float X { get; set; }
        public float Label { get; set; }
        public float Score { get; set; }
    }

    private class GappedScored
    {
        public float A { get; set; }
        public float B { get; set; }
        public float Empty { get; set; }
        public float Label { get; set; }
        public float Score { get; set; }
    }

    private class RealReg
    {
        public float F1 { get; set; }
        public float F2 { get; set; }
        public float MX { get; set; }
    }

    private class TextBinaryData
    {
        public string Content { get; set; } = "";
        public bool Label { get; set; }
    }

    private class NumericData
    {
        public float Feature1 { get; set; }
        public float Feature2 { get; set; }
        public bool Label { get; set; }
    }

    private class MixedData
    {
        public string Description { get; set; } = "";
        public float Price { get; set; }
        public bool Label { get; set; }
    }

    private class MultiTextData
    {
        public string Title { get; set; } = "";
        public string Body { get; set; } = "";
        public bool Label { get; set; }
    }

    #endregion
}
