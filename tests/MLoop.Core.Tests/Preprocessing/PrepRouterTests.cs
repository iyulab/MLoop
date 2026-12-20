using Microsoft.ML;
using MLoop.Core.Preprocessing;
using MLoop.Core.Training;

namespace MLoop.Core.Tests.Preprocessing;

public class PrepRouterTests
{
    [Fact]
    public void Route_keeps_statistical_in_csv_with_warning_when_prefeaturizer_unsupported()
    {
        // clustering/anomaly Execute sites ignore config.PreFeaturizer; routing a normalize
        // there must NOT silently drop it — it stays a CSV step (applied) + leakage warning.
        Assert.False(TrainingRunner.SupportsPreFeaturizer("clustering"));

        var ctx = new MLContext(seed: 42);
        var steps = new List<PrepStep>
        {
            new() { Type = "normalize", Method = "min-max", Columns = new() { "age" } },
        };

        var result = new PrepRouter().Route(ctx, steps, supportsPreFeaturizer: false);

        Assert.Null(result.PreFeaturizer);                                   // not routed to preFeaturizer
        Assert.Empty(result.PreFeaturizerColumns);
        Assert.Contains(result.CsvSteps, s => s.Type == "normalize");        // applied in CSV stage instead
        Assert.Single(result.Warnings);                                      // leakage warning emitted

        // Task-aware message: must NOT tell user to "replace normalize with normalize"
        var warning = result.Warnings[0];
        Assert.DoesNotContain("Where possible use", warning);                 // no self-contradictory advice
        Assert.Contains("for this task", warning);                           // explains WHY (task limitation)
        Assert.Contains("leak", warning);                                    // still warns about leakage
    }

    [Fact]
    public void Route_unsupported_task_median_step_still_uses_original_leakage_warning()
    {
        // median/rolling/resample steps on non-supporting tasks should still use
        // the original LeakageWarning message (advice to switch to normalize/fill-mean is still valid).
        var ctx = new MLContext(seed: 42);
        var steps = new List<PrepStep>
        {
            new() { Type = "fill-missing", Method = "median", Columns = new() { "age" } },
        };

        var result = new PrepRouter().Route(ctx, steps, supportsPreFeaturizer: false);

        Assert.Single(result.Warnings);
        var warning = result.Warnings[0];
        // Original LeakageWarning carries the advice to switch — still correct for median
        Assert.Contains("Where possible use", warning);
        Assert.Contains("leak", warning);
    }

    [Fact]
    public void Route_sends_statistical_to_prefeaturizer_when_supported()
    {
        Assert.True(TrainingRunner.SupportsPreFeaturizer("binary-classification"));

        var ctx = new MLContext(seed: 42);
        var steps = new List<PrepStep>
        {
            new() { Type = "normalize", Method = "min-max", Columns = new() { "age" } },
        };

        var result = new PrepRouter().Route(ctx, steps, supportsPreFeaturizer: true);

        Assert.NotNull(result.PreFeaturizer);                                // unchanged behavior
        Assert.DoesNotContain(result.CsvSteps, s => s.Type == "normalize");
        Assert.Empty(result.Warnings);
    }

    [Fact]
    public void Route_splits_statistical_into_prefeaturizer_and_keeps_rest_in_csv()
    {
        var ctx = new MLContext(seed: 42);
        var steps = new List<PrepStep>
        {
            new() { Type = "normalize", Method = "min-max", Columns = new() { "age" } }, // preFeaturizer
            new() { Type = "remove-columns", Columns = new() { "id" } },                 // csv
            new() { Type = "fill-missing", Method = "median", Columns = new() { "x" } }   // csv + warn
        };

        var result = new PrepRouter().Route(ctx, steps);

        Assert.NotNull(result.PreFeaturizer);                       // normalize → preFeaturizer
        Assert.Equal(2, result.CsvSteps.Count);                    // remove-columns + median fill
        Assert.DoesNotContain(result.CsvSteps, s => s.Type == "normalize");
        Assert.Single(result.Warnings);                            // median fill 누수 경고
    }

    [Theory]
    [InlineData("filter-rows", false)]
    [InlineData("add-column", false)]
    [InlineData("rename-columns", false)]
    [InlineData("remove-columns", false)]
    [InlineData("fill-missing", false)]
    [InlineData("drop-duplicates", true)]
    [InlineData("other-column", true)]
    public void A_statistical_step_whose_column_a_later_step_reads_stays_before_it(string later, bool fitted)
    {
        PrepStep reader = later switch
        {
            "add-column" => new() { Type = later, Column = "copy", Expression = "copy:age" },
            "rename-columns" => new() { Type = later, Mapping = new() { ["age"] = "years" } },
            "drop-duplicates" => new() { Type = later, KeyColumns = ["age"] },
            "other-column" => new() { Type = "remove-columns", Columns = ["id"] },
            "fill-missing" => new() { Type = later, Method = "constant", Value = "0", Columns = ["age"] },
            _ => new() { Type = later, Column = "age", Operator = "gt", Value = "0" },
        };
        List<PrepStep> steps = [new() { Type = "normalize", Columns = ["age"] }, reader];

        var result = new PrepRouter().Route(new MLContext(seed: 42), steps);

        Assert.Equal(fitted ? [reader] : steps, result.CsvSteps);
        Assert.Equal(fitted, result.PreFeaturizer is not null);
        Assert.Equal(fitted ? 0 : 1, result.Warnings.Count);
        // Declared after it, the step is fitted inside training again - the step that removes or renames its column aside.
        Assert.NotNull(new PrepRouter().Route(new MLContext(seed: 42), [reader, steps[0]]).PreFeaturizer);
    }

    [Fact]
    public void A_statistical_step_stays_before_another_that_stays_in_the_file()
    {
        List<PrepStep> steps =
        [
            new() { Type = "fill-missing", Method = "mean", Columns = ["x"] },
            new() { Type = "normalize", Columns = ["x", "z"] },
            new() { Type = "add-column", Column = "copy", Expression = "copy:z" },
            new() { Type = "normalize", Columns = ["w"] },
        ];

        var result = new PrepRouter().Route(new MLContext(seed: 42), steps);

        Assert.Equal(steps[..3], result.CsvSteps);
        Assert.Equal(["w"], result.PreFeaturizerColumns);
    }

    [Fact]
    public void Route_returns_null_prefeaturizer_when_no_statistical_steps()
    {
        var ctx = new MLContext(seed: 42);
        var steps = new List<PrepStep> { new() { Type = "remove-columns", Columns = new() { "id" } } };
        var result = new PrepRouter().Route(ctx, steps);
        Assert.Null(result.PreFeaturizer);
        Assert.Single(result.CsvSteps);
        Assert.Empty(result.Warnings);
    }

    [Theory]
    [InlineData("forecasting", true)]
    [InlineData("time-series-anomaly", true)]
    [InlineData("time_series_anomaly", true)]   // underscore form (init/yaml variants) normalizes too
    [InlineData("FORECASTING", true)]           // case-insensitive
    [InlineData("regression", false)]
    [InlineData("anomaly-detection", false)]    // tabular anomaly is NOT time-series (random split applies)
    [InlineData("binary-classification", false)]
    [InlineData("", false)]
    [InlineData(null, false)]
    public void IsTimeSeriesTask_classifies_only_temporal_tasks(string? task, bool expected)
    {
        // These tasks ignore config.TestSplit (full-series feed + internal horizon holdout); the
        // classification must match the isTimeSeriesTask branch in TrainingRunner.RunAsync exactly.
        Assert.Equal(expected, TrainingRunner.IsTimeSeriesTask(task));
    }

    [Theory]
    // Unsupervised tasks are label-optional (CsvDataLoader loads a dummy label when absent).
    [InlineData("anomaly-detection", false)]
    [InlineData("clustering", false)]
    [InlineData("time-series-anomaly", false)]
    [InlineData("time_series_anomaly", false)]   // underscore variant normalizes (was the TrainCommand drift)
    [InlineData("CLUSTERING", false)]            // case-insensitive
    // Supervised tasks require a label.
    [InlineData("regression", true)]
    [InlineData("binary-classification", true)]
    [InlineData("multiclass-classification", true)]
    [InlineData("forecasting", true)]            // forecasting's label IS the series value — required
    [InlineData("ranking", true)]
    [InlineData("recommendation", true)]
    [InlineData("unknown-task", true)]           // conservative default
    [InlineData("", true)]
    [InlineData(null, true)]
    public void RequiresLabel_only_unsupervised_tasks_are_label_optional(string? task, bool expected)
    {
        // Single source consumed by ConfigMerger / InitCommand / TrainCommand / ValidateCommand —
        // previously three inline HashSets that drifted (TrainCommand omitted time-series-anomaly,
        // validate had no concept and errored "Label required" on a valid unsupervised project).
        Assert.Equal(expected, TrainingRunner.RequiresLabel(task));
    }

    private static MLoop.Core.Models.InputSchemaInfo SchemaReading(params string[] byName) => new()
    {
        CapturedAt = DateTime.UtcNow,
        Columns = [.. new[] { "age", "income" }.Select(c => new MLoop.Core.Models.ColumnSchema
        {
            Name = c, DataType = "Numeric", Purpose = "Feature", ReadByName = byName.Contains(c),
        })],
    };

    [Fact]
    public void ForScoring_leaves_out_a_statistical_step_the_model_fitted_itself()
    {
        var steps = new List<PrepStep>
        {
            new() { Type = "normalize", Method = "min-max", Columns = new() { "age" } },
            new() { Type = "remove-columns", Columns = new() { "note" } },
        };

        var forScoring = PrepRouter.ForScoring(steps, SchemaReading("age"));

        Assert.Equal(["remove-columns"], forScoring.Select(s => s.Type));
    }

    [Fact]
    public void ForScoring_applies_a_statistical_step_the_model_did_not_fit_as_training_applied_it()
    {
        // clustering bakes it into its training file; a model without such a record is read the same way
        var steps = new List<PrepStep> { new() { Type = "normalize", Method = "min-max", Columns = new() { "age" } } };

        Assert.Single(PrepRouter.ForScoring(steps, SchemaReading()));
        Assert.Single(PrepRouter.ForScoring(steps, null));
    }
}
