using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.Detection;
using MLoop.Core.Training;

namespace MLoop.Tests.Diagnostics;

public class ErrorSuggestionsTests
{
    [Fact]
    public void GetSuggestions_FileNotFound_SuggestsCheckPath()
    {
        var ex = new FileNotFoundException("Could not find file 'test.csv'");
        var suggestions = ErrorSuggestions.GetSuggestions(ex);

        Assert.NotEmpty(suggestions);
        Assert.Contains(suggestions, s => s.Contains("file path"));
    }

    public static TheoryData<Exception> FaultsThatNameTheirFile => new()
    {
        new MLoop.Core.Storage.DamagedRecordException("models/default/staging/exp-001/config.json"),
        new MLoop.Core.Storage.UnreadableStateFileException("mloop.yaml.state", "not JSON", "Restore it."),
        new MLoop.Core.Models.ChangedModelException("The production model changed after its promotion (integrity: refuse_changed_model in mloop.yaml)."),
    };

    [Theory]
    [MemberData(nameof(FaultsThatNameTheirFile), DisableDiscoveryEnumeration = true)]
    public void GetSuggestions_AFaultThatSaysItsWayBack_GetsNoGuess(Exception fault)
        => Assert.Empty(ErrorSuggestions.GetSuggestions(new InvalidOperationException(fault.Message, fault), "evaluation"));

    [Fact]
    public void GetSuggestions_AFullDisk_IsTheOneThingSaid()
    {
        var full = new IOException("No space left on device : '/p/models/default/config.json'");
        foreach (var ex in new Exception[] { full, new InvalidOperationException("Training failed: " + full.Message, new AggregateException(full)) })
            Assert.Contains("free space", Assert.Single(ErrorSuggestions.GetSuggestions(ex, "training")), StringComparison.Ordinal);

        Assert.DoesNotContain(ErrorSuggestions.GetSuggestions(new IOException("The file is being used by another process")), s => s.Contains("free space"));
    }

    [Fact]
    public void GetSuggestions_AFailedDownloadIsNotAMissingModel()
    {
        // "download" contains "load", and a weights URL contains "models/" — together they read as a
        // model that failed to load, and the reader was sent to list, train and promote.
        var ex = new InvalidOperationException(
            "ML.NET could not download the pretrained weights this task trains from: "
            + "curl -L -o w.tsm https://aka.ms/mlnet-resources/models/w.tsm");

        Assert.DoesNotContain(ErrorSuggestions.GetSuggestions(ex, "training"), s => s.Contains("mloop promote"));
    }

    [Fact]
    public void GetSuggestions_UnavailableWeightsAnswerWithTheirRemedyNotTheGenericTrainingAdvice()
    {
        var weights = new MLoop.Core.DeepLearning.PretrainedWeightsUnavailableException(
            "ML.NET could not download the pretrained weights …", new InvalidOperationException("abandoned mutex"));
        var ex = new InvalidOperationException($"Training failed for experiment default/exp-006: {weights.Message}", weights);

        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");

        Assert.Contains(suggestions, s => s.Contains("Fetch the file"));
        Assert.DoesNotContain(suggestions, s => s.Contains("--time 30"));
    }

    [Theory]
    [InlineData("object-detection")]
    [InlineData("time-series-anomaly")]
    public void GetSuggestions_GenericTrainingAdvice_DoesNotOfferATimeLimitTheFitIgnores(string task)
    {
        var suggestions = ErrorSuggestions.GetSuggestions(new InvalidOperationException("something unexpected"), "training", task);

        Assert.DoesNotContain(suggestions, s => s.Contains("--time", StringComparison.Ordinal));
    }

    [Fact]
    public void GetSuggestions_GenericTrainingAdvice_DoesNotProfileAnImageDirectory()
    {
        var suggestions = ErrorSuggestions.GetSuggestions(new InvalidOperationException("something unexpected"), "training", "object-detection");

        Assert.DoesNotContain(suggestions, s => s.Contains("analyze profile", StringComparison.Ordinal));
    }

    [Fact]
    public void GetSuggestions_GenericTrainingAdvice_StillOffersBothToATabularSearch()
    {
        var suggestions = ErrorSuggestions.GetSuggestions(new InvalidOperationException("something unexpected"), "training", "regression");

        Assert.Contains(suggestions, s => s.Contains("--time", StringComparison.Ordinal));
        Assert.Contains(suggestions, s => s.Contains("analyze profile", StringComparison.Ordinal));
    }

    [Fact]
    public void GetSuggestions_AModelThatFailedToLoadStillPointsAtTheModels()
    {
        var ex = new InvalidOperationException("Failed to load model from models/default/production/model.zip");

        Assert.Contains(ErrorSuggestions.GetSuggestions(ex), s => s.Contains("mloop list"));
    }

    [Fact]
    public void GetSuggestions_FileNotFoundInTraining_SuggestsDataFile()
    {
        var ex = new FileNotFoundException("File not found");
        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");

        Assert.Contains(suggestions, s => s.Contains("datasets/train.csv"));
    }

    [Fact]
    public void GetSuggestions_SchemaError_SuggestsColumnCheck()
    {
        var ex = new Exception("Schema mismatch: column 'price' not found");
        var suggestions = ErrorSuggestions.GetSuggestions(ex);

        Assert.Contains(suggestions, s => s.Contains("columns"));
    }

    [Fact]
    public void GetSuggestions_LabelNotFound_SuggestsLabelUpdate()
    {
        var ex = new Exception("Label column not found in data");
        var suggestions = ErrorSuggestions.GetSuggestions(ex);

        Assert.Contains(suggestions, s => s.Contains("label"));
    }

    [Fact]
    public void GetSuggestions_PromoteContext_SuggestsList()
    {
        var ex = new FileNotFoundException("Experiment not found: default/exp-999");
        var suggestions = ErrorSuggestions.GetSuggestions(ex, "promote");

        Assert.Contains(suggestions, s => s.Contains("mloop list"));
    }

    [Fact]
    public void GetSuggestions_PreprocessingContext_SuggestsDryRun()
    {
        var ex = new InvalidOperationException("Unknown prep step type");
        var suggestions = ErrorSuggestions.GetSuggestions(ex, "preprocessing");

        Assert.Contains(suggestions, s => s.Contains("dry-run"));
    }

    [Fact]
    public void GetSuggestions_ConfigError_SuggestsYamlCheck()
    {
        var ex = new Exception("Invalid mloop.yaml configuration");
        var suggestions = ErrorSuggestions.GetSuggestions(ex);

        Assert.Contains(suggestions, s => s.Contains("yaml") || s.Contains("YAML"));
    }

    [Fact]
    public void GetSuggestions_UnknownError_ReturnsFallback()
    {
        var ex = new Exception("Something completely unexpected happened");
        var suggestions = ErrorSuggestions.GetSuggestions(ex);

        Assert.NotEmpty(suggestions);
        Assert.Contains(suggestions, s => s.Contains("github.com") || s.Contains("Review"));
    }

    [Fact]
    public void GetSuggestions_EvaluateContext_SuggestsModelCheck()
    {
        var ex = new Exception("Something went wrong during evaluation");
        var suggestions = ErrorSuggestions.GetSuggestions(ex, "evaluate");

        Assert.Contains(suggestions, s => s.Contains("mloop list"));
    }

    [Fact]
    public void GetSuggestions_ServeContext_SuggestsPort()
    {
        var ex = new Exception("Address already in use");
        var suggestions = ErrorSuggestions.GetSuggestions(ex, "serve");

        Assert.Contains(suggestions, s => s.Contains("port"));
    }

    [Fact]
    public void GetSuggestions_UpdateContext_SuggestsManualDownload()
    {
        var ex = new Exception("Failed to download latest release");
        var suggestions = ErrorSuggestions.GetSuggestions(ex, "update");

        Assert.Contains(suggestions, s => s.Contains("github.com") || s.Contains("releases") || s.Contains("internet"));
    }

    [Fact]
    public void GetSuggestions_InitContext_DirectoryExists()
    {
        var ex = new Exception("Directory already exists: my-project");
        var suggestions = ErrorSuggestions.GetSuggestions(ex, "init");

        Assert.Contains(suggestions, s => s.Contains("project name") || s.Contains("directory"));
    }

    [Fact]
    public void GetSuggestions_FeatureVectorMismatch_SuggestsSchemaMismatch()
    {
        var ex = new InvalidOperationException(
            "Feature vector dimension mismatch during evaluation. " +
            "The test data's columns don't match the schema the model was trained on " +
            "(a feature column may be missing, renamed, or have a different type).");
        var suggestions = ErrorSuggestions.GetSuggestions(ex, "evaluate");

        // The accurate root cause is a column-structure mismatch, not value-distribution drift:
        // the saved model embeds its fitted featurizers, so dimensions are fixed at training time.
        Assert.Contains(suggestions, s => s.Contains("columns") || s.Contains("schema"));
        Assert.Contains(suggestions, s => s.Contains("type"));
    }

    [Fact]
    public void AddsInformation_OuterAlreadyCarriesInner_IsSuppressed()
    {
        // The wrapping convention "{context}: {inner.Message}" — TrainingEngine's
        // "Training failed for experiment default/exp-001: {inner}" — makes the Inner line a verbatim
        // repeat. With a multi-line diagnosis (class distribution + remediation options) that doubled
        // the whole block on stderr.
        var inner = "Only 1 class has enough samples to train on: 'P' (1 sample)\n  Options: retrain with more rows";
        var outer = $"Training failed for experiment default/exp-001: {inner}";

        Assert.False(ErrorSuggestions.AddsInformation(outer, inner));
    }

    [Fact]
    public void AddsInformation_InnerCarriesNewDetail_IsShown()
    {
        Assert.True(ErrorSuggestions.AddsInformation(
            "Training failed for experiment default/exp-001.",
            "The process cannot access the file because it is being used by another process."));
    }

    [Theory]
    [InlineData("")]
    [InlineData("   ")]
    public void AddsInformation_EmptyInner_IsSuppressed(string inner)
    {
        Assert.False(ErrorSuggestions.AddsInformation("Something failed.", inner));
    }

    // --- Resource / no-trial failures (OOM diagnostic contract) ---
    //
    // TrainingEngine rethrows as "Training failed for experiment {id}: {inner.Message}", so every
    // suggestion rule sees the *wrapper*. Anything keyed on the exception type therefore has to walk
    // the inner chain — otherwise the rule silently never fires in production.

    private static Exception AsTrainingEngineWraps(Exception inner) =>
        new InvalidOperationException($"Training failed for experiment default/exp-001: {inner.Message}", inner);

    [Fact]
    public void GetSuggestions_NoSuccessfulTrial_DoesNotAdviseShrinkingTheTimeBudget()
    {
        // The failure IS "the budget bought no finished trial". The generic training fallback used to
        // answer it with "try --time 30" — advice that makes the very failure it is answering worse.
        var ex = AsTrainingEngineWraps(new NoSuccessfulTrialException(900, null));

        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");

        Assert.DoesNotContain(suggestions, s => s.Contains("--time 30"));
        Assert.DoesNotContain(suggestions, s => s.Contains("smaller time limit"));
    }

    [Fact]
    public void GetSuggestions_RawMlNetTimeout_IsRecognisedByTypeNotWording()
    {
        // The shape actually observed downstream, before TrainingRunner translates it: ML.NET's own
        // message, which contains neither "timeout" nor "memory", so every message-keyed rule misses it
        // and the generic training fallback answers with "--time 30". Keyed on the type, it can't miss.
        var ex = AsTrainingEngineWraps(new TimeoutException(
            "Training time finished without completing a successful trial. " +
            "Either no trial completed or the metric for all completed trials are NaN or Infinity"));

        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");

        Assert.DoesNotContain(suggestions, s => s.Contains("--time 30"));
        Assert.DoesNotContain(suggestions, s => s.Contains("smaller time limit"));
        Assert.Contains(suggestions, s => s.Contains("--max-rows") || s.Contains("mloop sample"));
    }

    [Fact]
    public void GetSuggestions_NoSuccessfulTrial_OffersBothCauses()
    {
        var ex = AsTrainingEngineWraps(new NoSuccessfulTrialException(900, null));

        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");

        // Cause A: budget too small → give more time.
        Assert.Contains(suggestions, s => s.Contains("--time"));
        // Cause B: trials dying on resources → give them less work.
        Assert.Contains(suggestions, s => s.Contains("--max-rows") || s.Contains("mloop sample"));
    }

    private static NoSuccessfulTrialException EveryTrainerRetired()
    {
        MLoop.Search.TrialResult Failed(string trainer, string error) => new() { Trainer = trainer, Error = error };
        var search = new MLoop.Search.SearchFailedException(
            [Failed("A", "no native library"), Failed("B", "column unreadable")], "every trainer failed", allTrainersRetired: true);
        return new NoSuccessfulTrialException(900, search);
    }

    [Fact]
    public void NoSuccessfulTrial_WhenEveryTrainerWasRetired_SaysSoAndNamesTheFailures()
    {
        var ex = EveryTrainerRetired();

        Assert.True(ex.AllTrainersFailed);
        Assert.Contains("stopped early", ex.Message);
        Assert.Contains("A: no native library", ex.Message);
        Assert.Contains("B: column unreadable", ex.Message);
        Assert.DoesNotContain("budget was too small", ex.Message);
        Assert.False(new NoSuccessfulTrialException(900, null).AllTrainersFailed);
        Assert.False(new NoSuccessfulTrialException(900, null).MetricUndefined);
    }

    /// <summary>Trials that finished without a score ran out of neither time nor memory, whichever way the search ended.</summary>
    [Theory]
    [InlineData(true, "stopped early")]
    [InlineData(false, "ended with its time budget (900s)")]
    public void NoSuccessfulTrial_WhenTheMetricIsUndefined_DoesNotAdviseMoreTime(bool retired, string how)
    {
        var search = new MLoop.Search.SearchFailedException(
            [new() { Trainer = "A", Metrics = new Dictionary<string, double> { ["r_squared"] = double.NaN } }], "no score", retired);
        var ex = new NoSuccessfulTrialException(900, search);

        Assert.True(ex.MetricUndefined);
        Assert.Contains(how, ex.Message, StringComparison.Ordinal);
        Assert.Contains("metric could be computed", ex.Message, StringComparison.Ordinal);
        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");
        Assert.Contains(suggestions, s => s.Contains("more time will not change it", StringComparison.Ordinal));
        Assert.DoesNotContain(suggestions, s => s.Contains("--time", StringComparison.Ordinal) || s.Contains("each trainer's own error", StringComparison.Ordinal));
    }

    // Four trainers that fail on the same label read the same sentence four times; the cause is one, and said once with who it hit.
    [Fact]
    public void NoSuccessfulTrial_WhenEveryTrainerFailedWithTheSameError_SaysItOnceAndNamesTheTrainers()
    {
        MLoop.Search.TrialResult Failed(string trainer, string error) => new() { Trainer = trainer, Error = error };
        const string error = "Schema mismatch for label column 'y': expected Boolean, got Single";
        var search = new MLoop.Search.SearchFailedException(
            [Failed("FastTree", error), Failed("FastTree", error), Failed("FastForest", error), Failed("Lbfgs", error), Failed("Sdca", error)],
            "every trainer failed", allTrainersRetired: true);

        var ex = new NoSuccessfulTrialException(60, search);

        Assert.Single(System.Text.RegularExpressions.Regex.Matches(ex.Message, System.Text.RegularExpressions.Regex.Escape(error)));
        Assert.Contains("same error", ex.Message);
        foreach (var trainer in new[] { "FastTree", "FastForest", "Lbfgs", "Sdca" })
            Assert.Contains(trainer, ex.Message);
        Assert.Contains("stopped early", ex.Message);
    }

    [Fact]
    public void GetSuggestions_NoSuccessfulTrial_WhenEveryTrainerWasRetired_DoesNotAskForMoreTime()
    {
        var suggestions = ErrorSuggestions.GetSuggestions(AsTrainingEngineWraps(EveryTrainerRetired()), "training");

        Assert.DoesNotContain(suggestions, s => s.Contains("--time"));
        Assert.Contains(suggestions, s => s.Contains("a longer budget will not change it"));
        Assert.Contains(suggestions, s => s.Contains("mloop info"));
    }

    [Fact]
    public void GetSuggestions_NoSuccessfulTrial_DoesNotRepeatTheSameRemedyTwice()
    {
        // Caught end-to-end: the no-trial message names memory as a candidate cause, which then matched
        // the memory rule's substring test — printing "--max-rows" and "drop columns" twice each, in
        // slightly different words. Two rules agreeing is not two pieces of advice.
        var ex = AsTrainingEngineWraps(new NoSuccessfulTrialException(900, null));

        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");

        Assert.Single(suggestions, s => s.Contains("--max-rows"));
        Assert.Single(suggestions, s => s.Contains("olumns"));
    }

    [Fact]
    public void GetSuggestions_WrappedOutOfMemory_SuggestsResourceRemedies()
    {
        // AutoML surfaces OOM through an AggregateException, which TrainingRunner unwraps; the CLI then
        // wraps it again. The memory rule existed all along but only matched a *bare* OutOfMemoryException.
        var ex = AsTrainingEngineWraps(new OutOfMemoryException("Insufficient memory to continue."));

        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");

        Assert.Contains(suggestions, s => s.Contains("--max-rows") || s.Contains("mloop sample"));
    }

    [Theory]
    [InlineData("bad allocation")]
    [InlineData("std::bad_alloc")]
    public void GetSuggestions_NativeAllocationFailure_SuggestsResourceRemedies(string nativeText)
    {
        // Native trainers (LightGBM) report exhaustion in their own words; when that text does reach a
        // managed message, it means the same thing as OutOfMemoryException.
        var ex = new InvalidOperationException($"LightGBM training failed: {nativeText}");

        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");

        Assert.Contains(suggestions, s => s.Contains("--max-rows") || s.Contains("mloop sample"));
    }

    [Fact]
    public void A_missing_label_column_is_not_taken_for_a_missing_model()
    {
        // The label check names the model it was reading for; that made the model rule fire and
        // send the reader to experiments when the problem is a column.
        var ex = new ArgumentException(
            "Label column 'Label' not found in data for model 'default'.\nAvailable columns: a, b", "labelColumn");

        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");

        Assert.Contains(suggestions, s => s.Contains("label:"));
        Assert.DoesNotContain(suggestions, s => s.Contains("mloop promote") || s.Contains("mloop list"));
    }

    // A framework failing on its own graph during training is a runtime matter, not a missing model: "train a model
    // first" after a failed training sent the reader the wrong way.
    [Fact]
    public void AFrameworkFailingToLoadItsGraph_PointsAtTheRuntime_NotAtMissingModels()
    {
        var ex = new InvalidOperationException("Training failed for experiment default/exp-001: Tensorflow exception triggered while loading model.");

        var suggestions = ErrorSuggestions.GetSuggestions(ex, "training");

        Assert.Contains(suggestions, s => s.Contains("mloop runtime list"));
        Assert.DoesNotContain(suggestions, s => s.Contains("Train a model first"));
        Assert.DoesNotContain(suggestions, s => s.Contains("mloop promote"));
    }

    [Fact]
    public void GetSuggestions_UnreadableLabelValues_AreAnsweredWithTheValues_NotWithColumnNameAdvice()
    {
        // The message names a label and a column, and says "missing" — each a keyword that sends the reader to the label's name.
        var ex = new UnreadableLabelException(
            "Label column 'y' holds values that are not read as numbers: 121 of the 11,500 label values in the file are numbers written for people; each loads as a missing label.");

        var suggestions = ErrorSuggestions.GetSuggestions(ex, "evaluation");

        Assert.Contains(suggestions, s => s.Contains("plain numbers", StringComparison.Ordinal));
        Assert.DoesNotContain(suggestions, s => s.Contains("label column name matches", StringComparison.Ordinal));
        Assert.DoesNotContain(suggestions, s => s.Contains("mloop train --label", StringComparison.Ordinal));
    }

    [Fact]
    public void GetSuggestions_NoLabelInAnyRow_IsNotAdviceAboutHowToWriteNumbers()
    {
        var suggestions = ErrorSuggestions.GetSuggestions(new MissingLabelsException("No row has a value in the label column 'kind'."), "evaluation");

        Assert.Contains("mloop predict", Assert.Single(suggestions), StringComparison.Ordinal);
    }

    [Fact]
    public void GetSuggestions_AGapInATimeSeries_IsNotAdviceAboutColumnNames()
    {
        // The message names the series, the rows and the fill (`--columns value`). The keyword rule that reads "column" answered with
        // "Verify the data file has the expected columns" and "Check if the label column name matches" - neither is wrong in this file.
        var cause = new SeriesGapException(
            "The series 'value' has 1 missing value (data row 60). A time-series model reads every point in order. Fill the gaps first - for example `mloop prep plan --set fill-missing:forward --columns value` - or fill them in the file.");
        var wrapped = new InvalidOperationException($"Training failed for experiment default/exp-001: {cause.Message}", cause);

        var suggestions = ErrorSuggestions.GetSuggestions(wrapped, "training", "time-series-anomaly");

        Assert.Empty(suggestions);
    }

    [Fact]
    public void GetSuggestions_TheTimeSeriesLibraryMissing_IsNotAdviceAboutTheData()
    {
        // The message names the missing library and the way out. The keyword rules read "column" and "data" in text around it and
        // sent the reader to check the data quality of a file that was fine - a missing OS library is not the file's fault.
        var cause = new PlatformNotSupportedException(TimeSeriesNativeSupport.UnavailableMessage);
        var wrapped = new InvalidOperationException($"Training failed for experiment default/exp-001: {cause.Message}", cause);

        var suggestions = ErrorSuggestions.GetSuggestions(wrapped, "training", "forecasting");

        var only = Assert.Single(suggestions);
        Assert.Contains("mloop detect <data-file>", only, StringComparison.Ordinal);
    }

    [Fact]
    public void GetSuggestions_AnotherFailureOfATimeSeriesTrainingKeepsItsOwnAdvice()
    {
        // The rule is for the one message, not for every forecasting run that fails.
        var ex = new InvalidOperationException("Training failed for experiment default/exp-001: the file has no column named 'value'");

        Assert.Contains(ErrorSuggestions.GetSuggestions(ex, "training", "forecasting"),
            s => s.Contains("columns", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void TheMachineError_KeepsANameInBrackets_AsThePersonsLineDoes()
    {
        var previous = Console.Out;
        var stdout = new StringWriter();
        Console.SetOut(stdout);
        try
        {
            using (new JsonOutputScope())
                ErrorSuggestions.DisplayError(new InvalidOperationException("Row 3 has no text in [Text].", new FormatException("column [Other] too")), "predict");
        }
        finally
        {
            Console.SetOut(previous);
        }

        var error = System.Text.Json.JsonDocument.Parse(stdout.ToString()).RootElement.GetProperty("error").GetString();
        Assert.Contains("no text in [Text].", error, StringComparison.Ordinal);
        Assert.Contains("column [Other] too", error, StringComparison.Ordinal);
        Assert.DoesNotContain("[cyan]", error, StringComparison.Ordinal);
    }

    [Fact]
    public void Rows_without_any_input_get_no_advice_about_column_names() =>
        Assert.Empty(ErrorSuggestions.GetSuggestions(new MLoop.Core.Prediction.EmptyInputRowException(
            "Row 3 has no value in the model's input columns [Text], so there is nothing to answer from."), "prediction"));
}
