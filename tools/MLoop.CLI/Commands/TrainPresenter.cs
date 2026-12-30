using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.DataQuality;
using MLoop.Core.Diagnostics;
using MLoop.Core.Evaluation;
using MLoop.Core.ImageAnomaly;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// Handles display/presentation logic for train command output.
/// Extracted from TrainCommand to reduce file size and improve separation of concerns.
/// </summary>
internal static class TrainPresenter
{
    /// <summary>
    /// Displays a summary of the training data (row count, column count, file size). Rows and
    /// columns are counted in <paramref name="dataFile"/>, the table training reads; the size is
    /// that of <paramref name="sourceFile"/>, the file the user named, when it differs.
    /// </summary>
    public static void DisplayDataSummary(string dataFile, string labelColumn, string? sourceFile = null)
    {
        try
        {
            using var reader = new StreamReader(dataFile);
            var header = reader.ReadLine();
            if (string.IsNullOrEmpty(header)) return;

            var columns = CsvFieldParser.ParseFields(header).Length;
            var rowCount = 0;
            string? line;
            while ((line = reader.ReadLine()) != null)
            {
                if (TableRows.IsRow(line, columns))
                    rowCount++;
            }

            AnsiConsole.WriteLine();
            AnsiConsole.Write(new Rule("[blue]Data Summary[/]").LeftJustified());
            AnsiConsole.WriteLine();

            var table = new Table()
                .BorderColor(Color.Grey)
                .AddColumn("Property")
                .AddColumn("Value");

            table.AddRow("Rows", $"[cyan]{rowCount:N0}[/]");
            table.AddRow("Columns", $"[cyan]{columns}[/]");
            // Every column but the label: the columns the exclusion rules and `type: ignore` take out come later, in
            // their own warnings, so this is the candidates and not what the model will read.
            table.AddRow("Candidate features", $"[cyan]{columns - 1}[/]");
            table.AddRow("Label", $"[cyan]{Markup.Escape(labelColumn)}[/]");

            // Check file size
            var fileSize = TabularDataFile.SizeOf(sourceFile ?? dataFile);
            var sizeStr = fileSize switch
            {
                < 1024 => $"{fileSize} B",
                < 1024 * 1024 => $"{fileSize / 1024.0:F1} KB",
                _ => $"{fileSize / (1024.0 * 1024.0):F1} MB"
            };
            table.AddRow("File Size", $"[grey]{sizeStr}[/]");

            AnsiConsole.Write(table);
            AnsiConsole.WriteLine();
        }
        catch (Exception)
        {
            // Non-critical — skip data summary on error
        }
    }

    /// <summary>
    /// Displays the training configuration before training starts.
    /// </summary>
    public static void DisplayTrainingConfig(
        string dataFile, string modelName, ModelDefinition definition, string? testDataFile = null, bool useAutoTime = false,
        string? sourceFile = null, string? balance = null)
    {
        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule("[blue]Training Configuration[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var table = new Table()
            .BorderColor(Color.Grey)
            .AddColumn("Setting")
            .AddColumn("Value");

        table.AddRow("Model", $"[cyan]{modelName}[/]");
        table.AddRow("Task", definition.Task);
        table.AddRow("Data File", Markup.Escape(Path.GetFileName(sourceFile ?? dataFile)));
        // A task that learns without labels has none to show — an image-anomaly run once read «Label Column  Label», the
        // name a folder of classes would get, for a folder of normal pictures.
        table.AddRow("Label Column", string.IsNullOrEmpty(definition.Label) && !TrainingRunner.RequiresLabel(definition.Task)
            ? $"none — {Markup.Escape(definition.Task)} learns without one"
            : Markup.Escape(definition.Label));
        table.AddRow("Time Limit", TrainingRunner.TimeBudgetUnused(definition.Task) is { } unused
            ? $"not used — {unused}"
            : useAutoTime
            ? "[cyan]auto[/] (estimated from data size)"
            : $"{definition.Training?.TimeLimitSeconds ?? ConfigDefaults.DefaultTimeLimitSeconds}s");
        if (definition.Training?.MaxTrials is { } maxTrials)
            table.AddRow("Max Trials", maxTrials.ToString(System.Globalization.CultureInfo.InvariantCulture));
        if (definition.Training?.Trainers is { Count: > 0 } trainers)
            table.AddRow("Trainers", Markup.Escape(string.Join(", ", trainers)));
        if (definition.Training?.Epochs is { } epochs)
            table.AddRow("Epochs", epochs.ToString(System.Globalization.CultureInfo.InvariantCulture));
        if (definition.AnomalyThreshold is { } anomalyThreshold)
            table.AddRow("Anomaly Threshold", anomalyThreshold.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture));
        var metric = definition.Training?.Metric ?? ConfigDefaults.DefaultMetric;
        table.AddRow("Metric", !TrainingRunner.RequiresLabel(definition.Task)
                && string.Equals(metric, ConfigDefaults.DefaultMetric, StringComparison.OrdinalIgnoreCase)
                && TaskMetadata.PrimaryMetric(definition.Task) is null
            ? "none — nothing is searched for"
            : Markup.Escape(metric));

        if (TaskTypes.Canonical(definition.Task) == "image-anomaly")
        {
            // The trainer holds a fixed share of the pictures out of the bank, whatever `test_split` says.
            var share = (ImageAnomalyTrainer.HeldOutShare * 100).ToString("0", System.Globalization.CultureInfo.InvariantCulture);
            table.AddRow("Test Split", $"{share}% of the pictures, held out of the bank and scored against it (none under {ImageAnomalyTrainer.MinImagesToHoldOut} pictures)");
        }
        else if (TrainingRunner.IsTimeSeriesTask(definition.Task))
        {
            // A random split would break time order, so a series is never split (see IsTimeSeriesTask).
            table.AddRow("Test Split", "not used — a series keeps its time order");
        }
        else if (testDataFile != null)
        {
            table.AddRow("Test Split", $"Pre-split ([cyan]{Path.GetFileName(testDataFile)}[/])");
        }
        else
        {
            table.AddRow("Test Split", $"{(definition.Training?.TestSplit ?? ConfigDefaults.DefaultTestSplit) * 100:F0}%");
        }

        if (ClassBalance.Requested(balance))
            table.AddRow("Balance", $"{Markup.Escape(balance!)} — oversamples the smaller classes in the training split");

        if (definition.Columns is { Count: > 0 })
        {
            var overrideSummary = string.Join(", ",
                definition.Columns.Select(c => $"{c.Key}→{c.Value.Type}"));
            table.AddRow("Column Overrides", $"[yellow]{Markup.Escape(overrideSummary)}[/]");
        }

        // As it is written: which columns it comes to is read from the file, and the run says what matches none.
        var (keep, drop) = (definition.Features?.Keep ?? [], definition.Features?.Drop ?? []);
        if (keep.Count + drop.Count > 0)
        {
            table.AddRow("Features", $"[yellow]{Markup.Escape((keep.Count > 0 ? $"only {string.Join(", ", keep)}" : "all")
                + (drop.Count > 0 ? $" but {string.Join(", ", drop)}" : ""))}[/]");
        }

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();
    }

    /// <summary>
    /// The trainer as a one-line summary: the trainer itself, not the whole pipeline AutoML
    /// assembled, plus whatever qualifies it (hyperparameters, a fallback reason).
    /// </summary>
    /// <remarks>
    /// A full pipeline name is one unbreakable 68-character token
    /// (<c>ReplaceMissingValues=&gt;FeaturizeText=&gt;Concatenate=&gt;LightGbmRegression</c>), and
    /// <c>"&gt; Best Trainer: "</c> plus that exceeds the 80 columns Spectre assumes when stdout is
    /// redirected. It wrapped, leaving the label alone on its line — which reads as a missing value,
    /// and was reported as one by a downstream consumer. Shortening is not a workaround for the
    /// wrap: a summary line should say which trainer won, and the assembled pipeline is still
    /// carried in full by <c>--json</c>, <c>metadata.json</c> and <c>mloop list</c>.
    /// </remarks>
    private static string SummarizeTrainer(TrainerDescriptor trainer) =>
        (trainer with { Name = TrainingProgressTracker.ShortTrainerName(trainer.Name) }).Display;

    /// <summary>
    /// Displays training results including metrics table and next steps.
    /// </summary>
    /// <summary>
    /// What a user is told to do once training has finished.
    /// </summary>
    /// <remarks>
    /// These lines are printed before auto-promotion runs, which is why the promotion step has to be
    /// asked about rather than always offered: with promotion enabled — the default — the list told
    /// the reader to run <c>mloop promote exp-001</c> and the very next lines reported the model as
    /// already promoted. Read top to bottom, the command asked for something it had just done.
    /// </remarks>
    internal static string[] NextStepsAfterTraining(
        string modelName, string experimentId, bool promotionFollows, string? records = null, string? taskType = null)
    {
        // Prediction data is read as the training data was: a record path that found the training rows
        // finds the prediction rows too, and a JSON file is refused without it — and a model trained on
        // a folder of images is asked about a folder of images.
        var predict = DataLoaderFactory.IsDirectoryBased(taskType)
            ? $"mloop predict <image-folder> --name {modelName}"
            : records is null
                ? $"mloop predict data.csv --name {modelName}"
                : $"mloop predict data.json --records {records} --name {modelName}";
        string[] always = [$"mloop list --name {modelName}", predict];
        return promotionFollows ? always : [.. always, $"mloop promote {experimentId} --name {modelName}"];
    }

    /// <summary>
    /// What the better of the answers that read no feature scores on the same held-out rows, beside the table: what the model's own number is
    /// read against. Null when none was scored by a metric the run reports an answer's score by.
    /// </summary>
    internal static string? BaselineLine(IReadOnlyList<ConstantAnswer>? baseline, string? metric)
    {
        // A ranking metric (auc) has no score for an answer that does not rank: its accuracy is said instead.
        var by = new[] { metric, "accuracy", "micro_accuracy" }.FirstOrDefault(m => ConstantAnswers.Best(baseline, m) is not null);
        return ConstantAnswers.Best(baseline, by) is not { } best ? null
            : $"Answering every row with {best.Answer.Described}: {by!.Replace("_", " ").ToUpperInvariant()} {MetricSanitizer.Display(by, best.Score)}";
    }

    /// <summary>
    /// The score the search validated the model at on the training rows, with its standard error, beside the held-out table:
    /// the table is one split, and on a small one it can sit far from this. The same sentence, in the same units, as the report's row.
    /// </summary>
    internal static string ValidatedLine(ValidatedScore validated, long? testRows)
    {
        var name = validated.Metric.Replace("_", " ").ToUpperInvariant();
        var spread = validated.Folds > 1
            ? $"standard error over {validated.Folds.ToString(System.Globalization.CultureInfo.InvariantCulture)} folds"
            : "spread of the validation slices";
        var held = testRows is { } rows
            ? $" The test table above is one split of {rows.ToString("N0", System.Globalization.CultureInfo.InvariantCulture)} rows; a split this size moves with the rows it draws."
            : "";
        return $"Validated on the training rows: {name} {MetricSanitizer.Display(validated.Metric, validated.Value)} ± "
            + $"{validated.StandardError.ToString("G3", System.Globalization.CultureInfo.InvariantCulture)} ({spread}).{held}";
    }

    /// <param name="promotionFollows">
    /// Whether this command is about to promote the experiment itself. The next steps are printed
    /// before the promotion runs, so with this false the reader is told to run a command that the
    /// very next lines report as already done.
    /// </param>
    /// <param name="records">The <c>--records</c> path the training data was read with, if any.</param>
    /// <param name="taskType">The task trained, which decides what prediction data looks like.</param>
    public static void DisplayResults(
        TrainingResult result, string modelName, bool promotionFollows = false, string? records = null, string? taskType = null,
        string? weightColumn = null)
    {
        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule("[green]Training Complete![/]").LeftJustified());
        AnsiConsole.WriteLine();

        AnsiConsole.MarkupLine($"[green]>[/] Model: [cyan]{modelName}[/]");
        AnsiConsole.MarkupLine($"[green]>[/] Experiment ID: [blue]{result.ExperimentId}[/]");
        AnsiConsole.MarkupLine($"[green]>[/] Best Trainer: [yellow]{Markup.Escape(SummarizeTrainer(result.Trainer))}[/]");
        AnsiConsole.MarkupLine($"[green]>[/] Training Time: [cyan]{result.TrainingTimeSeconds:F2}s[/]");
        AnsiConsole.WriteLine();

        // Metrics table
        var metricsTable = new Table()
            .BorderColor(Color.Grey)
            .AddColumn("Metric")
            .AddColumn("Value");

        foreach (var (metricName, metricValue) in MetricDisplayOrder.Of(result.Metrics, result.RankingMetric ?? TaskMetadata.PrimaryMetric(taskType)))
        {
            var formattedValue = MetricSanitizer.Display(metricName, metricValue);
            var color = MetricSanitizer.IsUndefinedSentinel(metricName, metricValue) ? "red" :
                       metricValue >= 0.9 ? "green" :
                       metricValue >= 0.8 ? "yellow" :
                       metricValue >= 0.7 ? "orange1" : "red";

            metricsTable.AddRow(
                metricName.Replace("_", " ").ToUpperInvariant(),
                $"[{color}]{formattedValue}[/]");
        }

        AnsiConsole.Write(metricsTable);
        if (result.Validated is { } validated)
            AnsiConsole.MarkupLineInterpolated($"[grey]{ValidatedLine(validated, result.TestRows)}[/]");
        if (BaselineLine(result.Baseline, result.RankingMetric ?? TaskMetadata.PrimaryMetric(taskType)) is { } baseline)
            AnsiConsole.MarkupLineInterpolated($"[grey]{baseline}[/]");
        if (result.Refit is { } refit)
            AnsiConsole.MarkupLineInterpolated($"[grey]{refit.Note()}[/]");
        if (!string.IsNullOrEmpty(weightColumn))
            AnsiConsole.MarkupLineInterpolated($"[grey]Each test row counts by its {weightColumn}.[/]");
        if (result.PresentRule is { } presentRule)
            AnsiConsole.MarkupLineInterpolated($"{presentRule.Describe()}.");
        AnsiConsole.WriteLine();

        ValueLine.Write("[grey]Model saved to:[/] ", WhereItLandedInTheProject(result.ModelPath));
        if (result.ReportPath is not null)
            ValueLine.Write("[grey]Report:[/]         ", WhereItLandedInTheProject(result.ReportPath));
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("[yellow]Next steps:[/]");
        foreach (var step in NextStepsAfterTraining(modelName, result.ExperimentId, promotionFollows, records, taskType))
        {
            AnsiConsole.MarkupLine($"  {step}");
        }
        AnsiConsole.WriteLine();
    }

    /// <summary>
    /// Displays performance diagnostics warnings and suggestions.
    /// </summary>
    /// <summary>
    /// The saved model's path as it reads from inside the project.
    /// </summary>
    /// <remarks>
    /// The absolute path is long enough that a redirected stdout (80 columns) folds it mid-token,
    /// splitting <c>model.zip</c> across two lines — a path a user copies out and finds broken, the
    /// same way an over-long summary value once read as missing. From the <c>models</c> directory
    /// down is the part that identifies the artifact, it is what every command that takes an
    /// experiment already speaks in, and it fits. A path that does not run through this project's
    /// layout is left whole rather than guessed at.
    /// </remarks>
    internal static string WhereItLandedInTheProject(string modelPath)
    {
        var marker = Path.DirectorySeparatorChar + ExperimentLayout.ModelsDirectory + Path.DirectorySeparatorChar;
        var at = modelPath.LastIndexOf(marker, StringComparison.OrdinalIgnoreCase);
        return at < 0 ? modelPath : modelPath[(at + 1)..];
    }

    public static void DisplayDiagnostics(PerformanceDiagnosticResult diagnosticResult)
    {
        if (!diagnosticResult.NeedsAttention) return;

        // A result nothing grades (answer overlap, a detector's mAP, a bank of normal images) is stated; a warning sign on it, whatever
        // the score, said that something was wrong and not what.
        if (diagnosticResult.OverallAssessment == PerformanceLevel.Unknown && diagnosticResult.Warnings.Count == 0)
        {
            AnsiConsole.WriteLine();
            AnsiConsole.MarkupLine($"[grey]{Markup.Escape(diagnosticResult.Summary)}[/]");
            AnsiConsole.WriteLine();
        }
        else
        {
            AnsiConsole.WriteLine();
            AnsiConsole.Write(new Rule("[yellow]Performance Diagnostics[/]").LeftJustified());
            AnsiConsole.WriteLine();

            var levelColor = diagnosticResult.OverallAssessment switch
            {
                PerformanceLevel.Poor => "red",
                PerformanceLevel.Low => "yellow",
                _ => "orange1"
            };

            AnsiConsole.MarkupLine($"[{levelColor}]{Emoji.Known.Warning} {diagnosticResult.Summary}[/]");
            AnsiConsole.WriteLine();
        }

        if (diagnosticResult.Warnings.Count > 0)
        {
            AnsiConsole.MarkupLine("[yellow]Warnings:[/]");
            foreach (var warning in diagnosticResult.Warnings)
            {
                AnsiConsole.MarkupLine($"  [yellow]{Emoji.Known.SmallBlueDiamond}[/] {warning}");
            }
            AnsiConsole.WriteLine();
        }

        if (diagnosticResult.Suggestions.Count > 0)
        {
            AnsiConsole.MarkupLine("[blue]Suggestions to improve performance:[/]");
            foreach (var suggestion in diagnosticResult.Suggestions)
            {
                AnsiConsole.MarkupLine($"  [grey]{Emoji.Known.SmallBlueDiamond}[/] {suggestion}");
            }
            AnsiConsole.WriteLine();
        }
    }

    /// <summary>
    /// Displays comparison table between new and production model metrics.
    /// </summary>
    public static void DisplayProductionComparison(
        TrainingResult result,
        ModelInfo production,
        string? evaluateOnTheSameRows = null)
    {
        AnsiConsole.Write(new Rule("[blue]Production Comparison[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var compTable = new Table()
            .BorderColor(Color.Grey)
            .AddColumn("Metric")
            .AddColumn(new TableColumn($"[grey]Production ({production.ExperimentId})[/]").RightAligned())
            .AddColumn(new TableColumn($"[cyan]New ({result.ExperimentId})[/]").RightAligned())
            .AddColumn(new TableColumn("Delta").RightAligned());

        foreach (var (metricName, newValue) in MetricDisplayOrder.Of(result.Metrics, result.RankingMetric))
        {
            var prodValue = production.Metrics!.TryGetValue(metricName, out var pv) ? pv : (double?)null;
            var prodStr = prodValue.HasValue ? $"{prodValue.Value:F4}" : "[grey]-[/]";
            var newStr = $"{newValue:F4}";

            string deltaStr;
            if (prodValue.HasValue)
            {
                var delta = newValue - prodValue.Value;
                var sign = delta >= 0 ? "+" : "";
                var color = delta > 0 ? "green" : delta < 0 ? "red" : "grey";
                deltaStr = $"[{color}]{sign}{delta:F4}[/]";
            }
            else
            {
                deltaStr = "[grey]-[/]";
            }

            compTable.AddRow(
                metricName.Replace("_", " ").ToUpperInvariant(),
                prodStr, newStr, deltaStr);
        }

        AnsiConsole.Write(compTable);
        // The two columns are not one measurement: each model was scored on the rows held out of its own training run.
        // After the data has moved, the older model's figure is of rows that no longer look like what it is asked.
        AnsiConsole.MarkupLine("[grey]Each model's scores are on its own held-out rows — the two columns are not the same rows.[/]");
        if (evaluateOnTheSameRows is not null)
        {
            AnsiConsole.MarkupLine("[grey]To compare the two on the same rows:[/]");
            ValueLine.Write("  ", evaluateOnTheSameRows);
        }
        AnsiConsole.WriteLine();
    }

    /// <summary>
    /// The <c>mloop evaluate</c> line that scores the new experiment and production on one labeled file. With no test file
    /// in the project (<paramref name="hasTestFile"/> false) the file is a placeholder: evaluate has nothing to read by default.
    /// </summary>
    public static string EvaluateAgainstProductionLine(string experimentId, bool hasTestFile, string modelName)
    {
        var line = $"mloop evaluate {experimentId}{(hasTestFile ? "" : " <labeled-file>")} --against production";
        if (!string.Equals(modelName, MLoop.Core.Storage.ModelName.Default, StringComparison.Ordinal))
            line += $" --name {modelName}";
        return line;
    }

    /// <summary>
    /// Displays promotion result messages.
    /// </summary>
    public static void DisplayPromotionResult(
        bool promoted,
        string primaryMetric,
        TrainingResult result,
        ModelInfo? production,
        MetricFloor? floor,
        double? majorityClassRatio = null,
        string? gateRefusal = null,
        string? incomparable = null,
        string? policyRefusal = null,
        string? sameRows = null,
        string? recordedScores = null)
    {
        if (promoted)
        {
            AnsiConsole.MarkupLine("[green]Model promoted to production![/]");

            // The reason has to be true of the run that just happened. On a project's first
            // training there is no production model, so "better than current production" states a
            // comparison that was never made — and that is the very first thing a new user is told.
            // The comparison is available whenever it did happen, so it is shown rather than
            // asserted: both numbers travel, the way every other threshold message here reports.
            var previous = production?.Metrics is { } m && m.TryGetValue(primaryMetric, out var p)
                ? p
                : (double?)null;
            var current = result.Metrics != null
                && result.Metrics.TryGetValue(primaryMetric, out var c)
                ? c
                : (double?)null;

            if (production is null)
                AnsiConsole.WriteLine("   First model for this project — nothing to compare against yet");
            else if (sameRows is not null)
                AnsiConsole.WriteLine($"   {char.ToUpperInvariant(sameRows[0])}{sameRows[1..]}");
            else if (recordedScores is not null)
                AnsiConsole.WriteLine($"   {char.ToUpperInvariant(recordedScores[0])}{recordedScores[1..]}");
            else if (previous.HasValue && current.HasValue)
                AnsiConsole.WriteLine(
                    $"   Better {primaryMetric} than {production.ExperimentId}: "
                    + $"{previous.Value:F4} -> {current.Value:F4}");
            else
                AnsiConsole.WriteLine($"   Better {primaryMetric} than {production.ExperimentId}");
        }
        else
        {
            AnsiConsole.MarkupLine("[yellow]Model saved to staging[/]");

            // `<=`, as the gate applies it: a model sitting exactly on the floor is refused too.
            if (floor is { SetBy: null, Value: var minThreshold } && result.Metrics != null &&
                result.Metrics.TryGetValue(primaryMetric, out var metricValue) &&
                metricValue <= minThreshold)
            {
                // The quality gate blocking promotion is a warning-class fact: it goes through the
                // warning seam so a --json consumer receives it as an event instead of losing it
                // with the silenced narration.
                // Name the opponent the model lost to. "Near-random" was the only explanation on
                // offer, and on imbalanced data it is the wrong one — a model can sit far above
                // chance and still be beaten by answering with the most common class every time.
                var beatenBy = majorityClassRatio.HasValue && minThreshold >= majorityClassRatio.Value - 1e-9
                    ? $"always predicting the most common class scores {majorityClassRatio.Value:P1} here"
                    : "that floor is the accuracy of random guessing";
                WarningConsole.Warn(
                    $"Model {primaryMetric} ({metricValue:F4}) is below minimum threshold ({minThreshold:F4}) " +
                    $"— saved to staging, not promoted. The threshold is what a model that learned nothing would score: " +
                    $"{beatenBy}. Check data quality, feature relevance, and class balance.");
            }
            else if (floor is null && result.Metrics != null && MetricPolicy.NoBetterThanTheMean(primaryMetric, result.Metrics) is { } r2)
            {
                WarningConsole.Warn(
                    $"Model r_squared ({r2:F4}) is at or below 0 — no better than answering every row with the mean of " +
                    $"the label — saved to staging, not promoted. {primaryMetric} has no floor of its own; R² is the baseline " +
                    "it is held to. Check data quality and whether the features carry the signal.");
            }
            else if (gateRefusal is not null)
            {
                // Refused for a reason the two messages above do not cover — a model that answers one
                // class scores well on its own metric. Said here, or the staging line has no reason.
                WarningConsole.Warn(
                    $"Not promoted: {gateRefusal}. Saved to staging; `mloop promote {result.ExperimentId} --force` " +
                    $"promotes it anyway.");
            }
            else if (policyRefusal is not null)
            {
                // The project's own rules (mloop.yaml `gate:`) held it back, judged on their evaluation set.
                WarningConsole.Warn(
                    $"Not promoted — the gate policy refuses it: {policyRefusal}. Saved to staging; " +
                    $"`mloop promote {result.ExperimentId} --force` promotes it anyway.");
            }
            else if (sameRows is not null)
            {
                AnsiConsole.WriteLine($"   {char.ToUpperInvariant(sameRows[0])}{sameRows[1..]}");
                AnsiConsole.WriteLine($"   Production is unchanged; mloop promote {result.ExperimentId} puts this one in anyway.");
            }
            else if (incomparable is not null && production is not null)
            {
                // Weighted against unweighted (or two different weights), or groups held out whole against rows: no "better" was decided.
                WarningConsole.Warn(
                    $"Not compared with production: {incomparable}. Saved to staging and production is " +
                    $"unchanged. Score both on one evaluation set neither was trained on (mloop evaluate {result.ExperimentId} <file> --against {production.ExperimentId}) " +
                    $"and promote the one you want: mloop promote {result.ExperimentId}");
            }
            else if (production is not null && (result.Metrics is null || !result.Metrics.ContainsKey(primaryMetric)))
            {
                var what = primaryMetric == MetricNames.Auto
                    ? "this task has no primary metric"
                    : $"it reports no {primaryMetric}";
                WarningConsole.Warn(
                    $"Nothing to compare this model with {production.ExperimentId} on — {what} — so it was saved to " +
                    $"staging and production is unchanged. Promote it explicitly if it is the one you want: " +
                    $"mloop promote {result.ExperimentId}");
            }
            else if (production?.Metrics != null && result.Metrics != null && production.Metrics.ContainsKey(primaryMetric))
            {
                var prodValue = production.Metrics[primaryMetric];
                var newValue = result.Metrics.TryGetValue(primaryMetric, out var v) ? v : double.NaN;
                if (Math.Abs(prodValue - newValue) < 1e-10)
                {
                    AnsiConsole.WriteLine($"   Performance converged — same {primaryMetric} as production model");
                    AnsiConsole.MarkupLine("[grey]   Tip: Additional training time may not improve this dataset further.[/]");
                }
                else
                {
                    AnsiConsole.WriteLine($"   Current production model has better {primaryMetric}");
                }
            }
        }

        AnsiConsole.WriteLine();
    }

    /// <summary>
    /// Displays unused data file warnings.
    /// </summary>
    public static void DisplayUnusedDataWarning(UnusedDataScanResult scanResult)
    {
        if (!scanResult.HasUnusedFiles) return;

        AnsiConsole.Write(new Rule("[grey]Data Directory Summary[/]").LeftJustified());
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine($"[grey]{scanResult.Summary}[/]");

        foreach (var warning in scanResult.Warnings.Take(3))
        {
            AnsiConsole.MarkupLine($"[yellow]  {Emoji.Known.Warning} {warning}[/]");
        }

        foreach (var suggestion in scanResult.Suggestions.Take(2))
        {
            AnsiConsole.MarkupLine($"[grey]  {Emoji.Known.LightBulb} {suggestion}[/]");
        }

        if (scanResult.UnusedFiles.Count <= 5)
        {
            AnsiConsole.MarkupLine("[grey]  Unused files:[/]");
            foreach (var file in scanResult.UnusedFiles)
            {
                AnsiConsole.MarkupLineInterpolated($"[grey]    {Emoji.Known.SmallBlueDiamond} {file.DisplayName} ({file.SizeFormatted})[/]");
            }
        }
        else
        {
            var remaining = scanResult.UnusedFiles.Count - 3;
            AnsiConsole.MarkupLine("[grey]  Unused files:[/]");
            foreach (var file in scanResult.UnusedFiles.Take(3))
            {
                AnsiConsole.MarkupLineInterpolated($"[grey]    {Emoji.Known.SmallBlueDiamond} {file.DisplayName} ({file.SizeFormatted})[/]");
            }
            AnsiConsole.MarkupLine($"[grey]    ... and {remaining} more[/]");
        }
        AnsiConsole.WriteLine();
    }

    /// <summary>
    /// Displays class distribution analysis results for classification tasks.
    /// </summary>
    public static void DisplayClassDistribution(ClassDistributionResult distributionResult)
    {
        if (distributionResult.Error != null) return;

        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule("[blue]Class Distribution[/]").LeftJustified());
        AnsiConsole.WriteLine();
        AnsiConsole.WriteLine(distributionResult.DistributionVisualization);
        AnsiConsole.WriteLine();

        if (distributionResult.NeedsAttention)
        {
            AnsiConsole.MarkupLine($"[yellow]{Emoji.Known.Warning} {distributionResult.Summary}[/]");

            foreach (var warning in distributionResult.Warnings)
            {
                AnsiConsole.MarkupLine($"[yellow]  {Emoji.Known.SmallBlueDiamond} {warning}[/]");
            }

            if (distributionResult.Suggestions.Count > 0)
            {
                AnsiConsole.MarkupLine("[grey]Suggestions:[/]");
                foreach (var suggestion in distributionResult.Suggestions)
                {
                    AnsiConsole.MarkupLine($"[grey]  {Emoji.Known.SmallBlueDiamond} {suggestion}[/]");
                }
            }
            AnsiConsole.WriteLine();
        }
        else
        {
            AnsiConsole.MarkupLine($"[green]{Emoji.Known.CheckMark}[/] {distributionResult.Summary}");
            AnsiConsole.WriteLine();
        }
    }

    /// <summary>
    /// Displays data quality issues grouped by severity.
    /// </summary>
    public static void DisplayDataQualityIssues(List<DataQualityIssue> issues)
    {
        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule("[blue]Data Quality Analysis[/]").LeftJustified());
        AnsiConsole.WriteLine();

        if (issues.Count == 0)
        {
            AnsiConsole.MarkupLine($"[green]{Emoji.Known.CheckMark}[/] No data quality issues detected!");
            AnsiConsole.WriteLine();
            return;
        }

        var criticalIssues = issues.Where(i => i.Severity == IssueSeverity.Critical).ToList();
        var highIssues = issues.Where(i => i.Severity == IssueSeverity.High).ToList();
        var mediumIssues = issues.Where(i => i.Severity == IssueSeverity.Medium).ToList();
        var lowIssues = issues.Where(i => i.Severity == IssueSeverity.Low).ToList();

        if (criticalIssues.Count > 0)
        {
            AnsiConsole.MarkupLine("[red]CRITICAL Issues:[/]");
            foreach (var issue in criticalIssues)
            {
                AnsiConsole.MarkupLine($"  [red]{Emoji.Known.SmallBlueDiamond}[/] {issue.Description}");
                if (!string.IsNullOrEmpty(issue.SuggestedFix))
                {
                    AnsiConsole.MarkupLine($"    [grey]Fix: {issue.SuggestedFix.Replace("\n", "\n    ")}[/]");
                }
            }
            AnsiConsole.WriteLine();
        }

        if (highIssues.Count > 0)
        {
            AnsiConsole.MarkupLine("[yellow]HIGH Priority Issues:[/]");
            foreach (var issue in highIssues)
            {
                AnsiConsole.MarkupLine($"  [yellow]{Emoji.Known.SmallBlueDiamond}[/] {issue.Description}");
                if (!string.IsNullOrEmpty(issue.SuggestedFix))
                {
                    AnsiConsole.MarkupLine($"    [grey]Fix: {issue.SuggestedFix.Replace("\n", "\n    ")}[/]");
                }
            }
            AnsiConsole.WriteLine();
        }

        if (mediumIssues.Count > 0)
        {
            AnsiConsole.MarkupLine("[blue]MEDIUM Priority Issues:[/]");
            foreach (var issue in mediumIssues)
            {
                AnsiConsole.MarkupLine($"  [blue]{Emoji.Known.SmallBlueDiamond}[/] {issue.Description}");
            }
            AnsiConsole.WriteLine();
        }

        if (lowIssues.Count > 0)
        {
            AnsiConsole.MarkupLine("[grey]LOW Priority Issues: {0}[/]", lowIssues.Count);
            AnsiConsole.WriteLine();
        }
    }

    /// <summary>
    /// Displays the auto-time static estimate summary.
    /// </summary>
    public static void DisplayAutoTimeEstimate(
        int staticEstimate, int rows, int columns, string task, int classCount)
    {
        AnsiConsole.MarkupLine(
            $"[cyan]⏱ Auto-time:[/] {staticEstimate}s estimated " +
            $"({rows:N0} rows × {columns} cols, {task}" +
            (classCount > 0 ? $", {classCount} classes" : "") + ")");
        AnsiConsole.MarkupLine("  [dim]Tip: Override with --time <seconds>[/]");
    }

    /// <summary>
    /// Displays probe and main training phase results.
    /// </summary>
    public static void DisplayProbeResult(int probeTime, double bestMetric, int trials, int finalTime)
    {
        AnsiConsole.MarkupLine(
            $"  Phase 1: Quick probe ({probeTime}s) → {bestMetric:F4}, {trials} trials");
        AnsiConsole.MarkupLine(
            $"  Phase 2: Main training ({finalTime}s)");
    }

    /// <summary>
    /// Displays message when probe phase converged early.
    /// </summary>
    public static void DisplayProbeConverged(int probeTime, double bestMetric)
    {
        AnsiConsole.MarkupLine(
            $"  [green]✓[/] Converged in probe phase ({probeTime}s, {bestMetric:F4}) — skipping main training");
    }
}
