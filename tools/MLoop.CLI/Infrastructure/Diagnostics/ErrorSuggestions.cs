using System.Reflection;
using System.Text.RegularExpressions;
using MLoop.Core.Data;
using MLoop.Core.Detection;
using MLoop.Core.Training;
using Spectre.Console;

namespace MLoop.CLI.Infrastructure.Diagnostics;

/// <summary>
/// Provides actionable error suggestions based on exception types and messages.
/// Helps users understand and resolve common issues quickly.
/// </summary>
public static partial class ErrorSuggestions
{
    /// <summary>
    /// Displays an error with actionable suggestions based on context.
    /// </summary>
    public static void DisplayError(Exception ex, string context = "")
    {
        // stderr, not stdout: every command's top-level catch funnels here before returning a
        // non-zero exit code, so this one routing decision is what makes "exit != 0 ⇒ stderr has a
        // cause" true CLI-wide. See ErrorConsole for the full rationale.
        var err = ErrorConsole.Out;
        var message = MLoop.Ops.ErrorText.Plain(ex.Message);
        var inner = ex.InnerException is null || MLoop.Ops.ErrorText.IsOwn(ex) ? null : MLoop.Ops.ErrorText.Plain(ex.InnerException.Message);

        err.Markup("[red]Error:[/] ");
        err.WriteLine(message);

        // Collected as we go and reported once at the end — the machine channel used to receive
        // only ex.Message, dropping the inner exception and the whole Suggestions block that
        // follows it on stderr. A --json consumer got the cause with none of what resolves it,
        // the exact defect class ErrorConsole.Error(cause, tip) exists to close, just at the
        // scale of every command's top-level catch rather than one call site.
        // Each part is markup, which the machine streams strip: an exception's text is escaped, or "[Text]" in it would be
        // taken for a tag and the error would lose the name of the column.
        var machineParts = new List<string> { Markup.Escape(message) };

        if (inner is not null && AddsInformation(message, inner))
        {
            err.MarkupLine($"[grey]  Inner: {Markup.Escape(inner)}[/]");
            machineParts.Add($"Inner: {Markup.Escape(inner)}");
        }

        // Get and display suggestions
        var suggestions = GetSuggestions(ex, context);
        if (suggestions.Count > 0)
        {
            err.WriteLine();
            err.MarkupLine("[yellow]Suggestions:[/]");
            foreach (var suggestion in suggestions)
            {
                err.MarkupLine($"  [blue]>[/] {suggestion}");
            }
            // Suggestion text carries markup (e.g. "[cyan]mloop info <data-file>[/]") for the terminal; each
            // machine stream strips it before reporting, same as every other markup-bearing string.
            machineParts.Add("Suggestions: " + string.Join("; ", suggestions));
        }

        FailureReport.Report(string.Join(" ", machineParts));

        // Always show version for diagnostics
        err.WriteLine();
        err.MarkupLine($"[grey]mloop v{MLoop.Ops.MLoopVersion.Current}[/]");
    }

    /// <summary>
    /// Whether the inner message is worth printing, i.e. the outer message does not already carry it.
    /// </summary>
    /// <remarks>
    /// Wrapping sites commonly build the outer message as "{context}: {inner.Message}" (see
    /// TrainingEngine's "Training failed for experiment {id}: …"). Each layer is reasonable alone, but
    /// together they print the same diagnosis twice — harmless when the message was one line, glaring
    /// once diagnostics grew to a class-distribution table plus remediation options. The display layer
    /// is the right place to resolve it: its job is to add information, and repeating text the reader
    /// has already seen adds none.
    /// </remarks>
    internal static bool AddsInformation(string outerMessage, string innerMessage)
    {
        var inner = innerMessage?.Trim();
        if (string.IsNullOrEmpty(inner)) return false;
        return !(outerMessage ?? string.Empty).Contains(inner, StringComparison.Ordinal);
    }

    /// <summary>
    /// Whether <typeparamref name="T"/> appears anywhere in the exception's inner chain.
    /// </summary>
    /// <remarks>
    /// Every rule here sees a *wrapped* exception: TrainingEngine rethrows as
    /// "Training failed for experiment {id}: {inner.Message}", and AutoML adds an
    /// <see cref="AggregateException"/> of its own. A plain <c>ex is T</c> test therefore reads the
    /// wrapper's type and silently never fires — the failure mode that kept the memory rule dark on
    /// every real training run.
    /// </remarks>
    private static T? FindInChain<T>(Exception ex) where T : Exception
    {
        for (Exception? current = ex; current is not null; current = current.InnerException)
        {
            if (current is T found) return found;
        }

        return null;
    }

    /// <summary>True when an exception in the chain carries this message (the time-series library's "cannot be loaded here").</summary>
    internal static bool InChainCarriesMessage(Exception ex, string message)
    {
        for (var current = ex; current is not null; current = current.InnerException!)
        {
            if (current.Message.Contains(message, StringComparison.Ordinal))
                return true;
            if (current.InnerException is null)
                break;
        }
        return false;
    }

    private static bool HasInChain<T>(Exception ex) where T : Exception => AnyInChain(ex, e => e is T);

    private static bool AnyInChain(Exception ex, Func<Exception, bool> matches)
    {
        for (Exception? current = ex; current is not null; current = current.InnerException)
        {
            if (matches(current)) return true;
            if (current is AggregateException aggregate
                && aggregate.Flatten().InnerExceptions.Any(inner => AnyInChain(inner, matches)))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Gets actionable suggestions for the given exception.
    /// </summary>
    /// <param name="task">The task being trained, when known — the generic training advice depends on it.</param>
    public static List<string> GetSuggestions(Exception ex, string context = "", string? task = null)
    {
        var suggestions = new List<string>();

        // No room on the disk: whatever the command was doing, nothing else in the message is the matter.
        if (AnyInChain(ex, e => e is IOException io && MLoop.Core.Storage.DiskFull.Is(io)))
        {
            suggestions.Add("The disk is full: free space on it, then run the command again");
            return suggestions;
        }
        // The values are named in the message; advice about column names (the keyword rules below) would point away from them.
        if (HasInChain<MissingLabelsException>(ex))
        {
            suggestions.Add("Answer rows without labels: [cyan]mloop predict <data-file>[/]");
            return suggestions;
        }
        if (HasInChain<UnreadableLabelException>(ex))
        {
            if (ex is not UnreadableLabelException { OfClass: true })
                suggestions.Add("Write the label column as plain numbers in the file you score (1234.5, a point for a decimal mark), or empty where unknown");
            suggestions.Add("See what MLoop reads from the file: [cyan]mloop info <data-file>[/]");
            return suggestions;
        }
        // A gap in a time series: the message names the series, the rows and the fill that mends it. It also carries the word
        // "column" (the fill's --columns option), which the keyword rules below answer with advice about column names.
        // The message is the whole answer, so there is nothing to add (the screen's "Diagnostic commands" already offers `mloop info`).
        if (HasInChain<SeriesGapException>(ex))
            return suggestions;
        // A configuration that cannot be read: the message has the line and what belongs there; the data is not the matter.
        if (HasInChain<MLoop.Ops.Configuration.UnreadableConfigException>(ex))
        {
            suggestions.Add("Check the file after the change: [cyan]mloop validate[/]");
            return suggestions;
        }
        // A damaged file or a changed model: the message names it and the way back; the words in it ("model", "config", "mloop.yaml") are no clue to anything else.
        if (HasInChain<MLoop.Core.Storage.DamagedRecordException>(ex) || HasInChain<MLoop.Core.Storage.UnreadableStateFileException>(ex)
            || HasInChain<MLoop.Core.Models.ChangedModelException>(ex))
            return suggestions;
        // Rows without any input: the same — the columns are there, and advice about their names would point away from the empty cells.
        if (HasInChain<MLoop.Core.Prediction.EmptyInputRowException>(ex) || HasInChain<MLoop.Core.Prediction.UnusableInputValueException>(ex))
            return suggestions;
        // The time-series native library is missing: the message already names it and the way out, and advice about the data
        // (the keyword rules below) would point away from the cause. The one thing worth adding is what does not need it.
        if (InChainCarriesMessage(ex, TimeSeriesNativeSupport.UnavailableLead))
        {
            suggestions.Add("To find anomalies in a series without that library and without training: [cyan]mloop detect <data-file>[/]");
            return suggestions;
        }
        var message = ex.Message.ToLowerInvariant();
        var typeName = ex.GetType().Name;

        // File and path errors
        if (ex is FileNotFoundException || message.Contains("file not found") || message.Contains("could not find file"))
        {
            suggestions.Add("Check if the file path is correct");
            suggestions.Add("Ensure the file exists and is not locked by another process");
            if (context == "training")
            {
                suggestions.Add("Create datasets/train.csv or specify a file: [cyan]mloop train <data-file>[/]");
            }
        }

        // Directory errors
        if (ex is DirectoryNotFoundException || message.Contains("directory not found"))
        {
            suggestions.Add("Verify the directory path exists");
            suggestions.Add("Create the directory structure if needed");
        }

        // Permission errors
        if (ex is UnauthorizedAccessException || message.Contains("access denied") || message.Contains("permission"))
        {
            suggestions.Add("Check file/folder permissions");
            suggestions.Add("Ensure no other application is using the file");
            suggestions.Add("Try running as administrator (Windows) or with sudo (Linux/Mac)");
        }

        // ML.NET specific errors
        if (message.Contains("feature vector dimension mismatch") || message.Contains("onehotencoding"))
        {
            suggestions.Add("Prediction/test data columns don't match the model's training schema");
            suggestions.Add("Check for missing, renamed, or extra feature columns versus the training data");
            suggestions.Add("Ensure each column's type matches training (e.g. numeric vs. text)");
            suggestions.Add("Try evaluating with a test split from the same dataset used for training");
        }
        else if (message.Contains("schema") || message.Contains("column"))
        {
            suggestions.Add("Verify the data file has the expected columns");
            suggestions.Add("Check if the label column name matches (case-sensitive)");
            suggestions.Add("Inspect the columns MLoop sees: [cyan]mloop info <data-file>[/]");
        }

        var labelNotFound = message.Contains("label") && (message.Contains("not found") || message.Contains("missing"));
        if (labelNotFound)
        {
            suggestions.Add("Update the label in mloop.yaml: [cyan]label: YourLabelColumnName[/]");
            suggestions.Add("Or specify via CLI: [cyan]mloop train --label YourLabelColumnName[/]");
        }

        if (message.Contains("task") && (message.Contains("invalid") || message.Contains("not supported")))
        {
            suggestions.Add("Valid tasks: [cyan]binary-classification[/], [cyan]multiclass-classification[/], [cyan]regression[/]");
            suggestions.Add("Update in mloop.yaml or use: [cyan]mloop train --task <task-type>[/]");
        }

        // No trial completed. Recognised by type, because the message that reaches here is ML.NET's
        // own ("Training time finished without completing a successful trial") — it contains neither
        // "timeout" nor "memory", so every message rule below misses it and the generic training
        // fallback used to answer with "try --time 30": shrink the budget that already bought nothing.
        // Both causes are named because MLoop cannot tell them apart here (see NoSuccessfulTrialException).
        var noTrial = FindInChain<NoSuccessfulTrialException>(ex);
        var noTrialCompleted = noTrial is not null
            || (context == "training" && HasInChain<TimeoutException>(ex));
        // A search that stopped because every trainer failed its first trials did not run out of time: more of it changes nothing.
        var allTrainersFailed = noTrial is { AllTrainersFailed: true };

        if (noTrial is { MetricUndefined: true })
        {
            suggestions.Add("The trials finished, but the metric has no value on the rows they were checked on — more time will not change it");
            suggestions.Add("Look at the label and the number of rows: [cyan]mloop info <data-file>[/]");
        }
        else if (noTrialCompleted && allTrainersFailed)
        {
            suggestions.Add("Every trainer failed its first trials, so the search stopped before the time budget ran out — a longer budget will not change it");
            suggestions.Add("Read the failures in the message: each trainer's own error is listed");
            suggestions.Add("Check the data the trainers read: [cyan]mloop info <data-file>[/]");
        }
        else if (noTrialCompleted)
        {
            suggestions.Add("No trial finished, so there is no model to report — either the time budget was too short, or every trial died before finishing");
            suggestions.Add("Give it more time: [cyan]mloop train --time <seconds>[/]");
            suggestions.Add("Or give each trial less work: [cyan]mloop train --max-rows <n>[/], or pre-sample with [cyan]mloop sample create[/]");
            suggestions.Add("Drop columns you don't need — feature width drives memory as much as row count");
            suggestions.Add("If the log showed native allocation warnings (e.g. [[LightGBM]] bad allocation), memory is the likely cause");
        }

        // Pretrained weights that could not be fetched: the message already carries the command that
        // fetches them, and the generic training fallback below ("a smaller time limit") does not apply
        // to a fixed-epoch deep-learning trainer that never started.
        if (HasInChain<MLoop.Core.DeepLearning.PretrainedWeightsUnavailableException>(ex))
            suggestions.Add("Fetch the file with the command above, then run the same [cyan]mloop train[/] again");

        // Memory and resource errors. The type test walks the inner chain: AutoML wraps OOM in an
        // AggregateException and the CLI wraps again ("Training failed for experiment {id}: …"), so a
        // bare `ex is OutOfMemoryException` never matched in production. Native trainers report the
        // same exhaustion in their own words ("bad allocation" / "bad_alloc") when it reaches a message.
        //
        // Skipped once the no-trial rule has spoken: that rule already offers the same remedies, and its
        // message names memory as a candidate cause — which would otherwise match the substring test
        // below and print each remedy twice, in slightly different words.
        if ((!noTrialCompleted || allTrainersFailed)
            && (HasInChain<OutOfMemoryException>(ex) || message.Contains("out of memory") || message.Contains("memory")
                || message.Contains("bad allocation") || message.Contains("bad_alloc")))
        {
            suggestions.Add("Reduce the data per run: [cyan]mloop train --max-rows <n>[/] or [cyan]mloop sample create[/]");
            suggestions.Add("Drop unneeded columns — wide feature vectors cost more memory than extra rows");
            suggestions.Add("Close other applications to free memory");
        }

        // Timeout errors
        if (message.Contains("timeout") || message.Contains("timed out"))
        {
            suggestions.Add("Increase the time limit: [cyan]--time <seconds>[/]");
            suggestions.Add("Try a smaller dataset for faster iteration");
        }

        // Data format errors
        if (message.Contains("csv") || message.Contains("parse") || message.Contains("format"))
        {
            suggestions.Add("Verify your CSV file is properly formatted");
            suggestions.Add("Check for special characters or encoding issues (use UTF-8)");
            suggestions.Add("Ensure consistent column separators (comma)");
        }

        // Model errors. A missing label column names the model it was looking for ("… not found in
        // data for model 'default'"), which is not a missing model — those suggestions would send the
        // reader after experiments when the problem is a column.
        // "load" as a word start: "download" is not a model failing to load, and a weights URL under
        // ".../models/" otherwise completed the match.
        // A deep-learning framework failing on its own graph ("Tensorflow exception triggered while loading model") is
        // not a missing MLoop model either: after a failed training, "train a model first" and "promote" sent the reader
        // the wrong way. The runtime is where to look.
        var frameworkFailure = message.Contains("tensorflow") || message.Contains("torch");
        if (frameworkFailure)
        {
            suggestions.Add("Check the deep-learning runtime is installed for this platform: [cyan]mloop runtime list[/]");
            suggestions.Add("Reinstall it if it is: [cyan]mloop runtime remove <runtime>[/] then [cyan]mloop runtime install <runtime>[/]");
        }

        if (!labelNotFound && !frameworkFailure && message.Contains("model") && (message.Contains("not found") || LoadWord().IsMatch(message)))
        {
            suggestions.Add("See the models and their experiments: [cyan]mloop list[/]");
            suggestions.Add("Train a model first: [cyan]mloop train[/]");
            suggestions.Add("Promote an experiment: [cyan]mloop promote <experiment-id>[/]");
        }

        // Configuration errors
        if (message.Contains("config") || message.Contains("yaml") || message.Contains("mloop.yaml"))
        {
            suggestions.Add("Check mloop.yaml syntax (YAML is space-sensitive)");
            suggestions.Add("Start from a fresh project to compare against: [cyan]mloop init <project-name>[/]");
            suggestions.Add("Validate your YAML at https://www.yamllint.com/");
        }

        // Network errors
        if (message.Contains("network") || message.Contains("connection") || message.Contains("socket"))
        {
            suggestions.Add("Check your network connection");
            suggestions.Add("Verify firewall settings");
            suggestions.Add("Retry the operation after a moment");
        }

        // Training-specific context
        if (context == "training")
        {
            if (!suggestions.Any())
            {
                // Generic training suggestions if no specific match. A directory of images has no
                // table to profile, and a fit that takes no time budget is not shortened by --time.
                if (!MLoop.Core.Data.DataLoaderFactory.IsDirectoryBased(task))
                    suggestions.Add("Check data quality: [cyan]mloop analyze profile <data-file>[/]");
                if (TrainingRunner.TimeBudgetUnused(task) is null)
                    suggestions.Add("Try with a smaller time limit first: [cyan]mloop train --time 30[/]");
                suggestions.Add("Check the GUIDE.md for common solutions");
            }
        }

        // Prediction-specific context
        if (context == "prediction")
        {
            if (message.Contains("schema") || message.Contains("column"))
            {
                suggestions.Add("Ensure prediction data has the same columns as training data");
                suggestions.Add("The label column can be empty but must exist in the schema");
            }
        }

        // Promote-specific context
        if (context == "promote")
        {
            if (message.Contains("not found") || message.Contains("does not exist"))
            {
                suggestions.Add("Run [cyan]mloop list --all[/] to see available experiments");
                suggestions.Add("Verify the experiment ID is correct");
            }
        }

        // Validate-specific context
        if (context == "validate")
        {
            if (!suggestions.Any())
            {
                suggestions.Add("Check mloop.yaml syntax: [cyan]mloop validate[/]");
                suggestions.Add("Validate YAML format at https://www.yamllint.com/");
            }
        }

        // Preprocessing-specific context
        if (context == "preprocessing")
        {
            if (!suggestions.Any())
            {
                suggestions.Add("Check prep step configuration in mloop.yaml");
                suggestions.Add("Run [cyan]mloop prep run --dry-run[/] to preview pipeline");
                suggestions.Add("Verify input CSV exists and is well-formatted");
            }
        }

        // Evaluate-specific context
        if (context == "evaluate")
        {
            if (!suggestions.Any())
            {
                suggestions.Add("Ensure a production model exists: [cyan]mloop list[/]");
                suggestions.Add("Check test data has same schema as training data");
                suggestions.Add("Create datasets/test.csv or specify: [cyan]mloop evaluate <exp-id> <test-file>[/]");
            }
        }

        // Serve-specific context
        if (context == "serve")
        {
            if (!suggestions.Any())
            {
                suggestions.Add("Ensure MLoop.API is available (check MLOOP_API_PATH env var)");
                suggestions.Add("Try specifying a different port: [cyan]mloop serve --port 5001[/]");
                suggestions.Add("Check if another process is using the port");
            }
        }

        // Update-specific context
        if (context == "update")
        {
            if (!suggestions.Any())
            {
                suggestions.Add("Check your internet connection");
                suggestions.Add("Download manually from https://github.com/iyulab/MLoop/releases");
            }
        }

        // Init-specific context
        if (context == "init")
        {
            if (message.Contains("already exists") || message.Contains("directory"))
            {
                suggestions.Add("Choose a different project name");
                suggestions.Add("Delete the existing directory first if you want to start fresh");
            }
        }

        // Fallback generic suggestions
        if (!suggestions.Any())
        {
            suggestions.Add("Review the full error message above for details");
            suggestions.Add("Check the GUIDE.md or README.md for documentation");
            suggestions.Add("Report issues at: https://github.com/iyulab/MLoop/issues");
        }

        return suggestions;
    }

    /// <summary>
    /// Displays a training-specific error with enhanced diagnostics.
    /// </summary>
    public static void DisplayTrainingError(Exception ex, string modelName, string? dataFile = null, string? task = null)
    {
        var err = ErrorConsole.Out;

        err.WriteLine();
        err.MarkupLine($"[red]Training failed for model '[cyan]{Markup.Escape(modelName)}[/]'[/]");
        err.WriteLine();

        err.MarkupLine("[red]Error:[/]");
        var message = MLoop.Ops.ErrorText.Plain(ex.Message);
        err.WriteLine($"  {message}");

        // Same combine-then-report shape as DisplayError: nothing here reached the machine
        // channel at all until this fix, not even the cause — a --json train run that failed
        // through this path reported no error event whatsoever.
        var machineParts = new List<string> { Markup.Escape($"Training failed for model '{modelName}': {message}") };

        // The training engine wraps its failure with the inner message in it — repeating it says the
        // same sentence twice (the same rule DisplayError applies).
        if (ex.InnerException is { } cause && !MLoop.Ops.ErrorText.IsOwn(ex)
            && MLoop.Ops.ErrorText.Plain(cause.Message) is var inner && AddsInformation(message, inner))
        {
            err.WriteLine();
            err.MarkupLine("[grey]Inner exception:[/]");
            err.WriteLine($"  {inner}");
            machineParts.Add($"Inner: {Markup.Escape(inner)}");
        }

        var suggestions = GetSuggestions(ex, "training", task);
        if (suggestions.Count > 0)
        {
            err.WriteLine();
            err.MarkupLine("[yellow]What you can try:[/]");
            for (var i = 0; i < suggestions.Count; i++)
            {
                err.MarkupLine($"  [blue]{i + 1}.[/] {suggestions[i]}");
            }
            machineParts.Add("Suggestions: " + string.Join("; ", suggestions));
        }

        FailureReport.Report(string.Join(" ", machineParts));

        // Quick diagnostic commands
        err.WriteLine();
        err.MarkupLine("[grey]Diagnostic commands:[/]");
        if (!string.IsNullOrEmpty(dataFile))
        {
            err.MarkupLine($"  [cyan]mloop info {Markup.Escape(dataFile)}[/]  - Inspect your data");
        }
        err.MarkupLine("  [cyan]mloop status[/]                    - Check project status");
    }

    [GeneratedRegex(@"\bload")]
    private static partial Regex LoadWord();
}
