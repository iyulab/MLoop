using System.CommandLine;
using System.CommandLine.Parsing;
using System.Text.Json;
using MLoop.CLI.Infrastructure.Configuration;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.CLI.Infrastructure.Display;
using MLoop.CLI.Infrastructure.FileSystem;
using MLoop.DataStore.Services;
using MLoop.Ops.Interfaces;
using MLoop.Ops.Services;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// CLI command for evaluating retraining triggers.
/// Checks if model retraining should be triggered based on feedback metrics.
/// </summary>
public static class TriggerCommand
{
    public static Command Create()
    {
        var command = new Command("trigger", "Evaluate retraining triggers for models");

        command.Subcommands.Add(CreateCheckCommand());

        return command;
    }

    private static Command CreateCheckCommand()
    {
        var nameOption = new Option<string>("--name", "-n")
        {
            Description = "Model name to evaluate",
            DefaultValueFactory = _ => ConfigDefaults.DefaultModelName
        };

        var accuracyOption = new Option<double?>("--accuracy")
        {
            Description = "Accuracy threshold (0.0-1.0). Triggers if accuracy drops below this value."
        };

        var feedbackOption = new Option<int?>("--feedback")
        {
            Description = "Feedback volume threshold. Triggers once the feedback count reaches this value."
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Output in JSON format"
        };

        var command = new Command("check", "Check if retraining should be triggered");
        command.Options.Add(nameOption);
        command.Options.Add(accuracyOption);
        command.Options.Add(feedbackOption);
        command.Options.Add(jsonOption);

        command.SetAction((parseResult) =>
        {
            var modelName = parseResult.GetValue(nameOption)!;
            var accuracy = parseResult.GetValue(accuracyOption);
            var feedback = parseResult.GetValue(feedbackOption);
            var json = parseResult.GetValue(jsonOption);
            return ExecuteCheckAsync(modelName, accuracy, feedback, json);
        });

        return command;
    }

    private static async Task<int> ExecuteCheckAsync(
        string modelName,
        double? accuracyThreshold,
        int? feedbackThreshold,
        bool jsonOutput)
    {
        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;

        try
        {
            var projectRoot = FindProjectRoot();
            if (projectRoot == null) return 1;

            var feedbackCollector = new FileFeedbackCollector(projectRoot);
            // The same trigger and the same default conditions as `GET /trigger`, so the CLI and the API
            // give one answer for one model.
            var trigger = new CompositeRetrainingTrigger(projectRoot, feedbackCollector, new FilePredictionLogger(projectRoot));
            var conditions = BuildConditions(accuracyThreshold, feedbackThreshold);

            TriggerEvaluation result = null!;

            await AnsiConsole.Status()
                .StartAsync($"Evaluating triggers for {modelName}...", async ctx =>
                {
                    result = await trigger.EvaluateAsync(
                        MLoop.Core.Storage.ModelName.Require(modelName),
                        conditions);
                });

            if (jsonOutput)
            {
                OutputResultAsJson(result);
            }
            else
            {
                OutputResultAsPanel(result, modelName);
            }

            // Exit code: 0 = success (check completed), 1 = error
            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "trigger");
            return 1;
        }
    }

    /// <summary>
    /// The default retraining conditions (<see cref="RetrainingDefaults.All"/>), with an option given on
    /// the command line replacing the default it names rather than the whole set.
    /// </summary>
    internal static List<RetrainingCondition> BuildConditions(
        double? accuracyThreshold,
        int? feedbackThreshold) =>
        RetrainingDefaults.All
            .Select(c => c.Type switch
            {
                ConditionType.AccuracyDrop when accuracyThreshold.HasValue =>
                    RetrainingDefaults.Accuracy(accuracyThreshold.Value),
                ConditionType.FeedbackVolume when feedbackThreshold.HasValue =>
                    RetrainingDefaults.Feedback(feedbackThreshold.Value),
                _ => c
            })
            .ToList();

    private static void OutputResultAsJson(TriggerEvaluation result)
    {
        var options = new JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            // A model never trained is infinitely old for the interval condition. `GET /trigger` writes
            // that as "Infinity" (the API's serializer allows named literals); the CLI writes it the same way.
            NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals
        };

        var output = new
        {
            result.ShouldRetrain,
            result.RecommendedAction,
            EvaluatedAt = result.EvaluatedAt.ToString("o"),
            Conditions = result.ConditionResults.Select(r => new
            {
                Name = r.Condition.Name,
                Type = r.Condition.Type.ToString(),
                Threshold = r.Condition.Threshold,
                r.CurrentValue,
                r.IsMet,
                r.Applies,
                r.Details,
                Drift = r.Drift is { } d ? DriftEvaluator.Signal(d) : null
            })
        };

        Console.WriteLine(JsonSerializer.Serialize(output, options));
    }

    private static void OutputResultAsPanel(TriggerEvaluation result, string modelName)
    {
        AnsiConsole.WriteLine();

        // Header with verdict
        var verdictColor = result.ShouldRetrain ? "green" : "yellow";
        var verdictText = result.ShouldRetrain ? "RETRAIN RECOMMENDED" : "NO RETRAINING NEEDED";
        var verdictIcon = result.ShouldRetrain ? "[green]●[/]" : "[yellow]○[/]";

        AnsiConsole.Write(new Rule($"[cyan]Trigger Evaluation - {modelName}[/]").LeftJustified());
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine($"  {verdictIcon} [{verdictColor}]{verdictText}[/]");
        AnsiConsole.WriteLine();

        // Conditions table
        var table = new Table()
            .Border(TableBorder.Rounded)
            .AddColumn(new TableColumn("[grey]Condition[/]").LeftAligned())
            .AddColumn(new TableColumn("[grey]Type[/]").Centered())
            .AddColumn(new TableColumn("[grey]Threshold[/]").RightAligned())
            .AddColumn(new TableColumn("[grey]Current[/]").RightAligned())
            .AddColumn(new TableColumn("[grey]Status[/]").Centered());

        foreach (var cr in result.ConditionResults)
        {
            // A condition about something this model does not do is not «not met»: nothing is being checked.
            var statusIcon = !cr.Applies ? "[grey]– n/a[/]" : cr.IsMet ? "[green]✓ MET[/]" : "[grey]✗ NOT MET[/]";
            var thresholdStr = FormatThreshold(cr.Condition);
            var currentStr = FormatCurrentValue(cr);

            table.AddRow(
                $"[white]{cr.Condition.Name}[/]",
                $"[grey]{cr.Condition.Type}[/]",
                thresholdStr,
                currentStr,
                statusIcon);
        }

        AnsiConsole.Write(table);
        foreach (var drift in result.ConditionResults.Where(r => r.Condition.Type == ConditionType.DataDrift && r.Details is not null))
            AnsiConsole.MarkupLine($"[grey]Drift:[/] {Markup.Escape(drift.Details!)}");
        // A condition that could not be measured shows «-» — and says why (no feedback yet, accuracy that does not apply to an
        // answer with an interval, too few rows), which the --json document carries as `details`.
        foreach (var unmeasured in result.ConditionResults.Where(r => r.CurrentValue is null && r.Condition.Type != ConditionType.DataDrift && r.Details is not null))
            AnsiConsole.MarkupLine($"[grey]{Markup.Escape(unmeasured.Condition.Name)}:[/] {Markup.Escape(unmeasured.Details!)}");
        // A value past its threshold beside «NOT MET» reads as a mistake in the table. It is not one: the value's interval
        // still reaches the other side, and the sentence that says so was only in the --json document.
        foreach (var unsettled in result.ConditionResults.Where(r => r.PastThresholdButNotEstablished && r.Details is not null))
            AnsiConsole.MarkupLine($"[grey]{Markup.Escape(unsettled.Condition.Name)}:[/] {Markup.Escape(unsettled.Details!)}");
        AnsiConsole.WriteLine();

        // Recommendation
        if (!string.IsNullOrEmpty(result.RecommendedAction))
        {
            AnsiConsole.MarkupLine($"[grey]Recommendation:[/] {result.RecommendedAction}");
        }

        AnsiConsole.MarkupLine($"[grey]Evaluated at:[/] {TimestampDisplay.Local(result.EvaluatedAt)}");
        AnsiConsole.WriteLine();

        // Usage hint
        if (result.ShouldRetrain)
        {
            AnsiConsole.MarkupLine("[grey]Run [blue]mloop sample create --name {0}[/] to create retraining dataset.[/]",
                modelName);
            AnsiConsole.MarkupLine("[grey]It ends with the [blue]mloop train[/] line that retrains on that dataset together with your training file.[/]");
        }
        else
        {
            // Nothing calls for retraining yet: what moves the conditions is more answers and more feedback. A retraining set can
            // still be built now, by choice.
            AnsiConsole.MarkupLine("[grey]Next: keep logging answers ([blue]mloop serve[/], [blue]mloop predict --log[/]) and recording what was right ([blue]mloop feedback add[/]), then check again.[/]");
            AnsiConsole.MarkupLine("[grey]To retrain now anyway: [blue]mloop sample create --name {0}[/] builds a set from the answers with feedback and ends with the [blue]mloop train[/] line.[/]",
                Markup.Escape(modelName));
        }
    }

    internal static string FormatThreshold(RetrainingCondition condition)
    {
        return condition.Type switch
        {
            ConditionType.AccuracyDrop => $"[yellow]< {condition.Threshold:P0}[/]",
            ConditionType.FeedbackVolume => $"[yellow]>= {condition.Threshold:N0}[/]",
            ConditionType.TimeBased => $"[yellow]> {condition.Threshold:N0} days[/]",
            ConditionType.DataDrift => $"[yellow]PSI >= {condition.Threshold:0.##}[/]",
            ConditionType.IntervalCoverage => $"[yellow]< level - {condition.Threshold * 100:0.##}%[/]",
            ConditionType.ErrorRise => $"[yellow]>= {condition.Threshold:0.##}x held-out error[/]",
            ConditionType.ErrorChange => "[yellow]changed for the worse[/]",
            _ => $"[yellow]{condition.Threshold}[/]"
        };
    }

    internal static string FormatCurrentValue(ConditionResult result)
    {
        var color = result.IsMet ? "green" : "white";
        // Not measured (no feedback, no profile, too few logged rows) is not zero — and not "no drift".
        if (result.CurrentValue is null)
            return "[grey]-[/]";
        return result.Condition.Type switch
        {
            ConditionType.AccuracyDrop => $"[{color}]{result.CurrentValue:P1}[/]",
            ConditionType.FeedbackVolume => $"[{color}]{result.CurrentValue:N0}[/]",
            ConditionType.TimeBased => $"[{color}]{result.CurrentValue:N0} days[/]",
            ConditionType.DataDrift => $"[{color}]PSI {result.CurrentValue:0.000}[/]",
            ConditionType.IntervalCoverage => $"[{color}]{result.CurrentValue:P1}[/]",
            ConditionType.ErrorRise => $"[{color}]{result.CurrentValue:0.00}x[/]",
            ConditionType.ErrorChange => $"[{color}]{result.CurrentValue:N0} rows[/]",
            _ => $"[{color}]{result.CurrentValue}[/]"
        };
    }

    private static string? FindProjectRoot()
    {
        var fileSystem = new FileSystemManager();
        var projectDiscovery = new ProjectDiscovery(fileSystem);

        try
        {
            return projectDiscovery.FindRoot();
        }
        catch (InvalidOperationException)
        {
            ErrorConsole.Error(
                ProjectDiscovery.NotInsideProjectCause,
                ProjectDiscovery.NotInsideProjectGuidance);
            return null;
        }
    }
}
