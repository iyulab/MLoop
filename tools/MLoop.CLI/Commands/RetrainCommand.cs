using System.CommandLine;
using System.Globalization;
using System.Text.Json;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Ops.Configuration;
using MLoop.Ops.Display;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using MLoop.Ops.Retraining;
using MLoop.Ops.Services;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// <c>mloop retrain</c>: one turn of the retraining loop, then exit — the line a scheduler (cron, Task Scheduler, a CI job) runs. The
/// turn is <see cref="RetrainingTurn"/>; this command supplies its training (the same run as <c>mloop train --no-promote</c>, in this
/// process) and prints what it did. <c>--history</c> reads the turns back.
/// </summary>
public static class RetrainCommand
{
    public static Command Create()
    {
        var nameOption = new Option<string?>("--name", "-n")
        {
            Description = "The model to keep learning (default: \"default\")"
        };
        var historyOption = new Option<bool>("--history")
        {
            Description = "List the turns run so far, newest last, instead of running one"
        };
        var noSearchOption = new Option<bool>("--no-search")
        {
            Description = "Train with the trainer and hyperparameters of the model in production instead of searching again (mloop train --settings-from production)"
        };
        var jsonOption = new Option<bool>("--json")
        {
            Description = "Output the turn's record (or, with --history, every turn) as JSON"
        };

        var command = new Command("retrain",
            "One turn of the retraining loop, then exit (the line a scheduler runs)");
        command.Options.Add(nameOption);
        command.Options.Add(historyOption);
        command.Options.Add(noSearchOption);
        command.Options.Add(jsonOption);
        command.SetAction((parseResult, cancellationToken) => ExecuteAsync(
            parseResult.GetValue(nameOption), parseResult.GetValue(historyOption), parseResult.GetValue(jsonOption), parseResult.GetValue(noSearchOption), cancellationToken));
        return command;
    }

    /// <summary>The record as <c>--json</c> writes it: camelCase, every field present (a missing one is <c>null</c>).</summary>
    internal static JsonSerializerOptions JsonOptions { get; } = new(JsonSerializerDefaults.Web) { WriteIndented = true };

    private static async Task<int> ExecuteAsync(string? modelName, bool history, bool json, bool noSearch, CancellationToken cancellationToken)
    {
        using var machineOutput = json ? new JsonOutputScope() : null;
        var fileSystem = new FileSystemManager();
        var discovery = new ProjectDiscovery(fileSystem);
        string projectRoot;
        try
        {
            projectRoot = discovery.FindRoot();
        }
        catch (InvalidOperationException)
        {
            return Fail(json, "Not inside a MLoop project.", "Run it in the project folder (where mloop.yaml is), or create one with mloop init.");
        }
        var model = MLoop.Core.Storage.ModelName.Resolve(modelName);

        if (history)
            return await ShowHistoryAsync(projectRoot, model, json, cancellationToken);

        var store = new ExperimentStore(fileSystem, discovery);
        var registry = new ModelRegistry(fileSystem, discovery, store);
        var context = new TurnContext(projectRoot, model, ct => new ConfigLoader(fileSystem, discovery).LoadUserConfigAsync(ct), store, registry, new DatasetDiscovery(fileSystem), (request, ct) => TrainInProcessAsync(request, noSearch, ct))
        {
            Progress = json ? null : line => AnsiConsole.MarkupLine($"[grey]{Markup.Escape(line)}…[/]"),
        };
        var record = await RetrainingTurn.RunAsync(context, cancellationToken);

        if (json)
            Console.WriteLine(JsonSerializer.Serialize(record, JsonOptions));
        else
            Show(record, recorded: (await TurnLog.ReadAsync(projectRoot, model, cancellationToken)).Any(l => l.Turn == record.Turn));
        return record.Outcome == TurnOutcomes.Failed ? 1 : 0;
    }

    private static int Fail(bool json, string message, string hint)
    {
        if (json)
        {
            Console.WriteLine(JsonSerializer.Serialize(new { outcome = TurnOutcomes.Failed, error = new TurnError(message, hint) }, JsonOptions));
            return 1;
        }
        ErrorConsole.Error(Markup.Escape(message), Markup.Escape(hint));
        return 1;
    }

    private static void Show(TurnRecord record, bool recorded)
    {
        foreach (var (label, text) in Account(record))
            Line(label, text);

        var reason = record.Reason ?? "";
        switch (record.Outcome)
        {
            case TurnOutcomes.Promoted:
                AnsiConsole.MarkupLine($"[green]Promoted {Markup.Escape(record.ProductionAfter ?? "")}[/] (was {Markup.Escape(record.ProductionBefore ?? "")}) — {Markup.Escape(reason)}");
                break;
            case TurnOutcomes.RolledBack:
                AnsiConsole.MarkupLine($"[yellow]Rolled back to {Markup.Escape(record.ProductionAfter ?? "")}[/] (was {Markup.Escape(record.ProductionBefore ?? "")}) — {Markup.Escape(reason)}");
                break;
            case TurnOutcomes.Failed when record.Error is { } error:
                ErrorConsole.Error(Markup.Escape(error.Message), Markup.Escape(error.Hint));
                break;
            case TurnOutcomes.Skipped:
                AnsiConsole.MarkupLine($"Skipped — {Markup.Escape(reason)}");
                break;
            default:
                AnsiConsole.MarkupLine($"Kept {Markup.Escape(record.ProductionAfter ?? "")} — {Markup.Escape(reason)}");
                break;
        }
        if (recorded)
            AnsiConsole.MarkupLine($"[grey]{Markup.Escape(record.Turn)} · mloop retrain --history lists every turn[/]");
    }

    /// <summary>What a turn read, trained and compared, one labeled line each — the same lines for the turn just run and for the history.</summary>
    private static IEnumerable<(string Label, string Text)> Account(TurnRecord record)
    {
        if (record.Evidence is { } e)
            yield return ("Evidence", Evidence(e));
        foreach (var t in record.Trained ?? [])
            yield return ("Trained", Training(t));
        foreach (var c in record.Compared ?? [])
            yield return ("Compared", Comparison(c));
    }

    private static void Line(string label, string text) => AnsiConsole.MarkupLine($"[bold]{label,-11}[/] {Markup.Escape(text)}");

    private static string Training(TurnTraining t)
    {
        var from = t.Recipe == "recent"
            ? $"the {t.LabeledRows} labeled answers since the change alone"
            : $"the training file and the {t.LabeledRows} labeled answers since the change";
        var files = t.Files.Count > 0 ? $" ({string.Join(" + ", t.Files)})" : "";
        var weight = t.Weight is { } w ? $", each row counted by its '{w}'" : "";
        return t.ExperimentId is null
            ? $"{t.Recipe}: {t.Error}"
            : $"{t.ExperimentId} on {t.Rows} rows — {from}{files}{weight}";
    }

    private static string Evidence(TurnEvidence e)
    {
        if (e.LabeledRows == 0)
            return "no labeled answer since the last turn" + (e.InputsMoved == true ? " · the inputs moved" : "");
        var weighted = e.WeightedRows is { } wr
            ? string.Create(CultureInfo.InvariantCulture, $" · {wr} of {e.LabeledRows} labels carry a recorded weight") +
              (e.EffectiveRows is { } n ? string.Create(CultureInfo.InvariantCulture, $", worth {n:0.#} rows") : "")
            : "";
        if (e.Value is not { } v)
            return $"{e.LabeledRows} labeled answers since the last turn{weighted}";
        return string.Create(CultureInfo.InvariantCulture,
            $"{e.ProductionRows} labeled answers of production since the last turn · {e.Measure} {v:0.###} (95% interval {e.Low:0.###} to {e.High:0.###})")
            + (e.HeldOut is { } h ? string.Create(CultureInfo.InvariantCulture, $" · {h:0.###} on its held-out rows") : "")
            + weighted
            + (e.Worse ? " · worse than it was" : "")
            + (e.TooFewToJudge == true ? " · too few to judge, read again with the next turn's" : "");
    }

    private static string Comparison(TurnComparison c)
    {
        var weight = c.Weight is { } w
            ? string.Create(CultureInfo.InvariantCulture, $", each row counted by its '{w}' (worth {c.EffectiveRows:0.#} rows)")
            : "";
        return c.Verdict is null
            ? $"{c.Candidate} with {c.Baseline}: not compared — {c.NotCompared}"
            : string.Create(CultureInfo.InvariantCulture,
                $"{c.Candidate} with {c.Baseline} on {c.Rows} rows ({c.RowsFrom}{weight}): {c.Measure} {c.CandidateLoss:0.0000} vs {c.BaselineLoss:0.0000}, difference {c.Difference:+0.0000;-0.0000} (95% interval {c.Low:+0.0000;-0.0000} to {c.High:+0.0000;-0.0000}) — {c.Verdict}");
    }

    private static async Task<int> ShowHistoryAsync(string projectRoot, string model, bool json, CancellationToken cancellationToken)
    {
        var turns = TurnLog.Turns(await TurnLog.ReadAsync(projectRoot, model, cancellationToken));
        if (turns.Any(t => t.Event != "finished"))
        {
            var promotions = await new FilePromotionManager(projectRoot).GetHistoryAsync(model, cancellationToken);
            // The newest turn without an end can be the one running now; only then is the lock of the turns held.
            var running = RetrainingTurn.IsRunning(projectRoot, model) ? turns.Last(t => t.Event != "finished").Turn : null;
            turns = [.. turns.Select(t => t.Event == "finished" ? t
                : t.Turn == running ? t with { Outcome = TurnOutcomes.Running, Reason = "this turn is running now" }
                : TurnLog.Stopped(t, promotions))];
        }
        if (json)
        {
            Console.WriteLine(JsonSerializer.Serialize(new { model, turns }, JsonOptions));
            return 0;
        }
        if (turns.Count == 0)
        {
            AnsiConsole.MarkupLine($"No turn of '{Markup.Escape(model)}' has run yet. [blue]mloop retrain --name {Markup.Escape(model)}[/] runs one; a scheduler runs it on a timetable.");
            return 0;
        }
        // A block of lines per turn rather than a table: what a turn read and why it decided are sentences, and table cells broke them
        // mid-word at 80 columns.
        foreach (var t in turns)
        {
            var decision = t.Outcome switch
            {
                TurnOutcomes.Running => "running",
                TurnOutcomes.DidNotFinish => t.ProductionAfter is null
                    ? "did not finish — production unchanged"
                    : $"did not finish — production had changed {t.ProductionBefore} → {t.ProductionAfter}",
                TurnOutcomes.Promoted => $"promoted {t.ProductionBefore} → {t.ProductionAfter}",
                TurnOutcomes.RolledBack => $"rolled back {t.ProductionBefore} → {t.ProductionAfter}",
                TurnOutcomes.Failed => "failed",
                TurnOutcomes.Skipped => "skipped",
                TurnOutcomes.NothingNew => $"nothing new · kept {t.ProductionAfter}",
                _ => $"kept {t.ProductionAfter}",
            };
            AnsiConsole.MarkupLine($"[bold]{Markup.Escape(t.Turn)}[/] · {Markup.Escape(TimestampDisplay.Local(t.StartedAt))} · {Markup.Escape(decision)}");
            foreach (var (label, text) in Account(t))
                Line("  " + label, text);
            if (t.Error is { } error)
                Line("  Failed", $"{error.Message} — {error.Hint}");
            else if (t.Reason is { } reason)
                Line("  Why", reason);
            AnsiConsole.WriteLine();
        }
        return 0;
    }

    /// <summary>
    /// A turn's training: <c>mloop train --data &lt;files&gt; --no-promote --json</c> run in this process — the same preparation, checks,
    /// hooks and search as by hand — with its output kept from this command's own. Its result event names the experiment; its error
    /// event, why there is none.
    /// </summary>
    private static async Task<TurnTrainResult> TrainInProcessAsync(TurnTrainRequest request, bool noSearch, CancellationToken cancellationToken)
    {
        string[] args = ["train", "--data", .. request.DataFiles, "--name", request.ModelName, "--no-promote", "--json",
            .. request.WeightColumn is { } w ? new[] { "--weight", w } : [],
            .. noSearch ? new[] { "--settings-from", RecordedSettings.Production } : [],
            "--held-out", request.HeldOutFile];
        var previousOut = Console.Out;
        var previousError = Console.Error;
        var previousConsole = AnsiConsole.Console;
        var captured = new StringWriter(CultureInfo.InvariantCulture);
        int exitCode;
        try
        {
            Console.SetOut(captured);
            Console.SetError(TextWriter.Null);
            AnsiConsole.Console = AnsiConsole.Create(new AnsiConsoleSettings { Out = new AnsiConsoleOutput(TextWriter.Null) });
            var parse = Program.BuildRootCommand().Parse(args);
            exitCode = await parse.InvokeAsync(new InvocationConfiguration { EnableDefaultExceptionHandler = false, ProcessTerminationTimeout = null }, cancellationToken);
        }
        finally
        {
            Console.SetOut(previousOut);
            Console.SetError(previousError);
            AnsiConsole.Console = previousConsole;
        }

        string? experiment = null, error = null;
        foreach (var line in captured.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (!line.StartsWith('{'))
                continue;
            try
            {
                using var doc = JsonDocument.Parse(line);
                var root = doc.RootElement;
                var kind = root.TryGetProperty("event", out var ev) ? ev.GetString() : null;
                if (kind == "result" && root.TryGetProperty("experimentId", out var id))
                    experiment = id.GetString();
                else if ((kind == "error" || root.TryGetProperty("error", out _)) && error is null)
                    error = root.TryGetProperty("message", out var m) ? m.GetString()
                        : root.TryGetProperty("error", out var e) ? (e.ValueKind == JsonValueKind.String ? e.GetString() : e.ToString()) : null;
            }
            catch (JsonException)
            {
                // Not an event line.
            }
        }
        return exitCode == 0 && experiment is not null
            ? new TurnTrainResult(experiment, null)
            : new TurnTrainResult(null, error ?? $"mloop train ended with exit code {exitCode}");
    }
}
