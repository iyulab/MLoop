using System.Text.Json;
using MLoop.CLI.Commands;
using MLoop.Core.Models;
using MLoop.Ops.ML;

namespace MLoop.Tests.Commands;

/// <summary>
/// Pins the <c>train --json</c> event stream. A consumer running mloop as a subprocess parses this
/// line by line, so the shapes here are a contract: one JSON object per line, nothing else on stdout.
/// </summary>
public class TrainJsonEmitterTests
{
    private static (TrainJsonEmitter Emitter, StringWriter Sink) Build()
    {
        var sink = new StringWriter();
        return (new TrainJsonEmitter(sink), sink);
    }

    private static List<JsonElement> Events(StringWriter sink) =>
        [.. sink.ToString()
            .Split(Environment.NewLine, StringSplitOptions.RemoveEmptyEntries)
            .Select(line => JsonDocument.Parse(line).RootElement)];

    /// <summary>Waits for a line instead of for a time: how soon a timer runs is the machine's affair.</summary>
    private static bool Comes(Func<bool> it) => SpinWait.SpinUntil(it, TimeSpan.FromSeconds(30));

    [Fact]
    public void A_silent_run_that_computes_says_that_it_is_working()
    {
        var sink = new StringWriter();
        var output = TextWriter.Synchronized(sink);   // it locks itself, so the test can read while the timer writes
        var emitter = new TrainJsonEmitter(output);
        var clock = System.Diagnostics.Stopwatch.StartNew();

        using (emitter.SayWhileWorking(TimeSpan.FromMilliseconds(40), () => clock.Elapsed))
            Assert.True(Comes(() => { lock (output) return sink.ToString().Split("working").Length > 2; }));

        var e = Events(sink)[0];
        Assert.Equal("working", e.GetProperty("event").GetString());
        Assert.True(e.GetProperty("elapsedMs").GetInt64() >= 40);
        Assert.False(string.IsNullOrWhiteSpace(e.GetProperty("ts").GetString()));
    }

    /// <summary>The event tells a long fit from a hang only if a run that waits for nothing does not write it.</summary>
    [Fact]
    public void A_silent_run_that_uses_no_processor_stays_silent()
    {
        var (emitter, sink) = Build();
        var asked = 0;

        using (emitter.SayWhileWorking(TimeSpan.FromMilliseconds(40), () => { Interlocked.Increment(ref asked); return TimeSpan.FromSeconds(5); }))
            Assert.True(Comes(() => Volatile.Read(ref asked) > 20));

        Assert.Empty(sink.ToString());
    }

    [Fact]
    public void Trial_carries_the_number_trainer_metric_and_elapsed_time()
    {
        var (emitter, sink) = Build();

        emitter.Trial(new TrainingProgress
        {
            TrialNumber = 7,
            TrainerName = "Concatenate=>FastTreeBinary",
            MetricName = "accuracy",
            Metric = 0.8123,
            ElapsedSeconds = 4.21
        });

        var e = Assert.Single(Events(sink));
        Assert.Equal("trial", e.GetProperty("event").GetString());
        Assert.Equal(7, e.GetProperty("n").GetInt32());
        Assert.Equal("Concatenate=>FastTreeBinary", e.GetProperty("trainer").GetString());
        Assert.Equal("accuracy", e.GetProperty("metric").GetString());
        Assert.Equal(0.8123, e.GetProperty("value").GetDouble());
        Assert.Equal(4210, e.GetProperty("elapsedMs").GetInt64());
        Assert.False(string.IsNullOrWhiteSpace(e.GetProperty("ts").GetString()));
    }

    /// <summary>
    /// A failed trial is a trial event too — it counts among <c>trials</c> — carrying its error and no
    /// value: NaN has no JSON form, and a zero would read as a score.
    /// </summary>
    [Fact]
    public void A_failed_trial_carries_its_error_and_no_value()
    {
        var (emitter, sink) = Build();

        emitter.Trial(new TrainingProgress
        {
            TrialNumber = 3,
            TrainerName = "LightGbm",
            MetricName = "auc",
            Metric = double.NaN,
            Error = "lib_lightgbm not found",
            ElapsedSeconds = 2
        });

        var e = Assert.Single(Events(sink));
        Assert.Equal(3, e.GetProperty("n").GetInt32());
        Assert.False(e.TryGetProperty("value", out _));
        Assert.Equal("lib_lightgbm not found", e.GetProperty("error").GetString());
    }

    /// <summary>
    /// Each boundary carries exactly the facts it has — a field the phase cannot know (a probe
    /// time on a fixed-budget run, a metric before training starts) is omitted, never zero-filled.
    /// The name column doubles as the shared-vocabulary pin: a fixed budget's MainStart and
    /// auto-time's ProbeComplete both say "main", so consumers never branch on budgeting mode.
    /// </summary>
    [Theory]
    [InlineData(TrainingPhase.ProbeStart, "probe", true, false, false, false, false)]
    [InlineData(TrainingPhase.ProbeComplete, "main", true, true, true, true, false)]
    [InlineData(TrainingPhase.ProbeConverged, "converged", true, false, true, true, false)]
    [InlineData(TrainingPhase.MainStart, "main", false, true, false, false, false)]
    [InlineData(TrainingPhase.Complete, "complete", false, false, true, false, true)]
    [InlineData(TrainingPhase.Epoch, "epoch", false, false, false, false, true)]
    [InlineData(TrainingPhase.Featurize, "featurize", false, false, false, false, true)]
    public void Phase_names_the_boundary_and_carries_only_the_facts_it_has(
        TrainingPhase phase, string expected,
        bool probe, bool budget, bool trials, bool metric, bool elapsed)
    {
        var (emitter, sink) = Build();

        emitter.Phase(new TrainingProgress
        {
            TrialNumber = 4,
            TrainerName = "",
            MetricName = "",
            Metric = 0.7,
            ElapsedSeconds = 12.5,
            Phase = phase,
            ProbeTimeSeconds = 30,
            FinalTimeSeconds = 300
        });

        var e = Assert.Single(Events(sink));
        Assert.Equal("phase", e.GetProperty("event").GetString());
        Assert.Equal(expected, e.GetProperty("phase").GetString());

        Assert.Equal(probe, e.TryGetProperty("probeTimeSec", out var p));
        if (probe) Assert.Equal(30, p.GetInt32());
        Assert.Equal(budget, e.TryGetProperty("timeLimitSec", out var b));
        if (budget) Assert.Equal(300, b.GetInt32());
        Assert.Equal(trials, e.TryGetProperty("trials", out var t));
        if (trials) Assert.Equal(4, t.GetInt32());
        Assert.Equal(metric, e.TryGetProperty("metric", out var m));
        if (metric) Assert.Equal(0.7, m.GetDouble());
        Assert.Equal(elapsed, e.TryGetProperty("elapsedMs", out var el));
        if (elapsed) Assert.Equal(12500, el.GetInt64());
        Assert.Equal(phase == TrainingPhase.Epoch, e.TryGetProperty("epoch", out _));
        Assert.Equal(phase == TrainingPhase.Epoch, e.TryGetProperty("epochs", out _));
        Assert.Equal(phase == TrainingPhase.Featurize, e.TryGetProperty("step", out _));
        Assert.Equal(phase == TrainingPhase.Featurize, e.TryGetProperty("steps", out _));
        Assert.False(e.TryGetProperty("stopsEarly", out _));
    }

    [Fact]
    public void A_featurize_event_says_how_many_items_are_done_out_of_how_many()
    {
        var (emitter, sink) = Build();

        emitter.Phase(new TrainingProgress
        {
            TrialNumber = 0,
            TrainerName = "Image classification (TensorFlow)",
            MetricName = "",
            Metric = 0,
            ElapsedSeconds = 30,
            Phase = TrainingPhase.Featurize,
            Step = 120,
            Steps = 776
        });

        var e = Assert.Single(Events(sink));
        Assert.Equal("featurize", e.GetProperty("phase").GetString());
        Assert.Equal(120, e.GetProperty("step").GetInt32());
        Assert.Equal(776, e.GetProperty("steps").GetInt32());
    }

    [Fact]
    public void An_early_stopping_epoch_marks_its_epoch_count_as_a_cap()
    {
        var (emitter, sink) = Build();

        emitter.Phase(new TrainingProgress
        {
            TrialNumber = 0,
            TrainerName = "Image classification (TensorFlow)",
            MetricName = "",
            Metric = 0,
            ElapsedSeconds = 30,
            Phase = TrainingPhase.Epoch,
            Epoch = 12,
            MaxEpochs = 200,
            StopsEarly = true
        });

        var e = Assert.Single(Events(sink));
        Assert.Equal(200, e.GetProperty("epochs").GetInt32());
        Assert.True(e.GetProperty("stopsEarly").GetBoolean());
    }

    [Fact]
    public void An_epoch_event_says_how_many_epochs_are_done_out_of_how_many()
    {
        var (emitter, sink) = Build();

        emitter.Phase(new TrainingProgress
        {
            TrialNumber = 0,
            TrainerName = "NER (NAS-BERT)",
            MetricName = "",
            Metric = 0,
            ElapsedSeconds = 90,
            Phase = TrainingPhase.Epoch,
            Epoch = 3,
            MaxEpochs = 10
        });

        var e = Assert.Single(Events(sink));
        Assert.Equal(3, e.GetProperty("epoch").GetInt32());
        Assert.Equal(10, e.GetProperty("epochs").GetInt32());
    }

    [Fact]
    public void A_trial_update_is_not_a_phase_event()
    {
        // TrainCommand branches on Phase.HasValue; the emitter must not invent a phase for a trial.
        var (emitter, sink) = Build();

        emitter.Phase(new TrainingProgress
        {
            TrialNumber = 1,
            TrainerName = "X",
            MetricName = "auc",
            Metric = 0.9,
            ElapsedSeconds = 1
        });

        Assert.Empty(Events(sink));
    }

    [Fact]
    public void Result_is_one_line_carrying_the_experiment_and_its_metrics()
    {
        var (emitter, sink) = Build();

        emitter.Result(new TrainingResult
        {
            ExperimentId = "exp-003",
            Trainer = TrainerDescriptor.Of("LightGbmBinary"),
            Metrics = new Dictionary<string, double> { ["accuracy"] = 0.9012 },
            TrainingTimeSeconds = 298.5,
            ModelPath = "/models/default/staging/exp-003/model.zip"
        }, "default");

        var e = Assert.Single(Events(sink));
        Assert.Equal("result", e.GetProperty("event").GetString());
        Assert.Equal("default", e.GetProperty("model").GetString());
        Assert.Equal("exp-003", e.GetProperty("experimentId").GetString());
        Assert.Equal("LightGbmBinary", e.GetProperty("bestTrainer").GetString());
        Assert.Equal(0.9012, e.GetProperty("metrics").GetProperty("accuracy").GetDouble());
        Assert.Equal(298.5, e.GetProperty("trainingTimeSec").GetDouble());
    }

    /// <summary>
    /// The parts a consumer needs in order to use the trainer as an identifier. <c>bestTrainer</c>
    /// carries hyperparameters and fallback notes inside the name — that is what it has always
    /// rendered, and it keeps doing so — so the structured field is what makes parsing unnecessary.
    /// </summary>
    [Fact]
    public void Result_carries_the_trainer_in_parts_beside_its_display_form()
    {
        var (emitter, sink) = Build();

        emitter.Result(new TrainingResult
        {
            ExperimentId = "exp-004",
            Trainer = new TrainerDescriptor
            {
                Name = "SdcaLogisticRegression",
                FallbackReason = "manual fallback: AutoML AUC failure"
            },
            Metrics = new Dictionary<string, double> { ["accuracy"] = 0.96 },
            TrainingTimeSeconds = 21.3,
            ModelPath = "/models/default/staging/exp-004/model.zip"
        }, "default");

        var e = Assert.Single(Events(sink));
        Assert.Equal(
            "SdcaLogisticRegression [manual fallback: AutoML AUC failure]",
            e.GetProperty("bestTrainer").GetString());

        var trainer = e.GetProperty("trainer");
        Assert.Equal("SdcaLogisticRegression", trainer.GetProperty("name").GetString());
        Assert.Equal("manual fallback: AutoML AUC failure", trainer.GetProperty("fallbackReason").GetString());
        // No hyperparameters here, so the field is absent rather than an empty object claiming none.
        Assert.False(trainer.TryGetProperty("params", out _));
    }

    /// <summary>
    /// Hyperparameters are the other half of the same problem: <c>KMeans (k=3)</c> reads as a
    /// trainer name and is not one.
    /// </summary>
    [Fact]
    public void Result_names_hyperparameters_separately_from_the_trainer()
    {
        var (emitter, sink) = Build();

        emitter.Result(new TrainingResult
        {
            ExperimentId = "exp-005",
            Trainer = TrainerDescriptor.Of("SsaForecasting", ("window", 7), ("horizon", 3)),
            Metrics = new Dictionary<string, double> { ["mae"] = 1.2 },
            TrainingTimeSeconds = 4.0,
            ModelPath = "/models/default/staging/exp-005/model.zip"
        }, "default");

        var e = Assert.Single(Events(sink));
        Assert.Equal("SsaForecasting (window=7, horizon=3)", e.GetProperty("bestTrainer").GetString());

        var trainer = e.GetProperty("trainer");
        Assert.Equal("SsaForecasting", trainer.GetProperty("name").GetString());
        Assert.Equal("7", trainer.GetProperty("params").GetProperty("window").GetString());
        Assert.Equal("3", trainer.GetProperty("params").GetProperty("horizon").GetString());
        Assert.False(trainer.TryGetProperty("fallbackReason", out _));
    }

    /// <summary>
    /// The report is a convenience the store may fail to write; a consumer must not be handed a
    /// path to a file that is not there, so the field is present exactly when the file is.
    /// </summary>
    [Fact]
    public void Result_names_the_report_only_when_one_was_written()
    {
        var (withReport, sink1) = Build();
        withReport.Result(new TrainingResult
        {
            ExperimentId = "exp-006",
            Trainer = TrainerDescriptor.Of("LightGbmBinary"),
            Metrics = new Dictionary<string, double> { ["auc"] = 0.9 },
            TrainingTimeSeconds = 1.0,
            ModelPath = "/models/default/staging/exp-006/model.zip",
            ReportPath = "/models/default/staging/exp-006/report.md"
        }, "default");
        Assert.Equal("/models/default/staging/exp-006/report.md",
            Assert.Single(Events(sink1)).GetProperty("reportPath").GetString());

        var (withoutReport, sink2) = Build();
        withoutReport.Result(new TrainingResult
        {
            ExperimentId = "exp-006",
            Trainer = TrainerDescriptor.Of("LightGbmBinary"),
            Metrics = new Dictionary<string, double> { ["auc"] = 0.9 },
            TrainingTimeSeconds = 1.0,
            ModelPath = "/models/default/staging/exp-006/model.zip"
        }, "default");
        Assert.False(Assert.Single(Events(sink2)).TryGetProperty("reportPath", out _));
    }

    [Fact]
    public void Promotion_says_whether_the_experiment_went_to_production_and_why_not()
    {
        var (emitter, sink) = Build();

        emitter.Promotion("exp-004", promoted: true, keptInStagingReason: null);
        emitter.Promotion("exp-005", promoted: false, "it does not beat production (exp-004) on auc: 0.81 vs 0.83");

        var events = Events(sink);
        Assert.Equal("promotion", events[0].GetProperty("event").GetString());
        Assert.Equal("exp-004", events[0].GetProperty("experimentId").GetString());
        Assert.True(events[0].GetProperty("promoted").GetBoolean());
        // A promoted experiment has no reason to stay — the field is absent, not empty.
        Assert.False(events[0].TryGetProperty("keptInStagingReason", out _));
        Assert.False(events[1].GetProperty("promoted").GetBoolean());
        Assert.StartsWith("it does not beat production", events[1].GetProperty("keptInStagingReason").GetString());
    }

    [Fact]
    public void Every_event_is_its_own_line_so_the_stream_can_be_read_as_it_arrives()
    {
        var (emitter, sink) = Build();

        emitter.Warning("class imbalance");
        emitter.Trial(new TrainingProgress
        {
            TrialNumber = 1,
            TrainerName = "A",
            MetricName = "auc",
            Metric = 0.5,
            ElapsedSeconds = 1
        });
        emitter.Error("it broke");

        var events = Events(sink);
        Assert.Equal(["warning", "trial", "error"], events.Select(e => e.GetProperty("event").GetString()));
        Assert.Equal(3, sink.ToString().Split(Environment.NewLine, StringSplitOptions.RemoveEmptyEntries).Length);
    }

    [Fact]
    public void Concurrent_reports_never_share_a_line()
    {
        // AutoML reports trials from its own worker threads. Two objects interleaved on one line
        // would make the whole stream unparseable, not just that record.
        var (emitter, sink) = Build();

        Parallel.For(0, 200, new ParallelOptions { MaxDegreeOfParallelism = 4 }, i =>
            emitter.Trial(new TrainingProgress
            {
                TrialNumber = i,
                TrainerName = $"T{i}",
                MetricName = "auc",
                Metric = i / 200.0,
                ElapsedSeconds = i
            }));

        var events = Events(sink);
        Assert.Equal(200, events.Count);
        Assert.All(events, e => Assert.Equal("trial", e.GetProperty("event").GetString()));
    }
    /// <summary>
    /// The table above is the phase vocabulary a consumer reads, and nothing else forces a new
    /// phase into it — a boundary added to the enum without a row here would emit whatever the
    /// emitter's switch happens to fall through to, unasserted. This is what makes the table a
    /// contract rather than a sample.
    /// </summary>
    [Fact]
    public void Every_phase_the_engine_can_report_is_pinned_by_the_table_above()
    {
        var pinned = typeof(TrainJsonEmitterTests)
            .GetMethod(nameof(Phase_names_the_boundary_and_carries_only_the_facts_it_has))!
            .GetCustomAttributes(typeof(InlineDataAttribute), inherit: false)
            .Cast<InlineDataAttribute>()
            .Select(a => (TrainingPhase)a.Data[0]!)
            .ToHashSet();

        var missing = Enum.GetValues<TrainingPhase>().Where(p => !pinned.Contains(p)).ToArray();

        Assert.True(
            missing.Length == 0,
            "These phases have no row in the table and so no asserted wire name or field set: "
            + string.Join(", ", missing));
    }

}
