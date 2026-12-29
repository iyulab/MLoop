using MLoop.Core.Storage;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.Interfaces;
using MLoop.Ops.Retraining;
using MLoop.Ops.Services;

namespace MLoop.Ops.Tests;

/// <summary>
/// The parts of <c>mloop retrain</c>'s turn that need no trained model: which rows are kept out, when production counts as worse, how the
/// record reads back, and the turns that end before training (no production, another turn running). The turns that train are walked
/// end to end by the stage's evaluation, on generated worlds.
/// </summary>
public sealed class RetrainingTurnTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-turn-" + Guid.NewGuid().ToString("N"));

    public RetrainingTurnTests()
    {
        Directory.CreateDirectory(Path.Combine(_root, ".mloop"));
        File.WriteAllText(Path.Combine(_root, "mloop.yaml"), "project: t\nmodels:\n  default:\n    task: binary-classification\n    label: y\n");
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { /* a temp folder */ }
    }

    [Fact]
    public void A_fixed_share_of_the_answers_is_kept_out_and_the_same_answer_always_is()
    {
        var ids = Enumerable.Range(0, 20_000).Select(i => $"{1_000_000_000_000_000L + i * 7919L}").ToList();
        var share = ids.Count(RetrainingTurn.IsKeptOut) / (double)ids.Count;
        Assert.InRange(share, 0.38, 0.42);
        // fixed by the id alone: a later turn keeps out the same rows
        Assert.Equal(ids.Select(RetrainingTurn.IsKeptOut), ids.Select(RetrainingTurn.IsKeptOut));
        // and pinned, so a change of the rule is a deliberate one (it changes which rows decided past turns)
        Assert.Equal([true, true, false, false, false],
            new[] { "1000000000000000", "1000000000007919", "1000000000015838", "1000000000023757", "1000000000031676" }.Select(RetrainingTurn.IsKeptOut));
    }

    [Theory]
    // as good as it was: not worse
    [InlineData(0.95, 200, 0.96, false)]
    // a third of what it knew is gone, though still over the fixed 0.70 of accuracy_threshold
    [InlineData(0.66, 200, 0.96, true)]
    [InlineData(0.15, 200, 0.96, true)]
    // too few rows to say anything
    [InlineData(0.10, 20, 0.96, false)]
    // within the margin the held-out score's own noise needs
    [InlineData(0.93, 200, 0.96, false)]
    public void Production_is_worse_when_its_accuracy_is_established_below_its_held_out_accuracy(double accuracy, double rows, double heldOut, bool worse)
        => Assert.Equal(worse, RetrainingDefaults.AccuracyFellBelowHeldOut(accuracy, rows, heldOut));

    [Fact]
    public void A_turn_with_a_start_and_no_end_did_not_finish()
    {
        var t0 = DateTimeOffset.UnixEpoch;
        var lines = new[]
        {
            new TurnRecord { Turn = "turn-0001", Event = "started", Model = "default", StartedAt = t0 },
            new TurnRecord { Turn = "turn-0001", Event = "finished", Model = "default", StartedAt = t0, Outcome = TurnOutcomes.Kept },
            new TurnRecord { Turn = "turn-0002", Event = "started", Model = "default", StartedAt = t0.AddDays(1) },
        };
        var turns = TurnLog.Turns(lines);
        Assert.Equal(["turn-0001", "turn-0002"], turns.Select(t => t.Turn));
        Assert.Equal(TurnOutcomes.Kept, turns[0].Outcome);
        Assert.Equal("started", turns[1].Event);
        Assert.Null(turns[1].Outcome);
    }

    [Fact]
    public void Labels_too_few_to_judge_stay_in_the_window_whatever_turns_find_nothing_new_in_between()
    {
        var t0 = DateTimeOffset.UnixEpoch;
        static TurnRecord Turn(int n, string outcome, bool? tooFew = null) => new()
        {
            Turn = $"turn-{n:0000}",
            Event = "finished",
            Model = "default",
            StartedAt = DateTimeOffset.UnixEpoch.AddDays(n),
            Outcome = outcome,
            Evidence = new TurnEvidence(null, DateTimeOffset.UnixEpoch.AddDays(n), 20, 20, "accuracy", 0.1, null, null, 0.9, 20, false, TooFewToJudge: tooFew),
        };
        TurnRecord[] lines =
        [
            Turn(1, TurnOutcomes.Kept),
            Turn(2, TurnOutcomes.Kept, tooFew: true),
            Turn(3, TurnOutcomes.NothingNew),
            Turn(4, TurnOutcomes.Kept, tooFew: true),
            Turn(5, TurnOutcomes.Failed),
            Turn(6, TurnOutcomes.NothingNew),
        ];

        Assert.Equal(t0.AddDays(1), TurnLog.WindowStart(lines));
        Assert.Equal(t0.AddDays(7), TurnLog.WindowStart([.. lines, Turn(7, TurnOutcomes.Promoted)]));
        Assert.Null(TurnLog.WindowStart(lines[1..]));
    }

    [Fact]
    public async Task A_line_cut_short_is_left_out_and_the_rest_reads()
    {
        var path = TurnLog.PathFor(_root, "default");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        await TurnLog.AppendAsync(_root, new TurnRecord { Turn = "turn-0001", Event = "started", Model = "default", StartedAt = DateTimeOffset.UnixEpoch });
        await File.AppendAllTextAsync(path, "{\"turn\":\"turn-0001\",\"event\":\"fini");
        var read = await TurnLog.ReadAsync(_root, "default");
        Assert.Single(read);
        Assert.Equal(Path.Combine(_root, "models", "default", ExperimentLayout.RetrainTurnsFileName), path);
    }

    [Fact]
    public async Task With_no_model_in_production_the_turn_fails_and_says_what_to_run()
    {
        var record = await RetrainingTurn.RunAsync(Context());
        Assert.Equal(TurnOutcomes.Failed, record.Outcome);
        Assert.Contains("mloop train", record.Error!.Hint, StringComparison.Ordinal);
        var turns = TurnLog.Turns(await TurnLog.ReadAsync(_root, "default"));
        Assert.Equal(TurnOutcomes.Failed, Assert.Single(turns).Outcome);
    }

    [Fact]
    public async Task A_name_no_model_has_fails_and_leaves_nothing_behind()
    {
        Directory.CreateDirectory(Path.Combine(_root, "models", "trained-only"));
        var record = await RetrainingTurn.RunAsync(Context() with { ModelName = "defualt" });

        Assert.Equal(TurnOutcomes.Failed, record.Outcome);
        Assert.Contains("no model 'defualt'", record.Error!.Message, StringComparison.Ordinal);
        Assert.Contains("default, trained-only", record.Error.Hint, StringComparison.Ordinal);
        Assert.False(Directory.Exists(Path.Combine(_root, "models", "defualt")));
        Assert.False(File.Exists(ExclusiveFileLock.PathFor(_root, "defualt-retrain")));
    }

    [Fact]
    public async Task A_second_turn_while_one_runs_changes_nothing_and_says_so()
    {
        using (ExclusiveFileLock.TryAcquire(ExclusiveFileLock.PathFor(_root, "default-retrain")))
        {
            var record = await RetrainingTurn.RunAsync(Context());
            Assert.Equal(TurnOutcomes.Skipped, record.Outcome);
            Assert.Contains("another turn", record.Reason, StringComparison.Ordinal);
        }
        // the lock goes with its holder: the next turn runs (and, with nothing in production, fails for that reason)
        Assert.Equal(TurnOutcomes.Failed, (await RetrainingTurn.RunAsync(Context())).Outcome);
    }

    [Fact]
    public async Task A_config_that_cannot_be_read_is_a_failed_turn_in_the_record()
    {
        var context = Context() with { LoadConfig = _ => throw new UnreadableConfigException(new YamlDotNet.Core.YamlException("bad indentation")) };
        var record = await RetrainingTurn.RunAsync(context);

        Assert.Equal(TurnOutcomes.Failed, record.Outcome);
        Assert.StartsWith("mloop.yaml cannot be read", record.Error!.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("cannot be read: mloop.yaml cannot be read", record.Error.Message, StringComparison.Ordinal);
        Assert.Contains("mloop validate", record.Error.Hint, StringComparison.Ordinal);
        var turns = TurnLog.Turns(await TurnLog.ReadAsync(_root, "default"));
        Assert.Equal([("turn-0001", "finished", TurnOutcomes.Failed)], turns.Select(t => (t.Turn, t.Event, t.Outcome)));
    }

    [Fact]
    public async Task A_stopped_turn_gets_its_end_from_the_next_one_with_what_became_of_production()
    {
        var t0 = DateTimeOffset.UtcNow.AddHours(-2);
        await TurnLog.AppendAsync(_root, new TurnRecord { Turn = "turn-0001", Event = "started", Model = "default", StartedAt = t0 });
        await TurnLog.AppendAsync(_root, new TurnRecord { Turn = "turn-0002", Event = "started", Model = "default", StartedAt = t0.AddHours(1) });
        await new FilePromotionManager(_root).RecordAsync(new PromotionRecord("default", "exp-002", "exp-001", PromotionActions.AutoPromote, null,
            t0.AddHours(1).AddMinutes(1), Via: PromotionVia.Retrain, By: "turn-0002"));

        await RetrainingTurn.RunAsync(Context());

        var turns = TurnLog.Turns(await TurnLog.ReadAsync(_root, "default"));
        Assert.Equal(["turn-0001", "turn-0002", "turn-0003"], turns.Select(t => t.Turn));
        Assert.Equal((TurnOutcomes.DidNotFinish, null, null), (turns[0].Outcome, turns[0].ProductionBefore, turns[0].ProductionAfter));
        Assert.Contains("had not changed production", turns[0].Reason, StringComparison.Ordinal);
        Assert.Equal((TurnOutcomes.DidNotFinish, "exp-001", "exp-002"), (turns[1].Outcome, turns[1].ProductionBefore, turns[1].ProductionAfter));
        // a stopped turn judged nothing: the next one reads the same labels
        Assert.False(TurnOutcomes.Consumes(TurnOutcomes.DidNotFinish));
    }

    [Fact]
    public async Task A_replaced_model_left_beside_production_is_removed_by_a_turn_that_promotes_nothing()
    {
        var production = Path.Combine(_root, "models", "default", "production");
        Directory.CreateDirectory(production);
        var left = ProductionSlot.RetiredPath(production);
        Directory.CreateDirectory(left);
        File.WriteAllText(Path.Combine(left, "model.zip"), "the replaced one");

        // while a promotion runs, what lies beside the slot is that promotion's
        using (ExclusiveFileLock.TryAcquire(ProductionSlotLock.PathFor(_root, "default")))
            await RetrainingTurn.RunAsync(Context());
        Assert.True(Directory.Exists(left));

        await RetrainingTurn.RunAsync(Context());
        Assert.False(Directory.Exists(left));
        Assert.True(Directory.Exists(production));
    }

    [Fact]
    public async Task A_label_being_written_when_the_turn_starts_is_read_by_it()
    {
        var context = Context();
        await context.Store.SaveAsync("default", new ExperimentData
        {
            ModelName = "default",
            ExperimentId = "exp-001",
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "binary-classification",
            Config = new ExperimentConfig { DataFile = "train.csv", LabelColumn = "y", Metric = "accuracy", TimeLimitSeconds = 60, TestSplit = 0.2 },
            Metrics = new Dictionary<string, double> { ["accuracy"] = 0.9 },
        });
        var production = Path.Combine(_root, "models", "default", "production");
        Directory.CreateDirectory(production);
        File.WriteAllText(Path.Combine(production, ExperimentLayout.MetadataFileName),
            """{"modelName":"default","experimentId":"exp-001","task":"binary-classification","labelColumn":"y","metrics":{"accuracy":0.9}}""");

        var held = await ExclusiveFileLock.AcquireAsync(ExclusiveFileLock.PathFor(_root, LineAppend.Feedback));
        var stamped = DateTimeOffset.UtcNow;
        await Task.Delay(20);
        var turn = RetrainingTurn.RunAsync(context);
        await Task.Delay(500);
        var day = Path.Combine(_root, ".mloop", "feedback", "default", TimestampKeys.Day(stamped) + ".jsonl");
        Directory.CreateDirectory(Path.GetDirectoryName(day)!);
        await File.AppendAllTextAsync(day,
            $$"""{"predictionId":"p-1","modelName":"default","experimentId":"exp-001","predictedValue":"1","actualValue":"1","timestamp":"{{stamped:O}}"}""" + "\n");
        held.Dispose();
        var record = await turn;

        Assert.True(record.StartedAt > stamped);
        Assert.Equal((TurnOutcomes.Kept, 1), (record.Outcome, record.Evidence?.LabeledRows));
    }

    private TurnContext Context()
    {
        var fileSystem = new FileSystemManager();
        var discovery = new FixedRoot(_root);
        var store = new ExperimentStore(fileSystem, discovery);
        return new TurnContext(_root, "default", _ => Task.FromResult(Declared()), store, new ModelRegistry(fileSystem, discovery, store), new DatasetDiscovery(fileSystem),
            (_, _) => throw new InvalidOperationException("no training in these turns"));
    }

    private static MLoopConfig Declared() => new()
    {
        Models = { ["default"] = new ModelDefinition { Task = "binary-classification", Label = "y" } },
    };

    private sealed class FixedRoot(string root) : IProjectDiscovery
    {
        public string FindRoot() => root;
        public string FindRoot(string startingDirectory) => root;
        public bool IsProjectRoot(string path) => string.Equals(Path.GetFullPath(path), root, StringComparison.Ordinal);
        public void EnsureProjectRoot() { }
        public string GetMLoopDirectory(string projectRoot) => Path.Combine(projectRoot, ".mloop");
    }
}
