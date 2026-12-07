using AwesomeAssertions;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;
using MLoop.Ops.Interfaces;
using MLoop.Ops.Services;

namespace MLoop.Ops.Tests;

/// <summary>
/// <c>error_change</c>: the feedback error of a value answer, read in the order the answers were given through a change detector, is met
/// when the most recent change found was for the worse — read from what is recorded, whatever order the labels arrived in, by weight.
/// </summary>
public class ErrorChangeTests : IDisposable
{
    private static readonly DateTimeOffset Start = new(2026, 2, 1, 0, 0, 0, TimeSpan.Zero);
    private static readonly RetrainingCondition Change = RetrainingDefaults.ErrorChange();
    private readonly string _testDir = Path.Combine(Path.GetTempPath(), $"mloop-error-change-{Guid.NewGuid():N}");
    private readonly FileFeedbackCollector _collector;
    private readonly FilePredictionLogger _logger;

    public ErrorChangeTests()
    {
        Directory.CreateDirectory(_testDir);
        _collector = new FileFeedbackCollector(_testDir);
        _logger = new FilePredictionLogger(_testDir);
    }

    public void Dispose()
    {
        try
        {
            Directory.Delete(_testDir, recursive: true);
        }
        catch (IOException)
        {
            // A temp directory a test leaves behind is not the test's result.
        }
    }

    private FeedbackBasedTrigger TriggerFor(string task, double? heldOutRmse) => new(
        _collector,
        (_, _) => Task.FromResult<string?>("exp-001"),
        (_, _) => Task.FromResult<string?>(task),
        (_, _) => Task.FromResult(heldOutRmse));

    private sealed record Row(double Error, double? Weight = null, int? Minute = null);

    /// <summary>Logs one answer per row — answered a minute apart unless the row names its minute, the answer 100 + index, the actual value
    /// the answer plus the error — then records the feedback in <paramref name="labelOrder"/> (default: as answered).</summary>
    private async Task Feedback(IReadOnlyList<Row> rows, IEnumerable<int>? labelOrder = null)
    {
        var entries = rows.Select((row, i) => new PredictionLogEntry("reg", "exp-001", new Dictionary<string, object> { ["x"] = i }, 100.0 + i,
            null, Start.AddMinutes(row.Minute ?? i), $"p{i:D5}")).ToList();
        await _logger.LogBatchAsync("reg", "exp-001", entries);
        await _collector.RecordFeedbackBatchAsync([.. (labelOrder ?? Enumerable.Range(0, rows.Count))
            .Select(i => new FeedbackRow(i + 1, $"p{i:D5}", 100.0 + i + rows[i].Error, Weight: rows[i].Weight))]);
    }

    private static IEnumerable<Row> Errors(int count, double size) => Enumerable.Range(0, count).Select(i => new Row(i % 2 == 0 ? size : -size));

    private async Task<ConditionResult> Check(string task = "regression", double? heldOutRmse = 1.0) =>
        (await TriggerFor(task, heldOutRmse).EvaluateAsync("reg", [Change])).ConditionResults.Single();

    [Fact]
    public async Task An_error_that_grew_while_in_production_is_met_whatever_order_its_labels_arrived_in()
    {
        await Feedback([.. Errors(100, 0.3), .. Errors(100, 3.0)], labelOrder: Enumerable.Range(0, 200).Reverse());

        var r = await Check();

        r.IsMet.Should().BeTrue();
        r.Applies.Should().BeTrue();
        r.CurrentValue.Should().Be(200);
        r.Details.Should().Contain("changed for the worse").And.Contain("200 feedback in the order the answers were given");
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(1.0)]
    [InlineData(5.0)]
    [InlineData(double.NaN)]
    public async Task A_threshold_that_is_not_a_probability_is_refused_by_the_condition_not_thrown(double delta)
    {
        await Feedback([.. Errors(100, 0.3), .. Errors(100, 3.0)]);

        var r = (await TriggerFor("regression", 1.0).EvaluateAsync("reg", [Change with { Threshold = delta }])).ConditionResults.Single();

        r.IsMet.Should().BeFalse();
        r.Details.Should().Contain("a probability between 0 and 1");
    }

    [Fact]
    public async Task An_error_that_came_back_down_is_not_met()
    {
        await Feedback([.. Errors(100, 0.3), .. Errors(100, 3.0), .. Errors(200, 0.3)]);

        var r = await Check();

        r.IsMet.Should().BeFalse();
        r.Details.Should().Contain("most recent change was for the better");
    }

    [Fact]
    public async Task An_error_that_did_not_change_is_not_met_however_large()
    {
        // A gap from the first answer is error_rise's to see: no stretch was better.
        await Feedback([.. Errors(200, 3.0)]);

        var r = await Check();

        r.IsMet.Should().BeFalse();
        r.Details.Should().StartWith("No change in the error");
    }

    [Fact]
    public async Task A_file_scored_at_one_instant_is_read_in_the_order_of_its_ids_hash_not_its_rows()
    {
        // The rows sorted by their error: answered a minute apart they read as a rise; answered at one instant they are put in the order of a
        // hash of their ids, which owes nothing to the file.
        var sorted = Enumerable.Range(0, 300).Select(i => 3.0 * i / 300).ToList();

        await Feedback([.. sorted.Select(e => new Row(e))]);
        (await Check()).IsMet.Should().BeTrue("the same rows answered over time do rise — the check below would otherwise prove nothing");

        Directory.Delete(_testDir, recursive: true);
        await Feedback([.. sorted.Select(e => new Row(e, Minute: 0))]);
        (await Check()).IsMet.Should().BeFalse();
    }

    [Fact]
    public async Task A_change_of_which_answers_get_labelled_is_not_a_change_of_the_model_when_the_weights_record_it()
    {
        // The population alternates a small and a large error throughout. From the 300th answer on, every large error is labelled and one
        // small error in four, each counting 4 — the labelled stream's plain mean jumps, its weighted mean does not.
        List<Row> Labelled(bool recordWeights)
        {
            var rows = new List<Row>();
            for (var i = 0; i < 900; i++)
            {
                var large = i % 2 == 1;
                if (i < 300)
                    rows.Add(new Row(large ? 3.0 : 0.3, recordWeights ? 1.0 : null, i));
                else if (large)
                    rows.Add(new Row(3.0, recordWeights ? 1.0 : null, i));
                else if (i / 2 % 4 == 0)
                    rows.Add(new Row(0.3, recordWeights ? 4.0 : null, i));
            }
            return rows;
        }

        await Feedback(Labelled(recordWeights: false));
        (await Check()).IsMet.Should().BeTrue("without the weights the labelling change reads as a change — the limit the guide states");

        Directory.Delete(_testDir, recursive: true);
        await Feedback(Labelled(recordWeights: true));
        (await Check()).IsMet.Should().BeFalse();
    }

    [Fact]
    public async Task Too_few_rows_are_not_judged_and_feedback_without_the_answers_time_is_left_out_and_counted()
    {
        await Feedback([.. Errors(20, 0.3)]);
        var day = Path.Combine(_testDir, ".mloop", "feedback", "reg");
        await File.AppendAllLinesAsync(Path.Combine(day, $"{DateTimeOffset.UtcNow:yyyy-MM-dd}.jsonl"), Enumerable.Range(0, 15).Select(i =>
            $$"""{"predictionId":"old{{i}}","modelName":"reg","experimentId":"exp-001","predictedValue":1,"actualValue":4,"timestamp":"{{DateTimeOffset.UtcNow.AddSeconds(-i):O}}"}"""));

        var r = await Check();

        r.IsMet.Should().BeFalse();
        r.CurrentValue.Should().Be(20);
        r.Details.Should().Contain("15 recorded before feedback carried the time of its answer are left out")
            .And.Contain($"too few to judge (needs {ErrorChange.MinimumRows})");
    }

    [Theory]
    [InlineData("binary-classification")]
    [InlineData("multiclass-classification")]
    public async Task A_class_answer_is_not_read_and_says_so(string task)
    {
        var r = await Check(task);

        r.Applies.Should().BeFalse();
        r.IsMet.Should().BeFalse();
        r.Details.Should().Contain("does not apply").And.Contain("class or a text");
    }

    [Fact]
    public async Task A_value_model_that_recorded_no_held_out_error_has_no_scale_to_read_on()
    {
        await Feedback([.. Errors(100, 0.3), .. Errors(100, 3.0)]);

        var r = await Check(heldOutRmse: null);

        r.Applies.Should().BeFalse();
        r.Details.Should().Contain("recorded no RMSE on its held-out rows");
    }

    [Fact]
    public void The_condition_is_a_default_every_surface_reads_and_its_confidence_is_the_measured_one()
    {
        RetrainingDefaults.All.Should().ContainSingle(c => c.Type == ConditionType.ErrorChange && c.Name == RetrainingDefaults.ErrorChangeName);
        RetrainingDefaults.ErrorChange().Threshold.Should().Be(0.002);
    }

    [Fact]
    public void Answers_of_one_instant_are_ordered_by_a_hash_that_does_not_depend_on_the_process()
    {
        IReadOnlyList<ValueErrorRow> rows = [new("b", Start, 1, 1), new("a", Start, 2, 1), new("z", Start.AddMinutes(-1), 3, 1), new("u", null, 4, 1)];

        var ordered = ErrorChange.InAnswerOrder(rows).Select(r => r.PredictionId).ToList();

        // SHA-256("a") = ca978112…, SHA-256("b") = 3e23e816…: "b" before "a" at the same instant; the earlier answer first; the untimed one out.
        ordered.Should().Equal("z", "b", "a");
    }
}
