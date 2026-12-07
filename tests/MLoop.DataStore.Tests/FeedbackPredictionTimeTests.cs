using AwesomeAssertions;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;

namespace MLoop.DataStore.Tests;

/// <summary>
/// Feedback carries the time its answer was given — the time of the prediction's log line — on both ways of recording it, and the error
/// rows a reading over time takes come from the same counted feedback as the error's summary.
/// </summary>
public class FeedbackPredictionTimeTests : IDisposable
{
    private static readonly DateTimeOffset Answered = new(2026, 3, 4, 5, 6, 7, TimeSpan.FromHours(9));
    private readonly string _testDir = Path.Combine(Path.GetTempPath(), $"mloop-feedback-time-{Guid.NewGuid():N}");
    private readonly FileFeedbackCollector _collector;
    private readonly FilePredictionLogger _logger;

    public FeedbackPredictionTimeTests()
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

    private async Task Answer(string id, double output, DateTimeOffset at) =>
        await _logger.LogBatchAsync("m", "exp-001",
        [
            new PredictionLogEntry("m", "exp-001", new Dictionary<string, object> { ["x"] = 1 }, output, null, at, id),
        ]);

    [Fact]
    public async Task One_entry_and_a_batch_both_record_when_the_answer_was_given()
    {
        await Answer("one", 10.0, Answered);
        await Answer("two", 20.0, Answered.AddMinutes(3));

        await _collector.RecordFeedbackAsync("one", 11.0);
        await _collector.RecordFeedbackBatchAsync([new FeedbackRow(1, "two", 22.0)]);

        var entries = await _collector.GetFeedbackAsync("m");
        entries.Single(e => e.PredictionId == "one").PredictedAt.Should().Be(Answered);
        entries.Single(e => e.PredictionId == "two").PredictedAt.Should().Be(Answered.AddMinutes(3));
        entries.Should().OnlyContain(e => e.Timestamp > e.PredictedAt);
    }

    [Fact]
    public async Task Feedback_written_before_entries_carried_the_time_reads_without_one()
    {
        var day = Path.Combine(_testDir, ".mloop", "feedback", "m");
        Directory.CreateDirectory(day);
        await File.WriteAllTextAsync(Path.Combine(day, "2026-03-04.jsonl"),
            """{"predictionId":"old","modelName":"m","experimentId":"exp-001","predictedValue":1.5,"actualValue":2.5,"timestamp":"2026-03-04T00:00:00+00:00"}""" + "\n");

        var entry = (await _collector.GetFeedbackAsync("m")).Single();

        entry.PredictionId.Should().Be("old");
        entry.PredictedAt.Should().BeNull();
    }

    [Fact]
    public async Task The_error_rows_are_the_counted_feedback_the_summary_is_read_from()
    {
        await Answer("a", 10.0, Answered);
        await Answer("b", 20.0, Answered.AddMinutes(1));
        await Answer("c", 30.0, Answered.AddMinutes(2));
        await _collector.RecordFeedbackAsync("a", 12.0, weight: 2);
        await _collector.RecordFeedbackAsync("b", 99.0);
        await _collector.RecordFeedbackAsync("b", 23.0);              // a correction: the latest entry stands
        await _collector.RecordFeedbackAsync("c", 30.0, weight: 0);   // weight zero counts for nothing

        var error = (await _collector.CalculateMetricsAsync("m", experimentId: "exp-001", valueAnswers: true)).ValueError!;

        error.Rows.Should().BeEquivalentTo(new[]
        {
            new ValueErrorRow("a", Answered, 4.0, 2.0),
            new ValueErrorRow("b", Answered.AddMinutes(1), 9.0, 1.0),
        });
        error.N.Should().Be(error.Rows.Count);
        error.MeanSquaredError.Should().BeApproximately((2 * 4.0 + 9.0) / 3, 1e-12);
    }
}
