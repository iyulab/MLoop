using AwesomeAssertions;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;
using MLoop.Ops.Services;

namespace MLoop.Ops.Tests;

/// <summary>
/// An image-anomaly answer is a score — a distance from the normal pictures — and the model makes no normal/anomalous decision. Feedback that
/// says «anomalous» is never «the same» as a number, so it is not read as accuracy: read so, every model would sit at 0 % and be retrained.
/// </summary>
public class ImageAnomalyFeedbackTests : IDisposable
{
    private readonly string _testDir = Path.Combine(Path.GetTempPath(), $"mloop-image-anomaly-feedback-{Guid.NewGuid():N}");
    private readonly FileFeedbackCollector _collector;
    private readonly FilePredictionLogger _logger;

    public ImageAnomalyFeedbackTests()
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

    [Fact]
    public async Task Feedback_on_scores_is_not_an_accuracy_and_does_not_recommend_retraining()
    {
        // As the server logs them: the picture's hash as the input, the score as the output.
        for (var i = 0; i < 40; i++)
        {
            var id = PredictionIds.New();
            await _logger.LogBatchAsync("parts", "exp-001",
            [
                new PredictionLogEntry("parts", "exp-001", new Dictionary<string, object> { ["imageSha256"] = $"{i:x64}" }, 0.1 + i / 100.0,
                    null, DateTimeOffset.UtcNow, id),
            ]);
            await _collector.RecordFeedbackAsync(id, i % 2 == 0 ? "anomalous" : "normal");
        }

        var trigger = new FeedbackBasedTrigger(
            _collector,
            (_, _) => Task.FromResult<string?>("exp-001"),
            (_, _) => Task.FromResult<string?>("image-anomaly"),
            (_, _) => Task.FromResult<double?>(null));

        var result = await trigger.EvaluateAsync("parts", [RetrainingDefaults.Accuracy(), RetrainingDefaults.ErrorRise()]);

        result.ShouldRetrain.Should().BeFalse();
        var accuracy = result.ConditionResults[0];
        accuracy.Applies.Should().BeFalse();
        accuracy.Details.Should().Contain("Accuracy does not apply").And.Contain("image-anomaly");
        var errorRise = result.ConditionResults[1];
        errorRise.Applies.Should().BeFalse();
        errorRise.Details.Should().Contain("an image-anomaly score is a distance");
        (await _collector.CalculateMetricsAsync("parts", experimentId: "exp-001", valueAnswers: true)).Accuracy.Should().BeNull();
    }
}
