using System.Text.Json;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;

namespace MLoop.DataStore.Tests;

/// <summary>
/// Prediction logs and feedback are appended by more than one process — <c>serve</c>, <c>predict --log</c>, <c>feedback add</c> — each
/// with its own writer. Two writers over one project stand in for two processes: each line they append must arrive whole, and every one
/// of them must arrive.
/// </summary>
public class CrossProcessAppendTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"mloop-test-{Guid.NewGuid():N}");

    public CrossProcessAppendTests() => Directory.CreateDirectory(_root);

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { }
    }

    [Fact]
    public async Task Two_writers_appending_large_batches_at_once_lose_and_tear_no_line()
    {
        const int writers = 4, batches = 60, perBatch = 40;
        var loggers = new[] { new FilePredictionLogger(_root), new FilePredictionLogger(_root) };
        // Each row is long enough that a batch is several times a stream buffer: an append split into several writes can interleave.
        var text = new string('x', 300);
        var start = new TaskCompletionSource();
        var runs = Enumerable.Range(0, writers).Select(w => Task.Run(async () =>
        {
            await start.Task;
            var logger = loggers[w % loggers.Length];
            for (var b = 0; b < batches; b++)
            {
                var entries = Enumerable.Range(0, perBatch).Select(i => new PredictionLogEntry(
                    "default", "exp-001", new Dictionary<string, object> { ["w"] = w, ["b"] = b, ["i"] = i, ["t"] = text }, 1.0, null,
                    DateTimeOffset.UtcNow, Id: $"{w}-{b}-{i}"));
                await logger.LogBatchAsync("default", "exp-001", entries);
            }
        })).ToArray();
        start.SetResult();
        await Task.WhenAll(runs);

        var lines = Directory.EnumerateFiles(_root, "*.jsonl", SearchOption.AllDirectories).SelectMany(File.ReadLines).ToList();
        Assert.Equal(0, lines.Count(l => !Parses(l))); // every appended line arrives whole
        Assert.Equal(writers * batches * perBatch, lines.Count);
    }

    [Fact]
    public async Task Two_feedback_writers_appending_at_once_lose_no_entry()
    {
        const int writers = 4, perWriter = 300;
        // Feedback names logged predictions; log them first, one writer.
        await new FilePredictionLogger(_root).LogBatchAsync("default", "exp-001",
            Enumerable.Range(0, writers).SelectMany(w => Enumerable.Range(0, perWriter).Select(i => new PredictionLogEntry(
                "default", "exp-001", new Dictionary<string, object> { ["x"] = i }, "yes", null, DateTimeOffset.UtcNow, Id: $"p-{w}-{i}"))));
        var logged = Directory.EnumerateFiles(_root, "*.jsonl", SearchOption.AllDirectories).ToHashSet();
        var collectors = new[] { new FileFeedbackCollector(_root), new FileFeedbackCollector(_root) };
        var start = new TaskCompletionSource();
        var runs = Enumerable.Range(0, writers).Select(w => Task.Run(async () =>
        {
            await start.Task;
            for (var i = 0; i < perWriter; i++)
                await collectors[w % collectors.Length].RecordFeedbackAsync($"p-{w}-{i}", "yes", source: new string('s', 200));
        })).ToArray();
        start.SetResult();
        await Task.WhenAll(runs);

        var lines = Directory.EnumerateFiles(_root, "*.jsonl", SearchOption.AllDirectories).Where(f => !logged.Contains(f))
            .SelectMany(File.ReadLines).ToList();
        Assert.Equal(0, lines.Count(l => !Parses(l)));
        Assert.Equal(writers * perWriter, lines.Count);
    }

    private static bool Parses(string line)
    {
        try
        {
            using var _ = JsonDocument.Parse(line);
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }
}
