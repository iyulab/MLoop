using MLoop.Core.Storage;

namespace MLoop.DataStore.Services;

/// <summary>
/// Appends lines to a JSONL file that other processes append to as well — <c>serve</c>, <c>predict --log</c> and <c>feedback add</c> each
/// write the same day-files with writers of their own. .NET opens a file for appending by seeking to its end once (no <c>O_APPEND</c> on
/// Unix), so two processes appending at once write over each other's bytes: measured, two writers tore 24 of 9,600 log lines and 8 of
/// 1,200 feedback lines on macOS. Each append is therefore made under a cross-process lock of the store
/// (<see cref="ExclusiveFileLock"/>, <c>.mloop/temp/locks/&lt;store&gt;.lock</c>), which also orders appends inside one process.
/// </summary>
internal static class LineAppend
{
    /// <summary>The lock of the prediction logs (<c>.mloop/logs</c>).</summary>
    public const string PredictionLogs = "prediction-logs";

    /// <summary>The lock of the feedback (<c>.mloop/feedback</c>).</summary>
    public const string Feedback = "feedback";

    /// <summary>Appends each text of <paramref name="byFile"/> (whole lines) to its file, under the lock of <paramref name="store"/>.</summary>
    public static async Task AppendAsync(
        string projectRoot, string store, IEnumerable<(string Path, string Text)> byFile, CancellationToken cancellationToken = default)
    {
        using var held = await ExclusiveFileLock.AcquireAsync(ExclusiveFileLock.PathFor(projectRoot, store), cancellationToken: cancellationToken)
            .ConfigureAwait(false);
        foreach (var (path, text) in byFile)
        {
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(path)!);
            await File.AppendAllTextAsync(path, text, cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>Appends <paramref name="text"/> (whole lines) to <paramref name="path"/>, under the lock of <paramref name="store"/>.</summary>
    public static Task AppendAsync(string projectRoot, string store, string path, string text, CancellationToken cancellationToken = default) =>
        AppendAsync(projectRoot, store, [(path, text)], cancellationToken);
}
