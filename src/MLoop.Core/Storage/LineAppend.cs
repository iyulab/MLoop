using System.Text;

namespace MLoop.Core.Storage;

/// <summary>
/// Appends lines to a JSONL file that other processes append to as well — <c>serve</c>, <c>predict --log</c> and <c>feedback add</c> each
/// write the same day-files with writers of their own. .NET opens a file for appending by seeking to its end once (no <c>O_APPEND</c> on
/// Unix), so two processes appending at once write over each other's bytes: measured, two writers tore 24 of 9,600 log lines and 8 of
/// 1,200 feedback lines on macOS. Each append is therefore made under a cross-process lock of the store
/// (<see cref="ExclusiveFileLock"/>, <c>.mloop/temp/locks/&lt;store&gt;.lock</c>), which also orders appends inside one process.
/// <para>An append is whole or not there: what a full disk cut short is taken back, and a line some earlier process left without its end
/// is closed first, so that the next line does not become part of it.</para>
/// </summary>
public static class LineAppend
{
    /// <summary>The lock of the prediction logs (<c>.mloop/logs</c>).</summary>
    public const string PredictionLogs = "prediction-logs";

    /// <summary>The lock of the feedback (<c>.mloop/feedback</c>).</summary>
    public const string Feedback = "feedback";

    /// <summary>Appends each text of <paramref name="byFile"/> (whole lines) to its file, under the lock of <paramref name="store"/>.</summary>
    /// <param name="projectRoot">The project the lock belongs to.</param>
    /// <param name="store">The lock's name.</param>
    /// <param name="byFile">The files and what each gets.</param>
    /// <param name="flushToDisk">Waits until the system has the lines on the disk, for a record that must survive the machine going down.</param>
    /// <param name="cancellationToken">Stops the wait for the lock; a line begun is finished.</param>
    public static Task AppendAsync(
        string projectRoot, string store, IEnumerable<(string Path, string Text)> byFile, bool flushToDisk = false, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(byFile);
        return AppendAsync(projectRoot, store, () => byFile, flushToDisk, cancellationToken);
    }

    /// <summary>
    /// Appends what <paramref name="byFile"/> gives once the lock is held. Lines that state when they were written take the time there:
    /// after <see cref="SettleAsync"/> a reader then has every line stamped before it asked. A time taken before the lock is as old as the
    /// wait for it, and a reader in between never sees that line in the window its time says.
    /// </summary>
    public static async Task AppendAsync(
        string projectRoot, string store, Func<IEnumerable<(string Path, string Text)>> byFile, bool flushToDisk = false, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(byFile);
        using var held = await ExclusiveFileLock.AcquireAsync(ExclusiveFileLock.PathFor(projectRoot, store), cancellationToken: cancellationToken)
            .ConfigureAwait(false);
        foreach (var (path, text) in byFile())
        {
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(path)!);
            AppendWhole(path, text, flushToDisk);
        }
    }

    /// <summary>Waits until the appends to <paramref name="store"/> that have begun are done.</summary>
    /// <exception cref="IOException">One of them has not ended within <see cref="ExclusiveFileLock.DefaultTimeout"/>.</exception>
    public static async Task SettleAsync(string projectRoot, string store, CancellationToken cancellationToken = default)
    {
        using var held = await ExclusiveFileLock.AcquireAsync(ExclusiveFileLock.PathFor(projectRoot, store), cancellationToken: cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>
    /// Opens a file this class appends to for reading, while appends go on. <c>new StreamReader(path)</c> and <c>File.ReadLines</c> share the file
    /// for reading only: on Windows they are refused while an append has it open, and refuse the append while they have it.
    /// </summary>
    /// <exception cref="IOException">Another program holds the file for itself and has not let go of it within about a second.</exception>
    public static async Task<StreamReader> OpenToReadAsync(string path, CancellationToken cancellationToken = default)
    {
        for (var attempt = 1; ; attempt++)
        {
            try
            {
                return new StreamReader(new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete), Encoding.UTF8);
            }
            catch (IOException ex) when (attempt < 10 && ex is not (FileNotFoundException or DirectoryNotFoundException))
            {
                await Task.Delay(100, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    private static void AppendWhole(string path, string text, bool flushToDisk)
    {
        using var stream = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read, bufferSize: 0);
        var end = stream.Seek(0, SeekOrigin.End);
        var bytes = Encoding.UTF8.GetBytes(EndsInsideALine(stream, end) ? "\n" + text : text);
        try
        {
            stream.Write(bytes);
            if (flushToDisk)
                stream.Flush(flushToDisk: true);
        }
        catch (IOException)
        {
            try { stream.SetLength(end); }
            catch (IOException) { /* what is left is closed by the next append */ }
            throw;
        }
    }

    private static bool EndsInsideALine(FileStream stream, long end)
    {
        if (end == 0)
            return false;
        stream.Seek(end - 1, SeekOrigin.Begin);
        return stream.ReadByte() != '\n';
    }

    /// <summary>Appends <paramref name="text"/> (whole lines) to <paramref name="path"/>, under the lock of <paramref name="store"/>.</summary>
    public static Task AppendAsync(string projectRoot, string store, string path, string text, bool flushToDisk = false, CancellationToken cancellationToken = default) =>
        AppendAsync(projectRoot, store, [(path, text)], flushToDisk, cancellationToken);
}
