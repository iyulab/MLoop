using MLoop.Core.Diagnostics;

namespace MLoop.Ops;

/// <summary>
/// What the model lifecycle says while it works: a warning (something the caller should know about the answer) or narration. The
/// libraries say it here as plain text; the program that hosts them decides where it goes with <see cref="Use"/> — the command line
/// renders it and puts warnings in its <c>--json</c> document, the server logs it. Until a host decides, nothing is written: a library
/// does not own the process's streams. <see cref="Collect"/> works either way.
/// </summary>
public static class Notices
{
    private static Action<string> _warn = _ => { };
    private static Action<string> _narrate = _ => { };
    private static Action<string, Exception?> _error = (_, _) => { };

    // The collection open in this async flow, if any — flows into Task.Run and awaits, and not into another
    // request's flow, which is what lets a server keep one job's warnings apart from the rest of its traffic.
    private static readonly AsyncLocal<WarningCollection?> CurrentCollection = new();

    /// <summary>Where warnings, narration and the failures of a project's own scripts go in this process. All receive plain text.</summary>
    public static void Use(Action<string> warn, Action<string> narrate, Action<string, Exception?> error) =>
        (_warn, _narrate, _error) = (warn, narrate, error);

    /// <summary>A step that failed without failing the work around it — a hook or a metric script, for one.</summary>
    public static void Error(string text, Exception? exception = null) => _error(text, exception);

    public static void Warn(string text)
    {
        text = WithoutOwnWarningSign(text);
        _warn(text);
        Record(text);
    }

    /// <summary>A line about the work, or a warning when the line is marked as one by MLoop.Core (<see cref="CoreMessage"/>).</summary>
    public static void Narrate(string line)
    {
        if (CoreMessage.TryReadWarning(line, out var warning))
            Warn(warning);
        else
            _narrate(line);
    }

    /// <summary>Adds a warning the host itself has shown to the collections open in this flow.</summary>
    public static void Record(string text) => CurrentCollection.Value?.Add(text);

    /// <summary>
    /// Collects every warning raised from here on in this async flow — the work it awaits and the tasks it starts included — until the
    /// collection is disposed. A collection opened inside another also adds to the outer one.
    /// </summary>
    public static WarningCollection Collect()
    {
        var collection = new WarningCollection(CurrentCollection.Value);
        CurrentCollection.Value = collection;
        return collection;
    }

    /// <summary>
    /// The message without a warning sign of its own at the start (<c>⚠</c>, <c>⚠️</c>): this seam already
    /// says «Warning:», and the many messages written with a sign read <c>Warning: ⚠ …</c> — two layers
    /// adding the same decoration, which the release walk counts as a defect. Other leading symbols
    /// (a severity colour) say something the prefix does not and stay.
    /// </summary>
    public static string WithoutOwnWarningSign(string message)
    {
        var trimmed = message.TrimStart();
        if (!trimmed.StartsWith('⚠'))
            return message;
        trimmed = trimmed[1..];
        if (trimmed.StartsWith('\uFE0F'))
            trimmed = trimmed[1..];
        return trimmed.TrimStart();
    }

    /// <summary>The warnings raised while the collection was open, as plain text.</summary>
    public sealed class WarningCollection : IDisposable
    {
        private readonly List<string> _warnings = [];
        private readonly WarningCollection? _outer;
        private bool _disposed;

        internal WarningCollection(WarningCollection? outer) => _outer = outer;

        public IReadOnlyList<string> Warnings
        {
            get
            {
                lock (_warnings)
                    return [.. _warnings];
            }
        }

        internal void Add(string warning)
        {
            lock (_warnings)
                _warnings.Add(warning);
            _outer?.Add(warning);
        }

        public void Dispose()
        {
            if (_disposed)
                return;
            _disposed = true;
            if (ReferenceEquals(CurrentCollection.Value, this))
                CurrentCollection.Value = _outer;
        }
    }
}
