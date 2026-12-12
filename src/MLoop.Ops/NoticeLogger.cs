using MLoop.Extensibility.Preprocessing;

namespace MLoop.Ops;

/// <summary>
/// The logger handed to what the project itself runs — hooks, metric and preprocessing scripts — and to data preparation: each
/// message goes through <see cref="Notices"/>, so a warning becomes a warning of the <c>--json</c> document or the job it belongs
/// to, and the host decides where the rest lands. Debug detail goes nowhere.
/// </summary>
/// <remarks>One logger, one set of rules: seven commands had one of their own, and they disagreed on all of the above.</remarks>
public sealed class NoticeLogger : ILogger
{
    public void Debug(string message) { }
    public void Info(string message) => Notices.Narrate(message);
    public void Warning(string message) => Notices.Warn(message);
    public void Error(string message) => Notices.Error(message);
    public void Error(string message, Exception exception) => Notices.Error(message, exception);
}

/// <summary>A logger that says nothing — for a step whose output the command reports another way.</summary>
public sealed class SilentLogger : ILogger
{
    public static SilentLogger Instance { get; } = new();

    private SilentLogger() { }

    public void Debug(string message) { }
    public void Info(string message) { }
    public void Warning(string message) { }
    public void Error(string message) { }
    public void Error(string message, Exception exception) { }
}
