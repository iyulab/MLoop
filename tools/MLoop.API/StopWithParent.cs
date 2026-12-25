using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;

namespace MLoop.API;

/// <summary>
/// Stops this server when the <c>mloop serve</c> that started it is gone. A stop sent to that command is passed on, but one killed outright
/// (SIGKILL, the out-of-memory killer) runs nothing to pass it on: the server stayed behind, holding its port and its project. Unix only —
/// on Windows the command holds the server in a job the system ends with it.
/// </summary>
/// <remarks>
/// A process whose parent ends is given another one, so a changed parent says it without asking whether a process id, which may be used
/// again, still runs. The command names itself in <see cref="Option"/>; a server started any other way, or in the background, has no such
/// option and is not watched.
/// </remarks>
public sealed class StopWithParent(int startedBy, IHostApplicationLifetime lifetime, ILogger<StopWithParent> logger) : BackgroundService
{
    /// <summary>The option <c>mloop serve</c> starts a foreground server with: its own process id.</summary>
    public const string Option = "started-by";

    private static readonly TimeSpan Interval = TimeSpan.FromSeconds(1);

    // Read when the server is built, so a parent that ends during startup is a change too.
    private readonly int _parent = getppid();

    /// <summary>The process id given in <paramref name="configuration"/>, when there is one to watch on this system.</summary>
    public static int? StartedBy(IConfiguration configuration) =>
        !OperatingSystem.IsWindows() && int.TryParse(configuration[Option], NumberStyles.None, CultureInfo.InvariantCulture, out var id) && id > 0 ? id : null;

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        // Gone before this process could note its parent. The parent need not be the command itself: `dotnet` may be a script that runs it.
        var gone = _parent != startedBy && !Runs(startedBy);
        using var timer = new PeriodicTimer(Interval);
        try
        {
            while (!gone && await timer.WaitForNextTickAsync(stoppingToken))
                gone = getppid() != _parent;
        }
        catch (OperationCanceledException)
        {
            return;
        }
        logger.LogWarning("The mloop serve that started this server (process {ProcessId}) is gone; the server stops", startedBy);
        lifetime.StopApplication();
    }

    private static bool Runs(int processId)
    {
        try
        {
            using var process = Process.GetProcessById(processId);
            return !process.HasExited;
        }
        catch (ArgumentException)
        {
            return false;
        }
    }

    [DllImport("libc")]
    private static extern int getppid();
}
