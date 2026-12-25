using System.Diagnostics;
using Microsoft.Extensions.Configuration;
using MLoop.API;

namespace MLoop.API.Tests;

/// <summary>
/// The server ends with the <c>mloop serve</c> that started it, also when that was killed and could pass no stop on. Run as real
/// processes: a shell stands in for the command, the server is the built one.
/// </summary>
public sealed class StopWithParentTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"mloop-parent-{Guid.NewGuid():N}");

    public StopWithParentTests() => Directory.CreateDirectory(Path.Combine(_root, ".mloop"));

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_server_ends_with_a_killed_parent_only_when_told_who_started_it(bool told)
    {
        Assert.SkipWhen(OperatingSystem.IsWindows(), "On Windows a job object ends the server.");

        // "$$" is the shell, which starts the server and waits, as the command does.
        var info = new ProcessStartInfo("/bin/sh") { WorkingDirectory = _root };
        info.ArgumentList.Add("-c");
        info.ArgumentList.Add($"dotnet \"$1\" --urls http://127.0.0.1:0 {(told ? "--started-by $$" : "")} >server.log 2>&1 & echo $! >server.pid; wait");
        info.ArgumentList.Add("serve");
        info.ArgumentList.Add(typeof(StopWithParent).Assembly.Location);
        info.Environment["MLOOP_PROJECT_ROOT"] = _root;
        info.Environment["ASPNETCORE_ENVIRONMENT"] = "Development";

        using var parent = Process.Start(info)!;
        Process? server = null;
        try
        {
            var holder = ServeInstance.HolderPath(_root);
            Assert.True(await UntilAsync(() => File.Exists(holder) || parent.HasExited, 60) && !parent.HasExited, Log());
            server = Process.GetProcessById(int.Parse(File.ReadAllText(Path.Combine(_root, "server.pid"))));

            parent.Kill();

            Assert.Equal(told, await UntilAsync(() => server.HasExited, told ? 45 : 5));
        }
        finally
        {
            if (!parent.HasExited) parent.Kill();
            if (server is { HasExited: false }) server.Kill();
            server?.WaitForExit(5000);
            server?.Dispose();
        }
    }

    [Fact]
    public void Nothing_is_watched_without_the_option()
    {
        Assert.Null(StopWithParent.StartedBy(new ConfigurationBuilder().Build()));
        Assert.Null(StopWithParent.StartedBy(new ConfigurationBuilder().AddCommandLine(["--started-by", "x"]).Build()));
    }

    private string Log()
    {
        var log = Path.Combine(_root, "server.log");
        return File.Exists(log) ? File.ReadAllText(log) : "no output";
    }

    private static async Task<bool> UntilAsync(Func<bool> met, int seconds)
    {
        for (var clock = Stopwatch.StartNew(); clock.Elapsed < TimeSpan.FromSeconds(seconds); await Task.Delay(200))
            if (met()) return true;
        return met();
    }
}
