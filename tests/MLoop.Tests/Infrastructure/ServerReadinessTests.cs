using System;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Threading.Tasks;
using MLoop.CLI.Infrastructure;
using Xunit;

namespace MLoop.Tests.Infrastructure;

/// <summary>
/// <c>mloop serve</c> says a server started only once it answers: a port another process holds is refused before
/// starting — in the moments the new server lives there, the other one answers in its name — and a server that exits
/// while binding is not reported as running.
/// </summary>
public class ServerReadinessTests
{
    [Fact]
    public void APortAnotherProcessHolds_IsInUse_AndFreeOnceReleased()
    {
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        var port = ((IPEndPoint)listener.LocalEndpoint).Port;
        try
        {
            Assert.True(ServerReadiness.PortInUse("localhost", port));
            Assert.True(ServerReadiness.PortInUse("127.0.0.1", port));
        }
        finally
        {
            listener.Stop();
        }
        Assert.False(ServerReadiness.PortInUse("127.0.0.1", port));
    }

    [Fact]
    public void AListenerOnTheAnyAddress_IsFoundByConnecting_OnTheLoopbackAClientReaches()
    {
        var listener = new TcpListener(IPAddress.Any, 0);
        listener.Start();
        var port = ((IPEndPoint)listener.LocalEndpoint).Port;
        try
        {
            Assert.True(ServerReadiness.AcceptsConnections(IPAddress.Loopback, port));
            Assert.True(ServerReadiness.AcceptsConnections(IPAddress.Any, port));
        }
        finally
        {
            listener.Stop();
        }
        Assert.False(ServerReadiness.AcceptsConnections(IPAddress.Loopback, port));
    }

    [Fact]
    public async Task AServerThatExitsBeforeAnswering_IsNotReady()
    {
        using var exited = Process.Start(new ProcessStartInfo("dotnet", "--version") { RedirectStandardOutput = true })!;
        await exited.WaitForExitAsync();

        Assert.False(await ServerReadiness.WaitUntilAnsweringAsync(exited, "127.0.0.1", FreePort(), TimeSpan.FromSeconds(5)));
    }

    [Fact]
    public async Task AServerAnsweringHealth_IsReady()
    {
        var port = FreePort();
        using var http = new HttpListener();
        http.Prefixes.Add($"http://127.0.0.1:{port}/");
        http.Start();
        // Answers every request, as a server does: one that answers once leaves the retries without an answer when the first try
        // is given up on, which a busy machine does.
        // Said by the test, not read from IsListening: on Windows Stop closes the listener's handle before that turns false.
        var stopping = false;
        var serving = Task.Run(async () =>
        {
            while (true)
            {
                try
                {
                    var context = await http.GetContextAsync();
                    context.Response.StatusCode = 200;
                    context.Response.Close();
                }
                catch (Exception) when (Volatile.Read(ref stopping))
                {
                    return;
                }
                catch (HttpListenerException)
                {
                    // The client gave up on this request.
                }
            }
        });

        Assert.True(await ServerReadiness.WaitUntilAnsweringAsync(Process.GetCurrentProcess(), "127.0.0.1", port, TimeSpan.FromSeconds(10)));
        Volatile.Write(ref stopping, true);
        http.Stop();
        await serving;
    }

    [Theory]
    [InlineData("*", "localhost")]
    [InlineData("0.0.0.0", "localhost")]
    [InlineData("::", "localhost")]
    [InlineData("[::1]", "[::1]")]
    [InlineData("::1", "[::1]")]
    [InlineData("127.0.0.1", "127.0.0.1")]
    [InlineData("localhost", "localhost")]
    public void AnyAddressBinds_AreProbedOnTheLoopback(string host, string probe)
        => Assert.Equal(probe, ServerReadiness.ProbeHost(host));

    private static int FreePort()
    {
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        var port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        return port;
    }
}
