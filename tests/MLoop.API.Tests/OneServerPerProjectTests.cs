using System.Net;
using Microsoft.Extensions.DependencyInjection;
using MLoop.API;

namespace MLoop.API.Tests;

/// <summary>
/// A project has one server. The job store cannot tell a job the previous server left running from one another server is running
/// now (<see cref="TrainingJobStore"/> marks it interrupted), and every server's runner takes the queued jobs — so a second server on
/// the same project would fail the first's running job and train its queued ones a second time.
/// </summary>
public class OneServerPerProjectTests
{
    [Fact]
    public async Task A_second_server_on_the_same_project_does_not_start()
    {
        using var first = new TestWebApplicationFactory { ClaimsProject = true };
        var firstClient = first.CreateClient();
        Assert.Equal(HttpStatusCode.OK, (await firstClient.GetAsync("/health")).StatusCode);

        using var second = new ServerOn(first.TestProjectRoot);
        var exitCode = Environment.ExitCode;
        try
        {
            // The entry point logs the refusal and ends without a server; the factory has nothing to start.
            Assert.Throws<InvalidOperationException>(() => second.CreateClient());
        }
        finally
        {
            Environment.ExitCode = exitCode; // the refused entry point set the exit code of the process it runs in — here, the test host
        }
        Assert.Equal(HttpStatusCode.OK, (await firstClient.GetAsync("/health")).StatusCode);

        // The refusal names the server that holds the project.
        var refusal = Assert.Throws<InvalidOperationException>(() => ServeInstance.Claim(first.TestProjectRoot, "http://localhost:5001"));
        Assert.Contains("already serves this project", refusal.Message, StringComparison.Ordinal);
        Assert.Contains($"process {Environment.ProcessId}", refusal.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Once_the_first_server_stops_another_starts()
    {
        var root = Path.Combine(Path.GetTempPath(), $"mloop-test-{Guid.NewGuid()}");
        var first = new ServerOn(root);
        Assert.Equal(HttpStatusCode.OK, (await first.CreateClient().GetAsync("/health")).StatusCode);
        // Stop the host without deleting the project the next server opens.
        await ((IAsyncDisposable)first.Services.GetRequiredService<Microsoft.Extensions.Hosting.IHost>()).DisposeAsync();

        using var next = new ServerOn(root);
        Assert.Equal(HttpStatusCode.OK, (await next.CreateClient().GetAsync("/health")).StatusCode);
    }

    private sealed class ServerOn : TestWebApplicationFactory
    {
        public ServerOn(string projectRoot) : base(projectRoot) => ClaimsProject = true;
    }

}
