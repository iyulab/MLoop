using System.Diagnostics;
using System.Text.Json;

namespace MLoop.API.Tests;

/// <summary>
/// The one wait for a training job. A server trains one job at a time, so a job also waits for the jobs of the tests before it: the limit is
/// generous, and running out of it says so — with the job as it stood — instead of reading as a job that did not complete.
/// </summary>
internal static class JobWait
{
    private static readonly TimeSpan Limit = TimeSpan.FromMinutes(5);

    /// <summary>The job once it has ended: <c>Completed</c>, <c>Failed</c> or <c>Cancelled</c>.</summary>
    public static Task<JsonElement> UntilDoneAsync(HttpClient client, string? jobId)
        => UntilAsync(client, jobId, status => status is "Completed" or "Failed" or "Cancelled");

    /// <summary>The job once it has ended, which must be as <c>Completed</c>.</summary>
    public static async Task<JsonElement> UntilCompletedAsync(HttpClient client, string? jobId)
    {
        var job = await UntilDoneAsync(client, jobId);
        Assert.True(job.GetProperty("status").GetString() == "Completed", job.GetRawText());
        return job;
    }

    /// <summary>The job once its status satisfies <paramref name="until"/>.</summary>
    public static async Task<JsonElement> UntilAsync(HttpClient client, string? jobId, Func<string, bool> until)
    {
        var waited = Stopwatch.StartNew();
        while (true)
        {
            using var document = JsonDocument.Parse(await client.GetStringAsync($"/jobs/{jobId}"));
            if (until(document.RootElement.GetProperty("status").GetString()!))
                return document.RootElement.Clone();
            if (waited.Elapsed > Limit)
                Assert.Fail($"Job {jobId} was still not there after {waited.Elapsed.TotalSeconds:F0} s: {document.RootElement.GetRawText()}");
            await Task.Delay(250);
        }
    }
}
