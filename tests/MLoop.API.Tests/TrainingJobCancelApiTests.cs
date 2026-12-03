using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using MLoop.API;

namespace MLoop.API.Tests;

/// <summary>
/// <c>DELETE /jobs/{id}</c> stops a running training job: the job ends <c>Cancelled</c>, production is not touched, the
/// server goes on to train the next job and keeps answering predictions — a cancelled job takes nothing down with it.
/// </summary>
public class TrainingJobCancelApiTests : IClassFixture<TestWebApplicationFactory>
{
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public TrainingJobCancelApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private void WriteTable(string name, int rows)
    {
        var csv = new StringBuilder("a,b,c,y\n");
        var rng = new Random(11);
        for (var i = 0; i < rows; i++)
        {
            double a = rng.NextDouble(), b = rng.NextDouble(), c = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{a:F4},{b:F4},{c:F4},{(a + 0.5 * b + 0.1 * rng.NextDouble() > 0.8 ? "yes" : "no")}\n");
        }
        File.WriteAllText(Path.Combine(_factory.TestProjectRoot, "datasets", name), csv.ToString());
    }

    private async Task<string> StartAsync(string model, string data, int seconds, int? maxTrials = null)
    {
        var started = await _client.PostAsJsonAsync("/train", new
        {
            dataFile = $"datasets/{data}",
            labelColumn = "y",
            task = "binary-classification",
            name = model,
            timeLimitSeconds = seconds,
            maxTrials,
        });
        Assert.True(started.StatusCode == HttpStatusCode.Accepted, await started.Content.ReadAsStringAsync());
        return JsonDocument.Parse(await started.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString()!;
    }

    private async Task<JsonElement> JobAsync(string id) =>
        JsonDocument.Parse(await _client.GetStringAsync($"/jobs/{id}")).RootElement.Clone();

    private async Task<JsonElement> WaitAsync(string id, Func<string, bool> until, int seconds = 180)
    {
        var job = await JobAsync(id);
        for (var i = 0; i < seconds * 4 && !until(job.GetProperty("status").GetString()!); i++)
        {
            await Task.Delay(250);
            job = await JobAsync(id);
        }
        return job;
    }

    [Fact]
    public async Task A_running_job_is_cancelled_and_the_next_job_trains_and_serves()
    {
        WriteTable("cancel.csv", 3000);

        // A: a search with minutes of budget, stopped as soon as it is running (a search can end early once its candidates
        // are spent, so waiting longer would make the test depend on the machine).
        var a = await StartAsync("cancel-a", "cancel.csv", seconds: 300);
        var running = await WaitAsync(a, s => s != "Queued");
        Assert.Equal("Running", running.GetProperty("status").GetString());

        var cancel = await _client.DeleteAsync($"/jobs/{a}");
        var cancelBody = await cancel.Content.ReadAsStringAsync();
        Assert.True(cancel.StatusCode == HttpStatusCode.Accepted, cancelBody);
        Assert.Equal("Running", JsonDocument.Parse(cancelBody).RootElement.GetProperty("status").GetString());
        Assert.True(JsonDocument.Parse(cancelBody).RootElement.TryGetProperty("cancelRequestedAt", out var asked)
                    && asked.ValueKind == JsonValueKind.String, cancelBody);

        var ended = await WaitAsync(a, s => s is not ("Queued" or "Running"));
        Assert.Equal("Cancelled", ended.GetProperty("status").GetString());
        Assert.Contains("production unchanged", ended.GetProperty("statusMessage").GetString());
        Assert.False(Directory.Exists(Path.Combine(_factory.TestProjectRoot, "models", "cancel-a", "production")),
            "a cancelled job promoted its model");

        // Asking again changes nothing.
        var again = await _client.DeleteAsync($"/jobs/{a}");
        Assert.Equal(HttpStatusCode.OK, again.StatusCode);
        Assert.Equal("Cancelled", JsonDocument.Parse(await again.Content.ReadAsStringAsync()).RootElement.GetProperty("status").GetString());

        // B: the server trains the next job and serves its model.
        var b = await StartAsync("cancel-b", "cancel.csv", seconds: 10, maxTrials: 3);
        var done = await WaitAsync(b, s => s is not ("Queued" or "Running"));
        Assert.True(done.GetProperty("status").GetString() == "Completed", done.GetRawText());

        var predict = await _client.PostAsJsonAsync("/predict?name=cancel-b", new { a = 0.9, b = 0.8, c = 0.1 });
        Assert.True(predict.StatusCode == HttpStatusCode.OK, await predict.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task A_job_deciding_its_promotion_answers_409_and_completes()
    {
        var jobs = (TrainingJobStore)_factory.Services.GetService(typeof(TrainingJobStore))!;
        var id = jobs.CreateJob(new TrainingJobRequest("datasets/cancel.csv", "y", "binary-classification", Name: "cancel-late"));
        Assert.True(jobs.TryStart(id, "Training started"));
        Assert.True(jobs.TryBeginFinishing(id));

        var response = await _client.DeleteAsync($"/jobs/{id}");

        Assert.Equal(HttpStatusCode.Conflict, response.StatusCode);
        Assert.Contains("deciding its promotion", await response.Content.ReadAsStringAsync());
        Assert.Equal(JobStatus.Running, jobs.GetJob(id)!.Status);
        Assert.Null(jobs.GetJob(id)!.CancelRequestedAt);
    }

    [Fact]
    public async Task An_unknown_job_is_a_404()
    {
        var response = await _client.DeleteAsync("/jobs/job-none");

        Assert.Equal(HttpStatusCode.NotFound, response.StatusCode);
    }
}
