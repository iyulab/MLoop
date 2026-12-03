using MLoop.API;

namespace MLoop.API.Tests;

/// <summary>
/// What a cancellation does to a job's record: a queued job is cancelled at once and never starts, a running one is
/// marked and ends cancelled whatever the runner writes after, a job deciding its promotion finishes, an ended job is
/// left as it is — and a restart reads a job that was asked to stop as cancelled.
/// </summary>
public class TrainingJobCancelStoreTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"mloop-job-cancel-{Guid.NewGuid():N}");

    public TrainingJobCancelStoreTests() => Directory.CreateDirectory(_root);

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    private TrainingJobStore Open() => new(new ProjectRootPath(_root));

    private static TrainingJobRequest Request() => new("datasets/train.csv", "label", "binary-classification", Name: "churn");

    [Fact]
    public void A_queued_job_is_cancelled_at_once_and_never_starts()
    {
        var store = Open();
        var id = store.CreateJob(Request());

        Assert.Equal(CancelOutcome.Cancelled, store.RequestCancel(id));

        var job = store.GetJob(id)!;
        Assert.Equal(JobStatus.Cancelled, job.Status);
        Assert.NotNull(job.CompletedAt);
        Assert.NotNull(job.CancelRequestedAt);
        Assert.False(store.TryStart(id, "Training started"));
        Assert.Equal(JobStatus.Cancelled, store.GetJob(id)!.Status);
    }

    [Fact]
    public void A_running_job_is_marked_and_its_cancelled_end_is_not_overwritten()
    {
        var store = Open();
        var id = store.CreateJob(Request());
        Assert.True(store.TryStart(id, "Training started"));

        Assert.Equal(CancelOutcome.Requested, store.RequestCancel(id));
        Assert.Equal(JobStatus.Running, store.GetJob(id)!.Status);
        Assert.False(store.TryBeginFinishing(id));   // the runner's last check: it stops instead of promoting

        store.UpdateStatus(id, JobStatus.Cancelled, TrainingJobStore.CancelledMessage("exp-004"));
        store.UpdateStatus(id, JobStatus.Completed, "Training completed");

        var job = store.GetJob(id)!;
        Assert.Equal(JobStatus.Cancelled, job.Status);
        Assert.Contains("exp-004 is kept in staging and was not promoted", job.StatusMessage);
    }

    [Fact]
    public void A_job_deciding_its_promotion_is_not_cancelled()
    {
        var store = Open();
        var id = store.CreateJob(Request());
        store.TryStart(id, "Training started");
        Assert.True(store.TryBeginFinishing(id));

        Assert.Equal(CancelOutcome.TooLate, store.RequestCancel(id));
        Assert.Null(store.GetJob(id)!.CancelRequestedAt);
    }

    [Theory]
    [InlineData(JobStatus.Completed)]
    [InlineData(JobStatus.Failed)]
    public void An_ended_job_is_left_as_it_is(JobStatus ended)
    {
        var store = Open();
        var id = store.CreateJob(Request());
        store.TryStart(id, "Training started");
        store.UpdateStatus(id, ended, "done");

        Assert.Equal(CancelOutcome.AlreadyEnded, store.RequestCancel(id));
        Assert.Equal(CancelOutcome.AlreadyEnded, store.RequestCancel(id));
        Assert.Equal(ended, store.GetJob(id)!.Status);
        Assert.Null(store.GetJob(id)!.CancelRequestedAt);
    }

    [Fact]
    public void An_unknown_job_is_not_found()
    {
        Assert.Equal(CancelOutcome.NotFound, Open().RequestCancel("job-none"));
    }

    [Fact]
    public void A_job_asked_to_stop_when_the_server_stopped_reads_cancelled_after_a_restart()
    {
        var first = Open();
        var asked = first.CreateJob(Request());
        first.TryStart(asked, "Training started");
        first.RequestCancel(asked);
        var plain = first.CreateJob(Request());
        first.TryStart(plain, "Training started");

        var reopened = Open();

        Assert.Equal(JobStatus.Cancelled, reopened.GetJob(asked)!.Status);
        Assert.Equal(JobStatus.Failed, reopened.GetJob(plain)!.Status);
        Assert.Equal(TrainingJobStore.InterruptedMessage, reopened.GetJob(plain)!.StatusMessage);
    }
}
