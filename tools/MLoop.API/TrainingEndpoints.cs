using System.Diagnostics;
using System.Reflection;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Authentication.JwtBearer;
using Microsoft.AspNetCore.Http.HttpResults;
using Microsoft.AspNetCore.Mvc;
using Microsoft.IdentityModel.Tokens;
using Microsoft.ML;
using MLoop.API.Caching;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.Interfaces;
using MLoop.Ops.ML;
using MLoop.Ops.Services;
using Serilog;

namespace MLoop.API;

/// <summary>
/// Training endpoints: start an asynchronous job, list jobs, read one job's status.
/// </summary>
public static class TrainingEndpoints
{
    public static void MapTrainingEndpoints(this WebApplication app)
    {
        // Start training job (async, secured)
        app.MapPost("/train", async Task<Results<Accepted<TrainStartResponse>, BadRequest<ErrorResponse>>> (
            [FromBody] TrainingJobRequest request,
            HttpContext http,
            TrainingJobStore jobStore,
            TrainingJobRunner jobRunner,
            ProjectRootPath projectRootPath,
            ConfigLoader configLoader,
            TrainingPrerequisites prerequisites,
            ILogger<Program> logger) =>
        {
            // The definition first: the task decides what the data is (a table, or a directory of images), and the
            // request may leave the task and the label to mloop.yaml. Refused now, not inside the job: what the
            // project's mloop.yaml asks for that this run could not honour (a weight on a task it does not reach,
            // prep steps the API does not run), and what no task could train (an unknown task, a missing label).
            if (MLoop.Core.Models.InputContract.Refusal(request.InputContract, "inputContract") is { } contractError)
                return TypedResults.BadRequest(new ErrorResponse(contractError));
            var (trainDefinition, definitionError) = await TrainingDefinition.ResolveAsync(configLoader,
                new TrainingDefinition.Request(
                    ModelName: request.ResolveModelName(), Task: request.Task, Label: request.LabelColumn, TimeLimitSeconds: request.TimeLimitSeconds, Metric: request.Metric,
                    TestSplit: request.TestSplit, Weight: request.Weight, MaxTrials: request.MaxTrials, Epochs: request.Epochs, Ensemble: request.Ensemble, Portable: request.Portable, SplitGroup: request.SplitGroup, PresentRule: request.PresentRule, SplitTime: request.SplitTime, LabelTransform: request.LabelTransform, RefitFull: request.RefitFull));
            if (definitionError != null)
                return TypedResults.BadRequest(new ErrorResponse(definitionError));
            if (TrainingInput.BalanceConflict(trainDefinition!, request.Balance) is { } balanceError)
                return TypedResults.BadRequest(new ErrorResponse(balanceError));
            // Refuse a metric the task cannot optimize now, not minutes later inside the job — the job
            // would otherwise fail (or, before this, quietly optimize the task default).
            var metricRejection = MLoop.Core.Evaluation.MetricNames.Rejection(trainDefinition!.Task, request.Metric);
            if (metricRejection != null)
                return TypedResults.BadRequest(new ErrorResponse(metricRejection));

            if (prerequisites(trainDefinition!.Task, trainDefinition.Encoder) is { } notRunnable)
                return TypedResults.BadRequest(new ErrorResponse($"{notRunnable.Message} {notRunnable.Hint}"));

            // Validate every data file exists and is within project root. A relative path is the project's — the
            // form POST /samples answers with — not the server process's working directory.
            string InProject(string file) => ProjectPaths.Resolve(file, projectRootPath.Value);
            string dataFile;
            if (DataLoaderFactory.IsDirectoryBased(trainDefinition!.Task))
            {
                // Images: a directory, as `mloop train` reads it (class subfolders; a COCO annotations file plus
                // its images) — named, or the task's place under datasets/ when the request names none.
                var tableOnly = new List<string>();
                if (request.AdditionalDataFiles is { Count: > 0 }) tableOnly.Add("additionalDataFiles");
                if (request.MaxRows is not null) tableOnly.Add("maxRows");
                if (TrainingInput.TableOnlyOptionsRefusal(trainDefinition.Task, tableOnly) is { } tableOnlyRefusal)
                    return TypedResults.BadRequest(new ErrorResponse(tableOnlyRefusal));
                var directory = TrainingInput.ResolveDirectoryDataset(trainDefinition.Task, request.DataFile, null, projectRootPath.Value);
                if (directory is null)
                {
                    var missing = TrainingInput.DirectoryDatasetNotFound(trainDefinition.Task);
                    var named = string.IsNullOrWhiteSpace(request.DataFile)
                        ? ""
                        : File.Exists(InProject(request.DataFile))
                            ? $" '{request.DataFile}' is a file; {trainDefinition.Task} trains on a directory (not its annotations file)."
                            : $" Not a directory: {request.DataFile}.";
                    return TypedResults.BadRequest(new ErrorResponse($"{missing.Message}{named} {missing.Hint}"));
                }
                if (!ProjectPaths.IsWithinReal(directory, projectRootPath.Value))
                    return TypedResults.BadRequest(new ErrorResponse($"Data directory must be within the project directory: {request.DataFile}"));
                if (TrainingInput.DirectoryDatasetRefusal(trainDefinition.Task, directory) is { } wrongLayout)
                    return TypedResults.BadRequest(new ErrorResponse($"{ProjectRelativeText.In(wrongLayout.Message, projectRootPath.Value)} {wrongLayout.Hint}"));
                dataFile = directory;
            }
            else
            {
                if (string.IsNullOrWhiteSpace(request.DataFile))
                    return TypedResults.BadRequest(new ErrorResponse("dataFile is required: the training data, within the project."));
                foreach (var file in new[] { request.DataFile }.Concat(request.AdditionalDataFiles ?? []))
                {
                    var resolvedDataFile = InProject(file);
                    if (!ProjectPaths.IsWithinReal(resolvedDataFile, projectRootPath.Value))
                        return TypedResults.BadRequest(new ErrorResponse($"Data file must be within the project directory: {file}"));
                    if (Directory.Exists(resolvedDataFile))
                        return TypedResults.BadRequest(new ErrorResponse($"Data file is a directory: {file}. '{trainDefinition.Task}' trains on a table (a file)."));
                    if (!File.Exists(resolvedDataFile))
                        return TypedResults.BadRequest(new ErrorResponse($"Data file not found: {file}. A path is read from the project directory; POST /datasets uploads a file and answers the path to send."));
                }
                dataFile = InProject(request.DataFile);
            }
            // The job records what it trains with — the resolved task, label and data — not the blanks the request left.
            request = request with
            {
                DataFile = dataFile,
                AdditionalDataFiles = request.AdditionalDataFiles?.Select(InProject).ToList(),
                Task = trainDefinition.Task,
                LabelColumn = trainDefinition.Label,
            };

            // Create job and enqueue for background processing
            var jobId = jobStore.CreateJob(request, ModelEndpoints.CallerOrigin(http).By);
            jobRunner.EnqueueJob(jobId);

            logger.LogInformation("Training job '{JobId}' enqueued for model '{ModelName}' with task '{Task}'",
                jobId, request.ResolveModelName(), request.Task);

            return TypedResults.Accepted($"/jobs/{jobId}", new TrainStartResponse(
                jobId,
                request.ResolveModelName(),
                "Queued",
                "Training job created. Poll /jobs/{jobId} for status."));
        })
        .WithName("StartTraining")
        .WithTags("Training")
        .RequireAuthorization("Admin");

        // List all jobs
        app.MapGet("/jobs", Ok<JobListResponse> (
            TrainingJobStore jobStore,
            ProjectRootPath projectRootPath,
            ILogger<Program> logger) =>
        {
            var jobs = jobStore.GetAllJobs();

            return TypedResults.Ok(new JobListResponse(
                jobs.Count,
                jobs.Select(j => new JobSummary(
                    j.JobId,
                    j.ModelName,
                    j.Task,
                    j.Status.ToString(),
                    ProjectRelativeText.In(j.StatusMessage, projectRootPath.Value),
                    j.CreatedAt,
                    j.CompletedAt,
                    j.ExperimentId,
                    j.BestTrainer,
                    j.Promoted)).ToList()));
        })
        .WithName("ListJobs")
        .WithTags("Training")
        .RequireAuthorization();

        // Get job status
        app.MapGet("/jobs/{id}", Results<Ok<JobDetailResponse>, NotFound<ErrorResponse>> (
            string id,
            TrainingJobStore jobStore,
            ProjectRootPath projectRootPath,
            ILogger<Program> logger) =>
        {
            var job = jobStore.GetJob(id);
            if (job == null)
                return TypedResults.NotFound(new ErrorResponse($"Job '{id}' not found. GET /jobs lists the jobs of this server."));

            return TypedResults.Ok(Detail(job, projectRootPath.Value));
        })
        .WithName("GetJobStatus")
        .WithTags("Training")
        .RequireAuthorization();

        // Cancel a job: a queued one at once, a running one at its next safe point. Production is not changed.
        app.MapDelete("/jobs/{id}", Results<Ok<JobDetailResponse>, Accepted<JobDetailResponse>, NotFound<ErrorResponse>, Conflict<ErrorResponse>> (
            string id,
            TrainingJobRunner runner,
            TrainingJobStore jobStore,
            ProjectRootPath projectRootPath) =>
        {
            var outcome = runner.Cancel(id);
            var job = jobStore.GetJob(id);
            if (outcome == CancelOutcome.NotFound || job is null)
                return TypedResults.NotFound(new ErrorResponse($"Job '{id}' not found. GET /jobs lists the jobs of this server."));
            return outcome switch
            {
                // Running: the job stops at its next safe point; GET /jobs/{id} reads Cancelled when it has.
                CancelOutcome.Requested => TypedResults.Accepted($"/jobs/{id}", Detail(job, projectRootPath.Value)),
                CancelOutcome.TooLate => TypedResults.Conflict(new ErrorResponse(
                    $"Job '{id}' has finished training and is deciding its promotion; it completes (GET /jobs/{id}).")),
                // Cancelled while queued, or already ended: the job as it stands.
                _ => TypedResults.Ok(Detail(job, projectRootPath.Value)),
            };
        })
        .WithName("CancelJob")
        .WithTags("Training")
        .RequireAuthorization("Admin");
    }

    /// <summary>A job as <c>GET /jobs/{id}</c> answers it — the project's paths, as the request wrote them, not the host's layout.</summary>
    private static JobDetailResponse Detail(TrainingJob job, string projectRoot) =>
        new JobDetailResponse(
                job.JobId,
                job.ModelName,
                ProjectRelativeText.In(job.DataFile, projectRoot),
                ProjectRelativeText.In(job.AdditionalDataFiles, projectRoot),
                job.LabelColumn,
                job.Task,
                job.TimeLimitSeconds,
                job.MaxTrials,
                job.Epochs,
                job.Ensemble,
                job.Portable,
                job.RefitFull,
                job.InputContract,
                job.Metric,
                job.TestSplit,
                job.MaxRows,
                job.Weight,
                job.SplitGroup,
                job.SplitTime,
                job.LabelTransform,
                job.Balance,
                job.Promote,
                job.Status.ToString(),
                ProjectRelativeText.In(job.StatusMessage, projectRoot),
                job.CreatedAt,
                job.CompletedAt,
                job.ExperimentId,
                job.Metrics,
                job.Validated,
                job.Baseline,
                job.RuleComparison,
                job.Refit,
                job.BestTrainer,
                job.Promoted,
                ProjectRelativeText.In(job.KeptInStagingReason, projectRoot),
                ProjectRelativeText.In(job.Warnings, projectRoot),
                job.CancelRequestedAt);
}
