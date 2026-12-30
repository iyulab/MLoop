using System.Text.Json;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops;
using MLoop.Ops.Configuration;
using Spectre.Console;

namespace MLoop.Ops.FileSystem;

/// <summary>
/// Experiment storage with atomic ID generation and thread-safe operations.
/// MLOps convention: stores experiments in models/{modelName}/staging/{expId}/
/// </summary>
public class ExperimentStore : IExperimentStore
{
    // Layout names delegate to the single ExperimentLayout authority in MLoop.Core so this
    // writer and the MLoop.Ops readers cannot drift apart. Local aliases keep call sites
    // readable; the values have exactly one definition.
    private const string ModelsDirectory = ExperimentLayout.ModelsDirectory;
    private const string StagingDirectory = ExperimentLayout.StagingDirectory;
    private const string IndexFileName = ExperimentLayout.IndexFileName;
    private const string MetadataFileName = ExperimentLayout.MetadataFileName;
    private const string MetricsFileName = ExperimentLayout.MetricsFileName;
    private const string ConfigFileName = ExperimentLayout.ConfigFileName;
    private const string TrialsFileName = ExperimentLayout.TrialsFileName;
    private const string LeaderboardFileName = ExperimentLayout.LeaderboardFileName;
    private const string ReportFileName = ExperimentLayout.ReportFileName;

    private readonly IFileSystemManager _fileSystem;
    private readonly IProjectDiscovery _projectDiscovery;
    private readonly string _projectRoot;
    private readonly string _modelsPath;

    public ExperimentStore(
        IFileSystemManager fileSystem,
        IProjectDiscovery projectDiscovery)
    {
        _fileSystem = fileSystem ?? throw new ArgumentNullException(nameof(fileSystem));
        _projectDiscovery = projectDiscovery ?? throw new ArgumentNullException(nameof(projectDiscovery));

        _projectRoot = _projectDiscovery.FindRoot();
        _modelsPath = _fileSystem.CombinePath(_projectRoot, ModelsDirectory);
    }

    /// <summary>
    /// Constructor with explicit project root (for testing).
    /// </summary>
    internal ExperimentStore(
        IFileSystemManager fileSystem,
        IProjectDiscovery projectDiscovery,
        string projectRoot)
    {
        _fileSystem = fileSystem ?? throw new ArgumentNullException(nameof(fileSystem));
        _projectDiscovery = projectDiscovery ?? throw new ArgumentNullException(nameof(projectDiscovery));

        _projectRoot = projectRoot ?? throw new ArgumentNullException(nameof(projectRoot));
        _modelsPath = _fileSystem.CombinePath(_projectRoot, ModelsDirectory);
    }

    /// <inheritdoc />
    public async Task<string> GenerateIdAsync(string modelName, CancellationToken cancellationToken = default)
    {
        var resolvedName = ResolveModelName(modelName);

        // The read, the increment and the write are one step under the index lock. Without it two processes (two
        // `mloop train` on one project, a train beside a serve job) read the same NextId and both were given
        // exp-001; one then failed on the other's model.zip, and without that collision the later writer overwrote
        // the earlier experiment's records without a word.
        return await WithIndexLockAsync(resolvedName, async () =>
        {
            var index = await LoadOrCreateIndexAsync(resolvedName, cancellationToken, repair: true);

            // A folder that exists names an id that is taken, whatever the index says: an index restored from git, merged,
            // or rebuilt may be behind the folders (a train killed mid-run leaves its folder behind too).
            var next = Math.Max(index.NextId, 1);
            while (_fileSystem.DirectoryExists(GetExperimentPath(resolvedName, $"exp-{next:D3}")))
                next++;

            index.NextId = next + 1;
            await SaveIndexAsync(resolvedName, index, cancellationToken);
            return $"exp-{next:D3}";
        }, cancellationToken);
    }

    /// <inheritdoc />
    public async Task SaveAsync(string modelName, ExperimentData experiment, CancellationToken cancellationToken = default)
    {
        var resolvedName = ResolveModelName(modelName);
        var experimentPath = GetExperimentPath(resolvedName, experiment.ExperimentId);

        await _fileSystem.CreateDirectoryAsync(experimentPath, cancellationToken);

        var recorded = experiment.Config with
        {
            DataFile = ProjectPaths.AsRecorded(experiment.Config.DataFile, _projectRoot),
            SourceDataFile = experiment.Config.SourceDataFile is { } source ? ProjectPaths.AsRecorded(source, _projectRoot) : null,
        };

        // Save metadata
        var metadataPath = _fileSystem.CombinePath(experimentPath, MetadataFileName);
        await _fileSystem.WriteJsonAsync(metadataPath, new
        {
            experiment.ModelName,
            experiment.ExperimentId,
            experiment.Timestamp,
            experiment.Status,
            experiment.Task,
            Data = new
            {
                recorded.DataFile,
                recorded.LabelColumn
            },
            Config = recorded,
            experiment.Result,
            experiment.Warnings,
            Versions = new
            {
                MlNet = "5.0.0",
                // Record the actual tool version (assembly informational version, +hash stripped)
                // for reproducibility — was hardcoded "0.2.0", which every experiment falsely claimed.
                MLoop = MLoop.Ops.MLoopVersion.Current
            }
        }, cancellationToken);

        // Save metrics if available
        if (experiment.Metrics != null)
        {
            var metricsPath = _fileSystem.CombinePath(experimentPath, MetricsFileName);
            await _fileSystem.WriteJsonAsync(metricsPath, experiment.Metrics, cancellationToken);
        }

        // Save config
        var configPath = _fileSystem.CombinePath(experimentPath, ConfigFileName);
        await _fileSystem.WriteJsonAsync(configPath, recorded, cancellationToken);

        // Save the trial history — what was tried and how it scored. Every trial the run reported
        // has a record here, including the tasks that fit one pipeline: a one-row leaderboard is a
        // true statement, and exempting those paths is what let the reported count and the recorded
        // count drift apart. Nothing is written only when nothing was tried — the tasks with no
        // metric to report (object detection, QA) record no trials and so leave no file, rather
        // than an empty leaderboard claiming a search found nothing.
        // Ranked once, here, so the leaderboard and the report cannot disagree about which trial
        // came first — a second ordering would be a second implementation of the same rule.
        var rankedTrials = experiment.RankingMetric is { } rankingMetric && MetricDirection.IsKnown(rankingMetric)
                           && !TaskMetadata.IsUnjudged(experiment.Task, experiment.Config.LabelColumn)
            ? Rank(experiment.Trials, rankingMetric)
            : null;

        if (experiment.Trials.Count > 0)
            await SaveTrialsAsync(experimentPath, experiment, rankedTrials, cancellationToken);

        await SaveReportAsync(experimentPath, experiment, rankedTrials, cancellationToken);

        // Update experiment index
        await UpdateIndexWithExperimentAsync(resolvedName, experiment, cancellationToken);
    }

    /// <summary>
    /// Writes <c>report.md</c> — the experiment as a person reads it. Written for failed experiments
    /// too: the record of what was attempted is worth as much when nothing came of it.
    /// </summary>
    /// <remarks>
    /// The write is contained. The failure path calls <see cref="SaveAsync"/> from a catch block
    /// and then rethrows the training error; an exception escaping from here would replace that
    /// error with a rendering error, and the user would see why the report failed instead of why
    /// training did. The report is a convenience over files already on disk, so a failed write
    /// costs a warning and nothing else.
    /// </remarks>
    private async Task SaveReportAsync(
        string experimentPath, ExperimentData experiment, IReadOnlyList<TrialRecord>? rankedTrials,
        CancellationToken cancellationToken)
    {
        var reportPath = _fileSystem.CombinePath(experimentPath, ReportFileName);
        try
        {
            var report = ExperimentReport.Render(
                experiment, rankedTrials, _projectRoot, MLoop.Ops.MLoopVersion.Current);
            await _fileSystem.WriteTextAsync(reportPath, report, cancellationToken);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Notices.Warn($"Could not write {ReportFileName}: {ex.Message}");
        }
    }

    /// <summary>
    /// Writes the trial history two ways: <c>trials.ndjson</c> in completion order (streamable, one
    /// object per line) and <c>leaderboard.json</c> ranked by the metric the search optimized.
    /// </summary>
    /// <remarks>
    /// The ranking direction comes from <see cref="MetricDirection"/> rather than a local
    /// lower-is-better test, because that knowledge had already drifted across four sites once and
    /// ranked the worst clustering model first. When the metric is one this authority does not
    /// recognize, the leaderboard records the trials unranked and says so — sorting by a guessed
    /// direction would silently present the worst trial as the best.
    /// </remarks>
    private async Task SaveTrialsAsync(
        string experimentPath, ExperimentData experiment, IReadOnlyList<TrialRecord>? ranked,
        CancellationToken cancellationToken)
    {
        var lines = experiment.Trials.Select(t => JsonSerializer.Serialize(t, TrialJsonOptions));
        var trialsPath = _fileSystem.CombinePath(experimentPath, TrialsFileName);
        await _fileSystem.WriteTextAsync(trialsPath, string.Join(Environment.NewLine, lines), cancellationToken);

        var metric = experiment.RankingMetric;

        var leaderboardPath = _fileSystem.CombinePath(experimentPath, LeaderboardFileName);
        await _fileSystem.WriteJsonAsync(leaderboardPath, new
        {
            Metric = metric,
            Direction = TaskMetadata.IsUnjudged(experiment.Task, experiment.Config.LabelColumn)
                ? "unranked"
                : metric is not null && MetricDirection.IsKnown(metric)
                ? (MetricDirection.IsLowerBetter(metric) ? "lower_is_better" : "higher_is_better")
                : "unknown",
            TrialCount = experiment.Trials.Count,
            Trials = ranked ?? experiment.Trials
        }, cancellationToken);
    }

    /// <summary>
    /// Best first. A trial that did not produce the ranking metric sorts last rather than being
    /// dropped — it ran, and the trials file records it.
    /// </summary>
    private static List<TrialRecord> Rank(IReadOnlyList<TrialRecord> trials, string metric)
    {
        var lowerIsBetter = MetricDirection.IsLowerBetter(metric);
        return [.. trials.OrderBy(t => t.Metrics.ContainsKey(metric) ? 0 : 1)
            .ThenBy(t => t.Metrics.TryGetValue(metric, out var v)
                ? (lowerIsBetter ? v : -v)
                : double.MaxValue)];
    }

    /// <summary>
    /// NDJSON is written directly rather than through <c>WriteJsonAsync</c> (one object per line, not
    /// one document), so the naming policy has to be restated here — every other artifact this store
    /// writes is camelCase, and a trials file in PascalCase would make the two halves of the same
    /// history disagree about what a field is called.
    /// </summary>
    private static readonly JsonSerializerOptions TrialJsonOptions = new()
    {
        WriteIndented = false,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase
    };

    /// <inheritdoc />
    public async Task<ExperimentData> LoadAsync(string modelName, string experimentId, CancellationToken cancellationToken = default)
    {
        var resolvedName = ResolveModelName(modelName);
        if (!ExperimentLayout.IsFolderName(experimentId))
        {
            throw new FileNotFoundException($"Experiment not found: {resolvedName}/{experimentId}");
        }
        var experimentPath = GetExperimentPath(resolvedName, experimentId);

        // The experiment in production is also recorded in the production slot: what is asked of it - its columns, its label, its
        // metrics - is answered from there when its own folder is gone.
        if (!ExperimentRecordLocation.IsRecord(experimentPath)
            && await ProductionRecordAsync(resolvedName, experimentId, cancellationToken) is { } kept)
        {
            return await LoadFromDirectoryAsync(kept, resolvedName, experimentId, cancellationToken);
        }

        if (!_fileSystem.DirectoryExists(experimentPath))
        {
            throw new FileNotFoundException($"Experiment not found: {resolvedName}/{experimentId}");
        }

        return await LoadFromDirectoryAsync(experimentPath, resolvedName, experimentId, cancellationToken);
    }

    /// <summary>The record the production slot keeps, when the slot serves <paramref name="experimentId"/>.</summary>
    private async Task<string?> ProductionRecordAsync(string resolvedName, string experimentId, CancellationToken cancellationToken)
    {
        var slotModel = Path.Combine(_modelsPath, resolvedName, ExperimentLayout.ProductionDirectory, ExperimentLayout.ModelFileName);
        try
        {
            return await ExperimentRecordLocation.FindAsync(slotModel, cancellationToken) is { } found
                && string.Equals(found.ExperimentId, experimentId, StringComparison.OrdinalIgnoreCase)
                    ? found.Directory
                    : null;
        }
        catch (UnreadableStateFileException)
        {
            return null;   // a pointer that cannot be read names no experiment; who reads the slot itself says so
        }
    }

    private async Task<IReadOnlyList<MLoop.Core.Preprocessing.PrepStep>?> DeclaredPrepStepsAsync(
        string modelName, InputSchemaInfo schema, CancellationToken cancellationToken)
    {
        try
        {
            var config = await new Configuration.ConfigLoader(_fileSystem, _projectDiscovery).LoadUserConfigAsync(cancellationToken, warnUnknownKeys: false);
            return config.Models.TryGetValue(modelName, out var model) && model.Prep is { Count: > 0 } prep
                ? MLoop.Core.Preprocessing.PrepRouter.ForScoring(prep, schema)
                : null;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // A command that needs mloop.yaml reads it itself and says what is wrong with it.
            return null;
        }
    }

    /// <summary>
    /// The experiment record in <paramref name="experimentPath"/>, wherever that folder is - this project's staging folder
    /// (<see cref="LoadAsync"/>), or a copy of an experiment folder kept elsewhere
    /// (<see cref="MLoop.Core.Storage.ExperimentRecordLocation"/>). The one reader of the record's files.
    /// </summary>
    public async Task<ExperimentData> LoadFromDirectoryAsync(
        string experimentPath, string resolvedName, string experimentId, CancellationToken cancellationToken = default)
    {
        var metadataPath = _fileSystem.CombinePath(experimentPath, MetadataFileName);
        var metadata = await _fileSystem.ReadJsonAsync<Dictionary<string, object>>(metadataPath, cancellationToken);

        // Load metrics if exists
        Dictionary<string, double>? metrics = null;
        var metricsPath = _fileSystem.CombinePath(experimentPath, MetricsFileName);
        if (_fileSystem.FileExists(metricsPath))
        {
            metrics = await _fileSystem.ReadJsonAsync<Dictionary<string, double>>(metricsPath, cancellationToken);
        }

        // Load config
        var configPath = _fileSystem.CombinePath(experimentPath, ConfigFileName);
        var config = await _fileSystem.ReadJsonAsync<ExperimentConfig>(configPath, cancellationToken);

        // A ranking or recommendation record written before training marked its key columns as read by name lists a numeric
        // group, user or item id as a feature, and every reader that builds the feature vector from the schema widens it.
        if (config.InputSchema is not null && config.KeyColumns is { Count: > 0 } keys)
            config.InputSchema = config.InputSchema.WithReadByName(keys.ToList());

        // Trained before the steps were recorded: the project's declaration is what is left to go by.
        if (config.InputSchema is { PrepSteps: null } schema)
            schema.DeclaredPrepSteps = await DeclaredPrepStepsAsync(resolvedName, schema, cancellationToken);

        // The other table of a join-aggregate step is recorded by its path in the project.
        MLoop.Core.Preprocessing.JoinedTable.Locate(config.InputSchema?.StepsForScoring, _projectRoot);

        // Reconstruct the training result (D5). SaveAsync persists a "result" block
        // (bestTrainer + trainingTimeSeconds), but LoadAsync previously dropped it, leaving
        // experiment.Result null — so promote re-wrote production/metadata.json and registry.json
        // with bestTrainer=null (observed for anomaly RandomizedPca). A completed experiment's
        // trainer identity must survive the round-trip; an experiment with no result block (in
        // progress/failed, or "result": null) keeps Result null.
        var result = ParseResult(metadata);

        return new ExperimentData
        {
            ModelName = resolvedName,
            ExperimentId = experimentId,
            Timestamp = DateTime.Parse(metadata["timestamp"].ToString()!, System.Globalization.CultureInfo.InvariantCulture),
            Status = metadata["status"].ToString()!,
            Task = metadata["task"].ToString()!,
            Config = config,
            Result = result,
            Metrics = metrics,
            Warnings = ParseWarnings(metadata)
        };
    }

    /// <summary>The persisted <c>warnings</c> array; empty when absent (an experiment recorded before it existed).</summary>
    private static IReadOnlyList<string> ParseWarnings(Dictionary<string, object> metadata) =>
        metadata.TryGetValue("warnings", out var value) && value is JsonElement { ValueKind: JsonValueKind.Array } array
            ? [.. array.EnumerateArray().Where(w => w.ValueKind == JsonValueKind.String).Select(w => w.GetString()!)]
            : [];

    /// <summary>
    /// Reconstructs <see cref="ExperimentResult"/> from the persisted metadata "result" block
    /// (D5). Returns null when there is no completed result — missing key, JSON null, or a block
    /// lacking bestTrainer — so callers keep Result null rather than fabricating a trainer.
    /// </summary>
    private static ExperimentResult? ParseResult(Dictionary<string, object> metadata)
    {
        if (!metadata.TryGetValue("result", out var resultObj) ||
            resultObj is not JsonElement resultElement ||
            resultElement.ValueKind != JsonValueKind.Object)
        {
            return null;
        }

        var bestTrainer = resultElement.TryGetProperty("bestTrainer", out var bt) &&
                          bt.ValueKind == JsonValueKind.String
            ? bt.GetString()
            : null;

        if (string.IsNullOrEmpty(bestTrainer))
            return null;

        var trainingTime = resultElement.TryGetProperty("trainingTimeSeconds", out var tt) &&
                           tt.ValueKind == JsonValueKind.Number
            ? tt.GetDouble()
            : 0.0;

        // The descriptor is written to metadata.json and was not being read back, so the field that
        // exists precisely so that `list`, `compare` and the API do not have to take the display
        // string apart was null on every experiment loaded from disk -- and the only way to reach
        // its parts was the parsing it was added to prevent.
        var trainer = resultElement.TryGetProperty("trainer", out var td)
                      && td.ValueKind == JsonValueKind.Object
            ? td.Deserialize<TrainerDescriptor>(TrialJsonOptions)
            : null;

        var ensemble = resultElement.TryGetProperty("ensemble", out var en)
                       && en.ValueKind == JsonValueKind.Object
            ? en.Deserialize<MLoop.Core.Models.EnsembleOutcome>(TrialJsonOptions)
            : null;

        return new ExperimentResult
        {
            BestTrainer = bestTrainer,
            Trainer = trainer,
            TrainingTimeSeconds = trainingTime,
            Ensemble = ensemble,
            PresentRule = resultElement.TryGetProperty("presentRule", out var rule) && rule.ValueKind == JsonValueKind.Object
                ? rule.Deserialize<MLoop.Core.Evaluation.PresentRuleComparison>(TrialJsonOptions)
                : null,
            Refit = resultElement.TryGetProperty("refit", out var rf) && rf.ValueKind == JsonValueKind.Object
                ? rf.Deserialize<MLoop.Core.Models.FullRefit>(TrialJsonOptions)
                : null,
            Validated = resultElement.TryGetProperty("validated", out var vs) && vs.ValueKind == JsonValueKind.Object
                ? vs.Deserialize<ValidatedScore>(TrialJsonOptions)
                : null,
            TestPeriod = resultElement.TryGetProperty("testPeriod", out var tp) && tp.ValueKind == JsonValueKind.Object
                ? tp.Deserialize<TestPeriod>(TrialJsonOptions)
                : null,
            Baseline = resultElement.TryGetProperty("baseline", out var bl) && bl.ValueKind == JsonValueKind.Array
                ? bl.Deserialize<List<ConstantAnswer>>(TrialJsonOptions)
                : null,
            TestRows = resultElement.TryGetProperty("testRows", out var tr) && tr.ValueKind == JsonValueKind.Number && tr.TryGetInt64(out var rows) ? rows : null
        };
    }

    /// <inheritdoc />
    public async Task<IEnumerable<ExperimentSummary>> ListAsync(string? modelName = null, CancellationToken cancellationToken = default)
    {
        var summaries = new List<ExperimentSummary>();

        if (!string.IsNullOrEmpty(modelName))
        {
            // List experiments for a specific model
            var resolvedName = ResolveModelName(modelName);
            var index = await LoadOrCreateIndexAsync(resolvedName, cancellationToken);
            summaries.AddRange(index.Experiments);
        }
        else
        {
            // List experiments across all models
            if (!_fileSystem.DirectoryExists(_modelsPath))
            {
                return summaries;
            }

            var modelDirs = Directory.GetDirectories(_modelsPath);
            foreach (var modelDir in modelDirs)
            {
                var name = Path.GetFileName(modelDir);
                try
                {
                    var index = await LoadOrCreateIndexAsync(name, cancellationToken);
                    summaries.AddRange(index.Experiments);
                }
                catch
                {
                    // Skip models with corrupted indexes
                }
            }
        }

        return summaries.OrderByDescending(e => e.Timestamp);
    }

    /// <inheritdoc />
    public string GetExperimentPath(string modelName, string experimentId)
    {
        var resolvedName = ResolveModelName(modelName);
        var modelPath = _fileSystem.CombinePath(_modelsPath, resolvedName);
        var stagingPath = _fileSystem.CombinePath(modelPath, StagingDirectory);
        return _fileSystem.CombinePath(stagingPath, experimentId);
    }

    /// <inheritdoc />
    public bool ExperimentExists(string modelName, string experimentId)
    {
        return ExperimentLayout.IsFolderName(experimentId) && _fileSystem.DirectoryExists(GetExperimentPath(modelName, experimentId));
    }

    private string GetIndexPath(string modelName)
    {
        var modelPath = _fileSystem.CombinePath(_modelsPath, modelName);
        return _fileSystem.CombinePath(modelPath, IndexFileName);
    }

    private async Task<ExperimentIndex> LoadOrCreateIndexAsync(
        string modelName, CancellationToken cancellationToken, bool repair = false)
    {
        var indexPath = GetIndexPath(modelName);

        if (!_fileSystem.FileExists(indexPath))
        {
            // Ensure model directory structure exists
            var modelPath = _fileSystem.CombinePath(_modelsPath, modelName);
            await _fileSystem.CreateDirectoryAsync(modelPath, cancellationToken);
            await _fileSystem.CreateDirectoryAsync(
                _fileSystem.CombinePath(modelPath, StagingDirectory), cancellationToken);

            var newIndex = new ExperimentIndex
            {
                Version = ExperimentIndex.CurrentVersion,
                NextId = 1,
                Experiments = new List<ExperimentSummary>()
            };
            await SaveIndexAsync(modelName, newIndex, cancellationToken);
            return newIndex;
        }

        ExperimentIndex index;
        try
        {
            index = await _fileSystem.ReadJsonAsync<ExperimentIndex>(indexPath, cancellationToken);
        }
        catch (Exception ex) when (ex is System.Text.Json.JsonException or InvalidOperationException)
        {
            // The file exists and cannot be read - a merge conflict's markers, a cut write, a hand edit. That is not "no
            // experiments": the folders under staging/ are the record and the index only a list of them, so the list is
            // rebuilt from them. A writer then keeps the damaged bytes beside it and writes the rebuilt index; a reader
            // only says so.
            return await RebuildIndexAsync(modelName, indexPath, ex, repair, cancellationToken);
        }
        if (index.Version < ExperimentIndex.CurrentVersion)
            await UpgradeIndexAsync(modelName, index, cancellationToken);
        await AddExperimentsMissingFromAsync(index, modelName, cancellationToken);
        return index;
    }

    /// <summary>
    /// The index lists the experiment folders under staging/, and a folder with a readable record that it does not list is
    /// still an experiment: a train that failed writing the index (a full disk, a kill) after its record, or the folders of
    /// two branches that each trained joined by a merge that kept one side's index lines. They are added in memory, so every
    /// reader sees them; a writer's next save keeps them.
    /// </summary>
    private async Task AddExperimentsMissingFromAsync(ExperimentIndex index, string modelName, CancellationToken cancellationToken)
    {
        var stagingPath = _fileSystem.CombinePath(_fileSystem.CombinePath(_modelsPath, modelName), StagingDirectory);
        if (!_fileSystem.DirectoryExists(stagingPath))
            return;

        var known = index.Experiments.Select(e => e.ExperimentId).ToHashSet(StringComparer.Ordinal);
        var highest = 0;
        foreach (var directory in Directory.GetDirectories(stagingPath).OrderBy(d => d, StringComparer.Ordinal))
        {
            var id = Path.GetFileName(directory);
            var number = System.Text.RegularExpressions.Regex.Match(id, @"^exp-(\d+)$");
            if (!number.Success)
                continue;
            highest = Math.Max(highest, int.Parse(number.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture));
            if (known.Contains(id))
                continue;
            try
            {
                index.Experiments.Add(SummaryOf(modelName, await LoadAsync(modelName, id, cancellationToken)));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException
                                           or System.Text.Json.JsonException or InvalidOperationException)
            {
                // A folder without a readable record (a train killed before it saved) is an id taken, not an experiment.
            }
        }
        // A listed id is never given again, whatever NextId says.
        index.NextId = Math.Max(index.NextId, highest + 1);
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, byte> ReportedDamage = new();

    private async Task<ExperimentIndex> RebuildIndexAsync(
        string modelName, string indexPath, Exception cause, bool repair, CancellationToken cancellationToken)
    {
        var rebuilt = new ExperimentIndex
        {
            Version = ExperimentIndex.CurrentVersion,
            NextId = 1,
            Experiments = new List<ExperimentSummary>()
        };

        var stagingPath = _fileSystem.CombinePath(_fileSystem.CombinePath(_modelsPath, modelName), StagingDirectory);
        var highest = 0;
        if (_fileSystem.DirectoryExists(stagingPath))
        {
            foreach (var directory in Directory.GetDirectories(stagingPath).OrderBy(d => d, StringComparer.Ordinal))
            {
                var id = Path.GetFileName(directory);
                var number = System.Text.RegularExpressions.Regex.Match(id, @"^exp-(\d+)$");
                if (!number.Success)
                    continue;
                highest = Math.Max(highest, int.Parse(number.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture));
                try
                {
                    rebuilt.Experiments.Add(SummaryOf(modelName, await LoadAsync(modelName, id, cancellationToken)));
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException
                                               or System.Text.Json.JsonException or InvalidOperationException)
                {
                    // A folder with no readable record (a train killed before it saved) holds an id but no experiment to list.
                }
            }
        }
        rebuilt.NextId = highest + 1;

        string? kept = null;
        if (repair)
        {
            kept = indexPath + ".corrupt-" + TimestampKeys.Stamp(DateTime.Now);
            File.Copy(indexPath, kept, overwrite: true);
            await SaveIndexAsync(modelName, rebuilt, cancellationToken);
        }

        if (ReportedDamage.TryAdd(indexPath + (repair ? "|repaired" : "|read"), 0))
        {
            Notices.Warn(
                $"{indexPath} cannot be read ({FirstLine(cause.Message)}). " +
                $"Using the {rebuilt.Experiments.Count} experiment(s) found under {StagingDirectory}/ instead." +
                (kept is null
                    ? " The next mloop train rewrites the file and keeps the damaged one beside it."
                    : $" The damaged file is kept as {Path.GetFileName(kept)}."));
        }
        return rebuilt;
    }

    private static string FirstLine(string text) => text.Split('\n', 2)[0].TrimEnd();

    /// <summary>
    /// Fills what an older index did not record from each experiment's own record, in memory — a
    /// read does not rewrite the file. The next write of the index saves it in the current format.
    /// </summary>
    private async Task UpgradeIndexAsync(string modelName, ExperimentIndex index, CancellationToken cancellationToken)
    {
        foreach (var entry in index.Experiments)
        {
            // An image-anomaly run's count of pictures, once written down as its score.
            if (entry.MetricName == "images")
                (entry.MetricName, entry.BestMetric) = (MetricNames.Auto, null);
            if (entry.SplitTime is not null)
                continue;
            var configPath = _fileSystem.CombinePath(
                GetExperimentPath(modelName, entry.ExperimentId), ConfigFileName);
            if (!_fileSystem.FileExists(configPath))
                continue;
            try
            {
                var config = await _fileSystem.ReadJsonAsync<ExperimentConfig>(configPath, cancellationToken);
                entry.WeightColumn = config.WeightColumn;
                entry.SplitGroup = config.SplitGroup;
                entry.SplitTime = config.SplitTime;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException
                                           or System.Text.Json.JsonException)
            {
                // A record that cannot be read leaves the entry as it was: unweighted and split by row is what every
                // experiment written before any of them existed was.
            }
        }
        index.Version = ExperimentIndex.CurrentVersion;
    }

    private async Task SaveIndexAsync(string modelName, ExperimentIndex index, CancellationToken cancellationToken)
    {
        var indexPath = GetIndexPath(modelName);
        await _fileSystem.WriteJsonAsync(indexPath, index, cancellationToken);
    }

    /// <summary>
    /// Runs <paramref name="step"/> with the model's index locked against every other process: the index is read, changed
    /// and written back, and a second writer in between would lose the first one's change.
    /// </summary>
    private async Task<T> WithIndexLockAsync<T>(string modelName, Func<Task<T>> step, CancellationToken cancellationToken)
    {
        using var held = await ExclusiveFileLock.AcquireAsync(
            ExclusiveFileLock.PathFor(_projectRoot, $"{modelName}-{Path.GetFileNameWithoutExtension(IndexFileName)}"),
            cancellationToken: cancellationToken);
        return await step();
    }

    private Task UpdateIndexWithExperimentAsync(
        string modelName,
        ExperimentData experiment,
        CancellationToken cancellationToken) =>
        WithIndexLockAsync<object?>(modelName, async () =>
        {
            await UpdateIndexWithExperimentLockedAsync(modelName, experiment, cancellationToken);
            return null;
        }, cancellationToken);

    private async Task UpdateIndexWithExperimentLockedAsync(
        string modelName,
        ExperimentData experiment,
        CancellationToken cancellationToken)
    {
        var index = await LoadOrCreateIndexAsync(modelName, cancellationToken, repair: true);

        // Remove old entry if exists
        var experiments = index.Experiments
            .Where(e => e.ExperimentId != experiment.ExperimentId)
            .ToList();

        experiments.Add(SummaryOf(modelName, experiment));

        index.Experiments = experiments;
        await SaveIndexAsync(modelName, index, cancellationToken);
    }

    /// <summary>The index's line for an experiment - one place, so the index a train writes and the one rebuilt from the folders agree.</summary>
    private static ExperimentSummary SummaryOf(string modelName, ExperimentData experiment)
    {
        // The value and the name come from one resolution, so the entry names the metric it holds.
        var best = TaskMetadata.ResolvePrimaryMetric(
            experiment.Metrics, experiment.Config.Metric, experiment.Task);
        // A metric the run never measured is not a measurement of 0: a table anomaly model trained without labels has no area under
        // the curve, and its index line said "0.0000 auc" - which `status` and `list` then showed as the model's best result.
        if (best is { } resolved && experiment.Metrics is { } measured && !measured.ContainsKey(resolved.Name))
            best = null;

        return new ExperimentSummary
        {
            ModelName = modelName,
            ExperimentId = experiment.ExperimentId,
            Timestamp = experiment.Timestamp,
            Status = experiment.Status,
            BestMetric = best?.Value,
            LabelColumn = experiment.Config.LabelColumn,
            BestTrainer = experiment.Result?.BestTrainer,
            Trainer = experiment.Result?.Trainer,
            MetricName = best?.Name ?? experiment.Config.Metric,
            TrainingTimeSeconds = experiment.Result?.TrainingTimeSeconds,
            WeightColumn = experiment.Config.WeightColumn,
            SplitGroup = experiment.Config.SplitGroup,
            SplitTime = experiment.Config.SplitTime,
            RefitRows = experiment.Result?.Refit?.Rows
        };
    }

    private static string ResolveModelName(string? name)
    {
        return MLoop.Core.Storage.ModelName.Resolve(name);
    }
}
