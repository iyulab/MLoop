using System.Globalization;
using MLoop.Core.Evaluation;
using MLoop.Core.Storage;
using MLoop.Ops.Configuration;
using MLoop.Ops.ML;

namespace MLoop.Ops.FileSystem;

/// <summary>
/// Model registry implementation for multi-model production deployment.
/// Each model has its own production slot at models/{modelName}/production/.
/// The production state is the slot's own metadata (ProductionMetadata); no separate registry file is written.
/// </summary>
public class ModelRegistry : IModelRegistry
{
    // Layout names delegate to the single ExperimentLayout authority so this writer/reader cannot drift
    // from the layout constants.
    private const string ModelsDirectory = ExperimentLayout.ModelsDirectory;
    private const string ProductionDirectory = ExperimentLayout.ProductionDirectory;
    private const string ModelFileName = ExperimentLayout.ModelFileName;
    private const string MetadataFileName = ExperimentLayout.MetadataFileName;

    private readonly IFileSystemManager _fileSystem;
    private readonly IProjectDiscovery _projectDiscovery;
    private readonly IExperimentStore _experimentStore;
    private readonly string _projectRoot;
    private readonly string _modelsPath;

    public ModelRegistry(
        IFileSystemManager fileSystem,
        IProjectDiscovery projectDiscovery,
        IExperimentStore experimentStore)
    {
        _fileSystem = fileSystem ?? throw new ArgumentNullException(nameof(fileSystem));
        _projectDiscovery = projectDiscovery ?? throw new ArgumentNullException(nameof(projectDiscovery));
        _experimentStore = experimentStore ?? throw new ArgumentNullException(nameof(experimentStore));

        _projectRoot = _projectDiscovery.FindRoot();
        _modelsPath = _fileSystem.CombinePath(_projectRoot, ModelsDirectory);
    }

    /// <inheritdoc />
    public Task PromoteAsync(
        string modelName,
        string experimentId,
        CancellationToken cancellationToken = default)
        => PromoteAsync(modelName, experimentId, MLoop.Ops.Interfaces.PromotionActions.Promote, null, null, cancellationToken);

    /// <inheritdoc />
    public Task PromoteAsync(
        string modelName,
        string experimentId,
        string action,
        string? gatePolicyRefusal = null,
        MLoop.Ops.Interfaces.PromotionOrigin? origin = null,
        CancellationToken cancellationToken = default)
        => PromoteAsync(modelName, experimentId, action, gatePolicyRefusal, origin, null, cancellationToken);

    private async Task PromoteAsync(
        string modelName,
        string experimentId,
        string action,
        string? gatePolicyRefusal,
        MLoop.Ops.Interfaces.PromotionOrigin? origin,
        string? comparison,
        CancellationToken cancellationToken)
    {
        var resolvedName = ResolveModelName(modelName);
        // One change of the slot at a time, across processes: the previous experiment is read, the files replaced and the
        // history recorded under the same lock, so a second promotion sees the first one's result as its "previous".
        using var slotLock = await ProductionSlotLock.AcquireAsync(_projectRoot, resolvedName, cancellationToken);
        // Promoting is what rewrites a pointer that cannot be read, so a damaged one is reported and not an obstacle:
        // there is no previous experiment to record, and the files it pointed at are replaced below.
        var productionPath = GetProductionPath(resolvedName);
        // A change of the slot stopped part way is finished (or undone) before this one reads what it replaces.
        ProductionSlot.Recover(productionPath);
        var (previousPointer, damagedPointer) = await ProductionMetadata.TryReadAsync(productionPath, cancellationToken);
        if (damagedPointer is not null)
            Notices.Warn($"{damagedPointer.Path} cannot be read ({damagedPointer.Reason}); promoting without a previous experiment on record.");
        var previous = previousPointer?.ExperimentId;

        // Verify experiment exists
        if (!_experimentStore.ExperimentExists(resolvedName, experimentId))
        {
            throw new FileNotFoundException($"Experiment not found: {resolvedName}/{experimentId}");
        }

        var experimentPath = _experimentStore.GetExperimentPath(resolvedName, experimentId);
        var sourceModelPath = _fileSystem.CombinePath(experimentPath, ModelFileName);

        if (!_fileSystem.FileExists(sourceModelPath))
        {
            throw new FileNotFoundException(
                $"Model file not found for experiment {resolvedName}/{experimentId}. " +
                $"Expected: {sourceModelPath}");
        }

        var experiment = await _experimentStore.LoadAsync(resolvedName, experimentId, cancellationToken);

        // The change is recorded after the swap: a history that cannot be read is said now, while production is as it was. An earlier
        // change that was stopped before its entry was written is still known to the slot this one replaces: it is written first.
        var history = new MLoop.Ops.Services.FilePromotionManager(_projectRoot);
        await history.SettleAsync(resolvedName, cancellationToken);
        var record = HistoryRecord(resolvedName, experiment, previous, action, gatePolicyRefusal, origin) with { Comparison = comparison };

        // The new slot is written whole beside the one in place and swapped in at the end (ProductionSlot): a promotion stopped
        // while it writes - Ctrl-C, a killed process - leaves production as it was, never this model under the previous pointer.
        var targetPath = ProductionSlot.BeginIncoming(productionPath);
        try
        {
            // Copy model
            var targetModelPath = _fileSystem.CombinePath(targetPath, ModelFileName);
            await _fileSystem.CopyFileAsync(sourceModelPath, targetModelPath, overwrite: true, cancellationToken);

            // ② regression wave (heteroscedastic): promote the σ(x) model alongside when present, so the
            // production predict path can widen the conformal band per row. Non-regression / homoscedastic
            // experiments have no such file — the production model then serves the constant-width band.
            var sourceResidualPath = _fileSystem.CombinePath(experimentPath, ExperimentLayout.ResidualModelFileName);
            if (_fileSystem.FileExists(sourceResidualPath))
            {
                var targetResidualPath = _fileSystem.CombinePath(targetPath, ExperimentLayout.ResidualModelFileName);
                await _fileSystem.CopyFileAsync(sourceResidualPath, targetResidualPath, overwrite: true, cancellationToken);
            }

            // The drift reference travels with the model it describes; the slot is new, so one promoted from an experiment
            // without one does not keep the previous model's.
            var sourceDriftPath = _fileSystem.CombinePath(experimentPath, ExperimentLayout.DriftProfileFileName);
            var targetDriftPath = _fileSystem.CombinePath(targetPath, ExperimentLayout.DriftProfileFileName);
            if (_fileSystem.FileExists(sourceDriftPath))
                await _fileSystem.CopyFileAsync(sourceDriftPath, targetDriftPath, overwrite: true, cancellationToken);

            // So does the decision threshold: production answers at the threshold chosen for this model, or at
            // the trainer's own — never at the previous model's.
            // The calibration too, for the same reason.
            // An image-anomaly model is its bank and the record that names its vector space: they move together.
            foreach (var layer in new[]
            {
                ExperimentLayout.DecisionThresholdFileName, ExperimentLayout.CalibrationFileName, ExperimentLayout.TextEncodersFileName,
                ExperimentLayout.ImageEncoderFileName,
                ExperimentLayout.ImageAnomalyFileName, ExperimentLayout.PatchBankFileName, ExperimentLayout.SeriesFileName,
                ExperimentLayout.ForecastBandFileName, ExperimentLayout.AnomalyScoringFileName,
            })
            {
                var sourceLayerPath = _fileSystem.CombinePath(experimentPath, layer);
                var targetLayerPath = _fileSystem.CombinePath(targetPath, layer);
                if (_fileSystem.FileExists(sourceLayerPath))
                    await _fileSystem.CopyFileAsync(sourceLayerPath, targetLayerPath, overwrite: true, cancellationToken);
            }

            // The experiment's record, so that the slot answers without the staging folder: a model file does not say which of the
            // file's columns it reads, and one trained with some left out was given them all when its experiment was gone.
            var recordPath = _fileSystem.CombinePath(targetPath, ExperimentLayout.ProductionRecordDirectory);
            await _fileSystem.CreateDirectoryAsync(recordPath, cancellationToken);
            foreach (var file in ExperimentLayout.RecordFileNames.Append(ExperimentLayout.HeldOutLossesFileName))
            {
                var sourceRecordPath = _fileSystem.CombinePath(experimentPath, file);
                if (_fileSystem.FileExists(sourceRecordPath))
                    await _fileSystem.CopyFileAsync(sourceRecordPath, _fileSystem.CombinePath(recordPath, file), overwrite: true, cancellationToken);
            }

            // The history's entry goes in with the slot: whatever stops this process after the swap, the change is on record.
            await MLoop.Ops.Services.FilePromotionManager.WriteSlotRecordAsync(targetPath, record, cancellationToken);

            // Save production metadata — the single authority for the production pointer + its snapshot
            // (experimentId/metrics/task/trainer/label), read back via ProductionMetadata. This is the only
            // production-state artifact written; the parallel registry.json 'production' entry that used to
            // duplicate it was removed (ProductionMetadata remarks).
            var metadataPath = _fileSystem.CombinePath(targetPath, MetadataFileName);
            await _fileSystem.WriteJsonAsync(metadataPath, new
            {
                ModelName = resolvedName,
                experiment.ExperimentId,
                PromotedAt = DateTime.UtcNow,
                experiment.Metrics,
                experiment.Task,
                BestTrainer = experiment.Result?.BestTrainer,
                LabelColumn = experiment.Config.LabelColumn,
                // What the slot holds, as the promotion left it: a later load compares the file with this (ModelIntegrity).
                ModelSha256 = MLoop.Core.Models.ModelFingerprint.Sha256(targetModelPath),
                // And the file that decides its answers (an image-anomaly model's patch bank) — what the answers report as modelSha256.
                Fingerprint = MLoop.Core.Models.ModelFingerprint.Of(targetModelPath),
            }, cancellationToken);
        }
        catch
        {
            ProductionSlot.Abandon(productionPath);
            throw;
        }
        ProductionSlot.Commit(productionPath);

        await history.SettleAsync(resolvedName, CancellationToken.None);
    }

    /// <summary>
    /// The history entry for <paramref name="experiment"/> taking production from <paramref name="previous"/>:
    /// the gate's outcome is judged here, at the moment of the change, by the same rule <c>promote</c> applies.
    /// A gate refusal on a promotion that went ahead means it was forced; a rollback is not gated.
    /// </summary>
    internal static MLoop.Ops.Interfaces.PromotionRecord HistoryRecord(
        string modelName, ExperimentData experiment, string? previous, string action, string? gatePolicyRefusal = null,
        MLoop.Ops.Interfaces.PromotionOrigin? origin = null)
    {
        var metric = experiment.Metrics is { Count: > 0 } metrics
            ? MetricPolicy.ResolveCanonicalMetricKey(experiment.Config?.Metric ?? MetricNames.Auto, experiment.Task, metrics.Keys)
            : null;
        double? value = metric is not null && experiment.Metrics!.TryGetValue(metric, out var v) ? v : null;

        string gate;
        string? detail;
        if (action == MLoop.Ops.Interfaces.PromotionActions.Rollback)
        {
            (gate, detail) = (MLoop.Ops.Interfaces.PromotionGate.NotApplied, null);
        }
        else if ((QualityGateRefusal(experiment, experiment.Config?.Metric) ?? gatePolicyRefusal) is { } refusal)
        {
            (gate, detail) = (MLoop.Ops.Interfaces.PromotionGate.Forced, refusal);
        }
        else
        {
            (gate, detail) = (MLoop.Ops.Interfaces.PromotionGate.Passed, QualityGateWarning(experiment));
        }

        return new MLoop.Ops.Interfaces.PromotionRecord(
            modelName, experiment.ExperimentId, previous, action,
            $"{action}: {experiment.ExperimentId} (previous: {previous ?? "none"})",
            DateTimeOffset.UtcNow, gate, detail, metric, value, MLoop.Ops.Interfaces.PromotionOrigin.Clean(origin?.By), origin?.Via);
    }

    /// <inheritdoc />
    public async Task<ModelInfo?> GetProductionAsync(
        string modelName,
        CancellationToken cancellationToken = default)
    {
        var resolvedName = ResolveModelName(modelName);
        var metadata = await ProductionMetadata.ReadAsync(GetProductionPath(resolvedName), cancellationToken);

        if (metadata?.ExperimentId is null or "")
        {
            return null;
        }

        return new ModelInfo
        {
            ModelName = resolvedName,
            ExperimentId = metadata.ExperimentId,
            PromotedAt = metadata.PromotedAt ?? DateTime.UtcNow,
            Metrics = metadata.Metrics,
            ModelPath = GetProductionPath(resolvedName),
            Task = metadata.Task,
            BestTrainer = metadata.BestTrainer
        };
    }

    /// <inheritdoc />
    public async Task<IEnumerable<ModelInfo>> ListAsync(
        string? modelName = null,
        CancellationToken cancellationToken = default)
    {
        var models = new List<ModelInfo>();

        if (!string.IsNullOrEmpty(modelName))
        {
            // List production for specific model
            var model = await GetProductionAsync(modelName, cancellationToken);
            if (model != null)
            {
                models.Add(model);
            }
        }
        else
        {
            // List production across all models
            if (!_fileSystem.DirectoryExists(_modelsPath))
            {
                return models;
            }

            var modelDirs = Directory.GetDirectories(_modelsPath);
            foreach (var modelDir in modelDirs)
            {
                var name = Path.GetFileName(modelDir);
                try
                {
                    var model = await GetProductionAsync(name, cancellationToken);
                    if (model != null)
                    {
                        models.Add(model);
                    }
                }
                catch (UnreadableStateFileException damage)
                {
                    // Listed without a production entry, with the damage said: not as a model that has none.
                    Notices.Warn($"{damage.Path} cannot be read ({damage.Reason}); '{name}' is left out of the production list.");
                }
                catch
                {
                    // Skip models with invalid registry
                }
            }
        }

        return models.OrderBy(m => m.ModelName == ConfigDefaults.DefaultModelName ? 0 : 1)
                     .ThenBy(m => m.ModelName, StringComparer.OrdinalIgnoreCase);
    }

    /// <inheritdoc />
    public string GetProductionPath(string modelName)
    {
        var resolvedName = ResolveModelName(modelName);
        var modelPath = _fileSystem.CombinePath(_modelsPath, resolvedName);
        return _fileSystem.CombinePath(modelPath, ProductionDirectory);
    }

    /// <inheritdoc />
    public bool HasProduction(string modelName)
    {
        var productionPath = GetProductionPath(modelName);
        var modelFilePath = _fileSystem.CombinePath(productionPath, ModelFileName);
        return _fileSystem.FileExists(modelFilePath);
    }

    /// <inheritdoc />
    public string GetProductionModelFile(string modelName)
    {
        var productionPath = GetProductionPath(modelName);
        return _fileSystem.CombinePath(productionPath, ModelFileName);
    }

    /// <inheritdoc />
    public async Task<PromotionDecision> DecideAsync(
        string modelName, string experimentId, string primaryMetric, CancellationToken cancellationToken = default)
    {
        var resolvedName = ResolveModelName(modelName);
        var experiment = await _experimentStore.LoadAsync(resolvedName, experimentId, cancellationToken);
        if (QualityGateRefusal(experiment, primaryMetric) is { } gateRefusal)
            return new PromotionDecision(false, $"the quality gate refuses it: {gateRefusal}");

        var (beats, reason, sameRows, recordedScores) = await AgainstProductionAsync(resolvedName, experiment, primaryMetric, cancellationToken);
        if (!beats)
            return new PromotionDecision(false, reason, sameRows);

        // The project's own rules last: they cost an evaluation, which a model the fixed gate or the
        // production comparison already holds back does not need.
        return await GatePolicyRefusalAsync(resolvedName, experimentId, cancellationToken) is { } policyRefusal
            ? new PromotionDecision(false, $"the gate policy refuses it: {policyRefusal}", sameRows, policyRefusal)
            : new PromotionDecision(true, null, sameRows, RecordedScores: recordedScores);
    }

    /// <inheritdoc />
    public async Task<bool> ShouldPromoteAsync(
        string modelName, string experimentId, string primaryMetric, CancellationToken cancellationToken = default)
        => (await DecideAsync(modelName, experimentId, primaryMetric, cancellationToken)).Promote;

    /// <inheritdoc />
    public async Task<string?> GatePolicyRefusalAsync(string modelName, string experimentId, CancellationToken cancellationToken = default)
    {
        var resolvedName = ResolveModelName(modelName);
        var config = await new Configuration.ConfigLoader(_fileSystem, _projectDiscovery).LoadUserConfigAsync(cancellationToken);
        if (!config.Models.TryGetValue(resolvedName, out var definition) || definition.Gate is not { HasRules: true } policy)
            return null;
        var experiment = await _experimentStore.LoadAsync(resolvedName, experimentId, cancellationToken);
        return await GatePolicyCheck.RefusalAsync(policy, _projectRoot, resolvedName, experimentId, experiment, _experimentStore, this, cancellationToken);
    }

    /// <inheritdoc />
    public async Task<string?> KeptInStagingReasonAsync(
        string modelName, string experimentId, string primaryMetric, CancellationToken cancellationToken = default)
        => (await DecideAsync(modelName, experimentId, primaryMetric, cancellationToken)).KeptReason;

    /// <inheritdoc />
    public async Task<string?> NotBeatingProductionReasonAsync(
        string modelName, string experimentId, string primaryMetric, CancellationToken cancellationToken = default)
    {
        var resolvedName = ResolveModelName(modelName);
        var experiment = await _experimentStore.LoadAsync(resolvedName, experimentId, cancellationToken);
        // The fixed gate has its own refusal (QualityGateRefusal); this answers only the comparison with production.
        return experiment.Metrics is null || QualityGateRefusal(experiment, primaryMetric) is not null
            ? null
            : (await AgainstProductionAsync(resolvedName, experiment, primaryMetric, cancellationToken)).KeptReason;
    }

    /// <summary>
    /// Whether the fixed gate and the comparison with production would promote <paramref name="experimentId"/>;
    /// <see cref="DecideAsync"/> adds the gate policy on top.
    /// </summary>
    public async Task<bool> ShouldPromoteOnMetricsAsync(
        string modelName, string experimentId, string primaryMetric, CancellationToken cancellationToken = default)
    {
        var resolvedName = ResolveModelName(modelName);
        var experiment = await _experimentStore.LoadAsync(resolvedName, experimentId, cancellationToken);
        return QualityGateRefusal(experiment, primaryMetric) is null
               && (await AgainstProductionAsync(resolvedName, experiment, primaryMetric, cancellationToken)).Beats;
    }

    /// <summary>
    /// The candidate, past the fixed gate, against the model in production: whether it may replace it, why not, and the comparison on
    /// the same rows when that is what decided — or what the recorded scores said when they let it through.
    /// </summary>
    private async Task<(bool Beats, string? KeptReason, string? SameRows, string? RecordedScores)> AgainstProductionAsync(
        string resolvedName, ExperimentData experiment, string primaryMetric, CancellationToken cancellationToken)
    {
        var production = await this.GetProductionOrNoneAsync(resolvedName, cancellationToken);
        if (production?.Metrics == null)
            return (true, null, null, null); // No production model yet (or it has no metrics), promote first model

        // The project asked for the candidate to be set against production on its own evaluation set,
        // row by row (gate.better_than_production). That comparison — made by the gate policy — is the one it
        // chose, and replaces both of those below.
        if (await PairedGateJudgesProductionAsync(resolvedName, cancellationToken))
            return (true, null, null, null);

        // Both models on the same rows, when the project has any. The recorded scores are each model's score on the
        // held-out part of the data it was trained on: once the data has moved they describe different
        // distributions, and the model that has stopped fitting keeps the better-looking number.
        var config = await new Configuration.ConfigLoader(_fileSystem, _projectDiscovery).LoadUserConfigAsync(cancellationToken);
        if (await PromotionComparison.JudgeAsync(_projectRoot, resolvedName, experiment.ExperimentId, experiment, production.ExperimentId,
                config, _experimentStore, this, cancellationToken) is { } sameRows)
            return Judged(sameRows);

        // Metrics weighted by different columns (or one weighted, one not) describe different
        // distributions; "better" between them is not a judgement either. An explicit promote decides.
        if (await IncomparableWithProductionAsync(resolvedName, experiment, production, cancellationToken) is { } incomparable)
            return (false, $"its metrics cannot be compared with production's: {incomparable}", null, null);

        // The same data split the same way: both runs held out the same rows and wrote down how their model did on each. Their two scores
        // differ by chance as well as by skill, and the paired rows tell the two apart where the numbers alone cannot.
        if (PromotionComparison.JudgeHeldOut(_experimentStore.GetExperimentPath(resolvedName, experiment.ExperimentId), GetProductionPath(resolvedName),
                _experimentStore.GetExperimentPath(resolvedName, production.ExperimentId), production.ExperimentId) is { } heldOut)
            return Judged(heldOut);

        // No metric to judge by means no judgement was made: neither the quality gate above nor a
        // comparison can run. Replacing a production model on that basis is a decision nobody took
        // — it once let a model scoring below zero replace one at 0.73 because the metric name was
        // the unresolved "auto". The first model still goes in (there is nothing to protect); after
        // that, promotion without a metric is left to an explicit `mloop promote`.
        var metricKey = MetricPolicy.ResolveCanonicalMetricKey(primaryMetric, experiment.Task, experiment.Metrics!.Keys);
        if (metricKey == null)
            return (false, "there is no metric to judge it against production by — promote it explicitly", null, null);

        // Production predates this metric (an older experiment): the new model passed the gate on
        // it, and there is nothing to compare against, so it goes in.
        if (!experiment.Metrics.TryGetValue(metricKey, out var candidate) || !production.Metrics.TryGetValue(metricKey, out var current))
            return (true, null, null, null);

        // For most metrics (accuracy, r_squared, auc, f1), higher is better; for error metrics (mae, rmse, mse), lower is.
        // The resolved canonical key, so the direction matches the value actually compared.
        if (MetricPolicy.IsErrorMetric(metricKey) ? candidate < current : candidate > current)
            return (true, null, null, string.Create(CultureInfo.InvariantCulture,
                $"its recorded {metricKey} is better than production's ({production.ExperimentId}): {candidate:0.####} vs {current:0.####}") +
                " — each is its own model's held-out score and the two were not compared row by row, so the difference may be chance; a declared test" +
                " file (data.test) makes such a comparison decide");
        return (false, string.Create(CultureInfo.InvariantCulture,
                $"it does not beat production ({production.ExperimentId}) on {metricKey}: {candidate:0.####} vs {current:0.####}") +
            $" — each is its own model's held-out score; `mloop evaluate {experiment.ExperimentId} <data> --against production` compares the two on the same rows," +
            " and a declared test file (data.test) or a gate (gate.data with gate.better_than_production) makes such a comparison decide", null, null);

        static (bool, string?, string?, string?) Judged(PromotionComparisonResult by)
            => (by.CandidateBetter, by.CandidateBetter ? null : by.Sentence, by.Sentence, null);
    }

    /// <summary>
    /// Whether the project's gate sets a candidate against production on an evaluation set
    /// (<c>gate.data</c> with <c>gate.better_than_production</c>) — the comparison that, when it is there, decides.
    /// </summary>
    private async Task<bool> PairedGateJudgesProductionAsync(string resolvedName, CancellationToken cancellationToken)
    {
        var config = await new Configuration.ConfigLoader(_fileSystem, _projectDiscovery).LoadUserConfigAsync(cancellationToken);
        return config.Models.TryGetValue(resolvedName, out var definition)
               && definition.Gate is { BetterThanProduction: true, Data: { } data }
               && !string.IsNullOrWhiteSpace(data);
    }

    /// <summary>
    /// Why the quality gate refuses <paramref name="experiment"/> as a production model, or
    /// <c>null</c> when it passes. The one statement of the gate: training's automatic promotion and
    /// an explicit <c>mloop promote</c> both read it. Before it was shared, only training applied it,
    /// so a model that predicted a single class (accuracy 0.99 on 0.6% positives, F1 0) went to
    /// production through an explicit promote without a word.
    /// </summary>
    public static string? QualityGateRefusal(ExperimentData experiment, string? primaryMetric)
    {
        if (experiment.Metrics is not { Count: > 0 } metrics)
        {
            return "it has no recorded metrics";
        }

        // User-facing metric aliases (e.g. "f1") differ from the canonical keys the
        // EvaluationEngine stores (e.g. "f1_score"). Resolve to the stored key so the
        // quality gate and production comparison operate on the right value instead of
        // silently failing the lookup (which blocked first-model auto-promotion).
        // When the project metric is the deferred "auto" (init leaves image/OD tasks as auto),
        // fall back to the task's canonical metric so the gate still engages instead of being
        // silently skipped.
        var metricKey = MetricPolicy.ResolveCanonicalMetricKey(primaryMetric ?? MetricNames.Auto, experiment.Task, metrics.Keys);

        // Extract the label's shape from the schema for the dynamic thresholds: how many classes
        // there are, and how strong a model that always answers with the most common one would be.
        var (classCount, majorityClassRatio) = LabelShape(experiment);

        // An undefined-metric sentinel (MetricSanitizer's direction-aware worst-case for a NaN/∞
        // measurement — e.g. an all-NaN-scoring degenerate model whose evaluator saw zero usable
        // rows) must never pass the gate, per the sanitizer's own contract. Checked explicitly
        // because the floor-threshold check below only gates higher-is-better metrics: a regression
        // optimized on rmse/mae/mse had NO floor at all, so rmse = MaxValue still auto-promoted as
        // the first production model.
        if (metricKey != null && MetricPolicy.IsUndefinedMetricSentinel(metricKey, metrics[metricKey]))
        {
            return $"its {metricKey} could not be measured (the evaluator produced no usable value)";
        }

        // Check minimum metric threshold (quality gate) — only when the metric is present.
        // Threshold and error-direction are computed from the RESOLVED canonical key, not the
        // raw user/project metric: "auto" and aliases ("f1", "r2") have no entry in the
        // threshold table, so using the raw value silently skipped the gate — the root of both.
        if (metricKey != null && !MetricPolicy.IsErrorMetric(metricKey))
        {
            // <=, not <: every threshold here is a "must be better than the trivial baseline"
            // floor (R² > 0 beats mean-prediction, AUC > 0.5 beats random, accuracy beats the
            // majority-class predictor, …) — sitting exactly on the floor means the model is
            // exactly as good as the trivial baseline, not better than it. A strict `<` let a
            // model that scored precisely at the floor (e.g. R² == 0.0 on a degenerate test
            // split) through as if it had passed.
            var minThreshold = MetricPolicy.GetMinimumMetricThreshold(metricKey, classCount, majorityClassRatio);
            if (minThreshold.HasValue && metrics[metricKey] <= minThreshold.Value)
            {
                return string.Create(CultureInfo.InvariantCulture,
                    $"its {metricKey} {metrics[metricKey]:F4} is at or below {minThreshold.Value:F4}, what a model that learned nothing scores");
            }
        }

        // An error metric has no floor of its own; R² at or below 0 says the model is no better than the mean.
        if (metricKey != null && MetricPolicy.NoBetterThanTheMean(metricKey, metrics) is { } rSquared)
        {
            return string.Create(CultureInfo.InvariantCulture,
                $"its r_squared {rSquared:F4} is no better than predicting the mean");
        }

        // Degenerate model detection: high accuracy but the model only ever predicts one
        // class (zero F1 on the positive class, or zero recall on the negative class)
        if (MetricPolicy.IsClassificationDegenerateModel(metrics))
        {
            return "it predicts only one class (its accuracy reflects the class balance, not learning)";
        }

        // A table anomaly model that calls most of the rows it was not fitted on anomalous has not found anomalies.
        if (MetricPolicy.FlagsMostHeldOutRows(experiment.Task, metrics) is { } flagged)
        {
            return string.Create(CultureInfo.InvariantCulture,
                $"it calls {flagged:P0} of the held-out rows anomalous (its threshold leaves only a small share of the training rows above it, so most of the data it was not fitted on reads as strange to it)");
        }

        // A project that says how the answer is decided today wants a model only where it is clearly better.
        return experiment.Result?.PresentRule?.Refusal();
    }

    /// <summary>
    /// Why <paramref name="experiment"/>'s metrics cannot be compared with production's, or
    /// <c>null</c> when they can: the two were measured with rows weighted by different columns, or
    /// one weighted and the other not — the same metric names over different distributions — or one on groups held out whole
    /// and the other on rows (<see cref="HeldOut"/>).
    /// </summary>
    public async Task<string?> IncomparableWithProductionAsync(
        string modelName, ExperimentData experiment, ModelInfo? production, CancellationToken cancellationToken = default)
    {
        if (production is null || production.ExperimentId == experiment.ExperimentId)
            return null;

        ExperimentConfig? productionConfig;
        try
        {
            productionConfig = (await _experimentStore.LoadAsync(modelName, production.ExperimentId, cancellationToken)).Config;
        }
        catch (Exception ex) when (ex is FileNotFoundException or DirectoryNotFoundException or InvalidOperationException)
        {
            return null; // production's experiment is gone; its recorded metrics are all there is to compare
        }

        var weighting = Weighting.Of(experiment.Config?.WeightColumn);
        var productionWeighting = Weighting.Of(productionConfig?.WeightColumn);
        var heldOut = HeldOut.By(experiment.Config?.SplitGroup);
        var productionHeldOut = HeldOut.By(productionConfig?.SplitGroup);
        if (heldOut != productionHeldOut)
            return $"its metrics are {heldOut} and production's ({production.ExperimentId}) are {productionHeldOut} — " +
                   "a split by row also scores what a model remembers of the groups it was trained on";
        if (weighting == productionWeighting)
            return null;

        return $"its metrics are {weighting} and production's ({production.ExperimentId}) are {productionWeighting} — " +
               "the same names over different distributions";
    }

    /// <summary>
    /// What the quality gate lets through but a reader of the model should still be told, or
    /// <c>null</c>. Today one shape: a binary model that ranks above chance yet answers one class at
    /// its default threshold (<see cref="MetricPolicy.SingleClassAtThreshold"/>). Every surface that
    /// shows <see cref="QualityGateRefusal"/> shows this beside it.
    /// </summary>
    public static string? QualityGateWarning(ExperimentData experiment)
    {
        if (experiment.Metrics is not { Count: > 0 } metrics)
            return null;
        var metricKey = MetricPolicy.ResolveCanonicalMetricKey(experiment.Config?.Metric ?? MetricNames.Auto, experiment.Task, metrics.Keys);
        var (classCount, majorityClassRatio) = LabelShape(experiment);
        var chance = metricKey != null && metrics.TryGetValue(metricKey, out var score)
            ? MetricPolicy.IndistinguishableFromTheFloor(
                metricKey, score, MetricPolicy.GetMinimumMetricThreshold(metricKey, classCount, majorityClassRatio), experiment.Result?.TestRows)
            : null;
        var warnings = new[] { MetricPolicy.SingleClassAtThreshold(metrics), chance }.Where(w => w != null).ToList();
        return warnings.Count == 0 ? null : string.Join("; ", warnings);
    }

    /// <summary>
    /// The label's shape as the schema recorded it: how many classes there are, and how strong a model that always answers with the
    /// most common one would be. The class count is null for a label with no recorded count; the majority share is null on
    /// experiments trained before it was recorded (for classes written as numbers, later than for words) — left null so a floor falls back to 1/N rather than to a
    /// fabricated 0.
    /// </summary>
    private static (int? ClassCount, double? MajorityClassRatio) LabelShape(ExperimentData experiment)
    {
        if (experiment.Config?.InputSchema?.Columns == null || experiment.Config.LabelColumn == null)
            return (null, null);
        var labelSchema = experiment.Config.InputSchema.Columns
            .FirstOrDefault(s => s.Name.Equals(experiment.Config.LabelColumn, StringComparison.OrdinalIgnoreCase));
        return (labelSchema?.UniqueValueCount > 0 ? labelSchema.UniqueValueCount : null, labelSchema?.MajorityClassRatio);
    }

    /// <inheritdoc />
    public async Task<PromotionDecision> AutoPromoteAsync(
        string modelName,
        string experimentId,
        string primaryMetric,
        MLoop.Ops.Interfaces.PromotionOrigin? origin = null,
        CancellationToken cancellationToken = default)
    {
        var decision = await DecideAsync(modelName, experimentId, primaryMetric, cancellationToken);
        if (decision.Promote)
            await PromoteAsync(modelName, experimentId, MLoop.Ops.Interfaces.PromotionActions.AutoPromote, null, origin, decision.Comparison, cancellationToken);
        return decision;
    }

    private static string ResolveModelName(string? name)
    {
        return MLoop.Core.Storage.ModelName.Resolve(name);
    }
}
