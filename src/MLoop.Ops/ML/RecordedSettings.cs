using System.Text.Json;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Ops.FileSystem;

namespace MLoop.Ops.ML;

/// <summary>
/// The trainer and hyperparameters an earlier run settled on, read from the trial leaderboard kept with its experiment — what a run trains again when it is
/// told not to search (<see cref="TrainingConfig.Fixed"/>). A table that is trained again every month on new rows rarely needs a new search, and
/// the search is most of the time.
/// </summary>
public static class RecordedSettings
{
    /// <summary>The word that names the model in production instead of an experiment.</summary>
    public const string Production = "production";

    private static readonly JsonSerializerOptions Options = new() { PropertyNameCaseInsensitive = true };

    /// <summary>
    /// The settings of <paramref name="source"/> — an experiment id, or <see cref="Production"/> — for a run of <paramref name="task"/>, with the
    /// experiment they came from; or why there are none.
    /// </summary>
    public static async Task<(TrainerDescriptor? Settings, string? ExperimentId, string? Refusal)> OfAsync(
        IExperimentStore store, IModelRegistry registry, string modelName, string source, string task, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(registry);
        (TrainerDescriptor?, string?, string?) Refuse(string why) => (null, null, why);

        if (TrainingRunner.TrainersOf(task).Count == 0)
            return Refuse($"'{task}' runs no trainer search, so there are no settings to take from an earlier run.");
        var id = source.Trim();
        if (string.Equals(id, Production, StringComparison.OrdinalIgnoreCase))
        {
            if ((await registry.GetProductionAsync(modelName, cancellationToken).ConfigureAwait(false))?.ExperimentId is not { } serving)
                return Refuse($"No model is in production for '{modelName}', so there are no settings to take from it.");
            id = serving;
        }
        if (!ExperimentLayout.IsFolderName(id))
            return Refuse($"'{id}' is not an experiment id.");
        var leaderboard = Path.Combine(store.GetExperimentPath(modelName, id), ExperimentLayout.LeaderboardFileName);
        if (!File.Exists(leaderboard))
            return Refuse($"The trials of {modelName}/{id} are not there (its folder is gone, or it ran no search), so its settings are not known.");
        try
        {
            var data = await store.LoadAsync(modelName, id, cancellationToken).ConfigureAwait(false);
            if (!string.Equals(TaskTypes.Canonical(data.Task), TaskTypes.Canonical(task), StringComparison.Ordinal))
                return Refuse($"{modelName}/{id} is a {data.Task} run, not a {task} one.");
            var ranked = await JsonRecord.ReadAsync<Ranked>(leaderboard, Options, cancellationToken).ConfigureAwait(false);
            // The model's own trial: the one marked, when a smaller model stood in for the top score; else the first of the ranking.
            var winner = ranked.Trials.FirstOrDefault(t => t.Selected) ?? ranked.Trials.FirstOrDefault(t => t.Error is null);
            return winner is null
                ? Refuse($"No trial of {modelName}/{id} scored, so it has no settings to take.")
                : (new TrainerDescriptor { Name = winner.Trainer.Name, Parameters = winner.Trainer.Parameters }, id, null);
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException or UnreadableStateFileException)
        {
            return Refuse($"The trials of {modelName}/{id} cannot be read: {ex.Message}");
        }
    }

    private sealed record Ranked(IReadOnlyList<TrialRecord> Trials);
}
