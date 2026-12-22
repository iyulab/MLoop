using System.Text.Json;
using MLoop.Core.Storage;
using MLoop.Ops.Interfaces;

namespace MLoop.Ops.Services;

/// <summary>
/// Filesystem-based promotion support: backs up the current production model and
/// records promotion history. The promotion copy itself is performed by the
/// authoritative <c>ModelRegistry</c> (CLI/REST); this service reads the current
/// production pointer from the same single authority (<c>production/metadata.json</c>
/// via <see cref="ProductionMetadata"/>) that the registry writes and reads, so all
/// three production-state consumers agree.
/// </summary>
public sealed class FilePromotionManager : IPromotionManager
{
    private readonly string _projectRoot;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        WriteIndented = true
    };

    public FilePromotionManager(string projectRoot)
    {
        _projectRoot = projectRoot ?? throw new ArgumentNullException(nameof(projectRoot));
    }

    public async Task RecordAsync(PromotionRecord record, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(record);
        var historyPath = GetHistoryPath(record.ModelName);
        Directory.CreateDirectory(Path.GetDirectoryName(historyPath)!);

        var records = new List<PromotionRecord>();
        if (File.Exists(historyPath))
            records = await MLoop.Core.Storage.JsonRecord.ReadAsync<List<PromotionRecord>>(historyPath, JsonOptions, cancellationToken).ConfigureAwait(false);

        records.Add(record);

        // Replaced whole, so a process that dies while writing leaves the previous history and not a cut file. The
        // read-add-write above is one step only under the production slot lock (ProductionSlotLock), which the caller holds.
        await MLoop.Core.Storage.AtomicFile.ReplaceAsync(historyPath,
            temporary => File.WriteAllTextAsync(temporary, JsonSerializer.Serialize(records, JsonOptions), cancellationToken),
            cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Writes the entry of the change that makes the slot in <paramref name="slotDirectory"/>, before the slot is put in place.</summary>
    internal static Task WriteSlotRecordAsync(string slotDirectory, PromotionRecord record, CancellationToken cancellationToken)
        => File.WriteAllTextAsync(Path.Combine(slotDirectory, ExperimentLayout.ProductionPromotionFileName),
            JsonSerializer.Serialize(record, JsonOptions), cancellationToken);

    /// <summary>
    /// Writes the entry of the change that made the slot in place into the history, when it is not there yet. The caller holds the
    /// production slot lock.
    /// </summary>
    internal async Task SettleAsync(string modelName, CancellationToken cancellationToken)
    {
        var written = await ReadHistoryFileAsync(modelName, cancellationToken).ConfigureAwait(false);
        if (await SlotRecordAsync(modelName, cancellationToken).ConfigureAwait(false) is { } made && !Holds(written, made))
            await RecordAsync(made, cancellationToken).ConfigureAwait(false);
    }

    private static bool Holds(IEnumerable<PromotionRecord> history, PromotionRecord made)
        => history.Any(r => r.Timestamp == made.Timestamp && r.ExperimentId == made.ExperimentId);

    private async Task<PromotionRecord?> SlotRecordAsync(string modelName, CancellationToken cancellationToken)
    {
        var slot = Path.Combine(GetModelPath(modelName), ExperimentLayout.ProductionDirectory);
        await ProductionSlot.RecoverForReaderAsync(slot, cancellationToken).ConfigureAwait(false);
        try
        {
            return JsonSerializer.Deserialize<PromotionRecord>(
                await File.ReadAllTextAsync(Path.Combine(slot, ExperimentLayout.ProductionPromotionFileName), cancellationToken).ConfigureAwait(false), JsonOptions);
        }
        // No slot, one promoted before the entry was part of it, or an entry someone damaged: the history file is what there is.
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    public async Task<string?> BackupProductionAsync(
        string modelName,
        CancellationToken cancellationToken = default)
    {
        var modelPath = GetModelPath(modelName);
        var productionPath = Path.Combine(modelPath, ExperimentLayout.ProductionDirectory);

        // A promotion in another process must not replace the slot half way through the copy.
        using var slotLock = await MLoop.Core.Storage.ProductionSlotLock.AcquireAsync(_projectRoot, modelName, cancellationToken)
            .ConfigureAwait(false);
        // A change of the slot stopped part way is finished (or undone) first, so the backup copies a whole slot.
        MLoop.Core.Storage.ProductionSlot.Recover(productionPath);

        // The presence of the production directory — not a registry file — is what
        // determines whether there is anything to back up. Reading a separate registry
        // for the experiment id used to make this silently skip the backup whenever that
        // file was absent (it always was: ModelRegistry writes registry.json, not the old
        // model-registry.json), risking irrecoverable loss of the previous production model.
        if (!Directory.Exists(productionPath))
            return null;

        var currentExpId = await GetProductionExperimentIdAsync(modelName, cancellationToken).ConfigureAwait(false);

        // Label the backup with the experiment id when known, falling back to a generic
        // prefix so a production directory is still backed up even without metadata.
        var label = string.IsNullOrEmpty(currentExpId) ? "production" : currentExpId;
        var backupPath = Path.Combine(modelPath, "backups",
            $"{label}-{MLoop.Core.Storage.TimestampKeys.Stamp(DateTimeOffset.UtcNow)}");
        Directory.CreateDirectory(Path.GetDirectoryName(backupPath)!);
        try
        {
            CopyDirectory(productionPath, backupPath);
        }
        catch
        {
            // A backup that stopped half way looks like a whole one in backups/ and is not one: a full disk left
            // such directories behind. Whatever stopped the copy is reported; the leftover is not kept.
            try { Directory.Delete(backupPath, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
            throw;
        }

        return backupPath;
    }

    /// <inheritdoc />
    /// <remarks>
    /// A change of production whose process died before it wrote the history file is read from the slot it made
    /// (<see cref="ExperimentLayout.ProductionPromotionFileName"/>), so what production holds is always accounted for.
    /// </remarks>
    public async Task<IReadOnlyList<PromotionRecord>> GetHistoryAsync(
        string modelName,
        CancellationToken cancellationToken = default)
    {
        // The slot first: a promotion that ends between the two reads is then in the file.
        var made = await SlotRecordAsync(modelName, cancellationToken).ConfigureAwait(false);
        var written = await ReadHistoryFileAsync(modelName, cancellationToken).ConfigureAwait(false);
        return made is null || Holds(written, made) ? written : [.. written, made];
    }

    private async Task<IReadOnlyList<PromotionRecord>> ReadHistoryFileAsync(string modelName, CancellationToken cancellationToken)
    {
        var historyPath = GetHistoryPath(modelName);
        if (!File.Exists(historyPath))
            return [];

        return await MLoop.Core.Storage.JsonRecord.ReadAsync<List<PromotionRecord>>(historyPath, JsonOptions, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Reads the current production experiment id from the production model's own
    /// <c>metadata.json</c> (the authoritative artifact ModelRegistry writes on promotion).
    /// Returns null when no production model or metadata exists.
    /// </summary>
    private async Task<string?> GetProductionExperimentIdAsync(
        string modelName,
        CancellationToken cancellationToken)
    {
        var productionDir = Path.Combine(
            GetModelPath(modelName),
            ExperimentLayout.ProductionDirectory);

        // The backup is made before a promotion replaces the pointer, so a pointer that cannot be read must not stop it - the
        // backup is then labelled generically (below) - and the promotion is what writes the pointer again.
        var (metadata, _) = await ProductionMetadata.TryReadAsync(productionDir, cancellationToken).ConfigureAwait(false);
        return metadata?.ExperimentId;
    }

    public static void CopyDirectory(string source, string destination)
    {
        Directory.CreateDirectory(destination);

        foreach (var file in Directory.GetFiles(source))
        {
            File.Copy(file, Path.Combine(destination, Path.GetFileName(file)), overwrite: true);
        }

        foreach (var dir in Directory.GetDirectories(source))
        {
            CopyDirectory(dir, Path.Combine(destination, Path.GetFileName(dir)));
        }
    }

    private string GetModelPath(string modelName)
        => Path.Combine(_projectRoot, "models", MLoop.Core.Storage.ModelName.Require(modelName));

    private string GetHistoryPath(string modelName)
        => Path.Combine(GetModelPath(modelName), "promotion-history.json");
}
