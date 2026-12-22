using MLoop.Core.Models;

namespace MLoop.Core.Storage;

/// <summary>
/// Replaces a model's production slot whole. A promotion writes the new slot beside the old one
/// (<c>production.incoming</c>, its pointer <c>metadata.json</c> last), then swaps the two directories with two renames
/// (<c>production</c> → <c>production.retired</c>, <c>production.incoming</c> → <c>production</c>) and removes the retired one.
/// A promotion stopped while it writes leaves the slot as it was; one stopped between the two renames is finished by the next
/// change of the slot, or by the next read that finds no slot (<see cref="RecoverForReaderAsync"/>). Before this the slot was
/// replaced file by file, and a promotion stopped half way - Ctrl-C after the first file - left the new model answering under
/// the old experiment's pointer, schema and calibration until the next promotion.
/// </summary>
/// <remarks>
/// Every method but <see cref="RecoverForReaderAsync"/> and <see cref="UpdateIfServingAsync"/> expects the caller to hold the
/// model's <see cref="ProductionSlotLock"/>; those two take it themselves. The two siblings sit beside the slot in
/// <c>models/&lt;name&gt;/</c> so the renames never cross a volume.
/// </remarks>
public static class ProductionSlot
{
    private const int MoveAttempts = 20;
    private static readonly TimeSpan MoveRetryDelay = TimeSpan.FromMilliseconds(50);
    private static readonly TimeSpan ReaderWait = TimeSpan.FromSeconds(5);

    /// <summary>Where a promotion writes the slot it is about to put in place.</summary>
    public static string IncomingPath(string productionDirectory) => Trim(productionDirectory) + ".incoming";

    /// <summary>Where the replaced slot waits between the two renames.</summary>
    public static string RetiredPath(string productionDirectory) => Trim(productionDirectory) + ".retired";

    /// <summary>
    /// Brings the slot to a whole state after a change that stopped part way: a complete incoming slot (its pointer readable and
    /// naming the hash of its <c>model.zip</c>) with no slot in place is put in place, a retired slot with nothing to replace it is put
    /// back, and what is left beside the slot is removed. Does nothing when nothing is left beside it.
    /// </summary>
    public static void Recover(string productionDirectory)
    {
        var incoming = IncomingPath(productionDirectory);
        var retired = RetiredPath(productionDirectory);
        if (!Directory.Exists(productionDirectory))
        {
            if (Directory.Exists(incoming) && IsComplete(incoming))
                Move(incoming, productionDirectory);
            else if (Directory.Exists(retired))
                Move(retired, productionDirectory);
        }
        DeleteQuietly(incoming);
        DeleteQuietly(retired);
    }

    /// <summary>An empty incoming slot to write the new one in (one left by an earlier stopped promotion is removed).</summary>
    public static string BeginIncoming(string productionDirectory)
    {
        var incoming = IncomingPath(productionDirectory);
        if (Directory.Exists(incoming))
            Directory.Delete(incoming, recursive: true);
        Directory.CreateDirectory(incoming);
        return incoming;
    }

    /// <summary>Removes an incoming slot whose writing stopped; the slot in place is untouched.</summary>
    public static void Abandon(string productionDirectory) => DeleteQuietly(IncomingPath(productionDirectory));

    /// <summary>
    /// Puts the complete incoming slot in place of the current one. Not cancellable: once the first rename is made the second
    /// follows, and if it cannot be made the retired slot is put back.
    /// </summary>
    /// <exception cref="InvalidOperationException">The incoming slot has no pointer naming its model's hash.</exception>
    public static void Commit(string productionDirectory)
    {
        var incoming = IncomingPath(productionDirectory);
        var retired = RetiredPath(productionDirectory);
        if (!IsComplete(incoming))
            throw new InvalidOperationException($"{incoming} is not a complete production slot: its pointer does not name the hash of its model.");

        if (Directory.Exists(retired))
            Directory.Delete(retired, recursive: true);
        var replacing = Directory.Exists(productionDirectory);
        if (replacing)
            Move(productionDirectory, retired);
        try
        {
            Move(incoming, productionDirectory);
        }
        catch
        {
            if (replacing)
                try { Move(retired, productionDirectory); } catch (IOException) { } catch (UnauthorizedAccessException) { }
            throw;
        }
        // The new slot is in place; a retired one that cannot be removed now is removed by the next change.
        DeleteQuietly(retired);
    }

    /// <summary>
    /// For a reader that found no slot: when a stopped change left one beside it, waits for the model's lock (a change in progress
    /// finishes; at most a few seconds) and recovers. Returns at once when there is nothing beside the slot, and never throws for
    /// a lock it cannot take - the read then goes on as "no slot".
    /// </summary>
    public static async Task RecoverForReaderAsync(string productionDirectory, CancellationToken cancellationToken = default)
    {
        if (Directory.Exists(productionDirectory)
            || !(Directory.Exists(IncomingPath(productionDirectory)) || Directory.Exists(RetiredPath(productionDirectory)))
            || LockPathOf(productionDirectory) is not { } lockPath)
            return;

        var until = DateTime.UtcNow + ReaderWait;
        while (!Directory.Exists(productionDirectory))
        {
            try
            {
                using var held = ExclusiveFileLock.TryAcquire(lockPath);
                if (held is not null)
                {
                    Recover(productionDirectory);
                    return;
                }
            }
            catch (IOException ex) when (DiskFull.Is(ex))
            {
                return;
            }
            if (DateTime.UtcNow > until)
                return;
            await Task.Delay(20, cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// What <paramref name="read"/> makes of several files of the slot <paramref name="file"/> lies in, all of one promotion: when the slot
    /// was replaced while it read, it reads again with the model's lock held, so no promotion can come between. A file outside a production
    /// slot is simply read. <paramref name="read"/> can run twice and must leave nothing behind from the first time.
    /// </summary>
    /// <remarks>
    /// The lock is taken only after a replacement was seen: an ordinary load neither waits for a promotion nor holds one up. If the lock
    /// cannot be had within a few seconds the second read is made without it.
    /// </remarks>
    public static T ReadWhole<T>(string file, Func<T> read)
    {
        ArgumentNullException.ThrowIfNull(read);
        var slot = Path.GetDirectoryName(Path.GetFullPath(file));
        if (slot is null || Path.GetFileName(slot) != ExperimentLayout.ProductionDirectory || LockPathOf(slot) is not { } lockPath)
            return read();

        var before = PointerText(slot);
        try
        {
            var whole = read();
            if (PointerText(slot) == before)
                return whole;
        }
        // Between the two renames there is no slot, and files read across them can fail in any way; a failure with the slot in place
        // and unchanged is the model's own.
        catch (Exception) when (PointerText(slot) != before || (before is null && BeingReplaced(slot)))
        {
        }

        using var held = AcquireForReader(lockPath);
        if (held is not null)
            Recover(slot);
        return read();
    }

    /// <summary>
    /// <see cref="ReadWhole{T}"/> for a read that awaits: what <paramref name="read"/> makes of the slot <paramref name="file"/> lies in -
    /// its pointer, the experiment record the pointer names, the model - all of one promotion. A server request reads the three one after
    /// another; a promotion in between would answer with one experiment's model under another's name and schema.
    /// </summary>
    /// <remarks>
    /// <paramref name="read"/> can run twice and must leave nothing behind from the first time. When it runs again it runs with the model's
    /// lock held, so it must not take that lock itself; a <see cref="ScoringModel"/> load inside it does not (it sees no replacement).
    /// </remarks>
    public static async Task<T> ReadWholeAsync<T>(string file, Func<Task<T>> read, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(read);
        var slot = Path.GetDirectoryName(Path.GetFullPath(file));
        if (slot is null || Path.GetFileName(slot) != ExperimentLayout.ProductionDirectory || LockPathOf(slot) is not { } lockPath)
            return await read().ConfigureAwait(false);

        var before = PointerText(slot);
        try
        {
            var whole = await read().ConfigureAwait(false);
            if (PointerText(slot) == before)
                return whole;
        }
        catch (Exception) when (PointerText(slot) != before || (before is null && BeingReplaced(slot)))
        {
        }

        using var held = await AcquireForReaderAsync(lockPath, cancellationToken).ConfigureAwait(false);
        if (held is not null)
            Recover(slot);
        return await read().ConfigureAwait(false);
    }

    /// <summary>
    /// The slot's pointer as it stands, to compare with itself later: a different value means the slot was replaced in between (every
    /// promotion writes its own pointer, so a promotion and its undoing differ too). <see langword="null"/> when there is no slot.
    /// For a reader that cannot read the slot's files in one <see cref="ReadWhole{T}"/>: it notes this before reading which experiment
    /// production is, and refuses what it read when the value has changed by the time it would answer.
    /// </summary>
    public static string? Pointer(string productionDirectory) => PointerText(Trim(productionDirectory));

    private static bool BeingReplaced(string slot)
        => Directory.Exists(slot) || Directory.Exists(IncomingPath(slot)) || Directory.Exists(RetiredPath(slot));

    private static string? PointerText(string slot)
    {
        try { return File.ReadAllText(Path.Combine(slot, ExperimentLayout.MetadataFileName)); }
        catch (IOException) { return null; }
        catch (UnauthorizedAccessException) { return null; }
    }

    private static async Task<IDisposable?> AcquireForReaderAsync(string lockPath, CancellationToken cancellationToken)
    {
        var until = DateTime.UtcNow + ReaderWait;
        while (DateTime.UtcNow < until)
        {
            try
            {
                if (ExclusiveFileLock.TryAcquire(lockPath) is { } held)
                    return held;
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException) { return null; }
            await Task.Delay(20, cancellationToken).ConfigureAwait(false);
        }
        return null;
    }

    private static IDisposable? AcquireForReader(string lockPath)
    {
        var until = DateTime.UtcNow + ReaderWait;
        while (DateTime.UtcNow < until)
        {
            try
            {
                if (ExclusiveFileLock.TryAcquire(lockPath) is { } held)
                    return held;
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException or IOException) { return null; }
            Thread.Sleep(20);
        }
        return null;
    }

    /// <summary>
    /// Runs <paramref name="update"/> on the slot, under the model's lock, when the slot still serves <paramref name="experimentId"/> -
    /// a file written beside a production model (a decision threshold, a calibration) must not land beside the next promotion's
    /// model. Returns whether it ran.
    /// </summary>
    public static async Task<bool> UpdateIfServingAsync(
        string productionDirectory, string experimentId, Action<string> update, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(update);
        var lockPath = LockPathOf(productionDirectory)
            ?? throw new ArgumentException($"{productionDirectory} is not a model's production slot (models/<name>/production).", nameof(productionDirectory));
        using var held = await ExclusiveFileLock.AcquireAsync(lockPath, cancellationToken: cancellationToken).ConfigureAwait(false);
        Recover(productionDirectory);
        var (pointer, _) = await ProductionMetadata.TryReadAsync(productionDirectory, cancellationToken).ConfigureAwait(false);
        if (pointer is null || !string.Equals(pointer.ExperimentId, experimentId, StringComparison.OrdinalIgnoreCase))
            return false;
        update(productionDirectory);
        return true;
    }

    /// <summary>Whether <paramref name="slot"/> holds a model and a pointer that names the model's hash - the pointer is written last.</summary>
    private static bool IsComplete(string slot)
    {
        var model = Path.Combine(slot, ExperimentLayout.ModelFileName);
        if (!File.Exists(model))
            return false;
        var (pointer, damage) = ProductionMetadata.TryReadAsync(slot).GetAwaiter().GetResult();
        return damage is null
            && !string.IsNullOrWhiteSpace(pointer?.ModelSha256)
            && string.Equals(pointer.ModelSha256, ModelFingerprint.Sha256(model), StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>The lock of the model whose slot is <paramref name="productionDirectory"/> (<c>&lt;root&gt;/models/&lt;name&gt;/production</c>), or <c>null</c> when it is not laid out so.</summary>
    private static string? LockPathOf(string productionDirectory)
    {
        var full = Path.GetFullPath(Trim(productionDirectory));
        var modelDirectory = Path.GetDirectoryName(full);
        var modelsDirectory = modelDirectory is null ? null : Path.GetDirectoryName(modelDirectory);
        var root = modelsDirectory is null ? null : Path.GetDirectoryName(modelsDirectory);
        if (root is null || !string.Equals(Path.GetFileName(modelsDirectory), ExperimentLayout.ModelsDirectory, StringComparison.Ordinal))
            return null;
        try { return ProductionSlotLock.PathFor(root, Path.GetFileName(modelDirectory!)); }
        catch (InvalidModelNameException) { return null; }
    }

    // A directory holding a file another process has open cannot be renamed on Windows; a reader holds model.zip for the
    // moment it loads it.
    private static void Move(string from, string to)
    {
        for (var attempt = 1; ; attempt++)
        {
            try
            {
                Directory.Move(from, to);
                return;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException && attempt < MoveAttempts)
            {
                Thread.Sleep(MoveRetryDelay);
            }
        }
    }

    private static void DeleteQuietly(string directory)
    {
        try
        {
            if (Directory.Exists(directory))
                Directory.Delete(directory, recursive: true);
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    private static string Trim(string path) => Path.TrimEndingDirectorySeparator(path);
}
