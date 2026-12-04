namespace MLoop.Core.Storage;

/// <summary>
/// The lock that every change of a model's production slot is made under. Promote, rollback, an automatic promotion at the
/// end of a training run and the backup taken before them each run in a process of their own, and <c>serve</c> is one more:
/// without a lock two of them replace <c>production/</c> files, the backup folder (named to the second) and the promotion
/// history at the same time — measured on 0.54.0, eighteen concurrent promotions ended with four failures and six history
/// lines lost.
/// </summary>
/// <remarks>
/// The lock is per model and not reentrant (it is an operating-system file lock held with no sharing): a method that holds it
/// must not call another that takes it. <see cref="AcquireAsync"/> is taken by the operation that changes the slot
/// (<c>ModelRegistry.PromoteAsync</c>, which also records the history inside it), by the backup
/// (<c>FilePromotionManager.BackupProductionAsync</c>) and by a file written beside the production model
/// (<see cref="ProductionSlot.UpdateIfServingAsync"/>), never by a method one of those calls; a reader that finds no slot takes it
/// only to recover one (<see cref="ProductionSlot.RecoverForReaderAsync"/>, without waiting on a holder for long).
/// </remarks>
public static class ProductionSlotLock
{
    /// <summary>Where the lock of <paramref name="modelName"/> is kept: <c>.mloop/temp/locks/&lt;model&gt;-production.lock</c>.</summary>
    public static string PathFor(string projectRoot, string modelName) =>
        ExclusiveFileLock.PathFor(projectRoot, $"{ModelName.Require(modelName)}-production");

    /// <summary>Waits for the other holder of the model's production slot; the timeout names the lock file.</summary>
    public static Task<ExclusiveFileLock> AcquireAsync(
        string projectRoot, string modelName, CancellationToken cancellationToken = default) =>
        ExclusiveFileLock.AcquireAsync(PathFor(projectRoot, modelName), cancellationToken: cancellationToken);
}
