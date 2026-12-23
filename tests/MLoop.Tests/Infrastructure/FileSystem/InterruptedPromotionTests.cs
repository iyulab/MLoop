using System.Reflection;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;
using MLoop.Ops.Interfaces;

namespace MLoop.Tests.Infrastructure.FileSystem;

/// <summary>
/// A promotion stopped half way — Ctrl-C (the cancellation it is given), or the process ended. The slot is replaced file by file with
/// the pointer (<c>metadata.json</c>) last, so whatever stops it between two files leaves the slot as it stood then.
/// </summary>
[Collection("FileSystem")]
public sealed class InterruptedPromotionTests : IDisposable
{
    private const string Model = "default";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-interrupt-" + Guid.NewGuid());
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();

    public InterruptedPromotionTests()
    {
        Directory.CreateDirectory(Path.Combine(_root, ".mloop"));
        Directory.SetCurrentDirectory(_root);
    }

    public void Dispose()
    {
        Directory.SetCurrentDirectory(_originalDirectory);
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    [Fact]
    public async Task A_promotion_cancelled_after_its_first_file_leaves_a_slot_of_one_experiment()
    {
        await SeedExperimentAsync("exp-001");
        await SeedExperimentAsync("exp-002");
        await Registry(new FileSystemManager()).PromoteAsync(Model, "exp-001");

        using var stop = new CancellationTokenSource();
        var fileSystem = CancelAfterFirstCopy.Wrap(new FileSystemManager(), stop);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => Registry(fileSystem).PromoteAsync(Model, "exp-002", PromotionActions.Promote, null, null, stop.Token));

        var slot = Path.Combine(_root, ExperimentLayout.ModelsDirectory, Model, ExperimentLayout.ProductionDirectory);
        var pointer = (await ProductionMetadata.ReadAsync(slot))?.ExperimentId;
        var model = await File.ReadAllTextAsync(Path.Combine(slot, ExperimentLayout.ModelFileName));
        var calibration = await File.ReadAllTextAsync(Path.Combine(slot, ExperimentLayout.CalibrationFileName));
        // Whichever experiment the slot holds, it holds all of it: the pointer, the model and the model's calibration.
        Assert.Equal("model of " + pointer, model);
        Assert.Contains(pointer!, calibration, StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_promotion_stopped_after_the_swap_is_still_in_the_history_and_the_next_one_writes_it_down()
    {
        foreach (var id in new[] { "exp-001", "exp-002", "exp-003" })
            await SeedExperimentAsync(id);
        var registry = Registry(new FileSystemManager());
        await registry.PromoteAsync(Model, "exp-001");
        var historyFile = Path.Combine(_root, ExperimentLayout.ModelsDirectory, Model, "promotion-history.json");
        var before = await File.ReadAllTextAsync(historyFile);
        await registry.PromoteAsync(Model, "exp-002", PromotionActions.AutoPromote, null, new PromotionOrigin(PromotionVia.Retrain, "turn-0004"));
        // What a process killed between the swap of the slot and the history's write leaves: the new slot, the old history file.
        await File.WriteAllTextAsync(historyFile, before);

        var manager = new MLoop.Ops.Services.FilePromotionManager(_root);
        var read = await manager.GetHistoryAsync(Model);
        Assert.Equal(["exp-001", "exp-002"], read.Select(r => r.ExperimentId));
        Assert.Equal(("exp-001", "turn-0004", PromotionVia.Retrain), (read[1].PreviousExperimentId, read[1].By, read[1].Via));

        await registry.PromoteAsync(Model, "exp-003");
        Assert.Equal(["exp-001", "exp-002", "exp-003"], (await manager.GetHistoryAsync(Model)).Select(r => r.ExperimentId));
        Assert.Contains("turn-0004", await File.ReadAllTextAsync(historyFile), StringComparison.Ordinal);
    }

    private static ModelRegistry Registry(IFileSystemManager fileSystem)
    {
        var discovery = new ProjectDiscovery(fileSystem);
        return new ModelRegistry(fileSystem, discovery, new ExperimentStore(fileSystem, discovery));
    }

    private async Task SeedExperimentAsync(string id)
    {
        var fileSystem = new FileSystemManager();
        var store = new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem));
        Directory.CreateDirectory(store.GetExperimentPath(Model, id));
        await File.WriteAllTextAsync(Path.Combine(store.GetExperimentPath(Model, id), "model.zip"), "model of " + id);
        await File.WriteAllTextAsync(Path.Combine(store.GetExperimentPath(Model, id), ExperimentLayout.CalibrationFileName), "{\"of\":\"" + id + "\"}");
        await store.SaveAsync(Model, new ExperimentData
        {
            ModelName = Model,
            ExperimentId = id,
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "regression",
            Config = new ExperimentConfig { DataFile = "t.csv", LabelColumn = "y", TimeLimitSeconds = 10, Metric = "r_squared", TestSplit = 0.2 },
            Metrics = new Dictionary<string, double> { ["r_squared"] = 0.9 },
        }, CancellationToken.None);
    }

    // Passes every call through, and cancels once the first file copy is done — the moment a Ctrl-C could land.
    public class CancelAfterFirstCopy : DispatchProxy
    {
        private IFileSystemManager _inner = null!;
        private CancellationTokenSource _stop = null!;
        private int _copies;

        public static IFileSystemManager Wrap(IFileSystemManager inner, CancellationTokenSource stop)
        {
            var proxy = Create<IFileSystemManager, CancelAfterFirstCopy>();
            var self = (CancelAfterFirstCopy)(object)proxy;
            self._inner = inner;
            self._stop = stop;
            return proxy;
        }

        protected override object? Invoke(MethodInfo? method, object?[]? args)
        {
            var result = method!.Invoke(_inner, args);
            if (method.Name == nameof(IFileSystemManager.CopyFileAsync) && result is Task copy && Interlocked.Increment(ref _copies) == 1)
                return copy.ContinueWith(t => { t.GetAwaiter().GetResult(); _stop.Cancel(); }, TaskScheduler.Default);
            return result;
        }
    }
}
