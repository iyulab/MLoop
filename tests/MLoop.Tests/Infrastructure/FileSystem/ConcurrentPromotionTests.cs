using System.Security.Cryptography;
using MLoop.CLI.Infrastructure.FileSystem;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.Interfaces;
using MLoop.Ops.Services;

namespace MLoop.Tests.Infrastructure.FileSystem;

/// <summary>
/// Changes of one model's production slot made at the same time. A promotion, a rollback and an automatic promotion each
/// run in a process of their own, so the registry is built once per caller here as it is there; the operating-system file
/// lock between them is what is under test (<see cref="ProductionSlotLock"/>).
/// </summary>
[Collection("FileSystem")]
public sealed class ConcurrentPromotionTests : IDisposable
{
    private const string Model = "default";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-promote-" + Guid.NewGuid());
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();

    public ConcurrentPromotionTests()
    {
        Directory.CreateDirectory(Path.Combine(_root, ".mloop"));
        Directory.SetCurrentDirectory(_root);
    }

    public void Dispose()
    {
        Directory.SetCurrentDirectory(_originalDirectory);
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private ModelRegistry NewRegistry()
    {
        var fileSystem = new FileSystemManager();
        var discovery = new ProjectDiscovery(fileSystem);
        return new ModelRegistry(fileSystem, discovery, new ExperimentStore(fileSystem, discovery));
    }

    private async Task SeedExperimentAsync(string id)
    {
        var fileSystem = new FileSystemManager();
        var store = new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem));
        Directory.CreateDirectory(store.GetExperimentPath(Model, id));
        // The experiment's own bytes, so a slot that mixes two experiments' files shows.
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

    [Fact]
    public async Task Promotions_made_at_the_same_time_all_succeed_and_each_leaves_its_line_in_the_history()
    {
        await SeedExperimentAsync("exp-001");
        await SeedExperimentAsync("exp-002");
        await NewRegistry().PromoteAsync(Model, "exp-001");
        const int callers = 18;

        // Each caller does what `mloop promote` does: back the slot up, then replace it — behind a gate so they start together.
        var gate = new TaskCompletionSource();
        var calls = Enumerable.Range(0, callers).Select(i => Task.Run(async () =>
        {
            await gate.Task;
            var id = i % 2 == 0 ? "exp-002" : "exp-001";
            await new FilePromotionManager(_root).BackupProductionAsync(Model);
            await NewRegistry().PromoteAsync(Model, id, PromotionActions.Promote, null, null, CancellationToken.None);
        })).ToArray();
        gate.SetResult();
        await Task.WhenAll(calls); // none of them fails on a folder or a temporary file another one was using

        var history = await new FilePromotionManager(_root).GetHistoryAsync(Model);
        Assert.Equal(callers + 1, history.Count); // none of the promotions loses its line

        // Each promotion names as its previous experiment the one the one before it left: the lines form a chain.
        for (var i = 1; i < history.Count; i++)
            Assert.Equal(history[i - 1].ExperimentId, history[i].PreviousExperimentId);

        // The slot is one experiment's, whole: the pointer, the model and the calibration agree and the history ends on it.
        var production = Path.Combine(_root, "models", Model, ExperimentLayout.ProductionDirectory);
        var pointer = await ProductionMetadata.TryReadAsync(production, CancellationToken.None);
        var served = pointer.Value!.ExperimentId;
        Assert.Equal(history[^1].ExperimentId, served);
        Assert.Equal("model of " + served, await File.ReadAllTextAsync(Path.Combine(production, "model.zip")));
        Assert.Equal("{\"of\":\"" + served + "\"}", await File.ReadAllTextAsync(Path.Combine(production, ExperimentLayout.CalibrationFileName)));
        Assert.Equal(
            Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(Path.Combine(production, "model.zip")))),
            pointer.Value.ModelSha256, ignoreCase: true);
    }
}
