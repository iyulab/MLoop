using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.API.Caching;

namespace MLoop.API.Tests.Caching;

public sealed class ModelCacheTests : IDisposable
{
    private readonly MLContext _ml = new(seed: 42);
    private readonly List<string> _tempFiles = new();

    // Fitting an SDCA trainer spins up ML.NET's internal Utils.ImmediateBackgroundThreadPool
    // background threads that are never torn down; xUnit creates a fresh ModelCacheTests
    // instance per [Fact], so calling Fit() from every SaveTinyModel() call accumulates
    // dozens of idle threads across this class's ~9 call sites and causes severe, randomly
    // located slowdowns under load (observed as false test-host "hangs"). The trained model
    // itself is incidental to what these tests exercise (ModelCache's path/mtime/LRU logic,
    // not SDCA correctness), so it is trained once per process and only re-saved per test.
    private static readonly Lazy<(ITransformer Model, DataViewSchema Schema)> s_tinyModel = new(() =>
    {
        var ml = new MLContext(seed: 42);
        var data = ml.Data.LoadFromEnumerable(new[]
        {
            new Sample { X = 1f, Y = 2f }, new Sample { X = 2f, Y = 4f },
            new Sample { X = 3f, Y = 6f }, new Sample { X = 4f, Y = 8f },
            new Sample { X = 5f, Y = 10f },
        });
        var pipeline = ml.Transforms.Concatenate("Features", "X")
            .Append(ml.Regression.Trainers.SingleThreadSdca(labelColumnName: "Y"));
        return (pipeline.Fit(data), data.Schema);
    });

    public void Dispose()
    {
        foreach (var f in _tempFiles)
        {
            try { File.Delete(f); } catch { }
        }
    }

    private string SaveTinyModel()
    {
        var path = Path.Combine(Path.GetTempPath(), $"mloop-cache-test-{Guid.NewGuid():N}.zip");
        _tempFiles.Add(path);
        _ml.Model.Save(s_tinyModel.Value.Model, s_tinyModel.Value.Schema, path);
        return path;
    }

    private static ModelCache NewCache(int maxModels = 8)
        => new(Options.Create(new ModelCacheOptions { MaxCachedModels = maxModels }),
               NullLogger<ModelCache>.Instance, MLoop.Core.Embedding.EmbedderPool.Shared);

    [Fact]
    public void GetOrLoad_FirstCall_IsMiss_SubsequentCall_IsHit()
    {
        var path = SaveTinyModel();
        var cache = NewCache();

        var m1 = cache.GetOrLoad(path);
        var m2 = cache.GetOrLoad(path);

        Assert.Same(m1, m2);

        var stats = cache.GetStats();
        Assert.Equal(1, stats.CachedCount);
        Assert.Equal(1, stats.TotalMisses);
        Assert.Equal(2, stats.TotalHits); // both GetOrLoad calls record a hit on successful return
    }

    [Fact]
    public void GetOrLoad_MtimeChange_ReloadsTransformer()
    {
        var path = SaveTinyModel();
        var cache = NewCache();

        var first = cache.GetOrLoad(path);

        // Resave (same content is fine — what matters is mtime advancing; ModelCache reloads
        // on mtime change regardless of whether the underlying model bytes differ).
        Thread.Sleep(1100); // ensure mtime tick difference (filesystem resolution varies)
        _ml.Model.Save(s_tinyModel.Value.Model, s_tinyModel.Value.Schema, path);

        var second = cache.GetOrLoad(path);

        Assert.NotSame(first, second);
        Assert.True(cache.GetStats().TotalReloads >= 1);
    }

    [Fact]
    public void ADecisionThresholdChosenOrRemovedBesideACachedModel_ReloadsIt()
    {
        // In a directory of its own: the threshold file sits beside the model, and the other tests'
        // models share the temp root.
        var dir = Path.Combine(Path.GetTempPath(), $"mloop-cache-threshold-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        var path = Path.Combine(dir, MLoop.Core.Storage.ExperimentLayout.ModelFileName);
        _ml.Model.Save(s_tinyModel.Value.Model, s_tinyModel.Value.Schema, path);
        File.SetLastWriteTimeUtc(path, DateTime.UtcNow.AddMinutes(-10));
        try
        {
            var cache = NewCache();
            var plain = cache.GetOrLoad(path);

            new MLoop.Core.Models.DecisionThreshold(0.7, 0.9, 0.9, 0.5, 10, "f.csv", null, DateTimeOffset.UtcNow).WriteBeside(path);
            var withThreshold = cache.GetOrLoad(path);
            File.Delete(MLoop.Core.Models.DecisionThreshold.PathBeside(path));
            var withoutAgain = cache.GetOrLoad(path);

            Assert.NotSame(plain, withThreshold);
            Assert.NotSame(withThreshold, withoutAgain);   // removing it moves the stamp back, and that reloads too
            Assert.Same(withoutAgain, cache.GetOrLoad(path));
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch { }
        }
    }

    [Fact]
    public void Evict_RemovesEntry()
    {
        var path = SaveTinyModel();
        var cache = NewCache();

        cache.GetOrLoad(path);
        Assert.Equal(1, cache.GetStats().CachedCount);

        Assert.True(cache.Evict(path));
        Assert.Equal(0, cache.GetStats().CachedCount);
        Assert.False(cache.Evict(path));
    }

    [Fact]
    public void Clear_RemovesAllEntries()
    {
        var p1 = SaveTinyModel();
        var p2 = SaveTinyModel();
        var cache = NewCache();

        cache.GetOrLoad(p1);
        cache.GetOrLoad(p2);
        Assert.Equal(2, cache.GetStats().CachedCount);

        cache.Clear();
        Assert.Equal(0, cache.GetStats().CachedCount);
    }

    [Fact]
    public void LruEviction_WhenOverMax_RemovesLeastRecentlyUsed()
    {
        var p1 = SaveTinyModel();
        var p2 = SaveTinyModel();
        var p3 = SaveTinyModel();
        var cache = NewCache(maxModels: 2);

        cache.GetOrLoad(p1);
        Thread.Sleep(10);
        cache.GetOrLoad(p2);
        Thread.Sleep(10);
        cache.GetOrLoad(p1); // p1 becomes MRU

        Thread.Sleep(10);
        cache.GetOrLoad(p3); // triggers eviction of p2 (LRU)

        var stats = cache.GetStats();
        Assert.Equal(2, stats.CachedCount);
        Assert.Contains(stats.Models, m =>
            string.Equals(m.ModelPath, Path.GetFullPath(p1), StringComparison.OrdinalIgnoreCase));
        Assert.Contains(stats.Models, m =>
            string.Equals(m.ModelPath, Path.GetFullPath(p3), StringComparison.OrdinalIgnoreCase));
        Assert.DoesNotContain(stats.Models, m =>
            string.Equals(m.ModelPath, Path.GetFullPath(p2), StringComparison.OrdinalIgnoreCase));
        Assert.True(stats.TotalEvictions >= 1);
    }

    [Fact]
    public void Disabled_WhenMaxZero_AlwaysLoadsFromDisk()
    {
        var path = SaveTinyModel();
        var cache = NewCache(maxModels: 0);

        var m1 = cache.GetOrLoad(path);
        var m2 = cache.GetOrLoad(path);

        Assert.NotSame(m1, m2);
        Assert.Equal(0, cache.GetStats().CachedCount);
    }

    [Fact]
    public void GetOrLoad_MissingFile_ThrowsAndCleansEntry()
    {
        var cache = NewCache();
        var missing = Path.Combine(Path.GetTempPath(), $"nope-{Guid.NewGuid():N}.zip");

        Assert.Throws<FileNotFoundException>(() => cache.GetOrLoad(missing));

        // Stats should show no cached entry; faulted Lazy was cleaned.
        Assert.Equal(0, cache.GetStats().CachedCount);

        // After the file is created, a second call should succeed without being stuck on the faulted Lazy.
        var real = SaveTinyModel();
        File.Copy(real, missing);
        _tempFiles.Add(missing);

        var model = cache.GetOrLoad(missing);
        Assert.NotNull(model);
    }

    [Fact]
    public void ConcurrentGetOrLoad_SameKey_LoadsOnce()
    {
        var path = SaveTinyModel();
        var cache = NewCache();
        var results = new ITransformer[32];

        Parallel.For(0, 32, i =>
        {
            results[i] = cache.GetOrLoad(path);
        });

        var first = results[0];
        Assert.All(results, r => Assert.Same(first, r));

        var stats = cache.GetStats();
        Assert.Equal(1, stats.TotalMisses);
    }

    /// <summary>A production slot as the project lays it out, whose recorded hash is not the file's — the model was changed after its promotion.</summary>
    private string ChangedProductionSlot(string? projectYaml)
    {
        var root = Path.Combine(Path.GetTempPath(), $"mloop-cache-integrity-{Guid.NewGuid():N}");
        var slot = Path.Combine(root, "models", "default", "production");
        Directory.CreateDirectory(slot);
        _ml.Model.Save(s_tinyModel.Value.Model, s_tinyModel.Value.Schema, Path.Combine(slot, "model.zip"));
        File.WriteAllText(Path.Combine(slot, "metadata.json"), "{\"experimentId\":\"exp-001\",\"modelSha256\":\"0000000000000000\"}");
        if (projectYaml is not null)
            File.WriteAllText(Path.Combine(root, "mloop.yaml"), projectYaml);
        _tempFiles.Add(Path.Combine(slot, "model.zip"));
        return Path.Combine(slot, "model.zip");
    }

    [Fact]
    public void AChangedProductionModel_IsRefused_WhenTheProjectAsksForIt_AndTheFailureIsNotCached()
    {
        var path = ChangedProductionSlot("integrity:\n  refuse_changed_model: true\n");
        var cache = NewCache();

        Assert.Throws<MLoop.Core.Models.ChangedModelException>(() => cache.GetOrLoad(path));
        Assert.Throws<MLoop.Core.Models.ChangedModelException>(() => cache.GetOrLoad(path));   // judged again, not remembered as a model
        Assert.Equal(0, cache.GetStats().CachedCount);
    }

    [Fact]
    public void AChangedProductionModel_StillAnswers_WhenTheProjectDoesNotAskForARefusal()
    {
        var path = ChangedProductionSlot(projectYaml: null);

        Assert.NotNull(NewCache().GetOrLoad(path));
    }

    private sealed class Sample
    {
        public float X { get; set; }
        public float Y { get; set; }
    }
}
