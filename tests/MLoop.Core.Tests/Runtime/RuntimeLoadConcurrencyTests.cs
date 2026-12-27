using System.Collections.Concurrent;
using MLoop.Core.Runtime;

namespace MLoop.Core.Tests.Runtime;

/// <summary>
/// A server's first requests arrive together and each asks for its runtime. Loading changes the whole process — the search path and
/// the list of what is loaded — so requests that overlap may neither fail nor undo one another's change.
/// </summary>
public class RuntimeLoadConcurrencyTests
{
    private static readonly string SearchPath = OperatingSystem.IsWindows() ? "PATH" : "LD_LIBRARY_PATH";

    [Fact]
    public void Runtimes_loaded_at_the_same_moment_are_all_loaded()
    {
        const int threads = 16, perThread = 25;
        var rid = PlatformDetector.GetRuntimeIdentifier();
        var cache = Path.Combine(Path.GetTempPath(), $"mloop-rt-{Guid.NewGuid():N}");
        var before = Environment.GetEnvironmentVariable(SearchPath);
        try
        {
            var runtimes = Enumerable.Range(0, threads * perThread).Select(i => Installed(cache, rid, $"r{i}-{Guid.NewGuid():N}")).ToArray();
            var failures = new ConcurrentQueue<Exception>();
            using var start = new Barrier(threads);

            var workers = Enumerable.Range(0, threads).Select(t => new Thread(() =>
            {
                start.SignalAndWait();
                try
                {
                    // Each is asked for by two threads, as two requests for one model ask.
                    for (var i = 0; i < perThread * 2; i++)
                        new RuntimeManager(cache).EnsureLoaded(runtimes[(t * perThread + i) % runtimes.Length]);
                }
                catch (Exception ex)
                {
                    failures.Enqueue(ex);
                }
            })).ToArray();
            foreach (var worker in workers)
                worker.Start();
            foreach (var worker in workers)
                worker.Join();

            Assert.Empty(failures);
            var searched = Environment.GetEnvironmentVariable(SearchPath)!.Split(Path.PathSeparator);
            Assert.All(runtimes, r => Assert.Contains(Path.Combine(cache, r.Id, rid), searched));
        }
        finally
        {
            Environment.SetEnvironmentVariable(SearchPath, before);
            Directory.Delete(cache, recursive: true);
        }
    }

    /// <summary>A runtime as an install leaves it, its one library an empty file, which is not opened.</summary>
    private static RuntimeDefinition Installed(string cache, string rid, string id)
    {
        var folder = Path.Combine(cache, id, rid);
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "lib.bin"), "");
        return new RuntimeDefinition
        {
            Id = id,
            DisplayName = id,
            Description = id,
            NuGetPackages = [],
            Version = "1.0.0",
            NativeLibraries = new() { [rid] = ["lib.bin"] },
            NativeSearchPaths = [],
            DownloadSizeMB = [],
            RequiredByTasks = [],
        };
    }
}
