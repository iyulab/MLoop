using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace MLoop.Core.Runtime;

/// <summary>
/// Manages on-demand download and loading of native ML runtimes.
/// Pattern inspired by lm-supply's RuntimeManager.
/// </summary>
public class RuntimeManager
{
    private static readonly string DefaultCacheDir = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".mloop", "runtimes");

    private readonly string _cacheDir;
    private readonly HttpClient _httpClient;
    // Loading changes the whole process (the search path, the loaded libraries), so one thread loads at a time,
    // whichever runtime it is, and a runtime is listed here only once it is ready to use.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, bool> _loadedRuntimes = new(StringComparer.OrdinalIgnoreCase);
    private static readonly Lock _loading = new();

    public RuntimeManager(string? cacheDir = null)
        : this(cacheDir, null)
    {
    }

    /// <summary>
    /// A manager whose downloads go through <paramref name="handler"/> — a stand-in a test installs, so the install, its failures and
    /// its progress run without the network. <c>null</c> is the default pool.
    /// </summary>
    internal RuntimeManager(string? cacheDir, HttpMessageHandler? handler)
    {
        _cacheDir = cacheDir ?? DefaultCacheDir;
        _httpClient = handler is null
            ? new HttpClient { Timeout = TimeSpan.FromMinutes(30) }
            : new HttpClient(handler, disposeHandler: false) { Timeout = TimeSpan.FromMinutes(30) };
    }

    /// <summary>
    /// Checks if the runtime is installed for the current platform <em>at the version MLoop needs</em>.
    /// Native libraries of another version count as not installed: the managed half binds to the
    /// native API of its own version, and an older native library makes the first call fail.
    /// </summary>
    public bool IsInstalled(RuntimeDefinition runtime)
    {
        var rid = PlatformDetector.GetRuntimeIdentifier();
        if (!HasNativeLibraries(runtime, rid))
            return false;
        var installed = InstalledVersion(runtime, rid);
        return installed is null || installed == runtime.Version;
    }

    /// <summary>
    /// The version recorded when the runtime was installed, or null when nothing was recorded.
    /// </summary>
    /// <remarks>
    /// A directory without a manifest (assembled by hand, or left by an install that stopped before
    /// writing it) has no recorded version; its libraries are trusted rather than downloaded again.
    /// </remarks>
    public string? InstalledVersion(RuntimeDefinition runtime) =>
        InstalledVersion(runtime, PlatformDetector.GetRuntimeIdentifier());

    private string? InstalledVersion(RuntimeDefinition runtime, string rid)
    {
        var manifestPath = Path.Combine(GetRuntimeDir(runtime, rid), ManifestFileName);
        if (!File.Exists(manifestPath))
            return null;
        var lines = File.ReadAllLines(manifestPath);
        return lines.Length > 1 && !string.IsNullOrWhiteSpace(lines[1]) ? lines[1].Trim() : null;
    }

    private bool HasNativeLibraries(RuntimeDefinition runtime, string rid)
    {
        if (!runtime.NativeLibraries.TryGetValue(rid, out var expectedLibs))
            return false;

        var runtimeDir = GetRuntimeDir(runtime, rid);
        return expectedLibs.Length > 0 && expectedLibs.All(lib =>
            File.Exists(Path.Combine(runtimeDir, lib)));
    }

    private const string ManifestFileName = "manifest.txt";

    /// <summary>
    /// Gets installed runtime info (version, size, path)
    /// </summary>
    public RuntimeStatus GetStatus(RuntimeDefinition runtime)
    {
        var rid = PlatformDetector.GetRuntimeIdentifier();
        var runtimeDir = GetRuntimeDir(runtime, rid);
        var installed = IsInstalled(runtime);

        long sizeBytes = 0;
        if (installed && Directory.Exists(runtimeDir))
        {
            sizeBytes = new DirectoryInfo(runtimeDir)
                .EnumerateFiles("*", SearchOption.AllDirectories)
                .Sum(f => f.Length);
        }

        return new RuntimeStatus
        {
            Runtime = runtime,
            Installed = installed,
            InstalledVersion = HasNativeLibraries(runtime, rid) ? InstalledVersion(runtime, rid) : null,
            Path = runtimeDir,
            SizeBytes = sizeBytes,
            RuntimeIdentifier = rid,
            Available = runtime.NuGetPackages.ContainsKey(rid)
        };
    }

    /// <summary>
    /// Downloads and installs a runtime for the current platform
    /// </summary>
    public async Task InstallAsync(
        RuntimeDefinition runtime,
        IProgress<RuntimeDownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        var rid = PlatformDetector.GetRuntimeIdentifier();

        if (!runtime.NuGetPackages.TryGetValue(rid, out var packageId))
            throw new PlatformNotSupportedException(NoBuildMessage(runtime, rid));

        if (!runtime.PackageSha512.TryGetValue($"{packageId}/{runtime.Version}", out var pinned))
            throw new InvalidOperationException($"No SHA-512 is recorded for {packageId} {runtime.Version}, so a download could not be checked; nothing was installed.");

        var runtimeDir = GetRuntimeDir(runtime, rid);

        // Cross-process lock to prevent concurrent downloads. A file lock — not a named
        // Mutex — is used deliberately: installation awaits an async download, and the
        // continuation may resume on a different thread. Mutex has thread affinity and
        // throws on release from a non-owning thread (which broke install on every path);
        // a FileStream lock is thread-agnostic and disposes safely on any thread.
        var lockPath = GetInstallLockPath(runtime.Id, rid);
        using var installLock = await AcquireInstallLockAsync(
            lockPath, TimeSpan.FromMinutes(10), cancellationToken).ConfigureAwait(false);

        // Double-check after acquiring the lock
        if (IsInstalled(runtime))
        {
            progress?.Report(new RuntimeDownloadProgress
            {
                Phase = DownloadPhase.Complete,
                Message = $"{runtime.DisplayName} is already installed"
            });
            return;
        }

        // Libraries present but not installed means another version's files: replace them whole, so
        // no library of the old version is left beside the new ones.
        if (HasNativeLibraries(runtime, rid))
            Directory.Delete(runtimeDir, recursive: true);

        Directory.CreateDirectory(runtimeDir);

        // Phase 1: Resolve NuGet package URL
        progress?.Report(new RuntimeDownloadProgress
        {
            Phase = DownloadPhase.Resolving,
            Message = $"Resolving {packageId} v{runtime.Version}..."
        });

        var nupkgUrl = $"https://api.nuget.org/v3-flatcontainer/{packageId.ToLowerInvariant()}/{runtime.Version}/{packageId.ToLowerInvariant()}.{runtime.Version}.nupkg";

        // Phase 2: Download
        progress?.Report(new RuntimeDownloadProgress
        {
            Phase = DownloadPhase.Downloading,
            Message = $"Downloading {packageId} (~{runtime.ApproximateSizeMB}MB)..."
        });

        var tempFile = Path.Combine(Path.GetTempPath(), $"mloop-{runtime.Id}-{rid}-{Guid.NewGuid():N}.nupkg");
        try
        {
            await DownloadFileAsync(nupkgUrl, tempFile, progress, cancellationToken).ConfigureAwait(false);

            string received;
            await using (var package = File.OpenRead(tempFile))
                received = Convert.ToBase64String(await SHA512.HashDataAsync(package, cancellationToken).ConfigureAwait(false));
            if (received != pinned)
                throw new InvalidOperationException(
                    $"The file received is not the published {packageId} {runtime.Version}: its SHA-512 is {received}, the published one {pinned}. " +
                    "Nothing was installed. If it repeats, something on the way (a proxy, a gateway) changes the file.");

            // Phase 3: Extract native libraries
            progress?.Report(new RuntimeDownloadProgress
            {
                Phase = DownloadPhase.Extracting,
                Message = "Extracting native libraries..."
            });

            var searchPath = runtime.NativeSearchPaths.GetValueOrDefault(rid, $"runtimes/{rid}/native");
            ExtractNativeLibraries(tempFile, runtimeDir, searchPath);

            // Phase 4: Verify
            progress?.Report(new RuntimeDownloadProgress
            {
                Phase = DownloadPhase.Verifying,
                Message = "Verifying installation..."
            });

            if (!HasNativeLibraries(runtime, rid))
            {
                // Try extracting from root (some packages don't use runtimes/ structure)
                ExtractNativeLibraries(tempFile, runtimeDir, "");
            }

            if (!HasNativeLibraries(runtime, rid))
            {
                // Nothing is installed, and nothing of what was unpacked is kept: the fallback above extracts the whole
                // package, which for a multi-platform redistributable is hundreds of megabytes of other platforms' files.
                Directory.Delete(runtimeDir, recursive: true);
                throw new InvalidOperationException(
                    $"{runtime.DisplayName} {runtime.Version} does not carry the native libraries for {rid} " +
                    $"({string.Join(", ", runtime.NativeLibraries.GetValueOrDefault(rid, []))}); nothing was installed.");
            }

            // Write manifest
            var manifest = $"{runtime.Id}\n{runtime.Version}\n{rid}\n{DateTime.UtcNow:O}";
            await File.WriteAllTextAsync(Path.Combine(runtimeDir, ManifestFileName), manifest, cancellationToken).ConfigureAwait(false);

            progress?.Report(new RuntimeDownloadProgress
            {
                Phase = DownloadPhase.Complete,
                Message = $"{runtime.DisplayName} installed successfully"
            });
        }
        finally
        {
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    /// <summary>
    /// Acquires a cross-process install lock by opening a lock file exclusively. Unlike a
    /// named <see cref="Mutex"/>, a <see cref="FileStream"/> lock has no thread affinity, so
    /// it can be safely released after an <c>await</c> resumes on a different thread.
    /// Polls until the lock is free or <paramref name="timeout"/> elapses.
    /// </summary>
    private static async Task<FileStream> AcquireInstallLockAsync(
        string lockPath, TimeSpan timeout, CancellationToken cancellationToken)
    {
        var deadline = DateTime.UtcNow + timeout;
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            try
            {
                return new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
            }
            catch (IOException)
            {
                if (DateTime.UtcNow >= deadline)
                    throw new TimeoutException(
                        "Timed out waiting for another process to finish installing the runtime.");
                await Task.Delay(250, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    private static string GetInstallLockPath(string runtimeId, string rid) =>
        Path.Combine(Path.GetTempPath(), $"mloop-runtime-{runtimeId}-{rid}.lock");

    /// <summary>
    /// Removes an installed runtime
    /// </summary>
    public void Remove(RuntimeDefinition runtime)
    {
        var rid = PlatformDetector.GetRuntimeIdentifier();
        var runtimeDir = GetRuntimeDir(runtime, rid);
        if (Directory.Exists(runtimeDir))
            Directory.Delete(runtimeDir, recursive: true);
    }

    /// <summary>
    /// Ensures the native runtime required by the given task (if any) is installed and loaded.
    /// </summary>
    /// <remarks>
    /// No-op for tasks that need no on-demand native runtime (e.g. tabular tasks). For DL tasks
    /// (image-classification, object-detection, NLP) this must be called <b>before any</b>
    /// <c>MLContext.Model.Load</c> that deserializes native model parameters — both the training
    /// path and every inference/evaluation/serving path. Skipping it on the load side surfaces as a
    /// <see cref="DllNotFoundException"/> ("Unable to load DLL 'tensorflow'/...") at deserialization
    /// time, since ML.NET resolves the native library while reconstructing the model.
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The task requires a runtime that is not yet installed (includes an install hint), or one with no build for this
    /// platform (names the platforms it has).
    /// </exception>
    /// <summary>
    /// <see cref="EnsureRuntimeForTask(string)"/> for the model at <paramref name="modelPath"/>: a model that reads its pictures
    /// through an image encoder (<see cref="Models.ImageEncoding"/> beside it) is a head over the encoder's vectors and needs
    /// none of its task's runtime — ONNX Runtime, which runs the encoder, is asked for when the encoder is opened.
    /// </summary>
    public static void EnsureRuntimeForModel(string? taskType, string modelPath)
    {
        if (!string.IsNullOrWhiteSpace(taskType) && !ScoresThroughImageEncoder(taskType, modelPath))
            EnsureRuntimeForTask(taskType);
    }

    /// <summary><see cref="ObstacleFor(string?)"/> for the model at <paramref name="modelPath"/>, as <see cref="EnsureRuntimeForModel"/> decides.</summary>
    public static RuntimeObstacle? ObstacleForModel(string? taskType, string modelPath)
        => ScoresThroughImageEncoder(taskType, modelPath) ? null : ObstacleFor(taskType);

    /// <summary>
    /// Whether a model of <paramref name="taskType"/> trained with <paramref name="imageEncoder"/> (<c>--encoder</c>) reads its
    /// pictures through that encoder — then its task's own runtime is not needed to train or to score it.
    /// </summary>
    public static bool TrainsThroughImageEncoder(string? taskType, string? imageEncoder)
        => !string.IsNullOrWhiteSpace(imageEncoder)
            && Models.ImageEncoding.Tasks.Contains(Models.TaskTypes.Canonical(taskType) ?? "", StringComparer.OrdinalIgnoreCase);

    private static bool ScoresThroughImageEncoder(string? taskType, string modelPath)
        => Models.ImageEncoding.Tasks.Contains(Models.TaskTypes.Canonical(taskType) ?? "", StringComparer.OrdinalIgnoreCase)
            && File.Exists(Models.ImageEncoding.PathBeside(modelPath));

    public static void EnsureRuntimeForTask(string taskType)
    {
        if (ObstacleFor(taskType) is { } obstacle)
            throw new InvalidOperationException($"{obstacle.Message} {obstacle.Hint}");

        if (!string.IsNullOrWhiteSpace(taskType) && RuntimeRegistry.GetRequiredByTask(taskType) is { } runtime)
            new RuntimeManager().EnsureLoaded(runtime);
    }

    /// <summary>
    /// Why <paramref name="taskType"/> cannot run here for want of its native runtime — none exists for this platform, or it
    /// is not installed — or <c>null</c> when nothing stands in the way. Reads only; loads nothing.
    /// </summary>
    public static RuntimeObstacle? ObstacleFor(string? taskType)
    {
        if (string.IsNullOrWhiteSpace(taskType) || RuntimeRegistry.GetRequiredByTask(taskType) is not { } runtime)
            return null;

        var rid = PlatformDetector.GetRuntimeIdentifier();
        if (!runtime.NuGetPackages.ContainsKey(rid))
        {
            return new RuntimeObstacle(
                $"Task '{taskType}' needs the {runtime.DisplayName} runtime, which has no build for {rid}; " +
                $"it runs on {string.Join(", ", runtime.NuGetPackages.Keys)}.",
                WhatRunsInstead(taskType, rid));
        }

        return new RuntimeManager().IsInstalled(runtime)
            ? null
            : new RuntimeObstacle(
                $"Task '{taskType}' requires {runtime.DisplayName} runtime (~{runtime.ApproximateSizeMB}MB download).",
                $"Install it with: mloop runtime install {runtime.Id}");
    }

    /// <summary>
    /// Why <paramref name="runtime"/> cannot be installed on <paramref name="rid"/>, and what the person can do instead — the
    /// platforms it has and, for the task that needs it, what runs here. «Not available for osx-arm64» alone left the person
    /// with nothing to try.
    /// </summary>
    internal static string NoBuildMessage(RuntimeDefinition runtime, string rid)
    {
        var message = $"Runtime '{runtime.Id}' ({runtime.DisplayName}) has no build for {rid}; it runs on {string.Join(", ", runtime.NuGetPackages.Keys)}.";
        return runtime.RequiredByTasks.FirstOrDefault() is { } task
            ? $"{message} {string.Join(", ", runtime.RequiredByTasks)} need{(runtime.RequiredByTasks.Length == 1 ? "s" : "")} it. {WhatRunsInstead(task, rid)}"
            : message;
    }

    /// <summary>What a reader on a platform without a task's runtime can do: the other picture tasks that run here, and where this one does.</summary>
    private static string WhatRunsInstead(string taskType, string rid)
    {
        string[] pictureTasks = ["image-classification", "object-detection", "image-anomaly"];
        var here = pictureTasks
            .Where(t => !t.Equals(taskType, StringComparison.OrdinalIgnoreCase)
                && (RuntimeRegistry.GetRequiredByTask(t) is not { } needed || needed.NuGetPackages.ContainsKey(rid)))
            .ToList();
        var others = pictureTasks.Contains(taskType, StringComparer.OrdinalIgnoreCase) && here.Count > 0
            ? $" Of the other picture tasks, this machine runs {string.Join(" and ", here)}."
            : "";
        // An image classifier also trains through an image encoder, which needs no runtime of its task's.
        var throughEncoder = Models.ImageEncoding.Tasks.Contains(Models.TaskTypes.Canonical(taskType) ?? "", StringComparer.OrdinalIgnoreCase)
            ? $" Or train it here through an image encoder: mloop train --task {taskType} --encoder <id> (mloop encoder install {Embedding.EncoderCatalog.DinoV2Small.Id})."
            : "";
        return $"Train it on one of those platforms.{throughEncoder}{others} `mloop runtime list` shows what this machine can install.";
    }

    // The libraries preloaded from the runtime cache, by the name a P/Invoke asks for them with.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, IntPtr> Preloaded = new(StringComparer.Ordinal);
    private static int _resolverRegistered;

    /// <summary>
    /// Hands a preloaded library to a P/Invoke that asks for it by name. On Windows the cache directory is on the DLL
    /// search path; elsewhere nothing points the loader at it — <c>LD_LIBRARY_PATH</c> set while the process runs is not
    /// read again, and loading a library by its full path does not make <c>[DllImport("tensorflow")]</c> find it. That
    /// failed image classification on Linux and macOS inside ML.NET, which reported it only as a TensorFlow exception
    /// "while loading model".
    /// </summary>
    private static void EnsureResolverRegistered()
    {
        if (Interlocked.Exchange(ref _resolverRegistered, 1) == 1)
            return;
        System.Runtime.Loader.AssemblyLoadContext.Default.ResolvingUnmanagedDll += (_, name) =>
            Preloaded.TryGetValue(NativeLibraryName(name), out var handle) ? handle : IntPtr.Zero;
    }

    /// <summary>
    /// A native library's name without the platform's dressing — <c>libtensorflow.so</c>, <c>tensorflow.dll</c> and
    /// <c>tensorflow</c> are all <c>tensorflow</c>; a version suffix (<c>.so.2</c>) is part of the dressing.
    /// </summary>
    internal static string NativeLibraryName(string fileName)
    {
        var name = Path.GetFileName(fileName);
        var so = name.IndexOf(".so", StringComparison.Ordinal);
        if (so > 0)
            name = name[..so];
        else if (name.EndsWith(".dll", StringComparison.OrdinalIgnoreCase) || name.EndsWith(".dylib", StringComparison.OrdinalIgnoreCase))
            name = Path.GetFileNameWithoutExtension(name);
        if (name.StartsWith("lib", StringComparison.Ordinal) && name.Length > 3)
            name = name[3..];
        var version = name.IndexOf('.');
        return version > 0 && name.Length > version + 1 && char.IsDigit(name[version + 1]) ? name[..version] : name;
    }

    /// <summary>
    /// Ensures runtime is loaded for use. Call before using DL features. A server's first requests arrive together:
    /// one of them loads, and the others return when it is done.
    /// </summary>
    public void EnsureLoaded(RuntimeDefinition runtime)
    {
        if (_loadedRuntimes.ContainsKey(runtime.Id))
            return;

        lock (_loading)
        {
            if (!_loadedRuntimes.ContainsKey(runtime.Id) && Load(runtime))
                _loadedRuntimes[runtime.Id] = true;
        }
    }

    /// <returns>Whether there was anything to load on this platform.</returns>
    private bool Load(RuntimeDefinition runtime)
    {
        var rid = PlatformDetector.GetRuntimeIdentifier();
        var runtimeDir = GetRuntimeDir(runtime, rid);

        if (!IsInstalled(runtime))
            throw new InvalidOperationException(
                $"{runtime.DisplayName} is not installed. Run: mloop runtime install {runtime.Id}");

        // Register native library resolver
        if (!runtime.NativeLibraries.TryGetValue(rid, out var libs))
            return false;

        // Two directories must be searchable: the runtime cache (the downloaded libtorch /
        // tensorflow natives) and the application's runtimes/<rid>/native folder, which is
        // where the managed ML stack's own native wrapper ships (e.g. TorchSharp's
        // LibTorchSharp.dll). TorchSharp's loader fails if the wrapper isn't found there.
        var appNativeDir = Path.Combine(AppContext.BaseDirectory, "runtimes", rid, "native");
        var searchDirs = new List<string> { runtimeDir };
        if (Directory.Exists(appNativeDir))
            searchDirs.Add(appNativeDir);

        if (OperatingSystem.IsWindows())
        {
            SetDllDirectory(runtimeDir);
            var path = Environment.GetEnvironmentVariable("PATH") ?? "";
            var toPrepend = searchDirs.Where(d => !path.Contains(d)).ToList();
            if (toPrepend.Count > 0)
                Environment.SetEnvironmentVariable("PATH", $"{string.Join(';', toPrepend)};{path}");
        }
        else
        {
            var ldPath = Environment.GetEnvironmentVariable("LD_LIBRARY_PATH") ?? "";
            var toPrepend = searchDirs.Where(d => !ldPath.Contains(d)).ToList();
            if (toPrepend.Count > 0)
                Environment.SetEnvironmentVariable("LD_LIBRARY_PATH", $"{string.Join(':', toPrepend)}:{ldPath}");
        }

        // Preload the downloaded native libraries (their transitive deps resolve via the
        // search path set above). Skip zero-byte stub entries some packages ship.
        foreach (var lib in libs)
        {
            var libPath = Path.Combine(runtimeDir, lib);
            if (File.Exists(libPath) && new FileInfo(libPath).Length > 0 && NativeLibrary.TryLoad(libPath, out var handle))
                Preloaded[NativeLibraryName(lib)] = handle;
        }
        EnsureResolverRegistered();

        // Preload the managed stack's native wrapper (if any) so its static initializer finds
        // it already resident — TorchSharp searches relative to its own assembly, not the cache.
        if (Directory.Exists(appNativeDir))
        {
            foreach (var wrapper in Directory.EnumerateFiles(appNativeDir))
                NativeLibrary.TryLoad(wrapper, out _);
        }

        return true;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetDllDirectory(string lpPathName);

    private string GetRuntimeDir(RuntimeDefinition runtime, string rid) =>
        Path.Combine(_cacheDir, runtime.Id, rid);

    private async Task DownloadFileAsync(
        string url,
        string destPath,
        IProgress<RuntimeDownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        using var response = await _httpClient.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        var totalBytes = response.Content.Headers.ContentLength ?? -1;
        long downloaded = 0;

        await using var contentStream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await using var fileStream = new FileStream(destPath, FileMode.Create, FileAccess.Write, FileShare.None, 81920);

        var buffer = new byte[81920];
        int bytesRead;
        var lastReport = DateTime.UtcNow;

        while ((bytesRead = await contentStream.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
        {
            await fileStream.WriteAsync(buffer.AsMemory(0, bytesRead), cancellationToken).ConfigureAwait(false);
            downloaded += bytesRead;

            if ((DateTime.UtcNow - lastReport).TotalMilliseconds > 500)
            {
                progress?.Report(new RuntimeDownloadProgress
                {
                    Phase = DownloadPhase.Downloading,
                    BytesDownloaded = downloaded,
                    TotalBytes = totalBytes,
                    Message = totalBytes > 0
                        ? $"Downloading... {downloaded / (1024 * 1024)}MB / {totalBytes / (1024 * 1024)}MB"
                        : $"Downloading... {downloaded / (1024 * 1024)}MB"
                });
                lastReport = DateTime.UtcNow;
            }
        }
    }

    private static void ExtractNativeLibraries(string nupkgPath, string destDir, string searchPath)
    {
        using var archive = ZipFile.OpenRead(nupkgPath);
        var normalizedSearch = searchPath.Replace('\\', '/').TrimEnd('/');

        foreach (var entry in archive.Entries)
        {
            if (entry.Length == 0) continue; // Skip directories

            var entryPath = entry.FullName.Replace('\\', '/');

            bool shouldExtract;
            string destName;

            if (string.IsNullOrEmpty(normalizedSearch))
            {
                // Extract native-looking files from root
                var ext = Path.GetExtension(entry.Name).ToLowerInvariant();
                shouldExtract = ext is ".dll" or ".so" or ".dylib";
                destName = entry.Name;
            }
            else
            {
                // Extract from specific path
                shouldExtract = entryPath.StartsWith(normalizedSearch + "/", StringComparison.OrdinalIgnoreCase);
                destName = shouldExtract ? entryPath[(normalizedSearch.Length + 1)..] : entry.Name;

                // Handle nested directories within search path
                if (destName.Contains('/'))
                    destName = Path.GetFileName(destName);
            }

            if (shouldExtract && !string.IsNullOrEmpty(destName))
            {
                var destPath = Path.Combine(destDir, destName);
                entry.ExtractToFile(destPath, overwrite: true);
            }
        }
    }
}

public class RuntimeStatus
{
    public required RuntimeDefinition Runtime { get; init; }
    public required bool Installed { get; init; }

    /// <summary>
    /// The version found on disk, when libraries are present and a version was recorded. With
    /// <see cref="Installed"/> false it names the version that needs replacing.
    /// </summary>
    public string? InstalledVersion { get; init; }

    /// <summary>Libraries of another version are on disk — reinstalling replaces them.</summary>
    public bool NeedsReinstall => !Installed && InstalledVersion is not null;

    public required string Path { get; init; }
    public required long SizeBytes { get; init; }
    public required string RuntimeIdentifier { get; init; }

    /// <summary>Whether the runtime has a package for <see cref="RuntimeIdentifier"/> — whether it can be installed here.</summary>
    public bool Available { get; init; } = true;
}

public class RuntimeDownloadProgress
{
    public DownloadPhase Phase { get; init; }
    public string Message { get; init; } = "";
    public long BytesDownloaded { get; init; }
    public long TotalBytes { get; init; }
    public double PercentComplete => TotalBytes > 0 ? (double)BytesDownloaded / TotalBytes * 100 : 0;
}

public enum DownloadPhase
{
    Resolving,
    Downloading,
    Extracting,
    Verifying,
    Complete
}

/// <summary>Why a task's native runtime is not usable here, and what to do about it.</summary>
public sealed record RuntimeObstacle(string Message, string Hint);
