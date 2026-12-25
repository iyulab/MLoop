using System.Reflection;
using System.Runtime.InteropServices;

namespace MLoop.Core.Runtime;

/// <summary>
/// Defines available ML runtimes that can be downloaded on-demand
/// </summary>
public static class RuntimeRegistry
{
    public static readonly RuntimeDefinition TensorFlow = new()
    {
        Id = "tf",
        DisplayName = "TensorFlow CPU",
        Description = "TensorFlow native runtime for image classification",
        // What SciSharp.TensorFlow.Redist 2.16.0 actually carries: Windows and Linux x64 only — its osx-x64 folder is
        // an empty placeholder and there is no osx-arm64 one. (The GPU package once named for Linux has no 2.16.0.)
        NuGetPackages = new Dictionary<string, string>
        {
            ["win-x64"] = "SciSharp.TensorFlow.Redist",
            ["linux-x64"] = "SciSharp.TensorFlow.Redist",
        },
        Version = "2.16.0",
        PackageSha512 = new Dictionary<string, string>
        {
            ["SciSharp.TensorFlow.Redist/2.16.0"] = "rT+dTUYt02HLvLnhVNx4AJggV+7Za0CrO5IGDY0fDV5saI9gGTXzdRDemWLdrVjBIikcpEqXoIVKxTS2B7D+Ew==",
        },
        NativeLibraries = new Dictionary<string, string[]>
        {
            ["win-x64"] = ["tensorflow.dll"],
            ["linux-x64"] = ["libtensorflow.so", "libtensorflow_framework.so.2"],
        },
        NativeSearchPaths = new Dictionary<string, string>
        {
            ["win-x64"] = "runtimes/win-x64/native",
            ["linux-x64"] = "runtimes/linux-x64/native",
        },
        // The download, as nuget.org serves it (measured 2026-12-04): one package for both platforms.
        DownloadSizeMB = new Dictionary<string, int> { ["win-x64"] = 182, ["linux-x64"] = 182 },
        RequiredByTasks = ["image-classification"]
    };

    public static readonly RuntimeDefinition Torch = new()
    {
        Id = "torch",
        DisplayName = "libtorch CPU",
        Description = "PyTorch native runtime for NLP and object detection",
        NuGetPackages = new Dictionary<string, string>
        {
            ["win-x64"] = "libtorch-cpu-win-x64",
            ["linux-x64"] = "libtorch-cpu-linux-x64",
            ["osx-x64"] = "libtorch-cpu-osx-x64",
            ["osx-arm64"] = "libtorch-cpu-osx-arm64"
        },
        // Must match the libtorch version Microsoft.ML.TorchSharp 0.23.0 (TorchSharp) binds to —
        // TorchSharp refuses to load a different libtorch ABI. 0.23.0 → libtorch 2.2.1.1.
        Version = "2.2.1.1",
        PackageSha512 = new Dictionary<string, string>
        {
            ["libtorch-cpu-win-x64/2.2.1.1"] = "L7/NKbWZkpokJvETfuC5jOUNaj9d9suJYB+YWoz6ck8fab5lkyXKy2xKWYTZ1lKrjP11YPuYpg4XmHAxV/KqrA==",
            ["libtorch-cpu-linux-x64/2.2.1.1"] = "itipRFOvIH24zk0F4wyeqZzk8hE14RvJNKcxNH+5onwsmpXxa3ub30BmdgGrVpmWHbkh5bvG3m2PumlhfJt2QA==",
            ["libtorch-cpu-osx-x64/2.2.1.1"] = "y9GNUxYy5jT1iUMqsuQp3k2bGm/pmxUxiaB2JuD5hl0tgVdAPRHx5z7u0lDnDVwg7ra5sEmOvaN4JKILBpMFig==",
            ["libtorch-cpu-osx-arm64/2.2.1.1"] = "8IXoKqK4tbG0xetFlS4aJYmY9uMiDjuKDtfpa8c4K9KZQ1QGmog+j5YyMqlJxAWEnDqM9Wij/e3k3QzIHyPUHw==",
        },
        NativeLibraries = new Dictionary<string, string[]>
        {
            ["win-x64"] = ["torch_cpu.dll", "c10.dll", "torch.dll"],
            ["linux-x64"] = ["libtorch_cpu.so", "libc10.so", "libtorch.so"],
            // libtorch.dylib too: TorchSharp's wrapper links @rpath/libtorch.dylib, and on macOS only a library already
            // loaded under that name satisfies it — without it text tasks failed with "Library not loaded".
            ["osx-x64"] = ["libc10.dylib", "libtorch_cpu.dylib", "libtorch.dylib"],
            ["osx-arm64"] = ["libc10.dylib", "libtorch_cpu.dylib", "libtorch.dylib"]
        },
        NativeSearchPaths = new Dictionary<string, string>
        {
            ["win-x64"] = "runtimes/win-x64/native",
            ["linux-x64"] = "runtimes/linux-x64/native",
            ["osx-x64"] = "runtimes/osx-x64/native",
            ["osx-arm64"] = "runtimes/osx-arm64/native"
        },
        // The download, as nuget.org serves it (measured 2026-12-04) — a package per platform, of very different sizes:
        // one figure for all of them read 100 MB on a Mac that fetched 43 and on Linux that fetched 128.
        DownloadSizeMB = new Dictionary<string, int>
        {
            ["win-x64"] = 76,
            ["linux-x64"] = 128,
            ["osx-x64"] = 123,
            ["osx-arm64"] = 43,
        },
        RequiredByTasks = ["object-detection", "text-classification", "sentence-similarity", "ner", "question-answering"]
    };

    /// <summary>
    /// ONNX Runtime, for checking an exported graph against the model it came from
    /// (<c>mloop export onnx --verify</c>). The managed half ships with MLoop; only the native
    /// library is downloaded, at the version of the managed assembly actually loaded — the managed
    /// half asks the native one for its own API version, so the two must match exactly.
    /// </summary>
    public static readonly RuntimeDefinition OnnxRuntime = new()
    {
        Id = "onnxruntime",
        DisplayName = "ONNX Runtime CPU",
        Description = "ONNX Runtime native library, for text and image encoders ('mloop embed', encoder columns) and to verify models exported with 'mloop export onnx'",
        NuGetPackages = new Dictionary<string, string>
        {
            ["win-x64"] = "Microsoft.ML.OnnxRuntime",
            ["win-arm64"] = "Microsoft.ML.OnnxRuntime",
            ["linux-x64"] = "Microsoft.ML.OnnxRuntime",
            ["linux-arm64"] = "Microsoft.ML.OnnxRuntime",
            ["osx-x64"] = "Microsoft.ML.OnnxRuntime",
            ["osx-arm64"] = "Microsoft.ML.OnnxRuntime",
        },
        Version = ManagedOnnxRuntimeVersion(),
        // Raising the managed package needs the native package's hash of the new version here; a test fails until it is.
        PackageSha512 = new Dictionary<string, string>
        {
            ["Microsoft.ML.OnnxRuntime/1.31.1"] = "QvE8+JyhEccfOL7Oz1m+cSXZGYd4QK7/BtsdoCan0eaF2qqgOSVDV/H7hN5D5JJGesJ5vINCDLDVdHLnO0xjJw==",
        },
        NativeLibraries = new Dictionary<string, string[]>
        {
            ["win-x64"] = ["onnxruntime.dll"],
            ["win-arm64"] = ["onnxruntime.dll"],
            ["linux-x64"] = ["libonnxruntime.so"],
            ["linux-arm64"] = ["libonnxruntime.so"],
            ["osx-x64"] = ["libonnxruntime.dylib"],
            ["osx-arm64"] = ["libonnxruntime.dylib"],
        },
        NativeSearchPaths = new Dictionary<string, string>
        {
            ["win-x64"] = "runtimes/win-x64/native",
            ["win-arm64"] = "runtimes/win-arm64/native",
            ["linux-x64"] = "runtimes/linux-x64/native",
            ["linux-arm64"] = "runtimes/linux-arm64/native",
            ["osx-x64"] = "runtimes/osx-x64/native",
            ["osx-arm64"] = "runtimes/osx-arm64/native",
        },
        // The download, as nuget.org serves it for 1.31.1 (measured 2026-12-04): one package carries every platform, and only
        // this platform's library is kept from it.
        DownloadSizeMB = new Dictionary<string, int>
        {
            ["win-x64"] = 152,
            ["win-arm64"] = 152,
            ["linux-x64"] = 152,
            ["linux-arm64"] = 152,
            ["osx-x64"] = 152,
            ["osx-arm64"] = 152,
        },
        // Not a task's "required runtime" — no task is gated on it by name — but image anomaly scores through it too.
        RequiredByTasks = [],
        UsedBy = ["image-anomaly", "embed", "export onnx --verify"]
    };

    public static IReadOnlyList<RuntimeDefinition> All { get; } = [TensorFlow, Torch, OnnxRuntime];

    /// <summary>
    /// The version of the ONNX Runtime managed assembly MLoop runs with, read from its informational
    /// version (<c>1.31.0+&lt;commit&gt;</c>). A literal here once had to be kept equal to a package
    /// version by hand, and the package that set it was a transitive one nobody had declared.
    /// </summary>
    internal static string ManagedOnnxRuntimeVersion()
    {
        var informational = typeof(Microsoft.ML.OnnxRuntime.OrtEnv).Assembly
            .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
        var version = informational?.Split('+')[0];
        return !string.IsNullOrWhiteSpace(version)
            ? version
            : throw new InvalidOperationException(
                "The ONNX Runtime managed assembly carries no informational version; the native runtime to download cannot be chosen.");
    }

    public static RuntimeDefinition? GetById(string id) =>
        All.FirstOrDefault(r => r.Id.Equals(id, StringComparison.OrdinalIgnoreCase));

    public static RuntimeDefinition? GetRequiredByTask(string taskType) =>
        All.FirstOrDefault(r => r.RequiredByTasks.Contains(taskType, StringComparer.OrdinalIgnoreCase));
}

/// <summary>
/// Definition of a downloadable ML runtime
/// </summary>
public class RuntimeDefinition
{
    public required string Id { get; init; }
    public required string DisplayName { get; init; }
    public required string Description { get; init; }
    public required Dictionary<string, string> NuGetPackages { get; init; }
    public required string Version { get; init; }

    /// <summary>
    /// The SHA-512 (base64) of each package, by <c>id/version</c>: <c>packageHash</c> of the version's entry in nuget.org's catalog. A
    /// package without one here, or with another, is not installed.
    /// </summary>
    public Dictionary<string, string> PackageSha512 { get; init; } = [];

    public required Dictionary<string, string[]> NativeLibraries { get; init; }
    public required Dictionary<string, string> NativeSearchPaths { get; init; }

    /// <summary>
    /// The size of the package downloaded on each platform it has, in MB — what the person waits for, not what stays on
    /// disk (<c>mloop runtime list</c> reads that from the installed files).
    /// </summary>
    public required Dictionary<string, int> DownloadSizeMB { get; init; }

    /// <summary>
    /// The download on this machine's platform; on a platform the runtime does not have, the largest of them (the figure is
    /// then only said beside «not available»).
    /// </summary>
    public int ApproximateSizeMB =>
        DownloadSizeMB.TryGetValue(PlatformDetector.TryGetRuntimeIdentifier() ?? "", out var mb) ? mb : DownloadSizeMB.Values.DefaultIfEmpty(0).Max();
    public required string[] RequiredByTasks { get; init; }

    /// <summary>What a reader installs it for, as <c>mloop runtime list</c> says it: the tasks that require it, unless named otherwise.</summary>
    public string[] UsedBy { get => field ?? RequiredByTasks; init; }
}

/// <summary>
/// Detects current platform for runtime selection
/// </summary>
public static class PlatformDetector
{
    public static string GetRuntimeIdentifier()
    {
        var os = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "win"
            : RuntimeInformation.IsOSPlatform(OSPlatform.Linux) ? "linux"
            : RuntimeInformation.IsOSPlatform(OSPlatform.OSX) ? "osx"
            : throw new PlatformNotSupportedException("Unsupported OS platform");

        var arch = RuntimeInformation.OSArchitecture switch
        {
            Architecture.X64 => "x64",
            Architecture.Arm64 => "arm64",
            _ => throw new PlatformNotSupportedException($"Unsupported architecture: {RuntimeInformation.OSArchitecture}")
        };

        return $"{os}-{arch}";
    }

    /// <summary>This machine's runtime identifier, or <c>null</c> on a platform <see cref="GetRuntimeIdentifier"/> refuses.</summary>
    public static string? TryGetRuntimeIdentifier()
    {
        try { return GetRuntimeIdentifier(); }
        catch (PlatformNotSupportedException) { return null; }
    }
}
