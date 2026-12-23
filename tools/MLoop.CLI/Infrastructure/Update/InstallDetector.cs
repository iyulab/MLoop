using System.Runtime.InteropServices;

namespace MLoop.CLI.Infrastructure.Update;

/// <summary>How the running copy of mloop got here — which decides where its latest version is read and what updates it.</summary>
public enum InstallMethod
{
    /// <summary><c>dotnet tool install --global</c> or <c>--tool-path</c>: files in a <c>.store</c> beside the launcher.</summary>
    DotnetTool,

    /// <summary>A tool of a repository's manifest (<c>dotnet-tools.json</c>), run from the NuGet package folder.</summary>
    LocalTool,

    /// <summary>The single-file binary of a release.</summary>
    StandaloneBinary,

    /// <summary>The folder of a release archive, which carries the .NET runtime and the server beside the program.</summary>
    SelfContained,

    /// <summary>A build output: neither installed nor released, so nothing to update.</summary>
    SourceBuild
}

/// <summary>The running copy: how it was installed and, for a dotnet tool, the folder of its launcher.</summary>
public sealed record Installation(InstallMethod Method, string? ToolFolder = null, bool IsGlobal = false)
{
    /// <summary>The name a program reads in <c>mloop update --json</c>.</summary>
    public string Name => Method switch
    {
        InstallMethod.DotnetTool => IsGlobal ? "dotnet-tool" : "dotnet-tool-path",
        InstallMethod.LocalTool => "dotnet-local-tool",
        InstallMethod.StandaloneBinary => "binary",
        InstallMethod.SelfContained => "self-contained",
        _ => "source-build"
    };

    /// <summary>The arguments of the <c>dotnet</c> command that updates this copy; null when dotnet did not install it.</summary>
    public IReadOnlyList<string>? DotnetArguments => Method switch
    {
        InstallMethod.DotnetTool when IsGlobal => ["tool", "update", "--global", "mloop"],
        InstallMethod.DotnetTool => ["tool", "update", "--tool-path", ToolFolder!, "mloop"],
        InstallMethod.LocalTool => ["tool", "update", "mloop"],
        _ => null
    };

    /// <summary>The command a person types to update this copy.</summary>
    public string? UpdateCommand => DotnetArguments is { } arguments
        ? "dotnet " + string.Join(' ', arguments.Select(a => a.Contains(' ') ? $"\"{a}\"" : a))
        : Method == InstallMethod.StandaloneBinary ? "mloop update" : null;
}

public static class InstallDetector
{
    public static Installation Detect() => Detect(AppContext.BaseDirectory, IsSingleFile(), GlobalToolFolders());

    /// <summary>
    /// Reads the installation from where the program's files are. A dotnet tool runs from
    /// <c>&lt;tool folder&gt;/.store/mloop/&lt;version&gt;/…</c> whatever the tool folder is called; looking for <c>.dotnet/tools</c>
    /// in the launcher's path took every <c>--tool-path</c> install for a release binary and overwrote its launcher with one.
    /// </summary>
    internal static Installation Detect(string baseDirectory, bool singleFile, IReadOnlyList<string> globalToolFolders)
    {
        var directory = baseDirectory.Replace('\\', '/').TrimEnd('/') + "/";
        var store = directory.LastIndexOf("/.store/mloop/", StringComparison.OrdinalIgnoreCase);
        if (store >= 0)
        {
            var folder = Path.GetFullPath(store == 0 ? "/" : baseDirectory[..store]);
            return new Installation(InstallMethod.DotnetTool, folder, globalToolFolders.Any(g => SameFolder(g, folder)));
        }
        if (singleFile)
            return new Installation(InstallMethod.StandaloneBinary);
        if (CarriesRuntime(baseDirectory))
            return new Installation(InstallMethod.SelfContained);

        // <package folder>/mloop/<version>/tools/<framework>/any/
        var parts = directory.Split('/', StringSplitOptions.RemoveEmptyEntries);
        return parts.Length >= 5 && parts[^3].Equals("tools", StringComparison.OrdinalIgnoreCase)
                                 && parts[^5].Equals("mloop", StringComparison.OrdinalIgnoreCase)
            ? new Installation(InstallMethod.LocalTool)
            : new Installation(InstallMethod.SourceBuild);
    }

    /// <summary>Whether the programs in <paramref name="folder"/> were published with the .NET runtime beside them: they run by themselves, and need no <c>dotnet</c>.</summary>
    internal static bool CarriesRuntime(string folder) =>
        new[] { "hostfxr.dll", "libhostfxr.so", "libhostfxr.dylib" }.Any(host => File.Exists(Path.Combine(folder, host)));

    private static bool SameFolder(string a, string b) => string.Equals(
        Path.TrimEndingDirectorySeparator(Path.GetFullPath(a)), Path.TrimEndingDirectorySeparator(Path.GetFullPath(b)),
        OperatingSystem.IsLinux() ? StringComparison.Ordinal : StringComparison.OrdinalIgnoreCase);

    /// <summary>Where <c>dotnet tool install --global</c> puts launchers: under the .NET CLI's home, else the user's.</summary>
    private static List<string> GlobalToolFolders()
        => [.. new[] { Environment.GetEnvironmentVariable("DOTNET_CLI_HOME"), Environment.GetFolderPath(Environment.SpecialFolder.UserProfile) }
            .Where(home => !string.IsNullOrEmpty(home)).Select(home => Path.Combine(home!, ".dotnet", "tools"))];

    /// <summary>An assembly bundled into a single file has no file of its own, which is what its empty location says.</summary>
    [System.Diagnostics.CodeAnalysis.UnconditionalSuppressMessage("SingleFile", "IL3000", Justification = "The bundled answer is the one being asked for.")]
    private static bool IsSingleFile() => typeof(InstallDetector).Assembly.Location.Length == 0;

    /// <summary>
    /// The platform this copy was built for, as release binaries are named — the process's architecture and not the machine's: an x64
    /// binary on an Apple-silicon Mac is replaced by an x64 binary.
    /// </summary>
    public static string GetRuntimeIdentifier()
    {
        var os = OperatingSystem.IsWindows() ? "win"
            : OperatingSystem.IsMacOS() ? "osx"
            : "linux";

        return $"{os}-{(RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? "arm64" : "x64")}";
    }
}
