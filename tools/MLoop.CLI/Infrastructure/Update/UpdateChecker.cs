using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;
using MLoop.Ops.Display;

namespace MLoop.CLI.Infrastructure.Update;

public record UpdateInfo(string LatestVersion, string CurrentVersion, bool UpdateAvailable);

/// <summary>What asking for the latest version gave: the answer, or why there is none in words a person can act on.</summary>
public sealed record UpdateCheck(UpdateInfo? Info, string? Failure = null, string? Tip = null);

/// <summary>A download that is not known to be the published file, so nothing was replaced.</summary>
public sealed class UnverifiedDownloadException(string message) : Exception(message);

/// <summary>
/// GitHub refused because this network address has used up the requests it answers without an account. <paramref name="resetsAt"/> is when
/// it counts anew, when it said so.
/// </summary>
public sealed class RequestLimitException(DateTimeOffset? resetsAt)
    : Exception("GitHub answers a limited number of requests an hour from one network address, and this one has used them up.")
{
    public string Tip { get; } = $"Run 'mloop update' again {(resetsAt is { } at ? $"after {TimestampDisplay.Local(at)}" : "in an hour")}, "
        + "or download the binary by hand: https://github.com/iyulab/MLoop/releases";
}

public static class UpdateChecker
{
    /// <summary>
    /// Where the last check's answer is kept (24 hours). A seam: a test points it at a scratch directory instead of the user's own.
    /// </summary>
    internal static string CacheDirectory { get; set; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "mloop");

    private static string CachePath => Path.Combine(CacheDirectory, "update-check.json");

    private const string GitHubReleasesUrl = "https://api.github.com/repos/iyulab/MLoop/releases?per_page=15";

    private const string GitHubReleaseByTagUrl = "https://api.github.com/repos/iyulab/MLoop/releases/tags/v";

    /// <summary>The package's versions with whether each is listed — the plain version index names withdrawn ones too.</summary>
    private const string NuGetRegistrationUrl = "https://api.nuget.org/v3/registration5-gz-semver2/mloop/index.json";

    private static readonly SocketsHttpHandler SharedHandler = new()
    {
        PooledConnectionLifetime = TimeSpan.FromMinutes(2),
        AutomaticDecompression = System.Net.DecompressionMethods.All
    };

    /// <summary>
    /// The handler every request goes through — the shared socket pool, or a stand-in a test installs so the check, the download and the
    /// failures on the way run without a network.
    /// </summary>
    internal static HttpMessageHandler Handler { get; set; } = SharedHandler;

    /// <summary>The executable <see cref="ReplaceExecutable"/> replaces: this process, unless a test names a copy.</summary>
    internal static string? ExecutablePath { get; set; }

    /// <summary>The check after every command: a cached answer, or a quick one, or none — never a failure.</summary>
    public static async Task<UpdateInfo?> CheckForUpdateAsync(Installation? installation = null)
    {
        installation ??= InstallDetector.Detect();
        if (installation.Method == InstallMethod.SourceBuild)
            return null;
        return ReadCache(installation) ?? (await AskForLatestAsync(installation, TimeSpan.FromSeconds(2))).Info;
    }

    /// <summary>
    /// Asks the place this installation is updated from: NuGet for a dotnet tool, the release page for a binary. Reading the release page
    /// for both left a platform with a tool but no binary (Linux arm64, Apple silicon) without an answer.
    /// </summary>
    public static async Task<UpdateCheck> AskForLatestAsync(Installation installation, TimeSpan? timeout = null)
    {
        var fromNuGet = installation.DotnetArguments is not null;
        var source = fromNuGet ? "https://www.nuget.org/packages/mloop" : "https://github.com/iyulab/MLoop/releases";
        try
        {
            using var http = new HttpClient(Handler, disposeHandler: false) { Timeout = timeout ?? TimeSpan.FromSeconds(30) };
            http.DefaultRequestHeaders.UserAgent.ParseAdd("MLoop-CLI");

            var latest = fromNuGet ? await LatestPackageAsync(http) : await LatestBinaryAsync(http);
            if (latest is null)
                return new UpdateCheck(null,
                    fromNuGet ? $"{source} lists no version of mloop." : $"No release has a binary for {InstallDetector.GetRuntimeIdentifier()}.",
                    "Install mloop as a .NET tool instead: dotnet tool install --global mloop");

            var current = MLoop.Ops.MLoopVersion.Current;
            var info = new UpdateInfo(latest, current, CompareVersions(latest, current) > 0);
            WriteCache(info, installation);
            return new UpdateCheck(info);
        }
        catch (RequestLimitException ex)
        {
            return new UpdateCheck(null, ex.Message, ex.Tip);
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or JsonException or IOException)
        {
            Debug.WriteLine($"[MLoop] Update check failed: {ex.GetType().Name}: {ex.Message}");
            var status = (ex as HttpRequestException)?.StatusCode;
            // GitHub answers an address that asks too often with one of these; every machine behind one address counts as one.
            if (!fromNuGet && status is System.Net.HttpStatusCode.Forbidden or System.Net.HttpStatusCode.TooManyRequests)
                return new UpdateCheck(null, $"GitHub refused to list the versions (HTTP {(int)status}): it limits how often one network address may ask.",
                    $"Run 'mloop update' again in an hour, or look at {source}.");
            return status is null && ex is not JsonException
                ? new UpdateCheck(null, $"Could not reach {source} to ask for the latest version.", "Check the network connection or proxy, then run 'mloop update' again.")
                : new UpdateCheck(null, $"{source} did not answer with its versions{(status is null ? "" : $" (HTTP {(int)status})")}.", "Run 'mloop update' again later.");
        }
    }

    private static async Task<string?> LatestPackageAsync(HttpClient http)
    {
        var index = await http.GetFromJsonAsync(NuGetRegistrationUrl, NuGetSourceGenerationContext.Default.NuGetRegistration);
        string? latest = null;
        foreach (var page in index?.Items ?? [])
        {
            // A short history is inlined in the index; a long one is a link per page.
            var entries = page.Items
                ?? (page.Id is null ? null : (await http.GetFromJsonAsync(page.Id, NuGetSourceGenerationContext.Default.NuGetPage))?.Items);
            foreach (var entry in entries ?? [])
            {
                if (entry.CatalogEntry is not { Listed: not false, Version: { } version })
                    continue;
                version = version.Split('+')[0];
                if (!version.Contains('-') && (latest is null || CompareVersions(version, latest) > 0))
                    latest = version;
            }
        }
        return latest;
    }

    /// <summary>Reads an answer of GitHub's API; a refusal for too many requests is told apart from the others, as waiting is all it needs.</summary>
    private static async Task<T?> AskGitHubAsync<T>(HttpClient http, string url, JsonTypeInfo<T> type)
    {
        using var response = await http.GetAsync(url);
        if (response.StatusCode is HttpStatusCode.Forbidden or HttpStatusCode.TooManyRequests && Header("X-RateLimit-Remaining") == "0")
            throw new RequestLimitException(
                long.TryParse(Header("X-RateLimit-Reset"), NumberStyles.None, CultureInfo.InvariantCulture, out var seconds)
                && seconds <= DateTimeOffset.MaxValue.ToUnixTimeSeconds()
                    ? DateTimeOffset.FromUnixTimeSeconds(seconds)
                    : null);
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadFromJsonAsync(type);

        string? Header(string name) => response.Headers.TryGetValues(name, out var values) ? values.FirstOrDefault() : null;
    }

    private static async Task<string?> LatestBinaryAsync(HttpClient http)
    {
        var releases = await AskGitHubAsync(http, GitHubReleasesUrl, GitHubSourceGenerationContext.Default.ListGitHubRelease);

        // The latest release that has a binary for this platform
        var rid = InstallDetector.GetRuntimeIdentifier();
        var expectedAsset = $"mloop-{rid}{(rid.StartsWith("win", StringComparison.Ordinal) ? ".exe" : "")}";
        string? latest = null;
        foreach (var release in releases ?? [])
        {
            if (release.TagName is null || release.Assets?.Exists(a => a.Name == expectedAsset) != true)
                continue;
            var version = release.TagName.TrimStart('v');
            if (latest is null || CompareVersions(version, latest) > 0)
                latest = version;
        }
        return latest;
    }

    /// <summary>
    /// Downloads a version's binary and compares it with the SHA-256 the release states for it. The digest is asked for first: a file that
    /// cannot be checked is not worth the wait.
    /// </summary>
    /// <exception cref="RequestLimitException">GitHub does not answer this address for now, so the digest is not known.</exception>
    /// <exception cref="UnverifiedDownloadException">The release states no digest, or the file received has another; no file is left.</exception>
    public static async Task DownloadLatestBinaryAsync(
        string version, string rid, string destinationPath, Action<long, long?>? onProgress = null)
    {
        var ext = rid.StartsWith("win", StringComparison.Ordinal) ? ".exe" : "";
        var assetName = $"mloop-{rid}{ext}";
        var downloadUrl = $"https://github.com/iyulab/MLoop/releases/download/v{version}/{assetName}";

        using var http = new HttpClient(Handler, disposeHandler: false) { Timeout = TimeSpan.FromMinutes(5) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("MLoop-CLI");

        var published = await PublishedSha256Async(http, version, assetName)
            ?? throw new UnverifiedDownloadException($"The release v{version} states no SHA-256 for {assetName}, so a download could not be checked. Nothing was replaced.");

        using var response = await http.GetAsync(downloadUrl, HttpCompletionOption.ResponseHeadersRead);
        response.EnsureSuccessStatusCode();

        var totalBytes = response.Content.Headers.ContentLength;

        string received;
        using (var sha256 = IncrementalHash.CreateHash(HashAlgorithmName.SHA256))
        {
            await using var contentStream = await response.Content.ReadAsStreamAsync();
            await using var fileStream = new FileStream(destinationPath, FileMode.Create, FileAccess.Write, FileShare.None);

            var buffer = new byte[81920];
            long totalRead = 0;
            int bytesRead;

            while ((bytesRead = await contentStream.ReadAsync(buffer)) > 0)
            {
                sha256.AppendData(buffer, 0, bytesRead);
                await fileStream.WriteAsync(buffer.AsMemory(0, bytesRead));
                totalRead += bytesRead;
                onProgress?.Invoke(totalRead, totalBytes);
            }
            received = Convert.ToHexStringLower(sha256.GetHashAndReset());
        }

        if (!string.Equals(received, published, StringComparison.OrdinalIgnoreCase))
        {
            File.Delete(destinationPath);
            throw new UnverifiedDownloadException(
                $"The file received is not the published {assetName} of v{version}: its SHA-256 is {received}, the release states {published}. Nothing was replaced.");
        }
    }

    /// <summary>The SHA-256 (hex) the release page states for an asset, or null when it states none.</summary>
    private static async Task<string?> PublishedSha256Async(HttpClient http, string version, string assetName)
    {
        const string Prefix = "sha256:";
        GitHubRelease? release;
        try
        {
            release = await AskGitHubAsync(http, GitHubReleaseByTagUrl + version, GitHubSourceGenerationContext.Default.GitHubRelease);
        }
        catch (JsonException)
        {
            return null;   // a page in place of the answer, as a proxy's sign-in is
        }
        var digest = release?.Assets?.Find(a => a.Name == assetName)?.Digest;
        return digest?.StartsWith(Prefix, StringComparison.OrdinalIgnoreCase) == true ? digest[Prefix.Length..] : null;
    }

    /// <summary>
    /// Puts the downloaded file in the running executable's place. It is first copied beside the executable, so that the last step is a
    /// rename on one volume: writing into a running program's file is refused on Linux, and an interrupted write would leave half a program.
    /// </summary>
    public static void ReplaceExecutable(string newFilePath)
    {
        var currentPath = ExecutablePath ?? Environment.ProcessPath
            ?? throw new InvalidOperationException("Cannot determine current executable path.");

        var staged = currentPath + ".new";
        File.Copy(newFilePath, staged, overwrite: true);
        try
        {
            if (OperatingSystem.IsWindows())
            {
                // Windows does not replace a running executable, but renames it.
                var oldPath = currentPath + ".old";
                File.Delete(oldPath);
                File.Move(currentPath, oldPath);
                try { File.Move(staged, currentPath); }
                catch { File.Move(oldPath, currentPath); throw; }
            }
            else
            {
                File.SetUnixFileMode(staged,
                    UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute |
                    UnixFileMode.GroupRead | UnixFileMode.GroupExecute |
                    UnixFileMode.OtherRead | UnixFileMode.OtherExecute);
                File.Move(staged, currentPath, overwrite: true);
            }
        }
        finally
        {
            File.Delete(staged);
        }
        File.Delete(newFilePath);
    }

    /// <summary>Where <see cref="ReleaseRunningFiles"/> moves files in use, beside the tool's launcher (same volume).</summary>
    internal const string AsideFolderName = ".mloop-in-use";

    /// <summary>
    /// Lets <c>dotnet tool update</c> replace a tool while it runs. Windows refuses to move or delete a folder that holds files in use, and
    /// this process is using its own; the update ended in "The file exists". A file in use can be renamed, though: each one is
    /// moved aside and a copy put back under its name, which leaves the same installation with nothing in it in use.
    /// </summary>
    internal static void ReleaseRunningFiles(string toolFolder)
    {
        var aside = Path.Combine(toolFolder, AsideFolderName);
        var launcher = Path.Combine(toolFolder, "mloop.exe");
        var files = Directory.EnumerateFiles(Path.Combine(toolFolder, ".store", "mloop"), "*", SearchOption.AllDirectories);
        foreach (var file in files.Concat(File.Exists(launcher) ? [launcher] : []).ToList())
        {
            if (!IsInUse(file))
                continue;
            Directory.CreateDirectory(aside);
            var moved = Path.Combine(aside, Guid.NewGuid().ToString("N"));
            File.Move(file, moved);
            try { File.Copy(moved, file); }
            catch { File.Move(moved, file, overwrite: true); throw; }
        }
    }

    private static bool IsInUse(string file)
    {
        try
        {
            using var _ = new FileStream(file, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            return false;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return true; }
    }

    /// <summary>Removes what an earlier update had to leave because it was in use (Windows). Best effort: some may still be.</summary>
    public static void CleanupOldBinary()
    {
        if (!OperatingSystem.IsWindows() || Environment.ProcessPath is not { Length: > 0 } processPath)
            return;
        DeleteQuietly(processPath + ".old");
        var aside = Path.Combine(Path.GetDirectoryName(processPath)!, AsideFolderName);
        if (!Directory.Exists(aside))
            return;
        foreach (var file in Directory.GetFiles(aside))
            DeleteQuietly(file);
        try { Directory.Delete(aside); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
    }

    private static void DeleteQuietly(string file)
    {
        try { File.Delete(file); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
    }

    /// <summary>
    /// Compare two SemVer strings. Returns positive if a > b, negative if a < b, 0 if equal.
    /// Prerelease versions are lower than release versions (e.g., 0.2.0 > 0.2.0-alpha).
    /// </summary>
    internal static int CompareVersions(string a, string b)
    {
        SplitVersion(a, out var aParts, out var aPrerelease);
        SplitVersion(b, out var bParts, out var bPrerelease);

        // Compare numeric parts
        var maxLen = Math.Max(aParts.Length, bParts.Length);
        for (int i = 0; i < maxLen; i++)
        {
            var aVal = i < aParts.Length ? aParts[i] : 0;
            var bVal = i < bParts.Length ? bParts[i] : 0;
            if (aVal != bVal)
                return aVal.CompareTo(bVal);
        }

        // Numeric parts equal - compare prerelease
        // No prerelease > has prerelease (1.0.0 > 1.0.0-alpha)
        if (string.IsNullOrEmpty(aPrerelease) && !string.IsNullOrEmpty(bPrerelease))
            return 1;
        if (!string.IsNullOrEmpty(aPrerelease) && string.IsNullOrEmpty(bPrerelease))
            return -1;

        return string.Compare(aPrerelease, bPrerelease, StringComparison.OrdinalIgnoreCase);
    }

    private static void SplitVersion(string version, out int[] numericParts, out string prerelease)
    {
        var dashIndex = version.IndexOf('-');
        string numericStr;
        if (dashIndex >= 0)
        {
            numericStr = version[..dashIndex];
            prerelease = version[(dashIndex + 1)..];
        }
        else
        {
            numericStr = version;
            prerelease = "";
        }

        numericParts = numericStr.Split('.').Select(s => int.TryParse(s, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var n) ? n : 0).ToArray();
    }

    private static UpdateInfo? ReadCache(Installation installation)
    {
        try
        {
            if (!File.Exists(CachePath))
                return null;

            var json = File.ReadAllText(CachePath);
            var cache = JsonSerializer.Deserialize(json, UpdateCacheContext.Default.UpdateCache);
            if (cache is null || cache.Source != SourceOf(installation))
                return null;

            // Cache valid for 24 hours
            if (DateTime.UtcNow - cache.CheckedAt > TimeSpan.FromHours(24))
                return null;

            return new UpdateInfo(cache.LatestVersion, MLoop.Ops.MLoopVersion.Current,
                CompareVersions(cache.LatestVersion, MLoop.Ops.MLoopVersion.Current) > 0);
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"[MLoop] Cache read failed: {ex.GetType().Name}: {ex.Message}");
            return null;
        }
    }

    /// <summary>The two places publish at different moments, so one's answer is not the other's.</summary>
    private static string SourceOf(Installation installation) => installation.DotnetArguments is null ? "github" : "nuget";

    private static void WriteCache(UpdateInfo info, Installation installation)
    {
        try
        {
            Directory.CreateDirectory(CacheDirectory);
            var cache = new UpdateCache
            {
                LatestVersion = info.LatestVersion,
                Source = SourceOf(installation),
                CheckedAt = DateTime.UtcNow
            };
            var json = JsonSerializer.Serialize(cache, UpdateCacheContext.Default.UpdateCache);
            File.WriteAllText(CachePath, json);
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"[MLoop] Cache write failed: {ex.GetType().Name}: {ex.Message}");
        }
    }
}

internal class UpdateCache
{
    [JsonPropertyName("latestVersion")]
    public string LatestVersion { get; set; } = "";

    [JsonPropertyName("source")]
    public string? Source { get; set; }

    [JsonPropertyName("checkedAt")]
    public DateTime CheckedAt { get; set; }
}

[JsonSerializable(typeof(UpdateCache))]
internal partial class UpdateCacheContext : JsonSerializerContext;

internal class GitHubRelease
{
    [JsonPropertyName("tag_name")]
    public string? TagName { get; set; }

    [JsonPropertyName("assets")]
    public List<GitHubAsset>? Assets { get; set; }
}

internal class GitHubAsset
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = "";

    /// <summary>What GitHub computed when the file was uploaded: <c>sha256:&lt;hex&gt;</c>.</summary>
    [JsonPropertyName("digest")]
    public string? Digest { get; set; }
}

[JsonSerializable(typeof(GitHubRelease))]
[JsonSerializable(typeof(List<GitHubRelease>))]
internal partial class GitHubSourceGenerationContext : JsonSerializerContext;

internal class NuGetRegistration
{
    [JsonPropertyName("items")]
    public List<NuGetPage>? Items { get; set; }
}

internal class NuGetPage
{
    [JsonPropertyName("@id")]
    public string? Id { get; set; }

    [JsonPropertyName("items")]
    public List<NuGetEntry>? Items { get; set; }
}

internal class NuGetEntry
{
    [JsonPropertyName("catalogEntry")]
    public NuGetCatalogEntry? CatalogEntry { get; set; }
}

internal class NuGetCatalogEntry
{
    [JsonPropertyName("version")]
    public string? Version { get; set; }

    [JsonPropertyName("listed")]
    public bool? Listed { get; set; }
}

[JsonSerializable(typeof(NuGetRegistration))]
[JsonSerializable(typeof(NuGetPage))]
internal partial class NuGetSourceGenerationContext : JsonSerializerContext;
