using System.Net;
using System.Text;
using MLoop.CLI.Commands;
using MLoop.CLI.Infrastructure.Update;

namespace MLoop.Tests.Infrastructure.Update;

/// <summary>
/// The update check, the binary download and <c>mloop update</c> itself, without a network: a stand-in handler answers the two
/// requests (the releases list, the asset), so the success path and every way the network can fail run on any machine. The cache
/// directory, the executable to replace and the install method are pointed at scratch values, so no test touches the user's own.
/// </summary>
public sealed class UpdateNetworkTests : IDisposable
{
    private static readonly string Rid = InstallDetector.GetRuntimeIdentifier();
    private static readonly string Asset = $"mloop-{Rid}{(Rid.StartsWith("win", StringComparison.Ordinal) ? ".exe" : "")}";
    private const string ReleasesUrlPart = "api.github.com/repos/iyulab/MLoop/releases";

    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "mloop_update_" + Guid.NewGuid().ToString("N"));
    private readonly HttpMessageHandler _handler0 = UpdateChecker.Handler;
    private readonly string _cache0 = UpdateChecker.CacheDirectory;
    private readonly string? _exe0 = UpdateChecker.ExecutablePath;
    private readonly Func<Installation> _detect0 = UpdateCommand.DetectInstall;
    private readonly Func<Installation, (string, IReadOnlyList<string>)> _tool0 = UpdateCommand.ToolUpdateCommand;
    private readonly List<string> _requests = [];

    private static readonly Installation Binary = new(InstallMethod.StandaloneBinary);
    private static readonly Installation GlobalTool = new(InstallMethod.DotnetTool, "/nowhere", IsGlobal: true);
    private const string RegistrationUrl = "https://api.nuget.org/v3/registration5-gz-semver2/mloop/index.json";

    private static string Entry(string version, bool listed = true)
        => $"{{\"catalogEntry\":{{\"version\":\"{version}\",\"listed\":{(listed ? "true" : "false")}}}}}";

    public UpdateNetworkTests()
    {
        Directory.CreateDirectory(_scratch);
        UpdateChecker.CacheDirectory = Path.Combine(_scratch, "cache");
    }

    public void Dispose()
    {
        UpdateChecker.Handler = _handler0;
        UpdateChecker.CacheDirectory = _cache0;
        UpdateChecker.ExecutablePath = _exe0;
        UpdateCommand.DetectInstall = _detect0;
        UpdateCommand.ToolUpdateCommand = _tool0;
        try { Directory.Delete(_scratch, recursive: true); } catch (IOException) { }
    }

    private sealed class Stub(Func<HttpRequestMessage, HttpResponseMessage> answer) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => Task.FromResult(answer(request));
    }

    private void Serve(Func<HttpRequestMessage, HttpResponseMessage> answer)
        => UpdateChecker.Handler = new Stub(request =>
        {
            _requests.Add(request.RequestUri!.ToString());
            return answer(request);
        });

    private static HttpResponseMessage Json(string body) => new(HttpStatusCode.OK) { Content = new StringContent(body, Encoding.UTF8, "application/json") };

    private static string Releases(params (string Tag, string[] Assets)[] releases)
        => "[" + string.Join(",", releases.Select(r =>
            $"{{\"tag_name\":\"{r.Tag}\",\"assets\":[{string.Join(",", r.Assets.Select(a => $"{{\"name\":\"{a}\"}}"))}]}}")) + "]";

    private static string Digest(byte[] content) => "sha256:" + Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(content));

    // digest: what the release states for the asset; the binary's own when not given, "" for none.
    private void ServeReleases(string releasesJson, byte[]? binary = null, string? digest = null)
        => Serve(request => request.RequestUri!.ToString().Contains(ReleasesUrlPart + "/tags/", StringComparison.Ordinal)
            ? Json($"{{\"tag_name\":\"v9.9.9\",\"assets\":[{{\"name\":\"another-file\",\"digest\":\"sha256:00\"}},{{\"name\":\"{Asset}\",\"digest\":{(digest == "" ? "null" : $"\"{digest ?? Digest(binary ?? [])}\"")}}}]}}")
            : request.RequestUri!.ToString().Contains(ReleasesUrlPart, StringComparison.Ordinal)
            ? Json(releasesJson)
            : binary is null
                ? new HttpResponseMessage(HttpStatusCode.NotFound)
                : new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(binary) });

    // --- CheckForUpdateAsync ---

    [Fact]
    public async Task ANewerRelease_WithThisPlatformsBinary_IsAnAvailableUpdate_AndTheAnswerIsCached()
    {
        ServeReleases(Releases(("v9.9.9", [Asset])));

        var info = (await UpdateChecker.AskForLatestAsync(Binary)).Info;

        Assert.NotNull(info);
        Assert.Equal("9.9.9", info.LatestVersion);
        Assert.True(info.UpdateAvailable);
        Assert.True(File.Exists(Path.Combine(UpdateChecker.CacheDirectory, "update-check.json")));
    }

    [Fact]
    public async Task TheLatestReleaseWithThisPlatformsBinary_Wins_AReleaseWithoutOneIsSkipped_EvenWhenNewer()
    {
        ServeReleases(Releases(("v99.0.0", ["mloop-some-other-platform"]), ("v9.0.0", [Asset]), ("v8.0.0", [Asset])));

        var info = (await UpdateChecker.AskForLatestAsync(Binary)).Info;

        Assert.Equal("9.0.0", info!.LatestVersion);
    }

    [Fact]
    public async Task ReleasesThatNoneCarryThisPlatformsBinary_AreNoAnswer()
    {
        ServeReleases(Releases(("v9.0.0", ["mloop-some-other-platform"])));

        Assert.Null((await UpdateChecker.AskForLatestAsync(Binary)).Info);
    }

    [Fact]
    public async Task ARunningVersion_AtOrAboveTheLatestRelease_HasNoUpdateAvailable()
    {
        ServeReleases(Releases(("v0.0.1", [Asset])));

        var info = (await UpdateChecker.AskForLatestAsync(Binary)).Info;

        Assert.False(info!.UpdateAvailable);
    }

    [Theory]
    [InlineData("[]")]
    [InlineData("not json")]
    public async Task AnEmptyOrUnreadableReleaseList_IsNoAnswer_NeverAnException(string body)
    {
        Serve(_ => Json(body));

        Assert.Null((await UpdateChecker.AskForLatestAsync(Binary)).Info);
    }

    [Fact]
    public async Task ANetworkFailure_IsNoAnswer_NeverAnException()
    {
        UpdateChecker.Handler = new Stub(_ => throw new HttpRequestException("no route to host"));

        Assert.Null((await UpdateChecker.AskForLatestAsync(Binary)).Info);
    }

    private static HttpResponseMessage Refusal(HttpStatusCode status, string remaining, string? reset)
    {
        var response = new HttpResponseMessage(status);
        response.Headers.Add("X-RateLimit-Remaining", remaining);
        if (reset is not null)
            response.Headers.Add("X-RateLimit-Reset", reset);
        return response;
    }

    [Theory]
    [InlineData(HttpStatusCode.Forbidden)]
    [InlineData(HttpStatusCode.TooManyRequests)]
    public async Task ARefusalForTooManyRequests_SaysSo_AndWhenItEnds(HttpStatusCode status)
    {
        var reset = new DateTimeOffset(2031, 2, 3, 4, 5, 6, TimeSpan.Zero);
        Serve(_ => Refusal(status, "0", "1927857906"));

        var check = await UpdateChecker.AskForLatestAsync(Binary);

        Assert.Null(check.Info);
        Assert.Contains("limited number of requests an hour", check.Failure, StringComparison.Ordinal);
        Assert.Contains(MLoop.Ops.Display.TimestampDisplay.Local(reset), check.Tip, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("soon")]
    [InlineData("9223372036854775807")]
    public async Task ARefusalForTooManyRequests_WithoutATimeThatCanBeRead_SaysAnHour(string? reset)
    {
        Serve(_ => Refusal(HttpStatusCode.Forbidden, "0", reset));

        Assert.Contains("in an hour", (await UpdateChecker.AskForLatestAsync(Binary)).Tip, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ARefusalForAnotherReason_IsNotCalledALimit()
    {
        Serve(_ => Refusal(HttpStatusCode.Forbidden, "12", null));

        Assert.Contains("HTTP 403", (await UpdateChecker.AskForLatestAsync(Binary)).Failure, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ALimitReachedBetweenTheCheckAndTheDownload_FailsTheUpdate_AndReplacesNothing()
    {
        var exe = Path.Combine(_scratch, "mloop");
        await File.WriteAllTextAsync(exe, "old", TestContext.Current.CancellationToken);
        UpdateChecker.ExecutablePath = exe;
        UpdateCommand.DetectInstall = () => Binary;
        Serve(request => request.RequestUri!.ToString().Contains("/tags/", StringComparison.Ordinal)
            ? Refusal(HttpStatusCode.Forbidden, "0", null)
            : Json(Releases(("v99.0.0", [Asset]))));

        await Assert.ThrowsAsync<RequestLimitException>(() => UpdateChecker.DownloadLatestBinaryAsync("99.0.0", Rid, exe + ".tmp"));
        Assert.Equal(1, await UpdateCommand.ExecuteAsync(checkOnly: false));
        Assert.Equal("old", await File.ReadAllTextAsync(exe, TestContext.Current.CancellationToken));
        Assert.DoesNotContain(_requests, r => r.Contains("/download/", StringComparison.Ordinal));
    }

    [Fact]
    public async Task AFreshCachedAnswer_IsUsedWithoutAskingTheNetwork_AStaleOne_IsNot()
    {
        ServeReleases(Releases(("v9.9.9", [Asset])));
        await UpdateChecker.AskForLatestAsync(Binary);
        _requests.Clear();

        var cached = await UpdateChecker.CheckForUpdateAsync(Binary);
        Assert.Equal("9.9.9", cached!.LatestVersion);
        Assert.Empty(_requests);

        var cacheFile = Path.Combine(UpdateChecker.CacheDirectory, "update-check.json");
        File.WriteAllText(cacheFile, $"{{\"latestVersion\":\"1.0.0\",\"source\":\"github\",\"checkedAt\":\"{DateTime.UtcNow.AddHours(-25):O}\"}}");
        var refreshed = await UpdateChecker.CheckForUpdateAsync(Binary);
        Assert.Equal("9.9.9", refreshed!.LatestVersion);
        Assert.Single(_requests);
    }

    [Fact]
    public async Task AnUnreadableCache_IsIgnored_TheNetworkAnswers()
    {
        Directory.CreateDirectory(UpdateChecker.CacheDirectory);
        File.WriteAllText(Path.Combine(UpdateChecker.CacheDirectory, "update-check.json"), "{ not json");
        ServeReleases(Releases(("v9.9.9", [Asset])));

        Assert.Equal("9.9.9", (await UpdateChecker.CheckForUpdateAsync(Binary))!.LatestVersion);
    }

    // --- DownloadLatestBinaryAsync ---

    [Fact]
    public async Task TheDownload_AsksForTheVersionsAssetOfThisPlatform_WritesIt_AndReportsProgressToTheTotal()
    {
        var binary = Enumerable.Range(0, 200_000).Select(i => (byte)(i % 251)).ToArray();
        ServeReleases("[]", binary);
        var destination = Path.Combine(_scratch, "downloaded");
        var progress = new List<(long Downloaded, long? Total)>();

        await UpdateChecker.DownloadLatestBinaryAsync("9.9.9", Rid, destination, (done, total) => progress.Add((done, total)));

        Assert.Equal(binary, await File.ReadAllBytesAsync(destination));
        Assert.EndsWith($"/releases/download/v9.9.9/{Asset}", _requests[^1], StringComparison.Ordinal);
        Assert.Equal(binary.Length, progress[^1].Downloaded);
        Assert.Equal(binary.Length, progress[^1].Total);
        Assert.True(progress.Count > 1, "a 200 KB body arrives in more than one read");
    }

    [Fact]
    public async Task ADownloadTheServerRefuses_Throws_AndLeavesNoFileBehind()
    {
        ServeReleases("[]", binary: null);   // the asset answers 404
        var destination = Path.Combine(_scratch, "downloaded");

        await Assert.ThrowsAsync<HttpRequestException>(() => UpdateChecker.DownloadLatestBinaryAsync("9.9.9", Rid, destination));

        Assert.False(File.Exists(destination));
    }

    [Fact]
    public async Task AFileThatIsNotThePublishedOne_IsRefused_NamingBothDigests_AndIsNotLeftBehind()
    {
        var published = Digest([1, 2, 3]);
        ServeReleases("[]", "a proxy's sign-in page"u8.ToArray(), published);
        var destination = Path.Combine(_scratch, "downloaded");

        var refused = await Assert.ThrowsAsync<UnverifiedDownloadException>(() => UpdateChecker.DownloadLatestBinaryAsync("9.9.9", Rid, destination));

        Assert.Contains(published["sha256:".Length..], refused.Message, StringComparison.Ordinal);
        Assert.Contains(Digest("a proxy's sign-in page"u8.ToArray())["sha256:".Length..], refused.Message, StringComparison.Ordinal);
        Assert.False(File.Exists(destination));
    }

    [Theory]
    [InlineData("")]
    [InlineData("md5:0123")]
    public async Task AReleaseThatStatesNoSha256_IsRefused_BeforeTheDownload(string digest)
    {
        ServeReleases("[]", [1, 2, 3], digest);

        await Assert.ThrowsAsync<UnverifiedDownloadException>(() => UpdateChecker.DownloadLatestBinaryAsync("9.9.9", Rid, Path.Combine(_scratch, "downloaded")));

        Assert.DoesNotContain(_requests, r => r.Contains("/download/", StringComparison.Ordinal));
    }

    // --- ReplaceExecutable ---

    [Fact]
    public void OnUnix_TheExecutableIsOverwritten_TheDownloadIsConsumed_AndTheResultCanRun()
    {
        Assert.SkipWhen(OperatingSystem.IsWindows(), "the Windows path renames instead (tested below)");
        var current = Path.Combine(_scratch, "mloop");
        var download = Path.Combine(_scratch, "mloop-update");
        File.WriteAllText(current, "old");
        File.WriteAllText(download, "new");
        UpdateChecker.ExecutablePath = current;

        UpdateChecker.ReplaceExecutable(download);

        Assert.Equal("new", File.ReadAllText(current));
        Assert.False(File.Exists(download));
        if (!OperatingSystem.IsWindows())
            Assert.True(File.GetUnixFileMode(current).HasFlag(UnixFileMode.UserExecute));
    }

    [Fact]
    public void OnWindows_TheRunningExecutableIsMovedAside_AndTheDownloadTakesItsPlace()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "a running executable can only be renamed on Windows");
        var current = Path.Combine(_scratch, "mloop.exe");
        var download = Path.Combine(_scratch, "mloop-update.exe");
        File.WriteAllText(current, "old");
        File.WriteAllText(download, "new");
        UpdateChecker.ExecutablePath = current;

        UpdateChecker.ReplaceExecutable(download);

        Assert.Equal("new", File.ReadAllText(current));
        Assert.Equal("old", File.ReadAllText(current + ".old"));
    }

    // --- mloop update ---

    [Fact]
    public async Task Update_WhenTheVersionCannotBeChecked_ExitsNonZero()
    {
        UpdateChecker.Handler = new Stub(_ => throw new HttpRequestException("offline"));

        Assert.Equal(1, await UpdateCommand.ExecuteAsync(checkOnly: false));
    }

    [Fact]
    public async Task Update_WhenAlreadyCurrent_ExitsZero_AndInstallsNothing()
    {
        ServeReleases(Releases(("v0.0.1", [Asset])));
        UpdateCommand.DetectInstall = () => Binary;

        Assert.Equal(0, await UpdateCommand.ExecuteAsync(checkOnly: false));
    }

    [Fact]
    public async Task UpdateCheck_WithANewerVersion_ExitsZero_WithoutDownloading()
    {
        ServeReleases(Releases(("v9.9.9", [Asset])), binary: [1, 2, 3]);
        UpdateCommand.DetectInstall = () => Binary;

        Assert.Equal(0, await UpdateCommand.ExecuteAsync(checkOnly: true));
        Assert.DoesNotContain(_requests, r => r.Contains("/download/", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(HttpStatusCode.Forbidden)]
    [InlineData(HttpStatusCode.TooManyRequests)]
    public async Task GitHubsLimit_IsSaidAsThat(HttpStatusCode status)
    {
        Serve(_ => new HttpResponseMessage(status));

        var check = await UpdateChecker.AskForLatestAsync(Binary);

        Assert.Null(check.Info);
        Assert.Contains("limits how often", check.Failure, StringComparison.Ordinal);
        Assert.Contains("in an hour", check.Tip, StringComparison.Ordinal);
    }

    private void ServePackage(string index) => Serve(request => request.RequestUri!.ToString() == RegistrationUrl ? Json(index) : new HttpResponseMessage(HttpStatusCode.NotFound));

    /// <summary>A tool folder that holds <paramref name="version"/>, as dotnet lays one out.</summary>
    private Installation ToolFolder(string version)
    {
        var folder = Path.Combine(_scratch, "tools");
        Directory.CreateDirectory(Path.Combine(folder, ".store", "mloop", version));
        return new Installation(InstallMethod.DotnetTool, folder);
    }

    [Fact]
    public async Task ADotnetTool_ReadsItsLatestVersionFromNuGet_WithoutWithdrawnOrPrereleaseOnes()
    {
        ServePackage($"{{\"items\":[{{\"items\":[{Entry("9.8.0")},{Entry("9.9.0")},{Entry("9.10.0-beta")},{Entry("99.0.0", listed: false)}]}}]}}");

        var info = (await UpdateChecker.AskForLatestAsync(GlobalTool)).Info;

        Assert.Equal("9.9.0", info!.LatestVersion);
        Assert.All(_requests, r => Assert.DoesNotContain("github", r));
    }

    [Fact]
    public async Task APageOfVersionsThatIsALink_IsFollowed()
    {
        Serve(request => Json(request.RequestUri!.ToString() == RegistrationUrl
            ? "{\"items\":[{\"@id\":\"https://api.nuget.org/page1.json\"}]}"
            : $"{{\"items\":[{Entry("9.9.0")}]}}"));

        Assert.Equal("9.9.0", (await UpdateChecker.AskForLatestAsync(GlobalTool)).Info!.LatestVersion);
    }

    [Fact]
    public async Task AnAnswerCachedForOneSource_IsNotTheOthers()
    {
        ServeReleases(Releases(("v9.9.9", [Asset])));
        await UpdateChecker.AskForLatestAsync(Binary);
        ServePackage($"{{\"items\":[{{\"items\":[{Entry("9.8.0")}]}}]}}");

        Assert.Equal("9.8.0", (await UpdateChecker.CheckForUpdateAsync(GlobalTool))!.LatestVersion);
    }

    [Fact]
    public async Task NoBinaryForThisPlatform_AndNoNetwork_AreDifferentFailures()
    {
        ServeReleases(Releases(("v9.0.0", ["mloop-some-other-platform"])));
        var noBinary = await UpdateChecker.AskForLatestAsync(Binary);
        UpdateChecker.Handler = new Stub(_ => throw new HttpRequestException("offline"));
        var offline = await UpdateChecker.AskForLatestAsync(GlobalTool);

        Assert.Contains($"binary for {Rid}", noBinary.Failure, StringComparison.Ordinal);
        Assert.DoesNotContain("network", noBinary.Tip, StringComparison.Ordinal);
        Assert.Contains("Could not reach https://www.nuget.org", offline.Failure, StringComparison.Ordinal);
        Assert.Contains("network", offline.Tip, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Update_OfADotnetToolInstall_ExitsWithTheToolsOwnExitCode()
    {
        ServePackage($"{{\"items\":[{{\"items\":[{Entry("9.9.9")}]}}]}}");
        var tool = ToolFolder("9.9.9");
        UpdateCommand.DetectInstall = () => tool;

        UpdateCommand.ToolUpdateCommand = _ => ("dotnet", ["--version"]);
        Assert.Equal(0, await UpdateCommand.ExecuteAsync(checkOnly: false));

        UpdateCommand.ToolUpdateCommand = _ => ("dotnet", ["a-command-dotnet-does-not-have"]);
        Assert.NotEqual(0, await UpdateCommand.ExecuteAsync(checkOnly: false));
    }

    [Fact]
    public async Task Update_ThatLeavesTheOldVersionInPlace_IsNotASuccess()
    {
        ServePackage($"{{\"items\":[{{\"items\":[{Entry("9.9.9")}]}}]}}");
        var tool = ToolFolder("0.0.1");
        UpdateCommand.DetectInstall = () => tool;
        UpdateCommand.ToolUpdateCommand = _ => ("dotnet", ["--version"]);

        Assert.Equal(1, await UpdateCommand.ExecuteAsync(checkOnly: false));
    }

    [Fact]
    public async Task Update_WhenTheToolCannotBeStarted_ExitsNonZero_NotWithAStackTrace()
    {
        ServePackage($"{{\"items\":[{{\"items\":[{Entry("9.9.9")}]}}]}}");
        var tool = ToolFolder("0.0.1");
        UpdateCommand.DetectInstall = () => tool;
        UpdateCommand.ToolUpdateCommand = _ => (Path.Combine(_scratch, "no-such-program"), ["update"]);

        Assert.Equal(1, await UpdateCommand.ExecuteAsync(checkOnly: false));
    }

    [Theory]
    [InlineData(InstallMethod.LocalTool)]
    [InlineData(InstallMethod.SelfContained)]
    [InlineData(InstallMethod.SourceBuild)]
    public async Task Update_OfACopyItCannotReplace_SaysSo_AndRunsNothing(InstallMethod method)
    {
        ServePackage($"{{\"items\":[{{\"items\":[{Entry("9.9.9")}]}}]}}");
        UpdateCommand.DetectInstall = () => new Installation(method);
        UpdateCommand.ToolUpdateCommand = _ => throw new InvalidOperationException("nothing may run");

        Assert.Equal(1, await UpdateCommand.ExecuteAsync(checkOnly: false));
    }

    [Fact]
    public void AToolsFilesInUse_AreMovedAside_AndTheInstallationStaysWhole()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "only Windows refuses to replace files in use");
        var tool = ToolFolder("0.0.1");
        var dll = Path.Combine(tool.ToolFolder!, ".store", "mloop", "0.0.1", "in-use.dll");
        File.WriteAllText(dll, "program");
        using (new FileStream(dll, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete))
        {
            UpdateChecker.ReleaseRunningFiles(tool.ToolFolder!);

            Assert.Equal("program", File.ReadAllText(dll));
            Directory.Delete(Path.Combine(tool.ToolFolder!, ".store"), recursive: true);   // what dotnet could not do before
        }
    }

    [Theory]
    [InlineData(true, "9.9.9", true, null)]
    [InlineData(false, "0.0.1", false, false)]
    public async Task TheJsonAnswer_NamesTheVersions_TheInstallation_AndItsCommand(bool checkOnly, string latest, bool available, bool? updated)
    {
        ServePackage($"{{\"items\":[{{\"items\":[{Entry(latest)}]}}]}}");
        UpdateCommand.DetectInstall = () => GlobalTool;

        var (exitCode, document) = await RunJsonAsync(checkOnly);

        Assert.Equal(0, exitCode);
        Assert.Equal(MLoop.Ops.MLoopVersion.Current, document.GetProperty("currentVersion").GetString());
        Assert.Equal(latest, document.GetProperty("latestVersion").GetString());
        Assert.Equal(available, document.GetProperty("updateAvailable").GetBoolean());
        Assert.Equal("dotnet-tool", document.GetProperty("install").GetString());
        Assert.Equal("dotnet tool update --global mloop", document.GetProperty("command").GetString());
        Assert.Equal(updated, document.TryGetProperty("updated", out var u) ? u.GetBoolean() : null);
    }

    [Fact]
    public async Task TheJsonAnswer_OfACheckThatFailed_IsAnError()
    {
        UpdateChecker.Handler = new Stub(_ => throw new HttpRequestException("offline"));
        UpdateCommand.DetectInstall = () => GlobalTool;

        var (exitCode, document) = await RunJsonAsync(checkOnly: true);

        Assert.Equal(1, exitCode);
        Assert.Contains("Could not reach", document.GetProperty("error").GetString(), StringComparison.Ordinal);
    }

    private static async Task<(int ExitCode, System.Text.Json.JsonElement Document)> RunJsonAsync(bool checkOnly)
    {
        string[] line = checkOnly ? ["update", "--check", "--json"] : ["update", "--json"];
        var (exitCode, stdout, _) = await CliRunner.RunAsync(line);
        return (exitCode, System.Text.Json.JsonDocument.Parse(stdout).RootElement);
    }

    [Fact]
    public async Task Update_OfAStandaloneBinary_ReplacesTheExecutable_AndExitsZero()
    {
        var current = Path.Combine(_scratch, "mloop");
        File.WriteAllText(current, "old");
        UpdateChecker.ExecutablePath = current;
        ServeReleases(Releases(("v9.9.9", [Asset])), binary: Encoding.UTF8.GetBytes("new build"));
        UpdateCommand.DetectInstall = () => Binary;
        Assert.SkipWhen(OperatingSystem.IsWindows(), "the Windows replacement is covered by its own test");

        Assert.Equal(0, await UpdateCommand.ExecuteAsync(checkOnly: false));

        Assert.Equal("new build", File.ReadAllText(current));
    }

    [Fact]
    public async Task Update_OfAStandaloneBinary_WhenTheDownloadFails_ExitsNonZero_AndKeepsTheExecutable()
    {
        var current = Path.Combine(_scratch, "mloop");
        File.WriteAllText(current, "old");
        UpdateChecker.ExecutablePath = current;
        ServeReleases(Releases(("v9.9.9", [Asset])), binary: null);   // the asset answers 404
        UpdateCommand.DetectInstall = () => Binary;

        Assert.Equal(1, await UpdateCommand.ExecuteAsync(checkOnly: false));

        Assert.Equal("old", File.ReadAllText(current));
    }

    [Fact]
    public async Task Update_OfAStandaloneBinary_WhenTheFileIsNotThePublishedOne_ExitsNonZero_AndKeepsTheExecutable()
    {
        var current = Path.Combine(_scratch, "mloop");
        File.WriteAllText(current, "old");
        UpdateChecker.ExecutablePath = current;
        ServeReleases(Releases(("v9.9.9", [Asset])), binary: [1, 2, 3], digest: Digest([4]));
        UpdateCommand.DetectInstall = () => Binary;

        Assert.Equal(1, await UpdateCommand.ExecuteAsync(checkOnly: false));

        Assert.Equal("old", File.ReadAllText(current));
    }
}
