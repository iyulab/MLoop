using MLoop.Core.Runtime;

namespace MLoop.Core.Tests.Runtime;

/// <summary>
/// The size a person is told before a runtime downloads is the size of the package that downloads on their platform.
/// One figure per runtime read 100 MB for libtorch on every platform, while the package is 43 MB on an Apple-silicon Mac
/// and 128 MB on Linux.
/// </summary>
public class RuntimeDownloadSizeTests
{
    public static TheoryData<string> Runtimes() => new(RuntimeRegistry.All.Select(r => r.Id));

    [Theory]
    [MemberData(nameof(Runtimes))]
    public void Every_platform_a_runtime_downloads_for_has_its_own_size(string id)
    {
        var runtime = RuntimeRegistry.All.Single(r => r.Id == id);

        Assert.Equal(runtime.NuGetPackages.Keys.Order(StringComparer.Ordinal), runtime.DownloadSizeMB.Keys.Order(StringComparer.Ordinal));
        Assert.All(runtime.DownloadSizeMB.Values, mb => Assert.True(mb > 0));
    }

    [Fact]
    public void The_size_said_is_this_platforms_download()
    {
        var rid = PlatformDetector.GetRuntimeIdentifier();
        var torch = RuntimeRegistry.Torch;

        if (torch.DownloadSizeMB.TryGetValue(rid, out var here))
            Assert.Equal(here, torch.ApproximateSizeMB);
        else
            Assert.Equal(torch.DownloadSizeMB.Values.Max(), torch.ApproximateSizeMB);
    }
}
