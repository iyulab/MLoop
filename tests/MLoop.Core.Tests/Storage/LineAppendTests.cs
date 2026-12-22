using MLoop.Core.Storage;

namespace MLoop.Core.Tests.Storage;

/// <summary>Appending to a file of lines leaves whole lines, and a disk without room is said as such rather than as another process.</summary>
public sealed class LineAppendTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-lines-" + Guid.NewGuid().ToString("N"));

    public LineAppendTests() => Directory.CreateDirectory(_root);

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { /* a temp folder */ }
    }

    [Fact]
    public async Task A_line_left_without_its_end_is_closed_before_the_next_one()
    {
        var file = Path.Combine(_root, "log.jsonl");
        await File.WriteAllTextAsync(file, "{\"a\":1}\n{\"b\":", TestContext.Current.CancellationToken);

        await LineAppend.AppendAsync(_root, "t", file, "{\"c\":3}\n", cancellationToken: TestContext.Current.CancellationToken);
        await LineAppend.AppendAsync(_root, "t", file, "{\"d\":4}\n", cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal("{\"a\":1}\n{\"b\":\n{\"c\":3}\n{\"d\":4}\n", await File.ReadAllTextAsync(file, TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task An_append_that_finds_no_room_says_so()
    {
        Assert.SkipUnless(OperatingSystem.IsLinux(), "/dev/full, the file that never has room, is Linux's.");
        var file = Path.Combine(_root, "log.jsonl");
        File.CreateSymbolicLink(file, "/dev/full");

        var refused = await Assert.ThrowsAsync<IOException>(() => LineAppend.AppendAsync(_root, "t", file, "{}\n", cancellationToken: TestContext.Current.CancellationToken));

        Assert.True(DiskFull.Is(refused), refused.ToString());
    }

    [Fact]
    public void A_full_disk_is_told_from_a_file_somebody_holds()
    {
        Assert.True(DiskFull.Is(new IOException("x", OperatingSystem.IsWindows() ? unchecked((int)0x80070070) : 28)));
        // a sharing violation on Windows, EWOULDBLOCK elsewhere
        Assert.False(DiskFull.Is(new IOException("x", OperatingSystem.IsWindows() ? unchecked((int)0x80070020) : 35)));
        // 39 is a full disk on Windows and a folder that is not empty on Linux
        Assert.Equal(OperatingSystem.IsWindows(), DiskFull.Is(new IOException("x", 39)));
        Assert.True(DiskFull.IsText("No space left on device : '/p/f'"));
        Assert.False(DiskFull.IsText("The process cannot access the file"));
    }
}
