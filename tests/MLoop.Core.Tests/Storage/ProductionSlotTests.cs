using MLoop.Core.Models;
using MLoop.Core.Storage;

namespace MLoop.Core.Tests.Storage;

/// <summary>
/// The states a change of the production slot can be stopped in, built on disk by hand, and what <see cref="ProductionSlot"/> makes of
/// each: a slot is either the one before the change or the one after it, never parts of both.
/// </summary>
public sealed class ProductionSlotTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-slot-" + Guid.NewGuid());
    private readonly string _production;

    public ProductionSlotTests()
    {
        _production = Path.Combine(_root, ExperimentLayout.ModelsDirectory, "default", ExperimentLayout.ProductionDirectory);
        Directory.CreateDirectory(Path.Combine(_root, ".mloop"));
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    [Fact]
    public async Task A_whole_incoming_slot_beside_the_one_in_place_was_never_swapped_in_and_is_discarded()
    {
        Slot(_production, "exp-001");
        Slot(ProductionSlot.IncomingPath(_production), "exp-002");

        ProductionSlot.Recover(_production);

        Assert.Equal("exp-001", await PointerAsync());
        Assert.False(Directory.Exists(ProductionSlot.IncomingPath(_production)));
    }

    [Fact]
    public async Task Stopped_between_the_two_renames_the_change_is_finished()
    {
        Slot(ProductionSlot.RetiredPath(_production), "exp-001");
        Slot(ProductionSlot.IncomingPath(_production), "exp-002");

        ProductionSlot.Recover(_production);

        Assert.Equal("exp-002", await PointerAsync());
        Assert.Equal("model of exp-002", File.ReadAllText(Path.Combine(_production, ExperimentLayout.ModelFileName)));
        Assert.False(Directory.Exists(ProductionSlot.RetiredPath(_production)));
        Assert.False(Directory.Exists(ProductionSlot.IncomingPath(_production)));
    }

    [Fact]
    public async Task A_retired_slot_left_after_the_swap_is_removed()
    {
        Slot(_production, "exp-002");
        Slot(ProductionSlot.RetiredPath(_production), "exp-001");

        ProductionSlot.Recover(_production);

        Assert.Equal("exp-002", await PointerAsync());
        Assert.False(Directory.Exists(ProductionSlot.RetiredPath(_production)));
    }

    [Fact]
    public async Task A_retired_slot_with_nothing_to_replace_it_is_put_back()
    {
        Slot(ProductionSlot.RetiredPath(_production), "exp-001");

        ProductionSlot.Recover(_production);

        Assert.Equal("exp-001", await PointerAsync());
    }

    [Fact]
    public async Task An_incoming_slot_whose_pointer_does_not_name_its_model_is_not_whole_and_the_retired_one_is_put_back()
    {
        Slot(ProductionSlot.RetiredPath(_production), "exp-001");
        var incoming = ProductionSlot.IncomingPath(_production);
        Slot(incoming, "exp-002");
        File.WriteAllText(Path.Combine(incoming, ExperimentLayout.ModelFileName), "a model the pointer was not written for");

        ProductionSlot.Recover(_production);

        Assert.Equal("exp-001", await PointerAsync());
        Assert.False(Directory.Exists(incoming));
    }

    [Fact]
    public async Task A_reader_that_finds_no_slot_finishes_a_change_stopped_between_the_renames()
    {
        Slot(ProductionSlot.RetiredPath(_production), "exp-001");
        Slot(ProductionSlot.IncomingPath(_production), "exp-002");

        // No lock is held and nothing else recovers: the read itself does.
        var pointer = await ProductionMetadata.ReadAsync(_production);

        Assert.Equal("exp-002", pointer?.ExperimentId);
        Assert.False(Directory.Exists(ProductionSlot.RetiredPath(_production)));
    }

    [Fact]
    public async Task A_reader_with_nothing_beside_the_slot_reads_no_slot()
    {
        Assert.Null(await ProductionMetadata.ReadAsync(_production));
        Assert.False(Directory.Exists(_production));
    }

    [Fact]
    public async Task Commit_puts_the_incoming_slot_in_place_and_leaves_nothing_beside_it()
    {
        Slot(_production, "exp-001");
        File.WriteAllText(Path.Combine(_production, ExperimentLayout.CalibrationFileName), "{\"of\":\"exp-001\"}");
        Slot(ProductionSlot.BeginIncoming(_production), "exp-002");

        ProductionSlot.Commit(_production);

        Assert.Equal("exp-002", await PointerAsync());
        // A file of the replaced slot the new one does not have is gone with it.
        Assert.False(File.Exists(Path.Combine(_production, ExperimentLayout.CalibrationFileName)));
        Assert.Equal([_production], Directory.GetDirectories(Path.GetDirectoryName(_production)!));
    }

    [Fact]
    public void Commit_refuses_an_incoming_slot_without_a_whole_pointer()
    {
        Slot(_production, "exp-001");
        var incoming = ProductionSlot.BeginIncoming(_production);
        File.WriteAllText(Path.Combine(incoming, ExperimentLayout.ModelFileName), "model of exp-002");

        Assert.Throws<InvalidOperationException>(() => ProductionSlot.Commit(_production));
        Assert.Equal("model of exp-001", File.ReadAllText(Path.Combine(_production, ExperimentLayout.ModelFileName)));
    }

    [Fact]
    public async Task An_update_lands_only_beside_the_experiment_the_slot_still_serves()
    {
        Slot(_production, "exp-002");
        var written = new List<string>();

        Assert.False(await ProductionSlot.UpdateIfServingAsync(_production, "exp-001", written.Add));
        Assert.True(await ProductionSlot.UpdateIfServingAsync(_production, "Exp-002", written.Add));
        Assert.Equal([_production], written);
    }

    // The slot is absent for the moment between the two renames of a promotion. A read that met one promotion there and the next one there
    // again saw "no pointer" before and after, and what it had read in between - of two promotions - passed as read whole.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_read_that_starts_and_ends_between_two_renames_is_read_again(bool awaited)
    {
        Slot(ProductionSlot.RetiredPath(_production), "exp-001");
        var reads = 0;

        var read = await ReadAsync(awaited, () =>
        {
            if (++reads > 1)
                return (PointerNow(), ModelNow());
            Directory.Move(ProductionSlot.RetiredPath(_production), _production);
            var pointer = PointerNow();
            Replace("exp-002");
            var model = ModelNow();
            Directory.Move(_production, ProductionSlot.RetiredPath(_production));
            return (pointer, model);
        });

        Assert.Equal(("exp-002", "model of exp-002"), read);
        Assert.Equal(2, reads);
    }

    // The lock a second read waits for can be held past the wait (a promotion whose renames meet readers): the read without it was not checked.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_read_made_without_the_lock_is_checked_as_the_first_one_is(bool awaited)
    {
        Slot(_production, "exp-001");
        using var held = ExclusiveFileLock.TryAcquire(ProductionSlotLock.PathFor(_root, "default"));
        Assert.NotNull(held);
        var reads = 0;

        var read = await ReadAsync(awaited, () =>
        {
            var pointer = PointerNow();
            if (++reads <= 2)
                Replace(reads == 1 ? "exp-002" : "exp-003");
            return (pointer, ModelNow());
        }, TimeSpan.FromSeconds(2));   // the reads after the second replacement have to fit in it, on a busy machine too

        Assert.Equal(("exp-003", "model of exp-003"), read);
    }

    // No answer is better than one model's under another's name.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_slot_replaced_under_every_read_is_refused(bool awaited)
    {
        Slot(_production, "exp-000");
        using var held = ExclusiveFileLock.TryAcquire(ProductionSlotLock.PathFor(_root, "default"));
        var reads = 0;

        var refused = await Assert.ThrowsAsync<ProductionKeepsBeingReplacedException>(() => ReadAsync(awaited, () =>
        {
            var pointer = PointerNow();
            Replace($"exp-{++reads:000}");
            return (pointer, ModelNow());
        }));

        Assert.Contains("is being replaced", refused.Message, StringComparison.Ordinal);
    }

    // A slot put together by hand has no pointer: it is read once, and needs no lock.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_slot_without_a_pointer_is_read_once(bool awaited)
    {
        Directory.CreateDirectory(_production);
        File.WriteAllText(Path.Combine(_production, ExperimentLayout.ModelFileName), "by hand");
        using var held = ExclusiveFileLock.TryAcquire(ProductionSlotLock.PathFor(_root, "default"));
        var reads = 0;

        var read = await ReadAsync(awaited, () => { reads++; return ("", ModelNow()); });

        Assert.Equal("by hand", read.Item2);
        Assert.Equal(1, reads);
    }

    private static readonly TimeSpan ShortWait = TimeSpan.FromMilliseconds(200);

    private Task<(string, string)> ReadAsync(bool awaited, Func<(string, string)> read, TimeSpan? readerWait = null)
    {
        var wait = readerWait ?? ShortWait;
        var model = Path.Combine(_production, ExperimentLayout.ModelFileName);
        return awaited
            ? ProductionSlot.ReadWholeAsync(model, () => Task.FromResult(read()), wait, TestContext.Current.CancellationToken)
            : Task.Run(() => ProductionSlot.ReadWhole(model, read, wait), TestContext.Current.CancellationToken);
    }

    private string ModelNow() => File.ReadAllText(Path.Combine(_production, ExperimentLayout.ModelFileName));

    private string PointerNow() => System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(_production, ExperimentLayout.MetadataFileName)))
        .RootElement.GetProperty("experimentId").GetString()!;

    private void Replace(string experimentId)
    {
        Directory.Delete(_production, recursive: true);
        Slot(_production, experimentId);
    }

    private async Task<string?> PointerAsync() => (await ProductionMetadata.ReadAsync(_production))?.ExperimentId;

    // A slot as a promotion leaves it: the model, then the pointer naming its hash.
    private static void Slot(string directory, string experimentId)
    {
        Directory.CreateDirectory(directory);
        var model = Path.Combine(directory, ExperimentLayout.ModelFileName);
        File.WriteAllText(model, "model of " + experimentId);
        File.WriteAllText(Path.Combine(directory, ExperimentLayout.MetadataFileName),
            $"{{\"experimentId\":\"{experimentId}\",\"modelSha256\":\"{ModelFingerprint.Sha256(model)}\"}}");
    }
}
