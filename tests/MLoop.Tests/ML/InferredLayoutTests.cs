using Microsoft.ML;
using MLoop.Ops;
using MLoop.Ops.ML;

namespace MLoop.Tests.ML;

/// <summary>A schema recorded without the layout training reads the file by can differ from the model, so its making is not silent.</summary>
public sealed class InferredLayoutTests : IDisposable
{
    private readonly string _file = Path.Combine(Path.GetTempPath(), $"mloop-layout-{Guid.NewGuid():N}.csv");

    public void Dispose() => File.Delete(_file);

    [Fact]
    public void A_layout_that_cannot_be_inferred_is_said_with_the_cause()
    {
        File.WriteAllText(_file, "a,b\n1,2\n3,4\n5,6\n");
        using var said = Notices.Collect();

        Assert.Null(TrainingEngine.InferredLayout(new MLContext(1), _file, "missing"));

        var warning = Assert.Single(said.Warnings);
        Assert.Contains("recorded from their values alone", warning, StringComparison.Ordinal);
        Assert.Contains("'missing' was not found", warning, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("b")]
    [InlineData("")]
    [InlineData(null)]
    public void An_inferred_layout_says_nothing(string? label)
    {
        File.WriteAllText(_file, "a,b\n1,2\n3,4\n5,6\n");
        using var said = Notices.Collect();

        Assert.NotNull(TrainingEngine.InferredLayout(new MLContext(1), _file, label));
        Assert.Empty(said.Warnings);
    }
}
