using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;

namespace MLoop.Search.Tests;

/// <summary>A text column is read by its words and by its runs of one, two and three characters, not of three alone.</summary>
public sealed class TextPiecesTests
{
    private sealed class Row
    {
        public string Label { get; set; } = "";
        public string Text { get; set; } = "";
    }

    [Fact]
    public void RunsOfOneAndTwoCharacters_AreFeatures()
    {
        var ml = new MLContext(seed: 1);
        var data = ml.Data.LoadFromEnumerable<Row>([new() { Label = "a", Text = "주가상승" }, new() { Label = "b", Text = "주전선수" }]);
        var featurized = Featurizer.Build(ml, data.Schema, new ColumnRoles("Label", [new("Text", ColumnRole.Text)]))!.Fit(data).Transform(data);

        VBuffer<ReadOnlyMemory<char>> names = default;
        featurized.Schema["Features"].GetSlotNames(ref names);
        var slots = names.DenseValues().Select(n => n.ToString()).ToList();

        Assert.Contains(slots, slot => slot.EndsWith("Char.주", StringComparison.Ordinal));
        Assert.Contains(slots, slot => slot.EndsWith("Char.상|승", StringComparison.Ordinal));
        Assert.Contains(slots, slot => slot.EndsWith("Char.주|가|상", StringComparison.Ordinal));
        Assert.Contains(slots, slot => slot.EndsWith("Word.주가상승", StringComparison.Ordinal));
    }
}
