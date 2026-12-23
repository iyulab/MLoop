using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Validation;

namespace MLoop.Search.Tests;

/// <summary>Two partitions of one table put back together.</summary>
public class AppendedRowsTests
{
    private sealed class Row
    {
        public float Number { get; set; }
        public string Text { get; set; } = "";
        [VectorType(2)] public float[] Vector { get; set; } = [];
    }

    private sealed class OtherRow
    {
        public string Number { get; set; } = "";
    }

    private static readonly MLContext Ml = new(seed: 1);

    private static IDataView Rows(int from, int count) => Ml.Data.LoadFromEnumerable(
        Enumerable.Range(from, count).Select(i => new Row { Number = i, Text = $"t{i}", Vector = [i, -i] }).ToList());

    [Fact]
    public void TheRowsOfTheSecond_FollowTheRowsOfTheFirst_InEveryColumn()
    {
        var all = new AppendedRows(Rows(0, 3), Rows(3, 2));

        Assert.Equal([0f, 1, 2, 3, 4], all.GetColumn<float>("Number"));
        Assert.Equal(["t0", "t1", "t2", "t3", "t4"], all.GetColumn<string>("Text"));
        Assert.Equal([-0f, -1, -2, -3, -4], all.GetColumn<float[]>("Vector").Select(v => v[1]));
    }

    [Fact]
    public void EveryRow_HasAnIdOfItsOwn()
    {
        var all = new AppendedRows(Rows(0, 3), Rows(3, 2));
        var ids = new List<DataViewRowId>();
        using (var cursor = all.GetRowCursor([]))
        {
            var id = cursor.GetIdGetter();
            while (cursor.MoveNext())
            {
                DataViewRowId value = default;
                id(ref value);
                ids.Add(value);
            }
        }

        Assert.Equal(5, ids.Distinct().Count());
    }

    [Fact]
    public void ACacheAndAFit_ReadThemAsOneTable()
    {
        var all = new AppendedRows(Rows(0, 3), Rows(3, 2));

        Assert.Equal(5, RowCache.Of(Ml, all).GetColumn<float>("Number").Count());
        // The mean of 0..4 with the largest value 4: a scaling fitted on the first part alone would put 4 above one.
        var scaled = Ml.Transforms.NormalizeMinMax("Number").Fit(all).Transform(all).GetColumn<float>("Number").ToArray();
        Assert.Equal(1f, scaled.Max(), 5);
    }

    [Fact]
    public void AColumnThatIsMissingOrOfAnotherType_IsRefused()
    {
        var other = Ml.Data.LoadFromEnumerable(new List<OtherRow> { new() { Number = "1" } });

        Assert.Contains("Number", Assert.Throws<ArgumentException>(() => new AppendedRows(Rows(0, 1), other)).Message);
        Assert.Contains("'Number'", Assert.Throws<ArgumentException>(() => new AppendedRows(other, Ml.Transforms.DropColumns("Number").Fit(other).Transform(other))).Message);
    }
}
