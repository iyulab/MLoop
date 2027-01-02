using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLoop.Search.Validation;

/// <summary>
/// The source data with one more number column, whose value comes from the row's position — which is why the view never
/// shuffles and gives one cursor.
/// </summary>
internal class PositionValueView : IDataView
{
    private readonly IDataView _source;
    private readonly Func<int, float> _valueAt;

    public PositionValueView(IDataView source, string columnName, Func<int, float> valueAt)
    {
        _source = source;
        _valueAt = valueAt;
        var builder = new DataViewSchema.Builder();
        builder.AddColumns(source.Schema);
        builder.AddColumn(columnName, NumberDataViewType.Single);
        Schema = builder.ToSchema();
    }

    public bool CanShuffle => false;

    public DataViewSchema Schema { get; }

    public long? GetRowCount() => _source.GetRowCount();

    public DataViewRowCursor GetRowCursor(IEnumerable<DataViewSchema.Column> columnsNeeded, Random? rand = null)
    {
        var needed = columnsNeeded.ToList();
        var sourceColumns = needed.Where(c => c.Index < _source.Schema.Count).Select(c => _source.Schema[c.Index]);
        return new Cursor(this, _source.GetRowCursor(sourceColumns), needed.Any(c => c.Index == _source.Schema.Count));
    }

    public DataViewRowCursor[] GetRowCursorSet(IEnumerable<DataViewSchema.Column> columnsNeeded, int n, Random? rand = null)
        => [GetRowCursor(columnsNeeded, rand)];

    private sealed class Cursor(PositionValueView view, DataViewRowCursor source, bool valueActive) : DataViewRowCursor
    {
        public override DataViewSchema Schema => view.Schema;
        public override long Position => source.Position;
        public override long Batch => source.Batch;

        public override bool IsColumnActive(DataViewSchema.Column column)
            => column.Index == view._source.Schema.Count ? valueActive : source.IsColumnActive(view._source.Schema[column.Index]);

        public override ValueGetter<TValue> GetGetter<TValue>(DataViewSchema.Column column)
        {
            if (column.Index != view._source.Schema.Count)
                return source.GetGetter<TValue>(view._source.Schema[column.Index]);
            ValueGetter<float> getter = (ref float value) => value = view._valueAt(checked((int)source.Position));
            return (ValueGetter<TValue>)(Delegate)getter;
        }

        public override ValueGetter<DataViewRowId> GetIdGetter() => source.GetIdGetter();

        public override bool MoveNext() => source.MoveNext();

        protected override void Dispose(bool disposing)
        {
            if (disposing)
                source.Dispose();
            base.Dispose(disposing);
        }
    }
}

/// <summary>
/// The source data with one more column, <see cref="ColumnName"/>: 1 for the rows of the validated
/// part, 2 for those fitted on in no part (<see cref="FoldPlan.Unused"/>) or, <paramref name="forward"/>, later than the part (<see cref="FoldPlan.Forward"/>), 0 for the rest — what <c>FilterRowsByColumn</c> splits a fold on.
/// </summary>
internal sealed class HoldoutView(IDataView source, IReadOnlyList<int> foldOf, int part, bool forward = false)
    : PositionValueView(source, ColumnName, row => foldOf[row] is var fold && fold == part ? 1f : fold == FoldPlan.Unused || (forward && fold < part) ? 2f : 0f)
{
    public const string ColumnName = "__MLoopHoldout";
}
