using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLoop.Search.Validation;

/// <summary>
/// The rows of one view followed by the rows of another with the same columns — a training partition and the partition held out of it,
/// put back together. ML.NET has this only internally.
/// </summary>
/// <remarks>
/// The columns are the first view's visible ones; the second's are found by name and have to be of the same type. The view gives one
/// cursor and does not shuffle, so the order is the one its name says.
/// </remarks>
public sealed class AppendedRows : IDataView
{
    private readonly IDataView _first;
    private readonly IDataView _second;
    private readonly DataViewSchema.Column[] _firstColumns;
    private readonly DataViewSchema.Column[] _secondColumns;

    /// <exception cref="ArgumentException">A column of <paramref name="first"/> is missing from <paramref name="second"/> or has another type there.</exception>
    public AppendedRows(IDataView first, IDataView second)
    {
        ArgumentNullException.ThrowIfNull(first);
        ArgumentNullException.ThrowIfNull(second);
        _first = first;
        _second = second;
        _firstColumns = [.. first.Schema.Where(c => !c.IsHidden)];
        _secondColumns = [.. _firstColumns.Select(c =>
            second.Schema.GetColumnOrNull(c.Name) is not { } other
                ? throw new ArgumentException($"The rows to append have no column '{c.Name}'.", nameof(second))
                : other.Type.Equals(c.Type)
                    ? other
                    : throw new ArgumentException($"Column '{c.Name}' is {c.Type} in the first rows and {other.Type} in the rows to append.", nameof(second)))];
        var builder = new DataViewSchema.Builder();
        foreach (var column in _firstColumns)
            builder.AddColumn(column.Name, column.Type, column.Annotations);
        Schema = builder.ToSchema();
    }

    public bool CanShuffle => false;

    public DataViewSchema Schema { get; }

    public long? GetRowCount() => _first.GetRowCount() is { } a && _second.GetRowCount() is { } b ? a + b : null;

    public DataViewRowCursor GetRowCursor(IEnumerable<DataViewSchema.Column> columnsNeeded, Random? rand = null)
    {
        var active = new bool[Schema.Count];
        foreach (var column in columnsNeeded)
            active[column.Index] = true;
        return new Cursor(this, active,
            _first.GetRowCursor(_firstColumns.Where((_, i) => active[i])),
            _second.GetRowCursor(_secondColumns.Where((_, i) => active[i])));
    }

    public DataViewRowCursor[] GetRowCursorSet(IEnumerable<DataViewSchema.Column> columnsNeeded, int n, Random? rand = null)
        => [GetRowCursor(columnsNeeded, rand)];

    private sealed class Cursor(AppendedRows view, bool[] active, DataViewRowCursor first, DataViewRowCursor second) : DataViewRowCursor
    {
        private bool _onSecond;
        private long _position = -1;

        public override DataViewSchema Schema => view.Schema;
        public override long Position => _position;
        public override long Batch => 0;

        public override bool IsColumnActive(DataViewSchema.Column column) => active[column.Index];

        public override ValueGetter<TValue> GetGetter<TValue>(DataViewSchema.Column column)
        {
            var ofFirst = first.GetGetter<TValue>(view._firstColumns[column.Index]);
            var ofSecond = second.GetGetter<TValue>(view._secondColumns[column.Index]);
            return (ref TValue value) =>
            {
                if (_onSecond)
                    ofSecond(ref value);
                else
                    ofFirst(ref value);
            };
        }

        // A row's id is its place here: the two views number their rows alike, and two rows of one view may not share an id.
        public override ValueGetter<DataViewRowId> GetIdGetter() => (ref DataViewRowId value) => value = new DataViewRowId((ulong)_position, 0);

        public override bool MoveNext()
        {
            if (!_onSecond)
            {
                if (first.MoveNext())
                {
                    _position++;
                    return true;
                }
                _onSecond = true;
            }
            if (!second.MoveNext())
            {
                _position = -1;
                return false;
            }
            _position++;
            return true;
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                first.Dispose();
                second.Dispose();
            }
            base.Dispose(disposing);
        }
    }
}
