using System.Globalization;
using CsvHelper;
using MLoop.Core.Data;

namespace MLoop.Core.Forecasting;

/// <summary>How the label of a row of <see cref="PanelRows"/> is written against its series' recent level.</summary>
public enum PanelLabelForm
{
    /// <summary>
    /// The value less the series' level at the forecast origin, over the series' size (the mean of its absolute values over the long mean's
    /// seasons): a series counts by its own size and not by its unit, and a level of zero is no problem.
    /// </summary>
    Scaled,
    /// <summary>The value less the level, in the series' own unit: series of the largest numbers decide what is learned.</summary>
    Difference,
    /// <summary>The value divided by the series' level. Needs a level above zero in every series.</summary>
    Ratio,
}

/// <summary>
/// What turns a table of many series (one row a series and a time) into rows a regression learns to forecast from, and back: one row a
/// series, a forecast origin and a step ahead (1 to <see cref="Horizon"/>). Recorded with the model, so that a forecast builds its rows
/// with the same code as training did.
/// </summary>
/// <param name="Series">The columns that name a series together.</param>
/// <param name="Time">The column of the dates.</param>
/// <param name="Label">The column of the values to forecast.</param>
/// <param name="Horizon">How many steps ahead.</param>
/// <param name="Season">The steps of one season (7 for days of a week); lags are taken a whole number of seasons back.</param>
/// <param name="KnownAhead">Columns whose values are known for the dates forecast (a planned promotion, a price): read at the target date. Every other column is not read.</param>
/// <param name="Form">How the label is written (<see cref="PanelLabelForm"/>).</param>
public sealed record PanelRecipe(
    IReadOnlyList<string> Series,
    string Time,
    string Label,
    int Horizon,
    int Season = 7,
    IReadOnlyList<string>? KnownAhead = null,
    PanelLabelForm Form = PanelLabelForm.Scaled)
{
    /// <summary>The seasons the long mean looks back.</summary>
    public const int LongSeasons = 13;

    /// <summary>The seasons the short mean and the spread look back.</summary>
    public const int ShortSeasons = 4;

    /// <summary>The steps of history a series needs before its first origin.</summary>
    public int History => LongSeasons * Season;
}

/// <summary>The rows <see cref="PanelRows"/> builds, and the names of their columns that are not features.</summary>
public static class PanelRows
{
    /// <summary>The task (<see cref="Models.TaskTypes"/>) that forecasts many series with these rows.</summary>
    public const string Task = "panel-forecasting";

    /// <summary>Why a model of many series is not evaluated on a table, said by every surface that would.</summary>
    public const string EvaluateRefusal =
        "A model of many series is scored by its training run, on the forecasts it would have made from the latest origins it held out; " +
        "scoring it on another table is not built yet.";

    /// <summary>The series a row is of (the series columns joined).</summary>
    public const string SeriesColumn = "series";
    /// <summary>The date the forecast is made on: the rows are split by it.</summary>
    public const string OriginColumn = "origin";
    /// <summary>The date forecast: the label is known then.</summary>
    public const string TargetColumn = "target";
    /// <summary>The series' level at the origin, the mean of its last season: what a relative label is read back with.</summary>
    public const string LevelColumn = "level";
    /// <summary>The series' size at the origin, which <see cref="PanelLabelForm.Scaled"/> divides by; written for that form only.</summary>
    public const string ScaleColumn = "scale";
    /// <summary>The label as written by the recipe's form.</summary>
    public const string LabelColumn = "label";

    /// <summary>A table read by series: each series' values and known-ahead cells by step.</summary>
    public sealed class Panel
    {
        internal Panel(DateTime start, TimeSpan unit, Dictionary<string, Dictionary<int, (double? Value, string[] Known)>> bySeries)
        {
            Start = start;
            Unit = unit;
            BySeries = bySeries;
        }

        /// <summary>The first date of the table.</summary>
        public DateTime Start { get; }
        /// <summary>One step: the smallest gap between two dates of a series.</summary>
        public TimeSpan Unit { get; }
        internal Dictionary<string, Dictionary<int, (double? Value, string[] Known)>> BySeries { get; }

        /// <summary>The series' names.</summary>
        public IReadOnlyCollection<string> Names => BySeries.Keys;

        /// <summary>The last step any series has a value at.</summary>
        public int LastStep => BySeries.Values.SelectMany(s => s.Where(kv => kv.Value.Value is not null).Select(kv => kv.Key)).DefaultIfEmpty(-1).Max();

        internal DateTime DateOf(int step) => Start + Unit * step;
    }

    /// <summary>Reads <paramref name="path"/> by the recipe. A row with no value of the label still carries its known-ahead cells.</summary>
    /// <exception cref="InvalidOperationException">A named column is missing, a date cannot be read, or a series has one date twice.</exception>
    public static Panel Read(string path, PanelRecipe recipe)
    {
        ArgumentNullException.ThrowIfNull(recipe);
        using var reader = new StreamReader(path);
        using var csv = CsvReader.Create(reader, CsvDialect.Reader(trim: true));
        csv.ReadHeader();
        var header = csv.Headers.Count > 0 ? csv.Headers.ToArray() : throw new InvalidOperationException($"'{path}' has no header.");
        int Index(string column) => Array.FindIndex(header, h => string.Equals(h, column, StringComparison.OrdinalIgnoreCase)) is var i and >= 0
            ? i : throw new InvalidOperationException($"'{path}' has no column '{column}'.");
        var seriesAt = recipe.Series.Select(Index).ToArray();
        var timeAt = Index(recipe.Time);
        var labelAt = Index(recipe.Label);
        var knownAt = (recipe.KnownAhead ?? []).Select(Index).ToArray();

        var rows = new List<(string Series, DateTime Date, double? Value, string[] Known)>();
        var line = 1;
        while (csv.Read())
        {
            line++;
            var cell = csv.GetString(timeAt);
            if (!DateTime.TryParse(cell, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var date))
                throw new InvalidOperationException($"Line {line} of '{path}': '{cell}' in '{recipe.Time}' is no date.");
            var value = csv.GetString(labelAt);
            double? number = string.IsNullOrWhiteSpace(value) ? null
                : double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) && double.IsFinite(v) ? v
                : throw new InvalidOperationException($"Line {line} of '{path}': '{value}' in '{recipe.Label}' is no number.");
            rows.Add((string.Join("|", seriesAt.Select(i => csv.GetString(i))), date, number, [.. knownAt.Select(i => csv.GetString(i))]));
        }
        if (rows.Count == 0)
            throw new InvalidOperationException($"'{path}' has no rows.");

        var start = rows.Min(r => r.Date);
        var gaps = rows.GroupBy(r => r.Series)
            .SelectMany(g => g.Select(r => r.Date).Distinct().Order().Zip(g.Select(r => r.Date).Distinct().Order().Skip(1), (a, b) => b - a))
            .Where(d => d > TimeSpan.Zero).ToList();
        var unit = gaps.Count == 0 ? TimeSpan.FromDays(1) : gaps.Min();
        var bySeries = new Dictionary<string, Dictionary<int, (double?, string[])>>(StringComparer.Ordinal);
        foreach (var r in rows)
        {
            var offset = (r.Date - start) / unit;
            var step = (int)Math.Round(offset);
            if (Math.Abs(offset - step) > 1e-6)
                throw new InvalidOperationException($"Series '{r.Series}': {r.Date:yyyy-MM-dd HH:mm} is not a whole number of steps ({unit}) after {start:yyyy-MM-dd HH:mm}.");
            var series = bySeries.TryGetValue(r.Series, out var s) ? s : bySeries[r.Series] = [];
            if (!series.TryAdd(step, (r.Value, r.Known)))
                throw new InvalidOperationException($"Series '{r.Series}' has {r.Date:yyyy-MM-dd HH:mm} twice.");
        }
        return new Panel(start, unit, bySeries);
    }

    /// <summary>The names of the feature columns, in the order <see cref="Build"/> writes them.</summary>
    public static IReadOnlyList<string> Features(PanelRecipe recipe) =>
    [
        "step", "same", "same_1", "same_2", "last", "mean_short", "mean_long", "spread",
        "weekday", "month", "day", .. (recipe.KnownAhead ?? []).Select(k => k),
    ];

    /// <summary>Every column <see cref="Build"/> writes, in order.</summary>
    public static IReadOnlyList<string> Columns(PanelRecipe recipe) =>
        [SeriesColumn, OriginColumn, TargetColumn, LevelColumn, .. recipe.Form == PanelLabelForm.Scaled ? new[] { ScaleColumn } : [], .. Features(recipe), LabelColumn];

    /// <summary>
    /// The rows for the origins given: for each series and origin, one row a step 1 to the horizon. A training row needs the value at its
    /// target (<paramref name="withLabel"/>); a forecast row has an empty label. A series with no value in the season before an origin has no row then.
    /// </summary>
    public static IEnumerable<string[]> Build(Panel panel, PanelRecipe recipe, IEnumerable<int> origins, bool withLabel)
    {
        var originList = origins.ToList();
        foreach (var (name, series) in panel.BySeries.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            double? At(int step) => series.TryGetValue(step, out var c) ? c.Value : null;
            foreach (var origin in originList)
            {
                var levelValues = Values(At, origin - recipe.Season + 1, origin);
                if (levelValues.Count == 0)
                    continue;
                var level = levelValues.Average();
                if (recipe.Form == PanelLabelForm.Ratio && level <= 0)
                    throw new InvalidOperationException($"Series '{name}' has a level of {level.ToString(CultureInfo.InvariantCulture)} on {panel.DateOf(origin):yyyy-MM-dd}: " +
                        "a ratio to the level needs one above zero. Leave label_form unset (scaled) for series that reach zero.");
                var shortValues = Values(At, origin - recipe.ShortSeasonsSteps() + 1, origin);
                var longValues = Values(At, origin - recipe.History + 1, origin);
                var spread = shortValues.Count > 1 ? Math.Sqrt(shortValues.Select(v => (v - shortValues.Average()) * (v - shortValues.Average())).Sum() / shortValues.Count) : (double?)null;
                // A series of nothing but zeros has no size: its values are then written as they are.
                var scale = recipe.Form == PanelLabelForm.Scaled && longValues.Average(Math.Abs) is > 0 and var size ? size : 1;
                for (var step = 1; step <= recipe.Horizon; step++)
                {
                    var target = origin + step;
                    double? label = null;
                    if (withLabel)
                    {
                        label = At(target);
                        if (label is null)
                            continue;
                    }
                    // The same moment of the season, as many seasons back as it takes to be at or before the origin.
                    var same = target - recipe.Season * (int)Math.Ceiling(step / (double)recipe.Season);
                    var date = panel.DateOf(target);
                    var known = series.TryGetValue(target, out var cells) ? cells.Known : [.. (recipe.KnownAhead ?? []).Select(_ => "")];
                    yield return
                    [
                        name, Format(panel.DateOf(origin)), Format(date), Number(level), .. recipe.Form == PanelLabelForm.Scaled ? new[] { Number(scale) } : [],
                        step.ToString(CultureInfo.InvariantCulture),
                        Relative(At(same)), Relative(At(same - recipe.Season)), Relative(At(same - 2 * recipe.Season)), Relative(At(origin)),
                        Relative(shortValues.Count == 0 ? null : shortValues.Average()), Relative(longValues.Count == 0 ? null : longValues.Average()),
                        spread is { } s ? Number(recipe.Form == PanelLabelForm.Ratio ? s / level : s / scale) : "",
                        ((int)date.DayOfWeek).ToString(CultureInfo.InvariantCulture), date.Month.ToString(CultureInfo.InvariantCulture), date.Day.ToString(CultureInfo.InvariantCulture),
                        .. known,
                        label is { } y ? Number(Written(recipe.Form, y, level, scale)) : "",
                    ];
                }

                string Relative(double? value) => value is { } v ? Number(Written(recipe.Form, v, level, scale)) : "";
            }
        }
    }

    /// <summary>The value written by the form, against the level (and, scaled, the series' size).</summary>
    public static double Written(PanelLabelForm form, double value, double level, double scale) => form switch
    {
        PanelLabelForm.Scaled => (value - level) / scale,
        PanelLabelForm.Difference => value - level,
        PanelLabelForm.Ratio => value / level,
        _ => throw new ArgumentOutOfRangeException(nameof(form), form, null),
    };

    /// <summary>A forecast written by the form, read back as a value of the series.</summary>
    public static double ReadBack(PanelLabelForm form, double written, double level, double scale) => form switch
    {
        PanelLabelForm.Scaled => written * scale + level,
        PanelLabelForm.Difference => written + level,
        PanelLabelForm.Ratio => written * level,
        _ => throw new ArgumentOutOfRangeException(nameof(form), form, null),
    };

    /// <summary>
    /// The origins of a training table: every <see cref="PanelRecipe.Season"/> steps back from the last one whose whole horizon has values,
    /// and no earlier than a season of history allows.
    /// </summary>
    public static IReadOnlyList<int> TrainingOrigins(Panel panel, PanelRecipe recipe)
    {
        var last = panel.LastStep - recipe.Horizon;
        var first = recipe.Season - 1;
        var origins = new List<int>();
        for (var origin = last; origin >= first; origin -= recipe.Season)
            origins.Add(origin);
        origins.Reverse();
        return origins;
    }

    /// <summary>Writes the rows with <see cref="Columns"/> as the header.</summary>
    public static int Write(string path, PanelRecipe recipe, IEnumerable<string[]> rows)
    {
        using var writer = new StreamWriter(path);
        using var csv = CsvWriter.Create(writer, CsvDialect.Writer());
        foreach (var column in Columns(recipe))
            csv.WriteField(column);
        csv.EndRecord();
        var count = 0;
        foreach (var row in rows)
        {
            foreach (var cell in row)
                csv.WriteField(cell);
            csv.EndRecord();
            count++;
        }
        return count;
    }

    /// <summary>
    /// The rows to forecast from <paramref name="historyPath"/>: one origin, the last date any series has a value at, and its horizon.
    /// The known-ahead cells of the dates ahead are read from the rows that have no value yet. Written to <paramref name="rowsPath"/>.
    /// </summary>
    /// <returns>The origin's date, as the rows write dates, and the number of rows.</returns>
    public static (string Origin, int Rows) WriteForecastRows(string historyPath, PanelRecipe recipe, string rowsPath)
    {
        var panel = Read(historyPath, recipe);
        var origin = panel.LastStep;
        if (origin < 0)
            throw new InvalidOperationException($"'{historyPath}' has no value of '{recipe.Label}': a forecast starts from the series' history.");
        foreach (var (name, series) in panel.BySeries.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            // Every series starts from the same day: one that stopped earlier would be forecast from an older day than its rows say.
            if (!series.TryGetValue(origin, out var atOrigin) || atOrigin.Value is null)
                throw new InvalidOperationException($"Series '{name}' has no value of '{recipe.Label}' on {Format(panel.DateOf(origin))}, the last date of '{historyPath}' with a value, " +
                    "which every series' forecast starts from. Give its value on that day, or leave the series out of the file.");
            // What the model reads of the dates forecast has to be there: a forecast that read nothing for them would answer as if nothing were planned.
            for (var target = origin + 1; target <= origin + recipe.Horizon && recipe.KnownAhead is { Count: > 0 }; target++)
                if (!series.TryGetValue(target, out var ahead) || ahead.Known.Any(string.IsNullOrWhiteSpace))
                    throw new InvalidOperationException($"Series '{name}' has no {string.Join(", ", recipe.KnownAhead)} on {Format(panel.DateOf(target))}: the model reads " +
                        $"{(recipe.KnownAhead.Count == 1 ? "it" : "them")} for each date forecast. Add the rows of the {recipe.Horizon} dates after {Format(panel.DateOf(origin))}, " +
                        $"with {string.Join(", ", recipe.KnownAhead)} and no '{recipe.Label}'.");
        }
        return (Format(panel.DateOf(origin)), Write(rowsPath, recipe, Build(panel, recipe, [origin], withLabel: false)));
    }

    /// <summary>
    /// Rewrites <paramref name="predictionsPath"/> — a regression's answers to the rows of <paramref name="rowsPath"/>, in their order — as the
    /// forecasts of the series: series, date, forecast, and the band read back alike when there is one.
    /// </summary>
    public static int ReadBackForecasts(string predictionsPath, string rowsPath, PanelRecipe recipe)
    {
        static List<string[]> All(string path, out string[] header)
        {
            using var reader = new StreamReader(path);
            using var csv = CsvReader.Create(reader, CsvDialect.Reader());
            csv.ReadHeader();
            header = [.. csv.Headers];
            var rows = new List<string[]>();
            while (csv.Read())
            {
                var row = new string[header.Length];
                for (var i = 0; i < row.Length; i++)
                    row[i] = csv.GetString(i);
                rows.Add(row);
            }
            return rows;
        }
        var made = All(rowsPath, out var madeHeader);
        var answered = All(predictionsPath, out var answeredHeader);
        if (made.Count != answered.Count)
            throw new InvalidOperationException($"{answered.Count} answers to {made.Count} forecast rows.");
        int At(string[] header, string name) => Array.FindIndex(header, h => string.Equals(h, name, StringComparison.OrdinalIgnoreCase));
        var (series, target, level, scale) = (At(madeHeader, SeriesColumn), At(madeHeader, TargetColumn), At(madeHeader, LevelColumn), At(madeHeader, ScaleColumn));
        string[] bands = ["Score", "ScoreLowerBound", "ScoreUpperBound"];
        var read = bands.Select(b => At(answeredHeader, b)).ToArray();
        if (read[0] < 0)
            throw new InvalidOperationException($"The answers have no Score column ({string.Join(", ", answeredHeader)}).");

        using var writer = new StreamWriter(predictionsPath);
        using var output = CsvWriter.Create(writer, CsvDialect.Writer());
        foreach (var column in new[] { SeriesColumn, "date", "forecast", "lower", "upper" }.Take(3 + read.Skip(1).Count(i => i >= 0)))
            output.WriteField(column);
        output.EndRecord();
        for (var r = 0; r < made.Count; r++)
        {
            var lv = double.Parse(made[r][level], CultureInfo.InvariantCulture);
            var by = scale < 0 ? 1 : double.Parse(made[r][scale], CultureInfo.InvariantCulture);
            output.WriteField(made[r][series]);
            output.WriteField(made[r][target]);
            foreach (var at in read.Where(i => i >= 0))
                output.WriteField(double.TryParse(answered[r][at], NumberStyles.Float, CultureInfo.InvariantCulture, out var v)
                    ? Number(ReadBack(recipe.Form, v, lv, by)) : "");
            output.EndRecord();
        }
        return made.Count;
    }

    private static int ShortSeasonsSteps(this PanelRecipe recipe) => PanelRecipe.ShortSeasons * recipe.Season;

    private static List<double> Values(Func<int, double?> at, int from, int to)
    {
        var values = new List<double>();
        for (var step = Math.Max(from, 0); step <= to; step++)
            if (at(step) is { } v)
                values.Add(v);
        return values;
    }

    private static string Format(DateTime date) => date.TimeOfDay == TimeSpan.Zero
        ? date.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture)
        : date.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture);

    private static string Number(double value) => value.ToString("R", CultureInfo.InvariantCulture);
}
