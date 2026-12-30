using System.Globalization;
using CsvHelper;
using MLoop.Core.Data;
using MLoop.Core.Prediction;
using MLoop.Search.Validation;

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
/// <param name="LongSeason">The steps of a longer season around <paramref name="Season"/>, a whole number of them (364 days, the year of 52 weeks); null or 0 reads none.</param>
/// <param name="Refit">Whether the model is fitted again on every origin once it is measured on the latest ones; absent from a record made before there was a choice, when it was not (<see cref="Models.TrainingConfig.RefitOnEveryRow"/>).</param>
public sealed record PanelRecipe(
    IReadOnlyList<string> Series,
    string Time,
    string Label,
    int Horizon,
    int Season = 7,
    IReadOnlyList<string>? KnownAhead = null,
    PanelLabelForm Form = PanelLabelForm.Scaled,
    int? LongSeason = null,
    bool Refit = false)
{
    /// <summary>The seasons the long mean looks back.</summary>
    public const int LongSeasons = 13;

    /// <summary>The seasons the short mean and the spread look back.</summary>
    public const int ShortSeasons = 4;

    /// <summary>The steps of history a series needs before its first origin.</summary>
    public int History => LongSeasons * Season;
}

/// <summary>The rows a <see cref="PanelRecipe"/> makes: their columns, how they are built, and how the answers to them are read back.</summary>
public static class PanelRows
{
    /// <summary>The task (<see cref="Models.TaskTypes"/>) that forecasts many series with these rows.</summary>
    public const string Task = "panel-forecasting";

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
        internal Panel(string source, DateTime start, TimeSpan unit, Dictionary<string, Dictionary<int, (double? Value, string[] Known)>> bySeries)
        {
            Source = source;
            Start = start;
            Unit = unit;
            BySeries = bySeries;
        }

        /// <summary>What it was read from, as a message names it.</summary>
        internal string Source { get; }
        /// <summary>The first date of the table.</summary>
        public DateTime Start { get; }
        /// <summary>One step: the smallest gap between two dates of a series.</summary>
        public TimeSpan Unit { get; }
        internal Dictionary<string, Dictionary<int, (double? Value, string[] Known)>> BySeries { get; }

        /// <summary>The series' names.</summary>
        public IReadOnlyCollection<string> Names => BySeries.Keys;

        /// <summary>The last step any series has a value at.</summary>
        public int LastStep => BySeries.Values.SelectMany(s => s.Where(kv => kv.Value.Value is not null).Select(kv => kv.Key)).DefaultIfEmpty(-1).Max();

        /// <summary>The date <paramref name="steps"/> before the last one any series has a value at; null when none has one.</summary>
        public DateTime? BeforeLast(int steps) => LastStep is >= 0 and var last ? DateOf(last - steps) : null;

        public DateTime DateOf(int step) => Start + Unit * step;
    }

    /// <summary>Reads <paramref name="path"/> by the recipe. A row with no value of the label still carries its known-ahead cells.</summary>
    /// <exception cref="InvalidOperationException">A named column is missing, a date cannot be read, or a series has one date twice.</exception>
    public static Panel Read(string path, PanelRecipe recipe)
    {
        ArgumentNullException.ThrowIfNull(recipe);
        // A spreadsheet's CP949 export is read as every other table is.
        var (utf8, encoding) = EncodingDetector.ConvertToUtf8WithBom(path);
        try
        {
            return ReadUtf8(utf8, path, recipe);
        }
        finally
        {
            if (encoding.WasConverted)
                File.Delete(utf8);
        }
    }

    private static Panel ReadUtf8(string utf8, string path, PanelRecipe recipe)
    {
        using var reader = new StreamReader(utf8);
        using var csv = CsvReader.Create(reader, CsvDialect.Reader(trim: true));
        csv.ReadHeader();
        var header = csv.Headers.Count > 0 ? csv.Headers.ToArray() : throw new InvalidOperationException($"'{path}' has no header.");
        int Index(string column) => Array.FindIndex(header, h => string.Equals(h, column, StringComparison.OrdinalIgnoreCase)) is var i and >= 0
            ? i : throw new InvalidOperationException($"'{path}' has no column '{column}'.");
        var seriesAt = recipe.Series.Select(Index).ToArray();
        var timeAt = Index(recipe.Time);
        var labelAt = Index(recipe.Label);
        var knownAt = (recipe.KnownAhead ?? []).Select(Index).ToArray();

        var rows = new List<Observation>();
        var line = 1;
        while (csv.Read())
        {
            line++;
            rows.Add(Observe(recipe, $"Line {line} of '{path}'", [.. seriesAt.Select(i => csv.GetString(i))], csv.GetString(timeAt), csv.GetString(labelAt),
                [.. knownAt.Select(i => csv.GetString(i))]));
        }
        return Assemble($"'{path}'", rows);
    }

    /// <summary>
    /// <see cref="Read"/> of rows by column name, as a request carries them. A row that names no value of the label is a date to forecast,
    /// as an empty cell is in a file.
    /// </summary>
    /// <exception cref="InvalidOperationException">A row names no series or date, a date or a value cannot be read, or a series has one date twice.</exception>
    public static Panel FromRows(IReadOnlyList<Dictionary<string, object>> rows, PanelRecipe recipe)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(recipe);
        return Assemble("the rows sent", [.. rows.Select((row, index) =>
        {
            var place = $"Row {index + 1}";
            var cells = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (var (name, value) in row)
                cells[name.Trim()] = (Convert.ToString(value, CultureInfo.InvariantCulture) ?? "").Trim();
            string Needed(string column) => cells.TryGetValue(column, out var cell) && cell.Length > 0
                ? cell : throw new InvalidOperationException($"{place} has no '{column}'.");
            return Observe(recipe, place, [.. recipe.Series.Select(Needed)], Needed(recipe.Time), cells.GetValueOrDefault(recipe.Label, ""),
                [.. (recipe.KnownAhead ?? []).Select(k => cells.GetValueOrDefault(k, ""))]);
        })]);
    }

    // Thirty years of minutes are 16 million steps.
    private const int MaxSteps = 20_000_000;

    private readonly record struct Observation(string Series, DateTime Date, double? Value, string[] Known);

    private static Observation Observe(PanelRecipe recipe, string place, string[] series, string date, string value, string[] known)
    {
        if (!DateTime.TryParse(date, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var day))
            throw new InvalidOperationException($"{place}: '{date}' in '{recipe.Time}' is no date.");
        double? number = string.IsNullOrWhiteSpace(value) ? null
            : double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) && double.IsFinite(v) ? v
            : throw new InvalidOperationException($"{place}: '{value}' in '{recipe.Label}' is no number.");
        return new(string.Join("|", series), day, number, known);
    }

    private static Panel Assemble(string source, List<Observation> rows)
    {
        if (rows.Count == 0)
            throw new InvalidOperationException($"No rows in {source}.");

        var start = rows.Min(r => r.Date);
        var gaps = rows.GroupBy(r => r.Series)
            .SelectMany(g => g.Select(r => r.Date).Distinct().Order().Zip(g.Select(r => r.Date).Distinct().Order().Skip(1), (a, b) => b - a))
            .Where(d => d > TimeSpan.Zero).ToList();
        var unit = gaps.Count == 0 ? TimeSpan.FromDays(1) : gaps.Min();
        var bySeries = new Dictionary<string, Dictionary<int, (double?, string[])>>(StringComparer.Ordinal);
        foreach (var r in rows)
        {
            var offset = (r.Date - start) / unit;
            // Two times a tick apart beside a far date make more steps than an int counts, and the steps after them would never end.
            if (offset > MaxSteps)
                throw new InvalidOperationException($"The dates of {source} span more than {MaxSteps.ToString("N0", CultureInfo.InvariantCulture)} steps: the smallest gap between two dates of a series is {unit}, " +
                    $"and {r.Date:yyyy-MM-dd HH:mm} of series '{r.Series}' lies {(r.Date - start).TotalDays.ToString("N0", CultureInfo.InvariantCulture)} days after the first. Check those dates.");
            var step = (int)Math.Round(offset);
            if (Math.Abs(offset - step) > 1e-6)
                throw new InvalidOperationException($"Series '{r.Series}': {r.Date:yyyy-MM-dd HH:mm} is not a whole number of steps ({unit}) after {start:yyyy-MM-dd HH:mm}.");
            var series = bySeries.TryGetValue(r.Series, out var s) ? s : bySeries[r.Series] = [];
            if (!series.TryAdd(step, (r.Value, r.Known)))
                throw new InvalidOperationException($"Series '{r.Series}' has {r.Date:yyyy-MM-dd HH:mm} twice.");
        }
        return new Panel(source, start, unit, bySeries);
    }

    /// <summary>The names of the feature columns, in the order <see cref="Build"/> writes them.</summary>
    public static IReadOnlyList<string> Features(PanelRecipe recipe) =>
    [
        "step", "same", "same_1", "same_2", "last", "mean_short", "mean_long", "spread",
        .. recipe.LongSeason is not > 0 ? [] : new[] { "same_long", "same_long_1" },
        "weekday", "month", "day", .. (recipe.KnownAhead ?? []).Select(k => k),
    ];

    /// <summary>Every column <see cref="Build"/> writes, in order.</summary>
    public static IReadOnlyList<string> Columns(PanelRecipe recipe) =>
        [SeriesColumn, OriginColumn, TargetColumn, LevelColumn, .. recipe.Form == PanelLabelForm.Scaled ? new[] { ScaleColumn } : [], .. Features(recipe), LabelColumn];

    // The size of a series is no smaller than this share of its mean absolute value over its whole history up to the origin. The last 13 seasons of
    // a series that stopped are near zero, and the labels of its new start against that size were hundreds of times the others': in a public table of
    // 370 series, 0.1 % of the origins held 39 % of the absolute labels.
    private const double SmallestSize = 0.25;

    /// <summary>
    /// The rows for the origins given: for each series and origin, one row a step 1 to the horizon. A training row needs the value at its
    /// target (<paramref name="withLabel"/>); a forecast row has an empty label. A series with no value in the season before an origin has no row then,
    /// and a scaled one with nothing but zeros up to the origin has no training row: it has no size to learn against, and is forecast as its level, zero.
    /// </summary>
    public static IEnumerable<string[]> Build(Panel panel, PanelRecipe recipe, IEnumerable<int> origins, bool withLabel)
    {
        var originList = origins.ToList();
        foreach (var (name, series) in panel.BySeries.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            double? At(int step) => series.TryGetValue(step, out var c) ? c.Value : null;
            var sizes = recipe.Form == PanelLabelForm.Scaled ? SizesSoFar(series) : null;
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
                var scale = sizes is null ? 1 : Math.Max(longValues.Average(Math.Abs), SmallestSize * sizes(origin));
                if (scale == 0 && withLabel)
                    continue;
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
                    var same = Back(target, step, recipe.Season);
                    var date = panel.DateOf(target);
                    var known = series.TryGetValue(target, out var cells) ? cells.Known : [.. (recipe.KnownAhead ?? []).Select(_ => "")];
                    yield return
                    [
                        name, Format(panel.DateOf(origin)), Format(date), Number(level), .. recipe.Form == PanelLabelForm.Scaled ? new[] { Number(scale) } : [],
                        step.ToString(CultureInfo.InvariantCulture),
                        Relative(At(same)), Relative(At(same - recipe.Season)), Relative(At(same - 2 * recipe.Season)), Relative(At(origin)),
                        Relative(shortValues.Count == 0 ? null : shortValues.Average()), Relative(longValues.Count == 0 ? null : longValues.Average()),
                        spread is { } s ? Number(recipe.Form == PanelLabelForm.Ratio ? s / level : s / Divisor(scale)) : "",
                        .. recipe.LongSeason is > 0 and var years
                            ? new[] { Relative(At(Back(target, step, years))), Relative(At(Back(target, step, years) - years)) } : [],
                        ((int)date.DayOfWeek).ToString(CultureInfo.InvariantCulture), date.Month.ToString(CultureInfo.InvariantCulture), date.Day.ToString(CultureInfo.InvariantCulture),
                        .. known,
                        label is { } y ? Number(Written(recipe.Form, y, level, Divisor(scale))) : "",
                    ];
                }

                static int Back(int target, int step, int season) => target - season * (int)Math.Ceiling(step / (double)season);
                string Relative(double? value) => value is { } v ? Number(Written(recipe.Form, v, level, Divisor(scale))) : "";
                // Without a size every value so far is zero, and so is its distance from the level.
                static double Divisor(double scale) => scale > 0 ? scale : 1;
            }
        }
    }

    // The mean absolute value of a series over everything up to a step.
    private static Func<int, double> SizesSoFar(IReadOnlyDictionary<int, (double? Value, string[] Known)> series)
    {
        var steps = new List<int>();
        var means = new List<double>();
        var sum = 0.0;
        foreach (var (step, cell) in series.Where(c => c.Value.Value is not null).OrderBy(c => c.Key))
        {
            sum += Math.Abs(cell.Value!.Value);
            steps.Add(step);
            means.Add(sum / steps.Count);
        }
        return origin => steps.BinarySearch(origin) is var at && at >= 0 ? means[at] : ~at > 0 ? means[~at - 1] : 0;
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

    /// <summary>
    /// The latest origin the model kept learns a row of: the last one when it is fitted again on every row (<see cref="PanelRecipe.Refit"/>), else the
    /// last before the period tested. What only later origins have, such as the values of a longer season back, the model does not learn from.
    /// </summary>
    /// <param name="recipe">The recipe.</param>
    /// <param name="rowOrigins">The step of each row's origin.</param>
    /// <param name="testFraction">The share of the rows, the latest, tested on.</param>
    /// <returns>The step of that origin, or -1 when no origin has a row to learn.</returns>
    public static int LastOriginLearned(PanelRecipe recipe, IReadOnlyList<int> rowOrigins, double testFraction)
    {
        ArgumentNullException.ThrowIfNull(recipe);
        ArgumentNullException.ThrowIfNull(rowOrigins);
        // Too few origins to split are refused where the rows are split.
        if (recipe.Refit || testFraction <= 0 || rowOrigins.Distinct().Take(TimedSplit.FewestTimes).Count() < TimedSplit.FewestTimes)
            return rowOrigins.DefaultIfEmpty(-1).Max();
        var tested = TimedParts.Latest(rowOrigins, testFraction, earlier: TimedSplit.FewestTimes - 1);
        var cut = rowOrigins.Where((_, i) => tested[i]).Min();
        return rowOrigins.Where(origin => origin + 1 < cut).DefaultIfEmpty(-1).Max();    // its first step is known before the cut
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
    /// The rows to forecast from a history: one origin, the last date any series has a value at, and its horizon.
    /// The known-ahead cells of the dates ahead are read from the rows that have no value yet.
    /// </summary>
    /// <returns>The origin's date, as the rows write dates, and the rows (<see cref="Columns"/>).</returns>
    /// <exception cref="InvalidOperationException">No series has a value, one has none at the origin, or a known-ahead cell of a date forecast is missing.</exception>
    public static (string Origin, IReadOnlyList<string[]> Rows) ForecastRows(Panel history, PanelRecipe recipe)
    {
        var origin = history.LastStep;
        if (origin < 0)
            throw new InvalidOperationException($"No value of '{recipe.Label}' in {history.Source}: a forecast starts from the series' history.");
        return RowsAt(history, recipe, origin, withLabel: false);
    }

    /// <summary>The rows of the forecast made at <paramref name="origin"/>, once every series can be forecast from it (<see cref="ForecastRows"/>).</summary>
    internal static (string Origin, IReadOnlyList<string[]> Rows) RowsAt(Panel history, PanelRecipe recipe, int origin, bool withLabel)
    {
        var which = withLabel ? $"the date {recipe.Horizon} before the last of {history.Source}" : $"the last date of {history.Source} with a value";
        // With no series reaching a longer season back, the model would answer as if there were none.
        if (recipe.LongSeason is > 0 and var around && origin < around - 1)
            throw new InvalidOperationException($"The model reads the values of the {around} dates up to {Format(history.DateOf(origin))}, {which}, and {history.Source} starts on {Format(history.Start)}: " +
                $"give the history from {Format(history.DateOf(origin - around + 1))} on.");
        foreach (var (name, series) in history.BySeries.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            // Every series starts from the same day: one that stopped earlier would be forecast from an older day than its rows say.
            if (!series.TryGetValue(origin, out var atOrigin) || atOrigin.Value is null)
                throw new InvalidOperationException($"Series '{name}' has no value of '{recipe.Label}' on {Format(history.DateOf(origin))}, {which}, " +
                    "which every series' forecast starts from. Give its value on that day, or leave the series out.");
            // What the model reads of the dates forecast has to be there: a forecast that read nothing for them would answer as if nothing were planned.
            for (var target = origin + 1; target <= origin + recipe.Horizon && recipe.KnownAhead is { Count: > 0 }; target++)
                if (!series.TryGetValue(target, out var ahead) || ahead.Known.Any(string.IsNullOrWhiteSpace))
                    throw new InvalidOperationException($"Series '{name}' has no {string.Join(", ", recipe.KnownAhead)} on {Format(history.DateOf(target))}: the model reads " +
                        $"{(recipe.KnownAhead.Count == 1 ? "it" : "them")} for each date forecast. Add the rows of the {recipe.Horizon} dates after {Format(history.DateOf(origin))}, " +
                        $"with {string.Join(", ", recipe.KnownAhead)}{(withLabel ? "" : $" and no '{recipe.Label}'")}.");
        }
        return (Format(history.DateOf(origin)), [.. Build(history, recipe, [origin], withLabel)]);
    }

    /// <summary>The rows by column name, for a model asked row by row: a cell with nothing in it is left out.</summary>
    public static Dictionary<string, object>[] ByColumn(PanelRecipe recipe, IReadOnlyList<string[]> rows)
    {
        var columns = Columns(recipe);
        return [.. rows.Select(row => columns.Zip(row).Where(c => c.Second.Length > 0).ToDictionary(c => c.First, c => (object)c.Second))];
    }

    /// <summary>
    /// The regression's answers to <paramref name="rows"/>, in their order, as the forecasts of the series: each names its series and date, and
    /// its score and band are in the series' own unit.
    /// </summary>
    public static List<PredictionRow> ReadBack(PanelRecipe recipe, IReadOnlyList<string[]> rows, IReadOnlyList<PredictionRow> answers)
    {
        if (rows.Count != answers.Count)
            throw new InvalidOperationException($"{answers.Count} answers to {rows.Count} forecast rows.");
        var at = Columns(recipe).Select((name, i) => (name, i)).ToDictionary(c => c.name, c => c.i);
        return [.. rows.Zip(answers, (row, answer) =>
        {
            var level = double.Parse(row[at[LevelColumn]], CultureInfo.InvariantCulture);
            var scale = at.TryGetValue(ScaleColumn, out var s) ? double.Parse(row[s], CultureInfo.InvariantCulture) : 1;
            double? Back(double? written) => written is { } w ? ReadBack(recipe.Form, w, level, scale) : null;
            return answer with
            {
                Series = row[at[SeriesColumn]],
                Date = row[at[TargetColumn]],
                Score = Back(answer.Score),
                ScoreLowerBound = Back(answer.ScoreLowerBound),
                ScoreUpperBound = Back(answer.ScoreUpperBound),
            };
        })];
    }

    /// <summary>
    /// Rewrites <paramref name="predictionsPath"/> — a regression's answers to <paramref name="rows"/>, in their order — as the forecasts of the
    /// series (<see cref="ReadBack(PanelRecipe, IReadOnlyList{string[]}, IReadOnlyList{PredictionRow})"/>): series, date, forecast, and the band when there is one.
    /// </summary>
    public static void ReadBackForecasts(string predictionsPath, PanelRecipe recipe, IReadOnlyList<string[]> rows)
    {
        var answers = new List<PredictionRow>();
        bool banded;
        using (var reader = new StreamReader(predictionsPath))
        using (var csv = CsvReader.Create(reader, CsvDialect.Reader()))
        {
            csv.ReadHeader();
            var header = csv.Headers.ToArray();
            int At(string name) => Array.FindIndex(header, h => string.Equals(h, name, StringComparison.OrdinalIgnoreCase));
            var (score, lower, upper) = (At("Score"), At("ScoreLowerBound"), At("ScoreUpperBound"));
            if (score < 0)
                throw new InvalidOperationException($"The answers have no Score column ({string.Join(", ", header)}).");
            banded = lower >= 0 && upper >= 0;
            double? Cell(int at) => at >= 0 && double.TryParse(csv.GetString(at), NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : null;
            while (csv.Read())
                answers.Add(new PredictionRow { Score = Cell(score), ScoreLowerBound = Cell(lower), ScoreUpperBound = Cell(upper) });
        }
        var forecasts = ReadBack(recipe, rows, answers);

        using var writer = new StreamWriter(predictionsPath);
        using var output = CsvWriter.Create(writer, CsvDialect.Writer());
        string[] columns = banded ? [SeriesColumn, "date", "forecast", "lower", "upper"] : [SeriesColumn, "date", "forecast"];
        foreach (var column in columns)
            output.WriteField(column);
        output.EndRecord();
        foreach (var forecast in forecasts)
        {
            output.WriteField(forecast.Series!);
            output.WriteField(forecast.Date!);
            foreach (var value in banded ? new[] { forecast.Score, forecast.ScoreLowerBound, forecast.ScoreUpperBound } : [forecast.Score])
                output.WriteField(value is { } v ? Number(v) : "");
            output.EndRecord();
        }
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

    /// <summary>
    /// The sentence that says a table of daily rows is long enough to learn from the values of a year back, when the recipe does not say whether to
    /// (<see cref="PanelRecipe.LongSeason"/> null; 0 is an answer), or null.
    /// </summary>
    /// <param name="table">The table trained on.</param>
    /// <param name="recipe">The recipe.</param>
    /// <param name="lastOrigin">The step of the latest origin learned (<see cref="LastOriginLearned"/>).</param>
    public static string? LongSeasonNotice(Panel table, PanelRecipe recipe, int lastOrigin)
    {
        ArgumentNullException.ThrowIfNull(table);
        ArgumentNullException.ThrowIfNull(recipe);
        const int Year = 364;
        return recipe.LongSeason is null && recipe.Season == 7 && table.Unit == TimeSpan.FromDays(1) && lastOrigin >= Year + recipe.Season * PanelRecipe.ShortSeasons
            ? $"The table is long enough to read the values of a year back, and does not (panel.long_season: {Year}). Where the season of the year differs from series to series that can " +
              "lower the error a lot, most of all far ahead; elsewhere it can raise it. Train with it and compare the two (mloop evaluate <history.csv> --against), or set 0 to leave it at that."
            : null;
    }

    /// <summary>A date as the rows and the forecasts write it.</summary>
    public static string Format(DateTime date) => date.TimeOfDay == TimeSpan.Zero
        ? date.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture)
        : date.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture);

    private static string Number(double value) => value.ToString("R", CultureInfo.InvariantCulture);
}
