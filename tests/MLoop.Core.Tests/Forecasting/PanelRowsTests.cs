using System.Globalization;
using MLoop.Core.Forecasting;
using MLoop.Core.Prediction;

namespace MLoop.Core.Tests.Forecasting;

/// <summary>
/// <see cref="PanelRows"/> — a table of many series becomes one row a series, an origin and a step ahead, built from nothing after the origin.
/// </summary>
public sealed class PanelRowsTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "panel-rows-" + Guid.NewGuid().ToString("N"));

    public PanelRowsTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static readonly PanelRecipe Recipe = new(["shop"], "date", "sales", Horizon: 3, Season: 7, KnownAhead: ["promo"], Form: PanelLabelForm.Difference);

    // Two series of 60 days: a's value is its day, b's is 100 plus its day; a promotion on every tenth day.
    private string Table(int days = 60, Func<string, int, string>? value = null)
    {
        var path = Path.Combine(_dir, Guid.NewGuid().ToString("N") + ".csv");
        var lines = new List<string> { "date,shop,sales,promo,note" };
        for (var d = 0; d < days; d++)
            foreach (var shop in new[] { "a", "b" })
                lines.Add($"{new DateTime(2024, 1, 1).AddDays(d):yyyy-MM-dd},{shop},{value?.Invoke(shop, d) ?? ((shop == "a" ? 0 : 100) + d).ToString(CultureInfo.InvariantCulture)},{(d % 10 == 0 ? 1 : 0)},x");
        File.WriteAllLines(path, lines);
        return path;
    }

    private static Dictionary<string, string> Named(PanelRecipe recipe, string[] row) =>
        PanelRows.Columns(recipe).Zip(row).ToDictionary(p => p.First, p => p.Second);

    private static (string Origin, IReadOnlyList<string[]> Rows) Forecast(string path, PanelRecipe recipe) =>
        PanelRows.ForecastRows(PanelRows.Read(path, recipe), recipe);

    private static double D(string cell) => double.Parse(cell, CultureInfo.InvariantCulture);

    [Fact]
    public void EveryRowIsASeriesAnOriginAndAStep_AndItsLabelIsTheValueAtTheTargetLessTheLevel()
    {
        var panel = PanelRows.Read(Table(), Recipe);
        var rows = PanelRows.Build(panel, Recipe, [20], withLabel: true).Select(r => Named(Recipe, r)).ToList();

        Assert.Equal(2 * 3, rows.Count);
        var a2 = rows.Single(r => r["series"] == "a" && r["step"] == "2");
        Assert.Equal("2024-01-21", a2["origin"]);
        Assert.Equal("2024-01-23", a2["target"]);
        Assert.Equal(17, D(a2["level"]), 9);                 // days 14 to 20
        Assert.Equal(22 - 17, D(a2["label"]), 9);
        Assert.Equal(15 - 17, D(a2["same"]), 9);              // a week before the target
        Assert.Equal(20 - 17, D(a2["last"]), 9);
        Assert.Equal("0", a2["promo"]);                       // known ahead: read at the target (day 22)
        Assert.DoesNotContain("note", PanelRows.Columns(Recipe));
    }

    [Fact]
    public void NoFeatureReadsAValueAfterTheOrigin()
    {
        // Values after the origin are made huge: a feature that read one would show it.
        var panel = PanelRows.Read(Table(value: (_, d) => (d > 30 ? 1e9 : d).ToString(CultureInfo.InvariantCulture)), Recipe);
        foreach (var row in PanelRows.Build(panel, Recipe, [30], withLabel: false).Select(r => Named(Recipe, r)))
            foreach (var feature in new[] { "same", "same_1", "same_2", "last", "mean_short", "mean_long", "spread", "level" })
                Assert.True(row[feature] == "" || Math.Abs(D(row[feature])) < 1000, $"{feature} = {row[feature]}");
    }

    [Fact]
    public void AForecastRowHasTheSameFeaturesAsTheTrainingRowOfThatOrigin()
    {
        var path = Table();
        var panel = PanelRows.Read(path, Recipe);
        var trained = PanelRows.Build(panel, Recipe, [40], withLabel: true).ToList();

        // The history a forecast is made from ends at the origin, with the known-ahead cells of the days ahead.
        var history = File.ReadAllLines(path).Where((line, i) => i == 0 || DateTime.Parse(line[..10], CultureInfo.InvariantCulture) <= new DateTime(2024, 1, 1).AddDays(40)).ToList();
        for (var d = 41; d <= 43; d++)
            foreach (var shop in new[] { "a", "b" })
                history.Add($"{new DateTime(2024, 1, 1).AddDays(d):yyyy-MM-dd},{shop},,{(d % 10 == 0 ? 1 : 0)},x");
        var historyPath = Path.Combine(_dir, "history.csv");
        File.WriteAllLines(historyPath, history);
        var forecast = PanelRows.Build(PanelRows.Read(historyPath, Recipe), Recipe, [40], withLabel: false).ToList();

        Assert.Equal(trained.Select(r => r[..^1]), forecast.Select(r => r[..^1]));
        Assert.All(forecast, r => Assert.Equal("", r[^1]));
    }

    [Theory]
    [InlineData(PanelLabelForm.Scaled)]
    [InlineData(PanelLabelForm.Difference)]
    [InlineData(PanelLabelForm.Ratio)]
    public void ALabelReadsBackAsTheValue(PanelLabelForm form) =>
        Assert.Equal(42.5, PanelRows.ReadBack(form, PanelRows.Written(form, 42.5, 40, 8), 40, 8), 9);

    [Fact]
    public void Scaled_ASeriesAndTheSameSeriesAThousandTimesLarger_AreTheSameRows()
    {
        var recipe = Recipe with { Form = PanelLabelForm.Scaled };
        var panel = PanelRows.Read(Table(value: (shop, d) => ((shop == "a" ? 1 : 1000) * (3 + d % 7)).ToString(CultureInfo.InvariantCulture)), recipe);
        var rows = PanelRows.Build(panel, recipe, [30], withLabel: true).Select(r => Named(recipe, r)).ToList();

        foreach (var (a, b) in rows.Where(r => r["series"] == "a").Zip(rows.Where(r => r["series"] == "b")))
        {
            Assert.Equal(1000 * D(a["scale"]), D(b["scale"]), 6);
            foreach (var column in PanelRows.Features(recipe).Append(PanelRows.LabelColumn))
                Assert.Equal(D(a[column]), D(b[column]), 9);
        }
    }

    // Until its first value other than zero a series has no size, and a label against it would be in the series' own unit among labels that are
    // shares of a size: 1,000 beside 0.1. Such an origin is not learned from, and a forecast made there is the level, zero.
    [Fact]
    public void Scaled_ASeriesOfNothingButZerosSoFar_IsNotLearnedFrom_AndIsForecastAsZero()
    {
        var recipe = Recipe with { Form = PanelLabelForm.Scaled };
        var panel = PanelRows.Read(Table(value: (shop, d) => shop == "a" && d <= 30 ? "0" : "5"), recipe);

        Assert.DoesNotContain(PanelRows.Build(panel, recipe, [30], withLabel: true), r => Named(recipe, r)["series"] == "a");
        Assert.Contains(PanelRows.Build(panel, recipe, [31], withLabel: true), r => Named(recipe, r)["series"] == "a");

        var made = PanelRows.Build(panel, recipe, [30], withLabel: false).Where(r => Named(recipe, r)["series"] == "a").ToList();
        Assert.All(PanelRows.Features(recipe).Skip(1).Take(7), f => Assert.Equal(0, D(Named(recipe, made[0])[f])));
        Assert.Equal(0, PanelRows.ReadBack(recipe, made, [.. made.Select(_ => new PredictionRow { Score = 0.5 })])[0].Score);
    }

    // A series that stopped for its last 13 seasons, and is about to start again, keeps a share of the size it had.
    [Fact]
    public void Scaled_TheSizeIsNoSmallerThanAShareOfTheWholeHistoryUpToTheOrigin()
    {
        var recipe = Recipe with { Form = PanelLabelForm.Scaled };
        var panel = PanelRows.Read(Table(days: 220, value: (_, d) => d < 100 || d > 200 ? "80" : "0"), recipe);
        double Size(int origin) => D(Named(recipe, PanelRows.Build(panel, recipe, [origin], withLabel: false).First())["scale"]);

        Assert.Equal(80, Size(99), 9);
        Assert.Equal(0.25 * 80 * 100 / 200, Size(199), 9);        // the values after the origin are not read
    }

    [Fact]
    public void Scaled_ForecastsAreReadBackInTheSeriesOwnUnit()
    {
        var recipe = Recipe with { Form = PanelLabelForm.Scaled };
        var history = Table(days: 63, value: (shop, d) => d >= 60 ? "" : shop == "a" ? "4" : "4000");
        var answers = Path.Combine(_dir, "answers.csv");
        var (_, made) = Forecast(history, recipe);
        File.WriteAllLines(answers, ["Score,ScoreLowerBound,ScoreUpperBound", .. Enumerable.Repeat("0.5,-0.25,1", 6)]);

        PanelRows.ReadBackForecasts(answers, recipe, made);

        var read = File.ReadAllLines(answers);
        Assert.Equal("a,2024-03-01,6,3,8", read[1]);
        Assert.Equal("b,2024-03-01,6000,3000,8000", read[4]);
    }

    [Fact]
    public void ARatioToALevelOfZeroIsRefused_NamingTheSeriesAndTheOtherForm()
    {
        var panel = PanelRows.Read(Table(value: (shop, d) => shop == "a" ? "0" : "5"), Recipe with { Form = PanelLabelForm.Ratio });

        var refused = Assert.Throws<InvalidOperationException>(() => PanelRows.Build(panel, Recipe with { Form = PanelLabelForm.Ratio }, [20], true).ToList());
        Assert.Contains("'a'", refused.Message, StringComparison.Ordinal);
        Assert.Contains("scaled", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TrainingOriginsLeaveTheWholeHorizonWithValues_ASeasonApart()
    {
        var panel = PanelRows.Read(Table(), Recipe);
        var origins = PanelRows.TrainingOrigins(panel, Recipe);

        Assert.Equal(59 - 3, origins[^1]);
        Assert.All(origins.Zip(origins.Skip(1)), p => Assert.Equal(7, p.Second - p.First));
        Assert.True(origins[0] >= 6);
    }

    [Fact]
    public void ADateTwiceInOneSeries_IsRefused()
    {
        var path = Table(days: 10);
        File.AppendAllLines(path, ["2024-01-03,a,5,0,x"]);

        var refused = Assert.Throws<InvalidOperationException>(() => PanelRows.Read(path, Recipe));
        Assert.Contains("twice", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AForecastIsMadeAtTheLastDateWithAValue_AndItsAnswersAreReadBackAsTheSeriesValues()
    {
        // The last three days have no sales yet: the origin is the day before them, and the promotion of those days is read.
        var path = Table(days: 40, value: (shop, d) => d >= 37 ? "" : ((shop == "a" ? 0 : 100) + d).ToString(CultureInfo.InvariantCulture));

        var (origin, made) = Forecast(path, Recipe);

        Assert.Equal(("2024-02-06", 2 * 3), (origin, made.Count));
        var rows = Path.Combine(_dir, "rows.csv");
        PanelRows.Write(rows, Recipe, made);
        var written = File.ReadAllLines(rows);
        // The same columns as the training rows, the label left empty.
        Assert.Equal(PanelRows.Columns(Recipe), written[0].Split(','));
        Assert.All(written.Skip(1), l => Assert.EndsWith(",", l, StringComparison.Ordinal));

        // A regression's answers, in the rows' order: each 1 above the level it was written against.
        var answers = Path.Combine(_dir, "answers.csv");
        File.WriteAllLines(answers, ["Score,ScoreLowerBound,ScoreUpperBound", .. Enumerable.Repeat("1,0,2", made.Count)]);
        PanelRows.ReadBackForecasts(answers, Recipe, made);

        var read = File.ReadAllLines(answers);
        Assert.Equal("series,date,forecast,lower,upper", read[0]);
        var levels = written.Skip(1).Select(l => D(l.Split(',')[3])).ToArray();
        Assert.All(read.Skip(1).Select((l, i) => (Cells: l.Split(','), Level: levels[i])), r =>
        {
            Assert.Equal((r.Level + 1, r.Level, r.Level + 2), (D(r.Cells[2]), D(r.Cells[3]), D(r.Cells[4])));
        });
        Assert.Equal(["2024-02-07", "2024-02-08", "2024-02-09"], read.Skip(1).Where(l => l.StartsWith("a,", StringComparison.Ordinal)).Select(l => l.Split(',')[1]));
    }

    [Fact]
    public void AHistoryWithNoValueAtAll_IsRefused()
    {
        var path = Table(days: 10, value: (_, _) => "");
        Assert.Throws<InvalidOperationException>(() => Forecast(path, Recipe));
    }

    [Fact]
    public void AForecastWithoutTheKnownAheadCellsOfItsDates_IsRefused_NamingTheSeriesTheDateAndTheColumn()
    {
        // The history ends with the last value: no rows of the dates forecast, so their promotion is not known.
        var refused = Assert.Throws<InvalidOperationException>(() => Forecast(Table(days: 40), Recipe));

        Assert.Contains("'a'", refused.Message, StringComparison.Ordinal);
        Assert.Contains("2024-02-10", refused.Message, StringComparison.Ordinal);
        Assert.Contains("promo", refused.Message, StringComparison.Ordinal);

        // Without columns known ahead, the dates forecast need no rows.
        var (_, made) = Forecast(Table(days: 40), Recipe with { KnownAhead = [] });
        Assert.Equal(2 * 3, made.Count);
    }

    [Fact]
    public void ASeriesWithNoValueOnTheDayTheForecastStartsFrom_IsRefused_NamingIt()
    {
        // b's last three values are missing: its forecast would start from an older day than a's.
        var path = Table(days: 40, value: (shop, d) => shop == "b" && d >= 34 && d < 37 || d >= 37 ? "" : d.ToString(CultureInfo.InvariantCulture));

        var refused = Assert.Throws<InvalidOperationException>(() => Forecast(path, Recipe));

        Assert.Contains("'b'", refused.Message, StringComparison.Ordinal);
        Assert.Contains("2024-02-06", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void RowsByName_AreReadAsTheSameHistoryInAFile()
    {
        var path = Table(days: 40, value: (shop, d) => d >= 37 ? "" : ((shop == "a" ? 0 : 100) + d).ToString(CultureInfo.InvariantCulture));
        var lines = File.ReadAllLines(path).Select(l => l.Split(',')).ToList();
        // As a request carries them: numbers as numbers, a date to forecast with no value named, columns in any case.
        var rows = lines.Skip(1).Select(cells =>
        {
            var row = new Dictionary<string, object> { ["Date"] = cells[0], ["shop"] = cells[1], ["promo"] = D(cells[3]) };
            if (cells[2].Length > 0)
                row["sales"] = D(cells[2]);
            return row;
        }).ToList();

        var sent = PanelRows.ForecastRows(PanelRows.FromRows(rows, Recipe), Recipe);

        var read = Forecast(path, Recipe);
        Assert.Equal(read.Origin, sent.Origin);
        Assert.Equal(read.Rows, sent.Rows);
    }

    [Fact]
    public void ARowThatNamesNoSeriesOrNoDate_IsRefused_NamingTheRowAndTheColumn()
    {
        var good = new Dictionary<string, object> { ["date"] = "2024-01-01", ["shop"] = "a", ["sales"] = 1.0 };

        Assert.Equal("Row 2 has no 'shop'.", Assert.Throws<InvalidOperationException>(() =>
            PanelRows.FromRows([good, new() { ["date"] = "2024-01-02" }], Recipe)).Message);
        Assert.Equal("Row 1 has no 'date'.", Assert.Throws<InvalidOperationException>(() =>
            PanelRows.FromRows([new() { ["shop"] = "a" }], Recipe)).Message);
    }

    [Fact]
    public void DatesTooManyStepsApart_AreRefused()
    {
        // A tick apart, and seven thousand years later: more steps than can be counted.
        static Dictionary<string, object> Row(string date) => new() { ["date"] = date, ["shop"] = "a", ["sales"] = 1.0 };

        var refused = Assert.Throws<InvalidOperationException>(() =>
            PanelRows.FromRows([Row("2024-01-01T00:00:00.0000000"), Row("2024-01-01T00:00:00.0000001"), Row("9999-12-31")], Recipe));
        Assert.Contains("span more than 20,000,000 steps", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ACp949Table_IsReadByItsKoreanNames()
    {
        System.Text.Encoding.RegisterProvider(System.Text.CodePagesEncodingProvider.Instance);
        var path = Path.Combine(_dir, "korean.csv");
        File.WriteAllText(path, "날짜,매장,매출\n" + string.Concat(Enumerable.Range(0, 40).Select(d => $"{new DateTime(2024, 1, 1).AddDays(d):yyyy-MM-dd},강남점,{d}\n")),
            System.Text.Encoding.GetEncoding(949));

        var panel = PanelRows.Read(path, new PanelRecipe(["매장"], "날짜", "매출", Horizon: 3));

        Assert.Equal(["강남점"], panel.Names);
        Assert.Equal(39, panel.LastStep);
    }

    private static PanelRows.Panel OneSeries(int count, TimeSpan unit, PanelRecipe recipe) => PanelRows.FromRows([.. Enumerable.Range(0, count).Select(i =>
        new Dictionary<string, object> { ["date"] = (new DateTime(2020, 1, 1) + unit * i).ToString("yyyy-MM-dd HH:mm", System.Globalization.CultureInfo.InvariantCulture), ["shop"] = "a", ["sales"] = 100.0 + i })], recipe);

    [Fact]
    public void ALongerSeason_IsReadAtOrBeforeTheOrigin()
    {
        var recipe = new PanelRecipe(["shop"], "date", "sales", Horizon: 10, Season: 2, Form: PanelLabelForm.Difference, LongSeason: 8);
        var panel = OneSeries(40, TimeSpan.FromDays(1), recipe);
        var columns = PanelRows.Columns(recipe).ToList();
        string Cell(string[] row, string column) => row[columns.IndexOf(column)];

        // Values are 100 + the day; the level at day 20 is 119.5. Eight steps ahead the season before is the origin itself, nine ahead it is a season further back.
        var rows = PanelRows.Build(panel, recipe, [20], withLabel: true).ToList();
        Assert.Equal((0.5, -7.5), (Number(Cell(rows[7], "same_long")), Number(Cell(rows[7], "same_long_1"))));
        Assert.Equal(-6.5, Number(Cell(rows[8], "same_long")));

        // Six days in the value of two longer seasons back is from before the table: an empty cell.
        var early = PanelRows.Build(panel, recipe, [6], withLabel: true).ToList();
        Assert.Equal("", Cell(early[0], "same_long_1"));
        Assert.DoesNotContain("same_long", PanelRows.Columns(recipe with { LongSeason = 0 }));

        // A forecast from a history with no whole longer season behind it is refused, with the day it has to start on.
        var refusal = Assert.Throws<InvalidOperationException>(() => PanelRows.ForecastRows(OneSeries(5, TimeSpan.FromDays(1), recipe), recipe));
        Assert.Contains("give the history from 2019-12-29 on", refusal.Message, StringComparison.Ordinal);
        Assert.Equal(10, PanelRows.ForecastRows(OneSeries(8, TimeSpan.FromDays(1), recipe), recipe).Rows.Count);

        static double Number(string cell) => double.Parse(cell, System.Globalization.CultureInfo.InvariantCulture);
    }


    [Theory]
    [InlineData(420, null, 7, 1, true)]
    [InlineData(420, 0, 7, 1, false)]      // answered: none
    [InlineData(420, 364, 7, 1, false)]    // asked for already
    [InlineData(380, null, 7, 1, false)]   // hardly a row has a value of a year back
    [InlineData(420, null, 4, 1, false)]   // no week
    [InlineData(420, null, 7, 7, false)]   // no days
    public void ATableOfDaysOverAYearLong_IsSaidToBeLongEnoughForTheYear(int steps, int? longSeason, int season, int days, bool said)
    {
        var path = Path.GetTempFileName();
        try
        {
            File.WriteAllLines(path, Enumerable.Range(0, steps).Select(i => $"{new DateTime(2023, 1, 2).AddDays(i * days):yyyy-MM-dd},a,{i % 7 + 1}").Prepend("date,shop,sales"));
            var recipe = new PanelRecipe(["shop"], "date", "sales", Horizon: 7, Season: season, LongSeason: longSeason);
            var table = PanelRows.Read(path, recipe);
            Assert.Equal(said, PanelRows.LongSeasonNotice(table, recipe, PanelRows.TrainingOrigins(table, recipe)[^1]) is not null);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(false, 0.2, 49)]     // the latest 20 of 100 rows are tested on, from origin 56: the one before them is the last learned
    [InlineData(true, 0.2, 63)]      // fitted again on every row
    [InlineData(false, 0.0, 63)]     // nothing held out
    public void TheLastOriginLearned_IsBeforeThePeriodTested_UnlessTheModelIsFittedAgain(bool refit, double testFraction, int expected)
    {
        var recipe = new PanelRecipe(["shop"], "date", "sales", Horizon: 7, Refit: refit);
        int[] origins = [.. Enumerable.Range(0, 10).SelectMany(i => Enumerable.Repeat(i * 7, 10))];
        Assert.Equal(expected, PanelRows.LastOriginLearned(recipe, origins, testFraction));
    }
}
