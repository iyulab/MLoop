using DataLens.Models;
using MLoop.Ops.Display;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// Handles display/presentation logic for info command output.
/// Extracted from InfoCommand following the TrainPresenter pattern.
/// </summary>
internal static class InfoPresenter
{
    public static void DisplayFileInfo(string fileName, long fileSize, int lineCount, DateTime lastModified)
    {
        AnsiConsole.Write(new Rule("[yellow]File Information[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var table = new Table().Border(TableBorder.Rounded);
        table.AddColumn("Property");
        table.AddColumn("Value");

        table.AddRow("File Size", FormatFileSize(fileSize));
        table.AddRow("Rows (excluding header)", lineCount.ToString("N0"));
        table.AddRow("Last Modified", TimestampDisplay.Local(lastModified));

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();
    }

    public static void DisplayColumnInfo(
        string[] columns,
        Func<string, int, string> inferDisplayType,
        Func<string, string, string> getColumnPurpose,
        Dictionary<string, string>? columnOverrides = null)
    {
        AnsiConsole.Write(new Rule("[yellow]Column Information[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var table = new Table().Border(TableBorder.Rounded);
        table.AddColumn("#");
        table.AddColumn("Column Name");
        table.AddColumn("Data Type");
        table.AddColumn("Purpose");

        for (int i = 0; i < columns.Length; i++)
        {
            var dataType = inferDisplayType(columns[i], i);
            var purpose = getColumnPurpose(columns[i], dataType);
            var displayDataType = dataType;
            var displayPurpose = ColorizePurpose(purpose);

            // Show override indicator if column has a type override
            if (columnOverrides != null &&
                columnOverrides.TryGetValue(columns[i], out var overrideType))
            {
                displayDataType = $"[yellow]{Markup.Escape(overrideType)}[/] [grey](override)[/]";
                if (overrideType.Equals("ignore", StringComparison.OrdinalIgnoreCase))
                    displayPurpose = "[grey]Excluded[/]";
            }

            table.AddRow((i + 1).ToString(), Markup.Escape(columns[i]), displayDataType, displayPurpose);
        }

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();
    }

    /// <summary>
    /// Applies the display-only color for a plain purpose value from
    /// <see cref="InfoCommand.GetColumnPurpose"/> (e.g. "Numeric Feature" -> "[cyan]Numeric Feature[/]").
    /// </summary>
    private static string ColorizePurpose(string purpose) => purpose switch
    {
        "Label" => $"[green]{purpose}[/]",
        "Ignored" => $"[grey]{purpose}[/]",
        "Text Feature" => $"[blue]{purpose}[/]",
        "Categorical Feature" => $"[yellow]{purpose}[/]",
        "Numeric Feature" => $"[cyan]{purpose}[/]",
        _ => $"[grey]{purpose}[/]"
    };

    /// <summary>
    /// Displays the enhanced statistics table with DataLens profile data merged in.
    /// Falls back to basic 4-column table when profile is null.
    /// </summary>
    public static void DisplayDataStatistics(
        string[] columns,
        Dictionary<string, (long MissingCount, int UniqueCount)> columnStats,
        int lineCount,
        ProfileReport? profile,
        int? countStopsAfter = null)
    {
        AnsiConsole.Write(new Rule("[yellow]Data Statistics[/]").LeftJustified());
        AnsiConsole.WriteLine();

        // Build a lookup from profile column name to ColumnProfile
        var profileLookup = new Dictionary<string, ColumnProfile>();
        if (profile?.Columns != null)
        {
            foreach (var col in profile.Columns)
            {
                profileLookup[col.Name] = col;
            }
        }

        bool hasEnhanced = profileLookup.Count > 0;

        var table = new Table().Border(TableBorder.Rounded);
        table.AddColumn("Column");
        table.AddColumn(new TableColumn("Missing").RightAligned());
        table.AddColumn(new TableColumn("Missing %").RightAligned());
        table.AddColumn(new TableColumn(countStopsAfter is null ? "Unique (sample)" : "Unique").RightAligned());

        if (hasEnhanced)
        {
            table.AddColumn(new TableColumn("Type").Centered());
            table.AddColumn(new TableColumn("Mean").RightAligned());
            table.AddColumn(new TableColumn("StdDev").RightAligned());
            table.AddColumn(new TableColumn("Min").RightAligned());
            table.AddColumn(new TableColumn("Max").RightAligned());
        }

        for (int i = 0; i < columns.Length; i++)
        {
            var colName = columns[i];
            if (!columnStats.TryGetValue(colName, out var stats)) continue;
            var shownName = Markup.Escape(colName);   // a table cell is markup; the data's column name is text

            var missingPct = lineCount > 0 ? (stats.MissingCount / (double)lineCount) * 100 : 0;
            var uniqueStr = stats.UniqueCount == 0 ? "N/A"
                : countStopsAfter is not { } stop ? $"~{stats.UniqueCount}"
                : stats.UniqueCount > stop ? $">{stop}" : $"{stats.UniqueCount}";

            if (hasEnhanced && profileLookup.TryGetValue(colName, out var summary))
            {
                var typeStr = summary.DataType.ToLowerInvariant() switch
                {
                    "numeric" or "float" or "integer" => "[cyan]Num[/]",
                    "boolean" => "[green]Bool[/]",
                    "categorical" => "[yellow]Cat[/]",
                    "text" or "string" => "[blue]Text[/]",
                    _ => $"[grey]{summary.DataType}[/]"
                };

                bool isNumeric = summary.Mean.HasValue;
                table.AddRow(
                    shownName,
                    stats.MissingCount.ToString("N0"),
                    $"{missingPct:F2}%",
                    uniqueStr,
                    typeStr,
                    isNumeric ? summary.Mean!.Value.ToString("F4") : "[grey]-[/]",
                    isNumeric ? (summary.StdDev?.ToString("F4") ?? "[grey]-[/]") : "[grey]-[/]",
                    isNumeric ? (summary.Min?.ToString("F4") ?? "[grey]-[/]") : "[grey]-[/]",
                    isNumeric ? (summary.Max?.ToString("F4") ?? "[grey]-[/]") : "[grey]-[/]");
            }
            else if (hasEnhanced)
            {
                table.AddRow(
                    shownName,
                    stats.MissingCount.ToString("N0"),
                    $"{missingPct:F2}%",
                    uniqueStr,
                    "[grey]-[/]", "[grey]-[/]", "[grey]-[/]", "[grey]-[/]", "[grey]-[/]");
            }
            else
            {
                table.AddRow(
                    shownName,
                    stats.MissingCount.ToString("N0"),
                    $"{missingPct:F2}%",
                    uniqueStr);
            }
        }

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();
    }

    /// <summary>
    /// Whether a label reads as a quantity rather than a list of classes: more than 20 distinct values, every one of them a number. The
    /// one rule the table below and the JSON answer by — a quantity is described by its statistics, never listed value by value.
    /// </summary>
    public static bool IsContinuousLabel(IReadOnlyDictionary<string, int> labelDistribution)
    {
        var distinct = labelDistribution.Keys.Where(k => k != "(empty)").ToList();
        return distinct.Count > 20 && distinct.All(k => double.TryParse(k,
            System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out _));
    }

    /// <summary>The statistics of a continuous label, from its value counts (the empty label is not a value).</summary>
    public static LabelStatistics StatisticsOf(IReadOnlyDictionary<string, int> labelDistribution)
    {
        var counted = labelDistribution.Where(p => p.Key != "(empty)").ToList();
        var values = counted
            .SelectMany(p => Enumerable.Repeat(
                double.Parse(p.Key, System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture), p.Value))
            .OrderBy(v => v)
            .ToList();
        var mean = values.Average();
        // The sample standard deviation (n - 1), as the StdDev column of the same report says it — dividing by n made one
        // column's two figures differ in the third digit.
        var stdDev = values.Count > 1 ? Math.Sqrt(values.Sum(v => (v - mean) * (v - mean)) / (values.Count - 1)) : 0.0;
        var median = values.Count % 2 == 0
            ? (values[values.Count / 2 - 1] + values[values.Count / 2]) / 2.0
            : values[values.Count / 2];
        return new LabelStatistics(values.Count, counted.Count, values.First(), values.Last(), mean, median, stdDev);
    }

    public static void DisplayLabelDistribution(
        Dictionary<string, int> labelDistribution,
        int lineCount)
    {
        if (labelDistribution.Count == 0) return;

        var nonEmptyClasses = labelDistribution
            .Where(p => p.Key != "(empty)").ToList();

        if (IsContinuousLabel(labelDistribution))
        {
            DisplayRegressionLabelStats(labelDistribution, nonEmptyClasses);
        }
        else
        {
            DisplayClassificationLabelDist(labelDistribution, lineCount);
        }
    }

    public static void DisplayCorrelation(CorrelationReport report)
    {
        AnsiConsole.Write(new Rule("[yellow]Correlation Analysis[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var colNames = report.ColumnNames;
        int n = colNames.Count;

        if (n <= 6 && report.Matrix != null)
        {
            // Full matrix display
            var table = new Table().Border(TableBorder.Rounded);
            table.AddColumn("");
            for (int i = 0; i < n; i++)
                table.AddColumn(new TableColumn(Truncate(colNames[i], 12)).RightAligned());

            for (int i = 0; i < n; i++)
            {
                var cells = new string[n + 1];
                cells[0] = Truncate(colNames[i], 12);
                for (int j = 0; j < n; j++)
                {
                    var r = report.Matrix[i, j];
                    cells[j + 1] = ColorCorrelation(r);
                }
                table.AddRow(cells);
            }

            AnsiConsole.Write(table);
        }
        else if (report.HighCorrelationPairs.Count > 0)
        {
            // Show high-correlation pairs only
            var table = new Table().Border(TableBorder.Rounded);
            table.AddColumn("Column 1");
            table.AddColumn("Column 2");
            table.AddColumn(new TableColumn("Pearson r").RightAligned());

            foreach (var pair in report.HighCorrelationPairs.OrderByDescending(p => p.AbsValue))
            {
                table.AddRow(Markup.Escape(pair.Column1), Markup.Escape(pair.Column2), ColorCorrelation(pair.Value));
            }

            AnsiConsole.Write(table);
        }
        else
        {
            AnsiConsole.MarkupLine("[grey]No high correlations found among numeric columns.[/]");
        }

        AnsiConsole.WriteLine();
    }

    /// <summary>
    /// The feature ranking of <c>--analyze</c>: the same target-aware ranking <c>mloop analyze importance</c> shows
    /// (<see cref="AnalyzeJson.RankImportance"/>, the label never among its own features), with the method in the header.
    /// It used to print DataLens's structural ranking — variance and collinearity, blind to the label — under the plain
    /// heading «Feature Importance»: on a table where one column drove the label and another was noise, the noise column
    /// came first, the driver last, and the label itself was listed as a feature.
    /// </summary>
    public static void DisplayFeatureImportance(FeatureReport features, string? label, IReadOnlyList<string>? fileColumns)
    {
        AnsiConsole.Write(new Rule("[yellow]Feature Importance[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var importance = features.Importance;
        var (method, ranked) = AnalyzeJson.RankImportance(features, label);
        if (method == null || ranked.Count == 0)
        {
            AnsiConsole.MarkupLine("[grey]No feature importance scores available.[/]");
            AnsiConsole.WriteLine();
            return;
        }

        double maxScore = ranked.Max(x => x.Score);
        if (maxScore <= 0) maxScore = 1;

        var table = new Table().Border(TableBorder.Rounded);
        table.AddColumn("Feature");
        table.AddColumn(new TableColumn($"Importance ({method})").RightAligned());
        table.AddColumn("Bar");

        foreach (var item in ranked)
        {
            int barLen = (int)Math.Round((item.Score / maxScore) * 25);
            var bar = new string('#', Math.Max(0, barLen));
            var color = item.Score >= maxScore * 0.7 ? "green" :
                       item.Score >= maxScore * 0.4 ? "yellow" : "grey";
            table.AddRow(Markup.Escape(item.Feature), item.Score.ToString("F4"), $"[{color}]{bar}[/]");
        }

        AnsiConsole.Write(table);

        if (method == "structural")
            AnsiConsole.MarkupLine("[grey]These scores come from the columns' variance and collinearity, not from the label — they do not say which column predicts it.[/]");
        var (categoricalMethod, categorical) = AnalyzeJson.RankCategorical(features, label, method);
        ImportanceTables.WriteCategorical(categoricalMethod, categorical);
        var notRanked = AnalyzeJson.NotRanked(fileColumns, label, [.. ranked, .. categorical]);
        if (notRanked.Count > 0)
            AnsiConsole.MarkupLine($"[grey]{Markup.Escape(AnalyzeJson.NotRankedNote(notRanked, method, categorical.Count > 0))}[/]");

        // Diagnostic notes
        if (importance != null)
        {
            if (importance.LowVarianceCount > 0)
                AnsiConsole.MarkupLine($"[yellow]Note:[/] {importance.LowVarianceCount} feature(s) have low variance.");
            if (importance.HighCorrPairsCount > 0)
                AnsiConsole.MarkupLine($"[yellow]Note:[/] {importance.HighCorrPairsCount} highly correlated feature pair(s) detected.");
            if (importance.ConditionNumber > 1000)
                AnsiConsole.MarkupLine($"[yellow]Note:[/] High condition number ({importance.ConditionNumber:F0}) -- possible multicollinearity.");
        }

        AnsiConsole.WriteLine();
    }

    public static void DisplayDistributions(DistributionReport report)
    {
        AnsiConsole.Write(new Rule("[yellow]Distribution Analysis[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var distColumns = Math.Min(report.Columns.Count, 10);
        for (int c = 0; c < distColumns; c++)
        {
            var dist = report.Columns[c];
            DisplayDistribution(dist);
        }

        if (report.Columns.Count > 10)
        {
            AnsiConsole.MarkupLine($"[grey]  ... and {report.Columns.Count - 10} more numeric columns (showing top 10)[/]");
        }
        AnsiConsole.WriteLine();
    }

    private static void DisplayDistribution(ColumnDistribution dist)
    {
        var normalStr = dist.IsNormal
            ? "[green]Normal[/]"
            : "[yellow]Non-normal[/]";

        var table = new Table().Border(TableBorder.Simple).HideHeaders();
        table.AddColumn("Test");
        table.AddColumn(new TableColumn("Statistic").RightAligned());
        table.AddColumn(new TableColumn("p-value").RightAligned());

        table.AddRow("Shapiro-Wilk", dist.SwStatistic.ToString("F4"), FormatPValue(dist.SwPValue));
        table.AddRow("Jarque-Bera", dist.JbStatistic.ToString("F4"), FormatPValue(dist.JbPValue));
        table.AddRow("Anderson-Darling", dist.AdStatistic.ToString("F4"), FormatPValue(dist.AdPValue));

        AnsiConsole.MarkupLine($"  [cyan]{Markup.Escape(dist.Name)}[/]: {normalStr} (n={dist.SampleSize})");
        AnsiConsole.Write(table);
    }

    public static void DisplayOutlierSummary(OutlierReport report)
    {
        AnsiConsole.Write(new Rule("[yellow]Outlier Detection[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var pct = report.OutlierPercentage;
        var color = pct > 10 ? "red" : pct > 5 ? "yellow" : "green";

        AnsiConsole.MarkupLine($"  Outliers detected: [{color}]{report.OutlierCount}[/] / {report.TotalRows} ([{color}]{pct:F2}%[/])");

        if (report.IsolationForest != null)
        {
            AnsiConsole.MarkupLine($"  Isolation Forest threshold: {report.IsolationForest.Threshold:F4}");
        }

        if (pct > 10)
        {
            AnsiConsole.MarkupLine("[yellow]  Note:[/] High outlier rate. Consider investigating data quality.");
        }

        AnsiConsole.WriteLine();
    }

    public static void DisplayDescriptiveStatistics(DescriptiveReport report)
    {
        if (report.Columns.Count == 0) return;

        AnsiConsole.Write(new Rule("[yellow]Descriptive Statistics[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var table = new Table().Border(TableBorder.Rounded);
        table.AddColumn("Column");
        table.AddColumn(new TableColumn("Median").RightAligned());
        table.AddColumn(new TableColumn("Q1").RightAligned());
        table.AddColumn(new TableColumn("Q3").RightAligned());
        table.AddColumn(new TableColumn("IQR").RightAligned());
        table.AddColumn(new TableColumn("Skewness").RightAligned());
        table.AddColumn(new TableColumn("Kurtosis").RightAligned());

        foreach (var col in report.Columns)
        {
            table.AddRow(
                col.Name,
                col.Median.ToString("F4"),
                col.Q1.ToString("F4"),
                col.Q3.ToString("F4"),
                col.Iqr.ToString("F4"),
                FormatSkewness(col.Skewness),
                col.Kurtosis.HasValue ? col.Kurtosis.Value.ToString("F2") : "[grey]-[/]");
        }

        AnsiConsole.Write(table);

        // Highlight highly skewed columns
        var skewed = report.Columns
            .Where(c => c.Skewness.HasValue && Math.Abs(c.Skewness.Value) > 1)
            .ToList();
        if (skewed.Count > 0)
        {
            var names = string.Join(", ", skewed.Select(c => c.Name));
            AnsiConsole.MarkupLineInterpolated($"[yellow]Note:[/] {skewed.Count} column(s) are highly skewed: {names}");
            AnsiConsole.MarkupLine("[grey]  Consider log-transform or normalization before training.[/]");
        }

        AnsiConsole.WriteLine();
    }

    #region Private Helpers

    private static string FormatSkewness(double? skewness)
    {
        if (!skewness.HasValue) return "[grey]-[/]";
        var v = skewness.Value;
        var color = Math.Abs(v) > 1 ? "red" : Math.Abs(v) > 0.5 ? "yellow" : "green";
        return $"[{color}]{v:F2}[/]";
    }

    private static void DisplayRegressionLabelStats(
        Dictionary<string, int> labelDistribution,
        List<KeyValuePair<string, int>> nonEmptyClasses)
    {
        AnsiConsole.Write(new Rule("[yellow]Label Statistics (Regression)[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var stats = StatisticsOf(labelDistribution);

        var table = new Table().Border(TableBorder.Rounded);
        table.AddColumn("Statistic");
        table.AddColumn("Value");

        table.AddRow("Count", stats.Count.ToString("N0"));
        table.AddRow("Unique Values", stats.UniqueValues.ToString("N0"));
        table.AddRow("Min", stats.Min.ToString("F4"));
        table.AddRow("Max", stats.Max.ToString("F4"));
        table.AddRow("Mean", stats.Mean.ToString("F4"));
        table.AddRow("Median", stats.Median.ToString("F4"));
        table.AddRow("Std Dev", stats.StdDev.ToString("F4"));

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();

        if (labelDistribution.ContainsKey("(empty)"))
        {
            var emptyCount = labelDistribution["(empty)"];
            AnsiConsole.MarkupLine($"[yellow]Warning:[/] {emptyCount} rows have empty label values. These will be dropped during training.");
            AnsiConsole.WriteLine();
        }

        AnsiConsole.MarkupLine("[green]Info:[/] Continuous label detected -- suitable for [blue]regression[/] task.");
        AnsiConsole.MarkupLine("[grey]  Tip: [blue]mloop init . --task regression[/][/]");
        AnsiConsole.WriteLine();
    }

    private static void DisplayClassificationLabelDist(
        Dictionary<string, int> labelDistribution,
        int lineCount)
    {
        AnsiConsole.Write(new Rule("[yellow]Label Distribution[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var table = new Table().Border(TableBorder.Rounded);
        table.AddColumn("Class");
        table.AddColumn("Count");
        table.AddColumn("Percentage");

        foreach (var pair in labelDistribution.OrderByDescending(p => p.Value))
        {
            var percent = lineCount > 0 ? (pair.Value / (double)lineCount) * 100 : 0;
            table.AddRow(Markup.Escape(pair.Key), pair.Value.ToString("N0"), $"{percent:F2}%");
        }

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();

        // Imbalance warning for classification (binary and multiclass)
        var realClasses = labelDistribution.Where(p => p.Key != "(empty)")
            .OrderByDescending(p => p.Value).ToList();
        if (realClasses.Count >= 2)
        {
            var ratio = (double)realClasses[0].Value / realClasses[^1].Value;
            if (ratio > 10)
            {
                AnsiConsole.MarkupLine($"[yellow]Warning:[/] Severe class imbalance detected (ratio {ratio:F1}:1). Consider using [blue]--balance auto[/] during training.");
            }
            else if (ratio > 3)
            {
                AnsiConsole.MarkupLine($"[yellow]Warning:[/] Class imbalance detected (ratio {ratio:F1}:1). Consider using [blue]--balance auto[/] during training.");
            }

            // Multiclass: warn about rare classes (< 10 samples)
            if (realClasses.Count > 2)
            {
                var rareClasses = realClasses.Where(c => c.Value < 10).ToList();
                if (rareClasses.Count > 0)
                {
                    var names = string.Join(", ", rareClasses.Select(c => c.Key));
                    AnsiConsole.MarkupLineInterpolated($"[yellow]Warning:[/] {rareClasses.Count} class(es) have fewer than 10 samples: {names}");
                }
            }
            AnsiConsole.WriteLine();
        }

        if (labelDistribution.ContainsKey("(empty)"))
        {
            var emptyCount = labelDistribution["(empty)"];
            AnsiConsole.MarkupLine($"[yellow]Warning:[/] {emptyCount} rows have empty label values. These will be dropped during training.");
            AnsiConsole.MarkupLine("[grey]  Tip: Clean data with [blue]mloop train --drop-missing-labels[/] (default for classification)[/]");
            AnsiConsole.WriteLine();
        }
    }

    private static string ColorCorrelation(double r)
    {
        var abs = Math.Abs(r);
        var color = abs >= 0.8 ? "red" :
                   abs >= 0.5 ? "yellow" : "grey";
        return $"[{color}]{r:F2}[/]";
    }

    private static string FormatPValue(double p)
    {
        if (p < 0.001) return "[red]<0.001[/]";
        if (p < 0.05) return $"[yellow]{p:F4}[/]";
        return $"[green]{p:F4}[/]";
    }

    private static string Truncate(string s, int maxLen)
    {
        return s.Length <= maxLen ? s : s[..(maxLen - 2)] + "..";
    }

    private static string FormatFileSize(long bytes)
    {
        string[] sizes = ["B", "KB", "MB", "GB", "TB"];
        double len = bytes;
        int order = 0;

        while (len >= 1024 && order < sizes.Length - 1)
        {
            order++;
            len /= 1024;
        }

        return $"{len:0.##} {sizes[order]}";
    }

    #endregion
}

/// <summary>What <c>info</c> says about a continuous label instead of listing its values.</summary>
internal sealed record LabelStatistics(int Count, int UniqueValues, double Min, double Max, double Mean, double Median, double StdDev);
