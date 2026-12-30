using System.Globalization;
using CsvHelper;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Preprocessing;
using MLoop.Ops.FileSystem;

namespace MLoop.Ops.ML;

/// <summary>
/// Which input columns a trained model relies on — <c>mloop explain</c>. The model scores a labeled file, each feature column's values are
/// shuffled among the rows in turn (<see cref="PermutationImportance"/>), and the file goes through exactly the path <c>mloop evaluate</c>
/// takes — loader, schema, weights, metric — so a column's importance is the fall of the number <c>evaluate</c> reports.
/// </summary>
public static class ModelExplanation
{
    public const int DefaultRepeats = 3;

    /// <summary>Rows scored at most; a larger file is sampled (seeded) — every column costs <c>repeats</c> evaluations.</summary>
    public const int DefaultRows = 2_000;

    public const int DefaultSeed = 1;

    /// <summary>The tasks whose score is one number a shuffled column can lower.</summary>
    public static bool Supports(string? task)
        => TaskTypes.Canonical(task) is "binary-classification" or "multiclass-classification" or "regression";

    /// <summary>What was measured.</summary>
    /// <param name="Metric">The metric the falls are in.</param>
    /// <param name="HigherIsBetter">Whether a higher <paramref name="Metric"/> is better.</param>
    /// <param name="Baseline">The metric on the unshuffled rows.</param>
    /// <param name="Rows">Rows scored.</param>
    /// <param name="Repeats">Shuffles per column.</param>
    /// <param name="Features">The shuffled columns, most relied-on first.</param>
    /// <param name="NotShuffled">Columns of the file the model does not read as features (excluded or ignored at training) or the file lacks.</param>
    /// <param name="Groups">The groups that were shuffled, when groups were asked about: <paramref name="Features"/> then has one entry a group, by its name.</param>
    public sealed record Explanation(
        string Metric, bool HigherIsBetter, double Baseline, int Rows, int Repeats,
        IReadOnlyList<FeatureImportance> Features, IReadOnlyList<string> NotShuffled, IReadOnlyList<ColumnGroup>? Groups = null);

    /// <summary>Columns shuffled together, under one name.</summary>
    /// <param name="Name">The name the group was given.</param>
    /// <param name="Columns">The columns that were shuffled.</param>
    /// <param name="NotRead">The columns its entries name that the model does not read as features: they were not shuffled, and the group's fall says nothing of them.</param>
    public sealed record ColumnGroup(string Name, IReadOnlyList<string> Columns, IReadOnlyList<string> NotRead);

    /// <summary>
    /// The groups that <paramref name="written"/> names, each <c>name=entries</c> with the entries of <c>features select</c> (names, patterns,
    /// <c>@file</c>), read against the columns of the file that the model reads as features.
    /// </summary>
    /// <exception cref="ArgumentException">A group is not written so, repeats a name, or holds an entry that matches no column, or no column the model reads.</exception>
    private static List<(string Name, List<(string Column, int Index)> Columns, List<string> NotRead)> ReadGroups(
        IReadOnlyList<string> written, IReadOnlyList<string> header, IReadOnlyList<(string Column, int Index)> features, string projectRoot)
    {
        var groups = new List<(string Name, List<(string Column, int Index)> Columns, List<string> NotRead)>();
        string[] columns = [.. header.Select(name => name.Trim())];
        foreach (var group in written)
        {
            var at = group.IndexOf('=', StringComparison.Ordinal);
            var name = at < 0 ? "" : group[..at].Trim();
            var entries = at < 0 ? [] : group[(at + 1)..].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
            if (name.Length == 0 || entries.Count == 0)
                throw new ArgumentException($"'{group}' is not a group of columns: write name=columns, such as visits=visits_* or place=city,region.");
            if (groups.Any(g => g.Name.Equals(name, StringComparison.Ordinal)))
                throw new ArgumentException($"The group '{name}' is given twice.");

            var reading = new FeatureSelection { Drop = entries }.Read(columns, projectRoot, []);
            if (reading.Unmatched.Count > 0)
                throw new ArgumentException($"Group '{name}': no column of the file is or matches {string.Join(", ", reading.Unmatched)}.");
            var read = features.Where(f => reading.Excluded.Contains(f.Column, StringComparer.Ordinal)).ToList();
            if (read.Count == 0)
                throw new ArgumentException($"Group '{name}': the model reads none of its columns as a feature ({string.Join(", ", reading.Excluded.Take(10))}).");
            groups.Add((name, read, [.. reading.Excluded.Where(column => !read.Any(f => f.Column.Equals(column, StringComparison.Ordinal)))]));
        }

        return groups;
    }

    public static async Task<Explanation> ExplainAsync(
        EvaluationEngine engine, string modelPath, string dataFile, ExperimentData experiment, string? weightColumn,
        int repeats = DefaultRepeats, int maxRows = DefaultRows, int seed = DefaultSeed,
        Action<int, int>? progress = null, CancellationToken cancellationToken = default, string? reportedAs = null,
        IReadOnlyList<string>? groups = null, string? projectRoot = null)
    {
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentNullException.ThrowIfNull(experiment);
        if (!Supports(experiment.Task))
            throw new NotSupportedException(
                $"Permutation importance explains binary-classification, multiclass-classification and regression models; this one is {experiment.Task}.");
        if (repeats < 1)
            throw new ArgumentOutOfRangeException(nameof(repeats), repeats, "At least one shuffle per column.");
        if (maxRows < 2)
            throw new ArgumentOutOfRangeException(nameof(maxRows), maxRows, "At least two rows: one row cannot be shuffled.");

        var (header, rows) = await ReadAsync(dataFile, cancellationToken).ConfigureAwait(false);
        var label = experiment.Config.LabelColumn;
        // Under its own name, or as the file has it before the prep steps rename it.
        if (ScoringPrep.ColumnIn(experiment.Config.InputSchema, header, label) is not { } labelHere)
            throw new ArgumentException($"'{reportedAs ?? dataFile}' has no label column '{label}' — the score of a model needs the answers. Columns: {string.Join(", ", header)}.");
        // Before the sample is drawn and the columns are shuffled: a row that is not scored would still lend its values to the others.
        var labelIndex = Array.IndexOf(header, labelHere);
        rows = [.. rows.Where(r => labelIndex < r.Length && !string.IsNullOrWhiteSpace(r[labelIndex]))];
        if (rows.Count < 2)
            throw new ArgumentException($"'{reportedAs ?? dataFile}' has {rows.Count} labeled row(s); importance needs a labeled file with at least two. " +
                "A row with an empty label is not counted.");
        if (rows.Count > maxRows)
            rows = [.. PermutationImportance.Order(rows.Count, seed).Take(maxRows).Order().Select(i => rows[i])];

        var features = FeatureColumns(header, experiment, weightColumn, out var notShuffled);
        var grouped = groups is { Count: > 0 } ? ReadGroups(groups, header, features, projectRoot ?? Directory.GetCurrentDirectory()) : null;
        // What is shuffled at a time, and what its shuffles are seeded by: a column by its place in the file, a group by its place among the groups.
        List<(string Name, int[] Columns, int Seed)> units = grouped is null
            ? [.. features.Select(f => (f.Column, new[] { f.Index }, f.Index))]
            : [.. grouped.Select((g, i) => (g.Name, g.Columns.Select(c => c.Index).ToArray(), header.Length + i))];

        // A weight column the model also reads as a feature is shuffled like any other — but shuffling it in the file would shuffle
        // the row's weight with it. The weights ride in a column of their own that no shuffle touches.
        var scoredHeader = header;
        var scoringWeight = weightColumn;
        if (WeightIsAFeature(experiment, weightColumn))
        {
            var taken = header.ToHashSet(StringComparer.OrdinalIgnoreCase);
            scoringWeight = weightColumn + ".weight";
            while (taken.Contains(scoringWeight))
                scoringWeight += "_";
            var source = Array.FindIndex(header, h => h.Trim().Equals(weightColumn, StringComparison.OrdinalIgnoreCase));
            scoredHeader = [.. header, scoringWeight];
            rows = [.. rows.Select(r => (string[])[.. r, source >= 0 ? r[source] : ""])];
        }
        var directory = Path.Combine(Path.GetTempPath(), "mloop-explain-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            var schema = experiment.Config.InputSchema;
            async Task<Dictionary<string, double>> ScoreAsync(string name, IReadOnlyList<string[]> table)
            {
                var path = Path.Combine(directory, name);
                await WriteAsync(path, scoredHeader, table, cancellationToken).ConfigureAwait(false);
                var evaluation = await engine.EvaluateAsync(
                    modelPath, path, label, experiment.Task, cancellationToken, schema,
                    experiment.Config.GroupColumn, experiment.Config.UserColumn, experiment.Config.ItemColumn, scoringWeight).ConfigureAwait(false);
                return evaluation.Metrics;
            }

            Dictionary<string, double> baselineMetrics;
            try
            {
                baselineMetrics = await ScoreAsync("baseline.csv", rows).ConfigureAwait(false);
            }
            catch (UnusableColumnException ex) when (scoringWeight != weightColumn)
            {
                // Said about the column the file has, not the copy of it made above.
                throw new UnusableColumnException(ex.Message.Replace($"'{scoringWeight}'", $"'{weightColumn}'", StringComparison.Ordinal));
            }
            var primary = TaskMetadata.ResolvePrimaryMetric(baselineMetrics, experiment.Config.Metric, experiment.Task)
                ?? throw new InvalidOperationException("The evaluation reported no metric to score the shuffles by.");
            var higherIsBetter = !MetricDirection.IsLowerBetter(primary.Name);

            var scores = new List<(string Column, IReadOnlyList<double> Scores)>();
            var done = 0;
            foreach (var (name, columns, unitSeed) in units)
            {
                var shuffled = new List<double>(repeats);
                for (var r = 0; r < repeats; r++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var order = PermutationImportance.Order(rows.Count, PermutationImportance.SeedOf(seed, unitSeed, r));
                    var table = new List<string[]>(rows.Count);
                    for (var i = 0; i < rows.Count; i++)
                    {
                        var copy = (string[])rows[i].Clone();
                        // One order for all of them: what the columns of a group say together in a row stays together.
                        foreach (var column in columns)
                            copy[column] = rows[order[i]][column];
                        table.Add(copy);
                    }
                    var metrics = await ScoreAsync($"shuffle-{unitSeed}-{r}.csv", table).ConfigureAwait(false);
                    if (metrics.TryGetValue(primary.Name, out var value) && double.IsFinite(value))
                        shuffled.Add(value);
                    progress?.Invoke(++done, units.Count * repeats);
                }
                scores.Add((name, shuffled));
            }

            return new Explanation(
                primary.Name, higherIsBetter, primary.Value, rows.Count, repeats,
                PermutationImportance.Summarize(primary.Value, higherIsBetter, scores), notShuffled,
                grouped?.Select(g => new ColumnGroup(g.Name, [.. g.Columns.Select(c => c.Column)], g.NotRead)).ToList());
        }
        finally
        {
            try { Directory.Delete(directory, recursive: true); } catch { /* temp files; the OS reclaims them */ }
        }
    }

    // The weight is a feature when the saved schema says the model read that column — a model trained without `--weight` on a file that
    // has one. Without a schema nothing says so, and the weight stays structural.
    private static bool WeightIsAFeature(ExperimentData experiment, string? weightColumn) =>
        !string.IsNullOrWhiteSpace(weightColumn)
        && experiment.Config.InputSchema?.Columns.Any(c => c.Purpose == "Feature" && c.Name.Equals(weightColumn, StringComparison.OrdinalIgnoreCase)) == true;

    // The columns of the file to shuffle: those the model read as features. A column the saved schema calls Ignore or Exclude (an
    // identifier, a date, a constant) is not shuffled — the model never saw it — and the label is not a feature (nor is the weight, unless the model read it).
    private static List<(string Column, int Index)> FeatureColumns(
        IReadOnlyList<string> header, ExperimentData experiment, string? weightColumn, out List<string> notShuffled)
    {
        var structural = new[] { experiment.Config.LabelColumn, ScoringPrep.ColumnIn(experiment.Config.InputSchema, header, experiment.Config.LabelColumn), WeightIsAFeature(experiment, weightColumn) ? null : weightColumn, experiment.Config.GroupColumn, experiment.Config.UserColumn, experiment.Config.ItemColumn }
            .Where(c => !string.IsNullOrWhiteSpace(c)).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var read = experiment.Config.InputSchema?.Columns
            .Where(c => c.Purpose == "Feature").Select(c => c.Name).ToHashSet(StringComparer.OrdinalIgnoreCase);
        // The file is as it was before preparation, and is prepared after each shuffle: a column a prep step reads is one the model depends on.
        read?.UnionWith(ScoringPrep.SourceColumns(experiment.Config.InputSchema));
        var features = new List<(string, int)>();
        notShuffled = [];
        for (var i = 0; i < header.Count; i++)
        {
            var name = header[i].Trim();
            if (structural.Contains(name))
                continue;
            if (read is not null && !read.Contains(name))
                notShuffled.Add(name);
            else
                features.Add((name, i));
        }
        return features;
    }

    private static async Task<(string[] Header, List<string[]> Rows)> ReadAsync(string csvPath, CancellationToken cancellationToken)
    {
        var (readPath, detection) = EncodingDetector.ConvertToUtf8WithBom(csvPath);
        try
        {
            using var reader = new StreamReader(readPath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            using var csv = CsvReader.Create(reader, CsvDialect.Reader());
            await csv.ReadHeaderAsync().ConfigureAwait(false);
            if (csv.Headers.Count == 0)
                throw new ArgumentException($"'{csvPath}' has no header row.");
            string[] header = [.. csv.Headers.Select(SchemaValidator.OnOneLine)];
            var rows = new List<string[]>();
            while (await csv.ReadAsync().ConfigureAwait(false))
            {
                cancellationToken.ThrowIfCancellationRequested();
                var record = CsvDialect.Record(csv);
                var row = new string[header.Length];
                for (var i = 0; i < header.Length; i++)
                    row[i] = i < record.Length ? record[i] : "";
                rows.Add(row);
            }
            return (header, rows);
        }
        finally
        {
            if (detection.WasConverted && File.Exists(readPath))
                File.Delete(readPath);
        }
    }

    private static async Task WriteAsync(string path, IReadOnlyList<string> header, IReadOnlyList<string[]> rows, CancellationToken cancellationToken)
    {
        await using var writer = new StreamWriter(path, false, new System.Text.UTF8Encoding(false));
        await writer.WriteLineAsync(MLoop.Core.Prediction.CsvFieldParser.FormatLine(header)).ConfigureAwait(false);
        foreach (var row in rows)
        {
            cancellationToken.ThrowIfCancellationRequested();
            await writer.WriteLineAsync(MLoop.Core.Prediction.CsvFieldParser.FormatLine(row)).ConfigureAwait(false);
        }
    }
}
