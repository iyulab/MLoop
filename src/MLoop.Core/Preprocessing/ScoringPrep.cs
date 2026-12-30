using System.Globalization;
using FilePrepper.Pipeline;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Core.Preprocessing;

/// <summary>
/// The <c>prep:</c> steps training applied to its file, applied to the rows a model scores - by every command and endpoint that scores,
/// so a model reads the same columns and values it was trained on whoever asks. The steps come from the experiment's record
/// (<see cref="InputSchemaInfo.StepsForScoring"/>), not from <c>mloop.yaml</c>, which may have changed since.
/// </summary>
/// <remarks>
/// Two differences from training. A step that only chooses rows (<c>filter-rows</c>, <c>sample</c>, <c>drop-duplicates</c>) is not
/// applied: it decided what to learn from, and every row that is asked about is answered. And a step whose source columns the rows do not
/// have, or whose new columns they have already, is passed over, so rows that were already prepared are read as they are - but for a
/// step that changes a column in place: a prepared value looks like any other, so an output of <c>prep run</c> that was scaled is known by its
/// bytes and refused (<see cref="PreparedFiles"/>). A column the model needs and does not find is reported by the checks that follow.
/// </remarks>
public static class ScoringPrep
{
    private static readonly HashSet<string> RowChoosing = new(StringComparer.Ordinal) { "filter-rows", "sample", "drop-duplicates" };
    private static readonly HashSet<string> WholeFile = new(StringComparer.Ordinal) { "normalize", "rolling", "resample", "explode" };

    /// <summary>
    /// <paramref name="csvPath"/> with the training steps of <paramref name="schema"/> applied: a temporary copy, or the same path when there is
    /// nothing to apply. A column in <paramref name="keepColumns"/> (a weight, a slice) is not removed.
    /// </summary>
    /// <param name="csvPath">The rows to prepare.</param>
    /// <param name="schema">The schema whose steps are applied.</param>
    /// <param name="task">The model's task.</param>
    /// <param name="keepColumns">Columns no step removes.</param>
    /// <param name="notes">What the caller is to say about the rows prepared: a <c>rolling</c> window over the first rows of the file reads fewer
    /// rows than it did in training when the file continues earlier rows, which nothing here can tell — the rows are answered all the same.</param>
    /// <exception cref="InvalidDataException">A step cannot be applied to these rows, or the file was scaled already.</exception>
    public static string Apply(string csvPath, InputSchemaInfo? schema, string? task, IReadOnlyCollection<string>? keepColumns = null, ICollection<string>? notes = null)
    {
        if (PreparedFiles.Refusal(csvPath, schema) is { } scaledAlready)
            throw new InvalidDataException(scaledAlready);
        if (ToApply(schema) is not { Count: > 0 } steps)
            return csvPath;

        var label = schema!.Columns.FirstOrDefault(c => c.Purpose == "Label")?.Name;
        // In UTF-8 and one record a line, the header too, as training had its file when it applied the steps: a column whose name is written
        // over two lines is the one a step names on one.
        var (utf8, _) = EncodingDetector.ConvertToUtf8WithBom(csvPath);
        var flat = ScratchFiles.Advance(utf8, CsvDataLoader.FlattenMultiLineQuotedFields(utf8), csvPath);
        flat = ScratchFiles.Advance(flat, CsvDataLoader.FlattenMultiLineHeaders(flat), csvPath);
        try
        {
            var pipeline = DataPipeline.FromCsvAsync(flat).ConfigureAwait(false).GetAwaiter().GetResult();
            var applied = false;
            foreach (var step in steps)
                if (Fitting(step, pipeline.ColumnNames, keepColumns, label) is { } fitting)
                {
                    if (PrepStepRules.Canonical(fitting.Type) == "normalize" && fitting.Scale is null)
                        throw new InvalidDataException(
                            $"The rows cannot be prepared as the training rows were: the scale its prep step '{step.Type}' had in training is not recorded with the model. Train it again.");
                    if (notes is not null && ShortWindows(fitting, pipeline.RowCount) is { } shortWindows)
                        notes.Add(shortWindows);
                    pipeline = Run(pipeline, fitting);
                    applied = true;
                }
            if (!applied)
                return csvPath;

            var output = ScratchFiles.New("mloop_prep_", ".csv");
            pipeline.ToCsvAsync(output).ConfigureAwait(false).GetAwaiter().GetResult();
            // Written anew, the cells may have lost the quotes that kept two names apart (PlainCells).
            return ScratchFiles.Advance(output, PlainCells.Fitted(output, task, out _), csvPath);
        }
        finally
        {
            if (flat != csvPath)
                ScratchFiles.Release(flat);
        }
    }

    /// <summary>
    /// <paramref name="rows"/> with the training steps of <paramref name="schema"/> applied, one row for each row given. A step that reads the
    /// other rows of a file has no meaning for rows sent on their own: it is left out, and said in <paramref name="warnings"/>.
    /// </summary>
    public static Dictionary<string, object>[] Apply(Dictionary<string, object>[] rows, InputSchemaInfo schema, ICollection<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(warnings);
        if (rows.Length == 0 || ToApply(schema) is not { Count: > 0 } steps)
            return rows;

        // A name is the column's whatever its case or Unicode form: the steps' own spelling first, then the schema's.
        var names = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var name in steps.SelectMany(Sources).Concat(schema.Columns.Select(c => c.Name)))
            names.TryAdd(CanonicalText.Nfc(name), name);
        foreach (var note in JoinedTable.Notes(schema))
            warnings.Add(note);
        // A key is matched as it is written, and a file's text is composed when it is read.
        var keys = steps.Where(s => PrepStepRules.Canonical(s.Type) == "join-aggregate").SelectMany(Sources).ToHashSet(StringComparer.Ordinal);
        var known = rows.Select(row =>
        {
            var byName = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var (name, value) in row)
            {
                var column = names.TryGetValue(CanonicalText.Nfc(name.Trim()), out var spelled) ? spelled : name;
                var text = Convert.ToString(value, CultureInfo.InvariantCulture)?.Trim() ?? "";
                byName[column] = keys.Contains(column) ? CanonicalText.Nfc(text) : text;
            }
            return byName;
        }).ToList();

        // A row that names nothing the model or its preparation reads stays as it is, so the check for empty rows still sees it.
        bool Says(Dictionary<string, string> row) => row.Any(cell => cell.Value.Length > 0 && names.ContainsKey(CanonicalText.Nfc(cell.Key)));
        if (!known.Any(Says))
            return rows;

        // A column a row leaves out is a missing value, which is what a fill step is for.
        var filled = steps.Where(s => PrepStepRules.Canonical(s.Type) == "fill-missing").SelectMany(ColumnsOf).ToHashSet(StringComparer.Ordinal);
        var header = known.SelectMany(r => r.Keys).Concat(filled.Where(c => schema.Columns.Any(s => s.Purpose == "Feature" && s.Name == c)))
            .Distinct(StringComparer.Ordinal).ToList();
        var pipeline = DataPipeline.FromData(known.Select(r => header.ToDictionary(c => c, c => r.GetValueOrDefault(c, ""), StringComparer.Ordinal)));

        foreach (var step in steps)
        {
            if (Fitting(step, pipeline.ColumnNames, null, null) is not { } fitting)
                continue;
            if (ReadsOtherRows(fitting, pipeline))
            {
                warnings.Add($"The model was trained after the prep step '{step.Type}' on {string.Join(", ", ColumnsOf(fitting))}, which reads the other rows of a file. " +
                    "It was not applied to the rows sent: send them already prepared, or score a file with mloop predict.");
                continue;
            }
            pipeline = Run(pipeline, fitting);
        }

        var columns = pipeline.ColumnNames.Select(c => (Name: c, Values: pipeline.GetColumn(c).ToList())).ToList();
        return [.. rows.Select((row, i) => Says(known[i])
            ? columns.ToDictionary(c => c.Name, c => (object)c.Values[i], StringComparer.Ordinal)
            : row)];
    }

    /// <summary>
    /// The columns of unprepared rows that the steps of <paramref name="schema"/> turn into columns of another name: the model depends on them though
    /// its schema does not list them.
    /// </summary>
    public static IReadOnlySet<string> SourceColumns(InputSchemaInfo? schema)
        => ToApply(schema).Where(s => PrepStepRules.Canonical(s.Type) is not (null or "remove-columns" or "fill-missing" or "replace-values" or "normalize"))
            .SelectMany(Sources).ToHashSet(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// The columns a file needs for the model to answer its rows: the features of <paramref name="schema"/>, each traced back through the steps
    /// training applied to the columns it was made from. A column a step renamed or made is given under the names the unprepared file has.
    /// </summary>
    /// <returns>Name and data type (<see cref="SchemaDataTypes"/>), in the order of the schema; the type is null for a column a step made others
    /// from, whose own values the schema does not describe.</returns>
    public static IReadOnlyList<(string Name, string? DataType)> InputColumns(InputSchemaInfo schema)
    {
        ArgumentNullException.ThrowIfNull(schema);
        return TracedBack(schema, schema.Columns.Where(c => c.Purpose == "Feature").Select(c => (c.Name, (string?)c.DataType)));
    }

    /// <summary>
    /// Whether rows with the columns <paramref name="header"/> have the column <paramref name="name"/> once the steps of <paramref name="schema"/> are
    /// applied to them: under its own name, or as the columns a step makes it from.
    /// </summary>
    public static bool WillHave(InputSchemaInfo? schema, IEnumerable<string> header, string name)
    {
        ArgumentNullException.ThrowIfNull(header);
        ArgumentNullException.ThrowIfNull(name);
        var there = header.Select(h => CanonicalText.Nfc(h.Trim())).ToHashSet(StringComparer.OrdinalIgnoreCase);
        return there.Contains(CanonicalText.Nfc(name.Trim()))
            || schema is not null && TracedBack(schema, [(name, null)]).All(c => there.Contains(CanonicalText.Nfc(c.Name.Trim())));
    }

    /// <summary>
    /// The column of <paramref name="header"/> that holds the values of <paramref name="name"/>, as the header writes it: the column of that name, whatever
    /// its case or Unicode form, or the one a step of <paramref name="schema"/> renames to it; null when there is none.
    /// </summary>
    public static string? ColumnIn(InputSchemaInfo? schema, IEnumerable<string> header, string name)
    {
        ArgumentNullException.ThrowIfNull(header);
        ArgumentNullException.ThrowIfNull(name);
        var columns = header.ToList();
        string? Here(string wanted) => columns.LastOrDefault(h => h == wanted)
            ?? columns.LastOrDefault(h => string.Equals(CanonicalText.Nfc(h.Trim()), CanonicalText.Nfc(wanted.Trim()), StringComparison.OrdinalIgnoreCase));
        if (Here(name) is { } own)
            return own;
        foreach (var step in ToApply(schema).AsEnumerable().Reverse())
            if (PrepStepRules.Canonical(step.Type) == "rename-columns" && MadeFrom(step, name)?.First() is { } before)
                name = before;
        return Here(name);
    }

    // The columns of the unprepared file that the given ones are made from.
    private static List<(string Name, string? DataType)> TracedBack(InputSchemaInfo schema, IEnumerable<(string Name, string? DataType)> columns)
    {
        var needed = columns.ToList();
        foreach (var step in ToApply(schema).AsEnumerable().Reverse())
            needed = [.. needed.SelectMany(c => MadeFrom(step, c.Name) is { } from
                    ? from.Select(name => (Name: name, DataType: PrepStepRules.Canonical(step.Type) == "rename-columns" ? c.DataType : null))
                    : [c])
                .DistinctBy(c => c.Name, StringComparer.OrdinalIgnoreCase)];
        return needed;
    }

    /// <summary>The columns <paramref name="step"/> makes the column <paramref name="name"/> from, or null when it does not make it.</summary>
    private static IEnumerable<string>? MadeFrom(PrepStep step, string name)
    {
        bool Is(string? made) => string.Equals(made, name, StringComparison.OrdinalIgnoreCase);
        // A column made from others of the file, which stay in it: only the one it was made from is asked for.
        IEnumerable<string>? From(Func<string, bool> makesIt) => ColumnsOf(step).Where(makesIt).Take(1).ToList() is { Count: > 0 } from ? from : null;

        return PrepStepRules.Canonical(step.Type) switch
        {
            "rename-columns" => (step.Mapping ?? []).Where(m => Is(m.Value)).Select(m => m.Key).Take(1).ToList() is { Count: > 0 } old ? old : null,
            "add-column" => Is(step.Column) ? Sources(step) : null,
            "extract-date" => From(c => DataPipelineExecutor.DateParts(step).Any(part => Is($"{c}_{part}"))),
            "parse-korean-time" => From(c => Is(step.OutputColumn ?? $"{c}_parsed")),
            "rolling" => From(c => Is(DataPipelineExecutor.RollingColumn(step, c))),
            "split-list" => From(c => name.StartsWith(c + ".", StringComparison.OrdinalIgnoreCase) && name[(c.Length + 1)..].All(char.IsAsciiDigit)),
            "resample" => ColumnsOf(step).Any(c => Is(c)) && step.TimeColumn is { } time ? [name, time] : null,
            _ => null,
        };
    }

    /// <summary>
    /// <paramref name="trainingRows"/> after <paramref name="step"/>, which <paramref name="learned"/> receives as it is to be applied to rows scored
    /// later: with the value a fill came to, or the scale a normalization came to.
    /// </summary>
    internal static DataPipeline ApplyLearning(DataPipeline trainingRows, PrepStep step, ICollection<PrepStep> learned)
    {
        if (PrepStepRules.Canonical(step.Type) != "normalize")
        {
            foreach (var asLearned in Learned(trainingRows, step))
                learned.Add(asLearned);
            return DataPipelineExecutor.Apply(trainingRows, step);
        }

        // The rows of each column's smallest and largest number, read before the step and after it: every method is linear between them.
        var ends = ColumnsOf(step).Distinct(StringComparer.Ordinal).Where(c => trainingRows.ColumnNames.Contains(c, StringComparer.Ordinal))
            .Select(column => (Column: column, Ends: EndsOf(trainingRows.GetColumn(column)))).ToList();
        var after = DataPipelineExecutor.Apply(trainingRows, step);
        foreach (var (column, found) in ends)
        {
            // A column without a number was left as it was.
            if (found is not { } e)
                continue;
            var became = after.GetColumn(column).ToList();
            var scaled = step.For([column]);
            scaled.Scale = new LearnedScale([e.Low, e.High], [Number(became[e.LowRow]), Number(became[e.HighRow])]);
            learned.Add(scaled);
        }
        return after;

        static double Number(string text) => double.Parse(text, NumberStyles.Float, CultureInfo.InvariantCulture);
    }

    private static (int LowRow, double Low, int HighRow, double High)? EndsOf(IEnumerable<string> cells)
    {
        (int LowRow, double Low, int HighRow, double High)? ends = null;
        foreach (var (row, text) in cells.Index())
        {
            if (!DataPipelineExecutor.TryReadNumber(text, out var value))
                continue;
            var e = ends ?? (row, value, row, value);
            ends = (value < e.Low ? row : e.LowRow, Math.Min(value, e.Low), value > e.High ? row : e.HighRow, Math.Max(value, e.High));
        }
        return ends;
    }

    /// <summary>
    /// <paramref name="step"/> as it is to be applied to other rows than these: a <c>fill-missing</c> by median, mean or mode becomes a fill with the
    /// value each column had in the training file, one step a column. Any other step is itself.
    /// </summary>
    private static IEnumerable<PrepStep> Learned(DataPipeline trainingRows, PrepStep step)
    {
        if (PrepStepRules.Canonical(step.Type) != "fill-missing" || !PrepStepRules.TryParseFill(step.Method, out var method)
            || method is not (FillMethod.Mean or FillMethod.Median or FillMethod.Mode))
            return [step];
        return ColumnsOf(step).Select(column =>
        {
            if (!trainingRows.ColumnNames.Contains(column, StringComparer.Ordinal))
                return step.For([column]);
            // The value FilePrepper itself writes into a gap of this column.
            var withGap = trainingRows.GetColumn(column).Append("").Select(v => new Dictionary<string, string> { [column] = v });
            var value = DataPipeline.FromData(withGap).FillMissing([column], method).GetColumn(column).Last();
            return string.IsNullOrEmpty(value)
                ? step.For([column])
                : new PrepStep { Type = step.Type, Column = column, Method = "constant", Value = value };
        });
    }

    private static List<PrepStep> ToApply(InputSchemaInfo? schema)
        => [.. (schema?.StepsForScoring ?? []).Where(s => PrepStepRules.Canonical(s.Type) is not { } type || !RowChoosing.Contains(type))];

    private static DataPipeline Run(DataPipeline pipeline, PrepStep step)
    {
        try
        {
            return DataPipelineExecutor.Apply(pipeline, step);
        }
        catch (Exception ex) when (ex is InvalidOperationException or ArgumentException or FormatException or KeyNotFoundException)
        {
            throw new InvalidDataException(
                $"The rows cannot be prepared as the training rows were: the prep step '{step.Type}' failed ({ex.Message.TrimEnd('.')}). Give the data as it is before preparation.", ex);
        }
    }

    // The first rows of a file have fewer rows before them than a rolling window reads: right for the start of a series, wrong for a file that continues one.
    private static string? ShortWindows(PrepStep step, int rows)
    {
        if (PrepStepRules.Canonical(step.Type) != "rolling" || step.WindowSize <= 1 || rows == 0)
            return null;
        var made = string.Join(", ", ColumnsOf(step).Select(c => DataPipelineExecutor.RollingColumn(step, c)));
        return $"The first {Math.Min(step.WindowSize - 1, rows)} rows' {made} read fewer than {step.WindowSize} rows: the prep step 'rolling' reaches back only " +
            $"within the file. If the file continues earlier rows, put the {step.WindowSize - 1} rows before it in front of it.";
    }

    private static bool ReadsOtherRows(PrepStep step, DataPipeline rows)
    {
        var type = PrepStepRules.Canonical(step.Type);
        return type is not null && WholeFile.Contains(type) && step.Scale is null
            || type == "fill-missing" && PrepStepRules.TryParseFill(step.Method, out var method) && method != FillMethod.Constant
                && ColumnsOf(step).Any(c => rows.GetColumn(c).Any(string.IsNullOrWhiteSpace));
    }

    /// <summary><paramref name="step"/> on the columns <paramref name="header"/> has, spelled as there, or null when it has none the step reads.</summary>
    private static PrepStep? Fitting(PrepStep step, IReadOnlyList<string> header, IReadOnlyCollection<string>? keep, string? label)
    {
        string? Here(string? name) => name is null ? null
            : header.FirstOrDefault(h => string.Equals(h, name, StringComparison.Ordinal))
              ?? header.FirstOrDefault(h => string.Equals(CanonicalText.Nfc(h.Trim()), CanonicalText.Nfc(name.Trim()), StringComparison.OrdinalIgnoreCase));

        switch (PrepStepRules.Canonical(step.Type))
        {
            case "rename-columns":
                var mapping = (step.Mapping ?? []).Select(m => (Old: Here(m.Key), New: m.Value)).Where(m => m.Old is not null && m.Old != m.New)
                    // A new name that is there is the column renamed before, unless this step gives that column another name in turn.
                    .Where(m => !header.Contains(m.New, StringComparer.Ordinal) || step.Mapping!.ContainsKey(m.New))
                    .ToDictionary(m => m.Old!, m => m.New, StringComparer.Ordinal);
                return mapping.Count == 0 ? null : step.For(mapping: mapping);
            case "add-column":
                return Sources(step).ToList() is { Count: > 0 } sources && sources.All(s => Here(s) is null) ? null : step;
            case "extract-date":
                // The parts that are there were made when the rows were prepared; a later step may have taken others away again.
                if (Here(step.Column) is not { } dated)
                    return null;
                var parts = DataPipelineExecutor.DateParts(step).Where(part => Here($"{dated}_{part}") is null).ToList();
                if (parts.Count == 0)
                    return null;
                var extract = step.For([dated]);
                extract.Features = parts;
                return extract;
            case "parse-datetime" or "parse-korean-time" or "parse-excel-date":
                return Here(step.Column) is { } column ? step.For([column]) : null;
            case "join-aggregate":
                // Rows that hold every column it adds were prepared; without the key the step says what it lacks.
                return JoinedTable.Outputs(step).All(o => Here(o) is not null) ? null : step;
            case "resample" when Here(step.TimeColumn) is null:
                return null;
            default:
                var rolls = PrepStepRules.Canonical(step.Type) == "rolling";
                var removes = PrepStepRules.Canonical(step.Type) == "remove-columns";
                // An answer nobody gave is not a truth to score against, though training was told to learn from one.
                var fills = PrepStepRules.Canonical(step.Type) is "fill-missing" or "replace-values";
                var columns = ColumnsOf(step).Select(Here).OfType<string>()
                    .Where(c => !removes || keep is null || !keep.Contains(c, StringComparer.OrdinalIgnoreCase))
                    .Where(c => !rolls || Here(DataPipelineExecutor.RollingColumn(step, c)) is null)
                    .Where(c => !fills || !string.Equals(c, label, StringComparison.OrdinalIgnoreCase)).Distinct(StringComparer.Ordinal).ToList();
                return columns.Count == 0 ? null : step.For(columns);
        }
    }

    internal static IEnumerable<string> ColumnsOf(PrepStep step)
        => step.Columns is { Count: > 0 } ? step.Columns : string.IsNullOrEmpty(step.Column) ? [] : [step.Column];

    /// <summary>The columns <paramref name="step"/> reads.</summary>
    internal static IEnumerable<string> Sources(PrepStep step) => PrepStepRules.Canonical(step.Type) switch
    {
        "rename-columns" => step.Mapping?.Keys ?? Enumerable.Empty<string>(),
        "add-column" => DataPipelineExecutor.ColumnsRead(step),
        "join-aggregate" => string.IsNullOrEmpty(step.On) ? [] : [step.On],
        "resample" => step.TimeColumn is null ? ColumnsOf(step) : ColumnsOf(step).Append(step.TimeColumn),
        _ => ColumnsOf(step),
    };
}
