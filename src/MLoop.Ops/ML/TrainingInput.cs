using System.Globalization;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Runtime;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Extensibility.Preprocessing;
using MLoop.Ops.Configuration;

namespace MLoop.Ops.ML;

/// <summary>
/// What a machine lacks for a task to train — <see cref="TrainingInput.RuntimeRefusal"/>. The server asks through this, so what it
/// asks about is the host's to say.
/// </summary>
public delegate TrainingInput.Refusal? TrainingPrerequisites(string task, string? encoderId);

/// <summary>
/// What a data file goes through before it is trained on, where both <c>mloop train</c> and
/// <c>POST /train</c> need the same answer.
/// </summary>
public static class TrainingInput
{
    /// <summary>
    /// Whether rows whose label is empty are dropped when the user has not said. A row without a target
    /// can neither teach a supervised model nor score it. This was the default for classification only,
    /// and a recommendation set whose unrated visits (22% of rows) stayed in trained and scored a model
    /// at R² 0.54 — 0.54 that was not there: with those rows dropped the same model scored −0.64, below
    /// the quality gate. A time series is the exception — its label is the series, and dropping a row
    /// would close up the time between its neighbours — as are unsupervised tasks and image directories.
    /// </summary>
    public static bool DropsMissingLabelsByDefault(string? task) =>
        TrainingRunner.RequiresLabel(task)
        && !TrainingRunner.IsTimeSeriesTask(task)
        && !DataLoaderFactory.IsDirectoryBased(task);

    /// <summary>
    /// Why a task that learns from a label column cannot train on <paramref name="dataFile"/>: the label is not one of its columns. Said
    /// first, and as that, with the columns the file has - the steps after it read the label, and one of them fails with "only one class"
    /// when there is none. <c>null</c> when the label is a column, or the task reads no label column from a table. <paramref name="reportedAs"/>
    /// is the file the user gave when <paramref name="dataFile"/> is a copy made of it (a workbook's converted table, a prepared file): the
    /// refusal names the user's file, not a scratch name.
    /// </summary>
    public static string? LabelColumnRefusal(string dataFile, string? task, string? label, string? reportedAs = null)
    {
        if (string.IsNullOrWhiteSpace(label) || !TrainingRunner.RequiresLabel(task) || DataLoaderFactory.IsDirectoryBased(task))
            return null;
        if (HeaderColumns(dataFile) is not { } columns)
            return null;
        if (columns.Any(column => string.Equals(column, label, StringComparison.Ordinal)))
            return null;
        var message = $"Label column '{label}' not found in {Path.GetFileName(reportedAs ?? dataFile)}. Available columns: {string.Join(", ", columns)}.";
        if (OtherDelimiter(columns) is { } other)
            return $"{message} The header reads as one column, and it looks separated by {other} - mloop reads a .csv file as comma-separated (a tab-separated one when it is named .tsv); save it with commas between the columns.";
        return columns.FirstOrDefault(column => string.Equals(column, label, StringComparison.OrdinalIgnoreCase)) is { } sameLetters
            ? $"{message} '{sameLetters}' differs only in case; column names are case-sensitive."
            : message;
    }

    /// <summary>
    /// Why a ranking or recommendation task cannot train on <paramref name="dataFile"/>: a column it is told to read as the query group,
    /// the user or the item is not one of the file's columns. Said before any data is read, naming the file, each column the project
    /// asks for that the file lacks, the columns the file has, and the option that names the right one - <c>mloop init</c> writes a
    /// placeholder (<c>query_id</c>, <c>user_id</c>, <c>item_id</c>) that a table of the user's own rarely spells that way. <c>null</c>
    /// for another task, a file with no readable header, or when every named column is there.
    /// </summary>
    public static Refusal? KeyColumnsRefusal(string dataFile, ModelDefinition definition, string? reportedAs = null)
    {
        ArgumentNullException.ThrowIfNull(definition);
        var wanted = new List<(string Role, string Column, string Flag, string Key)>();
        if (string.Equals(definition.Task, "ranking", StringComparison.OrdinalIgnoreCase))
            wanted.Add(("query group", definition.GroupColumn ?? "", "--group-column", "group_column"));
        else if (string.Equals(definition.Task, "recommendation", StringComparison.OrdinalIgnoreCase))
        {
            wanted.Add(("user", definition.UserColumn ?? "", "--user-column", "user_column"));
            wanted.Add(("item", definition.ItemColumn ?? "", "--item-column", "item_column"));
        }
        if (wanted.Count == 0 || HeaderColumns(dataFile) is not { } columns)
            return null;
        var missing = wanted
            .Where(w => w.Column.Length > 0 && !columns.Any(column => string.Equals(column, w.Column, StringComparison.Ordinal)))
            .ToList();
        if (missing.Count == 0)
            return null;
        var file = Path.GetFileName(reportedAs ?? dataFile);
        var what = string.Join(" and ", missing.Select(m => $"the {m.Role} column '{m.Column}'"));
        var message = $"The project reads {what} of {file}, and the file has {(missing.Count == 1 ? "no such column" : "no such columns")}. Available columns: {string.Join(", ", columns)}.";
        var hint = $"If the file has {(missing.Count == 1 ? "it" : "them")} under another name, name that column: mloop train <data-file> "
            + string.Join(" ", missing.Select(m => $"{m.Flag} <column>"))
            + $" (or set {string.Join(" and ", missing.Select(m => m.Key))} in mloop.yaml). If it does not, train on a file that has {(missing.Count == 1 ? "it" : "them")}: a {definition.Task} model cannot do without.";
        return new Refusal(message, hint);
    }

    /// <summary>
    /// Why the rows of <paramref name="dataFile"/> cannot count by the weight the definition names: the file has no such column, or a row that
    /// is trained on has no number of zero or more there. Said before the search, where every trainer would fail on it in its own terms.
    /// <c>null</c> when there is no weight or it can be used.
    /// </summary>
    public static Refusal? WeightColumnRefusal(string dataFile, ModelDefinition definition, string? reportedAs = null)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (definition.Weight?.Trim() is not { Length: > 0 } weight || HeaderColumns(dataFile) is not { } columns)
            return null;
        var file = Path.GetFileName(reportedAs ?? dataFile);
        var names = columns.ToList();
        var at = names.IndexOf(weight);
        if (at < 0)
            return names.Contains(weight, StringComparer.OrdinalIgnoreCase)
                ? null
                : new Refusal($"The weight column '{weight}' is not in {file}. Available columns: {string.Join(", ", columns)}. Name one of them as the weight, or train without one.");

        var label = DropsMissingLabelsByDefault(definition.Task) ? names.IndexOf(definition.Label) : -1;
        var row = 0;
        var counts = false;
        foreach (var record in TableRows.ReadRecords(dataFile))
        {
            row++;
            if (label >= 0 && (label >= record.Length || string.IsNullOrWhiteSpace(record[label])))
                continue;
            var value = at < record.Length ? record[at].Trim() : "";
            if (double.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var number)
                && double.IsFinite(number) && number >= 0)
            {
                counts |= number > 0;
                continue;
            }
            return new Refusal($"The weight column '{weight}' of {file} must hold a number of zero or more in every row, and row {row} "
                + (value.Length == 0 ? "has none" : $"holds '{value}'") + ". Correct it, name another column as the weight, or train without one.");
        }
        if (row > 0 && !counts)
            return new Refusal($"The weight column '{weight}' of {file} is zero in every row, so no row would count. Give the rows weights above zero, name another column as the weight, or train without one.");
        return null;
    }

    /// <summary>Why <paramref name="dataFile"/> is not a table with the columns the definition's <c>event:</c> names, or <c>null</c>.</summary>
    public static Refusal? EventColumnsRefusal(string dataFile, ModelDefinition definition, string? reportedAs = null)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (definition.Event is not { } declared || HeaderColumns(dataFile) is not { } columns)
            return null;
        return declared.ColumnsBeside(null).Except(columns, StringComparer.Ordinal).ToList() is { Count: > 0 } missing
            ? new Refusal($"The column(s) {string.Join(", ", missing.Select(m => $"'{m}'"))} of `event:` are not in {Path.GetFileName(reportedAs ?? dataFile)}. Available columns: {string.Join(", ", columns)}.",
                "Correct `event:` in mloop.yaml: `column` says whether it has happened, `time` how long the row was watched.")
            : null;
    }

    /// <summary>
    /// Why the present rule the definition declares cannot be computed on <paramref name="dataFile"/>, or <c>null</c>: it names a column the file does not have, or
    /// gives an answer no row holds. Said before the run, which would otherwise end with a model nothing was compared with.
    /// </summary>
    public static Refusal? PresentRuleRefusal(string dataFile, ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (string.IsNullOrWhiteSpace(definition.PresentRule) || HeaderColumns(dataFile) is not { } columns
            || !PresentRule.TryParse(definition.PresentRule, definition.Task, out var rule, out _))
            return null;
        if (rule.Problem([.. columns]) is { } problem)
            return new Refusal($"{char.ToUpperInvariant(problem[0])}{problem[1..]}", $"Write the rule with the file's column names: {PresentRule.Form}.");
        var label = columns.ToList().IndexOf(definition.Label);
        if (rule.Says is not { } says || label < 0)
            return null;
        var classes = new HashSet<string>(StringComparer.Ordinal);
        foreach (var record in TableRows.ReadRecords(dataFile))
            if (label < record.Length && record[label].Trim() is { Length: > 0 } value && classes.Add(value) && PresentRule.SameClass(value, says))
                return null;
        return classes.Count == 0 ? null
            : new Refusal($"The present rule '{rule.Text}' gives '{says}', and no row's {definition.Label} is that. Its answers: {string.Join(", ", classes.Take(5))}.",
                $"Name one of them: {PresentRule.Form}.");
    }

    /// <summary>
    /// Why the rows of <paramref name="dataFile"/> cannot be split by the group column the definition names, or <c>null</c>: the file has no such
    /// column, or too few groups (<see cref="GroupedSplit.Refusal"/>). Said before the run, where it would be a failed experiment.
    /// </summary>
    public static Refusal? SplitGroupRefusal(string dataFile, ModelDefinition definition, string? reportedAs = null)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (definition.SplitGroup?.Trim() is not { Length: > 0 } group || HeaderColumns(dataFile) is not { } columns)
            return null;
        var names = columns.ToList();
        var at = names.IndexOf(group);
        if (at < 0)
            return new Refusal($"The split group column '{group}' is not in {Path.GetFileName(reportedAs ?? dataFile)}. Available columns: {string.Join(", ", columns)}.",
                "Name the column that says which lot, machine or person a row belongs to: --split-group <column> (or set split_group in mloop.yaml).");
        var label = names.IndexOf(definition.Label);
        var classes = TrainingRunner.IsClassification(definition.Task) && label >= 0 ? new List<string>() : null;
        var groups = new List<string>();
        foreach (var record in TableRows.ReadRecords(dataFile))
        {
            var value = label >= 0 && label < record.Length ? record[label].Trim() : "";
            if (label >= 0 && value.Length == 0)
                continue;   // left out of the run, or refused for its label
            groups.Add(at < record.Length ? record[at].Trim() : "");
            classes?.Add(value);
        }
        return GroupedSplit.Refusal(group, groups, classes) is { } refusal ? new Refusal(refusal) : null;
    }

    /// <summary>
    /// What the dates beside a series say about the order of its rows (<see cref="SeriesOrder"/>): why it cannot be trained on, and what
    /// may be wrong. Nothing for a task that does not read its rows in order. Read from the file training reads, after its prep steps.
    /// </summary>
    public static (Refusal? Refusal, IReadOnlyList<string> Doubts) SeriesOrderOf(string dataFile, ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (!TrainingRunner.IsTimeSeriesTask(definition.Task) || HeaderColumns(dataFile) is null)
            return (null, []);
        var found = SeriesOrder.Read(dataFile, definition.Label);
        return (found.Problem is { } problem ? new Refusal(problem, found.Mend) : null, found.Doubts);
    }

    /// <summary>
    /// Why the rows of <paramref name="dataFile"/> cannot be split by the time column the definition names, or <c>null</c>: the file has no such column,
    /// a cell is no time, or a period would hold one class (<see cref="TimedSplit.Refusal"/>). Said before the run, where it would be a failed experiment.
    /// </summary>
    public static Refusal? SplitTimeRefusal(string dataFile, ModelDefinition definition, string? reportedAs = null)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (definition.SplitTime?.Trim() is not { Length: > 0 } time || HeaderColumns(dataFile) is not { } columns)
            return null;
        var names = columns.ToList();
        var at = names.IndexOf(time);
        if (at < 0)
        {
            // The rows are split after prep has run.
            if (definition.Prep?.Any(s => string.Equals(s.Column, time, StringComparison.Ordinal) && s.RemoveOriginal
                                          || MLoop.Core.Preprocessing.PrepStepRules.Canonical(s.Type) == "remove-columns" && s.Columns?.Contains(time) == true) == true)
                return new Refusal($"The split time column '{time}' is removed by a prep step before the rows are split.",
                    "Keep it (remove_original: false, or take it out of remove-columns): the time itself is never a feature.");
            return new Refusal($"The split time column '{time}' is not in {Path.GetFileName(reportedAs ?? dataFile)}. Available columns: {string.Join(", ", columns)}.",
                "Name the column that says when a row is from: --split-time <column> (or set split_time in mloop.yaml).");
        }
        var label = names.IndexOf(definition.Label);
        var classes = TrainingRunner.IsClassification(definition.Task) && label >= 0 ? new List<string>() : null;
        var times = new List<string>();
        foreach (var record in TableRows.ReadRecords(dataFile))
        {
            var value = label >= 0 && label < record.Length ? record[label].Trim() : "";
            if (label >= 0 && value.Length == 0)
                continue;   // left out of the run, or refused for its label
            times.Add(at < record.Length ? record[at].Trim() : "");
            classes?.Add(value);
        }
        return TimedSplit.Refusal(time, times, classes, definition.Training?.TestSplit ?? ConfigDefaults.DefaultTestSplit) is { } refusal ? new Refusal(refusal) : null;
    }

    /// <summary>
    /// Why a regression cannot learn or be measured on the labels of <paramref name="dataFile"/> as the definition asks, or <c>null</c>: a label that is not above
    /// zero has no logarithm (<c>label_transform: log</c>), and an error is no share of a label of zero (<c>metric: mape</c>).
    /// </summary>
    public static Refusal? LabelRefusal(string dataFile, ModelDefinition definition, string? reportedAs = null)
    {
        ArgumentNullException.ThrowIfNull(definition);
        var log = ModelTrainingConfig.LabelTransformOf(definition) is not null;
        var share = MetricNames.Canonical(definition.Training?.Metric ?? "") == "mape" && string.Equals(definition.Task, "regression", StringComparison.OrdinalIgnoreCase);
        if (!log && !share || HeaderColumns(dataFile)?.ToList().IndexOf(definition.Label) is not (>= 0 and var at))
            return null;
        var row = 0;
        foreach (var record in TableRows.ReadRecords(dataFile))
        {
            row++;
            if (at >= record.Length || !double.TryParse(record[at].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var value) || (log ? value > 0 : value != 0))
                continue;
            var where = $"row {row} of {Path.GetFileName(reportedAs ?? dataFile)} holds {record[at].Trim()}";
            return log
                ? new Refusal($"The label '{definition.Label}' cannot be learned as its logarithm: {where}, and every label must be above zero.",
                    "Leave out the rows where nothing was measured, or train on the label itself (no label_transform).")
                : new Refusal($"The metric mape cannot be measured on the label '{definition.Label}': {where}, and an error is no share of zero.",
                    "Leave out those rows, or choose mae or rmse.");
        }
        return null;
    }

    /// <summary>The cells of the label column of <paramref name="dataFile"/>, one a row, as they are written; none when the file has no such column.</summary>
    public static IEnumerable<string> LabelCells(string dataFile, string label)
    {
        var at = HeaderColumns(dataFile)?.ToList().IndexOf(label) ?? -1;
        return at < 0 ? [] : TableRows.ReadRecords(dataFile).Select(r => at < r.Length ? r[at].Trim() : "");
    }

    /// <summary>The different values of the label column of <paramref name="dataFile"/>, as they are written; an empty cell is one of them, as it is for the search (a run leaves such rows out first, unless it is told not to).</summary>
    public static IReadOnlyCollection<string> LabelValues(string dataFile, string label)
    {
        var at = HeaderColumns(dataFile)?.ToList().IndexOf(label) ?? -1;
        return at < 0 ? [] : TableRows.ReadRecords(dataFile).Select(r => at < r.Length ? r[at].Trim() : "").ToHashSet(StringComparer.Ordinal);
    }

    /// <summary>
    /// The columns of a CSV/TSV file's header row, read in the file's own encoding: a Korean name against a CP949 file (the usual
    /// spreadsheet export) is no column when the header is read as UTF-8, and a refusal listed the columns as replacement characters.
    /// <c>null</c> for any other file, an unreadable one, or one with no header row.
    /// </summary>
    private static IReadOnlyList<string>? HeaderColumns(string dataFile)
    {
        if (!dataFile.EndsWith(".csv", StringComparison.OrdinalIgnoreCase) && !dataFile.EndsWith(".tsv", StringComparison.OrdinalIgnoreCase))
            return null;
        string? header;
        try
        {
            using var reader = EncodingDetector.OpenReader(dataFile);
            header = reader.ReadLine()?.TrimStart('\uFEFF');
        }
        catch (IOException) { return null; }
        return string.IsNullOrEmpty(header) ? null : CsvFieldParser.ParseFields(header);
    }

    /// <summary>
    /// A preprocessing step that is fitted inside training (<c>normalize</c>, <c>scale</c>, <c>fill-missing</c> by mean) names its
    /// columns in <c>mloop.yaml</c>, and the data has to have them. Before this, a name with no column in the data passed the
    /// preprocessing stage and the first thing to say so was the trainer search, failing every trainer three times — naming the column
    /// but not the step, after the setup of a whole run.
    /// </summary>
    /// <param name="dataFile">The file training reads, after the steps that change the table have run.</param>
    /// <param name="stepColumns">Every column the in-training steps name.</param>
    public static string? PrepColumnsRefusal(string dataFile, IReadOnlyList<string> stepColumns, string? reportedAs = null)
    {
        if (stepColumns.Count == 0 || HeaderColumns(dataFile) is not { } columns)
            return null;
        var absent = stepColumns.Where(name => !columns.Contains(name, StringComparer.Ordinal)).Distinct(StringComparer.Ordinal).ToList();
        if (absent.Count == 0)
            return null;
        var named = string.Join(", ", absent.Select(name => $"'{name}'"));
        var message = $"A prep step in mloop.yaml names {(absent.Count == 1 ? "a column" : "columns")} that {Path.GetFileName(reportedAs ?? dataFile)} does not have: {named}. Available columns: {string.Join(", ", columns)}.";
        var sameLetters = absent.Select(name => columns.FirstOrDefault(column => string.Equals(column, name, StringComparison.OrdinalIgnoreCase)))
            .FirstOrDefault(column => column is not null);
        return sameLetters is null ? message : $"{message} '{sameLetters}' differs only in case; column names are case-sensitive.";
    }

    /// <summary>
    /// What a header that came out as one column is separated by instead - a semicolon (the spreadsheet export of a locale that writes
    /// decimals with a comma), a tab or a bar - or <c>null</c> when it is not that: more than one column, or none of them in the name.
    /// </summary>
    internal static string? OtherDelimiter(IReadOnlyList<string> columns)
    {
        if (columns.Count != 1)
            return null;
        var name = columns[0];
        var best = new[] { (Name: "a semicolon (;)", Char: ';'), (Name: "a tab", Char: '\t'), (Name: "a bar (|)", Char: '|') }
            .Select(d => (d.Name, Count: name.Count(c => c == d.Char)))
            .OrderByDescending(d => d.Count)
            .First();
        return best.Count >= 1 ? best.Name : null;
    }

    /// <summary>
    /// Why a data file with no content cannot be trained on, or <c>null</c>. Said first and as that: an empty table has no header to
    /// name a label by, and the first reader to meet it (the parser behind the format conversion) reported its own state dump -
    /// "No header record was found" with the reader's column count and byte offsets - which names neither the file nor the cause.
    /// A file with a header and no rows is <see cref="HeaderOnlyDataFileRefusal"/>'s. Directory datasets have no
    /// single file to be empty.
    /// </summary>
    public static string? EmptyDataFileRefusal(string dataFile, string? task, string? reportedAs = null)
    {
        if (DataLoaderFactory.IsDirectoryBased(task) || !File.Exists(dataFile))
            return null;
        try
        {
            var name = Path.GetFileName(reportedAs ?? dataFile);
            if (new FileInfo(dataFile).Length == 0)
                return $"{name} is empty: it has no header row and no data.";
            var text = dataFile.EndsWith(".csv", StringComparison.OrdinalIgnoreCase) || dataFile.EndsWith(".tsv", StringComparison.OrdinalIgnoreCase)
                || dataFile.EndsWith(".txt", StringComparison.OrdinalIgnoreCase);
            if (!text)
                return null;
            using var reader = EncodingDetector.OpenReader(dataFile);
            var buffer = new char[4096];
            int read;
            while ((read = reader.Read(buffer, 0, buffer.Length)) > 0)
            {
                for (var i = 0; i < read; i++)
                {
                    if (!char.IsWhiteSpace(buffer[i]) && buffer[i] != '\uFEFF')
                        return null;
                }
            }
            return $"{name} is empty: it holds only blank space, no header row and no data.";
        }
        catch (IOException) { return null; }
        catch (UnauthorizedAccessException) { return null; }
    }

    /// <summary>
    /// Why a table file that holds its header row and nothing under it cannot be trained on, or <c>null</c>. Said as that: left
    /// to the steps that count rows, the file trained as a label with 0 values and ended in "Cannot train a classifier with only one
    /// class" - advice about the label for a file that has no rows. Only comma- and tab-separated files are read here (a record is
    /// counted as CSV, so a quoted header that spans lines is one), and a file with no header at all is
    /// <see cref="EmptyDataFileRefusal"/>'s. A workbook or Parquet file is read once converted: the converted copy is passed as
    /// <paramref name="dataFile"/> and the file the user named as <paramref name="reportedAs"/>, so the refusal names the user's file
    /// (a header-only workbook otherwise trained as "only one class" - the advice about the label this refusal exists to prevent). A
    /// converted table with no header at all never gets here: <see cref="TabularDataFile.AsCsvAsync"/> refuses it as empty.
    /// </summary>
    public static string? HeaderOnlyDataFileRefusal(string dataFile, string? task, string? reportedAs = null)
    {
        if (DataLoaderFactory.IsDirectoryBased(task) || !File.Exists(dataFile))
            return null;
        if (!dataFile.EndsWith(".csv", StringComparison.OrdinalIgnoreCase) && !dataFile.EndsWith(".tsv", StringComparison.OrdinalIgnoreCase))
            return null;
        try
        {
            // The first record is the header; a record under it is a row unless it is a blank line (TableRows.IsRow: in a table of
            // several columns a line of white space is none, the parser reads it as one empty field).
            string[]? header = null;
            foreach (var record in MLoop.Core.Data.TableRows.ReadRecords(dataFile, includeHeader: true))
            {
                if (header is null)
                {
                    if (record.All(string.IsNullOrWhiteSpace))
                        return null; // no header row at all: EmptyDataFileRefusal's
                    header = record;
                    continue;
                }
                if (header.Length == 1 || record.Length != 1 || !string.IsNullOrWhiteSpace(record[0]))
                    return null;
            }
            return header is null ? null : $"{Path.GetFileName(reportedAs ?? dataFile)} has a header row and no data rows.";
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or CsvHelper.CsvFormatException or CsvHelper.CsvValidationException)
        {
            // A file that cannot be read as a table is reported by the step that reads it.
            return null;
        }
    }

    /// <summary>What to do when <see cref="HeaderOnlyDataFileRefusal"/> is the answer.</summary>
    public const string HeaderOnlyDataFileGuidance =
        "Put the data rows under the header row - or train on another file: mloop train <data-file>";

    /// <summary>What to do when <see cref="EmptyDataFileRefusal"/> is the answer.</summary>
    public const string EmptyDataFileGuidance =
        "Put a header row naming the columns, and the data rows under it, in the file - or train on another file: mloop train <data-file>";

    /// <summary>
    /// Why a table cannot be trained on because two of its columns share a name, or <c>null</c>. A column is found by its name - by the
    /// loader, the saved schema, a prediction's input - so the second of two columns named alike either shadows the first or fails
    /// after the whole search ("An item with the same key has already been added"), and the model it would have made is lost. Empty
    /// names are not counted: an index column has none and is removed. A name written over two lines is read with the break as a space,
    /// and names are compared as the same text however composed and in either letter case: a prediction's columns are found that way, so a
    /// model trained on both <c>x</c> and <c>X</c> was answered from one of them twice.
    /// </summary>
    public static string? DuplicateColumnRefusal(string dataFile, string? task, string? reportedAs = null)
    {
        if (DataLoaderFactory.IsDirectoryBased(task))
            return null;
        var header = HeaderRecord(dataFile);
        if (header is null)
            return null;

        var named = header
            .Select((name, index) => (Name: MLoop.Core.Data.CanonicalText.Nfc(name.Trim()), Position: index + 1))
            .Where(c => c.Name.Length > 0)
            .GroupBy(c => c.Name, StringComparer.OrdinalIgnoreCase)
            .Where(g => g.Count() > 1)
            .ToList();
        if (named.Count == 0)
            return null;
        var said = string.Join("; ", named.Take(3).Select(g => $"{string.Join(" and ", g.Select(c => $"'{c.Name}'").Distinct(StringComparer.Ordinal))} {(g.Select(c => c.Name).Distinct(StringComparer.Ordinal).Count() > 1 ? "are" : "is")} columns {string.Join(", ", g.Select(c => c.Position))}"));
        return $"{Path.GetFileName(reportedAs ?? dataFile)} has columns that share a name: {said}{(named.Count > 3 ? "; …" : "")}. A column is found by its name in either letter case and without the white space around it, so each name must be its own.";
    }

    /// <summary>
    /// The names in the first record of a CSV or TSV file, read in the file's own encoding, a name broken over two lines as one name with
    /// a space; <c>null</c> for another format, a missing or an empty file.
    /// </summary>
    internal static string[]? HeaderRecord(string dataFile)
    {
        var delimiter = dataFile.EndsWith(".tsv", StringComparison.OrdinalIgnoreCase) ? "\t"
            : dataFile.EndsWith(".csv", StringComparison.OrdinalIgnoreCase) ? ","
            : null;
        if (delimiter is null)
            return null;
        try
        {
            using var reader = EncodingDetector.OpenReader(dataFile);
            using var csv = CsvHelper.CsvReader.Create(reader, MLoop.Core.Data.CsvDialect.Reader(hasHeader: false, separator: delimiter[0]));
            return csv.Read()
                ? [.. MLoop.Core.Data.CsvDialect.Record(csv).Select(name => System.Text.RegularExpressions.Regex.Replace(name.TrimStart('\uFEFF'), @"\r\n|\r|\n", " "))]
                : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or FormatException)
        {
            return null;
        }
    }

    /// <summary>What to do when <see cref="LabelColumnRefusal"/> is the answer.</summary>
    public const string LabelColumnGuidance =
        "Name a column of the file exactly as its header spells it: mloop train <data-file> --label <column> (or set the label in mloop.yaml).";

    /// <summary>What to do when <see cref="DuplicateColumnRefusal"/> is the answer.</summary>
    public const string DuplicateColumnGuidance = "Rename one of them in the file, or delete the column you do not need.";

    /// <summary>A refusal and, when there is one, the way out.</summary>
    public sealed record Refusal(string Message, string? Hint = null);

    /// <summary>
    /// Why a text task (text classification, sentence similarity, NER, question answering) cannot train on <paramref name="dataFile"/>,
    /// said before an experiment is made: a column it would read is empty in every row, its text is in letters the pretrained model
    /// cannot read (unless <paramref name="allowUnreadText"/>), a NER row's tags do not match its words, or no column says where an
    /// answer starts — <see cref="MLoop.Core.DeepLearning.TextTaskInput"/>. <c>null</c> for another task or a file this cannot read
    /// (training then says what it finds). <paramref name="reportedAs"/> as in <see cref="LabelColumnRefusal"/>; <paramref name="projectRoot"/>
    /// is where a list file under <c>features:</c> is looked for.
    /// </summary>
    public static Refusal? TextDataRefusal(string dataFile, ModelDefinition definition, bool allowUnreadText, string? reportedAs = null, string? projectRoot = null)
    {
        if (!MLoop.Core.DeepLearning.TextTaskInput.IsTextTask(definition.Task) || string.IsNullOrEmpty(definition.Label) || !File.Exists(dataFile))
            return null;
        var name = Path.GetFileName(reportedAs ?? dataFile);
        // A column with no value in any row is said before the table is read: the reader fails on it with advice about commas.
        if (BlankColumns(dataFile, definition.Label) is [var blank, ..])
            return new Refusal(
                $"'{blank}' is empty in every row of {name}: the model has no text to learn from.",
                "Fill the column with the text to learn from. If the text is in another column, train on that one (mloop.yaml columns: <name>: type: text) and take this one out of the file.");

        Microsoft.ML.IDataView data;
        try
        {
            data = new CsvDataLoader(new Microsoft.ML.MLContext(seed: 0)).LoadData(dataFile, definition.Label, definition.Task);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return null;
        }
        // The columns training will read: those `features:` leaves out are none of them. What an entry matches is the run's to say.
        var overrides = FeatureSelection.Applied(
            ModelTrainingConfig.From(definition, "preflight", dataFile, 0, 0), dataFile, projectRoot ?? Directory.GetCurrentDirectory(), warn: null).ColumnOverrides;
        return MLoop.Core.DeepLearning.TextTaskInput.Refusal(data, definition.Task!, definition.Label, overrides, name, allowUnreadText) is { } problem
            ? new Refusal(problem.Message, problem.Hint)
            : null;
    }

    /// <summary>The columns of a CSV/TSV file, other than <paramref name="label"/>, that hold no value in any row; empty for a file with no rows.</summary>
    private static List<string> BlankColumns(string dataFile, string label)
    {
        if (!dataFile.EndsWith(".csv", StringComparison.OrdinalIgnoreCase) && !dataFile.EndsWith(".tsv", StringComparison.OrdinalIgnoreCase))
            return [];
        try
        {
            using var reader = EncodingDetector.OpenReader(dataFile);
            var separator = dataFile.EndsWith(".tsv", StringComparison.OrdinalIgnoreCase) ? '\t' : ',';
            using var csv = CsvHelper.CsvReader.Create(reader, CsvDialect.Reader(hasHeader: false, separator: separator, trim: true));
            if (!csv.Read())
                return [];
            var header = CsvDialect.Record(csv).Select(h => h.TrimStart('\uFEFF')).ToArray();
            var filled = new bool[header.Length];
            var rows = 0;
            while (csv.Read())
            {
                var record = CsvDialect.Record(csv);
                if (record.All(string.IsNullOrWhiteSpace))
                    continue;
                rows++;
                for (var i = 0; i < header.Length && i < record.Length; i++)
                    filled[i] |= !string.IsNullOrWhiteSpace(record[i]);
            }
            return rows == 0
                ? []
                : [.. header.Where((column, i) => !filled[i] && !string.Equals(column, label, StringComparison.Ordinal))];
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return []; // unreadable as a table: the reader after this says why
        }
    }

    /// <summary>
    /// What a model definition lacks or gets wrong before any data is read: the task absent or not one the
    /// tool knows, a label a supervised task needs, the columns ranking, recommendation and forecasting
    /// need. One answer for <c>mloop train</c> and <c>POST /train</c> — the server used to check none of it,
    /// so a misspelled task was answered 202 and trained as whichever task a predicate happened to match.
    /// </summary>
    public static Refusal? DefinitionRefusal(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        // TrainingRunner.RequiresLabel is the single source for which tasks need a label.
        if (string.IsNullOrEmpty(definition.Task) ||
            (TrainingRunner.LabelColumnMustBeNamed(definition.Task) && string.IsNullOrEmpty(definition.Label)))
            return new Refusal("Task is required. Label is required for supervised tasks. Use --task and <label> arguments, or define them in mloop.yaml");

        // The spelling is already canonical by now (ConfigMerger), so a name that fails here is
        // one no spelling of any known task produces.
        if (!TaskTypes.IsValid(definition.Task))
            return new Refusal($"Invalid task type '{definition.Task}'.", $"Valid options: {TaskTypes.Listed}");

        if (definition.Task.Equals("ranking", StringComparison.OrdinalIgnoreCase) && string.IsNullOrEmpty(definition.GroupColumn))
            return new Refusal("Ranking task requires a group column.", "Name the query column of the file: --group-column <column> (or set 'group_column' in mloop.yaml).");

        if (definition.Task.Equals("recommendation", StringComparison.OrdinalIgnoreCase) &&
            (string.IsNullOrEmpty(definition.UserColumn) || string.IsNullOrEmpty(definition.ItemColumn)))
            return new Refusal("Recommendation task requires a user column and an item column.", "Name them: --user-column <column> --item-column <column> (or set 'user_column' and 'item_column' in mloop.yaml).");

        if (definition.Task.Equals("forecasting", StringComparison.OrdinalIgnoreCase) && (definition.Horizon ?? 0) <= 0)
            return new Refusal("Forecasting task requires horizon > 0. Set 'horizon' in mloop.yaml");

        return null;
    }

    /// <summary>
    /// Why options that shape a table cannot be given to a task that trains on a directory of images — or <c>null</c>. Each would
    /// do nothing there (no rows to sample, merge, drop, analyze or seed), and an option that silently did nothing would leave its
    /// user believing the run was shaped by it. <paramref name="given"/> names the options as the caller spells them.
    /// </summary>
    public static string? TableOnlyOptionsRefusal(string? task, IEnumerable<string> given)
    {
        if (!DataLoaderFactory.IsDirectoryBased(task))
            return null;
        var names = given.ToList();
        return names.Count == 0
            ? null
            : $"{string.Join(", ", names)} shape{(names.Count == 1 ? "s" : "")} a table's rows; '{task}' trains on a directory of images, where {(names.Count == 1 ? "it" : "they")} would do nothing.";
    }

    /// <summary>
    /// The directory a directory-based task trains on (image classification: class subfolders; object
    /// detection: a COCO annotations file plus its images): the path given, resolved against the project, else
    /// the task's convention — <c>datasets/coco</c> for object detection, <c>datasets/images</c> otherwise,
    /// both finally <c>datasets</c>. <c>null</c> when there is none. One answer for <c>mloop train</c> and
    /// <c>POST /train</c>.
    /// </summary>
    public static string? ResolveDirectoryDataset(string task, string? dataFile, string[]? dataPaths, string projectRoot)
    {
        if (!string.IsNullOrWhiteSpace(dataFile))
        {
            var p = ProjectPaths.Resolve(dataFile, projectRoot);
            return Directory.Exists(p) ? p : null;
        }

        if (dataPaths is { Length: > 0 } && !string.IsNullOrWhiteSpace(dataPaths[0]))
        {
            var p = ProjectPaths.Resolve(dataPaths[0], projectRoot);
            return Directory.Exists(p) ? p : null;
        }

        // An anomaly model learns from every picture under its folder, so `datasets/` as a whole is not offered to it: it would
        // take the labelled pictures a reader keeps there to evaluate with, defects included, for normal ones.
        string[][] conventions = IsImageAnomaly(task)
            ? [[ProjectLayout.DatasetsDirectory, "normal"], [ProjectLayout.DatasetsDirectory, "images"]]
            : [[ProjectLayout.DatasetsDirectory, task.Equals("object-detection", StringComparison.OrdinalIgnoreCase) ? "coco" : "images"],
               [ProjectLayout.DatasetsDirectory]];

        foreach (var candidate in conventions.Select(parts => Path.Combine([projectRoot, .. parts])))
        {
            if (Directory.Exists(candidate))
                return candidate;
        }

        return null;
    }

    /// <summary>
    /// Why the directory found for a directory-based task cannot be trained on — not the layout the task reads, no picture, a
    /// class folder with none, a picture that cannot be read, annotations that are not readable COCO JSON, hold no picture or no box, or name a picture that
    /// is not there or a box outside its picture — or <c>null</c> when
    /// it can. Asked before the run is queued, by <c>mloop train</c> and <c>POST /train</c> alike: a wrong folder is a refusal
    /// at the door, not a job that fails seconds later after taking its place in the queue, or a model trained on part of what
    /// was meant. The loaders state the rules; this asks them.
    /// </summary>
    public static Refusal? DirectoryDatasetRefusal(string task, string directory)
    {
        if (task.Equals("object-detection", StringComparison.OrdinalIgnoreCase))
        {
            if (MLoop.Core.Data.YoloDataLoader.IsYoloDirectory(directory))
                return null;
            if (MLoop.Core.Data.CocoDataLoader.AnnotationFileRefusal(directory) is { } noAnnotations)
                return new Refusal(noAnnotations, DirectoryDatasetNotFound(task).Hint);
            return MLoop.Core.Data.CocoDataLoader.ContentProblems(directory) is { } found
                ? new Refusal($"'{found.AnnotationFile}' cannot be trained on as it is: {found.Problems}", found.Fix)
                : null;
        }

        if (task.Equals("image-classification", StringComparison.OrdinalIgnoreCase))
            return MLoop.Core.Data.ImageDirectoryLoader.TrainingRefusal(directory) is { } wrong
                ? new Refusal(wrong.Message, wrong.Hint)
                : null;

        if (IsImageAnomaly(task))
        {
            var normal = MLoop.Core.ImageAnomaly.ImageAnomalyTrainer.ListImages(directory);
            if (normal.Count == 0)
                return new Refusal(
                    $"No pictures in '{directory}' ({MLoop.Core.ImageAnomaly.ImageAnomalyTrainer.ExtensionList}).",
                    "Put pictures of normal items in it, or name another folder: mloop train <folder> --task image-anomaly");
            if (MLoop.Core.Data.PictureFiles.Unreadable(normal) is { } unreadable)
                return new Refusal(unreadable, MLoop.Core.Data.PictureFiles.UnreadableHint);
        }

        return null;
    }

    /// <summary>Why no dataset directory was found for a directory-based task, and where to put one.</summary>
    public static Refusal DirectoryDatasetNotFound(string task) =>
        task.Equals("object-detection", StringComparison.OrdinalIgnoreCase)
            ? new Refusal("Object-detection dataset not found.",
                "Put a COCO annotations.json plus images under datasets/coco/, or pass a directory: mloop train --task object-detection <dir>")
            : IsImageAnomaly(task)
                ? new Refusal("Folder of normal pictures not found.",
                    "Put pictures of normal items under datasets/normal/, or pass a directory: mloop train <folder> --task image-anomaly")
                : new Refusal("Image dataset directory not found.",
                    "Lay images out as datasets/images/<class>/<files>, or pass a directory: mloop train --task image-classification <dir>");

    /// <summary>
    /// Why <paramref name="task"/> cannot train on this machine as it stands — its native runtime has no build for the platform
    /// or is not installed, or an image-anomaly model, or an image classifier trained through an encoder, has no encoder to read
    /// pictures with — or <c>null</c> when nothing is missing. Asked before any work: no experiment is made for a run that cannot start.
    /// </summary>
    public static Refusal? RuntimeRefusal(string task, string? encoderId)
    {
        // An encoder named for a model that reads no picture through one would be ignored — said, not ignored.
        if (!string.IsNullOrWhiteSpace(encoderId) && !IsImageAnomaly(task) && !RuntimeManager.TrainsThroughImageEncoder(task, encoderId))
            return new Refusal(
                $"An image encoder (--encoder, or encoder: in mloop.yaml) is read by image-anomaly and image-classification models; this model's task is {task}.",
                "Leave it out. A text column is read through a text encoder with encoder: under that column in mloop.yaml.");
        // An image classifier trained through an encoder needs the encoder and ONNX Runtime, not its task's own runtime.
        var throughEncoder = RuntimeManager.TrainsThroughImageEncoder(task, encoderId);
        if (!throughEncoder && RuntimeManager.ObstacleFor(task) is { } obstacle)
            return new Refusal(obstacle.Message, obstacle.Hint);
        if (!IsImageAnomaly(task) && !throughEncoder)
            return null;

        var missing = new List<string>();
        if (OnnxRuntimeNative.Unavailable() is { } noRuntime)
            missing.Add(noRuntime);
        if (new MLoop.Core.Embedding.EncoderStore().Resolve(encoderId).Refusal is { } noEncoder)
            missing.Add(noEncoder);
        return missing.Count == 0
            ? null
            : new Refusal($"{TaskTypes.Canonical(task) ?? task}{(throughEncoder ? $" through encoder '{encoderId!.Trim()}'" : "")} cannot train yet.",
                string.Join(" ", missing.Select(m => m.EndsWith('.') ? m : m + ".")));
    }

    /// <summary>
    /// Why a table whose columns are read through a text encoder (<c>encoder:</c> under a column in <c>mloop.yaml</c>) cannot train
    /// yet: ONNX Runtime, which runs every encoder, is not installed, or a named encoder is not installed or reads pictures. Said
    /// before the data is read or an experiment made — the run used to make the experiment and fail when it first embedded the column.
    /// <c>null</c> when no column names an encoder, or all of them can run.
    /// </summary>
    public static Refusal? EncoderColumnsRefusal(ModelDefinition definition)
    {
        var encoded = definition.Columns?
            .Where(column => !string.IsNullOrWhiteSpace(column.Value.Encoder))
            .ToList();
        if (encoded is not { Count: > 0 })
            return null;

        var missing = new List<string>();
        if (OnnxRuntimeNative.Unavailable() is { } noRuntime)
            missing.Add(noRuntime);
        var store = new MLoop.Core.Embedding.EncoderStore();
        foreach (var id in encoded.Select(column => column.Value.Encoder!.Trim()).Distinct(StringComparer.OrdinalIgnoreCase))
            if (store.Resolve(id, MLoop.Core.Embedding.EncoderKind.Text).Refusal is { } noEncoder)
                missing.Add(noEncoder);
        if (missing.Count == 0)
            return null;
        var columns = string.Join(", ", encoded.Select(column => $"'{column.Key}'"));
        return new Refusal(
            $"The text encoder declared on {columns} in mloop.yaml cannot run yet.",
            string.Join(" ", missing.Select(m => m.EndsWith('.') ? m : m + ".")));
    }

    private static bool IsImageAnomaly(string task) =>
        string.Equals(MLoop.Core.Models.TaskTypes.Canonical(task), "image-anomaly", StringComparison.Ordinal);

    /// <summary>The file a job trains on, and what preparing it did.</summary>
    /// <param name="DataFile">The prepared file.</param>
    /// <param name="DroppedMissingLabels">Rows dropped for an empty label.</param>
    public sealed record Prepared(string DataFile, int DroppedMissingLabels);

    /// <summary>
    /// Prepares <paramref name="dataFile"/> for a <c>POST /train</c> job as <c>mloop train</c> prepares its
    /// own: read as a table, multi-line fields flattened, sampled down to <paramref name="maxRows"/>, and
    /// rows without a label dropped where the task drops them. Before this, a job trained on the file as
    /// given — <c>maxRows</c> was recorded and never applied, and an unlabeled row (a logged prediction
    /// nobody gave feedback on) was trained on with an empty label.
    /// </summary>
    /// <exception cref="InvalidOperationException">The label column could not be cleaned.</exception>
    public static async Task<Prepared> PrepareAsync(
        string dataFile, ModelDefinition definition, int? maxRows, string projectRoot)
    {
        ArgumentNullException.ThrowIfNull(definition);
        var file = await TabularDataFile.AsCsvAsync(dataFile);
        // A workbook or Parquet file with a header and no rows is only a table now: said as that, as for a CSV of the same shape.
        if (HeaderOnlyDataFileRefusal(file, definition.Task, reportedAs: dataFile) is { } headerOnlyRefusal)
            throw new InvalidOperationException($"{headerOnlyRefusal} {HeaderOnlyDataFileGuidance}");
        file = CsvDataLoader.FlattenMultiLineQuotedFields(file, reportedAs: dataFile);
        // A label or key column the table does not have is named with the columns it has, as `mloop train` names it - before a later
        // step fails on what is missing in its own words ("Label column 'zz' not found in data").
        if (LabelColumnRefusal(file, definition.Task, definition.Label, reportedAs: dataFile) is { } labelRefusal)
            throw new InvalidOperationException($"{labelRefusal} Send one of them as `labelColumn`.");
        if (KeyColumnsRefusal(file, definition, reportedAs: dataFile) is { } keyRefusal)
            throw new InvalidOperationException($"{keyRefusal.Message} {keyRefusal.Hint}");
        if (WeightColumnRefusal(file, definition, reportedAs: dataFile) is { } weightRefusal)
            throw new InvalidOperationException(weightRefusal.Message);
        if (EventColumnsRefusal(file, definition, reportedAs: dataFile) is { } eventRefusal)
            throw new InvalidOperationException(eventRefusal.Message);
        if (SplitGroupRefusal(file, definition, reportedAs: dataFile) is { } groupRefusal)
            throw new InvalidOperationException(groupRefusal.Hint is null ? groupRefusal.Message : $"{groupRefusal.Message} {groupRefusal.Hint}");
        if (PresentRuleRefusal(file, definition) is { } ruleRefusal)
            throw new InvalidOperationException(ruleRefusal.Message);
        if (SplitTimeRefusal(file, definition, reportedAs: dataFile) is { } timeRefusal)
            throw new InvalidOperationException(timeRefusal.Hint is null ? timeRefusal.Message : $"{timeRefusal.Message} {timeRefusal.Hint}");
        if (LabelRefusal(file, definition, reportedAs: dataFile) is { } unusable)
            throw new InvalidOperationException($"{unusable.Message} {unusable.Hint}");

        if (maxRows is > 0)
            file = await TrainingSample.ApplySamplingIfNeededAsync(
                file, maxRows.Value, definition.Task, definition.Label, explicitStrategy: null, seed: 42, projectRoot);

        if (!DropsMissingLabelsByDefault(definition.Task) || string.IsNullOrEmpty(definition.Label))
            return new Prepared(file, 0);

        var handler = new LabelValueHandler(new CsvHelperImpl(), SilentLogger.Instance);
        var analysis = await handler.AnalyzeLabelColumnAsync(file, definition.Label);
        if (!string.IsNullOrEmpty(analysis.Error) || !analysis.HasMissingValues)
            return new Prepared(file, 0);

        var cleaned = Path.Combine(Path.GetDirectoryName(file)!,
            $"{Path.GetFileNameWithoutExtension(file)}_cleaned{Path.GetExtension(file)}");
        var result = await handler.DropMissingLabelsAsync(file, cleaned, definition.Label);
        if (!result.Success)
            throw new InvalidOperationException($"Failed to drop rows with an empty label '{definition.Label}': {result.Error}");
        return new Prepared(result.OutputPath!, result.DroppedRowCount);
    }

    /// <summary>The refusal when the training data holds one class — no classifier can be trained on it.</summary>
    public const string SingleClassRefusal = "Cannot train a classifier with only one class.";

    /// <summary>What to check when <see cref="SingleClassRefusal"/> is the answer.</summary>
    public const string SingleClassGuidance =
        "Check that --label (or the label in mloop.yaml) names the column you meant, or train on a file that holds more than one class.";

    /// <summary>
    /// The refusal when a binary-classification task is given a label of more than two values, or null. Every trainer of the
    /// search fails on such a label ("Schema mismatch for label column: expected Boolean"), and the run said so only after the
    /// whole first round of trials had failed. Values are compared the way the binary label is read: ignoring case, and as
    /// the same text however it is composed.
    /// </summary>
    public static Refusal? BinaryLabelRefusal(string? task, string label, IEnumerable<string> classNames, string setHere = "`--task`")
    {
        ArgumentNullException.ThrowIfNull(classNames);
        if (!string.Equals(MLoop.Core.Models.TaskTypes.Canonical(task), "binary-classification", StringComparison.Ordinal))
            return null;
        var written = classNames.Select(name => CanonicalText.Nfc(name.Trim())).Distinct(StringComparer.Ordinal).ToList();
        static double? Number(string name) =>
            double.TryParse(name, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var number) ? number : null;
        // Yes/no words are loaded as such in any letter case, and 1, +1 and -1 as numbers (0 beside -1 is a third value); 'yes', 'no' and '-' may be two classes or a missing value.
        var words = MLoop.Core.Models.BinaryLabelVocabulary.AreYesNoWords(written);
        if (written.Count <= 2 || (words && ((written.All(name => Number(name) is not null) && written.Select(Number).Distinct().Count() <= 2) || written.Distinct(StringComparer.OrdinalIgnoreCase).Count() <= 2)))
            return null;
        // One class written several ways (1 and 1.0, good and Good, yes and 1) is no third class, and no trainer takes it for the same one.
        var classes = written.GroupBy(
            name => words ? MLoop.Core.Models.BinaryLabelVocabulary.ClassOf(name, ["0", "1"])?.ToString() ?? name
                : Number(name)?.ToString("R", System.Globalization.CultureInfo.InvariantCulture) ?? name.ToUpperInvariant(), StringComparer.Ordinal).ToList();
        if (classes.Count <= 2)
            return new Refusal($"The label '{label}' writes a class in more than one way: "
                + string.Join("; ", classes.Where(c => c.Count() > 1).Select(c => string.Join(", ", c.Select(name => $"'{name}'"))))
                + ".", "Write each class in one way, and leave the cell empty where the answer is not known.");
        var values = written.Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        var examples = string.Join(", ", values.Take(3).Select(v => $"'{v}'"));
        return new Refusal($"A binary-classification model chooses between two classes, but the label '{label}' holds {values.Count} different values ({examples}{(values.Count > 3 ? ", …" : "")}).", BinaryLabelGuidance(setHere));
    }

    /// <summary>
    /// Whether a run of <paramref name="definition"/> estimates its own time budget from the data (a short probe, then the estimate)
    /// rather than spending a fixed one: no time limit given — not on the command line or in a request (which the definition already
    /// carries), not in mloop.yaml — no trial limit (which bounds the work itself), and a table rather than a directory of images (the
    /// probe samples rows). <c>mloop train</c> and a <c>POST /train</c> job both decide by this; the job used to spend the fixed default of
    /// 300 seconds where the same project's <c>mloop train</c> estimated, and stopped, in seconds.
    /// </summary>
    public static bool EstimatesTheBudget(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        return definition.Training?.TimeLimitSeconds is null
            && definition.Training?.MaxTrials is null
            && !DataLoaderFactory.IsDirectoryBased(definition.Task);
    }

    /// <summary>
    /// What to do about a label of more than two classes, naming first the way to set the task where the run was asked for -
    /// <paramref name="setHere"/>: <c>--task</c> on the command line, the <c>task</c> field of a request. It said only
    /// <c>mloop init --task</c> or mloop.yaml, and the command just run takes <c>--task</c> itself.
    /// </summary>
    private static string BinaryLabelGuidance(string setHere) =>
        "Train it as multiclass-classification if each value is a class, as regression if the label is a number to estimate " +
        $"(set the task with {setHere}, or `task:` in mloop.yaml), or reduce the label to two values.";

    /// <summary>
    /// Why <paramref name="balance"/> cannot be honoured for <paramref name="definition"/>, or null: not a balance
    /// option, a task that is not classification, or a weight column that already decides how often rows count. An
    /// option the run silently ignored would train a model its user believes balanced.
    /// </summary>
    public static string? BalanceConflict(ModelDefinition definition, string? balance)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (ClassBalance.OptionError(balance) is { } optionError)
            return optionError;
        if (string.IsNullOrEmpty(balance) || balance.Equals("none", StringComparison.OrdinalIgnoreCase))
            return null;
        if (!TrainingRunner.IsClassification(definition.Task))
            return DataLoaderFactory.IsDirectoryBased(definition.Task)
                ? $"--balance oversamples whole examples by their one class; '{definition.Task}' labels the boxes in an image, so an image has no single class to balance."
                : $"--balance applies to classification tasks; '{definition.Task}' has no classes to balance.";
        return ModelTrainingConfig.WeightConflict(definition, balance);
    }

    /// <summary>The files a run trains and tests on once its classes are balanced.</summary>
    /// <param name="TrainFile">The (balanced, when balancing applied) training rows.</param>
    /// <param name="TestFile">The held-out rows, split off before balancing; null without a test split.</param>
    /// <param name="Split">The stratified split, when there was one.</param>
    /// <param name="Result">What balancing did.</param>
    public sealed record Balanced(string TrainFile, string? TestFile, CsvSplitter.SplitResult? Split, DataBalancer.BalanceResult Result);

    /// <summary>
    /// Balances <paramref name="dataFile"/> by <paramref name="balance"/> for <c>mloop train</c> and <c>POST /train</c>
    /// alike. With a test split the rows are split (stratified) <b>before</b> balancing and only the train part is
    /// balanced — replicated minority rows in the test part would score the model on copies of what it trained on.
    /// With <paramref name="splitGroup"/> no value of that column is on both sides; with <paramref name="splitTime"/> the test part is the latest rows.
    /// </summary>
    public static Balanced Balance(string dataFile, string label, string balance, double testSplit, string? splitGroup = null, string? splitTime = null)
    {
        var balancer = new DataBalancer();
        if (testSplit <= 0)
        {
            var whole = balancer.Balance(dataFile, label, balance);
            return new Balanced(whole is { Applied: true, BalancedFilePath: { } path } ? path : dataFile, null, null, whole);
        }

        var split = new CsvSplitter().StratifiedSplit(dataFile, label, testSplit, groupColumn: splitGroup, timeColumn: splitTime);
        var result = balancer.Balance(split.TrainFile, label, balance);
        return new Balanced(result is { Applied: true, BalancedFilePath: { } balanced } ? balanced : split.TrainFile,
            split.TestFile, split, result);
    }

    /// <summary>The class distribution of <paramref name="dataFile"/>'s <paramref name="label"/> — what both entry points warn on.</summary>
    public static Task<MLoop.Core.Diagnostics.ClassDistributionResult> ClassesAsync(string dataFile, string label)
        => new MLoop.Core.Diagnostics.ClassDistributionAnalyzer(new CsvHelperImpl()).AnalyzeAsync(dataFile, label);
}
