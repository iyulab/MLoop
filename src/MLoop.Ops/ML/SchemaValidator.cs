using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;

namespace MLoop.Ops.ML;

/// <summary>
/// Validates schema compatibility between model and prediction data
/// </summary>
public class SchemaValidator
{
    private readonly IFileSystemManager _fileSystem;
    private readonly IProjectDiscovery _projectDiscovery;

    public SchemaValidator(IFileSystemManager fileSystem, IProjectDiscovery projectDiscovery)
    {
        _fileSystem = fileSystem;
        _projectDiscovery = projectDiscovery;
    }

    /// <summary>
    /// Checks the prediction data's columns against the input schema recorded when the model was
    /// trained. The model artifact itself is deliberately not consulted — the schema it would expose
    /// describes a featurized view, not the columns a caller supplies.
    /// </summary>
    /// <param name="inputDataPath">Path to the prediction data file</param>
    /// <param name="modelName">Model name for loading experiment data</param>
    /// <param name="experimentId">Experiment ID for loading schema</param>
    /// <param name="shownAs">The name of the file the caller gave, when <paramref name="inputDataPath"/> is a copy made of it</param>
    public async Task<SchemaValidationResult> ValidateAsync(
        string inputDataPath,
        string modelName,
        string? experimentId = null,
        string? shownAs = null)
    {
        var result = new SchemaValidationResult { IsValid = true };

        try
        {
            // Read the input through the same encoding detection every other CSV reader uses
            // (CsvDataLoader/CsvHelper/Predict/Train). Forcing UTF-8 here garbles CP949/EUC-KR
            // headers, producing false "missing column" / "not UTF-8" errors on files that
            // train & predict accept.
            var (readPath, _) = EncodingDetector.ConvertToUtf8WithBom(inputDataPath);

            // Try to load saved schema from experiment metadata
            InputSchemaInfo? savedSchema = null;
            if (!string.IsNullOrEmpty(experimentId))
            {
                try
                {
                    var experimentStore = new ExperimentStore(_fileSystem, _projectDiscovery);
                    var experimentData = await experimentStore.LoadAsync(modelName, experimentId, CancellationToken.None);
                    savedSchema = experimentData?.Config?.InputSchema;
                }
                catch
                {
                    // Continue without saved schema
                }
            }

            // If we have saved schema, use it for validation
            if (savedSchema != null)
            {
                // Checked as the model reads it: a column a prep step renames or makes is not missing from the file.
                string preparedPath;
                try
                {
                    preparedPath = MLoop.Core.Preprocessing.ScoringPrep.Apply(readPath, savedSchema, task: null);
                }
                catch (InvalidDataException ex)
                {
                    return new SchemaValidationResult { IsValid = false, ErrorMessage = ex.Message };
                }
                try
                {
                    var validated = ValidateWithSavedSchema(savedSchema, preparedPath, shownAs ?? Path.GetFileName(inputDataPath));
                    // Beside a refusal it is what to do about it: a column the file lacks may be one a script makes.
                    if (MLoop.Core.Preprocessing.PreprocessScripts.Note(inputDataPath, savedSchema) is { } scripts)
                        (validated.IsValid ? validated.Warnings : validated.Suggestions).Add(scripts);
                    validated.Warnings.AddRange(MLoop.Core.Preprocessing.JoinedTable.Notes(savedSchema));
                    return validated;
                }
                finally
                {
                    if (preparedPath != readPath)
                        MLoop.Core.Data.ScratchFiles.Release(preparedPath);
                }
            }

            // No saved schema: the only honest answer is that nothing was checked.
            //
            // This is reachable only for an experiment whose metadata predates the schema field —
            // training records it unconditionally, on both the tabular and the directory-based path,
            // so nothing this tool produces today arrives here. The alternative once tried, comparing
            // against the model artifact's own schema, cannot work and should not be reintroduced:
            // models are saved without one, and even given one the comparison is against a featurized
            // view where the feature columns have already been folded into a single vector, so present
            // columns read as missing and a label absent by design in prediction data reads as
            // required. Two authorities for the input schema, one of them wrong.
            result.IsValid = true;
            result.ErrorMessage = "Schema validation skipped: this experiment has no saved input schema.";
            result.Suggestions.Add("Retrain the model to record the input schema and enable validation.");
            result.Suggestions.Add("Prediction proceeds unchecked — a column mismatch surfaces as a runtime error instead.");
            return result;
        }
        catch (Exception ex)
        {
            result.IsValid = false;
            var innerMsg = ex.InnerException != null ? $" Inner: {ex.InnerException.Message}" : "";
            result.ErrorMessage = $"Error during schema validation: {ex.Message}{innerMsg}";
            result.Suggestions.Add($"Stack trace: {ex.StackTrace}");
            return result;
        }
    }


    /// <summary>
    /// The column names of a CSV file's first record, <c>null</c> for an empty file. A name written over two lines (a spreadsheet
    /// cell broken with Alt+Enter, quoted) is one name, read as training recorded it: the break is a space, the way the loader
    /// flattens it. Read as lines, such a header was cut in two and every column after the break was "missing".
    /// </summary>
    public static string[]? HeaderOf(string path)
    {
        var record = TableRows.ReadRecords(path, maxRecords: 0, includeHeader: true).FirstOrDefault();
        return record is not { Length: > 0 }
            ? null
            : [.. record.Select(OnOneLine)];
    }

    /// <summary>A column name as the model's schema spells it: one written over several lines is on one, with a space for each break.</summary>
    internal static string OnOneLine(string name) => System.Text.RegularExpressions.Regex.Replace(name, @"\r\n|\r|\n", " ");

    /// <summary>
    /// The columns the model reads (its saved features) that the file has more than once, with the 1-based positions. Names are
    /// compared as the same text however composed; an extra column the model does not read may be repeated freely. A name with white space
    /// around it is another name beside the one without, and the same name when that one is not there.
    /// </summary>
    internal static List<(string Name, List<int> Positions)> FeatureColumnsNamedTwice(InputSchemaInfo savedSchema, string[] inputColumns)
    {
        List<int> PositionsOf(string column, Func<string, string> read) =>
            [.. Enumerable.Range(0, inputColumns.Length)
                .Where(i => string.Equals(MLoop.Core.Data.CanonicalText.Nfc(read(inputColumns[i])), MLoop.Core.Data.CanonicalText.Nfc(column), StringComparison.Ordinal))
                .Select(i => i + 1)];

        return [.. savedSchema.Columns.Where(c => c.Purpose == "Feature")
            .Select(c => (c.Name, Positions: PositionsOf(c.Name, name => name) is { Count: > 0 } exact ? exact : PositionsOf(c.Name, name => name.Trim())))
            .Where(t => t.Positions.Count > 1)];
    }

    /// <summary>
    /// Validates using saved schema information from training
    /// </summary>
    internal static SchemaValidationResult ValidateWithSavedSchema(InputSchemaInfo savedSchema, string inputDataPath, string? shownAs = null)
    {
        var result = new SchemaValidationResult { IsValid = true };

        try
        {
            // inputDataPath is already UTF-8 (caller ran EncodingDetector.ConvertToUtf8WithBom)
            var inputColumns = HeaderOf(inputDataPath);
            if (inputColumns is null)
            {
                result.IsValid = false;
                result.ErrorMessage = "Input file is empty";
                return result;
            }

            // A column the model reads is found by its name; a file with two of that name is read as its last, and nothing said so.
            if (FeatureColumnsNamedTwice(savedSchema, inputColumns) is { Count: > 0 } twice)
            {
                result.IsValid = false;
                result.ErrorMessage = "The file has more than one column with the name of a column the model reads: "
                    + string.Join("; ", twice.Select(t => $"'{t.Name}' is columns {string.Join(", ", t.Positions)}"))
                    + ". Only one of them could be the model's input, and which would be a guess.";
                result.Suggestions.Add("Rename one of them in the file, or delete the one that is not the model's input.");
                return result;
            }

            var missingColumns = new List<string>();
            var extraColumns = new List<string>();
            var potentialEncodingIssues = new List<(string expected, string found)>();
            var unicodeFormTwins = new List<(string expected, string found)>();

            // Check for missing required columns (Features only, not Label)
            foreach (var savedCol in savedSchema.Columns.Where(c => c.Purpose == "Feature"))
            {
                // Use EXACT match for non-ASCII characters (encoding-sensitive)
                var exactMatch = inputColumns.Any(ic => ic == savedCol.Name);

                if (!exactMatch)
                {
                    // Try case-insensitive for ASCII-only columns
                    var caseInsensitiveMatch = inputColumns.FirstOrDefault(ic =>
                        ic.Equals(savedCol.Name, StringComparison.OrdinalIgnoreCase));

                    if (caseInsensitiveMatch != null)
                    {
                        // ASCII column found with different case - OK
                        continue;
                    }

                    // The same text in another Unicode form (decomposed Hangul): found, but not byte for byte
                    var sameText = inputColumns.FirstOrDefault(ic => MLoop.Core.Data.CanonicalText.SameText(ic, savedCol.Name));
                    if (sameText != null)
                    {
                        unicodeFormTwins.Add((savedCol.Name, sameText));
                        missingColumns.Add(savedCol.Name);
                        continue;
                    }

                    // Check for potential encoding issue (garbled characters)
                    var similarColumn = FindSimilarColumnWithEncodingIssue(savedCol.Name, inputColumns);
                    if (similarColumn != null)
                    {
                        potentialEncodingIssues.Add((savedCol.Name, similarColumn));
                    }

                    missingColumns.Add(savedCol.Name);
                }
            }

            // Check for extra columns (warning only) and identify index columns
            var indexColumns = new List<string>();
            foreach (var inputCol in inputColumns)
            {
                if (!savedSchema.Columns.Any(sc => sc.Name == inputCol ||
                    sc.Name.Equals(inputCol, StringComparison.OrdinalIgnoreCase)))
                {
                    if (MLoop.Core.Data.CsvDataLoader.IsLikelyIndexColumn(inputCol))
                        indexColumns.Add(string.IsNullOrWhiteSpace(inputCol) ? "(empty)" : inputCol);
                    else
                        extraColumns.Add(inputCol);
                }
            }

            // Report results
            if (missingColumns.Any())
            {
                result.IsValid = false;
                // A column a prep step makes is missing because the one it is made from is, and that is the one the file can be given.
                missingColumns = [.. missingColumns.SelectMany(name => MLoop.Core.Preprocessing.ScoringPrep
                        .InputColumns(savedSchema, savedSchema.Columns.Where(c => c.Name == name)).Select(c => c.Name)
                        .Where(from => !inputColumns.Contains(from, StringComparer.OrdinalIgnoreCase)).DefaultIfEmpty(name))
                    .Distinct(StringComparer.Ordinal)];
                result.MissingColumns = missingColumns;

                // Enhanced error message with encoding issue detection
                if (unicodeFormTwins.Any())
                {
                    result.ErrorMessage = $"Missing required columns: {string.Join(", ", missingColumns)}\n\n" +
                        UnicodeFormNote(unicodeFormTwins);
                    result.Suggestions.Add("✅ Solution: save the file with its text composed (NFC), e.g. " +
                        "python3 -c \"import sys,unicodedata as u; sys.stdout.write(u.normalize('NFC', sys.stdin.read()))\" < in.csv > out.csv");
                }
                else if (potentialEncodingIssues.Any())
                {
                    result.ErrorMessage = $"Missing required columns: {string.Join(", ", missingColumns)}\n\n" +
                        "⚠️ Encoding issue detected:\n" +
                        string.Join("\n", potentialEncodingIssues.Select(p =>
                            $"  Expected: '{p.expected}' → Found: '{p.found}'"));

                    result.Suggestions.Add("❌ CSV file is not UTF-8 encoded.");
                    result.Suggestions.Add("✅ Solution: Convert file to UTF-8 or add UTF-8 BOM.");
                }
                else
                {
                    result.ErrorMessage = $"Missing required columns: {string.Join(", ", missingColumns)}";
                    result.Suggestions.Add(
                        $"Add the missing column(s) to {shownAs ?? Path.GetFileName(inputDataPath)}, spelled as in the training data, " +
                        "or predict on a file that has them");
                }
            }
            else if (indexColumns.Any() || extraColumns.Any())
            {
                // Extra columns are ok, just warn
                result.IsValid = true;
                if (indexColumns.Any())
                {
                    result.Suggestions.Add($"Note: Index column(s) detected (auto-removed): {string.Join(", ", indexColumns)}");
                    result.Suggestions.Add("💡 When writing a CSV from pandas, prefer index=False.");
                }
                if (extraColumns.Any())
                {
                    result.Suggestions.Add($"Note: Extra columns found (will be ignored): {string.Join(", ", extraColumns)}");
                }
            }

            result.Warnings.AddRange(ColumnsWhoseValuesNoLongerReadAsTheirTrainedType(
                savedSchema, inputColumns, inputDataPath));

            return result;
        }
        catch (Exception ex)
        {
            result.IsValid = false;
            result.ErrorMessage = $"Error during schema validation: {ex.Message}";
            return result;
        }
    }

    /// <summary>
    /// What a command that scores <paramref name="dataPath"/> without validating it first says about cells the model reads as missing,
    /// since they are not of the type their column was trained as, and about scripts that changed the training values. Empty where the experiment
    /// recorded no schema, or the file is one the scoring itself refuses.
    /// </summary>
    public static IReadOnlyList<string> ReadingNotes(string dataPath, InputSchemaInfo? savedSchema)
    {
        if (savedSchema is null)
            return [];

        var (readPath, _) = EncodingDetector.ConvertToUtf8WithBom(dataPath);
        string prepared;
        try
        {
            prepared = MLoop.Core.Preprocessing.ScoringPrep.Apply(readPath, savedSchema, task: null);
        }
        catch (InvalidDataException)
        {
            return [];
        }
        try
        {
            List<string> notes = HeaderOf(prepared) is { } header ? ColumnsWhoseValuesNoLongerReadAsTheirTrainedType(savedSchema, header, prepared) : [];
            if (MLoop.Core.Preprocessing.PreprocessScripts.Note(dataPath, savedSchema) is { } scripts)
                notes.Add(scripts);
            return notes;
        }
        finally
        {
            if (prepared != readPath)
                MLoop.Core.Data.ScratchFiles.Release(prepared);
        }
    }

    /// <summary>
    /// How many data rows the type check reads. Enough to catch a column that changed type without
    /// making validation proportional to file size — a mistyped column is a property of how the
    /// file was produced, so it shows up at the top or not at all.
    /// </summary>
    private const int TypeCheckSampleRows = 200;

    /// <summary>
    /// Feature columns the saved schema records as a type their values in this file no longer read
    /// as, described one per line.
    /// </summary>
    /// <remarks>
    /// The validator has always read the header and never a value, so a column whose contents
    /// changed type passed and the run failed later inside the pipeline — with a message about a
    /// feature vector being <c>Vector&lt;Single, 2&gt;</c> where <c>Vector&lt;Single, 3&gt;</c> was
    /// expected. The saved schema knows which column it was the whole time. This is a warning, not
    /// a rejection: the loader coerces to the trained type and the run may still be what the user
    /// wants, so the decision stays theirs — they just get to make it knowing.
    /// </remarks>
    internal static List<string> ColumnsWhoseValuesNoLongerReadAsTheirTrainedType(
        InputSchemaInfo savedSchema, string[] inputColumns, string inputDataPath)
    {
        var checkable = savedSchema.Columns
            .Where(c => c.Purpose == "Feature")
            .Select(c => (Column: c, Index: Array.FindIndex(inputColumns,
                ic => ic.Equals(c.Name, StringComparison.OrdinalIgnoreCase))))
            .Where(x => x.Index >= 0)
            .ToArray();

        if (checkable.Length == 0)
            return [];

        var disagreements = checkable.ToDictionary(x => x.Column.Name, _ => (Count: 0, Sample: (string?)null));
        var rowsRead = 0;

        // Records, not lines: a quoted field with line breaks is one record, and the pieces of it are no row.
        foreach (var fields in TableRows.ReadRecords(inputDataPath, TypeCheckSampleRows))
        {
            rowsRead++;

            foreach (var (column, index) in checkable)
            {
                if (index >= fields.Length)
                    continue;

                var value = fields[index];
                if (SchemaDataTypes.ValueReadsAs(column.DataType, value))
                    continue;

                var (count, sample) = disagreements[column.Name];
                disagreements[column.Name] = (count + 1, sample ?? value);
            }
        }

        return
            [.. from entry in disagreements
                where entry.Value.Count > 0
                let column = checkable.First(c => c.Column.Name == entry.Key).Column
                select $"Column '{entry.Key}' was trained as {column.DataType}, but "
                     + $"{entry.Value.Count} of the first {rowsRead} rows do not read as that "
                     + $"(e.g. '{entry.Value.Sample}'). Those values load as missing."];
    }

    /// <summary>
    /// Find similar column name that might have encoding issues
    /// </summary>
    /// <summary>
    /// Why a column the file visibly has is reported missing: its name is the same text written in another Unicode form, so
    /// the two look identical and differ in their bytes.
    /// </summary>
    internal static string UnicodeFormNote(IEnumerable<(string expected, string found)> twins) =>
        "⚠️ Same text, different Unicode form: the file has the column, but not spelled the way training saw it " +
        "(Hangul composed as syllables, NFC, or decomposed into jamo, NFD — they look identical):\n" +
        string.Join("\n", twins.Select(t => $"  Expected: '{t.expected}' ({Describe(t.expected)}) → Found: '{t.found}' ({Describe(t.found)})"));

    private static string Describe(string text) =>
        MLoop.Core.Data.CanonicalText.Nfc(text) == text ? "composed" : "decomposed";

    private static string? FindSimilarColumnWithEncodingIssue(string expectedName, string[] inputColumns)
    {
        // Check if expected name contains non-ASCII characters (Korean, Japanese, Chinese, etc.)
        bool hasNonAscii = expectedName.Any(c => c > 127);

        if (!hasNonAscii)
            return null; // ASCII columns don't have encoding issues

        // Look for columns with similar length (±2 chars) that might be garbled
        foreach (var inputCol in inputColumns)
        {
            int lengthDiff = Math.Abs(inputCol.Length - expectedName.Length);

            // Garbled UTF-8 text often has similar length
            if (lengthDiff <= 2)
            {
                // Check if input column has replacement characters or garbled bytes
                if (inputCol.Contains('\uFFFD') || // Replacement character
                    inputCol.Any(c => c > 127 && c < 256)) // Latin-1/CP949 range
                {
                    return inputCol;
                }
            }
        }

        return null;
    }
}

/// <summary>
/// Result of schema validation
/// </summary>
public class SchemaValidationResult
{
    public bool IsValid { get; set; }
    public string? ErrorMessage { get; set; }
    public List<string> MissingColumns { get; set; } = new();
    public List<string> Suggestions { get; set; } = new();

    /// <summary>
    /// Findings that do not make the data unusable but that the caller should say out loud —
    /// today, a column whose values no longer read as the type training fitted on.
    /// </summary>
    /// <remarks>
    /// Separate from <see cref="Suggestions"/> because those are only rendered when validation
    /// fails, and the whole point of this list is that validation passes. A column that changed
    /// type is not a missing column: the run continues, the loader coerces, and what the user needs
    /// is to be told which column it was — before the failure downstream, which names a feature
    /// vector's width rather than a column.
    /// </remarks>
    public List<string> Warnings { get; set; } = new();
}
