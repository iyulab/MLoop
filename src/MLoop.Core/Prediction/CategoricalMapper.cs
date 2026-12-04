using MLoop.Core.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Prediction;

/// <summary>
/// Handles categorical value mapping and preprocessing for prediction
/// Ensures prediction data categorical values match training data values
/// </summary>
public class CategoricalMapper
{
    public enum UnknownValueStrategy
    {
        /// <summary>
        /// The default: a value training never saw is read as missing (no category on), whatever share of the file it is —
        /// a row's answer does not depend on the rows around it. A share of 30% or more is said as a likely data problem.
        /// </summary>
        Auto,

        /// <summary>
        /// Throw error when unknown categorical value is encountered
        /// </summary>
        Error,

        /// <summary>
        /// Replace unknown values with the most frequent value from training
        /// </summary>
        UseMostFrequent,

        /// <summary>
        /// Replace unknown values with empty string (ML.NET will handle as missing)
        /// </summary>
        UseMissing
    }

    public class MappingResult
    {
        public bool Success { get; set; }
        public List<string> UnknownValues { get; set; } = new();
        public Dictionary<string, List<string>> UnknownValuesByColumn { get; set; } = new();
        public string? ErrorMessage { get; set; }
        public string? TempFilePath { get; set; }
        public UnknownValueStrategy? AppliedStrategy { get; set; }
        public double UnknownValueRatio { get; set; }
        public string? StrategyReason { get; set; }
    }

    /// <summary>
    /// Preprocesses categorical values in prediction data to match training schema
    /// </summary>
    public MappingResult PreprocessPredictionData(
        string predictionDataPath,
        InputSchemaInfo trainedSchema,
        UnknownValueStrategy strategy = UnknownValueStrategy.Auto)
    {
        var result = new MappingResult { Success = true };

        try
        {
            // Flatten multiline quoted fields before line-by-line processing
            predictionDataPath = CsvDataLoader.FlattenMultiLineQuotedFields(predictionDataPath);

            // Read prediction data with UTF-8 encoding
            var lines = File.ReadAllLines(predictionDataPath, System.Text.Encoding.UTF8);
            if (lines.Length == 0)
            {
                result.Success = false;
                result.ErrorMessage = "Prediction data file is empty";
                return result;
            }

            // If Auto strategy, analyze and select optimal strategy
            if (strategy == UnknownValueStrategy.Auto)
            {
                return AutoSelectStrategy(predictionDataPath, trainedSchema, lines);
            }

            var header = lines[0];
            var columnNames = CsvFieldParser.ParseFields(header);
            var dataLines = lines.Skip(1).ToArray();

            // Build column index mapping for categorical columns
            var categoricalColumns = new Dictionary<int, ColumnSchema>();

            foreach (var schemaCol in trainedSchema.Columns)
            {
                if (schemaCol.DataType == SchemaDataTypes.Categorical &&
                    schemaCol.Purpose == "Feature" &&
                    schemaCol.CategoricalValues != null)
                {
                    var colIndex = Array.IndexOf(columnNames, schemaCol.Name);
                    if (colIndex >= 0)
                    {
                        categoricalColumns[colIndex] = schemaCol;
                    }
                }
            }

            // If no categorical columns, no preprocessing needed
            if (!categoricalColumns.Any())
            {
                result.TempFilePath = predictionDataPath;
                return result;
            }

            // Process each data line
            var processedLines = new List<string> { header };
            var unknownValuesByColumn = new Dictionary<string, HashSet<string>>();
            var trainedForms = TrainedForms(categoricalColumns.Values);

            foreach (var line in dataLines)
            {
                var values = CsvFieldParser.ParseFields(line);
                var processedValues = new string[values.Length];
                Array.Copy(values, processedValues, values.Length);

                foreach (var (colIndex, schemaCol) in categoricalColumns)
                {
                    if (colIndex < values.Length)
                    {
                        var value = values[colIndex].Trim();

                        // The same text in another Unicode form (decomposed Hangul) is the value training saw.
                        if (!string.IsNullOrEmpty(value) && trainedForms[schemaCol].Resolve(value) is { } trained && trained != value)
                            processedValues[colIndex] = trained;

                        // Check if value exists in training schema
                        if (!string.IsNullOrEmpty(value) &&
                            trainedForms[schemaCol].Resolve(value) is null)
                        {
                            // Track unknown value
                            if (!unknownValuesByColumn.ContainsKey(schemaCol.Name))
                            {
                                unknownValuesByColumn[schemaCol.Name] = new HashSet<string>();
                            }
                            unknownValuesByColumn[schemaCol.Name].Add(value);

                            // Apply strategy
                            switch (strategy)
                            {
                                case UnknownValueStrategy.Error:
                                    // Will report error after processing all lines
                                    break;

                                case UnknownValueStrategy.UseMostFrequent:
                                    // Use first value (after sorting, it's consistent)
                                    processedValues[colIndex] = schemaCol.CategoricalValues![0];
                                    break;

                                case UnknownValueStrategy.UseMissing:
                                    // Replace with empty (ML.NET handles as missing)
                                    processedValues[colIndex] = "";
                                    break;
                            }
                        }
                    }
                }

                processedLines.Add(CsvFieldParser.FormatLine(processedValues));
            }

            // Report unknown values if found
            if (unknownValuesByColumn.Any())
            {
                result.UnknownValuesByColumn = unknownValuesByColumn
                    .ToDictionary(
                        kvp => kvp.Key,
                        kvp => kvp.Value.OrderBy(v => v, StringComparer.Ordinal).ToList());

                result.UnknownValues = unknownValuesByColumn
                    .SelectMany(kvp => kvp.Value.Select(v => $"{kvp.Key}={v}"))
                    .OrderBy(v => v, StringComparer.Ordinal)
                    .ToList();

                if (strategy == UnknownValueStrategy.Error)
                {
                    result.Success = false;
                    result.ErrorMessage = BuildUnknownValueErrorMessage(result.UnknownValuesByColumn, trainedSchema);
                    return result;
                }
            }

            // Write processed data to temporary file with UTF-8 encoding
            var tempFile = Path.GetTempFileName();
            File.WriteAllLines(tempFile, processedLines, System.Text.Encoding.UTF8);
            result.TempFilePath = tempFile;

            return result;
        }
        catch (Exception ex)
        {
            result.Success = false;
            result.ErrorMessage = $"Error preprocessing categorical data: {ex.Message}";
            return result;
        }
    }

    /// <summary>
    /// The file at <paramref name="path"/> with every value of a column the model knows as categories — a categorical feature,
    /// or the label when its classes were recorded — written in the spelling the model was trained on, when the file writes the
    /// same text in another Unicode form (see <see cref="CanonicalText"/>). Returns <paramref name="path"/> itself when no value
    /// needs it, and otherwise a new UTF-8 file that changes only those values: a value training never saw, a blank line and every
    /// other field stay as written.
    /// </summary>
    /// <remarks>
    /// A model matches a category by its bytes, so a composed file scored by a model trained on decomposed text (or the
    /// reverse) reads every category as unseen — and a metric falls with nothing said. This is the step every reader that scores
    /// a file takes (<see cref="InferenceDataPreprocessor.Prepare"/>); it does not decide what an unseen value becomes.
    /// </remarks>
    public static string SpelledAsTrained(string path, InputSchemaInfo trainedSchema)
    {
        var lines = File.ReadAllLines(path, System.Text.Encoding.UTF8);
        if (lines.Length < 2)
            return path;

        var header = CsvFieldParser.ParseFields(lines[0]);
        var columns = new Dictionary<int, TrainedValues>();
        foreach (var schemaCol in trainedSchema.Columns)
        {
            if (schemaCol.CategoricalValues is not { Count: > 0 } values
                || schemaCol.Purpose is not ("Feature" or "Label")
                || (schemaCol.Purpose == "Feature" && schemaCol.DataType != SchemaDataTypes.Categorical))
                continue;
            var index = Array.IndexOf(header, schemaCol.Name);
            if (index >= 0)
                columns[index] = new TrainedValues(values);
        }
        if (columns.Count == 0)
            return path;

        var changed = false;
        for (var i = 1; i < lines.Length; i++)
        {
            if (lines[i].Length == 0)
                continue;
            var fields = CsvFieldParser.ParseFields(lines[i]);
            var lineChanged = false;
            foreach (var (index, trained) in columns)
            {
                if (index >= fields.Length)
                    continue;
                var value = fields[index].Trim();
                if (value.Length > 0 && trained.Resolve(value) is { } spelled && spelled != value)
                {
                    fields[index] = spelled;
                    lineChanged = true;
                }
            }
            if (lineChanged)
            {
                lines[i] = CsvFieldParser.FormatLine(fields);
                changed = true;
            }
        }
        if (!changed)
            return path;

        var respelled = ScratchFiles.New("mloop_spelled_", ".csv");
        File.WriteAllLines(respelled, lines, new System.Text.UTF8Encoding(true));
        return respelled;
    }

    /// <summary>What each categorical column was trained on, ready to match a value as text (see <see cref="CanonicalText"/>).</summary>
    private static Dictionary<ColumnSchema, TrainedValues> TrainedForms(IEnumerable<ColumnSchema> columns)
        => columns.ToDictionary(c => c, c => new TrainedValues(c.CategoricalValues!));

    private sealed class TrainedValues(IReadOnlyList<string> values)
    {
        private readonly HashSet<string> _exact = new(values);
        private readonly Dictionary<string, string> _byNfc = CanonicalText.LookupByNfc(values);

        /// <summary>The trained spelling of <paramref name="value"/>, or null when training never saw it.</summary>
        public string? Resolve(string value) => CanonicalText.Resolve(_exact, _byNfc, value);
    }

    private string BuildUnknownValueErrorMessage(
        Dictionary<string, List<string>> unknownValuesByColumn,
        InputSchemaInfo trainedSchema)
    {
        var message = "Categorical values in prediction data do not match training data:\n\n";

        foreach (var (columnName, unknownValues) in unknownValuesByColumn)
        {
            var schemaCol = trainedSchema.Columns.First(c => c.Name == columnName);

            message += $"Column '{columnName}':\n";
            message += $"  Unknown values: {string.Join(", ", unknownValues.Take(10))}";

            if (unknownValues.Count > 10)
            {
                message += $" ... and {unknownValues.Count - 10} more";
            }

            message += $"\n  Expected values ({schemaCol.UniqueValueCount} total): ";
            message += string.Join(", ", schemaCol.CategoricalValues!.Take(5));

            if (schemaCol.CategoricalValues!.Count > 5)
            {
                message += $" ... and {schemaCol.CategoricalValues.Count - 5} more";
            }

            message += "\n\n";
        }

        message += "Solutions:\n";
        message += "1. Ensure prediction data uses same categorical values as training data\n";
        message += "2. Retrain model with more diverse training data\n";
        message += "3. Use --unknown-strategy option to handle unknown values:\n";
        message += "   mloop predict data.csv --unknown-strategy use-missing   (replace with empty)\n";
        message += "   mloop predict data.csv --unknown-strategy use-most-frequent   (replace with most common value)\n";
        message += "   mloop predict data.csv --unknown-strategy auto   (auto-select based on ratio, default)\n";

        return message;
    }

    /// <summary>
    /// Automatically selects the best strategy based on unknown value analysis
    /// </summary>
    private MappingResult AutoSelectStrategy(
        string predictionDataPath,
        InputSchemaInfo trainedSchema,
        string[] lines)
    {
        var header = lines[0];
        var columnNames = CsvFieldParser.ParseFields(header);
        var dataLines = lines.Skip(1).ToArray();

        // Build column index mapping for categorical columns
        var categoricalColumns = new Dictionary<int, ColumnSchema>();
        foreach (var schemaCol in trainedSchema.Columns)
        {
            if (schemaCol.DataType == SchemaDataTypes.Categorical &&
                schemaCol.Purpose == "Feature" &&
                schemaCol.CategoricalValues != null)
            {
                var colIndex = Array.IndexOf(columnNames, schemaCol.Name);
                if (colIndex >= 0)
                {
                    categoricalColumns[colIndex] = schemaCol;
                }
            }
        }

        // Calculate unknown value statistics
        int totalCategoricalValues = 0;
        int unknownValueCount = 0;
        var trainedForms = TrainedForms(categoricalColumns.Values);

        foreach (var line in dataLines)
        {
            var values = CsvFieldParser.ParseFields(line);

            foreach (var (colIndex, schemaCol) in categoricalColumns)
            {
                if (colIndex < values.Length)
                {
                    var value = values[colIndex].Trim();
                    if (!string.IsNullOrEmpty(value))
                    {
                        totalCategoricalValues++;

                        if (trainedForms[schemaCol].Resolve(value) is null)
                        {
                            unknownValueCount++;
                        }
                    }
                }
            }
        }

        // Calculate unknown ratio
        double unknownRatio = totalCategoricalValues > 0
            ? (double)unknownValueCount / totalCategoricalValues
            : 0;

        // One rule whatever the share: an unseen value is read as missing. The share used to choose the strategy,
        // so a row's answer moved with the rows around it, and a single-row file (the shape a served request has) was
        // refused. A large share is said as a likely data problem; it no longer changes an answer.
        var selectedStrategy = UnknownValueStrategy.UseMissing;
        var reason = unknownRatio >= 0.30
            ? $"{unknownRatio:P2} of the categorical values were not seen in training - read as missing; a share this high suggests the data is not what the model was trained on"
            : $"{unknownRatio:P2} of the categorical values were not seen in training - read as missing";

        // Process with selected strategy
        var result = PreprocessPredictionData(predictionDataPath, trainedSchema, selectedStrategy);

        // Add auto-selection metadata
        result.AppliedStrategy = selectedStrategy;
        result.UnknownValueRatio = unknownRatio;
        result.StrategyReason = reason;

        return result;
    }

    /// <summary>
    /// Validates categorical values without modifying the data
    /// </summary>
    public MappingResult ValidateCategoricalValues(
        string predictionDataPath,
        InputSchemaInfo trainedSchema)
    {
        return PreprocessPredictionData(predictionDataPath, trainedSchema, UnknownValueStrategy.Error);
    }
}
