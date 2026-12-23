using System.Text.Json.Serialization;

namespace MLoop.Core.Models;

/// <summary>
/// Input schema information captured during training
/// </summary>
public class InputSchemaInfo
{
    public required List<ColumnSchema> Columns { get; init; }
    public required DateTime CapturedAt { get; init; }

    /// <summary>
    /// The <c>prep:</c> steps training applied to its file before the model read it (<see cref="Preprocessing.ScoringPrep"/>), a fill by a statistic
    /// kept as the value it came to. Empty when there were none; null on an experiment recorded before the field existed.
    /// </summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<Preprocessing.PrepStep>? PrepSteps { get; set; }

    /// <summary>
    /// The project's preprocessing scripts, when they changed values of the training file (<see cref="Preprocessing.PreprocessScripts"/>): scoring does
    /// not run them, and says so. Null when there were none or they only left rows or columns out.
    /// </summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<Preprocessing.ScriptRecord>? PreprocessScripts { get; set; }

    /// <summary>
    /// For an experiment that recorded no steps (<see cref="PrepSteps"/> is null): the steps its project declares now, the nearest there is to what
    /// training applied. Set when the record is loaded, never written.
    /// </summary>
    [JsonIgnore]
    public IReadOnlyList<Preprocessing.PrepStep>? DeclaredPrepSteps { get; set; }

    /// <summary>The steps to apply to rows the model scores.</summary>
    [JsonIgnore]
    public IReadOnlyList<Preprocessing.PrepStep> StepsForScoring => PrepSteps ?? DeclaredPrepSteps ?? [];

    /// <summary>
    /// This schema with <paramref name="columns"/> recorded as <c>Ignore</c>: columns the trainer read,
    /// like the label, that a prediction does not supply — a question-answering answer's start position.
    /// Left as <c>Feature</c>, prediction refused every file without them.
    /// </summary>
    public InputSchemaInfo WithTrainingOnly(IReadOnlyCollection<string> columns) => new()
    {
        CapturedAt = CapturedAt,
        PrepSteps = PrepSteps,
        DeclaredPrepSteps = DeclaredPrepSteps,
        PreprocessScripts = PreprocessScripts,
        Columns = Columns
            .Select(c => columns.Contains(c.Name, StringComparer.OrdinalIgnoreCase) && c.Purpose == "Feature"
                ? new ColumnSchema
                {
                    Name = c.Name,
                    DataType = c.DataType,
                    Purpose = "Ignore",
                    CategoricalValues = c.CategoricalValues,
                    UniqueValueCount = c.UniqueValueCount,
                    MajorityClassRatio = c.MajorityClassRatio,
                    ClassSpellings = c.ClassSpellings,
                    ReadByName = c.ReadByName,
                    ReadAsText = c.ReadAsText,
                }
                : c)
            .ToList()
    };

    /// <summary>
    /// This schema with <paramref name="columns"/> marked <see cref="ColumnSchema.ReadByName"/>: the columns a
    /// featurizer in the model's own pipeline names (a prep step's normalize or fill-missing), which training
    /// loaded as columns of their own rather than as slots of the merged feature vector.
    /// </summary>
    public InputSchemaInfo WithReadByName(IReadOnlyCollection<string> columns) => new()
    {
        CapturedAt = CapturedAt,
        PrepSteps = PrepSteps,
        DeclaredPrepSteps = DeclaredPrepSteps,
        PreprocessScripts = PreprocessScripts,
        Columns = Columns
            .Select(c => columns.Contains(c.Name, StringComparer.OrdinalIgnoreCase) && c.Purpose == "Feature"
                ? new ColumnSchema
                {
                    Name = c.Name,
                    DataType = c.DataType,
                    Purpose = c.Purpose,
                    CategoricalValues = c.CategoricalValues,
                    UniqueValueCount = c.UniqueValueCount,
                    MajorityClassRatio = c.MajorityClassRatio,
                    ClassSpellings = c.ClassSpellings,
                    ReadByName = true,
                    ReadAsText = c.ReadAsText,
                }
                : c)
            .ToList()
    };

    /// <summary>The names of the columns the model reads by their own name (<see cref="ColumnSchema.ReadByName"/>).</summary>
    [JsonIgnore]
    public IEnumerable<string> ReadByNameColumns => Columns.Where(c => c.ReadByName).Select(c => c.Name);
}

/// <summary>
/// Individual column schema information
/// </summary>
public class ColumnSchema
{
    public required string Name { get; init; }
    public required string DataType { get; init; }
    public required string Purpose { get; init; } // "Label", "Feature", "Ignore", "Exclude"

    /// <summary>
    /// For categorical columns: list of all unique values seen during training
    /// This is critical for preventing dimension mismatch during prediction
    /// </summary>
    public List<string>? CategoricalValues { get; init; }

    /// <summary>
    /// Total number of unique values (for validation)
    /// </summary>
    public int? UniqueValueCount { get; init; }

    /// <summary>
    /// For a classification <b>label</b>: the share of rows belonging to its most common class —
    /// the accuracy a model reaches by always predicting that class and learning nothing (the
    /// no-information rate).
    /// <para>
    /// Recorded so the promotion quality gate has a baseline that means something on imbalanced
    /// data: <c>1/UniqueValueCount</c> only describes random guessing, which is a far weaker
    /// opponent than the majority class whenever the classes are not balanced.
    /// </para>
    /// <para>
    /// Null when it was not measured — a regression task, a schema written before this field existed, or one
    /// written before classes spelled as numbers were counted. Consumers must treat null as "unknown", never as zero.
    /// </para>
    /// </summary>
    public double? MajorityClassRatio { get; init; }

    /// <summary>
    /// For a classification <b>label</b> the loader reads as a value rather than as text — class numbers
    /// (<c>1.0</c>, <c>2.0</c>), or yes/no words written several ways (<c>yes</c>, <c>YES</c>): each class as the
    /// data wrote it, by its most common spelling. The model keeps only the value, so this is what an answer is
    /// written back from. Null for a label read as text (its classes are its spellings) and for a schema written
    /// before this field existed.
    /// </summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? ClassSpellings { get; init; }

    /// <summary>
    /// The model's pipeline reads this column by its own name — a prep step's featurizer (normalize, fill-missing
    /// mean) names it — so training loaded it as a column of its own, not as a slot of the merged feature vector,
    /// and every reader after training must load it that way too. A property of training, not of the file
    /// being read. False for a schema written before this field existed, which is how those models were read.
    /// </summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool ReadByName { get; init; }

    /// <summary>
    /// Training loaded this category as text although its every value is a yes/no word — the column has an empty cell, which a boolean
    /// cannot hold, or was declared a category — so every reader after training must load it as text too. False for a schema written
    /// before this field existed, whose yes/no words are read as a boolean (<see cref="SchemaDataTypes.FeatureLoadKind"/>).
    /// </summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool ReadAsText { get; init; }
}
