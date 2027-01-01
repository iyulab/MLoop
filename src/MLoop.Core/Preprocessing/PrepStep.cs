using System.ComponentModel;
using System.Text.Json.Serialization;
using YamlDotNet.Serialization;

namespace MLoop.Core.Preprocessing;

/// <summary>
/// A single preprocessing step defined in mloop.yaml.
/// Each step maps to a FilePrepper DataPipeline operation.
/// </summary>
/// <remarks>
/// The value-typed options are written to mloop.yaml only when they differ from their default — a step reads
/// as what it was given, not as every option of every step type. Each default is declared once, on the
/// property (<see cref="DefaultValueAttribute"/>), so the writer and the initializer cannot disagree.
/// </remarks>
public class PrepStep
{
    /// <summary>
    /// Step type: fill-missing, normalize, remove-columns, rename-columns,
    /// replace-values, drop-duplicates, extract-date, parse-datetime, filter-rows, scale, join-aggregate
    /// </summary>
    /// <remarks>Empty, never null, when a configuration declares a step without one: a reader leaves an absent key unset.</remarks>
    public required string Type { get; set => field = value ?? ""; } = "";

    /// <summary>
    /// Target columns (for multi-column operations like fill-missing, normalize)
    /// </summary>
    public List<string>? Columns { get; set; }

    /// <summary>
    /// Target column (for single-column operations like extract-date, parse-datetime)
    /// </summary>
    public string? Column { get; set; }

    /// <summary>
    /// Method parameter (e.g., fill-missing: mean/median/mode/forward/backward/constant,
    /// normalize: min-max/z-score/robust, scale: min-max/z-score/robust,
    /// rolling and resample: mean/min/max/sum/count/std/var/median/first/last — <see cref="PrepStepRules.AggregationMethods"/>)
    /// </summary>
    public string? Method { get; set; }

    /// <summary>
    /// Date features to extract (year, month, day, hour, minute, day_of_week, day_of_year, week_of_year, quarter)
    /// </summary>
    public List<string>? Features { get; set; }

    /// <summary>
    /// Whether to remove the original column after transformation
    /// </summary>
    [YamlMember(DefaultValuesHandling = DefaultValuesHandling.OmitDefaults)]
    public bool RemoveOriginal { get; set; }

    /// <summary>
    /// Key columns for deduplication
    /// </summary>
    public List<string>? KeyColumns { get; set; }

    /// <summary>
    /// Whether to keep first occurrence when deduplicating (default: true)
    /// </summary>
    [YamlMember(DefaultValuesHandling = DefaultValuesHandling.OmitDefaults)]
    [DefaultValue(true)]
    public bool KeepFirst { get; set; } = true;

    /// <summary>
    /// DateTime format string for parse-datetime, and for extract-date when its dates are not in a form read without one
    /// </summary>
    public string? Format { get; set; }

    /// <summary>
    /// Output column name for transformed data
    /// </summary>
    public string? OutputColumn { get; set; }

    /// <summary>
    /// Constant value for fill-missing with method: constant
    /// </summary>
    public string? Value { get; set; }

    /// <summary>
    /// The cells replace-values looks for: a number in any spelling (<c>99</c> is also <c>99.0</c>), any other text as it is written.
    /// </summary>
    public List<string>? Values { get; set; }

    /// <summary>
    /// What replace-values writes in their place; without it the cell becomes empty, a missing value.
    /// </summary>
    public string? To { get; set; }

    /// <summary>
    /// Column mapping for rename-columns (old_name: new_name)
    /// </summary>
    public Dictionary<string, string>? Mapping { get; set; }

    /// <summary>
    /// Filter operator for filter-rows (gt, gte, lt, lte, eq, neq, contains, not-contains)
    /// </summary>
    public string? Operator { get; set; }

    /// <summary>
    /// Window size for rolling aggregation
    /// </summary>
    [YamlMember(DefaultValuesHandling = DefaultValuesHandling.OmitDefaults)]
    public int WindowSize { get; set; }

    /// <summary>
    /// Time column for resample operations
    /// </summary>
    public string? TimeColumn { get; set; }

    /// <summary>
    /// Window specification for resample (e.g., "5T", "1H", "1D")
    /// </summary>
    public string? Window { get; set; }

    /// <summary>
    /// Output suffix for rolling columns (default: "_rolling")
    /// </summary>
    public string? OutputSuffix { get; set; }

    /// <summary>
    /// Expression for add-column (simple expressions: concat, math, constant)
    /// </summary>
    public string? Expression { get; set; }

    /// <summary>
    /// Sample count for data-sampling step (absolute number if >= 1, ratio if 0 &lt; value &lt; 1)
    /// </summary>
    [YamlMember(DefaultValuesHandling = DefaultValuesHandling.OmitDefaults)]
    public int Count { get; set; }

    /// <summary>
    /// Random seed for data-sampling step (default: 42 for reproducibility)
    /// </summary>
    [YamlMember(DefaultValuesHandling = DefaultValuesHandling.OmitDefaults)]
    [DefaultValue(42)]
    public int Seed { get; set; } = 42;

    /// <summary>
    /// For a <c>normalize</c> step recorded with an experiment: how the training file's values were scaled, so a row scored later is scaled the
    /// same way. Not an option of <c>mloop.yaml</c>.
    /// </summary>
    [YamlIgnore]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public LearnedScale? Scale { get; set; }

    /// <summary>
    /// The other table of join-aggregate, by its path from the project's folder; a table in any format training reads.
    /// </summary>
    public string? File { get; set; }

    /// <summary>
    /// The column join-aggregate matches rows by; both tables have it under this name.
    /// </summary>
    public string? On { get; set; }

    /// <summary>
    /// What join-aggregate adds, each <c>column:function[:output]</c> (functions: <see cref="PrepStepRules.AggregationMethods"/>)
    /// </summary>
    public List<string>? Aggregates { get; set; }

    /// <summary>
    /// The SHA-256 of <see cref="File"/> as training read it — recorded with the experiment, not declared.
    /// </summary>
    [YamlIgnore]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? FileSha256 { get; set; }

    /// <summary>Where <see cref="File"/> is on this machine (<see cref="JoinedTable.Locate"/>); never written.</summary>
    [YamlIgnore]
    [JsonIgnore]
    public string? LocatedFile { get; set; }

    /// <summary>This step on <paramref name="columns"/> (or renaming by <paramref name="mapping"/>) instead of its own.</summary>
    internal PrepStep For(IReadOnlyList<string>? columns = null, Dictionary<string, string>? mapping = null)
    {
        var step = (PrepStep)MemberwiseClone();
        if (mapping is not null)
            step.Mapping = mapping;
        if (columns is null)
            return step;
        // A step that names one column is told one; every other reads the list.
        step.Column = string.IsNullOrEmpty(Column) || Columns is { Count: > 0 } ? Column : columns[0];
        step.Columns = string.IsNullOrEmpty(Column) || Columns is { Count: > 0 } ? [.. columns] : null;
        return step;
    }
}

/// <summary>
/// A linear scale, by the smallest and the largest number of the training column (<see cref="From"/>) and what they became (<see cref="To"/>).
/// </summary>
public sealed record LearnedScale(double[] From, double[] To)
{
    /// <summary><paramref name="value"/> on the scale. A column that held one number gives what that number became.</summary>
    public double Of(double value) =>
        From[0] == From[1] ? To[0] : To[0] + (value - From[0]) * ((To[1] - To[0]) / (From[1] - From[0]));
}
