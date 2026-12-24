using System.Globalization;
using MLoop.Core.Preprocessing;

namespace MLoop.CLI.Commands.Policy;

/// <summary>
/// What <c>mloop prep plan --set</c> was given besides the type and the columns, and the step it makes. An option belongs to the step types that
/// read it: given with another it would be recorded and do nothing, so it is refused by name.
/// </summary>
public sealed record PrepPlanOptions(
    string? Values = null,
    string? To = null,
    string? File = null,
    string? On = null,
    string? Aggregates = null,
    string? Operator = null,
    string? Value = null,
    string? Format = null,
    string? Expression = null,
    string? Map = null,
    string? Window = null,
    string? TimeColumn = null,
    int? Count = null)
{
    // The step types that work on one column, which the declaration names `column`.
    private static readonly HashSet<string> OneColumn =
        ["extract-date", "parse-datetime", "filter-rows", "add-column", "parse-korean-time", "parse-excel-date", "sample"];

    /// <summary>The options that were given, each with the step types that read it.</summary>
    public IEnumerable<(string Name, string[] ReadBy)> Given()
    {
        if (Values is not null) yield return ("--values", ["replace-values"]);
        if (To is not null) yield return ("--to", ["replace-values"]);
        if (File is not null) yield return ("--file", ["join-aggregate"]);
        if (On is not null) yield return ("--on", ["join-aggregate"]);
        if (Aggregates is not null) yield return ("--aggregates", ["join-aggregate"]);
        if (Operator is not null) yield return ("--operator", ["filter-rows"]);
        if (Value is not null) yield return ("--value", ["filter-rows", "fill-missing", "add-column"]);
        if (Format is not null) yield return ("--format", ["parse-datetime", "parse-excel-date"]);
        if (Expression is not null) yield return ("--expression", ["add-column"]);
        if (Map is not null) yield return ("--map", ["rename-columns"]);
        if (Window is not null) yield return ("--window", ["rolling", "resample"]);
        if (TimeColumn is not null) yield return ("--time-column", ["resample"]);
        if (Count is not null) yield return ("--count", ["sample"]);
    }

    /// <summary>The step these options declare, or why they declare none. What the step still lacks is <see cref="PrepStepRules.Problems"/>' to say.</summary>
    public (PrepStep? Step, string? Wrong) Step(string type, string? method, List<string>? columns)
    {
        var canonical = PrepStepRules.Canonical(type) ?? type;
        if (Given().FirstOrDefault(o => !o.ReadBy.Contains(canonical)) is { Name: not null } stray)
            return (null, $"{stray.Name} belongs to --set {string.Join(", ", stray.ReadBy)}, not to {type}.");

        var step = new PrepStep
        {
            Type = type,
            Method = method,
            Values = List(Values),
            To = To,
            File = File,
            On = On,
            Aggregates = List(Aggregates),
            Operator = Operator,
            Value = Value,
            Format = Format,
            Expression = Expression,
            TimeColumn = TimeColumn,
            Count = Count ?? 0,
        };

        if (OneColumn.Contains(canonical))
        {
            if (columns is { Count: > 1 })
                return (null, $"'{type}' works on one column, and --columns names {columns.Count}: declare a step for each.");
            step.Column = columns?[0];
        }
        else if (canonical == "drop-duplicates")
            step.KeyColumns = columns;
        else
            step.Columns = columns;

        if (canonical == "rolling" && Window is not null)
        {
            if (!int.TryParse(Window, NumberStyles.None, CultureInfo.InvariantCulture, out var rows) || rows < 1)
                return (null, $"--window of 'rolling' is a number of rows, and '{Window}' is not one.");
            step.WindowSize = rows;
        }
        else
            step.Window = Window;

        if (Map is not null)
        {
            step.Mapping = [];
            foreach (var pair in List(Map) ?? [])
            {
                var names = pair.Split(':', 2, StringSplitOptions.TrimEntries);
                if (names.Length < 2 || names[0].Length == 0 || names[1].Length == 0 || !step.Mapping.TryAdd(names[0], names[1]))
                    return (null, $"--map reads old:new names, each old name once, and '{pair}' is not that.");
            }
        }
        return (step, null);
    }

    /// <summary>A command that declares a step of <paramref name="type"/>, for a type that needs more than columns.</summary>
    public static string Example(string type) => PrepStepRules.Canonical(type) switch
    {
        "filter-rows" => "mloop prep plan --set filter-rows --columns work_day --operator gte --value 2026-08-01",
        "replace-values" => "mloop prep plan --set replace-values --columns <column> --values 98,99",
        "join-aggregate" => "mloop prep plan --set join-aggregate --file datasets/orders.csv --on customer --aggregates amount:sum:total,amount:mean",
        "parse-datetime" => "mloop prep plan --set parse-datetime --columns <column> --format dd/MM/yyyy",
        "add-column" => "mloop prep plan --set add-column --columns <new column> --expression concat:<column>,<column>",
        "rename-columns" => "mloop prep plan --set rename-columns --map <old>:<new>",
        "rolling" => "mloop prep plan --set rolling:mean --columns <column> --window 7",
        "resample" => "mloop prep plan --set resample:mean --columns <column> --time-column <column> --window 1H",
        "sample" => "mloop prep plan --set sample --count 10000",
        _ => $"mloop prep plan --set {type} --columns <column>",
    };

    /// <summary>A comma-separated option as its entries, or <c>null</c> when it has none.</summary>
    public static List<string>? List(string? csv) =>
        csv?.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) is { Length: > 0 } entries ? [.. entries] : null;
}
