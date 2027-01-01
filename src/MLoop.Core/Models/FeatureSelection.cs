using FilePrepper.Utils;
using MLoop.Core.Data;
using MLoop.Core.Storage;

namespace MLoop.Core.Models;

/// <summary>
/// <c>features:</c> in mloop.yaml — which columns a model may learn from, kept as it was written and read against the columns of
/// the file a training is given. An entry is a column's name, a pattern (<c>visits_*</c>, <c>q?</c> — the reading of
/// <see cref="ColumnSelector"/>), or <c>@file</c>: a text file of names and patterns, one a line, in any encoding a table is read in, its
/// path as any other of the project's (<see cref="ProjectPaths.Resolve"/>). Names are compared as text, however their letters are composed.
/// </summary>
public sealed class FeatureSelection
{
    /// <summary>Columns that are not features.</summary>
    public List<string>? Drop { get; set; }

    /// <summary>The only columns that are features (less those of <see cref="Drop"/>); every column when absent or empty.</summary>
    public List<string>? Keep { get; set; }

    /// <summary>What a selection comes to on the columns of one file.</summary>
    /// <param name="Excluded">The columns that are not features, in the order of the file.</param>
    /// <param name="Unmatched">The entries that name none of the columns, as they were written.</param>
    public sealed record Reading(IReadOnlyList<string> Excluded, IReadOnlyList<string> Unmatched);

    /// <summary>Reads the selection against <paramref name="columns"/>.</summary>
    /// <param name="columns">The columns of the data.</param>
    /// <param name="projectRoot">Where an <c>@file</c> is looked for.</param>
    /// <param name="otherRoles">Columns that are no feature to begin with (the label, the weight, a group): no entry excludes them.</param>
    /// <exception cref="InvalidOperationException">An <c>@file</c> is not there.</exception>
    public Reading Read(IReadOnlyList<string> columns, string projectRoot, IEnumerable<string?> otherRoles)
    {
        var drop = Entries(Drop, projectRoot);
        var keep = Entries(Keep, projectRoot);
        string[] names = [.. columns.Select(CanonicalText.Nfc)];
        var dropped = ColumnSelector.Select(drop, names).ToHashSet(StringComparer.Ordinal);
        var kept = Keep is { Count: > 0 } ? ColumnSelector.Select(keep, names).ToHashSet(StringComparer.Ordinal) : null;
        var apart = otherRoles.Where(role => !string.IsNullOrWhiteSpace(role)).Select(role => role!.Trim()).ToHashSet(StringComparer.OrdinalIgnoreCase);
        return new Reading(
            [.. columns.Where((column, at) => !apart.Contains(column) && (dropped.Contains(names[at]) || kept?.Contains(names[at]) == false))],
            [.. ColumnSelector.Unmatched(drop.Concat(keep), names)]);
    }

    /// <summary>
    /// <paramref name="config"/> with the columns its selection excludes from <paramref name="dataFile"/> declared <c>ignore</c>, as if each
    /// had been named: the exclusions, the saved schema and so every prediction read that one map. <paramref name="warn"/> hears of an entry
    /// that names no column, which would otherwise leave the misspelt one a feature without a word.
    /// </summary>
    public static TrainingConfig Applied(TrainingConfig config, string dataFile, string projectRoot, Action<string>? warn)
    {
        if (config.Features is not { } selection || !File.Exists(dataFile))
            return config;

        var reading = selection.Read(CsvDataLoader.FeatureColumnsLeft(dataFile, null, [], []), projectRoot,
            // The time the rows are split by is no feature, but its parts are unless it is left out here too.
            [config.LabelColumn, .. config.RoleColumns.Where(c => !string.Equals(c, config.SplitTime, StringComparison.OrdinalIgnoreCase))]);
        if (reading.Unmatched.Count > 0)
        {
            warn?.Invoke($"Feature selection: {string.Join(", ", reading.Unmatched)} — no column of {Path.GetFileName(dataFile)} has that name or matches; " +
                         "check the spelling under `features:` in mloop.yaml (upper and lower case differ).");
        }

        var overrides = (config.ColumnOverrides ?? []).Where(o => config.DeclaredColumns.Contains(o.Key, StringComparer.OrdinalIgnoreCase))
            .ToDictionary(o => o.Key, o => o.Value, StringComparer.OrdinalIgnoreCase);
        foreach (var column in reading.Excluded)
            overrides[column] = "ignore";
        return config with { ColumnOverrides = overrides, Features = null };
    }

    /// <summary>The file an <c>@file</c> entry names, or <c>null</c> for an entry that is a name or a pattern.</summary>
    public static string? ListFile(string entry, string projectRoot) =>
        entry.StartsWith('@') ? ProjectPaths.Resolve(entry[1..].Trim(), projectRoot) : null;

    private static List<string> Entries(IEnumerable<string>? written, string projectRoot)
    {
        var entries = new List<string>();
        foreach (var entry in (written ?? []).Select(e => e.Trim()).Where(e => e.Length > 0))
        {
            if (ListFile(entry, projectRoot) is not { } file)
            {
                // A column whose own name starts with the sign is written \@name.
                entries.Add(CanonicalText.Nfc(entry.StartsWith(@"\@", StringComparison.Ordinal) ? entry[1..] : entry));
                continue;
            }

            if (!File.Exists(file))
                throw new InvalidOperationException($"Feature selection: the list of columns '{entry}' is not there ({file}). It is looked for from the folder of mloop.yaml.");
            using var reader = MLoop.Core.Data.EncodingDetector.OpenReader(file);
            while (reader.ReadLine() is { } line)
            {
                if (line.Trim() is { Length: > 0 } name && name[0] != '#')
                    entries.Add(CanonicalText.Nfc(name));
            }
        }

        return entries;
    }
}
