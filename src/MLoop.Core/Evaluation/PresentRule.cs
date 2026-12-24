using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Text.RegularExpressions;
using FilePrepper.Tasks.Expression;
using MLoop.Core.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Evaluation;

/// <summary>
/// The way an answer is decided today, before any model, written so that it can be scored on the rows a model is scored on. For a yes/no answer it is
/// <c>ng if pressure / temperature &gt; 0.27</c>: the class it gives where the condition holds, the other class elsewhere. For a number it is the
/// expression that gives it, <c>1.8 * width + 4</c>.
/// </summary>
/// <remarks>
/// A condition is one comparison or several joined by <c>and</c> / <c>or</c> (<c>and</c> binds tighter, no parentheses around comparisons). A side is
/// an expression of numbers and columns (<c>+ - * /</c>, parentheses); <c>==</c> and <c>!=</c> with a column alone on the left compare the cell's text
/// (<c>machine == M3</c>).
/// </remarks>
public sealed partial class PresentRule
{
    /// <summary>What a rule looks like, for a message.</summary>
    public const string Form = "'<class> if <expression> > <number>', e.g. 'ng if pressure / temperature > 0.27' — for a regression the expression that gives the number, e.g. '1.8 * width + 4'";

    private readonly IReadOnlyList<IReadOnlyList<Comparison>>? _anyOf;
    private readonly string? _value;

    private sealed record Comparison(string Left, string Operator, string Right);

    private PresentRule(string text, string? says, IReadOnlyList<IReadOnlyList<Comparison>>? anyOf, string? value)
        => (Text, Says, _anyOf, _value) = (text, says, anyOf, value);

    /// <summary>The rule as it was written.</summary>
    public string Text { get; }

    /// <summary>The class it gives where its condition holds; null for a regression's rule.</summary>
    public string? Says { get; }

    /// <summary>Whether a rule can be scored beside a model of <paramref name="task"/>: a yes/no answer or a number.</summary>
    public static bool Supports(string? task) => TaskTypes.Canonical(task) is "binary-classification" or "regression";

    /// <summary>Reads <paramref name="text"/> as a rule for <paramref name="task"/>, or says why it is not one.</summary>
    public static bool TryParse(string text, string? task, [NotNullWhen(true)] out PresentRule? rule, [NotNullWhen(false)] out string? problem)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        (rule, problem) = (null, null);
        text = text.Trim();
        if (!Supports(task))
        {
            problem = $"a present rule applies to binary-classification and regression, not '{task}'";
            return false;
        }
        if (TaskTypes.Canonical(task) == "regression")
        {
            if (If().IsMatch(text) || Operators().IsMatch(text))
                problem = $"'{text}' is a condition, and a regression answers a number: write {Form}";
            else
                rule = new PresentRule(text, null, null, text);
            return rule is not null;
        }

        var parts = If().Split(text, 2);
        if (parts.Length != 2 || parts[0].Trim().Length == 0 || parts[1].Trim().Length == 0)
        {
            problem = $"'{text}' does not say which answer it gives and when: write {Form}";
            return false;
        }
        var anyOf = new List<IReadOnlyList<Comparison>>();
        foreach (var alternative in Or().Split(parts[1]))
        {
            var all = new List<Comparison>();
            foreach (var one in And().Split(alternative))
            {
                var found = Operators().Matches(one);
                var left = found.Count == 1 ? one[..found[0].Index].Trim() : "";
                var right = found.Count == 1 ? one[(found[0].Index + found[0].Length)..].Trim() : "";
                if (left.Length == 0 || right.Length == 0)
                {
                    problem = $"'{one.Trim()}' is not one comparison (> >= < <= == !=): write {Form}; join several with 'and' / 'or'";
                    return false;
                }
                all.Add(new Comparison(left, found[0].Value, right));
            }
            anyOf.Add(all);
        }
        rule = new PresentRule(text, parts[0].Trim(), anyOf, null);
        return true;
    }

    /// <summary>
    /// What <paramref name="columns"/> (a table's header) lack for this rule: the names it uses that are neither a column nor a number, or that it reads no
    /// column at all. Null when it can be computed.
    /// </summary>
    public string? Problem(IReadOnlyCollection<string> columns)
    {
        ArgumentNullException.ThrowIfNull(columns);
        var names = Names(columns);
        var reader = new ExpressionEvaluator([], names);
        var unknown = new List<string>();
        var reads = false;
        foreach (var side in Expressions(names))
        {
            unknown.AddRange(reader.GetUnknownIdentifiers(CanonicalText.Nfc(side)));
            reads |= reader.GetReferencedColumns(CanonicalText.Nfc(side)).Count > 0;
        }
        return unknown.Count > 0 ? $"the present rule '{Text}' names {string.Join(", ", unknown.Distinct().Select(u => $"'{u}'"))}, which is no column. Columns: {string.Join(", ", columns)}."
            : reads ? null
            : $"the present rule '{Text}' reads no column. Columns: {string.Join(", ", columns)}.";
    }

    /// <summary>The columns of <paramref name="columns"/> the rule reads.</summary>
    public IReadOnlyList<string> Reads(IReadOnlyCollection<string> columns)
    {
        ArgumentNullException.ThrowIfNull(columns);
        var names = Names(columns);
        var reader = new ExpressionEvaluator([], names);
        return [.. Expressions(names).SelectMany(side => reader.GetReferencedColumns(CanonicalText.Nfc(side))).Distinct(StringComparer.Ordinal)];
    }

    /// <summary>
    /// The loss of the rule's answer on each row: 1 for a wrong class and 0 for the right one, or the squared difference; <see cref="double.NaN"/> where
    /// a cell it reads is empty or not a number, or the row has no label.
    /// </summary>
    /// <param name="rows">The cells the rule reads, by the names <see cref="Reads"/> gives.</param>
    /// <param name="labels">The labels as the file writes them.</param>
    public double[] Losses(IReadOnlyList<Dictionary<string, string>> rows, IReadOnlyList<string> labels)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(labels);
        if (rows.Count != labels.Count)
            throw new ArgumentException("A label for each row.", nameof(labels));
        var names = rows.Count == 0 ? [] : Names(rows[0].Keys);
        var losses = new double[rows.Count];
        for (var i = 0; i < losses.Length; i++)
        {
            var cells = new ExpressionEvaluator(rows[i], names);
            if (string.IsNullOrWhiteSpace(labels[i]))
                losses[i] = double.NaN;
            else if (_value is not null)
                losses[i] = Number(labels[i]) is { } label && Compute(cells, _value) is { } value ? (value - label) * (value - label) : double.NaN;
            else
                losses[i] = Holds(cells, rows[i], names) is { } holds ? holds == SameClass(labels[i], Says!) ? 0 : 1 : double.NaN;
        }
        return losses;
    }

    /// <summary>Whether two spellings are one class: the same text, or the same number.</summary>
    public static bool SameClass(string a, string b)
        => string.Equals(CanonicalText.Nfc(a.Trim()), CanonicalText.Nfc(b.Trim()), StringComparison.OrdinalIgnoreCase)
           || (Number(a) is { } x && Number(b) is { } y && x == y);

    // Three-valued, as the cells are: a row whose missing cell cannot change the outcome still has an answer.
    private bool? Holds(ExpressionEvaluator cells, Dictionary<string, string> row, HashSet<string> names)
    {
        bool? any = false;
        foreach (var alternative in _anyOf!)
        {
            bool? all = true;
            foreach (var one in alternative)
                all &= Holds(one, cells, row, names);
            any |= all;
        }
        return any;
    }

    private static bool? Holds(Comparison one, ExpressionEvaluator cells, Dictionary<string, string> row, HashSet<string> names)
    {
        if (IsText(one, names))
        {
            var cell = row[CanonicalText.Nfc(one.Left)];
            return string.IsNullOrWhiteSpace(cell) ? null : SameClass(cell, one.Right.Trim('\'', '"')) == (one.Operator == "==");
        }
        if (Compute(cells, one.Left) is not { } left || Compute(cells, one.Right) is not { } right)
            return null;
        return one.Operator switch
        {
            ">" => left > right,
            ">=" => left >= right,
            "<" => left < right,
            "<=" => left <= right,
            "==" => left == right,
            _ => left != right,
        };
    }

    private static bool IsText(Comparison one, HashSet<string> names) => one.Operator is "==" or "!=" && names.Contains(CanonicalText.Nfc(one.Left));

    private IEnumerable<string> Expressions(HashSet<string> names)
        => _value is not null ? [_value] : _anyOf!.SelectMany(all => all).SelectMany(one => IsText(one, names) ? [one.Left] : new[] { one.Left, one.Right });

    private static HashSet<string> Names(IEnumerable<string> columns) => columns.Select(CanonicalText.Nfc).ToHashSet(StringComparer.Ordinal);

    private static double? Compute(ExpressionEvaluator cells, string expression)
    {
        try
        {
            return Number(cells.Evaluate(CanonicalText.Nfc(expression)));
        }
        catch (InvalidOperationException ex) when (ex.InnerException is DivideByZeroException)
        {
            return null;   // this row's cell, not the rule
        }
    }

    private static double? Number(string text)
        => double.TryParse(text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var number) && double.IsFinite(number) ? number : null;

    [GeneratedRegex(@"\s+if\s+", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex If();

    [GeneratedRegex(@"\s+or\s+", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex Or();

    [GeneratedRegex(@"\s+and\s+", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex And();

    [GeneratedRegex(@">=|<=|==|!=|>|<")]
    private static partial Regex Operators();
}
