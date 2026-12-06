using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;

namespace MLoop.Core.DeepLearning;

/// <summary>
/// Why a text task's training cannot succeed on a table, said before an experiment is made: the columns it would read are not
/// there or are empty, its text is in letters the pretrained model cannot read, a NER row's tags do not match its words, or no
/// column says where each answer starts. <c>mloop train</c> and <c>POST /train</c> ask this at the door (<c>TrainingInput</c>).
/// </summary>
/// <remarks>
/// Before this a Korean table given to <c>--task text-classification</c> was warned about, trained for its ten epochs and kept —
/// a model that learned from the punctuation left over (one such model scored 0.69 on a three-class set and was promoted); a NER
/// row one tag short ended in «Specified argument was out of the range of valid values» after the experiment was made; a table
/// whose text column was empty failed in the reader with advice about commas. The columns are the ones the trainer reads, chosen
/// by <see cref="TextColumnFinder"/> as the trainers choose them, and the passage of a question-answering table is the longer of
/// its two text columns, as the trainer takes it.
/// </remarks>
public static class TextTaskInput
{
    /// <summary>
    /// The share of a read column's characters the model cannot read above which training is refused unless the user asks for it.
    /// Text the warning is for (above <see cref="PretrainedTextAlphabet.WarnAbove"/>) but mostly readable — Latin text with some
    /// names in another script — still trains, with the warning.
    /// </summary>
    public const double RefuseAbove = 0.5;

    /// <summary>The option that trains such text anyway.</summary>
    public const string AllowOption = "--allow-unread-text";

    /// <summary>What is wrong and what to do next.</summary>
    public sealed record Problem(string Message, string Hint);

    /// <summary>Whether <paramref name="task"/> trains one of ML.NET's pretrained text models.</summary>
    public static bool IsTextTask(string? task) => Normalize(task) is "text-classification" or "sentence-similarity" or "ner" or "question-answering";

    /// <summary>
    /// The problem with training <paramref name="task"/> on <paramref name="data"/>, or <c>null</c>. <paramref name="tableName"/> is
    /// the file the user named; <paramref name="allowUnreadable"/> lets text the model cannot read train (with the warning).
    /// </summary>
    public static Problem? Refusal(
        IDataView data, string task, string label, IReadOnlyDictionary<string, string>? columnOverrides,
        string tableName, bool allowUnreadable)
    {
        var name = Normalize(task);
        if (!IsTextTask(name) || string.IsNullOrEmpty(label) || data.Schema.GetColumnOrNull(label) is null)
            return null;

        var wanted = name is "sentence-similarity" or "question-answering" ? 2 : 1;
        var columns = TextColumnFinder.Find(data, label, wanted, columnOverrides);
        if (columns.Count < wanted)
            return new Problem(
                $"{Title(name)} reads {(wanted == 2 ? "two text columns" : "a text column")} besides '{label}', and {tableName} has "
                + (columns.Count == 0 ? "none." : $"only '{columns[0]}'."),
                name == "question-answering"
                    ? "Give the passage and the question each a column, beside the answer and its start position."
                    : name == "sentence-similarity"
                        ? "Give each of the two sentences of a pair its own column, beside the score."
                        : "Give the text to learn from a column of its own, beside the label.");

        if (name == "question-answering" && MeanLength(data, columns[1]) > MeanLength(data, columns[0]))
            columns = [columns[1], columns[0]];

        foreach (var column in columns)
            if (EveryValueBlank(data, column))
                return new Problem(
                    $"'{column}' is empty in every row of {tableName}: the model has no text to learn from.",
                    "Fill the column with the text to learn from, or name the column that holds it (mloop.yaml columns: <name>: type: text).");

        if (!allowUnreadable)
        {
            foreach (var column in columns)
            {
                var dropped = PretrainedTextAlphabet.DroppedShare(data, column);
                if (dropped > RefuseAbove)
                    return Unreadable(name, column, dropped, label, columns);
            }
        }

        if (name == "ner" && TagCountMismatch(data, columns[0], label) is { } mismatch)
            return mismatch;

        if (name == "question-answering"
            && AnswerStartColumn.Find(data, columns[0], label, [columns[0], columns[1], label]) is null)
            return new Problem(
                $"No column of {tableName} says where each answer starts in '{columns[0]}': question answering learns where the answer is, "
                + $"from a column of whole numbers where '{columns[0]}' read from that position gives '{label}'.",
                $"Add a column holding the character position at which '{label}' begins in '{columns[0]}' (0 for its first character).");

        return null;
    }

    private static Problem Unreadable(string task, string column, double dropped, string label, IReadOnlyList<string> columns)
    {
        var message = $"{dropped:P0} of the characters in '{column}' are ones the {Lower(task)} model cannot read: it reads "
            + "only Latin-1 text (an English tokenizer drops every character above U+00FF, so Korean, Chinese, Japanese, Cyrillic and similar "
            + "letters reach it as nothing), and it would learn from the digits, Latin letters and punctuation left over.";
        var anyway = $" To train this model anyway: {AllowOption}.";
        var hint = task switch
        {
            "text-classification" =>
                "Train a model that reads every character, with a multilingual text encoder on the column: "
                + "mloop encoder install multilingual-minilm, declare it in mloop.yaml (columns: "
                + $"{column}: {{type: text, encoder: multilingual-minilm}}), then mloop train <data-file> --label {label} "
                + "--task multiclass-classification (binary-classification for two classes)." + anyway,
            "sentence-similarity" =>
                "Train a regression over the two sentence columns, each read through a multilingual text encoder (it learns from the "
                + "cosine of their sentence vectors): mloop encoder install multilingual-minilm, declare it in mloop.yaml on both "
                + $"({columns[0]} and {(columns.Count > 1 ? columns[1] : "the other")}: {{type: text, encoder: multilingual-minilm}}), "
                + $"then mloop train <data-file> --label {label} --task regression." + anyway,
            _ =>
                $"This version has no {Lower(task)} model that reads this text; use it for Latin-script text." + anyway,
        };
        return new Problem(message, hint);
    }

    private static Problem? TagCountMismatch(IDataView data, string sentenceColumn, string tagColumn)
    {
        var sentenceCol = data.Schema[sentenceColumn];
        var tagCol = data.Schema[tagColumn];
        if (tagCol.Type is not TextDataViewType)
            return null;
        using var cursor = data.GetRowCursor([sentenceCol, tagCol]);
        var sentenceGetter = cursor.GetGetter<ReadOnlyMemory<char>>(sentenceCol);
        var tagGetter = cursor.GetGetter<ReadOnlyMemory<char>>(tagCol);
        ReadOnlyMemory<char> sentence = default, tags = default;
        int row = 0, wrong = 0;
        (int Row, string Sentence, string Tags, int Words, int TagCount)? first = null;
        while (cursor.MoveNext())
        {
            row++;
            sentenceGetter(ref sentence);
            tagGetter(ref tags);
            var words = Words(sentence.Span);
            var count = Words(tags.Span);
            if (words == count)
                continue;
            wrong++;
            first ??= (row, sentence.ToString(), tags.ToString(), words, count);
        }
        if (first is not { } f)
            return null;
        return new Problem(
            $"Row {f.Row} has {f.Words} word(s) and {f.TagCount} tag(s): \"{f.Sentence}\" / \"{f.Tags}\""
            + (wrong > 1 ? $" ({wrong} rows are like this)." : "."),
            $"Give '{tagColumn}' one tag per space-separated word of '{sentenceColumn}', in order (O for a word outside every entity).");
    }

    private static int Words(ReadOnlySpan<char> text)
    {
        int count = 0;
        var inWord = false;
        foreach (var c in text)
        {
            if (char.IsWhiteSpace(c))
                inWord = false;
            else if (!inWord)
            {
                inWord = true;
                count++;
            }
        }
        return count;
    }

    private static bool EveryValueBlank(IDataView data, string column)
    {
        var col = data.Schema[column];
        using var cursor = data.GetRowCursor([col]);
        var getter = cursor.GetGetter<ReadOnlyMemory<char>>(col);
        ReadOnlyMemory<char> value = default;
        while (cursor.MoveNext())
        {
            getter(ref value);
            if (!value.Span.IsWhiteSpace())
                return false;
        }
        return true;
    }

    /// <summary>The mean length of a column's first 500 values — the trainer takes the longer of two text columns as the passage.</summary>
    internal static double MeanLength(IDataView data, string column)
    {
        var col = data.Schema[column];
        using var cursor = data.GetRowCursor([col]);
        var getter = cursor.GetGetter<ReadOnlyMemory<char>>(col);
        ReadOnlyMemory<char> value = default;
        long total = 0, rows = 0;
        while (rows < 500 && cursor.MoveNext())
        {
            getter(ref value);
            total += value.Length;
            rows++;
        }
        return rows == 0 ? 0 : (double)total / rows;
    }

    private static string Normalize(string? task) => (task ?? "").Trim().ToLowerInvariant();

    private static string Lower(string task) => task == "ner" ? "NER" : Title(task).ToLowerInvariant();

    private static string Title(string task) => task switch
    {
        "text-classification" => "Text classification",
        "sentence-similarity" => "Sentence similarity",
        "ner" => "NER",
        _ => "Question answering",
    };
}
