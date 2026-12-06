using System.Reflection;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Runtime;
using Microsoft.ML.Tokenizers;

namespace MLoop.Core.DeepLearning;

/// <summary>
/// NER training tags written one per token of the trainer's tokenizer, so that ML.NET does not widen them itself.
/// </summary>
/// <remarks>
/// The NER trainer reads one tag per word and widens them to one per token: every token of a word cut into several
/// takes the word's tag. It widens the tag buffer in place while it still reads the old tags from that buffer, and when
/// the buffer already has room for the tokens — measured: sentences of at most four tokens — a tag it has just written
/// is read back as the next word's. «Oslo rocks» tagged <c>B-LOC O</c> (tokens <c>Os</c> · <c>lo</c> · <c>Ġrocks</c>)
/// trains as <c>B-LOC B-LOC B-LOC</c>, and the model learns to tag the word after a short name as the name. Tags that
/// are already one per token skip the widening, so this writes them with the trainer's own rule (a token that starts a
/// word moves to the next tag) and the in-place read never happens. The rule is kept exactly, edge cases included,
/// because the transformer maps its answers back to words by the same rule.
/// TODO(upstream: dotnet/machinelearning#7889) — drop this when the trainer reads the old tags from a copy.
/// </remarks>
public static class NerTokenTags
{
    /// <summary>TorchSharp's tokenizer holder, by type name: the trainer builds its tokenizer there.</summary>
    public const string ExtensionsTypeName = "Microsoft.ML.TorchSharp.Extensions.TokenizerExtensions";

    /// <summary>How the tokenizer marks a token that begins after a space: the space moved up by 256.</summary>
    public const char WordStart = (char)(' ' + 256);

    /// <summary>Whether <paramref name="token"/> moves to the next word's tag, as the trainer judges it.</summary>
    public static bool StartsWord(string? token) => token is null || (token.Length != 0 && token[0] == WordStart);

    /// <summary>
    /// <paramref name="tags"/> (one per word) as one per token of <paramref name="tokens"/>; unchanged when the counts
    /// already agree. A word past the last tag gets key 0 (no tag), as the trainer reads it.
    /// </summary>
    public static uint[] Widen(IReadOnlyList<string> tokens, ReadOnlySpan<uint> tags)
    {
        if (tags.Length == tokens.Count)
            return tags.ToArray();
        var widened = new uint[tokens.Count];
        var word = 0;
        for (var i = 0; i < tokens.Count; i++)
        {
            if (StartsWord(tokens[i]))
                word++;
            widened[i] = word < tags.Length ? tags[word] : 0;
        }
        return widened;
    }

    /// <summary>The tokenizer the NER trainer builds — TorchSharp's own instance.</summary>
    /// <exception cref="InvalidOperationException">This Microsoft.ML.TorchSharp does not keep it where it is looked for.</exception>
    public static Tokenizer TrainersTokenizer(MLContext mlContext)
    {
        var getInstance = typeof(Microsoft.ML.TorchSharp.NasBert.NerTrainer).Assembly
            .GetType(ExtensionsTypeName)?
            .GetMethod("GetInstance", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic, [typeof(IChannel)]);
        if (getInstance is null)
            throw new InvalidOperationException(
                $"NER training writes its tags one per token with the trainer's own tokenizer, and this Microsoft.ML.TorchSharp "
                + $"has no {ExtensionsTypeName}.GetInstance(IChannel) — a release MLoop does not know. "
                + "Training without it would teach short sentences wrong tags, so it is refused.");
        var env = (IHostEnvironment)mlContext;
        using var channel = env.Register(nameof(NerTokenTags)).Start(nameof(NerTokenTags));
        return (Tokenizer)getInstance.Invoke(null, [channel])!;
    }

    /// <summary>
    /// The training rows as the trainer reads them — <paramref name="textColumn"/> and the tag keys of
    /// <paramref name="tagKeysColumn"/>, widened to one per token. Other columns are left out: the trainer reads these two.
    /// </summary>
    public static IDataView Apply(MLContext mlContext, IDataView prepared, string textColumn, string tagKeysColumn)
    {
        var tokenizer = TrainersTokenizer(mlContext);
        var tagColumn = prepared.Schema[tagKeysColumn];
        var keyType = (KeyDataViewType)((VectorDataViewType)tagColumn.Type).ItemType;
        VBuffer<ReadOnlyMemory<char>> keyValues = default;
        tagColumn.GetKeyValues(ref keyValues);

        var rows = new List<Row>();
        var textCol = prepared.Schema[textColumn];
        using (var cursor = prepared.GetRowCursor([textCol, tagColumn]))
        {
            var textGetter = cursor.GetGetter<ReadOnlyMemory<char>>(textCol);
            var tagGetter = cursor.GetGetter<VBuffer<uint>>(tagColumn);
            ReadOnlyMemory<char> text = default;
            VBuffer<uint> tags = default;
            while (cursor.MoveNext())
            {
                textGetter(ref text);
                tagGetter(ref tags);
                var sentence = text.ToString();
                var tokens = tokenizer.EncodeToTokens(sentence, out _).Select(t => t.Value).ToList();
                rows.Add(new Row { Text = sentence, Tags = Widen(tokens, tags.DenseValues().ToArray()) });
            }
        }

        var definition = SchemaDefinition.Create(typeof(Row));
        definition[nameof(Row.Text)].ColumnName = textColumn;
        var tagDefinition = definition[nameof(Row.Tags)];
        tagDefinition.ColumnName = tagKeysColumn;
        tagDefinition.ColumnType = new VectorDataViewType(keyType);
        tagDefinition.AddAnnotation("KeyValues", keyValues,
            new VectorDataViewType(TextDataViewType.Instance, keyValues.Length));
        return mlContext.Data.LoadFromEnumerable(rows, definition);
    }

    private sealed class Row
    {
        public string Text { get; set; } = "";
        public uint[] Tags { get; set; } = [];
    }
}
