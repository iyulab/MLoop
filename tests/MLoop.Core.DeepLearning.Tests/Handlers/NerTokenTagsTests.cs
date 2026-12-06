using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.DeepLearning;

namespace MLoop.Core.DeepLearning.Tests.Handlers;

/// <summary>
/// NER training tags are handed to the trainer one per token, so it never widens them itself — it widens a short
/// sentence's tags in place and reads back the tag it just wrote as the next word's.
/// </summary>
public class NerTokenTagsTests
{
    [Fact]
    public void Every_token_of_a_cut_word_takes_the_words_tag_and_the_next_word_keeps_its_own()
    {
        // «Oslo rocks», B-LOC O: the trainer's in-place widening wrote B-LOC B-LOC B-LOC.
        var widened = NerTokenTags.Widen(["Os", "lo", "Ġrocks"], [1u, 2u]);

        Assert.Equal([1u, 1u, 2u], widened);
    }

    [Fact]
    public void Tags_already_one_per_token_are_left_as_they_are()
    {
        Assert.Equal([1u, 2u], NerTokenTags.Widen(["Paris", "Ġrocks"], [1u, 2u]));
    }

    [Fact]
    public void A_long_sentence_is_widened_by_the_same_rule()
    {
        var widened = NerTokenTags.Widen(["Ty", "rell", "Ġrocks", "Ġevery", "Ġday"], [3u, 2u, 2u, 2u]);

        Assert.Equal([3u, 3u, 2u, 2u, 2u], widened);
    }

    /// <summary>
    /// The trainer's rule, edge cases included: a token that starts after a space moves to the next tag even when it is
    /// the first token or a space alone, and a word past the last tag reads key 0. The transformer maps its answers
    /// back to words by this same rule, so training must not read words any other way.
    /// </summary>
    [Fact]
    public void The_rule_is_the_trainers_even_for_spaces_before_and_between_words()
    {
        // "  Oslo  rocks" tokenizes as Ġ · ĠOslo · Ġ · Ġrocks.
        var widened = NerTokenTags.Widen(["Ġ", "ĠOslo", "Ġ", "Ġrocks"], [1u, 2u]);

        Assert.Equal([2u, 0u, 0u, 0u], widened);
    }

    [Fact]
    public void The_trainers_tokenizer_is_found_and_cuts_a_short_name_as_the_trainer_sees_it()
    {
        var tokenizer = NerTokenTags.TrainersTokenizer(new MLContext(seed: 1));

        var tokens = tokenizer.EncodeToTokens("Oslo rocks", out _).Select(t => t.Value).ToArray();

        Assert.Equal(["Os", "lo", "Ġrocks"], tokens);
        Assert.Equal([false, false, true], tokens.Select(NerTokenTags.StartsWord));
    }

    [Fact]
    public void Training_rows_carry_one_tag_key_per_token_and_the_tag_names()
    {
        var ml = new MLContext(seed: 1);
        var data = ml.Data.LoadFromEnumerable(new[]
        {
            new Sentence { Text = "Oslo rocks", Tags = "B-LOC O" },
            new Sentence { Text = "Paris shines today", Tags = "B-LOC O O" },
        });
        var prepared = ml.Transforms.Text.TokenizeIntoWords("words", nameof(Sentence.Tags), [' '])
            .Append(ml.Transforms.Conversion.MapValueToKey("keys", "words"))
            .Fit(data).Transform(data);

        var rows = NerTokenTags.Apply(ml, prepared, nameof(Sentence.Text), "keys");

        var keys = rows.Schema["keys"];
        Assert.IsType<KeyDataViewType>(((VectorDataViewType)keys.Type).ItemType);
        VBuffer<ReadOnlyMemory<char>> names = default;
        keys.GetKeyValues(ref names);
        Assert.Equal(["B-LOC", "O"], names.DenseValues().Select(n => n.ToString()));

        var tags = rows.GetColumn<VBuffer<uint>>("keys").Select(v => v.DenseValues().ToArray()).ToList();
        Assert.Equal([1u, 1u, 2u], tags[0]);       // Os · lo · Ġrocks
        Assert.Equal([1u, 2u, 2u], tags[1]);       // Paris · Ġshines · Ġtoday
        Assert.Equal(["Oslo rocks", "Paris shines today"], rows.GetColumn<string>(nameof(Sentence.Text)));
    }

    private sealed class Sentence
    {
        public string Text { get; set; } = "";
        public string Tags { get; set; } = "";
    }
}
