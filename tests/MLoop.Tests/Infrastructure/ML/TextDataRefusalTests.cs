using System.Text;
using MLoop.Ops.Configuration;
using MLoop.Ops.ML;

namespace MLoop.Tests.Infrastructure.ML;

/// <summary>
/// A text task that cannot learn from a table is refused before an experiment is made (<see cref="TrainingInput.TextDataRefusal"/>):
/// text in letters the pretrained model cannot read, a NER row whose tags do not match its words, no column saying where an answer
/// starts, a text column with nothing in it. Before this each one trained or failed after the experiment was made — a Korean table
/// given to text classification trained ten epochs on its punctuation and was promoted.
/// </summary>
public sealed class TextDataRefusalTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "mloop-textrefusal-" + Guid.NewGuid().ToString("N"));

    public TextDataRefusalTests() => Directory.CreateDirectory(_directory);

    public void Dispose()
    {
        try { Directory.Delete(_directory, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private string Write(string name, string header, IEnumerable<string> rows, Encoding? encoding = null)
    {
        var path = Path.Combine(_directory, name);
        File.WriteAllText(path, header + "\n" + string.Join("\n", rows) + "\n", encoding ?? new UTF8Encoding(false));
        return path;
    }

    private static ModelDefinition Definition(string task, string label, Dictionary<string, ColumnOverride>? columns = null) =>
        new() { Task = task, Label = label, Columns = columns };

    private static readonly string[] KoreanReviews =
    [
        "배송이 정말 마음에 들어요,칭찬", "포장이 엉망이라 환불받고 싶어요,불만", "화면은 언제 다시 들어오나요?,문의",
        "가격이 훌륭해서 또 사고 싶어요,칭찬", "소리가 전혀 작동하지 않아요,불만", "색상을 바꿀 수 있나요?,문의",
    ];

    private static readonly string[] EnglishReviews =
    [
        "The delivery is excellent,praise", "The packaging broke after two days,complaint", "When will the screen be back?,question",
        "Really happy with the price,praise", "The sound does not work at all,complaint", "Can I change the colour?,question",
    ];

    [Fact]
    public void Korean_text_for_text_classification_is_refused_and_the_encoder_route_is_named()
    {
        var file = Write("reviews.csv", "Text,Label", KoreanReviews);

        var refusal = TrainingInput.TextDataRefusal(file, Definition("text-classification", "Label"), allowUnreadText: false);

        Assert.NotNull(refusal);
        Assert.Contains("'Text'", refusal.Message, StringComparison.Ordinal);
        Assert.Contains("Latin-1", refusal.Message, StringComparison.Ordinal);
        Assert.Contains("mloop encoder install multilingual-minilm", refusal.Hint, StringComparison.Ordinal);
        Assert.Contains("--task multiclass-classification", refusal.Hint, StringComparison.Ordinal);
        Assert.Contains("--allow-unread-text", refusal.Hint, StringComparison.Ordinal);
    }

    [Fact]
    public void The_same_table_trains_when_the_user_asks_for_it() =>
        Assert.Null(TrainingInput.TextDataRefusal(Write("reviews.csv", "Text,Label", KoreanReviews), Definition("text-classification", "Label"), allowUnreadText: true));

    [Fact]
    public void A_Korean_table_saved_as_CP949_is_read_as_Korean_and_refused()
    {
        Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
        var file = Write("reviews-cp949.csv", "Text,Label", KoreanReviews, Encoding.GetEncoding(949));

        Assert.NotNull(TrainingInput.TextDataRefusal(file, Definition("text-classification", "Label"), allowUnreadText: false));
    }

    [Fact]
    public void English_text_passes()
    {
        var file = Write("reviews.csv", "Text,Label", EnglishReviews);

        Assert.Null(TrainingInput.TextDataRefusal(file, Definition("text-classification", "Label"), allowUnreadText: false));
    }

    [Fact]
    public void Latin_text_with_a_few_Korean_names_still_trains()
    {
        var file = Write("reviews.csv", "Text,Label", EnglishReviews.Select((row, i) => i == 0 ? "민수 says the delivery is excellent,praise" : row));

        Assert.Null(TrainingInput.TextDataRefusal(file, Definition("text-classification", "Label"), allowUnreadText: false));
    }

    [Fact]
    public void Korean_pairs_for_sentence_similarity_name_the_regression_with_the_encoder_on_both_columns()
    {
        var file = Write("pairs.csv", "sentence1,sentence2,score",
            ["민수가 부산에 갔다,민수는 부산을 방문했다,5", "지영이 차를 샀다,비가 온다,0", "서준이 빵을 굽는다,서준은 빵집을 한다,4", "하은이 책을 읽는다,주가가 내렸다,0"]);

        var refusal = TrainingInput.TextDataRefusal(file, Definition("sentence-similarity", "score"), allowUnreadText: false);

        Assert.NotNull(refusal);
        Assert.Contains("--task regression", refusal.Hint, StringComparison.Ordinal);
        Assert.Contains("sentence1 and sentence2", refusal.Hint, StringComparison.Ordinal);
    }

    private static readonly string[] KoreanPeople = ["민수", "지영", "서준", "하은", "도윤", "수빈"];
    private static readonly string[] KoreanCities = ["부산", "대구", "광주", "인천", "대전", "울산"];

    [Theory]
    [InlineData("ner")]
    [InlineData("question-answering")]
    public void Korean_text_for_ner_or_question_answering_says_this_version_has_no_model_that_reads_it(string task)
    {
        // Rows that differ, as a real table's do: a column with one value in every row is not a feature the loader keeps.
        var file = task == "ner"
            ? Write("korean.csv", "Sentence,Label", KoreanPeople.Zip(KoreanCities, (p, c) => $"{p} 씨는 {c}에 산다,B-PER O O B-LOC"))
            : Write("korean.csv", "context,question,answer,answer_start",
                KoreanPeople.Zip(KoreanCities, (p, c) => $"{p}는 {c}에 있는 회사에 다닌다.,{p}는 어디서 일하나요?,{c},{p.Length + 2}"));
        var label = task == "ner" ? "Label" : "answer";

        var refusal = TrainingInput.TextDataRefusal(file, Definition(task, label), allowUnreadText: false);

        Assert.NotNull(refusal);
        Assert.Contains("This version has no", refusal.Hint, StringComparison.Ordinal);
        Assert.DoesNotContain("encoder", refusal.Hint, StringComparison.Ordinal);
    }

    [Fact]
    public void A_ner_row_with_one_tag_short_is_named_by_its_row_number_with_its_words_and_tags()
    {
        var file = Write("tags.csv", "Sentence,Label",
            ["Alice lives in Paris,B-PER O O B-LOC", "Bob works for Acme,B-PER O O B-ORG", "We meet Carol on Friday,O O B-PER O"]);

        var refusal = TrainingInput.TextDataRefusal(file, Definition("ner", "Label"), allowUnreadText: false);

        Assert.NotNull(refusal);
        Assert.Contains("Row 3 has 5 word(s) and 4 tag(s)", refusal.Message, StringComparison.Ordinal);
        Assert.Contains("We meet Carol on Friday", refusal.Message, StringComparison.Ordinal);
        Assert.Contains("one tag per space-separated word", refusal.Hint, StringComparison.Ordinal);
    }

    private static readonly string[] Companies = ["Acme", "Globex", "Initech", "Hooli", "Wonka", "Tyrell"];
    private static readonly string[] People = ["Al", "Bob", "Cora", "David", "Esther", "Frances"];   // starts that differ, as a real table's do

    [Fact]
    public void A_question_answering_table_without_a_start_position_is_refused_before_training()
    {
        var file = Write("qa.csv", "context,question,answer",
            Companies.Select((c, i) => $"Alice{i} works at {c} in Paris. The office is busy.,Where does Alice{i} work?,{c}"));

        var refusal = TrainingInput.TextDataRefusal(file, Definition("question-answering", "answer"), allowUnreadText: false);

        Assert.NotNull(refusal);
        Assert.Contains("says where each answer starts in 'context'", refusal.Message, StringComparison.Ordinal);
        Assert.Contains("character position", refusal.Hint, StringComparison.Ordinal);
    }

    [Fact]
    public void The_same_table_with_its_start_positions_passes()
    {
        var file = Write("qa.csv", "context,question,answer,answer_start",
            People.Zip(Companies, (p, c) => $"{p} works at {c} in Paris. The office is busy.,Where does {p} work?,{c},{p.Length + 10}"));

        Assert.Null(TrainingInput.TextDataRefusal(file, Definition("question-answering", "answer"), allowUnreadText: false));
    }

    [Fact]
    public void A_text_column_empty_in_every_row_is_named_before_the_reader_meets_it()
    {
        var file = Write("empty.csv", "Text,Label", ["\"\",praise", "\"\",complaint", "\"\",question"]);

        var refusal = TrainingInput.TextDataRefusal(file, Definition("text-classification", "Label"), allowUnreadText: false);

        Assert.NotNull(refusal);
        Assert.Contains("'Text' is empty in every row of empty.csv", refusal.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void A_column_the_selection_leaves_out_is_not_the_text_that_is_judged()
    {
        var file = Write("two.csv", "Original,Text,Label", KoreanReviews.Zip(EnglishReviews, (korean, english) => $"{korean.Split(',')[0]},{english}"));
        var definition = Definition("text-classification", "Label");
        Assert.NotNull(TrainingInput.TextDataRefusal(file, definition, allowUnreadText: false));

        File.WriteAllText(Path.Combine(_directory, "out.txt"), "Orig*\n");
        definition.Features = new() { Drop = ["@out.txt"] };

        Assert.Null(TrainingInput.TextDataRefusal(file, definition, allowUnreadText: false, projectRoot: _directory));
    }

    [Fact]
    public void A_column_whose_text_encoder_is_not_installed_is_refused_before_the_data_is_read()
    {
        var before = Environment.GetEnvironmentVariable("MLOOP_ENCODERS");
        Environment.SetEnvironmentVariable("MLOOP_ENCODERS", Path.Combine(_directory, "no-encoders"));
        try
        {
            var definition = Definition("multiclass-classification", "Label",
                new Dictionary<string, ColumnOverride> { ["Text"] = new() { Type = "text", Encoder = "multilingual-minilm" } });

            var refusal = TrainingInput.EncoderColumnsRefusal(definition);

            Assert.NotNull(refusal);
            Assert.Contains("'Text'", refusal.Message, StringComparison.Ordinal);
            Assert.Contains("Encoder 'multilingual-minilm' is not installed", refusal.Hint, StringComparison.Ordinal);
        }
        finally
        {
            Environment.SetEnvironmentVariable("MLOOP_ENCODERS", before);
        }
    }

    [Fact]
    public void A_table_without_an_encoder_column_is_not_asked_about_encoders() =>
        Assert.Null(TrainingInput.EncoderColumnsRefusal(Definition("multiclass-classification", "Label",
            new Dictionary<string, ColumnOverride> { ["Text"] = new() { Type = "text" } })));

    [Fact]
    public void A_table_task_is_not_asked() =>
        Assert.Null(TrainingInput.TextDataRefusal(Write("reviews.csv", "Text,Label", KoreanReviews), Definition("multiclass-classification", "Label"), allowUnreadText: false));
}
