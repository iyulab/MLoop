using System.Globalization;
using System.Reflection;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using MLoop.Search.Ensemble;

namespace MLoop.Core.Training;

/// <summary>
/// Joins the class probabilities of a multiclass blend's members (<see cref="EnsembleChain"/>). Each member's probabilities become its share
/// of their logarithm (<see cref="ShareOfLog"/>); a class's score is the sum of its slot over the members, and the softmax of
/// the scores is the normalized weighted geometric mean.
/// </summary>
/// <remarks>
/// Summing slots across vectors is what no saveable ML.NET transform does, and a maximum-entropy model does exactly: a linear
/// score per class, then softmax, under the names and class annotations every scoring path reads. Its weights are known — one
/// where the slot is the class's own, zero elsewhere — and ML.NET builds such a model only by training it, so it is trained
/// without regularization on rows that state those weights: one slot set at a time, every class weighted with the probability
/// the weights give it.
/// </remarks>
internal static class MulticlassHead
{
    /// <summary>The column the members' shares are concatenated into.</summary>
    public const string Input = "MemberLogProbabilities";

    /// <summary>The most classes a blend is made for: building the head takes about a second at 30 classes and ten at 50.</summary>
    public const int MaxClasses = 30;

    // How far a slot is set on the rows that state the weights.
    private static readonly float[] Levels = [2, -2];

    /// <summary>The lambda that turns a member's probabilities into its share of the mean logarithm.</summary>
    public static string ShareOfLog(int count, int total) => string.Create(CultureInfo.InvariantCulture,
        $"(p) => {count} * log(max(p, {EnsembleSelection.SmallestProbability:0.000000}f)) / {total}");

    /// <summary>Builds the head for <paramref name="members"/> members and the classes of the key column <paramref name="label"/>.</summary>
    public static ITransformer Fit(MLContext mlContext, DataViewSchema.Column label, int members)
    {
        if (label.Type is not KeyDataViewType { Count: var count })
            throw new InvalidOperationException($"The members left '{label.Name}' a {label.Type}, not the key a multiclass model numbers its classes by.");
        var classes = (int)count;

        var definition = SchemaDefinition.Create(typeof(Row));
        var (features, key) = (definition[nameof(Row.Features)], definition[nameof(Row.Label)]);
        features.ColumnType = new VectorDataViewType(NumberDataViewType.Single, members * classes);
        features.ColumnName = Input;
        key.ColumnType = label.Type;
        key.ColumnName = label.Name;
        if (label.Annotations.Schema.GetColumnOrNull("KeyValues") is { Type: VectorDataViewType names } annotation)
            CopyNames.MakeGenericMethod(names.ItemType.RawType).Invoke(null, [label, annotation, key]);

        var rows = mlContext.Data.LoadFromEnumerable(Rows(members, classes), definition);
        return mlContext.MulticlassClassification.Trainers.LbfgsMaximumEntropy(new LbfgsMaximumEntropyMulticlassTrainer.Options
        {
            LabelColumnName = label.Name,
            FeatureColumnName = Input,
            ExampleWeightColumnName = nameof(Row.Weight),
            L1Regularization = 0,
            L2Regularization = 0,
            OptimizationTolerance = 1e-7f,
            MaximumNumberOfIterations = 500,
            NumberOfThreads = 1,
        }).Fit(rows);
    }

    private static IEnumerable<Row> Rows(int members, int classes)
    {
        // No slot set: every class alike, which holds the classes' own offsets at one value.
        for (var k = 0; k < classes; k++)
            yield return new Row { Features = new float[members * classes], Label = (uint)k, Weight = 1f / classes };
        for (var slot = 0; slot < members * classes; slot++)
        {
            foreach (var level in Levels)
            {
                var features = new float[members * classes];
                features[slot] = level;
                var others = classes - 1 + Math.Exp(level);
                for (var k = 0; k < classes; k++)
                    yield return new Row { Features = features, Label = (uint)k, Weight = (float)((k == slot % classes ? Math.Exp(level) : 1) / others) };
            }
        }
    }

    private static readonly MethodInfo CopyNames = typeof(MulticlassHead).GetMethod(nameof(CopyClassNames), BindingFlags.NonPublic | BindingFlags.Static)!;

    private static void CopyClassNames<T>(DataViewSchema.Column source, DataViewSchema.Column annotation, SchemaDefinition.Column target)
    {
        VBuffer<T> names = default;
        source.Annotations.GetValue(annotation.Name, ref names);
        target.AddAnnotation(annotation.Name, names, annotation.Type);
    }

    private sealed class Row
    {
        public float[] Features { get; set; } = [];
        // The class's slot: a key member of a row class is counted from zero.
        public uint Label { get; set; }
        public float Weight { get; set; }
    }
}
