using System.Collections;
using System.Reflection;
using Microsoft.ML;

namespace MLoop.Search;

/// <summary>Turns off LightGBM's bundling of features that are never non-zero together, where making the bundles takes longer than it saves.</summary>
/// <remarks>
/// LightGBM makes the bundles before the first tree, comparing each feature with the bundles so far, and nothing can stop it there: ML.NET looks for
/// a cancellation between trees. Text makes hundreds of thousands of features. Measured on 500 long documents of ten classes (150,000 features, 25
/// iterations): 115 s to make the data set and 50 s for the trees with bundles, 3 s and 67 s without. On 400,000 features the bundles were not made after
/// three minutes. On 64,000 features they pay: 58 s with, 79 s without. The model is the same either way.
/// <para>
/// ML.NET has no option for it. Its trainer keeps the parameters it hands to LightGBM in a dictionary that is not public; it is reached by reflection, and
/// a test pins that it is found. Where it is not, the trainer runs as it would have.
/// </para>
/// </remarks>
internal static class LightGbmBundling
{
    /// <summary>Features from which the bundles are not made.</summary>
    public const int WideFrom = 100_000;

    private const BindingFlags Hidden = BindingFlags.Instance | BindingFlags.NonPublic;

    /// <summary>Turns the bundling off in every LightGBM trainer among the steps of <paramref name="trainer"/>, and says how many it found.</summary>
    public static int TurnOff(IEstimator<ITransformer> trainer)
    {
        var found = 0;
        foreach (var step in Steps(trainer))
        {
            if (step.GetType().Namespace != "Microsoft.ML.Trainers.LightGbm" || Field(step, "GbmOptions") is not Dictionary<string, object> options)
                continue;
            options["enable_bundle"] = "false";
            found++;
        }
        return found;
    }

    // A chain keeps its steps in an array that is not public; a chain can hold a chain.
    private static IEnumerable<object> Steps(object estimator)
        => Field(estimator, "_estimators") is IEnumerable steps ? steps.Cast<object>().SelectMany(Steps) : [estimator];

    private static object? Field(object from, string name)
    {
        for (var type = from.GetType(); type is not null; type = type.BaseType)
        {
            if (type.GetField(name, Hidden) is { } field)
                return field.GetValue(from);
        }
        return null;
    }
}
