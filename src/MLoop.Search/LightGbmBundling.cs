using Microsoft.ML;

namespace MLoop.Search;

/// <summary>Turns off LightGBM's bundling of features that are never non-zero together, where making the bundles takes longer than it saves.</summary>
/// <remarks>
/// LightGBM makes the bundles before the first tree, comparing each feature with the bundles so far, and nothing can stop it there: ML.NET looks for
/// a cancellation between trees. Text makes hundreds of thousands of features. Measured on 500 long documents of ten classes (150,000 features, 25
/// iterations): 115 s to make the data set and 50 s for the trees with bundles, 3 s and 67 s without. On 400,000 features the bundles were not made after
/// three minutes. On 64,000 features they pay: 58 s with, 79 s without. The model is the same either way.
/// </remarks>
internal static class LightGbmBundling
{
    /// <summary>Features from which the bundles are not made.</summary>
    public const int WideFrom = 100_000;

    /// <summary>Turns the bundling off in every LightGBM trainer among the steps of <paramref name="trainer"/>, and says how many it found.</summary>
    public static int TurnOff(IEstimator<ITransformer> trainer) => LightGbmParameters.Set(trainer, "enable_bundle", "false");
}
