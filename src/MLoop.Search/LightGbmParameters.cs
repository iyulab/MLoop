using System.Collections;
using System.Reflection;
using Microsoft.ML;

namespace MLoop.Search;

/// <summary>Sets LightGBM parameters ML.NET has no option for.</summary>
/// <remarks>
/// ML.NET's trainer keeps the parameters it hands to LightGBM in a dictionary that is not public; it is reached by reflection, and a test pins that it is
/// found. Where it is not, the trainer runs as it would have.
/// </remarks>
internal static class LightGbmParameters
{
    private const BindingFlags Hidden = BindingFlags.Instance | BindingFlags.NonPublic;

    /// <summary>Sets <paramref name="name"/> in every LightGBM trainer among the steps of <paramref name="trainer"/>, and says how many it found.</summary>
    public static int Set(object trainer, string name, string value)
    {
        var found = 0;
        foreach (var step in Steps(trainer))
        {
            if (step.GetType().Namespace != "Microsoft.ML.Trainers.LightGbm" || Field(step, "GbmOptions") is not Dictionary<string, object> options)
                continue;
            options[name] = value;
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
