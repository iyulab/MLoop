namespace MLoop.Search.Networks;

/// <summary>What a trained network computes, for a reader that writes it in another form.</summary>
/// <remarks>
/// An input <c>x</c> becomes <c>z = (x - Centre) * Spread</c>, which is 0 where it is no number and otherwise held within <see cref="WildestInput"/>
/// either way, then <c>z / sqrt(1 + (z / Bound)²)</c> times its factor. Each layer is <c>x · Weights * Scale + Biases</c>, and every one but the
/// last is followed by mish, <c>x * tanh(ln(1 + eˣ))</c> with the exponent held within <see cref="WildestExponent"/>. The answer is the last layer's one value
/// times <see cref="LabelSpread"/> plus <see cref="LabelMean"/>, held between <see cref="Lowest"/> and <see cref="Highest"/>.
/// </remarks>
public sealed record NetworkParameters
{
    /// <summary>Where an input is held on the net's scale, before the soft bound.</summary>
    public const float WildestInput = 1e6f;

    /// <summary>Where the soft bound of an input levels off.</summary>
    public const float Bound = 3f;

    /// <summary>Past this either way the exponential in mish no longer changes the answer.</summary>
    public const float WildestExponent = 20f;

    /// <summary>What is taken from each input.</summary>
    public required float[] Centre { get; init; }

    /// <summary>What each input is then multiplied by; 0 for a constant one.</summary>
    public required float[] Spread { get; init; }

    /// <summary>The learned factor of each input.</summary>
    public required float[] Factors { get; init; }

    /// <summary>The layers in order; the last has one output.</summary>
    public required IReadOnlyList<NetworkLayer> Layers { get; init; }

    /// <summary>What a unit of the last layer is worth in the label.</summary>
    public required float LabelSpread { get; init; }

    /// <summary>The label the last layer answers with 0.</summary>
    public required float LabelMean { get; init; }

    /// <summary>The lowest answer the net gives.</summary>
    public required float Lowest { get; init; }

    /// <summary>The highest answer the net gives.</summary>
    public required float Highest { get; init; }
}

/// <summary>One layer of a network.</summary>
/// <param name="From">Its inputs.</param>
/// <param name="To">Its outputs.</param>
/// <param name="Weights">A row of <paramref name="To"/> weights per input.</param>
/// <param name="Biases">One per output.</param>
/// <param name="Scale">What the weighted sums are multiplied by, before the biases.</param>
public sealed record NetworkLayer(int From, int To, float[] Weights, float[] Biases, float Scale);
