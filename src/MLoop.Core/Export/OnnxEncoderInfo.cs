using System.Security.Cryptography;
using MLoop.Core.Embedding;
using SkiaSharp;

namespace MLoop.Core.Export;

/// <summary>
/// The encoder in front of an exported head: the graph beside the manifest reads the vector this encoder gives for a picture,
/// not the picture. The encoder's weights are named — id, SHA-256, where they are downloaded from — and not copied; everything
/// between the picture and the head's input that is not in a graph (resize, crop, scaling, pooling, normalization) is written
/// here as rules.
/// </summary>
public sealed record OnnxEncoderInfo
{
    /// <summary>The data column that names the picture.</summary>
    public required string Column { get; init; }

    public required string Id { get; init; }

    /// <summary>The catalog's version of the encoder; a change of weights is a change of version.</summary>
    public required string Version { get; init; }

    /// <summary>SHA-256 of the encoder's graph file, lowercase hex; null when the encoder was added without one pinned.</summary>
    public string? Sha256 { get; init; }

    /// <summary>Where the encoder's graph is downloaded from; null for an encoder that was added from a file.</summary>
    public string? Url { get; init; }

    /// <summary>The weights' license (SPDX), when the encoder's definition names it.</summary>
    public string? License { get; init; }

    /// <summary>The length of one vector — the width of the head's input.</summary>
    public required int Dimension { get; init; }

    /// <summary>The encoder graph's input: pixel values, <c>[pictures, 3, crop, crop]</c>, float32, channels R G B.</summary>
    public required string InputName { get; init; }

    /// <summary>The encoder graph's output the vector is read from.</summary>
    public required string OutputName { get; init; }

    /// <summary><c>first-token</c>: the output is <c>[pictures, tokens, dimension]</c> and the vector is token 0; <c>none</c>: the output is already <c>[pictures, dimension]</c>.</summary>
    public required string Pooling { get; init; }

    /// <summary><c>l2</c>: the pooled vector is divided by its Euclidean length before the head reads it.</summary>
    public required string Normalization { get; init; }

    public required OnnxImagePreprocessingInfo Preprocessing { get; init; }

    /// <summary>The whole path from a picture to the answer, in words.</summary>
    public required string Reads { get; init; }

    /// <summary>
    /// Pictures made from a rule, with what each step gives for them here — for an implementation of the path elsewhere to
    /// compare itself with. Null when the encoder could not be run to make them.
    /// </summary>
    public IReadOnlyList<OnnxConformanceSample>? Conformance { get; init; }

    /// <summary>The description of <paramref name="definition"/> reading <paramref name="column"/>.</summary>
    public static OnnxEncoderInfo Of(string column, EncoderDefinition definition, IReadOnlyList<OnnxConformanceSample>? conformance = null)
    {
        ArgumentNullException.ThrowIfNull(definition);
        var p = definition.Preprocessing ?? throw new ArgumentException("An image encoder has image preprocessing.", nameof(definition));
        var pooling = definition.Pooling == EncoderPooling.FirstToken ? "first-token" : "none";
        return new OnnxEncoderInfo
        {
            Column = column,
            Id = definition.Id,
            Version = definition.Version,
            Sha256 = definition.Sha256,
            Url = definition.Url,
            License = definition.License,
            Dimension = definition.Dimension,
            InputName = definition.InputName,
            OutputName = definition.OutputName,
            Pooling = pooling,
            Normalization = "l2",
            Preprocessing = OnnxImagePreprocessingInfo.Of(p),
            Reads = $"decode the picture to 8-bit RGB; apply `preprocessing`; run the encoder graph ({definition.InputName} -> {definition.OutputName}); " +
                    (pooling == "first-token" ? "take token 0 of each picture's output; " : "") +
                    $"divide the vector by its Euclidean length; feed it to {OnnxLinearHead.InputName} of the graph beside this manifest. " +
                    "The encoder graph is not in this export: it is the file `sha256` names" +
                    (definition.Url is null ? " (added from a file, so no download address is recorded)." : ", downloaded from `url`."),
            Conformance = conformance,
        };
    }
}

/// <summary>How a decoded picture becomes the encoder's input.</summary>
public sealed record OnnxImagePreprocessingInfo
{
    /// <summary>The name of this arithmetic (<see cref="ImagePreprocessor.Revision"/>): part of a vector's identity beside the weights.</summary>
    public required string Revision { get; init; }

    /// <summary><c>shortest-edge</c>: the shortest edge becomes <see cref="ShortestEdge"/>, the other in proportion; <c>square</c>: both edges become it.</summary>
    public required string Resize { get; init; }

    public required int ShortestEdge { get; init; }

    /// <summary>The side of the square cut from the centre of the resized picture.</summary>
    public required int CropSize { get; init; }

    /// <summary>The resampling filter and its arithmetic.</summary>
    public required string Resample { get; init; }

    /// <summary>Subtracted per channel (R, G, B) after the pixel values are divided by 255.</summary>
    public required IReadOnlyList<float> Mean { get; init; }

    /// <summary>Divided by per channel (R, G, B) after the mean is subtracted.</summary>
    public required IReadOnlyList<float> Std { get; init; }

    /// <summary>The steps in order, in words.</summary>
    public required string Steps { get; init; }

    public static OnnxImagePreprocessingInfo Of(ImagePreprocessing p)
    {
        ArgumentNullException.ThrowIfNull(p);
        var square = p.Resize == ImageResize.Square;
        return new OnnxImagePreprocessingInfo
        {
            Revision = ImagePreprocessor.Revision,
            Resize = square ? "square" : "shortest-edge",
            ShortestEdge = p.ShortestEdge,
            CropSize = p.CropSize,
            Resample = "bicubic (a = -0.5) with antialiasing, as Pillow resamples 8-bit images: horizontal pass then vertical pass, coefficients in fixed point (22 fractional bits), rounded to 8 bits after each pass",
            Mean = p.Mean,
            Std = p.Std,
            Steps = "1. RGB, 8 bits a channel; where the picture has transparency, the colour stored under it (alpha is dropped, not composited). " +
                    (square
                        ? $"2. Resize to {p.ShortestEdge} x {p.ShortestEdge}, the aspect ratio given up. "
                        : $"2. Resize so the shortest edge is {p.ShortestEdge}; the other edge is int(other * {p.ShortestEdge} / shortest), truncated. ") +
                    $"3. Cut the centre {p.CropSize} x {p.CropSize}: left = (width - {p.CropSize}) div 2, top = (height - {p.CropSize}) div 2. " +
                    "4. value / 255, minus `mean`, divided by `std`, per channel. " +
                    $"5. Lay out as [3, {p.CropSize}, {p.CropSize}]: channel, row, column.",
        };
    }
}

/// <summary>
/// A picture made from a rule and what the path gives for it here. An implementation elsewhere builds the same picture, runs
/// its own path, and compares: the pixels after the resize and the crop are whole numbers and compare exactly; the vector and
/// the score are float32 results of a runtime and compare closely, not bit for bit.
/// </summary>
public sealed record OnnxConformanceSample
{
    public required string Name { get; init; }
    public required int Width { get; init; }
    public required int Height { get; init; }

    /// <summary>The rule that gives the picture's pixel at column x, row y (both from 0), in whole-number arithmetic.</summary>
    public required string Pixels { get; init; }

    /// <summary>SHA-256 of the picture as <c>height × width × 3</c> bytes, row by row, R G B within a pixel — to check the rule was followed.</summary>
    public required string RgbSha256 { get; init; }

    /// <summary>SHA-256 of the resized and cropped picture as <c>crop × crop × 3</c> bytes, laid out the same way — before the scaling of step 4.</summary>
    public required string CroppedRgbSha256 { get; init; }

    /// <summary>The vector the head reads for this picture (pooled, normalized).</summary>
    public required IReadOnlyList<float> Embedding { get; init; }

    /// <summary>The head's output for that vector: one probability per class, in <c>label.classes</c> order.</summary>
    public IReadOnlyList<float>? Score { get; init; }
}

/// <summary>The pictures conformance samples are made of: rules in whole numbers, so any language builds the same bytes.</summary>
public static class OnnxConformancePictures
{
    /// <summary>A rule-made picture: its name, size, the rule in words, and the rule.</summary>
    public sealed record Picture(string Name, int Width, int Height, string Rule, Func<int, int, (byte R, byte G, byte B)> At)
    {
        /// <summary>The picture as <c>height × width × 3</c> bytes, row by row, R G B within a pixel.</summary>
        public byte[] Rgb()
        {
            var rgb = new byte[Width * Height * 3];
            for (var y = 0; y < Height; y++)
                for (var x = 0; x < Width; x++)
                {
                    var (r, g, b) = At(x, y);
                    var at = (y * Width + x) * 3;
                    (rgb[at], rgb[at + 1], rgb[at + 2]) = (r, g, b);
                }
            return rgb;
        }

        /// <summary>The picture as a PNG — lossless, so decoding it gives <see cref="Rgb"/> back.</summary>
        public byte[] Png()
        {
            var rgb = Rgb();
            using var bitmap = new SKBitmap(new SKImageInfo(Width, Height, SKColorType.Rgba8888, SKAlphaType.Opaque));
            var pixels = new byte[Width * Height * 4];
            for (var i = 0; i < Width * Height; i++)
            {
                rgb.AsSpan(i * 3, 3).CopyTo(pixels.AsSpan(i * 4));
                pixels[i * 4 + 3] = 255;
            }
            System.Runtime.InteropServices.Marshal.Copy(pixels, 0, bitmap.GetPixels(), pixels.Length);
            using var image = SKImage.FromBitmap(bitmap);
            using var data = image.Encode(SKEncodedImageFormat.Png, 100);
            return data.ToArray();
        }
    }

    /// <summary>
    /// Two pictures: one larger than any catalog encoder's resize target in both edges (the resize shrinks it — the antialiased
    /// case), one narrower than it (the resize enlarges it), neither square.
    /// </summary>
    public static IReadOnlyList<Picture> All { get; } =
    [
        new("bands-320x272", 320, 272,
            "R = (3*x + 5*y) mod 256; G = (x xor y) mod 256; B = ((x*x + y*y) div 16) mod 256",
            (x, y) => ((byte)((3 * x + 5 * y) % 256), (byte)((x ^ y) % 256), (byte)((x * x + y * y) / 16 % 256))),
        new("weave-150x301", 150, 301,
            "R = (7*x + y) mod 256; G = (x*y) mod 256; B = 255 - ((x + 2*y) mod 256)",
            (x, y) => ((byte)((7 * x + y) % 256), (byte)(x * y % 256), (byte)(255 - (x + 2 * y) % 256))),
    ];

    /// <summary>
    /// What <paramref name="embedder"/>'s path gives for each picture, and <paramref name="score"/> for its vector when given.
    /// </summary>
    public static IReadOnlyList<OnnxConformanceSample> Samples(ImageEmbedder embedder, Func<float[], float[]>? score = null)
    {
        ArgumentNullException.ThrowIfNull(embedder);
        var preprocessing = embedder.Encoder.Preprocessing!;
        var samples = new List<OnnxConformanceSample>();
        foreach (var picture in All)
        {
            var png = picture.Png();
            var vector = embedder.Embed([png]).Vectors[0];
            samples.Add(new OnnxConformanceSample
            {
                Name = picture.Name,
                Width = picture.Width,
                Height = picture.Height,
                Pixels = picture.Rule,
                RgbSha256 = Convert.ToHexStringLower(SHA256.HashData(picture.Rgb())),
                CroppedRgbSha256 = Convert.ToHexStringLower(SHA256.HashData(ImagePreprocessor.CroppedPixels(png, preprocessing))),
                Embedding = vector,
                Score = score?.Invoke(vector),
            });
        }
        return samples;
    }
}
