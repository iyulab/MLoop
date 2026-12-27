using System.Text.Json;
using System.Text.Json.Serialization;

namespace MLoop.Core.Evaluation;

/// <summary>
/// Writes a metric table for a reader outside MLoop — a <c>--json</c> document, an HTTP answer — without the metrics that could not be
/// measured. The records on disk keep the worst value a double holds for them (<see cref="MetricSanitizer"/>), so that such a model never
/// wins a ranking; outside, that number read as a measurement of −1.8e308. A field without a value is absent, as everywhere in an answer.
/// </summary>
/// <remarks>Not for the records themselves: a metric left out of <c>metrics.json</c> would no longer lose.</remarks>
public sealed class MeasuredMetricsJsonConverter : JsonConverter<Dictionary<string, double>>
{
    public override Dictionary<string, double>? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null)
            return null;
        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Metrics are an object of names and numbers.");
        var metrics = new Dictionary<string, double>();
        while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
        {
            var name = reader.GetString()!;
            reader.Read();
            metrics[name] = JsonSerializer.Deserialize<double>(ref reader, options);
        }
        return metrics;
    }

    public override void Write(Utf8JsonWriter writer, Dictionary<string, double> value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        foreach (var (name, number) in value)
        {
            if (MetricSanitizer.IsUndefinedSentinel(name, number))
                continue;
            writer.WritePropertyName(name);
            JsonSerializer.Serialize(writer, number, options);
        }
        writer.WriteEndObject();
    }
}
