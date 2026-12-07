namespace MLoop.Core.Prediction;

/// <summary>Rows to predict that hold no value in any column the model reads. The message names the rows, the columns and what to do.</summary>
public sealed class EmptyInputRowException(string message) : ArgumentException(message);
