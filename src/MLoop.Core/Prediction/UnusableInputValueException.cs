namespace MLoop.Core.Prediction;

/// <summary>The rows hold a number no model can compute with, and the model gave no answer for it: the caller's to change.</summary>
public sealed class UnusableInputValueException(string message) : ArgumentException(message);
