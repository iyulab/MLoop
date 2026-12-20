namespace MLoop.Core.Models;

/// <summary>
/// The periods a run split by time (<see cref="TrainingConfig.SplitTime"/>) trained and tested on, as the cells are written — what tells whether the
/// score is for as far ahead as the model will be asked: one tested on the next two months says little about three years.
/// </summary>
/// <param name="Column">The time column.</param>
/// <param name="TrainFrom">The earliest time trained on.</param>
/// <param name="TrainTo">The latest time trained on.</param>
/// <param name="TestFrom">The earliest time tested on.</param>
/// <param name="TestTo">The latest time tested on.</param>
/// <param name="TestTimes">How many different times were tested on.</param>
public sealed record TestPeriod(string Column, string TrainFrom, string TrainTo, string TestFrom, string TestTo, int TestTimes);
