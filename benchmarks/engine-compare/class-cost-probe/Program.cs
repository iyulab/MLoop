// What one fit of each multiclass trainer costs as the classes grow, at the settings a search tries first.
// usage: ClassCostProbe <trainer> <classes> <rows> <text|numeric> [threads] [seed]
// or:    ClassCostProbe csv <classes> <rows> text 4 1 <path>
// Prints one line: trainer classes rows table features fit-seconds score-seconds accuracy
using System.Diagnostics;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search;
using MLoop.Search.Candidates;
using MLoop.Search.Tuning;

var (trainer, classes, rows, table) = (args[0], int.Parse(args[1]), int.Parse(args[2]), args[3]);
var threads = args.Length > 4 ? int.Parse(args[4]) : 4;
var seed = args.Length > 5 ? int.Parse(args[5]) : 1;
var withText = table == "text";

// Each class has a few words of its own among words every class shares, a centre in two numbers, and leans towards some categories.
// Class sizes are uneven (1/rank), as codes in a register are. A quarter as many rows again are drawn for the score.
var random = new Random(seed);
string Word() => string.Concat(Enumerable.Range(0, random.Next(4, 9)).Select(_ => (char)('a' + random.Next(26))));
var shared = Enumerable.Range(0, 1500).Select(_ => Word()).ToArray();
var own = Enumerable.Range(0, classes).Select(_ => Enumerable.Range(0, 5).Select(_ => Word()).ToArray()).ToArray();
var centres = Enumerable.Range(0, classes).Select(_ => (random.NextDouble() * 20, random.NextDouble() * 20)).ToArray();
var weights = Enumerable.Range(1, classes).Select(r => 1.0 / r).ToArray();
var total = weights.Sum();

Row Draw(int? given)
{
    var c = given ?? 0;
    if (given is null)
        for (var u = random.NextDouble() * total; c < classes - 1 && (u -= weights[c]) > 0; c++) { }
    var words = Enumerable.Range(0, random.Next(4, 12)).Select(_ => random.NextDouble() < 0.35 ? own[c][random.Next(5)] : shared[random.Next(shared.Length)]);
    return new Row
    {
        Label = $"C{c:D3}",
        Text = string.Join(' ', words),
        CatA = $"a{(random.NextDouble() < 0.6 ? c % 40 : random.Next(40))}",
        CatB = $"b{(random.NextDouble() < 0.6 ? c / 7 % 25 : random.Next(25))}",
        X = (float)(centres[c].Item1 + random.NextDouble() * 4),
        Y = (float)(centres[c].Item2 + random.NextDouble() * 4),
        Z = (float)random.NextDouble(),
    };
}

// "csv" as the trainer writes the training rows to the path given last instead, for a run of the command itself.
if (trainer == "csv")
{
    File.WriteAllLines(args[^1], Enumerable.Range(0, rows).Select(i => Draw(i < classes ? i : null))
        .Select(r => FormattableString.Invariant($"{r.Text},{r.CatA},{r.CatB},{r.X:F3},{r.Y:F3},{r.Z:F3},{r.Label}")).Prepend("Text,CatA,CatB,X,Y,Z,Code"));
    return;
}

var ml = new MLContext(seed);
var train = ml.Data.LoadFromEnumerable(Enumerable.Range(0, rows).Select(i => Draw(i < classes ? i : null)).ToArray());
var test = ml.Data.LoadFromEnumerable(Enumerable.Range(0, rows / 4).Select(_ => Draw(null)).ToArray());
var roles = new ColumnRoles("Label",
[
    new("Text", withText ? ColumnRole.Text : ColumnRole.Ignored), new("CatA", ColumnRole.Categorical), new("CatB", ColumnRole.Categorical),
    new("X", ColumnRole.Numeric), new("Y", ColumnRole.Numeric), new("Z", ColumnRole.Numeric),
]);

var featurizer = Featurizer.Build(ml, train.Schema, roles)!.Fit(train);
var features = ml.Data.Cache(featurizer.Transform(train));
var width = ((VectorDataViewType)features.Schema["Features"].Type).Size;
features.GetColumn<float[]>("Features").Count();   // fills the cache, so the fit alone is timed

var candidate = CandidateCatalog.Multiclass().First(c => c.Name == trainer);
var point = new CostFrugalTuner(candidate.Space, seed, startingPoints: [.. candidate.StartingPoints.Select(candidate.Space.PointOf)]).Propose(0);
var estimator = candidate.Build(ml, point, new TrainerColumns("Label", "Features"), new SearchSettings(seed, threads));
var clock = Stopwatch.StartNew();
var model = estimator.Fit(features);
var fit = clock.Elapsed.TotalSeconds;
clock.Restart();
var scored = model.Transform(featurizer.Transform(test));
var pairs = test.GetColumn<string>("Label").Zip(scored.GetColumn<string>("PredictedLabel")).ToArray();
Console.WriteLine(FormattableString.Invariant(
    $"{trainer,-26} {classes,4} {rows,6} {table,-8} {width,6} {fit,8:F2} {clock.Elapsed.TotalSeconds,6:F2} {pairs.Count(p => p.First == p.Second) / (double)pairs.Length:F3}"));

internal sealed class Row
{
    public string Label { get; set; } = "";
    public string Text { get; set; } = "";
    public string CatA { get; set; } = "";
    public string CatB { get; set; } = "";
    public float X { get; set; }
    public float Y { get; set; }
    public float Z { get; set; }
}
