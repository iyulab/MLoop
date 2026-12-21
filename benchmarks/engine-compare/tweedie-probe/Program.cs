using System.Globalization;
using System.Text.Json;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers.FastTree;
using MLoop.Search;
using MLoop.Search.Candidates;

// Whether FastTreeTweedie earns a place among the regression candidates on a label that is mostly 0 and otherwise a skewed amount.
// Outside the product: it runs the product's own search (TrialRunner) twice on the same rows and seed, with and without the trainer, ranked by
// rmse, and scores each chosen model on the same held-out rows. args: train.csv test.csv label budgetSeconds seed [maxTrials]
// With maxTrials and a budget that never binds, both searches are repeatable: a search that stops on the clock tries as many trials as the
// machine allows that minute, and the difference between two runs of one arm was as large as the one between the arms.
// Prints one JSON object: the test rmse and mae of each arm, the trainer each chose, and how many of the second arm's trials were Tweedie.
var (trainPath, testPath, label, budget, seed) = (args[0], args[1], args[2], int.Parse(args[3]), int.Parse(args[4]));
int? maxTrials = args.Length > 5 ? int.Parse(args[5]) : null;

var ml = new MLContext(seed);
var header = File.ReadLines(trainPath).First().Split(',');
var loader = ml.Data.CreateTextLoader(new TextLoader.Options
{
    HasHeader = true,
    Separators = [','],
    Columns = [.. header.Select((h, i) => new TextLoader.Column(h, DataKind.Single, i))],
});
var train = loader.Load(trainPath);
var test = loader.Load(testPath);
var roles = new ColumnRoles(label, header.Where(h => h != label).Select(h => new KeyValuePair<string, ColumnRole>(h, ColumnRole.Numeric)));

var plain = CandidateCatalog.Regression();
var fastTree = plain.Single(c => c.Name == "FastTree");
// FastTree's own space and starting points, its trainer swapped for the Tweedie loss: what the catalog would add.
var tweedie = fastTree with
{
    Name = "FastTreeTweedie",
    Build = (context, p, c, s) => context.Regression.Trainers.FastTreeTweedie(new FastTreeTweedieTrainer.Options
    {
        NumberOfLeaves = p.Int("NumberOfLeaves"),
        NumberOfTrees = p.Int("NumberOfTrees"),
        MinimumExampleCountPerLeaf = p.Int("MinimumExampleCountPerLeaf"),
        LearningRate = p["LearningRate"],
        MaximumBinCountPerFeature = p.Int("MaximumBinCountPerFeature"),
        FeatureFraction = p["FeatureFraction"],
        DiskTranspose = false,
        NumberOfThreads = s.Threads,
        Seed = s.Seed,
        LabelColumnName = c.Label,
        FeatureColumnName = c.Features,
        ExampleWeightColumnName = c.Weight,
    }),
};

object Arm(IReadOnlyList<TrainerCandidate> candidates)
{
    IReadOnlyDictionary<string, double> Score(IDataView scored) => new Dictionary<string, double>
    {
        ["rmse"] = ml.Regression.Evaluate(scored, label).RootMeanSquaredError,
    };
    var request = new SearchRequest(candidates, new Policy("rmse", false), Score, TimeSpan.FromSeconds(budget), new SearchSettings(Seed: seed), Stratify: false, MaxTrials: maxTrials);
    var search = new TrialRunner(request).Run(train, roles);
    var metrics = ml.Regression.Evaluate(search.Model.Transform(test), label);
    return new
    {
        rmse = metrics.RootMeanSquaredError,
        mae = metrics.MeanAbsoluteError,
        trainer = search.Best.Trainer,
        trials = search.Trials.Count,
        tweedieTrials = search.Trials.Count(t => t.Trainer == "FastTreeTweedie"),
    };
}

var without = Arm(plain);
var with = Arm([.. plain, tweedie]);
Console.WriteLine(JsonSerializer.Serialize(new { seed, without, with }));

sealed record Policy(string Name, bool HigherIsBetter) : IMetricPolicy;
