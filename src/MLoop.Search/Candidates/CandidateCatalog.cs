using Microsoft.ML;
using Microsoft.ML.Trainers;
using Microsoft.ML.Trainers.FastTree;
using Microsoft.ML.Trainers.LightGbm;
using Microsoft.ML.Transforms;
using MLoop.Search.Networks;
using MLoop.Search.Trees;
using MLoop.Search.Tuning;

namespace MLoop.Search.Candidates;

/// <summary>
/// The trainers a search tries for each task, with the search space and starting cost of each — the
/// list ML.NET AutoML searched (dotnet/machinelearning <c>cf9093abb6</c>: <c>CodeGen/*_search_space.json</c>,
/// <c>SweepableEstimator/Estimators/*.cs</c>, <c>Tuner/PipelineProposer.cs</c>), declared here.
/// </summary>
/// <remarks>
/// The spaces start cheap on purpose — 4 trees, 4 leaves — because the cost-frugal tuner grows a model
/// from a cheap start; moving the start changes the search, not just its first trial. Where AutoML left
/// the thread count to the trainer, a candidate takes <see cref="SearchSettings.Threads"/>, and LightGBM
/// runs deterministic with the seed: a search with one seed gives one result.
/// </remarks>
public static class CandidateCatalog
{
    /// <summary>
    /// The binary classification trainers: FastTree, FastForest, LightGbm, LbfgsLogisticRegression and
    /// SdcaLogisticRegression. <paramref name="isAvailable"/> leaves out a trainer whose native library
    /// the platform does not have (LightGBM has none for osx-arm64).
    /// </summary>
    public static IReadOnlyList<TrainerCandidate> Binary(Func<string, bool>? isAvailable = null)
    {
        TrainerCandidate[] all =
        [
            new("FastTree", FastTreeSpace, 3.701, (ml, p, c, s) => ml.BinaryClassification.Trainers.FastTree(new FastTreeBinaryTrainer.Options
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
            })),
            new("FastForest", FastForestSpace, 4.283, (ml, p, c, s) => ml.BinaryClassification.Trainers.FastForest(new FastForestBinaryTrainer.Options
            {
                NumberOfTrees = p.Int("NumberOfTrees"),
                NumberOfLeaves = p.Int("NumberOfLeaves"),
                FeatureFraction = p.Single("FeatureFraction"),
                NumberOfThreads = s.Threads,
                Seed = s.Seed,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            })),
            new("LightGbm", LightGbmSpace, 4.765, (ml, p, c, s) => ml.BinaryClassification.Trainers.LightGbm(new LightGbmBinaryTrainer.Options
            {
                NumberOfLeaves = p.Int("NumberOfLeaves"),
                NumberOfIterations = p.Int("NumberOfTrees"),
                MinimumExampleCountPerLeaf = p.Int("MinimumExampleCountPerLeaf"),
                LearningRate = p["LearningRate"],
                MaximumBinCountPerFeature = p.Int("MaximumBinCountPerFeature"),
                Booster = new GradientBooster.Options
                {
                    FeatureFraction = p["FeatureFraction"],
                    L1Regularization = p["L1Regularization"],
                    L2Regularization = p["L2Regularization"],
                },
                NumberOfThreads = s.Threads,
                Seed = s.Seed,
                Deterministic = true,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            })),
            new("LbfgsLogisticRegression", LbfgsSpace, 11.513, (ml, p, c, s) => ml.BinaryClassification.Trainers.LbfgsLogisticRegression(new LbfgsLogisticRegressionBinaryTrainer.Options
            {
                L1Regularization = p.Single("L1Regularization"),
                L2Regularization = p.Single("L2Regularization"),
                NumberOfThreads = s.Threads,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            })),
            new("SdcaLogisticRegression", SdcaSpace, 13.16, (ml, p, c, s) => ml.BinaryClassification.Trainers.SdcaLogisticRegression(new SdcaLogisticRegressionBinaryTrainer.Options
            {
                L1Regularization = p.Single("L1Regularization"),
                L2Regularization = p.Single("L2Regularization"),
                NumberOfThreads = s.Threads,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            })),
            new(ExtraTreesTrainer.Name, ExtraTreesBinarySpace, 4, (ml, p, c, s) => ExtraTreesTrainer.OfTwoClasses(ml, c, new ExtraTreesOptions(
                p.Int("NumberOfTrees"), p.Int("NumberOfLeaves"), p["FeatureFraction"], s.Seed, p.Int("MinimumExampleCountPerLeaf")))) { ReadsText = false, StartingPoints = ExtraTreesBinaryStarts },
        ];
        return [.. all.Where(t => isAvailable?.Invoke(t.Name) ?? true).Select(ScaledIfLinear).Select(WithStartingPoints)];
    }

    /// <summary>
    /// The multiclass classification trainers: LightGbm, LbfgsMaximumEntropy and SdcaMaximumEntropy, and
    /// one-versus-all over FastTree, FastForest, LbfgsLogisticRegression and SdcaLogisticRegression — the
    /// last always searched by AutoML though its option to leave it out was never passed, so it is named
    /// here rather than inherited unseen. Each maps the label to a key ahead of the trainer and the
    /// predicted key back to the label's value after it, as AutoML's pipelines did.
    /// </summary>
    public static IReadOnlyList<TrainerCandidate> Multiclass(Func<string, bool>? isAvailable = null)
    {
        TrainerCandidate[] all =
        [
            new("FastTreeOva", FastTreeSpace, 3.701, (ml, p, c, s) => KeyedLabel(ml, c, ml.MulticlassClassification.Trainers.OneVersusAll(
                ml.BinaryClassification.Trainers.FastTree(new FastTreeBinaryTrainer.Options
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
                }), c.Label))),
            new("FastForestOva", FastForestSpace, 4.283, (ml, p, c, s) => KeyedLabel(ml, c, ml.MulticlassClassification.Trainers.OneVersusAll(
                ml.BinaryClassification.Trainers.FastForest(new FastForestBinaryTrainer.Options
                {
                    NumberOfTrees = p.Int("NumberOfTrees"),
                    NumberOfLeaves = p.Int("NumberOfLeaves"),
                    FeatureFraction = p.Single("FeatureFraction"),
                    NumberOfThreads = s.Threads,
                    Seed = s.Seed,
                    LabelColumnName = c.Label,
                    FeatureColumnName = c.Features,
                    ExampleWeightColumnName = c.Weight,
                }), c.Label))),
            new("LightGbm", LightGbmSpace, 4.765, (ml, p, c, s) => KeyedLabel(ml, c, WithBoundedSteps(ml.MulticlassClassification.Trainers.LightGbm(new LightGbmMulticlassTrainer.Options
            {
                NumberOfLeaves = p.Int("NumberOfLeaves"),
                NumberOfIterations = p.Int("NumberOfTrees"),
                MinimumExampleCountPerLeaf = p.Int("MinimumExampleCountPerLeaf"),
                LearningRate = p["LearningRate"],
                MaximumBinCountPerFeature = p.Int("MaximumBinCountPerFeature"),
                Booster = new GradientBooster.Options
                {
                    FeatureFraction = p["FeatureFraction"],
                    L1Regularization = p["L1Regularization"],
                    L2Regularization = p["L2Regularization"],
                },
                NumberOfThreads = s.Threads,
                Seed = s.Seed,
                Deterministic = true,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            }), p["LearningRate"]))),
            new("LbfgsMaximumEntropy", LbfgsSpace, 7.980, (ml, p, c, s) => KeyedLabel(ml, c, ml.MulticlassClassification.Trainers.LbfgsMaximumEntropy(new LbfgsMaximumEntropyMulticlassTrainer.Options
            {
                L1Regularization = p.Single("L1Regularization"),
                L2Regularization = p.Single("L2Regularization"),
                NumberOfThreads = s.Threads,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            }))),
            new("SdcaMaximumEntropy", SdcaSpace, 10.129, (ml, p, c, s) => KeyedLabel(ml, c, ml.MulticlassClassification.Trainers.SdcaMaximumEntropy(new SdcaMaximumEntropyMulticlassTrainer.Options
            {
                L1Regularization = p.Single("L1Regularization"),
                L2Regularization = p.Single("L2Regularization"),
                NumberOfThreads = s.Threads,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            }))),
            new("LbfgsLogisticRegressionOva", LbfgsSpace, 11.513, (ml, p, c, s) => KeyedLabel(ml, c, ml.MulticlassClassification.Trainers.OneVersusAll(
                ml.BinaryClassification.Trainers.LbfgsLogisticRegression(new LbfgsLogisticRegressionBinaryTrainer.Options
                {
                    L1Regularization = p.Single("L1Regularization"),
                    L2Regularization = p.Single("L2Regularization"),
                    NumberOfThreads = s.Threads,
                    LabelColumnName = c.Label,
                    FeatureColumnName = c.Features,
                    ExampleWeightColumnName = c.Weight,
                }), c.Label))),
            new("SdcaLogisticRegressionOva", SdcaSpace, 13.16, (ml, p, c, s) => KeyedLabel(ml, c, ml.MulticlassClassification.Trainers.OneVersusAll(
                ml.BinaryClassification.Trainers.SdcaLogisticRegression(new SdcaLogisticRegressionBinaryTrainer.Options
                {
                    L1Regularization = p.Single("L1Regularization"),
                    L2Regularization = p.Single("L2Regularization"),
                    NumberOfThreads = s.Threads,
                    LabelColumnName = c.Label,
                    FeatureColumnName = c.Features,
                    ExampleWeightColumnName = c.Weight,
                }), c.Label))),
        ];
        var available = all.Where(t => isAvailable?.Invoke(t.Name) ?? true).ToArray();
        var manyFrom = available.Any(t => t.Name == "LightGbm") ? TrainerCandidate.ManyClassesWithLightGbm : TrainerCandidate.ManyClasses;
        return [.. available.Select(ScaledIfLinear).Select(WithStartingPoints).Select(c => c with
        {
            FitsPerClass = c.Name.EndsWith("Ova", StringComparison.Ordinal),
            ManyClassTextCost = ManyClassTextCosts[c.Name],
            ManyClassTextFrom = manyFrom,
            ManyClassTextTrialsOfTheOpener = c.Name == "LightGbm" ? LightGbmTrialsOfTheOpener : null,
        })];
    }

    /// <summary>
    /// The most a leaf of one tree of a multiclass LightGBM moves a class's score, the learning rate included (<c>max_delta_step</c> is this over the
    /// learning rate; LightGBM's own default bounds nothing).
    /// </summary>
    /// <remarks>
    /// A leaf's step is its gradient over its curvature, and the curvature of a class most rows are certain not to be is next to nothing: one large step
    /// makes the next larger, and at the learning rate of 1 the search starts from, four trees could end far worse than no model. It is worst from 50,000
    /// rows, where ML.NET goes over from a model per class to a softmax over them: a trial on fewer rows can then score well and its refit diverge. Measured
    /// on seven public tables of 3 to 36 classes, at 39,000 to 80,000 rows: the softmax's log-loss after four trees at a learning rate of 1 went from 2.44, 0.055,
    /// 3.78, 0.40, 3.07, 1.08 and 2.18 to 1.32, 0.003, 2.44, 0.34, 0.68, 0.08 and 0.51. Bounds of 1 and 3 did much the same. Without the learning rate in it
    /// the bound holds back the first, rightly large steps of a slow learner: at 0.1 a table of ten classes scored 0.01 worse after 25 trees.
    /// </remarks>
    internal const double MulticlassLargestStep = 2;

    private static T WithBoundedSteps<T>(T trainer, double learningRate) where T : class
    {
        LightGbmParameters.Set(trainer, "max_delta_step", (MulticlassLargestStep / learningRate).ToString("R", System.Globalization.CultureInfo.InvariantCulture));
        return trainer;
    }

    // LightGBM's first trial against SDCA maximum entropy's on the same 40 tables of long documents (10 and 20 classes, 1,000 to 4,000 rows): 15 times as long in
    // the middle, 4 to 82 at the ends. The table below says three times: its text had 38,000 features, these hundreds of thousands. LightGBM looks for a
    // cancellation only between iterations, and one iteration there is a tree a class over all of them.
    private const double LightGbmTrialsOfTheOpener = 15;

    // Seconds of one fit at the settings each trainer is tried with first, on 260 classes, 4,000 rows and a text column (38,000 features).
    // benchmarks/engine-compare/class-cost-probe measures them again; only their ratios matter.
    private static readonly Dictionary<string, double> ManyClassTextCosts = new(StringComparer.Ordinal)
    {
        ["SdcaMaximumEntropy"] = 6.4,
        ["SdcaLogisticRegressionOva"] = 17.0,
        ["LightGbm"] = 18.4,
        ["LbfgsLogisticRegressionOva"] = 32.0,
        ["LbfgsMaximumEntropy"] = 119.0,
        ["FastForestOva"] = 119.1,
        ["FastTreeOva"] = 168.4,
    };

    /// <summary>
    /// The regression trainers: FastTree, FastForest, LightGbm, Sdca, LbfgsPoissonRegression, a small network (<see cref="NetworkTrainer"/>) and extra trees
    /// (<see cref="ExtraTreesTrainer"/>). AutoML's list also held FastTreeTweedie, which its proposer never reached a trial of; it is left out.
    /// </summary>
    public static IReadOnlyList<TrainerCandidate> Regression(Func<string, bool>? isAvailable = null)
    {
        TrainerCandidate[] all =
        [
            new("FastTree", FastTreeSpace, 0.382, (ml, p, c, s) => ml.Regression.Trainers.FastTree(new FastTreeRegressionTrainer.Options
            {
                NumberOfLeaves = p.Int("NumberOfLeaves"),
                NumberOfTrees = p.Int("NumberOfTrees"),
                MinimumExampleCountPerLeaf = p.Int("MinimumExampleCountPerLeaf"),
                LearningRate = p["LearningRate"],
                MaximumBinCountPerFeature = p.Int("MaximumBinCountPerFeature"),
                FeatureFraction = p["FeatureFraction"],
                CategoricalSplit = SplitsIntoSets(p),
                DiskTranspose = false,
                NumberOfThreads = s.Threads,
                Seed = s.Seed,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            })) { CanSplitCategoriesIntoSets = true },
            new("FastForest", FastForestSpace, 0.374, (ml, p, c, s) => ml.Regression.Trainers.FastForest(new FastForestRegressionTrainer.Options
            {
                NumberOfTrees = p.Int("NumberOfTrees"),
                NumberOfLeaves = p.Int("NumberOfLeaves"),
                FeatureFraction = p.Single("FeatureFraction"),
                NumberOfThreads = s.Threads,
                Seed = s.Seed,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            })),
            new("LightGbm", LightGbmSpace, 0.788, (ml, p, c, s) => ml.Regression.Trainers.LightGbm(new LightGbmRegressionTrainer.Options
            {
                NumberOfLeaves = p.Int("NumberOfLeaves"),
                NumberOfIterations = p.Int("NumberOfTrees"),
                MinimumExampleCountPerLeaf = p.Int("MinimumExampleCountPerLeaf"),
                LearningRate = p["LearningRate"],
                MaximumBinCountPerFeature = p.Int("MaximumBinCountPerFeature"),
                Booster = new GradientBooster.Options
                {
                    FeatureFraction = p["FeatureFraction"],
                    L1Regularization = p["L1Regularization"],
                    L2Regularization = p["L2Regularization"],
                },
                UseCategoricalSplit = SplitsIntoSets(p),
                NumberOfThreads = s.Threads,
                Seed = s.Seed,
                Deterministic = true,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            })) { CanSplitCategoriesIntoSets = true },
            new("Sdca", SdcaSpace, 0.566, (ml, p, c, s) => ml.Regression.Trainers.Sdca(new SdcaRegressionTrainer.Options
            {
                L1Regularization = p.Single("L1Regularization"),
                L2Regularization = p.Single("L2Regularization"),
                NumberOfThreads = s.Threads,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            })),
            new("LbfgsPoissonRegression", LbfgsSpace, 4.73, (ml, p, c, s) => ml.Regression.Trainers.LbfgsPoissonRegression(new LbfgsPoissonRegressionTrainer.Options
            {
                L1Regularization = p.Single("L1Regularization"),
                L2Regularization = p.Single("L2Regularization"),
                NumberOfThreads = s.Threads,
                LabelColumnName = c.Label,
                FeatureColumnName = c.Features,
                ExampleWeightColumnName = c.Weight,
            })),
            new(NetworkTrainer.Name, NetworkSpace, 3, (ml, p, c, s) => new NetworkTrainer(ml, c, new NetworkOptions(
                p.Int("Width"), p.Int("Layers"), p["LearningRate"], p.Int("Steps"), s.Seed))) { ReadsText = false },
            new(ExtraTreesTrainer.Name, ExtraTreesSpace, 0.5, (ml, p, c, s) => new ExtraTreesTrainer(ml, c, new ExtraTreesOptions(
                p.Int("NumberOfTrees"), p.Int("NumberOfLeaves"), p["FeatureFraction"], s.Seed))) { ReadsText = false },
        ];
        return [.. all.Where(t => isAvailable?.Invoke(t.Name) ?? true).Select(ScaledIfLinear).Select(WithStartingPoints)];
    }

    /// <summary>
    /// A tree trainer is tried at its library's own defaults before the tuner walks out from the cheap
    /// 4-tree start.
    /// </summary>
    /// <remarks>
    /// The walk is FLOW2 at a tenth of the range a step, from 4 trees of 4 leaves; on a 1,000-row table it reached
    /// an RMSE of 6.0 in 240 s where ML.NET's own FastTree defaults (100 trees, 20 leaves, rate 0.2) give 3.8 in a
    /// fifth of a second, and FLAML 3.9. Starting points are FLAML's own answer (<c>points_to_evaluate</c>); the
    /// search then begins from the better of them and the cheap start, so a table the defaults suit costs one trial
    /// and a table they do not still starts where it always did.
    /// </remarks>
    private static TrainerCandidate WithStartingPoints(TrainerCandidate candidate)
        => candidate.StartingPoints.Count > 0 ? candidate : StartingPointsOf(candidate.Name) is { Count: > 0 } points ? candidate with { StartingPoints = points } : candidate;

    private static IReadOnlyList<IReadOnlyDictionary<string, double>> StartingPointsOf(string name) => name switch
    {
        "FastTree" or "FastTreeOva" => Staged(FastTreeDefaults),
        "FastForest" or "FastForestOva" => Staged(FastForestDefaults),
        "LightGbm" => Staged(LightGbmDefaults),
        NetworkTrainer.Name => [SmallNetwork, LargerNetwork],
        ExtraTreesTrainer.Name => Staged(ExtraTreesDefaults),
        _ => [],
    };

    /// <summary>
    /// The defaults in two steps: a quarter of the trees first, then all of them. A trial is a cross-validation, so a
    /// hundred trees of a three-class one-versus-all trainer can take most of a minute on a slow machine — and a trial
    /// the budget cuts leaves nothing. The quarter is a model the budget can afford where the whole is not, and where
    /// both fit it costs a few more trial-seconds on a table small enough that they do.
    /// </summary>
    private static IReadOnlyList<IReadOnlyDictionary<string, double>> Staged(IReadOnlyDictionary<string, double> defaults)
    {
        var quarter = new Dictionary<string, double>(defaults) { ["NumberOfTrees"] = Math.Max(defaults["NumberOfTrees"] / 4, 4) };
        return [quarter, defaults];
    }

    // Read from the options classes, so the starting point is the library's own and moves with it.
    private static IReadOnlyDictionary<string, double> FastTreeDefaults { get; } = FastTreeDefaultsOf(new FastTreeBinaryTrainer.Options());

    private static IReadOnlyDictionary<string, double> FastTreeDefaultsOf(FastTreeBinaryTrainer.Options o) => new Dictionary<string, double>
    {
        ["NumberOfLeaves"] = o.NumberOfLeaves,
        ["MinimumExampleCountPerLeaf"] = o.MinimumExampleCountPerLeaf,
        ["NumberOfTrees"] = o.NumberOfTrees,
        ["MaximumBinCountPerFeature"] = o.MaximumBinCountPerFeature,
        ["FeatureFraction"] = o.FeatureFraction,
        ["LearningRate"] = o.LearningRate,
    };

    private static IReadOnlyDictionary<string, double> FastForestDefaults { get; } = FastForestDefaultsOf(new FastForestBinaryTrainer.Options());

    private static IReadOnlyDictionary<string, double> FastForestDefaultsOf(FastForestBinaryTrainer.Options o) => new Dictionary<string, double>
    {
        ["NumberOfTrees"] = o.NumberOfTrees,
        ["NumberOfLeaves"] = o.NumberOfLeaves,
        ["FeatureFraction"] = o.FeatureFraction,
    };

    // LightGBM's own defaults (num_leaves 31, min_child_samples 20, learning_rate 0.1, 100 iterations, 255 bins);
    // ML.NET leaves most of them unset and lets the native library choose, so they are written here.
    private static IReadOnlyDictionary<string, double> LightGbmDefaults { get; } = new Dictionary<string, double>
    {
        ["NumberOfLeaves"] = 31,
        ["MinimumExampleCountPerLeaf"] = 20,
        ["LearningRate"] = 0.1,
        ["NumberOfTrees"] = 100,
        ["MaximumBinCountPerFeature"] = 255,
        ["FeatureFraction"] = 1,
        ["L1Regularization"] = 2e-10,
        ["L2Regularization"] = 0.01,
    };

    // Only the space for a table with a category column has the choice (TrainerCandidate.ForCategories).
    private static bool SplitsIntoSets(SearchPoint point)
        => point.Space.Dimensions.Any(d => d.Name == TrainerCandidate.CategoricalSplit) && point.Choice(TrainerCandidate.CategoricalSplit) == TrainerCandidate.IntoSets;

    /// <summary>The trainers that fit a weight per feature — the ones whose features are scaled first.</summary>
    internal static readonly IReadOnlySet<string> LinearTrainers = new HashSet<string>(StringComparer.Ordinal)
    {
        "LbfgsLogisticRegression", "SdcaLogisticRegression",
        "LbfgsMaximumEntropy", "SdcaMaximumEntropy", "LbfgsLogisticRegressionOva", "SdcaLogisticRegressionOva",
        "Sdca", "LbfgsPoissonRegression",
    };

    /// <summary>
    /// A linear trainer reads its features scaled to [0, 1] (<c>NormalizeMinMax</c>, fitted inside each fold with
    /// the rest of the pipeline); a tree reads them as they are.
    /// </summary>
    /// <remarks>
    /// Unscaled, one wide column sets the step size for every other, and the solvers crawl: on a 16,730-row
    /// table with a row-number column next to voltages and currents, three linear trials took 31 s of a
    /// 60-second budget and learned nothing (macro accuracy 0.25 over four classes) — the budget the trees
    /// that won needed. AutoML's pipelines did not scale either; the search reproduced that for parity first
    /// and scales now, measured.
    /// </remarks>
    private static TrainerCandidate ScaledIfLinear(TrainerCandidate candidate) =>
        LinearTrainers.Contains(candidate.Name)
            ? candidate with
            {
                Build = (ml, p, c, s) => ml.Transforms.NormalizeMinMax(c.Features).Append(candidate.Build(ml, p, c, s)),
            }
            : candidate;

    // The label as a key for the trainer, and the predicted key back as the label's value. The classes are numbered by their values, not by the row each is first
    // seen in: a search's fold models each see other rows, and their answers are put together by the class's number (OutOfFoldScores.Class).
    private static IEstimator<ITransformer> KeyedLabel<TTransformer>(MLContext ml, TrainerColumns columns, IEstimator<TTransformer> trainer)
        where TTransformer : class, ITransformer
        => ml.Transforms.Conversion.MapValueToKey(columns.Label, keyOrdinality: ValueToKeyMappingEstimator.KeyOrdinality.ByValue)
            .Append(trainer)
            .Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

    // Two sizes, the second a few times the first: what a small table's minute affords, and what a table of tens of thousands of rows needs.
    private static IReadOnlyDictionary<string, double> SmallNetwork { get; } = Network(128, 2, 600);
    private static IReadOnlyDictionary<string, double> LargerNetwork { get; } = Network(128, 3, 1500);

    private static Dictionary<string, double> Network(int width, int layers, int steps) => new()
    {
        ["Width"] = width,
        ["Layers"] = layers,
        ["LearningRate"] = 0.07,
        ["Steps"] = steps,
    };

    /// <summary>The small network. Steps are batches read, so a trial costs the same whatever the rows.</summary>
    public static SearchSpace NetworkSpace { get; } = new([
        SearchDimension.Integer("Width", 32, 512, logBase: true, defaultValue: 64),
        SearchDimension.Integer("Layers", 1, 4, logBase: false, defaultValue: 2),
        SearchDimension.Double("LearningRate", 0.01, 0.3, logBase: true, defaultValue: 0.07),
        SearchDimension.Integer("Steps", 200, 10_000, logBase: true, defaultValue: 300),
    ]);

    // What the method's authors and the libraries that have it start from: a hundred trees grown until they are done, or as far as the space lets them.
    private static IReadOnlyDictionary<string, double> ExtraTreesDefaults { get; } = new Dictionary<string, double>
    {
        ["NumberOfTrees"] = 100,
        ["NumberOfLeaves"] = MostExtraTreesLeaves,
        ["FeatureFraction"] = 1,
    };

    /// <summary>
    /// The most leaves of an extra tree. On 37,000 rows a hundred trees grown out were 0.6 % better than ones of this size, and 30 MB of model file instead of 9
    /// that took three times as long to save and to load.
    /// </summary>
    private const int MostExtraTreesLeaves = 10_000;

    /// <summary>Extra trees. A share of the features small enough to be none is one feature.</summary>
    public static SearchSpace ExtraTreesSpace { get; } = new([
        SearchDimension.Integer("NumberOfTrees", 4, 256, logBase: true, defaultValue: 4),
        SearchDimension.Integer("NumberOfLeaves", 4, MostExtraTreesLeaves, logBase: true, defaultValue: 4),
        SearchDimension.Double("FeatureFraction", 0.01, 1, logBase: true, defaultValue: 1),
    ]);

    /// <summary>
    /// Extra trees of two classes: those of <see cref="ExtraTreesSpace"/>, and the fewest rows of a leaf. A leaf's answer is the share of one class among its rows, and
    /// grown out it is none or all of one row.
    /// </summary>
    public static SearchSpace ExtraTreesBinarySpace { get; } = new([
        .. ExtraTreesSpace.Dimensions,
        SearchDimension.Integer("MinimumExampleCountPerLeaf", 1, 64, logBase: true, defaultValue: 8),
    ]);

    private static IReadOnlyList<IReadOnlyDictionary<string, double>> ExtraTreesBinaryStarts { get; } =
        [ExtraTreesBinaryStart(25, 0.3, 2), ExtraTreesBinaryStart(100, 0.3, 2), ExtraTreesBinaryStart(100, 1, 8)];

    private static Dictionary<string, double> ExtraTreesBinaryStart(int trees, double features, int rows) => new()
    {
        ["NumberOfTrees"] = trees,
        ["NumberOfLeaves"] = MostExtraTreesLeaves,
        ["FeatureFraction"] = features,
        ["MinimumExampleCountPerLeaf"] = rows,
    };

    /// <summary>
    /// LightGBM (<c>lgbm_search_space.json</c>), without the subsample fraction: ML.NET bags only every
    /// <c>SubsampleFrequency</c> iterations and that defaults to 0, so the fraction changed nothing — a replay of one
    /// search's best settings scored the same with the fraction at 0.26 and at 1 — and the search spent a dimension on it.
    /// </summary>
    public static SearchSpace LightGbmSpace { get; } = new([
        SearchDimension.Integer("NumberOfLeaves", 4, 32768, logBase: false, defaultValue: 4),
        SearchDimension.Integer("MinimumExampleCountPerLeaf", 2, 1024, logBase: true, defaultValue: 20),
        SearchDimension.Double("LearningRate", 2e-10, 1, logBase: true, defaultValue: 1),
        SearchDimension.Integer("NumberOfTrees", 4, 32768, logBase: false, defaultValue: 4),
        SearchDimension.Integer("MaximumBinCountPerFeature", 8, 1024, logBase: true, defaultValue: 256),
        SearchDimension.Double("FeatureFraction", 2e-10, 1, logBase: false, defaultValue: 1),
        SearchDimension.Double("L1Regularization", 2e-10, 1, logBase: true, defaultValue: 2e-10),
        SearchDimension.Double("L2Regularization", 2e-10, 1, logBase: true, defaultValue: 1),
    ]);

    /// <summary>FastTree (<c>fast_tree_search_space.json</c>).</summary>
    public static SearchSpace FastTreeSpace { get; } = new([
        SearchDimension.Integer("NumberOfLeaves", 4, 32768, logBase: true, defaultValue: 4),
        SearchDimension.Integer("MinimumExampleCountPerLeaf", 2, 128, logBase: true, defaultValue: 20),
        SearchDimension.Integer("NumberOfTrees", 4, 32768, logBase: true, defaultValue: 4),
        SearchDimension.Integer("MaximumBinCountPerFeature", 8, 1024, logBase: true, defaultValue: 256),
        SearchDimension.Double("FeatureFraction", 2e-10, 1, logBase: false, defaultValue: 1),
        SearchDimension.Double("LearningRate", 2e-10, 1, logBase: true, defaultValue: 0.1),
    ]);

    /// <summary>FastForest (<c>fast_forest_search_space.json</c>).</summary>
    public static SearchSpace FastForestSpace { get; } = new([
        SearchDimension.Integer("NumberOfTrees", 4, 32768, logBase: true, defaultValue: 4),
        SearchDimension.Integer("NumberOfLeaves", 4, 32768, logBase: true, defaultValue: 4),
        SearchDimension.Single("FeatureFraction", 2e-10f, 1, logBase: false, defaultValue: 1),
    ]);

    /// <summary>L-BFGS (<c>lbfgs_search_space.json</c>).</summary>
    public static SearchSpace LbfgsSpace { get; } = new([
        SearchDimension.Single("L1Regularization", 0.03125f, 32768, logBase: true, defaultValue: 1),
        SearchDimension.Single("L2Regularization", 0.03125f, 32768, logBase: true, defaultValue: 1),
    ]);

    /// <summary>
    /// SDCA: <c>sdca_search_space.json</c>, with a weaker L2 and a weaker start. SDCA penalizes the loss averaged over the rows, where L-BFGS penalizes the
    /// sum, so the file's range (0.03125 up, from 0.1) is far too strong here: where the signal is weak it left every weight at zero.
    /// The floor is where a weaker penalty stopped scoring better on most tables and took several times as long to fit a small one.
    /// A weight stays at zero until its column says more than L1 times L2: from an L1 of 1 the first trial, often the only one, read two
    /// of sixty weak columns.
    /// </summary>
    public static SearchSpace SdcaSpace { get; } = new([
        SearchDimension.Single("L1Regularization", 0.03125f, 32768, logBase: true, defaultValue: 0.1f),
        SearchDimension.Single("L2Regularization", 1e-3f, 32768, logBase: true, defaultValue: 1e-2f),
    ]);
}
