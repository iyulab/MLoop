using Microsoft.ML;
using MLoop.Search.Candidates;
using MLoop.Search.Validation;

namespace MLoop.Search.Tests;

/// <summary><see cref="GroupedParts"/> and the folds made from it: a group is never on both sides, and the parts still look like the whole.</summary>
public sealed class GroupedPartsTests
{
    private static (string[] Labels, string[] Groups) Lots(int lots, int rows, double share = .5, int seed = 5)
    {
        var random = new Random(seed);
        var labels = new List<string>();
        var groups = new List<string>();
        for (var lot = 0; lot < lots; lot++)
        {
            var label = random.NextDouble() < share ? "1" : "0";
            for (var i = 0; i < rows; i++)
            {
                labels.Add(label);
                groups.Add($"lot-{lot}");
            }
        }
        return ([.. labels], [.. groups]);
    }

    private static void NoGroupIsSplit(IReadOnlyList<string> groups, IReadOnlyList<int> parts)
        => Assert.All(groups.Zip(parts).Where(x => x.First.Length > 0).GroupBy(x => x.First), g => Assert.Single(g.Select(x => x.Second).Distinct()));

    [Fact]
    public void A_group_goes_to_one_part_whole_and_the_parts_keep_their_shares()
    {
        var (labels, groups) = Lots(32, 25);
        var parts = GroupedParts.Assign(labels, groups, [.8, .2], seed: 42);

        NoGroupIsSplit(groups, parts);
        Assert.InRange(parts.Count(p => p == 1) / (double)parts.Length, .15, .25);
        double Positive(int part) => parts.Zip(labels).Where(x => x.First == part).Average(x => x.Second == "1" ? 1.0 : 0);
        Assert.InRange(Positive(1) - Positive(0), -.15, .15);
        Assert.Equal(parts, GroupedParts.Assign(labels, groups, [.8, .2], seed: 42));
        Assert.NotEqual(parts, GroupedParts.Assign(labels, groups, [.8, .2], seed: 43));
    }

    [Theory]
    [InlineData(3)]
    [InlineData(6)]
    public void A_rare_class_of_a_few_groups_reaches_both_parts(int positive)
    {
        var labels = Enumerable.Range(0, 60).SelectMany(g => Enumerable.Repeat(g < positive ? "1" : "0", 10)).ToArray();
        var groups = Enumerable.Range(0, 60).SelectMany(g => Enumerable.Repeat($"{g}", 10)).ToArray();
        var parts = GroupedParts.Assign(labels, groups, [.8, .2], seed: 42);

        Assert.All(new[] { 0, 1 }, part => Assert.Contains(parts.Zip(labels), x => x.First == part && x.Second == "1"));
    }

    [Fact]
    public void Every_part_gets_a_group_even_when_the_groups_only_just_fill_them()
    {
        string[] groups = ["a", "a", "a", "b", "b", "c"];
        Assert.Equal(3, GroupedParts.Assign(null, groups, [.8, .1, .1], seed: 1).Distinct().Count());
        Assert.Equal(2, GroupedParts.Assign(null, ["a", "b"], [.9, .1], seed: 1).Distinct().Count());
        Assert.Throws<ArgumentException>(() => GroupedParts.Assign(null, ["a", "a"], [.8, .2], seed: 1));
    }

    [Fact]
    public void A_row_without_a_group_is_a_group_of_its_own()
    {
        Assert.Equal(4, GroupedParts.Count(["", "", "a", "a", ""]));
        var parts = GroupedParts.Assign(null, [.. Enumerable.Repeat("", 100)], [.5, .5], seed: 3);
        Assert.Equal(50, parts.Count(p => p == 0));
    }

    [Fact]
    public void Folds_hold_groups_whole_and_there_are_no_more_of_them_than_groups()
    {
        var (labels, groups) = Lots(20, 12);
        var plan = FoldPlan.ForKeys(labels, stratify: true, seed: 1, groups: groups);
        Assert.Equal(FoldPlan.DefaultFolds, plan.Folds);
        NoGroupIsSplit(groups, plan.FoldOf);

        Assert.Equal(2, FoldPlan.ForKeys(["1", "0", "1", "0"], true, 1, groups: ["a", "a", "b", "b"]).Folds);
        Assert.Throws<ArgumentException>(() => FoldPlan.ForKeys(["1", "0"], true, 1, groups: ["a", "a"]));
    }

    [Fact]
    public void A_holdout_needs_groups_enough_for_its_slices_not_only_rows()
    {
        var (labels, groups) = Lots(40, 400);      // 16,000 rows, four lots in a tenth
        Assert.False(FoldPlan.ForKeys(labels, true, 1, groups: groups).IsHoldout);

        (labels, groups) = Lots(400, 40);
        var plan = FoldPlan.ForKeys(labels, true, 1, groups: groups);
        Assert.True(plan.IsHoldout);
        NoGroupIsSplit(groups, plan.FoldOf);
        var held = groups.Where((_, i) => plan.FoldOf[i] == 0).ToArray();
        Assert.Equal(held.Length, plan.HoldoutSliceOf!.Count);
        NoGroupIsSplit(held, plan.HoldoutSliceOf);
        Assert.Equal(Validator.HoldoutSlices, plan.HoldoutSliceOf.Distinct().Count());
    }

    [Fact]
    public void The_assignment_by_row_is_what_it_was()
    {
        // Pinned from the assignment made before groups were known: a project that declares none trains on the same folds.
        string[] keys = [.. Enumerable.Range(0, 24).Select(i => i % 3 == 0 ? "1" : "0")];
        Assert.Equal("212120110012021202100210", string.Concat(FoldPlan.ForKeys(keys, true, 1).FoldOf));
        Assert.Equal("101002210201212020021112", string.Concat(FoldPlan.ForKeys(keys, false, 1).FoldOf));
    }

    private sealed class Row
    {
        public bool Label { get; set; }
        public string Lot { get; set; } = "";
        public float A { get; set; }
        public float B { get; set; }
    }

    private sealed record Auc(string Name = "auc", bool HigherIsBetter = true) : IMetricPolicy;

    [Fact]
    public void A_search_told_the_groups_is_not_fooled_by_their_fingerprints()
    {
        // Each lot has its own place in (A, B) and one label drawn apart from it: nothing carries over to another lot.
        var ml = new MLContext(1);
        var random = new Random(3);
        var rows = Enumerable.Range(0, 30).SelectMany(lot =>
        {
            var (a, b, label) = (random.NextDouble(), random.NextDouble(), random.Next(2) == 1);
            return Enumerable.Range(0, 15).Select(_ => new Row
            {
                Label = label,
                Lot = $"L{lot}",
                A = (float)(a + .004 * random.NextDouble()),
                B = (float)(b + .004 * random.NextDouble()),
            }).ToArray();
        }).ToList();
        var data = ml.Data.LoadFromEnumerable(rows);
        var roles = new ColumnRoles("Label", [new("Lot", ColumnRole.Ignored), new("A", ColumnRole.Numeric), new("B", ColumnRole.Numeric)]);

        double Validated(string? group) => new TrialRunner(new SearchRequest(
                [CandidateCatalog.Binary().First(c => c.Name == "FastTree")], new Auc(),
                scored => new Dictionary<string, double> { ["auc"] = ml.BinaryClassification.EvaluateNonCalibrated(scored).AreaUnderRocCurve },
                TimeSpan.FromMinutes(5), new SearchSettings { Seed = 1 }, MaxTrials: 1, Group: group))
            .Run(data, roles).Best.Metrics!["auc"];

        Assert.True(Validated(null) > .9);
        Assert.InRange(Validated("Lot"), .2, .75);
    }
}
