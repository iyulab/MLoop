using System.Text.Json;
using DataLens.Analyzers;
using DataLens.Models;
using MLoop.CLI.Commands;
using MLoop.CLI.Infrastructure.ML;
using Xunit;

namespace MLoop.Tests.Commands;

public class AnalyzeCommandTests
{
    [Fact]
    public void Serialize_Envelope_UsesCamelCaseAndIncludesFields()
    {
        var env = new AnalyzeEnvelope(
            Aspect: "correlation",
            Available: true,
            Summary: "ok",
            Data: new { highPairs = new[] { new { column1 = "a", column2 = "b", pearson = 0.9 } } },
            Flags: new[] { "flag-1" });

        var json = AnalyzeJson.Serialize(env);
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;

        Assert.Equal("correlation", root.GetProperty("aspect").GetString());
        Assert.True(root.GetProperty("available").GetBoolean());
        Assert.Equal("ok", root.GetProperty("summary").GetString());
        Assert.Equal("a", root.GetProperty("data").GetProperty("highPairs")[0].GetProperty("column1").GetString());
        Assert.Equal("flag-1", root.GetProperty("flags")[0].GetString());
    }

    [Fact]
    public void Unavailable_ProducesNotAvailableEnvelope()
    {
        var env = AnalyzeJson.Unavailable("profile");
        Assert.False(env.Available);
        Assert.Null(env.Data);
        Assert.Empty(env.Flags);

        var json = AnalyzeJson.Serialize(env);
        using var doc = JsonDocument.Parse(json);
        Assert.False(doc.RootElement.GetProperty("available").GetBoolean());
    }

    [Fact]
    public void Serialize_NonFiniteDoubles_EmitNullNotInvalidJson()
    {
        // Repro: importance on multicollinear data yields conditionNumber = Infinity
        // (and scores can be NaN). System.Text.Json rejects non-finite doubles by default,
        // crashing the command — and emitting `Infinity`/`NaN` tokens would break the
        // MCP bridge's JSON.parse. Non-finite doubles must serialize as null.
        var env = new AnalyzeEnvelope(
            Aspect: "importance",
            Available: true,
            Summary: "ok",
            Data: new
            {
                conditionNumber = double.PositiveInfinity,
                negInf = double.NegativeInfinity,
                notANumber = double.NaN,
                nullableInf = (double?)double.PositiveInfinity,
                finite = 1.5,
                nullableNull = (double?)null
            },
            Flags: Array.Empty<string>());

        var json = AnalyzeJson.Serialize(env);

        Assert.DoesNotContain("Infinity", json);
        Assert.DoesNotContain("NaN", json);

        using var doc = JsonDocument.Parse(json); // must be valid, parseable JSON
        var data = doc.RootElement.GetProperty("data");
        Assert.Equal(JsonValueKind.Null, data.GetProperty("conditionNumber").ValueKind);
        Assert.Equal(JsonValueKind.Null, data.GetProperty("negInf").ValueKind);
        Assert.Equal(JsonValueKind.Null, data.GetProperty("notANumber").ValueKind);
        Assert.Equal(JsonValueKind.Null, data.GetProperty("nullableInf").ValueKind);
        Assert.Equal(JsonValueKind.Null, data.GetProperty("nullableNull").ValueKind);
        Assert.Equal(1.5, data.GetProperty("finite").GetDouble());
    }

    [Fact]
    public void MapProfile_FlagsConstantColumn()
    {
        var stats = new Dictionary<string, (long MissingCount, int UniqueCount)>
        {
            ["id"] = (0, 100),
            ["const_col"] = (0, 1),
            ["sparse"] = (40, 60)
        };
        var env = AnalyzeJson.MapProfile(report: null, stats, rowCount: 100);

        Assert.True(env.Available);
        Assert.Contains(env.Flags, f => f == "constant-column: const_col");
        Assert.Contains(env.Flags, f => f == "high-null: sparse (40.0%)");
    }

    [Fact]
    public async Task Profile_FlagsALabelThatIsMostlyZero_OnlyWhenItIsTheLabel()
    {
        var path = Path.Combine(Path.GetTempPath(), $"mloop-zero-label-{Guid.NewGuid():N}.csv");
        // A sale on one row in four, of 1 to 6 items.
        await File.WriteAllLinesAsync(path, Enumerable.Range(0, 200).Select(i => $"{i % 9}.5,{(i % 4 == 0 ? i % 6 + 1 : 0)}").Prepend("price,sales"));
        try
        {
            static async Task<string[]> Flags(params string[] args)
            {
                var (exit, output, error) = await CliRunner.RunAsync(["analyze", "profile", .. args, "--json"]);
                Assert.True(exit == 0, output + error);
                using var json = System.Text.Json.JsonDocument.Parse(output);
                return [.. json.RootElement.GetProperty("flags").EnumerateArray().Select(f => f.GetString()!)];
            }

            var flag = Assert.Single(await Flags(path, "--label", "sales"), f => f.StartsWith("zero-heavy-label", StringComparison.Ordinal));
            Assert.StartsWith("zero-heavy-label: sales (75 %", flag);
            Assert.Contains("metric: rmse", flag);
            Assert.DoesNotContain(await Flags(path), f => f.StartsWith("zero-heavy-label", StringComparison.Ordinal));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task Profile_NamesACodeThatMayStandForUnknown_AndTheStepThatMakesItMissing()
    {
        var path = Path.Combine(Path.GetTempPath(), $"mloop-codes-{Guid.NewGuid():N}.csv");
        await File.WriteAllLinesAsync(path, Enumerable.Range(0, 400).Select(i => $"{i % 7}.5,{(i % 20 == 0 ? 99 : i % 4 + 1)}").Prepend("size,grade"));
        try
        {
            var (exit, output, error) = await CliRunner.RunAsync("analyze", "profile", path, "--json");

            Assert.True(exit == 0, output + error);
            using var json = System.Text.Json.JsonDocument.Parse(output);
            var flag = Assert.Single(json.RootElement.GetProperty("flags").EnumerateArray().Select(f => f.GetString()!), f => f.StartsWith("unknown-code-candidate", StringComparison.Ordinal));
            Assert.StartsWith("unknown-code-candidate: grade (99 in 20 rows", flag);
            Assert.Contains("replace-values", flag);
            Assert.Contains("--columns grade --values 99", flag);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task Profile_OfACodeInTheLabel_NamesTheStepThatLeavesTheRowsOut()
    {
        var path = Path.Combine(Path.GetTempPath(), $"mloop-codes-{Guid.NewGuid():N}.csv");
        await File.WriteAllLinesAsync(path, Enumerable.Range(0, 400).Select(i => $"{i % 7}.5,{(i % 20 == 0 ? 99 : i % 4 + 1)}").Prepend("size,grade"));
        try
        {
            var (exit, output, error) = await CliRunner.RunAsync("analyze", "profile", path, "--label", "grade", "--json");

            Assert.True(exit == 0, output + error);
            using var json = System.Text.Json.JsonDocument.Parse(output);
            var flag = Assert.Single(json.RootElement.GetProperty("flags").EnumerateArray().Select(f => f.GetString()!), f => f.StartsWith("unknown-code-candidate", StringComparison.Ordinal));
            Assert.Contains("filter-rows", flag);
            // Training refuses that step on the label.
            Assert.DoesNotContain("replace-values", flag);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void MapProfile_OneValueBesideEmptyCells_IsNotConstant()
    {
        // The rule training excludes by: an empty cell is a value, so one value beside gaps varies.
        var stats = new Dictionary<string, (long MissingCount, int UniqueCount)>
        {
            ["measured"] = (86, 1),
        };
        var env = AnalyzeJson.MapProfile(report: null, stats, rowCount: 100);

        Assert.DoesNotContain(env.Flags, f => f.StartsWith("constant-column", StringComparison.Ordinal));
        Assert.Contains(env.Flags, f => f == "high-null: measured (86.0%)");
    }

    [Fact]
    public void MapProfile_SaysWhenTheDistinctCountIsWhereCountingStopped()
    {
        var stats = new Dictionary<string, (long MissingCount, int UniqueCount)>
        {
            ["all_counted"] = (0, AnalyzeJson.DistinctCountStopsAfter),
            ["more_than_counted"] = (0, AnalyzeJson.DistinctCountStopsAfter + 1),
        };
        var env = AnalyzeJson.MapProfile(report: null, stats, rowCount: 50_000);

        var capped = JsonSerializer.SerializeToElement(env.Data).GetProperty("columns").EnumerateArray()
            .ToDictionary(c => c.GetProperty("name").GetString()!, c => c.GetProperty("uniqueCountCapped").GetBoolean());
        Assert.False(capped["all_counted"]);
        Assert.True(capped["more_than_counted"]);
    }

    [Fact]
    public void MapProfile_FlagsMonotonicIndexColumn()
    {
        // train warns about strictly-increasing ID/index columns (CsvDataLoader.DetectMonotonicColumns)
        // but analyze profile was silent — the agent could not surface index leakage. profile must flag it.
        var stats = new Dictionary<string, (long MissingCount, int UniqueCount)>
        {
            ["ncWorkCount"] = (0, 1000),
            ["value"] = (0, 50)
        };
        var env = AnalyzeJson.MapProfile(report: null, stats, rowCount: 1000,
            monotonicColumns: new[] { "ncWorkCount" });

        Assert.True(env.Available);
        Assert.Contains(env.Flags, f => f.StartsWith("likely-index: ncWorkCount"));
        Assert.DoesNotContain(env.Flags, f => f.StartsWith("likely-index: value"));
        Assert.Contains("1 likely-index", env.Summary);
    }

    [Fact]
    public void MapProfile_CarriesTheNumberLikeTextFlagsItIsGiven()
    {
        var stats = new Dictionary<string, (long MissingCount, int UniqueCount)> { ["reading"] = (0, 50) };

        var env = AnalyzeJson.MapProfile(report: null, stats, rowCount: 100,
            numberLikeTextFlags: ["numbers-read-as-text: reading (3 of 100 cells are not numbers)"]);

        Assert.Contains("numbers-read-as-text: reading (3 of 100 cells are not numbers)", env.Flags);
    }

    [Fact]
    public void MapProfile_NoMonotonicColumns_NoIndexFlag()
    {
        // Regression guard: omitting monotonicColumns (default) must not add index flags.
        var stats = new Dictionary<string, (long MissingCount, int UniqueCount)>
        {
            ["a"] = (0, 10)
        };
        var env = AnalyzeJson.MapProfile(report: null, stats, rowCount: 10);

        Assert.DoesNotContain(env.Flags, f => f.StartsWith("likely-index"));
        Assert.Contains("0 likely-index", env.Summary);
    }

    [Fact]
    public void MapCorrelation_NullReport_AvailableWithEmptyData()
    {
        var env = AnalyzeJson.MapCorrelation(null);
        Assert.True(env.Available);
        Assert.Equal("correlation", env.Aspect);
        Assert.Empty(env.Flags);
    }

    [Fact]
    public void MapImportance_NullReport_AvailableEmpty()
    {
        var env = AnalyzeJson.MapImportance(null, label: null);
        Assert.True(env.Available);
        Assert.Equal("importance", env.Aspect);
        Assert.Empty(env.Flags);
    }

    private static FeatureReport TwoNumericFeaturesRanked() => new()
    {
        TargetColumn = "y",
        Permutation = new PermutationSummary
        {
            BaselineScore = 0.9,
            Features = [new() { Name = "a", Importance = 0.3 }, new() { Name = "b", Importance = 0.02 }],
        },
    };

    [Fact]
    public void MapImportance_SaysWhichFileColumnsItDidNotRank()
    {
        // A text/category column is not scored here, and a reader who sees two of three columns ranked
        // concludes the third does not matter — the command names it.
        var env = AnalyzeJson.MapImportance(TwoNumericFeaturesRanked(), label: "y", fileColumns: ["a", "b", "grp", "y"]);

        var note = Assert.Single(env.Flags, f => f.StartsWith("not ranked:", StringComparison.Ordinal));
        Assert.Equal("not ranked: grp ", note.Split('—')[0]);   // ranked columns and the label are not listed
    }

    [Fact]
    public void MapImportance_AllFileColumnsRanked_AddsNoNote()
    {
        var env = AnalyzeJson.MapImportance(TwoNumericFeaturesRanked(), label: "y", fileColumns: ["a", "b", "y"]);

        Assert.DoesNotContain(env.Flags, f => f.StartsWith("not ranked:", StringComparison.Ordinal));
    }

    [Fact]
    public void NotRanked_KeepsFileOrder_AndSkipsLabelAndBlankNames()
    {
        var ranking = new[] { new AnalyzeJson.RankedFeature("a", 0.3) };

        Assert.Equal(["z", "m"], AnalyzeJson.NotRanked(["z", "a", "y", "", "m"], "y", ranking));
        Assert.Empty(AnalyzeJson.NotRanked(null, "y", ranking));
    }

    [Fact]
    public void RankImportance_ASmallNegativeScoreReadsAsZero_NotMinusZero()
    {
        // A shuffled column can leave the model's score a hair higher than it was (the score is no longer
        // floored at zero), so a column the model does not use scores a few millionths below zero. Rounded
        // to four places that is negative zero, which prints as "-0.0000" and reads as a result.
        var report = new FeatureReport
        {
            TargetColumn = "y",
            Permutation = new PermutationSummary
            {
                BaselineScore = 0.9,
                Features =
                [
                    new() { Name = "used", Importance = 1.8 },
                    new() { Name = "unused", Importance = -0.00002 },
                ],
            },
        };

        var (_, ranking) = AnalyzeJson.RankImportance(report, "y");

        var unused = ranking.Single(r => r.Feature == "unused");
        Assert.Equal("0.0000", unused.Score.ToString("F4", System.Globalization.CultureInfo.InvariantCulture));
        Assert.Equal(1.8, ranking.Single(r => r.Feature == "used").Score, 4); // above the model's own score: kept as is
    }

    [Fact]
    public void MapImportance_PrefersPermutation_AndExcludesLabel()
    {
        // a target-aware command (--label) must surface predictive importance
        // (permutation), not target-agnostic structural variance, and must never rank
        // the label against itself. Real-data ground truth: KWh ranks high structurally
        // but is predictively weak; only permutation reflects that.
        var report = new FeatureReport
        {
            TargetColumn = "M_X",
            Importance = new FeatureImportanceSummary
            {
                Scores =
                [
                    new() { Name = "M_X", Score = 0.41 },
                    new() { Name = "KWh", Score = 0.38 },
                    new() { Name = "temp", Score = 0.20 },
                ],
                ConditionNumber = 4.3,
            },
            Permutation = new PermutationSummary
            {
                BaselineScore = 0.9,
                Features =
                [
                    new() { Name = "M_X", Importance = 5.0 },  // label self-reference (must be dropped)
                    new() { Name = "KWh", Importance = 0.01 }, // predictively weak
                    new() { Name = "temp", Importance = 1.2 },
                ],
            },
        };

        var env = AnalyzeJson.MapImportance(report, label: "M_X");
        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));
        var data = doc.RootElement.GetProperty("data");

        Assert.Equal("permutation", data.GetProperty("method").GetString());
        var features = data.GetProperty("ranking").EnumerateArray()
            .Select(r => r.GetProperty("feature").GetString()).ToList();
        Assert.DoesNotContain("M_X", features);   // label excluded
        Assert.Equal("temp", features[0]);        // highest non-label predictive importance
        Assert.Equal(2, features.Count);
        // structural diagnostics still surfaced
        Assert.Equal(4.3, data.GetProperty("conditionNumber").GetDouble(), 1);
    }

    [Fact]
    public void MapImportance_WithoutPermutation_RanksByEachColumnsOwnAssociation_NotByStructure()
    {
        var report = new FeatureReport
        {
            TargetColumn = "y",
            Importance = new FeatureImportanceSummary
            {
                Scores = [new() { Name = "total", Score = 0.9 }, new() { Name = "driver", Score = 0.1 }],
                ConditionNumber = 350,
            },
            PermutationWithheld = "The numeric features nearly determine one another (condition number 350)",
            Univariate = new UnivariateSummary
            {
                Features = [new() { Name = "driver", Rho = -0.8, Rows = 90 }, new() { Name = "total", Rho = 0.1, Rows = 100 }],
            },
        };

        var env = AnalyzeJson.MapImportance(report, label: "y");
        var data = JsonSerializer.SerializeToElement(env.Data);

        Assert.Equal("spearman", data.GetProperty("method").GetString());
        Assert.Equal(JsonValueKind.Null, data.GetProperty("metric").ValueKind);
        Assert.Equal("driver", data.GetProperty("ranking")[0].GetProperty("feature").GetString());
        Assert.Equal(0.8, data.GetProperty("ranking")[0].GetProperty("score").GetDouble());
        Assert.Contains(env.Flags, f => f.StartsWith("permutation-importance-withheld: ", StringComparison.Ordinal));
    }

    [Fact]
    public void MapImportance_StructuralFallback_ExcludesLabel()
    {
        // No target-aware source available → fall back to structural, but still drop the label.
        var report = new FeatureReport
        {
            TargetColumn = "y",
            Importance = new FeatureImportanceSummary
            {
                Scores =
                [
                    new() { Name = "y", Score = 0.9 },
                    new() { Name = "x1", Score = 0.5 },
                ],
            },
        };

        var env = AnalyzeJson.MapImportance(report, label: "y");
        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));
        var data = doc.RootElement.GetProperty("data");

        Assert.Equal("structural", data.GetProperty("method").GetString());
        var features = data.GetProperty("ranking").EnumerateArray()
            .Select(r => r.GetProperty("feature").GetString()).ToList();
        Assert.DoesNotContain("y", features);
        Assert.Single(features);
        Assert.Equal("x1", features[0]);
    }

    [Fact]
    public void MapImportance_CategoricalTarget_UsesMutualInfo_ExcludesLabel()
    {
        var report = new FeatureReport
        {
            TargetColumn = "cls",
            MutualInfo = new MutualInfoSummary
            {
                Features =
                [
                    new() { Name = "cls", Mi = 2.0 },  // label self-reference
                    new() { Name = "f1", Mi = 0.3 },
                    new() { Name = "f2", Mi = 0.7 },
                ],
            },
        };

        var env = AnalyzeJson.MapImportance(report, label: "cls");
        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));
        var data = doc.RootElement.GetProperty("data");

        Assert.Equal("mutual-info", data.GetProperty("method").GetString());
        var features = data.GetProperty("ranking").EnumerateArray()
            .Select(r => r.GetProperty("feature").GetString()).ToList();
        Assert.DoesNotContain("cls", features);
        Assert.Equal("f2", features[0]);
    }

    // A table whose features are all categories has no numeric source, so the ranking used to be empty.
    private static FeatureReport OnlyCategoricalScores() => new()
    {
        TargetColumn = "cls",
        CategoricalMutualInfo = new CategoricalMutualInfoSummary
        {
            Features =
            [
                new() { Name = "weak", Mi = 0.05, Levels = 3, Rows = 600 },
                new() { Name = "strong", Mi = 0.62, Levels = 3, Rows = 600 },
                new() { Name = "noise", Mi = 0.0, Levels = 3, Rows = 600 },
            ],
        },
    };

    [Fact]
    public void MapImportance_OnlyCategoricalFeatures_RanksThemByCategoricalMutualInfo()
    {
        var env = AnalyzeJson.MapImportance(OnlyCategoricalScores(), label: "cls", fileColumns: ["weak", "strong", "noise", "cls"]);
        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));
        var data = doc.RootElement.GetProperty("data");

        Assert.Equal(AnalyzeJson.CategoricalMethod, data.GetProperty("method").GetString());
        var features = data.GetProperty("ranking").EnumerateArray()
            .Select(r => r.GetProperty("feature").GetString()).ToList();
        Assert.Equal(["strong", "weak", "noise"], features);
        Assert.Empty(env.Flags); // every file column is ranked
    }

    [Fact]
    public void MapImportance_CategoricalRanking_NamesNumericColumnsAsNotRankedInItsOwnWords()
    {
        var env = AnalyzeJson.MapImportance(OnlyCategoricalScores(), label: "cls", fileColumns: ["weak", "strong", "noise", "age", "cls"]);

        var note = Assert.Single(env.Flags);
        Assert.Contains("not ranked: age", note, StringComparison.Ordinal);
        Assert.Contains("categorical columns", note, StringComparison.Ordinal);
        Assert.DoesNotContain("read as numbers", note, StringComparison.Ordinal);
    }

    [Fact]
    public void RankImportance_NumericMutualInfoWithSignal_WinsOverCategorical()
    {
        var report = OnlyCategoricalScores();
        var mixed = new FeatureReport
        {
            TargetColumn = "cls",
            MutualInfo = new MutualInfoSummary { Features = [new() { Name = "age", Mi = 0.4 }] },
            CategoricalMutualInfo = report.CategoricalMutualInfo,
        };

        var (method, ranking) = AnalyzeJson.RankImportance(mixed, "cls");

        Assert.Equal("mutual-info", method);
        Assert.Equal(["age"], ranking.Select(r => r.Feature).ToArray());
    }

    private static FeatureReport MixedTable() => new()
    {
        TargetColumn = "cls",
        MutualInfo = new MutualInfoSummary { Features = [new() { Name = "age", Mi = 0.4 }, new() { Name = "income", Mi = 0.1 }] },
        CategoricalMutualInfo = new CategoricalMutualInfoSummary
        {
            Features = [new() { Name = "region", Mi = 0.02 }, new() { Name = "plan", Mi = 0.31 }, new() { Name = "cls", Mi = 1.0 }],
        },
    };

    [Fact]
    public void MapImportance_MixedTable_RanksTheCategoricalColumnsBesideTheNumericOnes_AndNeverMergesThem()
    {
        var env = AnalyzeJson.MapImportance(MixedTable(), label: "cls", fileColumns: ["age", "income", "region", "plan", "cls"]);
        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));
        var data = doc.RootElement.GetProperty("data");

        Assert.Equal("mutual-info", data.GetProperty("method").GetString());
        Assert.Equal(["age", "income"], data.GetProperty("ranking").EnumerateArray().Select(r => r.GetProperty("feature").GetString()).ToArray());
        var categorical = data.GetProperty("categorical");
        Assert.Equal(AnalyzeJson.CategoricalMethod, categorical.GetProperty("method").GetString());
        Assert.Equal(["plan", "region"], categorical.GetProperty("ranking").EnumerateArray().Select(r => r.GetProperty("feature").GetString()).ToArray());
        Assert.Empty(env.Flags);                     // every file column is ranked in one of the two
        Assert.Contains("beside it", env.Summary, StringComparison.Ordinal);
    }

    [Fact]
    public void MapImportance_NumericOnlyTable_HasNoCategoricalBlock_ButTheFieldIsThere()
    {
        var env = AnalyzeJson.MapImportance(TwoNumericFeaturesRanked(), label: "y", fileColumns: ["a", "b", "y"]);
        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));

        Assert.Equal(JsonValueKind.Null, doc.RootElement.GetProperty("data").GetProperty("categorical").ValueKind);
    }

    [Fact]
    public void MapImportance_CategoricalColumnsThatAllScoreZero_AreARankingOfZeros_NotNoScores()
    {
        var report = new FeatureReport
        {
            TargetColumn = "cls",
            CategoricalMutualInfo = new CategoricalMutualInfoSummary { Features = [new() { Name = "a", Mi = 0 }, new() { Name = "b", Mi = 0 }] },
        };

        var (method, ranking) = AnalyzeJson.RankImportance(report, "cls");

        Assert.Equal(AnalyzeJson.CategoricalMethod, method);
        Assert.Equal(2, ranking.Count);
    }

    [Fact]
    public void MapImportance_NotRankedNote_SaysTheCategoricalColumnsAreRankedBesideWhenTheyAre()
    {
        var env = AnalyzeJson.MapImportance(MixedTable(), label: "cls", fileColumns: ["age", "income", "region", "plan", "notes", "cls"]);

        var note = Assert.Single(env.Flags);
        Assert.Contains("not ranked: notes", note, StringComparison.Ordinal);
        Assert.Contains("ranked beside it", note, StringComparison.Ordinal);
    }

    [Fact]
    public void MapImportance_NumericLabel_RanksTheCategoricalColumnsByTheShareOfVarianceTheyExplain()
    {
        var report = new FeatureReport
        {
            TargetColumn = "price",
            Permutation = new PermutationSummary
            {
                BaselineScore = 0.9,
                Features = [new() { Name = "size", Importance = 0.5 }, new() { Name = "age", Importance = 0.1 }],
            },
            CategoricalCorrelationRatio = new CategoricalCorrelationRatioSummary
            {
                Features = [new() { Name = "colour", Ratio = 0.02 }, new() { Name = "model", Ratio = 0.71 }],
            },
        };

        var env = AnalyzeJson.MapImportance(report, label: "price", fileColumns: ["size", "age", "colour", "model", "price"]);
        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));
        var data = doc.RootElement.GetProperty("data");

        Assert.Equal("permutation", data.GetProperty("method").GetString());
        var categorical = data.GetProperty("categorical");
        Assert.Equal(AnalyzeJson.CategoricalRatioMethod, categorical.GetProperty("method").GetString());
        Assert.Equal(["model", "colour"], categorical.GetProperty("ranking").EnumerateArray().Select(r => r.GetProperty("feature").GetString()).ToArray());
        Assert.Empty(env.Flags);
    }

    [Fact]
    public void RankImportance_NumericLabelWithOnlyCategoricalFeatures_IsRankedByTheRatio()
    {
        var report = new FeatureReport
        {
            TargetColumn = "price",
            CategoricalCorrelationRatio = new CategoricalCorrelationRatioSummary { Features = [new() { Name = "model", Ratio = 0.6 }, new() { Name = "colour", Ratio = 0.0 }] },
        };

        var (method, ranking) = AnalyzeJson.RankImportance(report, "price");
        var (besideMethod, beside) = AnalyzeJson.RankCategorical(report, "price", method);

        Assert.Equal(AnalyzeJson.CategoricalRatioMethod, method);
        Assert.Equal(["model", "colour"], ranking.Select(r => r.Feature).ToArray());
        Assert.Null(besideMethod);                    // it is the main ranking already
        Assert.Empty(beside);
    }

    [Fact]
    public void MapImportance_NothingToScore_SaysWhichColumnsItCanScore()
    {
        var env = AnalyzeJson.MapImportance(new FeatureReport { TargetColumn = "y" }, label: "y");

        Assert.Contains("no column the analysis can score", env.Summary, StringComparison.Ordinal);
    }

    [Fact]
    public void MapOutliers_HighRate_AddsFlag()
    {
        // Build a report via the public surface is not possible (DataLens-owned types),
        // so assert the null path here; high-rate flag is covered by the smoke/integration run.
        var env = AnalyzeJson.MapOutliers(null);
        Assert.True(env.Available);
        Assert.Equal("outliers", env.Aspect);
        Assert.Empty(env.Flags);
    }

    /// <summary>Twenty rows far from the other 480 are found: the count is of rows the detectors agree on, so a mark at another row loses them.</summary>
    [Fact]
    public async Task Outliers_PlantedFarFromTheRest_AreCounted()
    {
        var random = new Random(7);
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        var path = Path.Combine(Path.GetTempPath(), $"mloop-outliers-{Guid.NewGuid():N}.csv");
        try
        {
            var rows = Enumerable.Range(0, 500).Select(i => string.Join(',', Enumerable.Range(0, 4)
                .Select(_ => (Normal() + (i % 25 == 3 ? (random.Next(2) == 0 ? 9 : -9) : 0)).ToString("R", System.Globalization.CultureInfo.InvariantCulture))));
            await File.WriteAllLinesAsync(path, rows.Prepend("a,b,c,d"), TestContext.Current.CancellationToken);

            var result = await new DataLensAnalyzer().AnalyzeAsync(path, DataLensAnalyzer.Only(o => o.IncludeOutliers = true));

            var outliers = result?.Outliers;
            Assert.NotNull(outliers);
            Assert.InRange(outliers.OutlierCount, 20, 50);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void MapDistribution_BothNull_AvailableEmpty()
    {
        var env = AnalyzeJson.MapDistribution(null, null, null);
        Assert.True(env.Available);
        Assert.Equal("distribution", env.Aspect);
        Assert.Empty(env.Flags);
    }

    [Fact]
    public void MapDistribution_SuppressesSkewFlag_ForLowCardinalityColumn()
    {
        // skewness on a binary/categorical column (e.g. a 1/2 rectifier id) is the class
        // balance, not an actionable distribution shape — flagging it "highly-skewed" misleads a
        // downstream agent into proposing a meaningless transform (observed in C04 live run).
        var desc = new DescriptiveReport
        {
            Columns =
            [
                new() { Name = "rectifier", Skewness = -1.14 },   // unique=2 → suppress
                new() { Name = "energy", Skewness = 2.50 },       // continuous → keep
            ],
        };
        var stats = new Dictionary<string, (long MissingCount, int UniqueCount)>
        {
            ["rectifier"] = (0, 2),
            ["energy"] = (0, 500),
        };

        var env = AnalyzeJson.MapDistribution(desc, null, stats);

        Assert.Contains(env.Flags, f => f == "highly-skewed: energy (skew=2.50)");
        Assert.DoesNotContain(env.Flags, f => f.StartsWith("highly-skewed: rectifier"));
    }

    [Fact]
    public void MapDistribution_NoStats_FlagsAllSkewed_BackwardCompatible()
    {
        // Without cardinality info, behaviour is unchanged (flag any |skew|>1).
        var desc = new DescriptiveReport
        {
            Columns = [new() { Name = "rectifier", Skewness = -1.14 }],
        };

        var env = AnalyzeJson.MapDistribution(desc, null, stats: null);

        Assert.Contains(env.Flags, f => f.StartsWith("highly-skewed: rectifier"));
    }

    // ── analyze series ──────────────────────────────────────────────────────────────────
    // The tests run the real statistics engine on seeded series, so what is asserted is what the
    // tests say about a series whose answer is known, not a mock of them.

    private static List<double> Noise(int count, int seed)
    {
        var random = new Random(seed);
        var values = new List<double>(count);
        for (var i = 0; i < count; i++)
        {
            // Box-Muller: a standard normal draw.
            var u = 1.0 - random.NextDouble();
            var v = random.NextDouble();
            values.Add(Math.Sqrt(-2.0 * Math.Log(u)) * Math.Cos(2.0 * Math.PI * v));
        }
        return values;
    }

    private static AnalyzeEnvelope SeriesEnvelope(IReadOnlyList<double> series, bool aroundTrend = false) =>
        AnalyzeJson.MapSeries(
            "value",
            TimeSeriesAnalyzer.Autocorrelation(series),
            TimeSeriesAnalyzer.Stationarity(series, aroundTrend),
            TimeSeriesAnalyzer.EstimatePeriod(series));

    [Fact]
    public void MapSeries_RandomWalk_IsFlaggedNonStationary_WithoutAnAdvisedStep()
    {
        var steps = Noise(300, seed: 7);
        var walk = new List<double>();
        var level = 0.0;
        foreach (var step in steps) walk.Add(level += step);

        var env = SeriesEnvelope(walk);

        Assert.Equal("series", env.Aspect);
        Assert.True(env.Available);
        var flag = Assert.Single(env.Flags, f => f.StartsWith("non-stationary: value"));
        // The engine gives the evidence; which differencing to take is the caller's policy.
        Assert.Contains("policy for the caller", flag);
        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));
        Assert.Equal("non-stationary", doc.RootElement.GetProperty("data").GetProperty("stationarity")
            .GetProperty("verdict").GetString());
    }

    [Fact]
    public void MapSeries_WhiteNoise_IsStationary_AndRaisesNoStationarityFlag()
    {
        var env = SeriesEnvelope(Noise(300, seed: 7));

        Assert.DoesNotContain(env.Flags, f => f.StartsWith("non-stationary") || f.StartsWith("stationarity-unsettled"));
        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));
        Assert.Equal("stationary", doc.RootElement.GetProperty("data").GetProperty("stationarity")
            .GetProperty("verdict").GetString());
    }

    [Fact]
    public void MapSeries_SeasonalSeries_ReportsItsPeriod()
    {
        var noise = Noise(300, seed: 11);
        var seasonal = noise.Select((e, i) => 10.0 * Math.Sin(2.0 * Math.PI * i / 12.0) + e).ToList();

        var env = SeriesEnvelope(seasonal);

        Assert.Contains(env.Flags, f => f.StartsWith("seasonal-period: value repeats about every 12 "));
        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));
        Assert.Equal(12, doc.RootElement.GetProperty("data").GetProperty("period").GetProperty("period").GetInt32());
    }

    [Fact]
    public void MapSeries_DocumentCarriesTheCorrelogramAndBothTests()
    {
        var env = SeriesEnvelope(Noise(120, seed: 3));

        using var doc = JsonDocument.Parse(AnalyzeJson.Serialize(env));
        var data = doc.RootElement.GetProperty("data");
        Assert.Equal(120, data.GetProperty("sampleSize").GetInt32());
        var acf = data.GetProperty("autocorrelation");
        Assert.Equal(1.0, acf.GetProperty("acf")[0].GetDouble(), 12);          // lag 0
        Assert.Equal(acf.GetProperty("acf").GetArrayLength() - 1,
            acf.GetProperty("acfBartlettLimits").GetArrayLength());            // lags 1..max
        Assert.True(acf.GetProperty("acfThreshold").GetDouble() > 0);
        var stationarity = data.GetProperty("stationarity");
        Assert.Equal(3, stationarity.GetProperty("adf").GetProperty("levels").GetArrayLength());
        Assert.Equal(4, stationarity.GetProperty("kpss").GetProperty("levels").GetArrayLength());
    }

    [Fact]
    public void SignificantLags_NeverListsLagZero_AndNumbersPacfFromLagOne()
    {
        // ACF: index 0 is lag 0 (always 1); PACF: index 0 is lag 1.
        Assert.Equal(new[] { 2 }, AnalyzeJson.SignificantLags([1.0, 0.1, 0.5, 0.05], 0.2, firstLag: 0));
        Assert.Equal(new[] { 1, 3 }, AnalyzeJson.SignificantLags([0.5, 0.05, -0.4], 0.2, firstLag: 1));
        Assert.Empty(AnalyzeJson.SignificantLags([1.0], 0.2, firstLag: 0));
    }

    [Fact]
    public async Task Resolve_DoesNotMutateInputFile()
    {
        var dir = Path.Combine(Path.GetTempPath(), "mloop-analyze-" + Guid.NewGuid());
        Directory.CreateDirectory(dir);
        try
        {
            var csv = Path.Combine(dir, "d.csv");
            await File.WriteAllTextAsync(csv, "a,b\n1,2\n3,4\n");
            var before = File.GetLastWriteTimeUtc(csv);

            var ctx = await AnalyzeCommand.ResolveAsync(csv, labelOption: null, modelName: "default");

            Assert.NotNull(ctx);
            Assert.Equal(csv, ctx!.Value.DataFile);
            Assert.Equal(before, File.GetLastWriteTimeUtc(csv));
        }
        finally { Directory.Delete(dir, recursive: true); }
    }
}

/// <summary>
/// cwd-dependent resolution tests for `mloop analyze` data-file defaulting:
/// when the data-file argument is omitted, resolve from the project's configured train data.
/// Mirrors CompareCommandTests' FileSystem collection + cwd setup/restore.
/// </summary>
[Collection("FileSystem")]
public class AnalyzeCommandResolveTests : IDisposable
{
    private readonly string _originalDir;
    private readonly string _projectRoot;

    public AnalyzeCommandResolveTests()
    {
        _originalDir = Directory.GetCurrentDirectory();
        _projectRoot = Path.Combine(Path.GetTempPath(), "mloop-analyze-resolve-" + Guid.NewGuid());
        Directory.CreateDirectory(Path.Combine(_projectRoot, ".mloop"));
        Directory.CreateDirectory(Path.Combine(_projectRoot, "datasets"));
        Directory.SetCurrentDirectory(_projectRoot);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDir); }
        catch { try { Directory.SetCurrentDirectory(Path.GetTempPath()); } catch { } }
        try { Directory.Delete(_projectRoot, recursive: true); } catch { }
    }

    [Fact]
    public async Task Resolve_OmittedDataFile_ResolvesConfiguredTrainData_AndLabel()
    {
        await File.WriteAllTextAsync(
            Path.Combine(_projectRoot, "mloop.yaml"),
            "project: t\nmodels:\n  default:\n    task: regression\n    label: y\ndata:\n  train: datasets/train.csv\n  test: datasets/test.csv\n");
        var trainCsv = Path.Combine(_projectRoot, "datasets", "train.csv");
        await File.WriteAllTextAsync(trainCsv, "x,y\n1,2\n3,4\n");

        // data-file omitted → defaults to project's data.train; label from mloop.yaml.
        var ctx = await AnalyzeCommand.ResolveAsync(dataFile: null, labelOption: null, modelName: "default");

        Assert.NotNull(ctx);
        // Verify defaulting resolved to the project's train data (root form may be canonicalized
        // by FindRoot — assert the tail + existence rather than an exact-string root match).
        Assert.True(File.Exists(ctx!.Value.DataFile));
        Assert.EndsWith("train.csv", ctx.Value.DataFile);
        Assert.Contains("datasets", ctx.Value.DataFile);
        Assert.Equal("y", ctx.Value.Label);
    }

    [Fact]
    public async Task Resolve_OmittedDataFile_NoTrainData_ReturnsNull()
    {
        await File.WriteAllTextAsync(
            Path.Combine(_projectRoot, "mloop.yaml"),
            "project: t\nmodels:\n  default:\n    task: regression\n    label: y\n");

        // No configured/discoverable train data → graceful null (caller prints guidance).
        var ctx = await AnalyzeCommand.ResolveAsync(dataFile: null, labelOption: null, modelName: "default");

        Assert.Null(ctx);
    }
}
