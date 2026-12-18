#!/usr/bin/env bash
# Compiles a project script with a published mloop binary, as a user who downloaded it would.
# A single-file binary has no assembly files on disk, so a check run from source (or from the
# dotnet tool package) cannot see whether scripts compile there; this one runs the binary itself.
#   scripts/release-binary-scripts-check.sh <path to the mloop binary>
set -euo pipefail
bin="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"

"$bin" init p -t binary-classification -l y > /dev/null
cd p
printf 'a,b,y\n' > datasets/train.csv
for i in $(seq 1 40); do printf '%s,%s,%s\n' "$i" "$((i % 7))" "$([ $((i % 2)) -eq 0 ] && echo yes || echo no)" >> datasets/train.csv; done

mkdir -p .mloop/scripts/preprocess .mloop/scripts/metrics
cat > .mloop/scripts/preprocess/01_add_c.cs <<'CS'
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using MLoop.Extensibility.Preprocessing;

public class AddC : IPreprocessingScript
{
    public async Task<string> ExecuteAsync(PreprocessContext context)
    {
        var lines = await File.ReadAllLinesAsync(context.InputPath);
        var output = Path.Combine(context.OutputDirectory, "01_out.csv");
        await File.WriteAllLinesAsync(output, new[] { lines[0] + ",c" }.Concat(lines.Skip(1).Select(l => l + ",1")));
        return output;
    }
}
CS
cat > .mloop/scripts/metrics/rows.cs <<'CS'
using System.Threading.Tasks;
using MLoop.Extensibility.Metrics;

public class Rows : IMLoopMetric
{
    public string Name => "scored_rows";
    public string Description => "Rows scored";
    public Task<MetricResult> CalculateAsync(MetricContext context) =>
        Task.FromResult(new MetricResult { Name = Name, Value = context.Labels.Length });
}
CS

"$bin" validate
"$bin" preprocess datasets/train.csv -o out.csv
head -1 out.csv | grep -qx 'a,b,y,c' || { echo "The preprocessing script did not run: $(head -1 out.csv)"; exit 1; }

# A script that does not compile stops the command.
echo 'public class Broken { int x = ; }' > .mloop/scripts/preprocess/02_broken.cs
if "$bin" preprocess datasets/train.csv -o out2.csv > broken.log 2>&1; then
  cat broken.log; echo "A preprocessing script that does not compile was passed over"; exit 1
fi
echo "Scripts compile and run in $(basename "$bin")."
