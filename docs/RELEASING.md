# Releasing MLoop

This is the maintainer's procedure for cutting a release of the `mloop` CLI. It is short on
purpose: the steps that matter are the ones a test suite cannot do for you.

## 1. Build the binary you are about to ship

```bash
dotnet build tools/MLoop.CLI -c Release
# → tools/MLoop.CLI/bin/Release/net10.0/mloop.exe  (mloop on Linux/macOS)
```

Everything below runs against **that** binary at **that** commit. A binary built an hour ago
is a binary of a different program.

## 2. Walk the new-user path — by hand, on the real surface

Do what a first-time user does, with a dataset from this repository, and read what the tool
says. This is a procedure, not a test: no unit test reads the sentences a user reads, and no
assertion checks whether a rendered path survives a copy-paste.

```bash
M=$(pwd)/tools/MLoop.CLI/bin/Release/net10.0/mloop      # or mloop.exe
cd "$(mktemp -d)"

$M init demo --task binary-classification && cd demo
cp <repo>/examples/customer-churn/datasets/customers.csv datasets/train.csv
sed -i 's/^    label: Label$/    label: Churn/' mloop.yaml

$M train                                   # auto time budget — what a user gets by default
$M predict datasets/train.csv
$M train                                   # a second run: the replacement-promotion sentence
$M list
$M promote --best
$M status
```

Pipe each command through `| cat` (or redirect to a file) at least once — Spectre lays a
redirected stream out at 80 columns, which is where paths fold.

**What to look at** — each item has failed a release before, or was found the first time this
walk was done:

| Look at | It is wrong when |
|---|---|
| Exit codes | anything but `0` on the happy path |
| `train` duration vs. the budget it printed (`Phase 1: Probe (29s)`, `Time Limit`) | training runs minutes past its own budget — a fallback trainer without a cache checkpoint did exactly this on the churn example |
| The promotion sentence | the first promotion says anything other than "first model — nothing to compare against"; the second compares against the first |
| `Model saved to:`, `Backup:`, any path | folded across two lines in the redirected output — a user who copies it gets a path that does not exist |
| stderr on success | non-empty (`$M train 2>err.txt; test -s err.txt` should fail); consumers read stderr as the failure channel |
| Repeated prefixes or icons on a line | `ℹ️  ℹ️`, `Warning: Warning:` — two layers each adding the same decoration |
| `status` vs. `mloop.yaml` | the table states a value the file does not contain (a default rendered as if configured) |
| `--json` on a command that reads data (`info`, `analyze …`) | stdout does not parse — narration from a layer below the command can land ahead of the document, and the exit code still says 0 |
| `--json` on the commands a model makes reachable (`predict`, `evaluate`, `train`) | stdout does not parse, or parses but does not say what happened. These only run once something is trained, which is why they are here rather than in a test: the automated fixture reaches every command that works without a model, and stops where a real model begins. Run each on the walk above, parse stdout, and read the document — an outcome the terminal states in words (skipped, nothing measured, a fallback taken) that no field carries is the same defect as unparseable output, reached from the other side |

Write down what you saw. If something is wrong, it is fixed **before** the release, not noted for
the next one — the point of the walk is that this binary is the one users get.

## 3. Test suites — one project at a time

Build clean first: `dotnet clean MLoop.slnx && dotnet build MLoop.slnx`. An incremental build skips a
project it already compiled, so a warning introduced in that project stops being reported after the
build that introduced it — a run once reported "0 Warning" for a commit that had added one, and read
the single warning on each later first-build as noise. Only a clean build's count is a claim about
the tree.


```bash
./scripts/test-all.sh      # every test project, one at a time; or scripts/test-all.ps1
```

Serially, never two at once: several suites run real trainer searches on a ten-second
budget, and under CPU load no trial completes — a failure that describes the machine, not the
code. The loop also keeps partial results when the whole-solution form dies under memory
pressure.

Then walk a model's operating life with the real CLI and server, on generated tables:

```bash
python3 scripts/lifecycle-check.py --mloop "dotnet tools/MLoop.CLI/bin/Release/net10.0/mloop.dll"
```

It trains, promotes, logs predictions, sees drift appear on the column that moved, records feedback,
fires the retraining trigger, retrains, compares with production on the same rows, promotes, rolls
back, and then does the service half over HTTP (cache reload after a promotion, an async training job)
on a free local port. Each step reports `pass` or `FAIL`; the script exits 1 on any `FAIL`. A step that
is known to fail is named in `--expected-failures` and reports `xfail`, so it cannot hide a new one.
It trains for about 15 seconds a task and, like the suites, runs alone — never beside a test run.

A suite that runs but takes several times its usual wall time, or dies partway with
`Test host process crashed`, usually has an orphaned `testhost` competing with it. Interrupting a
`dotnet test` kills the shell that started it and not the child, and the survivor holds CPU and file
locks against every later run — one measured pair: 25 minutes then a crash at 44 of 52 tests, versus
49 seconds for the same suite once the leftovers were gone. Before a run, and after any interrupted
one: end any `testhost` still alive and `dotnet build-server shutdown`.

Capture failing test **names**, not just the summary line. A loop that keeps only the last lines of
each project's output records "2 failed" and loses which two, which leaves "it was load" as an
inference from a later passing run rather than something checked against the tests that failed. Let
the output through, or re-run the project with `--logger "console;verbosity=normal"` on failure — a
suspected load failure is only diagnosed when the same named test passes on a quiet machine.

Run `tests/MLoop.Tests` once more with `GITHUB_ACTIONS=true` set. A CI runner advertises colour, so
the console there writes ANSI codes that a redirected local run never sees — a test that read an
error's text passed on every developer machine and failed on all three CI platforms, which is the
first place a release found out.

If a suite produces **no test output at all** for minutes — no passes, no failures — suspect its
build output before its code: `rm -rf tests/<project>/bin tests/<project>/obj` and run it again.
A half-updated `bin/` (a test host killed mid-run, two builds overlapping) has wedged ML.NET's
internal thread pool at the first `Fit`, with every test blocked behind it and CPU at zero.

## 4. Push the work, then wait for CI on it

Push everything **except** the version change first:

```bash
git push origin main
gh run list --branch main --limit 3          # the CI run for the commit you just pushed
```

Do not continue until **CI is green on the pushed commit, on every OS it runs**. The `Release`
workflow starts on any push that changes `Directory.Build.props`, so a version commit pushed
together with untested work starts the release and CI at the same moment — and the release does
not wait for CI. A version once went out while CI was red on Windows for that very commit, and the
fix needed a second release. A release pipeline also once sat red for three days because the last
CI signal anyone looked at belonged to an older commit.

## 5. Version and changelog

- `Directory.Build.props` carries the single version. Pre-1.0: bump **minor** for features and
  breaking changes, **patch** for fixes. No prerelease suffixes.
- `CHANGELOG.md`: turn `## [Unreleased]` into `## [x.y.z] - YYYY-MM-DD` and open a fresh
  `[Unreleased]` above it. Every user-visible change in the diff has an entry.
- A field or request that a program relied on and that is gone or different is under `### Breaking for readers`, named in
  backticks, with what to read or send instead. `python3 -I scripts/reader-changes.py` compares the recorded answers with the last release (CI runs
  it too); a change of meaning under an unchanged name and type, or a request refused by a new rule, is only found by you.
- **Confirm the release heading's date is today's.** A version that is prepared and then published
  days later keeps whatever date it was first written with, and the date is a claim about when the
  release happened — not when its first entry was drafted.
- Commit the two files alone, so the version commit carries no code CI has not already seen.

## 6. Publish

Push the version commit; the `Release` workflow runs on it because it changes
`Directory.Build.props`:

```bash
git push origin main
gh run watch
```

If the version was
already on `main` — a release that failed and was then fixed — that path filter is no longer
satisfied and the push only runs CI. Trigger the release by hand:

```bash
gh workflow run release.yml --ref main
gh run watch
```

A published version is permanent: a bad one is **unlisted** on NuGet, never replaced. That is
why steps 2 and 4 come before step 5.

## 7. After the tag exists

The changelog's comparison links at the bottom of the file are defined per released version, and a
version's link cannot exist before its tag does. Once the release workflow has tagged `vx.y.z`, add
the two lines that close the loop:

```
[Unreleased]: https://github.com/iyulab/MLoop/compare/vx.y.z...HEAD
[x.y.z]: https://github.com/iyulab/MLoop/compare/v<previous>...vx.y.z
```

and repoint the previous `[Unreleased]` line. Skipping this is how the block once stopped at
`v0.6.1-alpha` while the file listed thirty releases past it — a reader following any of those
headings got no link at all.

## 8. The comparison document

`docs/BENCHMARKS.md` belongs to a version, so it is made again when one that changes the trainer search is out. Run both table lists on the
released tag, then generate it (what it holds and refuses: `benchmarks/engine-compare/README.md`):

```bash
gh workflow run benchmarks-scheduled.yml --ref vx.y.z -f pin_baseline=true                                   # tables used in development; pins the baseline
gh workflow run engine-compare.yml --ref vx.y.z -f table_list=datasets-heldout.json -f systems=mloop,flaml,lightgbm -f seeds=0,1,2,3,4
gh run download <first run> -n bench-results -D development && gh run download <second run> -D held-out
python benchmarks/engine-compare/document.py --development development/*.jsonl --held-out held-out/*/*.jsonl --date <day of the runs> --out docs/BENCHMARKS.md
```

A table whose terms at its source do not allow it, or are not known, is not run: name the others with `-f datasets=` and say so with `--not-run`.
Commit what comes out as it is, the lost tables included.
