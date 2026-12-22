# MLoop Constitution

## 0. Inherited

- Licensed under the MIT License.
- MLoop is one layer of a family: FilePrepper (reading and preparing data files) and DataLens (exploratory analysis) below it,
  mloop-mcp (an MCP bridge that runs the CLI) beside it, HoneAI (provenance and trust between tiers of judges) above it.
  Each has its own charter; this document governs MLoop only.

## 1. Identity

**One person with their own data, using only the tools they installed, serves a model — and closes the loop in which that
model's mistakes in the field are noticed from evidence and learned from again.**

- **Excellent MLOps at minimum cost.** Convention over configuration; a trainer search that needs no tuning to start.
- **State is files.** A project is a folder: configuration, experiments, production, logs and feedback are human-readable
  files a person can diff and commit. No database.
- **Every command is a process that starts, does one thing and exits.** `mloop serve` is the one long-running process: an
  optional server over the same files, one per project.
- **The surfaces are process boundaries** — the CLI (and its `--json`), the HTTP server, and the MCP bridge. In-process use
  is offered through `MLoop.Core` and `MLoop.Extensibility` only.

**Not**: a general ML framework, a hosted service, a training-speed competitor (the engine follows the state of the art; the
loop and its evidence are what MLoop grows), or a scheduler.

## 2. Scope

| Welcome | Refuse (see §6 for what would change that) |
|---|---|
| anything that makes the loop — serve → monitor → sample → retrain → compare on the same rows → gate → promote or keep → roll back — work from the commands alone | state outside the project folder (central tracking servers, feature stores) |
| refusing an input the model would answer wrongly, with the next step | a daemon or a scheduler inside the product |
| tasks ML.NET (or an on-demand runtime) can train on one machine | distributed training, a hyperparameter server |
| reading the files people actually have (encodings, spreadsheets, Unicode forms) | copies of the data (snapshots, data versioning stores) |

**Excess test**: a feature belongs if a person running the loop on their own data would otherwise have to leave the tool
or read the source to get a right answer. It does not belong if it needs state that outlives a command outside the project
folder.

## 3. Quality

**Trade-off order**: no silently wrong answer > a refusal the user can act on > reproducibility > accuracy > cost and speed > breadth of tasks.

- **A quiet wrong answer is the worst defect.** A model that loads, answers and is wrong — a shifted column, a class name on
  the wrong probability, a metric computed on another distribution — is worse than a crash. When MLoop cannot be sure, it
  refuses and says what to do instead.
- **A rule it cannot judge refuses.** A gate whose data is missing, a metric name it does not know, a label it cannot read:
  no default is put in their place.
- **A measured gain in accuracy is worth a slower, larger model** and may be the default; the cost is said where it is paid. It is not worth
  a model that can no longer go where a model of its task goes (`serve`, `export onnx`): that is mended first.
- **One fact, one place.** Knowledge several commands need (the file layout, metric names and directions, which columns are
  features, what a row is, how a model is loaded for scoring) lives in one authority that every reader calls. A second copy
  is how answers drift apart.
- **Decide once, on the whole file.** Data-dependent decisions (excluded columns, category vs text, label kind) are taken
  once per run on the whole training file and recorded; later readers read the record instead of deciding again.
- **The user's output is the contract.** CLI `--json` and HTTP response shapes are pinned by baseline tests; a change to
  them is deliberate and recorded in the CHANGELOG.
- **A test pins behaviour, not the machine.** Wall-clock upper bounds stay out of the default runs; tests fix the output
  culture; a source-scanning guard proves it can see what it forbids.

## 4. Improvement protocol

### 4.1 Done without asking
Bug fixes that keep the published contract; refactoring inside the repository; documentation; dependency updates that
pass the full suite.

### 4.2 Done, then reported (reversible, recorded with how to undo it)
A new option on an existing command, and a new read-only endpoint; a new refusal of an input that used to be answered; changes to defaults; changes to
CLI `--json` or HTTP shapes while below 1.0; additions to the project file layout; a new task type; publishing another
in-process package once an in-process consumer needs it.

### 4.3 Discussed first
1. Changing §1–§2 (identity, scope, non-goals).
2. Reversing a confirmed design decision.
3. A change to users' project files that cannot be undone (a layout migration without a way back).
4. Retiring a published surface (a command, an endpoint, a package).
5. Any contract change once a surface is 1.0 or later.
6. A new command.
7. A new endpoint that writes (changes the project's files or starts work).
8. A surface that takes bytes from outside (an upload, a file sent over HTTP, an archive to unpack).

Reports state what changed, why, and how to reverse it.

## 5. Audit checklist

| When | What |
|---|---|
| every release | the published package walked as a new user would, without the guide; CLI and HTTP shape baselines; the full suite, one test project at a time |
| when a runtime or its loading changes | deep-learning runtime smoke on Linux x64 |
| weekly | the scheduled benchmarks and runtime smoke |
| each quarter | this document against the product: a section that keeps colliding with what is built is proposed for amendment (§7) |

## 6. Direction

Nearer is more concrete: surfaces other tools can rely on → the loop closing itself from a user's cron or CI line, every
step on record → judgments with provenance (MLoop serving behind HoneAI).

**Not going** (each with the evidence that would reopen it): a central tracking server (users asking to see many projects'
experiments in one place); a feature store (real-time feature reuse); a scheduler or orchestrator (a case the cron/CI example
cannot cover); data snapshots or versioning (a reproduction broken by a content-hash mismatch); distributed training or a
hyperparameter server (a single-machine limit shown by measurement).

## 7. Amendment

When an audit or a decision collides with this document more than once, the amendment is proposed with the collisions as
evidence and decided by the maintainers. This document changes by that route only.
