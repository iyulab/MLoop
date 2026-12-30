# MLoop

A modern CLI tool for building, running, and managing ML.NET models with filesystem-based MLOps.

## Overview

MLoop fills the gap left by the discontinued ML.NET CLI, providing a simple yet powerful command-line interface for the entire machine learning lifecycle - from training to prediction to deployment.

Background article: [From one table to a predictive model](https://research.iyulab.com/en/technology/mloop/) ([한국어](https://research.iyulab.com/technology/mloop/))

## Philosophy: Excellent MLOps with Minimum Cost

**Core Mission**: one person with their own data, using only the tools they installed, serves a model — and closes the loop in which that model's mistakes in the field are noticed from evidence and learned from again. What MLoop is and is not, the order in which it trades qualities off, and which changes are discussed before they are made are set in the [Constitution](docs/CONSTITUTION.md); the principles below are how that plays out.

### Design Principles

**1. Convention Over Configuration**
- **Filesystem-based contracts**: Just drop your CSV in `datasets/`, train, and predict
- **Zero configuration required**: Intelligent defaults make it work immediately
- **Git-friendly MLOps**: All experiment metadata tracked as files, not databases
- **No daemon required**: Each command runs independently and exits cleanly; `mloop serve` is an optional server over the same files, one per project

**2. AutoML-First, Minimal Coding**
- **One command to train**: `mloop train datasets/train.csv --label price --time 60`
- **Automatic model selection**: MLoop's trainer search finds the best ML.NET algorithm and settings for your data
- **No feature engineering required**: Optional FilePrepper integration for complex preprocessing
- **Three commands from a CSV to predictions**: `init` → `train` → `predict`

**3. Extensibility Through Dynamic Scripting**
- **Optional customization**: Start simple, add complexity only when needed
- **Code-based hooks**: Inject custom logic at any pipeline stage (pre-train, post-train, etc.)
- **Custom metrics**: Define business-specific optimization objectives
- **C# scripting**: Full IDE support with IntelliSense and debugging
- **Nothing to pay when unused**: without a `.mloop/scripts/` folder, all that happens is the check that it is not there

**4. Minimum Cost, Maximum Value**
- **Development cost**: a 3-command workflow, with no training code to write or maintain
- **Knowledge cost**: AutoML handles algorithm selection automatically
- **Operational cost**: Filesystem-based MLOps eliminates infrastructure complexity
- **Time cost**: the search runs for the budget you give it (`--time`)

### What It Takes

| | |
|---|---|
| **You install** | the .NET SDK and the `mloop` tool. Time-series training on Linux also needs an OpenMP library and runs on x64 only, and deep-learning tasks download their runtime on demand where one exists for the platform (`mloop runtime list` shows which) — see below |
| **You bring** | a table, and the name of the column to predict |
| **State lives in** | files in the project folder — experiments, the production model, prediction logs, feedback. No database |
| **Always running** | nothing. Each command exits; `mloop serve` is there when you want HTTP |
| **When a model gets worse** | `mloop feedback`, `mloop drift` and `mloop trigger check` read it from logged predictions, `mloop retrain` does one turn of retraining from a scheduler, and `mloop rollback` undoes a promotion |
| **When a model is not good enough** | promotion refuses it and says why (`--force` overrides) |

### Key Features

- **16 ML Task Types**: classification, regression, clustering, ranking, forecasting, recommendation, anomaly detection, text tasks, and image tasks (classification, detection, and anomaly scoring from normal images alone). Tabular tasks are the core; the deep-learning tasks run on on-demand runtimes and their measured limits are stated under *Supported ML Tasks* below
- **AutoML Training**: Automatic model selection — a trainer search over ML.NET's trainers, scored over folds
- **Multi-Model Projects**: Manage multiple models (churn, revenue, etc.) in one project
- **On-Demand DL Runtimes**: `mloop runtime install torch` downloads native runtimes only when needed
- **Smart Predictions**: Production model auto-discovery and batch processing
- **Filesystem MLOps**: Git-friendly experiment tracking (no database required)
- **Integrated Preprocessing**: FilePrepper reads CSV, Excel, Parquet and JSON and does the common cleaning and feature steps without a Python environment (speed is on par with pandas, not ahead of it — measured in the guide)
- **Operated by agents, not written by them**: MCP, `--json` and HTTP drive the same commands a person runs — no generated code is executed, no LLM key is needed ([details](docs/AI-AGENTS.md))
- **Extensibility**: Code-based hooks and custom metrics
- **Zero Config**: Works immediately with intelligent defaults
- **Encoding Detection**: Automatic CP949/EUC-KR to UTF-8 conversion for Korean text; decomposed (NFD) Hangul is read as the same text as composed (NFC)
- **Self-Update**: Update to latest version with `mloop update`

### Supported ML Tasks

| Category | Tasks | Runtime |
|----------|-------|:-------:|
| **Tabular** | Binary Classification, Multiclass Classification, Regression | Built-in |
| **Unsupervised** | Anomaly Detection (PCA), Clustering (K-Means) | Built-in |
| **Ranking** | Learning to Rank (LightGBM, FastTree) | Built-in |
| **Time Series** | Forecasting (SSA), Time Series Anomaly (SR-CNN) | Built-in |
| **Recommendation** | Matrix Factorization (collaborative filtering) | Built-in |
| **Image Anomaly** | Patch distances to a bank of normal pictures (no label) | ONNX Runtime (`mloop runtime install onnxruntime`) and an image encoder (`mloop encoder install`) |
| **Image Classification through an encoder** | A linear head on an image encoder's vectors (`--encoder <id>`; no TensorFlow) | ONNX Runtime and an image encoder, as above |
| **Deep Learning** | Image Classification, Object Detection, Text Classification, NER, Sentence Similarity, QA | On-demand (`mloop runtime install`) |

> Image Classification (directory loader → TensorFlow transfer learning, `tf` runtime) and Object
> Detection (COCO/YOLO loader → AutoFormerV2, `torch` runtime) are wired end-to-end through the runtime
> gate. Install the matching runtime to train. Both support the full `train → predict → evaluate` loop
> over image directories: image classification `evaluate` reports multiclass accuracy, object detection
> `predict` emits per-image detections (label + score + box) as JSON, and training and `evaluate` report mAP
> (`map_50` / `map_50_95`) via ML.NET's built-in object-detection evaluator — `map_50_95` (COCO's) is what the quality
> gate and promotion judge. Those two are scored on the boxes at or above the operating score threshold (0.5, what `predict`
> shows by default); `map_50_ranked` / `map_50_95_ranked` are scored on every box the detector kept (down to 0.05), the way mAP
> is usually reported. A detector that finds objects without being 0.5 confident scores 0 on the first pair and above 0 on the
> second: look at what it finds with `mloop predict --score-threshold 0.3` (then lower), and train longer with `--epochs`.

**What the text and vision trainers can and cannot do — measured.** Text classification, sentence
similarity, NER and question answering each train, predict and evaluate end to end. Their limits come
from the ML.NET trainers underneath, so they are stated here rather than discovered:

- **The text trainers read only Latin-1 text.** They start from English pretrained models (NAS-BERT,
  RoBERTa) and read text through an English tokenizer that drops every character above U+00FF on the
  way in ([dotnet/machinelearning#7858](https://github.com/dotnet/machinelearning/issues/7858)): Korean, Chinese, Japanese or Cyrillic text reaches the model as nothing, and it learns from
  the digits, Latin letters and punctuation left over — on Korean news, dialogue and sentence sets,
  82–89% of the characters. Training warns when a text column loses more than 5% this way, and **refuses to
  start** when it loses more than half — naming what reads the text instead (`--allow-unread-text` trains
  anyway). For
  classification, a tabular model (`--task multiclass-classification`) reads every character; a text
  encoder (`mloop encoder install multilingual-minilm`, run by `mloop runtime install onnxruntime`) declared on a column (`encoder:`) adds its
  sentence vector, and on two columns their cosine — a regression over two sentence columns reads
  Korean sentence pairs.
- **NER tags whole words** — one label per space-separated word. Where words carry attached particles,
  as in Korean, an entity often starts or ends inside a word: on a Korean time-expression set, 67% of
  entity spans did, so the model learns `8월20일부터` as a date as a whole.
- **Question answering writes its answer one byte per character**, so an answer in Korean, Chinese,
  Japanese or Cyrillic comes out with those characters missing and never matches exactly
  ([dotnet/machinelearning#7749](https://github.com/dotnet/machinelearning/issues/7749)). Training says
  how many answers are affected and where `exact_match` stops. Use it for Latin-script text.
- **Object detection on a CPU is slow**: AutoFormerV2 took 47 minutes per epoch over 16 images of
  1920×1080 (ten epochs by default). It trains on one thread, as a guard against an intermittent native
  crash in TorchSharp; that guard is part of the cost.
- **The pretrained weights download on first use** and ML.NET's downloader can fail on large files
  ([dotnet/machinelearning#6980](https://github.com/dotnet/machinelearning/issues/6980)); MLoop then fetches
  the file itself and trains again. Only when that fails too does training stop, printing the file, the
  folder it is looked for in, and the command that fetches it.

## Quick Start

### Installation

**.NET Tool** (Recommended for .NET developers):

```bash
dotnet tool install --global mloop
```

The package ID on [NuGet.org](https://www.nuget.org/packages/mloop) is `mloop`. This is a
framework-dependent tool, so it reuses your installed .NET runtime — ideal for slim Docker images:

```dockerfile
RUN dotnet tool install --global mloop
ENV PATH="$PATH:/root/.dotnet/tools"
```

Global tools live in `~/.dotnet/tools` (`%USERPROFILE%\.dotnet\tools` on Windows). If a new terminal still says
`mloop` is not found — a .NET SDK installed from a zip, for one, does not put that folder on the `PATH` — add it
to your `PATH` (on Windows: *Edit environment variables for your account* → `Path` → New), then open another terminal.

If `mloop` (the tool or the standalone binary) answers *You must install .NET to run this application*, the .NET runtime is installed
where the launcher does not look — a per-user install, for one. Set `DOTNET_ROOT` to the folder that holds `dotnet` (`where dotnet` on
Windows, `which dotnet` elsewhere; for a per-user install on Windows it is usually `%LOCALAPPDATA%\Microsoft\dotnet`), then open another terminal.

**Standalone Binary**:

Download from [GitHub Releases](https://github.com/iyulab/MLoop/releases) and place in your PATH. Like the tool, the binary is one
file that reuses the .NET runtime already installed on the machine (it does not carry its own): it needs the .NET 10 runtime
(`Microsoft.NETCore.App` 10.0 or later). It does not hold the server, so `mloop serve` needs the tool package. The latest
release's file has a fixed address:

```powershell
# Windows (PowerShell) — into a folder of your choice (made here if it is not there), then run it by its path
New-Item -ItemType Directory -Force "$HOME\tools" | Out-Null
Invoke-WebRequest https://github.com/iyulab/MLoop/releases/latest/download/mloop-win-x64.exe -OutFile "$HOME\tools\mloop.exe"
```

```bash
# Linux · macOS
curl -fL https://github.com/iyulab/MLoop/releases/latest/download/mloop-linux-x64 -o mloop && chmod +x mloop
```

The [release notes](https://github.com/iyulab/MLoop/releases/latest) list each file's SHA-256. Compare it with yours before the first run:
`Get-FileHash "$HOME\tools\mloop.exe"` on Windows, `sha256sum mloop` on Linux, `shasum -a 256 mloop` on macOS. `mloop update` makes the comparison itself.

**On a machine with no .NET and no network** (a scoring environment that takes only the files you bring): carry the runtime with the
binary, or bring the archive that holds all of it. `mloop-<platform>-self-contained` (`.tar.gz`, `.zip` for Windows) is a folder with mloop, the server and
the .NET runtime; `mloop serve` works from it, and nothing else is installed:

```bash
tar -xzf mloop-linux-x64-self-contained.tar.gz    # a folder, mloop/
mloop/mloop predict data.csv
```

To keep to the one-file binary instead, download the .NET 10 *runtime* archive for that platform (the `Microsoft.NETCore.App` runtime, not the SDK or ASP.NET Core —
from dotnet.microsoft.com, `dotnet-runtime-10.*-linux-x64.tar.gz`), unpack it beside the binary, and point `DOTNET_ROOT` at it.
Either way the machine needs the system libraries .NET runs on — on Linux, `libicu` among them, and `libgomp1` for LightGBM:

```bash
mkdir dotnet && tar -xzf dotnet-runtime-10.*-linux-x64.tar.gz -C dotnet
DOTNET_ROOT="$PWD/dotnet" ./mloop predict data.csv
```

| Platform | Binary | With the runtime and the server |
|----------|--------|--------|
| Windows x64 | `mloop-win-x64.exe` | `mloop-win-x64-self-contained.zip` |
| Linux x64 | `mloop-linux-x64` | `mloop-linux-x64-self-contained.tar.gz` |
| macOS x64 | `mloop-osx-x64` | `mloop-osx-x64-self-contained.tar.gz` |

```bash
# Self-update to latest version anytime
mloop update
```

**Time-series training needs an OpenMP runtime on Linux.** `forecasting` and `time-series-anomaly`
compute an FFT through ML.NET's MKL native library, which on Linux is published without the OpenMP
runtime it links against — it expects the system to provide one. Everything else, including
`mloop detect`, works with no extra setup; those two report what is missing if it is not there.

```bash
# Debian/Ubuntu — LLVM's runtime is ABI-compatible with the one MKL asks for
# (a fresh image has no package lists: run `apt-get update` first; in a container you are usually root, so leave `sudo` out)
sudo apt-get update && sudo apt-get install -y libomp5
sudo ln -sf /usr/lib/x86_64-linux-gnu/libomp.so.5 /usr/lib/x86_64-linux-gnu/libiomp5.so
```

These two run in an x64 process only. In a native arm64 process — macOS on Apple silicon, Linux arm64 — they are unavailable:
ML.NET publishes no `osx-arm64` or `linux-arm64` build of that library, so there is nothing to
install. The rest of MLoop, `mloop detect` included, is unaffected. Containers generated by
`mloop docker` install the OpenMP runtime for you, so time-series training works in them when the image
is built for x64; an image built on an arm64 host is an arm64 image and has the same limit.

### 60-Second Workflow

```bash
# 1. Initialize project (--task regression, binary-classification, multiclass-classification, ...:
#    `mloop init --help` lists them all)
mloop init my-ml-project --task regression
cd my-ml-project

# 2. Add training data
cp ~/data/train.csv datasets/train.csv

# 3. Train model (60 seconds)
mloop train datasets/train.csv --label price --time 60

# 4. Add the rows you want scored, then predict
cp ~/data/new.csv datasets/predict.csv
mloop predict
# ✅ Output: predictions/default-predictions-TIMESTAMP.csv
```

That's it! Your model is trained and ready to use.

### Other kinds of table

```bash
# Ranking: rows grouped into queries — name the column that holds the query, and the one that grades each row
mloop init shop-rank --task ranking
mloop train datasets/train.csv --label relevance --group-column query_id

# Recommendation: one row per rating — name who rated, what was rated, and the rating
mloop init shop --task recommendation
mloop train datasets/ratings.csv --label rating --user-column user --item-column item

# Forecasting (and time-series anomaly): a file of one column of numbers, in order — Linux needs the OpenMP step under Requirements
mloop init demand --task forecasting
mloop train datasets/series.csv --label value
mloop predict

# No model at all: find a series' anomalies straight from a file
mloop detect series.csv
```

### Serve the model over HTTP

```bash
mloop serve --detach                       # port 5000 by default (--port to change; on macOS the AirPlay Receiver holds 5000, so use e.g. --port 5001);
                                           # prints the process id; stop it later with `kill <pid>` (taskkill /PID <pid> /F on Windows);
                                           # on Linux and macOS its own output goes to `.mloop/temp/serve-<port>.log`, so a pipe after the command (`| tee`) ends at once
export MLOOP_TOKEN=$(mloop token --quiet)  # every endpoint except /health needs this bearer token
curl -X POST http://localhost:5000/predict \
  -H "Authorization: Bearer $MLOOP_TOKEN" -H "Content-Type: application/json" \
  -d '{"area_sqm": 70, "rooms": 3, "age_years": 12, "district": "centre"}'   # one row: the columns you trained on
```

Send a JSON array of such rows to score several at once; the answer for a row is the one `mloop predict` gives for it.

To watch a model once it is serving, log what it is asked and what really happened: `mloop predict --log` (and `POST /predict`) keep each answer under an id
(see `mloop logs`), `mloop feedback add --prediction-id <id> --actual-value <value>` records the truth, then `mloop drift` (needs about 300 logged
predictions) names the input columns that moved and `mloop trigger check` says whether retraining is due.

To keep it learning with nobody at the keyboard, put one line into cron, Task Scheduler or a CI job: `mloop retrain` runs one turn of the
loop and exits. It reads the labels that arrived since the last turn (record them with `--weight 1`, or 1/p for answers reviewed with
probability p), goes back to the previous model or trains and promotes one that is clearly better on rows kept out of its training, and
records every turn (`mloop retrain --history`). See [`mloop retrain`](docs/GUIDE.md#mloop-retrain).

When somebody or something you trust decides today (a person, a rule, a paid LLM) and the model should take over only where it has shown that it agrees,
[HoneAI's first-adoption example](https://github.com/iyulab/HoneAI/blob/main/examples/first-adoption/README.md) is a small .NET program for that: it puts the
model you serve below that judge, records who gave every answer, and takes the right to decide back when the model gets worse or is replaced.

## Core Commands

```bash
mloop init <project> --task <type>    # Initialize ML project
mloop train <data> --label <label> [options]  # Train with AutoML
mloop predict [data] [--name <model>] # Run predictions (data defaults to datasets/predict.csv)
mloop list [--json]                    # View experiments
mloop promote [exp-id] [--latest|--best] [--json] [--decide-only]  # Promote to production (auto-select newest/best; --decide-only reports the pick without moving the pointer)
mloop rollback [--to <exp-id>] [--json]                              # Production back to the experiment it held before
mloop export onnx [exp-id] [--data <file>] [-o <dir>] [--verify]     # Model as ONNX + manifest, for runtimes without ML.NET
mloop detect <data> [--column <col>]   # One-shot TS-anomaly detection with control limits (no training)
mloop evaluate [exp-id] [test] [--name <model>]  # Evaluate on test data (the label comes from mloop.yaml)
mloop info <data>                      # Dataset profiling with encoding detection
mloop analyze profile <data>           # Column types, null %, cardinality, constant columns
mloop analyze correlation <data>       # High-correlation pairs and multicollinearity
mloop analyze importance <data> -l <col>  # Feature importance ranking (requires label)
mloop analyze outliers <data>          # Outlier count, rate, isolation-forest threshold
mloop analyze distribution <data>      # Skewness, kurtosis, normality tests
mloop analyze series <data> [-c <col>] # ACF/PACF with bands, ADF + KPSS stationarity tests, dominant period
                                       # add --json to any for structured, LLM-consumable output
mloop validate                         # Validate mloop.yaml configuration
mloop prep plan --set <type[:method]> [--columns ...] [--json]  # Declare prep step (policy only, no data change)
mloop prep run [options]               # Run preprocessing pipeline
mloop features select --drop/--keep <cols|patterns|@file> [--all-models] [--reset] [--json]   # Declare feature include/exclude (policy only)
mloop compare <exp1> <exp2>            # Compare experiment metrics
mloop compare --metrics-file <path> --json  # Provided-state: rank/select best from supplied metrics (no local .mloop/; distributed consumers)
mloop serve                            # Start REST API server
mloop docker                           # Generate Docker deployment files
mloop status [-v] [--json]             # Project status at a glance
mloop explain [exp-id] [--data <file>] # Which input columns the model relies on (permutation importance on a labeled file)
mloop threshold [exp-id] --precision <p> --data <file>   # Binary decision threshold for a target precision
mloop calibrate [exp-id] --data <file> [--method platt|isotonic|temperature]  # Probability calibration on labeled rows, no retraining
mloop drift [--rows N] [--slice-by <col>] [--json]  # Recent logged inputs vs the training data (PSI per column)
mloop trigger check                    # Evaluate the retraining triggers
mloop retrain [--name <model>] [--json] [--history]  # One turn of the retraining loop, then exit — the line a scheduler runs
mloop logs [--limit N] [--json]        # View prediction logs (`logs prune` drops those past the retention period)
mloop feedback add --prediction-id <id> --actual-value <value> [--source <source>]  # Record feedback on a prediction (`feedback list` and `feedback metrics` read it back)
mloop feedback add --from-file <table>                                          # ... or many at once: a table with a prediction id and an actual value per row
mloop sample create --from <file> [--rows N] [--strategy <strategy>]  # Sample a data file (CSV, TSV, JSON, Excel, Parquet), or the prediction logs with --name, into a dataset (`sample stats` summarizes)
mloop preprocess <input-file>          # Run the scripts in .mloop/scripts/preprocess/
mloop new hook <name> <type>           # Generate a hook script
mloop update                           # Self-update to latest version
```

### Advanced Data Handling

```bash
# Multi-file training - auto-merge same-schema CSVs
mloop train --data file1.csv file2.csv --label Target --task regression

# Auto-discovery merge from datasets/ folder
mloop train --auto-merge --label Target --task regression

# Handle Korean/Chinese encoded files (CP949, EUC-KR auto-converted)
mloop train korean_data.csv --label label --task regression
# Output: [Info] Converted CP949 → UTF-8

# Drop missing label values (default for classification)
mloop train data.csv --label label --task binary-classification --drop-missing-labels

# Machine-readable training: stdout becomes an NDJSON event stream
# (phase / trial / warning / result / error — one JSON object per line, flushed per event)
mloop train data.csv --label label --task binary-classification --time 60 --json
```

### Image Classification

Image classification reads a directory whose subfolders are class labels (folder name = label):

```bash
mloop init vision --task image-classification
cd vision

# Lay out images: datasets/images/<class>/<files>
#   datasets/images/OK/  img001.jpg ...
#   datasets/images/NG/  img101.jpg ...

mloop runtime install tf        # one-time TensorFlow CPU runtime (~182MB; Windows, Linux x64)
mloop train --task image-classification   # auto-detects datasets/images/
```

Supported extensions: `.jpg .jpeg .png .bmp .gif`. The trainer uses TensorFlow transfer learning,
so the `tf` runtime must be installed first. Training stops before it starts, and says what to change, when a class folder
holds no picture or only one class has pictures. After training, `mloop predict` classifies new images
and `mloop evaluate exp-001 datasets/images` reports multiclass accuracy over a labelled directory.

### Object Detection

Object detection reads a directory holding a COCO-format annotations file plus the referenced images:

```bash
mloop init detector --task object-detection
cd detector

# Edit datasets/coco/annotations.json (COCO format), with images alongside it:
#   datasets/coco/
#   ├── annotations.json   # images[], annotations[] (bbox=[x,y,w,h]), categories[]
#   ├── img001.jpg
#   └── img002.jpg ...

mloop runtime install torch     # one-time TorchSharp (libtorch CPU) runtime (Windows x64, Linux x64, macOS)
mloop train --task object-detection   # auto-detects datasets/coco/
```

The COCO `bbox` (`[x, y, width, height]`, absolute pixels) is converted to the `x0 y0 x1 y1` order
the AutoFormerV2 trainer expects. Conventional annotation file names — `annotations.json` and
`_annotations.coco.json` (Roboflow) — are auto-detected; `file_name` is resolved relative to the
annotations file. YOLO datasets (`images/` + `labels/*.txt`) are also auto-detected. The trainer
uses the `torch` runtime, which must be installed first. Training stops before it starts, naming each, when a COCO file
names a picture that is not there or a box that is empty or reaches outside its picture.

After training, predict reads pictures alone — a folder of them (no annotations needed), one image, or a dataset's
images — and evaluate reads a labelled dataset:

```bash
mloop predict photos/            # → predictions/<model>-detections-<ts>.json (label + score + box per image)
mloop predict photos/ --save-images out/    # also: a copy of each picture with its boxes drawn on it, in out/
mloop evaluate exp-001 datasets/yolo   # → mAP (map_50 / map_50_95)
```

`mloop serve` answers images sent to `POST /predict` by content with the same boxes
([contract](docs/PREDICT-RESPONSE.md#object-detection--boxes-per-image)).

### Image Anomaly

When there are plenty of normal pictures and few or no defective ones, `image-anomaly` learns what *normal* looks like
and scores how far a new picture is from it — and shows where. It needs no label. Pictures are read by an installed
image encoder, which runs on ONNX Runtime; each is installed once (see [`mloop embed`](docs/GUIDE.md)):

```bash
mloop runtime install onnxruntime      # one-time ONNX Runtime CPU
mloop encoder install dinov2-small     # one-time image encoder

mloop init line --task image-anomaly
cd line
# datasets/normal/   ← pictures of normal items (subfolders are fine)
mloop train datasets/normal --task image-anomaly                 # keeps the normal pictures' patch vectors as a bank
mloop predict photos/ --json                                      # per picture: score, 16 × 16 patch distances, crop
mloop predict photos/ --save-images out/                          # copies of the pictures with the heat map drawn on them
mloop evaluate exp-001 datasets/check                             # check/good/*.png vs check/<defect>/*.png → AUROC, defects missed
```

A picture's score is how far its strangest patch is from the nearest normal patch (cosine distance), so a small local
defect shows even when the picture as a whole looks normal; the 16 × 16 distances are a heat map over the part of the
picture the encoder reads (`crop`, in the picture's own pixels). A tenth of the normal pictures are held out of the bank
and scored against it, so the model records where *normal* ends (`baseline`). `--bank-size N` caps the bank at N patches
(a coreset: the patches that cover what the normal pictures showed, so a rare texture is not dropped) when a long list of pictures or a small server asks for it. `mloop serve` answers pictures sent to
`POST /predict` by content with the same scores.

**Full documentation**: [docs/GUIDE.md](docs/GUIDE.md)

## Project Structure

MLoop uses **Convention over Configuration** - intelligent defaults that work out of the box.

```
my-ml-project/
├── .mloop/           # Project marker (like .git)
├── mloop.yaml        # Project configuration
├── datasets/         # Training data → train.csv, predict.csv
├── models/
│   └── {model-name}/ # Per-model namespace (default, churn, revenue, etc.)
│       ├── staging/      # Experiments (exp-001, exp-002, ...)
│       └── production/   # Promoted model
└── predictions/      # Outputs (timestamped CSVs)
```

### Workflow Example

```bash
# Train multiple experiments
mloop train datasets/train.csv --label price --time 60   # exp-001
mloop train datasets/train.csv --label price --time 120  # exp-002 (clearly better on the same held-out rows: promoted)
mloop train datasets/train.csv --label price --time 180  # exp-003 (clearly better again: promoted)

# A file of labeled rows kept out of training judges every new model, also when the training data changes (mloop.yaml):
#   data:
#     test: datasets/test.csv

# Review experiments
mloop list

# Output:
# ┌─────────┬───────────┬─────────────┬──────────────┐
# │   ID    │  Status   │ Best Metric │    Stage     │
# ├─────────┼───────────┼─────────────┼──────────────┤
# │ exp-003 │ Completed │    0.9523   │ ★ Production │
# │ exp-002 │ Completed │    0.9401   │   Staging    │
# │ exp-001 │ Completed │    0.9278   │   Staging    │
# └─────────┴───────────┴─────────────┴──────────────┘

# Use production model
mloop predict  # Auto-uses exp-003
```

### Multi-Model Support

Manage multiple models within a single project - perfect for complex ML systems.

```bash
# Train different models for different targets
mloop train --name churn --label Churned --task binary-classification
mloop train --name revenue --label Revenue --task regression
mloop train --name ltv --label LifetimeValue --task regression

# Each model has independent experiments
mloop list --name churn     # Shows churn experiments only
mloop list --name revenue   # Shows revenue experiments only
mloop list                  # Shows all experiments across models

# Promote and predict per model
mloop promote exp-001 --name churn
mloop predict data.csv --name churn

# Serve multiple models via API
mloop serve
# All endpoints except /health require a JWT: mint one with `mloop token`
# (add --role admin for write endpoints) and send it as `Authorization: Bearer <token>`.
# A programmatic caller must issue/refresh the token itself — the server has no token endpoint.
export MLOOP_TOKEN=$(mloop token --quiet)
# POST /predict?name=churn   -H "Authorization: Bearer $MLOOP_TOKEN"
# POST /predict?name=revenue -H "Authorization: Bearer $MLOOP_TOKEN"
```

**Directory Structure with Multiple Models:**
```
models/
├── churn/
│   ├── staging/exp-001/
│   └── production/
├── revenue/
│   ├── staging/exp-001/
│   └── production/
└── default/
    └── staging/exp-001/
```

### Every command

The section above shows the ones a first project uses. This is the whole surface — `mloop <command>
--help` has the options for any of them.

| Command | What it does |
|---------|--------------|
| `init` | Initialize a new ML project with multi-model support |
| `train` | Train a model by searching ML.NET trainers in a time budget |
| `predict` | Make predictions with a trained model |
| `evaluate` | Evaluate model performance on test data |
| `promote` | Promote an experiment to production |
| `rollback` | Return production to the experiment it held before |
| `threshold` | Set a binary classifier's decision threshold for a precision; also shows or removes it |
| `calibrate` | Show, refit or remove a classifier's probability calibration — `train` fits one on the search's out-of-fold answers; refit it on labeled rows of your own without retraining |
| `explain` | Show which input columns a trained model relies on — the fall of its score when each column's values are shuffled among the rows of a labeled file |
| `export` | Export a model as ONNX with a manifest, for runtimes without ML.NET (`export onnx [--verify]`) |
| `list` | List all experiments |
| `compare` | Compare experiments side by side |
| `status` | Show project status at a glance |
| `info` | Display dataset profiling information |
| `analyze` | Read-only EDA aspects: profile, correlation, importance, outliers, distribution, series |
| `detect` | One-shot time-series anomaly detection, no training required |
| `preprocess` | Run your own C# preprocessing scripts in `.mloop/scripts/preprocess/` — for built-in steps without code, use `prep` |
| `prep` | Built-in data preparation (filling gaps, scaling, …) declared in `mloop.yaml`, with no code — for your own scripts, use `preprocess` |
| `features` | Feature selection policy, written to `mloop.yaml` |
| `validate` | Validate project configuration |
| `logs` | View prediction logs |
| `feedback` | Manage prediction feedback for model monitoring |
| `sample` | Sample data from CSV files or prediction logs |
| `trigger` | Evaluate retraining triggers for models |
| `retrain` | One turn of the retraining loop for a scheduler: learn from new labels, promote a clearly better model or go back to the previous one, record the turn |
| `drift` | Compare recent inputs and answers with the training data (PSI) |
| `serve` | Start the REST API server for model serving |
| `token` | Issue a JWT bearer token for the local serve API |
| `docker` | Generate Docker configuration for model deployment |
| `new` | Generate new project components (hooks) |
| `runtime` | Manage on-demand ML runtime downloads |
| `encoder` | Install a catalog encoder (`install dinov2-small`, `install dinov2-base`, `install siglip-base-224`, `install multilingual-minilm`), add your own, list or remove the encoders `embed` runs |
| `embed` | Embed images, or text in some fifty languages (`--text`), as vectors with a pretrained encoder |
| `update` | Check for and install CLI updates |

## Scripting MLoop

Every command that produces a result worth consuming programmatically accepts `--json`. Two rules
hold across all of them, so a script never has to special-case a command:

**stdout carries the answer, stderr carries everything else.** In `--json` mode, progress, tables and
diagnostics go to stderr; stdout receives exactly one document (or, for `mloop train --json`, one
newline-delimited JSON event per line). This holds at *every* exit, including the ones that fail:

```bash
mloop list --json > result.json          # a document, even when there are no experiments
mloop list --bogus --json > result.json  # Error: unrecognized option — stdout still gets {"error": "..."}, usage goes to stderr
```

An unrecognized option is reported as one, rather than being read as a value. Pass a value that
really does begin with two dashes after a bare `--`:

```bash
mloop promote --lastest        # Error: '--lastest' is not an option of 'promote'
mloop promote -- --lastest     # '--lastest' is the experiment id
```

**Exit codes.**

| Code | Meaning |
|------|---------|
| `0` | The command did what was asked. Also returned for a **reported skip** — `mloop evaluate` with no production model writes the reason to stderr, emits its usual document with nothing measured, and exits `0`, because having nothing to evaluate is an outcome rather than a failure. Detect it structurally: `experimentId` is `null`. |
| `1` | The command could not do what was asked: a rejected command line, a missing model or file, a failed validation, an unusable schema. `--json` consumers get the reason on stdout as `{"error": "..."}` unless the command emits a richer document that already describes the failure. |

`--help` and `--version` are answers, not failures: they print to stdout and exit `0`.

## Documentation

### Getting Started
- **[User Guide](docs/GUIDE.md)** - Complete usage guide with concurrent job management
- **[Using MLoop from AI agents](docs/AI-AGENTS.md)** - MCP (mloop-mcp), CLI `--json` and HTTP, and [what a program can rely on between versions](docs/AI-AGENTS.md#what-a-program-can-rely-on)
- **[Examples](examples/)** - Sample workflows
- **[A model below a judge you trust](https://github.com/iyulab/HoneAI#readme)** - HoneAI, on top of `mloop serve`: every decision says who gave it, and a model earns the right to decide
- **[Job Management Scripts](examples/scripts/)** - Sequential and parallel execution tools

### Project Philosophy
- **[Philosophy & Design](README.md#philosophy-excellent-mlops-with-minimum-cost)** - Core mission and design principles
- **[Constitution](docs/CONSTITUTION.md)** - Identity, scope, quality trade-offs, how changes are made, and where MLoop is not going

### Technical Documentation
- **[Architecture](docs/ARCHITECTURE.md)** - System design and technical decisions
- **[Prediction response contract](docs/PREDICT-RESPONSE.md)** - What `predict --json` and `POST /predict` return, field by field
- **[Embedding MLoop.Core](docs/EMBEDDING.md)** - In-process consumers: DL-weight pruning recipe & security floor
- **[Contributing](CONTRIBUTING.md)** - Contribution guidelines and development workflow
- **[Releasing](docs/RELEASING.md)** - Maintainer procedure: walk the new-user path on the built binary, run suites serially, confirm CI on the pushed commit, then publish
- **[Benchmarks](docs/BENCHMARKS.md)** - The models `mloop train` finds against FLAML and LightGBM on 39 public tables, the tables where they are worse included
- **[Technical report](https://doi.org/10.5281/zenodo.25606462)** - What became of 38 design changes to the trainer search: which were kept, which were rejected, and how the result compares with FLAML on 25 tables (PDF, data and code); as an article: [We changed the design 38 times, and counted the changes we threw away](https://research.iyulab.com/en/research/automl-search-audit/)

## Why MLoop?

With the ML.NET CLI discontinued, MLoop provides:

- ✅ **Active Development** - Modern tooling with latest ML.NET 6.0
- ✅ **Production Ready** - From prototyping to deployment
- ✅ **Git Friendly** - All state as files, no database
- ✅ **Extensible** - Hooks and custom metrics
- ✅ **Self-contained** - FilePrepper integration (no Python environment for preprocessing)

## Requirements

- The .NET 10 SDK (`dotnet tool install` needs it; the tool runs on .NET 10). ML.NET comes with the tool - there is nothing else to install for the tabular tasks.
- Time-series training on Linux also needs an OpenMP library and runs on x64 only (no arm64 build exists), and the deep-learning tasks download their runtime on demand where one exists for the platform (`mloop runtime install`; `mloop runtime list` shows which — there is none for Linux arm64) - see the comparison table at the top.

## License

MIT License - Built on [ML.NET](https://github.com/dotnet/machinelearning) by Microsoft.