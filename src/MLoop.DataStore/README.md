# MLoop.DataStore

Prediction logging, feedback collection, and data sampling for MLOps.

## Features

- **Prediction Logging**: JSONL-based prediction history
- **Feedback Collection**: Ground truth recording for model monitoring
- **Data Sampling**: Create retraining datasets from predictions + feedback
- **Metrics Calculation**: Accuracy metrics from feedback data

## Use

This library is not published as a package. MLoop's public surfaces are process boundaries — the `mloop` CLI, its HTTP server and the MCP bridge — and what this library does is reached through them:

| What | CLI | HTTP (`mloop serve`) |
|---|---|---|
| Prediction logging | `mloop predict --log` · `mloop logs` · `mloop logs prune` | `POST /predict` (logs each row unless `Serve:LogPredictions` is `false`) · `GET /logs` |
| Feedback | `mloop feedback add` (one prediction, or a table with `--from-file`) · `feedback list` · `feedback metrics` | `POST /feedback` · `GET /feedback` |
| Retraining samples | `mloop sample create --name <model>` · `sample stats` | `POST /samples` |

See the [User Guide](../../docs/GUIDE.md) for each command.

## Requirements

- .NET 10.0+
- MLoop.Core

## License

MIT License
