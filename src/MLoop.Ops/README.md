# MLoop.Ops

MLOps automation for model comparison, retraining triggers, and promotion.

## Features

- **Model Comparison**: Compare experiments by metrics
- **Time-Based Triggers**: Retraining based on time elapsed
- **Feedback-Based Triggers**: Retraining based on accuracy drop, feedback volume, prediction-interval coverage or a rise in error over the held-out error
- **Drift reading**: Recent logged inputs and answers against the production model's training profile
- **Rollback target**: What production goes back to

## Use

This library is not published as a package. MLoop's public surfaces are process boundaries — the `mloop` CLI, its HTTP server and the MCP bridge — and what this library does is reached through them:

| What | CLI | HTTP (`mloop serve`) |
|---|---|---|
| Comparing experiments | `mloop compare <exp1> <exp2>` · `mloop compare --metrics-file <path> --json` | `GET /compare` |
| Retraining conditions (`accuracy_threshold`, `feedback_count`, `interval_coverage`, `error_rise`, `input_drift`, scheduled retraining) | `mloop trigger check` | `GET /trigger` |
| Drift | `mloop drift` | `GET /drift` |
| Rollback | `mloop rollback` | `POST /rollback` |

See the [User Guide](../../docs/GUIDE.md) for each command.

## Requirements

- .NET 10.0+
- MLoop.Core
- MLoop.DataStore

## License

MIT License
