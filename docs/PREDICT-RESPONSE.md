# Prediction response contract

What `mloop predict --json` and `POST /predict` return, field by field.

Both come from the same code path, so a row means the same thing in either. They differ only in the
envelope around the rows.

## Envelope

`mloop predict --json` writes one JSON object to stdout:

```json
{
  "model": "default",
  "experimentId": "exp-001",
  "modelSha256": "9c1e…",
  "task": "multiclass-classification",
  "count": 3,
  "predictions": [ /* rows */ ],
  "warnings": ["…"]
}
```

`experimentId` names the model that answered — production's experiment by default, the one you asked
for with `--experiment <exp-id>` (a shadow prediction: a staging candidate answers, production stays
where it is), and absent for a `--model <path>` file outside the project's experiments. Comparing a
candidate with production is two calls on the same file, keyed by it. `modelSha256` is the answering model file's
SHA-256 (an image-anomaly model's patch bank, the file that answers): an experiment id is unique only inside one project's models folder, so a caller that records answers from
several projects or machines keys them by the content, as it keys an encoder's answers by its `sha256`.

`POST /predict` returns the same rows with more about where they came from:

```json
{
  "modelName": "default",
  "experimentId": "exp-001",
  "modelSha256": "9c1e…",
  "predictedAt": "2026-09-09T04:15:22.1147Z",
  "task": "multiclass-classification",
  "count": 3,
  "predictions": [ /* rows */ ],
  "warnings": ["…"]
}
```

One difference worth knowing before you write a parser: the model's name is `model` on the CLI and
`modelName` over HTTP, and only the HTTP response carries `predictedAt`. A shadow prediction over
HTTP is `POST /predict?name=<model>&experiment=<exp-id>` — `404` when the experiment does not exist
or has no trained model.

**`inputContractUnchecked`** (both surfaces) is there when the input contract could not be checked: the request named
one (`--input-contract`, `?inputContract=`) and the answering experiment was trained without one (`requested` only),
or the experiment has one and the request named none (`trained` only). `warnings` says the same in a sentence. It is
absent when both name the same contract, or neither names one; when they name different ones the request is refused
(below). The contract is the caller's name for how the rows were prepared — see the guide's *Input contract*.

🔴 **A field without a value is absent — on both surfaces, in the envelope and in every row.** The
same multiclass row is `{"predictedLabel":"cat","probabilities":{…},"confidence":0.5}` whichever way
you asked; `warnings` is there only when there is something to warn about. Read a field as "has a
value" or "does not", never as "the key is there". (Before 0.32.0 the server wrote such fields as
`null`; a consumer that also has to read those responses should treat `null` as absent.)

`count` is `predictions.length`. It is there so a consumer can check a truncated read.

## Rows

A row carries values only for the fields its task produces — so which fields a row *has* is
information about the task. A field without a value is absent, never zero and never `null`.

| Field | Type | Carries a value for |
|---|---|---|
| `predictionId` | string (16 hex characters) | `POST /predict` rows that were logged — the id `POST /feedback` takes to record the actual value. Absent from `mloop predict --json` (find a CLI prediction's id with `mloop logs`) and from a served row the server could not log, which then carries a warning |
| `series`, `date` | string | forecasts of many series (`panel-forecasting`) — the series (its naming columns joined by `\|`) and the date the row is for, `yyyy-MM-dd` with the time when the dates carry one. The rows sent are the history; a row is answered for each series and date ahead, never logged |
| `predictedLabel` | string | classification (binary, multiclass, text, image); NER (one tag per word); question answering (the best answer) |
| `probabilities` | object: class name → number | classification |
| `score` | number | binary classification (P of the positive class), regression, forecasting (one series or many), ranking, recommendation |
| `scoreLowerBound`, `scoreUpperBound` | number | regression and forecasts of many series, when the model carries a conformal band; forecasting (below) |
| `intervalConfidence` | number | with the band above |
| `clusterId` | integer, from 0 | clustering — the index into `distances` of the nearest centroid, as `mloop predict`'s `PredictedLabel` and `Score.<i>` columns number them |
| `distances` | number[] | clustering — the distance to each centroid, in the order of `clusterId` |
| `isAnomaly` | boolean | anomaly detection, time-series anomaly |
| `anomalyScore` | number | anomaly detection, time-series anomaly |
| `confidence` | number in [0,1] | wherever the task has a usable uncertainty signal |

### `probabilities` — keyed by class name

The keys are **the classes the model was trained on**, not positions:

```json
{"predictedLabel": "bird", "probabilities": {"dog": 0.248, "bird": 0.504, "cat": 0.248}, "confidence": 0.504}
```

Two guarantees follow from that, and they are the reason to read this field rather than reconstruct
it:

- **A row's `predictedLabel` is always one of its own `probabilities` keys** — and it is the key with
  the largest value. You can join the two without knowing anything else about the model.
- **A label written as class ids behaves identically.** Training on `0`/`1`/`2` gives
  `{"predictedLabel": "0", "probabilities": {"2": …, "0": …, "1": …}}` — the ids are the class names,
  written as the training data wrote them: a label of `1.0`/`2.0` answers `1.0`, not `1`. Two spellings
  of one number are one class, named by the one the data uses most.

Key **order** is the trainer's, not sorted, and carries no meaning. Do not index into the object.

**Fewer classes on request.** `POST /predict?topClasses=<n>` and `mloop predict --json --top-classes <n>` keep only each row's
`n` most probable classes, the predicted label always among them (a tie at the cut keeps it); `0` leaves `probabilities` out,
and `predictedLabel` and `confidence` stay. The classes kept carry their own probabilities, so they no longer sum to 1. A model
of a few hundred classes answers each row with about 10 KB of probabilities otherwise. A model without class probabilities
refuses the option (`400`, exit 1), as does anything but a whole number from 0. The log keeps the full answer.

Binary classification returns both classes even though the model computes one number, so
`max(probabilities)` is a correct confidence for a negative prediction too — a confident `NG`
(P(`OK`) ≈ 0.02) reads as 0.98, not 0.02.

**If the names are unavailable, the keys stay positional.** A model whose scored output does not
record its class names — or records names that do not cover its classes exactly and distinctly — is
keyed `class_0`, `class_1`, … instead, which is what every multiclass model returned before naming
was introduced. A consumer that must handle both can test one key: if it matches `^class_\d+$` the
names were unavailable and the position is all there is.

This is a compatibility path, not something you should expect to meet: every tabular multiclass model
this version trains maps its label through a key conversion, and that conversion is what leaves the
names behind — measured on both a word-valued label and an id-valued one. The deep-learning
classification paths (image, text) key their labels the same way, but their scored output has not
been measured here.

A model whose scores contain `NaN` or an infinity omits `probabilities` for that row entirely rather
than reporting a distribution that is not one.

### `confidence` — one number, comparable across tasks

`confidence` is MLoop's normalized per-row uncertainty in `[0,1]`, so a consumer does not re-derive
one per task family:

- classification → the winning class probability
- anomaly detection → distance from the 0.5 decision boundary
- regression → how narrow this row's conformal band is against the model's typical error

It is absent when the model exposes no usable signal — including for **time-series** anomaly, whose
raw detector score is not a probability with a 0.5 boundary, so mapping it would fabricate a number.

Do not confuse it with `intervalConfidence`, which is the band's **coverage level** (0.90 = "90% of
rows fall inside"), a property of the model rather than of the row.

### Image classification — which picture a row is

Each row of an image classifier names its picture: `mloop predict --json` by `imagePath`, `POST /predict` by `imageSha256`, the SHA-256 of
the picture sent. Rows come in the order of the pictures.

### Regression bands

`score` is the prediction; `scoreLowerBound`/`scoreUpperBound` bracket it at the `intervalConfidence`
coverage level. The width is not always constant — a model trained with a residual model widens the
band on rows it expects to get wrong, which is what makes band width usable as a per-row escalate
signal.

Both bounds are absent for a model trained before conformal bands, or for any non-regression task.

### Forecast bands

A forecasting model's `scoreLowerBound`/`scoreUpperBound` start from ML.NET's singular spectrum analysis, which sets the
band from the spread of the model's own fit at the requested level (`intervalConfidence`, 0.95). That spread is smaller
than the model's error on points it has not seen — on generated series a band asked for at 0.95 held about 0.78 of the
points that followed it (0.88 for a constant level, a season and a straight line; 0.49 for a random walk) — so training
also measures how wide the band has to be. The same recipe is fitted again on the points before each of several earlier
origins, each fit forecasts what followed, and the distance every point missed by, in half-widths of the native band, gives
a factor (the conformal quantile at 0.95) that is kept as `forecast-band.json` beside the model. The forecast is replayed
with the band scaled about it by that factor; the forecast itself is unchanged.

On generated series the scaled bands held 0.96 of the points that followed (48 series of 1,000 points, 100 points ahead)
and 0.98 (32 series of 10,000 and 100,000 points, wider than needed because the fits behind the factor read the last ten
windows, not the whole series). Read `intervalConfidence` as a target the band is fitted to, not a guarantee: the factor
is one number for the whole horizon, so a series whose error grows faster or slower with the step than the native band
shape says is covered on average and not at every step, and a series whose behaviour changes after its end is covered by
nothing. Over 180 generated series that have a level, a season or a trend, forecast 10 points ahead, the bands held 0.97 of the
points that followed (0.96 to 0.98 at lengths of 500, 2,000 and 5,000); a random walk, whose future is as wide as the walk,
held 0.87 to 0.92, and any one such series can miss entirely. A larger run on generated random walks of 2,000 points
held, on average, 0.94 of the points 10 ahead (1,448 series) and 0.89 of the points 100 ahead (1,460 series), where the band
states 0.95; the share differs widely from one series to another (standard deviation 0.19 and 0.23). A model trained before this, and a model whose series was too short to score twenty forecasts, keep the native
band — the one that holds less than it says; retrain to have the calibrated one. The bands of a regression model (above)
are calibrated on held-out rows.

### Object detection — boxes per image

An object-detection model answers each image with the objects it found, so its rows are images, not table rows.
`POST /predict` takes the images by their contents — `{"images": ["<base64>", …]}` or a multipart form, up to 64 per
request, as `POST /embed` takes them; rows sent to it are a `400`. Each prediction is one image, in the order sent:

```json
{
  "imageSha256": "4f2b0a41…",
  "detections": [
    { "label": "red", "score": 0.887, "x0": 72.5, "y0": 108.0, "x1": 105.8, "y1": 142.2 }
  ],
  "predictionId": "53b147ab28e14713"
}
```

A box is in the image's pixels: `x0 y0` its top-left corner, `x1 y1` its bottom-right. `score` is the detector's
confidence in that object; an image with nothing found has an empty `detections`. Only boxes with a score of at least
0.5 are listed unless the request says otherwise: `?scoreThreshold=0.3` or a `scoreThreshold` field beside `images` (in the JSON body or the multipart form) (above 0,
at most 1; the query wins; anything else is a `400`). A detector trained since this was added keeps every box down to 0.05,
so a lower threshold shows the boxes a not-yet-confident one finds (there are many of them, so start at 0.3); a model
trained before keeps only boxes of 0.5 and over, and a lower threshold shows no more of it. The image is named by its SHA-256
— the server never sees a path — and is logged under it, with the detections as the answer and the highest score as
the confidence. `mloop predict <images>` writes the same detections to a file (`ImagePath` in place of the hash).

## Errors

`mloop predict --json` exits non-zero and writes one document to stdout — `{"error": "…"}` — with
the same reason rendered for a person on stderr. A schema mismatch reads
`{"error": "Schema validation failed. Missing required columns: …"}`. Check the exit code first, then
parse: a zero exit carries the envelope above, a non-zero exit carries the error document, and stdout
is never empty in either case.

`POST /predict` returns `400` for a caller error (for example, input rows sharing no column with the
trained schema, a row that carries none of the model's columns even when other rows do, or a row with no text for a text model — text classification, sentence similarity, NER and
question answering read their text columns and nothing else, so such a row is refused, naming the rows and the
column, where another model reads a missing column as missing and says so in `warnings`; also a request with no body, or JSON
that is not a row or an array of rows, and a recommendation model asked only about users or items it was not trained on), `404` for a model or experiment that does not exist, `409` for a production model refused because it changed or for rows named under another input contract than the answering experiment's (`error` names both), and `500` for a
failure of the server. `mloop predict` refuses the same rows with exit code 1, with and without `--json`.

Every error body has the reason in `error`. Some are problem documents, which also have `title`, `status` and `detail`
(the same text); read `error` and the HTTP status.

One failure is deliberately *not* silent in either: if every row's defining output comes back null or
non-finite — a model scored for a different task than declared, or a degenerate model — the request
fails rather than returning rows of nulls that look like "nothing to report". When the rows themselves explain it — a user or item
the recommendation model was not trained on, a number beyond a float's range — the refusal is a `400` that names the rows and
the cause. A row without an answer beside answered rows is `{}`; for such a row of a recommendation model, `warnings` names it.
