# Keeping a served model learning from CI

`mloop retrain` runs one turn of the retraining loop and exits: it reads the labeled answers that arrived since the last
turn, goes back to a former production model when that one is clearly better again, trains when production has become
worse, and promotes a model only when it is clearly better on rows kept out of its training. On the machine that serves
the model a cron line is all it takes (see the guide's section on `mloop retrain`). These two files run the same turn from
CI instead, for a project kept in a git repository. Both are examples to copy and change, not part of the tool.

| File | Runs | Does |
|------|------|------|
| [`retrain.yml`](retrain.yml) | GitHub Actions, daily or by hand | one `mloop retrain` turn on a checkout of the repository, then commits what the turn changed (`models/`, `.mloop/retrain/`) |
| [`sync-serving.sh`](sync-serving.sh) | cron, on the machine that serves the model | commits the prediction log and the feedback to the repository, and brings the models and the turns back — a new production model swapped in whole |

## Where things live

A turn needs the project's prediction log and feedback (written on the serving machine) and its models (written by the
turn). The repository carries both, and each side owns its own paths, so the two never have to merge:

| Path | Written by | Read by |
|------|-----------|---------|
| `.mloop/logs/`, `.mloop/feedback/` | the server (`POST /predict`, `mloop feedback add`) | the workflow |
| `models/<name>/` — production, staging, `promotion-history.json`, `retrain-turns.jsonl` | the workflow | the server, the next run |
| `.mloop/retrain/<name>/<turn>/` — the rows each turn trained and decided on | the workflow | the next run |
| `mloop.yaml`, `datasets/` | you | both |

Promote only through the workflow while it runs: a model promoted by hand on the serving machine is replaced by the
repository's at the next sync.

## Setting it up

1. **Track the model files.** A project made by `mloop init` keeps `model.zip` out of git (`.gitignore`). Track them with
   Git LFS instead:

   ```bash
   git lfs install
   git lfs track "models/**/*.zip"
   # and delete the two lines under "# Model binaries" in .gitignore
   git add .gitattributes .gitignore models
   ```

   (Without LFS, deleting the two lines is enough; every promoted model then grows the repository by its size.)

2. **Copy `retrain.yml`** to `.github/workflows/`. Set `MODEL` if the model is not `default`. The job needs permission to
   push to the branch it runs on.

3. **On the serving machine**, clone the repository beside the project folder the server runs in, and put
   `sync-serving.sh` into cron a little before and after the workflow's time:

   ```bash
   git clone <repository> /srv/churn-repo
   # crontab -e
   0 2,4 * * *  /srv/churn/sync-serving.sh /srv/churn /srv/churn-repo >> /srv/churn/.mloop/sync.log 2>&1
   ```

   The clone needs credentials that can push, and `rsync`, `jq` and Git LFS installed.

4. **Record the true values** of the answers as you learn them, on the serving machine, with a weight (1 when every answer
   is reviewed or the reviewed ones are picked at random):

   ```bash
   mloop feedback add --from-file reviewed.csv --id-column predictionId --actual-column actual --weight-column weight
   ```

## What a run does

- **Nothing new** — no labeled answer arrived since the last turn: the run succeeds and the record gains a line saying so
  (and whether the inputs moved meanwhile).
- **Kept** — production is not worse, or no trained model was clearly better: the run succeeds and production is as it was.
- **Promoted / rolled back** — the run commits the new production model with the record; the next `sync-serving.sh`
  swaps it in and the server answers with it from its next request, without a restart.
- **Failed** — a `mloop.yaml` that cannot be read, a training file missing with too few labeled answers to learn from
  alone, a training budget too small to finish one model: `mloop retrain` exits 1, its message says what to fix, the job
  fails (GitHub mails you), and production is as it was. The failed turn is committed to the record too.

What each turn read, trained, compared and decided is in `models/<name>/retrain-turns.jsonl`:

```bash
mloop retrain --history           # one line per turn
mloop retrain --history --json    # the whole record
mloop promote --history           # every change of production, each naming the turn that made it
```

## Try it without a hosted repository

A bare repository on disk stands in for the hosted one, and the job's steps run as written:

```bash
git init --bare --initial-branch=main /tmp/churn.git                 # git's default branch may be another; the workflow runs on main
cd my-project && git init --initial-branch=main && git remote add origin /tmp/churn.git   # the project, model files tracked (step 1)
git add -A && git commit -m "Project" && git push origin HEAD:main

git clone /tmp/churn.git /tmp/ci && cd /tmp/ci                      # what the workflow's checkout does
mloop retrain --json > turn.json; jq -r '"\(.outcome): \(.reason)"' turn.json
git add models .mloop/retrain && git commit -m "retrain" && git push origin HEAD:main
```
