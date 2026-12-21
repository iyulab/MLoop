#!/usr/bin/env bash
# Run on the machine that serves the model, from cron, before and after the retraining workflow's time:
#
#   0 2,4 * * *  /srv/churn/sync-serving.sh /srv/churn /srv/churn-repo >> /srv/churn/.mloop/sync.log 2>&1
#
# $1 is the project folder `mloop serve` runs in; $2 a clone of the repository that holds the project (made once with
# `git clone <repository> /srv/churn-repo`). The two folders own different files, so the sync never merges:
#   - the serving folder owns what the server writes: the prediction log and the feedback (.mloop/logs, .mloop/feedback);
#   - the repository owns what the workflow writes: the models and the turns (models/, .mloop/retrain/).
# A production model that changed is put in place the way mloop promotes one — written whole beside the slot in use, then
# swapped in by two renames — so the server, which reloads when the slot changes, never reads half of it.
set -euo pipefail
serving=$(cd "$1" && pwd)
repo=$(cd "$2" && pwd)

git -C "$repo" pull -q --ff-only

# 1. Logs and feedback up.
for part in logs feedback; do
  [ -d "$serving/.mloop/$part" ] || continue
  mkdir -p "$repo/.mloop/$part"
  rsync -a "$serving/.mloop/$part/" "$repo/.mloop/$part/"
done
git -C "$repo" add .mloop/logs .mloop/feedback 2>/dev/null || true
if ! git -C "$repo" diff --cached --quiet; then
  git -C "$repo" commit -q -m "Prediction log and feedback from the serving machine"
  git -C "$repo" push -q || { git -C "$repo" pull -q --rebase && git -C "$repo" push -q; }
fi

# 2. Models and turns down.
rsync -a "$repo/.mloop/retrain/" "$serving/.mloop/retrain/" 2>/dev/null || true
for model in "$repo"/models/*/; do
  name=$(basename "$model")
  target="$serving/models/$name"
  mkdir -p "$target"
  rsync -a --exclude production --exclude 'production.*' "$model" "$target/"
  [ -f "$model/production/metadata.json" ] || continue
  if ! cmp -s "$model/production/metadata.json" "$target/production/metadata.json" 2>/dev/null; then
    rm -rf "$target/production.incoming"
    cp -R "$model/production" "$target/production.incoming"
    [ -d "$target/production" ] && mv "$target/production" "$target/production.retired"
    mv "$target/production.incoming" "$target/production"
    rm -rf "$target/production.retired"
    echo "$name: production is now $(jq -r .experimentId "$target/production/metadata.json")"
  fi
done
