#!/usr/bin/env bash
# Runs the folder scripts/publish-self-contained.sh made as a machine without .NET would: project scripts compile, a model is trained,
# and `mloop serve` starts the server in the folder and answers a prediction.
#   scripts/release-self-contained-check.sh [--container] <folder>
# --container: inside an image that has the system libraries .NET needs and no .NET, with no network (Linux x64).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [ "${1:-}" = --container ]; then
  folder="$(cd "$2" && pwd)"
  exec docker run --rm --network none -v "$folder:/opt/mloop:ro" -v "$here:/check:ro" \
    mcr.microsoft.com/dotnet/runtime-deps:10.0 /check/release-self-contained-check.sh /opt/mloop
fi
folder="$(cd "$1" && pwd)"
work="$(mktemp -d)"
server=
trap '[ -z "$server" ] || kill "$server" 2>/dev/null || true; rm -rf "$work"' EXIT
# Nothing of an installed .NET: not its command, not its folder, not a home that has one.
export PATH=/usr/bin:/bin HOME="$work" DOTNET_ROOT="$work/none"
if command -v dotnet > /dev/null; then echo "There is a dotnet on this machine's PATH ($(command -v dotnet)): use --container"; exit 1; fi

"$here/release-binary-scripts-check.sh" "$folder/mloop"

cd "$work"
"$folder/mloop" init p -t regression -l y > /dev/null
cd p
echo 'a,b,y' > datasets/train.csv
for i in $(seq 1 200); do echo "$i,$((i * 7 % 13)),$((i * 3 + 5))" >> datasets/train.csv; done
"$folder/mloop" train datasets/train.csv --label y --time 60 --max-trials 2 > train.log 2>&1 || { cat train.log; exit 1; }

port="${MLOOP_CHECK_PORT:-5987}"
# --detach returns when the server answers /health, and fails when it does not.
"$folder/mloop" serve --detach --port "$port" > serve.log 2>&1 || { cat serve.log .mloop/temp/serve-*.log; exit 1; }
server="$(sed -n 's/.*PID: \([0-9]*\).*/\1/p' serve.log)"
token="$("$folder/mloop" token -q)"
body='[{"a":100,"b":3}]'
exec 3<> "/dev/tcp/127.0.0.1/$port" || exec 3<> "/dev/tcp/localhost/$port"
printf 'POST /predict HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nAuthorization: Bearer %s\r\nContent-Type: application/json\r\nContent-Length: %s\r\n\r\n%s' "$token" "${#body}" "$body" >&3
answer="$(cat <&3)"
grep -q '"score"' <<< "$answer" || { echo "The server did not answer the prediction:"; echo "$answer"; exit 1; }
echo "$(basename "$folder") trains and serves without .NET on the machine."
