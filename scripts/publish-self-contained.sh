#!/usr/bin/env bash
# Publishes mloop as a folder that needs no .NET on the machine: the program, the server `mloop serve` starts, and the runtime of both.
#   scripts/publish-self-contained.sh <rid: win-x64 | linux-x64 | osx-x64> <folder>
set -euo pipefail
cd "$(dirname "$0")/.."
rid="$1"; out="$2"
[ -e "$out" ] && { echo "$out is there already"; exit 1; }
# The server second: ASP.NET Core brings newer copies of a few libraries both use, and the program runs on those too.
dotnet publish tools/MLoop.CLI/MLoop.CLI.csproj -c Release -r "$rid" --self-contained -p:DebugType=none -o "$out" --nologo -v q
dotnet publish tools/MLoop.API/MLoop.API.csproj -c Release -r "$rid" --self-contained -p:DebugType=none -o "$out" --nologo -v q
find "$out" -maxdepth 1 -name 'MLoop*.xml' -delete
