#!/usr/bin/env bash
# One process per cell, four at a time on three threads each, each stopped at CAP seconds (printed as "cut").
# usage: sweep.sh "<classes...>" "<rows...>" "<text numeric>" ["<trainers>"]
CAP=${CAP:-40}
dll=$(dirname "$0")/bin/Release/net10.0/ClassCostProbe.dll
trainers=${4:-LbfgsMaximumEntropy SdcaMaximumEntropy LightGbm FastTreeOva FastForestOva SdcaLogisticRegressionOva LbfgsLogisticRegressionOva}
export CAP dll
for k in $1; do for n in $2; do for t in $3; do for m in $trainers; do echo "$m $k $n $t"; done; done; done; done |
  xargs -P 4 -L 1 bash -c 'timeout "$CAP" dotnet "$dll" "$0" "$1" "$2" "$3" 3 || echo "$0 $1 $2 $3 cut at ${CAP}s"'
