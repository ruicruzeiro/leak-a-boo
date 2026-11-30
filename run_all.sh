#!/usr/bin/env bash
# Runs every experiment of the paper. Usage: ./run_all.sh [config.yaml]
set -euo pipefail
CFG=${1:-config/default.yaml}
L="python -m leakaboo --config $CFG"

$L prepare
$L figure
$L generate
$L splits
$L generate --all-scenarios

for split in node campaign; do
  for K in 1 3 5 7; do
    $L baselines --K $K --split $split
    $L train --model gnn --K $K --split $split
    $L train --model mlp --K $K --split $split
  done
  $L robustness --split $split
done

$L report
