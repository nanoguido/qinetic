#!/bin/bash
# Submit the whole timing suite of the current tree (run from the repository root on the login node; it only submits):
#   benchmarks/perf/submit.sh <tag> [partition] [extra run.py arguments, e.g. --scale 1.5]
# one node (1 core, BLAS x12, 12 workers), then the 4-node array (%4), then the table (results/perf/<tag>/table.md).
# The jobs run one after the other (afterany), so at most 4 nodes are used at a time.
set -euo pipefail
TAG=${1:?tag}; PART=${2:-th1}; shift $(( $# >= 2 ? 2 : 1 ))
OUT=results/perf/$TAG
mkdir -p benchmarks/cluster/logs "$OUT"
J1=$(sbatch --parsable -p "$PART" benchmarks/perf/perf.sbatch --modes serial,blas,workers --out "$OUT" "$@")
J2=$(sbatch --parsable -p "$PART" --dependency=afterany:$J1 --array=0-3%4 benchmarks/perf/perf.sbatch \
     --modes part --parts 4 --out "$OUT" "$@")
J3=$(sbatch --parsable -p "$PART" --dependency=afterany:$J2 --cpus-per-task=1 --mem=2G --time=00:10:00 \
     --job-name=qkt-perf-table --wrap "python3 benchmarks/perf/report.py $OUT -o $OUT/table.md" \
     --output=benchmarks/cluster/logs/%x_%j.out)
echo "submitted: one node $J1, array $J2 (4 nodes), table $J3 -> $OUT/table.md"
