#!/bin/bash
# Timing suite (benchmarks/perf): one node runs the cases with 1 core, BLAS x12 and 12 workers in turn; an array
# task runs one part of the points ("4 nodes").  Use submit.sh, or by hand from the repository root:
#   sbatch benchmarks/perf/perf.sbatch --modes serial,blas,workers --out results/perf/<tag>
#   sbatch --array=0-3%4 benchmarks/perf/perf.sbatch --modes part --parts 4 --out results/perf/<tag>
#SBATCH --job-name=qkt-perf
#SBATCH --partition=th1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=20G
#SBATCH --time=06:00:00
#SBATCH --output=benchmarks/cluster/logs/%x_%A_%a.out

set -uo pipefail
export PYTHONPYCACHEPREFIX=/tmp/pyc_$USER          # bytecode on node-local disk
export PYTHONPATH=$PWD/src:${PYTHONPATH:-}
export MPLBACKEND=Agg
echo "perf on $(hostname), $(date), job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-}"
PART=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then PART=(--part "$SLURM_ARRAY_TASK_ID"); fi
python3 -u benchmarks/perf/run.py "${PART[@]}" "$@"
echo "done $(date)"
