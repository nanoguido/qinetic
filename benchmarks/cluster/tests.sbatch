#!/bin/bash
# Full test suite (fast + slow) on iffslurm, with the 25 slowest tests listed.
#   cd ~/magnon_qkt/qkt-magnons && sbatch benchmarks/cluster/tests.sbatch
# Tests run in parallel with pytest-xdist: QKT_TEST_WORKERS processes (default: all allocated cores), each with
# single-threaded BLAS so the node is not oversubscribed.  QKT_TEST_WORKERS=1 runs serially with threaded BLAS.
#SBATCH --job-name=qkt-tests
#SBATCH --partition=th1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=20G
#SBATCH --time=06:00:00
#SBATCH --output=benchmarks/cluster/logs/%x_%j.out

set -uo pipefail
export PYTHONPYCACHEPREFIX=/tmp/pyc_$USER
export PYTHONPATH=$PWD/src:${PYTHONPATH:-}
WORKERS=${QKT_TEST_WORKERS:-$SLURM_CPUS_PER_TASK}
if [ "$WORKERS" -gt 1 ]; then BLAS=1; else BLAS=$SLURM_CPUS_PER_TASK; fi
export OMP_NUM_THREADS=$BLAS OPENBLAS_NUM_THREADS=$BLAS MKL_NUM_THREADS=$BLAS
export MPLBACKEND=Agg
echo "tests on $(hostname), $(date), commit $(cat .commit 2>/dev/null)"
python3 -c "import pytest" 2>/dev/null || python3 -m pip install --user -q pytest
PAR=()
if [ "$WORKERS" -gt 1 ]; then
    python3 -c "import xdist" 2>/dev/null || python3 -m pip install --user -q pytest-xdist
    python3 -c "import xdist" 2>/dev/null && PAR=(-n "$WORKERS" --dist loadfile)
fi
echo "pytest workers: ${PAR[*]:-serial}, BLAS threads: $BLAS"
python3 -m pytest -q -p no:cacheprovider --durations=25 "${PAR[@]}" "$@"
echo "done $(date)"
