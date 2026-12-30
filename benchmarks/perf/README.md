# Timing suite

One representative calculation per heavy engine (`cases.py`), each over 8 temperatures, timed in four ways:

| column | how |
|---|---|
| 1 core | one process, `QKT_WORKERS=1`, BLAS 1 thread |
| BLAS x12 | one process, BLAS on the 12 cores (what the cluster scripts did before `qinetic.parallel`) |
| 12 workers | `QKT_WORKERS=12`, BLAS 1 thread per worker (`qinetic.parallel.pmap`) |
| 4 nodes | Slurm array of 4 tasks (12 workers each), 2 temperatures per node; the slowest task |

Every way must give the numbers of the 1-core run (last column of the table, relative to the largest number).

```bash
benchmarks/perf/submit.sh <tag> th1          # login node: submits one node, then the array (%4), then the table
cat results/perf/<tag>/table.md
python3 benchmarks/perf/report.py results/perf/<tag> --before results/perf/<baseline>
```

Sizes are in `cases.SIZE` (k grids, about 5-25 s per temperature on one core); `--scale 1.5` enlarges every grid.
Times exclude the Python start-up and imports; the setup (model, states, triples) counts once per process, so the
4-node column pays it on every node.
