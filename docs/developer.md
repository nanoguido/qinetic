# For developers

## Code layout

```
src/qinetic/
  inputs/      config.py          read and validate the TOML file, build the model
  models/      model.py           QuadraticModel and Species: the contract every builder returns
               lattice.py         lattices, presets, neighbour shells
               spins/             collinear.py (reduced basis), noncollinear.py (BdG, ground states)
  engines/     kinetic.py         the quantum kinetic equation on a k grid (QKTGrid)
               statistics.py      Bose and Fermi occupations
               diagonalize.py     para-unitary (Colpa) and unitary diagonalization
               collisions.py      relaxation rates, tau(eps), Kubo-Mori weights
               optics.py          absorption, photocurrents
               responses.py       linear and second-order coefficients, magnetization
  geometries/  realspace.py       ribbons, tori, flakes (Flake, RelaxedFlake)
               heater.py          local heating of finite pieces, collisions, heat balance
  analysis/    tools.py           decompositions, edges, harmonics, continuum heater, units
               literature.py      formulas of other works
  symmetry/    group.py           magnetic and spin point groups of a model
               neumann.py         allowed tensor components per power of tau
  exporters/   tables.py          JSON and CSV
               figures.py         figures (png, pdf)
  cli/         main.py            qkt check | bands | run | symmetry (parse and dispatch)
               runners.py         one function per calculation table of the input file
```

Dependencies go one way: `inputs -> models -> engines -> geometries / analysis -> exporters`, and the command line
only orchestrates. The engines see only the `QuadraticModel` and its `Species` (statistics, metric, charges), so a
new kind of particle needs only a new builder. The flat module names of earlier versions (`qinetic.engine`,
`qinetic.realspace`, `qinetic.config`, ...) still work. In Jupyter, `import qinetic` and display a model to see its
summary; the library leaves the matplotlib backend alone (inline figures).

## Tests

```bash
pip install -e ".[test]"
pytest                    # fast set (default; slow tests are deselected): includes every tutorial in quick mode
pytest -m slow            # paper-level runs only (hours on one node; optional)
pytest -m "slow or not slow"   # everything
```

On the cluster (`sbatch` only, never the login node):

```bash
sbatch benchmarks/cluster/tests.sbatch                     # fast suite, 12 xdist workers (--dist loadgroup), ~10 min
sbatch benchmarks/cluster/tests.sbatch -m slow -k "test_tutorial_paper and 36_"   # one tutorial at paper level
```

### Tutorials: quick mode and full mode

Every tutorial script (`tutorials/NN_*/check.py` and its `check_*.py` sections) runs in two modes:

* **quick mode = regression in CI.** `QKT_QUICK=1`: the same code paths on coarse grids. `tutorials/NN_*/quick.toml`
  (merged into `input.toml`) shrinks the tables of `qkt run`; `pick(full, quick)` from `tutorials/checks.py` shrinks
  the sizes chosen in the scripts (k and q grids, frequencies, temperatures, time steps, iterations, samples). Coarse
  grids do not reproduce the papers, so `Report` compares every row with the value stored by the same quick run in
  `tutorials/NN_*/golden_quick.json` (rtol 1e-8; values that vanish on the scale of the publication value); the
  publication column is printed for information. Reference figures are not rewritten. Seconds per tutorial:
  `tests/test_tutorials.py::test_tutorial_quick` runs one test per script in the default suite.
* **full mode = paper-level, optional.** The default when a script is run by hand; every row is compared with the
  publication. Minutes to an hour per tutorial: run it when you want the fine results
  (`pytest -m slow -k test_tutorial_paper`, or `qkt run` + `python check.py` as in each README).

```bash
QKT_QUICK=1 python tutorials/36_magnon_viscosity/check.py <results folder>   # one script in quick mode
python tools/update_golden.py 36 38          # intended change: rewrite the golden values (on the cluster)
python tools/update_golden.py --check        # compare only, nothing written
git diff tutorials/*/golden_quick.json       # what moved
```

Run `tools/update_golden.py` where the tests run (it uses single-threaded BLAS and `QKT_WORKERS=1`, as the test
suite) and say in the commit message why the numbers moved. A new tutorial needs a `golden_quick.json` (and a
`quick.toml` when its input file has large tables); `test_every_tutorial_is_complete` checks it. A row that is not
reproducible by construction (a wall-clock timing) takes `golden=False`.

`tests/regression/golden.json` holds reference numbers of eight small models (bands, linear, second-order and light
responses); `tests/test_regression.py` fails on any numerical change. If a change is intended, regenerate them with
`python tests/regression/golden.py` and say why in the commit message.

## Several cores and several nodes

Three layers, none of them needs MPI, and none changes a number (every test compares with the serial result, rtol
1e-12):

* **cores** (`qinetic.parallel`): `pmap(func, items)` runs independent items (k points, rows, temperatures) in worker
  processes with single-threaded BLAS; `workers()` reads `QKT_WORKERS`, else `SLURM_CPUS_PER_TASK`, else 1 (a laptop
  runs serially).
* **nodes** (`qinetic.scan`, `qkt run --split N`): the run is cut into independent units, Slurm array tasks compute
  them on separate nodes and an assembly job joins them into the usual files.
* **results cache** (`qinetic.cache`): every unit is stored under `results/cache/<hash>/`, the hash of the normalized
  input, the unit's parameters and the code (version, commit, fingerprint of the sources). Writes are atomic
  (temporary folder, `done` marker, one `rename`), so concurrent array tasks are safe; `qkt cache ls`,
  `qkt cache clear [--older-than DAYS]`.

### Example: a temperature scan over four nodes

```toml
[calculation]
temperatures = { start = 0.2, stop = 2.0, num = 24 }

[bulk]
N = 200
orders = [1, 2]

[parallel]                 # optional: the same as the command-line flags
partition = "th1"
time = "02:00:00"
```

```bash
qkt run afm.toml --split 4 --dry-run      # print the two batch scripts and the sbatch commands
qkt run afm.toml --split 4                # submit: array 0-3%4 (6 temperatures per node) + assembly (afterok)
squeue -u $USER                           # qkt-afm (array) and qkt-afm-asm (waits for the array)
qkt run afm.toml --split 4 --resume       # after a failure or a timeout: only the parts with missing temperatures
qkt run afm.toml --split 4 --local        # the same parts here, one after the other (identical files)
```

The submitting command only writes `results/afm/slurm/{part,assemble}.sbatch` and submits them; it computes nothing
(safe on the login node). Every task exports `PYTHONPYCACHEPREFIX=/tmp/pyc_$USER`, `QKT_WORKERS=$SLURM_CPUS_PER_TASK`
and one BLAS thread per worker. Logs: `results/afm/slurm/logs/`. The assembly writes `bulk.json`, `bulk_*.csv` and
the figures with the same writers as a plain run; tables whose temperatures are coupled ([viscosity], [bec],
[josephson], ...) and virtual experiments are computed by the assembly job itself.

Temperatures are split for [bulk], [torus], [ribbon], [flake], [heater], [light] and [ac]. A scan of any other input
parameter is a `[scan]` table; every value is a full run:

```toml
[scan]
parameter = "field.Bz"                     # dotted path, list indices allowed: "interaction.1.D"
values = { start = 0.0, stop = 0.3, num = 12 }
```

`qkt run afm.toml --split 4` then writes `scan/<NNN>_field.Bz=<value>/` (the files of each point), `scan.json` and
`scan_<file>.csv` (every table with the field as the first column). Without `--split` the points run here in turn.

### Row blocks of a heavy matrix (scripts)

A collision operator too large for one node is computed in row blocks, one per array task, and joined later:

```python
from qinetic import scan
K = scan.row_blocks(lambda rows: hc.process_matrix(st, T, 0.3, rows=rows), st.P, 4, key=dict(T=T, N=N))
# sbatch --array=0-3%4 with QKT_PARTS=4: task k stores block k and gets None;
# a plain run afterwards loads the four blocks (computing any missing one) and returns the full matrix
```

`cache.memo(fn, cfg, **params)` stores any other result of a script (check.py) under the same kind of key.

### Timing suite

`benchmarks/perf/` times one representative case per heavy engine (lifetimes with the full operator, four-magnon
AFM operator, three-phonon conductivity, extrinsic second order, finite frequency, time-dependent kinetics) with 1
core, BLAS on 12 cores, 12 workers and split over 4 nodes, and checks that all of them give the same numbers:

```bash
benchmarks/perf/submit.sh <tag> th1                  # on the login node: submits the jobs only
python3 benchmarks/perf/report.py results/perf/<tag> --before results/perf/<baseline>   # markdown table
```

### Large operators

Build large collision operators with `engines.linalg` (`want_sparse`, `accumulate`, `SymmetricSolver`). A channel may
provide `pair_rates_rows(states, idx)` (rows `idx` of its pair rates, from `states.kernel_rows(idx)`) to get a CSR
`sparse_operator` built in parallel; otherwise the dense operator is converted.
