# 00 · Install and first run

**Goal:** install Qinetic, check that it works, and make your first calculation. Five minutes.

## 1. Install

Qinetic is pure Python (3.9 or newer): there is nothing to compile. It needs numpy, scipy and matplotlib, which
`pip` installs for you.

```bash
git clone https://github.com/nanoguido/qinetic.git && cd qinetic
python3 -m venv .venv && source .venv/bin/activate     # optional: a clean environment
pip install -e ".[test]"                              # editable install + pytest
qkt --help                                            # the command line is there
```

`-e` (editable) means that a `git pull` updates the code with no reinstall.

## 2. Check the installation

```bash
pytest -m "not slow" -x -q           # the fast suite: every tutorial in quick mode (minutes)
```

On a laptop it takes some minutes; `pytest -n auto` (with `pip install pytest-xdist`) spreads it over the cores.
If you only want a quick sign of life, run this tutorial:

## 3. Your first calculation

```bash
qkt check tutorials/00_install/input.toml                      # reads the file, prints the neighbour shells
qkt bands tutorials/00_install/input.toml -o results/tutorial_00
python tutorials/00_install/check.py                           # Qinetic vs the exact spin waves
```

`input.toml` is the smallest input file: one spin on a square lattice, a ferromagnetic exchange and a field.
`qkt bands` writes `bands.png` and `bands.csv`; `check.py` compares them with the spin waves of Bloch,
E(k) = 2|J|S (2 − cos k<sub>x</sub> − cos k<sub>y</sub>) + h, and prints a table that should end in PASS.

| quantity | Qinetic | exact |
|---|---|---|
| bands on the path | to machine precision | 2\|J\|S (2 − cos k<sub>x</sub> − cos k<sub>y</sub>) + h |
| gap at Γ | 0.1 | h |
| band top at M | 4.1 | 8\|J\|S + h |

## 4. On a SLURM cluster (optional)

Run the calculations on a compute node, never on the login node:

```bash
#!/bin/bash
#SBATCH --nodes=1 --cpus-per-task=12 --mem=20G --time=01:00:00
export PYTHONPYCACHEPREFIX=/tmp/pyc_$USER            # no __pycache__ on a shared home
export PYTHONPATH=$PWD/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=1                             # Qinetic parallelizes over k itself
qkt run examples/afm_honeycomb.toml
```

`benchmarks/cluster/tests.sbatch` runs the test suite this way (`sbatch benchmarks/cluster/tests.sbatch`).

## 5. Optional external codes

Only some lessons need them; Qinetic reads their output files and does not link to them:

| code | for | lessons |
|---|---|---|
| Wannier90 | tight-binding models from DFT | 5.1 |
| FLEUR (wannierlib) | electrons of real materials | 5.2 |
| phonopy / phono3py | force constants | 5.1, 5.3 |
| ju_WIP | code-to-code check of the Green's-function engine | 6.6 |

## Try next

* Change `J = -1.0` to `J = 1.0`: `qkt check` stops with "the magnon Hamiltonian is not positive", because all
  spins up is not a stable order for an antiferromagnetic exchange. Tutorial 04 shows how to write several
  sublattices.
* Go on with [lesson 1.1](../01_bands_and_topology): bands and topology.
