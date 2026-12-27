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
pytest -m "not slow"       # fast set (minutes): the paper's tables, gradient vs force, MnPS3 in W/m, heater, ...
pytest                    # everything, including the slow paper-level grids
```

`tests/regression/golden.json` holds reference numbers of eight small models (bands, linear, second-order and light
responses); `tests/test_regression.py` fails on any numerical change. If a change is intended, regenerate them with
`python tests/regression/golden.py` and say why in the commit message.
