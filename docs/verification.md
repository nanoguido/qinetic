# Verification and virtual experiments

## Verification against published results

`benchmarks/` reproduces published magnon responses, one folder per paper. Each folder holds:

- the model input;
- an independent implementation of the paper's closed formulas (`reference.py`);
- the converged calculation, run on a cluster (`run.py`), with provenance: code version, commit, machine and inputs in `meta.json`;
- acceptance checks (`compare.py`, which writes `report.json`);
- a `README.md` with a "paper | here" table of conventions.

The parameters are fixed from the paper's equations, never fitted. `benchmarks/REPORT.md` summarizes the
agreement and the differences found, `registry.toml` lists the cases and `references.bib` the references.

| response | cases |
|---|---|
| spin Nernst (linear) | Zyuzin & Kovalev 2016; Cheng, Okamoto & Xiao 2016 |
| thermal Hall (linear) | Owerre 2016; Mook, Henk & Mertig 2014; Chern, Zhang & Kim 2021 (Kitaev); Ghader 2021 (bilayers); Neumann, Mook, Henk & Mertig 2021 (field sweep, MnPS3) |
| second order | Kuwabara & Nasu 2026 (tau^0 heat); Kondo & Akagi 2022 (tau^1 spin, strain) |
| light | Ishizuka & Sato 2019; Fujiwara, Kitamura & Morimoto 2023; Wang, Zhu & Su 2023 |
| virtual experiments | Hirata et al. 2025 (2-omega lock-in); Zhang & Cheng 2021 (edge accumulation); Cornelissen et al. 2016 (nonlocal, LSSE); Anderson 1952, Mourigal et al. 2013 (neutrons); Chatterjee et al. 2019, Du et al. 2017 (NV); Vaidya et al. 2020 (Pt detector) |

The quick checks of every case run in the test suite (`tests/test_benchmarks.py`). **All result figures are in
[`docs/gallery.md`](gallery.md).**

## Virtual experiments

`qinetic.experiments` turns the response coefficients into laboratory signals for a given geometry. The inputs that
the engine cannot provide are documented parameters with literature values: interface conductances, the spin
Hall angle of the metal, relaxation lengths and the phonon conductivity.

| module | set-up | signal |
|---|---|---|
| `geometries.heater` | laser heater (spot) | temperature and heat-current maps, the trefoil |
| `lockin_2omega` | Hall bar with AC heaters, lock-in | Delta T_perp at omega and 2 omega vs current, bar angle (C3 trefoil), T |
| `edge_accumulation` | spin Nernst bar, open edges or Pt contacts | S^z(y) profile, ISHE voltage |
| `nonlocal_pt` | Pt injector and detector | nonlocal voltage vs distance (1 omega electrical, 2 omega thermal) |
| `spin_seebeck` | magnet/Pt bilayer (LSSE) | ISHE voltage vs thickness, T, B |
| `neutron` | inelastic neutron scattering | S(q, omega) along paths and constant-energy cuts (collinear and non-collinear; `[model] bdg = true` for collinear inputs) |
| `nv_relaxometry` | NV centre above the magnet | 1/T1 vs height, frequency, T, B |
| `photocurrent_detection` | light-driven currents into Pt | ISHE voltage, absorbance, THz emission |

From the input file: `[[experiment]]` tables, with the physical units in `[units]` (`energy_meV`, `length_A`,
`layer_spacing_A`). `qkt run` writes `experiment_<n>_<type>.json` and a figure for each table. The types are
`neutron`, `nv`, `edge`, `lockin`, `nonlocal`, `spin_seebeck` and `photodetector`; their parameters are listed in
`experiments/runners.py`. Example: `examples/mnps3_experiments.toml`, with neutrons, edge accumulation and the 2-omega
lock-in for MnPS3:

```toml
[[experiment]]
type = "lockin"                 # Hall bar with an AC heater, lock-in at 2 omega
T = 30.0                        # K
angles = { start = 0.0, stop = 120.0, num = 9 }   # bar vs crystal: the C3 trefoil, sin 3 theta
```

Python examples are in `examples/experiments/`. Two points about the physics:

- The Aharonov-Casher vertex, the default light coupling, is of order v/c of a Zeeman vertex. A measurable
  electrically driven magnon photocurrent needs a magnetoelectric vertex (exchange striction, passed through
  `model.light`).
- The spin signals need a conserved S^z.

## Reproducing other works

`examples/reproductions/` evaluates formulas of other works on the same magnon bands (`qinetic.literature`):

* `kuwabara_nasu_fig5.py` reproduces Fig. 5 of A. Kuwabara and J. Nasu, Phys. Rev. B 114, 105107 (2026): their
  intrinsic nonlinear thermal Hall conductivity, Eqs. (89)-(91), with its decomposition, and the curve of the
  quantum kinetic theory of Varshney *et al.*, Phys. Rev. B 108, 165412 (2023), which they draw for comparison. The
  latter is this package's force drive with Varshney's source ordering, adiabatic relaxation and the state only
  (`literature.varshney_intrinsic`). Both agree with their figure (one common sign: their figure is drawn with the
  y axis opposite to the lattice of their Eq. (86)), and the script adds this package's own result for the model.
  `tests/test_literature.py` checks it.

## Data of the article

`paper/figure_data/` holds the data of every figure of the article and its Supplemental Material, one CSV file
per panel; `paper/README.md` describes them.
