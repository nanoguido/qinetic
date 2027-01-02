# 72 · Green's functions: Kubo-Bastin, Smrcka-Streda and the kinetic theory

**Goal:** check the package's kinetic theory with an independent method, the Green's functions of the Keldysh
formalism, and check that method against another code.

**Physics.**
* **One hierarchy.** The Keldysh functions G^R, G^A and G^< with the impurity self-energy Σ contain everything. The
  kinetic equation of the package is their equal-time, Markov (on-shell) projection. In linear response, in
  equilibrium and for a uniform field, Keldysh reduces to the Kubo-Bastin formula. The Smrcka-Streda split writes it
  as a Fermi-surface term σ^I and a Fermi-sea term σ^II.
* **No energy grid.** With a constant broadening Γ every energy integral is of one analytic kind,
  J(a, b) = ∫^μ dε (ε − a)⁻² (ε − b)⁻¹, as in the Wannier code ju_WIP.
* **Disorder.** The Born self-energy Σ^R(ε) = Σ_s n V0² ∫ U G U and the ladder vertex are built from the same
  impurity channels as the kinetic theory (`impurity.ImpurityChannel`).
* **What the kinetic theory keeps.** For massive Dirac fermions the ladder gives the full non-crossing result of
  Sinitsyn et al.: intrinsic + side jump + anomalous distribution + skew ω^(4a). The kinetic theory in its default,
  stationary Born form (Atencia, Xiao & Culcer 2023) keeps the whole ω^(4a); the Born-Markov (Redfield) form of
  versions ≤ 1.1 keeps only the ladder part (c), one third of it. This tutorial found that gap, and it was closed.

**References:**
* A. Bastin, C. Lewiner, O. Betbeder-Matibet and P. Nozières, J. Phys. Chem. Solids **32**, 1811 (1971)
* L. Smrčka and P. Středa, J. Phys. C **10**, 2153 (1977); A. Crépieux and P. Bruno, PRB **64**, 014416 (2001)
* N. A. Sinitsyn, A. H. MacDonald, T. Jungwirth, V. K. Dugaev and J. Sinova, PRB **75**, 045315 (2007)
* C. S. Spencer *et al.*, PRB **97**, 214406 (2018) (the constant-Γ Bastin formula of ju_WIP)
* M. D. Merte, *Light-matter interaction from ab-initio Keldysh formalism*, Dissertation, RWTH Aachen University
  (2025), Schriften des Forschungszentrums Jülich, Reihe Information **126** (2026), doi:10.18154/RWTH-2026-04169
  (ju_WIP, the Jülich Wannier Interpolation Program, MIT license)

## Run

```bash
python tutorials/72_keldysh_kubo_bastin_streda/check.py results/tutorial_72     # ~35 s on 12 cores (quick: ~20 s)
```

## Input

`input.toml`: `[haldane]` (the model of tutorial 18, the grid and the broadenings), `[ju_wip]` (which stored ju_WIP
values to recompute), `[dirac]` (massive Dirac model, disorder strengths, grids, the Gaussian window of the
kinetic-theory comparison) and `[insulator]` (the band insulator of `tests/test_extrinsic_electric.py`).
`ju_wip_reference.json` holds the numbers of the ju_WIP runs, with their input files. From Python:

```python
from qinetic.engines import keldysh as KE, impurity as IM
ks = KE.KSpace.from_model(model, N=120)                          # any fermion QuadraticModel
res = KE.kubo_bastin(ks, mu=[0.0, -1.2], gamma=[1e-3, 0.1])     # 'bastin', 'surface', 'sea', 'intrinsic'
sxy = KE.hall(res, "bastin")                                     # e^2/hbar per area; x 2 pi: e^2/h
bd = KE.BornDisorder(ks, [IM.ImpurityChannel(U, n, V0)])         # Born self-energy and ladder
s = KE.streda_surface(ks, mu, bd.self_energy(mu, "onshell", width=0.01), disorder=bd)
```

## Reference figure

![Bastin = surface + sea; ju_WIP against Qinetic; massive Dirac against the kinetic theory; insulator with disorder](../../docs/images/tutorial_72_keldysh_kubo_bastin_streda.png)

(a) Haldane model: the Fermi-surface and Fermi-sea parts add up to the Bastin value; Γ → 0 gives the Berry
curvature; the insulator stays quantized. (b) Deviation between ju_WIP and Qinetic on the same k points.
(c) Massive Dirac fermions: the Kubo-Streda ladder against the stationary kinetic theory; beyond Γ ≪ Δ.
(d) Band insulator with Born disorder: Keldysh against the kinetic theory.

## Comparison (`check.py`)

**Constant broadening (Haldane model, N = 120).**

| quantity | Qinetic | reference |
|---|---|---|
| \|Bastin − (Streda I + II)\| / \|σ\| | 2.5e-16 | 0 (identity) |
| insulator: σ_xy / (e²/h), Γ = 10⁻³ | 1.00000 | 1 (−C, TKNN) |
| insulator: \|σ_xy − quantized\|, Γ = 10⁻³ | 8.7e-9 | O(Γ²) |
| insulator: Fermi-surface term / Γ (two smallest Γ) | 0.99998 | linear in Γ |
| metal: Bastin (Γ = 10⁻³) / Berry-curvature value | 1.00007 | 1 |
| metal: clean Kubo / package `responses.linear` (T = 0.05) | 0.99999 | 1 (finite differences, O(N⁻⁴)) |

**Code to code: ju_WIP** (the same k points; the ju_WIP numbers were produced with its own binary):

| case | max \|ju_WIP / Qinetic − 1\| |
|---|---|
| Rashba + exchange, ju_WIP k-space model, 400², 5 E_F × 4 Γ | 1.7e-12 |
| Haldane exported as Wannier90 `hal_hr.dat` (lattice gauge), 200², 5 × 4 | 3.2e-14 |
| Haldane with `hal_r.dat` (Wannier centres), Γ ≥ 0.11 eV | 4.5e-12 |
| Haldane with `hal_r.dat`, Γ = 0.01 eV | 5.9e-4 |

**Massive Dirac fermions, white noise (Δ = 0.3, μ = 0.7).**

| quantity | Qinetic | reference |
|---|---|---|
| Kubo-Streda (Born + ladder, nV0² → 0) / Sinitsyn et al. total | 0.999999 | 1 (Eq. (68)) |
| σ_xx nV0² (ladder) / Sinitsyn et al. | 0.9996 | 1 |
| package Boltzmann (4th-order rates) / Kubo-Streda | 1.00000 | 1 |
| constant Γ: Fermi sea / σ^int | 0.002 | 0 (μ in a band) |
| kinetic theory (stationary Born form, default) / Kubo-Streda (window) | 0.9982 | 1 (O(σ²) broadening shift) |
| Redfield (Born-Markov) kinetic theory / Kubo-Streda | 0.8586 | 0.8598 (it keeps sk(4a)/3) |
| (Kubo-Streda − Redfield kinetic theory) / (2/3 sk(4a)) | 1.008 | 1 |
| on-shell ladder at Γ/Δ = 0.47 / weak-disorder limit | 0.70 | — |

**Band insulator with Born disorder (model of `tests/test_extrinsic_electric.py`, N = 14, nV0² = 0.1).**

| quantity | value |
|---|---|
| Keldysh Fermi-surface term (μ in the gap) | 2e-11 |
| Keldysh σ_xy (nV0² → 0) − clean value, same grid | −1.0e-5 |
| kinetic theory (stationary, default), τ⁰ first-order Hall − clean value | 0.6 % of the Redfield value, O(σ²) |
| kinetic theory (stationary), symmetric off-diagonal part | 0.6 % of the Redfield value |
| Redfield kinetic theory, τ⁰ first-order Hall − clean value | 1.3e-2 (clean value 3.2e-4) |
| Redfield kinetic theory, symmetric off-diagonal part | −4.1e-3 |

## What the numbers say

* **Kubo-Streda = Boltzmann inside Qinetic.** The ladder reproduces Sinitsyn et al. to 10⁻⁶ and the package's
  semiclassical Boltzmann theory with the fourth-order skew rate (`impurity.ImpurityTransport`) to 10⁻⁶.
* **The Born-Markov (Redfield) kinetic equation is short by (a + b)**: exactly 2/3 of the Gaussian skew ω^(4a), 14 %
  of σ_xy here. The stationary Born form, now the default of `extrinsic_nonlinear`, contains them and agrees with
  Kubo-Streda to the O(σ²) broadening shift; `FullCollision(fourth=True)` and `form="redfield", fourth=True` add them
  to the Redfield form (tutorial 67).
* **Γ ~ Δ.** The τ⁰ coefficient of the kinetic theory is the weak-disorder limit. At Γ/Δ = 0.47 the on-shell ladder
  is 30 % smaller; the principal part of Σ (band renormalization, cutoff dependent for a continuum model) moves it
  the other way.
* **Band insulator.** Keldysh has no Fermi-surface term in the gap, and its Fermi sea goes back to the clean value
  as the disorder vanishes. In the Redfield form the kinetic theory's Fermi-sea terms kept a τ⁰ first-order current, 40 times
  the clean value, and a symmetric off-diagonal part. In the stationary form these sources cancel state by state and
  the insulator keeps its clean Hall conductivity, as Keldysh says. The second-order cancellation
  (`test_insulator_fermi_sea_terms_cancel`) is still open at τ⁰.
* **ju_WIP.** The constant-Γ Bastin Hall conductivity of ju_WIP and of Qinetic agree to round-off. Its output is
  π σ_xy / V_cell (atomic units): Σ_k / (N_k V_cell) without the 1/π. Its k-space models receive the relative
  k point, so for them σ_xy = ju_WIP × V_cell / (4π³). With Wannier centres the intracell-position convention
  changes the integrand but not its integral over the zone; at Γ = 0.01 eV, below the grid resolution, it shows up at
  the 10⁻³ level. Thanks to the ju_WIP authors for a clear, well-documented code.

## Known limitations

* Fermions only; the Bogoliubov-boson version (metric η, n_B) is the next stage.
* Disorder: on-site impurity profiles (no cluster offsets); Gaussian (Born, ladder) only; no crossed diagrams
  (Ado et al., EPL **111**, 37004 (2015)), no third-order (non-Gaussian) skew vertex.
* The Fermi-sea term with an energy-dependent self-energy needs Σ analytic in the upper half plane
  (`streda_sea_contour`: constant Γ or the full Born Σ(z)); the on-shell Σ enters only the Fermi-surface term.
* Second-order Keldysh responses (shift and injection currents) are not implemented yet (plan below).

## Try next

* `kind="scba"` in `BornDisorder.self_energy`: the self-consistent Born self-energy.
* `[dirac] strong` up to Γ/Δ ≈ 1: where the weak-disorder limit fails.
* Second order: shift and injection currents from the Keldysh triangle (Freimuth, Blügel and Mokrousov, PRB **94**,
  144432 (2016); Parker, Morimoto, Orenstein and Moore, PRB **99**, 045121 (2019)) against tutorial 43 and ju_WIP.
