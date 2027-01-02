# 04 · Lattices and magnetic orders

> **Lesson 1.2** · level 1, first steps · ⏱ 30 minutes · 🧲 magnons
> **Before:** [lesson 1.1](../01_bands_and_topology) (bands and topology) · **Next:** [lesson 1.3](../17_python_api) (the Python API)

## 🎯 What you will learn

* to write a crystal structure, either with a preset (`type = "kagome"`) or explicitly (vectors and sites);
* to write a magnetic order: collinear (`spins`) or non-collinear (`angles`, `directions`, `relax`);
* to give the input in physical units (meV, kelvin) and to convert the output back to W/K;
* to read `qkt symmetry`: which response tensors a magnetic point group allows;
* why a magnet with three bands can have a thermal Hall effect that changes sign with temperature.

**Publication:** A. Mook, J. Henk and I. Mertig, Phys. Rev. B **89**, 134409 (2014), Fig. 11: kagome ferromagnet
with s = 1, J<sub>N</sub> = 4 meV, J<sub>NN</sub> = 2 meV, D = 1 meV.

## 📐 The physics, step by step

Textbook background: crystal lattices and the reciprocal lattice in Ashcroft & Mermin, *Solid State Physics*
(1976), Chs. 4–5; spin-wave theory in A. Auerbach, *Interacting Electrons and Quantum Magnetism* (Springer, 1994),
Ch. 11.

**1. A lattice is a Bravais lattice plus a basis.** Two primitive vectors **a**<sub>1</sub>, **a**<sub>2</sub> and
the positions of the sites in one cell. The kagome lattice is a triangular Bravais lattice with three sites per cell
(A, B, C) at the corners of a triangle; the triangles share corners. Qinetic sorts all bonds into **shells** by
length and `shell = n` in an `[[interaction]]` means "every bond of the n-th shortest length".

**2. The spin Hamiltonian** (Mook et al., Eqs. (1) and (3), written in Qinetic's sign convention):

$$
H = \sum_{\langle ij\rangle} J_N\,\mathbf S_i\cdot\mathbf S_j + \sum_{\langle\langle ij\rangle\rangle} J_{NN}\,\mathbf S_i\cdot\mathbf S_j
+ \sum_{\langle ij\rangle}\nu_{ij} D\,\hat z\cdot(\mathbf S_i\times\mathbf S_j) - B_z\sum_i S^z_i .
$$

A ferromagnet has J < 0 here (the paper writes −J with J > 0). The DMI sits on the nearest-neighbour bonds: their
midpoints are not inversion centres.

**3. Magnons of a three-site cell.** Holstein–Primakoff (as in lesson 1.1) gives a 3×3 Bloch Hamiltonian in the
basis (a<sub>kA</sub>, a<sub>kB</sub>, a<sub>kC</sub>) (Mook et al., Eqs. (18)–(22)). Each nearest-neighbour bond
carries a magnon hopping S(J<sub>N</sub> ∓ iD)e<sup>i**k**·**d**</sup>: the DMI gives it a phase
φ = arctan(D/J<sub>N</sub>), a fictitious magnetic flux through the triangles. So three bands, each with its own
Berry curvature and Chern number.

**4. Topological phases.** Which Chern numbers the three bands get depends on J<sub>NN</sub>/J<sub>N</sub> and
D/J<sub>N</sub>; the phases are separated by lines where a gap closes, at K for
D/J<sub>N</sub> = √3 |2J<sub>NN</sub>/J<sub>N</sub> − 1| (Mook et al., Eq. (27); phase diagram in their Fig. 6(d)).
Here J<sub>NN</sub>/J<sub>N</sub> = 1/2 puts the model in the phase (1, −2, 1).

**5. Thermal Hall conductivity** (Mook et al., Eqs. (12)–(13); derived by Matsumoto and Murakami, Phys. Rev. B
**84**, 184406 (2011)):

$$
\kappa_{xy} = \frac{k_B^2 T}{\hbar}\sum_n\int_{\rm BZ}\frac{d^2k}{(2\pi)^2}\,c_2\!\big(\rho(\varepsilon_{n\mathbf k})\big)\,\Omega_n(\mathbf k),
\qquad c_2(x) = (1+x)\ln^2\frac{1+x}{x} - \ln^2 x - 2\,\mathrm{Li}_2(-x),
$$

with ρ the Bose function, as printed in the paper (its overall sign is a convention issue, see the mistakes section below). c<sub>2</sub> weights the low-energy bands most. At
low T only the bottom of band 1 (C = +1) is populated; as T grows the middle band (C = −2) enters with the opposite
sign. So κ<sub>xy</sub> changes sign at some T<sub>s</sub> (Fig. 11 of the paper). Lesson 1.4 explains this formula
in detail.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | name, `S = 1.0` | the paper's spin is s = 1 (fixed in the benchmark README from its Fig. 7) |
| `[units]` | `energy_meV = 1.0`: the energy unit of the file is 1 meV | needed to write `"4 meV"` or `"40 K"` |
| `[lattice]` | `type = "kagome"`: preset **a**<sub>1</sub> = (2, 0), **a**<sub>2</sub> = (1, √3), sites A (0, 0), B (1, 0), C (½, √3/2); `spins = [1, 1, 1]` | one entry of `spins` per site |
| `[[interaction]]` heisenberg, `shell = 1` | J<sub>N</sub> = `"-4 meV"` | ferromagnetic J < 0 (the paper's J<sub>N</sub> = 4 meV) |
| `[[interaction]]` heisenberg, `shell = 2` | J<sub>NN</sub> = `"-2 meV"` on the √3 shell | |
| `[[interaction]]` dmi, `shell = 1` | D = `"-1 meV"` on the nearest-neighbour bonds | Qinetic's DMI orientation is opposite to the paper's counterclockwise rule, hence the minus sign (benchmark README) |
| `[field]` | `Bz = "0.05 meV"` | a small Zeeman gap; the paper has none (Goldstone mode at Γ) |
| `[calculation]` | `temperatures` in kelvin | converted to k<sub>B</sub>T in meV |
| `[bulk]` | `N = 90`, heat current, temperature gradient, linear order | |

**The same lattice, written explicitly.** The preset is equivalent to (exercise 3 checks it):

```toml
[lattice]
a1 = [2.0, 0.0]
a2 = [1.0, 1.7320508075688772]
sites = [[0.0, 0.0], [1.0, 0.0], [0.5, 0.8660254037844386]]
names = ["A", "B", "C"]
spins = [1, 1, 1]
```

Other presets: `square`, `square_neel` (two-site cell for a Néel order), `triangular`, `honeycomb`, `lieb`; `a` sets
the nearest-neighbour distance. Anything else needs an explicit cell.

**Orders.** Collinear: `spins = [1, -1, ...]`, one ±1 per site. Non-collinear: `directions = [[x, y, z], ...]` or
`angles = [[theta, phi], ...]` in degrees, one per site; add `relax = true` to start from a guess and let `qkt` find
the nearest classical minimum (exercise 4).

## ▶️ Run it

```bash
qkt check tutorials/04_lattices_and_orders/input.toml
qkt symmetry tutorials/04_lattices_and_orders/input.toml -o results/tutorial_04
qkt bands tutorials/04_lattices_and_orders/input.toml -o results/tutorial_04
qkt run tutorials/04_lattices_and_orders/input.toml -o results/tutorial_04      # a few seconds
python tutorials/04_lattices_and_orders/check.py
```

**What `qkt check` tells you:**

```
cell       : a1 = [2. 0.], a2 = [1.         1.73205081], area = 3.4641, 3 sites
  site 0 (A): r = [0. 0.], spin up
  site 1 (B): r = [1. 0.], spin up
  site 2 (C): r = [0.5       0.8660254], spin up
order      : collinear (along z), S^z conserved
  shell 1: |d| = 1, 6 bonds per cell
  shell 2: |d| = 1.73205, 6 bonds per cell
  ...
stable     : yes (min eigenvalue of H(k) = 0.05)
chern      : +1, -2, +1  (increasing energy)
magnons    : gap = 0.05, top of the band = 39.5141 (energy units of the input)
```

the cell and the sites (check them before anything else), the shells that `shell = 1, 2` refer to, and the Chern
numbers (1, −2, 1) of the three bands. The gap is the field, 0.05 meV.

**What `qkt symmetry` tells you:**

```
magnetic point group: 24 operations
heat current, linear  (kappa_{c;a} = sum tau^n kappa^(n)):
  tau^1: 1 independent (x;x); y;y = x;x
  tau^0: 1 independent (x;y); y;x = - x;y
heat current, second order (kappa_{c;ab}):
  tau^2: all components vanish
  ...
```

Primed operations (C2x′, Mx′, …) combine a lattice operation with time reversal. The group allows one isotropic
κ<sub>xx</sub> (τ<sup>1</sup>) and one Hall component κ<sub>xy</sub> = −κ<sub>yx</sub> (τ<sup>0</sup>, no
scattering time), and no second-order response: the lattice has inversion (P is in the list).

**What to look at in the figures.** `bands.png`: at Γ the three bands are at 0.05, 32.59 and 39.51 meV; along the
path the smallest gaps between neighbouring bands are 1.73 meV (the gaps that make the Chern numbers well
defined). `bulk_heat.png`: κ<sub>xy</sub> is negative at 40–100 K and positive from 120 K on.

![magnon bands of the kagome ferromagnet](../../docs/images/tutorial_04_bands.png)

**Units of the output.** `bulk.json` stores k<sub>B</sub>T in meV (40 K is `T = 3.44693`) and κ<sub>xy</sub> per
unit cell in code units. To get W/K, divide by the cell area 2√3 and multiply by k<sub>B</sub>·meV/ħ, as `check.py`
does: κ<sub>xy</sub>(40 K) = −3.51665 × 10<sup>−13</sup> W/K.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_04_bands.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_04_bulk_heat.png)
<!-- /figures -->

## 🐍 The same from Python

```python
import numpy as np
from qinetic import QKTGrid, analysis
from qinetic.inputs import config

cfg = config.load("tutorials/04_lattices_and_orders/input.toml")      # units converted here
print(cfg["interaction"][0]["J"], cfg["field"]["Bz"])                 # -4.0 0.05   (meV)
g = QKTGrid(config.model_from_config(cfg), N=60)
print(np.round(analysis.chern_numbers(g)))                            # [ 1. -2.  1.]

cfg["interaction"][1]["J"] = -0.4                                     # J_NN = 0.1 J_N
print(np.round(analysis.chern_numbers(QKTGrid(config.model_from_config(cfg), N=60))))   # [ 1.  0. -1.]
```

## 📏 Convergence and common mistakes

* **Chern numbers.** On the 60 × 60 grid of `qkt bands` they come out as 1.0000000020, −1.9999999880, 0.9999999860
  (`chern_raw` in `topology.json`): the gaps (at least 1.73 meV along the path) are wide compared with the grid spacing. κ<sub>xy</sub> at
  N = 90 agrees with Eq. (12) evaluated on a 150 × 150 grid to better than 10<sup>−6</sup>.
* **No field.** Without `[field]` the Goldstone mode sits at zero energy at Γ. `qkt check` says
  `note : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step`, and the "gap" it prints
  is only the lowest energy on that shifted grid (exercise 2), not a physical gap. Check convergence in N.
* **Sign of D.** Papers orient their DMI vectors with their own rule. Here D enters with the opposite sign of the
  paper's, and the paper's printed equations and its figures also differ by an overall sign (benchmark README,
  item 1). `check.py` compares κ<sub>xy</sub> with Eq. (12) as printed, and only sign-independent statements with
  the figures.
* **One entry per site.** `spins`, `angles` or `directions` need exactly one entry per site of the cell.

## 🧪 From the model to a material

This lesson uses physical units, so the numbers are in meV, K and W/K. The kagome ferromagnet has been realized
in the metal–organic magnet Cu(1,3-bdc): neutron scattering found topological magnon bands (R. Chisnell *et al.*,
Phys. Rev. Lett. **115**, 147201 (2015)) and thermal transport measured the thermal Hall effect of its magnons (M. Hirschberger *et al.*, Phys. Rev. Lett. **115**, 106603 (2015)). Mook et al.'s J<sub>N</sub> = 4 meV is an illustrative value. To model Cu(1,3-bdc), put the couplings
fitted in those papers in `[[interaction]]` and the measured temperatures in `[calculation]`.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | Mook et al. (2014) |
|---|---|---|
| Chern numbers | (1, −2, 1) | (1, −2, 1) |
| κ_xy(T), 40–300 K | Eq. (12) to 1e-6 | Eq. (12) |
| sign change of κ_xy | 108.5 K | 113 K (text); 108.6 K from Eq. (12) |

The 4 % difference in T<sub>s</sub> is discussed in `benchmarks/mook2014_kagome_fm/README.md` (item 3); the
tolerance is 5 %.

## ✍️ Exercises

1. **Another topological phase.** Set J<sub>NN</sub> to `J = "-0.4 meV"` (J<sub>NN</sub>/J<sub>N</sub> = 0.1).
   What are the Chern numbers, and does κ<sub>xy</sub> still change sign?
   <details><summary>Solution</summary><code>qkt check</code> prints <code>chern : +1, +0, -1</code> (a phase of Mook
   et al.'s Fig. 6(d); with D/J<sub>N</sub> = 1/4 the model is below the boundary √3·|2·0.1 − 1| = 1.39 of
   Eq. (27)). The middle band is now trivial, nothing competes with the lowest band, and κ<sub>xy</sub> in
   <code>bulk.json</code> is negative at every temperature from 40 to 300 K (from −1.34 to −6.85 per cell in code
   units): no sign change.</details>
2. **Remove the field.** Delete the `[field]` table. What does `qkt check` print?
   <details><summary>Solution</summary><code>stable : yes (min eigenvalue of H(k) = -5.88e-15)</code>, a note about
   zero modes at k = 0 and a half-step shift of the grids, and <code>gap = 0.0142761</code>. That number is the
   lowest magnon energy on the shifted grid, not a gap: the spectrum starts at zero (the Goldstone mode). The
   Chern numbers stay (1, −2, 1).</details>
3. **Preset or explicit.** Replace `type = "kagome"` by the explicit block above and run `qkt run`. Compare
   `bulk.json`.
   <details><summary>Solution</summary>Same cell, same shells, same Chern numbers, and κ<sub>xy</sub> identical
   to all printed digits (e.g. −0.058076723 per cell at 40 K).</details>
4. **A non-collinear order.** Run `qkt check examples/kagome_afm_jarosite.toml`: a kagome antiferromagnet with a
   coplanar 120° guess and `relax = true`. What order does `qkt` find?
   <details><summary>Solution</summary>An umbrella: all three spins at θ = 88.4030° (φ = 30°, 150°, −90°), i.e.
   canted 1.597° out of the plane, the value of tan 2η = 2D<sub>p</sub>/(√3J + D) (Elhajal, Canals and Lacroix,
   Phys. Rev. B 66, 014422 (2002)). The magnons are now bosonic BdG modes in rotated local frames; the gap is
   0.433181 and the Chern numbers of the particle bands are −2, +5, −3.</details>
5. **Kelvin to meV.** The first temperature of the input is 40 K. What number do you find as `T` in
   `bulk.json`, and why?
   <details><summary>Solution</summary><code>T = 3.44693</code>: k<sub>B</sub> × 40 K = 3.447 meV, in the energy
   unit of the file (1 meV). Inside Qinetic k<sub>B</sub> = 1 and temperatures are energies.</details>

## 🔗 What comes next

* [Lesson 1.3](../17_python_api): the same calculations from Python, in loops.
* [Lesson 1.4](../02_thermal_hall): where the κ<sub>xy</sub> formula comes from.
* [Lesson 2.1](../03_spin_nernst): a two-sublattice antiferromagnet, where the magnons need a Bogoliubov
  transformation.
