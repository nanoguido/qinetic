# 09 · Field sweep and spin flop

> **Lesson 2.2** · level 2, linear response and topology · ⏱ 40 minutes · 🧲 magnons
> **Before:** [lesson 2.1](../03_spin_nernst) (spin Nernst effect) · **Next:** [lesson 2.3](../06_multilayers_and_strain) (multilayers, sliding, strain)

## 🎯 What you will learn

* to let `qkt` find the magnetic order (`relax = "global"`) instead of writing it;
* the three phases of an easy-axis antiferromagnet in a field along the axis: Néel, spin flop, polarized;
* to write a general exchange tensor per bond (`type = "exchange"`) and a site-dependent anisotropy;
* to sweep the field from Python and compare the critical fields with closed formulas.

**Publication:** R. R. Neumann, A. Mook, J. Henk and I. Mertig, arXiv:2109.00278, published as Phys. Rev. Lett.
**128**, 117201 (2022) (equation numbers below are those of the arXiv version, as in the benchmark): the honeycomb
antiferromagnet MnPS₃ with J = 1.54 meV, J<sub>z</sub> = 1.541 meV, J<sub>a</sub> = 0.02 meV, S = 5/2 and an
anisotropy A = 0.1 meV on sublattice A only.

## 📐 The physics, step by step

Textbook background: spin-wave theory about a classical order in Auerbach, *Interacting Electrons and Quantum
Magnetism* (Springer, 1994), Ch. 11; linear spin waves about any order, in rotated local frames, in S. Toth and
B. Lake, J. Phys.: Condens. Matter **27**, 166002 (2015).

**1. The Hamiltonian** (Neumann et al., Eqs. (1)–(4)): an XXZ exchange on the nearest-neighbour bonds with a small
bond-dependent part J<sub>a</sub>, a single-ion easy axis −A(S<sup>z</sup>)² on sublattice A, and the Zeeman term:

$$
H = \sum_{\langle ij\rangle}\mathbf S_i^{\mathsf T}M_{ij}\,\mathbf S_j - A\sum_{i\in A}(S^z_i)^2 - B\sum_i S^z_i ,\qquad
M_{ij} = \begin{pmatrix} J + J_a\cos\theta_{ij} & -J_a\sin\theta_{ij} & 0\\ -J_a\sin\theta_{ij} & J - J_a\cos\theta_{ij} & 0\\ 0&0&J_z\end{pmatrix},
$$

with θ<sub>ij</sub> = 0, ±2π/3 on the three bond directions (B = gμ<sub>B</sub>B in meV; the input's minus sign
makes the field favour S<sup>z</sup> < 0, as in the paper).

**2. The classical phases.** For a field along the easy axis the classical energy per cell (the J<sub>a</sub> terms
cancel over the three bonds, see `check.py`) has three minima as B grows:

* **Néel**, spins ±z, up to the spin-flop field (Eq. (5))
  $$ B_1/S = \sqrt{(3J_z + A)^2 - 9J^2} - A ; $$
* **spin flop**: the moments turn into the plane, antiparallel there, and cant towards the field;
* **polarized**, all spins along the field, above (Eq. (6))
  $$ B_2/S = 3J_z + \sqrt{9J^2 + A^2} - A . $$

Here B<sub>1</sub> = 2.2025 meV and B<sub>2</sub> = 22.860 meV.

**3. Relaxation and local frames.** With `relax = "global"` the spins of `[lattice]` are only a starting point:
`qkt` minimizes the classical energy from several starts and keeps the lowest state. Each spin then gets a local
frame with its z axis along its classical direction, and Holstein–Primakoff is done in that frame (Toth and Lake).
The result is a bosonic BdG problem, as in lesson 2.1, for any order.

**4. Goldstone modes.** In the spin-flop phase the energy does not depend on the in-plane angle of the moments (the
J<sub>a</sub> terms cancel): one magnon branch goes to zero at Γ. The relaxation picks one angle, and the bands and
Chern numbers of the canted phase can depend on it (benchmark README).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 2.5`, `quantum_anisotropy = false` | the classical single-ion term −A(S<sup>z</sup>)² of the paper |
| `[lattice]` | honeycomb; `spins = [1, -1]`, `relax = "global"` | the spins are only a starting guess |
| `[[interaction]]` `type = "exchange"` | one 3 × 3 matrix M<sub>ij</sub> per bond: `[i, j, n1, n2, Mxx, Mxy, Mxz, Myx, Myy, Myz, Mzx, Mzy, Mzz]` | each bond once; here the three bonds of step 1 |
| `[anisotropy]` | `K = [-0.1, 0.0]`: one value per site | K < 0 is an easy axis; only sublattice A has it |
| `[field]` | `Bz = -10.0`: 10 meV, favouring S<sup>z</sup> < 0 | energies in meV, no `[units]` needed here |

## ▶️ Run it

```bash
qkt check tutorials/09_field_sweep_spin_flop/input.toml      # prints the relaxed order
qkt bands tutorials/09_field_sweep_spin_flop/input.toml -o results/tutorial_09
python tutorials/09_field_sweep_spin_flop/check.py           # about 10 s: it sweeps the field
```

**What `qkt check` tells you** (the site lines, not shown, give the relaxed direction of every spin):

```
order      : rotated local frames, bosonic BdG (classical stationary point checked)
stable     : yes (min eigenvalue of H(k) = 2.345e-11)
note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step
chern      : +0, +0  (particle bands, engine order)
magnons    : gap = 0.318663, top of the band = 11.8075 (energy units of the input)
```

a BdG model in local frames about the relaxed order, and a Goldstone mode (step 4).

**What to look at.** `bands.png`: at Γ one branch is at zero (2 × 10<sup>−5</sup> on the path) and the other at
9.88 meV; the smallest gap between the two branches on the path is 0.326 meV. The order itself is not written to a file; `check.py` reads it from Python. Along
the sweep (S<sup>z</sup>/S of the two sublattices, from the Python block below):

| B (meV) | 1 | 2 | 2.5 | 5 | 10 | 20 | 22 | 23.5 |
|---|---|---|---|---|---|---|---|---|
| S<sup>z</sup><sub>A</sub>/S | +1 | +1 | −0.5626 | −0.2785 | −0.4584 | −0.8778 | −0.9632 | −1 |
| S<sup>z</sup><sub>B</sub>/S | −1 | −1 | +0.3866 | −0.1585 | −0.4165 | −0.8720 | −0.9615 | −1 |

Néel below B<sub>1</sub> = 2.20, polarized above B<sub>2</sub> = 22.86; in between the anisotropy on A alone makes
the two sublattices cant differently.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_09_bands.png)
<!-- /figures -->

## 🐍 The same from Python

```python
import copy
import numpy as np
from qinetic import config as C
from qinetic.inputs import config

cfg = config.load("tutorials/09_field_sweep_spin_flop/input.toml")
for B in (1.0, 2.5, 10.0, 23.5):
    c = copy.deepcopy(cfg); c["field"] = {"Bz": -B}
    n = np.asarray(C.model_from_config(c)["directions"], float)     # relaxed unit vectors, one per site
    print(B, n[0, 2], n[1, 2])
# 1.0   1.0       -1.0        Neel
# 2.5  -0.562640   0.386607   spin flop, just above B1
# 10.0 -0.458392  -0.416458
# 23.5 -1.0       -1.0        polarized
```

## 📏 Convergence and common mistakes

* **Near a transition** the two minima are almost degenerate and the relaxation is slow; `check.py` brackets the
  critical fields at ±1 % (B<sub>1</sub>) and ±0.2 % (B<sub>2</sub>) instead of locating them exactly.
* **`relax = true` vs `"global"`.** `true` goes to the nearest minimum of the starting guess; `"global"` compares
  several minimizations. Near a spin flop the nearest minimum can be the metastable Néel state.
* **The sign of the field.** Zeeman is −B<sub>z</sub>Σ S<sup>z</sup>: here `Bz = -10` favours S<sup>z</sup> < 0.

## 🧪 From the model to a material

The couplings are those Neumann et al. use for MnPS₃, in meV; the field is the Zeeman energy
gμ<sub>B</sub>B, so 1 meV is about 8.6 T for g = 2 (μ<sub>B</sub> = 0.0579 meV/T). With A = 0 (their Table I)
B<sub>1</sub> = 0.416 meV, about 3.6 T; the anisotropy A = 0.1 meV on one sublattice models the substrate case of
the paper. The thermal Hall effect of the canted phase, which the paper follows across B<sub>1</sub>, B<sub>2</sub>
and the topological transitions, is one `[bulk]` table away (lesson 1.4).

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | Neumann *et al.* |
|---|---|---|
| order at 0.99 B₁ / 1.01 B₁ | Néel / spin flop | B₁ = 2.2025 meV (Eq. 5), 2.202 (Table I) |
| order at 0.998 B₂ / 1.002 B₂ | spin flop / polarized | B₂ = 22.860 meV (Eq. 6), 22.860 (Table I) |
| S^z_A/S, S^z_B/S at 10 meV | −0.458392, −0.416458 | −0.458392, −0.416458 (minimum of the classical energy, Eqs. 1-4) |

## ✍️ Exercises

1. **Below the spin flop.** Set `Bz = -1.0`. What does `qkt check` say about the gap, and why is there no
   zero-mode note?
   <details><summary>Solution</summary><code>stable : yes (min eigenvalue of H(k) = 0.2332)</code>,
   <code>gap = 1.70246</code>, no note. The order is Néel (S<sup>z</sup> = ±1 along the axis): the easy axis gaps
   both magnons, and the field only splits them. No continuous symmetry is broken.</details>
2. **Above saturation.** Set `Bz = -30.0`.
   <details><summary>Solution</summary>Polarized: <code>gap = 7.13979</code>, top 30.2452. The magnons of the
   fully polarized state are lifted by the Zeeman energy.</details>
3. **The spin-flop Goldstone mode.** Compare the `qkt check` output at 1 meV and at 10 meV.
   <details><summary>Solution</summary>At 10 meV: <code>min eigenvalue 2.345e-11</code> and the zero-mode note; at
   1 meV: 0.2332 and no note. In the spin-flop phase the in-plane angle is free (step 4): a Goldstone mode.</details>
4. **No anisotropy.** Set `K = [0.0, 0.0]` and find S<sup>z</sup>/S at 5 and 10 meV from Python. Compare with
   −B/B<sub>2</sub>.
   <details><summary>Solution</summary>Both sublattices cant alike: −0.216380 at 5 meV and −0.432760 at 10 meV,
   exactly linear. With A = 0, Eq. (6) gives B<sub>2</sub> = S(3J<sub>z</sub> + 3J) = 23.1075 meV, and
   −10/23.1075 = −0.43276.</details>
5. **Where is B<sub>1</sub>?** Use the Python loop to find the first field of 1.0, 2.0, 2.5 meV with in-plane
   components.
   <details><summary>Solution</summary>2.5 meV (in-plane |n<sub>A</sub>| = 0.8267); at 2.0 meV the order is still
   Néel. B<sub>1</sub> = 2.2025 meV lies between them, as Eq. (5) says.</details>

## 🔗 What comes next

* [Lesson 2.3](../06_multilayers_and_strain): stack layers, slide and strain them, and follow the symmetry.
* [Lesson 2.4](../10_finite_geometries): `[flake] relax_order = true` (with `[model] bdg = true`) relaxes the classical
  order site by site, with free edges.
* [Lesson 4.3](../40_noncollinear_magnons): magnons of non-collinear orders (120°, spirals, skyrmion crystals).
