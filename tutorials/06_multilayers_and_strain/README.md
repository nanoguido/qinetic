# 06 · Multilayers, sliding and strain

> **Lesson 2.3** · level 2, linear response and topology · ⏱ 40 minutes · 🧲 magnons
> **Before:** [lesson 2.2](../09_field_sweep_spin_flop) (field sweep and spin flop) · **Next:** [lesson 2.4](../10_finite_geometries) (finite geometries)

## 🎯 What you will learn

* to build a bilayer from a monolayer with `[layers]` (stacking, layer orders, interlayer bonds by distance);
* to read the Chern numbers of a four-band BdG model;
* to lower the symmetry by sliding or straining, and to follow with `qkt symmetry` which responses become allowed;
* how a cutoff for interlayer bonds can change the physics.

**Publication:** D. Ghader, New J. Phys. **23**, 053022 (2021): the "D model", two AB-stacked honeycomb
ferromagnets with J = 1, D = 0.1 J, J⊥ = 0.3 J, easy axis 𝒜 = 0.25 J, S = 1, U = 0; Hamiltonian of its
Supplementary Note 1, κ<sub>xy</sub> from its Eq. (6).

## 📐 The physics, step by step

Background: magnetic point groups and the symmetry restrictions on transport tensors in R. R. Birss and
D. Fletcher, J. Magn. Magn. Mater. **15–18**, 915 (1980); Berry curvature in Xiao, Chang and Niu, Rev. Mod. Phys.
**82**, 1959 (2010).

**1. Stacking.** `[layers]` copies the monolayer cell: layer 2 is shifted in-plane by **r**<sub>B</sub> −
**r**<sub>A</sub> (AB, Bernal: A2 sits above B1) and lifted by `interlayer_distance`. Intralayer interactions act
in every layer; an interlayer one (`layers = [0, 1]`) couples every pair closer than `cutoff` (3D distance). With
cutoff 1.05 only the vertical B1–A2 bond of the paper enters (the next pair is at 1.155).

**2. Four magnon bands.** Two layers of a two-site honeycomb make four sites per cell. `qkt` writes the problem in
the BdG basis with local frames, as for any order (lesson 2.2); for this ferromagnet the anomalous blocks vanish
and the bands are those of the 8 × 8 matrix of Ghader's Supplementary Note 1 (to 10<sup>−14</sup> in `check.py`).
The DMI in each layer gives Berry curvature, the interlayer bond mixes the layers, and the four bands have Chern
numbers [C<sub>4</sub>, C<sub>3</sub>, C<sub>2</sub>, C<sub>1</sub>] = [0, −2, 0, 2] (from the top band down).

**3. Thermal Hall effect** (Ghader, Eq. (6)): the same Bose-weighted Berry curvature as lesson 1.4, summed over the
four bands.

**4. Symmetry decides what can flow.** Neumann's principle: a response tensor must be invariant under every
operation of the magnetic point group (Birss and Fletcher). Primed operations include time reversal, which
distinguishes dissipative (τ-odd) from non-dissipative (τ-even) parts. For this bilayer the group has 12
operations, among them C<sub>3z</sub> and inversion P:
* C<sub>3z</sub> makes κ<sub>xx</sub> = κ<sub>yy</sub> and κ<sub>xy</sub> = −κ<sub>yx</sub>;
* P forbids every second-order response (the current would have to be odd and even in ∇T at once).

**5. Sliding and strain.** Shifting one layer (`sliding`) or stretching the lattice (`[strain]`) removes C₃ and
sometimes P. Strain changes every bond length d, and a coupling with `strain_exponent = n` follows
J(d) = J (d₀/d)<sup>n</sup>.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 1.0`, `quantum_anisotropy = false` | the classical anisotropy gap 2𝒜S of the paper |
| `[lattice]` | the monolayer in the paper's frame (lattice constant 1, nearest neighbour 1/√3) | |
| `[layers]` | `number = 2`, `stacking = "AB"`, `interlayer_distance = 1.0`, `spins = [[1, 1], [1, 1]]` | one list of spins per layer |
| `[[interaction]]` heisenberg, `shell = 1` | J = −1 in every layer | ferromagnetic J < 0 |
| `[[interaction]]` dmi, `shell = 2` | D = −0.1 | Qinetic's DMI orientation is opposite to the paper's (benchmark README) |
| `[[interaction]]` heisenberg, `layers = [0, 1]`, `cutoff = 1.05` | J⊥ = −0.3 on the vertical bond only | the cutoff decides which pairs enter (exercise 3) |
| `[anisotropy]` | `K = -0.25`: easy axis | |
| `[bulk]` | `N = 120`, heat, gradient, `orders = [1, 2]` | the second order should vanish (step 4) |

Shells of intralayer tables (`shell = 1, 2`) still mean the monolayer shells; `qkt check` lists the shells of the
stacked cell by in-plane distance, mixing the two layers.

**Sliding and strain** are one table each:

```toml
[layers]
sliding = [0.0, 0.3]      # extra in-plane shift of the top layer

[strain]                  # on a monolayer, e.g. examples/afm_honeycomb_strain.toml
uniaxial = 0.01           # 1 % stretch
angle = 90                # along y
poisson = 0.16            # transverse contraction
```

with `strain_exponent = 3.0` in the `[[interaction]]` tables whose couplings should follow the bond length.

## ▶️ Run it

```bash
qkt check tutorials/06_multilayers_and_strain/input.toml
qkt symmetry tutorials/06_multilayers_and_strain/input.toml -o results/tutorial_06
qkt bands tutorials/06_multilayers_and_strain/input.toml -o results/tutorial_06
qkt run tutorials/06_multilayers_and_strain/input.toml -o results/tutorial_06      # about 25 s
python tutorials/06_multilayers_and_strain/check.py
```

**What `qkt check` tells you:**

```
order      : rotated local frames, bosonic BdG (classical stationary point checked)
  shell 1: |d| = 0, 1 bonds per cell
  shell 2: |d| = 0.57735, 15 bonds per cell
stable     : yes (min eigenvalue of H(k) = 0.5)
chern      : +0, -2, +0, +2  (particle bands, engine order)
magnons    : gap = 0.5, top of the band = 6.81496 (energy units of the input)
```

"shell 1, |d| = 0" is the vertical interlayer bond (no in-plane length); the gap 0.5 = 2𝒜S is the anisotropy.
For BdG models the engine order runs from the highest band down: [C<sub>4</sub>, C<sub>3</sub>, C<sub>2</sub>,
C<sub>1</sub>].

**What `qkt symmetry` tells you:**

```
magnetic point group: 12 operations
  C2(120)', C2(60)', C2x', C3z, C3z^-1, E, M(120)', M(60)', Mx', P, S6z, S6z^-1
heat current, linear  (kappa_{c;a} = sum tau^n kappa^(n)):
  tau^1: 1 independent (x;x); y;y = x;x
  tau^0: 1 independent (x;y); y;x = - x;y
heat current, second order (kappa_{c;ab}):
  tau^2: all components vanish
  ...
```

**What to look at.** `bands.png`: at Γ the bands are 0.5, 0.785, 6.5 and 6.815; the smallest gaps between
neighbouring bands on the path are 0.22, 0.82 and 0.31. `bulk.json`: κ<sub>xy</sub> per cell −0.029551,
−0.195043, −0.376502 at T = 0.5, 1, 2, and every second-order coefficient ≤ 3 × 10<sup>−17</sup>.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_06_bands.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_06_bulk_heat.png)
<!-- /figures -->

## 🐍 The same from Python

```python
import numpy as np
from qinetic import QKTGrid, responses, analysis
from qinetic.inputs import config

cfg = config.load("tutorials/06_multilayers_and_strain/input.toml")
g = QKTGrid(config.model_from_config(cfg), N=60)
print(np.round(analysis.chern_numbers(g)))                       # [-0. -2.  0.  2. -2. -0.  2.  0.]
print(responses.linear(g, 1.0, "heat", "gradient")["hall"])      # -0.195042729750404 (per cell)
cfg["layers"]["stacking"] = "AA"                                 # edit the dict and rebuild
print(np.round(analysis.chern_numbers(QKTGrid(config.model_from_config(cfg), N=60))))   # [-1. -1.  1.  1. -1. -1.  1.  1.]
```

`chern_numbers` returns the particle bands (engine order, as in `qkt check`) followed by the hole bands of the BdG
problem, which carry the opposite Chern numbers.

## 📏 Convergence and common mistakes

* **The cutoff.** Interlayer couplings are found by 3D distance. A cutoff just above a neighbour distance can add or
  drop a whole set of bonds: 1.2 instead of 1.05 adds the pairs at 1.155 and changes the Chern numbers
  (exercise 3). For couplings that depend on distance, add `decay_length`, J(d) = J e<sup>−(d−d₀)/decay_length</sup>,
  and take a cutoff where the coupling is negligible (≥ 4.5 in `examples/afm_bilayer_sliding.toml`); otherwise
  pairs appear abruptly at the cutoff when the layers slide.
* **Touching bands.** After sliding, `qkt check` prints `n/a` for every Chern number: the bands touch somewhere on
  the grid. Chern numbers need isolated bands; κ<sub>xy</sub> does not.
* **Sign of D.** As in lesson 1.2, the DMI orientation differs from the paper; compare only sign-independent
  statements or use the benchmark's mapping.
* **Figures of the paper.** Their κ<sub>xy</sub> normalization is not stated; `check.py` compares with Eq. (6)
  evaluated on the paper's own matrix (benchmark README, item 4).

## 🧪 From the model to a material

The energy unit is J. Bilayers of honeycomb ferromagnets are the geometry of CrI₃ (lesson 1.1), where the
stacking also decides whether the layers couple ferro- or antiferromagnetically. To model one, give the intralayer
couplings of the monolayer, the interlayer exchange fitted for that stacking, and `[units]` as in lesson 1.2.
Ghader's D model is a minimal model, with round illustrative numbers.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | Ghader (2021) |
|---|---|---|
| bands on the path | Supplementary Note 1 to 1e-14 | Supplementary Note 1 |
| Chern numbers [C4, C3, C2, C1] | [0, −2, 0, 2] | [0, −2, 0, 2] |
| κ_xy per area at T = 0.5, 1, 2 | −0.034123, −0.22522, −0.43475 | Eq. (6): the same to 1e-10 |
| second-order heat current | 3e-17 (zero) | zero (inversion, U = 0) |

Eq. (6) is evaluated with the Berry curvature of the paper's 8 × 8 matrix.

## ✍️ Exercises

1. **Slide the top layer.** Add `sliding = [0.0, 0.3]` to `[layers]` and run `qkt symmetry`. What survives?
   <details><summary>Solution</summary><code>magnetic point group: 4 operations</code>: C2x′, E, Mx′, P. C₃ is gone:
   the linear tensors now have 2 independent τ<sup>1</sup> components (x;x, y;y) and 2 independent Hall
   components (x;y, y;x). P survives, so every second-order component still vanishes. <code>qkt check</code>
   prints <code>chern : n/a, n/a, n/a, n/a</code>: the bands now touch.</details>
2. **AA stacking.** Set `stacking = "AA"`. How many operations, and which Chern numbers?
   <details><summary>Solution</summary>24 operations, and <code>chern : -1, -1, +1, +1</code>, instead of (0, −2, 0, 2) for AB: the stacking changes the topology.</details>
3. **A larger cutoff.** Set `cutoff = 1.2`. What changes?
   <details><summary>Solution</summary>The interlayer pairs at 1.155 now enter as well: the top of the band moves
   from 6.81496 to 8.3 and the Chern numbers become (−2, +0, +2, +0). The interlayer couplings of a model are
   part of its definition; choose the cutoff on purpose.</details>
4. **Strain on an antiferromagnet.** Run `qkt symmetry examples/afm_honeycomb_strain.toml`. Which second-order heat
   components are allowed, and is there a linear thermal Hall effect?
   <details><summary>Solution</summary>8 operations (C2x, C2y′, C2z′, E, Mx′, My, Mz, P′). Second-order heat:
   3 independent components (x;xx, x;yy, y;xy) at τ<sup>2</sup> and at τ<sup>0</sup>. Linear heat Hall
   (τ<sup>0</sup>): all components vanish (P′ = PT is a symmetry); the spin Hall components x;y, y;x are
   allowed.</details>

## 🔗 What comes next

* [Lesson 2.4](../10_finite_geometries): the second-order heat response of a strained Néel antiferromagnet, in
  ribbons, tori and flakes.
* [Lesson 3.1](../05_second_order): second-order responses and the symmetry analysis behind them.
* [Lesson 2.7](../21_phonon_hall_chirality): a Hall effect of phonons.
