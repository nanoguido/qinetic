# 26 · Spin-polarized corner states

> **Lesson 2.9** · level 2, linear response and topology · ⏱ 30 minutes · ⚡ electrons
> **Before:** [lesson 2.8](../35_hbn_chiral_phonons) (chiral phonons of hBN) · **Next:** [lesson 2.10](../27_landauer_edge_transport) (Landauer transport)

## 🎯 What you will learn

* to diagonalize a finite flake of any Bloch model (`[finite]`) and find states bound to its corners;
* why a 2D SSH-type insulator with strong intercell bonds binds one state at every corner;
* how an exchange field splits the corner states by spin, and a column potential makes the four corners different;
* to read the spin and the corner of every state from the log.

**Publication:** P. Vergara, G. Sáez, M. A. Castro, S. Allende and A. S. Núñez, Research Square preprint (2024),
doi:10.21203/rs.3.rs-3971057/v1, Figs. 4(g, h) and 6: u = 4, w = 2, Δ = 2, V<sub>s</sub> = 1, V<sub>d</sub><sup>x</sup> =
1.5 on a 7 × 7-cell (14 × 14 sites) flake.

## 📐 The physics, step by step

Textbook background: the SSH chain and its end states in J. K. Asbóth, L. Oroszlány and A. Pályi, *A Short Course
on Topological Insulators*, Lecture Notes in Physics **919** (Springer, 2016), Ch. 1.

**1. The 2D SSH skeleton.** Four sites per square cell with an intracell hopping w and an intercell hopping u, as in
lesson 2.5 (Liu and Wakabayashi, Phys. Rev. Lett. **118**, 076803 (2017)). For |u| > |w| the Wannier centres sit at
the cell corners: a flake cut through whole cells leaves the corner site of each corner cell without a strong bond.
That dangling site is the corner state.

**2. Spin and potentials** (Vergara et al.). Each site carries spin up and down, eight orbitals per cell. On-site
terms V<sub>s</sub>z + Δsz + V<sub>d</sub><sup>x</sup>z<sub>x</sub> (z = ±1 a sublattice sign, s = ±1 the spin,
z<sub>x</sub> = ±1 the column) give every orbital its own energy. The values in the input are this sum: for site 1,
up: 1 + 2 + 1.5 = 4.5.

**3. A corner state sits at its on-site energy.** The corner site is coupled only by the weak hopping w. In the
limit w → 0 it decouples, and its state has exactly the on-site energy of the corner orbital; for finite w the
deviation decays with the distance to the other corners (`check.py` finds 4 × 10<sup>−4</sup>). Each corner therefore
has one up and one down state at two different energies, and with V<sub>d</sub><sup>x</sup> all eight are different.

**4. What about the polarization?** `qkt check` prints P = (−0.0892, 0), not (½, ½). The quantization of P to 0 or
½ needs inversion or mirror symmetry (lesson 2.5), which the on-site terms of step 2 break. The corner states of
step 3 do not need it; they follow from the strong intercell bonds.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | fermions, `mu = 0.0` | half filling |
| `[lattice]` | square cell; eight orbitals, two per position (up, down) at (±¼, ±¼) | |
| `[[onsite]]` | eight energies, the sum of step 2 | the spin splitting is in these numbers |
| `[[hopping]]` | intracell w = 2 and intercell u = 4, both spins | `[i, j, n1, n2, t]` |
| `[charges]` | `charge` and `sz` per orbital (±½) | `sz` is what `[finite] charge` measures |
| `[finite]` | `geometry = "flake"`, `Nx = Ny = 7`, `charge = "sz"`, `corner_radius = 0.75` | a state is a corner state when > 0.5 of its weight is within the radius (the corner site and its two neighbours) |

## ▶️ Run it

```bash
qkt run tutorials/26_corner_states/input.toml     # -> results/tutorial_26
python tutorials/26_corner_states/check.py results/tutorial_26
```

**What `qkt run` tells you:**

```
polarization: -0.0892, +0.0000  (filled bands, units of the charge times a1, a2; mod 1)
  by sz      : -0.5: -0.0575, +0.0000; 0.5: -0.0317, +0.0000  (filled bands per sector {'-0.5': 2, '0.5': 2})
[finite] flake 7 x 7 cells (392 states): 8 corner states (> 0.5 of the weight within the corner radius)
  E = -4.50015  top right     weight 0.563  <sz> = +0.5000
  E = -2.50038  bottom right  weight 0.563  <sz> = -0.5000
  E = -1.50027  bottom left   weight 0.563  <sz> = +0.5000
  E = -0.500275  top right     weight 0.563  <sz> = -0.5000
  E = +0.500275  top left      weight 0.563  <sz> = -0.5000
  E = +1.50027  bottom right  weight 0.563  <sz> = +0.5000
  E = +2.50038  bottom left   weight 0.563  <sz> = -0.5000
  E = +4.50015  top left      weight 0.563  <sz> = +0.5000
```

Eight corner states, one per corner and spin, each fully polarized, at ±4.5, ±2.5, ±1.5, ±0.5: the on-site
energies of step 2. A probe tuned to one energy addresses one corner with one spin.

**What to look at.** `finite.json` holds the spectrum, the corner and edge weights of every state and the densities
of the corner states; `finite.png` plots them.

![corner states](../../docs/images/tutorial_26_corner_states.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic.inputs import config
from qinetic.geometries import finite as FN

model = config.model_from_config(config.load("tutorials/26_corner_states/input.toml"))
f = FN.flake_spectrum(model, 7, 7, charge="sz", corner_radius=0.75)
c = f["corner"].max(1) > 0.5                       # corner weight per state and corner
print(len(f["E"]), np.round(np.sort(f["E"][c]), 4))
# 392 states; corner states at -4.5002, -2.5004, -1.5003, -0.5003, 0.5003, 1.5003, 2.5004, 4.5002
```

`ribbon_spectrum(model, Ny)` gives the bands of a strip. Both work for any Hermitian model: fermions, or magnons
without pairing.

## 📏 Convergence and common mistakes

* **Flake size.** The corner energies approach the on-site energies exponentially with the size (exercise 1).
* **`corner_radius`.** Too small and a corner state is missed; too large and edge states are counted. Here the
  corner states have 0.563 of their weight on the corner site and its two neighbours.

## 🧪 From the model to a material

Energies are in units of the hopping scale of the paper; the model is a minimal one for a 2D topological
multiferroic with s-d exchange Δ (lesson 4.22 has the bulk physics). For a real flake, use the Wannier model of the
material (lesson 5.1) in the same `[finite]` table.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | publication |
|---|---|---|
| corner states | 8: one per corner and spin, \|⟨S^z⟩\| = ½ | Fig. 6(e, g) |
| energies | all different, spacing ≥ 1 | "the corners can be excited separately" |
| E − on-site energy of the corner orbital | 4 × 10⁻⁴ (finite size) | exact corner state of the semi-infinite corner |
| V_d = 0 | each state shared by two opposite corners | Fig. 6(b, d) |
| trivial phase (u = 2, w = 4) | no corner states | P = (0, 0) |

## ✍️ Exercises

1. **Smaller flakes.** Call `flake_spectrum` with 5 × 5 and 3 × 3 cells.
   <details><summary>Solution</summary>Still 8 corner states each. 5 × 5 (200 states): ±4.5025, ±2.5062, ±1.5044,
   ±0.5044. 3 × 3 (72 states): ±4.5421, ±2.6044, ±1.5719, ±0.5649. The deviation from the on-site energies
   grows as the corners come closer.</details>
2. **No column potential.** Remove V<sub>d</sub><sup>x</sup>: on-site energies 3, −1, −3, 1, −3, 1, 3, −1.
   <details><summary>Solution</summary>Opposite corners are now equivalent: each corner state is shared equally by
   two opposite corners (`check.py`: weight ratio 1). The corners can no longer be addressed one by one.</details>
3. **The trivial phase.** Swap the hoppings: intracell 4, intercell 2.
   <details><summary>Solution</summary>No corner states (`check.py`, the "trivial phase" line): the strong bonds
   are now inside the cells, and no site is left dangling at the corners.</details>

## 🔗 What comes next

* [Lesson 2.10](../27_landauer_edge_transport): edge channels connected to leads.
* [Lesson 4.22](../24_2d_multiferroic): the bulk of the 2D topological multiferroic.
* [Lesson 4.21](../23_spin_resolved_polarization): the 1D version, spin-resolved polarization.
