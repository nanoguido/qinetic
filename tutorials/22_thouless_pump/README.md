# 22 · Thouless pump

> **Lesson 2.6** · level 2, linear response and topology · ⏱ 30 minutes · ⚡ electrons
> **Before:** [lesson 2.5](../20_polarization_wilson_loops) (polarization and Wilson loops) · **Next:** [lesson 2.7](../21_phonon_hall_chirality) (phonon Hall effect)

## 🎯 What you will learn

* to move charge with no bias, only by cycling the Hamiltonian slowly;
* why the charge pumped per cycle is an integer: a Chern number on the (k, φ) torus;
* to write a parameter cycle in the input (`[pump]`, `vary`), and to follow the polarization P(φ);
* when the quantization holds (a gap along the whole cycle) and what decides the sign.

**Publications:** D. J. Thouless, Phys. Rev. B **27**, 6083 (1983); M. J. Rice and E. J. Mele, Phys. Rev. Lett.
**49**, 1455 (1982); experiments: M. Lohse *et al.*, Nat. Phys. **12**, 350 (2016); S. Nakajima *et al.*, Nat. Phys.
**12**, 296 (2016).

## 📐 The physics, step by step

Textbook background: J. K. Asbóth, L. Oroszlány and A. Pályi, *A Short Course on Topological Insulators*, Lecture
Notes in Physics **919** (Springer, 2016), Ch. 4 (adiabatic charge pumping, Rice–Mele model) and Ch. 5 (current
operator and particle pumping).

**1. The Rice–Mele chain.** Two sites per cell, an intracell hopping v (A → B), an intercell hopping w (B → A of
the next cell) and a staggered potential ±Δ (Rice and Mele 1982):

$$
H(k) = \begin{pmatrix}\Delta & -v - w e^{-ik}\\ -v - w e^{ik} & -\Delta\end{pmatrix}
$$

(the 2 × 2 matrix written in `check.py`). The gap closes only at v = w, Δ = 0.

**2. A cycle.** v = 1 + ½ cos φ, w = 1 − ½ cos φ, Δ = ½ sin φ. As φ goes from 0 to 2π the point (v − w, Δ)
goes around the gapless point once, and the gap stays open (its smallest value is 0.5).

**3. Polarization along the cycle.** The polarization of the filled band, P(φ) = γ(φ)/2π (lesson 2.5, King-Smith and
Vanderbilt), is defined mod 1, but it can be followed continuously in φ. The pumped charge per cycle is

$$
Q = P(2\pi) - P(0) = \frac{1}{2\pi}\int_0^{2\pi}\!d\varphi\int_{-\pi}^{\pi}\!dk\;\Omega_{\varphi k},
$$

the Chern number of the band on the (k, φ) torus (Thouless 1983): an integer, the same invariant as in the quantum
Hall effect of lesson 1.5, with φ playing the role of k<sub>y</sub>.

**4. Adiabatic.** The result assumes the cycle is slow compared with the gap, and that the gap never closes. A loop
that does not encircle the gapless point has Q = 0; running the loop backwards gives −Q.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | fermions, `mu = 0.0` | half filling: the lower band is filled |
| `[lattice]` | a chain along x: `a1 = [1, 0]`, sites at x = 0 and 0.5 | `a2` only completes the 2D lattice |
| `[[onsite]]`, `[[hopping]]` | the φ = 0 point: Δ = 0, v = 1.5, w = 0.5 | these values are used by `qkt check` and `qkt bands` |
| `[pump]` `steps = 48`, `N = [60, 1]` | 48 values of φ, a k grid of 60 × 1 | a chain: one k<sub>y</sub> |
| `[pump]` `vary` | each entry sets one number of the input, located by `path`, to x(φ) = offset + cos·cos φ + sin·sin φ | `"hopping.0.bonds.0.4"`: table `hopping`, entry 0, bond 0, element 4 (the amplitude) |

```toml
vary = [{ path = "hopping.0.bonds.0.4", offset = -1.0, cos = -0.5 },   # v = 1 + 0.5 cos phi
        { path = "hopping.0.bonds.1.4", offset = -1.0, cos = 0.5 },    # w = 1 - 0.5 cos phi
        { path = "onsite.0.eps", sin = 0.5 },                          # +Delta on A
        { path = "onsite.1.eps", sin = -0.5 }]                         # -Delta on B
```

## ▶️ Run it

```bash
qkt run tutorials/22_thouless_pump/input.toml          # -> results/tutorial_22/pump.csv, pump.json
python tutorials/22_thouless_pump/check.py results/tutorial_22
```

**What `qkt check` and `qkt run` tell you:**

```
bands      : -2 to 2 from mu; mu in a gap (insulator)
chern      : +0, +0  (increasing energy)
polarization: +0.2500, +0.0000  (filled bands, units of the charge times a1, a2; mod 1)
[pump] 48 steps, direction a1: pumped charge per cycle Q = +1.000000  (smallest gap to mu along the cycle 0.5)
```

At φ = 0 (v > w) the Wannier centre is at 0.25, the middle of the strong A–B bond; after one cycle one electron has
crossed every cell.

**What to look at.** `pump.csv` (φ, P, gap): P starts at 0.25 and ends at 1.25. `pump.json`:
`"Q": 0.9999999999999998`, `"min_gap": 0.49999999999999956`.

![Polarization over one pump cycle (`pump.csv`): it advances by exactly one cell, Q = 1.](../../docs/images/tutorial_22_pumped_polarization.png)

Polarization over one pump cycle (`pump.csv`): it advances by exactly one cell, Q = 1.

## 🐍 The same from Python

```python
import copy
import numpy as np
from qinetic import QKTGrid, analysis as AN
from qinetic.inputs import config

cfg = config.load("tutorials/22_thouless_pump/input.toml")
grids = []
for phi in 2 * np.pi * np.arange(24) / 24:
    c = copy.deepcopy(cfg)
    c["hopping"][0]["bonds"][0][4] = -(1 + 0.5 * np.cos(phi))     # v
    c["hopping"][0]["bonds"][1][4] = -(1 - 0.5 * np.cos(phi))     # w
    c["onsite"][0]["eps"], c["onsite"][1]["eps"] = 0.5 * np.sin(phi), -0.5 * np.sin(phi)
    grids.append(QKTGrid(config.model_from_config(c), N=(60, 1)))
r = AN.thouless_pump(grids, bands=[0])
print(r["P"][:4], r["Q"])     # [0.25 0.275447 0.302335 0.33307] 1.0
```

For bosons (magnons, phonons) give `bands = [...]` in `[pump]` or here: the same Wilson-loop machinery follows a
bosonic band group.

## 📏 Convergence and common mistakes

* **Steps.** P is followed from one φ to the next by the smallest step mod 1. The steps must be small enough that P
  changes by much less than ½ between them; 12 steps still give Q = 1.000000 here (exercise 3).
* **The gap must stay open.** `min_gap` in `pump.json` is the smallest |E − μ| along the cycle. If it goes to zero,
  Q is not defined. A loop that passes close to the gapless point is still quantized, but needs a slower drive in a
  real experiment (exercise 4).

## 🧪 From the model to a material

A toy model: energies in units of the mean hopping. Thouless pumps have been realized with ultracold atoms in
optical superlattices, for bosons (Lohse *et al.* 2016) and for fermions (Nakajima *et al.* 2016), where the
superlattice phase plays the role of φ and the pumped charge is measured from the displacement of the atomic cloud
after each cycle.

## 📊 Comparison (`check.py`)

| quantity | Qinetic | independent |
|---|---|---|
| pumped charge per cycle | +1 | Q = C<sub>φk</sub> = −C<sub>kφ</sub>: the Chern number of a 2 × 2 H(k, φ) written in check.py is C<sub>kφ</sub> = −1 |
| P(φ = 0) | 0.25 | middle of the strong bond |

## ✍️ Exercises

1. **Run it backwards.** Swap the signs of the two `sin` entries.
   <details><summary>Solution</summary><code>Q = -1.000000</code>, with the same smallest gap 0.5: the loop runs the
   other way around the gapless point.</details>
2. **A loop that does not encircle.** Use `offset = -1.5, cos = -0.2` for v and `offset = -0.5, cos = 0.2` for w.
   <details><summary>Solution</summary><code>Q = +0.000000</code>, smallest gap 0.6: v stays above w along the
   whole loop, so it never goes around v = w, Δ = 0.</details>
3. **Fewer steps.** Set `steps = 12`.
   <details><summary>Solution</summary><code>"Q": 1.0</code>: still quantized. P changes smoothly along this cycle,
   so 12 steps are enough to follow it.</details>
4. **Close to the gap closing.** Use `cos = -1.0` and `cos = 1.0` for v and w and `sin = ±0.05` for Δ.
   <details><summary>Solution</summary>Q = 0.9999999999999996 and <code>min_gap = 0.05</code>: the loop still
   encircles the gapless point, so Q = 1, but the gap along it is ten times smaller. An experiment would have to go
   ten times slower to stay adiabatic.</details>

## 🔗 What comes next

* [Lesson 2.7](../21_phonon_hall_chirality): Chern numbers for phonons.
* [Lesson 4.21](../23_spin_resolved_polarization): a spin-resolved polarization and a spin pump in a 1D multiferroic.
* [Lesson 2.10](../27_landauer_edge_transport): quantized transport through edge channels.
