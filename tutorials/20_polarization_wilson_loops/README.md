# 20 · Polarization and Wilson loops

> **Lesson 2.5** · level 2, linear response and topology · ⏱ 40 minutes · ⚡ electrons
> **Before:** [lesson 2.4](../10_finite_geometries) (finite geometries) · **Next:** [lesson 2.6](../22_thouless_pump) (Thouless pump)

## 🎯 What you will learn

* that a band can be topologically non-trivial with zero Berry curvature and zero Chern number;
* the Zak phase of a band, and why it is the position of its Wannier centre: the polarization;
* to compute Wilson loops and hybrid Wannier centres, from `qkt check` and from Python;
* why the polarization is defined only modulo 1 and depends on the origin, while differences between phases do not.

**Publications:** F. Liu and K. Wakabayashi, Phys. Rev. Lett. **118**, 076803 (2017) (the 2D SSH model);
J. Zak, Phys. Rev. Lett. **62**, 2747 (1989).

## 📐 The physics, step by step

Textbook background: the SSH chain, the Berry phase and the polarization in J. K. Asbóth, L. Oroszlány and
A. Pályi, *A Short Course on Topological Insulators*, Lecture Notes in Physics **919** (Springer, 2016), Chs. 1 and
3; the modern theory of polarization in R. Resta, Rev. Mod. Phys. **66**, 899 (1994).

**1. The model.** Four sites per square cell, at (±¼, ±¼) around the cell centre; an intracell hopping v between
neighbours in the cell and an intercell hopping w to the next cell (Liu and Wakabayashi). Along each direction it
is a Su–Schrieffer–Heeger chain (W. P. Su, J. R. Schrieffer and A. J. Heeger, Phys. Rev. Lett. **42**, 1698
(1979)). The model has time reversal and inversion: the Berry curvature vanishes, and every Chern number is 0.

**2. The Zak phase.** For a band n and a fixed k<sub>y</sub>, the Berry phase along a closed path across the zone
in k<sub>x</sub> (Zak 1989),

$$
\gamma_n(k_y) = \oint dk_x\, A_{n,x}(\mathbf k),\qquad A_{n,x} = i\langle u_{n\mathbf k}|\partial_{k_x}u_{n\mathbf k}\rangle ,
$$

is gauge invariant modulo 2π. With inversion symmetry it can only be 0 or π.

**3. Polarization = Wannier centre.** γ<sub>n</sub>/2π is the position, in units of a, of the Wannier function of
band n along x (R. D. King-Smith and D. Vanderbilt, Phys. Rev. B **47**, 1651 (1993)):

$$
P_x = \frac{1}{2\pi}\,\frac{1}{L_y}\sum_{k_y}\gamma(k_y)\quad(\text{mod }1),
$$

and the same along y. For several bands the Berry phase becomes a Wilson loop (the path-ordered product of
overlaps), whose eigenphases are the hybrid Wannier centres.

**4. Two phases.** For v > w the Wannier centre of the lowest band sits at the cell centre, P = (0, 0). For
v < w it sits at the corner, P = (½, ½) (Liu and Wakabayashi). The only way between them is to close the gap.

**5. What "mod 1" means.** P is defined modulo one lattice vector (a charge can always be moved by one cell), and
it depends on the origin chosen for the sites. Here the sites are written relative to the cell centre, so P = 0
means "charge at the centre". A difference between two phases is independent of both choices.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `hamiltonian = "quadratic"`, `statistics = "fermi"`, `mu = -1.0` | μ in the lowest gap: only band 1 is filled |
| `[lattice]` | square cell, four sites at (±0.25, ±0.25) | centred on the cell: inversion symmetric |
| `[[hopping]]` intracell | four bonds with amplitude −0.3 (v = 0.3) | `[i, j, n1, n2, t]`, cell (0, 0) |
| `[[hopping]]` intercell | four bonds with amplitude −1.0 (w = 1) to cells (1, 0) and (0, 1) | |

## ▶️ Run it

```bash
qkt check tutorials/20_polarization_wilson_loops/input.toml       # prints Chern numbers and the polarization
qkt bands tutorials/20_polarization_wilson_loops/input.toml -o results/tutorial_20
python tutorials/20_polarization_wilson_loops/check.py results/tutorial_20
```

**What `qkt check` tells you:**

```
fermions   : mu = -1; energies measured from mu (bottom of the bands -1.6)
bands      : -1.6 to 3.6 from mu; mu in a gap (insulator)
chern      : +0, n/a, n/a, +0  (increasing energy; n/a: the band touches another one somewhere on the grid)
polarization: +0.5000, +0.5000  (filled bands, units of the charge times a1, a2; mod 1)
```

the filled band is isolated with C = 0; the two middle bands touch (their Chern numbers are not defined); the
polarization of the filled band is (½, ½).

**What to look at.** `topology.json` holds the Chern number of every isolated band (`null` where bands touch), the
filled bands, their polarization (0.49999999999999983 for both directions) and the winding of the Zak phase across
the zone, `zak_winding = [0, 0]`. A nonzero winding would mean a Chern band, and then P is undefined (lesson 1.5).

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_20_bands.png)
<!-- /figures -->

## 🐍 The same from Python

```python
import numpy as np
from qinetic import QKTGrid, analysis as AN
from qinetic.inputs import config

model = config.model_from_config(config.load("tutorials/20_polarization_wilson_loops/input.toml"))
g = QKTGrid(model, N=40, shift=0.37)
w = AN.wilson_loop(g, [0], direction=0)     # keys 'centres', 'k_perp'
print(np.ravel(w["centres"])[:5])           # [0.5 0.5 0.5 0.5 0.5]       hybrid Wannier centres vs k_y
print(np.ravel(AN.zak_phase(g, [0], direction=0))[:5])   # [3.141593 ...]  Berry phase pi
print(AN.polarization(g, [0], direction=1)["P"])         # 0.5   (the dict also has 'winding' and 'zak')
```

The same functions work for magnons and phonons: the metric η enters the overlaps. For a magnon Chern band the
winding equals the Chern number.

## 📏 Convergence and common mistakes

* **Isolated bands only.** The Wilson loop needs the bands of the group separated from the rest by a gap at every
  **k**. The filled band here is; the middle two are not.
* **Zak phase π or −π.** The list printed by `zak_phase` can contain −3.14159 as well as +3.14159: the same phase
  modulo 2π. Use `polarization(...)["P"]`, which is reduced mod 1.
* **Origin.** Moving all sites by (¼, ¼) changes P from (½, ½) to (−¼, −¼) (from Python): a shift of ¼ per filled
  band, mod 1. The origin is part of the statement.
* **A metal has no polarization.** With μ in a band (`mu = 0.0`), `qkt check` prints `mu crosses a band (metal)`
  and no polarization line.

## 🧪 From the model to a material

This is a toy model: energies in units of w, lengths in units of a. What carries over to real insulators is the
method: for the Wannier bands of a first-principles calculation (lesson 5.1) the same Wilson loops give the
electronic polarization and tell whether the charge sits on the atoms or between them.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | Liu–Wakabayashi |
|---|---|---|
| Chern number of the filled band | 0 | 0 |
| (P_x, P_y), v = 0.3 < w = 1 | (0.5, 0.5) | (½, ½) |

## ✍️ Exercises

1. **The trivial phase.** Swap v and w (intracell −1.0, intercell −0.3). What does `qkt check` print?
   <details><summary>Solution</summary><code>polarization: +0.0000, +0.0000</code>, with the same Chern numbers
   (+0, n/a, n/a, +0) and the same band range (−1.6 to 3.6 from μ). The spectrum cannot tell the two phases
   apart; the Wannier centre can. From Python, <code>AN.polarization</code> gives P = 0.0 in both directions and a
   Zak phase of 0.</details>
2. **Fill more.** Set `mu = 0.0`.
   <details><summary>Solution</summary><code>mu crosses a band (metal)</code> and no polarization: the Wilson loop
   of a partially filled band is not defined.</details>
3. **Hybrid Wannier centres.** From Python, print all 40 values of `w["centres"]` for v < w and for v > w.
   <details><summary>Solution</summary>0.5 for all 40 values of k<sub>y</sub> in the first case. In the second, 0 or 1, the same
   position mod 1. The centres are flat because the model separates into x and y chains. In a Chern
   band they would wind by an integer across the zone.</details>

## 🔗 What comes next

* [Lesson 2.6](../22_thouless_pump): let the polarization move, by one cell per cycle: the Thouless pump.
* [Lesson 2.9](../26_corner_states): corner states of a finite flake of a related model.
* [Lesson 4.21](../23_spin_resolved_polarization): spin-resolved polarization in a 1D multiferroic.
