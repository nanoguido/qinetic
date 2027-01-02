# 17 · Python API

> **Lesson 1.3** · level 1, first steps · ⏱ 30 minutes · 🐍 Python
> **Before:** [lesson 1.2](../04_lattices_and_orders) (lattices and orders) · **Next:** [lesson 1.4](../02_thermal_hall) (thermal Hall effect)

## 🎯 What you will learn

* to use Qinetic from Python: load an input file, edit it like a dictionary, build the model and a k grid;
* to get band energies, Chern numbers and the thermal Hall conductivity without writing files;
* to sweep a parameter in a loop, and to reuse one k grid for many temperatures;
* to check convergence in the k grid yourself.

**Publication:** S. A. Owerre, J. Appl. Phys. **120**, 043903 (2016), Eqs. (9) and (12): the honeycomb
ferromagnet of lesson 1.1, with the DMI strength D swept.

## 📐 The physics, step by step

The model and the bands are those of lesson 1.1 (Owerre, Eqs. (1)–(4)); here only the pieces the Python objects
hold are recalled.

**1. The model.** `config.model_from_config(cfg)` returns the quadratic bosonic Hamiltonian: the Bloch matrix
H(**k**) (`m["H"](k)`), the metric η (identity for a ferromagnet, diag(1, −1) blocks for the Bogoliubov
problem of an antiferromagnet, lesson 2.1) and the lattice.

**2. The grid.** `QKTGrid(m, N)` diagonalizes η H(**k**) on a uniform N × N grid of the Brillouin zone (steps
**b**<sub>1</sub>/N and **b**<sub>2</sub>/N). It keeps the energies ε<sub>n**k**</sub> (`g.L`),
the eigenvectors, the velocities ∂H/∂**k** and the cell area (`g.cell_area`).

**3. Chern numbers** (Owerre, Eq. (9)): C<sub>n</sub> = (1/2π)∫<sub>BZ</sub>Ω<sub>n</sub> d²k, with the Berry
curvature written without derivatives of the eigenvectors (Xiao, Chang and Niu, Rev. Mod. Phys. **82**, 1959
(2010), Sec. I, Eq. (1.13)):

$$
\Omega_n(\mathbf k) = i\sum_{m\neq n}\frac{\langle n|\partial_{k_x}H|m\rangle\langle m|\partial_{k_y}H|n\rangle - (x\leftrightarrow y)}{(\varepsilon_n-\varepsilon_m)^2} .
$$

**4. Thermal Hall conductivity** (Owerre, Eq. (12); lesson 1.4):

$$
\kappa_{xy} = -\frac{k_B^2T}{\hbar}\sum_n\int_{\rm BZ}\frac{d^2k}{(2\pi)^2}\,c_2\big(\rho(\varepsilon_{n\mathbf k})\big)\,\Omega_n(\mathbf k) .
$$

`responses.linear(g, T, "heat", "gradient")` returns it per unit cell (k<sub>B</sub> = ħ = 1). The grid holds
everything that does not depend on T, so a loop over temperatures costs almost nothing.

**5. What D does.** D sets the gap at K (6√3 DS, lesson 1.1) and the size of Ω near K. As long as it does not pass
through zero, the Chern numbers stay (−1, +1) while κ<sub>xy</sub> grows with D.

## 🧾 The input, line by line (`input.toml`)

The input file only describes the magnet (no calculation tables): `api.py` does the rest.

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]` | the honeycomb ferromagnet of lesson 1.1, S = 1/2 | |
| `[[interaction]]` ×3 | J = −1 (shell 1), J′ = −0.1 (shell 2), D = 0.1 (shell 2) | in Python they are `cfg["interaction"][0]`, `[1]`, `[2]`, in file order |
| `[field]` | `Bz = 0.1` | `cfg["field"]["Bz"]` |

## ▶️ Run it

```bash
python tutorials/17_python_api/api.py       # D = 0.05, 0.1, 0.2: kappa_xy and Chern numbers
python tutorials/17_python_api/check.py     # the same against Eq. (12), and the figure
```

**What `api.py` prints:**

```
D = 0.05   kappa_xy = 0.068971   Chern = [-1, 1]
D = 0.10   kappa_xy = 0.100950   Chern = [-1, 1]
D = 0.20   kappa_xy = 0.136997   Chern = [-1, 1]
```

κ<sub>xy</sub> per unit area at k<sub>B</sub>T = 1 grows with D; the Chern numbers do not move.

![κ_xy(D) from the Python loop of `api.py` (points) against Owerre's Eq. (12) (dashed).](../../docs/images/tutorial_17_kappa_vs_D.png)

κ<sub>xy</sub>(D) from the Python loop of `api.py` (points) against Owerre's Eq. (12) (dashed).

## 🐍 The Python interface

This is the core of the lesson. Every line below was run as printed; the outputs are in the comments.

```python
import numpy as np
from qinetic import QKTGrid, responses, analysis
from qinetic.inputs import config

cfg = config.load("tutorials/17_python_api/input.toml")   # checked, units converted, a plain dict
print(cfg["interaction"][2])          # {'type': 'dmi', 'D': 0.1, 'shell': 2}
m = config.model_from_config(cfg)     # the model: m["H"](k), m["metric"], m["lattice"]
g = QKTGrid(m, N=60)                  # 60 x 60 grid, diagonalized once
print(g.L.shape, round(g.cell_area, 6))   # (60, 60, 2) 2.598076   (grid index i, j, band)
print(round(float(g.L.min()), 6), round(float(g.L.max()), 6))   # 0.1 3.1   (bottom, top)
print(np.round(analysis.chern_numbers(g), 6))   # [-1.  1.]
r = responses.linear(g, 1.0, "heat", "gradient")
print(sorted(r))                      # ['drude_xx', 'hall', 'hall_local']
print(r["hall"] / g.cell_area)        # 0.10095   kappa_xy per unit area at T = 1
```

* `hall` is the transport κ<sub>xy</sub> (the magnetization current removed, lesson 1.4), `hall_local` the value
  before that correction (0.113692 here), `drude_xx` is κ<sub>xx</sub>/τ.
* Edit the dict and rebuild: `cfg["interaction"][2]["D"] = 0.2`, then `config.model_from_config(cfg)`.
* The Bloch matrix at any **k**: `m["H"](k[None, :])[0]`. The corners of the band path:
  `from qinetic.cli.main import high_symmetry_points; pts, labels = high_symmetry_points(m["lattice"])`.
* `responses.second_order(g, T, "heat", "gradient")` gives the second-order tensors (lesson 3.1) and
  `responses.light(g, omega, pol, T)` the DC photocurrents (lesson 3.3). The same functions are behind `qkt run`.
* Nothing is written to disk unless you do it: use the numbers with your own plotting or fitting code.

## 📏 Convergence and common mistakes

* **Check convergence in N yourself.** For this model, κ<sub>xy</sub>(T = 1) is 0.1009503 at N = 20 and 0.1009499
  from N = 30 to 120; at T = 0.2 it is 1.3256 × 10<sup>−3</sup> for every N from 20 to 120. The curvature is
  smooth because the gap at K (0.52) is large. Small gaps, low T or zero modes need more points.
* **Per cell or per area.** `responses.linear` returns coefficients per unit cell. Divide by `g.cell_area` to
  compare with formulas per unit area.
* **Build the grid once.** The diagonalization is the expensive part. Five temperatures on one 90 × 90 grid take
  about 2 s here; rebuilding the grid for each T would repeat the work.
* **Interaction index.** `cfg["interaction"][i]` follows the order of the `[[interaction]]` tables in the file.
  Reorder the file and the index changes.

## 🧪 From the model to a material

As in lesson 1.1, energies are in units of J. `config.load` converts physical units when the file has `[units]`
(lesson 1.2), so the same Python code works with meV and kelvin. The honeycomb ferromagnet CrI₃ is the usual
material for this model (L. Chen *et al.*, Phys. Rev. X **8**, 041028 (2018), lesson 1.1).

## 📊 Comparison with the publication (`check.py`)

| D | 0.05 | 0.1 | 0.2 |
|---|---|---|---|
| κ_xy at T = 1, Qinetic = Eq. (12) | 0.068971 | 0.10095 | 0.13700 |
| \|C\| | 1, 1 | 1, 1 | 1, 1 |

## ✍️ Exercises

1. **Field sweep.** Set `cfg["field"]["Bz"]` to 0.05, 0.1, 0.3, 0.5 and 1.0 and compute κ<sub>xy</sub> at T = 1.
   <details><summary>Solution</summary>0.102501, 0.100950, 0.094655, 0.088286, 0.072579. The field lifts the whole
   spectrum (h<sub>0</sub> in lesson 1.1) without changing the Berry curvature, so fewer magnons are thermally
   excited and κ<sub>xy</sub> falls.</details>
2. **Sign of D.** Compute the Chern numbers and κ<sub>xy</sub>(T = 1) for D = +0.1 and D = −0.1.
   <details><summary>Solution</summary>D = 0.1: C = [−1, 1], κ<sub>xy</sub> = 0.100950. D = −0.1: C = [1, −1],
   κ<sub>xy</sub> = −0.100950. Reversing D reverses Ω everywhere (h<sub>z</sub> → −h<sub>z</sub>), so both flip
   sign.</details>
3. **Convergence.** Compute κ<sub>xy</sub> at T = 1 and T = 0.2 for N = 20, 30, 60, 90, 120.
   <details><summary>Solution</summary>T = 1: 0.1009503 (N = 20), then 0.1009499 for N = 30 to 120. T = 0.2:
   1.3256 × 10<sup>−3</sup> for all N. Chern numbers [−1, 1] on every grid. This model converges fast; lower T
   and smaller gaps need larger N.</details>
4. **The gap at K without `qkt bands`.** Diagonalize `m["H"]` at the corners Γ, M, K returned by
   `high_symmetry_points`. Compare the gap at K with 6√3 DS.
   <details><summary>Solution</summary>Γ: energies 0.1 and 3.1. M: 1.5 and 2.5. K = (1.2092, 2.094395): 1.790192
   and 2.309808, gap 0.519615 = 6√3 × 0.1 × 0.5.</details>
5. **J′ changes κ<sub>xy</sub>, not the gap.** Set J′ = −0.3 (`cfg["interaction"][1]["J"]`). What happens to the
   gap at K and to κ<sub>xy</sub>(T = 1)?
   <details><summary>Solution</summary>The gap at K stays 0.519615, but κ<sub>xy</sub> drops from 0.100950 to
   0.075475. J′ enters h<sub>0</sub>(**k**): it does not change Ω, but it changes the band energies and so the
   Bose weights c<sub>2</sub>(ρ) in Eq. (12).</details>

## 🔗 What comes next

* [Lesson 1.4](../02_thermal_hall): the physics of κ<sub>xy</sub>, and the magnetization current behind `hall`
  and `hall_local`.
* [Lesson 2.4](../10_finite_geometries): ribbons and flakes, also from Python.
* [Lesson 4.24](../44_parameter_fitting): fitting couplings to data, with these functions inside a least-squares
  loop.
