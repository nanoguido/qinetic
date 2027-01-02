# 03 · Spin Nernst effect

> **Lesson 2.1** · level 2, linear response and topology · ⏱ 40 minutes · 🧲 magnons
> **Before:** [lesson 1.6](../11_neutron_scattering) (neutron scattering) · **Next:** [lesson 2.2](../09_field_sweep_spin_flop) (field sweep and spin flop)

## 🎯 What you will learn

* why the magnons of a Néel antiferromagnet need a Bogoliubov transformation, and what the metric η is;
* that the two magnon species of a collinear antiferromagnet carry opposite spin and opposite Berry curvature;
* why a temperature gradient then drives a transverse **spin** current but no transverse heat current;
* to compute the spin Nernst coefficient α<sup>s</sup><sub>xy</sub>(T) and to count magnons correctly in a Nambu
  basis.

**Publication:** V. A. Zyuzin and A. A. Kovalev, Phys. Rev. Lett. **117**, 217203 (2016), Eqs. (10), (13), (15):
honeycomb Néel antiferromagnet, S = 1, D = 0.1 J. Independently: R. Cheng, S. Okamoto and D. Xiao, Phys. Rev.
Lett. **117**, 217202 (2016).

## 📐 The physics, step by step

Textbook background: spin-wave theory of antiferromagnets in Auerbach, *Interacting Electrons and Quantum
Magnetism* (Springer, 1994), Ch. 11; the bosonic Bogoliubov problem in J. H. P. Colpa, Physica A **93**, 327
(1978); Berry curvature in Xiao, Chang and Niu, Rev. Mod. Phys. **82**, 1959 (2010).

**1. The model** (Zyuzin and Kovalev, Eq. (10)):

$$
H = J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j + \sum_{\langle\langle ij\rangle\rangle}\nu_{ij}D\,\hat z\cdot(\mathbf S_i\times\mathbf S_j),
\qquad J > 0,
$$

spins up on A, down on B. The DMI acts within each sublattice, like the one of lesson 1.1.

**2. Two species, one Bogoliubov problem each.** Holstein–Primakoff in the local frames gives a<sub>**k**</sub>
on A and b<sub>**k**</sub> on B, and the antiferromagnetic bond couples a<sub>**k**</sub> with
b<sup>†</sup><sub>−**k**</sub>. S<sup>z</sup> is conserved, so the Nambu problem splits into two 2 × 2 blocks,
(a<sub>**k**</sub>, b<sup>†</sup><sub>−**k**</sub>) and its partner, each diagonalized with the metric
η = diag(1, −1) (Colpa): T<sup>†</sup>ηT = η instead of T<sup>†</sup>T = 1. The eigenvalues of ηH(**k**) come in
pairs ±ε. The two magnons have energies (Zyuzin and Kovalev, Eq. (13))

$$
E_\pm(\mathbf k) = JS\left(\sqrt{9-|\gamma_{\mathbf k}|^2} \pm \Delta_{\mathbf k}\right),
$$

with γ<sub>**k**</sub> the nearest-neighbour sum and Δ<sub>**k**</sub> ∝ D odd in **k**: one species has
E(**k**), the other E(−**k**). They carry spin +ħ and −ħ.

**3. Opposite Berry curvature.** The two species have opposite Berry curvature (Eq. (16) of Zyuzin and Kovalev gives that of one species),
so the total Chern number is zero and `qkt check` prints `chern : +0, +0`. The heat Hall currents of the two species cancel.

**4. The spin Nernst coefficient** (Zyuzin and Kovalev, Eq. (15); Cheng, Okamoto and Xiao):

$$
\mathbf J_s = -\frac1V\sum_{\mathbf k}2\,\Omega(\mathbf k)\big[c_1(E_{\mathbf k}) - c_1(E_{-\mathbf k})\big]\,\nabla\chi
= -\alpha^s\,\nabla T,\qquad \chi = -\frac{T(\mathbf r)}{T},\qquad c_1(x) = \int_0^x \eta\,g'(\eta)\,d\eta ,
$$

with g the Bose function and Ω the curvature of one species. Each species is deflected to its own side; their
spins add up. α<sup>s</sup> is dimensionless in 2D (units of k<sub>B</sub>).
At low T only magnons near Γ matter and α<sup>s</sup><sub>xy</sub> ∝ D T⁴ (Eq. (17)).

**5. Counting magnons once.** Eq. (15) sums both blocks of the 4 × 4 Nambu Hamiltonian, which hold the same magnons
twice. Qinetic counts each magnon once, as Cheng, Okamoto and Xiao do, and gives exactly half of Eq. (15)
(`benchmarks/zyuzin2016_spin_nernst/README.md`).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 1.0` | energies and temperatures in units of JS |
| `[lattice]` | honeycomb written explicitly; `spins = [1, -1]` | the Néel order |
| `[[interaction]]` heisenberg | `J = 1.0`, `shell = 1` | J > 0: antiferromagnetic |
| `[[interaction]]` dmi | `D = 0.1`, `shell = 2` | same-sublattice bonds |
| `[calculation]` | `temperatures = [0.2, 0.5, 1.0, 2.0]` | |
| `[bulk]` | `N = 150`, `observables = ["spin"]`, `drives = ["gradient"]`, `orders = [1]` | `"spin"` is the S<sup>z</sup> current (axis `spin_axis` of `[model]`) |

No field and no anisotropy: the spectrum is gapless (a Goldstone mode at Γ).

## ▶️ Run it

```bash
qkt check tutorials/03_spin_nernst/input.toml
qkt run tutorials/03_spin_nernst/input.toml -o results/tutorial_03      # a few seconds
python tutorials/03_spin_nernst/check.py
```

**What `qkt check` tells you:**

```
stable     : yes (min eigenvalue of H(k) = -1.11e-15)
note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step
chern      : +0, +0  (particle bands, engine order)
magnons    : gap = 0.0925435, top of the band = 3.51816 (energy units of the input)
```

the Goldstone mode (so the grid is shifted and the "gap" is the lowest energy of that grid), zero Chern numbers, and
the top of the spectrum.

**What to look at.** `bulk_spin_gradient.csv`: `linear_hall` is α<sup>s</sup><sub>xy</sub> per cell; divided by the
cell area 3√3/2 it is the coefficient of the paper. At T = 1 it is −0.0075586 per cell, −2.9093 × 10<sup>−3</sup> per
area. `linear_drude_xx` is of order 10<sup>−16</sup>: no longitudinal spin Seebeck current, because the two species
(E(**k**) and E(−**k**), opposite spin) cancel.

![bulk spin coefficients vs temperature](../../docs/images/tutorial_03_bulk_spin.png)

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_03_bands.png)

**`bulk_spin.png`**: spin-current coefficients vs temperature (qkt run, [bulk])

![spin-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_03_bulk_spin.png)
<!-- /figures -->

## 🐍 The same from Python

```python
import numpy as np
from qinetic import QKTGrid, responses
from qinetic.inputs import config

m = config.model_from_config(config.load("tutorials/03_spin_nernst/input.toml"))
print(np.diag(m["metric"]))                        # [ 1. -1.]   the bosonic metric eta
g = QKTGrid(m, N=150, shift=0.5)                   # shifted grid: avoids k = 0 (Goldstone mode)
s = responses.linear(g, 1.0, "spin", "gradient")
h = responses.linear(g, 1.0, "heat", "gradient")
print(s["hall"] / g.cell_area)                     # -2.90932e-03   alpha^s_xy
print(s["drude_xx"], h["hall"])                    # -5.41e-16  5.84e-18   (both zero)
```

## 📏 Convergence and common mistakes

* **Goldstone mode.** The Bose function diverges at ε → 0; the shifted grid never samples k = 0, and the T⁴ law of
  Eq. (17) needs much finer grids than N = 150 (see the benchmark).
* **Transport vs local.** The magnetization-current correction (lesson 1.4) matters even more here: at T = 0.2,
  `hall_local` is +1.86 × 10<sup>−4</sup> per cell but `hall` is −3.07 × 10<sup>−5</sup>, of the opposite sign.
* **A factor 2.** Comparing with Eq. (15) directly gives a factor 2: it counts each magnon twice (step 5).
* **Fields and stability.** A field along the Néel axis of an isotropic antiferromagnet makes the collinear order
  unstable (exercise 4); add an easy-axis anisotropy, or let `qkt` relax the order (lesson 2.2).

## 🧪 From the model to a material

The honeycomb antiferromagnet MnPS₃ (S = 5/2, Néel order perpendicular to the layers) was the material proposed by
Cheng, Okamoto and Xiao. `benchmarks/cheng2016_spin_nernst/model.toml` has its couplings in meV (J₁–J₂–J₃, D₂, easy
axis); with `[units] energy_meV = 1.0`, temperatures from 5 K to 80 K and N = 300, α<sup>s</sup><sub>xy</sub>
changes sign with temperature, as in their Fig. 3. Measurements on MnPS₃ consistent with a magnon Nernst effect
were reported by Y. Shiomi, R. Takashima and E. Saitoh, Phys. Rev. B **96**, 134425 (2017).

## 📊 Comparison with the publication (`check.py`)

| T (units of JS) | 0.2 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| α^s_xy, Qinetic | −1.1823e-5 | −7.5894e-4 | −2.9093e-3 | −4.4331e-3 |
| Eq. (15) / 2 | −1.1823e-5 | −7.5894e-4 | −2.9093e-3 | −4.4331e-3 |

Tolerance 1e-3 (relative); `check.py` also verifies α<sup>s</sup><sub>xx</sub> = 0. The benchmark adds the T⁴ law
and the MnPS₃ model.

## ✍️ Exercises

1. **Twice the DMI.** Set `D = 0.2`. How does α<sup>s</sup><sub>xy</sub> change at T = 0.2 and T = 2?
   <details><summary>Solution</summary>Per cell: −3.0716 × 10<sup>−5</sup> → −7.3060 × 10<sup>−5</sup> at T = 0.2
   (× 2.38) and −0.011518 → −0.023493 at T = 2 (× 2.04). Roughly linear in D, as Eq. (17) says for T → 0; D
   also changes the energies (Δ<sub>**k**</sub> in Eq. (13); the top of the band moves from 3.518 to 4.037), so it is
   not exactly linear.</details>
2. **No heat Hall current.** Set `observables = ["spin", "heat"]`. What is κ<sub>xy</sub>?
   <details><summary>Solution</summary>κ<sub>xy</sub> (<code>linear_heat_gradient.hall</code>) is between
   1.5 × 10<sup>−18</sup> and 2.1 × 10<sup>−17</sup> per cell at all four temperatures: zero. κ<sub>xx</sub>/τ is
   finite (1.0591 at T = 1): the two species carry heat the same way but are deflected oppositely.</details>
3. **Local vs transport.** Compare `linear_hall` and `linear_hall_local` of the spin current at each T.
   <details><summary>Solution</summary>T = 0.2: −3.07 × 10<sup>−5</sup> vs +1.86 × 10<sup>−4</sup>; T = 1:
   −0.00756 vs +0.01578. The local current has the wrong sign: the spin magnetization current is larger than the
   transport current.</details>
4. **A field along the Néel axis.** Append `[field]` with `Bz = 0.02`. What does `qkt check` say?
   <details><summary>Solution</summary><code>input error: the magnon Hamiltonian is not positive (min eigenvalue
   -6.67e-05): the order given in [lattice] is not stable for these interactions (add anisotropy or a
   field?)</code>. Without anisotropy any field along z makes the spins flop into the plane; lesson 2.2 lets
   <code>qkt</code> find that order.</details>
5. **A ferromagnetic order with J > 0.** Set `spins = [1, 1]`.
   <details><summary>Solution</summary><code>the magnon Hamiltonian is not positive (min eigenvalue -6)</code>: the
   ferromagnetic state is not a minimum of an antiferromagnetic exchange.</details>

## 🔗 What comes next

* [Lesson 2.2](../09_field_sweep_spin_flop): an antiferromagnet in a field, where `qkt` finds the order itself.
* [Lesson 2.4](../10_finite_geometries): the same kind of Néel antiferromagnet in ribbons, tori and flakes.
* [Lesson 3.8](../14_edge_accumulation): the spin accumulation that the spin Nernst current builds up at the edges.
