# 21 · Phonon Hall effect and phonon angular momentum

> **Lesson 2.7** · level 2, linear response and topology · ⏱ 40 minutes · 🎵 phonons
> **Before:** [lesson 2.6](../22_thouless_pump) (Thouless pump) · **Next:** [lesson 2.8](../35_hbn_chiral_phonons) (chiral phonons of hBN)

## 🎯 What you will learn

* to write a phonon model: masses, polarizations, springs (`hamiltonian = "phonons"`);
* why phonons have no Berry curvature with time reversal, and how a Raman spin–phonon term gives them Chern bands;
* that the same κ<sub>xy</sub> machinery of magnons gives a phonon Hall effect;
* what the angular momentum of a phonon is, and why "mechanical" and "canonical" differ with a Raman term.

**Publications:** C. Strohm, G. L. J. A. Rikken and P. Wyder, Phys. Rev. Lett. **95**, 155901 (2005) (experiment);
L. Zhang, J. Ren, J.-S. Wang and B. Li, Phys. Rev. Lett. **105**, 225901 (2010) (Chern numbers); L. Zhang and
Q. Niu, Phys. Rev. Lett. **112**, 085503 (2014) (angular momentum).

## 📐 The physics, step by step

Textbook background: the harmonic crystal in Ashcroft & Mermin, *Solid State Physics* (1976), Chs. 22 (classical)
and 23 (quantum); Berry curvature of phonons in T. Qin, J. Zhou and J. Shi, Phys. Rev. B **86**, 104305 (2012).

**1. Phonons as bosons.** With displacements u and momenta p,
H = Σ p²/2m + ½ Σ u·Φ·u (Ashcroft & Mermin, Ch. 22). Each `[[force]]` shell gives a longitudinal spring along the
bond and a transverse one across it. In the variables (u, p) the problem is a quadratic bosonic form, and Qinetic
treats it with the same metric machinery as BdG magnons (lesson 2.1).

**2. Time reversal forbids a Hall effect.** Without magnetism, time reversal gives Ω<sub>n</sub>(−**k**) =
−Ω<sub>n</sub>(**k**): every Chern number and κ<sub>xy</sub> vanish.

**3. The Raman term.** A magnetic ion's spin couples to the rotation of its own displacement,
h·L<sup>z</sup> with L<sup>z</sup> = u<sub>x</sub>p<sub>y</sub> − u<sub>y</sub>p<sub>x</sub> (Zhang et al. 2010). In
Qinetic it is written in the gauge form

$$
H = \sum\frac{(\mathbf p - A\,\mathbf u)^2}{2} + \frac12\,\mathbf u\cdot D\,\mathbf u ,\qquad A = h\,J \text{ per site},
$$

(J the 2 × 2 rotation generator; mass-weighted variables), which stays positive for any h. It shifts a circularly
polarized mode of frequency ω to √(ω² + h²) ± h: at Γ the two acoustic modes split into 0 and 2h. It breaks time
reversal, the bands acquire Chern numbers (Zhang et al. 2010), and heat flows sideways.

**4. Phonon Hall conductivity.** Phonons are bosons without a chemical potential, so κ<sub>xy</sub> is the formula
of lesson 1.4 with the phonon bands and their Berry curvature (Qin, Zhou and Shi 2012).

**5. Phonon angular momentum** (Zhang and Niu 2014, Eq. (1)): each mode carries l<sub>n</sub>(**k**), and the crystal
holds J = Σ u × u̇ = Σ<sub>n**k**</sub> l<sub>n</sub>(n<sub>B</sub> + ½) in equilibrium. Without the Raman term
l<sub>n</sub> is odd in **k** and J = 0. With it, J ≠ 0 and odd in h. The velocity is then u̇ = p − A u, so the
mechanical J (u × u̇, the default) differs from the canonical Σ u × p (`definition="canonical"`) by h⟨u²⟩.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `hamiltonian = "phonons"` | no spins; no `statistics` (phonons are bosons) |
| `[lattice]` | `type = "honeycomb"` | |
| `[phonons]` | `masses = [1.0, 1.3]`, `directions = "xy"`, `raman = 0.1` | `"xy"`: in-plane motion only; `raman`: h, one value or one per site |
| `[[force]]` | `shell = 1`, `longitudinal = 1.0`, `transverse = 0.3` | spring constants in units of the first one |
| `[calculation]`, `[bulk]` | T = 0.2, 0.5, 1; `N = 96`, heat, gradient, linear | frequencies in units of √(k<sub>L</sub>/m) |

## ▶️ Run it

```bash
qkt bands tutorials/21_phonon_hall_chirality/input.toml -o results/tutorial_21
qkt run   tutorials/21_phonon_hall_chirality/input.toml -o results/tutorial_21
python tutorials/21_phonon_hall_chirality/check.py results/tutorial_21
```

**What `qkt check` tells you:**

```
stable     : yes (min eigenvalue of H(k) = -4.014e-16)
note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step
chern      : -1, +0, +0, +1  (particle bands, engine order)
bands      : gap = 0.00321987, top of the band = 1.95992 (energy units of the input)
```

the acoustic modes (zero at Γ, so a shifted grid), and the Chern numbers in engine order, from the highest band
down: from the lowest up they are (1, 0, 0, −1).

**What to look at.** `bands.png`: at Γ the four branches are at 0, 0.2 (= 2h), 1.760 and 1.960; the smallest gaps
between neighbouring bands on the path are 0.2, 0.17 and 0.13. `bulk.json`: κ<sub>xy</sub> per cell −0.064365,
−0.216977, −0.322202 at T = 0.2, 0.5, 1.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_21_bands.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_21_bulk_heat.png)
<!-- /figures -->

## 🐍 The same from Python

```python
from qinetic import QKTGrid, analysis as AN
from qinetic.inputs import config

model = config.model_from_config(config.load("tutorials/21_phonon_hall_chirality/input.toml"))
g = QKTGrid(model, N=48, shift=0.37)
r = AN.phonon_angular_momentum(g, T=0.5)        # keys: J, J_thermal, J_zero_point, definition, l
print(r["l"].shape, r["J"])                      # (48, 48, 4) 0.110131   l per k and band; J per cell (hbar)
print(AN.phonon_angular_momentum(g, T=0.5, definition="canonical")["J"])   # -0.638623   u x p
```

## 📏 Convergence and common mistakes

* **Acoustic modes.** The zero-frequency modes at Γ make the Berry curvature of the lowest bands sharp there. On
  the 60 × 60 grid of `qkt bands` the raw Chern number of one band is 1.0536 (`chern_raw` in `topology.json`),
  rounded to 1. `check.py` computes the Chern numbers with the lattice method of Fukui, Hatsugai and Suzuki (J.
  Phys. Soc. Jpn. **74**, 1674 (2005)), an integer on any grid that resolves the gaps.
* **Order of the bands.** `qkt check` lists bosonic BdG bands from the highest down; `check.py` and the paper go
  from the lowest up.
* **Mechanical vs canonical.** They coincide only at h = 0. The one that couples to rigid-body rotation (the
  Einstein–de Haas effect of Zhang and Niu) is the mechanical one.

## 🧪 From the model to a material

A model in units of the first spring constant and the mass of site A. The phonon Hall effect was discovered in the
paramagnetic garnet Tb₃Ga₅O₁₂ (Strohm, Rikken and Wyder 2005), where the Raman coupling of the Tb moments in a field
plays the role of h. To model a real crystal, use force constants from first principles (lesson 5.1, phonopy import) and h from the spin–phonon coupling of the ion.

## 📊 Comparison (`check.py`)

| quantity | check |
|---|---|
| Chern numbers | an independent calculation in check.py from the classical equations of motion q̈ + 2A q̇ + D q = 0 |
| κ_xy | full kinetic response = Matsumoto–Murakami band formula |
| J | zero at h = 0, odd in h |
| J at h = 0.1, T = 0.5: mechanical +0.1101, canonical −0.6386 | equal to the equations of motion: l_n = 2ω Re(q_n* × q̇_n) per quantum |

## ✍️ Exercises

1. **Reverse h.** Set `raman = -0.1`.
   <details><summary>Solution</summary><code>chern : +1, +0, +0, -1</code>, and κ<sub>xy</sub> = +0.064365,
   +0.216977, +0.322202: exactly opposite. The Raman term is the only source of broken time reversal, so
   everything odd under it flips.</details>
2. **Switch it off.** Set `raman = 0.0`.
   <details><summary>Solution</summary>All Chern numbers 0, and κ<sub>xy</sub> between 10<sup>−16</sup> and
   10<sup>−13</sup>: zero, as time reversal requires. κ<sub>xx</sub>/τ is finite (0.2088 at T = 1).</details>
3. **Raman on one sublattice.** Set `raman = [0.1, 0.0]`.
   <details><summary>Solution</summary><code>chern : -1, +1, -1, +1</code>, a different topological phase, and
   κ<sub>xy</sub> = −0.056243, −0.145144, −0.217843 at T = 0.2, 0.5, 1: smaller than with h on both sites.</details>
4. **A stronger Raman term.** Set `raman = 0.3`. What does `qkt check` print?
   <details><summary>Solution</summary><code>chern : +0, -1, +0, +1</code>: the Chern numbers changed between
   h = 0.1 and 0.3, so two bands touched in between. The top of the band is now 2.18129.</details>

## 🔗 What comes next

* [Lesson 2.8](../35_hbn_chiral_phonons): chiral phonons at the valleys of hBN, with no Raman term.
* [Lesson 4.1](../08_phonons_and_polarons): phonons coupled to magnons, magnon polarons.
* [Lesson 3.15](../58_phonon_transport_experiments): a virtual thermal Hall bar for phonons.
