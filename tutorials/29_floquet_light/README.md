# 29 · Floquet engineering with light

> **Lesson 3.4** · level 3, nonlinear, light, lab · ⏱ 45 minutes · 💡 light → 🧲 magnons, ⚡ electrons
> **Before:** [lesson 3.3](../07_light) (dc photocurrents of magnons) · **Next:** [lesson 3.5](../43_photogalvanic_shift_injection) (shift and injection currents)

## 🎯 What you will learn

* how a time-periodic drive is replaced by a static effective Hamiltonian when the photon energy is large;
* why circularly polarized light acts like a Haldane (or DMI) term and gives Chern bands, with the sign of the
  helicity, while linear light does not;
* dynamical localization: every bond shrinks by a Bessel function;
* to use `[floquet]`, which makes every other table (`[bulk]`, `[ribbon]`, ...) run on the driven model.

**Publications:** T. Oka and H. Aoki, PRB **79**, 081406 (2009) (graphene); S. A. Owerre, J. Phys. Commun. **1**,
021002 (2017) and its Corrigendum, **2**, 109501 (2018) (magnons); T. Kitagawa, T. Oka, A. Brataas, L. Fu and
E. Demler, PRB **84**, 235108 (2011).

## 📐 The physics, step by step

**1. The undriven magnet.** The honeycomb ferromagnet of lesson 1.1 without DMI (J < 0 in Qinetic's +J S·S
convention, S = 1/2):

$$
H = J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j + J'\sum_{\langle\langle ij\rangle\rangle}\mathbf S_i\cdot\mathbf S_j - B\sum_i S^z_i .
$$

Its two magnon bands touch at K (a Dirac cone, E = 2.05 for both) and have no Berry curvature to speak of: no
thermal Hall effect.

**2. Light as a phase on every bond.** For electrons the vector potential enters as a Peierls phase,
t<sub>ij</sub> → t<sub>ij</sub>e<sup>iqA(t)·d<sub>ij</sub></sup>. For magnons, the moving magnetic moment gμ<sub>B</sub> in an electric
field picks up the Aharonov–Casher phase (F. Meier and D. Loss, PRL **90**, 167204 (2003)):

$$
\theta_{ij}(t) = \frac{g\mu_B}{\hbar c^2}\int_i^j \big(\mathbf E(t)\times\hat z\big)\cdot d\mathbf r ,
$$

which is a Peierls phase with **A** = (gμ<sub>B</sub>/ħc²) **E** × ẑ. Circular light: A(t) = A₀(cos ωt, ±sin ωt).

**3. Floquet theorem and the high-frequency expansion.** H(t + 2π/ω) = H(t), so the states are Floquet states with
quasienergies. Write H(t) = Σ<sub>m</sub> H<sub>m</sub>e<sup>imωt</sup>. When ω exceeds the bandwidth, the stroboscopic
dynamics is that of a static Hamiltonian (A. Eckardt and E. Anisimovas, NJP **17**, 093039 (2015); M. Bukov,
L. D'Alessio and A. Polkovnikov, Adv. Phys. **64**, 139 (2015)):

$$
H_{\rm eff} = H_0 + \sum_{m>0}\frac{[H_m, H_{-m}]}{m\,\omega} + O(1/\omega^2) .
$$

For a Peierls phase on a bond d, the harmonics are Bessel functions: H<sub>m</sub> carries J<sub>m</sub>(A₀|d|) e<sup>imφ<sub>d</sub></sup>.

**4. Dynamical localization.** H₀ is the time average: every bond is multiplied by J₀(A₀|d|) < 1. At k = 0 the
magnon energy is B plus the exchange that the drive removes:

$$
E(\Gamma) = B + 3|J|S\,\big(1-J_0(A_0)\big) + 6|J'|S\,\big(1-J_0(\sqrt3 A_0)\big) .
$$

**5. A Haldane term from the commutator.** [H₁, H₋₁] connects next-nearest neighbours (two bonds in a row) with a
phase that is opposite for the two helicities, like the Haldane flux (or the DMI of lesson 1.1). It vanishes for
linear light. It opens a gap at K and K′ of, to leading order in A₀ (Owerre 2017; Oka and Aoki 2009 for graphene),

$$
\Delta_K^{\rm magnon} = \frac{2(vA_0)^2}{\omega},\quad v = \tfrac32|J|S ;\qquad
\Delta_K^{\rm graphene} = \frac{9t^2A_0^2}{2\omega} .
$$

The bands get Chern numbers ±1, and a thermal Hall effect appears whose sign follows the helicity.

**6. In the package.** `models.floquet.effective_model` builds H<sub>eff</sub> from the Fourier harmonics of every
bond (`mmax = 3`, 64 time steps); `quasienergies` gives the exact Floquet spectrum in Sambe space, against which the
1/ω² error of H<sub>eff</sub> is checked. The Floquet bands are filled as in equilibrium: that presumes a weak coupling
to a bath. The model needs no pairing (fermions, or collinear ferromagnets).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[lattice]` | honeycomb, nearest-neighbour distance 1, `spins = [1, 1]` | A₀ is a phase per unit of this length |
| `[[interaction]]` × 2 | J = −1 (shell 1), J′ = −0.1 (shell 2) | no DMI: the topology comes only from the light |
| `[field]` | `Bz = 0.1` | the gap at Γ before the drive |
| `[floquet]` `omega` | `5.0`, above the magnon bandwidth 6\|J\|S = 3 | below the bandwidth the expansion fails (exercise 4) |
| `[floquet]` `A0` | `0.6`: eA₀/ħ (electrons) or gμ<sub>B</sub>E₀/(ħc²) (magnons), per unit length | the gap grows as A₀² only for small A₀ |
| `[floquet]` `polarization` | `"left"`; `"right"`; `"linear"` with `angle = ...` | linear light gives no Chern bands |
| `[bulk]` | κ<sub>xy</sub> on the driven model, `N = 90` | every other table also runs on H<sub>eff</sub> |

## ▶️ Run it

```bash
qkt check tutorials/29_floquet_light/input.toml     # Chern numbers of the driven bands
qkt run   tutorials/29_floquet_light/input.toml -o results/tutorial_29
python tutorials/29_floquet_light/check.py results/tutorial_29
```

**What `qkt check` tells you** (for the driven model):

```
stable     : yes (min eigenvalue of H(k) = 0.3077)
chern      : +1, -1  (increasing energy)
magnons    : gap = 0.307686, top of the band = 3.0437 (energy units of the input)
```

The gap at Γ went from B = 0.1 to 0.3077 (dynamical localization, step 4), and the bands are now topological.

**What `bulk.json` holds** (κ<sub>xy</sub> = `linear_heat_gradient.hall`, per cell):

```
T = 0.2  linear_heat_gradient.hall = -0.00069857366
T = 0.5  linear_heat_gradient.hall = -0.032501941
T = 1  linear_heat_gradient.hall = -0.07582057
```

**What to look at in `bulk_heat.png`:** κ<sub>xy</sub>(T) of a magnet that has none without light.

![heat-current coefficients of the driven magnet vs temperature](../../docs/images/tutorial_29_bulk_heat.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic.inputs import config as C
from qinetic.models import floquet as FQ

cfg = C.load("tutorials/29_floquet_light/input.toml"); cfg.pop("floquet")
m0 = C.model_from_config(cfg)                                   # the undriven magnet
K = (m0.lattice.b1 + m0.lattice.b2) / 3
m = FQ.effective_model(m0, omega=5.0, A0=0.1, polarization="left")
print(np.diff(np.linalg.eigvalsh(m.H(K))))                      # [0.00224368]; 2 (v A0)^2 / omega = 0.00225
eps = FQ.quasienergies(m0, K, 5.0, 0.1, "left", M=8)["eps"]     # the exact Floquet spectrum
```

## 📏 Convergence and common mistakes

* **The expansion parameter** is (bandwidth)/ω. `check.py` measures the error of H<sub>eff</sub> against the exact
  quasienergies: it drops by 4.11 when ω doubles (6 → 12), the 1/ω² of the next order.
* **Linear light and the Chern numbers.** With linear light the Dirac points move but stay gapless, and Chern
  numbers are not defined. `qkt check` does not notice that here (exercise 2): trust κ<sub>xy</sub> = 0 and the
  sum rule ΣC = 0, not the printed numbers.
* **k grid.** `qkt run` and the Python interface with another grid offset give κ<sub>xy</sub>(0.5) = −0.0325019 and
  −0.0324938 on 90 × 90.
* **Heating.** A real drive also absorbs energy; H<sub>eff</sub> with equilibrium occupations ignores that.

## 🧪 From the model to a real experiment

For electrons, A₀a = eE₀a/(ħω) (the field amplitude E₀ = ωA): the light-induced anomalous Hall effect of graphene
was measured with strong mid-infrared pulses by J. W. McIver *et al.*, Nat. Phys. **16**, 38 (2020). For magnons the
Aharonov–Casher phase is relativistically small: λ = gμ<sub>B</sub>/(ħc²) = 1.95 × 10⁻⁶ m⁻¹ per V/m
(`experiments/photocurrent_detection.py`), so even E₀ = 10⁸ V/m on a 4 Å bond gives A₀ ≈ 8 × 10⁻⁸, and the gap
goes as A₀². The A₀ = 0.6 of this lesson is a model value; a measurable magnon Floquet gap needs a stronger,
magnetoelectric coupling.

## 📊 Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| magnons, A₀ = 0.1: gap at K | 2.244 × 10⁻³ | 2(vA₀)²/ω = 2.250 × 10⁻³ |
| magnons: E(Γ) | 0.30769 | B + 3J₁S(1−J₀(A₀)) + 6J₂S(1−J₀(√3A₀)) |
| magnons: Chern, left / right | (+1, −1) / (−1, +1) | helicity |
| magnons: κ_xy, right / left / linear | −1 / 1 / 0 (ratio) | |
| graphene: gap at K, K′ | 4.487 × 10⁻³ | 9t²A₀²/2ω = 4.5 × 10⁻³ |
| graphene: \|σ_xy\| | 0.9985 e²/h | 1 |
| graphene, linear light | gapless | |
| H_eff vs exact quasienergies | error ∝ 1/ω² (ratio 4.11 for ω → 2ω) | 4 |

```
magnons, A0 = 0.1: photo-induced gap at K                      0.00224368             0.00225  ok   (2 (v A0)^2 / omega, leading order)
graphene, A0 = 0.5: |sigma_xy| (e^2/h), mu in the gap            0.998454                   1  ok   (|C| = 1)
H_eff vs exact quasienergies: error(6) / error(12)                4.11298                   4  ok   (next order is 1/omega^2)
```

## ✍️ Exercises

1. **Helicity.** `polarization = "right"`. What changes in `qkt check` and in κ<sub>xy</sub>?
   <details><summary>Solution</summary><code>chern : -1, +1</code>, and κ<sub>xy</sub> = +0.000699, +0.0325, +0.0758:
   exactly the opposite of left. The gap at Γ (0.307686) is the same: it comes from H₀, which does not know the
   helicity.</details>
2. **Linear light.** `polarization = "linear"`. Look at `qkt check`, at κ<sub>xy</sub>, and at E(K) from Python.
   <details><summary>Solution</summary>κ<sub>xy</sub> ≈ 10⁻¹⁷: no Hall effect. <code>qkt check</code> prints
   <code>chern : -1, +0</code>, which cannot be right: Chern numbers of all bands add up to zero. The two bands
   are split at K (E = 1.9976, 2.0639) because the Dirac point has moved away from K, but they still touch: minimizing the
   gap from Python gives 9 × 10⁻¹⁶ at a distance 0.048 from K. No Chern number exists and the printed values are meaningless.</details>
3. **A₀².** Compute the gap at K for A₀ = 0.1, 0.2, 0.3, 0.6 at ω = 5 and compare with 2(vA₀)²/ω.
   <details><summary>Solution</summary>0.002244, 0.008899, 0.019743, 0.073120 against 0.00225, 0.009, 0.02025,
   0.081. Leading order is good for small A₀; at A₀ = 0.6 the Bessel functions already reduce the gap by 10 %.</details>
4. **1/ω.** `omega = 10.0`, then `omega = 2.0`.
   <details><summary>Solution</summary>At A₀ = 0.6 the gap at K is 0.03656 (ω = 10), half of 0.07312 (ω = 5). At
   ω = 2 the formula gives 0.1828, but ω is now below the bandwidth 6|J|S = 3: light can be absorbed by real
   transitions and the high-frequency expansion no longer describes the system, even though
   <code>qkt check</code> still prints Chern numbers. E(Γ) = 0.307686 for every ω: dynamical localization is a
   property of H₀ alone.</details>
5. **Dynamical localization by hand.** With J₀(0.6) = 0.912005 and J₀(0.6√3) = 0.747687, compute E(Γ).
   <details><summary>Solution</summary>0.1 + 1.5 × 0.087995 + 0.3 × 0.252313 = 0.307687, the gap printed by
   <code>qkt check</code> (0.307686).</details>

## 🔗 What comes next

* [Lesson 3.5](../43_photogalvanic_shift_injection): light at resonance, absorbed across a gap, drives dc currents
  in electrons.
* [Lesson 2.4](../10_finite_geometries): put the driven model in a ribbon (`[ribbon]`) and look for the chiral edge
  magnons that the Chern numbers promise.
* [Lesson 1.4](../02_thermal_hall): the thermal Hall effect of the DMI magnet, for comparison.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_29_bands.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_29_bulk_heat.png)
<!-- /figures -->
