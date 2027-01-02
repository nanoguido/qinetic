# 15 · Lock-in detection of a nonlinear thermal response (2ω)

> **Lesson 3.9** · level 3, nonlinear, light, lab · ⏱ 45 minutes · 🔬 virtual experiment (🧲 magnons)
> **Before:** [lesson 3.8](../14_edge_accumulation) (edge spin accumulation) · **Next:** [lesson 3.10](../16_thz_photodetection) (THz photodetection)

## 🎯 What you will learn

* why a heater driven at frequency ω makes a second-order thermal signal at 2ω, and how a lock-in separates it
  from the much larger linear one;
* how the response tensor of lesson 3.1 becomes a temperature difference in a real bar: the heat equation with
  adiabatic edges;
* the three laws that identify a second-order signal: (ΔT)², the geometry factor W/l², and the crystal angle
  (sin 3θ in a C₃ crystal);
* what the phase (quadrature) of a lock-in signal tells about the heat capacity of the bar.

**Publication:** Y. Hirata, T. Kikkawa, H. Arisawa and E. Saitoh, arXiv:2507.03249 (2025), "Nonlinear Seebeck
effect in Ni₈₁Fe₁₉|Pt at room temperature": the 2ω signal scales as (ΔT)² (Fig. 3b) and the normalised signal as
1/l (Fig. 4d). Here the same lock-in analysis is applied to a thermal Hall bar of monolayer MnPS₃ (parameters of
Cheng, Okamoto and Xiao, PRL **117**, 217202 (2016)).

## 📐 The physics, from the response tensor to the lock-in reading

**1. The nonlinear heat current.** A PT-symmetric antiferromagnet has no linear thermal Hall effect, but its
second-order heat current can be transverse (lesson 3.1, in the convention of `engines/responses.py`):

$$
j_c = -\kappa_{cb}\,\partial_bT \;-\; \sum_n \tau^n\kappa^{(n)}_{c;ab}\,\partial_aT\,\partial_bT .
$$

In a film of thickness t the sheet quantities are K = tκ and K₂ = t Σ τⁿκ⁽ⁿ⁾.

**2. The heat equation of the bar.** A bar [0, l] × [0, W] with a heater at one end, the other end held at the bath
temperature T₀, and the long edges adiabatic: the normal component of the total heat current vanishes. With
v = T − T₀ and the sheet heat capacity c (heat conduction: H. S. Carslaw and J. C. Jaeger, *Conduction of Heat in
Solids*, 2nd ed. (1959), Ch. 1):

$$
c\,\partial_t v + \nabla\cdot\mathbf j = p(\mathbf r, t),\qquad
j_c = -K_{cb}\partial_b v - K_{2,c;ab}\,\partial_a v\,\partial_b v - \frac{dK_{cb}}{dT}\,v\,\partial_b v .
$$

The last term is the ordinary nonlinearity (κ depends on T): a background, not a gradient squared.

**3. Order by order in the heating power.** v = v₁ + v₂ + …, with v₁ linear in the power and v₂ quadratic:

$$
c\,\partial_t v_1 - \nabla\cdot(K\nabla v_1) = p,\qquad
c\,\partial_t v_2 - \nabla\cdot(K\nabla v_2) = -\nabla\cdot\mathbf j_2[v_1],\quad
\mathbf j_2 = -K_2:\nabla v_1\nabla v_1 - \frac{dK}{dT}\,v_1\nabla v_1 .
$$

The adiabatic edges turn the transverse part of j₂ into a transverse temperature difference ΔT<sub>⊥</sub>.

**4. Harmonics.** Heat at ω: p(t) = P₀ + P₁ cos ωt (a pure AC current at ω/2 in a resistor gives P₁ = P₀). Then v₁
has parts at 0 and ω only, and the product ∇v₁∇v₁ has a part at 2ω: **the 2ω signal is purely second order.**
A lock-in at 2ω reads it, with its phase; a lock-in at ω reads the linear ΔT<sub>∥</sub>(ω). The complex amplitudes
are peak values, phase referred to the heating power (an rms lock-in gives |X|/√2).

**5. The three laws.** Dimensional analysis of step 3: the transverse current is K₂(ΔT<sub>∥</sub>/l)², and it builds
ΔT<sub>⊥</sub> across the width W against K, so

$$
\Delta T_\perp(2\omega) \sim \frac{K_2}{K}\,\frac{W}{l^2}\,\Delta T_\parallel(\omega)^2 .
$$

The exponent 2 is the paper's (ΔT)² law; the factor W/l² is the closed-heat-circuit analogue of its 1/l law (the
1/l is for an open-circuit voltage; see `benchmarks/hirata2025_lockin_2omega/README.md`). Finally, the transverse
component of a rank-3 tensor in a crystal with C₃ symmetry (Neumann's principle, lesson 3.1; J. F. Nye, *Physical
Properties of Crystals* (1957), Ch. 1) depends on the angle θ between the bar and the crystal x axis as a trefoil:
ΔT<sub>⊥</sub> ∝ sin 3θ, zero at 0° and 60°.

**6. The phase.** The heat capacity delays the bar: at frequency ω, the thermal diffusion length
√(κ/Cω) must be long compared with l for a quasi-static response. The `_imag` parts measure the lag; they grow
with l and with ω (exercise 4).

The module docstring of `src/qinetic/experiments/lockin_2omega.py` has the full formulation, the drives and the
finite-element discretization.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` … `[anisotropy]` | MnPS₃ (as in lesson 3.8): J₁ = 1.54, J₂ = 0.14, J₃ = 0.36, D = 0.21, K = −0.00215 meV | PT-symmetric: no linear Hall signal, only the 2ω one |
| `[units]` | `energy_meV = 1.0`, `length_A = 3.5`, `layer_spacing_A = 6.5` | the layer spacing turns sheet coefficients into bulk ones |
| `[[experiment]] type = "lockin"` | `N` (k grid), `T` (K), `tau`, `length_um`, `width_um`, `thickness_nm` | `N = 40` is coarse: it sets the size of K₂, not the laws |
| `nx`, `ny` | finite-element grid of the bar | keep the element shape when you change `length_um` (table 4 doubles `nx`) |
| `current_uA`, `frequency_Hz` | AC heater current (no DC bias); frequency of the heating power (default 13 Hz) | the heater power goes as I² |
| `angles` | a `{start, stop, num}` range or a list, degrees | table 1 scans 0–120° |
| `kappa_phonon` | phonon background, W/m/K (default 1.0) | carries most of the heat and sets ΔT<sub>∥</sub> |

Table 1 scans the angle at 20 µA; tables 2 and 3 repeat 30° at 10 and 40 µA; table 4 doubles the length.

## ▶️ Run it

```bash
qkt check tutorials/15_lockin_2omega/input.toml
qkt run tutorials/15_lockin_2omega/input.toml -o results/tutorial_15      # about 2 s
python tutorials/15_lockin_2omega/check.py results/tutorial_15
```

**What `qkt check` tells you:** `chern : +0, +0` and `magnons : gap = 0.49515, top of the band = 13.8366`.

**What `experiment_1_lockin.json` holds** (K, lock-in amplitudes; quadrature parts in `*_imag`):

```
  angles (9,) = [  0.  15.  30.  45.  60.  75.  90. 105. 120.]
  dT_perp_2w (9,) = [ 9.998074e-16 -1.771588e-08 -2.505403e-08 -1.771588e-08 -9.985995e-16  1.771588e-08  2.505403e-08  1.771588e-08 -4.996797e-16]
  dT_perp_2w_imag (9,) = [-1.769982e-16  3.136335e-09  4.435447e-09  3.136335e-09  1.767843e-16 -3.136334e-09 -4.435447e-09 -3.136335e-09  8.845514e-17]
  dT_par_w (9,) = [0.380011 0.380011 0.380011 0.380011 0.380011 0.380011 0.380011 0.380011 0.380011]
  dT_par_w_imag (9,) = [-0.032783 -0.032783 -0.032783 -0.032783 -0.032783 -0.032783 -0.032783 -0.032783 -0.032783]
```

A linear signal of 0.38 K and a 2ω signal of 25 nK: seven orders of magnitude apart, which is why the lock-in is
needed. ΔT<sub>⊥</sub> = −A sin 3θ with A = 2.505 × 10⁻⁸ K; ΔT<sub>∥</sub> does not depend on the angle (the linear κ of a
C₃ crystal is isotropic).

**What to look at in `experiment_1_lockin.png`:** the trefoil, zero at 0°, 60°, 120°.

![2ω transverse signal vs bar angle](../../docs/images/tutorial_15_experiment_1_lockin.png)

## 🐍 The same from Python

```python
from qinetic.experiments import lockin_2omega as LK
help(LK)                  # the formulation above
help(LK.Heater)           # heaters with arbitrary waveforms (two-heater schemes)
```

`qkt run` builds the tensors with `tensors_from_engine` and solves the bar. The Python interface also takes
several heaters and DC biases, for example the two biased heaters of the paper's heater-phase law
sin²(φ/2) cos φ, which `benchmarks/hirata2025_lockin_2omega` checks.

## 📏 Convergence and common mistakes

* **The k grid.** ΔT<sub>⊥</sub>(30°) = −2.5054 × 10⁻⁸ K with N = 40 and −2.4993 × 10⁻⁸ K with N = 90: 0.2 %.
* **The bar grid.** Keep `nx`/`length_um` fixed when you change the length.
* **A DC bias on the heater** puts a linear part at 2ω too (the power then has a 2ω harmonic). The unbiased
  heater of `[[experiment]] lockin` avoids it; with biased heaters, subtract the AC-only signal.
* **Frequency.** Stay in the quasi-static regime (exercise 4); the engine coefficients are static
  (ωτ ≪ 1 always holds at lock-in frequencies).

## 🧪 From the model to a real experiment

A real measurement reads a thermocouple or a resistive thermometer at 2ω, with an rms lock-in (|X|/√2). The
signals here, tens of nK on a background of 0.4 K, need a noise floor well below the nK, so one usually measures
the voltage analogue (the nonlinear Seebeck effect of the paper) or uses a larger heating. The laws, not the size,
are what identifies a second-order signal: (ΔT)², the geometry, and the crystal angle.

## 📊 Comparison with the publication (`check.py`)

| law | Qinetic | publication |
|---|---|---|
| \|ΔT_⊥(2ω)\| vs \|ΔT_∥(ω)\|, 10/20/40 µA | exponent 2.000000 | (ΔT)², Fig. 3b |
| ΔT_⊥(2ω)/ΔT_∥(ω)² at l = 400 vs 200 µm | 0.25006 | (200/400)²: W/l², the Hall-bar analogue of the 1/l law of Fig. 4d |
| ΔT_⊥(2ω) vs bar angle (0–120°) | A sin 3θ, residual 6e-7 | C3 trefoil, zero at 0° and 60° |

The 1/l law of the paper is for an open-circuit longitudinal voltage. Its thermal analogue in a closed heat
circuit is not local, so the transverse W/l² law is used here (`benchmarks/hirata2025_lockin_2omega/README.md`).
The heater-phase law sin²(φ/2) cos φ of the paper needs two biased heaters. That is not an input of
`[[experiment]] lockin` (one unbiased heater); the benchmark checks it with the Python interface.

```
exponent of |dT_perp(2w)| vs |dT_par(w)|                   2            2  ok   (V_2w ~ (Delta T)^2, Fig. 3b)
[dT_perp/dT_par^2](l = 400 um) / (l = 200 um)       0.250057         0.25  ok   (W/l^2 (analogue of Fig. 4d))
trefoil: max |residual of A sin(3 theta)| / |A|  5.70554e-07            0  ok   (C3 + PT: K2 ~ sin 3 theta)
signal at 30 deg / signal at 90 deg                       -1           -1  ok   (sin 3 theta)
```

## ✍️ Exercises

1. **The (ΔT)² law by hand.** From tables 1–3 at 30°, how do ΔT<sub>∥</sub> and ΔT<sub>⊥</sub> scale with the current?
   <details><summary>Solution</summary>ΔT<sub>∥</sub> = 0.095003, 0.380011, 1.520043 K at 10, 20, 40 µA: ×4 per doubling
   (power ∝ I²). ΔT<sub>⊥</sub> = −1.5659 × 10⁻⁹, −2.5054 × 10⁻⁸, −4.0086 × 10⁻⁷ K: ×16 per doubling, i.e.
   ΔT<sub>⊥</sub> ∝ ΔT<sub>∥</sub>², ∝ I⁴.</details>
2. **A longer bar.** Table 4 has l = 400 µm. Check the W/l² law.
   <details><summary>Solution</summary>ΔT<sub>⊥</sub>/ΔT<sub>∥</sub>² = 2.5054 × 10⁻⁸/0.380011² = 1.735 × 10⁻⁷ K⁻¹ at 200 µm and
   1.7702 × 10⁻⁸/0.680104² = 3.83 × 10⁻⁸ K⁻¹ at 400 µm (real parts). The ratio is 0.22; with the complex amplitudes,
   as <code>check.py</code> uses them, it is 0.250057 = (200/400)². The longer bar lags more (ΔT<sub>∥</sub> has a
   quadrature part of −0.232 K), so the phase must be kept.</details>
3. **Temperature and background.** At 20 µA and 30°, run T = 10 K, T = 50 K, and `kappa_phonon = 0.1`.
   <details><summary>Solution</summary>T = 10 K: ΔT<sub>⊥</sub> = −5.8846 × 10⁻⁸ K (ΔT<sub>∥</sub> = 0.6625 K). T = 50 K:
   −5.4783 × 10⁻⁹ K (0.3056 K). κ<sub>phonon</sub> = 0.1 W/m/K: −1.2934 × 10⁻⁷ K (0.6569 K). A smaller background
   makes ΔT<sub>∥</sub> larger and K₂/K larger: both help.</details>
4. **Out of the quasi-static regime.** `frequency_Hz = 1000.0`.
   <details><summary>Solution</summary>ΔT<sub>∥</sub> = 0.015208 − 0.079724i K: much smaller, and mostly out of phase.
   ΔT<sub>⊥</sub> even changes sign (+1.095 × 10⁻⁹ K): the bar no longer follows the heater, and the lock-in phase is
   needed to interpret anything. Stay at low frequency (13 Hz here).</details>
5. **The trefoil.** Why is ΔT<sub>∥</sub>(ω) the same at every angle, while ΔT<sub>⊥</sub>(2ω) goes as sin 3θ?
   <details><summary>Solution</summary>A rank-2 tensor in a C₃ crystal is isotropic in the plane, so the linear
   conduction does not see the angle. The rank-3 K₂ has one independent trefoil component in C₃ (plus the
   mirror of the magnetic point group), which rotates as 3θ. The run: 0 at 0°, 60°, 120° (10⁻¹⁵ K, numerical
   zero), ±2.505 × 10⁻⁸ K at 30° and 90°.</details>

## 🔗 What comes next

* [Lesson 3.10](../16_thz_photodetection): a second-order response used as a detector of THz light.
* [Lesson 3.16](../59_electron_transport_experiments): the electronic nonlinear Hall effect read at 2ω.
* [Lesson 3.1](../05_second_order): where this K₂ comes from, and its symmetry analysis.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_15_bands.png)

**`experiment_1_lockin.png`**: virtual experiment 1 (lockin)

![virtual experiment 1 (lockin)](../../docs/images/tutorial_15_experiment_1_lockin.png)

**`experiment_2_lockin.png`**: virtual experiment 2 (lockin)

![virtual experiment 2 (lockin)](../../docs/images/tutorial_15_experiment_2_lockin.png)

**`experiment_3_lockin.png`**: virtual experiment 3 (lockin)

![virtual experiment 3 (lockin)](../../docs/images/tutorial_15_experiment_3_lockin.png)

**`experiment_4_lockin.png`**: virtual experiment 4 (lockin)

![virtual experiment 4 (lockin)](../../docs/images/tutorial_15_experiment_4_lockin.png)
<!-- /figures -->
