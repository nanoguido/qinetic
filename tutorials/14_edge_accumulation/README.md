# 14 · Edge spin accumulation (magnon spin Nernst effect)

> **Lesson 3.8** · level 3, nonlinear, light, lab · ⏱ 45 minutes · 🔬 virtual experiment (🧲 magnons)
> **Before:** [lesson 3.7](../13_nonlocal_and_spin_seebeck) (nonlocal transport and spin Seebeck effect) · **Next:** [lesson 3.9](../15_lockin_2omega) (lock-in 2ω detection)

## 🎯 What you will learn

* how a transverse magnon spin current (the spin Nernst effect of lesson 2.1) turns into a spin accumulation at the
  edges of a bar;
* the spin diffusion equation with a relaxation length λ<sub>m</sub>, and its open-edge solution;
* how Pt strips on the edges absorb part of the spin current (back-flow) and convert it into a voltage;
* which quantities depend on the relaxation time τ and which do not.

**Publication:** H. Zhang and R. Cheng, Phys. Rev. Applied **16**, 034035 (2021), Eqs. (5) and (8), Fig. 3.
Magnet: monolayer MnPS₃ with the parameters of R. Cheng, S. Okamoto and D. Xiao, PRL **117**, 217202 (2016).

## 📐 The physics, from the spin current to the measured voltage

**1. The magnet and its spin Nernst effect.** A honeycomb Néel antiferromagnet with a next-nearest-neighbour DMI
(Cheng, Okamoto and Xiao 2016):

$$
H = J_1\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j + J_2\sum_{\langle\langle ij\rangle\rangle}\mathbf S_i\cdot\mathbf S_j
+ J_3\sum_{\langle\langle\langle ij\rangle\rangle\rangle}\mathbf S_i\cdot\mathbf S_j
+ D\sum_{\langle\langle ij\rangle\rangle}\nu_{ij}\,\hat z\cdot(\mathbf S_i\times\mathbf S_j) + K\sum_i (S^z_i)^2 .
$$

The two magnon species carry opposite spin and opposite Berry curvature; a temperature gradient ∂<sub>x</sub>T drives a
transverse spin current j<sub>y</sub> = α<sub>xy</sub>∂<sub>x</sub>T (lesson 2.1; Zyuzin and Kovalev, PRL **117**, 217203 (2016),
Eq. (15)). The engine computes α<sub>xy</sub> (the transport Hall coefficient), the magnon spin conductivity σ<sub>m</sub> and
the spin susceptibility χ from the bands, with `tau`.

**2. Spin diffusion across the bar.** The spin density s = χμ follows the magnon spin chemical potential μ. In a
bar of width w (y ∈ [−w/2, w/2]), in steady state (Zhang and Cheng; the chemical-potential formulation of
Cornelissen *et al.*, PRB **94**, 014412 (2016)):

$$
j_y = -\sigma_m\partial_y\mu + \alpha_{xy}\partial_xT,\qquad \partial_y j_y = -\frac{s}{\tau_s}
\quad\Longrightarrow\quad \mu'' = \frac{\mu}{\lambda_m^2},\qquad \lambda_m = \sqrt{D\tau_s},\quad D = \frac{\sigma_m}{\chi} .
$$

τ<sub>s</sub> is the magnon spin lifetime (processes that do not conserve spin), not the momentum relaxation time τ of
the engine.

**3. Open edges.** With no spin current through the edges (Zhang and Cheng, Eq. (8)):

$$
\mu(y) = \frac{\alpha_{xy}\partial_xT}{\sigma_m}\,\lambda_m\,\frac{\sinh(y/\lambda_m)}{\cosh(w/2\lambda_m)},\qquad
s(\pm w/2) = \pm\frac{\alpha_{xy}\partial_xT\,\lambda_m}{D}\,\tanh\frac{w}{2\lambda_m} .
$$

The accumulation is odd in y and saturates once w ≫ λ<sub>m</sub>.

**4. Pt strips on both edges.** Each edge now leaks a spin current into a metal of thickness d, spin diffusion length
λ<sub>e</sub> and conductivity σ<sub>c</sub>, through an interface conductance G<sub>s</sub>. The metal's own spin resistance is in
series with it:

$$
G_{\rm eff} = \frac{G_s}{1+G_sZ_e},\qquad Z_e = \frac{\lambda_e\coth(d/\lambda_e)}{\sigma_e},\qquad \sigma_e = \frac{\sigma_c}{4e^2} ,
$$

and the current through each edge is (Zhang and Cheng, Eq. (5))

$$
j(w/2) = \alpha_{xy}\partial_xT\,\frac{\eta_m}{\eta_m+\coth(w/2\lambda_m)\big(1+\eta_e\coth(d/\lambda_e)\big)},\qquad
\eta_m = \frac{G_s\lambda_m}{\sigma_m},\quad \eta_e = \frac{G_s\lambda_e}{\sigma_e} .
$$

(Zhang and Cheng split up and down magnons, so their η<sub>e</sub> is half of this one; see the convention table in
`benchmarks/zhang2021_edge_accumulation/README.md`.)

**5. The inverse spin Hall voltage.** The spin current, averaged over the metal thickness,
⟨j<sub>e</sub>⟩ = j (λ<sub>e</sub>/d) tanh(d/2λ<sub>e</sub>), gives an electric field along the strip (J. Sinova *et al.*, RMP **87**,
1213 (2015)); for a strip of length l, open circuit,

$$
V = \frac{2e\,\theta_{SH}}{\sigma_c}\,l\,\langle j_e\rangle .
$$

All of this, with signs and units, is written at the top of `src/qinetic/experiments/edge_accumulation.py`.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]`, `[[interaction]]`, `[anisotropy]` | MnPS₃: S = 5/2, J₁ = 1.54, J₂ = 0.14, J₃ = 0.36, D = 0.21, K = −0.00215 meV | `quantum_anisotropy = true`; the sign of D sets the sign of α<sub>xy</sub> |
| `[units]` | `energy_meV = 1.0`, `length_A = 3.5`, `layer_spacing_A = 6.5` | the layer spacing turns sheet coefficients into bulk ones |
| `[[experiment]] type = "edge"` | `T` (K), `tau`, `lambda_um`, `width_um`, `gradT_K_per_mm` | λ<sub>m</sub> and the contacts are inputs; α<sub>xy</sub>, σ<sub>m</sub>, χ come from the bands |
| `pt = {...}` | `G_s_over_chi` (the G of the paper, m/s), `thickness_nm`, `lambda_e_nm`, `sigma_c`, `theta_SH`, `length_mm` | without `pt` only the open-edge profile is computed |
| `N = 40` | k grid of the engine coefficients | coarse: fine for the laws below, converge it before trusting α<sub>xy</sub>(T) |

One table per bar width: 5, 1, 2 and 10 µm, with λ<sub>m</sub> = 1 µm.

## ▶️ Run it

```bash
qkt check tutorials/14_edge_accumulation/input.toml
qkt run tutorials/14_edge_accumulation/input.toml -o results/tutorial_14      # about 2 s
python tutorials/14_edge_accumulation/check.py results/tutorial_14
```

**What `qkt check` tells you:** `magnons : gap = 0.49515, top of the band = 13.8366` (meV): the anisotropy gap of
MnPS₃.

**What `experiment_1_edge.json` holds** (w = 5 µm, 20 K):

```
  T (1,) = [20.]
  alpha_xy (1,) = [4.266598e+15]
  V_ISHE (1,) = [2.803086e-12]
```

α<sub>xy</sub> in 1/(m s K) (a number current of spin 1), `profile[T][y]` in ħ/m³ (here up to ±6.86 × 10¹⁶), `y_m`,
and V<sub>ISHE</sub> in volts: 2.8 pV for 1 K/mm along a 4 mm strip.

**What to look at in `experiment_1_edge.png`:** the profile s(y), odd in y, flat in the middle and steep within
λ<sub>m</sub> of the edges.

![edge spin accumulation across a 5 µm bar](../../docs/images/tutorial_14_experiment_1_edge.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic.experiments import edge_accumulation as EA

lam, w = 1e-6, np.array([1e-6, 2e-6, 5e-6, 10e-6])
print(np.tanh(w / (2 * lam)) / np.tanh(5e-6 / (2 * lam)))    # s_edge(w)/s_edge(5 um): 0.468387 0.771927 1 1.01348
```

The module's functions (`coefficients_from_engine`, the open-edge and contact solutions) are what `qkt run` calls;
their arguments are documented in the module.

## 📏 Convergence and common mistakes

* **The k grid.** α<sub>xy</sub>(20 K) = 4.2666 × 10¹⁵ on 40 × 40 and 4.2697 × 10¹⁵ on 90 × 90: 0.07 %. Near the sign
  change (exercise 1) the relative error is larger.
* **τ and τ<sub>s</sub> are different times.** τ (engine) sets σ<sub>m</sub> and D; τ<sub>s</sub> enters only through λ<sub>m</sub>, an input.
* **The voltage is not proportional to the accumulation.** The Pt strips short part of it; Eq. (5) has the
  back-flow in the denominator.
* **Conventions of η<sub>e</sub>** differ by 2 between papers (step 4).

## 🧪 From the model to a real experiment

Y. Shiomi, R. Takashima and E. Saitoh, PRB **96**, 134425 (2017), measured a Pt voltage on MnPS₃ under a
temperature gradient, consistent with a magnon spin Nernst effect, and saw it change sign near 25 K. This model
gives a sign change of α<sub>xy</sub> between 30 and 35 K with D = 0.21 meV (exercise 1); a larger D moves it down
(exercise 2). The voltages here, picovolts for 1 K/mm, show why such measurements are hard: the signal must be
separated from the much larger thermoelectric background of the contacts.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | Zhang and Cheng |
|---|---|---|
| s(y)/s(w/2), w = 5λ_m | Eq. (8) to 1e-16, odd in y | sinh(y/λ_m)/sinh(w/2λ_m) (Fig. 3) |
| s_edge(1 µm)/s_edge(5 µm) | 0.468387 | tanh ratio, Eq. (8) |
| s_edge(2 µm)/s_edge(5 µm) | 0.771927 | 0.771927 |
| s_edge(10 µm)/s_edge(5 µm) | 1.01348 | 1.01348 |
| 1/V_ISHE vs coth(w/2λ_m), 4 widths | a straight line (deviation < 1e-15) | Eq. (5): 1/V ∝ η_m + coth(w/2λ_m)(1 + 2η_e coth(d/λ_e)) |

The paper splits up and down magnons, so its η_e is half of the package's (see the convention table in
`benchmarks/zhang2021_edge_accumulation/README.md`). The full Eq. (5) in w and d, its ballistic limit and Eq. (6)
are checked there with the Python interface.

```
max |s(y)/s(w/2) - Eq. (8)|, w = 5 um                                         1.11022e-16            0  ok   (Eq. (8))
s_edge(w = 1 um) / s_edge(w = 5 um)                                              0.468387     0.468387  ok   (Eq. (8): tanh(w/2l_m))
Eq. (5): max relative deviation of 1/V from a line in coth(w/2l_m), 4 widths  4.44089e-16            0  ok   (Eq. (5))
```

## ✍️ Exercises

1. **The sign change.** In the first table set `T = [10.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0]` and keep only
   that table. Where does α<sub>xy</sub> change sign? Repeat with `N = 90`.
   <details><summary>Solution</summary>α<sub>xy</sub> = 7.31 × 10¹⁴, 4.27 × 10¹⁵, 3.83 × 10¹⁵, 1.74 × 10¹⁵,
   −1.18 × 10¹⁵, −4.32 × 10¹⁵, −1.00 × 10¹⁶ 1/(m s K): the sign changes between 30 and 35 K, and V<sub>ISHE</sub> with it
   (1.15 pV at 30 K, −0.78 pV at 35 K). With N = 90 the numbers move by less than 0.5 % (1.7456 × 10¹⁵ and
   −1.1768 × 10¹⁵ at 30 and 35 K): the sign change stays between 30 and 35 K.</details>
2. **A stronger DMI.** `D = 0.3` (the value Shiomi *et al.* infer), same temperatures, `N = 90`.
   <details><summary>Solution</summary>α<sub>xy</sub> = 8.62 × 10¹⁴, 3.07 × 10¹⁵, 1.56 × 10¹⁵, −1.68 × 10¹⁵, … : the
   sign change moves down, between 25 and 30 K.</details>
3. **Twice τ.** `tau = "10 ps"`. What changes, and what does not?
   <details><summary>Solution</summary>α<sub>xy</sub> is unchanged (4.2666 × 10¹⁵ at 20 K): the spin Nernst current is
   intrinsic, a Berry-curvature effect. The largest accumulation halves (2.07 × 10¹⁷ → 1.03 × 10¹⁷ ħ/m³ over the
   temperature list), because D = σ<sub>m</sub>/χ doubles and s<sub>edge</sub> ∝ 1/D. The voltage drops only from 2.80 to
   2.64 pV at 20 K: with the Pt attached, the injected current is limited by the contacts as much as by the magnet.</details>
4. **The tanh law.** Predict s<sub>edge</sub>(w)/s<sub>edge</sub>(5 µm) for w = 1, 2, 10 µm with λ<sub>m</sub> = 1 µm.
   <details><summary>Solution</summary>tanh(w/2λ<sub>m</sub>)/tanh(2.5) = 0.468387, 0.771927, 1.01348, as
   <code>check.py</code> finds. Wider bars than a few λ<sub>m</sub> do not help.</details>

## 🔗 What comes next

* [Lesson 3.9](../15_lockin_2omega): how a second-order thermal response is separated from the linear one with a
  lock-in.
* [Lesson 4.10](../48_surface_interface_accumulation): accumulation at surfaces and interfaces in general, and the
  kinetic ribbon against drift diffusion.
* [Lesson 6.4](../65_wigner_interband_coherences): spin diffusion from the Wigner equation, with interband
  coherences.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_14_bands.png)

**`experiment_1_edge.png`**: virtual experiment 1 (edge)

![virtual experiment 1 (edge)](../../docs/images/tutorial_14_experiment_1_edge.png)

**`experiment_2_edge.png`**: virtual experiment 2 (edge)

![virtual experiment 2 (edge)](../../docs/images/tutorial_14_experiment_2_edge.png)

**`experiment_3_edge.png`**: virtual experiment 3 (edge)

![virtual experiment 3 (edge)](../../docs/images/tutorial_14_experiment_3_edge.png)

**`experiment_4_edge.png`**: virtual experiment 4 (edge)

![virtual experiment 4 (edge)](../../docs/images/tutorial_14_experiment_4_edge.png)
<!-- /figures -->
