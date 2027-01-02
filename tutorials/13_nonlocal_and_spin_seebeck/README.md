# 13 · Nonlocal transport and the spin Seebeck effect

> **Lesson 3.7** · level 3, nonlinear, light, lab · ⏱ 60 minutes (+ parts 2 and 3) · 🔬 virtual experiment (🧲 magnons)
> **Before:** [lesson 3.6](../12_nv_relaxometry) (NV relaxometry) · **Next:** [lesson 3.8](../14_edge_accumulation) (edge spin accumulation)

## 🎯 What you will learn

* the magnon chemical potential μ<sub>m</sub>: how it diffuses through a magnetic insulator and relaxes over λ<sub>m</sub>;
* how a Pt strip injects magnons (spin Hall effect) and how another one detects them (inverse spin Hall effect);
* the two classic signals: the **nonlocal** voltage between two strips, and the **longitudinal spin Seebeck
  effect** (LSSE) of a film under a temperature difference;
* how the engine's bulk coefficients σ<sub>m</sub> and L (from the bands, with a relaxation time) enter a device
  calculation in SI units;
* (parts 2 and 3) what a temperature-dependent τ does, and what a 3D YIG band changes.

**Publication:** L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees (CPBDW),
Phys. Rev. B **94**, 014412 (2016), Eqs. 30–32 and Table II; fit function of L. J. Cornelissen *et al.*, Nat. Phys.
**11**, 1022 (2015).

## 📐 The physics, from magnons to the measured voltage

**1. Magnon transport with a chemical potential.** Magnons are bosons whose number relaxes slowly compared with
their momentum and energy. Their occupation is then n<sub>B</sub>(ε − μ<sub>m</sub>), and the spin current (in charge
units, J = (2e/ħ)j<sub>s</sub>) obeys (CPBDW Eqs. 5–7, with magnon and phonon temperatures equal):

$$
\mathbf J = -\sigma_m\nabla\mu_m - \frac{L}{T}\nabla T,\qquad
\sigma_m\nabla^2\mu_m = \frac{\sigma_m}{\lambda_m^2}\,\mu_m - \frac{L}{T}\nabla^2 T .
$$

σ<sub>m</sub> is the magnon spin conductivity, L the bulk spin Seebeck coefficient, and λ<sub>m</sub> the distance over which
the magnon number relaxes.

**2. The bulk coefficients from the bands.** The engine gives the Boltzmann (Drude) sums of the linear responses of
lesson 1.4 (Ashcroft and Mermin, *Solid State Physics* (1976), Ch. 13), per relaxation time τ:

$$
\sigma_N = \frac{\tau}{V}\sum_{n\mathbf k} q_n^2\,v_{x}^2\Big(-\frac{\partial n_B}{\partial\varepsilon}\Big),\qquad
\sigma_m = 2e^2\sigma_N,\qquad L = 2eT\,\zeta_N ,
$$

with ζ<sub>N</sub> the same sum for a temperature gradient and q<sub>n</sub> = ±1 the spin of a magnon. The derivation and the
conversion are at the top of `src/qinetic/experiments/nonlocal_pt.py`. Here σ<sub>m</sub> = 9.9 × 10⁵ S/m and
L = 3.7 × 10³ A/m at 300 K with τ = 0.1 ps; λ<sub>m</sub> is an input.

**3. Injection by the spin Hall effect.** A charge current j<sub>c</sub> along a Pt strip of thickness t makes a spin
accumulation at its surface (spin Hall angle θ, spin relaxation length λ<sub>s</sub>; CPBDW Eqs. 1 and 20; for the spin
Hall effect itself, J. Sinova *et al.*, RMP **87**, 1213 (2015)):

$$
\mu_s = \frac{\theta\,j_c\,\lambda_s}{f\,\sigma_e}\,\tanh\frac{t}{2\lambda_s},\qquad f = \tfrac12 .
$$

It drives a spin current into the magnet through the interface conductance g<sub>s</sub>:
J<sub>int</sub> = g<sub>s</sub>(μ<sub>s</sub> − μ<sub>m</sub>).

**4. Detection by the inverse spin Hall effect.** A spin current J<sub>in</sub> entering a detector strip of length l
gives an open-circuit voltage (CPBDW Eqs. 21–22):

$$
\langle J\rangle = J_{\rm in}\,\frac{\lambda_s}{t}\tanh\frac{t}{2\lambda_s},\qquad E = \frac{\theta\,\langle J\rangle}{\sigma_e},\qquad V = E\,l .
$$

**5. The nonlocal signal.** The μ<sub>m</sub> injected under the first strip decays towards the second one. In the
one-dimensional limit (Cornelissen *et al.*, Nat. Phys. 2015)

$$
R(d) = \frac{C}{\lambda_m}\,\frac{e^{d/\lambda_m}}{1-e^{2d/\lambda_m}}\;\xrightarrow{d\gg\lambda_m}\;-\frac{C}{\lambda_m}e^{-d/\lambda_m} .
$$

The package solves the full cross-section (finite volumes, the two strips on a film of thickness 210 nm) and
`check.py` fits this form to get λ<sub>m</sub> back. The thermal signal R<sub>2ω</sub> (Joule heating of the injector, the
spin Seebeck effect at the boundaries) is computed too.

**6. The LSSE.** Substrate | magnet (thickness d) | Pt, with a temperature difference ΔT across the magnet. No spin
current at the substrate, J = Gμ<sub>m</sub> into the Pt. The 1D solution (CPBDW Eq. 30, with C = cosh(d/λ<sub>m</sub>),
S = sinh(d/λ<sub>m</sub>)):

$$
\sigma_{SSE} = \frac{g_s\lambda_s\lambda_m L\,\theta\,(C-1)}{t\,\sigma_e T\,\big[g_s\lambda_m C + \sigma_m(1+2g_s\lambda_s/\sigma_e)S\big]} .
$$

For d ≪ λ<sub>m</sub>, C − 1 ≈ d²/2λ<sub>m</sub>²: the signal grows as d². For d ≫ λ<sub>m</sub> it saturates (Eq. 32, the transparent
limit g<sub>s</sub>λ<sub>m</sub> ≫ σ<sub>m</sub>). The package keeps the finite Pt thickness, a factor tanh(t/2λ<sub>s</sub>) that Eq. 30
leaves out.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]`, `[[interaction]]` | a YIG stand-in: square ferromagnetic layers, S = 10 per cell, J = −0.3447 meV | the spin-wave stiffness of YIG, not its full band (part 3 does 3D) |
| `[field]` | `Bz = 0.0862` meV: a gap of about 1 K | the field must point along the spins |
| `[units]` | `energy_meV = 1.0`, `length_A = 12.376`, `layer_spacing_A = 12.376` | the layer spacing turns 2D sheet coefficients into 3D ones |
| `[[experiment]] type = "nonlocal"` | `T`, `tau`, `lambda_m_um`, `film_nm`, `distances_um` (centre to centre), `pt = {width_nm, thickness_nm, g_s}` | the other Pt constants are those of CPBDW Table II (σ<sub>e</sub> = 2 × 10⁶ S/m, λ<sub>s</sub> = 1.5 nm, θ = 0.11) |
| `[[experiment]] type = "spin_seebeck"` × 3 | films of 0.5, 0.25 and 200 µm under `pt = {thickness_nm, g_s}` | several tables of the same type are allowed |

## ▶️ Run it

```bash
qkt check tutorials/13_nonlocal_and_spin_seebeck/input.toml
qkt run tutorials/13_nonlocal_and_spin_seebeck/input.toml -o results/tutorial_13      # about 2 s
python tutorials/13_nonlocal_and_spin_seebeck/check.py results/tutorial_13
```

**What `qkt check` tells you:** `magnons : gap = 0.0862, top of the band = 27.6622`: the field is the gap, and
the band is wide (8|J|S), so at 300 K only its bottom is populated.

**What the experiment files hold:**

```
--- experiment_1_nonlocal.json
  d_m (6,) = [5.00e-06 1.00e-05 1.50e-05 2.00e-05 3.00e-05 4.25e-05]
  R_1w (6,) = [113.400349  49.925943  26.996511  15.437374   5.264186   1.391056]
  R_2w (6,) = [769576.646143 399562.163215 241633.799659 152828.666134  64691.451268  24531.100566]
  sigma_m = 988507
  lambda_m = 9.4e-06
  L = 3701.73
--- experiment_2_spin_seebeck.json
  sigma_sse (1,) = [1.433898e-10]
  V (1,) = [0.000287]
```

R<sub>1ω</sub> = V/I and R<sub>2ω</sub> = V/I² are per unit detector length (Ω/m and V/A²/m): a 10 µm strip at 5 µm gives
1.1 mΩ. σ<sub>SSE</sub> is in V/K (0.143 nV/K for the 0.5 µm film); V is the voltage for ΔT = 1 K along a 1 m strip
(the default length), i.e. the ISHE field in V/m per kelvin.

**What to look at in the figures:** the nonlocal signal falls over ~10 µm, exponentially at large d; the LSSE
coefficient of each film.

![nonlocal signal vs distance](../../docs/images/tutorial_13_experiment_1_nonlocal.png)

## 🐍 The same from Python

```python
from qinetic import QKTGrid
from qinetic.inputs import config as C
from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS

m = C.model_from_config(C.load("tutorials/13_nonlocal_and_spin_seebeck/input.toml"))
g = QKTGrid(m, N=60, shift=C.grid_shift(m))
b = NL.bulk_from_engine(g, 300.0, 1e-13, energy_unit=1.602176634e-22, length_unit=12.376e-10,
                        layer_spacing=12.376e-10)                    # sigma_m, L (SI), per tau = 0.1 ps
ch = b.channel(lambda_m=9.4e-6)                      # lambda_m is an input (as in the TOML)
pt = NL.PtContact(width=300e-9, thickness=7e-9, g_s=9.6e12)
print(NL.lateral_nonlocal(pt, pt, ch, 5e-6, 210e-9).R_per_length)   # 113.400 Ohm/m, as R_1w above
print(SS.lsse_1d(0.5e-6, ch, NL.PtContact(thickness=10e-9, g_s=9.6e12))["sigma_sse"])   # 1.43390e-10 V/K
```

## 📏 Convergence and common mistakes

* **λ<sub>m</sub> is an input here**, not a result: the Gilbert damping alone would give λ<sub>m</sub> ≈ 0.05 µm (part 2). Part 3
  and lessons 5.6–5.8 compute it.
* **σ<sub>m</sub> and L are proportional to τ**, the same τ for both: R<sub>1ω</sub> and σ<sub>SSE</sub> then follow (exercise 2).
* **The fit is symmetric in λ → −λ.** The Nat. Phys. form does not change sign with λ, so a free fit can land on
  −λ<sub>m</sub> (exercise 3). Read |λ|.
* **Magnetization direction.** The electrical signal R<sub>1ω</sub> is even in M; R<sub>2ω</sub> and the LSSE are odd (exercise 1).

## 🧪 From the model to a real experiment

The nonlocal geometry of this lesson is geometry B of CPBDW: a 210 nm YIG film, strips 300 nm × 7 nm, distances of
5–42.5 µm. The measured signals are lock-in voltages at 1ω (electrical injection, even in M) and 2ω (Joule heating,
odd in M). To compare with a device, multiply R<sub>1ω</sub> by the detector length and the injector current. The
stand-in magnet has the YIG stiffness but not its band structure: σ<sub>m</sub> = 9.9 × 10⁵ S/m against
5 × 10⁵ S/m in CPBDW Table I for 3D YIG, L = 3.7 × 10³ A/m against 1.6 × 10⁴ A/m. Parts 2 and 3 below, and
lessons 5.5–5.8, replace it by microscopic lifetimes and the real YIG bands.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | publication |
|---|---|---|
| nonlocal: decay length from the Nat. Phys. fit | 9.53 µm | λ_m = 9.4 µm |
| σ_SSE, film 0.25 / 0.5 / 200 µm | 0.0359 / 0.1434 / 100.42 nV/K | tanh(t/2λ_s) × Eq. 30, equal to 1e-6 |
| σ_SSE(0.5 µm)/σ_SSE(0.25 µm) | 3.995 | 4 (∝ d², d ≪ λ_m) |
| saturation | 100.4 nV/K | Eq. 32: 101.5 nV/K (transparent limit, 1 % off because g_s λ_m/σ_m ≈ 90) |

The factor tanh(t/2λ_s) is the finite Pt thickness, which Eq. 30 leaves out (t ≫ λ_s). The paper's 9.6 and 7.7 µV
injector accumulations, the SMR estimate and the closed 1D limits are checked in
`benchmarks/cornelissen2016_nonlocal_pt` (Python interface).

```
nonlocal: fitted decay length (um)                    9.53165          9.4  ok   (Nat. Phys. fit; input lambda_m)
sigma_SSE, film 0.5 um (nV/K)                         0.14339      0.14339  ok   (Eq. 30)
thin films: sigma_SSE(0.5 um) / sigma_SSE(0.25 um)    3.99529            4  ok   (~ d^2 for d << l_m)
saturation, thick film (nV/K)                         100.423      101.539  ok   (Eq. 32 (g_s l_m >> sigma_m))
```

## Part 2: temperature dependence

```bash
python tutorials/13_nonlocal_and_spin_seebeck/check_temperature.py results/tutorial_13      # ~30 min on 12 cores
```

First with a constant τ (top row): the engine's σ_m(T), the LSSE of three films with λ_m = 9.4 µm, and λ_m(T)
from Gilbert damping. Then with **microscopic lifetimes τ(E, T)** (bottom row): four scattering channels of the
same magnons (`engines.lifetimes`, `engines.channels`), summed with Matthiessen's rule and put inside the Drude sums
(`bulk_from_engine(g, T, tau)` with `tau(k, E)`):

| channel | what sets it |
|---|---|
| site impurities (Born) | n = 0.06 per cell, V₀ = 10 meV: the one fitted number (it places the peak) |
| Gilbert damping | 2αE, α = 10⁻³ |
| magnon–phonon | exchange striction dJ/dr = 0.2 meV/a, square-lattice phonons (LA up to 12 meV) in equilibrium |
| four-magnon | Born, Dyson vertex of the same ferromagnet (normal processes) |

```python
from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS
fs = [SS.rate_of_energy(states.E, channel.rates(states)) for channel in channels]   # Gamma_c(E) on a coarse grid
b = NL.bulk_from_engine(g, T, SS.tau_of_energy(fs, energy_unit), alpha_G=1e-3, **units)   # tau(k, E) inside
```

![Magnon conductivity, LSSE and relaxation length against temperature; channel rates; LSSE with microscopic τ(T)](../../docs/images/tutorial_13_temperature.png)

| quantity (`check_temperature.py`) | Qinetic | reference |
|---|---|---|
| ζT/σ at 0.5, 1, 2 K | to 0.04, 0.1, 0.3 % | 2D parabolic band: [2T Li₂(z) − Δ ln(1−z)] / [−ln(1−z)], z = e^{−Δ/T} |
| impurity rate, 2–8 meV magnons | 1.099 meV | 2πnV₀²ρ(E), exact square-lattice DOS: 1.096 meV |
| magnon–phonon rate, 300 K / 150 K (1–4 meV magnons) | 2.07 | 2 (classical phonons) |
| **thick film (1 mm): LSSE peak** | **77 K**, then down to 0.65 of the peak at 300 K | ~75 K (Kikkawa et al. 2015) |
| peak vs thickness: 1 mm, 50, 5, 0.5 µm | 77, 78, 113, 119 K | moves up in thinner films (Kikkawa et al. 2015, Fig. 7) |
| σ_m(5 K)/σ_m(300 K) | 0.010 (constant τ: 0.007) | 0.14 measured (YIG, Cornelissen et al. 2016) |
| λ_m(T), microscopic | 9.4 µm (300 K) → 12.3 µm (10–20 K) | 9.6 µm (293 K), 5.5 µm (30 K) |

**How the peak arises.** At low T the impurity rate dominates, τ is constant and the signal grows with the thermal
magnon population. Magnon–phonon and four-magnon scattering grow with T and overtake the impurities near 100 K:
τ falls and the signal falls with it. In a thin film the signal is limited by d/λ_m instead (σ_SSE ∝ d²/λ_m² for
d ≪ λ_m), which does not depend on τ, so the peak moves to higher T. This is the explanation of Kikkawa et al.
(2015).

**What does not match.** σ_m of YIG falls much less on cooling than here, and the measured λ_m decreases on cooling
while ours increases slightly. Both point to physics missing from this 2D stand-in: the 3D density of states, the
subthermal magnons that dominate the measured transport, and the true magnon-number relaxation. Gilbert damping
(α = 10⁻³) alone gives λ_m ≈ 0.05 µm; the measured 9.4 µm needs a number relaxation 4·10⁴ times weaker. That
strength is fixed by λ_m(300 K) = 9.4 µm; only its temperature dependence is microscopic.

## Part 3: a 3D YIG magnon branch

```bash
python tutorials/13_nonlocal_and_spin_seebeck/check_yig3d.py results/tutorial_13      # ~15 s
```

`experiments/yig_magnons.py` replaces the 2D stand-in by the 3D acoustic branch of YIG: ε = Δ + Dk² with
D = 8.458×10⁻⁴⁰ J m² (Cornelissen et al. 2016, Table II), the in-plane Kittel gap, and one mode per primitive cell (k_D = 0.40 Å⁻¹). The rates are
LA-phonon scattering through exchange striction (exact kinematics, c_L = 7.2 km/s), boundaries at the film
thickness, an optional elastic floor, and a Gilbert-form number relaxation. They go into 3D Boltzmann sums.

![σ_m, λ_m and LSSE of the 3D YIG model](../../docs/images/tutorial_13_yig3d.png)

| quantity | Qinetic | reference |
|---|---|---|
| constant τ: σ_m and L at 300 K | equal to 2·10⁻³ | CPBDW Table I closed forms |
| physical model (b = 3, 210 nm): σ_m(293 K) | 6.9×10⁷ S/m | 5.1×10⁵ S/m (Cornelissen, Shan, van Wees 2016) |
| physical model: σ_m(5 K)/σ_m(293 K) | 0.009 | 0.14 |
| fit (b, floor, α_mr to σ_m(293 K), σ_m(5 K), λ_m(293 K)): λ_m(30 K) | 41 µm | 5.5 ± 0.7 µm |
| fitted model: LSSE peak, 1 mm / 50 / 5 / 0.5 µm | 15 / 20 / 150 / 250 K | ~75 K for thick films, moving up in thinner ones (Kikkawa et al. 2015) |

**What does not match, and why.** With physical couplings the 3D model conducts far too well. Exchange-striction
scattering grows like k⁴, so it barely touches the subthermal magnons. Through the log(k_BT/Δ) of the gapped 3D
band these magnons carry most of σ_N. Reaching 5.1×10⁵ S/m takes b ≈ 2.6×10³, against b ~ 1–10 for exchange
striction. A much stronger channel is missing: candidates are four-magnon scattering, anisotropic magnetoelastic
(B₁, B₂) coupling and the optical magnon branches. With that fit, λ_m rises on cooling (the data fall to a minimum
at 30 K) and the thick-film LSSE peak sits at 15 K. The 3D band is the right starting point. Part 2's 2D model,
with its one fitted impurity rate, still places the LSSE peak better. [Tutorial 68](../68_realistic_yig_magnon_transport/README.md)
tests those candidates with literature couplings and nothing fitted (`YIGMagnons.literature()`).


## ✍️ Exercises

1. **Flip the magnet.** `spins = [-1]` and `Bz = -0.0862`. Which signals change sign?
   <details><summary>Solution</summary>R<sub>1ω</sub> is unchanged (113.400 Ω/m at 5 µm); R<sub>2ω</sub> becomes −769577, L
   becomes −3701.73 A/m, and every σ<sub>SSE</sub> changes sign (−0.1434 nV/K for the 0.5 µm film). The electrical
   signal goes as p² (injection and detection both project on M), the thermal ones as p: odd in M.</details>
2. **Twice the relaxation time.** `tau = "0.2 ps"` everywhere. What doubles?
   <details><summary>Solution</summary>σ<sub>m</sub> = 1.977 × 10⁶ S/m and L = 7403.5 A/m: both exactly double.
   σ<sub>SSE</sub> of the thin films doubles too (0.2866 nV/K for 0.5 µm), the saturated one almost (198.7 against
   100.4 nV/K), and R<sub>1ω</sub>(5 µm) goes from 113.4 to 216.3 Ω/m, a factor 1.91: the interface conductance does not
   scale with τ.</details>
3. **A shorter λ<sub>m</sub>.** `lambda_m_um = 4.7` in the nonlocal table. Run `check.py`.
   <details><summary>Solution</summary>R<sub>1ω</sub>(42.5 µm) falls from 1.39 to 0.0297 Ω/m. <code>check.py</code> reports
   the fitted decay length as −4.72282 µm and marks it "DIFFERS": the fit form is unchanged by λ → −λ, and this
   time the fit converged to the negative root. |λ| = 4.72 µm is the right answer (0.5 % from the input); the check
   compares signed values.</details>
4. **The d² law.** From Eq. 30 with d ≪ λ<sub>m</sub>, predict σ<sub>SSE</sub>(0.5 µm)/σ<sub>SSE</sub>(0.25 µm).
   <details><summary>Solution</summary>(0.5/0.25)² = 4; the run gives 0.14339/0.0358897 = 3.995. The small deficit
   is the next term of C − 1 and of S in Eq. 30.</details>
5. **Transparent interface.** Why is the saturated value 1 % below Eq. 32?
   <details><summary>Solution</summary>Eq. 32 assumes g<sub>s</sub>λ<sub>m</sub> ≫ σ<sub>m</sub>. Here g<sub>s</sub>λ<sub>m</sub>/σ<sub>m</sub> =
   9.6 × 10¹² × 9.4 × 10⁻⁶ / 9.885 × 10⁵ ≈ 91: the interface resistance is 1 % of the magnon one, and
   100.423 nV/K against 101.539.</details>

## 🔗 What comes next

* [Lesson 3.8](../14_edge_accumulation): the same diffusion equation, driven by the spin Nernst effect of an
  antiferromagnet, piles spin up at the edges.
* [Lesson 6.3](../66_transient_grating_and_nonlocal_spacetime): the nonlocal signal from the space-time Boltzmann
  equation, with σ<sub>m</sub>, L and λ<sub>m</sub> all from theory.
* [Lesson 5.6](../68_realistic_yig_magnon_transport): realistic YIG couplings, nothing fitted.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_13_bands.png)

**`experiment_1_nonlocal.png`**: virtual experiment 1 (nonlocal)

![virtual experiment 1 (nonlocal)](../../docs/images/tutorial_13_experiment_1_nonlocal.png)

**`experiment_2_spin_seebeck.png`**: virtual experiment 2 (spin seebeck)

![virtual experiment 2 (spin seebeck)](../../docs/images/tutorial_13_experiment_2_spin_seebeck.png)

**`experiment_3_spin_seebeck.png`**: virtual experiment 3 (spin seebeck)

![virtual experiment 3 (spin seebeck)](../../docs/images/tutorial_13_experiment_3_spin_seebeck.png)

**`experiment_4_spin_seebeck.png`**: virtual experiment 4 (spin seebeck)

![virtual experiment 4 (spin seebeck)](../../docs/images/tutorial_13_experiment_4_spin_seebeck.png)
<!-- /figures -->
