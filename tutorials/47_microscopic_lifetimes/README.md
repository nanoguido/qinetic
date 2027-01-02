# 47 · Microscopic lifetimes

> **Lesson 4.7** · level 4, interactions and collisions · ⏱ 90 minutes (main part 40) · 🧲 magnons + 🎵 phonons + ⚡ electrons
> **Before:** [lesson 4.6](../46_impurity_extrinsic_hall) (impurity scattering and extrinsic Hall) · **Next:** [lesson 4.8](../33_interspecies_collisions) (collisions between species)

## 🎯 What you will learn

* to replace the single relaxation time τ by mode-resolved lifetimes τ<sub>n</sub>(**k**) computed from scattering
  channels (impurities, Gilbert damping, phonons, other magnons), and to put them into every response;
* why Gilbert damping of antiferromagnetic magnons is exchange enhanced;
* when adding rates (Matthiessen's rule) fails, and how the full linearized Boltzmann equation fixes it;
* where to find the other channels of the package: electron–phonon, phonon–phonon, Fröhlich, phonon and magnon drag,
  four-magnon scattering of antiferromagnets, and the Born collision integral in an electric field.

**Publications:** T. L. Gilbert, IEEE Trans. Magn. **40**, 3443 (2004); A. Kamra, R. E. Troncoso, W. Belzig and
A. Brataas, Phys. Rev. B **98**, 184402 (2018); J. Callaway, Phys. Rev. **113**, 1046 (1959). The other sections
compare with the papers listed in their tables below.

## 📐 The physics, step by step

*Textbook background:* J. M. Ziman, *Electrons and Phonons* (Oxford, 1960), Ch. 7 (the linearized Boltzmann
equation and its variational solution) and Sec. 9.14 (Matthiessen's rule and its deviations).

**1. Channels on one set of states.** Each scattering mechanism c gives, on the same states l = (n, **k**), the
single-mode rate 1/τ<sub>l</sub><sup>(c)</sup> and its linearized collision operator C<sup>(c)</sup>. The
linearized Boltzmann equation for the deviation ψ of the distribution, driven by a force F, reads

$$
\sum_{l'} C_{ll'}\,\psi_{l'} = \mathbf v_l\cdot\mathbf F\,\Big(-\frac{\partial f^0}{\partial E}\Big)_l ,\qquad
C = \sum_c C^{(c)} .
$$

The relaxation-time approximation keeps only the diagonal, the Matthiessen rate
1/τ<sub>l</sub> = Σ<sub>c</sub> 1/τ<sub>l</sub><sup>(c)</sup>; the full solution inverts C (Ziman, Ch. 7).

**2. Gilbert damping.** The linearized LLG equation with damping α, λ(1 + iαη)t = K t, gives to first order in α
(Gilbert 2004)

$$
\frac{1}{\tau} = 2\alpha E\,\big(|u|^2+|v|^2\big)
$$

for a magnon with para-unitary amplitudes (u, v) (J. H. P. Colpa, Physica A **93**, 327 (1978)). A ferromagnet has
2αω. In an antiferromagnet |u|² + |v|² = A<sub>k</sub>/E<sub>k</sub>, so the damping rate of the amplitude is
Γ = αA<sub>k</sub>: exchange enhanced, A₀/E₀ ≈ 4 here at k = 0 (Kamra et al. 2018).

**3. Impurities in an antiferromagnet.** Born rates (lesson 4.6) with the Bogoliubov amplitudes of the α
(S<sup>z</sup> = −1) and β (S<sup>z</sup> = +1) magnons: 2πn<sub>i</sub>V0² Σ<sub>o</sub>\|t<sub>o</sub>\|²ρ<sub>o</sub>(E)
for a site impurity. It conserves S<sup>z</sup>, so α and β never scatter into each other.

**4. τ<sub>n</sub>(**k**) in the responses.** In the kinetic equation the band-diagonal part of ρ relaxes at
1/τ<sub>n</sub>(**k**) and a coherence at the mean rate of its two bands. The Drude parts (κ<sub>xx</sub> ∝ τ, the
nonlinear κ<sup>(2)</sup> ∝ τ²) then carry τ<sub>n</sub>(**k**); a constant τ gives the old results exactly.

**5. When Matthiessen fails.** Normal (momentum-conserving) processes do not relax the heat current on their own.
The Matthiessen rate counts them in full, so it underestimates κ by a large factor. Callaway's model keeps the
drift: a normal process relaxes towards the drifting distribution with the same crystal momentum,
C<sub>N</sub> = γ<sub>N</sub>(1 − P) (Callaway 1959, for phonons; `LT.NormalProcesses`). Two
momentum-relaxing channels with different energy dependence also break the rule, less dramatically: resistivities
do not add, ρ ≥ ρ₁ + ρ₂ (Ziman, Sec. 9.14).

**6. Born forms of the collision integral.** The electric and extrinsic τ⁰ checks of this lesson
(`check_efield_*.py`, `check_extrinsic_q0.py`, `check_extrinsic_beyond_born.py`) pin `form="redfield",
fourth=False`: the Born–Markov collision integral of versions ≤ 1.1, whose skew ladder is only part (c) of
Sinitsyn's ω<sup>(4a)</sup> (the 1/3 row in the "beyond Born" table below). The package default is now the
stationary Born form of C. Atencia, D. Xiao and D. Culcer, Phys. Rev. B **108**, L201115 (2023), which carries the
whole fourth-order skew rate ω<sup>(4a)</sup> and cancels the Fermi-sea terms at first order
(`engines.extrinsic_nonlinear`, BORN FORMS; `tests/test_born_forms.py`; [lesson 6.5](../67_full_coherence_collisions),
section 7). In the Redfield form the Fermi-sea parts of J<sub>E</sub> and J<sub>E2</sub> are left out (Fermi-surface
projection), and so is the τ⁰ J<sub>E2</sub>[N₀] part of χ<sub>yxy</sub>.

Conventions: ħ = k<sub>B</sub> = 1; κ per unit area; **J** = −κ∇T, j<sub>c</sub> = −Σ κ<sup>(2)</sup><sub>c;ab</sub>
∂<sub>a</sub>T ∂<sub>b</sub>T.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]` | Néel antiferromagnet on the honeycomb lattice (`examples/afm_honeycomb.toml`), `spins = [1, -1]` | PT symmetric: α and β magnons |
| `[[interaction]]` | `J = 1.0` (shell 1), DMI `D = 0.3` (shell 2) | |
| `[anisotropy]`, `[field]` | `K = -0.1` (easy axis), `Bz = 0.0` | a field splits α and β |
| `[calculation]` | six temperatures 0.4 … 1.2 J | |
| `[lifetimes]` | `N = 48`, `sigma = 0.25` (width of the energy δ), `impurity_density = 0.01`, `V0 = 1.0`, `alpha = 0.01`, `alpha_llg_check = 1e-4` | σ must exceed \|v\|Δk; read by `check.py` |
| `[lifetimes.callaway]` | `T = 0.5`, `alpha = 0.002`, nine values of `gamma_N` | normal processes with a weak Gilbert damping |

## ▶️ Run it

```bash
qkt check tutorials/47_microscopic_lifetimes/input.toml
qkt bands tutorials/47_microscopic_lifetimes/input.toml -o results/tutorial_47
python tutorials/47_microscopic_lifetimes/check.py results/tutorial_47     # ~6 min on 12 cores, plus ~20 min for the other sections
```

`check.py` also runs the other sections (`check_electron_phonon.py`, `check_phonon.py`, `check_frohlich_drag.py`,
…; `QKT_SKIP_SUBSCRIPTS=1` skips them); each can be run on its own.

**What `check.py` prints** (excerpt; columns: Qinetic, reference):

```
Gilbert, alpha = 0.0001: max |1/tau / 2(-Im lambda_LLG) - 1| over the grid      1.1112e-08      0  ok
Gilbert, k = 0: Gamma / alpha                                                          3.1    3.1  ok   (Gamma = alpha A_0, Kamra et al.)
Born rate of site impurities: max relative deviation                           4.88498e-15      0  ok
S^z conservation: max |Gamma_(alpha, beta)|                                              0      0  ok
T = 0.7: kappa_xx with tau_n(k), engine vs Boltzmann sum                            3.8363  3.8363  ok
T = 0.7: kappa^(2) tau^2 term with tau_n(k), max deviation / max               5.75145e-10      0  ok
kappa^(2) Drude: a constant tau fitted to kappa_xx misses the tau_n(k) result by > 5 %   ratio 0.154 .. 0.416   ok
Callaway, gamma_N = 0.3: kappa_xx full Boltzmann                                   1.97655 1.97655  ok   (Callaway 1959)
Matthiessen underestimates kappa_xx with normal processes (gamma_N = 3)   full / Matthiessen = 24.8   ok
impurities + Gilbert at T = 0.5: kappa_imp 6.2278e+00, kappa_Gilbert 3.1237e+00, full 1.9604e+00,
    resistivities added 2.0803e+00 (ratio full/added 0.942)
all checks pass
```


![Rates of impurities and Gilbert damping versus energy; kappa_xx with tau_n(k), the full Boltzmann solution, a constant tau and the Matthiessen rates; the nonlinear kappa^(2) with tau_n(k) relative to a constant tau fitted to kappa_xx; full over Matthiessen kappa_xx versus the normal-process rate](../../docs/images/tutorial_47_microscopic_lifetimes.png)

**What to look at.** (a) Rates versus energy: Born rates of the site impurities (blue), Gilbert rates
2αE(\|u\|² + \|v\|²) (orange), the exact damped LLG eigenvalues (gray crosses) and 2αE of a ferromagnet (line): the
antiferromagnet damps up to A₀/E₀ ≈ 4 times faster. (b) κ<sub>xx</sub> with τ<sub>n</sub>(k), the full Boltzmann
solution and the Matthiessen rates coincide here (point impurities scatter isotropically); a constant τ fitted at the
lowest T drifts away. (c) The nonlinear heat current κ<sup>(2)</sup> (the x;yy element): with τ<sub>n</sub>(k) the
τ² (Drude) term is only 15–40 % of what the τ̄ fitted to κ<sub>xx</sub> predicts; the intrinsic τ⁰ term moves by
~1 %. (d) Normal processes: full over Matthiessen κ<sub>xx</sub> versus γ<sub>N</sub> over the mean
momentum-relaxing rate; gray: Callaway's formula.

## 🐍 The same from Python

```python
import numpy as np
from qinetic import QKTGrid
from qinetic.engines import impurity as IM, lifetimes as LT, responses as RS
from qinetic.inputs import config as C

model = C.model_from_config(C.load("tutorials/47_microscopic_lifetimes/input.toml"))
g = QKTGrid(model, N=48)
st = LT.grid_states(model, 48, window=(0, np.inf), sigma=0.25)      # Bogoliubov modes of the same grid
life = LT.Lifetimes(st, IM.site_impurities(model, 0.01, V0=1.0) + [LT.GilbertDamping(0.01)])
life.rates(); life.total_rate(); life.transport_times()               # per channel, Matthiessen, full
print(RS.linear(g, 0.7, "heat", tau=life)["drude_xx_tau"] / model.lattice.cell_area)   # 3.8363
# RS.second_order(g, T, "heat", tau=life.on_grid(full=False))["tau"][2]   tau^2 term (tau > 0 everywhere)
# RS.linear(g, T, "heat", tau=1 / LT.gilbert_rates(g, 0.01))               Gilbert only
# LT.Lifetimes(st, [LT.NormalProcesses(0.1, T), LT.GilbertDamping(0.002)]).conductivity(T, "heat")
```

`tau` may be a number, an array of the shape of `g.L`, a callable `tau(k, E)` or a `Lifetimes` built on the same
grid.

## 📏 Convergence and common mistakes

* **The δ width.** Elastic rates on a k grid use a Gaussian δ of width σ > \|v\|Δk; converge σ and N together (as in
  lesson 4.6).
* **Transport time at v = 0.** τ<sup>tr</sup> = ψ·v/\|v\|² is undefined where v = 0 (k = Γ): `check.py` takes the
  quasiparticle time there.
* **A constant τ is not a shortcut for nonlinear responses.** A τ̄ fitted to κ<sub>xx</sub> misses the τ² term of
  κ<sup>(2)</sup> by a factor 2.4–6.7 here (panel c).
* **Matthiessen with momentum-conserving channels** (normal processes, four-magnon scattering) is wrong by large
  factors: use `conductivity(..., full=True)` (the default).

<details><summary>Known limitations (extrinsic τ⁰, Fermi-sea terms, four-magnon prefactors, 1-3 shells)</summary>

* **Extrinsic τ⁰ of the tilted Dirac cone (Atencia et al. 2023).** Not reproduced. Their Eq. 7 rests on the s-wave
  tilt moment A0 of the anomalous distribution. In ours, J_E[N0] equals the semiclassical side-jump source of
  Sinitsyn et al. (2007, Eq. 24) and Du et al. (2019) state by state (to 2e-6). Elastic scattering leaves the s-wave
  part free (a zero mode); number conservation on every energy shell fixes it from the untilted anomalous
  distribution: M/t = −(1/4π)∫dε Ω'(ε) ε k² Γ(ε)(−f0'), Γ = −2Δ/(ε(k² + 4Δ²)), reproduced to 0.6 % (Born) and 0.5 %
  (constant τ_tr, as in Du et al.) (`test_anomalous_distribution_tilt_moment_is_conserving`). This moment is opposite
  in sign to that of A0 (ratio −1.09, −1.24, −1.34 at E_F = 0.45, 0.7, 1.0); no sign convention of the seven papers
  compared (charge, force, chirality, mass) changes it. Their Supplemental Material (Eqs. 1–2, 27–29) clarifies the
  steps: the source is J_E⁽¹⁾ + J_E⁽³⁾, the coordinate-shift source, which is ours; J_E⁽²⁾ is left out because it
  cancels the bare collision integral acting on the intrinsic linear distribution (we keep the same Fermi-surface
  terms; that cancellation does not hold in a band insulator, see "Fermi-sea terms" below); and J(n) = source is
  solved to first order in the tilt with angular harmonics relaxed by τ_tr and τ_sp. An s-wave part on an energy shell
  is a zero mode of elastic scattering (in- and out-scattering cancel), so it is fixed by number conservation on the
  shell rather than relaxed with τ_sp; the A0 of the main text, which carries τ_sp/τ, changes the number of carriers on
  each shell at first order in E, and its derivative term has the opposite sign to the conserving one. The τ⁰ value
  also depends on the collision model at O(tilt): quote exact-Born values with the collision model used. The thermal
  (statistical) drive has no J_E and is not affected.
* **Conservation constraint (fixed).** Up to this version the bordered solves imposed number conservation without
  the k-measure, which fixed the zero modes wrongly on non-uniform (polar, continuum) grids; uniform Brillouin-zone
  grids were not affected. Paper-level τ⁰ numbers of the polar-grid scripts printed before the fix are to be rerun.
* **τ¹ nonlinear Hall with constant τ.** Total within 8–11 % of Du et al. (2019) + Xiao, Du & Niu (2019); the residual
  sits in the skew-scattering block, which contains only the Born-ladder (Gaussian) part of the skew diagrams.
  Crossed (X, Ψ) diagrams (König et al. 2019; Ado et al. 2015) are absent here, as in the non-crossing literature.
* **Born forms (legacy in these scripts).** See step 6 above: the electric and extrinsic τ⁰ scripts pin the Redfield
  form; the default is the stationary form.
* **Fermi-sea terms at second order.** With the stationary form a band insulator has the clean first-order Hall
  conductivity (up to O(σ²)), and the spurious τ¹ second-order current falls as N^-4.8; the τ⁰ second-order current
  does not yet vanish (`tests/test_extrinsic_electric.py::test_insulator_fermi_sea_terms_cancel`, strict xfail). The
  clean filled-band current does vanish (`test_insulator_clean_second_order_vanishes`).
* **Four-magnon AFM rate in 2D.** The 2D prefactor of Tyc & Halperin (1990) was not accessible; the comparison uses
  the sigma-model closed form and the Harris et al. (1971) regime-B limit.
* **1-3 shells.** For a resolved shell at low T, the all-crossings ray scan and the one-root quadrature differ by
  0.4 % on a coarse outer grid (`test_component_search_merges_one_component`, tolerance 5e-3).

</details>

## 🧪 From the model to a material

Gilbert damping of insulating antiferromagnets is small, but the exchange enhancement A<sub>k</sub>/E<sub>k</sub> makes it count for the low-energy magnons; impurities (vacancies,
substitutions) dominate at low T. `engines.channels` turns every microscopic mechanism of the package into a channel
(`check_channels.py` below), so a material model with `[units]` gets τ<sub>n</sub>(k) from its own couplings instead
of a fitted τ. The phonon and electron sections below use silicon-like, graphene and MoS₂ parameters.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| Gilbert 1/τ over the grid (α = 10⁻⁴) | max deviation 1.1 × 10⁻⁸ | damped LLG eigenvalues |
| Gilbert at k = 0: Γ/α | 3.1 | A₀ = 3.1 (exchange enhanced, E₀ = 0.781) |
| Born rate of site impurities | max deviation 5 × 10⁻¹⁵ | 2π n V0² Σ_o \|t_o\|² ρ_o(E) |
| α ↔ β matrix elements | 0 | S^z conservation |
| κ_xx with τ_n(k), 6 temperatures | e.g. 3.8363 at T = 0.7 | Boltzmann sum, finite-difference velocities (10⁻⁶) |
| κ^(2) τ² term with τ_n(k) | deviation ≤ 2 × 10⁻⁹ | Boltzmann τ²(v·∇T)² ∂²_T f0 |
| κ^(2) Drude, τ_n(k) / fitted τ̄ | 0.42 (T = 0.4) … 0.15 (T = 1.2) | |
| normal processes, κ_xx (9 values of γ_N) | e.g. 1.97655 at γ_N = 0.3 | Callaway's formula (10⁻⁶) |
| full / Matthiessen, γ_N = 0.3, 3 | 3.3, 24.8 | |
| impurities + Gilbert: κ_full / κ(resistivities added) | 0.942 | ≤ 1 (Ziman) |

The other sections of the lesson, each with its own script:

<details><summary><b>Electron–phonon scattering</b> (<code>check_electron_phonon.py</code>, ~1.5 min): Bloch–Grüneisen in 2D</summary>

**Physics.** Equilibrium phonons scatter electrons by emission and absorption, 2π|g|²[(n+1)δ(E−E′−ω) + n δ(E−E′+ω)] with Fermi blocking. Two vertices: SSH bond stretching of any lattice electron model (t ∝ |d|^−β) and the continuum deformation potential D∇·u. Phonons come from any `[phonons]` model or an elastic continuum. The quasi-elastic Fermi-surface kernel 4π|g|² ω n(n+1)/T plugs into `Lifetimes` like the impurity channel. The fully inelastic operator works on energy shells (`shell_stack`, `ThermalLifetimes`).

**Result.** In 2D, ρ ∝ T⁴ below T_BG = 2ck_F (T⁵ is the 3D law). The relaxation-time approximation gives T² there: small-angle scattering barely relaxes the current, so only the full Boltzmann solution gets the law right. Above T_BG, ρ = 2πλ_tr T/(N_F⟨v_x²⟩), with λ_tr from Allen's α²_trF.

![Bloch–Grüneisen resistivity](../../docs/images/tutorial_47_electron_phonon.png)

**References:** E. H. Hwang and S. Das Sarma, PRB **77**, 115449 (2008); P. B. Allen, PRB **17**, 3725 (1978); J. M. Ziman, *Electrons and Phonons* (1960), Ch. 7 and 9.

    python tutorials/47_microscopic_lifetimes/check_electron_phonon.py     # ~1.5 min

```
low-T exponent d ln rho / d ln T (full)                4.00389            4  ok   (Hwang & Das Sarma 2008, 2D: T^4)
low-T exponent, RTA                                    2.00108            2  ok   (small-angle: T^2)
rho(0.01 T_BG) / Bloch-Gruneisen T^4 law               1.00142            1  ok   (24 zeta(4) prefactor)
lambda_tr from alpha^2_tr F                           0.497359     0.497359  ok   (Allen 1978, N_F D^2/rho c^2)
rho(30 T_BG) / (2 pi lambda_tr T / N_F<v_x^2>)        0.999931            1  ok   (Allen 1978)
inelastic full <= variational, T = 1 T_BG               0.9968               ok   (Ziman Ch. 7)
all checks pass
```

</details>

<details><summary><b>Phonons</b> (<code>check_phonon.py</code>, ~2 min): Tamura, Casimir and three-phonon lifetimes; κ from RTA, Callaway and the full Boltzmann equation</summary>

**Physics.** In-plane phonons of the square lattice (central springs k₁ = 2, k₂ = 1, m = 1: isotropic sound, c_L = √3, c_T = 1) with cubic bond stretching V₃ = Σ λ s³/6 (λ₁ = 6, λ₂ = 3). Each scattering mechanism is a channel of `engines.lifetimes`:
* **mass disorder** (Tamura 1983): 1/τ = (π/2N) g ω² Σ |e*·e′|² δ(ω − ω′), the Rayleigh law ω^{d+1} (ω³ in 2D);
* **boundaries** (Casimir 1938): 1/τ = (1 − p)/(1 + p) |v|/L, so κ ∝ L T^d at low T;
* **three-phonon** normal and umklapp processes (golden rule, Togo et al. 2015). Normal processes conserve crystal momentum. The RTA treats them as resistive and underestimates κ. Callaway's model keeps the drift; the full linearized Boltzmann equation needs no model (symmetric collision matrix, Chaput 2013).

![Tamura, Casimir, normal/umklapp rates and κ(T) from RTA, Callaway and the full Boltzmann equation](../../docs/images/tutorial_47_phonon.png)

(a) Tamura rate vs the ω³ law. (b) Boundary-limited κ/L and the 2D Debye T² law. (c) Normal and umklapp rates; umklapp freezes out as e^{−Θ_U/T}, Θ_U = ω_max/2.8. (d) κ_xx(T): the RTA is 1.3–2.3 times too small; Callaway is within 20 % of the full solution.

| quantity | Qinetic | reference |
|---|---|---|
| Tamura at ω = 0.01 | 3.33337 × 10⁻⁹ | (gA_c/8) ω³ Σc⁻² = 3.33333 × 10⁻⁹ |
| Casimir κ_xx at T = 0.01 (L = 200) | 0.0181069 | (3ζ(3)/2π) L T² Σ1/c = 0.0181061 |
| ‖C_N q‖ (normal processes) | 10⁻¹⁷ | 0 (crystal momentum) |
| κT at T = 80 ÷ T = 40 | 0.99999 | 1 (classical 1/T) |
| umklapp freeze-out b = ω_max/Θ_U | 2.8 | 2–3 (Ziman) |

**References:** S. Tamura, PRB 27, 858 (1983); H. B. G. Casimir, Physica 5, 495 (1938); J. Callaway, Phys. Rev. 113, 1046 (1959); A. Togo, L. Chaput, I. Tanaka, PRB 91, 094306 (2015); L. Chaput, PRL 110, 265506 (2013).

    python tutorials/47_microscopic_lifetimes/check_phonon.py      # ~2 min on 12 cores

```
Tamura, w = 0.01: 1/tau                                          3.33337e-09  3.33333e-09  ok   (Rayleigh, (g A_c/8) w^3 sum 1/c^2)
Tamura: d ln(1/tau) / d ln w at low w                                3.00008            3  ok   (w^{d+1}, d = 2)
Casimir, T = 0.01: kappa_xx                                        0.0181069    0.0181061  ok
normal processes: |C_N q_x| / |C_N| |q_x|                        1.39002e-17            0  ok   (crystal momentum conservation)
umklapp: Theta_U from <1/tau_U> / T ~ exp(-Theta_U/T), b = w_max / Theta_U   Theta_U = 1.24, b = 2.78   ok   (Ziman: b ~ 2-3)
full >= RTA at every T                          full/RTA = 1.34 at T = 0.3, 2.31 at T = 20.0   ok
all checks pass
```

</details>

<details><summary><b>Extrinsic Hall of Bogoliubov magnons</b> (<code>check_extrinsic_bdg.py</code>)</summary>

Side jump, anomalous distribution and skew scattering (Sinitsyn et al., PRB 75, 045315 (2007)) for the Néel
antiferromagnet: the T matrix uses para-unitary amplitudes, and hole columns enter as virtual states with sign −1.
α and β magnons are two sectors that never mix (Sᶻ is conserved). PT makes every β part the transpose of the α part:
the thermal Hall parts cancel, the spin Nernst parts add. At second order in ∇T, terms linear in one extrinsic
insertion are τ¹ and PT-odd. The τ⁰ competitors of the quantum-metric term are quadratic in the insertions; they are the
subject of the extrinsic τ⁰ section below (Atencia, Xiao & Culcer, PRB 108, L201115 (2023)).

```python
tr = IM.BogoliubovImpurityTransport(model, 18, IM.site_impurities(model, 0.02, 0.4, 0.4), (0, np.inf), 0.3)
tr.tensors(0.7, "spin")["hall"]; tr.tensors(0.7, "heat")["sectors"]["alpha"]; tr.second_order(0.7, "spin")
RS.second_order(g, T, "heat", "force", tau=tau_nk)["tau"]      # force / electric drives now take tau_n(k)
```

![Extrinsic Hall parts of α and β magnons; second-order sizes](../../docs/images/tutorial_47_extrinsic_bdg.png)
</details>

<details><summary><b>Polar-optical (Fröhlich) scattering and phonon drag</b> (<code>check_frohlich_drag.py</code>, ~2.5 min)</summary>

**Physics.** The LO phonon of a polar crystal carries a polarization whose Coulomb field couples to the electrons (Fröhlich): V|g|² = 2πe²ω_LO(1/ε_∞ − 1/ε₀)/q² in bulk, A|g|² ∝ 1/q for a 2D gas on a polar substrate, and in a polar monolayer a coupling that stays finite at q → 0, G₀ erfc²(qσ/2)/(κ + r_eff q)² (Sohier et al.). The vertices plug into the inelastic electron–phonon channel on energy shells. Below ω_LO only absorption, ∝ n_B(ω_LO), is left: the resistivity is activated.
Phonon drag: when the phonons are not clamped to equilibrium, the momentum they take from a temperature gradient is handed to the electrons. `PhononDrag2D` solves the coupled electron–phonon Boltzmann equation (exact momentum conservation, symmetric operator) and gives σ, the diffusion and drag thermopowers and the drag correction to σ.

![Polar-optical rates, activated resistivity, drag thermopower and the clamping of the phonons](../../docs/images/tutorial_47_frohlich_drag.png)

(a) Scattering rates of a parabolic band: absorption and emission (emission only above E = ω_LO) in 3D, and the 2D gas on a polar crystal. (b) Monolayer with constant coupling: the full Boltzmann ρ follows 12πmG e^{−ω_LO/T}/μ. (c) Drag thermopower vs T: Herring's formula, the 2D T³ law and Mott's S_diff. (d) Phonon relaxation γ_b: S_drag drops from C_ph/2n to 0 (clamped phonons) while ρ rises to the Bloch–Grüneisen value (Bailyn).

| quantity | Qinetic | reference |
|---|---|---|
| 3D rates at E = 0.5ω, 2ω | equal to 10⁻⁹ | golden-rule quadrature |
| 2D well, monolayer rates | ≤ 3 × 10⁻¹⁰ | elliptic K / quadrature |
| ρ(ω/12) / 12πmG e^{−ω/T}/μ | 0.99999 | 1 |
| S_drag / Herring (fast electrons) | 1.000000 | Herring 1954 |
| Herring / T³ law at 0.0125 T_BG | 1.002 | Cantrell & Butcher 1987 |
| Π_drag / T S_drag | 1 (10⁻⁹) | Kelvin–Onsager |
| clamped ρ_var / Bloch–Grüneisen | 1.00006 | Hwang & Das Sarma 2008 |
| ρ without momentum sinks | 7 × 10⁻⁷ ρ_clamped | 0 (Peierls) |

**References:** H. Fröhlich, Adv. Phys. 3, 325 (1954); T. Sohier, M. Calandra, F. Mauri, PRB 94, 085415 (2016); S. Das Sarma, B. A. Mason, Ann. Phys. 163, 78 (1985); C. Herring, Phys. Rev. 96, 1163 (1954); D. G. Cantrell, P. N. Butcher, J. Phys. C 20, 1985 (1987); M. Bailyn, Phys. Rev. 112, 1587 (1958).

    python tutorials/47_microscopic_lifetimes/check_frohlich_drag.py     # ~2.5 min

```
3D: no emission below E = omega_LO                               threshold at E = omega_LO   ok   (Frohlich 1954 / Lundstrom)
rho(omega/12) / (12 pi m G e^(-omega/T) / mu)                     0.999988            1  ok   (activated law)
S_drag (fast electrons, gamma_b = 0) / Herring                           1            1  ok   (Herring 1954, Cantrell-Butcher 1987)
Herring S at 0.0125 T_BG / pi^2 m D^2 T^3 / (30 n rho v_F c^3 gamma_b)   1.00215   1  ok   (2D T^3 law)
Kelvin-Onsager: Pi_drag / (T S_drag), separate solves                    1            1  ok
clamped rho_var / Bloch-Gruneisen (quasi-elastic)                  1.00006            1  ok   (Hwang-Das Sarma 2008)
no momentum sinks (gamma = 1e-11): rho / rho_clamped            6.6898e-07            0  ok   (Peierls: rho -> 0)
all checks pass
```

</details>

<details><summary><b>Phonon drag with lattice phonons</b> (<code>check_lattice_drag.py</code>, ~1 min)</summary>

**Physics.** `LatticeDrag2D` couples an isotropic 2D band (parabolic electrons, chiral Dirac electrons, or magnons) to a
full set of lattice phonons out of equilibrium: all branches from force constants or phonopy, each phonon state with
its own distribution, and the phonon collision operator of `phonon_scattering` (three-phonon full or Callaway,
isotopes, boundaries). Momentum conservation is exact; with one linear LA branch it is `PhononDrag2D`. The electrons
feel the dilation of the cell's centre of mass, so flexural (ZA) phonons do not couple at linear order; they act only
through phonon–phonon scattering.

![Reduction to the continuum, Herring's T³ law with lattice phonons, the drag peak versus sample size, and graphene](../../docs/images/tutorial_47_lattice_drag.png)

| quantity | Qinetic | reference |
|---|---|---|
| operator vs `PhononDrag2D` (LA only) | 1.3 × 10⁻¹³ | exact |
| lattice LA: S / Herring T³ law (0.01 T_BG) | 1.002 | Herring 1954, Cantrell & Butcher 1987 |
| Π_drag / T S_drag | 1 (10⁻⁸) | Kelvin–Onsager |
| T_peak for L = 5, 20, 80 | 1.50, 1.09, 0.75 | peak moves down with L |
| ZA coupling at linear order | 0 | z → −z symmetry |
| graphene: S ∝ T³ n^(−1/2) (1 K) | 0.995; n ratio 1.99 | Kubakaddi, PRB 79, 075417 (2009); Bhargavi, Kubakaddi & Ford (2017) |
| graphene 10 K, \|S_g\| | 13 µV/K (7 coupled) | ~20 µV/K (L > 10 µm) |

    python tutorials/47_microscopic_lifetimes/check_lattice_drag.py     # ~1 min on 12 cores

```
continuum LA: S_drag(LatticeDrag2D) / S_drag(PhononDrag2D)                          1        1  ok
lattice LA: S_drag(T = 0.01 T_BG) / Herring T^3 law                           1.00222        1  ok
zone grid + 3ph: an interior drag peak for every L     T_peak(L=5) = 1.50, T_peak(L=20) = 1.09, T_peak(L=80) = 0.75   ok
graphene 10 K, weak coupling: |S_g| (microV/K)     13.3 (full coupled 7.1; ~20 quoted for L > 10 um)   ok
graphene 300 K: Koniakhin-Eidelman Eq. (10) / Qinetic (same L D^2 E_F^2 T^0 law)   4.05 (their estimate: M/a0^2 for rho, (1 + cos)^2/4 angular factor)   ok
all checks pass
```

The last line compares with the room-temperature estimate of Koniakhin and Eidelman: the same law, with a prefactor
4 times ours, which the script traces to their choices for the mass density and the angular factor.

</details>

<details><summary><b>Electric field: the field-corrected collision integral</b> (<code>check_efield_nonlinear.py</code>, <code>check_efield_second_order.py</code>, <code>check_efield_constant_tau.py</code>)</summary>

Electrons in a uniform field with the Born collision integral and its field correction J_E (Atencia, Xiao and Culcer,
PRB 108, L201115 (2023), Eq. (3)). For massive Dirac fermions J_E acting on the equilibrium is the anomalous
distribution, equal to the side jump (Sinitsyn et al. 2007, Eq. (58)): J_E doubles the side jump. Its interband
(Fermi-sea) part is left out: in an insulator it would cancel the intrinsic Hall current. These scripts use the
legacy Redfield form (step 6).

![Linear Hall parts vs Sinitsyn; second-order τ⁰ susceptibility of a tilted Dirac cone vs Atencia et al.](../../docs/images/tutorial_47_efield_nonlinear.png)

| E_F | σ_xx Qinetic / Sinitsyn Eq. 54 | side jump / Eq. 58 | anomalous distribution from J_E / Eq. 58 |
|---|---|---|---|
| 0.45 | 1.50626 / 1.50424 | −0.024687 / −0.024711 | −0.024731 / −0.024711 |
| 0.8 | 3.83695 / 3.83966 | −0.036005 / −0.036003 | −0.035976 / −0.036003 |

Second order (tilted cone): mirror and PT selection rules hold with J_0; the τ⁰ value without J_E[ρ1] is −0.033 per
unit tilt at E_F = 0.7 (Atencia: −0.022). J_E acting on the first-order density matrix is not yet consistent (it
breaks PT), so the full second-order electric result is still open.

**Second-order electric response of a tilted Dirac cone** (`check_efield_second_order.py`, ~13 min). Dissipative
field-corrected collision integral J_E = (J_E^R − J_E^A)/2 (the δ-outer form mixes retarded and advanced factors and
breaks the M_xT rule of one cone). One cone has a τ¹ nonlinear Hall part, which cancels between PT partners.

![second-order electric response](../../docs/images/tutorial_47_efield_second_order.png)

| quantity (E_F = 0.45, 0.7, 1.0) | Qinetic | reference |
|---|---|---|
| M_xT rule, dissipative J_E | violation < 1e-4 | exact |
| τ¹ X_yxx, dipole with τ_tr | −7.249, −4.416, −2.063 | −7.270, −4.418, −2.064 (Du et al. 2019, Eq. 3) |
| intrinsic χ_yxy | −0.02418, −0.006231, −0.001652 | −0.02427, −0.006240, −0.001653 (Atencia et al. 2023, Eq. 6) |

Constant relaxation time (`check_efield_constant_tau.py`, `ElectricNonlinear.set_collisions`, ~75 min): with J_DD = −1/τ and
Born side-jump/skew blocks, the τ¹ BCD equals Du et al. 2019 Eq. 3 to 0.5% and the total τ¹ nonlinear Hall
coefficient is 0.89–0.92 of Du (BCD + side jump + skew/3) + Xiao, Du & Niu 2019 Eq. 27. The extrinsic τ⁰ χ_yxy with
constant τ is 0.42/0.34/0.19 at E_F = 0.45/0.7/1.0; the exact-Born values printed by the script before the
measure-weighted conservation fix (see Known limitations) were wrong on this polar grid and are to be recomputed with the
paper-level run. Its BCD part rests on the s-wave tilt moment of the anomalous distribution M = Σ_k Ω n_sj: ours equals
the closed conserving form (Born 0.1214/0.04791/0.01563 vs 0.1221/0.04778/0.01557) and is opposite in sign to the
moment of Atencia et al.'s A0 (ratio −1.09/−1.24/−1.34); see Known limitations. PT pair: τ¹ cancels to 1e-11, τ⁰ doubles. The J_E2[N0] part depends on the energy window
(a Fermi-sea piece) and is not included.

    python tutorials/47_microscopic_lifetimes/check_efield_constant_tau.py     # ~75 min, 12 cores
    python tutorials/47_microscopic_lifetimes/check_efield_second_order.py     # ~13 min, 12 cores
</details>

<details><summary><b>Drag couplings</b>: two flexural phonons, optical phonons, screening, magnons (<code>check_drag_couplings.py</code>, ~45 s)</summary>

Two-flexural-phonon scattering of Dirac electrons (Mariani and von Oppen 2008; `engines.flexural_two_phonon`), the
optical deformation potential of MoS2 (Kaasbjerg et al. 2012; `models.mos2_kaasbjerg`), static screening of the
deformation potential (Thomas–Fermi, 2D Lindhard, graphene RPA) and magnon drag (Watzman et al. 2016).

![Flexural, optical, screened and magnon drag couplings](../../docs/images/tutorial_47_drag_couplings.png)

| quantity | Qinetic | reference |
|---|---|---|
| one LA phonon, same measure: ρ / Hwang–Das Sarma | 1.00002 | 1 |
| two-ZA, free membrane: d ln ρ / d ln T | 2.000 | 2 (Castro et al. 2010) |
| two-ZA, strain 1e-2, 10–20 K: slope | 3.2 | T⁴ → T² (Castro Fig. 2b) |
| MoS2 μ(300 K), μ(100 K), γ | 438, 2503 cm²/Vs, 1.68 | 410, ~2450, 1.69 (Kaasbjerg et al. 2012) |
| screened Herring drag slope; ratio to (20π²/7)(T/cq_TF)² | 4.99; 0.997 | T⁵ (Bhargavi, Kubakaddi & Ford) |
| magnon drag Fe(10 K), Co(100 K) | 0.50, 2.27 µV/K | Watzman et al. 2016, Fig. 3 |

Castro et al. Eq. (5), evaluated numerically, equals our absorb-one/emit-one process to 1e-4; the double absorption
and emission processes (Mariani–von Oppen Eq. (26)) double it at T ≫ T_BG. The leading logarithm of Eq. (5) is
D²T² ln(2k_F/q_c)/(16π κ² v_F k_F), with no ln T; their Eq. (7) has half of it and ln(T/ω_c), and the two differences
partly compensate (Eq. (5)/Eq. (7) = 0.86–1.15 at n = 1e12). The mobility coefficient γ = 1/(μT²) still depends on q_c
and n.

    python tutorials/47_microscopic_lifetimes/check_drag_couplings.py     # ~45 s

```
free membrane: d ln rho / d ln T (100-300 K)                          1.99991        2  ok   (Castro et al. 2010: T^2)
two-ZA, q_c = 0.001/A, 200 K: process (a) / Castro Eq. (5)           0.999861        1  ok   (Castro et al. 2010, Eq. (5))
MoS2 mobility at 300 K (cm^2/Vs)                                      438.335      410  ok   (Kaasbjerg et al. 2012)
screened Herring drag: d ln S / d ln T                                4.98891        5  ok   (Bhargavi-Kubakaddi-Ford 2017: T^5)
Fe: alpha_md(10 K) (uV/K), D = 2.7e-21 eV m^2                        0.495663      0.5  ok   (Watzman et al. 2016, Fig. 3 (dashed))
all checks pass
```

</details>

<details><summary><b>Every scattering mechanism as a lifetime channel</b> (<code>check_channels.py</code>)</summary>

`qinetic.engines.channels` wraps the package's microscopic mechanisms as channels of `Lifetimes`: magnon–phonon
(exchange striction), electron–magnon (s-d; electron or magnon side) and four-magnon scattering (ferromagnet, Born),
next to impurities and Gilbert damping. The partner species stays in equilibrium; rates are the native rates.

    from qinetic.engines import channels as CH, lifetimes as LT, responses as RS
    st = LT.grid_states(model, N, (0, Emax), sigma, shift=0.5)
    chans = CH.all_channels(model, st, T, impurities=dict(density=0.01, V0=1.0), alpha=1e-3,
                            phonons=dict(model=ph, dJ=0.3, S=1.0, bonds=bonds, sigma=0.1, shift=0.5),
                            four_magnon=fm)           # FerromagnetQuartic; ferromagnets only
    life = LT.Lifetimes(st, chans, T=T)
    RS.linear(QKTGrid(model, N, shift=0.5), T, "heat", "gradient", tau=life)

![Rates per channel for the Néel AFM and the FM; κ_xx vs four-magnon strength: full, Callaway, Matthiessen, drift limit](../../docs/images/tutorial_47_channels.png)

Channel rates equal the native rates (10⁻¹⁵); the operators are symmetric and positive (detailed balance). Four-magnon
scattering conserves number and momentum, so Matthiessen fails: the full κ only drops to the Callaway drift limit.
Four-magnon scattering is available for one-site ferromagnets only.

What `check_channels.py` prints (excerpt, ~13 min on 12 cores):

```
AFM magnon-phonon: channel vs native rate (alpha and beta, 8 states), max rel. dev.      2.22045e-15      0  ok
four-magnon grid operator conserves the momentum k_x: max |C x| / (max|C| max|x|)        7.82831e-16      0  ok   (normal processes)
four-magnon: thermal average of grid / native rate, extrapolated N -> inf (48, 64)           1.01675      1  ok
four-magnon, scale 1e4: full kappa_xx / drift limit                                          1.00007      1  ok   (Callaway drift limit)
four-magnon, scale 1e4: full >> Matthiessen                                                 4.07e+03         ok   (momentum conservation)
FM, all channels: full kappa_xx > Matthiessen (four-magnon conserves momentum)                  1.588         ok
all checks pass
```

</details>

<details><summary><b>Extrinsic τ⁰ terms: Born disorder instead of 1/τ</b> (<code>check_extrinsic_q0.py</code>, <code>check_extrinsic_beyond_born.py</code>)</summary>

The relaxation-time term is replaced by the Born disorder collision integral (Culcer, Sekine, MacDonald, PRB 96,
035106 (2017); Atencia, Xiao, Culcer, PRB 108, L201115 (2023)), acting on the inhomogeneous Wigner function (the
coordinate shift enters through ∂_q J_q), with the projectors of K = ηH for magnons (`engines.extrinsic_nonlinear`).
τ², τ¹ and τ⁰ are extracted exactly (Cauchy integral over the disorder strength). These scripts use the legacy
Redfield form (step 6).

Checks: Sinitsyn's massive-Dirac σ_xx and side jump; the relaxation-time limit equals
`responses.second_order(tau=τ_n(k))`; FM in BdG form = number conserving; PT (no τ¹ heat current); τ⁰ independent of n_i.

Result: for impurities on both sublattices the extrinsic τ⁰ heat coefficient is comparable to the intrinsic one
(|ext/int| = 0.8 at T = 0.4 J, 1.0–1.4 for T ≥ 0.7 J at D2 = 0.3 J), of opposite sign above T ≈ 0.5 J; it comes almost
entirely from the coordinate-shift terms. Gaussian Born disorder only (no crossed diagrams).

![Extrinsic vs intrinsic τ⁰ heat coefficient vs T and D2](../../docs/images/tutorial_47_extrinsic_q0.png)

**Beyond Gaussian point disorder** (`check_extrinsic_beyond_born.py`). Adds the third-order (V1³) skew scattering of
Sinitsyn et al. (2007) (`third=True`), C3-symmetric star defects, the energy renormalization (`principal=True`) and an
estimate of the crossed diagrams of Ado et al. (2015). The extrinsic τ⁰ heat coefficient stays comparable to the
intrinsic one, with a sign that depends on the defect; V1³ skew of extended defects adds a PT-allowed τ¹ (1/n_i) heat
current.

![Extrinsic τ⁰ heat beyond Born](../../docs/images/tutorial_47_extrinsic_q0_beyond_born.png)

| check | Qinetic | reference |
|---|---|---|
| Dirac V1³ skew / Sinitsyn Eq. (72) | 0.997 | 1 |
| Born ladder skew / Sinitsyn Eq. (68) | 0.331 | 1/3 |
| FM star defect V1³ Hall, kinetic / semiclassical | 0.999997 | 1 |

The 1/3 of the second row is the Redfield (legacy) ladder: part (c) of ω<sup>(4a)</sup>. The stationary default form
carries the whole ω<sup>(4a)</sup> (step 6).
</details>

<details><summary><b>Flexural phonons</b> (<code>check_flexural.py</code>): the reflection selection rule</summary>

A flat crystal is symmetric under z → −z, so no anharmonic process has an odd number of flexural (ZA) phonons
(Lindsay, Broido and Mingo, PRB 82, 115427 (2010)). Bending force constants give the quadratic branch
ω_ZA = √(κ/m) k² (`PS.flexural_blocks`); the bond-length expansion of the central springs gives the membrane cubic
term (k_L/2r) s dz² (`PS.membrane_bonds`, `ThreePhononTriples(..., flexural=...)`), the allowed ZA + ZA ↔ LA/TA
processes.

![ZA branch, three-phonon lifetimes, ZA share of κ](../../docs/images/tutorial_47_flexural.png)

| quantity | Qinetic | reference |
|---|---|---|
| ZA dispersion vs κ(4 − 2cos kx − 2cos ky)²/m | 3·10⁻¹³ | exact |
| ω/k² at small k | 0.316225 | √κ = 0.316228 |
| vertex with one or three ZA phonons | 0 | reflection symmetry |
| ZA rates without / with the membrane term | 0 / all finite | selection rule |
| ZA share of κ (RTA), T = 0.25 → 1.4 | 0.77 → 0.36 | ZA dominate (LBM, graphene) |

`check_flexural.py` (~35 s) ends with

```
ZA share of kappa (RTA) largest at the lowest temperature and above one half there   T = 0.25: 0.77, T = 0.35: 0.67, T = 0.5: 0.56, T = 0.7: 0.47, T = 1: 0.40, ...
all checks pass
```

</details>

<details><summary><b>Four-magnon scattering in antiferromagnets</b> (<code>check_afm_four_magnon.py</code>, <code>check_afm_sigma_model.py</code>, ~15 min)</summary>

Quartic Holstein–Primakoff scattering of Bogoliubov magnons (`magnon_interactions.AntiferromagnetQuartic`, lesson 4.2) as a
lifetime channel (`channels.FourMagnonChannel`).

* Square AFM: Hartree–Fock Z_c = 1.158 (Oguchi), Goldstone-safe vertex equal on shell to the Dyson–Maleev form of
  Harris et al. (1971); low-T Born rate Γ = T³F(ck/T), Γ ∝ k at ck ≪ T (Bayrakci et al. 2013), two-in/two-out only.
* Néel honeycomb (J1, D2, K_z): four-magnon scattering lowers κ_xx by ×0.3 at T = 0.7J and shrinks the Drude/intrinsic
  ratio of the second-order heat current from ~400 to ~35.

![four-magnon](../../docs/images/tutorial_47_afm_four_magnon.png)

On a cluster the heavy parts run as an array: `AFM4M_PART=<square|T0.4|T0.7|T1|K0..K7>` caches each part; a plain run
then assembles the checks and the figure.

**Sigma-model limit** (`check_afm_sigma_model.py`). At T ≪ J the on-shell vertex is the O(3) sigma-model amplitude (tests), and the Born rate is
Γ = T^{2d−1}/(c^{2d−4}ρ_s²) f_d(ck/T) (d = 2: T³/ρ_s²; d = 3: T⁵/(c²ρ_s²)), with f_d a closed-form integral computed
here. In 3D at small x, f_3 → x²[ln(1/x)/(18π) + 0.00743], which is exactly regime B of Harris, Kumar, Halperin &
Hohenberg (1971, Eq. 3.50, τ³ ≪ ε_k ≪ τ) in our units (c = ω_E/2, ρ_s = ω_E S/4, τ/k = T/ck; their Γ is the amplitude
rate, ours the occupation rate 2Γ): the closed form reaches it to 3·10⁻⁴ at ck/T = 0.003 and 10⁻³ at 0.01. Their regime
A (ε_k ≪ τ³, a = 16π²/9, a′ ≈ 16.1) has the logarithm cut off by the bcc band curvature and is not checked. The
lattice rate is integrated on the energy shell itself (`engines.afm_born_shell`, polar/spherical q grids aligned with k
and refined towards collinear kinematics). At T = 0.05 J the square lattice gives 1.001–1.002 of f_2 and the simple cubic
lattice 1.003–1.005 of f_3 for ck/T = 0.1–0.8; at T = 0.1–0.15 J the lattice corrections grow as (T/J)² (up to 2%).
The earlier triangle/tetrahedron integration interpolated |M|² off shell and was off by up to 2× near collinear
kinematics. About 15 minutes on 12 cores.

1-3 / 3-1 on the shell: empty for the nearest-neighbour square AFM at any gap; on the honeycomb AFM with DMI the
shells of a zone-boundary magnon have several curved components. They are found by flood fill on a grid of the
reciprocal cell, and every shell crossing along each ray is counted. The result equals the triangle method to 0.1%
(0.33117 vs 0.33117 at k = (−1.159, 2.124), T = J); the earlier straight-segment test gave +7%. The rate grows as the
gap closes, because a zone-boundary magnon decays more easily into soft magnons.

![sigma model](../../docs/images/tutorial_47_afm_sigma_model.png)
</details>

## ✍️ Exercises

1. **Exchange enhancement and the gap.** Compute E₀, A₀ and A₀/E₀ at k = 0 for K = −0.3, −0.1 and −0.02, and
   check that the Gilbert rate at k = 0 is 2αA₀.
   <details><summary>Solution</summary>

| K | E₀ | A₀ | A₀/E₀ | 1/τ(k = 0) / 2α |
|---|---|---|---|---|
| −0.3 | 1.37477 | 3.30 | 2.4004 | 3.30 |
| −0.1 | 0.78102 | 3.10 | 3.9691 | 3.10 |
| −0.02 | 0.34699 | 3.02 | 8.7035 | 3.02 |

A₀ = 3JS − K barely changes, while the gap E₀ ∝ √\|K\| closes. The Gilbert rate at k = 0 is 2αA₀ in every case, so
the enhancement over a ferromagnet (2αE₀) is A₀/E₀, which grows as the anisotropy gets weaker.

</details>

2. **More impurities.** Compute κ<sub>xx</sub>(T = 0.5) with impurities only for densities 0.01, 0.02 and 0.04.
   <details><summary>Solution</summary>

κ<sub>xx</sub>(T = 0.5) = 6.22782, 3.11391 and 1.55696 for n = 0.01, 0.02 and 0.04: exactly ∝ 1/n<sub>i</sub>. The Born
rate is linear in the density, and with one channel the full solution is τ ∝ 1/n<sub>i</sub> on every state.

</details>

3. **Resistivities do not add.** With impurities (n = 0.01) and Gilbert damping (α = 0.01) at T = 0.5, compare the
   full κ<sub>xx</sub> with 1/(1/κ<sub>imp</sub> + 1/κ<sub>Gilbert</sub>) and with the Matthiessen RTA value.
   <details><summary>Solution</summary>

κ<sub>imp</sub> = 6.22782 and κ<sub>Gilbert</sub> = 3.12366 (α = 0.01) give 1/(1/κ<sub>imp</sub> + 1/κ<sub>Gilbert</sub>) = 2.08027.
The full solution with both channels is 1.96036, 0.9424 of it; the Matthiessen RTA value is also 1.96036 (both
channels relax every state isotropically here). Resistivities add only when the two rates have the same
energy dependence. Here they do not (the Born rate follows the density of states, the Gilbert rate grows with E),
so the full κ lies below the added value (Ziman, Sec. 9.14).

</details>

4. **Normal processes.** With Gilbert α = 0.002 and normal processes γ<sub>N</sub> = 0.03, 0.3 and 3 at T = 0.5,
   compute full over Matthiessen κ<sub>xx</sub>. What is the limit as γ<sub>N</sub> grows?
   <details><summary>Solution</summary>

| γ<sub>N</sub> | full | Matthiessen | full/Matthiessen |
|---|---|---|---|
| 0.03 | 5.26997 | 4.39999 | 1.198 |
| 0.3 | 1.97655 | 0.593884 | 3.328 |
| 3 | 1.52455 | 0.0615568 | 24.767 |

(Gilbert damping alone gives 15.6183.) The Matthiessen value falls as 1/γ<sub>N</sub>, as if normal processes were
resistive. The full solution only falls to a finite drift limit: normal processes conserve momentum, so the
heat current survives in a drifting distribution that only Gilbert damping relaxes. The ratio grows without
bound as γ<sub>N</sub> → ∞.

</details>


## 🔗 What comes next

* [Lesson 4.8](../33_interspecies_collisions): the partner species out of equilibrium: coupled Boltzmann equations
  and drag.
* [Lesson 4.12](../50_finite_frequency): τ<sub>n</sub>(k) in the Drude peak and the thermal second order at finite
  frequency.
* [Lesson 6.5](../67_full_coherence_collisions): the full Born collision operator with coherences (stationary form).
