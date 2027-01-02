# 37 · Collisions between species in a Néel antiferromagnet

> **Lesson 4.9** · level 4, interactions and collisions · ⏱ 60 minutes · 🧲 magnons + 🎵 phonons + ⚡ electrons
> **Before:** [lesson 4.8](../33_interspecies_collisions) (collisions between species) · **Next:** [lesson 4.10](../48_surface_interface_accumulation) (accumulation at surfaces and interfaces)

## 🎯 What you will learn

* how a vertex written in Holstein–Primakoff bosons becomes normal, anomalous and pair terms for Bogoliubov magnons;
* why the two magnon branches α and β of an antiferromagnet scatter off phonons at different rates in a field, and
  how α + β can merge into one phonon;
* that the collision operator of an antiferromagnet conserves S<sup>z</sup> and momentum but not the magnon number;
* to compute the magnon drag of an antiferromagnetic metal and compare it with the ideal-drag limit.

**Publications:** J. H. P. Colpa, Physica A **93**, 327 (1978); S. Streib, N. Vidal-Silva, K. Shen and G. E. W. Bauer,
Phys. Rev. B **99**, 184442 (2019); S. J. Watzman *et al.*, Phys. Rev. B **94**, 144407 (2016).

## 📐 The physics, step by step

*Textbook background:* Bogoliubov magnons of antiferromagnets in A. Auerbach, *Interacting Electrons and Quantum
Magnetism* (Springer, 1994), Ch. 11; the coupled Boltzmann equations and drag in J. M. Ziman, *Electrons and Phonons*
(Oxford, 1960), Ch. 7.

**1. Two branches.** The Néel honeycomb antiferromagnet (JS = 1, easy axis K = −0.01, field B<sub>z</sub> = 0.1) has
two magnon branches of opposite spin: α (S<sup>z</sup> = −1) at ω₀ + B<sub>z</sub> and β (S<sup>z</sup> = +1) at
ω₀ − B<sub>z</sub>. Qinetic keeps them in the reduced (a<sub>**k**</sub>, b<sup>†</sup><sub>−**k**</sub>) basis; the BdG
basis (`[model] bdg = true`, or `vertices.nambu_doubled`) gives the same physics.

**2. Normal, anomalous and pair terms.** For every mode X, Ψ<sub>**k**</sub> ∋ u<sub>X</sub>γ<sub>X</sub> and
Ψ<sub>−**k**</sub> ∋ w<sub>X</sub>γ<sup>†</sup><sub>X</sub> (Colpa 1978). A vertex G written in the Holstein–Primakoff
fields then contains scattering terms γ<sup>†</sup><sub>Y</sub>γ<sub>X</sub> (normal, and the anomalous
β<sub>−k−q</sub>β<sup>†</sup><sub>−k</sub> part) and pair terms γ<sub>Y</sub>γ<sub>Z</sub> (confluence α + β ↔ phonon),
with amplitudes

$$
M_{\rm scatter} = u_Y^\dagger G(\mathbf k,\mathbf q)\,u_X + w_X^\dagger G(-\mathbf k-\mathbf q,\mathbf q)\,w_Y,\qquad
M_{\rm pair} = u_Y^\dagger G(-\mathbf p',\mathbf q)\,w_Z + u_Z^\dagger G(-\mathbf p,\mathbf q)\,w_Y .
$$

**3. Exchange striction on an antiferromagnetic bond.** J(r) = J + J′(r − 1) gives, to linear order in the
displacements,

$$
H_{mp} = S J'\,\big[\mathbf e\cdot(\mathbf u_B-\mathbf u_A)\big]\,\big(a^\dagger a + b^\dagger b + ab + a^\dagger b^\dagger\big)
$$

per bond. The ab terms are the "non-conserving" magnon–phonon terms of A. Rückriegel, P. Kopietz, D. A. Bozhko,
A. A. Serga and B. Hillebrands, Phys. Rev. B **89**, 184413 (2014), and of Streib et al. (2019).

**4. s-d exchange** −J<sub>sd</sub> **S**·**s** on both sublattices: an up electron absorbs α through a<sub>j</sub>
(cosh) and b<sup>†</sup><sub>j</sub> (sinh), a down electron absorbs β. S<sup>z</sup> is conserved process by process.

**5. The operator.** C = Σ P **e** **e**<sup>T</sup> as in lesson 4.8, with **e** = (+1, +1, −1) for the pair events. C is
symmetric and positive semidefinite, conserves S<sup>z</sup> and crystal momentum, but not the magnon number.

**6. Ideal magnon drag.** When the magnons relax only on the electrons, all the crystal momentum F<sub>m</sub> that
∇T puts into the magnons reaches the electrons, and

$$
S = -\frac{F_m}{n e}.
$$

In the continuum F<sub>m</sub> = s<sub>m</sub>, the magnon entropy density: the 2D form of Watzman et al.'s
(2/3)C<sub>m</sub>/(ne). On the lattice the zone boundary adds terms: here F<sub>m</sub> = 0.970 s<sub>m</sub>, from the
magnons at M (ω = 9.4 T), whose weight is small but whose momentum is large. A finite magnon lifetime τ<sub>m</sub>
reduces the drag by Watzman's factor 1/(1 + τ<sub>em</sub>/τ<sub>m</sub>).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]` | honeycomb, `spins = [1, -1]`, `S = 1` | energies and temperatures in units of JS |
| `[[interaction]]` heisenberg | `J = 1.0`, `shell = 1` | antiferromagnetic |
| `[anisotropy]` | `K = -0.01` | magnon gap ≈ √(6JS\|K\|) |
| `[field]` | `Bz = 0.1` | splits α (ω₀ + B<sub>z</sub>) and β (ω₀ − B<sub>z</sub>) |
| `[collisions]` `partner = "phonons"`, `vertex = "striction"` | in-plane phonons of the magnetic sites: `k_L = 1.5`, `k_T = 0.3`, `mass = 1`, `dJ = 0.3` | sound slower than the magnons; optical phonons above two magnon gaps |
| `temperatures`, `points`, `band` | four temperatures; the magnon at k = (0.6, 0); `band = 0` is α | `band = 1`: β |
| `N_rate`, `sigma_rate`, `adaptive` | phonon grid of the rates (500²) and the δ width | |
| `N = 25`, `sigma`, `T_drag`, `tau_A`, `tau_B` | operator and phonon-drag grid, width, temperature, magnon and phonon relaxation times | N not a multiple of 3: the K points (degenerate phonons) stay off the grid |

`check.py` adds the electrons of an antiferromagnetic metal with the Python API: honeycomb tight binding t = 10 near
the band bottom (k<sub>F</sub> = 0.6), spin-split by the staggered mean field J<sub>sd</sub>S, with J<sub>sd</sub> = 0.2.
For `partner = "electrons"` in the `[collisions]` table, Qinetic converts the magnons to the BdG basis.

## ▶️ Run it

```bash
qkt check tutorials/37_afm_collisions/input.toml                 # alpha and beta, gap 0.145 at B_z = 0.1
qkt run tutorials/37_afm_collisions/input.toml -o results/tutorial_37     # [collisions]: magnons + phonons
python tutorials/37_afm_collisions/check.py results/tutorial_37          # ~6 min on 12 cores, writes the figure
```

**What `qkt run` prints** (the `[collisions]` block):

```
magnons    : gap = 0.145153, top of the band = 3.11 (energy units of the input)
[collisions] magnons + phonons (exchange striction); rates of 1 carrier state(s) on a 500^2 boson grid (sigma 0.0001, adaptive 0.5), T = [0.02, 0.1, 0.3, 1]
  T = 0.02: 1/tau = 0.000482339
  T = 0.1: 1/tau = 0.000670381
  T = 0.3: 1/tau = 0.00315542
  T = 1: 1/tau = 0.0342226
  operator on a 25^2 grid at T = 0.3: 225250 processes, asymmetry 3.5e-18, min eigenvalue -4.5e-17 (relative); drag L[heat_A, heat_B]_xx = 0.00050693 ...
```

**What `check.py` prints** (excerpt; first the parts of each rate, Qinetic / quadrature):

```
  alpha, T = 1: absorption 2.64498e-02 / 2.64833e-02, emission 2.58430e-03 / 2.59559e-03, pair 5.18846e-03 / 5.18759e-03
drag: magnon momentum injection F_m = 2.14879e-02 = 0.9705 s_m (zone-boundary terms)
m-p: 1/tau of alpha at k = (0.6, 0), T = 1                          0.0342226    0.0342665  ok   (quadrature, exact delta)
m-p: Bz = 0.1 splits them                                                          ratio 1.0725  ok
operator: the magnon number is NOT conserved (pairs)                      |C N| / |C| = 7.1e-02  ok   (confluence)
drag: S_drag, grid 72^2 extrapolated (tau_m = inf), k_B/e             -0.373353     -0.37455  ok   (ideal drag -F_m/(n e), lattice momentum)
drag: S(tau_m = 20) / S(inf)                                        0.000379028  0.000379199  ok   (Watzman et al.: 1/(1 + tau_em/tau_m), ...)
spin-resolved drag, Bz = 0.1: net electron spin current             3.011e-01 of the alpha part  ok   (branch imbalance)

all checks pass
```


![Magnon-phonon rates against the exact-delta quadrature; the magnon-drag thermopower against the ideal-drag limit; spin-resolved drag against the field](../../docs/images/tutorial_37_afm_collisions.png)

**What to look at.** Left: the rate of α (filled) and β (open) at k = (0.6, 0). At T → 0 it is Cherenkov emission of
sound; at high T it grows as T, the equipartition law (Streib et al.). Middle: the drag thermopower on 36², 48² and
72² grids, its extrapolation, and the ideal-drag limit. Right: the electron spin current driven by the heat of each
branch. At B<sub>z</sub> = 0 the two cancel, and the field makes the net current grow.

## 🐍 The same from Python

```python
from qinetic.models import partners as PT, vertices as V
from qinetic.engines import interspecies as IS
ph = PT.lattice_phonons(mag, k_L=1.5, k_T=0.3)              # mag: the reduced (a, b^dag) model of input.toml
v = PT.striction_vertex(mag, ph, dJ=0.3, S=1.0)
IS.carrier_rate_at(mag, k, band, IS.Bands(ph, 500), v, T, sigma=1e-4, adaptive=0.5)   # absorption, emission, pair
mb = V.nambu_doubled(mag)                                   # the exchanged magnon must be in the BdG basis
el, sz, vsd = PT.sd_electrons(mb, t=10, mu=mu, J_sd=0.2, S=1.0)
coll = IS.Interspecies(IS.Bands(el, 72, shift=0.5, resolve=sz), IS.Bands(mb, 72), vsd, sigma=0.003,
                       adaptive=0.5, window=(-16 * T, 16 * T))  # energy-window prefilter
IS.coupled_response(coll, T, tau_e, np.inf, charges, solver="cg")
```

## 📏 Convergence and common mistakes

* **Drag grids.** The thermopower needs 36²–72² electron and magnon grids and an extrapolation; the δ width (0.003)
  must follow the grid. The energy-window prefilter (±16T) changes S by 1.5 × 10⁻⁴ at 36², but by 1.1 × 10⁻³ at 24².
* **Reduced vs BdG basis.** Both give the same spectrum and rates (to 10⁻¹⁵); the electron partner needs the BdG basis
  for the exchanged magnon (`nambu_doubled`).
* **The magnon number is not conserved.** Do not impose it as a zero mode: the pair processes relax it
  (\|C N\|/\|C\| = 0.07 here).
* **K points.** Degenerate phonon branches on the grid spoil the operator's symmetry checks: keep N off multiples of 3.

## 🧪 From the model to a material

Magnon and paramagnon drag were reported in the antiferromagnetic semiconductor MnTe (Li-doped) by Y. Zheng
*et al.*, Sci. Adv. **5**, eaat9461 (2019). The ideal-drag limit −F<sub>m</sub>/(ne) needs only the magnon spectrum and the carrier density, which makes it
a useful upper bound for a material; the lifetime factor of Watzman et al. brings it down. The Néel honeycomb model
with `[units]` and measured J, K gives the magnon–phonon rates of a real van
der Waals antiferromagnet, with the exchange striction J′ as the one unknown.

## 📊 Comparison with the publication (`check.py`)

The reference quadrature integrates the golden rule with an exact δ: the energy shell is found by root finding on
the torus of the zone. Its dispersions, Bogoliubov amplitudes, phonon modes and vertex are written in `check.py` from
scratch.

| quantity | Qinetic | reference |
|---|---|---|
| α, β energies; S^z of α, β | 2·10⁻¹⁵; −1, +1 | closed-form LSWT |
| reduced vs BdG basis (spectrum; rates) | 9·10⁻¹⁵; 4·10⁻¹⁵ | identical |
| 1/τ of α at k = (0.6, 0), T = 0.02 (Cherenkov), 0.1, 0.3, 1 | 4.823e-4, 6.704e-4, 3.155e-3, 3.422e-2 | quadrature 4.826e-4, 6.730e-4, 3.164e-3, 3.427e-2 (≤ 0.4 %) |
| 1/τ of β, same points | 4.823e-4, 6.700e-4, 2.940e-3, 3.117e-2 | 4.826e-4, 6.726e-4, 2.949e-3, 3.121e-2 |
| (1/τ)/T at T = 10, α; β | 0.04368; 0.03936 | equipartition 0.04384; 0.03951 |
| pair channel α + β → phonon, T = 1 | 15 % of the rate of α | anomalous terms |
| B_z = 0: 1/τ(α)/1/τ(β) − 1 | 2·10⁻¹⁵ | 0 (PT) |
| operator: C − Cᵀ; min eigenvalue; C·S^z, C·p | 4·10⁻¹⁸; −5·10⁻¹⁷; ≤ 10⁻¹⁵ | H theorem, conservation |
| magnon number, \|C N\|/\|C\| | 0.07 | ≠ 0 (pairs) |
| phonon drag of the magnon spin, B_z = 0 | 5·10⁻¹⁶ | 0 (PT) |
| drag Onsager L^{e,Q_m} = L^{Q_m,e} (72²) | −0.091841 both | Onsager |
| drag thermopower, 36², 48², 72² → extrapolated (τ_m = ∞) | −0.37524, −0.37334, −0.37335 → −0.3734 k_B/e | ideal drag −F_m/(n e) = −0.3746 (0.3 %; continuum −s_m/(n e) = −0.3859) |
| lattice momentum injection F_m/s_m | 0.9705 (zone boundary) | 1 in the continuum |
| S(τ_m = 20)/S(∞) | 3.790·10⁻⁴ | Watzman factor 1/(1 + τ_em/τ_m), mode-resolved: 3.792·10⁻⁴ |
| energy-window prefilter, S with / without (36²) | 0.99985 (24²: 1.1·10⁻³ off) | 1 as the δ width → 0 |
| spin-resolved drag, B_z = 0: charge α/β; spin α/β | 1; −1 | PT |
| `qkt run` [collisions]: rates, pair part, phonon drag | = Python API (10⁻¹⁰) | — |

**What is and is not compared with the literature.** Rückriegel et al. and Streib et al. study ferromagnets (YIG
films and bulk) with the magnetoelastic coupling of Kittel. Their numbers are not those of a honeycomb
antiferromagnet with exchange striction, so no rate is compared with theirs. What carries over, and is checked: the
structure of the coupling (normal, anomalous and pair terms, from the same Holstein–Primakoff expansion), Cherenkov
emission at T → 0, and the equipartition law 1/τ ∝ T at high T. The drag is compared with the ideal-drag limit,
S = −F_m/(n e), with F_m computed in `check.py` from the closed-form LSWT; its continuum form is Watzman et al.'s
−s_m/(n e). Qinetic agrees with −F_m/(n e): the electrons turn the momentum into current exactly as in their
conductivity, and the 3 % gap to −s_m/(n e) is the zone-boundary part of F_m.

## ✍️ Exercises

1. **No field, no difference.** Set `Bz = 0.0` and rerun `qkt run`. Compare the rates with those at B<sub>z</sub> = 0.1.
   <details><summary>Solution</summary>

| T | α, B<sub>z</sub> = 0.1 | β, B<sub>z</sub> = 0.1 | B<sub>z</sub> = 0 (α = β) |
|---|---|---|---|
| 0.02 | 4.82339 × 10⁻⁴ | 4.82339 × 10⁻⁴ | 4.82339 × 10⁻⁴ |
| 0.1 | 6.70381 × 10⁻⁴ | 6.70018 × 10⁻⁴ | 6.69954 × 10⁻⁴ |
| 0.3 | 3.15542 × 10⁻³ | 2.94021 × 10⁻³ | 3.02755 × 10⁻³ |
| 1 | 3.42226 × 10⁻² | 3.11698 × 10⁻² | 3.26450 × 10⁻² |

(`qkt run` with N = 10 for the operator; the rates do not depend on N.) Without the field the two branches are
degenerate (PT) and the rate lies between the α and β rates of B<sub>z</sub> = 0.1. At T = 0.02 nothing changes: the
rate is spontaneous Cherenkov emission, which does not depend on the thermal magnons or on the field splitting here.

</details>

2. **The coupling enters squared.** Set `dJ = 0.6`. By how much do the rates change?
   <details><summary>Solution</summary>

The rates at T = 0.1, 0.3 and 1 become 2.68152 × 10⁻³, 1.26217 × 10⁻² and 0.13689: exactly 4.000 times those of
J′ = 0.3. Every process has one vertex, so the golden rule gives \|g\|² ∝ J′². The phonon drag of the magnon heat on
the 10² grid (B<sub>z</sub> = 0.1) goes from 5.32769 × 10⁻⁴ to 2.09439 × 10⁻³, a factor 3.93 rather than 4: the drag
coefficient also contains the relaxation of both species, in which J′ enters too.

</details>

3. **The β branch.** Set `band = 1`. How do the rates of β compare with those of α, and why is the difference largest
   at high T?
   <details><summary>Solution</summary>

With `band = 1`: 6.70018 × 10⁻⁴, 2.94021 × 10⁻³ and 3.11698 × 10⁻² at T = 0.1, 0.3 and 1, the β rates of `check.py`.
β is lower in energy (ω₀ − B<sub>z</sub>), so at high T it absorbs and pairs with fewer phonons than α does: 9 % less
at T = 1. At T = 0.02 both rates are the same Cherenkov emission. The pair channel α + β → phonon is also weaker
for β (3.51 × 10⁻³ against 5.19 × 10⁻³ at T = 1, `check.py`).

</details>


## 🔗 What comes next

* [Lesson 4.10](../48_surface_interface_accumulation): what the magnon currents pile up at surfaces and interfaces.
* [Lesson 4.7](../47_microscopic_lifetimes): four-magnon scattering of the same Bogoliubov magnons.
* [Lesson 2.1](../03_spin_nernst): the spin Nernst effect of the α and β magnons.
