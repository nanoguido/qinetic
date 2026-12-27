# 37 · Collisions between species in a Néel antiferromagnet

**Goal:** the magnon–phonon and electron–magnon collisions of tutorial 33, now for a collinear antiferromagnet. Its
magnons are Bogoliubov quasiparticles. Shown here: the two spin branches, their scattering rates, the pair processes
α + β ↔ phonon, and the magnon drag of an antiferromagnetic metal.

**Physics.**
* Néel honeycomb antiferromagnet, J S = 1, easy axis K = −0.01, field B_z = 0.1. There are two branches of opposite
  spin, α (S^z = −1, ω₀ + B_z) and β (S^z = +1, ω₀ − B_z). Qinetic keeps them in the reduced (a_k, b†₋k) basis; the BdG
  basis (`[model] bdg = true`, or `vertices.nambu_doubled`) gives the same physics.
* A vertex written in the Holstein–Primakoff fields contains three kinds of terms. Normal terms scatter a magnon.
  Anomalous terms are the β₋k₋q β†₋k part. Pair terms make α + β ↔ phonon (confluence). For every mode,
  Ψ_k ∋ u_X γ_X and Ψ₋k ∋ w_X γ†_X (Colpa 1978). The amplitudes are
  M_scatter = u_Y† G(k, q) u_X + w_X† G(−k−q, q) w_Y and M_pair = u_Y† G(−p′, q) w_Z + u_Z† G(−p, q) w_Y.
* Exchange striction J(r) = J + J′(r − 1). On an antiferromagnetic bond it is
  +S J′ [e·(u_B − u_A)] (a†a + b†b + ab + a†b†). The ab terms are the "non-conserving" magnon–phonon terms of
  Rückriegel et al. (2014) and Streib et al. (2019).
* s-d exchange −J_sd S·s on both sublattices. An up electron absorbs α through a_j (cosh) and b†_j (sinh), a down
  electron absorbs β. S^z is conserved process by process.
* The linearized operator C = Σ P e eᵀ, with e = (+1, +1, −1) for the pair events. C is symmetric and positive
  semidefinite. It conserves S^z and crystal momentum, but not the magnon number.
* Ideal magnon drag: when the magnons relax only on the electrons, all the crystal momentum F_m that ∇T puts
  into the magnons reaches the electrons, and S = −F_m/(n e). In the continuum F_m = s_m, the magnon entropy
  density: the 2D form of Watzman et al.'s (2/3) C_m/(n e). On the lattice the zone boundary adds terms: here
  F_m = 0.970 s_m, from the magnons at M (ω = 9.4 T), whose weight is small but whose momentum is large.

**References:**
* J. H. P. Colpa, Physica A 93, 327 (1978) (bosonic Bogoliubov transformation)
* A. Rückriegel, P. Kopietz, D. A. Bozhko, A. A. Serga and B. Hillebrands, PRB 89, 184413 (2014)
* S. Streib, N. Vidal-Silva, K. Shen and G. E. W. Bauer, PRB 99, 184442 (2019)
* S. J. Watzman et al., PRB 94, 144407 (2016); Y. Zheng et al., Sci. Adv. 5, eaat9461 (2019) (magnon drag in MnTe)

## Run

```bash
qkt check tutorials/37_afm_collisions/input.toml                 # alpha and beta, gap 0.145 at B_z = 0.1
qkt run tutorials/37_afm_collisions/input.toml -o results/tutorial_37     # [collisions]: magnons + phonons
python tutorials/37_afm_collisions/check.py results/tutorial_37          # ~8 min on 12 cores, writes the figure
```

## Input

`input.toml` defines the magnet. Its `[collisions]` table adds the phonons: in-plane nearest-neighbour springs
k_L = 1.5 and k_T = 0.3 (sound slower than the magnons, optical phonons above two magnon gaps) and the exchange
striction dJ/dr = 0.3. `qkt run` writes the rate of α at k = (0.6, 0) for four temperatures, split into absorption,
emission and pair parts, and the collision operator and phonon drag on a 25² grid (`collisions.json`,
`collisions.png`). The `[collisions]` table works for antiferromagnets with both partners. For `partner =
"electrons"`, Qinetic converts the magnons to the BdG basis.

`check.py` adds the electrons of an antiferromagnetic metal with the Python API: honeycomb tight binding t = 10 near
the band bottom (k_F = 0.6), spin-split by the staggered mean field J_sd S, with J_sd = 0.2.

```python
from qinetic.models import partners as PT, vertices as V
from qinetic.engines import interspecies as IS
ph = PT.lattice_phonons(mag, k_L=1.5, k_T=0.3)              # mag: the reduced (a, b^dag) model
v = PT.striction_vertex(mag, ph, dJ=0.3, S=1.0)
IS.carrier_rate_at(mag, k, band, IS.Bands(ph, 500), v, T, sigma=1e-4, adaptive=0.5)   # absorption, emission, pair
mb = V.nambu_doubled(mag)                                   # the exchanged magnon must be in the BdG basis
el, sz, vsd = PT.sd_electrons(mb, t=10, mu=mu, J_sd=0.2, S=1.0)
coll = IS.Interspecies(IS.Bands(el, 72, shift=0.5, resolve=sz), IS.Bands(mb, 72), vsd, sigma=0.003,
                       adaptive=0.5, window=(-16 * T, 16 * T))  # energy-window prefilter
IS.coupled_response(coll, T, tau_e, np.inf, charges, solver="cg")
```

![Magnon-phonon rates against the exact-delta quadrature; the magnon-drag thermopower against the ideal-drag limit; spin-resolved drag against the field](../../docs/images/tutorial_37_afm_collisions.png)

Left: the rate of α (filled) and β (open) at k = (0.6, 0). At T → 0 it is Cherenkov emission of sound. At high T it
grows as T, the equipartition law (Streib et al.). Middle: the drag thermopower on 36², 48² and 72² grids, its
extrapolation, and the ideal-drag limit. Right: the electron spin current driven by the heat of each branch. At
B_z = 0 the two cancel, and the field makes the net current grow.

## Comparison (`check.py`)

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
−s_m/(n e). Qinetic agrees with −F_m/(n e): the electrons turn the momentum into current exactly as in their conductivity, and
the 3 % gap to −s_m/(n e) is the zone-boundary part of F_m.

**Try next:** B_z towards the spin flop (β soft, the spin drag grows); the electron partner in the `[collisions]`
table; τ_m between 1/Γ_em and ∞ (the crossover of Watzman's factor).
