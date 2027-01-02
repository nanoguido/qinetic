# 74 · Magnon polarons of YIG with interband coherences

**Goal:** treat the magnon–phonon hybridization of YIG with the matrix Wigner equation, with the magnon–TA/LA
**coherences** kept (not only mixed-band populations, as in the Boltzmann theory of Flebus et al., tutorial 62).
Then find out where the band picture holds, where it fails, and what the LSSE (Kikkawa et al. 2016) and nonlocal
(Cornelissen et al. 2017) measurements say.

**Physics.**
* **Hamiltonian.** The 4 × 4 Bloch matrix uses a fixed basis: magnon, u_x, u_y, u_z. It holds the dipolar magnon
  ω_m(k), isotropic acoustic phonons c_T k (1 − k̂k̂) + c_L k k̂k̂, and the Kittel magnetoelastic coupling
  G = ½√S₀ Ω_ph^(−1/2) (k_z, −ik_z, k_x − ik_y) (Rückriegel et al. 2014; Flebus Eqs. 19, 33). Its eigenvalues are the
  three polaron branches of Flebus plus the dark TA phonon. For k ∥ M the magnon couples to one circular phonon only,
  the chiral selectivity of Williams & Flebus (2025). The basis does not depend on k, so V = ∂H/∂k is gauge
  invariant and H(k ± q/2) is exact at any q.
* **Collisions.** Magnetic disorder acts on the magnon component and elastic disorder (η = 100) on each
  polarization. Their golden-rule rates r_l(ω) = 2πX_l ρ_l(ω) form the operator G(ω) = Σ_l r_l(ω) P_l. We keep the
  out-scattering (Redfield) part of the Born–Markov kernel (Culcer, Sekine & MacDonald 2017): its diagonal is the
  Flebus Eq. 31 rate, and its off-diagonal part couples populations and coherences. s-wave in-scattering drops out of
  the current response. Optional baths: a magnon rate γ_m (e.g. the literature linewidth of tutorial 68) and an
  acoustic damping ω/Q_ac.
* **Three levels of the same equation** (`engines/wigner_hybrid.py`): `full` (every coherence, non-secular),
  `secular` (relaxation-time coherences, as in Simoncelli–Marzari–Mauri), and `populations` (Boltzmann).
* **Which spin current?** The magnetoelastic coupling moves angular momentum into the lattice, so spin is not
  conserved and two operators are defensible:
  * The Weyl current ½{P_m, V} is local and counts the magnon part of a phonon-like polaron at the magnon velocity.
  * The band current W_n v_n (Flebus) counts it at the polaron group velocity. It is the band-diagonal part of the
    conserved ("proper") current d(rP_m)/dt of Shi, Zhang, Xiao & Niu (2006).

  With the populations only, `band` gives exactly the Boltzmann theory of tutorial 62.

**References:**
* T. Kikkawa et al., PRL **117**, 207203 (2016): LSSE anomalies at H_TA, H_LA vs field and T
* L. J. Cornelissen et al., PRB **96**, 104441 (2017): nonlocal magnon-polaron transport
* B. Flebus et al., PRB **95**, 144420 (2017): Boltzmann theory of magnon polarons (parameters, Table I)
* A. Rückriegel, P. Kopietz, D. A. Bozhko, A. A. Serga, B. Hillebrands, PRB **89**, 184413 (2014): magnetoelastic modes
* C. Kittel, Phys. Rev. **110**, 836 (1958): the magnetoelastic coupling
* M. Simoncelli, N. Marzari, F. Mauri, Nat. Phys. **15**, 809 (2019); PRX **12**, 041011 (2022): Wigner transport
* D. Culcer, A. Sekine, A. H. MacDonald, PRB **96**, 035106 (2017): Born–Markov kernel of the density matrix
* J. Shi, P. Zhang, D. Xiao, Q. Niu, PRL **96**, 076604 (2006): proper spin current
* V. Williams, B. Flebus, arXiv:2512.02222: chemical potential of magnon polarons, chiral selectivity
* X. Ye, T. Yu, arXiv:2507.09465; Y. Lei, J. Zou, S. Sharma, T. Yu, arXiv:2611.15214: magnon spin carried by
  off-diagonal magnon correlations
* R. Schmidt, P. W. Brouwer, PRB **103**, 014412 (2021); Z. Shi et al., PRL **127**, 277203 (2021): low-T LSSE
  anomalies, the dip-to-peak crossover

## Run

```bash
python tutorials/74_yig_magnon_polarons_wigner/check.py results/tutorial_74   # ~15 min on 12 cores (QKT_WORKERS)
QKT_QUICK=1 python tutorials/74_yig_magnon_polarons_wigner/check.py           # ~10 s, regression only
```

## Input

`input.toml` has one `[polarons]` table: T, temperatures, η, X, the grids of tutorial 62, the field windows, the
broadening scans (`disorder_scale`, `broadening`), Q_ac, the nonlocal temperature and distances, and the wave numbers
of the finite-q kernel. `experiment_readoff.csv` lists every number read off the published figures, with its
provenance. From Python:

```python
from qinetic.experiments import magnon_polarons as MP, yig_polarons as YP
m = YP.YIGHybrid(polarons=MP.YIGPolarons(eta=100.0), gamma_m=0.0, Q_ac=float("inf"))
c = m.coefficients(2.68, 50.0)             # {(mode, spin current): {sigma_N, zeta_N}}, 'R', 'lambda'
c[("full", "weyl")], c[("populations", "band")]      # Wigner vs Flebus Boltzmann
YP.hybridization_gap(m, 2.686)             # Delta_mp (rad/s) and k*
m.thermal_kernel(2.68, 50.0, [1e4, 1e5])   # zeta(q) of a temperature profile, exact Wigner pair k +- q/2
```

## Reference figure

![TA and LA anomalies of zeta and sigma in three treatments; broadening scans; TA peak vs temperature vs Kikkawa; nonlocal anomaly vs distance vs Cornelissen; finite-q kernel](../../docs/images/tutorial_74_yig_magnon_polarons_wigner.png)

* (a) TA anomaly at 50 K. Thick lines: ζ_xx; thin lines: σ_xx. The Boltzmann ζ curve lies under the Wigner one.
* (b) LA anomaly at 50 K.
* (c) TA anomaly versus broadening, in two scans: all disorder rates × s at fixed η (blue), or an extra magnon rate
  only (orange).
* (d) TA peak versus T with the literature linewidth, against Kikkawa Fig. 3(d) (read off).
* (e) Nonlocal spin Seebeck anomaly at H_TA versus distance at 300 K, against Cornelissen Fig. 3(a) (read off). The
  spike near 4 µm is where the baseline signal changes sign, so the relative change diverges there.
* (f) ζ(q)/ζ(0) of the hybridized shell.

## Comparison (`check.py`)

Values marked "read off" were taken from the published figures by eye (±30 %, see `experiment_readoff.csv`).

| quantity | Wigner (full, Weyl) | populations, Weyl | Boltzmann (Flebus) | experiment / reference |
|---|---|---|---|---|
| spectrum vs Flebus branches + dark TA | 1e-15 | | | exact |
| coherences off vs tutorial 62 (ζ, σ) | | | 2e-16, 2e-15 | exact |
| Δ_mp at H_TA (θ = 90°) / golden-rule magnon rate | 1.17·10⁹ rad/s / 5.3·10⁷ s⁻¹ = 22 | | | |
| TA / LA anomaly field, 50 K | 2.677 / 9.439 T | | same to 2·10⁻⁵ | ~2.6 / ~9.3 T (Kikkawa) |
| TA anomaly of ζ_xx, 50 K | +0.641 % | +0.641 % | +0.635 % | +5.5 % (Kikkawa Fig. 3d, read off) |
| TA anomaly of σ_xx, 50 K | +1.68 % | +1.68 % | +4.82 % | σ enhanced more than ζ (Cornelissen) |
| TA line: 0.1 T below / above the peak | +0.43 % / +0.19 % | | | steep drop above H_TA (Kikkawa) |
| disorder × s (fixed η): Γ at which the anomaly halves | 10 Δ_mp | never | never | |
| disorder × 1000 (Γ_m = 45 Δ_mp): anomaly | +0.054 % | +0.641 % | +0.635 % | |
| extra magnon rate 10 Δ_mp: anomaly | +0.78 % | +0.80 % | +0.67 % | |
| TA peak, literature linewidth: 3.5 / 10 / 20 / 50 K | 16.9 / 3.5 / 1.4 / 0.42 % | | 17.8 / 3.5 / 1.3 / 0.40 % | ~90 / 20 / 13 / 6 % (3.5, 13, 16, 50 K, read off) |
| Q_ac = 10⁶ / 10⁴ / 10³, TA anomaly 50 K | +0.44 / −0.08 / −0.38 % | | +0.42 / −0.09 / −0.41 % | |
| 300 K: f_σ − 1, f_ζ − 1, f_ζ/f_σ | −0.31 %, +0.04 %, 1.003 | same | +1.59 %, +0.04 %, 0.985 | 0.5 < f_ζ/f_σ < 1 (Cornelissen FEM) |
| 300 K nonlocal anomaly, d = 2 / 5 / 8 µm | −0.07 / +1.1 / +0.5 % | | +0.6 / −5.1 / −2.1 % | peak at d ≤ 2; −12 / −11 % at 5 / 8 µm (read off) |
| ζ(q)/ζ(0), q = 10³ / 10⁴ / 10⁵ m⁻¹ | 0.980 / 0.736 / 0.045 | | 0.980 / 0.736 / 0.045 | q → 0 limit exact to 10⁻⁴ |

## What the numbers say

* **For YIG the band picture of magnon polarons holds.** The anticrossing gap at H_TA is 22× the golden-rule
  magnon rate of Flebus. With the literature linewidth of tutorial 68 (2·10⁸ s⁻¹ at 3.5–50 K, Gilbert dominated;
  5.7·10⁸ s⁻¹ at 300 K) it is still 2–6×. With the same spin current, the coherences change the anomalies by
  10⁻⁴ at 50 K (Flebus rates) and by 0.3 % at 300 K (literature linewidth). The Wigner and Boltzmann ζ peaks agree
  within 7 % at every temperature. The LSSE peak fields, heights, asymmetric line shape and
  temperature trend are all Boltzmann physics.
* **Where the band picture fails.** Scale the magnetic and elastic disorder together. The Boltzmann anomaly does not
  change at all, because only η enters (tutorial 62). The coherent anomaly halves at Γ_m ≈ 10 Δ_mp and is gone
  (8 %) at 45 Δ_mp. Secular (relaxation-time) coherences miss this: the non-secular population–coherence coupling
  of the component-resolved damping is what restores the decoupled limit. If only the magnon is broadened and the
  phonons stay clean, the anomaly survives in both treatments.
* **The spin current matters more than the coherences.** For phonon-like polarons of long lifetime, the Weyl and
  band currents differ already on the populations: the σ anomaly at 50 K is +1.7 % vs +4.8 %, at 300 K −0.3 % vs
  +1.6 %. Cornelissen's modelling requires σ to be enhanced more than ζ (0.5 < f_ζ/f_σ < 1). The band current
  satisfies this (0.985) and gives their sign pattern with distance, peak at 2 µm and dip at ≥ 5 µm. The Weyl
  current gives 1.003 and an inverted pattern. The data therefore favour the band (proper) spin current.
* **Magnitudes.** Both treatments sit 3–10× below the measured LSSE anomalies (5 % at 50 K, tens of % at 3.5 K) and
  2–5× below the nonlocal dips. The coherences do not close this gap; it was already noted in tutorial 62.
* **Dip vs peak.** In this model a dip at H_TA comes from poor acoustic quality (Q_ac ≲ 10⁴) or η < 1, in both
  treatments. The coherences do not create the low-T dip reported by Shi et al. (2021).

## Known limitations

* **The proper spin current is only partly implemented.** Its band-diagonal part is the `band` observable, which is
  valid with the populations. Its off-diagonal torque-dipole part is not implemented. The `band` observable with
  coherences is not a valid operator once ħΓ ≳ Δ_mp (the σ anomaly jumps to +51 % at Γ_m = 10 Δ_mp), so use it only
  with `populations`.
* **Out-scattering only.** The kernel keeps the out-scattering (Redfield) part. This is exact for the odd (current)
  responses of s-wave disorder, not for even drives.
* **Extra rates are relaxation-time.** The bath rates (γ_m, ω/Q_ac) relax towards local equilibrium. A
  momentum-conserving four-magnon channel would dephase the coherences without relaxing the current; that case is
  not separated here.
* **Nonlocal signal.** It uses the diffusion model of `nonlocal_pt.lateral_nonlocal` (Cornelissen's baseline
  σ_m = 3.7·10⁵ S/m, λ_m = 9.4 µm, g_s = 3.4·10¹¹ S/m²) scaled by the computed f_σ, f_ζ and λ ∝ √f_σ. It does
  not come from the finite-q Wigner kernel: that kernel has no number conservation and no boundaries.
* **Model scope.** Rotating-wave coupling (no Bogoliubov squeezing), parabolic magnon, isotropic phonons, no c_T(T)
  softening (Cornelissen: H_TA 2.5 T at 3 K → 2.2 T at 300 K), linear response.

## Other approaches

Ye & Yu and Lei, Zou, Sharma & Yu show nicely how off-diagonal magnon correlations (a magnon spin matrix) carry spin
in noncollinear and chiral magnets, injected and detected at interfaces. Here the matrix is the Wigner function of
hybridized magnon–phonon bands, with a microscopic component-resolved collision operator, exact in q, reducing to
the Flebus Boltzmann theory when the coherences are removed. Williams & Flebus give the single chemical potential of
the fast-equilibration regime, the population limit reached here. Schmidt & Brouwer drop the fast-equilibration
assumption altogether; comparing with their low-T singular features is a natural next step.

## Try next

* `spin_current="band"` with `modes=("populations",)` against `"weyl"`: the σ anomaly at 3.5 K is +29.5 % vs −15 %.
* `Q_ac` between 10⁴ and 10⁶: where the TA peak turns into a dip.
* `disorder_scale` at 3.5 K: the low-temperature anomaly versus broadening.
