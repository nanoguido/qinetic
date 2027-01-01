# 71 · YIG: where the magnon number relaxes, and what the nonlocal data really constrain

**Goal:** tutorial 68 left two open ends. (1) The magnon-number relaxation behind λ_m was an input (α_mr). (2) The
theory σ_m (6.5×10⁷ S/m at 293 K) is 130× the extracted 5.1×10⁵ S/m, but that value was fitted with g_s fixed.
Here the number-nonconserving channels are computed from published couplings, and the nonlocal data are refitted
with σ_m, λ_m and g_s all free.

**Physics.**

| channel | vertex | ΔN | input |
|---|---|---|---|
| three-magnon dipolar splitting / confluence | V_q = −ħγμ₀M_s √(ν/2V) sin θ_q cos θ_q e^{iφ_q} (the M_z·M_⊥ term of the dipolar energy) | 1 | μ₀M_s, D, B |
| magnon → phonon conversion | B⊥ hybridization g_T, g_L (FSK Eq. 33, `magnon_polarons`), damped phonons | 1 | B⊥ = `B_PERP_YIG`, phonon decay (FSK disorder; scanned 10⁶–10¹² s⁻¹) |
| two magnons → one phonon | (ν/2)[B∥(X_xx − X_yy) − 2iB⊥X_xy] ψψ + h.c. (anomalous magnetoelastic terms) | 2 | `B_PAR_YIG`, `B_PERP_YIG`, c_L, c_T, ρ |

Golden rule with exact kinematics on the dipolar band ε = √(A(A + ħγμ₀M_s sin²θ)), A = ħγB + Dk². The energy shell
is solved for the polar angle around the first momentum; the kinematic edges are located first, so every integrand
is smooth. Linearized around the Bose distribution, the number relaxation is R = Σ_processes (ΔN)² βW_eq = Σ_k w_k Γ_n(k),
the R of `YIGMagnons.coefficients` (λ_m = √(σ_N/R)). `YIGNumberRelaxation` adds these rates to the `number`
channel of the tutorial-68 model, with α_mr = 0: nothing is fitted.

**References:**
* T. Kasuya and R. C. LeCraw, PRL **6**, 223 (1961); M. Sparks, *Ferromagnetic-Relaxation Theory* (McGraw-Hill, 1964);
  S. M. Rezende, *Fundamentals of Magnonics* (Springer, 2020): three-magnon dipolar processes
* A. Rückriegel, P. Kopietz, D. A. Bozhko, A. A. Serga and B. Hillebrands, PRB **89**, 184413 (2014): B∥, B⊥
* B. Flebus, K. Shen, T. Kikkawa, K. Uchida, Z. Qiu, E. Saitoh, R. A. Duine and G. E. W. Bauer, PRB **95**, 144420 (2017)
* L. J. Cornelissen, J. Shan and B. J. van Wees, PRB **94**, 180402(R) (2016) (arXiv:1607.01506): the data
* L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB **94**, 014412 (2016): the model

## Run

```bash
python tutorials/71_yig_number_relaxation_and_extraction/check.py results/tutorial_71   # ~4 min on 12 cores
```

```python
from qinetic.experiments.yig_number_relaxation import NumberChannels, YIGNumberRelaxation
nc = NumberChannels()                          # literature YIG band of tutorial 68
nc.rates(k, 293.0)                             # split, conf, anomalous, conversion (1/s) and the number rates
nc.relaxation(293.0)                           # R per channel, Gamma_n = R / chi, alpha_eq
YIGNumberRelaxation.literature().coefficients(293.0).lambda_m     # tutorial-68 transport + these channels

from qinetic.experiments import nonlocal_extraction as NX
data = NX.read_points("data/csw2016_fig2a.csv")
NX.fit(data[293.0])                            # sigma_m, lambda_m, g_s jointly (2D FEM of CPBDW)
```

## Input

`input.toml`: `[channels]` (golden-rule grids, temperatures, phonon decay scan), `[medium]` (tutorial-68 grids,
210 nm film), `[spacetime]`, `[checks]`, `[data]` (the read-off files and the values of the abstract), `[extraction]`
(fit weights, χ² grid, workers).

**The data are read off the figures.** `data/csw2016_fig2a.csv` (R_nl^1ω vs d, 7 temperatures), `csw2016_fig3.csv`
(λ_m vs T), `csw2016_fig5.csv` (σ_m vs T) come from the vector paths of the EPS figures of the arXiv source (marker
centres, drawn error bars). Calibration checks: 7.0 mΩ at 3.5 µm and 293 K (Fig. 4a), λ_m = 9.59 µm at 293 K and
5.58 µm at 30 K, σ_m = 5.12×10⁵ and 0.72×10⁵ S/m at 293 and 5 K (text: 9.6, 5.5, 5.1×10⁵, 0.7×10⁵). Read-off
uncertainty about 0.02 decade (triangle markers: the bounding-box centre is taken as the data point). Bars clipped at
the axis (10⁻⁶ Ω) are lower bounds.

## Reference figure

![channels at 293 K; lambda_m(T); alpha needed vs theory; joint (sigma_m, g_s) region](../../docs/images/tutorial_71_yig_number_relaxation_and_extraction.png)

## Comparison (`check.py`)

Checks of the rates:

| quantity | Qinetic | reference |
|---|---|---|
| splitting / spherical-shell integral | 1.0001 | 1 |
| confluence / analytic-root integral | 1.0000 | 1 |
| two magnons → phonon / analytic-cosine integral | 1 (2×10⁻³) | 1 |
| detailed balance Σ wΓ_split / ½Σ wΓ_conf (dipolar, 30 K) | 1.009 | 1 |
| damped conversion / golden-rule limit (γ_ph ≫ g) | 1.005 | 1 |

Number relaxation and λ_m (210 nm, tutorial-68 σ_m, α_mr = 0):

| quantity | 5 K | 30 K | 293 K | measured |
|---|---|---|---|---|
| three-magnon Γ_n = R/χ (s⁻¹) | 6.0×10⁴ | 3.5×10⁵ | 3.3×10⁶ | |
| three-magnon α_eq | 1.9×10⁻⁷ | 4.5×10⁻⁷ | 1.5×10⁻⁶ | |
| two magnons → phonon, Γ_n (s⁻¹) | 5×10² | 5×10³ | 5×10⁴ | |
| conversion, Γ_n (s⁻¹), FSK phonon damping | 30 | 2 | 2 | |
| α needed with the literature σ_m | 6.9×10⁻⁶ | 5.9×10⁻⁶ | 8.8×10⁻⁷ | |
| α needed with the extracted σ_m (Fig. 5) | 8×10⁻⁷ | 1.4×10⁻⁷ | 6.9×10⁻⁹ | tutorial-13 fit: 6.9×10⁻⁹ |
| λ_m drift diffusion (µm) | 42 | 20 | 7.2 | 7.1 / 5.5 / 9.6 ± 0.9 |
| λ_m space time (µm) | | 35 | 9.8 | 5.5 / 9.6 ± 0.9 |
| λ_m, Gilbert α = 10⁻⁴ (tutorial 68) | 1.9 | 1.4 | 0.9 | |

Refit of the nonlocal signal (2D FEM, log10 R, weights = drawn bar ⊕ 0.02 decade; Pt constants of CPBDW):

| T (K) | authors' procedure σ_m (S/m) | Fig. 5 | joint σ_m | joint λ_m (µm) | joint g_s (S/m²) | at theory σ_m: g_s, Δχ² |
|---|---|---|---|---|---|---|
| 293 | 5.6×10⁵ | 5.1×10⁵ | 5.5×10⁵ (±0.2 dec) | 9.6 | at the bound (10¹⁶) | 1.4×10¹², **8.2** |
| 200 | 5.3×10⁵ | 6.3×10⁵ | 5.1×10⁵ | 9.7 | at the bound | 1.1×10¹², 6.9 |
| 140 | 4.9×10⁵ | 5.8×10⁵ | 4.7×10⁵ | 7.8 | at the bound | 1.0×10¹², 4.3 |
| 100 | 3.4×10⁵ | 5.6×10⁵ | 3.5×10⁵ | 6.4 | at the bound | 9×10¹¹, 2.1 |
| 60 | 2.0×10⁵ | 4.2×10⁵ | 2.4×10⁵ | 5.2 | at the bound | 6.5×10¹¹, 2.7 |
| 25 | 5.6×10⁴ | 1.3×10⁵ | 1.4×10⁵ (±1.1 dec) | 5.5 | 7×10¹⁰ | 1.7×10¹¹, **0.13** |
| 12.5 | 2.4×10⁴ | 7.1×10⁴ | 2.9×10⁴ | 10 | 3×10¹⁰ | 5×10¹⁰, 0.84 |

Δχ² is scaled by χ²_min/dof (about 5 at T ≥ 100 K: scatter beyond the bars); "at theory σ_m" re-fits λ_m and g_s (profile). "At the bound": the best g_s sits at the upper limit 10¹⁶ S/m² (transparent contacts), so only a lower bound exists. Panel (d) shows the region with λ_m fixed at the joint fit (conditional, a 31 × 31 grid). Space-time profile of the theory medium
(tutorial-68 transport + three-magnon relaxation, λ_th = 9.8 µm at 293 K, 39 µm at 25 K), amplitude and g_s free:
χ² 22.9 against 24.7 for drift diffusion at 293 K; at the theory amplitude Δχ² = 2.6 (293 K, g_s = 1.8×10¹²) and 8.3
(25 K).

**What the numbers say.**
* **Three-magnon dipolar processes give the right magnitude at room temperature.** With the theory σ_m and nothing
  fitted, λ_m(293 K) = 7.2 µm in drift diffusion and 9.8 µm in the space-time solver, against 9.6 ± 0.9 µm. The
  equivalent Gilbert parameter, 1.5×10⁻⁶, is within a factor 2 of what the theory σ_m needs (8.8×10⁻⁷). It is 70×
  below the FMR α, which therefore cannot be the relaxation of thermal magnons.
* **They do not give the minimum.** Γ_n grows about linearly with T, as σ_m does, so λ_m rises monotonically as T drops
  (20 µm at 30 K, 42 µm at 5 K). The data fall to 5.5 µm at 30 K. Below 100 K the theory σ_m would need a relaxation
  10× stronger than the three-magnon one.
* The magnetoelastic channels are small. Two magnons → phonon is allowed only for 2Dk < ħc (subthermal magnons):
  1.5 % of the three-magnon rate. The B⊥ conversion stays below 0.2 × three-magnon even for phonon decay rates up to
  10¹² s⁻¹; with the FSK phonon damping it is six orders smaller.
* **The extraction constrains one combination, not σ_m alone.** σ_m and g_s are correlated (−0.95 to −0.98). Above
  60 K the data prefer transparent contacts (g_s at the upper bound), where R ∝ σ_m; the extracted σ_m then does not
  depend on g_s, and the theory σ_m needs g_s ≈ 10¹² S/m², 10× below the SMR value. In the 2D drift-diffusion model
  this is excluded at 293 K (Δχ² = 8.2): opaque contacts make the decay a pure exponential, flatter near the injector
  than measured. With the space-time profile of the theory medium (non-exponential near the source) the same point is
  allowed (Δχ² = 2.6). At 25 K and 12.5 K the theory σ_m is compatible with drift diffusion (Δχ² = 0.13, 0.84); the
  low-T σ_m is not constrained by the d-dependence (±1.1 decade).
* So at room temperature the 130× gap between theory and extracted σ_m sits in the interface, if the transport is
  treated kinetically. At low temperature the gap is in λ_m: no channel computed here makes it short enough.

## Known limitations

* Number basis: the Bogoliubov squeezing of the dipolar band (v_k² ≲ (μ₀M_s/4ε)²) is dropped; it matters only for
  k ≲ 10⁸ m⁻¹. Bulk dipolar band: no film modes (k ≲ 1/210 nm), no surface (two-magnon) scattering. Three-magnon
  processes also change the momentum; they are added to the Matthiessen total as the Gilbert term of tutorial 68.
* The three-magnon operator enters as a diagonal rate Γ_n = (Γ_split + Γ_conf)/3 (exact R, approximate k-distribution
  in the space-time solver). Four-magnon number-nonconserving dipolar terms and the 20-sublattice optical branches
  (tutorial 70) are not included.
* Conversion: the FSK elastic disorder is the only phonon damping; anharmonic damping is covered by the scan, not
  computed.
* Extraction: Pt σ_e, θ_SH, λ_s fixed at CPBDW values for all T (the authors used the measured σ_e(T), not given);
  that explains part of the factor-2 difference with Fig. 5 below 140 K. Only Fig. 2a (7 temperatures) is refitted,
  not the 25 temperatures of Fig. 4. The `spacetime` model uses `two_contact` (thin film, absorbing plane contacts),
  which agrees with the 2D FEM within 2.5 % for drift diffusion; the non-invasive detector of
  `nonlocal_pt.nonlocal_noninvasive` overestimates these signals ~100× (the strips absorb almost every magnon).
* Read-off data: about 0.02 decade uncertainty; error bars clipped at the axis.

## Try next

* `NumberChannels(gamma_ph=1e11)`: how strong phonon damping must be before the B⊥ conversion matters.
* `NX.fit(data[T], model="spacetime", transport=kernel, free=("sigma_m", "g_s"))` at other temperatures.
* `B=0.1` in the tutorial-68 model: the gap removes the subthermal magnons that dominate χ.
