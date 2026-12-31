# 68 · Realistic YIG magnon transport: literature couplings, nothing fitted

**Goal:** find out whether the known scattering channels of YIG, with their published strengths, explain the
measured magnon spin conductivity σ_m(T), relaxation length λ_m(T) and LSSE peak. Tutorial 13 (part 3) needed an
exchange striction b ≈ 2.6×10³ to reach the data, against b ~ 1–10.

**Physics.** The 3D acoustic branch ε = Δ + Dk² of `experiments/yig_magnons.py`. `YIGMagnons.literature()` switches
on every channel with literature inputs:

| channel | vertex / rate | input (source) |
|---|---|---|
| magnetoelastic B∥ (new) | two magnons + one phonon, G ψ†ψ (X_xx + X_yy − 2X_zz), G = B∥ gμ_B/M_s ≈ 0.28 meV, k-independent; LA weight 4/5, TA1 6/5, TA2 0; golden rule, exact kinematics | nB∥ = 3.48×10⁵ J/m³ (Rückriegel et al. 2014, Eqs. 3.1, 3.7, 3.32a); c_L, c_T, ρ |
| exchange striction | b D (k·k′), LA phonons | b = 3: Bloch's rule J ∝ r⁻¹⁰ (an estimate, not a fit) |
| disorder (new) | 2πXρ(ω), mean free path 4π(D/ħ)²/X = 81 µm | X = 10⁻⁵ m³/s² (Flebus et al. 2017, Eq. 32, Sec. IV A) |
| Gilbert (number relaxation) | 2αε/ħ | α = 10⁻⁴, the FMR value (Flebus et al. 2017, Table I) |
| four-magnon exchange (new) | Dyson vertex −(Dν/2V)(k₁·k₂), golden rule; **conserves momentum** (Callaway form) | D, M_s |
| film boundaries | v/L_b | L_b = film thickness |

B⊥ (6.96×10⁵ J/m³, the coupling of the magnon polarons of tutorial 62) only enters the one-phonon hybridization and
the anomalous two-magnon terms, which are left out. Callaway: the normal collisions relax towards the drifting
distribution. For a parabolic band the number current is proportional to the momentum, so the closed form
(Sherman–Morrison of `engines.spacetime.conserving_relaxation`) removes the subthermal excess of the RTA.

**References:**
* L. J. Cornelissen, J. Shan and B. J. van Wees, PRB **94**, 180402(R) (2016) (arXiv:1607.01506): σ_m, λ_m vs T
* T. Kikkawa, K. Uchida, S. Daimon, Z. Qiu, Y. Shiomi and E. Saitoh, PRB **92**, 064413 (2015): LSSE vs thickness
* A. Rückriegel, P. Kopietz, D. A. Bozhko, A. A. Serga and B. Hillebrands, PRB **89**, 184413 (2014): B∥, B⊥
* B. Flebus et al., PRB **95**, 144420 (2017): disorder X, α (Table I)
* J. Callaway, Phys. Rev. **113**, 1046 (1959); L. J. Cornelissen et al., PRB **94**, 014412 (2016)

## Run

```bash
python tutorials/68_realistic_yig_magnon_transport/check.py results/tutorial_68      # ~80 s on 12 cores
```

No `qkt` run. In Python:

```python
from qinetic.experiments.yig_magnons import YIGMagnons
m = YIGMagnons.literature(L_b=210e-9)          # every channel, literature inputs
m.rates(k, 293.0)                              # dict of rates (1/s) per channel
m.coefficients(293.0)                          # sigma_m, L, lambda_m (Callaway); four_magnon="rta"/"off" to compare
m.spacetime(293.0).coefficients()              # the same operator in the space-time solver: exact lambda_m
YIGMagnons().calibrate(5.1e5, 293.0, 9.6e-6)   # the exchange-striction fit of tutorial 13, kept as an option
```

## Input

`input.toml`: `[grid]` (k, phonon and four-magnon quadratures), `[conductivity]` (film, temperatures), `[data]`
(the values of Cornelissen, Shan, van Wees 2016 and the g_s of their extraction), `[spacetime]`, `[lsse]` (the
Kikkawa thicknesses), `[nonlocal]` (strip distance).

## Reference figure

![rates per channel at 293 K; sigma_m(T), lambda_m(T) against Cornelissen 2016; LSSE vs thickness](../../docs/images/tutorial_68_realistic_yig_magnon_transport.png)

## Comparison (`check.py`)

Closed forms (checked):

| quantity | Qinetic | reference |
|---|---|---|
| ⟨\|q̂·Q·e\|²⟩ LA / TA1 / TA2 | 0.8 / 1.2 / 0 | 4/5, 6/5, 0 |
| magnetoelastic rate, classical phonons | ratio 1 (10⁻⁷) | polynomial closed form |
| disorder mean free path | 80.83 µm | 4π(D/ħ)²/X (Flebus Eq. 32) |
| Callaway σ_N | ratio 1 (10⁻⁶) | o_J C⁻¹ o_J of the full space-time operator |
| four-magnon golden rule | within 4 standard errors | Monte Carlo of the 6D integral (`tests/test_yig_literature_transport.py`) |

Against the measurements (210 nm film; printed, not fitted):

| quantity | literature model | measured |
|---|---|---|
| σ_m(293 K) | 6.5×10⁷ S/m | 5.1 ± 0.2 ×10⁵ S/m |
| σ_m(5 K)/σ_m(293 K) | 0.0095 | 0.14 ± 0.08 |
| λ_m(293 K): drift diffusion / space time | 0.90 / 3.1 µm | 9.6 ± 0.9 µm |
| λ_m(30 K): drift diffusion / space time | 1.36 / 3.4 µm | 5.5 ± 0.7 µm (minimum) |
| LSSE peak, 1 mm slab | 10 K | ~75 K |
| LSSE peak, 1 mm / 10.4 / 1.09 / 0.31 µm | 10 / 40 / 200 / 250 K | moves up as the film thins |
| exchange-striction fit (tutorial 13): b, λ_m(30 K) | 2.6×10³, 41 µm | b ~ 1–10; 5.5 µm |

**What the numbers say.**
* The new channels are weak. At 293 K the magnetoelastic rate of thermal magnons is 5×10⁵ s⁻¹. This agrees with
  the ≥ 480 ns magnon–phonon lifetimes of Rückriegel et al. The disorder rate is ≤ 4×10⁸ s⁻¹ and Gilbert damping
  ≤ 8×10⁹ s⁻¹. All of them stay below 0.1 × the boundary rate v/210 nm at 30 and 293 K, from 0.1 k_T to k_T.
* So the film boundaries set σ_m. Removing every bulk channel changes σ_m(293 K) by 4 %. Normal four-magnon
  collisions are as fast as the boundaries for thermal magnons at 293 K. Momentum sharing (Callaway) still changes
  σ_m by only 3 %, because the thermal magnons also lose their momentum at the boundaries.
* To reach 5.1×10⁵ S/m, a constant τ would have to be 0.1 ps, a thermal mean free path of 3.7 nm. No channel with a
  published strength comes close.

**The measured σ_m is itself model-dependent.** It comes from a finite-element drift-diffusion fit with σ_m the
only free parameter. The interface conductance g_s = 1.5×10¹³ S/m² is fixed from SMR and scaled as (T/293 K)^1.5.
The authors find the model within a factor ~2 of the data, and call it questionable at low T ("the interfaces
become increasingly opaque"). σ_m and g_s trade off. With the same Pt and λ_m = 9.6 µm, the theory σ_m gives 35×
the measured 293 K signal at g_s = 1.5×10¹³ S/m². With g_s = 1.2×10¹² S/m², 13× more opaque, it gives the
measured signal. So the 293 K discrepancy may lie in the interface, not in the bulk. The temperature dependence
(0.0095 against 0.14) and λ_m are not fixed that way.

## Known limitations

* One isotropic parabolic branch in a Debye sphere: no optical branches, no zone-boundary flattening, no dipolar
  dispersion below the gap scale. 62 % of σ_N(293 K) comes from k < 0.3 k_T, where the parabola holds. The 20-sublattice
  spectrum (Princep et al. 2017) would change the thermal 38 %, not the boundary-limited conclusion. It is not
  implemented here.
* Boundaries in the Casimir form v/L_b. Partly specular surfaces or Fuchs–Sondheimer in-plane transport would make
  σ_m larger still.
* M along a cubic axis, direction-averaged rates. The anomalous B∥/B⊥ terms (two-magnon creation by a phonon),
  three-magnon dipolar processes and two-magnon surface scattering are left out. Linewidths of dipolar magnons in
  YIG films (MHz) suggest they also stay far below the boundary rate; this is not computed here.
* Gilbert damping with the FMR α as the only number relaxation. The measured λ_m needs a weaker one, as in
  tutorial 13. The space-time λ_m (3.1 µm) exceeds the drift-diffusion √(σ_N/R) (0.9 µm) through the slow,
  weakly damped low-energy magnons.
* LSSE with drift diffusion in the film (`spin_seebeck.lsse_1d`), no phonon heat or interface Kapitza resistance.
  In the 1 mm slab the bulk channels are too weak to cut the signal above 10 K.

## Try next

* `YIGMagnons.literature(four_magnon="rta")`: four-magnon collisions treated as resistive. That is the usual
  Matthiessen mistake, and here it lowers σ_m(293 K) by 12 %.
* `L_b=1e-3`: bulk YIG. σ_m is then set by the Gilbert damping and the exchange striction, and the four-magnon
  collisions share the momentum.
