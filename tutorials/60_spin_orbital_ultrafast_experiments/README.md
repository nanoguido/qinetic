# 60 · Virtual spin, orbital and ultrafast experiments: harmonic Hall SOT, Kerr microscopy, TR-MOKE

> **Lesson 3.17** · level 3, nonlinear, light, lab · ⏱ 60 minutes · 🔬 virtual experiment (⚡ electrons, 🧲 spins, 💡 light)
> **Before:** [lesson 3.16](../59_electron_transport_experiments) (electron transport experiments) · **Next:** [lesson 4.1](../08_phonons_and_polarons) (phonons and magnon polarons)

## 🎯 What you will learn

* how spin-orbit torques are measured: effective fields tilt a magnet, and a Hall cross reads the tilt at 1ω and 2ω;
* the harmonic Hall analysis of Hayashi *et al.*, and why the planar Hall correction matters;
* how a Kerr microscope sees a current-induced spin or orbital accumulation, and what the probe size and optical
  depth do to it;
* how a pump-probe Kerr experiment records ultrafast demagnetization, from the absorbed energy to M(t).

**References:** K. Garello *et al.*, Nat. Nanotechnol. **8**, 587 (2013); M. Hayashi, J. Kim, M. Yamanouchi and H. Ohno,
PRB **89**, 144425 (2014); Y.-G. Choi *et al.*, Nature **619**, 52 (2023); Y. K. Kato, R. C. Myers, A. C. Gossard and
D. D. Awschalom, Science **306**, 1910 (2004); E. Beaurepaire, J.-C. Merle, A. Daunois and J.-Y. Bigot, PRL **76**, 4250
(1996); B. Koopmans *et al.*, Nat. Mater. **9**, 259 (2010).

## 📐 The physics: three set-ups, from the response to the reading

### E3. Harmonic Hall measurement of spin-orbit torques

**1. Torques as fields.** The engine (`engines.torques`, lesson 4.13) gives the torque of a Rashba ferromagnet per
applied field, T = τ<sub>FL</sub> m × e + τ<sub>DL</sub> m × (e × m). Dividing by the magnetization per area turns it into
effective fields, T = −M<sub>s</sub>t<sub>F</sub> m × B: a damping-like B<sub>D</sub>(σ × m) and a field-like B<sub>F</sub>σ, with σ = ŷ for
a current along x. The stack resistivity converts V/m into A/cm².

**2. The macrospin.** A perpendicular magnet (anisotropy field B<sub>K</sub>, m = sẑ) in an in-plane field B tilts
quasi-statically, following the current I(t) = I₀ sin ωt. The Hall voltage V = I[R<sub>A</sub>m<sub>z</sub> + R<sub>P</sub>m<sub>x</sub>m<sub>y</sub>]
(anomalous and planar Hall, ξ = R<sub>P</sub>/R<sub>A</sub>) then has a 2ω part.

**3. The analysis.** To lowest order in B/B<sub>K</sub>, m<sub>x</sub> = (B<sub>x</sub> + iΔ<sub>L</sub>)/B<sub>K</sub>, m<sub>y</sub> = (B<sub>y</sub> + iΔ<sub>T</sub>)/B<sub>K</sub>
with i = I/I₀, and (Hayashi *et al.* 2014, Eqs. 6–7, with their ξ<sub>H</sub> = ξ/2)

$$
b_{x,y} = \frac{\partial V_{2\omega}/\partial B_{x,y}}{\partial^2 V_\omega/\partial B_{x,y}^2},\qquad
\Delta_L = -\frac{2(b_x + s\,\xi\,b_y)}{1-\xi^2},\qquad \Delta_T = -\frac{2(b_y + s\,\xi\,b_x)}{1-\xi^2} .
$$

Δ<sub>L</sub> = sB<sub>D</sub> and Δ<sub>T</sub> = B<sub>F</sub>. The derivation is at the top of `src/qinetic/experiments/harmonic_hall.py`.

### E4. Kerr microscopy of an orbital (or spin) accumulation

**1. The accumulation.** The orbital Hall current of a light metal, j<sub>src</sub> = θj/e, relaxes over l<sub>L</sub>. In a bar with
open edges (the same solution as lesson 3.8; S. Zhang, PRL **85**, 393 (2000)):

$$
s(y) = \frac{j_{\rm src}\,\lambda}{D}\,\frac{\sinh(y/\lambda)}{\cosh(W/2\lambda)} ,
$$

and likewise across the thickness d, between the two faces, with the length l<sub>L</sub>.

**2. The Kerr rotation.** The probe (Gaussian, FWHM w) samples the column density below the surface over the
optical depth δ:

$$
\theta_K(y_0) = C_{MO}\int dy\,G(y-y_0)\int_0^d dz\,s(y,z)\,e^{-z/\delta} .
$$

C<sub>MO</sub> is an explicit device parameter (it depends on the photon energy and the band structure), calibrated with the
(θ<sub>K</sub>, accumulated moment) pair of Choi *et al.* for Ti. A thin film shows both faces, with opposite signs.

### E5. Time-resolved MOKE of ultrafast demagnetization

**1. The absorbed energy.** A pump of fluence F, absorptance A, absorbed over the depth d: E = FA/d.

**2. The temperatures.** Electrons (C<sub>e</sub> = γ<sub>e</sub>T<sub>e</sub>) and phonons exchange heat through g<sub>ep</sub>; in Beaurepaire's 3TM the
spins are a third bath with their own temperature, and M follows M(T<sub>s</sub>). In the M3TM (Koopmans *et al.* 2010)
Elliott–Yafet scattering flips spins; for S = 1/2

$$
\frac{dm}{dt} = R\,m\,\frac{T_p}{T_C}\Big[1 - m\coth\frac{mT_C}{T_e}\Big] .
$$

**3. The reading.** The probe (FWHM τ<sub>p</sub>) averages the Kerr rotation, θ<sub>K</sub>(t) = θ<sub>K0</sub>∫dt′ G(t − t′) M(t′)/M(0).
A probe as long as the demagnetization fills in the minimum. The formulas are in `engines/demagnetization.py` and
`experiments/tr_moke.py`.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[harmonic_hall]` | Rashba lattice (`t`, `lam`, `Delta`, `mu`, `T`, `N`), units, `tau_fs`, magnet (`Ms_A_per_m`, `tF_nm`), `rho_uohm_cm`, `j_A_cm2`, `B_K_T`, `R_A_ohm`, `xi`, `sweep_T` | τ sets only the field-like (Boltzmann) part |
| | `garello_DL_mT`, `garello_FL_mT` | published values for comparison |
| `[kerr]` | `thickness_nm` (sweep), `l_L_nm = 74`, `delta_nm = 20`, `j_A_cm2`, `theta_K_nrad`, `M0_muB_per_atom`, `n_atoms_m3`, `bar_width_um`, `probe_fwhm_um`, `lateral_lambda_um` | C<sub>MO</sub> is calibrated from `theta_K_nrad` and `M0` |
| `[trmoke]` | `t_ps`, `probe_fs = 60`, `fluence_mJ_cm2`, `film_nm`, `fluences_mJ_cm2`, `absorptance = 0.3` | the absorptance of the M3TM series is a device choice |

## ▶️ Run it

```bash
python tutorials/60_spin_orbital_ultrafast_experiments/check.py results/tutorial_60     # about 15 s
```

```
E3 field-like field per 1e7 A/cm^2 (mT)                           -6.05493      -6.05493  ok   (engine (Boltzmann part, tau = 10 fs))
E3 damping-like field per 1e7 A/cm^2 (mT)                        -0.324787     -0.324787  ok   (engine (intrinsic part); Garello: 5.0 mT, mostly the spin Hall effect of Pt)
E3 Hayashi analysis: Delta_L / B_D                                  1.0183             1  ok   (Hayashi et al. 2014)
E3 without the planar Hall correction: Delta_L / B_D              -4.58044      -4.58044  ok   (xi = 0.3 left out)
E4 theta_K(9 nm) / theta_K(90 nm)                               0.00541485    0.00541485  ok   (l_L = 74 nm, delta = 20 nm)
E4 the edge peak decreases with the probe size   1.12e+03 > 699 > 356 nrad                ok
E5 T_s maximum, Weiss C_s(T_s) (K)                                 520.678       520.678  ok   (Beaurepaire et al. 1996: ~580 K)
E5 T_s maximum, constant C_s (K)                                   604.836       604.836  ok   (Beaurepaire et al. 1996: ~580 K)
E5 M3TM: the demagnetization grows with fluence     0.0483, 0.116, 0.285, 0.472                ok
```

**What to look at in the figure:** the 2ω Hall voltage against the in-plane field along x and y; the Kerr rotation
of Ti against thickness and the lateral scans with three probe sizes; the TR-MOKE trace of Ni and the M3TM fluence
series.

![2ω Hall voltage vs in-plane field along x and y; Kerr rotation of Ti vs thickness (Choi et al. point) and lateral scans with three probe sizes; TR-MOKE trace of Ni from Beaurepaire's 3TM with a 60 fs probe and the M3TM fluence series](../../docs/images/tutorial_60_spin_orbital_ultrafast_experiments.png)

## 🐍 The same from Python

```python
from qinetic.experiments import harmonic_hall as HH, kerr_microscopy as KM, tr_moke as TM
f = HH.fields_from_torque(tau_FL, tau_DL, length_A, Ms, t_F)          # T per V/m
dev = HH.Device(B_K=1.0, R_A=1.0, R_P=0.3, B_D=..., B_F=...)
HH.analyse(HH.sweep(dev, B, 0), HH.sweep(dev, B, 1), xi=0.3, s=1)     # Delta_L, Delta_T
KM.surface_kerr(t, j, theta, D, l_L, C_MO, delta); KM.kerr_scan(y0, W, j, theta, D, lam, C_MO, w_probe, d)
TM.trmoke_m3tm("Ni", 2.0, 0.3, 22e-9, t_ps, tau_probe_ps=0.06)
```

## 📏 Convergence and common mistakes

* **Small-angle analysis.** The Hayashi formulas need |B| ≪ B<sub>K</sub>; the sweep here is ±0.08 T for B<sub>K</sub> = 1 T, and
  the analysis recovers the fields to 2 %.
* **The planar Hall correction** matters whenever B<sub>F</sub> ≫ B<sub>D</sub>: without it Δ<sub>L</sub> even has the wrong sign
  (−4.6 B<sub>D</sub>).
* **C<sub>MO</sub> is not universal.** It changes with δ (exercise 2); calibrate it for each set-up.
* **The probe limits the time resolution** (exercise 3).

## 🧪 From the model to a real experiment

In Pt/Co the damping-like field comes mostly from the spin Hall current of Pt; a 2D Rashba model has only the
interfacial intrinsic part and falls short by about 15 times. The field-like field depends on τ (10 fs here) and
lands within a factor 2 of Garello *et al.* For Ti, Choi *et al.* measured the Kerr rotation of the orbital
accumulation, which fixes C<sub>MO</sub> here; Kato *et al.* did the spin analogue in GaAs, which has no published row
because we could not read their numbers. Beaurepaire's measured Ni spin temperature (~580 K) and Kerr minimum
(~2 ps) lie between the two limits of the spin heat capacity.

## 📊 Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| field-like field per 10⁷ A/cm² | −6.1 mT | −3.2 mT (Garello et al., Pt/Co/AlOx) |
| damping-like field per 10⁷ A/cm² | −0.32 mT (intrinsic Rashba) | 5.0 mT (Garello et al., lower bound) |
| Hayashi analysis: ΔH_L/B_D, ΔH_T/B_F | 1.018, 1.001 | 1 (fields that went in) |
| ΔH_L/B_D without the planar Hall correction | −4.6 | — |
| Kerr rotation at 90 nm (calibration) | −48.3 nrad | −48.3 nrad per 10⁷ A/cm² (Choi et al., Fig. 2c) |
| θ_K(9 nm)/θ_K(90 nm), l_L = 74 nm, δ = 20 nm | 0.0054 | — |
| edge peak vs probe FWHM 0.2, 1, 3 μm | 1120, 699, 356 nrad | decreases |
| absorptance implied by T_e,max = 675 K, 7 mJ/cm², 22 nm | 0.37 | in (0, 1) |
| T_s maximum, Weiss / constant C_s | 521 / 605 K | ~580 K (Beaurepaire, measured) |
| Kerr minimum, the two C_s limits, 60 fs probe | 3.8 / 1.0 ps | ~2 ps (measured) |
| M3TM drop at 0.5, 1, 2, 3 mJ/cm² (A = 0.3) | 0.05, 0.12, 0.29, 0.47 | grows with fluence |

**Reading the comparison.**
* **Damping-like field.** In Pt/Co the damping-like field comes mostly from the spin Hall current of Pt. A 2D
  Rashba model has only the interfacial intrinsic part, so it falls short by ~15×.
* **Field-like field.** It depends on τ (10 fs here) and lands within a factor 2 of Garello et al.
* **Planar Hall correction.** It matters whenever B_F ≫ B_D. Without it, the longitudinal field even comes out with
  the wrong sign.
* **Kato et al. (GaAs).** We could not read their numbers (spin density, Kerr rotation), so the lateral scan has no
  published row.

## ✍️ Exercises

1. **No planar Hall effect.** `xi = 0.0`.
   <details><summary>Solution</summary>The analysis with and without the correction coincide: Δ<sub>L</sub>/B<sub>D</sub> = 1.00312
   both (−4.58 with ξ = 0.3 and no correction). Δ<sub>T</sub>/B<sub>F</sub> = 1.0007.</details>
2. **A deeper optical probe.** `delta_nm = 200.0` (larger than the films).
   <details><summary>Solution</summary>θ<sub>K</sub>(9 nm)/θ<sub>K</sub>(90 nm) falls from 0.0054 to 0.0014: the probe now sees both
   faces, whose accumulations have opposite signs and nearly cancel. Calibrating to the same −48.3 nrad needs
   C<sub>MO</sub> = −4.61 × 10⁻²⁴ instead of −2.18 × 10⁻²⁴ rad m², and the edge peaks become 3560 > 2230 > 1130 nrad.
   The field-like and damping-like fields do not change.</details>
3. **A slow probe.** `probe_fs = 500.0`.
   <details><summary>Solution</summary>The M3TM drops become 0.0273, 0.0668, 0.178, 0.333 (from 0.0483, 0.116, 0.285,
   0.472): a 0.5 ps probe averages over the fast minimum of Ni. The Kerr minimum of the 3TM moves to
   1.07–3.79 ps (from 0.995–3.76 ps), and the check that the probe changes it by less than 10⁻³ reads 3.6 × 10⁻⁴.</details>
4. **Half the absorptance.** `absorptance = 0.15`.
   <details><summary>Solution</summary>The M3TM series becomes 0.021, 0.0483, 0.116, 0.197: each value equals the
   A = 0.3 value at half the fluence (0.0483 at 1 mJ/cm² here, at 0.5 mJ/cm² before). Only the absorbed energy
   FA/d enters.</details>

## 🔗 What comes next

* [Lesson 4.13](../51_torques_and_orbitronics): the spin-orbit torques and orbital Edelstein effect behind E3 and E4.
* [Lesson 6.1](../52_time_dependent_dynamics): real-time kinetics, including the temperature models of E5.
* [Lesson 4.1](../08_phonons_and_polarons): level 4 starts with phonons and magnon polarons.
