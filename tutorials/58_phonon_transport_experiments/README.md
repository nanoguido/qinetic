# 58 · Virtual phonon transport experiments: 3ω, thermal Hall bar, chiral phonon Zeeman splitting

**Goal:** turn phonon response coefficients into what a lab measures: a 3ω voltage, the temperature differences
of a thermal Hall bar, and the Zeeman splitting of a circularly polarized phonon.

**Physics.**
* **3ω method (P1).** An AC current at ω heats a metal line at 2ω. The line's resistance follows its
  temperature, so the voltage gets a 3ω part. The in-phase V₃ω falls linearly with ln ω, and the slope gives κ
  without knowing the diffusivity: κ = −(P/2πl) / (d Re ΔT / d ln ω).
* **The Si substrate (P1).** The Morelli–Heremans–Slack (MHS) model: one LA and two TA branches, each linear up to
  its own Debye temperature (from the zone-boundary frequency: 586 K and 240 K for Si). Umklapp ∝ γ²ω²T e^{−θ/3T},
  normal processes (LA ∝ ω²T³, TA ∝ ωT⁴) with coefficients fixed by the same γ, isotopes ∝ Γω⁴/v³, boundaries v/d.
  Callaway's drift term is kept for each branch separately. Every number comes from MHS Tables I–III. The states go
  through `phonon_scattering.thermal_conductivity`. Cards for Ge, diamond and GaN come with it.
* **Thermal Hall bar (P2).** With no transverse heat current, ∂_yT = (κ_xy/κ_yy) ∂_xT. Measuring ΔT_x and
  ΔT_y, odd in the field, gives κ_xy = −κ_xx (l/w) ΔT_y/ΔT_x. κ_xy comes from the Raman phonon model of tutorial 21
  (the engine's τ⁰ Hall coefficient). κ_xx is that model's Drude part plus a background of the other phonons.
* **Chiral phonon Zeeman splitting (P3).** Ions with Born charge Z_i e circling with angular momentum l_i carry
  μ_ph = Σ Z_i e ħ l_i / 2M_i (Juraschek–Spaldin). The circular pair splits by ħΔω = 2μ_ph B. The same splitting
  follows exactly from the equations of motion with the Lorentz force. That force is the Raman term of
  `models.phonons` with h_i = Z_i e B / 2M_i.

**References:**
* D. G. Cahill, Rev. Sci. Instrum. **61**, 802 (1990)
* D. T. Morelli, J. P. Heremans and G. A. Slack, PRB **66**, 195304 (2002) (MHS): the substrate model and every parameter
* J. Callaway, Phys. Rev. **113**, 1046 (1959); C. J. Glassbrenner and G. A. Slack, Phys. Rev. **134**, A1058 (1964) (Si data, as plotted by MHS)
* X. Li, B. Fauqué, Z. Zhu and K. Behnia, PRL **124**, 105901 (2020); G. Grissonnanche *et al.*, Nature **571**, 376 (2019)
* D. M. Juraschek and N. A. Spaldin, Phys. Rev. Materials **3**, 064405 (2019); A. Baydin *et al.*, PRL **128**, 075901 (2022)

## Run

```bash
python tutorials/58_phonon_transport_experiments/check.py results/tutorial_58     # ~9 s
```

No `qkt run` is needed: `input.toml` holds the devices and materials, and `check.py` calls the modules.

## Input

`[three_omega]` (heater, current, frequency sweep), `[hall_bar]` (bar, heat, units, and the phonon model under
`[hall_bar.model]`, `[hall_bar.phonons]`, …), `[zeeman]` (masses, Born charge, fields). From Python:

```python
from qinetic.experiments import three_omega as TO, thermal_hall_bar as TH, phonon_zeeman as PZ
k = TO.kappa_debye(TO.SILICON, 300.0, method="callaway")   # W/m/K through phonon_scattering (~151)
TO.kappa_debye_closed_form(TO.GERMANIUM, 300.0, method="callaway")  # also DIAMOND, GAN; .with_(Gamma=0.0): pure
sw = TO.frequency_sweep(f_hz, 10e-3, TO.LineHeater(), k, TO.SILICON.C)
TO.kappa_from_slope(f_hz, sw["V3"], 10e-3, TO.LineHeater())   # = k
K, _ = TH.kappa_from_engine(g, T, tau, energy_meV, layer_spacing_A, kappa_background=30.0)
TH.bar_temperatures(1e-3, K, TH.HallBar())                    # Delta T_x, Delta T_y (K)
w0, eps, l = PZ.circular_doublet(Dynamics(model)); PZ.phonon_moment(l, [Z, -Z], masses)
```

## Reference figure

![3ω voltage vs heating frequency with κ(T) of the Si Morelli–Heremans–Slack card (dotted: the earlier single-cutoff card; dot: measured); thermal Hall angle of the model against SrTiO3 and La2CuO4; Zeeman splitting of the circular optical phonon (ionic moment) against the measured PbTe value](../../docs/images/tutorial_58_phonon_transport_experiments.png)

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| κ from the V₃ω slope / input κ | 1.0007 | 1 (Cahill's slope formula) |
| Si κ(300 K), engine (Callaway per branch) / radial integrals | 150.75 / 150.75 W/mK | — |
| **Si κ(300 K)** | **151 W/mK** | **≈150 W/mK** measured (≈1.5 W/cmK, read from MHS Fig. 2, data of Glassbrenner–Slack) |
| Si κ(300 K): one common Callaway drift / RTA / v1.0 single-cutoff card | 147 / 27.7 / 749 W/mK | — |
| B_U, B_N from γ / MHS Table III (Ge LA, TA; Si TA; C LA; GaN LA) | 0.98 – 1.05 | 1 (two printed digits) |
| B_U, B_N from γ / Table III: Si LA, C TA, GaN TA | 1.19–1.20, 0.79–0.83, 1.32–1.38 | the printed numbers follow from γ_L(Si) = 1.0, γ_T(C) ≈ 1.0, γ_T(GaN) ≈ 0.6 |
| Γ of Si / GaN (Table II compositions, Eq. 16) | 2.01 / 2.74 ·10⁻⁴ | 2.0 / 2.74 ·10⁻⁴ (MHS Table II) |
| isotope effect at 300 K (natural → Γ = 0): Ge, Si, C | 28.0, 13.0, 21.9 % | 28, 12, 23 % (MHS Table III, model) |
| isotope effect at 300 K: GaN | 10.0 % | 5 % (MHS Table III, model): not reproduced |
| κ(300 K) of the natural Ge, C, GaN cards | 59.0, 3133, 161 W/mK | — |
| κ_xy recovered from the bar | exact (odd part, contact offset removed) | Li et al. 2020 inversion |
| thermal Hall angle κ_xy/κ_xx (model, h = 0.01, 20 K, 30 W/mK background) | −2.1·10⁻⁴ | SrTiO₃ ≈ 1/450 (Li et al., Fig. 2b); La₂CuO₄ 38.6 mW/Km / 12.4 W/Km (Grissonnanche et al., Table 1) |
| ΔT_y for 1 mW in a 2 × 1 × 0.5 mm bar | 13.6 μK | — |
| μ_ph from the eigenvectors / (Ze ħ/2)(1/M₁ − 1/M₂) | 1 | closed form |
| splitting at 25 T / (2μ_ph B/ħ) | 1 | equations of motion |
| PbTe: ionic μ_ph (Z* = 6.16) | 1.0·10⁻⁵ μ_B | measured g* = 4.3·10⁻² (Baydin et al., Eq. 6): 4.2·10³ × larger |

**What changed for Si.** The earlier card kept the transverse branches linear up to k_D with γ = 1 and gave
749 W/mK. MHS cut each branch at its zone-boundary frequency (θ_TA = 240 K instead of 638 K), take γ_L = 1.1,
γ_T = 0.6 from their fit, and add normal processes. Callaway's drift term carries most of the heat at 300 K
(the RTA, which counts normal processes as resistive, gives 28 W/mK). One drift per branch, as in MHS, gives 151;
one common drift for all branches gives 147.

**Known limitations.** The γ are MHS's fit parameters (to the natural crystals), not computed. For Si LA, C TA and
GaN TA the coefficients printed in MHS Table III follow from other γ than the ones tabulated; `coefficients="table"`
uses the printed numbers (Si: 165 W/mK). The GaN isotope effect (10 % here, 5 % in MHS) is not reproduced; the
cause is open (perhaps the coefficients, or a different enriched composition). Ge, C and GaN at 300 K are not
compared with measured values here. The MHS κ(T) curves are compared only through the 300 K numbers of their Table III.
The 3ω pipeline itself is exact: it returns whatever κ the substrate has.

**PbTe.** The ionic (Lorentz-force) moment is three orders of magnitude below the measured one, as Baydin et al.
state for the density-functional value. A moment that large needs an electronic contribution, which this model
leaves out. The Born charge 6.16 is the first-principles value quoted in arXiv:2204.06231.

## Try next

* `raman = 0.0`: κ_xy = 0, and ΔT_y is left with the contact offset only, which the odd part removes.
* `L_boundary=1e-6` in `kappa_debye`: a 1 μm Si film, with κ well below the bulk value.
* `TO.SILICON.with_(Gamma=0.0)`: isotopically pure Si (+13 % at 300 K, MHS model 12 %).
* Other masses and charges in `[zeeman]`: μ_ph ∝ Z(1/M₁ − 1/M₂) vanishes for equal masses.
