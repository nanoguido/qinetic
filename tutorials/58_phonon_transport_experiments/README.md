# 58 · Virtual phonon transport experiments: 3ω, thermal Hall bar, chiral phonon Zeeman splitting

> **Lesson 3.15** · level 3, nonlinear, light, lab · ⏱ 60 minutes · 🔬 virtual experiment (🎵 phonons)
> **Before:** [lesson 3.14](../57_optics_raman_stm) (optics, Raman and STM spectra) · **Next:** [lesson 3.16](../59_electron_transport_experiments) (electron transport experiments)

## 🎯 What you will learn

* the 3ω method: how a metal line measures the thermal conductivity of its substrate without knowing its
  diffusivity;
* what sets κ of silicon at 300 K: Umklapp, normal processes, isotopes and Callaway's drift term;
* how a thermal Hall bar turns κ<sub>xy</sub> into a transverse temperature difference, and what limits the Hall angle;
* the magnetic moment of a circularly polarized optical phonon, and why the measured one in PbTe is much larger.

**References:** D. G. Cahill, Rev. Sci. Instrum. **61**, 802 (1990); D. T. Morelli, J. P. Heremans and G. A. Slack,
PRB **66**, 195304 (2002) (MHS); J. Callaway, Phys. Rev. **113**, 1046 (1959); C. J. Glassbrenner and G. A. Slack,
Phys. Rev. **134**, A1058 (1964); X. Li, B. Fauqué, Z. Zhu and K. Behnia, PRL **124**, 105901 (2020); G. Grissonnanche
*et al.*, Nature **571**, 376 (2019); D. M. Juraschek and N. A. Spaldin, Phys. Rev. Materials **3**, 064405 (2019);
A. Baydin *et al.*, PRL **128**, 075901 (2022).

## 📐 The physics: three set-ups, from the coefficient to the reading

### P1. The 3ω method

**1. Heating at 2ω.** A metal line (half-width b, length l, resistance R₀, temperature coefficient dR/dT) carries
I(t) = I₀ cos ωt. The Joule power P = I₀²R₀/2 oscillates at 2ω, and so does the line temperature. On a
semi-infinite substrate of conductivity κ and diffusivity D (Cahill 1990, Eq. 1):

$$
\Delta T(2\omega) = \frac{P}{l\pi\kappa}\int_0^\infty \frac{\sin^2(kb)}{(kb)^2\sqrt{k^2+q^2}}\,dk,\qquad q = \sqrt{2i\omega/D} .
$$

**2. The slope.** When the penetration depth 1/|q| is much longer than b, the in-phase part is linear in ln ω:

$$
\mathrm{Re}\,\Delta T = \frac{P}{l\pi\kappa}\Big[\tfrac12\ln\frac{D}{b^2} - \tfrac12\ln 2\omega + \eta\Big]
\quad\Rightarrow\quad \kappa = -\frac{P}{2\pi l}\Big/\frac{d\,\mathrm{Re}\,\Delta T}{d\ln\omega} .
$$

D drops out of the slope. **3. The reading.** The resistance follows the temperature, R(t) = R₀ + (dR/dT)ΔT(t), so
V = IR gets a third harmonic V<sub>3ω</sub> = (I₀/2)(dR/dT)ΔT(2ω), microvolts (2.6 µV at 100 Hz here) on V<sub>1ω</sub> = I₀R₀ = 0.2 V.

**4. The substrate.** κ of Si comes from the MHS model through the engine's phonon Boltzmann solver
(`phonon_scattering.thermal_conductivity`, lesson 5.3): one LA and two TA branches, each linear up to its own Debye
temperature, with Umklapp 1/τ<sub>U</sub> = B<sub>U</sub>ω²T e<sup>−θ/3T</sup>, normal processes (LA ∝ ω²T³, TA ∝ ωT⁴),
isotopes 1/τ<sub>I</sub> = VΓω⁴/4πv³ and boundaries v/d (MHS Eqs. 9–17). Normal processes conserve momentum, so they
do not relax the heat current on their own: Callaway's drift term (Callaway 1959; MHS Eqs. 1–4) keeps that, one
drift per branch. For the Boltzmann equation of phonons, J. M. Ziman, *Electrons and Phonons* (1960), Ch. 8.

### P2. The thermal Hall bar

A bar of length l, width w and thickness t carries heat Q along x. Its edges are adiabatic, so j<sub>y</sub> = 0:

$$
\partial_yT = \frac{\kappa_{xy}}{\kappa_{yy}}\,\partial_xT,\qquad \kappa_{xy} = -\kappa_{xx}\,\frac{l}{w}\,\frac{\Delta T_y}{\Delta T_x} .
$$

ΔT<sub>y</sub> is antisymmetrized in the field to remove contact misalignment (Li *et al.* 2020). κ<sub>xy</sub> comes from the
Raman phonon model of lesson 2.7 (the engine's τ⁰ Hall coefficient); κ<sub>xx</sub> is that model's Drude part plus a
background of the other phonons, `kappa_background`. Since ΔT<sub>x</sub> ∝ 1/κ<sub>xx</sub> and ΔT<sub>y</sub> ∝ κ<sub>xy</sub>ΔT<sub>x</sub>/κ<sub>xx</sub>,
the transverse signal scales as κ<sub>xy</sub>/κ<sub>xx</sub>².

### P3. The Zeeman splitting of a chiral phonon

Ions with Born charges Z<sub>i</sub>e circling with angular momentum ħl<sub>i</sub> carry a moment (Juraschek and Spaldin 2019)

$$
\mu_{ph} = \sum_i \frac{Z_i e\hbar\,l_i}{2M_i},\qquad \hbar\Delta\omega = 2\mu_{ph}B .
$$

For a diatomic crystal (charges ±Z) this is (Zeħ/2)(1/M₁ − 1/M₂) for the circular optical phonon. The same
splitting follows exactly from the equations of motion with the Lorentz force, which is the Raman term of
`models.phonons` with h<sub>i</sub> = Z<sub>i</sub>eB/2M<sub>i</sub>.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[three_omega]` | heater (`half_width_um`, `length_mm`, `R0_ohm`, `dRdT_ohm_per_K`), `current_mA`, `frequencies_hz` (log sweep), `T_K` | `n_k`, `n_dir`: the Debye states of the substrate |
| | `temperatures_K`, `kappa_measured`, `isotope_effect_model` | the data compared in `check.py` |
| `[hall_bar]` | bar (`l_mm`, `w_mm`, `t_mm`), `heat_mW`, `T_K`, `energy_meV`, `layer_spacing_A`, `tau_ps`, `kappa_background`, `N` | the background sets κ<sub>xx</sub> and hence the Hall angle |
| `[hall_bar.model]`, `.lattice`, `.phonons`, `.force` | honeycomb phonons, masses 1 and 1.3, `raman = 0.01` | the Raman term breaks time reversal (lesson 2.7) |
| `[zeeman]` | `masses_amu` (Pb, Te), `born_charge = 6.16`, `fields_T`, `g_measured` | |

## ▶️ Run it

```bash
python tutorials/58_phonon_transport_experiments/check.py results/tutorial_58     # about 9 s
```

No `qkt run` is needed: `input.toml` holds the devices and materials, and `check.py` calls the modules. A few lines
of its output:

```
P1 Si kappa(300 K), engine Callaway per branch = radial integrals (W/m/K)         150.751      150.751  ok
P1 kappa from the V_3omega slope / input kappa                                    1.00069            1  ok   (Cahill 1990 slope formula)
P1 V_3omega(100 Hz) in-phase (uV)                                                 2.59529      2.59529  ok   (signal size)
P2 model kappa_xy (mW/m/K)                                                       -6.21763     -6.21763  ok   (engine)
P2 model Delta T_y (uK) for 1 mW                                                  13.6251      13.6251  ok   (bar 2 x 1 x 0.5 mm)
P2 |Hall angle| within 10^-4 .. 10^-1 (SrTiO3 2.2e-3, La2CuO4 3.1e-3)           -0.000206               ok
P3 |mu_ph| (mu_B)                                                              1.0174e-05   1.0174e-05  ok   (Z* = 6.16)
P3 measured g* of PbTe exceeds the ionic moment by > 10^3                  ratio 4.23e+03               ok
```

**What to look at in the figure:** the 3ω voltage against ln f (a straight line) with κ(T) of the Si card; the
thermal Hall angle of the model against SrTiO₃ and La₂CuO₄; the Zeeman splitting of the circular phonon against
the measured PbTe value.

![3ω voltage vs heating frequency with κ(T) of the Si Morelli–Heremans–Slack card (dotted: the earlier single-cutoff card; dot: measured); thermal Hall angle of the model against SrTiO3 and La2CuO4; Zeeman splitting of the circular optical phonon (ionic moment) against the measured PbTe value](../../docs/images/tutorial_58_phonon_transport_experiments.png)

## 🐍 The same from Python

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

## 📏 Convergence and common mistakes

* **The linear regime of 3ω.** The slope formula needs b|q| ≪ 1 and a substrate thicker than 1/|q|; at high
  frequency the line width matters, at low frequency the back of the substrate.
* **RTA vs Callaway.** Treating normal processes as resistive (RTA) gives 27.7 W/mK for Si at 300 K instead of 151:
  the drift term is not optional.
* **Odd part in the Hall bar.** Always antisymmetrize ΔT<sub>y</sub> in the field; the contact offset is even.
* **The Hall angle needs the right background.** κ<sub>xy</sub>/κ<sub>xx</sub> is only meaningful with the full κ<sub>xx</sub>
  (exercise 3).

## 🧪 From the model to a real experiment

The 3ω pipeline is exact: it returns whatever κ the substrate has, so the physics is in the Si card, which matches
the measured ≈150 W/mK. Phonon thermal Hall angles of 10⁻³ are measured in SrTiO₃ and the cuprates; this model, with
a small Raman term, gives 2 × 10⁻⁴. The PbTe Zeeman splitting is measured by THz spectroscopy in a field; the ionic
moment falls three orders of magnitude short, which points to an electronic contribution.

## 📊 Comparison (`check.py`)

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

## ✍️ Exercises

1. **Twice the heat.** `heat_mW = 2.0` in `[hall_bar]`. What happens to ΔT<sub>y</sub> and to the Hall angle?
   <details><summary>Solution</summary>ΔT<sub>y</sub> doubles, 13.6251 → 27.2503 µK; the Hall angle stays −2.06 × 10⁻⁴: the
   bar is linear in Q.</details>
2. **A stronger Raman term.** `raman = 0.02`.
   <details><summary>Solution</summary>κ<sub>xy</sub> = −7.92354 mW/m/K (from −6.21763), the chiral-branch κ<sub>xx</sub> barely
   moves (0.2087 from 0.2104 W/m/K), ΔT<sub>y</sub> = 17.3654 µK and the Hall angle −2.62 × 10⁻⁴. Doubling h gives 1.27
   times the Hall signal, not 2: κ<sub>xy</sub> is not linear in h at this temperature.</details>
3. **A larger background.** `kappa_background = 100.0`.
   <details><summary>Solution</summary>κ<sub>xy</sub> is unchanged, ΔT<sub>y</sub> falls to 1.23831 µK and the Hall angle to
   −6.2 × 10⁻⁵, below the 10⁻⁴ window of the check, which now prints DIFFERS. ΔT<sub>y</sub> ∝ κ<sub>xy</sub>/κ<sub>xx</sub>²:
   13.6251 × (30.21/100.21)² = 1.238 µK.</details>
4. **The Born charge.** `born_charge = 2.0` in `[zeeman]`.
   <details><summary>Solution</summary>|μ<sub>ph</sub>| = 3.30326 × 10⁻⁶ μ<sub>B</sub> (from 1.0174 × 10⁻⁵): linear in Z, the ratio
   is 6.16/2 = 3.08. The measured g* is now 1.3 × 10⁴ times the ionic moment.</details>

## 🔗 What comes next

* [Lesson 3.16](../59_electron_transport_experiments): electrons in a Hall bar, at 2ω and in a ferromagnet.
* [Lesson 5.3](../69_ab_initio_phonons_silicon): Si phonons from first principles instead of the Debye card.
* [Lesson 2.7](../21_phonon_hall_chirality): the Raman term, the phonon Hall effect and phonon angular momentum.

