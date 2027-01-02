# 59 · Virtual electron transport experiments: nonlinear Hall lock-in, anomalous Hall of Fe

> **Lesson 3.16** · level 3, nonlinear, light, lab · ⏱ 45 minutes · 🔬 virtual experiment (⚡ electrons)
> **Before:** [lesson 3.15](../58_phonon_transport_experiments) (phonon transport experiments) · **Next:** [lesson 3.17](../60_spin_orbital_ultrafast_experiments) (spin-orbit torques, Kerr and TR-MOKE)

## 🎯 What you will learn

* how the nonlinear Hall effect of lesson 3.2 is measured: a Hall bar, an AC current, and a lock-in at 2ω;
* why the relaxation time cancels in V₂ω/V<sub>ω</sub>², so that the ratio measures a band property (the Berry
  curvature dipole);
* how an anomalous Hall conductivity σ<sub>xy</sub> becomes a Hall resistivity and a voltage in a thin film;
* how the signals scale with the bar width, the film thickness and the resistivity.

**References:** I. Sodemann and L. Fu, PRL **115**, 216806 (2015); Q. Ma *et al.*, Nature **565**, 337 (2019);
K. Kang, T. Li, E. Sohn, J. Shan and K. F. Mak, Nat. Mater. **18**, 324 (2019); P. N. Dheer, Phys. Rev. **156**, 637
(1967); Y. Yao *et al.*, PRL **92**, 037204 (2004); N. Nagaosa, J. Sinova, S. Onoda, A. H. MacDonald and N. P. Ong,
RMP **82**, 1539 (2010).

## 📐 The physics, from the conductivities to the voltages

### E1. Nonlinear Hall effect with a lock-in

**1. The second-order current.** For ωτ ≪ 1 (Sodemann and Fu 2015; lesson 3.2), j<sub>c</sub> = τχ<sub>c;ab</sub>E<sub>a</sub>E<sub>b</sub>, and
for carriers of charge q, χ<sub>y;xx</sub> = q³D<sub>x</sub>/ħ² with D the Berry curvature dipole (a length in 2D).

**2. The 2ω harmonic.** With E<sub>x</sub>(t) = E₀ cos ωt, E₀² cos²ωt = (E₀²/2)(1 + cos 2ωt): the current has a DC part
and a 2ω part of amplitude τχE₀²/2.

**3. The open Hall bar.** Time reversal forbids a linear Hall effect, so no transverse current flows when
σ<sub>yy</sub>E<sub>y</sub> balances the nonlinear one:

$$
E_y(2\omega) = -\frac{\tau\chi_{y;xx}E_0^2}{2\sigma_{yy}},\qquad \sigma_{yy} = \tau\,\mathcal D_{yy}
\quad\Rightarrow\quad r \equiv \frac{E_y(2\omega)}{E_0^2} = -\frac{\chi_{y;xx}}{2\mathcal D_{yy}} .
$$

τ cancels: r is a band property. For a parabolic band r = −qDm/(2ħ²n), the relation Ma *et al.* and Kang *et al.*
use to read D.

**4. The lab signal.** V<sub>ω</sub> = E₀L between longitudinal probes a distance L apart, E₀ = I₀/(σ<sub>sheet</sub>W) for a bar
of width W, so

$$
V_{2\omega} = r\,W\,E_0^2 = r\,\frac{W}{L^2}\,V_\omega^2 \;\propto\; \frac{I_0^2}{\sigma_{\rm sheet}^2\,W} .
$$

Amplitudes; an rms lock-in reads 1/√2 of each. The module docstring of
`src/qinetic/experiments/nonlinear_hall_lockin.py` states the conventions.

### E2. Anomalous Hall effect of a ferromagnetic film

The engine gives σ<sub>xy</sub> of bcc Fe from Wannier functions (lesson 5.2). A Hall bar measures the resistivity, the
inverse of the conductivity tensor (N. W. Ashcroft and N. D. Mermin, *Solid State Physics* (1976), Ch. 1; Nagaosa
*et al.* 2010):

$$
\rho_{xy} = -\frac{\sigma_{xy}}{\sigma_{xx}^2+\sigma_{xy}^2} \approx -\sigma_{xy}\,\rho_{xx}^2,\qquad V_{AH} = \frac{\rho_{xy}\,I}{t}
$$

above the saturation field, for a film of thickness t (the ordinary Hall term is left out). So V<sub>AH</sub> ∝ ρ<sub>xx</sub>²/t.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[nonlinear_hall]` | units (`energy_meV = 100`, `length_A = 3.5`), `T = 0.05` (58 K), `tau_ps`, bar (`L_um`, `W_um`), `currents_uA`, `N = 240` | τ sets the sheet conductance, not r |
| `[nonlinear_hall.model]` … `.hopping` | strained gapped graphene (lesson 3.2): `mu = 0.6`, ε = ±0.3, one bond −1.4 | the strain breaks C₃ and allows a dipole |
| `[anomalous_hall]` | `sigma_S_cm` on three meshes, `rho_xx_uohm_cm`, `thickness_nm`, `current_mA`, `B_sat_T` | σ<sub>xy</sub> comes from lesson 5.2; the literature values are for comparison |

## ▶️ Run it

```bash
python tutorials/59_electron_transport_experiments/check.py results/tutorial_59                    # about 35 s
QKT_FLEUR_DIR=~/runs/febcc_ahc python tutorials/59_electron_transport_experiments/check.py         # + σ_xy from the files (about 25 min, 12 cores)
```

```
E1 V_2omega/V_omega^2 independent of tau (10 tau / tau)             1             1  ok   (Sodemann-Fu: tau cancels)
E1 log slope of V_2omega vs I                                       2             2  ok   (Ma et al. 2019; Kang et al. 2019)
E1 Berry curvature dipole |D_x| (A)                          0.034736      0.034736  ok   (engine, length unit 3.5 A)
E1 r = E_y(2w)/E_x^2 (m/V)                               -2.79073e-10  -2.79073e-10  ok   (engine)
E1 sheet conductance (mS)                                     0.23015       0.23015  ok   (engine, tau = 0.1 ps)
E1 V_2omega at 1 uA (uV)                                  -0.00108111   -0.00108111  ok   (Ma et al. Fig. 3b axis: up to ~80 uV at 1 uA)
E2 |sigma_xy| finest mesh vs Yao (S/cm)                         712.8           751  ok   (Yao et al. 2004: 751)
E2 rho_AH (uOhm cm) vs Dheer                                0.0643273        0.0931  ok   (Dheer 1967: R_xy 4 pi M_s = 0.0931 uOhm cm)
E2 anomalous Hall voltage of a 20 nm film at 1 mA (mV)      0.0321636     0.0321636  ok   (V = rho_AH I / t)
E2 anomalous Hall angle                                     0.0067716     0.0067716  ok   (sigma_xy / sigma_xx)
```

**What to look at in the figure:** V₂ω and V<sub>ω</sub> against the drive current on log axes (slopes 2 and 1), and the
anomalous Hall loop of the Fe film.

![V₂ω and V_ω vs drive current of the nonlinear Hall bar; anomalous Hall loop of a 20 nm Fe film at 1 mA with σ_xy from the Wannier functions against Dheer's value](../../docs/images/tutorial_59_electron_transport_experiments.png)

## 🐍 The same from Python

```python
from qinetic.experiments import nonlinear_hall_lockin as NH, anomalous_hall_metal as AH
co = NH.coefficients_from_engine(g, T, energy_meV=100.0, length_A=3.5)    # r = E_y(2w)/E_x^2 (m/V)
NH.hall_bar_signal(co["r"], I0, sigma_sheet, L, W)                         # V_omega, V_2omega
AH.rho_from_sigma(sigma_xy_S_cm, rho_xx_uohm_cm)                           # rho_xy (Ohm m)
```

## 📏 Convergence and common mistakes

* **The dipole needs a fine grid.** The Berry curvature peaks near the gapped Dirac points; N = 240 is used here.
* **ωτ ≪ 1.** The formulas are the DC limit; at lock-in frequencies this always holds.
* **Wannier σ<sub>xy</sub> moves with the mesh:** 855 → 752 → 713 S/cm for 50³ → 80³ → 100³. Converge before comparing.
* **Signs.** V₂ω is even in the current (it does not change when I is reversed) and follows the sign of the dipole;
  the anomalous Hall voltage is odd in the magnetization. Antisymmetrize in the field, not in the current.

## 🧪 From the model to a real experiment

The gapped-graphene model has a dipole 3× below the WTe₂ range, and its sheet is far less resistive than bilayer
WTe₂, so V₂ω is nanovolts where Ma *et al.* see tens of microvolts. What carries over to any sample is the τ
cancellation and the I² law. For Fe, the intrinsic σ<sub>xy</sub> sits about 30 % below Dheer's measurement, as in Yao
*et al.*; the rest is usually attributed to extrinsic (skew, side-jump) contributions (lesson 4.6).

## 📊 Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| V₂ω/V_ω² at 10τ / at τ | 1 | 1 (τ cancels) |
| log slope of V₂ω vs I | 2 | 2 (Ma et al.; Kang et al.) |
| Berry curvature dipole \|D_x\| (length unit 3.5 Å, E_u = 100 meV) | 0.035 Å | few-layer WTe₂: 0.1–0.7 Å (Kang et al.) |
| V₂ω at 1 μA, 5 × 5 μm bar (0.23 mS sheet) | 1.1 nV | bilayer WTe₂: tens of μV (Ma et al., Fig. 3b axis scale) |
| \|σ_xy\| bcc Fe (100³ mesh, tutorial 53) | 712.8 S/cm | 751 (Yao et al., theory); 1032 (Dheer, experiment) |
| ρ_AH with ρ_xx = 9.5 μΩ cm | 0.064 μΩ cm | 0.093 μΩ cm (Dheer, via Yao et al.) |
| exact / leading ρ_xy | 0.99995 | 1 |
| anomalous Hall voltage, 20 nm film, 1 mA | 32 μV | — |

**Reading the comparison.** The gapped-graphene model has a dipole 3× below the WTe₂ range. The bilayer of Ma et
al. is far more resistive and has a dipole of nanometres, so its V₂ω is four orders of magnitude larger. The τ
cancellation and the I² law hold for any model. For Fe, the Wannier σ_xy still moves with the mesh
(855 → 752 → 713 S/cm for 50³ → 100³). The intrinsic value sits ~30 % below Dheer's measurement, as in Yao et al.

## ✍️ Exercises

1. **A wider bar.** `W_um = 10.0`. Predict V₂ω at 1 µA.
   <details><summary>Solution</summary>V₂ω ∝ 1/W at fixed current (step 4): −0.00108111 → −0.000540556 µV. r, D and the
   sheet conductance do not change.</details>
2. **A thinner Fe film.** `thickness_nm = 10.0`.
   <details><summary>Solution</summary>V<sub>AH</sub> = ρ<sub>xy</sub>I/t doubles: 0.0321636 → 0.0643273 mV. ρ<sub>AH</sub> stays
   0.0643 µΩ cm (a material property).</details>
3. **A dirtier film.** `rho_xx_uohm_cm = 19.0`.
   <details><summary>Solution</summary>ρ<sub>AH</sub> ≈ σ<sub>xy</sub>ρ<sub>xx</sub>² grows four times, 0.0643273 → 0.257274 µΩ cm
   (the check against Dheer now prints DIFFERS, as it should); the Hall angle doubles to 0.01354 and V<sub>AH</sub> to
   0.1286 mV. The exact/leading ratio drops to 0.99982: σ<sub>xy</sub>ρ<sub>xx</sub> is still small.</details>
4. **Why does τ cancel?** Explain in one line with step 3.
   <details><summary>Solution</summary>The driving current is linear in τ (τχ) and so is the conductance that turns it into
   a voltage (σ<sub>yy</sub> = τ𝒟<sub>yy</sub>): the ratio is τ-free. The check confirms it: the 10τ run gives the same
   V₂ω/V<sub>ω</sub>² to all printed digits.</details>

## 🔗 What comes next

* [Lesson 3.17](../60_spin_orbital_ultrafast_experiments): torques, Kerr microscopy and ultrafast demagnetization.
* [Lesson 3.2](../19_nonlinear_hall): the Berry curvature dipole itself.
* [Lesson 4.6](../46_impurity_extrinsic_hall): extrinsic anomalous Hall contributions.
