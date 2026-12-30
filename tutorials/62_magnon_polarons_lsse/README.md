# 62 · Magnon polarons in the spin Seebeck effect

**Goal:** the sharp anomalies of the longitudinal spin Seebeck effect (LSSE) of YIG at the fields where the magnon
branch touches the TA and LA phonon branches (Kikkawa et al. 2016), and why they are peaks or dips.

**Physics.**
* **Touching.** The Zeeman energy lifts the magnon branch ħω = ħD k² + gμ_B B (+ dipolar term) until a phonon line
  c k is tangent to it, at k = c/2D and B = c²/(4Dγ) (minus up to μ₀M_s/2 from the dipolar term). There magnons and
  phonons share energy and group velocity over a wide range of k, and the magnetoelastic coupling (Kittel's B_⊥)
  hybridizes them into magnon polarons over the largest phase space.
* **Lifetime borrowing.** A polaron relaxes at the weight-averaged rate W Γ_mag + (1 − W) Γ_ph. If phonons are
  scattered less than magnons (η = |v_mag/v_ph|² > 1, high acoustic quality) hybridization lengthens the lifetime of
  the spin carriers: a peak. η < 1 gives a dip, η = 1 no anomaly (Flebus et al. 2017).
* **Model.** Bulk 3D YIG with the parameters of Flebus et al. (Table I): magnon branch with the dipolar term, two TA
  and one LA branch, coupling g = ω̃/2 with the angular factors cos 2θ, cos θ (TA) and sin 2θ (LA). Spin Seebeck
  coefficient ζ_xx = Σ ∫ W τ v_x² ∂_T f (Kikkawa et al., Eq. 2) with elastic disorder rates that follow the bare
  densities of states. `experiments.spin_seebeck.lsse_1d` turns the bulk coefficients into the voltage of a
  YIG film under Pt.
* **Not included:** the polar component of the group velocity (dipolar), Bogoliubov squeezing of the magnon,
  inelastic magnon–phonon and magnon–magnon scattering, the paramagnetic GGG substrate (which Kikkawa et al. discuss
  for the background).

**References:**
* T. Kikkawa et al., PRL **117**, 207203 (2016): the measured peaks, the parameters (Table I) and ζ_xx
* B. Flebus et al., PRB **95**, 144420 (2017): Boltzmann theory of magnon polarons, touching field, peak/dip rule
* C. Kittel, Phys. Rev. **110**, 836 (1958): magnetoelastic coupling of spin waves and sound

## Run

```bash
python tutorials/62_magnon_polarons_lsse/check.py results/tutorial_62     # ~2.5 min
```

## Input

`input.toml` holds a `[polarons]` table: temperature, η values, the disorder scale Γ₀ (it only sets the overall
size of ζ), the k and angle grids, the field sweeps and the film thickness. From Python:

```python
from qinetic.experiments import magnon_polarons as MP
m = MP.YIGPolarons(eta=100.0)
MP.touching_field(m, m.c_T, mu=0.0)              # TA touching field at theta = 90 deg (T)
m.coefficients(B=2.68, T=50.0)["zeta_N"]         # zeta_xx, 1/(K s m)
MP.field_sweep(m, fields, 50.0)                  # with and without coupling
m.lsse(2.68, 50.0, film_thickness=4e-6)          # V/K, YIG | 5 nm Pt (spin_seebeck.lsse_1d)
```

## Reference figure

![Magnon and phonon dispersions at the touching fields; zeta_xx versus field with and without coupling and the relative anomaly; the anomaly near H_TA for eta = 100, 1 and 0.01](../../docs/images/tutorial_62_magnon_polarons_lsse.png)

(a) Magnon branch at 1 T (two crossings with TA), at the TA touching field and at the LA touching field (θ = 45°).
(b) ζ_xx at 50 K with and without the coupling (left axis) and the relative anomaly Δζ/ζ₀ (blue, right axis):
sharp peaks just below the measured 2.6 T and 9.3 T (dotted). (c) Near H_TA: peak for η = 100, nothing for η = 1,
dip for η = 0.01.

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| TA touching field, no dipolar term | 2.807 T | c²/4Dγ (Flebus et al.) |
| TA touching field, θ = 90° | 2.686 T | 2.64 T (Flebus et al.) |
| ζ_xx without coupling (1 T) | 2.30084 × 10²³ m⁻¹s⁻¹K⁻¹ | 1D quadrature, same |
| TA anomaly of ζ_xx (η = 100, 50 K) | 2.68 T, +0.64 % | 2.6 T measured (Kikkawa et al.) |
| LA anomaly of ζ_xx (η = 100, 50 K) | 9.44 T, +1.0 % | 9.3 T measured (Kikkawa et al.) |
| sign: η = 100 / 1 / 0.01 | +0.64 % / −0.02 % / −0.81 % | peak / none / dip (Kikkawa Fig. 4; Flebus Sec. IV) |
| σ_N anomaly at H_TA | +4.9 % | — |
| LSSE voltage at H_TA, 4 µm film (λ_m = 12 µm) / thick film | −3.9 % / −1.4 % | measured: peak |

The anomalies sit 3 % above the measured fields: the touching fields of Table I already lie at 2.69–2.81 T and
9.51–9.57 T. The numbers quoted from Kikkawa et al. (≈2.6 T and ≈9.3 T at 50 K, Table I) are from the main text.

**An honest caveat.** Kikkawa and Flebus compare the measured voltage with ζ_xx, and ζ_xx peaks. When the same bulk
coefficients go through the magnon diffusion model of the film (`lsse_1d`, Cornelissen et al. 2016), the voltage at
H_TA shows a dip. The reason is that the spin conductivity σ_N weighs subthermal magnons (−∂f/∂ε ∝ T/ε²), which sit
at the low-energy crossing k₁; its anomaly (+4.9 %) is much larger than that of ζ_xx, and the film signal goes as
L/σ_m when λ_m is not short. Which one the experiment follows depends on how λ_m and the interface conductance are
modelled (the number relaxation here is Gilbert-like with α = 10⁻⁴, an assumption). The peak positions do not depend on
this; the sign of the voltage anomaly does.

## Try next

* Lower T (`T = 13`, `T = 3.5`): the LA anomaly should fade (the magnon–LA intersection lies at
  0.53 THz ≈ 26 K; Kikkawa et al. see it vanish below ~10 K) while the TA one sharpens.
* Rotate the gradient relative to M (the v_x² weight sin²θ cos²φ) and compare with the angle dependence of Flebus
  et al.
* Replace the elastic rates by the exchange-striction magnon–phonon rates of `experiments/yig_magnons.py`.
