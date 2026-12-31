# 62 · Magnon polarons in the spin Seebeck effect

**Goal:** the sharp anomalies of the longitudinal spin Seebeck effect (LSSE) of YIG at the fields where the magnon
branch touches the TA and LA phonon branches (Kikkawa et al. 2016), computed with the magnon-polaron Boltzmann theory
of Flebus et al. (2017): why they are peaks, how big they are and how they change with temperature.

**Physics.**
* **Touching.** The Zeeman energy lifts the magnon branch until a phonon line c k is tangent to it, at k = c/2D and
  B = c²/(4Dγ) (minus up to μ₀M_s/2 from the dipolar term). There magnons and phonons share energy and group velocity
  over a wide range of k, and the magnetoelastic coupling B_⊥ hybridizes them into magnon polarons.
* **Lifetimes (Flebus Eq. 31).** Elastic magnetic and non-magnetic disorder, |v_mag|² and |v_ph|² = |v_mag|²/η.
  A polaron scatters through its magnon part into the magnetic density of states at its energy and through its
  phonon parts into the elastic ones. η > 1 (phonons cleaner): hybridization lengthens the spin carriers' lifetime,
  a peak; η < 1 a dip; η = 1 nothing. The disorder scale X = L³|v_mag|²/ħ² = 10⁻⁵ m³/s² (magnon mean free path
  4πD²/X = 75 µm) is Flebus' value, not fitted here.
* **Transport (Flebus Eqs. 30, 43–45).** ζ_xx, σ_xx, κ^(m)_xx from the polaron Boltzmann equation; spin diffusion
  length λ_n = √(σ_xx/g_μ) with the Gilbert damping α = 10⁻⁴ of Flebus Table I.
* **Voltage.** Flebus Sec. IV C: interfaces and diffusion are disregarded, the bulk spin current 2e ζ_xx |∇T| enters
  the Pt and the ISHE voltage is proportional to ζ_xx (`lsse(model="bulk")`, the default). Optional:
  `model="diffusive"` puts the same coefficients into the film diffusion model (`spin_seebeck.lsse_1d`).

**References:**
* T. Kikkawa et al., PRL **117**, 207203 (2016): the measured peaks
* B. Flebus et al., PRB **95**, 144420 (2017): Boltzmann theory of magnon polarons, parameters (Table I), figures
* S. R. Boona and J. P. Heremans, PRB **90**, 064421 (2014): the low-temperature magnon mean free path behind X

## Run

```bash
python tutorials/62_magnon_polarons_lsse/check.py results/tutorial_62     # ~5 min on 12 cores (QKT_WORKERS)
```

## Input

`input.toml` holds a `[polarons]` table: temperatures, η values, the disorder scale X, the k, angle and frequency
grids, the field sweeps and the film thickness. From Python:

```python
from qinetic.experiments import magnon_polarons as MP
m = MP.YIGPolarons(eta=100.0)
MP.touching_field(m, m.c_T, mu=0.0)              # TA touching field at theta = 90 deg (T)
c = m.coefficients(2.68, 50.0)                   # zeta_N, sigma_N, kappa_m, lambda_m (SI)
m.lsse(2.68, 50.0)                               # V/K, bulk spin current into 5 nm Pt (Flebus Sec. IV C)
m.lsse(2.68, 50.0, 4e-6, model="diffusive")      # the same coefficients in a 4 um film (lsse_1d)
m.relaxation_times(2.6, 10.0, k)                 # polaron lifetimes along k at theta = 90 deg
```

## Reference figure

![Polaron lifetimes; zeta_xx vs field for several eta; polaron part of zeta_xx vs field and temperature; anomaly at H_TA vs temperature for the bulk and the diffusive-film LSSE; film anomaly vs mean free path; spin diffusion length](../../docs/images/tutorial_62_magnon_polarons_lsse.png)

(a) Lifetimes at 2.6 T, θ = 90° (cf. Flebus Fig. 3b). (b) ζ_xx at 10 K for η = 1000, 100, 1, 0.01 and without
coupling (Fig. 5a). (c) Polaron part ζ − ζ₀ at 5–50 K (Fig. 5b); dotted lines: Kikkawa's 2.6 T and 9.3 T.
(d) Relative anomaly at H_TA versus T: bulk LSSE (∝ ζ_xx, peak), σ_xx, and the diffusive 4 µm film (dip).
(e) The film anomaly at 50 K versus the magnon mean free path (X scaled at fixed η). (f) λ_n (Fig. 8).

## Comparison (`check.py`)

Values "read off" are taken from the published figures by eye (±3 %).

| quantity | Qinetic | reference |
|---|---|---|
| TA touching field, no dipolar term / θ = 90° | 2.807 T / 2.686 T | c²/4Dγ / 2.64 T (Flebus Fig. 2b) |
| ζ_xx, B = 0, no dipolar term, no coupling, 10 K | 9.2139 × 10²² m⁻¹s⁻¹K⁻¹ | (2π/9) D k_B² T/(X ħ²), derived here |
| ζ_xx, no coupling: 10 K, 10 T / 50 K, 10 T | 2.69 × 10²² / 3.35 × 10²³ | 2.7 × 10²² (Fig. 5a) / 3.35 × 10²³ (Fig. 4), read off |
| σ_xx, no coupling, 50 K, 10 T | 1.46 × 10⁴⁶ (J s m)⁻¹ | 1.47 × 10⁴⁶ (Fig. 6a), read off |
| λ_n, no coupling: 10 K, 3 T / 50 K, 10 T | 19.5 µm / 13.9 µm | 19.5 / 13.9 µm (Fig. 8), read off |
| TA / LA anomaly of ζ_xx, η = 100, 50 K | 2.68 T / 9.44 T | ~2.6 T / ~9.3 T measured (Kikkawa) |
| height of the TA / LA anomaly, ζ − ζ₀, 50 K | 2.62 / 3.44 × 10²¹ | 2.85 / 3.75 × 10²¹ (Fig. 5b), read off |
| η = 0.01, depth of the TA dip, 50 K | −3.39 × 10²¹ | −3.65 × 10²¹ (Fig. 5b), read off |
| polaron background at 1 T, η = 100, 50 K | 0.62 × 10²¹ | ~0.65 × 10²¹ (Fig. 5b), read off |
| relative TA anomaly, 10 K: η = 1000 / 100 / 1 / 0.01 | +8.0 % / +4.0 % / −0.05 % / −4.2 % | peaks grow with η, none at η = 1, dip (Fig. 5a) |
| LA/TA anomaly ratio: 5 K / 50 K | 0.27 / 1.31 | LA gone at low T (Kikkawa Fig. 3e; Flebus Fig. 5b) |
| relative TA anomaly of ζ_xx: 5 K / 50 K | +9.4 % / +0.63 % | sharper at low T (Kikkawa Fig. 3d) |
| **LSSE at H_TA, bulk (Flebus Sec. IV C), 50 K** | **+0.63 % (peak)** | **peak measured (Kikkawa Fig. 2d)** |
| σ_xx anomaly at H_TA, 50 K | +4.8 % | larger than ζ's (Flebus Figs. 4, 6a) |
| LSSE at H_TA, diffusive 4 µm film, 5–50 K | −5.8 … −4.0 % (dip) | see Known limitations |
| film: peak only for a mean free path below | 0.10 µm (λ_n 0.6 µm) | Flebus: 75 µm |
| golden rule (Eq. 31) vs local rates (Eq. 36), TA height | ratio 1.04 | — |


## Known limitations

* **The film voltage.** Kikkawa and Flebus compare the measurement with ζ_xx, and so does the default `lsse`.
  With Flebus' own coefficients in a diffusive film model the anomaly at H_TA is a dip at 5–50 K (panel d).
  The reason: in a film thinner than λ_n (4 µm vs 16–21 µm) the backflow −σ∇μ nearly cancels the thermal current and
  the signal goes as ζ_xx/σ_xx = ⟨E⟩_σ/T. The overall lifetime scale cancels in this ratio; only *where in energy*
  the lifetime changes matters. The polaron states lie at ħc_T²/2D ≈ 7.5 K, below the mean energy of the spin
  conductivity carriers (σ_xx is weighted towards subthermal magnons), so σ_xx gains more than ζ_xx (at 50 K +4.8 %
  vs +0.6 %, as in Flebus Figs. 4 and 6a) and ζ/σ dips. A peak in the film needs the bulk regime of Flebus: in this
  model only for a mean free path below 0.1 µm (λ_n ≈ 0.6 µm; panel e). Flebus' mean free path (75 µm) exceeds the film thickness,
  so the diffusive film model is outside its range anyway; the peak *positions* do not depend on this, the sign of
  a film calculation does. Nothing here was tuned to get a peak.
* **Sizes.** The ζ anomalies match Flebus Fig. 5(b) within ~10 % but are smaller than the measured ones (Kikkawa
  Fig. 3d, read off: roughly 5 % at 50 K growing to tens of % at 3.5 K; here 0.6 % and 9 % at 50 K and 5 K). The
  trend with temperature (TA anomaly sharper at low T, LA anomaly gone below ~10 K) is reproduced.
* **Peak fields** sit 3 % above the measured ones: the touching fields of these parameters are 2.69–2.81 T (TA) and
  9.5 T (LA); Flebus quote 2.64 T for the TA one.
* **Low fields.** Below the touching field each direction has a second, low-k crossing (k₁ ≈ γB/c) whose
  phonon-like polarons carry the sound velocity with a magnon-limited lifetime (η = 100: σ_xx +2 to +10 % between
  1 and 0.1 T, ζ_xx only +0.1 to +0.7 %, converged in the k step). Their phonon parts have mean free paths far beyond
  the sample, where bulk Boltzmann transport with disorder scattering only is questionable. The projected densities
  of states of Flebus Eq. (31) are smoothed over 2 c_L dk (the resolution of the k grid; `dos_window`).
* **Not included:** Bogoliubov squeezing of the magnon (|v_k|² < 10⁻³ at the touching points), three-magnon and
  inelastic magnon–phonon scattering, Kapitza resistances, the paramagnetic GGG substrate (Kikkawa: the background).

## Try next

* `T = 1` or `3.5` K: the TA anomaly sharpens; compare λ_n at high field for η = 100 with Flebus Fig. 8.
* `rates = "local"` (bare rates at the same k, behind Flebus Eq. 36) against the golden rule: ~4 % at H_TA.
* `MP.one_mode_factors(eta, x)`: the one-mode model of Flebus Eq. 37 (y₀ always a minimum, y₁ peak for η > 1).
