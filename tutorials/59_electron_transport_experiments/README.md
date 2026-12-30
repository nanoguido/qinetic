# 59 · Virtual electron transport experiments: nonlinear Hall lock-in, anomalous Hall of Fe

**Goal:** read two electronic Hall responses the way they are measured: the 2ω Hall voltage of a time-reversal
symmetric metal, and the anomalous Hall voltage of an iron film.

**Physics.**
* **Nonlinear Hall effect with a lock-in (E1).** A current I₀ cos ωt drives the second-order current
  τχE²(1 + cos 2ωt)/2 (the Berry curvature dipole; tutorial 19). In an open Hall bar the transverse field is
  E_y(2ω) = −τχ E₀² / (2σ_yy). The relaxation time cancels: r = E_y(2ω)/E₀² is a band property. The signal is
  V₂ω = r (W/L²) V_ω², quadratic in the current. For a parabolic band this is the relation Ma et al. and Kang et al.
  use to read D from V₂ω/V_ω².
* **Anomalous Hall of a metal (E2).** The engine gives σ_xy (Wannier interpolation, tutorial 53). The bar measures
  ρ_xy = −σ_xy/(σ_xx² + σ_xy²) ≈ −σ_xy ρ_xx², and V = ρ_xy I/t above saturation.

**References:**
* I. Sodemann and L. Fu, PRL **115**, 216806 (2015)
* Q. Ma *et al.*, Nature **565**, 337 (2019); K. Kang, T. Li, E. Sohn, J. Shan and K. F. Mak, Nat. Mater. **18**, 324 (2019)
* P. N. Dheer, Phys. Rev. **156**, 637 (1967); Y. Yao *et al.*, PRL **92**, 037204 (2004)
* N. Nagaosa, J. Sinova, S. Onoda, A. H. MacDonald and N. P. Ong, RMP **82**, 1539 (2010)

## Run

```bash
python tutorials/59_electron_transport_experiments/check.py results/tutorial_59                    # ~35 s
QKT_FLEUR_DIR=~/runs/febcc_ahc python tutorials/59_electron_transport_experiments/check.py         # + σ_xy from the files (~25 min, 12 cores)
```

## Input

`[nonlinear_hall]` holds the units, the bar and the strained gapped graphene of tutorial 19 (sub-tables).
`[anomalous_hall]` holds σ_xy of tutorial 53 on three meshes, the film and the literature numbers. From Python:

```python
from qinetic.experiments import nonlinear_hall_lockin as NH, anomalous_hall_metal as AH
co = NH.coefficients_from_engine(g, T, energy_meV=100.0, length_A=3.5)    # r = E_y(2w)/E_x^2 (m/V)
NH.hall_bar_signal(co["r"], I0, sigma_sheet, L, W)                         # V_omega, V_2omega
AH.rho_from_sigma(sigma_xy_S_cm, rho_xx_uohm_cm)                           # rho_xy (Ohm m)
```

## Reference figure

![V₂ω and V_ω vs drive current of the nonlinear Hall bar; anomalous Hall loop of a 20 nm Fe film at 1 mA with σ_xy from the Wannier functions against Dheer's value](../../docs/images/tutorial_59_electron_transport_experiments.png)

## Comparison (`check.py`)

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

## Try next

* All bonds equal (`-1.0`): C₃ is restored, D = 0, and V₂ω vanishes.
* A thinner film or a dirtier one (`rho_xx_uohm_cm`): V_AH ∝ ρ_xx²/t.
