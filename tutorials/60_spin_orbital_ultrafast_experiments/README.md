# 60 · Virtual spin, orbital and ultrafast experiments: harmonic Hall SOT, Kerr microscopy, TR-MOKE

**Goal:** see spin-orbit torques, orbital accumulation and ultrafast demagnetization the way they are measured: as
1ω/2ω Hall voltages, as Kerr rotations under a focused probe, and as a pump-probe Kerr trace.

**Physics.**
* **Harmonic Hall (E3).** A current I₀ sin ωt tilts a perpendicular magnet through the damping-like and field-like
  effective fields. The Hall voltage then gets a 2ω part. With in-plane field sweeps along x and y,
  ΔH_L,T = −2(b_x,y ± ξ b_y,x)/(1 − ξ²), where b = (∂V₂ω/∂B)/(∂²V_ω/∂B²) and ξ = R_P/R_A. This is the formula of
  Hayashi et al. with their ξ_H = ξ/2. The fields come from the torques of the Rashba ferromagnet of tutorial 51
  (`engines.torques`): T = −M_s t_F m × B, per current density through the stack resistivity.
* **Kerr microscopy (E4).** The orbital Hall current relaxes over l_L in a film with open faces. The Kerr rotation
  samples the accumulation with the optical depth δ and the probe profile. The magneto-optical coupling C_MO is an
  explicit device parameter, calibrated here with the (θ_K, accumulated moment) pair of Choi et al. for Ti.
* **TR-MOKE (E5).** The fluence, absorptance and depth fix the absorbed energy. `engines.demagnetization` (3TM of
  Beaurepaire, M3TM of Koopmans) gives M(t). The probe pulse averages it.

**References:**
* K. Garello *et al.*, Nat. Nanotechnol. **8**, 587 (2013); M. Hayashi, J. Kim, M. Yamanouchi and H. Ohno, PRB **89**, 144425 (2014)
* Y.-G. Choi *et al.*, Nature **619**, 52 (2023); Y. K. Kato, R. C. Myers, A. C. Gossard and D. D. Awschalom, Science **306**, 1910 (2004)
* E. Beaurepaire, J.-C. Merle, A. Daunois and J.-Y. Bigot, PRL **76**, 4250 (1996); B. Koopmans *et al.*, Nat. Mater. **9**, 259 (2010)

## Run

```bash
python tutorials/60_spin_orbital_ultrafast_experiments/check.py results/tutorial_60     # ~15 s
```

## Input

`[harmonic_hall]` holds the Rashba model, the units and the Hall cross. `[kerr]` holds the Ti film, Choi et al.'s
numbers and the lateral bar. `[trmoke]` holds the pump, probe and film. From Python:

```python
from qinetic.experiments import harmonic_hall as HH, kerr_microscopy as KM, tr_moke as TM
f = HH.fields_from_torque(tau_FL, tau_DL, length_A, Ms, t_F)          # T per V/m
dev = HH.Device(B_K=1.0, R_A=1.0, R_P=0.3, B_D=..., B_F=...)
HH.analyse(HH.sweep(dev, B, 0), HH.sweep(dev, B, 1), xi=0.3, s=1)     # Delta_L, Delta_T
KM.surface_kerr(t, j, theta, D, l_L, C_MO, delta); KM.kerr_scan(y0, W, j, theta, D, lam, C_MO, w_probe, d)
TM.trmoke_m3tm("Ni", 2.0, 0.3, 22e-9, t_ps, tau_probe_ps=0.06)
```

## Reference figure

![2ω Hall voltage vs in-plane field along x and y; Kerr rotation of Ti vs thickness (Choi et al. point) and lateral scans with three probe sizes; TR-MOKE trace of Ni from Beaurepaire's 3TM with a 60 fs probe and the M3TM fluence series](../../docs/images/tutorial_60_spin_orbital_ultrafast_experiments.png)

## Comparison (`check.py`)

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

## Try next

* `xi = 0` in `[harmonic_hall]`: the two analyses coincide.
* `delta_nm` larger than the film: the Kerr rotation of the two opposite faces cancels.
* `probe_fs = 500`: the probe starts to fill in the demagnetization minimum.
