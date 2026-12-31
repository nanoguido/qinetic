# 66 · Transient gratings and nonlocal transport from the space-time Boltzmann equation

**Goal:** take the lengths of two experiments from the collision operators instead of putting them in by hand:
the nonlocal magnon signal between Pt strips on YIG (`transport = "spacetime"`) and the decay of a transient
thermal grating in a silicon membrane.

**Physics.**
* **Nonlocal transport.** The space-time solver of tutorial 64 gives the magnon conductivity σ_m = Dχ_N (relaxon
  diffusion constant times spin susceptibility), the spin Seebeck coefficient L (static q = 0 solution) and the
  relaxation length λ_m (longest static relaxation length). It also gives the exact Green's function G(x) of a
  plane source. Drift diffusion has G(x) = λ e^{−|x|/λ}/2σ_m. Thin film: the injector current J spreads as a
  plane source J·w/t_film. The detector reads μ_m(d) = G(d)·J·w/t_film and does not absorb magnons.
* **Transient grating.** Two crossed pulses write a temperature profile ∝ cos qx, q = 2π/L. Fourier geometry: the
  grating is one wave vector. The grating decays at rate γ(q); κ_eff = Cγ/q² (Johnson et al. 2013, Eq. 1). The
  engine gives the full time trace from the modes of Λ + iqV, and the quasi-static D_eff(q).
* **Phonons.** The MHS Debye card of `three_omega` (package defaults, no fit) in an energy-conserving
  relaxation-time operator. Normal processes are resistive (RTA) or keep their momentum (Callaway). The membrane
  enters through the Fuchs–Sondheimer reduction of every mean free path, as in Johnson et al. (SM Eq. S11).
* **Closed form.** A ballistic group (C_b, Λ_b) inside a diffusive reservoir gives
  κ_eff = κ_r + κ_b A(qΛ_b), A(x) = 3(1 − arctan(x)/x)/x² (Maznev et al. 2011; Johnson et al. 2013, Eq. 3).

**References:**
* J. A. Johnson, A. A. Maznev, J. Cuffe, J. K. Eliason, A. J. Minnich, T. Kehoe, C. M. Sotomayor Torres, G. Chen and
  K. A. Nelson, PRL **110**, 025901 (2013) (arXiv:1204.4735): TTG in 400 nm Si membranes
* A. A. Maznev, J. A. Johnson and K. A. Nelson, PRB **84**, 195206 (2011): onset of nondiffusive TTG decay
* C. Hua and A. J. Minnich, PRB **89**, 094302 (2014): quasi-static TTG solution of the Boltzmann equation
* E. H. Sondheimer, Adv. Phys. **1**, 1 (1952): mean free path in thin films
* L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB **94**, 014412 (2016);
  L. J. Cornelissen et al., Nat. Phys. **11**, 1022 (2015): magnon diffusion and nonlocal transport in YIG

## Run

```bash
python tutorials/66_transient_grating_and_nonlocal_spacetime/check.py results/tutorial_66     # ~5 min on 12 cores
```

No `qkt` run is needed. In an input file, `transport = "spacetime"` in a `nonlocal` or `spin_seebeck` experiment
takes σ_m, L and λ_m from the solver on an `N_spacetime` grid (`docs/input_reference.md`).

## Input

`input.toml`: `[yig]` (temperature, the σ_m and λ that fit the two YIG parameters as in tutorial 64, film, FMR
damping, grids, distances), `[ttg]` (membrane, grids, periods, the Johnson data read off Fig. 3A), `[magnon_tg]`
(periods). In Python:

```python
from qinetic.experiments import nonlocal_pt as NL, transient_grating as TG
from qinetic.experiments.yig_magnons import YIGMagnons
tr = YIGMagnons(L_b=200e-9).calibrate(5e5, 300.0, 9.4e-6).spacetime(300.0)   # SpaceTimeTransport
tr.coefficients(); tr.channel()                       # sigma_m, L, lambda_m from theory; a MagnonChannel
NL.nonlocal_noninvasive(pt, pt, tr, d, 200e-9)        # exact profile; model="diffusion" for drift diffusion
NL.lateral_nonlocal(pt, pt, tr.channel(), d, 200e-9)  # the finite-volume set-up with the theory channel
pg = TG.phonon_grating(T=300.0, membrane=400e-9, normal="callaway")
pg.kappa_eff(periods)                                 # kappa_eff(L) = C gamma / q^2 (quasi-static or fitted)
TG.magnon_grating(tr, periods)                        # spin transient grating (prediction)
```

## Reference figure

![nonlocal YIG, FMR damping, Si TTG vs Johnson 2013, magnon TG prediction](../../docs/images/tutorial_66_transient_grating_and_nonlocal_spacetime.png)

(a) YIG with the fitted number relaxation: the exact nonlocal signal lies on drift diffusion. (b) FMR damping: λ is
comparable to the mean free path. Near the injector the exact profile follows drift diffusion; beyond 1 µm a tail of
slow, low-energy magnons decays with the exact λ = 232 nm, three times the diffusive 76 nm. (c) Si
membrane: κ_eff(L) normalized at 25 µm, engine (RTA, Callaway) against the two measured membranes. (d) Prediction:
decay rate of a magnon-number grating in YIG.

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| YIG 300 K: σ_m (relaxon D·χ_N) / drift diffusion | 1.000000 | CPBDW 2016 Boltzmann coefficients |
| YIG: L, λ_m (longest relaxation length) / drift diffusion | 1.000000, 1.000000 (λ = 9.21 µm) | CPBDW 2016 |
| YIG: nonlocal R_nl, space time vs drift diffusion, d = 0.25–30 µm | max deviation 4.5e-4 | short mean free path: diffusion exact |
| YIG, FMR α = 1e-4 (no fit): exact λ / drift-diffusion √(σ_N/R) | 232 nm / 76 nm = 3.0 | λ ~ mean free path (200 nm film) |
| YIG, FMR α: R_nl ratio at d = 0.5, 1, 2, 3 µm | 1.00, 1.10, 283, 1.4e6 | slow low-energy magnons dominate the far tail |
| two-group medium: κ_eff / (κ_r + κ_b A(qΛ_b)), qΛ_b = 0.1–10 | max deviation 1.4e-4 | Maznev et al. 2011; Johnson et al. 2013, Eq. 3 |
| Si bulk (RTA): D·C / κ_RTA; κ_RTA / closed-form radial integral | 1.000000; 1.000000 | Fourier limit; `three_omega` |
| Si bulk (RTA): κ_eff(1 cm) / κ_RTA | 0.99995 | diffusive limit |
| Si bulk (RTA): κ from the fitted trace decay / quasi-static κ_eff, L ≥ 2.4 µm | max deviation 0.5 % | Hua & Minnich 2014 |
| Si κ (q → 0): bulk RTA, bulk Callaway, 400 nm membrane Callaway | 27.7, 147, 113 W/mK | ≈150 W/mK (MHS model, tutorial 58) |
| Si 400 nm: κ_eff(L)/κ_eff(25 µm) at L = 2.4, 4.9, 10 µm (RTA) | 0.955, 0.984, 0.996 | 0.70, 0.91, 0.97 measured (Johnson et al. 2013, Fig. 3A, read by eye) |
| Si 400 nm: same, Callaway | 0.976, 0.993, 0.998 | same |
| Si: membrane / bulk κ at long periods (RTA, Callaway) | 0.85, 0.77 | 0.62 (Johnson et al. theory, Fig. 3B) |
| magnon TG (YIG 300 K, prediction): decay rate at L = 1, 10, 50 µm | 5.2e7, 5.4e5, 3.7e4 s⁻¹ (Γ_m = 1.6e4 s⁻¹, D = 1.3e-6 m²/s) | no measurement |


**Inputs and outputs (be careful here).**
* YIG: as in tutorial 64, b and α_mr are fitted to σ_m and λ with drift-diffusion formulas. The space-time rows check
  that drift diffusion is exact there (mean free path nm ≪ λ). The FMR row has no fit.
* Si: every phonon number is the MHS card (package defaults). The Johnson points were read off Fig. 3A by eye
  (±0.01). Each membrane is normalized by its own plateau (mean of L ≥ 15 µm). We compare the shape of κ_eff(L),
  not absolute values, because the paper normalizes by a computed bulk value.

**Known limitations.**
* **Si TTG: the engine underestimates the non-diffusive suppression.** With MHS defaults, κ_eff(2.4 µm)/κ_eff(25 µm) is
  0.955 (RTA) and 0.976 (Callaway), against 0.70 measured. The Debye–Callaway card was fitted to κ(T), not to the
  mean-free-path spectrum. It puts too little conductivity in micron-MFP phonons: first-principles spectra give
  about 40 % from Λ > 1 µm (Johnson et al. 2013). The engine itself is not the limit: the two-group row reproduces
  Johnson's suppression function A(qΛ) to 1e-4. A first-principles lifetime input is the next step.
* Fourier geometry only: no membrane surfaces (Fuchs–Sondheimer factor only), no absorbing contacts in the
  space-time profile (the detector is non-invasive), thin-film plane source (t_film ≪ λ, d ≫ strip width).
* The RTA operator relaxes every mode to the local temperature. The Callaway variant keeps one drift for all
  branches (MHS uses one per branch). Its grating traces are not single exponentials (fitted vs quasi-static κ
  differ by up to 24 %), so only the quasi-static κ_eff is shown for it.
* Relaxon diffusion D (Eq. 5 of tutorial 64) assumes a slow, well separated number mode. With the FMR damping it is
  not, and σ_m = Dχ is not meaningful there; the exact λ and profile still are.
* Magnon TG: the source shape (chemical-potential-like) and a probe linear in the magnon number are assumptions.
  No measurement to compare with.
* Electronic grating in Si, thermal expansion and second sound are not included.

## Try next

* Thinner membranes (`membrane = 100e-9`): the Johnson Fig. 3B trend.
* `normal = "callaway"` for a material with dominant normal scattering at low temperature: the start of second sound
  (graphite, Huberman et al., Science 364, 375 (2019)).
* `transport = "spacetime"` in an input-file `nonlocal` experiment with your own model.
