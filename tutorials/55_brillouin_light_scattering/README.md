# 55 · Brillouin light scattering by magnons

**Goal:** compute the BLS spectrum of a YIG film as a tandem Fabry–Pérot interferometer records it: Stokes and
anti-Stokes lines, their thermal weights, and the asymmetry that surface (Damon–Eshbach) magnons produce.

**Physics** (`qinetic.experiments.bls`).
* **Momentum transfer.** Visible light gives the magnet q = (4π/λ) sin θ in the plane (backscattering): for 532 nm
  at 45° that is 1.67·10⁵ rad/cm, q d = 0.84 for a 50 nm film.
* **Spectrum.** I(q, ω) = Σ c_a* c_b S^{ab}(q, ω), with the LSWT structure factor of the neutron module. ω > 0 is
  Stokes (a magnon at +q is created, weight n_B + 1); ω < 0 is anti-Stokes (a magnon at −q is absorbed, weight n_B).
* **Magneto-optics.** The optical vector c = iK (E_out* × E_in) + G[(E_out*·m₀)E_in + (E_in·m₀)E_out*] collects the
  linear (K) and quadratic (G) magneto-optical couplings. Stokes probes c·e⁺, anti-Stokes c·e⁻: when the two terms
  interfere, the lines differ even in the bulk.
* **Surface modes.** Light probes a depth δ below the surface. The Damon–Eshbach mode at +q lives near one surface,
  the one at −q near the other, so Stokes and anti-Stokes see different amplitudes. Reversing q swaps them.

**References:**
* W. Wettling, M. G. Cottam and J. R. Sandercock, J. Phys. C **8**, 211 (1975)
* P. Grünberg and F. Metawe, PRL **39**, 1561 (1977); R. E. Camley, P. Grünberg and C. M. Mayr, PRB **26**, 2609 (1982)
* S. O. Demokritov, B. Hillebrands and A. N. Slavin, Phys. Rep. **348**, 441 (2001)
* R. W. Damon and J. R. Eshbach, J. Phys. Chem. Solids **19**, 308 (1961); B. A. Kalinikos and A. N. Slavin,
  J. Phys. C **19**, 7013 (1986)

## Run

```bash
qkt check tutorials/55_brillouin_light_scattering/input.toml
python tutorials/55_brillouin_light_scattering/check.py results/tutorial_55      # ~5 s
```

## Input

`input.toml` is the coarse-grained YIG layer of tutorial 41 (energies in GHz, lengths in cells of l = 4.95 nm);
`[film]` sets thickness, field and the two discretizations. The optical set-up (532 nm, 45°, 300 K, δ = 20 nm) is
in `check.py`. From Python:

```python
from qinetic.experiments import bls as BL
q = BL.bls_wavevector(45.0, 532.0) * l                       # in 1/l
c = BL.optical_vector(E_in, E_out, m0, K=1.0, G=0.0)         # magneto-optical vector
I = BL.bls_spectrum(film, [0, q], f, c, T=BL.kelvin_to_model(300), delta=20e-9 / l, fwhm=0.15)
f0, I_S, I_AS = BL.line_weights(film, [0, q], c, T)          # the lowest line: Stokes and anti-Stokes weights
```

## Reference figure

![BLS spectra of a YIG film](../../docs/images/tutorial_55_bls.png)

(a) BLS spectrum at q d = 0.84: the Damon–Eshbach line (5.56 GHz) and the first thickness mode, Stokes and
anti-Stokes, for uniform optical weight and for a 20 nm optical depth. (b) Frequency of the lowest line against
Kalinikos–Slavin (with exchange) and Damon–Eshbach (without).

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| q, 532 nm at 45° | 1.67026·10⁵ rad/cm | (4π/λ) sin θ |
| Damon–Eshbach line, q d = 0.835 (L = 10, 20 → 1/L = 0) | 5.556 GHz | 5.593 GHz Kalinikos–Slavin Eq. 45; 5.140 GHz DE (no exchange) |
| I_AS/I_S, uniform depth, 300 K | 0.99911 | e^{−hf/k_BT} |
| I_AS/I_S, linear + quadratic MO (G/K = 0.5) | 0.11105 | e^{−hf/k_BT} \|c·e⁻\|²/\|c·e⁺\|² |
| R(q) R(−q), R = e^{hf/kT} I_AS/I_S, δ = 20 nm | 1 (10⁻⁸) | q → −q swaps the surfaces |
| R(q) at δ = 20 nm | 0.896 | ≠ 1: surface-localized mode |
| \|ln R\| for δ = 200, 50, 20, 5 nm | 0.012, 0.048, 0.110, 0.226 | grows as the probe gets shallower |

The 0.7 % gap to Kalinikos–Slavin is their diagonal approximation, which drops the coupling of the lowest mode to
the first thickness mode (strongest in the Damon–Eshbach geometry; see tutorial 41). Exchange stiffens a 50 nm YIG
film so much that its Damon–Eshbach mode is only weakly localized: the asymmetry is ~10 %, not the near-total
asymmetry of thick films.

## Try next

* A thicker film (`thickness_nm = 500` with coarser cells): the surface asymmetry grows.
* `G != 0` with oblique polarizations: the bulk-like Stokes/anti-Stokes asymmetry of Wettling *et al.*
* `[[experiment]] type = "bls"` (once registered): the same spectrum from the input file (`bls.experiment`).
