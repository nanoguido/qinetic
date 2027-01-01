# 69 · Ab initio phonon transport in silicon: from force constants to the transient grating

**Goal:** replace the Debye card of tutorial 66 by first-principles phonons. Read harmonic and cubic force constants
of Si (phono3py), compute three-phonon, isotope and boundary scattering on a q grid, the thermal conductivity (RTA
and full Boltzmann equation), the mean-free-path spectrum, and the transient thermal grating (TTG) in a 400 nm
membrane against Johnson et al. (2013).

**Physics.**
* **Force constants** (`inputs.phonopy.load_phono3py`): fc2 (eV/Å²) and fc3 (eV/Å³) on their supercells, minimum
  images, lattice-gauge Bloch phases (D(q + G) = D(q), e(−q) = e(q)*). Velocities by Hellmann–Feynman.
* **Three-phonon scattering** (`engines.phonon_abinitio`): the cubic vertex V(1, 2, 3) of Broido et al. (2007) and
  Li et al. (2014), the golden rule in Chaput's symmetric form
  P = (ħπ/4N)|V|²/(ωω′ω″) δ(Δω) / (8 sinh sinh sinh), and the linearized collision operator
  Ω = Σ_processes P (e_a + e_b − e_c)(e_a + e_b − e_c)ᵀ: symmetric, positive semidefinite, its diagonal the RTA rate
  1/τ = (1/N)[Σ₊Γ⁺ + ½Σ₋Γ⁻]. Adaptive Gaussian broadening (Li et al. 2014), or a fixed width as phono3py's `--sigma`.
* **Isotopes and boundaries:** Tamura (1983) with natural Si (g = 2.0·10⁻⁴); Casimir |v|/L.
* **Conductivity:** RTA κ = Σ c v v τ / NV and the full solution Ω y = n(n+1) x v (conjugate gradients).
* **Transient grating:** variable δT_λ, W = c/NV, C = k_B x Ω x/NV (full) or the energy-conserving relaxation
  operator (RTA); the membrane through the Fuchs–Sondheimer reduction of every mean free path (as tutorial 66).
  For the RTA operator κ_eff(q) = C²/(q² Re χ(q)) in closed form (Sherman–Morrison), equal to
  `SpaceTimeBoltzmann.effective_diffusion` to 1e−14 and cheap on 10⁵ modes.

**Data.** The phono3py Si-PBEsol example (BSD-3-Clause, © 2015–2024 Phonopy; VASP forces of the phono3py authors,
no DFT here). Quick mode runs on `data/si_pbesol_fc3_cut.npz` (16 kB: the same fc2, fc3 cut to 3.9 Å; written by
`make_fixture.py`; license in `data/LICENSE-phono3py`).

**References:**
* A. Togo, L. Chaput and I. Tanaka, PRB **91**, 094306 (2015) (arXiv:1501.00691): phono3py
* W. Li, J. Carrete, N. A. Katcho and N. Mingo, CPC **185**, 1747 (2014): ShengBTE (formulas only)
* D. A. Broido, M. Malorny, G. Birner, N. Mingo and D. A. Stewart, APL **91**, 231922 (2007)
* L. Chaput, PRL **110**, 265506 (2013): direct solution of the linearized phonon Boltzmann equation
* S. Tamura, PRB **27**, 858 (1983): isotope scattering
* K. Esfarjani, G. Chen and H. T. Stokes, PRB **84**, 085204 (2011) (arXiv:1107.5288): Si MFP spectrum
* A. S. Henry and G. Chen, J. Comput. Theor. Nanosci. **5**, 141 (2008): Si MFP spectrum (quoted via Johnson et al.)
* J. A. Johnson et al., PRL **110**, 025901 (2013) (arXiv:1204.4735): TTG in 400 nm Si membranes
* G. Dolling (1963), as tabulated in the Ioffe NSM database: Si phonons by neutron scattering
* C. J. Glassbrenner and G. A. Slack, Phys. Rev. **134**, A1058 (1964): κ of Si

## Run

```bash
# quick mode (bundled fixture, < 30 s)
QKT_QUICK=1 python tutorials/69_ab_initio_phonons_silicon/check.py
# full mode: get the example and let phono3py write fc2.hdf5 / fc3.hdf5 (pip install phono3py, BSD-3)
mkdir -p ~/qkt_data/si-pbesol && cd ~/qkt_data/si-pbesol
for f in phono3py_disp.yaml FORCES_FC3; do
  curl -LO https://raw.githubusercontent.com/phonopy/phono3py/develop/example/Si-PBEsol/$f; done
phono3py-load phono3py_disp.yaml          # writes fc2.hdf5, fc3.hdf5 (seconds)
cd - && python tutorials/69_ab_initio_phonons_silicon/check.py results/tutorial_69   # ~33 min on 12 cores
```

Another folder: `QKT_SI_PHONO3PY=/path`. The sha256 of the two downloaded files are in `input.toml`.

## Input

`input.toml`: `[data]` (folder, fixture), `[dispersion]` (INS frequencies), `[kappa]` (temperature, grids, the
phono3py reference numbers), `[mfp]` (literature fractions), `[ttg]` (membrane, periods, the Johnson data of
tutorial 66). In Python:

```python
from qinetic.inputs import phonopy as PH
from qinetic.engines import phonon_abinitio as AI
cr = PH.load_phono3py("phono3py_disp.yaml")              # fc2.hdf5, fc3.hdf5 next to it
cr.frequencies_THz(q)                                    # q in 1/A (Cartesian, with 2 pi)
bte = AI.PhononBTE(cr, 24, isotopes=PH.SILICON_ISOTOPES)  # grid 24^3, adaptive broadening
bte.rates(300.0)                                         # normal, umklapp, isotope, boundary, total (1/s)
bte.kappa_rta(300.0); bte.kappa_full(300.0)              # W/mK (full: dense Omega, small grids)
bte.accumulation(300.0)                                  # (Lambda, kappa(Lambda))
bte.kappa_rta(300.0, refine=(5, 3))                      # Gamma cell + 3 neighbour shells, 5^3 sub-points each
bte.ttg(300.0, periods, membrane=400e-9)                 # kappa_eff(L), closed form; Johnson's Eq. S12
bte.phonon_grating(300.0, kind="full")                   # transient_grating.PhononGrating (space-time solver)
bte.operator(300.0, kind="full")                         # C, W, v for engines.spacetime / engines.wigner
```

## Reference figure

![Si phonons vs INS, kappa vs grid, MFP accumulation, TTG vs Johnson 2013](../../docs/images/tutorial_69_ab_initio_phonons_silicon.png)

## Comparison (`check.py`)

Full mode (phono3py Si-PBEsol force constants, 300 K; 33 min on 12 cores of th1). Verdicts at the tolerances in
`check.py`.

| quantity | Qinetic | reference | check |
|---|---|---|---|
| ν at Γ (O), X (TA/LA/TO), L (TA/LA/LO/TO) (THz) | 15.27; 4.04/12.16/13.74; 3.10/11.07/12.30/14.58 | INS 15.5; 4.5/12.3/13.9; 3.45/11.3/12.6/14.7 | ok (TA 10 %, others 3 %) |
| κ_RTA, 11³, σ = 0.1 THz, pure (W/mK) | 111.80 | phono3py 4.16, same input: 111.72 | ok (0.07 %) |
| κ_full, 11³, σ = 0.1 THz (W/mK) | 117.42 | phono3py `--lbte`: 117.20 | ok (0.2 %) |
| κ_full / κ_RTA (11³) | 1.0502 | phono3py 1.0491 | ok |
| κ_RTA 12³/16³/20³/24³, pure, adaptive (W/mK) | 109.0 / 116.1 / 120.4 / 123.2 | phono3py 19³ tetrahedron 124.4 | ok (Gaussian vs tetrahedron) |
| isotope reduction κ(natural)/κ(pure), 24³ | 0.944 | phono3py 19³: 0.943 | ok |
| κ_RTA extrapolated, 1/N (natural / pure) (W/mK) | 130.1 / 137.1 | experiment ~150 (Glassbrenner & Slack 1964) | ok (rtol 0.2) |
| 24³ refined around Γ / 24³ | 0.983 | 1 | ok: the grid is converged near Γ |
| fraction of κ from Λ > 1 µm | 0.31 | Henry & Chen 0.40; Esfarjani ~0.5 | ok (±0.1 band) |
| median MFP (µm) | 0.30 | Johnson et al.: ~0.5–1 | **differs** |
| TTG κ_eff(2.4 µm)/κ_eff(25 µm), 400 nm | 0.850 (MHS card 0.955) | measured 0.704 | **differs** |
| TTG κ_eff(4.9 µm)/κ_eff(25 µm) | 0.940 (MHS 0.984) | measured 0.910 | ok (rtol 0.08) |
| TTG κ_eff(10 µm)/κ_eff(25 µm) | 0.984 (MHS 0.996) | measured 0.968 | (printed) |
| membrane plateau / bulk κ | 0.655 | Johnson Fig. 3B (Henry–Chen spectrum): 0.62 | ok |
| TTG closed form / space-time solver (8³) | 4·10⁻¹⁴ | — | ok |
| TTG full operator / RTA at 2.4 µm (8³) | 0.996 | — | normal processes barely matter |
| Ω asymmetry before symmetrization | 3.5·10⁻³ | 0 | ok (tol 10⁻², see limitations) |

The first-principles spectrum halves the gap of tutorial 66 at L = 2.4 µm (0.955 → 0.850 vs 0.704 measured), and
our Johnson Eq. S12 with the same spectrum (0.846) agrees with the exact RTA solution, so the remaining gap is in
the spectrum, not the transport solution: with PBEsol + three-phonon RTA, phonons with Λ > 1 µm carry 31 % of κ,
against ~40 % (Henry & Chen, MD, as quoted by Johnson et al.) and about half (Esfarjani et al., DFT). The Γ refinement rules out grid sampling as the
cause (−1.7 %).


## Known limitations

* **TTG at short periods and median MFP differ from experiment** (rows marked "differs" above; full mode ends with
  "SOME CHECKS DIFFER" on purpose, the tolerances are not loosened). The spectrum of these force constants puts
  less weight at Λ > 1 µm than the literature spectra. Candidates, not tested here: a larger fc3 supercell / cutoff,
  the PBEsol softening of the TA branches (~10 % at X and L), no thermal renormalization of the 0 K phonons, and the
  Fuchs–Sondheimer reduction (diffuse surfaces, one factor per mode) as a model of the membrane.
* **κ below experiment:** 130 W/mK (RTA, extrapolated) and ~6 % more with the full solution, against ~150. Four-phonon
  scattering is not included (it would lower κ further; at 300 K it is small in Si).
* **Grid convergence:** κ still grows between 20³ and 24³; the 1/N extrapolation (Esfarjani et al. 2011) carries the
  uncertainty of its two points. The adaptive Gaussian gives κ 3–4 % below phono3py's tetrahedron method on the
  same grid (Gaussian with fixed σ = same as phono3py to 0.1 %).
* **Full collision operator** is dense (memory ∝ (6N³)²): 11³ for κ, 8³ for the TTG. Larger grids need an iterative
  matrix-free solver (not implemented).
* **Ω symmetry** holds to machine precision for permutation-symmetric fc3 (tests); the phono3py fc3 of this example is
  symmetric only approximately, which leaves a relative asymmetry of 3.5·10⁻³ (Ω is then symmetrized).
* **Quick mode** uses fc3 cut to 3.9 Å, which breaks the fc3 sum rule (max |Σ_k Φ| = 0.34 eV/Å³) and 4³–6³ grids:
  its numbers are golden values for regression only, not physics.
* No non-analytic (LO–TO) correction: polar crystals are not covered.


## Try next

* Other phono3py examples (AlN, NaCl, ZnTe): same calls; polar crystals need the non-analytic correction (not in).
* `bte.phonon_grating(T, kind="full")` on a finer grid (dense relaxons: memory ∝ (6N³)²).
* Temperature dependence: `bte.rates(T)` for T = 100–500 K against Glassbrenner and Slack.
