# 63 · Phonon scattering by dislocations

**Goal:** dislocations as a scattering channel of the lifetimes API, their frequency laws, what they do to κ(T), and
how Klemens' and Carruthers' theories compare with κ of GaN versus the threading-dislocation density.

**Physics.**
* **Klemens (1955).** The core of the line scatters like a point defect, 1/τ = N_d V^{4/3} ω³/v². The long-range
  strain field scatters through the anharmonicity (Grüneisen γ): 1/τ = (2^{3/2}/3^{7/2}) γ² N_d b² F ω, with F = 1
  for screw and F_edge = ½ + (1/24)[(1 − 2ν)/(1 − ν)]² [1 + √2 (v_L/v_T)²]² for edge dislocations.
* **Carruthers (1959).** The displacement itself, not its dilatation, enters the matrix element. For an edge
  dislocation it carries ln(R/b), so 1/τ = (12/π) α² |cos θ| γ² N_d b² [ln(R/b)]² ω, α = (1 − 2ν)/2(1 − ν)
  (his Eqs. 33, 45–49). With his typical values the prefactor is ≈ 1/3 (Eq. 50), and the range of the strain
  field is R = N_d^{−1/2} (Eq. 53). Same ω law as Klemens, but [ln(R/b)]²/3 times stronger than Klemens' rate
  enlarged ×15 (Eq. 52): 200–600 times Klemens' plain rate for GaN. `DislocationCarruthers` is the channel.
* **Threading dislocations.** Lines along the normal of a film act on in-plane transport as N_d point scatterers per
  area, the density experiments quote.
* **A closed form.** A 2D Debye solid limited by 1/τ = Aω alone has κ = n_branches πT/(12A).
* **GaN.** The dislocation-free crystal is the Morelli–Heremans–Slack card (`three_omega.GAN`, tutorial 58: branch
  velocities, Debye temperatures, γ and isotopes from their tables, Callaway per branch). The dislocation rates use
  the γ and v of each branch. Nothing is fitted.

**References:**
* P. G. Klemens, Proc. Phys. Soc. A **68**, 1113 (1955); P. Carruthers, Phys. Rev. **114**, 995 (1959)
* B. Sun et al., Nat. Mater. **18**, 136 (2019): Klemens vs Carruthers vs measurement (InN films)
* C. Mion, J. F. Muth, E. A. Preble and D. Hanser, Appl. Phys. Lett. **89**, 092123 (2006): κ of GaN vs N_d
* D. T. Morelli, J. P. Heremans and G. A. Slack, PRB **66**, 195304 (2002): the GaN card
* J. Zou, D. Kotchetkov, A. A. Balandin, D. I. Florescu and F. H. Pollak, J. Appl. Phys. **92**, 2534 (2002);
  J. Callaway, Phys. Rev. **113**, 1046 (1959)

## Run

```bash
python tutorials/63_phonon_dislocation_scattering/check.py results/tutorial_63     # ~20 s
```

## Input

`input.toml`: `[lattice_model]` (dislocation density per cell, b, γ, V, ν, the three-phonon grid and temperatures
of the square-lattice phonons of tutorial 47), `[carruthers_lif]` (Carruthers' LiF example), `[gan]` (Burgers
vector, temperatures, densities). From Python:

```python
from qinetic.engines import dislocations as DS, phonon_scattering as PS
from qinetic.experiments import three_omega as TO
chs = {"normal": ..., "umklapp": ...,                                   # as in tutorial 47
       "cores": DS.DislocationCore(N_d=0.01, V=1.0),
       "strain": DS.DislocationCarruthers(N_d=0.01, b=1.0, gamma=2.0)}    # or DislocationStrain (Klemens)
PS.thermal_conductivity(states, chs, T, "callaway")                     # or "rta", "full"; also lifetimes.Lifetimes
g = [b.gamma for b in TO.GAN.branches]                                  # SI: GaN at 1e10 cm^-2
TO.kappa_debye_closed_form(TO.GAN, 300.0, method="callaway",
                           extra={"disl": lambda w, s: DS.carruthers_rate(w, np.take(g, s), 1e14, 3.189e-10)})
```

## Reference figure

![Dislocation rates versus frequency; kappa(T) of the lattice model with and without dislocations; kappa of GaN at 300 K versus the dislocation density](../../docs/images/tutorial_63_phonon_dislocation_scattering.png)

(a) Rates on exact frequency shells: core (ω³, dots: TA shells; line: closed form), strain field of Klemens and of
Carruthers (both ∝ ω), isotopes (Rayleigh, for scale). (b) κ_xx(T) of the lattice model: dislocation-free (Callaway;
N + U three-phonon processes, isotopes, boundaries) and with N_d = 0.01 per cell (Klemens; squares: full BTE).
(c) GaN at 300 K: Klemens (dotted), Carruthers (solid), 3 × Carruthers (dashed, the largest enhancement in Sun et
al.'s Fig. 3); shaded: where Mion et al. report the decrease; diamond: their ≈230 W m⁻¹K⁻¹.

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| strain rates / Aω on shells (Klemens, Carruthers) | 1 (exact) | ω law |
| core: d ln(1/τ)/d ln ω (TA, LA) | 3.0005, 3.0003 | Klemens, ω³ law |
| strain-limited κ, T = 0.001 … 0.004 | 0.214503, 0.429005, 0.858005 | nπT/(12A): 0.214503, 0.429005, 0.85801 |
| κ_disl/κ_clean, T = 0.3 … 5 (Callaway) | 0.649 → 0.563 (min at T = 3) → 0.573 | minimum at intermediate T |
| Carruthers' prefactor (12/π)α²\|cos θ\| with (2α)² = ½, \|cos θ\| = 1/√2 | 0.338 | 1/3 (Carruthers Eq. 50) |
| Klemens strain coefficient × 15 × 1.1 | 0.998 | 1 (Carruthers Eq. 51 quoting Klemens) |
| β = ⅓ ln²(R/b), LiF, 10⁷ cm⁻², b = 4 Å | 26.9 | 28 (Carruthers, text after Eq. 52) |
| GaN κ(300 K), no dislocations (MHS card) | 161 W m⁻¹K⁻¹ | ≈230 (Mion et al., abstract): 0.70 × |
| GaN κ(10⁶ cm⁻²)/κ(0), Carruthers | 0.9999 | flat below 10⁶ cm⁻² (Mion et al.) |
| GaN κ(10¹⁰)/κ(10⁷), Carruthers | 0.854 | decrease over 10⁷–10¹⁰ cm⁻² (Mion et al.) |
| GaN κ(10¹⁰)/κ(0) at 300 K: Klemens / Carruthers / 3 × Carruthers | 0.986 / 0.854 / 0.694 | — |
| GaN κ(10¹⁰)/κ(0) at 80 K, Carruthers | 0.385 | dislocations matter more at low T |
| N_d that halves κ(300 K), Carruthers | 1.0·10¹¹ cm⁻² | Sun et al.: dislocations dominate GaN above ~10⁹ cm⁻² (with 10¹⁸ cm⁻³ Ga vacancies); molecular dynamics (Termentzidis et al. 2018 and refs. therein): onset ~10¹¹ cm⁻², against ~10⁷ cm⁻² in experiments |
| Carruthers / Klemens strain rate, GaN, 10⁶ / 10¹⁰ cm⁻² | 615 / 190 | "~1000" for edge dislocations (Sun et al.) |

**Result.** Klemens' rates leave GaN untouched up to 10¹⁰ cm⁻² (−1.4 %). Carruthers' rates keep the flat region
below 10⁶ cm⁻² and give a decrease that starts near 10⁸ cm⁻² (−15 % at 10¹⁰). Mion et al. report a decrease
already from 10⁷ cm⁻², and Sun et al. find dislocations dominant above ~10⁹ cm⁻²; here that needs ~10¹¹ cm⁻². So,
as Sun et al. found for InN, Carruthers is far closer than Klemens but still too weak, by roughly one to two
decades in N_d at 300 K. Molecular dynamics of bulk GaN (Termentzidis et al., PCCP 20, 5159 (2018), open as
arXiv:1704.07424) places the onset near 10¹¹ cm⁻² too, and notes the same four-decade gap to experiment; their
κ ∝ 1/ln N_d at high density and the growing anisotropy between heat flow along and across the dislocation lines are
outside this isotropic channel.

**Known limitations.**
* Mion et al.: only the abstract was available (≈230 W m⁻¹K⁻¹; flat below 10⁶ cm⁻²; logarithmic decrease over
  10⁷–10¹⁰ cm⁻²). The figure shows that range, not their data points. Their samples are bulk HVPE GaN measured by 3ω;
  the dislocations are taken perpendicular to the heat flow (orientation factor 1; Carruthers suggests ~½ for random
  orientation).
* Sun et al.: the Klemens core and strain forms and their Carruthers form agree term by term with their
  Supplementary Eqs. (2)–(4) (arXiv:1804.02825). Their GaN calculation (Supplementary Fig. 16a of the published
  version, with 10¹⁸ cm⁻³ Ga vacancies) is quoted from the main text only; the arXiv supplement does not contain it.
* The MHS GaN card gives 161 W m⁻¹K⁻¹ without dislocations, 30 % below Mion's 230: no prefactor is adjusted.
* ν = 0.32 follows from the card's v_L/v_T with isotropic elasticity (it enters Klemens' F_edge only; Carruthers'
  rate uses his typical α). b = a = 3.189 Å for edge threading dislocations.
* Overlapping strain fields, dynamic (fluttering) scattering and the "dislon" picture are not included.

## Try next

* `scale = 1.9` or `3` in `carruthers_rate`: the enhancements Sun et al. compare with (their Fig. 3).
* `nu = 0.32` instead of Carruthers' typical α: the rate drops by (2α)²/½ = 0.58.
* `T = 80` in `[gan]`: the strain field gains weight as umklapp freezes out.
