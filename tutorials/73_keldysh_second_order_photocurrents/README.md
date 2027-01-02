# 73 · Green's functions at second order: shift and injection photocurrents

**Goal:** compute the dc photocurrent J^a = χ^{abc} E^b E^{c*} from the Keldysh Green's functions with a constant
broadening Γ. Check it against the kinetic (Sipe-Shkrebtii) shift and injection currents of tutorial 43, against a
published quantized value, and against the Wannier code ju_WIP.

**Physics.**
* **Velocity gauge, all vertices.** The light enters as H(k − qA). Besides the usual vertex −q v A, this gives a
  two-photon vertex (q²/2) ∂²H A A, and the current operator gets −q² ∂²H A and (q³/2) ∂³H A A. The response is a
  triangle (three velocities) plus bubbles with ∂²H and a tadpole with ∂³H (Parker et al. 2019). A static A is a
  pure gauge, so the full response vanishes at ω = 0. This is the check that no diagram is missing.
* **Constant Γ is a bath.** Σ^R = −iΓ, Σ^< = 2iΓ f(ε): the electrons are in contact with a wide-band reservoir. Then
  G^< = G^R Σ^< G^A holds exactly, and every energy integral has a closed form. It is a divided difference of
  log(μ − z) over two or three complex poles, with a series when poles come close (degenerate or resonant bands).
  There is no energy grid.
* **Clean limit.** For Γ → 0, χ = η/(2Γ) + χ_shift + O(Γ). Band populations relax at the rate 2Γ, so the injection
  coefficient η of tutorial 43 appears divided by 2Γ (τ = 1/2Γ). The resonances are Lorentzians of half width 2Γ.
* **Surface and sea.** The terms with the window f(ε + ω) − f(ε) are the Fermi-surface part, the rest the Fermi-sea
  part. This is the split of ju_WIP.

**References:**
* J. E. Sipe and A. I. Shkrebtii, PRB **61**, 5337 (2000) (shift and injection currents, length gauge)
* F. Freimuth, S. Blügel and Y. Mokrousov, PRB **94**, 144432 (2016) (the Keldysh triangle and its energy integrals)
* D. E. Parker, T. Morimoto, J. Orenstein and J. E. Moore, PRB **99**, 045121 (2019) (all velocity-gauge diagrams)
* F. de Juan, A. G. Grushin, T. Morimoto and J. E. Moore, Nat. Commun. **8**, 15995 (2017) (quantized CPGE)
* Y. Zhang, H. Ishizuka, J. van den Brink, C. Felser, B. Yan and N. Nagaosa, PRB **97**, 241118(R) (2018) (the
  photocurrent formula behind ju_WIP's `photoC`)
* M. D. Merte, *Light-matter interaction from ab-initio Keldysh formalism*, Dissertation, RWTH Aachen University
  (2025), doi:10.18154/RWTH-2026-04169 (ju_WIP, the Jülich Wannier Interpolation Program, MIT license)

## Run

```bash
python tutorials/73_keldysh_second_order_photocurrents/check.py results/tutorial_73     # ~50 s on 12 cores (quick: ~27 s on one core)
```

## Input

`input.toml`: `[rice_mele]` (the chain of tutorial 43: spectrum, Γ → 0, gauge identity), `[weyl]` (the Weyl node of
tutorial 43), `[ju_wip]` (which stored ju_WIP values to recompute), `[broadening]` (Γ up to the gap) and
`[insulator]` (the band insulator of `tests/test_extrinsic_electric.py`). `ju_wip_reference.json` holds the raw
numbers of the ju_WIP runs, with their input files. From Python:

```python
from qinetic.engines import keldysh as KE, photogalvanic as PG
ks = KE.KSpace.from_table(PG.BlochTable.from_model(model), N=(4000, 1), shift=0.5)   # fermion tight binding
res = KE.photocurrent(ks, omega=[2.0, 2.8], mu=0.0, gamma=[0.01, 0.1], components=["xxx"], workers=4)
chi = KE.photo_component(res, "chi", "xxx")        # [mu, gamma, omega]; also "surface", "sea", "paramagnetic"
sigma_shift = chi.real / 2                          # linear light: sigma^xxx of engines.photogalvanic
```

## Reference figure

![Rice-Mele shift current; Weyl injection against the quantum; ju_WIP code to code; Gamma against the gap](../../docs/images/tutorial_73_keldysh_second_order_photocurrents.png)

(a) Rice-Mele chain: the Keldysh shift current at Γ = 0.01 lies on the kinetic result broadened with a Lorentzian
of half width 2Γ; gray: the exact delta-function result. (b) Weyl node: 4π × 2Γ Im tr β goes to the Chern number
C = −1 as Γ → 0. (c) Deviation between Qinetic and ju_WIP on the same k points. (d) Keldysh over kinetic as Γ grows
towards the gap, inside the absorption band and below the gap.

## Comparison (`check.py`)

Qinetic against the kinetic theory and the literature (units ħ = e = 1, model units):

| quantity | Qinetic (Keldysh) | reference | deviation |
|---|---|---|---|
| gauge identity, all vertices: \|K(0)\| / \|K(ω)\| (Rice-Mele; gapped graphene, gap and metal, 8 components) | 1.4·10⁻¹⁵; 3.4·10⁻¹⁵ | 0 | round-off |
| Rice-Mele, Γ = 0.01: Keldysh vs kinetic shift current (Lorentzian 2Γ), max over 1.7 ≤ ω ≤ 4.6 | | | 0.75 % |
| Rice-Mele, Γ → 0 (from Γ = 0.01, 0.005), σ^xxx at ω = 2.0 / 2.8 / 3.6 | −0.016661 / −0.0054412 / −0.0035516 | −0.016654 / −0.0054408 / −0.0035507 (exact, tutorial 43) | 4·10⁻⁴ |
| Weyl node: 2Γ Im tr β, Γ → 0 (from Γ = 0.02, 0.01) | −0.079495 | q³C/4π = −0.079577 (de Juan et al. 2017, C = −1) | 0.10 % |
| Weyl node: 2Γ tr χ / tr η (kinetic, Lorentzian 2Γ), Γ = 0.01 | 1.0032 | 1 | 0.3 % |
| workers 1 and 4 | identical bits | | |

Code to code against ju_WIP (commit 7b4dd31, runs of 2027-01-01, same k points, atomic units):

| ju_WIP quantity | model | max \|Qinetic − ju_WIP\| / max |
|---|---|---|
| `kely_epC_surf` (Keldysh triangle, Fermi surface), 3 E_F × 3 Γ × 3 ħω | Rashba + exchange (k-space model 0), 256² | 1.2·10⁻¹⁴ |
| `kely_epC_sea` (Fermi sea) | same | 4.6·10⁻¹³ |
| `photoC2_naga` (Zhang et al. formula), 201 η | Rashba + exchange, 256² (input of `test_rashba_photoC`) | 5.3·10⁻¹⁵ |
| `photoC2_naga` | Rashba + exchange, 512² (`config/Rashba/input.cfg`) | 4.0·10⁻¹⁵ |
| `kely_epC_surf` / `kely_epC_sea` / `photoC2_naga` | gapped graphene exported by Qinetic as `gra_hr.dat`, 200² | 1.8·10⁻¹⁴ / 6.6·10⁻¹³ / 1.5·10⁻¹⁴ |
| ju_WIP triangle converted to a current, (i/2π)(P_psq − P_pqs*), yxx | gapped graphene | ratio 1 (10⁻⁹) |

Beyond ju_WIP (what the two- and three-photon vertices add), Γ against the gap, and the insulator:

| quantity | value |
|---|---|
| triangle / all vertices, σ^xxx of the Rice-Mele chain (model positions; orbitals at the cell origin) | 8·10⁻¹⁴; 4·10⁻¹⁵ |
| triangle / all vertices, gapped graphene, E_F = 0, ħω = 4 eV, Γ = 0.3 eV: yyy; yxx | 2·10⁻¹⁶; −0.59 |
| triangle alone at ω = 0: \|K(0)\| / \|K(ω)\| (both models) | 3·10⁻¹⁵ |
| Rice-Mele, shift current with orbitals at the cell origin / with the model positions (ω = 2.8) | −3.27 |
| Keldysh / kinetic at ω = 2.8 (in the band) for Γ/E_gap = 0.006, 0.019, 0.064, 0.13, 0.26, 0.51 | 0.984, 0.955, 0.875, 0.798, 0.712, 0.614 |
| Keldysh / kinetic at ω = 1.2 (below the gap), same Γ | 1.89, 1.89, 1.89, 1.88, 1.80, 1.47 |
| band insulator, Γ = 0.1: dc σ^abc (ω → 0), largest component (yyy) | −6.6·10⁻⁴ |
| band insulator: σ(Γ/2) / σ(Γ) | 0.260 (Γ²: 0.25) |

## What the numbers say

* **The Keldysh route reproduces the kinetic theory.** At small Γ the shift current is the Sipe-Shkrebtii result with
  resonances of half width 2Γ (0.75 % at Γ = 0.01), and Γ → 0 gives the exact delta-function value to 4·10⁻⁴. The
  injection current grows as η/(2Γ): 2Γ tr χ matches the kinetic η to 0.3 %, and its circular trace is the quantized
  q³C/4π of de Juan et al. to 0.1 %. Injection convention: η of `engines.photogalvanic` is dJ/dt; with the bath the
  current saturates at η τ with τ = 1/(2Γ), the relaxation time of a band population.
* **All vertices are needed.** The full response obeys the gauge identity K(0) = 0 to round-off. The triangle alone
  (the quantity ju_WIP computes) is not the physical current: it gives no σ^aaa at all in the Rice-Mele chain and
  in gapped graphene (10⁻¹⁴ of the full value), and 0.59 of |σ^yxx| with the opposite sign in graphene. The ∂²H and
  ∂³H vertices carry the rest. (The triangle alone also vanishes at ω = 0 in these two models; we have not proven
  that in general.)
* **Intracell positions are physics.** In a tight-binding model the orbital positions enter the shift current (the
  length-gauge position operator). Putting the two Rice-Mele orbitals at the cell origin, as a Wannier hr file
  without an r file does, changes σ^xxx at ω = 2.8 by a factor −3.27. The ju_WIP comparisons therefore use the same
  lattice-gauge model in both codes.
* **Γ ~ gap.** Inside the band, Keldysh over kinetic goes from 0.98 (Γ/E_gap = 0.006) to 0.61 (Γ/E_gap = 0.5): the
  Lorentzian-broadened kinetic result is not the response of a broadened system. Below the gap the two differ by a
  factor ≈ 1.9 already at small Γ: there both are tails, and a Lorentzian tail is not the off-resonant Keldysh
  response.
* **Insulator, dc.** The band insulator of the xfail test `test_insulator_fermi_sea_terms_cancel` has a nonzero dc
  second-order current in the constant-Γ bath, −6.6·10⁻⁴ (yyy, Γ = 0.1), which scales as Γ² (ratio 0.26 for Γ/2).
  It vanishes in the clean limit, as it must for an insulator. The bath is not elastic disorder, so this number
  does not settle the Born-disorder question of that test; it is reported, the test is unchanged.
* **ju_WIP agrees to round-off** (10⁻¹³ to 10⁻¹⁵) for its Keldysh triangle (surface and sea) and for its `photoC`,
  on its own Rashba + exchange model and on a Qinetic model exported as a wannier90 hr file. Thanks to the ju_WIP
  authors for a clear, well-documented code. Three friendly notes from the runs: `tests/test_rashba_photoC.f90`
  stops with an array-bound error on `c_hw_sqr` unless `do_keldysh = T` (the array is allocated only then); with
  `do_photoC = T` the Keldysh arrays are overwritten by `photoC/ħω²` before they are written, so the two are run
  separately here; the shipped `config/Rashba/photoC_2nd.npy` equals a rerun of its input times a constant 308.20
  (an older normalization, we assume). `tests/test_GaAs_shiftC.f90` is a placeholder, so there is no GaAs
  comparison.

## Known limitations

* Constant Γ only. A Born self-energy Σ(ε) (as in tutorial 72) has no closed energy integrals at second order; it
  would need a contour plus a window integral.
* Fermions only; T > 0 by Gauss-Legendre smearing of the zero-temperature result in μ.
* No published GaAs number is reproduced (no GaAs tight-binding model in the package; ju_WIP's GaAs test is a
  placeholder). The published check is the quantized CPGE of a Weyl node.
* Tight-binding vertices ∂²H, ∂³H from the Bloch table (or given analytically for a continuum model); Wannier
  position (r) matrix elements are not read.

## Try next

* `vertices="paramagnetic"`: the triangle alone, and how far it is from the current.
* Circular light on the gapped graphene model: the injection current at finite Γ.
* `T > 0` in `photocurrent` near a band edge.
