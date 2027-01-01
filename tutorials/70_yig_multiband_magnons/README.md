# 70 · YIG on its full 20-band magnon spectrum

**Goal:** replace the parabolic acoustic band of tutorial 68 by the real magnon spectrum of YIG, and ask three
questions. Does the band structure change the boundary-limited σ_m? How much do the optical magnons of opposite
chirality, thermally populated at room temperature, take away from the spin transport and the spin Seebeck effect?
And are umklapp and interbranch four-magnon collisions, absent from the continuum model, fast enough to matter?

**Physics.** `models/yig_garnet.py`: the 20 Fe³⁺ spins (S = 5/2) of the primitive bcc cell, 12 tetrahedral d (up)
and 8 octahedral a (down). Isotropic exchange up to the sixth shell, with the values of Princep et al. (each bond
once, H = Σ J S_i·S_j):

| shell | pair, distance | per site | J (meV) |
|---|---|---|---|
| J1 | a–d, 3.46 Å | 6 (a), 4 (d) | 6.8 |
| J2 | d–d, 3.79 Å | 4 | 0.52 |
| J3a | a–a, 5.36 Å, C2 bond | 6 | 0.0 |
| J3b | a–a, 5.36 Å, along the threefold axis of the a site (D3) | 2 | 1.1 |
| J4 | a–d, 5.58 Å | 6 (a), 4 (d) | −0.07 |
| J5 | d–d, 5.79 Å | 8 | 0.47 |
| J6 | a–a, 6.19 Å | 6 | −0.09 |

J3a and J3b have the same length and connect the same sites; they differ by the Fe–O–Fe path. The code picks J3b
as the two a–a bonds along the axis that maps the six J1 neighbours of the a site onto themselves under a 120°
rotation. Each shell is checked to be one orbit. The d–d bond at a/2 (the same length as J6) is a separate orbit,
not in the fit (J = 0). Zeeman energy along the net spin, and the dipolar interaction only through the gap of the
uniform mode: B_eff = √(B(B + μ0M_s)), so the acoustic branch starts at the Kittel energy. The k-dependent dipolar
dispersion (~0.02 meV) is left out. LSWT with the collinear Bogoliubov machinery
(`engines.magnon_interactions.AntiferromagnetQuartic` in 3D, Colpa).

**Chirality.** Each eigenvector has t†ηt = +1 or −1. That gives 12 α branches with S^z = −1, which precess like
the uniform mode and include the acoustic one, and 8 β branches with S^z = +1, of opposite chirality.

**Transport** (`experiments/yig_multiband.py`): Boltzmann sums over all branches on an exact zone quadrature (12
pyramids Γ + rhombic face). The rates of tutorial 68 are applied per branch: boundary |v|/L_b, Gilbert 2αε/ħ,
disorder. A magnon spin accumulation drives α and β with opposite chemical potentials, so

    σ_s = σ_α + σ_β        (both chiralities add),        ζ_s = ζ_α − ζ_β        (β subtracts from the spin Seebeck).

The interface pumping correlator of Barker and Bauer, S = ⟨Ṡ^y S^x − Ṡ^x S^y⟩, is also computed in LSWT. With
classical occupations it is spectrum independent (a sum rule, checked).

**Four-magnon scattering:** the Born rate of the Holstein–Primakoff quartic vertex on the true bands. The energy
δ uses the tetrahedron method, as in tutorial 47. It is split into normal / umklapp (k1 + k2 − k3 outside the first
zone) and intra (four acoustic legs) / interbranch.

**References:**
* A. J. Princep, R. A. Ewings, S. Ward, S. Tóth, C. Dubs, D. Prabhakaran and A. T. Boothroyd, npj Quantum Mater.
  **2**, 63 (2017) (arXiv:1705.06594): J1–J6, Table 1; INS spectrum
* V. Cherepanov, I. Kolokolov and V. L'vov, Phys. Rep. **229**, 81 (1993): the "Saga of YIG" model (as listed by
  Princep et al.)
* J. Barker and G. E. W. Bauer, PRL **117**, 217201 (2016) (arXiv:1607.03263): opposite-chirality optical mode,
  spin pumping
* L.-S. Xie, G.-X. Jin, L. He, G. E. W. Bauer, J. Barker and K. Xia, PRB **95**, 014423 (2017): atomic positions;
  Plant's 8 THz gap at 83 K
* L. J. Cornelissen, J. Shan and B. J. van Wees, PRB **94**, 180402(R) (2016): σ_m(T)
* L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB **94**, 014412 (2016): D

## Run

```bash
python tutorials/70_yig_multiband_magnons/check.py results/tutorial_70      # full mode ~32 min on 12 cores (four-magnon rates); quick mode 12 s
```

No `qkt` run. In Python:

```python
from qinetic.models.yig_garnet import YIGGarnet
from qinetic.experiments import yig_multiband as YMB
g = YIGGarnet()                                   # Princep et al. 2017; YIGGarnet(J=SAGA_1993) for the old model
E, v, t = g.bands(k)                              # 20 energies (meV), velocities (meV A), eigenvectors
g.spin_per_band(k), g.magnetization(300.0)        # S^z of each branch; LSWT M(T)/M(0)
mb = YMB.YIGMultiband(garnet=g, L_b=210e-9)
c = mb.coefficients(293.0)                        # sigma_s, zeta_s, per-branch sigma_b, zeta_b, populations
YMB.pumping_correlator(g, 300.0)                  # Barker-Bauer S(T): total, alpha, beta parts
YMB.four_magnon_rate(g, k, g.acoustic, 293.0, bands=(8, 9, 10, 11, 12))   # N/U x intra/inter (1/s)
```

## Input

`input.toml`: `[garnet]` (exchange set, field, μ0M_s), `[quadrature]`, `[conductivity]` (film, α, X, temperatures),
`[pumping]`, `[four_magnon]` (band set, meshes, temperatures, k/k_T), `[reference]` (the measured values).

## Reference figure

![20 branches coloured by chirality; beta population and M(T); sigma_m(T) against Cornelissen 2016; what the beta branches remove](../../docs/images/tutorial_70_yig_multiband_magnons.png)

## Comparison (`check.py`)

Closed forms (checked):

| quantity | Qinetic | reference |
|---|---|---|
| exchange shells J1–J6 (+ d–d at a/2) | one orbit each; J1 6/4, J3a 6, J3b 2 neighbours | Ia-3d geometry |
| acoustic mode at Γ / Kittel energy | 1 (10⁻⁶) | Larmor theorem |
| S^z of the branches | 12 × (−1), 8 × (+1) | 12 d, 8 a sites |
| Hellmann–Feynman velocity | 1×10⁻⁵ meV Å from finite differences | central differences |
| zone quadrature | volume exact (10⁻¹⁰) | rhombic dodecahedron |
| 1 − M(0.5 K)/M(0) | 1.004 × Bloch | V_c(k_BT/4πD)^{3/2} Li_{3/2}(e^{−Δ/T}) |
| parabolic branch vs `yig_magnons` | σ_N ratio 0.999998 (30 K) | tutorial 68, independent code |
| pumping correlator, classical occupations | 1 (10⁻¹⁰) | (2k_BT/ħS)(Σσ_i/N_c), sum rule |
| four-magnon N/U split | sums to `AntiferromagnetQuartic.relaxation_rate` (10⁻⁸) | `tests/test_yig_multiband.py` |

Against measurements (Princep et al. exchange; the 1993 "Saga" model for comparison):

| quantity | Princep 2017 | Saga 1993 | measured |
|---|---|---|---|
| stiffness D (10⁻⁴⁰ J m²) | 9.00 | 8.53 | 8.458 (CPBDW, Table II) |
| lowest opposite-chirality (β) mode at Γ | 33.6 meV | 34.3 meV | ~30 meV (Princep, text); 8 THz = 33 meV (Plant, 83 K) |
| lowest optical α mode at Γ | 33.9 meV | 22.7 meV | – |
| top of the spectrum | 102.5 meV | 89.9 meV | nearly 100 meV (Princep) |
| parabolic within 5 %, fraction of Γ–H | 0.10 | 0.11 | 0.148 (Princep) |
| M(293 K)/M(0), LSWT → μ0M_s | 0.706 → 0.174 T | 0.59 | 0.18 T (room temperature) |

Chirality and transport (210 nm film; the rates of tutorial 68 on every branch; printed, not fitted):

| quantity (293 K unless stated) | Qinetic | reference |
|---|---|---|
| n_β / n_α | 0.112 | "significantly occupied" at RT (Barker & Bauer) |
| σ_s / σ_α: β adds | 1.026 | – |
| ζ_s / ζ_α (spin Seebeck): β subtracts | 0.78 | – |
| LSSE of the film (`lsse_1d`), spin / α only | 0.77 | – |
| interface pumping S/S_α at 200 / 300 / 400 K | 0.84 / 0.72 / 0.64 | suppression by the β mode, grows above 300 K (Barker & Bauer) |
| acoustic velocity at k_T (100) / parabolic 2Dk_T/ħ | 0.41 | band flattening |
| σ_m: 20 bands / acoustic / parabolic | 7.3 / 6.7 / 6.8 ×10⁷ S/m | 5.1 ± 0.2 ×10⁵ S/m |
| σ_m(5 K)/σ_m(293 K), 20 bands | 0.0081 | 0.14 ± 0.08 |

Four-magnon rates of the acoustic magnon at k_T along (100). The other legs are the 12 α branches and the lowest β.
Mesh (5, 8) in `check.py`; (6, 10) in a separate run.

| T, k | umklapp | U + interbranch | boundary \|v\|/210 nm |
|---|---|---|---|
| 293 K, 0.5 k_T | 5.1×10¹⁰ s⁻¹ | 1.9×10¹¹ s⁻¹ | 6.1×10¹⁰ s⁻¹ |
| 293 K, k_T | 2.5×10¹¹ (2.1×10¹¹ at (6, 10)) | 4.3×10¹¹ (3.7×10¹¹) | 7.0×10¹⁰ |
| 293 K, 2 k_T | 1.4×10¹² | 1.6×10¹² | 4.9×10¹⁰ |
| 200 K, k_T | 4.9×10¹⁰ | 1.1×10¹¹ | 7.0×10¹⁰ |
| 30 K, k_T | 2×10³ | 2×10⁴ | 4.7×10¹⁰ |
| σ_m(293 K) with U + interbranch (Matthiessen) | | 2.5×10⁷ S/m | 5.1×10⁵ S/m measured |
| σ_m(5 K)/σ_m(293 K) with them | | 0.024 | 0.14 ± 0.08 |

**What the numbers say.**
* The spectrum matters for the magnons, less for σ_m. At k_T (293 K) the acoustic velocity is only 0.41 of the
  parabolic one. Yet σ_m of the 20 bands is within 8 % of the parabolic band. A boundary-limited film is carried by
  subthermal magnons, where the band is parabolic.
* The opposite chirality is a 20–30 % effect at room temperature. β magnons are 11 % of the magnon number at 293 K.
  They *add* to the spin conductivity: a spin accumulation drives α and β with opposite chemical potentials, so both
  carry spin the same way. They *subtract* from every thermally driven signal: the spin Seebeck coefficient loses
  22 %, the LSSE of the film 23 %, the interface pumping 28 % at 300 K and 36 % at 400 K. This is the sign and the
  trend of Barker and Bauer. Their maximum of S near 300 K needs the thermal softening of the exchange gap, which a
  fixed LSWT spectrum does not have.
* Umklapp and interbranch collisions are fast at room temperature. This is new compared with the continuum model.
  With the α optical branches as partners, they reach 4×10¹¹ s⁻¹ at k_T, six times the boundary rate. Most of it
  comes from the optical α branches near 34 meV: with only the acoustic and lowest β branch, U + interbranch is
  1.3×10¹⁰ s⁻¹. At 30 K they vanish (e^{−E_zone/k_BT}).
* Treated as resistive, they lower σ_m(293 K) threefold and raise σ_m(5 K)/σ_m(293 K) from 0.008 to 0.024. The
  film is no longer boundary limited at room temperature. The remaining gaps are 50× in σ_m(293 K) and 6× in the
  ratio.

## Known limitations

* LSWT with a temperature-independent spectrum. There is no thermal softening of the exchange gap (Barker & Bauer,
  Plant) and no Hartree–Fock renormalization, so the maximum of the pumping near 300 K is not reproduced.
* Dipolar interaction only through the Kittel gap. Cubic anisotropy and the 1–3 (number-changing) four-magnon
  processes are left out; the latter belong to the number-relaxation analysis of tutorial 71.
* Four-magnon rates are computed on coarse meshes ((5, 8), checked against (6, 10) and, for two branches, up to
  (10, 16): ±15 %), for the acoustic magnon along (100), and at three wave vectors per temperature. Partners are the
  12 α branches and the lowest β; the seven higher β branches (≥ 65 meV) are left out. In σ_m the rate enters as a
  function of energy only, the same for every branch, with a power-law extrapolation below 0.5 k_T.
* "U + interbranch" in the Matthiessen sum is an upper estimate. Normal interbranch collisions conserve crystal
  momentum. Umklapp alone is 2.5×10¹¹ s⁻¹ at k_T, about 60 % of it; σ_m with umklapp alone is not computed. There is
  no Callaway treatment on the 20 bands.
* The Gilbert damping α = 10⁻⁴ is applied to every branch, so λ_m(293 K) = 0.3 µm is far too short. The optical
  magnons relax fast through it, and the measured 9.6 µm needs a weaker number relaxation (tutorials 68, 71).
* The J values carry the uncertainties of the INS fit (J3b = 1.1 ± 0.3 meV, J5 = 0.47 ± 0.08 meV). D comes out 6 %
  above the CPBDW value, and the parabolic range is 0.10 of Γ–H, against 0.148 for Princep et al.

## Try next

* `YIGGarnet(J=SAGA_1993)`: the 1993 model. Its lowest optical mode at Γ is an α mode at 22.7 meV, and its β mode
  sits at 34.3 meV.
* `four_magnon_rate(..., bands="all")`: every branch as a partner (slow, cluster).
* `YIGMultiband(L_b=1e-3)`: a bulk crystal. Then the Gilbert damping of the optical branches limits σ_m.
