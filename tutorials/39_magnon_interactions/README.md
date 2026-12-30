# 39 · Magnon–magnon interactions: Hartree–Fock, four-magnon scattering, three-magnon decay

**Goal:** go one order beyond linear spin waves: the 1/S (quartic) renormalization of the spectrum at finite T,
the Born relaxation rate from four-magnon collisions, and the spontaneous decay of magnons in a non-collinear magnet.

**Physics** (`qinetic.engines.magnon_interactions`).
* **Hartree–Fock.** The quartic Holstein–Primakoff terms are decoupled with ⟨a†a⟩ and ⟨a†a⟩ / ⟨ab⟩ on every bond,
  self-consistently at temperature T (`hartree_fock`). Each bond is multiplied by 1 − (n − χ)/S (parallel spins) or
  1 − (n + Δ)/S (antiparallel). Square-lattice Néel AFM: Z_c = 1 + r/2S, r = 0.157947 (Oguchi), lowered at T > 0 by
  a T³ term. Cubic ferromagnet: Dyson's T^{5/2} softening of the stiffness.
* **Four magnons** (`FerromagnetQuartic`). The symmetrized quartic vertex of a Bravais ferromagnet reduces to
  Dyson's −(D/2S) k₁·k₂ at long wavelength. The occupation relaxation rate 1/τ_k is the golden-rule integral, done
  with the linear triangle method for the energy δ function.
* **Three magnons** (`TriangularAFM`). In the 120° state the cubic term survives. A magnon decays into two where
  ε_k > min_q(ε_q + ε_{k−q}): 65 % of the zone at S = 1/2. The decay vertex is built from the Bogoliubov
  transformation and equals CZ's Eq. (22). Γ_k (T = 0, on shell, order 1/S) is their Eq. (55).
* **Antiferromagnets** (continued in tutorial 47). The same engine builds the quartic and cubic vertices of
  collinear Bogoliubov magnets (Heisenberg, out-of-plane DMI, single-ion anisotropy, field) and gives the four-magnon
  Born rate of every band: `relaxation_rate(k, band, T, processes=("2-2", "1-3", "3-1"), method="triangle")`, or
  `method="shell"` (on-shell quadrature, `engines.afm_born_shell`). Tutorial 47 compares it with the sigma model and
  the Harris et al. (1971) limits and uses it as a lifetime channel.

**References:**
* T. Oguchi, Phys. Rev. **117**, 117 (1960); J. Igarashi, PRB **46**, 10763 (1992) (Z_c = 1.158 at S = 1/2)
* F. J. Dyson, Phys. Rev. **102**, 1217 and 1230 (1956); F. Keffer, *Handbuch der Physik* XVIII/2 (1966)
* A. L. Chernyshev and M. E. Zhitomirsky, PRB **79**, 144416 (2009) [CZ]; RMP **85**, 219 (2013)
* G. Lehmann and M. Taut, phys. stat. sol. (b) **54**, 469 (1972) (linear triangle/tetrahedron method)

## Run

```bash
qkt check tutorials/39_magnon_interactions/input.toml        # the square-lattice AFM at the LSWT level
python tutorials/39_magnon_interactions/check.py             # full mode: about 10 min (12 cores), writes the figure
QKT_QUICK=1 python tutorials/39_magnon_interactions/check.py # quick mode (coarse meshes, ~10 s): regression only
```

The test suite runs the quick mode and compares it with `golden_quick.json`; the full mode compares with the papers.

## Input

`input.toml` holds the square-lattice Néel AFM (S = 1/2, J = 1) of tutorial 11. `check.py` takes S and J from it.
Temperatures and meshes are set in `check.py` for now. The same in Python:

```python
from qinetic.engines import magnon_interactions as MI
hf = MI.hartree_fock(MI.square_afm(S=0.5, J=1.0), T=0.1, N=256)  # hf.factors, hf.spectrum(k), hf.energy
fm = MI.FerromagnetQuartic.square(S=1, J=1, h=0.002)
fm.relaxation_rate(k, T, q_patch, kp_patch)                       # 1/tau_k, Born, patches: MI.Patch.square
tr = MI.TriangularAFM(S=0.5, J=1.0)
tr.decay_rate(k, n=1200)                                          # Gamma_k, whole zone
tr.decay_rate(k, tr.small_k_patches(k))                           # small k: products near +-Q
k, eps, E2 = tr.decay_map(120)                                    # decay region: E2 < eps
```

![Magnon-magnon interactions](../../docs/images/tutorial_39_magnon_interactions.png)

(a) Hartree–Fock softening: cubic FM 1 − D(T)/D(0) with Dyson's T^{5/2} law (gray) and the T^{7/2} correction
(dotted); square AFM Z_c(0) − Z_c(T) with its T³ law. (b) Four-magnon rate of the square-lattice FM against
ε_k/k_BT (gap h = 0.2 k_BT): continuum Born integral (line), lattice (circles), and the ε_k ≫ T closed form
(dashed). (c) Γ_k of the triangular AFM along Γ–K and M–Γ, against CZ's Fig. 7 (gray). (d) The decay region.

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| square AFM, Z_c (T = 0) | 1.157947 | 1 + r/2S = 1.157947 (Oguchi) |
| square AFM, S − ⟨S^z⟩ (LSWT, Richardson) | 0.196602 | 0.196602 (Hamer et al.) |
| square AFM, Z_c(0.05J) − Z_c(0) | −3.091·10⁻⁵ | −3.080·10⁻⁵ (T³ law) |
| cubic FM, 1 − D(T)/D(0) at T = 0.05, 0.1 JS | 4.2652·10⁻⁶, 2.4464·10⁻⁵ | 4.2638·10⁻⁶, 2.4432·10⁻⁵ (Dyson + T^{7/2}) |
| FM four-magnon rate, lattice / continuum, ε_k/T = 0.45, 1.2, 4.2 | 0.9988, 0.9969, 0.9971 | 1 |
| FM four-magnon rate, continuum / closed form, ε_k/T → ∞ | 1.0001 | 1 |
| triangular LSWT c₀, c₁, c₂, δS | 1.57473, −0.104254, 0.344446, 0.261303 | CZ App. A, same digits |
| cubic vertex \|M\|² vs (27/2)J²S Γ̃₁² | 10⁻¹³ | CZ Eq. (22) |
| Γ_k on Γ–K, Γ > 0.01 J: median / max deviation | 0.4 % / 2.5 % | CZ Fig. 7 |
| Γ_k on M–Γ, Γ > 0.01 J: median / max deviation | 0.5 % / 2.8 % | CZ Fig. 7 |
| Γ_k near Γ (Fig. 5 dots, k_x ≤ 0.26π): max deviation | 4.4 % | CZ Fig. 5 |
| Γ_k/k² as k → 0 | 0.0862 J (constant to 0.03 %) | Γ ∝ k² (CZ) |

**Notes.**
1. The closed forms of the four-magnon rows and the finite-T rows are derived in the docstring of `check.py`. In 2D
   the energy shell of the outgoing pair has the same measure π/2D for every incoming pair, so with Dyson's vertex the
   Born rate is a 3D integral. For ε_k ≫ T it becomes 1/τ_k = k²T² Li₂(e^{−h/T}) / 16πS²D. The approach is
   1 + 0.69/x (x = k√(D/T)), extrapolated in 1/x.
2. Remaining deviations come from O(T) lattice corrections (four magnons) and O(T²) and O(T^{9/2}) terms (rows 3–4).
   The tolerances in `check.py` state them.
3. The CZ curves were read from the vector EPS files of the arXiv source (`cz2009_digitized.csv`, page coordinates
   to 10⁻⁴; the header gives the axis mapping). The Γ–K peak (logarithmic singularity at k_x = 0.608π, 0.39 J) and the
   continuum edges are skipped within ±0.02.
4. CZ's Eq. (63) reads Γ_k ≈ 0.789 J k². Their Fig. 5 draws this asymptote as "0.8 k²" against k/π, which in
   lattice units is 0.080 J k². The dots of that figure agree with Qinetic within 4 %. Qinetic's k → 0 limit,
   0.0862 J k², is 8 % above 0.080; the difference sits in the asymptotic coefficient, not in the computed rates.
5. The vertex near a Goldstone mode diverges as q^{−1/2}. Mesh points exactly on 0 or ±Q are left out (a set of
   measure zero). Γ_k close to K (|k − Q| ≲ 0.1) is not resolved by the whole-zone mesh, so it is not compared.
6. `FerromagnetQuartic` covers Bravais ferromagnets with Heisenberg exchange; anisotropy, DMI and several sites are
   handled by the collinear Bogoliubov engine of the antiferromagnets (above, tutorial 47).

## Try next

* `MI.hartree_fock(MI.square_afm(S=1), T)`: Z_c(T) for larger spins.
* Feed 1/τ_k from `fm.relaxation_rate` into a transport run as a k-resolved relaxation time.
* `tr.decay_rate(k, n=2400)` along K–M: the decays switch off where the single-magnon branch leaves the continuum.

## Known limitations

* **Order 1/S only.** Hartree–Fock and the Born rates are the first order in 1/S; no self-consistent damping
  (no Γ inside the decay rate, no off-shell broadening). Near the decay threshold and the Γ–K log peak this is where
  CZ's 1/S theory itself becomes inaccurate.
* **Three-magnon decay** is coded for the triangular 120° state only; other non-collinear states have LSWT
  (`spiral.build_spiral_model`, tutorial 40) but no cubic vertex yet.
* **Γ_k near K** (|k − Q| ≲ 0.1) is not resolved by the whole-zone mesh.
* **The k → 0 coefficient** 0.0862 J k² is 8 % above the 0.080 J k² of CZ's Fig. 5 asymptote (note 4): the
  computed rates agree with their dots within 4 %; the difference is in the asymptotic constant.
* **Temperatures and meshes** are set in `check.py`, not in `input.toml`.
