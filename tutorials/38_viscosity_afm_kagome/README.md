# 38 · Viscosity: bulk and rotational channels, the kagome magnet, the antiferromagnet

**Goal:** go beyond the shear and Hall viscosities of tutorial 36: the bulk viscosity ζ_B and the rotational
viscosity η_R from magnon–magnon collisions, the intrinsic Hall viscosity of the kagome topological magnet, and the
viscosity of a Néel antiferromagnet, whose magnons are Bogoliubov quasiparticles.

**Physics.**
* Bulk viscosity: the dilation source of a band ε = E₀ + k²/2m + β₄k⁴ is not a collision invariant, because
  of the quartic term. With λ_L = −4m²β₄ it gives ζ_B = (λ_L t)² η₀ F_ζ(z, ζ), t = k_BT/JS, from the l = 0 channel
  of the linearized Uehling–Uhlenbeck equation. λ_L = 1/16, 1/12, 1/12, 1/24 on the square, honeycomb, kagome and
  triangular lattices; Qinetic reads it from the lowest band of any model.
* Rotational viscosity: the angular harmonics of the band, cos lθ (l = 4 square, l = 6 hexagonal), give the stress an
  antisymmetric part. Then η_R = (a_l T^{l/2−1})² η₀ F_l(z, ζ). On the honeycomb lattice the DMI shifts the warping,
  c₆ = 3/2560 − (9/64)(D/J)², and η_R vanishes at |D|/J = 120^−1/2.
* The F functions are found variationally in the basis x^k e^{ilθ}. The bulk channel adds x^0/(x² + c²) with
  c = 0.25, 0.5, 1, because the bulk solution peaks at small x when soft magnons dominate (ζ ≫ 1).
* Kagome ferromagnet with nearest-neighbour DMI: Chern numbers (+1, 0, −1), Berry curvature
  Ω₁ = (2/9√3)(D/J)k² near Γ. The intrinsic Hall viscosity is η_H = −(1/36√3π)(D/J) t³ Li₃(z) (in ħ/a²).
* Antiferromagnet: the stress vertex is a para-unitary (Bogoliubov) matrix, Π_ij → T†Π_ijT, with occupations taken
  on the signed eigenvalues of ηH. Both the reduced (a_k, b†_−k) basis and the full BdG basis are supported. PT
  symmetry forbids every odd viscosity. A field B along z breaks PT and gives η_H odd in B.

**References:**
* G. Sáez and R. E. Troncoso, *Viscosity of two-dimensional magnon fluids*, in preparation (MT, SM)
* L. Zhang, J. Ren, J.-S. Wang and B. Li, PRB 87, 144101 (2013); A. Mook, J. Henk and I. Mertig, PRB 89, 134409
  (2014) (kagome magnon bands)
* R. Matsumoto, R. Shindou and S. Murakami, PRB 89, 054420 (2014) (thermal transport of Bogoliubov magnons)
* S. A. Owerre, J. Phys.: Condens. Matter 28, 386001 (2016); V. A. Zyuzin and A. A. Kovalev, PRL 117, 217203 (2016)
  (the Néel honeycomb model)

## Run

```bash
qkt check tutorials/38_viscosity_afm_kagome/input.toml        # kagome bands, Chern numbers +1, 0, -1
qkt run tutorials/38_viscosity_afm_kagome/input.toml -o results/tutorial_38    # [viscosity]
python tutorials/38_viscosity_afm_kagome/check.py results/tutorial_38        # ~3 min, writes the figure
```

## Input

`input.toml` is the kagome ferromagnet: S = 1, J = 1, κ_z = 0.02 J, D = 0.1 J (package sign `D = -0.1`; see the
header of the file). Its `[viscosity]` table makes `qkt run` write, at every temperature, the lattice RTA and
intrinsic tensors and the collisional η, ζ_B and η_R (`viscosity.json`, `viscosity.csv`, `viscosity.png`):

```toml
[viscosity]
kappa_z = 0.02                       # easy axis of the collisions (default -K)
tau = 1.0                            # RTA relaxation time
N = 600                              # k grid of the lattice tensors
channels = ["shear", "bulk", "rotation"]
zeta = [-1.0, 0.0, 0.5, 1.0, 2.0, 4.0]    # table of F(z, zeta) per channel
z = [0.0, 0.5]
```

From Python:

```python
from qinetic.engines import viscosity as V
V.band_expansion(model)                       # E0, m, lambda_T, warping harmonics, rotation sources a_l
V.collisional_viscosities(model, T, kappa_z, S)   # eta, zeta_B, eta_R (and the F's)
V.MagnonGalerkin(z, l=0).F(zeta)              # F_zeta; l = 4, 6: F_4, F_6
V.intrinsic_tensor(g, T); V.intrinsic_tensor_berry(g, T)   # any model, including Bogoliubov (AFM) bands
V.eta_H_intrinsic_kagome(T, J, S, D, z)       # the closed form
```

The antiferromagnet is built in `check.py` (`afm(B, bdg)`): honeycomb, J = 1 (antiferromagnetic), next-nearest
neighbour DMI 0.1, K = −0.02, field B.

![Bulk and rotation F functions against the SM tables; kagome intrinsic Hall viscosity against the closed form; Hall viscosity of the Néel antiferromagnet against the field](../../docs/images/tutorial_38_viscosity_afm_kagome.png)

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| F_ζ, F₄, F₆ tables (4 fugacities × 5–6 ζ) | within 0.38, 0.79, 0.59 of (rounding + 2·10⁻⁴) | SM tables |
| F_ζ(0⁺, 0); F_ζ(1.3)/F_ζ(−1.3) − 1 | 8.00001; −9·10⁻⁹ (A⁽¹⁾/A⁽⁰⁾ = 6·10⁻¹⁰, quadrature) | 8 (exact); 0 |
| ζ²F_ζ(0⁺, ζ), ζ = 4, 8, 16 | 12.67, 17.91, 23.36 | 12.7, 17.9, 23.4 |
| λ_L: square, honeycomb, kagome, triangular | 1/16, 1/12, 1/12, 1/24 (10⁻⁸) | MT |
| honeycomb c₆, D = 0, 0.05, 0.1 | 3/2560 − (9/64)D² (10⁻⁹) | SM |
| ζ_B/η, η_R/η (dilute, honeycomb D = 0; square) | t²/18; 0.0129 t⁴; 0.0119 t² | SM |
| kagome Chern numbers | +1, 0, −1 | SM |
| kagome Ω₁/[(D/J)k²], D = 0.1 | 0.1305 | 2/9√3 = 0.1283 (leading order in D) |
| kagome η_H lattice/closed form, t → 0, D = 0.02 | 1.0006 | 1 |
| kagome η_H, D = 0.1, t → 0 | 1.0167 | 1.0174, the O(D²) factor of Ω₁ |
| kagome Kubo = Berry form; η^A = −η_H | 10⁻¹⁴ | SM |
| `qkt run`: η, ζ_B, η_R, η_H | = closed forms with the band's m, λ_L, a₆ (10⁻⁶) | — |
| AFM: reduced vs full BdG basis (RTA; intrinsic η_H) | 9·10⁻¹⁴–4·10⁻¹²; 10⁻¹⁵ | identical |
| AFM, B = 0: η_H / η_H(B = 0.05) | 6·10⁻¹⁴ | 0 (PT) |
| AFM: η_H(B) + η_H(−B) | 10⁻¹⁴ | 0 (odd in B) |
| AFM: RTA η / relativistic continuum, T = 0.03, 0.06 (B = 0 and 0.05) | 1.081, 1.000 | 1 + O(T) |

New beyond the manuscript: the kagome rotation source a₆T² = t²/120. It is the same as on the honeycomb lattice at
D = 0 and changes little with D, so η_R/η ≈ 0.0129 t⁴ on the kagome lattice too (the SM leaves it "n.c.").

**Try next:** an easy-plane anisotropy (κ_z < 0: repulsive contact, ζ < 0, where F₆ is no longer even); the
triangular lattice (λ_L = 1/24, a₆T² = t²/4320); the AFM at larger fields, close to the spin flop.
