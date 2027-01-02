# 38 · Viscosity: bulk and rotational channels, the kagome magnet, the antiferromagnet

> **Lesson 4.20** · level 4, interactions and collisions · ⏱ 60 minutes · 🧲 magnons
> **Before:** [lesson 4.19](../36_magnon_viscosity) (viscosity of 2D magnon fluids) · **Next:** [lesson 4.21](../23_spin_resolved_polarization) (spin-resolved polarization)

## 🎯 What you will learn

* why a magnon gas has a bulk viscosity ζ<sub>B</sub> at all (a parabolic band has none), and where it comes from;
* the rotational viscosity η<sub>R</sub>: an antisymmetric stress driven by the lattice warping of the band;
* that Qinetic reads both sources (λ<sub>L</sub>, a<sub>l</sub>) from the lowest band of any ferromagnetic model;
* the intrinsic Hall viscosity of the kagome topological magnet against its closed form;
* the viscosity of a Néel antiferromagnet, whose magnons are Bogoliubov quasiparticles: η<sub>H</sub> = 0 by PT, odd in a field.

**Publication:** G. Sáez and R. E. Troncoso, *Viscosity of two-dimensional magnon fluids*, in preparation (MT, SM);
kagome bands: A. Mook, J. Henk and I. Mertig, Phys. Rev. B **89**, 134409 (2014); Bogoliubov transport:
R. Matsumoto, R. Shindou and S. Murakami, Phys. Rev. B **89**, 054420 (2014).

## 📐 The physics, step by step

*Textbook background:* as in lesson 4.19 (Landau and Lifshitz, *Fluid Mechanics*, §15; Lifshitz and Pitaevskii,
*Physical Kinetics*, Ch. I); Bogoliubov (para-unitary) diagonalization: J. H. P. Colpa, Physica A **93**, 327 (1978).
Definitions and conventions: the docstring of `src/qinetic/engines/viscosity.py`.

**1. Why a bulk viscosity needs a non-parabolic band.** Under a uniform dilation a gas with ε = k²/2m stays in
equilibrium: the dilation source is a collision invariant and ζ<sub>B</sub> = 0 (as for a monatomic classical gas). The
magnon band is ε = E₀ + k²/2m + β₄k⁴ + …; the quartic term breaks this scale invariance. With λ<sub>L</sub> = −4m²β₄ and
t = k<sub>B</sub>T/JS (ST MT):

$$
\zeta_B = (\lambda_L t)^2\,\eta_0\,F_\zeta(z, \zeta),
$$

from the l = 0 channel of the linearized Uehling–Uhlenbeck equation. λ<sub>L</sub> = 1/16, 1/12, 1/12, 1/24 on the square,
honeycomb, kagome and triangular lattices; Qinetic reads it from the lowest band of any model (`V.band_expansion`).

**2. Rotational viscosity.** The angular harmonics of the band, cos lθ (l = 4 on the square lattice, l = 6 on hexagonal
ones), make the stress antisymmetric, and

$$
\eta_R = \big(a_l\,T^{l/2-1}\big)^2\,\eta_0\,F_l(z, \zeta)
$$

(ST MT). On the honeycomb lattice the DMI shifts the warping, c₆ = 3/2560 − (9/64)(D/J)² (ST SM), so η<sub>R</sub>
vanishes at |D|/J = 120<sup>−1/2</sup> = 0.0913.

**3. Solving the channels.** The F functions are found variationally in the basis x<sup>k</sup>e<sup>ilθ</sup>. The bulk channel adds
x⁰/(x² + c²) with c = 0.25, 0.5, 1, because the bulk solution peaks at small x when soft magnons dominate (ζ ≫ 1).

**4. The kagome magnet.** The kagome ferromagnet with nearest-neighbour DMI has three bands with Chern numbers
(+1, 0, −1) (Mook, Henk and Mertig 2014) and a Berry curvature Ω₁ = (2/9√3)(D/J)k² near Γ (ST SM). Inserting it in
the Berry form of lesson 4.19 gives the intrinsic Hall viscosity in closed form (ST MT):

$$
\eta_H = -\frac{1}{36\sqrt3\,\pi}\,\frac{D}{J}\,t^3\,\mathrm{Li}_3(z)\qquad(\text{units } \hbar/a^2) .
$$

**5. The antiferromagnet.** In a Néel state the magnons are Bogoliubov quasiparticles. The stress vertex is
transformed with the para-unitary matrix T (Colpa 1978), Π<sub>ij</sub> → T<sup>†</sup>Π<sub>ij</sub>T, with occupations on the signed
eigenvalues of ηH (Matsumoto, Shindou and Murakami 2014). Both the reduced (a<sub>k</sub>, b<sup>†</sup><sub>−k</sub>) basis and the full BdG
basis are supported and must agree. PT symmetry (time reversal times inversion, which swaps the sublattices) forbids
every odd viscosity; a field B along z breaks PT and gives η<sub>H</sub> odd in B.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[lattice]` | `type = "kagome"`: a1 = (2, 0), a2 = (1, √3), nearest-neighbour distance 1; spins along +z | three sites per cell |
| `[[interaction]]` | J = −1 (shell 1); DMI `D = -0.1` on shell 1 | package sign: D<sub>ms</sub> = −D = +0.1 J |
| `[anisotropy]` | `K = -0.02`: κ<sub>z</sub> = 0.02 J, gap (2S − 1)κ<sub>z</sub> = 0.02 | — |
| `[calculation]` | T = 0.005, 0.01, 0.02, 0.035 | t ≪ 1 |
| `[viscosity]` | `kappa_z = 0.02`, `tau = 1.0`, `N = 600`, `channels = ["shear", "bulk", "rotation"]`, Galerkin 32 × 48, F tables at ζ = −1 … 4 and z = 0, 0.5 | thermal magnons sit at ka ~ t<sup>1/2</sup>: N = 600 |

The antiferromagnet is built in `check.py` (`afm(B, bdg)`): honeycomb, J = 1 (antiferromagnetic), next-nearest
neighbour DMI 0.1, K = −0.02, field B.

## ▶️ Run it

```bash
qkt check tutorials/38_viscosity_afm_kagome/input.toml        # kagome bands, Chern numbers +1, 0, -1
qkt run tutorials/38_viscosity_afm_kagome/input.toml -o results/tutorial_38    # ~1 min
python tutorials/38_viscosity_afm_kagome/check.py results/tutorial_38        # ~2 min, writes the figure
```

**What `qkt check` tells you:** `chern : +1, +0, -1` and `magnons : gap = 0.02, top of the band = 6.36641`.

**What `qkt run` prints for `[viscosity]`:**

```
  T = 0.02: RTA eta = 1.30106e-05, zeta_B = 1.698e-10, eta_R = 5.49e-14; intrinsic eta_H = -1.68967e-09, eta_A = 1.68967e-09
  allowed coefficients (magnetic point group): even ['zeta_B', 'eta_1', 'eta_2', 'eta_R'], odd ['eta_A', 'eta_H']; spin point group: 3 + 2
  lowest band: E0 = 0.02, m = 0.5, lambda_T = 0.0844482 (bulk source), rotation l = 6; eta_0/T = 1875
  T = 0.005: z = 0.01832, zeta = 0.125: eta = 11.8438, zeta_B = 1.30247e-05, eta_R = 7.25871e-11
  T = 0.02: z = 0.3679, zeta = 0.5: eta = 53.7335, zeta_B = 0.000615246, eta_R = 3.46065e-08
  T = 0.035: z = 0.5647, zeta = 0.875: eta = 69.3537, zeta_B = 0.00239716, eta_R = 2.67582e-07
```

λ<sub>L</sub> = 0.0844 is the kagome value 1/12 plus an O(D²) correction; the rotation source is l = 6. At T = 0.02 the
bulk viscosity is 10⁻⁵ of the shear one and the rotational one 10⁻⁹: ζ<sub>B</sub>/η ∝ t², η<sub>R</sub>/η ∝ t⁴.

**What to look at in the figure:** the bulk and rotation F functions against the SM tables; the kagome intrinsic
Hall viscosity against the closed form; the Hall viscosity of the Néel antiferromagnet against the field.

![Bulk and rotation F functions against the SM tables; kagome intrinsic Hall viscosity against the closed form; Hall viscosity of the Néel antiferromagnet against the field](../../docs/images/tutorial_38_viscosity_afm_kagome.png)

## 🐍 The same from Python

```python
from qinetic.engines import viscosity as V
from qinetic.inputs import config as C

kag = C.model_from_config(C.load("tutorials/38_viscosity_afm_kagome/input.toml"))
ex = V.band_expansion(kag)                          # E0, m, lambda_T, warping harmonics, rotation sources a_l
print(ex["m"], ex["lambda_T"], ex["rotation_l"])    # 0.4999999999999003 0.08444816056050161 6
print(V.collisional_viscosities(kag, 0.02, 0.02, 1.0))   # eta, zeta_B, eta_R (and the F's) at T = 0.02
```

`V.MagnonGalerkin(z, l=0).F(zeta)` is F<sub>ζ</sub> (l = 4, 6: F₄, F₆); `V.intrinsic_tensor(g, T)` and
`V.intrinsic_tensor_berry(g, T)` work for any model, Bogoliubov bands included; `V.eta_H_intrinsic_kagome(T, J, S, D, z)`
is the closed form.

## 📏 Convergence and common mistakes

* **Bulk channel at large ζ.** Without the x⁰/(x² + c²) functions the bulk F<sub>ζ</sub> converges very slowly when soft
  magnons dominate.
* **Lattice grid.** The sources are tiny (t², t⁴): N = 600 for the lattice tensors.
* **Two AFM bases must agree.** If the reduced and the full BdG bases disagree, the para-unitary normalization is
  wrong; `check.py` tests 10⁻¹² agreement.
* **Sign of D.** `D = -0.1` in the input is D<sub>ms</sub> = +0.1; η<sub>H</sub> has the sign of −D<sub>ms</sub>.

## 🧪 From the model to a material

Kagome ferromagnets with a DMI are the classic topological magnon systems (Mook, Henk and Mertig 2014; lattice in lesson 1.2); the Néel
honeycomb antiferromagnet is the model of MnPS₃-type magnets (lesson 4.24). In a PT-symmetric antiferromagnet no
Hall viscosity can appear, whatever the DMI; a field along the order breaks PT and turns it on, odd in B. This is a
clean symmetry test: a Hall viscosity signal that does not reverse with B is not intrinsic.

## 📊 Comparison with the manuscript (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| F<sub>ζ</sub>, F₄, F₆ tables (4 fugacities × 5–6 ζ) | within 0.38, 0.79, 0.59 of (rounding + 2 × 10⁻⁴) | SM tables |
| F<sub>ζ</sub>(0⁺, 0); F<sub>ζ</sub>(1.3)/F<sub>ζ</sub>(−1.3) − 1 | 8.00001; −9 × 10⁻⁹ (A⁽¹⁾/A⁽⁰⁾ = 6 × 10⁻¹⁰, quadrature) | 8 (exact); 0 |
| ζ²F<sub>ζ</sub>(0⁺, ζ), ζ = 4, 8, 16 | 12.669, 17.9088, 23.3639 | 12.7, 17.9, 23.4 |
| F₄(0⁺, 0), F₆(0⁺, 0) | 6.85714, 185.806 | 6.857, 185.79 |
| λ<sub>L</sub>: square, honeycomb, kagome, triangular | 1/16, 1/12, 1/12, 1/24 (10⁻⁸) | MT |
| c<sub>L</sub>: kagome, triangular | 0.75, 2 | MT |
| honeycomb c₆, D = 0, 0.05, 0.1 | 3/2560 − (9/64)D² (10⁻⁹) | SM |
| honeycomb η<sub>R</sub> at \|D\|/J = 120<sup>−1/2</sup> | 1.4 × 10⁻¹⁰ | 0 |
| ζ<sub>B</sub>/η, η<sub>R</sub>/η (dilute, honeycomb D = 0; square) | t²/18 (0.0555537 t²); 0.0129028 t⁴; 0.0119043 t² | t²/18; 0.0129 t⁴; 0.0119 t² (SM) |
| kagome Chern numbers | +1, 0, −1 | SM |
| kagome Ω₁/[(D/J)k²], D = 0.1 | 0.130535 | 2/9√3 = 0.1283 (leading order in D) |
| kagome η<sub>H</sub> lattice/closed form, t = 0.005, 0.01, 0.02 | 1.0297, 1.0427, 1.0691 | 1 + O(t, D²) |
| kagome η<sub>H</sub>, t → 0: D = 0.02; D = 0.1 | 1.0006; 1.01665 | 1; 1.01742 (the O(D²) factor of Ω₁) |
| kagome Kubo = Berry form; η<sup>A</sup> = −η<sub>H</sub> | 1; 0 | SM |
| `qkt run`: η, ζ<sub>B</sub>, η<sub>R</sub>, η<sub>H</sub> at four T | = closed forms with the band's m, λ<sub>L</sub>, a₆ | — |
| AFM, B = 0 / B = 0.05: odd coefficients allowed | none / η<sup>A</sup>, η<sub>H</sub> | PT / PT broken |
| AFM: reduced vs full BdG basis (RTA; intrinsic η<sub>H</sub>) | 9 × 10⁻¹⁴–4 × 10⁻¹²; ratio 1 | identical |
| AFM, B = 0: η<sub>H</sub>/η<sub>H</sub>(B = 0.05) | 6 × 10⁻¹⁴ | 0 (PT) |
| AFM: η<sub>H</sub>(B) + η<sub>H</sub>(−B) | 5 × 10⁻¹⁴ | 0 (odd in B) |
| AFM gap, B = 0 and 0.05 | 0.346987, 0.296987 | √(A² − 9J²S²) − B |
| AFM: RTA η / relativistic continuum, T = 0.03, 0.06 (B = 0 and 0.05) | 1.081, 1.000 | 1 + O(T) |

```
F_zeta(0+, 0)                                                              8.00001             8  ok   (SM: exact, Maxwellian [x^4]_perp)
lambda_L, kagome (bulk source lambda_L t)                                0.0833333     0.0833333  ok   (MT Eq. (zetaB))
honeycomb: eta_R = 0 at |D|/J = 120^-1/2                               1.35139e-10             0  ok   (MT: warpings cancel)
Chern numbers (lowest band first)                                       [1, 0, -1]    [1, 0, -1]  ok   (SM: (+1, 0, -1) for D_ms > 0)
eta_H lattice / closed form, t -> 0, D = 0.02 J                             1.0006             1  ok   (MT closed form, exact as t, D -> 0)
AFM B = 0: eta_H / eta_H(B = 0.05)                                     5.98064e-14             0  ok   (PT)
AFM: eta_H(B) + eta_H(-B)                                              4.59801e-14             0  ok   (odd in B)
```

New beyond the manuscript: the kagome rotation source a₆T² = t²/120 (the `check.py` header prints
`kagome a_6 T^2 = 0.00833333 t^2 (= 1/120.00)`). It is the same as on the honeycomb lattice at D = 0 and changes
little with D, so η<sub>R</sub>/η ≈ 0.0129 t⁴ on the kagome lattice too (the SM leaves it "n.c."). Triangular:
a₆T² = t²/4320.

## ✍️ Exercises

The answers come from `qkt check` on modified copies of `input.toml` and from `V.band_expansion` (py: the Python
block, extended to the honeycomb model of lesson 4.19 with several D).

**1. The kagome magnet without DMI.** Set D = 0. What does `qkt check` say about the Chern numbers, and what happens
to the intrinsic Hall viscosity?

<details><summary>Solution</summary>

```
chern      : n/a, n/a, n/a  (increasing energy; n/a: the band touches another one somewhere on the grid)
magnons    : gap = 0.02, top of the band = 6.02 (energy units of the input)
```

Without DMI the flat kagome band touches the middle band and the Dirac points are not gapped: no Chern numbers, and
η<sub>H</sub> vanishes (the closed form is linear in D/J). The top of the band drops from 6.366 to 6.02.
</details>

**2. Reverse the DMI.** Set `D = +0.1` (D<sub>ms</sub> = −0.1). Predict the Chern numbers and the sign of η<sub>H</sub>.

<details><summary>Solution</summary>

```
chern      : -1, +0, +1  (increasing energy)
magnons    : gap = 0.02, top of the band = 6.36641 (energy units of the input)
```

The Chern numbers reverse (they follow sgn D<sub>ms</sub>), the bands do not change, and η<sub>H</sub> = −(D/J)t³Li₃(z)/(36√3π) changes
sign with D: the Hall viscosity is odd in the DMI, like the thermal Hall effect.
</details>

**3. The lowest band of the kagome magnet.** What does `V.band_expansion` return for the mass, the bulk source and the
warping harmonics?

<details><summary>Solution</summary>

```
kagome: {'E0': 0.019999999999998123, 'm': np.float64(0.4999999999999003), 'lambda_T': np.float64(0.08444816056050161), 'rotation_l': 6} a_l {4: np.float64(3.755723825914362e-12), 6: np.float64(0.008333332980041344)}
```

m = ½ (the kagome band bottom is ε = E₀ + k²/2m with a nearest-neighbour distance 1), λ<sub>L</sub> = 0.0844, i.e. 1/12 plus an
O(D²) correction, and only the l = 6 harmonic: a₄ = 4 × 10⁻¹² is zero by the sixfold symmetry, a₆ = 0.0083333 = 1/120
(the rotation source a₆T² = t²/120 quoted above).
</details>

**4. Where the rotational viscosity vanishes.** On the honeycomb ferromagnet of lesson 4.19, compute the warping for
D = 0, 0.05, 0.0913 and 0.1.

<details><summary>Solution</summary>

```
honeycomb D 0.0 beta_6 0.0011718749825989736 a_6 0.008333333209590156 lambda_T 0.08333333334599052 m 0.6666666666665988
honeycomb D 0.05 beta_6 0.0008203124957093952 a_6 0.0058333333028214324 lambda_T 0.08333333333760279 m 0.6666666666666311
honeycomb D 0.0913 beta_6 3.3140589105435786e-07 a_6 2.3566641141635793e-06 lambda_T 0.08333333334869797 m 0.6666666666665966
honeycomb D 0.1 beta_6 0.0002343750042671611 a_6 0.001666666697010357 lambda_T 0.08333333334842802 m 0.6666666666665911
closed form zero at D = 0.09128709291752768
```

|β₆| follows |3/2560 − (9/64)D²|: 0.0011719 = 3/2560 at D = 0, 0.0008203 at D = 0.05, almost zero at D = 0.0913 and
0.000234 on the other side (`harmonics[6]` holds the amplitude β₆ and a phase θ₆; the sign change sits in the phase). The warping, and with it η<sub>R</sub> ∝ a₆², vanishes at
|D|/J = 120<sup>−1/2</sup> = 0.0913, while m and λ<sub>L</sub> do not change: the bulk and the rotational channels are independent.
</details>

## 🔗 What comes next

* [Lesson 4.21](../23_spin_resolved_polarization): back to electrons: polarization as a Berry phase.
* [Lesson 4.9](../37_afm_collisions): the collisions of Bogoliubov magnons with phonons and electrons.
* [Lesson 6.5](../67_full_coherence_collisions): collision operators with interband coherences.
