# 36 · Viscosity of 2D magnon fluids

> **Lesson 4.19** · level 4, interactions and collisions · ⏱ 60 minutes · 🧲 magnons
> **Before:** [lesson 4.18](../61_kitaev_majorana_thermal_hall) (Kitaev Majoranas) · **Next:** [lesson 4.20](../38_viscosity_afm_kagome) (viscosity beyond shear)

## 🎯 What you will learn

* what the viscosity tensor η<sub>ijkl</sub> of a 2D quasiparticle gas is, and how to split its 16 components into
  shear, bulk, rotation and the odd (Hall) parts;
* how symmetry (Neumann's principle and the Onsager–Casimir relations) decides which coefficients can be nonzero;
* how two-magnon collisions fix the shear viscosity η(T), with a maximum at k<sub>B</sub>T ≈ 1.75 Sκ<sub>z</sub>;
* the Hall viscosity η<sub>H</sub> of a topological magnet: an intrinsic (Berry curvature) part and a skew-scattering part.

**Publication:** G. Sáez and R. E. Troncoso, *Viscosity of two-dimensional magnon fluids*, in preparation (main
text "MT" and supplemental material "SM"; `qinetic.engines.viscosity` follows its conventions).

## 📐 The physics, step by step

*Textbook background:* L. D. Landau and E. M. Lifshitz, *Fluid Mechanics*, 2nd ed. (Pergamon, 1987), §15 (the
viscous stress tensor); E. M. Lifshitz and L. P. Pitaevskii, *Physical Kinetics* (Pergamon, 1981), Ch. I
(viscosity of a gas from the Boltzmann equation); Hall viscosity: J. E. Avron, R. Seiler and P. G. Zograf, Phys.
Rev. Lett. **75**, 697 (1995); J. E. Avron, J. Stat. Phys. **92**, 543 (1998); B. Bradlyn, M. Goldstein and N. Read,
Phys. Rev. B **86**, 245309 (2012). The full set of definitions is the docstring of `src/qinetic/engines/viscosity.py`.

**1. What viscosity is.** A fluid with a velocity gradient ∂<sub>k</sub>v<sub>l</sub> carries a stress

$$
\langle T_{ij}\rangle = P\,\delta_{ij} - \eta_{ijkl}\,\partial_k v_l ,\qquad
\eta_{ijkl} = \lim_{\omega\to0}\frac{i}{\omega}\big[K^R_{ij,kl}(\omega) - K^R_{ij,kl}(0)\big]
$$

(ST MT), with K<sup>R</sup> the retarded stress–stress correlator. The stress is the strain generator of the lattice,
Π<sub>ij</sub> = Σ<sub>k</sub> ψ<sup>†</sup> k<sub>j</sub> ∂<sub>k<sub>i</sub></sub>H ψ, with the Bloch phases of the true site positions.

**2. Sixteen components, six coefficients.** In the basis τ⁰ = 1 (dilation), τ¹ = σ<sub>z</sub>, τ² = σ<sub>x</sub> (the two shears) and
τ³ = iσ<sub>y</sub> (rotation), an isotropic (C₃ or C₆) tensor has six coefficients:

$$
\eta_{ijkl} = \zeta_B\delta_{ij}\delta_{kl} + \eta\,(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk} - \delta_{ij}\delta_{kl})
+ \eta_R\,\epsilon_{ij}\epsilon_{kl} + \eta_\times(\delta_{ij}\epsilon_{kl} + \epsilon_{ij}\delta_{kl})
+ \tfrac{\eta_H}{2}H_{ijkl} + \eta^A(\delta_{ij}\epsilon_{kl} - \epsilon_{ij}\delta_{kl})
$$

(ST SM, isotropic form): bulk ζ<sub>B</sub>, shear η, rotational η<sub>R</sub>, η<sup>×</sup>, and the two odd ones, the Hall viscosity
η<sub>H</sub> = η<sub>xxxy</sub> and η<sup>A</sup>. Even coefficients dissipate; odd ones do not (they need broken time reversal).

**3. Symmetry.** For unitary operations, Neumann's principle η = R<sup>⊗4</sup>η; for antiunitary ones (gT) the
Onsager–Casimir relation η<sub>ijkl</sub> = RRRR η<sub>klij</sub>. The honeycomb ferromagnet (magnetic class 6m′) allows ζ<sub>B</sub>, η, η<sub>R</sub>
and the odd η<sub>H</sub>, η<sup>A</sup>. Without spin-orbit coupling (D = 0) the spin-only operation Θ = R<sub>x</sub>(π)T, found by
`symmetry.spin_point_group`, removes every odd viscosity.

**4. Collisions set the scale.** Two magnons of the lowest band scatter with the Born amplitude
M = 2g[1 + ζ x₁·x₂], ζ = k<sub>B</sub>T/2Sκ<sub>z</sub> (x = p/√(2mk<sub>B</sub>T)): the anisotropy gives a contact term, the exchange a
Goldstone term that grows with energy, and they interfere. The linearized Uehling–Uhlenbeck equation
(E. A. Uehling and G. E. Uhlenbeck, Phys. Rev. **43**, 552 (1933)), solved in a Galerkin basis x<sup>k</sup> sin 2θ, gives

$$
\eta = \eta_0\,F_\eta(z, \zeta),\qquad \eta_0 = \frac{2\hbar^3k_BT}{mg^2} = c_L\,\frac{\hbar JS\,k_BT}{a^2\kappa_z^2}
$$

(ST MT), with z the fugacity, and m and c<sub>L</sub> = 4/9 read from the lowest band of the honeycomb model. F<sub>η</sub>(0⁺, 0) = 1
exactly; η(T) has a maximum at k<sub>B</sub>T* = 1.75 Sκ<sub>z</sub> in the dilute limit.

**5. Relaxation-time approximation on the lattice.** With a lifetime τ, the free bubble gives

$$
\eta_{ijkl} = \tau\beta\sum_n\int\frac{d^2k}{(2\pi)^2}\,n(1+n)\,\gamma^{ij}_n\gamma^{kl}_n,\qquad \gamma^{ij} = v_ip_j ,
$$

(ST MT), for any band structure; at low T it tends to Ξ<sub>η</sub> = mT²Li₂(z)/2π.

**6. Hall viscosity.** The intrinsic (collisionless, interband) part of the Kubo formula is

$$
\eta^{\rm int}_{ijkl} = -i\sum_{\mathbf k}\sum_{n\ne m}(n_n - n_m)\frac{(\Pi_{ij})_{nm}(\Pi_{kl})_{mn}}{(\varepsilon_n - \varepsilon_m)^2}
= -\sum_{\mathbf k n} n_n\,\Omega_n\,\epsilon_{ik}k_jk_l
$$

(ST SM, odd viscosity): Berry curvature weighted by k², so only the thermal magnons near Γ count. Skew scattering
(the third-order T matrix gives the collisions a handedness) adds η<sub>H</sub><sup>sk</sup> = −¼(D/JS)t³η₀[g₀ + (κ<sub>z</sub>/J)g₁], with
g₀, g₁ computed here; it is 10⁴–10⁵ times the intrinsic part.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]` | honeycomb ferromagnet, S = 1, nearest-neighbour distance 1 | the ferromagnet of lessons 1.1 and 1.4 |
| `[[interaction]]` | J = −1 (shell 1), DMI D = 0.1 (shell 2) | package signs: J<sub>ms</sub> = −J, D<sub>ms</sub> = −D (see below) |
| `[anisotropy]` | `K = -0.02`: easy axis, κ<sub>z</sub> = 0.02 J | κ<sub>z</sub> = −K |
| `[field]` | `Bz = 0.0` | the magnon gap is B + (2S − 1)κ<sub>z</sub> = 0.02 |
| `[calculation]` | T = 0.01, 0.02, 0.035, 0.05 (t = k<sub>B</sub>T/JS ≪ 1) | — |
| `[bulk]` | N = 360, heat, gradient, order 1 | `qkt run` also gives the thermal Hall effect of the same magnons |
| `[viscosity]` | `kappa_z = 0.02`, `tau = 1.0`, `N = 360`, Galerkin `n_radial = 32`, `n_angle = 48`, tables of F at ζ = −1 … 2 and z = 0, 0.5 | the angular grid converges slowest |

**Conventions.** The package writes H = Σ J S<sub>i</sub>·S<sub>j</sub> with J < 0, K(S<sup>z</sup>)² and Kane–Mele DMI signs. The manuscript
writes −J S·S, −κ<sub>z</sub>(S<sup>z</sup>)² and Haldane signs: J<sub>ms</sub> = −J, κ<sub>z</sub> = −K, D<sub>ms</sub> = −D. The lowest band has Chern number
sgn D<sub>ms</sub> = −1 here, and η<sub>H</sub> has the sign of −D<sub>ms</sub>.

## ▶️ Run it

```bash
qkt check tutorials/36_magnon_viscosity/input.toml                  # bands, Chern numbers -1, +1
qkt symmetry tutorials/36_magnon_viscosity/input.toml -o results/tutorial_36
qkt run tutorials/36_magnon_viscosity/input.toml -o results/tutorial_36     # ~1.5 min
python tutorials/36_magnon_viscosity/check.py results/tutorial_36   # ~3 min, writes the figure
```

**What `qkt check` tells you:** `chern : -1, +1` and `magnons : gap = 0.02, top of the band = 6.02`.

**What `qkt run` prints for `[viscosity]`:**

```
[viscosity] T = [0.01, 0.02, 0.035, 0.05], kappa_z = 0.02, S = 1; lattice tensors on a 360 k grid, tau = 1; collisions: shear, bulk, rotation
  T = 0.02: RTA eta = 1.73472e-05, zeta_B = 2.261e-10, eta_R = 1.461e-15; intrinsic eta_H = 1.98219e-10, eta_A = -1.98219e-10
  allowed coefficients (magnetic point group): even ['zeta_B', 'eta_1', 'eta_2', 'eta_R'], odd ['eta_A', 'eta_H']; spin point group: 3 + 2
  lowest band: E0 = 0.02, m = 0.666667, lambda_T = 0.0833333 (bulk source), rotation l = 6; eta_0/T = 1111.11
  T = 0.02: z = 0.3679, zeta = 0.5: eta = 31.8421, zeta_B = 0.000355027, eta_R = 8.20303e-10
  T = 0.035: z = 0.5647, zeta = 0.875: eta = 41.0985, zeta_B = 0.00138328, eta_R = 6.34267e-09
  T = 0.05: z = 0.6703, zeta = 1.25: eta = 38.1425, zeta_B = 0.0030754, eta_R = 2.06693e-08
```

Read it from top to bottom: the lattice RTA tensor (per τ) and the intrinsic Hall viscosity, with η<sup>A</sup> = −η<sub>H</sub>; which
coefficients symmetry allows; the lowest band (m = 2/3, λ<sub>L</sub> = 1/12, warping l = 6); then the collisional η, ζ<sub>B</sub>
and η<sub>R</sub>. The collisional η grows from T = 0.02 to 0.035 and falls at 0.05: the maximum of η(T) near
1.75 Sκ<sub>z</sub> = 0.035. Bulk and rotation are much smaller (lesson 4.20).

**What to look at in the figure:** (a) F<sub>η</sub>(z, ζ) for z → 0, 0.5 and 0.9, with the one-function bound (dotted)
and the SM table values (gray); (b) η(T) at B = 0: full collision integral, anisotropy scattering only, RTA with the
kinetic-estimate rate, and the exchange asymptote; the gray band is the manuscript's T* = 1.7–1.8 Sκ<sub>z</sub>;
(c) intrinsic Hall viscosity (lattice Kubo bubble; gray: closed form) and skew-scattering Hall viscosity. The dips
are the sign changes of g₀ + (κ<sub>z</sub>/J)g₁; the dilute formula is controlled only for z ≲ 0.5 (t ≲ 0.03).

![Magnon viscosity: F_eta(z, zeta), eta(T) and the Hall viscosity](../../docs/images/tutorial_36_magnon_viscosity.png)

## 🐍 The same from Python

```python
from qinetic import QKTGrid, symmetry
from qinetic.engines import viscosity as V
from qinetic.inputs import config as C

cfg = C.load("tutorials/36_magnon_viscosity/input.toml")
model = C.model_from_config(cfg)
g = QKTGrid(model, N=360)
eta = V.rta_tensor(g, 0.02, 1.0)                      # eta_ijkl (2,2,2,2), per unit area, tau = 1
print(V.isotropic_coefficients(eta))                  # eta 1.7347e-05, zeta_B 2.2612e-10, eta_R 1.4611e-15, odd ones ~1e-23
print(V.isotropic_coefficients(V.intrinsic_tensor(g, 0.02)))   # eta_H = 1.98e-10, eta_A = -eta_H
cfg["model"]["bdg"] = True                            # the symmetry analysis needs the classical data
A = V.allowed_components(symmetry.spin_point_group(C.model_from_config(cfg)))
print(A["even"], A["odd"])          # ['zeta_B', 'eta_1', 'eta_2', 'eta_R'] ['eta_A', 'eta_H']
print(V.shear_viscosity(0.035, 1.0, 1.0, 0.02, c_L=4/9))
# (eta, F, z, zeta) = (41.09701577011079, 1.0567804055171344, 0.5647181220077593, 0.8750000000000001)
```

`V.intrinsic_tensor_berry(g, T)` is the Berry-curvature form, `V.MagnonGalerkin(z).F(zeta)` the function F<sub>η</sub>,
`V.SkewScattering().g(zeta)` the skew functions g₀, g₁.

## 📏 Convergence and common mistakes

* **Thermal magnons sit near Γ.** At t = 0.01 the thermal wavevector is ~t<sup>1/2</sup>: the lattice integrals need
  N ≈ 360.
* **The angular Galerkin grid converges slowest** (the k = 0 function e<sup>2iθ</sup> is not smooth at x₃ = 0): `check.py`
  uses 80 angles for the dilute values.
* **The dilute (Born) result needs z ≲ 0.5** (t ≲ 0.03 here); above, Bose statistics and multiple scattering matter.
* **Signs.** Translate J, K, D to the manuscript's conventions (table above) before comparing signs of η<sub>H</sub>.

## 🧪 From the model to a material

The honeycomb ferromagnet with a second-neighbour DMI is the minimal model of CrI₃-type magnets (lesson 1.1). In
physical units η<sub>0</sub> = c<sub>L</sub>ħJSk<sub>B</sub>T/(a²κ<sub>z</sub>²): a weak anisotropy means rare collisions and a large viscosity. A magnon fluid
shows viscous (hydrodynamic) effects when momentum-conserving two-magnon collisions dominate over momentum-relaxing
ones (impurities, phonons, Gilbert damping: lesson 4.7), i.e. in clean samples at intermediate temperatures. The
Hall viscosity was first discussed for magnons by Y. Ferreiros and M. A. H. Vozmediano, Phys. Rev. B **97**, 054404
(2018), from the magnetoelastic coupling near the Dirac points; the comparison below uses the thermal weight of the
Berry curvature, which is tiny at low T because thermal magnons sit near Γ.

## 📊 Comparison with the manuscript (`check.py`)

| quantity | Qinetic | manuscript |
|---|---|---|
| free coefficients, honeycomb FM (6m′) | 3 + 2 (ζ<sub>B</sub>, η, η<sub>R</sub> \| η<sub>H</sub>, η<sup>A</sup>) | 3 + 2, η<sup>×</sup> = 0 |
| spin point group, D = 0 | 3 + 0 | Θ forbids odd η |
| counts for all 2D classes, general (symmetric) stress | as SM Table, except 6′ + T | see note 1 |
| m, c<sub>L</sub> (honeycomb band) | 2/3JS, 0.444444 | 2/3JS, 4/9 |
| F<sub>η</sub>(0⁺, 0) | 1.00001 | 1 (exact) |
| −dF<sub>η</sub>/dz at z → 0 | 0.6252 | 5/8 |
| max F<sub>η</sub>(0⁺, ζ), at ζ | 2.3003, 0.6296 | 2.300, 0.63 |
| F<sub>η</sub>(0⁺, 1), F<sub>η</sub>(0⁺, −1) | 1.67456, 0.20767 | 1.6745, 0.2077 (MT 0.21) |
| G<sub>η</sub>(0⁺) | 0.65289 | 0.6529 |
| z = 0.5: F(0), F(1), F(−1), max F, G | 0.6546, 1.0966, 0.1707, 1.2325, 0.6616 | 0.6546, 1.0965, 0.1707, 1.232, 0.6616 |
| z = 0.9: same | 0.2766, 0.3511, 0.1081, 0.3715, 0.7189 | 0.2766, 0.3511, 0.1081, 0.372, 0.7189 |
| `eta0_check.py` (one-function bound) z = 0.01, 0.05, 0.1 | 0.99382, 0.96856, 0.93651 (Galerkin, ≥) | 0.99374, 0.96846, 0.93630 |
| `interference_check.py`: F(0⁺, 0.3), F(0⁺, 0.5), max F; ζ²F at ζ = 20 | 1.7442, 2.1974, 2.3003; 0.7073 | 1.7453, 2.1991, 2.302; 0.7073 |
| k<sub>B</sub>T*/Sκ<sub>z</sub>, maximum of η(T): dilute; B = 0; B = 0.02J | 1.750; 1.821; 1.741 | 1.75 (Fig. 2d); "1.7–1.8" |
| η(B = 0.1J)/η(0) − 1 at ζ = 0.2, 0.65, 3 | +7.0 %, +74.2 %, −0.66 % | +7 %, +74 %, −0.6 % |
| RTA η<sub>xyxy</sub>/τ vs Ξ<sub>η</sub> = mT²Li₂(z)/2π (t = 0.02) | 1.73472 × 10⁻⁵ | 1.73481 × 10⁻⁵ |
| intrinsic η<sub>H</sub>: Kubo bubble / Berry form | 1 (10⁻¹⁴) | identity of the SM |
| intrinsic η<sub>H</sub>, lattice / closed form at t = 0.01, 0.02, 0.05 | 1.035, 1.073, 1.201 | → 1; "+20 % at t = 0.05" |
| η<sup>A</sup> + η<sub>H</sub> (intrinsic) | 0 | η<sup>A</sup>(0) = −η<sub>H</sub>(0) |
| skew g₀, g₁ at ζ = 0, 0.63, 1, −1 | 1.0001, 1.0000; 3.784, 1.103; 5.796, 1.029; 0.6637, 0.1983 | 1, 1; 3.784, 1.103; 5.797, 1.029; 0.664, 0.198 |
| ζ²g₀, ζ²g₁ (ζ → ∞); zeros of g₀ | 1.842, 0.435; 0.207, 0.350 | 1.84, 0.43; 0.207, 0.350 |
| η<sub>H</sub><sup>sk</sup>/η<sub>H</sub><sup>(0)</sup>, ζ = 0.65, 1, 2 (B = 0) | 7.8 × 10⁴, 8.3 × 10⁴, 1.2 × 10⁴ | 10⁴–10⁵ |
| `qkt run` [viscosity]: η, ζ<sub>B</sub>, η<sub>R</sub>, intrinsic η<sub>H</sub>, RTA η | = Python API (10⁻⁶; 10⁻¹⁰ for the lattice tensors) | — |
| thermal Berry weight C, t = 0.05, 0.12, 1 | −3.237 × 10⁻⁶, −5.441 × 10⁻⁵, −0.1274 | `ferreiros_C.py`: same |

```
magnetic point group: free even + odd                          3+2            3+2  ok   (class 6m', MT Ta...
spin point group, D = 0                                        3+0            3+0  ok   (Theta: no odd vi...
F_eta(0+, 0)                                               1.00001              1  ok   (MT (i): exact ei...
max_zeta F_eta(0+, zeta)                                   2.30026            2.3  ok   (MT (iii), SM Tab...
dilute: k_B T*/S kappa_z (max of zeta F)                      1.75           1.75  ok   (MT Fig. 2: 1.75)
k_B T*/S kappa_z at B = 0.0 J (S = 1, kappa = 0.02 J)        1.821                 ok   (MT: 1.7-1.8 S ka...
RTA: eta_xyxy / tau (t = 0.02)                         1.73472e-05    1.73481e-05  ok   (SM: Xi_eta = m T...
intrinsic eta_H / closed form, t = 0.02                     1.0728                 ok   (MT Eq. (int); SM...
```

<details><summary>Notes on the comparison</summary>

1. 6′ + T is generated by C₆ = (C₆T)·T and T, so it is the class 6 + T: 4 + 0 (2 + 0), as in the 3, 6 row of the
   same table. The SM prints 3 + 0 there. This is the only cell that differs.
2. The maximum of η(T) (η₀ ∝ T) is at ζ = 0.875, k<sub>B</sub>T* = 1.75 Sκ<sub>z</sub>, in the dilute limit. The maximum of F<sub>η</sub> alone
   is at ζ = 0.63, i.e. k<sub>B</sub>T ≈ 1.3 Sκ<sub>z</sub>. That second value is the one the SM quotes as the "maximum" in its sections
   on the physical viscosity and the honeycomb shear viscosity. At B = 0 Bose statistics moves T* to 1.82 Sκ<sub>z</sub>.
3. The intrinsic η<sub>H</sub> of the lattice exceeds the low-t closed form by 1 + 3.5t + …, the "+20 % at t = 0.05" of the
   SM. The comparison with Ferreiros and Vozmediano uses the thermal weight of the Berry curvature.
4. The Galerkin angular grid converges slowest (the k = 0 function e<sup>2iθ</sup> is not smooth at x₃ = 0). The check uses
   80 angles for the dilute values.
</details>

## ✍️ Exercises

The answers come from `qkt run` on modified copies of `input.toml` and from the Python block.

**1. Switch off the DMI.** Set D = 0 on shell 2. Which viscosities survive, and what does the spin point group say?

<details><summary>Solution</summary>

```
chern      : n/a, n/a  (increasing energy; n/a: the band touches another one somewhere on the grid)
  T = 0.02: RTA eta = 1.73475e-05, zeta_B = 2.201e-10, eta_R = 7.314e-14; intrinsic eta_H = -1.74548e-28, eta_A = 1.74548e-28
  allowed coefficients (magnetic point group): even ['zeta_B', 'eta_1', 'eta_2', 'eta_R'], odd ['eta_A', 'eta_H']; spin point group: 3 + 0
  T = 0.02: z = 0.3679, zeta = 0.5: eta = 31.8421, zeta_B = 0.000355027, eta_R = 2.05076e-08
```

The Dirac points close (Chern numbers undefined), the intrinsic Hall viscosity drops to 10⁻²⁸ (zero), and the spin
point group leaves 3 + 0 free coefficients: Θ = R<sub>x</sub>(π)T forbids every odd viscosity (Section 3). The shear
viscosity, RTA and collisional, is unchanged: it does not care about the DMI at this order. η<sub>R</sub> is larger without
D, because the DMI reduces the hexagonal warping (lesson 4.20).
</details>

**2. A magnetic field.** Set `Bz = 0.2` (gap 0.22). What happens to the gas, to η and to η<sub>H</sub> at T = 0.02?

<details><summary>Solution</summary>

```
magnons    : gap = 0.22, top of the band = 6.22 (energy units of the input)
  T = 0.02: RTA eta = 7.08809e-10, zeta_B = 8.778e-15, eta_R = 6.58e-20; intrinsic eta_H = 8.78833e-15, eta_A = -8.78833e-15
  T = 0.02: z = 1.67e-05, zeta = 0.5: eta = 48.8337, zeta_B = 0.000374731, eta_R = 1.1092e-09
```

The fugacity drops from 0.37 to 1.7 × 10⁻⁵: few magnons, a dilute Boltzmann gas. The RTA η (∝ number of carriers,
τ fixed) and the intrinsic η<sub>H</sub> drop by e<sup>−0.2/T</sup> ≈ 5 × 10⁻⁵. The collisional η, instead, grows (31.8 → 48.8): fewer
carriers but also fewer collisions, and η = η₀F<sub>η</sub> depends on the density only through F<sub>η</sub>(z, ζ), which is
largest in the dilute limit (Bose statistics at z → 1 lowers it).
</details>

**3. Where is the maximum of η(T)?** Use `V.temperature_of_maximum(J, S, κ<sub>z</sub>, c_L=4/9)` for κ<sub>z</sub> = 0.02 and 0.04.

<details><summary>Solution</summary>

```
kappa_z 0.02 T*, eta(T*) (0.036416234794727026, 41.14707870029834) T*/(S kz) 1.8208117397363512 51 s
kappa_z 0.04 T*, eta(T*) (0.07283246958945405, 20.57353935014917) T*/(S kz) 1.8208117397363512 52 s
```

k<sub>B</sub>T* = 1.82 Sκ<sub>z</sub> in both cases (the B = 0 value of the comparison table; 1.75 in the dilute limit), and η(T*) halves
when κ<sub>z</sub> doubles: η₀ ∝ T/κ<sub>z</sub>² and T* ∝ κ<sub>z</sub>, so η(T*) ∝ 1/κ<sub>z</sub>. A softer anisotropy makes a more viscous
magnon fluid.
</details>

**4. The RTA coefficients.** Read the six coefficients of the Python block at T = 0.02. Which are zero, and why?

<details><summary>Solution</summary>

```
RTA coefficients T=0.02: {'zeta_B': np.float64(2.2611794717023354e-10), 'eta': np.float64(1.7347248782547306e-05), 'eta_R': np.float64(1.4611267518159846e-15), 'eta_x': np.float64(2.3038272529308935e-23), 'eta_H': np.float64(5.358579405695082e-23), 'eta_A': np.float64(8.258881428459136e-24)}
intrinsic T=0.02: {..., 'eta_H': np.float64(1.9821902654583478e-10), 'eta_A': np.float64(-1.9821902654583478e-10)}
```

The RTA (intraband, ∝ τ) tensor is symmetric: its odd coefficients η<sub>H</sub>, η<sup>A</sup> are 10⁻²³ (zero), and η<sup>×</sup> is forbidden
by the magnetic point group. The odd part comes only from the interband (intrinsic) term: η<sub>H</sub> = 1.98 × 10⁻¹⁰ = −η<sup>A</sup>.
Among the even ones, ζ<sub>B</sub>/η ≈ 10⁻⁵ and η<sub>R</sub>/η ≈ 10⁻¹⁰: the band is nearly parabolic and isotropic at these energies.
</details>

## 🔗 What comes next

* [Lesson 4.20](../38_viscosity_afm_kagome): the bulk and rotational channels, the kagome magnet, and the Néel
  antiferromagnet.
* [Lesson 4.2](../39_magnon_interactions): the magnon–magnon interactions behind the collision amplitude.
* [Lesson 6.2](../64_spacetime_boltzmann_magnons): the full collision operator in space and time (relaxons).
