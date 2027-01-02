# 61 · Kitaev Majoranas and the half-quantized thermal Hall effect

> **Lesson 4.18** · level 4, interactions and collisions · ⏱ 45 minutes · 🌀 spin liquid (Majoranas)
> **Before:** [lesson 4.17](../30_majorana_nanowire_josephson) (Majorana nanowire) · **Next:** [lesson 4.19](../36_magnon_viscosity) (viscosity of magnon fluids)

## 🎯 What you will learn

* how Kitaev's honeycomb spin model becomes free Majorana fermions in the flux-free sector;
* why a magnetic field (the three-spin term κ) opens a Majorana gap 6√3κ with a Chern number ν = ±1;
* why the thermal Hall plateau is **half** that of a quantum Hall edge: κ<sub>xy</sub>/T = ½(π/6)k<sub>B</sub>²/ħ per layer;
* how far the plateau survives in temperature, and how the number compares with α-RuCl₃;
* what the free-Majorana picture leaves out (visons, phonons).

**Publications:** A. Kitaev, Ann. Phys. **321**, 2 (2006) (model, Majorana spectrum, κ ∝ h³, ν = ±1, c = ½);
J. Nasu, J. Yoshitake and Y. Motome, Phys. Rev. Lett. **119**, 127204 (2017) (finite T with fluxes); Y. Kasahara
*et al.*, Nature **559**, 227 (2018) (half-integer plateau in α-RuCl₃).

## 📐 The physics, step by step

*Textbook background:* the Kitaev model and its Majorana solution are in Kitaev (2006), Secs. 4, 5 and 9, which
this lesson follows (see also the docstring of `src/qinetic/models/kitaev_honeycomb.py`); Berry curvature and
thermal Hall transport of free quasiparticles: D. Xiao, M.-C. Chang and Q. Niu, Rev. Mod. Phys. **82**, 1959 (2010).

**1. The spin model.** Spins ½ on a honeycomb lattice, with Ising couplings that depend on the bond direction
(x, y or z bonds), plus a three-spin term that a field generates at third order:

$$
H = -\sum_{\langle jk\rangle_\alpha} J_\alpha\,\sigma^\alpha_j\sigma^\alpha_k \;-\; \kappa\sum_{\langle\langle jkl\rangle\rangle}\sigma^x_j\sigma^y_k\sigma^z_l ,
\qquad \kappa \sim \frac{h_xh_yh_z}{\Delta_v^2}
$$

(Kitaev 2006, Secs. 4 and 9; Δ<sub>v</sub> the flux gap).

**2. Four Majoranas per spin.** Write σ<sup>α</sup> = i b<sup>α</sup> c. The bond operators u<sub>jk</sub> = i b<sub>j</sub><sup>α</sup> b<sub>k</sub><sup>α</sup> commute with H: they are
static. In the ground-state (flux-free) sector one may take u<sub>jk</sub> = +1 for j in A, k in B, and the matter Majoranas c
are free fermions (Kitaev, Sec. 4):

$$
H = \frac12\sum_{\mathbf k}\Psi^\dagger_{\mathbf k}h(\mathbf k)\Psi_{\mathbf k},\qquad
h(\mathbf k) = \begin{pmatrix}\Delta(\mathbf k) & i f(\mathbf k)\\ -i f^*(\mathbf k) & -\Delta(\mathbf k)\end{pmatrix},
$$

$$
f(\mathbf k) = 2\big(J_z + J_x e^{i\mathbf k\cdot\mathbf a_x} + J_y e^{i\mathbf k\cdot\mathbf a_y}\big),\qquad
\Delta(\mathbf k) = 4\kappa\big[\sin\mathbf k\cdot\mathbf a_1 - \sin\mathbf k\cdot\mathbf a_2 + \sin\mathbf k\cdot(\mathbf a_2 - \mathbf a_1)\big] .
$$

**3. The gap and the Chern number.** The spectrum is ±ε(k), ε = √(|f|² + Δ²). For κ = 0 and isotropic J it is
gapless at K and K′ (the Dirac cones of graphene). κ acts as a Haldane mass: it opens

$$
\Delta_{\rm Maj} = |\Delta(K)| = 6\sqrt3\,|\kappa|
$$

and the lower band gets a Chern number ν = ±1 (Kitaev, Sec. 9: ν = sgn κ). For anisotropic couplings with
|J<sub>z</sub>| > |J<sub>x</sub>| + |J<sub>y</sub>| the Dirac points annihilate before κ acts: the gapped "A phase", with ν = 0.

**4. Half a fermion, half a quantum.** A Majorana is half a complex fermion: in the doubled description each mode
appears twice, so the model carries the species weight ½ (as a BdG superconductor, lesson 4.16). The free-fermion
thermal Hall conductivity (L. Smrčka and P. Středa, J. Phys. C **10**, 2153 (1977); T. Qin, Q. Niu and J. Shi, Phys.
Rev. Lett. **107**, 236601 (2011)) then has the low-T plateau

$$
\frac{\kappa_{xy}}{T} = \frac{\nu}{2}\,\frac{\pi}{6}\,\frac{k_B^2}{\hbar}\quad\text{per layer},
$$

the chiral central charge c = ν/2 (Kitaev, Sec. 9): one chiral Majorana edge mode. For a stack of layers at distance
d the bulk value is (κ<sub>xy</sub>/T)k<sub>B</sub>²/(ħd).

**5. Finite temperature.** Thermal excitations across the gap reduce κ<sub>xy</sub>/T: it is 5 % below the plateau at T ≈ 0.24–0.29 × the gap
(`check.py`). Thermally excited fluxes (visons) are not in this model: in the units of Nasu *et al.* (2017) they
proliferate above T* ≈ 0.012 J and wash out the plateau. That needs Monte Carlo over flux configurations.

## 🧾 The input, line by line (`input.toml`)

| key of `[kitaev]` | what it says | watch out |
|---|---|---|
| `J = 1.0` | isotropic Kitaev coupling, the energy unit (k<sub>B</sub> = ħ = 1) | `KH.kitaev_majorana_model(J=(Jx, Jy, Jz))` takes three values |
| `kappas = [0.02, 0.05, 0.1]` | three values of the three-spin term | the smallest gap is 6√3 × 0.02 = 0.21 J |
| `N = 96` | k grid of the response sums and of the Chern sums | small κ needs a finer grid (sharp curvature at K) |
| `temperatures = [...]` | 0.003 … 3 J: the κ<sub>xy</sub>(T)/T curves | — |
| `T_plateau = 0.003` | well below the smallest gap | — |

There is no `qkt run` table: `check.py` builds the model with `qinetic.models.kitaev_honeycomb` and computes
everything in Python.

## ▶️ Run it

```bash
python tutorials/61_kitaev_majorana_thermal_hall/check.py results/tutorial_61     # ~30 s
```

**What `check.py` prints** (main rows):

```
kappa = 0.02: gap 0.2078 J, plateau lost by 5 % at T ~ 0.05 J (T / gap = 0.24)
kappa = 0.05: gap 0.5196 J, plateau lost by 5 % at T ~ 0.15 J (T / gap = 0.29)
kappa = 0.1: gap 1.0392 J, plateau lost by 5 % at T ~ 0.3 J (T / gap = 0.29)

kappa = 0.1: eps(K) / 6 sqrt3 kappa                                                           1            1  ok   (Majorana gap at K, Kitaev 2006)
kappa = 0.02: Chern number of the lower Majorana band (Kubo, here)                     0.999993            1  ok   (integer, nu = +-1)
kappa = 0.02: kappa_xy/T at T = 0.003 J, units (pi/6) k_B^2/hbar                      -0.500028         -0.5  ok   (-(nu/2): half-quantized, Kitaev 2006)
kappa = 0.05: kappa_xy/T, Qinetic / free-fermion formula, max deviation for T >= 0.02 J  2.37144e-13     0  ok   (Smrcka-Streda / Qin-Niu-Shi, Majorana weight 1/2)
plateau kappa_xy^2D / T in units of (pi/6) k_B^2/hbar vs alpha-RuCl3                        0.5          0.5  ok   (Kasahara et al., Nature 559, 227 (2018): 1/2 within 3 %)
bulk kappa_xy / T of stacked layers, d = 5.72 A (W K^-2 m^-1)                         0.0008273               ok   (Kasahara: kappa_xy^2D = kappa_xy d)
```

The first three lines say how far each plateau survives: 5 % below it at T ≈ 0.24–0.29 × the Majorana gap. The
κ = 0.02 plateau is −0.500028 instead of −½ because its Berry curvature is sharp at K on the 96² grid (Chern sum
0.999993).

**What to look at in the figure:** (a) the Majorana bands along Γ–K–M–Γ, gapless at K for κ = 0 (dashed) and gapped
by 6√3κ for κ = 0.1 J; (b) |κ<sub>xy</sub>|/T in units of (π/6)k<sub>B</sub>²/ħ: the plateau ½ below the gap (dashed line), then the
decrease, with the free-fermion formula of `check.py` (dotted); (c) the Majorana gap against κ and 6√3κ.

![Majorana bands with and without kappa; |kappa_xy|/T in units of (pi/6) k_B^2/hbar versus T for three kappa, with the free-fermion formula and the half-quantized value; Majorana gap versus kappa against 6 sqrt3 kappa](../../docs/images/tutorial_61_kitaev_majorana_thermal_hall.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic.models import kitaev_honeycomb as KH
from qinetic.engines import responses as RS
from qinetic.engines.kinetic import QKTGrid

g = QKTGrid(KH.kitaev_majorana_model(J=1.0, kappa=0.1), N=96)
T = 0.003
kxy_over_T = RS.linear(g, T, "heat", "gradient")["hall"] / (g.cell_area * T)   # per layer, k_B^2/hbar
print(kxy_over_T / (np.pi / 6))                   # -0.5000000000029037
print(KH.majorana_gap(0.1), KH.plateau(1))        # 6 sqrt3 kappa = 1.0392, pi/12 = 0.2618
print(KH.kappa_xy_si(kxy_over_T))                 # -0.0008272999577309093 W/(K^2 m), layers 5.72 A apart
```

## 📏 Convergence and common mistakes

* **Resolve the gap.** The Berry curvature is concentrated within ~Δ<sub>Maj</sub>/v of K and K′. For κ = 0.02 the Chern sum is
  0.99999 on the 96² grid; smaller κ needs more points.
* **Plateau only below the gap.** Quote κ<sub>xy</sub>/T at T ≪ 6√3κ; at T ≈ 0.25–0.3 × gap it is already 5 % lower.
* **Sign.** Qinetic's semiclassical convention gives κ<sub>xy</sub>/T = −ν(π/12), as σ<sub>xy</sub> = −C in lesson 1.5. The measured sign
  depends on the field direction.
* **Do not double the Majoranas.** The species weight ½ is built into `kitaev_majorana_model`; a plain fermion model
  of the same h(k) gives twice the plateau.

## 🧪 From the model to a material

α-RuCl₃ is the best-studied Kitaev candidate: a honeycomb of Ru³⁺ j = ½ moments with a dominant bond-dependent
coupling, plus non-Kitaev terms (Γ, J₃) that order it at zero field. In a tilted field of 4.5–5 T, at 3.7–5.6 K,
Kasahara *et al.* (2018) reported a plateau of κ<sub>xy</sub>/T equal to ½(π/6)k<sub>B</sub>²/ħ per layer within about 3 % (their main
text; layer distance 5.72 Å). Its interpretation is still discussed: a value close to half-quantization was found
again in other samples (J. A. N. Bruin *et al.*, Nat. Phys. **18**, 401 (2022)), and a phonon thermal Hall effect was
reported in the same material (É. Lefrançois *et al.*, Phys. Rev. X **12**, 021025 (2022)). This lesson checks what
the Majorana picture predicts, not which interpretation is right; lesson 2.7 computes a phonon Hall effect for
comparison.

## 📊 Comparison with the publications (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| H(k) of the model vs Kitaev's h(k) | 9 × 10⁻¹⁶ | 0 |
| Majorana gap / 6√3κ (κ = 0.005 … 0.15) | 1 (max deviation 2 × 10⁻¹⁶) | Kitaev 2006 |
| Chern number of the lower band (κ = 0.02, 0.05, 0.1) | 0.99999, 1, 1 | ν = 1 |
| κ<sub>xy</sub>/T at T = 0.003 J, units (π/6)k<sub>B</sub>²/ħ | −0.50003, −0.5, −0.5 | −ν/2 (Kitaev 2006) |
| κ<sub>xy</sub>(T)/T vs the free-fermion formula, T ≥ 0.02 J | max deviation 6 × 10⁻⁵ | Smrčka–Středa / Qin–Niu–Shi |
| plateau, units (π/6)k<sub>B</sub>²/ħ | 0.5 | α-RuCl₃: 0.5 within 3 % (Kasahara 2018) |
| bulk κ<sub>xy</sub>/T, layer distance 5.72 Å | 8.27 × 10⁻⁴ W K⁻² m⁻¹ | — |

Kasahara *et al.* measured at 4.5–5 T (tilted field) and 3.7–5.6 K. The numbers taken from that paper (½ within 3 %,
d = 5.72 Å) are from its main text.

## ✍️ Exercises

The answers come from the Python block (N = 96, T = 0.003 J unless stated), with κ<sub>xy</sub>/T in units of (π/6)k<sub>B</sub>²/ħ.

**1. Reverse κ.** Take κ = −0.05 (the field reversed). Predict the Chern number and the plateau.

<details><summary>Solution</summary>

```
J (1.0, 1.0, 1.0) kappa -0.05 kxy/T/(pi/6) 0.500000000001422 chern [-1.  1.] min|E| 0.5196152422706631
```

ν = sgn κ flips, and the plateau flips with it (+½ instead of −½). The gap 6√3|κ| = 0.5196 does not depend on the
sign.
</details>

**2. The gapped A phase.** Take J = (0.3, 0.3, 1) and κ = 0.05. What is left of the plateau?

<details><summary>Solution</summary>

```
J (0.3, 0.3, 1.0) kappa 0.05 kxy/T/(pi/6) -5.875621597196739e-13 chern [ 1.21337381e-17 -1.04978762e-17] min|E| 0.7999999999999999
```

Nothing: |J<sub>z</sub>| > |J<sub>x</sub>| + |J<sub>y</sub>|, the Dirac points have annihilated, the gap 2(J<sub>z</sub> − J<sub>x</sub> − J<sub>y</sub>) × 2 = 0.8 is set by the
anisotropy, and ν = 0. This is the toric-code phase: topologically ordered, but with no chiral edge mode and no
thermal Hall effect.
</details>

**3. On the phase boundary.** Take J = (0.5, 0.5, 1), κ = 0.05. Why is the Chern number not an integer?

<details><summary>Solution</summary>

```
J (0.5, 0.5, 1.0) kappa 0.05 kxy/T/(pi/6) -0.2445213433011964 chern [ 0.48904277 -0.48904277] min|E| 2.4492935982947064e-16
```

|J<sub>z</sub>| = |J<sub>x</sub>| + |J<sub>y</sub>| exactly: the gap closes (min|E| = 2 × 10⁻¹⁶: the two Dirac cones have just merged),
and Chern numbers are not defined. The non-integer value is the grid's attempt at an ill-defined sum: always check
the gap first.
</details>

**4. How fast does the plateau go?** For κ = 0.1 (gap 1.039 J), compute κ<sub>xy</sub>/T at T = 0.05, 0.1 and 0.2 J.

<details><summary>Solution</summary>

```
kappa 0.1 T 0.05 kxy/T/(pi/6) -0.4999999919530303
kappa 0.1 T 0.1 kxy/T/(pi/6) -0.49985499197902944
kappa 0.1 T 0.2 kxy/T/(pi/6) -0.48413643449517507
```

Flat to 10⁻⁸ at T = 0.05 J, 3 × 10⁻⁴ below at 0.1 J, 3 % below at 0.2 J (T/gap = 0.19). The correction is activated,
∝ e<sup>−gap/T</sup>, so the plateau is very flat and then drops quickly; `check.py` finds the 5 % point at T ≈ 0.3 J.
</details>

**5. From code units to a measurement.** Convert the κ = 0.1 plateau to a bulk value for layers 5.72 Å apart.

<details><summary>Solution</summary>

```
kappa 0.1: kxy/T -0.26179938780066975 in units pi/6: -0.5000000000029037 gap 1.0392304845413265 plateau 0.2617993877991494 SI -0.0008272999577309093
```

κ<sub>xy</sub>/T = (π/12)k<sub>B</sub>²/ħ per layer; dividing by d = 5.72 Å gives |κ<sub>xy</sub>|/T = 8.27 × 10⁻⁴ W K⁻² m⁻¹, the scale
Kasahara *et al.* (2018) compare with in α-RuCl₃. The value does not depend on κ or J: it is fixed by the chiral central
charge ½.
</details>

## 🔗 What comes next

* [Lesson 4.16](../28_kitaev_chain_majoranas): the same half quantum in a chiral p + ip superconductor.
* [Lesson 1.4](../02_thermal_hall): the thermal Hall effect of bosons (magnons), where no plateau exists.
* [Lesson 2.7](../21_phonon_hall_chirality): the phonon Hall effect, the competing explanation in α-RuCl₃.
