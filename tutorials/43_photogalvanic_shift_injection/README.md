# 43 · Shift and injection photocurrents of fermions

> **Lesson 3.5** · level 3, nonlinear, light, lab · ⏱ 60 minutes · 💡 light → ⚡ electrons
> **Before:** [lesson 3.4](../29_floquet_light) (Floquet engineering) · **Next:** [lesson 3.6](../12_nv_relaxometry) (NV relaxometry)

## 🎯 What you will learn

* the two dc currents that light drives at second order in the field in a non-centrosymmetric crystal: the
  **shift** current (linear polarization) and the **injection** current (circular polarization);
* that the shift current of a two-band model is pure geometry: a solid angle swept by d̂(k);
* why a lattice model needs the covariant derivative r<sub>nm;a</sub>, computed from a sum rule with ∂²H;
* that the circular current of a Weyl node is quantized by its Chern number;
* (part 2) what changes when every band is a Kramers pair.

**Publications:** J. E. Sipe and A. I. Shkrebtii, PRB **61**, 5337 (2000); F. de Juan, A. G. Grushin, T. Morimoto
and J. E. Moore, Nat. Commun. **8**, 15995 (2017).

## 📐 The physics, step by step

**1. The model.** The Rice–Mele chain (M. J. Rice and E. J. Mele, PRL **49**, 1455 (1982)): orbitals A at x = 0 and
B at x = ½, hoppings t ± δ, staggered potential ±Δ. In the position gauge (the phases use the real positions of
the orbitals),

$$
H(k) = \mathbf d(k)\cdot\boldsymbol\sigma,\qquad \mathbf d = \big(2t\cos\tfrac k2,\; -2\delta\sin\tfrac k2,\; \Delta\big),
\qquad E_\pm = \pm|\mathbf d| .
$$

Both δ and Δ break inversion; the shift current will be odd in each. The vertical transitions at k cost 2|d(k)|,
between 2√(4δ² + Δ²) = 1.562 and 2√(4t² + Δ²) = 4.123 for t = 1, δ = 0.3, Δ = 0.5.

**2. Shift and injection.** With E(t) = E e<sup>−iωt</sup> + c.c., second-order perturbation theory for the density
matrix in the length gauge (Sipe and Shkrebtii 2000; textbook background: R. W. Boyd, *Nonlinear Optics*, 3rd ed.
(2008), Ch. 3) gives two dc currents:

$$
J^a = 2\,\sigma^{abc}(\omega)\,\mathrm{Re}\,E^bE^{c*},\qquad
\sigma^{abc}(\omega) \propto \int\!\frac{dk}{2\pi}\sum_{nm} f_{nm}\,\mathrm{Im}\big[r^b_{mn}\,r^c_{nm;a}\big]\,\delta(\omega_{mn}-\omega) ;
$$

$$
\frac{dJ^a}{dt} = \eta^{abc}(\omega)\,E^bE^{c*},\qquad
\eta^{abc} \propto \int\!\frac{dk}{2\pi}\sum_{nm} f_{nm}\,\Delta^a_{mn}\,r^b_{nm}r^c_{mn}\,\delta(\omega_{mn}-\omega) .
$$

r<sub>nm</sub> is the interband Berry connection (the dipole matrix element), Δ<sup>a</sup><sub>mn</sub> the velocity difference
of the two bands, and r<sub>nm;a</sub> = ∂<sub>a</sub>r<sub>nm</sub> − i(A<sub>nn</sub> − A<sub>mm</sub>)r<sub>nm</sub> the covariant
derivative. The shift current is the displacement of the electron in real space during the transition (the
"shift vector") times the transition rate; it needs linear light. The injection current comes from the
different velocities of the electron and the hole; it grows linearly in time until scattering stops it, and for
a non-magnetic crystal needs circular light.

**3. Two bands: pure geometry.** For H = d·σ in one dimension the integrand becomes the solid angle swept by
d̂(k) (T. Morimoto and N. Nagaosa, Sci. Adv. **2**, e1501524 (2016); B. M. Fregoso, T. Morimoto and J. E. Moore,
PRB **96**, 075421 (2017)):

$$
\sigma^{xxx}(\omega) = \frac{\pi q^3}{4}\int\frac{dk}{2\pi}\;\hat{\mathbf d}\cdot\big(\partial_k\hat{\mathbf d}\times\partial_k^2\hat{\mathbf d}\big)\;\delta(2|\mathbf d|-\omega) .
$$

For Rice–Mele d·(d′ × d″)/|d|³ = −tδΔ/(2|d|³), and the δ function can be done exactly (written in `check.py`):

$$
\sigma^{xxx}(\omega) = -\frac{q^3\,t\,\delta\,\Delta}{4\omega^2(t^2-\delta^2)\,|\sin k_\omega|},\qquad
\cos k_\omega = \frac{\omega^2/4 - 2(t^2+\delta^2) - \Delta^2}{2(t^2-\delta^2)} .
$$

**4. A sum rule.** Integrated over all frequencies, σ becomes a Brillouin-zone integral without δ function, related
to the difference of polarizations (Fregoso, Morimoto and Moore 2017): a check that does not depend on the
broadening.

**5. Lattice models.** r<sub>nm;a</sub> needs the derivative of eigenvectors, which a numerical diagonalization does not
give in a smooth gauge. The sum rule (A. M. Cook, B. M. Fregoso, F. de Juan, S. Coh and J. E. Moore, Nat. Commun.
**8**, 14176 (2017)) writes it with ∂H and ∂²H only, so it is gauge invariant.

**6. Quantized circular photocurrent.** At a Weyl node the trace of the injection tensor, β<sub>ij</sub> = ½ε<sub>jbc</sub>η<sup>ibc</sup>,
counts the Berry monopole (de Juan *et al.* 2017, Eq. (1)):

$$
\mathrm{tr}\,\beta = i\pi\frac{e^3}{h^2}\,C \;\;\to\;\; i\,\frac{q^3 C}{4\pi}\quad(\hbar = e = 1) .
$$

**7. Conventions in the package** (`engines/photogalvanic.py`): E(t) = E e<sup>−iωt</sup> + c.c.;
J<sup>a</sup> = 2σ<sup>abc</sup> Re E<sup>b</sup>E<sup>c*</sup>; dJ<sup>a</sup>/dt = η<sup>abc</sup>E<sup>b</sup>E<sup>c*</sup>; β<sub>ij</sub> = ½ε<sub>jbc</sub>η<sup>ibc</sup>;
ħ = e = 1, carrier charge q = +1 (q = −1 flips σ and η). δ functions are Gaussians of width `broadening`.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `hamiltonian = "quadratic"`, `statistics = "fermi"`, `mu = 0.0` | half filling: the lower band is full |
| `[lattice]` | `a1 = [1, 0]`; sites A at x = 0, B at x = ½ | the positions enter the position gauge; k grids are (N, 1) |
| `[[onsite]]` × 2 | `eps = ±0.5`: Δ | the current is odd in Δ |
| `[[hopping]]` | `[0, 1, 0, 0, 1.3]` (t + δ inside the cell), `[1, 0, 1, 0, 0.7]` (t − δ to the next cell) | the current is odd in δ |
| `[charges]` | `charge = [1, 1]` | q = +1; `BlochTable.from_model(model, charge=-1)` for electrons |

The frequencies, broadening and grids are arguments of `PG.shift_current` and `PG.injection_current` (below):
`check.py` runs them, and also builds gapped graphene and a Weyl semimetal in Python.

## ▶️ Run it

```bash
qkt check tutorials/43_photogalvanic_shift_injection/input.toml
qkt bands tutorials/43_photogalvanic_shift_injection/input.toml -o results/tutorial_43
python tutorials/43_photogalvanic_shift_injection/check.py results/tutorial_43     # ~1-2 min (the 128^3 Weyl grid)
```

**What `qkt check` tells you:**

```
fermions   : mu = 0; energies measured from mu (bottom of the bands -2.062)
bands      : -2.06155 to 2.06155 from mu; mu in a gap (insulator)
polarization: +0.3716, +0.0000  (filled bands, units of the charge times a1, a2; mod 1)
```

±2.06155 = ±√(4t² + Δ²): the top of the absorption window is twice that. The polarization (lesson 2.5) is the
quantity whose differences the sum rule of step 4 measures.

**What to look at in the figure** (made by `check.py`): the Rice–Mele σ<sup>xxx</sup>(ω) on top of the closed form,
with the 1/√ edges at 1.562 and 4.123; the C₃ᵥ pattern of gapped graphene; the quantized trace of β at a Weyl node.

![Shift conductivity of the Rice–Mele chain against the closed form; C3v pattern of gapped graphene; quantized trace of the CPGE tensor of a Weyl semimetal with μ at one node](../../docs/images/tutorial_43_photogalvanic.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic.engines import photogalvanic as PG
from qinetic.inputs import config as C

tb = PG.BlochTable.from_model(C.model_from_config(C.load("tutorials/43_photogalvanic_shift_injection/input.toml")))
s = PG.shift_current(tb, np.array([2.0, 2.8, 3.6]), N=(4000, 1), shift=0.5, broadening=0.03, components=["xxx"])
print(s["sigma"]["xxx"], s["integrated"]["xxx"])     # [-0.016713 -0.005445 -0.003554], -0.033954
j = PG.injection_current(tb3d, omegas, mu=0.5, N=128, broadening=0.1)   # a 3D table: j["eta"], j["beta"], j["trace"]
```

`PG.BlochTable` also accepts Wannier90 `seedname_hr.dat` files, including 3D ones (lesson 5.1).

## 📏 Convergence and common mistakes

* **Broadening.** The Gaussian δ has width `broadening`; σ converges as its square. At ω = 2.0:
  −0.017395 (0.1), −0.016713 (0.03), −0.016661 (0.01), against the exact −0.016654.
* **The k grid must resolve the broadening:** N = 4000 for 0.03, N = 8000 for 0.01 in a chain.
* **Position gauge.** The shift current depends on where the orbitals sit: A at 0 and B at ½ is part of the model.
* **Sign of the carriers.** σ and η carry q³.
* **Degenerate bands.** With Kramers pairs the one-band shift vector is not defined: part 2.

## 🧪 From the model to a real experiment

The shift current is the bulk photovoltaic effect of ferroelectrics and polar semiconductors; Cook *et al.* (2017)
discuss which materials maximize it. In SI units σ has the dimension A/V² (3D) or A m/V² (2D); the measured
quantity is a short-circuit current under illumination, or the THz field radiated by a transient current. A
chain model gives the shapes (edges, signs, sum rule), not the size of a real material, which needs a
first-principles table (`PG.BlochTable` from Wannier90, lesson 5.1).

## 📊 Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| Rice–Mele σ^xxx(ω), 191 frequencies | = closed form | (πq³/4)∫d̂·(∂d̂×∂²d̂)δ(2\|d\|−ω) |
| Rice–Mele σ^xxx at ω = 2.0, 2.8, 3.6 (exact δ) | see check.py | −q³tδΔ/[4ω²(t²−δ²)\|sin k_ω\|] |
| σ(−δ), σ(−Δ) | −σ | odd in each |
| ∫dω σ(ω) | = δ-free integral | sum rule |
| r_{nm;a}: sum rule vs finite differences (2 and 3 bands) | agree | parallel-transport gauge |
| gapped graphene | σ^yyy = −σ^yxx = −σ^xxy, rest 0 | C3v |
| Weyl semimetal, tr β, μ at one node | i q³C/4π, C = −1 | de Juan et al. Eq. (1) |

```
Rice-Mele sigma^xxx(w): package vs geometric closed form, max dev. / max                                             5.41027e-15            0  ok   (same broadening, 191 frequencies)
Rice-Mele sigma^xxx at w = 2.0, 2.8, 3.6 (narrow broadening 0.002) vs exact delta, max rel. dev.                     1.56003e-05            0  ok   (-0.01665, -0.00544, -0.00355; O(broadening^2) curvature)
sum rule: int dw sigma^xxx(w) / delta-free integral                                                                            1            1  ok   (-0.033954)
Weyl node: Im tr beta, window w0 = 0.8 +- 0.1, box around the node                                                    -0.0795775   -0.0795775  ok   (q^3 C / 4 pi, C = -1 (de Juan et al. Eq. 1))
Weyl semimetal: both nodes active (w >> 4 lam = 2) -> tr beta -> 0                                Im tr beta(3.0) / |q| = +0.000               ok   (C = -1 + 1)
```

−0.0795775 = −1/(4π): C = −1. When ω is large enough to reach both nodes, their opposite charges cancel.

## Part 2: degenerate bands (non-Abelian photocurrents)

In a PT-symmetric antiferromagnet every band is a Kramers pair. The eigenvectors of a pair are fixed only up to a
U(2) rotation, so the one-band shift vector (A_nn − A_mm + ∂φ) is not defined. The package uses the gauge-covariant
derivative of the whole pair (the Wilson line), D_a r = ∂_a r − i[A, r], and sums every response over the pairs
(Ahn, Guo and Nagaosa, PRX **10**, 041041 (2020); Watanabe and Yanase, PRX **11**, 011001 (2021)). Bands closer than
`tol` count as degenerate; non-degenerate bands give the formulas of part 1.

`PG.shift_tensor` returns the full shift tensor χ^{abc} (J^a = χ^{abc}E^bE^{c*}): its real symmetric part is the
linear shift current, its imaginary antisymmetric part the circular shift ("gyration") current γ. PT swaps the roles
of the two mechanisms: linear light drives an injection current, circular light a shift current.

```bash
python tutorials/43_photogalvanic_shift_injection/check_nonabelian.py results/tutorial_43     # ~1 min
```

```python
tb = PG.honeycomb_neel_table(neel=(0.6, 0.3, 0.75))  # strained honeycomb, Kane-Mele SOC, Neel field: PT
s = PG.shift_tensor(tb, omegas, N=72, broadening=0.1)  # s["chi"], s["gyration"] (gamma_iz), s["sigma"] (= 0 here)
j = PG.injection_current(tb, omegas, N=72, broadening=0.1)   # j["eta"].real: linear ("magnetic") injection
```

![Circular shift current of a PT-symmetric antiferromagnet: non-Abelian result against the Abelian recipes; linear injection current; the Abelian integrand changes under a smooth U(2) gauge twist, the non-Abelian one does not](../../docs/images/tutorial_43_nonabelian.png)

| quantity | Qinetic | reference |
|---|---|---|
| Kramers splitting | < 10⁻¹² | (PT)² = −1 |
| Tr[r^b D_a r^c]: sum rule vs Wilson-line finite differences | 10⁻¹⁰ | parallel transport of the pair |
| random U(2) gauges | invariant (10⁻¹⁵) | single band pairs are not |
| Abelian (per-band U(1)) recipe, smooth U(2) twist | integrand changes linearly | fails for degenerate bands |
| PT: linear shift, circular injection | 0 (10⁻¹⁶) | Watanabe and Yanase, Table I |
| T: circular shift, linear injection | 0 (10⁻¹⁶) | same |
| Néel along z: χ(4 bands) | = χ(↑) + χ(↓), 2-band sectors | Abelian, s_z conserved |
| PT-breaking splitting ε < `tol` | degenerate result, O(ε²) | |
| splitting ε resolved (Abelian formulas) | γ jumps; η continuous; σ_lin ∝ ε | limits ε → 0 and broadening → 0 do not commute |

```
same, Abelian (per-band U(1)) transport: changes with the twist                     spread 0.89 |ref|               ok   (the Abelian recipe fails)
PT: linear shift current / circular shift current                                         5.15028e-15            0  ok   (Watanabe-Yanase Table I)
stagger 0.0001 resolved (Abelian): circular shift differs from degenerate         max dev. 0.58 x max               ok   (non-commuting limits eps -> 0, broadening -> 0)
```

The last row matters in practice: set `tol` to the scattering rate ħ/τ. A Kramers splitting smaller than the
broadening is not resolved, and the degenerate (non-Abelian) formula is the right one.

## ✍️ Exercises

1. **Odd in Δ.** Swap the staggered potential (`eps = -0.5` on site 0, `+0.5` on site 1) and compute σ<sup>xxx</sup> at
   ω = 2.0, 2.8, 3.6.
   <details><summary>Solution</summary>+0.016713, +0.005445, +0.003554: exactly −σ. The closed form of step 3 is
   proportional to Δ.</details>
2. **Odd in δ.** Swap the hoppings instead (1.3 ↔ 0.7).
   <details><summary>Solution</summary>The same +0.016713, +0.005445, +0.003554: σ ∝ δ. Swapping both Δ and δ
   would give σ back.</details>
3. **Electrons.** `PG.BlochTable.from_model(model, charge=-1)`.
   <details><summary>Solution</summary>+0.016713, +0.005445, +0.003554: σ ∝ q³ changes sign with the carrier
   charge.</details>
4. **The exact δ function.** Evaluate the closed form of step 3 at ω = 2.0, 2.8, 3.6 and compare with broadenings
   0.1, 0.03, 0.01 (N = 8000).
   <details><summary>Solution</summary>Exact: −0.016654, −0.005441, −0.003551. At ω = 2.0: −0.017395, −0.016713,
   −0.016661. The error falls by about 10 from 0.03 to 0.01, the square of the ratio of broadenings.</details>
5. **The absorption window.** Predict from d(k) the frequencies between which σ<sup>xxx</sup> is nonzero, and find the
   upper one in the output of `qkt check`.
   <details><summary>Solution</summary>2√(4δ² + Δ²) = 1.5620 and 2√(4t² + Δ²) = 4.1231. <code>qkt check</code> prints
   the bands from −2.06155 to 2.06155: the largest transition is 2 × 2.06155 = 4.1231.</details>

## 🔗 What comes next

* [Lesson 3.6](../12_nv_relaxometry): the virtual experiments start: from magnon fluctuations to the relaxation
  rate of an NV centre.
* [Lesson 6.1](../52_time_dependent_dynamics): shift and injection currents during a light pulse, in real time.
* [Lesson 6.6](../72_keldysh_kubo_bastin_streda): the same physics with Green's functions and disorder.

