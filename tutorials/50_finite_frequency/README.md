# 50 · Finite-frequency responses: optical conductivity, AC Hall, magnetic resonance, nonlinear Hall at 2ω

> **Lesson 4.12** · level 4, interactions and collisions · ⏱ 60 minutes · ⚡ electrons + 🧲 magnons
> **Before:** [lesson 4.11](../49_bethe_salpeter_bound_states) (two-particle problems) · **Next:** [lesson 4.13](../51_torques_and_orbitronics) (torques and orbitronics)

## 🎯 What you will learn

* to drive the kinetic equation at a frequency ω and read the complex response: Drude peak, interband absorption and
  Pauli blocking, the AC Hall conductivity;
* to check a broadened spectrum exactly: closed forms at the complex frequency ω + iγ, the f-sum rule, Kramers–Kronig;
* antiferromagnetic resonance, its circular selection rules, and the two-magnon continuum (with final-state
  interactions);
* the nonlinear Hall current at 2ω and its rectified part, and the `[ac]` input table.

**Publications:** L. A. Falkovsky and A. A. Varlamov, Eur. Phys. J. B **56**, 281 (2007); W.-K. Tse and A. H. MacDonald,
Phys. Rev. Lett. **105**, 057401 (2010); F. Keffer and C. Kittel, Phys. Rev. **85**, 329 (1952); I. Sodemann and L. Fu,
Phys. Rev. Lett. **115**, 216806 (2015).

## 📐 The physics, step by step

*Textbook background:* optical conductivity, sum rules and Kramers–Kronig relations in M. Dressel and G. Grüner,
*Electrodynamics of Solids* (Cambridge, 2002).

**1. One kinetic equation, every frequency.** A uniform field F e<sup>−iωt</sup> enters the Liouville equation of the DC
engines through the same drift term −½{O, D<sub>k</sub>N₀} (length gauge). In the eigenbasis it is solved exactly,

$$
N_1 = \frac{S}{iL_{\rm qp} - i\omega + \Gamma_{\rm qp}} ,
$$

with S the source, L<sub>qp</sub> the energy differences and Γ<sub>qp</sub> the relaxation rates. The band-diagonal part
gives the Drude term D/(1/τ − iω); the coherences give the interband Kubo formula with the band-resolved velocity
matrix elements (para-unitary for BdG). Its antisymmetric part is the AC Hall conductivity σ<sub>xy</sub>(ω).

**2. Exact checks of a broadened curve.** The response depends on ω only through ω + iγ, so a closed form evaluated at
the complex frequency is an exact reference for the broadened curve. Every pole carries the weight (π/2) Re(numerator)
on (0, ∞), so the tight-binding f-sum rule is checked exactly (P. F. Maldague, Phys. Rev. B **16**, 2437 (1977)).
Kramers–Kronig relates Re and Im.
* Graphene: Re σ<sup>inter</sup> = σ₀ for ω > 2μ (Pauli blocking below), σ₀ = e²/4ħ with spin and valley
  (Falkovsky and Varlamov 2007; T. Stauber, N. M. R. Peres and A. K. Geim, Phys. Rev. B **78**, 085432 (2008)); here
  spinless, σ₀ = e²/8ħ.
* Massive Dirac (Haldane) model: σ<sub>xy</sub>(ω)/σ<sub>xy</sub>(0) = artanh(x)/x, x = (ω + iγ)/2m, and
  Re σ<sub>xx</sub>/σ₀ = (1 + 4m²/ω²)θ(ω − 2m) (Tse and MacDonald 2010; V. P. Gusynin, S. G. Sharapov and
  J. P. Carbotte, J. Phys.: Condens. Matter **19**, 026222 (2007)).

**3. Magnons.** The drives `zeeman` (field gradient: spin conductivity) and `force` (Luttinger potential: heat) work at
finite ω as well. One-magnon absorption (AFMR) comes from the transverse spin susceptibility of the linear spin waves
(`magnetic_susceptibility`): for an easy-axis antiferromagnet (C. Kittel, Phys. Rev. **82**, 565 (1951); Keffer and
Kittel 1952)

$$
\omega_\mp = \sqrt{H_A(2H_E+H_A)} \mp B ,
$$

each branch absorbing one circular polarization. With the vacuum part of the Bose function, pairs of magnons are
created out of the ground state: the two-magnon (Raman/THz) continuum of `susceptibility(g, ω, T, vertex)`
(P. A. Fleury and R. Loudon, Phys. Rev. **166**, 514 (1968)). Two magnons created together attract each other;
`susceptibility(..., interaction=...)` sums a separable pair interaction to all orders (ladder, Tamm–Dancoff), and
`square_afm_b1g_ladder` gives the kernel of Canali–Girvin and Chubukov–Frenkel (lesson 4.11).

**4. Second order.** E(t) = E e<sup>−iωt</sup> + c.c. gives currents at 2ω and at zero frequency (rectification). Below
the interband gap the Berry-curvature-dipole current is (Sodemann and Fu 2015)

$$
J^{2\omega} = \frac{\tau\chi^{(1)}}{1-i\omega\tau},\qquad J^{0} = \frac{\tau\chi^{(1)}}{1+\omega^2\tau^2} .
$$

`second_order_ac` also solves the full problem at finite ω and τ, for the electric, Zeeman and thermal (Luttinger)
drives and with a mode-resolved τ<sub>n</sub>(k).

**5. AC thermal Hall.** The Kubo heat current contains the curl of the energy magnetization.
`linear_ac(..., magnetization=True)` adds the static correction of the DC engine (`hall_transport`); at ω → 0 it is the
Matsumoto–Murakami κ<sub>xy</sub> (R. Matsumoto and S. Murakami, Phys. Rev. Lett. **106**, 197202 (2011)). At finite ω
this is a stated prescription (the magnetization follows ψ(t)).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `hamiltonian = "quadratic"`, `statistics = "fermi"`, `mu = 0.25` | spinless graphene, units of t |
| `[lattice]`, `[[hopping]]` | honeycomb, three nearest-neighbour bonds of −t | |
| `[charges]` | `charge = [1, 1]` | units of e |
| `[calculation]` | `temperatures = [0.025]` | |
| `[ac]` `omega` | `{start = 0, stop = 1.5, num = 151}` | may carry units, `"1.2 THz"` |
| `gamma` | 0.02: interband broadening; τ (Drude) defaults to 1/γ | the curves are exact at ω + iγ |
| `drives`, `observables`, `orders` | `["electric"]`, `["charge"]`, `[1]` | `zeeman`, `force`; `heat`, `spin`; `orders = [2]`: 2ω and rectified |
| `N` | 301 | `check.py` uses 901 for the Pauli-blocking step |

`ac.csv` has one row per (T, drive, observable, order, ω): Re/Im of σ<sub>xx</sub> … σ<sub>yy</sub> and of the Hall
coefficient (order 1, plus `re_hall_transport` with the magnetization correction for thermal drives), or Re/Im
χ<sup>2ω</sup><sub>c;ab</sub> and χ⁰<sub>c;ab</sub> (order 2), in the units of `[bulk]` for the same drive. The Haldane
model, the antiferromagnet and the nonlinear-Hall model of lesson 3.2 are set in `check.py`.

## ▶️ Run it

```bash
qkt check tutorials/50_finite_frequency/input.toml
qkt run tutorials/50_finite_frequency/input.toml -o results/tutorial_50     # the [ac] table: ac.json, ac.csv, ac.png
python tutorials/50_finite_frequency/check.py results/tutorial_50           # ~2.5 min on 12 cores (grids up to 960 x 960)
python tutorials/50_finite_frequency/check_extended.py results/tutorial_50  # ~1 min: final-state interactions, AC thermal Hall, thermal 2nd order
```

**What `qkt run` prints:**

```
[ac] 151 frequencies in [0, 1.5], tau = 50, gamma = 0.02; drives ['electric'], observables ['charge'], orders [1]; T = [0.025]
  T = 0.025 electric/charge, order 1: sigma_xx(omega_0) = 5.17802-7.03003e-18j, hall = -4.47249e-19+2.58016e-20j
```

At ω = 0 the Drude term D/(1/τ) dominates; graphene without a gap has no Hall response (zero to rounding).

**What `check.py` prints** (excerpt):

```
graphene Re sigma_xx^inter / sigma_0, omega = 0.5 t (2mu = 0.5)   0.522947     0.506419  ok   (Dirac, Falkovsky-Varlamov (lattice: +0.14 (w/t)^2))
graphene Drude weight / Dirac value (2T/2pi) ln(2cosh(mu/2T))       1.00014            1  ok
graphene f-sum rule: int_0^inf Re sigma_xx / (pi/2)<d^2H/dk^2>            1            1  ok   (Maldague 1977 ...)
Haldane Re sigma_xy(omega)/sigma_xy(0), omega = 0.1 t (2m = 0.104)  1.41801      1.41659  ok   (Tse-MacDonald artanh(x)/x)
AFMR lower branch (B = 0.2)                                             0.7          0.7  ok   (Kittel/Keffer-Kittel sqrt(H_A(2H_E+H_A)) - B)
sigma+ absorbed by one branch only                           omega = 0.7000               ok   (selection rule)
|chi^2w| / tau chi^(1), omega tau = 1                              0.707338     0.707107  ok   (Sodemann-Fu 1/(1 - i w tau))
rectified chi^0 / tau chi^(1), omega tau = 1                       0.499712          0.5  ok   (1/(1 + w^2 tau^2))

all checks pass
```


![Finite-frequency responses](../../docs/images/tutorial_50_finite_frequency.png)

**What to look at.** (a) Graphene at μ = 0.25t: the Drude peak, the interband step at 2μ (Pauli blocking), and Im σ.
The Dirac result (dotted) holds at low ω; the lattice conductivity rises toward the van Hove point at 2t. (b) Haldane
model: σ<sub>xy</sub>(ω)/σ<sub>xy</sub>(0) against Tse–MacDonald artanh(x)/x. (c) Néel antiferromagnet in a field:
each AFMR branch absorbs one circular polarization; inset: the B1g two-magnon continuum, peaked at its van Hove edge.
(d) Nonlinear Hall current at 2ω and rectified, against Sodemann–Fu.

## 🐍 The same from Python

```python
import numpy as np
from qinetic import QKTGrid
from qinetic.engines import ac_response as AC
from qinetic.inputs import config as C

g = QKTGrid(C.model_from_config(C.load("tutorials/50_finite_frequency/input.toml")), N=301)
w = np.array([0.3, 0.45, 0.6, 0.9])
out = AC.linear_ac(g, w, 0.025, 50.0)          # T, tau; gamma = 1/tau
print(np.real(out["interband"][:, 0, 0]) / (g.cell_area / 8))     # [0.064  0.3209 0.8808 1.0893]
# out["sigma"], out["drude"], out["hall"], out["drude_weight"], out["weights"]
# AC.fsum_rule(g, T, a=0); AC.kramers_kronig(omegas, re_sigma, omega_eval)
# AC.susceptibility(g, omegas, T, vertex_model, gamma=0.03)                 two-magnon continuum
# chi, modes = AC.magnetic_susceptibility(spin_model, omegas, gamma=0.01)   AFMR, per spin (bdg = true model)
# AC.second_order_ac(g, omega, T, tau, E=(1, 0))                            J(2w), J(0)
# AC.linear_ac(g, omegas, T, tau, "heat", "force", magnetization=True)["hall_transport"]
```

## 📏 Convergence and common mistakes

* **Dirac points on the grid.** Use an N that is not a multiple of 3 (301, 901): otherwise K is on the grid and the
  interband weight near ω = 0 is wrong.
* **Broadening vs step.** The interband step at 2μ is broadened by γ and by the temperature; a grid too coarse for
  γ gives spiky curves.
* **Lattice vs Dirac.** The interband conductivity of the lattice rises above the Dirac value as ≈ 1 + 0.14(ω/t)²
  toward the van Hove point at 2t: the Dirac rows are checked to 0.02σ₀ for that reason; the lattice reference in
  `check.py` reproduces it exactly.
* **Nonlinear Hall beyond Sodemann–Fu.** The full solution differs from Sodemann–Fu by the next order in 1/(τΔ) and
  ω/Δ (Δ the interband energy at the Fermi surface): 3·10⁻⁴ at ω = 0 and 2·10⁻³ at ωτ = 2 for τ = 100, independent
  of the grid.
* **AC thermal Hall** adds the static magnetization correction at every ω: exact at ω → 0, a stated prescription above.

## 🧪 From the model to a material

With `[units] energy_meV` the `omega` axis takes physical units (`"1.2 THz"`), and the graphene step at 2μ moves with
the gate: the Pauli-blocking edge measured in infrared spectroscopy of gated graphene. The AFMR branches of the square
model are the sub-THz resonances that pump spin in lesson 4.5. The nonlinear Hall
current at 2ω is what the lock-in experiments of lessons 3.9 and 3.16 detect.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| graphene interband Re σ_xx, windows at 0.45 … 1.2t | equal to 10⁻⁸ | lattice Kubo two-band formula, written in `check.py` |
| graphene Re σ_xx^inter/σ₀ at ω = 0.2, 0.35, 0.45, 0.5t (γ = 0.02) | 0.036, 0.103, 0.323, 0.523 | Dirac + Pauli blocking at ω + iγ: 0.035, 0.101, 0.315, 0.506 |
| graphene Drude weight | Boltzmann value to 10⁻¹²; Dirac (T/π) ln(2cosh(μ/2T)) to 1.4·10⁻⁴ | Falkovsky–Varlamov |
| f-sum rule, graphene / Haldane | 1 (2·10⁻³) / 1 (10⁻⁸) | Maldague (1977) |
| Kramers–Kronig Im σ_xx at 0.3, 0.6, 1t | 0.5833, −0.2793, −0.0628 σ₀ | Qinetic Im σ: 0.5834, −0.2790, −0.0623 σ₀ |
| Haldane σ_xy(ω → 0) | 0.99998 e²/h | TKNN |
| Haldane σ_xy(ω)/σ_xy(0), ω = 0 … 2m … 0.2t | within 3.5·10⁻³ | Tse–MacDonald artanh(x)/x, x = (ω + iγ)/2m |
| Haldane Re σ_xx/σ₀ at 0.1, 0.15, 0.2t | 0.733, 1.346, 1.240 | (1 + 4m²/ω²)θ(ω − 2m): 0.731, 1.341, 1.233 |
| AFMR, B = 0.2J | 0.7, 1.1 J (10⁻¹⁰) | √(H_A(2H_E + H_A)) ∓ B = 0.9 ∓ 0.2 J |
| selection rules | σ+ → lower branch only, σ− → upper only; h ∥ z: 0 | Keffer–Kittel |
| χ⊥ from the AFMR oscillator strength | 0.123457 | 1/(2zJ + 2κ) = 0.123457 |
| two-magnon B1g weight, first moment | 4.34065, 7.84495 J | closed form (in `check.py`), 10⁻⁹ |
| two-magnon peak | 8.19 J | van Hove edge 2(zJS + 2κS) = 8.2 J |
| nonlinear Hall, ω → 0 | exact static solution to 10⁻¹⁰ | `QKTGrid.nonlinear_exact` |
| \|J(2ω)\|/τχ⁽¹⁾, ωτ = 0.25, 1, 2 | 0.9699, 0.7073, 0.4482 | Sodemann–Fu 1/\|1 − iωτ\|: 0.9701, 0.7071, 0.4472 |
| rectified J(0)/τχ⁽¹⁾, ωτ = 0.25, 1, 2 | 0.9409, 0.4997, 0.1997 | 1/(1 + ω²τ²): 0.9412, 0.5, 0.2 |

<details><summary><b>Extended checks</b> (<code>check_extended.py</code>, ~1 min): final-state interactions, AC thermal Hall, thermal second order</summary>

![Final-state interactions, AC thermal Hall, thermal second order](../../docs/images/tutorial_50_extended.png)

(a) B1g two-magnon line of the S = ½ square AFM, bare and with final-state interactions, against the mesh ladder of
lesson 4.11. (b) AC thermal Hall coefficient of the Owerre ferromagnet (lesson 1.4), Kubo and transport.
(c) Thermal second order of the Néel honeycomb AFM at 2ω and rectified, constant τ and τ_n(k).

| quantity | Qinetic | reference |
|---|---|---|
| B1g peak with final-state interactions, S = ½, Fleury–Loudon (LSWT) vertex | 2.816 J (k grid 300², γ = 0.02J) | 2.814 J, mesh ladder (`SquareAFMRaman`, lesson 4.11) |
| same, vertex cos k_x − cos k_y | 2.822 J | 2.8185 J: CF Eq. (47), ω̄ = 0.704620 |
| B1g peak vs published values | 2.816 J | 2.7 J (Parkinson), 2.78 J (CF Eq. 49, ladder expanded in 1/S), 2.92 J (Canali–Girvin) |
| bare B1g maximum | 3.995 J | van Hove edge 8JS = 4J (CF Eq. 40) |
| pair weight ∫χ″dω/π, interacting / bare | 1.004 (window 1 … 4.6J) | 1 (sum rule) |
| Owerre FM, AC κ_xy transport (ω → 0) / Matsumoto–Murakami, T = 0.2, 0.5, 1 J | 1, 1, 1 (≤ 10⁻⁵) | `kinetic.linear_MM` |
| AC κ_xy Kubo (ω → 0) / DC local part | 1 (10⁻⁵) | `responses.linear` hall_local |
| thermal drive, J(2ω → 0) vs exact DC | 0 (10⁻¹⁶) | `QKTGrid.nonlinear_exact` (Luttinger) |
| thermal drive with τ_n(k) = λτ(k), \|AC(ω → 0) − DC series\| / \|DC\|, λ = 20, 80, 320 | 9·10⁻⁹, 4·10⁻¹¹, 1·10⁻¹³ | `responses.second_order(tau=τ_n(k))`; falls as λ⁻⁴ (first neglected order τ⁻², over the τ² Drude term) |
| thermal κ^{2ω}_{x;xx}: exact / series, ωτ = 0.25, 1, 2 | 1, 1, 1 (< 10⁻³) | frequency factors of the DC pieces |
| `qkt run` [ac] vs `linear_ac` | equal (10⁻¹⁶) | same grid |

The AC transport Hall coefficient adds the static magnetization correction to the Kubo term at every ω (stated
prescription, see `ac_response`); it is exact at ω → 0. The ladder is the Tamm–Dancoff sum of Canali–Girvin and
Chubukov–Frenkel at S = ½ without the 1/S renormalization of the magnon velocity.

What `check_extended.py` prints (excerpt):

```
B1g peak with final-state interactions, LSWT (Fleury-Loudon) vertex (J)       2.81605      2.81421  ok
same, mesh ladder of tutorial 49 (J)                                          2.81846      2.81848  ok   (CF Eq. (47))
Owerre FM, T = 0.2: AC kappa_xy^transport(omega -> 0) / Matsumoto-Murakami          1            1  ok   (kinetic.linear_MM)
same, error ratio lambda = 80 / 320                                           255.363          256  ok   (first neglected order tau^-2, ...)
qkt run [ac]: max |sigma(ac.json) - linear_ac| / max |sigma|                        0            0  ok   (same engine, same grid)

all checks pass
```

</details>

## ✍️ Exercises

1. **Moving the Pauli edge.** Set `mu = 0.5`. Where does the interband step move, and what happens to the Drude
   weight?
   <details><summary>Solution</summary>

Re σ<sup>inter</sup><sub>xx</sub>/σ₀ (N = 301, γ = 0.02):

| ω (t) | 0.3 | 0.45 | 0.6 | 0.9 | 1.1 | 1.4 |
|---|---|---|---|---|---|---|
| μ = 0.25 | 0.064 | 0.3209 | 0.8808 | 1.0893 | 1.1536 | 1.3249 |
| μ = 0.5 | 0.0136 | 0.0163 | 0.0223 | 0.1953 | 0.9707 | 1.3129 |

The Pauli-blocking step moves from 2μ = 0.5 to 2μ = 1.0. The Drude weight per cell doubles, 0.103389 → 0.207172; per
unit area (÷ A<sub>c</sub> = 2.598) that is 0.039795 and 0.079740, against the Dirac value (T/π) ln(2cosh(μ/2T)) =
0.039789 and 0.079577: D ∝ μ for a Dirac cone, with a 0.2 % lattice correction at μ = 0.5. The f-sum rule holds
(total weight / rule = 1.00000) for both: weight moves from interband to Drude, the total is fixed.

</details>

2. **AFMR in a field.** For the square AFM of `check.py` (J = S = 1, κ = 0.05), compute the two resonances at
   B = 0, 0.2, 0.5 and with κ = 0.2 at B = 0.2.
   <details><summary>Solution</summary>

| κ | B | modes | √(H<sub>A</sub>(2H<sub>E</sub> + H<sub>A</sub>)) ∓ B |
|---|---|---|---|
| 0.05 | 0 | 0.9, 0.9 | 0.9, 0.9 |
| 0.05 | 0.2 | 0.7, 1.1 | 0.7, 1.1 |
| 0.05 | 0.5 | 0.4, 1.4 | 0.4, 1.4 |
| 0.2 | 0.2 | 1.63303, 2.03303 | 1.633030, 2.033030 |

The field splits the degenerate pair linearly; a stronger anisotropy raises ω₀ from 0.9 to 1.833 (as √κ at small κ).
The lower branch would reach zero at B = ω₀: the spin flop.

</details>

3. **Sodemann–Fu at finite frequency.** On the nonlinear-Hall model of lesson 3.2 (N = 120), compute
   \|J<sup>2ω</sup>\|/τχ⁽¹⁾, its phase and the rectified J⁰/τχ⁽¹⁾ at ωτ = 0.5, 1 and 3.
   <details><summary>Solution</summary>

| ωτ | \|J<sup>2ω</sup>\|/τχ⁽¹⁾ | Sodemann–Fu | phase | arctan ωτ | J⁰/τχ⁽¹⁾ | 1/(1 + ω²τ²) |
|---|---|---|---|---|---|---|
| 0.5 | 0.8943 | 0.8944 | 0.4641 | 0.4636 | 0.7997 | 0.8000 |
| 1 | 0.7073 | 0.7071 | 0.7863 | 0.7854 | 0.4998 | 0.5000 |
| 3 | 0.3180 | 0.3162 | 1.2518 | 1.2490 | 0.0999 | 0.1000 |

The 2ω current lags the field by arctan ωτ and falls as 1/√(1 + ω²τ²); the rectified current falls faster, as
1/(1 + ω²τ²). The small excess at ωτ = 3 (0.6 %) is the next order in ω/Δ that Sodemann–Fu leave out.

</details>


## 🔗 What comes next

* [Lesson 4.13](../51_torques_and_orbitronics): spin-orbit torques and orbital responses.
* [Lesson 3.9](../15_lockin_2omega): detecting the 2ω response with a lock-in.
* [Lesson 4.7](../47_microscopic_lifetimes): τ<sub>n</sub>(k) in the Drude peak (`linear_ac(g, w, T, tau=lifetimes)`).
