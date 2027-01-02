# 19 · Nonlinear Hall effect of electrons (Berry curvature dipole)

> **Lesson 3.2** · level 3, nonlinear, light, lab · ⏱ 40 minutes · ⚡ electrons
> **Before:** [lesson 3.1](../05_second_order) (second-order responses) · **Next:** [lesson 3.3](../07_light) (dc photocurrents of magnons)

## 🎯 What you will learn

* why time reversal forbids the linear Hall effect but not a Hall current ∝ τE²;
* what the Berry curvature dipole D is, and why a strain that breaks C₃ is needed;
* that the same `orders = [1, 2]` machinery of lesson 3.1 works for fermions with `drives = ["electric"]`;
* to check a package coefficient against a formula computed independently in `check.py`.

**Publication:** I. Sodemann and L. Fu, PRL **115**, 216806 (2015), Eq. (3) (static limit).

## 📐 The physics, step by step

**1. The model.** Gapped graphene: a staggered (Semenoff) potential ±M on the two sublattices, real hoppings, and
one of the three nearest-neighbour bonds stronger than the other two:

$$
H(\mathbf k) = \begin{pmatrix} M & f(\mathbf k)\\ f^*(\mathbf k) & -M\end{pmatrix} - \mu,\qquad
f(\mathbf k) = -\sum_{j=1}^{3} t_j\, e^{i\mathbf k\cdot\boldsymbol\delta_j},\qquad (t_1, t_2, t_3) = (1, 1, 1.4) .
$$

The hoppings are real, so the model is time-reversal symmetric. M breaks inversion and gaps the two Dirac points;
t₃ ≠ t₁ breaks C₃ (Haldane, PRL **61**, 2015 (1988), for the two-band honeycomb model).

**2. Berry curvature.** For band n (Kubo formula; Xiao, Chang and Niu, RMP **82**, 1959 (2010)):

$$
\Omega_n(\mathbf k) = -2\,\mathrm{Im}\sum_{m\neq n}
\frac{\langle n|\partial_{k_x}H|m\rangle\langle m|\partial_{k_y}H|n\rangle}{(E_n-E_m)^2} .
$$

Time reversal gives Ω<sub>n</sub>(−k) = −Ω<sub>n</sub>(k): the curvature is large and of opposite sign in the two
valleys.

**3. No linear Hall effect.** The linear Hall conductivity is the Fermi-sea integral of Ω,
σ<sub>xy</sub> ∝ Σ<sub>n</sub>∫ f<sub>n</sub>Ω<sub>n</sub>, which vanishes because Ω is odd in k.

**4. The dipole.** To first order in E, the Boltzmann equation with a relaxation time shifts the Fermi sea,
g₁ = τqE·∂<sub>k</sub>f₀ (Ashcroft and Mermin, *Solid State Physics* (1976), Ch. 13). The anomalous velocity
−qE × Ω ẑ acting on g₁ gives a Hall current of order τE². Its strength is the first moment of Ω over the Fermi
surface (Sodemann and Fu, Eq. (3), static limit, ħ = 1):

$$
D_b = \sum_n\int\frac{d^2k}{(2\pi)^2}\,f_n\,\partial_{k_b}\Omega_n
= \sum_n\int\frac{d^2k}{(2\pi)^2}\Big(-\frac{\partial f}{\partial\varepsilon}\Big)v_{n,b}\,\Omega_n ,
\qquad
\mathbf j = q^3\tau\,(\mathbf D\cdot\mathbf E)\,(\hat z\times\mathbf E) .
$$

D is even under time reversal (∂<sub>k</sub> and Ω are both odd), so it survives where σ<sub>xy</sub> vanished. In two
dimensions it has the unit of a length.

**5. In the package's notation.** Qinetic writes (per unit cell, ħ = e = 1)

$$
j_c = \sigma_{cb}E_b + \sum_{n=0}^{2}\tau^n\chi^{(n)}_{c;ab}E_aE_b ,
$$

so, per unit area, χ⁽¹⁾<sub>y;xx</sub> = D<sub>x</sub>, χ⁽¹⁾<sub>x;yy</sub> = −D<sub>y</sub>, χ⁽¹⁾<sub>x;xy</sub> = −D<sub>x</sub>/2 and
χ⁽¹⁾<sub>y;xy</sub> = D<sub>y</sub>/2 (q = 1). The Drude term (τ²) and the intrinsic term (τ⁰) are odd under time reversal:
they vanish here.

**6. Which direction?** D is a vector in the plane. C₃ leaves no invariant vector, so D = 0 without strain. With
the strain, the one mirror left has its line along the stretched bond (at +30°), and it forces D perpendicular to
it: the run gives D<sub>y</sub>/D<sub>x</sub> = −√3, a vector at −60°.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `hamiltonian = "quadratic"`, `statistics = "fermi"`, `mu = 0.6` | μ is in the conduction band: a metal |
| `[lattice]` | `type = "honeycomb"` preset, nearest-neighbour distance 1 | D comes out in units of this length |
| `[[onsite]]` × 2 | `eps = ±0.3`: the mass M | the sign of M sets the sign of Ω, and of D |
| `[[hopping]]` | the three bonds `[i, j, n1, n2, t]`; the third is −1.4 | all three equal restores C₃ |
| `[charges]` | `charge = [1, 1]` | q = +1; electrons (q = −1) flip j, since j ∝ q³ |
| `[bulk]` | `observables = ["charge"]`, `drives = ["electric"]`, `orders = [1, 2]`, `N = 240` | a Fermi-surface quantity: needs a finer grid than an insulator |

## ▶️ Run it

```bash
qkt check tutorials/19_nonlinear_hall/input.toml
qkt run tutorials/19_nonlinear_hall/input.toml -o results/tutorial_19      # about 30 s
python tutorials/19_nonlinear_hall/check.py results/tutorial_19            # D computed independently
```

**What `qkt check` tells you:**

```
species    : fermi, number conserving, charges ['charge']
fermions   : mu = 0.6; energies measured from mu (bottom of the bands -4.013)
bands      : -4.01321 to 2.81321 from mu; mu crosses a band (metal)
chern      : +0, +0  (increasing energy)
```

**What `bulk.json` holds** (`second_charge_electric` → `"n=1"`, per cell):

```
T = 0.05  linear_charge_electric: hall = 0  hall_local = 0  drude_xx = 0.291042
T = 0.05  second_charge_electric n=1: x;xx = -2.11164e-07  x;xy = -0.0128928  x;yy = 0.0446607  y;xx = 0.0257848  y;xy = -0.0223307  y;yy = -2.90919e-07
```

The linear Hall coefficient is exactly zero; x;xx and y;yy are 10⁻⁷ (the grid), as the vector form of step 4
requires. Divide by the cell area 3√3/2 to get D: D<sub>x</sub> = 0.0099246, D<sub>y</sub> = −0.017190.

**What to look at in `bands.png`:** the gap between the two bands, smallest near the two valleys, and μ = 0.6 inside
the conduction band.

![bands of strained gapped graphene](../../docs/images/tutorial_19_bands.png)

## 🐍 The same from Python

```python
from qinetic import QKTGrid, responses
from qinetic.inputs import config

cfg = config.load("tutorials/19_nonlinear_hall/input.toml")
g = QKTGrid(config.model_from_config(cfg), N=240)
chi = responses.second_order(g, 0.05, "charge", "electric")       # {2, 1, 0}: arrays [c, a, b], per cell
A = 3 ** 1.5 / 2
print(chi[1][1, 0, 0] / A, -chi[1][0, 1, 1] / A)                 # D_x = 0.0099246, D_y = -0.0171899
```

## 📏 Convergence and common mistakes

* **Fermi surface.** D lives on the Fermi surface, so it needs more k points than the insulators of lesson 3.1:
  D<sub>x</sub> = 0.0099208 (N = 60), 0.00992459 (120), 0.00992457 (240), 0.00992456 (360).
* **Temperature.** T smooths the Fermi surface: D<sub>x</sub> = 0.009966, 0.009925, 0.009003 at T = 0.02, 0.05, 0.1.
* **Insulator ≠ zero at finite T.** With μ in the gap the dipole is not exactly zero at T = 0.05: a few carriers are
  thermally excited (exercise 2).

## 🧪 From the model to a material

The nonlinear Hall effect was measured in bilayer WTe₂ (Q. Ma *et al.*, Nature **565**, 337 (2019)) and few-layer
WTe₂ (K. Kang *et al.*, Nat. Mater. **18**, 324 (2019)): a voltage at 2ω, transverse to an ac current at ω,
quadratic in the current. Lesson 3.16 turns D into that lock-in voltage, in volts, with a Berry curvature dipole in
Å. Here D<sub>x</sub> ≈ 0.01 nearest-neighbour distances, 0.014 Å for graphene's 1.42 Å.

## 📊 Comparison with the publication (`check.py`)

| component (per area) | x;xy | x;yy | y;xx | y;xy |
|---|---|---|---|---|
| Qinetic | −0.0049624 | 0.017190 | 0.0099246 | −0.0085951 |
| Sodemann–Fu (D computed in `check.py`) | −0.0049623 | 0.017190 | 0.0099246 | −0.0085949 |

```
tau^1 coefficient x;xy (per area)                      -0.00496242  -0.00496228  ok   (Sodemann-Fu)
tau^1 coefficient y;xx (per area)                       0.00992457   0.00992456  ok   (Sodemann-Fu)
tau^2 (Drude) and tau^0 terms vanish (time reversal)                             ok
```

`check.py` writes its own 2 × 2 Bloch Hamiltonian, the Kubo formula of step 2 and the by-parts form of D, on its
own grid.

## ✍️ Exercises

1. **Restore C₃.** Set all three hoppings to −1.0. What is D?
   <details><summary>Solution</summary>D<sub>x</sub> = −7.6 × 10⁻⁸, D<sub>y</sub> ≈ 10⁻¹⁷: zero within the grid error.
   With C₃ there is no invariant vector in the plane.</details>
2. **An insulator.** Set `mu = 0.0`. What does `qkt check` say, and what is left of D at T = 0.05?
   <details><summary>Solution</summary><code>bands : -3.41321 to 3.41321 from mu; mu in a gap (insulator)</code>.
   The run still gives χ⁽¹⁾<sub>y;xx</sub> = 5.16 × 10⁻⁵ per cell, D<sub>x</sub> = 2.0 × 10⁻⁵, 500 times less than at
   μ = 0.6: carriers thermally excited across the gap. At T → 0 it goes to zero.</details>
3. **Flip the mass.** `eps = -0.3` on site 0 and `+0.3` on site 1. Predict, then check.
   <details><summary>Solution</summary>D → −D: D<sub>x</sub> = −0.00992457, D<sub>y</sub> = +0.0171899. Reversing M
   reverses the Berry curvature of each valley.</details>
4. **Where is the dipole largest?** Compute D<sub>x</sub> for μ = 0.32, 0.4, 0.6, 0.8, 1.0, 1.5 (from Python, as above,
   changing `cfg["model"]["mu"]`).
   <details><summary>Solution</summary>D<sub>x</sub> = 0.00332, 0.00635, 0.00992, 0.00999, 0.00724, 0.00213. It
   is largest just above the band bottom, where the Fermi surface passes through the region of large Ω near the
   valleys, and falls as μ moves away. D<sub>y</sub>/D<sub>x</sub> = −√3 at every μ: the direction is fixed by the
   mirror.</details>
5. **The vector form.** From the numbers of `bulk.json` above, find the relation between x;xy and y;xx, and
   between y;xy and x;yy.
   <details><summary>Solution</summary>x;xy = −0.0128928 = −0.0257848/2 = −y;xx/2, and y;xy = −0.0223307 =
   −0.0446607/2 = −x;yy/2. Both follow from j = q³τ(D·E)(ẑ×E) with the symmetric split of E<sub>x</sub>E<sub>y</sub>.</details>

## 🔗 What comes next

* [Lesson 3.3](../07_light): second order in a field that oscillates: light drives a dc current.
* [Lesson 3.16](../59_electron_transport_experiments): the nonlinear Hall voltage read with a lock-in.
* [Lesson 4.12](../50_finite_frequency): the same response at 2ω and its rectified part.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_19_bands.png)
<!-- /figures -->
