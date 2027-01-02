# 05 · Second-order responses

> **Lesson 3.1** · level 3, nonlinear, light, lab · ⏱ 45 minutes · 🧲 magnons
> **Before:** [lesson 2.11](../32_hall_bar_multiterminal) (Hall bars) · **Next:** [lesson 3.2](../19_nonlinear_hall) (nonlinear Hall effect of electrons)

## 🎯 What you will learn

* what a response **quadratic** in the temperature gradient is, and why it is sorted by powers of the relaxation
  time τ (τ², τ¹, τ⁰);
* how a Berry-curvature *dipole* gives a transverse spin current in an antiferromagnet that has no linear spin
  Nernst effect;
* to predict with `qkt symmetry` which tensor components may survive, and to see that a theory can add zeros of its
  own;
* to read the `second_spin_gradient` block of `bulk.json`.

**Publication:** H. Kondo and Y. Akagi, Phys. Rev. Research **4**, 013186 (2022), Eq. (10) and Fig. 3:
J₂S = 1 (vertical bonds), J₁S = 0.1 (oblique bonds), κS = 0.01, T₀ = 0.1.

## 📐 The physics, step by step

**1. The model.** A Néel antiferromagnet on the honeycomb lattice, with one bond direction stronger than the other
two ("strain"), and an easy axis (Kondo and Akagi, Eq. (11)):

$$
H = J_2\sum_{\langle ij\rangle_2}\mathbf S_i\cdot\mathbf S_j + J_1\sum_{\langle ij\rangle_1}\mathbf S_i\cdot\mathbf S_j
- \kappa\sum_i (S^z_i)^2 ,
$$

with J₂ on the vertical bonds and J₁ on the two oblique ones. There is no DMI. With J₁ ≠ J₂ the three-fold rotation
C₃ is gone.

**2. Two magnon species.** Holstein–Primakoff on the two sublattices and a Bogoliubov transformation (Colpa,
Physica A **93**, 327 (1978)) give, at every k, two degenerate magnons of opposite spin (Kondo and Akagi, Eq. (12)):

$$
E_\uparrow(\mathbf k)=E_\downarrow(\mathbf k)=\sqrt{d^2-|\gamma(\mathbf k)|^2},\qquad d = 2J_1S+J_2S+2\kappa S ,
$$

with γ(k) the Fourier sum of the exchange over the three bonds. The two species have opposite Berry curvatures,
Ω<sub>↓</sub>(k) = −Ω<sub>↑</sub>(k). At Γ, |γ| = 2J₁S + J₂S, so the gap is √(1.22² − 1.2²) = 0.22.

**3. No linear spin Nernst effect.** The linear spin Nernst coefficient is the Bose-weighted Berry curvature
(Zyuzin and Kovalev, PRL **117**, 217203 (2016), Eq. (15); Cheng, Okamoto and Xiao, PRL **117**, 217202 (2016)):

$$
\alpha_{xy}\;\propto\;\sum_n\int\frac{d^2k}{(2\pi)^2}\,c_1\big(n_B(E_n)\big)\,\big[\Omega_{n\uparrow}-\Omega_{n\downarrow}\big],\qquad
c_1(\rho)=(1+\rho)\ln(1+\rho)-\rho\ln\rho .
$$

Without DMI, Ω<sub>↑</sub>(k) is odd in k while E is even: the integral vanishes. The function c₁ comes from the
magnetization-current correction of Matsumoto and Murakami (PRB **84**, 184406 (2011)).

**4. Second order in ∇T.** Solve the Boltzmann equation in the relaxation-time approximation,
v·∇T ∂<sub>T</sub>g = −(g − g<sub>loc</sub>)/τ (Ashcroft and Mermin, *Solid State Physics* (1976), Ch. 13), order by
order in the gradient. The first-order distribution is g₁ = −τ v<sub>x</sub>∂<sub>x</sub>T ∂<sub>T</sub>n<sub>B</sub>.
The Berry curvature acting on g₁ makes a transverse current of order τ(∂<sub>x</sub>T)². After the magnetization
current is removed, Kondo and Akagi find (their Eq. (10), ħ = k<sub>B</sub> = 1, per unit area):

$$
J^S_y=\frac{\tau(\partial_xT)^2}{T_0}\sum_n\int\frac{d^2k}{(2\pi)^2}\,c_1\big(n_B(E_n)\big)\,
\partial_{k_x}\!\Big[E_n\big(\Omega_{n\uparrow}-\Omega_{n\downarrow}\big)\Big].
$$

∂<sub>k</sub>(EΩ) is an "extended Berry-curvature dipole". It is even in k, so it survives where the linear effect
vanished. The electronic analogue is the nonlinear Hall effect of lesson 3.2.

**5. The package's convention.** Qinetic writes every second-order current as (see `engines/responses.py`)

$$
j_c = -\sum_{n=0}^{2}\tau^n\,\alpha^{(n)}_{c;ab}\,\partial_aT\,\partial_bT ,
$$

per unit cell, with spin counted in units of −ħẑ (so j = −J<sup>S</sup>/ħ). The term above is α⁽¹⁾<sub>y;xx</sub>.
τ² is the Drude term and τ⁰ the intrinsic one; both vanish here because the two species are degenerate. The
conversion to the quantity C of Fig. 3 is α⁽¹⁾<sub>y;xx</sub>/A<sub>cell</sub> = √3 C/((2π)²T₀)
(`benchmarks/kondo2022_nonlinear_spin_nernst/README.md`).

**6. Symmetry, and the zeros of the theory.** Neumann's principle says a response tensor must be invariant under every
operation of the magnetic point group (J. F. Nye, *Physical Properties of Crystals* (Oxford, 1957), Ch. 1).
`qkt symmetry` applies it. Here the dipole is a vector Λ, so the current has the shape
j = τ(Λ·∇T)(ẑ×∇T). That gives y;xx = Λ<sub>x</sub>, x;xy = −y;xx/2 (the symmetric split of ∂<sub>x</sub>T∂<sub>y</sub>T),
and y;yy = Λ<sub>y</sub> = 0: Λ points along x, perpendicular to the strong bond. With C₃
there is no invariant vector, so Λ = 0 even though Neumann's principle allows a three-fold pattern.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 1.0`, `quantum_anisotropy = false` | `false` uses the large-S gap 2κS of the paper |
| `[lattice]` | honeycomb with the vertical bond along y; `spins = [-1, 1]` | the effect is odd in the Néel vector: this choice fixes the sign |
| `[[interaction]]` × 3, `shell = 1`, `direction = [...]` | J₁ = 0.1 on the two oblique bonds, J₂ = 1.0 on the vertical one | `direction` selects bonds of one shell; the lattice itself is not deformed (a real strain: lesson 2.3) |
| `[anisotropy]` | `K = -0.01`: K(S<sup>z</sup>)² with K = −κ | K > 0 is a hard axis: the order is then unstable |
| `[calculation]` | `temperatures = [0.1, 0.2, 0.3]`, the T₀ of the paper | units of J₂S |
| `[bulk]` | `observables = ["spin"]`, `drives = ["gradient"]`, `orders = [1, 2]` | `orders = [1]` skips the second order |

## ▶️ Run it

```bash
qkt symmetry tutorials/05_second_order/input.toml -o results/tutorial_05
qkt run tutorials/05_second_order/input.toml -o results/tutorial_05      # about 5 s
python tutorials/05_second_order/check.py results/tutorial_05
```

**What `qkt check` tells you:**

```
order      : collinear (along z), S^z conserved (metric diag(+1, -1): down spins carry the hole block)
stable     : yes (min eigenvalue of H(k) = 0.02)
chern      : +0, +0  (particle bands, engine order)
magnons    : gap = 0.22, top of the band = 0.921086 (energy units of the input)
```

**What `qkt symmetry` tells you** (spin current, second order):

```
magnetic point group: 8 operations
  C2x, C2y', C2z', E, Mx', My, Mz, P'
spin current, second order (kappa_{c;ab}):
  tau^2: all components vanish
  tau^1: 3 independent (x;xy, y;xx, y;yy)
  tau^0: all components vanish
```

P′ (inversion times time reversal) is in the group: it kills the τ² and τ⁰ spin terms and leaves τ¹.

**What `bulk.json` holds** at T = 0.1 (`second_spin_gradient` → `"n=1"`, per cell):

```
T = 0.1  second_spin_gradient n=1: x;xx = -2.12689e-19  x;xy = 0.102747  x;yy = 1.01805e-16  y;xx = -0.205495  y;xy = -5.58155e-17  y;yy = 6.9265e-18
```

Symmetry allows y;yy, but it is 10⁻¹⁷: that is the zero of the dipole theory. x;xy = −y;xx/2 exactly.
The CSV has the same numbers in columns `second_n=1_y;xx`, etc.

**What to look at in `bulk_spin.png`:** the τ¹ coefficient against temperature; it grows from T = 0.1 to 0.2, then
falls (−0.205, −0.270, −0.231 per cell).

![spin-current coefficients vs temperature](../../docs/images/tutorial_05_bulk_spin.png)

## 🐍 The same from Python

```python
from qinetic import QKTGrid, responses
from qinetic.inputs import config

cfg = config.load("tutorials/05_second_order/input.toml")
g = QKTGrid(config.model_from_config(cfg), N=150)
a = responses.second_order(g, 0.1, "spin", "gradient")   # {2: tau^2, 1: tau^1, 0: tau^0}, arrays [c, a, b]
print(a[1][1, 0, 0], a[1][0, 0, 1])                      # y;xx = -0.205495, x;xy = 0.102747 (per cell)
```

Index order is [current, gradient, gradient], with x = 0 and y = 1.

## 📏 Convergence and common mistakes

* **Grids.** The bands are gapped (0.22), so the integrand is smooth: C at T₀ = 0.1 is −0.1802803 on a 30 × 30
  grid and −0.1802804 from 60 × 60 to 200 × 200.
* **Local vs transport.** At τ¹ the package removes the curl of the magnetization carried by the τ-linear
  distribution (`tau1_magnetization = true`, following `transport`). That is what Eq. (10) computes.
  `tau1_magnetization = false` gives the local current, a different quantity (exercise 3).
* **Which sign is the paper's?** Spin is counted in units of −ħẑ, and the current sign convention is
  j = −α∂T∂T. The mapping to Kondo and Akagi is in the benchmark README; the paper's text states the opposite flow
  direction from its Eq. (10) and Fig. 3, and Qinetic follows the equation.
* **K > 0 is a hard axis.** `K = 0.01` makes `qkt check` stop with "the magnon Hamiltonian is not positive".

## 🧪 From the model to a material

The parameters are in units of J₂S. For a real magnet add `[units] energy_meV = ...` and give J, K and T in physical
units (lesson 1.2). Kondo and Akagi call this a "strain-tunable" spin current: moving the strong bond to another
direction rotates Λ by ±120° (checked in `benchmarks/kondo2022_nonlinear_spin_nernst`). The current needs a
detector: a transverse spin current piles up spin at the edges of a bar (lesson 3.8), and a response quadratic in
∇T appears at twice the heating frequency in a lock-in measurement (lesson 3.9).

## 📊 Comparison with the publication (`check.py`)

| T0 (units of J2 S) | 0.1 | 0.2 | 0.3 |
|---|---|---|---|
| C of Fig. 3, Qinetic | −0.18028 | −0.47309 | −0.60792 |
| Eq. (10) | −0.18028 | −0.47309 | −0.60792 |

Agreement to 1e-12 (the bands are gapped, the grid N = 150 is converged); Fig. 3 shows about −0.18 at J1 S = 0.1.
C is α⁽¹⁾_{y;xx} per unit area, in the paper's length unit (√3 nearest-neighbour distances), times (2π)² T0.
`check.py` also verifies the zeros: the other τ¹ components, the τ² and τ⁰ terms (the two magnon species are
degenerate, Eq. 12) and the linear spin Nernst effect (no DMI).

```
C (Fig. 3 quantity) at T0 = 0.1            -0.18028     -0.18028  ok   (Eq. (10))
C at T0 = 0.1, read off the figure         -0.18028        -0.18  ok   (Fig. 3, J1 S = 0.1)
x;xy / y;xx + 1/2 at tau^1 (every T)    5.55112e-17            0  ok   (Eq. (10): a dipole vector, -1/2)
```

## ✍️ Exercises

1. **Restore C₃.** Set `J = 1.0` on all three bonds. What does `qkt symmetry` allow at τ¹, and what does the run give?
   <details><summary>Solution</summary>The group grows to 24 operations (C3z among them). <code>qkt symmetry</code>
   still allows one τ¹ component, a three-fold pattern: "x;xy; y;xx = x;xy; y;yy = − x;xy". The run gives
   y;xx ≈ 10⁻¹⁷: a dipole is a vector, and C₃ leaves no invariant vector. The gap grows to 0.347
   (√(3.02² − 3²)).</details>
2. **Flip the Néel vector.** `spins = [1, -1]`. What happens to α⁽¹⁾<sub>y;xx</sub>?
   <details><summary>Solution</summary>It changes sign: +0.205495 at T = 0.1 (and +0.269627, +0.230981 at 0.2,
   0.3), with x;xy = −0.102747. The current is odd in the Néel vector: the two species exchange their spin.</details>
3. **Local vs transport current.** Add `tau1_magnetization = false` to `[bulk]`. Compare with the default.
   <details><summary>Solution</summary>y;xx = +0.424288, +0.226016, +0.100181 per cell at T = 0.1, 0.2, 0.3,
   against −0.205495, −0.269627, −0.230981. Opposite sign and a different T dependence: the local current contains
   the curl of a magnetization, which does not flow out of the sample. Eq. (10) is the transport current.</details>
4. **Fig. 3 from Python.** Change J₁ on both oblique bonds (`cfg["interaction"][0]["J"]` and `[1]`) and compute C
   for J₁S = 0, 0.05, 0.1, 0.3, 0.5, 1.0, 1.5 at T₀ = 0.1. Where does it change sign?
   <details><summary>Solution</summary>C = 0, −0.17354, −0.18028, −0.12315, −0.07361, 0, +0.03292
   (C = α⁽¹⁾<sub>y;xx</sub> (2π)² T₀ /(√3 A<sub>cell</sub>), A<sub>cell</sub> = 3√3/2). It vanishes at J₁ = 0 (isolated dimers) and at
   J₁ = J₂ (C₃), and changes sign there: negative for J₁ < J₂, positive beyond. Fig. 3 shows a minimum of about
   −0.18 near J₁S = 0.1 and about +0.03 at 1.5.</details>
5. **The band from two numbers.** Predict the gap and the top of the band from step 2, with |γ| between
   J₂S − 2J₁S and J₂S + 2J₁S. Then try `K = 0.01`.
   <details><summary>Solution</summary>Gap √(1.22² − 1.2²) = 0.22; top √(1.22² − 0.8²) = 0.9211, as
   <code>qkt check</code> prints (0.921086). With K = +0.01, d = 1.18 < |γ(0)| = 1.2: the check stops with
   "the magnon Hamiltonian is not positive (min eigenvalue -0.02)".</details>

## 🔗 What comes next

* [Lesson 3.2](../19_nonlinear_hall): the same τ¹ dipole for electrons, the nonlinear Hall effect.
* [Lesson 3.9](../15_lockin_2omega): how a response quadratic in ∇T is measured, at 2ω with a lock-in.
* [Lesson 2.1](../03_spin_nernst): the linear spin Nernst effect, when the DMI is on.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_05_bands.png)

**`bulk_spin.png`**: spin-current coefficients vs temperature (qkt run, [bulk])

![spin-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_05_bulk_spin.png)
<!-- /figures -->
