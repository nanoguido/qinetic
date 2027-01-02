# 34 · Magnon Bose–Einstein condensation and magnon Josephson effects

> **Lesson 4.14** · level 4, interactions and collisions · ⏱ 60 minutes · 🧲 magnons
> **Before:** [lesson 4.13](../51_torques_and_orbitronics) (spin-orbit torques and orbitronics) · **Next:** [lesson 4.15](../31_mean_field_bcs_hubbard) (self-consistent mean field)

## 🎯 What you will learn

* that a pumped magnon gas has a chemical potential μ, and how to compute its density n(μ, T) from the bands;
* why a strictly 2D magnon gas never condenses at T > 0, while a 3D one does above the critical density ζ(3/2)(mT/2π)<sup>3/2</sup>;
* what a film of a few layers does in between;
* how two condensates coupled through a weak link show the dc and ac Josephson effects, plasma oscillations and
  self-trapping;
* how to get the two-mode parameters (K, U) from a lattice model, and test the reduction against the full lattice
  Gross–Pitaevskii equation.

**Publications:** S. O. Demokritov *et al.*, Nature **443**, 430 (2006) (room-temperature magnon BEC in YIG);
A. Smerzi, S. Fantoni, S. Giovanazzi and S. R. Shenoy, Phys. Rev. Lett. **79**, 4950 (1997) (two-mode model);
R. E. Troncoso and Á. S. Núñez, Ann. Phys. **346**, 182 (2014); K. Nakata, K. A. van Hoogdalem, P. Simon and
D. Loss, Phys. Rev. B **90**, 144419 (2014) (magnon Josephson effects).

## 📐 The physics, step by step

*Textbook background:* L. Pitaevskii and S. Stringari, *Bose–Einstein Condensation and Superfluidity* (Oxford
University Press, 2016), Ch. 3 (the ideal Bose gas, BEC in 2D and 3D) and the chapters on the Josephson effect of
two condensates; the formulas below are collected in the docstring of `src/qinetic/analysis/bec.py`.

**1. A gas of pumped magnons.** Microwave pumping creates magnons faster than they decay; they thermalize among
themselves much faster than their number relaxes (YIG: Demokritov *et al.* 2006). On intermediate times the
occupations are Bose functions with a chemical potential μ < E<sub>min</sub>:

$$
n(\mu, T) = \sum_n\int\frac{d^2k}{(2\pi)^2}\,\frac{1}{e^{(E_n(\mathbf k) - \mu)/k_BT} - 1} .
$$

For a ferromagnet μ is conjugate to the magnon number N = SN<sub>sites</sub> − S<sup>z</sup><sub>total</sub> exactly.

**2. No BEC in 2D.** Near a parabolic minimum E = E<sub>min</sub> + k²/2m, with z = e<sup>(μ−E<sub>min</sub>)/T</sup> (ħ = k<sub>B</sub> = 1; Pitaevskii
and Stringari, Ch. 3):

$$
n_{2D} = -\frac{mT}{2\pi}\ln(1 - z) \xrightarrow{\mu\to E_{\min}} \infty .
$$

Any density can be accommodated by the thermal gas: there is no critical density and no condensate at T > 0 (the
Hohenberg–Mermin–Wagner theorem; P. C. Hohenberg, Phys. Rev. **158**, 383 (1967)). On a finite N × N grid the
"critical density" grows as (mT/π) ln N, and the condensate fraction at fixed n goes to zero as N grows.

**3. BEC in 3D.** Stack the layers with an interlayer exchange, ε<sub>z</sub> = 2J<sub>z</sub>S(1 − cos k<sub>z</sub>). Then

$$
n_{3D} = \Big(\frac{T}{2\pi}\Big)^{3/2}\sqrt{m_xm_ym_z}\;\mathrm{Li}_{3/2}(z)
\;\xrightarrow{\mu\to E_{\min}}\; n_c = \zeta(3/2)\Big(\frac{T}{2\pi}\Big)^{3/2}\sqrt{m_xm_ym_z},\qquad \zeta(3/2) = 2.612 ,
$$

is finite. Above n<sub>c</sub> the extra magnons go into the lowest mode: n<sub>0</sub> = n − n<sub>c</sub>. A film of L layers has subbands
2J<sub>z</sub>S(1 − cos nπ/L) and approaches the 3D gas as 1/L.

**4. The exact lattice reference.** For the nearest-neighbour ferromagnet E = Δ + 2|J|S(2 − cos k<sub>x</sub> − cos k<sub>y</sub>),
expanding the Bose function in powers of e<sup>−(E−μ)/T</sup> gives

$$
n = \sum_{l\ge1} e^{-l\delta/T}\big[e^{-a_l}I_0(a_l)\big]^2,\qquad a_l = 2|J|Sl/T,\quad \delta = \Delta - \mu ,
$$

with I₀ the modified Bessel function (one more factor for the stacking). `check.py` compares the grid sums with it.

**5. Two condensates and a weak link.** Condensates ψ<sub>j</sub> = √N<sub>j</sub> e<sup>iθ<sub>j</sub></sup> on the two sides of a weak link obey the
two-mode Gross–Pitaevskii equations (Smerzi *et al.* 1997; Raghavan *et al.*, Phys. Rev. A **59**, 620 (1999)):

$$
i\dot\psi_1 = (E_1 + U_1|\psi_1|^2)\psi_1 - K\psi_2,\qquad i\dot\psi_2 = (E_2 + U_2|\psi_2|^2)\psi_2 - K\psi_1 .
$$

With the imbalance z = (N₁ − N₂)/N<sub>T</sub>, the phase φ = θ₂ − θ₁ and Λ = UN<sub>T</sub>/2K:
* **dc Josephson effect:** a magnon current I = I<sub>c</sub> sin φ, I<sub>c</sub> = 2K√(N₁N₂)/ħ, i.e. a spin current ħI with no
  voltage-like bias;
* **plasma oscillations:** small z, φ oscillate at ω<sub>p</sub> = 2K√(1 + Λ);
* **self-trapping:** for Λ > Λ<sub>c</sub> = [1 + √(1 − z₀²) cos φ₀]/(z₀²/2) the imbalance never changes sign;
* **ac Josephson effect:** a field step ΔB between the two sides gives a chemical-potential difference and the current
  oscillates at ω<sub>J</sub> = √(Δμ² + 4K²) ≈ gμ<sub>B</sub>ΔB/ħ (Nakata *et al.* 2014).

**6. The parameters from the lattice.** `weak_link_chain` cuts the film into two blocks joined by bonds scaled by
`link`. Its two lowest magnon states φ<sub>±</sub> give the localized modes φ<sub>1,2</sub> = (φ<sub>+</sub> ± φ<sub>−</sub>)/√2, and

$$
K = \frac{E_- - E_+}{2},\qquad U_j = U\sum_i|\phi_j(i)|^4,\qquad U = 2K_a .
$$

U comes from the single-ion anisotropy: with S<sup>z</sup> = S − n exactly, K<sub>a</sub>(S<sup>z</sup>)² contains the quartic term
K<sub>a</sub> a<sup>†</sup>a<sup>†</sup>aa = (U/2)a<sup>†</sup>a<sup>†</sup>aa. A hard axis (K<sub>a</sub> > 0) makes the magnons repel. The full lattice GP equation,
iψ̇<sub>i</sub> = Σ<sub>j</sub>H<sub>ij</sub>ψ<sub>j</sub> + U|ψ<sub>i</sub>|²ψ<sub>i</sub>, tests the two-mode reduction.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]` | square lattice, S = 1, spins along +z | energies in units of \|J\|S |
| `[layers]` | `number = 4`: a film of four layers | without it (and the interlayer tables) the model is the 2D monolayer |
| `[[interaction]]` | J = −1 in-plane; J = −0.5 between layers 0–1, 1–2, 2–3 (`layers`, `cutoff`) | ferromagnetic exchange is negative in Qinetic |
| `[anisotropy]` | `K = 0.05`: hard axis along z, U = 2K = 0.1 | K < 0 (easy axis) makes the magnons attract |
| `[field]` | `Bz = 0.2`: magnon gap B − K(2S − 1) = 0.15 | — |
| `[bec]` | T = 0.5, a 60 × 60 torus, n(μ) at E<sub>min</sub> − μ = 0.02, 0.05, 0.25, condensate at n = 1 per cell | the grid is the system size: the 2D condensate depends on it |
| `[bec.josephson]` | 10 cells \| link 0.02 \| 10 cells, Λ = 2, z₀ = 0.005, a field step ΔB = 0.02 on the right block | z₀ small: plasma oscillations |

## ▶️ Run it

```bash
qkt check tutorials/34_magnon_bec_josephson/input.toml
qkt run tutorials/34_magnon_bec_josephson/input.toml -o results/tutorial_34      # ~5 s
python tutorials/34_magnon_bec_josephson/check.py results/tutorial_34            # ~1 min
```

**What `qkt check` tells you:** `magnons : gap = 0.15, top of the band = 9.85711`: four subbands (one per layer),
starting at the gap B − K(2S − 1).

**What `qkt run` adds:**

```
[bec] 2D magnon gas on a 60 grid: E_min = 0.15, m = 0.5, 1 minimum(a); T = [0.5]
  T = 0.5: finite-grid n_c = 0.231613; n = 1: mu = 0.14982, condensate fraction 0.7696
  [bec.josephson] 10 | link 0.02 | 10 cells: K = 0.0017901, U_1 = 0.00250363, N_T = 2.86001, Lambda = 2; omega_p = 0.00620109 (two-mode ODE 0.00620105), I_c = 0.00511971, Lambda_c(z0) = 159999; ac Josephson frequency 0.0202883 for ...
```

On the 60 × 60 torus the film holds n<sub>c</sub> = 0.23 magnons per cell in the thermal gas; with n = 1 per cell, 77 % are
in the lowest mode. This "condensate" is a finite-size effect of the 2D film: exercise 1 makes the torus bigger.
The weak link has K = 1.79 × 10⁻³ and the two-mode ODE gives ω<sub>p</sub> = 2K√3 = 6.20 × 10⁻³. With z₀ = 0.005 the
self-trapping threshold Λ<sub>c</sub> is huge (1.6 × 10⁵): Λ = 2 is deep in the oscillating regime.

**What to look at in the figure** (from `check.py`): n(μ) of the 2D and stacked lattices against the closed forms;
the condensate fraction against the grid size (2D → 0, 3D → 1 − n<sub>c</sub>/n); Josephson oscillations and self-trapping,
lattice GP against the two-mode ODE; the lattice current–phase relation against sin Δφ.

![Magnon density n(μ) of the 2D and stacked lattices against the closed forms; condensate fraction vs grid size (2D → 0, 3D → 1 − n_c/n); Josephson oscillations and self-trapping, lattice GP vs two-mode ODE; lattice current–phase relation vs sin Δφ](../../docs/images/tutorial_34_bec_josephson.png)

## 🐍 The same from Python

```python
from qinetic.analysis import bec as B
from qinetic.inputs import config as C

film = C.model_from_config(C.load("tutorials/34_magnon_bec_josephson/input.toml"))
gas = B.MagnonGas(film, N=60)              # or a periodic stacking: perpendicular=B.ferromagnetic_stacking(0.5), Nz=80
print(gas.density(0.15 - 0.02, 0.5))       # 0.1728755072475812
print(gas.critical_density(0.5))           # 0.2316130188860818 (finite 60 x 60 grid)
print(gas.condensate(1.0, 0.5))            # mu, n0, n_th, fraction
```

The Josephson part:

```python
wl = B.weak_link_chain(film, 10, 10, link=0.02)              # | weak link |; offset_right = Delta B
tm, info = B.two_mode_from_lattice(wl["H"], wl["left"], U=B.hartree_U_from_anisotropy(0.05))
tm.plasma_frequency(NT); B.TwoMode.lambda_c(z0, phi0); tm.evolve(NT, z0, phi0, t)
B.lattice_gp(wl["H"], U, B.lattice_initial(info, NT, z0, phi0), t)       # the full lattice GP equation
```

## 📏 Convergence and common mistakes

* **In 2D the grid is the sample.** A finite N × N torus always condenses at high enough n, because its lowest mode
  is discrete. The physical statement is how n<sub>c</sub> and the condensate fraction change with N.
* **3D needs Richardson.** The 3D n<sub>c</sub> converges slowly in the grid; `check.py` extrapolates from 40 and 80 points.
* **Stay dilute.** The two-mode and GP pictures need |ψ<sub>i</sub>|² ≪ 2S (Holstein–Primakoff); `check.py` reports 0.079
  magnons per site at most.
* **Λ and the link.** K is first order in the link strength; a strong link is not a Josephson junction any more.
* **Sign of the anisotropy.** `K > 0` (hard axis) makes the magnons repel (U > 0). An easy axis makes them attract
  (exercise 4).

## 🧪 From the model to a material

YIG is the magnon-BEC material: a thin film pumped by microwaves shows a condensate at the bottom of the
backward-volume band at room temperature (Demokritov *et al.* 2006). Its minima are at ±k<sub>min</sub>, set by the dipolar
interaction: lesson 4.4 builds the YIG film and its two pockets with the same `MagnonGas`. A micrometre-thick film
has many thickness modes, so its thermal gas is much closer to the 3D case of this lesson than to the 2D limit
(the film part of `check.py` shows how fast a stack of layers approaches 3D). The magnon Josephson effect has been
proposed between two such condensates separated by a weak link (Troncoso and Núñez 2014; Nakata *et al.* 2014).

## 📊 Comparison with the closed forms (`check.py`, T = 0.5 |J|S)

| quantity | Qinetic | expected |
|---|---|---|
| E<sub>min</sub>, mass | 0.15, 0.5 | B − K(2S − 1), 1/(2\|J\|S) |
| 2D n, δ/T = 0.1, 0.02 | 0.0974397, 0.160544 | same (exact lattice series) |
| 2D dn/d ln(1/δ), δ → 0 | 0.0397887 | mT/2π = 0.0397887 |
| 2D n<sub>c</sub>(400) − n<sub>c</sub>(200) | 0.0551498 | (mT/π) ln 2 = 0.0551589 |
| 2D condensate fraction at n = 0.3, N = 100 → 800 | 0.268 → 0.120 → 0.035 → 0.009 | → 0 (no BEC) |
| 3D n<sub>c</sub>/[ζ(3/2)m₃(T/2π)<sup>3/2</sup>] − 1, T = 0.01, 0.05 | 1.289 × 10⁻³, 6.559 × 10⁻³ | 1.284 × 10⁻³, 6.419 × 10⁻³ (first lattice correction) |
| 3D n<sub>c</sub>, grids 40, 80 (Richardson) | 0.0318475 | 0.031854 (lattice series) |
| 3D condensate fraction, n = 2n<sub>c</sub> | 0.499564 | 1 − n<sub>c</sub>/n = 0.5 |
| 3D T<sub>c</sub>/T<sub>c</sub><sup>par</sup> − 1, n = 0.002 | −7.29 × 10⁻³ | −7.14 × 10⁻³ |
| film subbands, L = 4 | 2 × 10⁻¹⁵ error | 2J<sub>z</sub>S(1 − cos nπ/L) |
| film → 3D: n<sub>film</sub>/n<sub>3D</sub> − 1 | 0.629 | ~2.4/L |
| KM/(link·\|J\|S), link 10⁻³ | 0.994324 | 1 + O(link) |
| lattice I(φ) − I<sub>c</sub> sin φ | 2 × 10⁻¹⁶ | 0 |
| lattice I<sub>c</sub>/2K√(N₁N₂), link 0.02 | 0.998494 | 1 |
| ω<sub>p</sub>, Λ = 2: two-mode ODE, lattice GP | 0.00620105, 0.00619794 | 2K√(1 + Λ) = 0.00620109 |
| Λ<sub>c</sub>, z₀ = 0.6, φ₀ = 0, π (ODE) | 10, 1.11111 | 10, 10/9 (Smerzi *et al.*) |
| min z at 0.8 Λ<sub>c</sub>, 1.25 Λ<sub>c</sub> (z₀ = 0.9; ODE, lattice) | −0.900, −0.899; 0.461, 0.446 | oscillation; self-trapped |
| ac ω<sub>J</sub>, ΔB = 0.02 (lattice GP) | 0.0202846 | √(Δμ² + 4K²) = 0.0202883 |
| `qkt run` [bec]: film densities, condensate fraction, K, ω<sub>p</sub>, ac frequency | = Python API | — |

```
2D n_c(400) - n_c(200) (finite grid)                          0.0551498    0.0551589  ok   ((mT/pi) ln 2: no BEC as N -> inf)
2D condensate fraction at n = 0.3, N = 100 -> 800     0.268 -> 0.120 -> 0.035 -> 0.009               ok   (-> 0)
3D condensate fraction at n = 2 n_c (Richardson)               0.499564          0.5  ok   (1 - n_c/n)
plasma frequency, Lambda = 2.0, lattice GP                   0.00619794   0.00620109  ok   (2K sqrt(1 + Lambda))
Lambda_c, z0 = 0.6, phi0 = 3.14 (ODE bisection)                 1.11111      1.11111  ok   (Smerzi et al. 1997)
ac Josephson frequency, Delta B = 0.02 (lattice GP)           0.0202846    0.0202883  ok   (sqrt(Delta mu^2 + 4K^2))
```

## ✍️ Exercises

The answers come from `qkt run` on modified copies of `input.toml` and from the Python block (T = 0.5 |J|S).

**1. No BEC in 2D, seen on the grid.** Run with `N = 120` in `[bec]` instead of 60. What happens to n<sub>c</sub>? Then
loop over N = 60, 120, 240 in Python.

<details><summary>Solution</summary>

```
  T = 0.5: finite-grid n_c = 0.286671; n = 1: mu = 0.149951, condensate fraction 0.7147
N 60 n_c 0.2316130188860818
N 120 n_c 0.2866707938319206
N 240 n_c 0.341804413419223
```

n<sub>c</sub> grows by the same amount, 0.0551, at every doubling: a logarithmic divergence, n<sub>c</sub> ∝ (mT/π) ln N. With
m = ½, T = ½: (mT/π) ln 2 = 0.0552. As N → ∞ no finite density condenses (Hohenberg–Mermin–Wagner), and the
condensate fraction at fixed n drops (0.7696 → 0.7147).
</details>

**2. The film and the monolayer.** Compare n<sub>c</sub> of the 4-layer film with a single layer (drop `[layers]` and the
interlayer exchange). Why is the log step the same?

<details><summary>Solution</summary>

```
mono N 100 n_c 0.23017616587370196
mono N 200 n_c 0.28529866188910463
mono N 400 n_c 0.340448461028053
```

The monolayer also gains 0.0551 per doubling. Only the lowest film subband (n = 0, uniform across the layers) reaches
down to E<sub>min</sub>; the other subbands are gapped by 2J<sub>z</sub>S(1 − cos nπ/L) and add a finite, N-independent density. The
infrared divergence, and with it the absence of BEC, comes from one 2D band in both cases.
</details>

**3. A larger field step.** Set `delta_B = 0.04` in `[bec.josephson]`. How does the ac Josephson frequency change?

<details><summary>Solution</summary>

```
ac Josephson frequency 0.0400999 for delta_B = 0.04
```

From 0.0202883 to 0.0400999: ω<sub>J</sub> ≈ ΔB, i.e. g μ<sub>B</sub>ΔB/ħ (Nakata *et al.* 2014), the magnon version of
ω<sub>J</sub> = 2eV/ħ. The exact form is √(Δμ² + 4K²) (`check.py`), with Δμ the chemical-potential difference of the two
condensates (ΔB minus a small shift of the modes) and K = 0.0017901 the tunnelling: the ΔB-independent 4K² matters
less and less as ΔB grows.
</details>

**4. Attractive magnons.** Set `K = -0.05` (easy axis). What does `qkt check` say, and what happens in `[bec.josephson]`?

<details><summary>Solution</summary>

```
magnons    : gap = 0.25, top of the band = 9.95711 (energy units of the input)
  T = 0.5: finite-grid n_c = 0.231613; n = 1: mu = 0.24982, condensate fraction 0.7696
RuntimeWarning: invalid value encountered in sqrt
error: ValueError: All components of the initial state `y0` must be finite.
```

The gas part is unchanged apart from the gap B − K(2S − 1) = 0.25: n<sub>c</sub> depends only on E − E<sub>min</sub>. The Josephson part
stops: with an easy axis U = 2K = −0.1 < 0 (attraction), and the input asks for Λ = UN<sub>T</sub>/2K = 2 > 0, which needs
N<sub>T</sub> < 0. An attractive condensate is unstable to collapse, so the two-mode picture does not apply. (The error
message is not explicit about this; it is reported for a future version.)
</details>

**5. Self-trapping threshold.** Use `B.TwoMode.lambda_c(z0, phi0)` for z₀ = 0.6, φ₀ = 0 and π.

<details><summary>Solution</summary>

```
Lambda_c(0.6, 0) 10.0 Lambda_c(0.6, pi) 1.111111111111111
```

Λ<sub>c</sub> = [1 + √(1 − z₀²) cos φ₀]/(z₀²/2): (1 + 0.8)/0.18 = 10 and (1 − 0.8)/0.18 = 10/9 (Smerzi *et al.* 1997). A
π-phase start self-traps at a much weaker interaction.
</details>

## 🔗 What comes next

* [Lesson 4.4](../41_dipolar_yig_film_bec): the real YIG film, two minima ±k<sub>min</sub> and the gas in both pockets.
* [Lesson 6.1](../52_time_dependent_dynamics): magnons after a pump: four-magnon thermalization into a chemical
  potential, then Gilbert relaxation.
* [Lesson 4.15](../31_mean_field_bcs_hubbard): another condensate, the Cooper pairs of a superconductor.
