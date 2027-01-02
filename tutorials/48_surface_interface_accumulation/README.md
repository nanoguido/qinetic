# 48 · Accumulation at surfaces and interfaces

> **Lesson 4.10** · level 4, interactions and collisions · ⏱ 60 minutes · 🧲 magnons + ⚡ electrons
> **Before:** [lesson 4.9](../37_afm_collisions) (collisions in a Néel antiferromagnet) · **Next:** [lesson 4.11](../49_bethe_salpeter_bound_states) (two-particle problems)

## 🎯 What you will learn

* to follow a bulk current (spin Hall, spin Nernst, thermal Hall, a temperature gradient) to the edge of a sample;
* the drift-diffusion equations with a relaxation length and the three standard boundary conditions (open, sink,
  interface);
* to get σ, χ, the source and τ<sub>s</sub> of a magnet from the engine, and the magnon spin Nernst accumulation of an
  antiferromagnet;
* when drift-diffusion is enough and when the kinetic ribbon is needed; what a cut through a finite sample measures
  at second order.

**Publications:** S. Zhang, Phys. Rev. Lett. **85**, 393 (2000); T. Valet and A. Fert, Phys. Rev. B **48**, 7099
(1993); Y.-T. Chen *et al.*, Phys. Rev. B **87**, 144411 (2013), Eq. (9); L. Liu *et al.*, Phys. Rev. Lett. **106**,
036601 (2011); H. Zhang and R. Cheng, Phys. Rev. Applied **16**, 034035 (2021), Eqs. (5), (8).

## 📐 The physics, step by step

*Background:* the review A. Manchon *et al.*, Rev. Mod. Phys. **91**, 035004 (2019) (the same equations for
spin-orbit torques); drift-diffusion with interfaces in Valet and Fert (1993).

**1. Drift-diffusion.** A source current j<sub>src</sub> flows along y towards a surface. The density it carries
(spin, orbital angular momentum, heat, charge), with potential φ, conductivity σ, susceptibility χ and relaxation
time τ<sub>s</sub>, obeys

$$
j = -\sigma\,\partial_y\varphi + j_{\rm src},\qquad \partial_y j = -\frac{\chi\varphi}{\tau_s}
\quad\Rightarrow\quad \varphi'' = \frac{\varphi}{\lambda^2},\qquad \lambda = \sqrt{\frac{\sigma\tau_s}{\chi}} = \sqrt{D\tau_s}.
$$

**2. Boundary conditions.**
* open surface: n·j = 0;
* leak into a reservoir (spin sink, heat bath): n·j = Gφ;
* interface: the current is continuous and j = G(φ₁ − φ₂) (Valet and Fert 1993).

**3. Closed forms.** A bar of width W with open faces (Zhang 2000):

$$
\varphi(y) = \frac{j_{\rm src}\lambda}{\sigma}\,\frac{\sinh(y/\lambda)}{\cosh(W/2\lambda)} .
$$

A conserved charge (λ → ∞) gives the Hall voltage j<sub>src</sub>W/σ. A film of thickness d on a perfect sink passes
j<sub>int</sub>/j<sub>SH</sub> = 1 − sech(d/λ) (Liu et al. 2011). A Pt film on a magnetic insulator gives the spin
Hall magnetoresistance of Chen et al. (2013), Eq. (9). `AC.solve_stack` solves any stack of layers with these
conditions.

**4. Coefficients from the engine.** For magnons, `AC.bulk_channels` gives χ and σ for the pair (μ, T) from the
Boltzmann sums (per unit area), `AC.spin_lifetime` gives τ<sub>s</sub> from a relaxation channel (Gilbert damping
here), and the source is a bulk response (the spin Nernst α<sub>xy</sub>∂<sub>x</sub>T). This is the coupled magnon
chemical potential and temperature of L. J. Cornelissen *et al.*, Phys. Rev. B **94**, 014412 (2016), and the magnon
spin Nernst accumulation of Zhang and Cheng (2021), Eq. (8). The orbital channel follows D. Go and H.-W. Lee, Phys.
Rev. Research **2**, 013177 (2020).

**5. Beyond drift-diffusion.** When the accumulation relaxes at the momentum rate, λ is about one mean free path
and the gradient expansion behind step 1 fails. The kinetic ribbon (`check_microscopic.py`) solves the Boltzmann
equation of a finite strip without it and tests drift-diffusion against it. At second order in ∇T, the net current
through a cut of a finite sample contains edge terms that the bulk local formula does not (`check_strained_cut.py`).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]` | Néel antiferromagnet on the honeycomb lattice (`examples/afm_honeycomb.toml`), `a1` along x | ribbons need a1 along x |
| `[[interaction]]` | `J = 1.0` (shell 1), Kane–Mele DMI `D = 0.3` (shell 2) | |
| `[anisotropy]` | `K = -0.1` | |
| `[calculation]` | `temperatures = 1.0` | energies in J₁, lengths in the nearest-neighbour distance |

The scripts add what they need: `check.py` a Gilbert damping α = 0.01 for τ<sub>s</sub> and the ferromagnet of
`examples/fm_honeycomb.toml` for the orbital channel; `check_microscopic.py` the ferromagnetic ribbon;
`check_strained_cut.py` the bond strain J<sub>y</sub> = J₁(1 + u), u = ±0.1 (the commented `[[interaction]]` with
`direction = [0, 1]`).

## ▶️ Run it

```bash
qkt check tutorials/48_surface_interface_accumulation/input.toml
python tutorials/48_surface_interface_accumulation/check.py      # about 7 min (12 cores), mostly the ribbons
```

`check.py` also runs `check_microscopic.py` (about 1 min) and `check_strained_cut.py` (about 6 min); it writes
`ribbon_kinetic.json` and `strained_cut.json` into `results/tutorial_48`.

**What `check.py` prints** (excerpt of the main table; the ribbon and strained-cut tables come first):

```
AFM (T = 1.0, tau = 2.0, Gilbert alpha = 0.01): chi_s = 0.13739, sigma_s = 0.25953, tau_s = 18.04, lambda_m = 5.837 a, alpha_xy = -0.0079953, s_edge = -0.024688 per d_xT
...
mu_s/e at the edge (uV), W = 10 nm                                   14.9619      14.9619  ok   (2 l theta j_c tanh(W/2l)/sigma)
film -> sink, G = 1e+15 S/m^2: j_int / j_SH                         0.371339     0.371339  ok   (eta (cosh - 1)/(sinh + eta cosh))
perfect sink: j_int / j_SH                                          0.861701     0.861701  ok   (Liu et al. 2011: 1 - sech(d/l))
SMR maximum at d (nm)                                                    3.5          3.5  ok   (Chen et al. 2013)
magnon spin Nernst: s(W/2) / (alpha_xy lambda chi / sigma) tanh(W/2 lambda)   -0.0246882   -0.0246882  ok   (Zhang and Cheng 2021, Eq. 8)
Gilbert spin lifetime >> momentum time (diffusive regime)   tau_s = 18.04, tau = 2.0   ok
FM honeycomb: orbital Seebeck source finite                 j_L / d_yT = -0.07807, lambda_L = 3.51 a   ok

all checks pass
```


![Drift-diffusion against closed forms, spin Hall magnetoresistance, magnon spin and orbital accumulation](../../docs/images/tutorial_48_surface_interface_accumulation.png)

**What to look at.** Left: the open-bar profile for λ = 1.5 nm (spin) and 50 nm (orbital): solver lines on the closed
form (dots). Middle: the spin Hall magnetoresistance against the Pt thickness, with its maximum near 2λ. Right: the
magnon spin accumulation of the Néel antiferromagnet (Gilbert λ<sub>m</sub>) and the magnon L<sup>z</sup>
accumulation of the ferromagnet, in units of their relaxation lengths.

![Kinetic ribbon against drift-diffusion](../../docs/images/tutorial_48_ribbon_kinetic.png)

![Net second-order heat current through a cut of the strained antiferromagnet](../../docs/images/tutorial_48_strained_cut.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic.engines import accumulation as AC, lifetimes as LT

sig_c, lam, theta, jc, W = 2e6, 1.5e-9, 0.1, 1e11, 10e-9       # Pt-like: S/m, m, -, A/m^2, m
bar = AC.solve_stack([AC.Layer(W, 0.5 * sig_c, lam, theta * jc)])   # open faces: phi = mu_s/e
print(bar.phi(W)[0] * 1e6)                                       # 14.9619 (µV)
# st = AC.solve_stack([AC.Layer(d1, s1, l1, j_sh), AC.Layer(d2, s2, l2)], interfaces=[G], top=0.0)
# bc = AC.bulk_channels(grid, T, tau)                 Boltzmann chi, sigma for (mu, T); per unit area
# tau_s = AC.spin_lifetime(grid, T, LT.gilbert_rates(grid, alpha))
```

## 📏 Convergence and common mistakes

* **λ against the mean free path.** Drift-diffusion gets the accumulated amount exactly (continuity) but, when the
  accumulation relaxes at the momentum rate, makes the layer about 1.5 times too thin. Use it when τ<sub>s</sub> ≫ τ
  (Gilbert damping, `check.py`).
* **Finite differences.** σ<sub>s</sub> from the engine's `zeeman` drive uses finite-difference ∂<sub>k</sub>N₀: it
  agrees with `bulk_channels` to 9 × 10⁻⁵ at N = 60, not to machine precision.
* **Units.** The closed-form tests are in SI (S/m, m, A/m²); the engine coefficients are per unit area in lattice units.
  Do not mix them in one stack.
* **Local current conventions.** At second order the ribbon's local current (a pair current assigned to its first
  site) is not C₃ covariant: it gives Δ(u = 0) = +0.0014, larger than the bulk Δ itself (see the strained cut below).

## 🧪 From the model to a material

The Pt numbers of `check.py` (σ = 2 × 10⁶ S/m, λ<sub>s</sub> = 1.5 nm, θ<sub>SH</sub> = 0.1) give μ<sub>s</sub>/e ≈ 15 µV
at the edge of a 10 nm film at j<sub>c</sub> = 10¹¹ A/m², the scale of Kerr and SMR experiments. An orbital length of
tens of nm, as proposed for light metals, spreads the accumulation much further (left panel; see also lesson 3.17). For magnets, `experiments.edge_accumulation` (lesson 3.8) turns the same coefficients into the
voltage of Pt side contacts.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| spin Hall accumulation profile, open bar | closed form to 2·10⁻¹⁶ | Zhang (2000) |
| μ_s/e at the edge (Pt-like, W = 10 nm) | 14.9619 µV | 2λθ_SH j_c tanh(W/2λ)/σ |
| spin current into a perfect sink, d = 4 nm | 0.861701 j_SH | 1 − sech(d/λ) (Liu *et al.* 2011) |
| SMR Δρ₁/ρ, d = 0.5–15 nm | Eq. 9 to 5·10⁻⁷ | Chen *et al.* (2013) |
| magnet \| Pt side contacts, μ(y) | `edge_accumulation.solve` to 6·10⁻¹⁶ | Zhang and Cheng (2021), Eq. 5 |
| χ_s, σ_s, κ_yy from `bulk_channels` | engine values to 10⁻¹⁰ | `edge_accumulation`, `lifetimes.drude_tensor` |
| σ_s against the engine's 'zeeman' Drude | 9·10⁻⁵ (finite-difference ∂_k N₀, N = 60) | `responses.linear` |
| magnon spin Nernst accumulation (Néel AFM, Gilbert τ_s = 18.0, λ_m = 5.8 a) | edge value and sum rule exact | Zhang and Cheng (2021), Eq. 8 |
| orbital Seebeck source of the AFM | 1.5·10⁻¹⁵ | 0 by PT |

<details><summary><b>Kinetic ribbon</b> (<code>check_microscopic.py</code>): drift-diffusion against the Boltzmann ribbon</summary>

The ferromagnetic ribbon has T = T₀ + g y across it. The kinetic ribbon (relaxation at 1/τ, no gradient expansion) is
compared with the coupled (μ, T_m) drift-diffusion of the same bands.

| τ (λ of the two modes) | interior current / bulk | Σ δρ / (τ j) per edge | edge value, kinetic / DD | decay length, kinetic / DD |
|---|---|---|---|---|
| 2 (0.80, 1.53 a) | 1.000000 | 1.000 | 0.75 (spin), 0.90 (heat) | 1.74, 1.62 |
| 6 (2.41, 4.58 a) | 1.000000 | 1.000 | 0.65 (spin), 0.75 (heat) | 1.46, 1.47 |

The bulk current is the exact one at this τ (`analysis.gradient_expansion`). The Boltzmann (intraband) value is
4.6% (spin) and 11% (heat) lower at τ = 2, and 0.5% and 1.5% lower at τ = 6. Drift-diffusion uses the exact current
as its source and the Boltzmann σ and χ.

Here the accumulation relaxes at the momentum rate, so λ is about one mean free path. Drift-diffusion then gets the
accumulated amount exactly (continuity) but makes the layer about 1.5 times too thin. Use it when τ_s ≫ τ (Gilbert
damping, `check.py`).
</details>

<details><summary><b>Net heat through a cut of a strained antiferromagnet</b> (<code>check_strained_cut.py</code>)</summary>

The question is whether the net second-order heat flow through a cut measures Δ = κ_x;yy − κ_y;xy of the bulk local
formula. Strain u on the y bond opens Δ: it is odd in u and zero with C₃. Ribbons in two directions are solved
exactly in τ (T = 1, τ = 2), with W → ∞ from N_y = 120 and 200. Values are per cell, in the sign of κ⁽ⁿ⁾.

| route | Δ(u = +0.1) | Δ(−0.1) | Δ(0) | odd part |
|---|---|---|---|---|
| bulk, Weyl local current | −0.00111 | +0.00099 | 0 | −0.00105 |
| zigzag ribbon (0°), interior | +0.00257 | −0.00032 | +0.00137 | +0.00145 |
| zigzag ribbon (60°), interior | −0.00033 | +0.00310 | +0.00136 | −0.00172 |
| 0° ribbon, net current through the cut | −0.702 | −0.135 | −0.416 | −0.283 |
| 60° ribbon, net current through the cut | +2.80 | +1.50 | +2.15 | +0.653 |

Δ is obtained from one ribbon coefficient and the totally symmetric part S, which a heater or grating measures
without edges (`delta_from_ribbon`).

What the numbers say:

- **The interior is the bulk local current.** It matches the bulk to 10⁻⁶. The net current equals interior + ½ d(J_top − J_bottom)/dT to 10⁻⁶ (`analysis.ribbon_edge_decomposition`).
- **The net current is dominated by the edges.** The edge term is of the size of the Drude current. For example, at u = +0.1 the 0° ribbon has interior 0.979 and net 0.509. Its u-odd part is 270–620 times Δ, and it changes with the ribbon direction.
- **The correction is a boundary term, not a bulk quadrupole.** It is d/dT of the first-order currents along the edges, a boundary accumulation of the linear edge response, and it depends on the edge.
- **Δ is below the convention ambiguity of the local density.** The ribbons assign a pair current to its first site. This convention is not C₃-covariant: it gives Δ(u = 0) = +0.0014, larger than the bulk Δ itself.
- **Δ is not seen by heat deposition either.** Only S deposits heat.
- **Conclusion.** The bulk value is defined only with the covariant (midpoint) local current. A cut through a finite sample does not measure it. It reproduces the bulk numbers (Δ(0.1) = −0.0011).
</details>

## ✍️ Exercises

1. **Narrow and wide bars.** For the Pt-like bar, compute μ<sub>s</sub>/e at the edge for W = 2, 5, 10 and 50 nm.
   When does it saturate?
   <details><summary>Solution</summary>

| W (nm) | 2 | 5 | 10 | 50 |
|---|---|---|---|---|
| μ<sub>s</sub>/e at the edge (µV) | 8.7417 | 13.9666 | 14.9619 | 15.0000 |

The solver equals the closed form 2λθj<sub>c</sub> tanh(W/2λ)/σ at every width. It saturates at 2λθj<sub>c</sub>/σ = 15 µV
once W ≫ 2λ = 3 nm: a wide bar is two independent edges, each a few λ deep.

</details>

2. **Sink efficiency.** Compute j<sub>int</sub>/j<sub>SH</sub> into a perfect sink for d = 1, 2, 4 and 10 nm, and into a
   20 nm sink layer (λ = 1 nm) through an interface of conductance G = 10¹³ … ∞ S/m² (d = 4 nm).
   <details><summary>Solution</summary>

Perfect sink: j<sub>int</sub>/j<sub>SH</sub> = 0.187372, 0.507057, 0.861701 and 0.997455 for d = 1, 2, 4 and 10 nm, equal
to 1 − sech(d/λ). Through an interface into the 20 nm sink layer (d = 4 nm): 0.012731 (G = 10¹³ S/m²), 0.104286
(10¹⁴), 0.371339 (10¹⁵) and 0.519015 (G = ∞). A finite sink layer with its own spin accumulation passes less than the
perfect sink (0.519 against 0.862), and a poor interface throttles the current further.

</details>

3. **Where is the SMR largest?** Find the thickness of the SMR maximum for λ<sub>s</sub> = 1.5 nm.
   <details><summary>Solution</summary>

On a 0.5–15 nm grid of 30 points the largest Δρ₁/ρ is 1.08140 × 10⁻³, at d = 3.50 nm, about 2.3λ<sub>s</sub>. Thinner
films cannot build up a spin accumulation; thicker ones dilute the interface effect in a larger bulk conductance.

</details>

4. **Magnon relaxation length.** For the Néel antiferromagnet at T = 1, τ = 2, compute τ<sub>s</sub> and λ<sub>m</sub> for
   Gilbert α = 0.005, 0.01 and 0.02. How does λ<sub>m</sub> scale with α?
   <details><summary>Solution</summary>

| α | τ<sub>s</sub> | λ<sub>m</sub> (a) |
|---|---|---|
| 0.005 | 36.072 | 8.2548 |
| 0.01 | 18.036 | 5.8371 |
| 0.02 | 9.018 | 4.1274 |

χ<sub>s</sub> = 0.13739 and σ<sub>s</sub> = 0.25953 do not depend on α. τ<sub>s</sub> ∝ 1/α, so λ<sub>m</sub> = √(σ<sub>s</sub>τ<sub>s</sub>/χ<sub>s</sub>)
∝ α<sup>−1/2</sup>: halving α makes the accumulation layer √2 thicker. The source, the spin Nernst coefficient
α<sub>xy</sub> = −0.0079953 per area, is the same for all three.

</details>


## 🔗 What comes next

* [Lesson 3.8](../14_edge_accumulation): the edge accumulation read out by Pt contacts.
* [Lesson 4.13](../51_torques_and_orbitronics): spin and orbital accumulations as torques.
* [Lesson 4.11](../49_bethe_salpeter_bound_states): from one quasiparticle to two.
