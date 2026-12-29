# 50 · Finite-frequency responses: optical conductivity, AC Hall, magnetic resonance, nonlinear Hall at 2ω

**Goal:** go beyond DC. Drive the system at frequency ω and get the complex response: Drude peak, interband
absorption, the AC Hall conductivity, antiferromagnetic resonance, the two-magnon continuum, and the nonlinear Hall
current at 2ω.

**Physics** (`qinetic.engines.ac_response`).
* **One kinetic equation, every frequency.** A uniform field F e^{−iωt} enters the Liouville equation of the DC
  engines through the same drift term −½{O, D_k N₀} (length gauge). In the eigenbasis it is solved exactly,
  N₁ = S / (iL_qp − iω + Γ_qp). The band-diagonal part gives the Drude term D/(1/τ − iω); the coherences give the
  interband Kubo formula with the band-resolved velocity matrix elements (para-unitary for BdG). Its antisymmetric
  part is the AC Hall conductivity σ_xy(ω).
* **Exact checks.** The response depends on ω only through ω + iγ, so a closed form evaluated at the complex frequency
  is an exact reference for the broadened curve. Every pole carries the weight (π/2) Re(numerator) on (0, ∞), so the
  tight-binding f-sum rule is checked exactly. Kramers–Kronig relates Re and Im.
* **Magnons.** Drives `zeeman` (field gradient: spin conductivity) and `force` (Luttinger potential: heat) work at
  finite ω as well. With the vacuum part of the Bose function, pairs of magnons are created out of the ground state:
  the two-magnon (Raman/THz) continuum of `susceptibility(g, ω, T, vertex)`. One-magnon absorption (AFMR) comes from
  the transverse spin susceptibility of the linear spin waves, `magnetic_susceptibility`.
* **Second order.** E(t) = E e^{−iωt} + c.c. gives currents at 2ω and at zero frequency (rectification). Below the
  interband gap the Berry-curvature-dipole current is τχ⁽¹⁾/(1 − iωτ) at 2ω and τχ⁽¹⁾/(1 + ω²τ²) rectified
  (Sodemann–Fu); `second_order_ac` also solves the full problem at finite ω and τ, for the electric, Zeeman and
  thermal (Luttinger) drives and with a mode-resolved τ_n(k).
* **Final-state interactions.** Two magnons created together attract each other. `susceptibility(...,
  interaction=...)` sums a separable pair interaction to all orders (ladder, Tamm–Dancoff); for the B1g Raman line
  of the square-lattice Néel AFM, `square_afm_b1g_ladder` gives the kernel of Canali–Girvin and Chubukov–Frenkel.
  The peak moves from the bare van Hove edge 8JS down to ≈ 2.8 J (S = ½).
* **AC thermal Hall.** The Kubo heat current contains the curl of the energy magnetization.
  `linear_ac(..., magnetization=True)` adds the static correction of the DC engine (`hall_transport`); at ω → 0 it
  is the Matsumoto–Murakami κ_xy. At finite ω this is a stated prescription (the magnetization follows ψ(t)).

**References:**
* L. A. Falkovsky and A. A. Varlamov, Eur. Phys. J. B **56**, 281 (2007); T. Stauber, N. M. R. Peres and A. K. Geim,
  PRB **78**, 085432 (2008): optical conductivity of graphene, σ₀ = e²/4ħ (spin and valley)
* W.-K. Tse and A. H. MacDonald, PRL **105**, 057401 (2010); V. P. Gusynin, S. G. Sharapov and J. P. Carbotte,
  J. Phys.: Condens. Matter **19**, 026222 (2007): massive Dirac σ_xx(ω) and σ_xy(ω)
* P. F. Maldague, PRB **16**, 2437 (1977): tight-binding f-sum rule
* C. Kittel, Phys. Rev. **82**, 565 (1951); F. Keffer and C. Kittel, Phys. Rev. **85**, 329 (1952): antiferromagnetic
  resonance
* P. A. Fleury and R. Loudon, Phys. Rev. **166**, 514 (1968); A. V. Chubukov and D. M. Frenkel, PRB **52**, 9760
  (1995): two-magnon light scattering
* I. Sodemann and L. Fu, PRL **115**, 216806 (2015): nonlinear Hall effect at frequency ω (Berry curvature dipole)
* C. M. Canali and S. M. Girvin, PRB **45**, 7127 (1992); A. V. Chubukov and D. M. Frenkel, PRB **52**, 9760
  (1995): two-magnon Raman line with final-state interactions
* R. Matsumoto and S. Murakami, PRL **106**, 197202 (2011); T. Qin, Q. Niu and J. Shi, PRL **107**, 236601 (2011):
  magnetization currents of the thermal Hall effect

## Run

```bash
qkt check tutorials/50_finite_frequency/input.toml
qkt run tutorials/50_finite_frequency/input.toml -o results/tutorial_50     # the [ac] table: ac.json, ac.csv, ac.png
python tutorials/50_finite_frequency/check.py results/tutorial_50           # ~5 min on 12 cores (grids up to 960 x 960)
python tutorials/50_finite_frequency/check_extended.py results/tutorial_50  # ~20 min: final-state interactions, AC thermal Hall, thermal 2nd order
```

## Input

`input.toml` holds graphene (spinless, t = 1, μ = 0.25t) and an `[ac]` table, which `qkt run` evaluates:

```toml
[ac]
omega = {start = 0.0, stop = 1.5, num = 151}   # frequencies (may carry units, "1.2 THz")
gamma = 0.02                                   # interband broadening; tau (Drude) defaults to 1/gamma
drives = ["electric"]                          # electric, zeeman (field gradient), force (thermal)
observables = ["charge"]                       # charge, heat, spin, ...
orders = [1]                                   # 2: coefficients at 2 omega and rectified
N = 301
```

`ac.csv` has one row per (T, drive, observable, order, ω): Re/Im of σ_xx … σ_yy and of the Hall coefficient (order
1, plus `re_hall_transport` with the magnetization correction for thermal drives), or Re/Im χ^{2ω}_{c;ab} and χ⁰_{c;ab}
(order 2), in the units of `[bulk]` for the same drive. The Haldane model, the antiferromagnet and the
nonlinear-Hall model of tutorial 19 are set in `check.py`. From Python:

```python
from qinetic.engines import ac_response as AC
g = QKTGrid(model, N=600)
out = AC.linear_ac(g, omegas, T, tau, observable="charge", drive="electric", gamma=None)
out["sigma"], out["drude"], out["interband"], out["hall"], out["drude_weight"], out["weights"]
AC.linear_ac(g, omegas, T, tau, observable="spin", drive="zeeman")         # magnon spin conductivity
AC.fsum_rule(g, T, a=0); AC.kramers_kronig(omegas, re_sigma, omega_eval)
AC.susceptibility(g, omegas, T, vertex_model, gamma=0.03)                 # two-magnon continuum
chi, modes = AC.magnetic_susceptibility(spin_model, omegas, gamma=0.01)   # AFMR, per spin (bdg = true model)
AC.second_order_ac(g, omega, T, tau, E=(1, 0))                            # J(2w), J(0); method="series"
AC.second_order_ac(g, omega, T, tau_nk, gradT, drive="force")             # thermal drive, tau_n(k) array
AC.susceptibility(g, omegas, T, fl, interaction=AC.square_afm_b1g_ladder(fl, S))   # final-state interactions
AC.linear_ac(g, omegas, T, tau, "heat", "force", magnetization=True)["hall_transport"]
```

## Reference figure

![Finite-frequency responses](../../docs/images/tutorial_50_finite_frequency.png)

(a) Graphene at μ = 0.25t: the Drude peak, the interband step at 2μ (Pauli blocking), and Im σ. The Dirac result
(dotted) holds at low ω; the lattice conductivity rises toward the van Hove point at 2t. (b) Haldane model: AC Hall
conductivity σ_xy(ω)/σ_xy(0) against Tse–MacDonald artanh(x)/x. (c) Néel antiferromagnet in a field: each AFMR
branch absorbs one circular polarization; inset: the B1g two-magnon continuum, peaked at its van Hove edge.
(d) Nonlinear Hall current at 2ω and rectified, against Sodemann–Fu.

## Comparison (`check.py`)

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

The interband conductivity of the lattice rises above the Dirac value as ≈ 1 + 0.14(ω/t)² toward the van Hove point
at 2t. The lattice reference in `check.py` reproduces it exactly; the Dirac rows are checked to 0.02σ₀ for that
reason. The full nonlinear-Hall solution differs from Sodemann–Fu by the next order in 1/(τΔ) and ω/Δ (Δ the
interband energy at the Fermi surface): 3·10⁻⁴ at ω = 0 and 2·10⁻³ at ωτ = 2 for τ = 100, independent of
the grid.

## Extended checks (`check_extended.py`)

![Final-state interactions, AC thermal Hall, thermal second order](../../docs/images/tutorial_50_extended.png)

(a) B1g two-magnon line of the S = ½ square AFM, bare and with final-state interactions, against the mesh ladder of
tutorial 49. (b) AC thermal Hall coefficient of the Owerre ferromagnet (tutorial 02), Kubo and transport.
(c) Thermal second order of the Néel honeycomb AFM at 2ω and rectified, constant τ and τ_n(k).

| quantity | Qinetic | reference |
|---|---|---|
| B1g peak with final-state interactions, S = ½, Fleury–Loudon (LSWT) vertex | 2.816 J (k grid 300², γ = 0.02J) | 2.814 J, mesh ladder (`SquareAFMRaman`, tutorial 49) |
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

## Try next

* `AC.linear_ac(g, w, T, tau=lifetimes)`: mode-resolved τ_n(k) from tutorial 47 in the Drude peak.
* `observable="spin", drive="force"` on the model of tutorial 03: the AC spin Nernst coefficient.
* `orders = [1, 2]` and `drives = ["force"]` in `[ac]` on `examples/afm_honeycomb.toml`: the thermal response at 2ω.
* `second_order_ac(..., E=(1, 1j))`: circular polarization, the rectified current changes.
