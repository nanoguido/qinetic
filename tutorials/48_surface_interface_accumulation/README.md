# 48 · Accumulation at surfaces and interfaces

**Goal:** follow a bulk current to the edge of a sample. Find what piles up there (spin, orbital angular momentum,
heat, charge), how far it spreads, and what crosses an interface.

**Physics.** A source current j_src (spin Hall, spin Nernst, thermal Hall, a temperature gradient) meets a surface. The
density it carries piles up, relaxes and diffuses back over λ = √(Dτ_s):

    j = −σ ∂_yφ + j_src,     ∂_y j = −χφ/τ_s,     φ'' = φ/λ²

The boundary conditions are the standard ones:
- open surface: n·j = 0;
- leak into a reservoir (spin sink, heat bath): n·j = Gφ;
- interface: the current is continuous and j = G(φ₁ − φ₂).

With open faces, φ(y) = (j_src λ/σ) sinh(y/λ)/cosh(W/2λ). A conserved charge (λ → ∞) gives the Hall voltage. The
engine supplies σ, χ, the source and τ_s for magnons (`engines.accumulation`).

**Publications:**
- S. Zhang, PRL **85**, 393 (2000): spin Hall accumulation.
- T. Valet and A. Fert, PRB **48**, 7099 (1993): drift-diffusion with interfaces.
- A. Manchon *et al.*, RMP **91**, 035004 (2019): the same equations for spin-orbit torques.
- Y.-T. Chen *et al.*, PRB **87**, 144411 (2013), Eq. 9: spin Hall magnetoresistance.
- L. Liu *et al.*, PRL **106**, 036601 (2011): spin current into a sink, 1 − sech(d/λ).
- H. Zhang and R. Cheng, Phys. Rev. Applied **16**, 034035 (2021): magnon spin Nernst accumulation (tutorial 14).
- L. J. Cornelissen *et al.*, PRB **94**, 014412 (2016): coupled magnon chemical potential and magnon temperature.
- D. Go and H.-W. Lee, PRR **2**, 013177 (2020): orbital currents and orbital accumulation.

## Run

```bash
qkt check tutorials/48_surface_interface_accumulation/input.toml
python tutorials/48_surface_interface_accumulation/check.py      # about 7 min (12 cores), mostly the ribbons
```

`check.py` also runs `check_microscopic.py` (about 1 min) and `check_strained_cut.py` (about 6 min). It writes
`ribbon_kinetic.json` and `strained_cut.json` into `results/tutorial_48`.

## Input

`input.toml` holds the Néel antiferromagnet of the paper (J₁ = 1, Kane–Mele D₂ = 0.3, K = −0.1). The scripts add
what they need:
- `check.py`: Gilbert damping α = 0.01 for τ_s, and the ferromagnet of `examples/fm_honeycomb.toml` for the orbital
  channel;
- `check_microscopic.py`: the ferromagnetic ribbon;
- `check_strained_cut.py`: the bond strain J_y = J₁(1 + u), u = ±0.1.

Python interface:

```python
from qinetic.engines import accumulation as AC
st = AC.solve_stack([AC.Layer(d1, sigma1, lam1, j_sh), AC.Layer(d2, sigma2, lam2)], interfaces=[G], top=0.0)
bc = AC.bulk_channels(grid, T, tau)                # Boltzmann chi, sigma for (mu, T); per unit area
tau_s = AC.spin_lifetime(grid, T, LT.gilbert_rates(grid, alpha))
```

## Reference figures

![Drift-diffusion against closed forms, spin Hall magnetoresistance, magnon spin and orbital accumulation](../../docs/images/tutorial_48_surface_interface_accumulation.png)

![Kinetic ribbon against drift-diffusion](../../docs/images/tutorial_48_ribbon_kinetic.png)

![Net second-order heat current through a cut of the strained antiferromagnet](../../docs/images/tutorial_48_strained_cut.png)

## Comparison (`check.py`)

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

**Kinetic ribbon (`check_microscopic.py`).** The ferromagnetic ribbon has T = T₀ + g y across it. The kinetic ribbon
(relaxation at 1/τ, no gradient expansion) is compared with the coupled (μ, T_m) drift-diffusion of the same bands.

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

## Net heat through a cut of a strained antiferromagnet (`check_strained_cut.py`)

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

## Try next

- `AC.solve_stack` with a ferromagnet as the second layer (short λ, finite G): the orbital torque efficiency of a
  light metal against its thickness.
- `check_microscopic.py` with an antiferromagnet and a field (B_z = 0.2): spin and energy accumulations couple.
- `check_strained_cut.py` with τ = 4: how the edge term and Δ (of order τ⁰) scale with τ.
