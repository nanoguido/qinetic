# 46 · Impurity scattering and the extrinsic anomalous Hall effect

**Goal:** compute lifetimes and transport times from impurity scattering, then the disorder (extrinsic) parts of the
anomalous Hall effect: side jump, anomalous distribution and skew scattering. One engine serves fermions (σ_xy) and
magnons (κ_xy).

**Physics.**
* Impurities V(r) = Σ V_i U δ(r − R_i): concentration n_i, ⟨V²⟩ = V0², ⟨V³⟩ = V1³, orbital profile U. Born rates
  with Bloch form factors, ω_ll′ = 2π n_i V0² |⟨u_l|U|u_l′⟩|² δ(E_l − E_l′). Transport times come from solving the
  linearized Boltzmann equation, not from the relaxation-time approximation.
* **Side jump.** Each scattering event shifts the particle by δr_l′l = A_l′ − A_l − (∂_k′ + ∂_k) arg⟨u_l′|U|u_l⟩.
  This gives a side-jump velocity Σ ω δr and, because the particle gains energy F·δr in the jump, an anomalous
  distribution.
* **Skew scattering.** The antisymmetric part of the rates: third order ∝ n_i V1³ (non-Gaussian disorder) and fourth
  order ∝ (n_i V0²)², which survives Gaussian disorder. The fourth order needs the other band as a virtual state.
* Elastic scattering conserves energy, so a magnon thermal Hall coefficient is the Bose-weighted energy integral of
  the same kernel: κ = (1/T)∫dE E²(−∂n/∂E) s(E).

**References:**
* N. A. Sinitsyn, A. H. MacDonald, T. Jungwirth, V. K. Dugaev and J. Sinova, PRB **75**, 045315 (2007), the massive
  Dirac model: Eqs. (2), (54), (58), (68), (71), (72), (94)
* N. A. Sinitsyn, J. Phys.: Condens. Matter **20**, 023201 (2008), the semiclassical theory (review)
* N. A. Sinitsyn, Q. Niu and A. H. MacDonald, PRB **73**, 075318 (2006), the coordinate shift
* I. A. Ado, I. A. Dmitriev, P. M. Ostrovsky and M. Titov, EPL **111**, 37004 (2015): the crossed diagrams, which
  are left out here as in Sinitsyn et al.

## Run

```bash
qkt check tutorials/46_impurity_extrinsic_hall/input.toml
qkt bands tutorials/46_impurity_extrinsic_hall/input.toml -o results/tutorial_46
python tutorials/46_impurity_extrinsic_hall/check.py results/tutorial_46     # a few minutes (honeycomb grid)
```

## Input

`input.toml` holds the honeycomb ferromagnet with DMI (the magnon Haldane model of tutorials 01–02) and three
`[impurity.*]` tables that `check.py` reads: the massive Dirac model (Fermi energies, masses, n V0², n V1³), a Dirac
cone of magnons, and substitutional defects in the honeycomb magnet. From Python:

```python
from qinetic.engines import impurity as IM, lifetimes as LT
H, dH = IM.dirac_hamiltonian(v=1.0, Delta=0.1)
st = IM.shell(H, 0.3, band=1, n_phi=128, dH=dH)               # states on the Fermi circle (exact quadrature)
ch = IM.ImpurityChannel(U=np.eye(2), density=1.0, V0=0.1, V1=0.08)
t = IM.ImpurityTransport(st, [ch]).tensors()                  # drude, side_jump, adist, skew3, skew4, hall{...}
LT.Lifetimes(st, {"impurities": ch, "gilbert": LT.ConstantRate(1e-3)}).transport_times()

st = LT.grid_states(model, N=48, window=(0, np.inf), sigma=0.15)          # a lattice model on a k grid
ch = IM.site_impurities(model, 0.02, V0=0.5, V1=0.5)                       # or cluster_impurity, white_noise
ch = [IM.cluster_impurity(model, U4, cells=[(0, 0), (0, 0), (1, 1), (0, 1)],   # a site A and its 3 neighbours
                          density_per_cell=0.02, V0=0.5, V1=0.5, orbitals=[0, 1, 1, 1])]
IM.ImpurityTransport(st, ch).tensors(T, "heat")                            # kappa parts, per unit area
tau = IM.tau_on_grid(model, N, ch, window, sigma)                          # tau_n(k) on the QKTGrid points
LT.drude_tensor(QKTGrid(model, N), T, tau, "heat")                         # Drude with k-dependent tau
```

Conventions: ħ = k_B = 1; σ per unit q² (e²/h = 1/2π); J_a = L_ab F_b, Hall part (L_xy − L_yx)/2; coefficients
per unit area. The substitutional defect is a foreign spin on A: its exchange to the three neighbours and its own
anisotropy change, U = Σ_bonds [[1, −1], [−1, 1]] + κ e_A e_Aᵀ on (A, B₁, B₂, B₃).

![Massive Dirac fermions: intrinsic, side jump + anomalous distribution and skew parts of sigma_xy against Sinitsyn et al.; the magnon Dirac cone; intrinsic and extrinsic kappa_xy of the honeycomb ferromagnet versus the defect concentration](../../docs/images/tutorial_46_impurity_extrinsic_hall.png)

(a) σ_xy parts versus E_F/Δ. Gray lines: Sinitsyn et al.; markers: Qinetic. (b) The same versus the mass at fixed
E_F. (c) Magnon Dirac cone: κ_xy parts versus T. Gray lines: the Bose integral of the closed forms. (d) Honeycomb
ferromagnet at k_BT = 0.7 J: the intrinsic κ_xy (Matsumoto–Murakami) and the extrinsic parts versus the defect
concentration. Only the V1³ skew part grows as 1/n_i; it dominates in clean samples.

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| Dirac, 1/τ_tr, σ_xx (9 Fermi energies, both bands) | = closed form (10⁻⁶) | Eq. (54) |
| σ_xy^int, E_F = 0.11 … 1.2 (Δ = 0.1) | e.g. −0.0265258 at E_F = 0.3 | −Δ/4πE_F, Eq. (58) |
| σ^sj = σ^adist | −0.0353678 at E_F = 0.3 | Eq. (68) |
| σ^sk, Gaussian (V0⁴) and V1³ | −0.0353678, −0.0353678 at E_F = 0.3 | Eq. (72) |
| σ_xy total; Gaussian total at E_F = 0.5 | −0.167997 (E_F = 0.3); −0.105562 | Eq. (2); Eq. (94) |
| σ^sj, σ^sk versus Δ at E_F = 0.4 (6 masses) | = closed form | Eqs. (68), (72) |
| ω^(4a)(φ, φ′) | max relative deviation 2 × 10⁻¹⁵ | Eq. (71) |
| lower band (E_F = −0.3) | σ^sj, σ^adist, σ^sk(V0⁴) even, σ^sk(V1³) odd in E_F | σ_z(H + V)σ_z = −(H(−Δ) − V) |
| magnon cone: κ_xx, κ^sj, κ^adist, κ^sk (4 temperatures) | = Bose integral (10⁻⁷) | Eqs. (54), (68), (72) |
| honeycomb: κ_xy^int, band formula vs Kubo + magnetization | 0.0197514 at T = 0.4 | package, tutorial 02 |
| honeycomb: κ_xx / κ_yy, symmetric part of κ_xy^ext / κ_xx (3 temperatures) | 1, 5 × 10⁻¹⁶ | C3 |
| honeycomb: κ^sj, κ^adist, κ^sk(V0⁴) at n_i × 4 | ratio 1 | ∝ n_i⁰ |
| honeycomb: κ^sk(V1³), κ_xx at n_i × 4 | ratio 0.25 | ∝ 1/n_i |
| honeycomb: single-site impurities, skew / κ_xx | 2 × 10⁻²⁰ | 0 (rank-1 T matrix) |
| honeycomb: bond defects, V1³ skew of the 3 orientations / 1 orientation | 3 × 10⁻¹⁶ | 0 (C3 average) |

Honeycomb ferromagnet, k_BT = 0.7 J, κ_xy per unit area (k_B²/ħ):

| n_i | intrinsic | side jump | adist | skew (V0⁴) | skew (V1³) | κ_xx |
|---|---|---|---|---|---|---|
| 0.01 | 0.1021 | 0.0227 | 0.0245 | 0.0149 | −1.076 | 82.6 |
| 0.04 | 0.1021 | 0.0227 | 0.0245 | 0.0149 | −0.269 | 20.6 |

**Notes.**
1. The fourth-order skew rate has two pieces: the self energy next to a virtual interband state (2/3 of Eq. (71) for
   the Dirac model) and the cross term of on-shell and virtual intermediate states in |T⁽²⁾|² (1/3). Both are needed.
2. The lower band of the Dirac model sees the upper band of the opposite mass and the opposite impurity potential.
   So the V1³ skew changes sign with the carrier type, and all Gaussian parts do not.
3. A single-orbital impurity has a factorized T matrix, T_ll′ = u_l(o)* t(E) u_l′(o). Its |T|² is symmetric to all
   orders, so it gives no skew scattering; in this model its side jump vanishes too (2 × 10⁻¹⁹). A bond defect has skew
   scattering, but its third-order rate has no C3-invariant part: the three bond orientations cancel exactly. The
   substitutional defect (a site with its three neighbours, rank 4) gives every extrinsic part.
4. On a k grid the energy δ is a Gaussian of width σ, and the extrinsic parts converge as σ → 0. On the QWZ model
   (tests) all parts are within 0.5 % of the exact Fermi-line result at N = 600, σ = 0.02 (E_F − Δ = 0.2). The
   thermal window must be padded by the δ cutoff so that every state keeps its scattering partners
   (`grid_states` does this). The exact Fermi lines (`shell`, `model_shell`) and `thermal_average` avoid σ altogether.

## Try next

* `skew="full"` in `tensors()`: the antisymmetric rates to all orders, instead of first order.
* `[impurity.lattice] kappa = 0`: the defect only changes the three bonds; compare its V1³ and Gaussian skew.
* `IM.white_noise(model, W)`: Anderson disorder on every orbital, the Gaussian limit (no V1³ skew).
