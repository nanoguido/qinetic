# 65 · Matrix Wigner equation: transport on micron scales with interband coherences

**Goal:** the density matrix ρ(r, k) of magnons with all its interband coherences, for a perturbation of any wave
vector q (no gradient expansion), so that lengths and diffusion constants come out of the theory instead of the input.

**Physics.**
* **The equation.** For a quadratic H and the Fourier component N_q(k) = ⟨Ψ_{k+q/2} Ψ†_{k−q/2}⟩η (η the bosonic
  metric), exactly in q:
  ∂_t N_q = −i[K(k+q/2) N_q − N_q K(k−q/2)] − C[N_q − N_loc,q] + S_q, with K = ηH. In the eigenbases at k ± q/2 the
  diagonal is the band populations, the rest the coherences. This is the Wigner formulation of Simoncelli, Marzari
  and Mauri, kept exact in q.
* **Collisions.** The populations take any operator: relaxation rates (constant, Gilbert, τ(ε)) or the full
  linearized operator of the package (`MatrixCollision`, e.g. a `LinearBoltzmann` (C, W)). Here the coherences relax
  at (Γ_m + Γ_n)/2 (a uniform phenomenological rate). The microscopic operator of the whole density matrix
  (`FullCollision`: Born impurities and Gilbert damping on populations and coherences) is tutorial 67.
  `conserved=[("spin", γ_s)]` is Mermin's conserving relaxation: the system relaxes to a local
  equilibrium whose spin chemical potential conserves the spin, and the spin itself relaxes at γ_s = 1/τ_s.
* **Limits.** At q → 0 it is the QKT ρ⁽¹⁾ of `engines/kinetic.py`, Berry terms included. At first order in q it is
  the Moyal drift of the real temperature gradient (the local current, with the curl of the energy magnetization).
  A closed ribbon of `geometries/realspace.py` is the same equation at ±q.
* **Spin transport.** A line of injected magnon spin spreads as e^{−|y|/λ}, λ = √(Dτ_s). D is the Boltzmann value
  minus an interband-coherence correction that grows as Γ².
* **No accumulation without edges.** In a homogeneous medium the Hall current of any temperature field has no
  divergence, ∇·(ẑ × ∇T) = 0. The spin Nernst edge accumulation needs boundaries. Here it is the open-edge profile of
  Zhang and Cheng, built from the bulk coefficients of the Wigner solution.

**References:**
* M. Simoncelli, N. Marzari and F. Mauri, Nat. Phys. **15**, 809 (2019); Phys. Rev. X **12**, 041011 (2022)
* N. D. Mermin, Phys. Rev. B **1**, 2362 (1970): the conserving relaxation-time approximation
* R. Matsumoto and S. Murakami, PRL **106**, 197202 (2011); T. Qin, Q. Niu and J. Shi, PRL **107**, 236601 (2011)
* L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB **94**, 014412 (2016)
* H. Zhang and R. Cheng, Phys. Rev. Applied **16**, 034035 (2021), Eq. 8
* V. A. Zyuzin and A. A. Kovalev, PRL **117**, 217203 (2016); S. A. Owerre, J. Appl. Phys. **120**, 043903 (2016)

## Run

```bash
python tutorials/65_wigner_interband_coherences/check.py results/tutorial_65     # ~15 s on 12 cores (quick mode: 7 s on one core)
```

## Input

`input.toml`: two models, `[fm]` (Owerre's honeycomb ferromagnet, heat) and `[afm]` (Zyuzin–Kovalev honeycomb
antiferromagnet with an easy axis, spin), and one table per check (grid, T, τ, widths, Γ, λ/l). From Python:

```python
from qinetic.engines import wigner as WG
wg = WG.WignerGrid(model, N=72, shift=0.5)                       # the k points of QKTGrid(model, N=72, shift=0.5)
sol = WG.WignerSolver(wg, T=0.5, tau=5.0, conserved=[("spin", 2e-3)])
st = sol.solve(q=[0.0, 0.05], omega=0.0, drive="injection:spin")   # or "temperature", "luttinger", "zeeman", Drive(...)
st.density("spin"), st.current(1, "spin"), st.mu["spin"]
sol.responses(qs, omegas, "temperature", (("current", 0, "heat"),), workers=12)   # many (q, omega) in parallel
WG.profile(qs, amplitudes, r)                                    # real-space profile by Fourier synthesis
```

## Reference figure

![Closed ribbon against the Wigner equation at ±q; open ribbon against the bulk; spin response to injection versus q l; decay of the spin accumulation from a line source](../../docs/images/tutorial_65_wigner_interband_coherences.png)

(a) Heat current along a closed ribbon (dots, real space) and the Wigner equation at ±q (line). (b) Open ribbon:
the interior carries the bulk current (line), the edges their own currents. (c) Spin density per injected spin
against q l: the Wigner solution and diffusion; they part ways where q l ~ 1. (d) Spin accumulation around a line
source: exponential decay with λ = √(Dτ_s), ballistic near the source (the ripples: the harmonics stop at q l = 8).

## Comparison (`check.py`)

| quantity | Qinetic | reference | source |
|---|---|---|---|
| q → 0, force drive: j_a for E_T along x, y (FM heat, AFM spin) | = | QKT ρ⁽¹⁾ at finite τ, rel. 1e-7 | kinetic.py first order, exact D N0 |
| O(q), temperature drive | = | `realgrad_exact`, rel. 1e-7 | Moyal drift of kinetic.py |
| κ_xy local + dM_E/dT, per area | = | Matsumoto–Murakami c₂ formula, rel. 1e-4 | MM 2011, Qin–Niu–Shi 2011 |
| closed ribbon, widths 12 → 48 cells | max rel. difference 1e-2 → 4e-10 | 0 (exponential in the width) | `realspace.torus_profile` |
| open ribbon, centre current (W = 60, τ = 2; τ = 5) | 1 − 1e-7; 0.9988 | bulk Wigner O(q) | `realspace.ribbon_profile` |
| uniform injection: γ_s s(0)/χ | 1 (1e-10) | χ (Boltzmann closed form) | Mermin relaxation |
| D with pinned coherences | rel. 1e-6 | Boltzmann σ/χ | populations = Boltzmann |
| coherence correction to D, Γ = 0.1, 0.2, 0.4 | −0.48 %, −1.9 %, −6.9 % (grid-independent) | Γ² law | this work |
| decay length (λ/l = 10) | −0.44 % | √(Dτ_s) | Cornelissen 2016, Zhang–Cheng 2021 |
| edge accumulation s(W/2), W = 3λ | Wigner coefficients / Boltzmann = 1.016 | Eq. 8 of Zhang–Cheng | open edges |

Numbers of the full run: `results/tutorial_65` (printed table).

## Known limitations

* **Full population operators at finite q.** `MatrixCollision` couples different k through the eigenvectors at
  k ± q/2. Their relative phases are fixed by parallel transport, which is exact to O(q) for non-degenerate bands.
  For large q or band crossings, use relaxation rates.
* **Infinite medium.** Boundaries enter only through closed forms, as the edge accumulation here. Slabs and edges
  come in the next round.
* **Linear response only.**

## Try next

* `drive="zeeman"` or `"luttinger"` at finite ω: the AC spin and heat conductivities with their q dispersion.
* `coherences=WG.FullCollision(grid, IM.site_impurities(model, 0.05, 0.5), sigma=0.3, alpha=1e-3)`: the
  microscopic collision operator of populations and coherences (tutorial 67).
* `MatrixCollision.from_linear_boltzmann(C, W, match_states(grid, states.k, states.E), grid.P * grid.d)` with the
  operator of a `Lifetimes` (tutorial 47) instead of the relaxation rates.
