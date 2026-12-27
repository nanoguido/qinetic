# 47 · Microscopic lifetimes

**Goal:** replace the single relaxation time τ by mode-resolved lifetimes τ_n(k) computed from scattering
channels, put them into every response, and see when adding rates (Matthiessen's rule) fails.

**Physics.**
* **Channels on one set of states.** Each channel gives the single-mode rate 1/τ_n(k) and its linearized collision
  operator. The Matthiessen sum adds the rates; the full solution solves the Boltzmann equation with the summed
  operator.
* **Gilbert damping.** The linearized LLG equation with damping α gives, to first order in α,
  1/τ = 2αE(|u|² + |v|²) for a magnon with para-unitary amplitudes (u, v). A ferromagnet has 2αω. In an
  antiferromagnet |u|² + |v|² = A_k/E_k, so the damping is exchange enhanced: Γ = αA_k.
* **Impurities in an antiferromagnet.** Born rates use the Bogoliubov (Colpa) amplitudes of the α (S^z = −1) and
  β (S^z = +1) magnons. A site impurity conserves S^z, so α and β never scatter into each other.
* **τ_n(k) in the responses.** In the kinetic equation the band-diagonal part of ρ relaxes at 1/τ_n(k) and a
  coherence at the mean rate of its two bands. The Drude parts (κ_xx ∝ τ, nonlinear κ^(2) ∝ τ²) then carry τ_n(k);
  a constant τ gives the old results exactly.
* **When Matthiessen fails.** Normal (momentum-conserving) processes do not relax the heat current on their own.
  The Matthiessen rate counts them in full, so it underestimates κ by a large factor (Callaway model). Two
  momentum-relaxing channels with different energy dependence also break the rule, less dramatically: resistivities do
  not add (ρ ≥ ρ₁ + ρ₂).

**References:**
* T. L. Gilbert, IEEE Trans. Magn. **40**, 3443 (2004): the damping term
* A. Kamra, R. E. Troncoso, W. Belzig and A. Brataas, PRB **98**, 184402 (2018); S. M. Rezende, A. Azevedo and
  R. L. Rodríguez-Suárez, J. Appl. Phys. **126**, 151101 (2019): Gilbert damping of antiferromagnetic magnons
* J. H. P. Colpa, Physica A **93**, 327 (1978): para-unitary diagonalization
* J. Callaway, Phys. Rev. **113**, 1046 (1959): normal processes and the two-term conductivity
* J. M. Ziman, *Electrons and Phonons* (1960), Sec. 9.14: Matthiessen's rule and its deviations

## Run

```bash
qkt check tutorials/47_microscopic_lifetimes/input.toml
qkt bands tutorials/47_microscopic_lifetimes/input.toml -o results/tutorial_47
python tutorials/47_microscopic_lifetimes/check.py results/tutorial_47     # whole tutorial, ~2 min (+ ~3 min for the other two sections)
```

`check.py` also runs the other sections of the tutorial (`check_electron_phonon.py`, `check_phonon.py`, and
`check_frohlich_drag.py` when present); each can be run on its own.

## Input

`input.toml` holds the Néel antiferromagnet on the honeycomb lattice of `examples/afm_honeycomb.toml` (J = 1,
NNN DMI D = 0.3, easy axis K = −0.1) and a `[lifetimes]` table that `check.py` reads: the k grid, the width of the
energy delta, site impurities (density per cell, V0), the Gilbert α and the normal-process rates. From Python:

```python
from qinetic.engines import impurity as IM, lifetimes as LT, responses as RS
g = QKTGrid(model, N=48)
st = LT.grid_states(model, 48, window=(0, np.inf), sigma=0.25)       # Bogoliubov modes of the same grid
life = LT.Lifetimes(st, IM.site_impurities(model, 0.01, V0=1.0) + [LT.GilbertDamping(0.01)])
life.rates(); life.total_rate(); life.transport_times()                 # per channel, Matthiessen, full
RS.linear(g, T, "heat", tau=life)["drude_xx_tau"]                       # kappa_xx * A_c with tau_n(k)
RS.second_order(g, T, "heat", tau=life.on_grid(full=False))["tau"][2]   # tau^2 term (tau > 0 everywhere)
RS.linear(g, T, "heat", tau=1 / LT.gilbert_rates(g, 0.01))              # Gilbert only
LT.Lifetimes(st, [LT.NormalProcesses(0.1, T), LT.GilbertDamping(0.002)]).conductivity(T, "heat")
```

`tau` may be a number, an array of the shape of `g.L`, a callable `tau(k, E)` or a `Lifetimes` built on the same
grid. Conventions: ħ = k_B = 1; κ per unit area; J = −κ∇T, j_c = −Σ κ^(2)_{c;ab} ∂_aT ∂_bT.

![Rates of impurities and Gilbert damping versus energy; kappa_xx with tau_n(k), the full Boltzmann solution, a constant tau and the Matthiessen rates; the nonlinear kappa^(2) with tau_n(k) relative to a constant tau fitted to kappa_xx; full over Matthiessen kappa_xx versus the normal-process rate](../../docs/images/tutorial_47_microscopic_lifetimes.png)

(a) Rates versus energy: Born rates of the site impurities (blue), Gilbert rates 2αE(|u|² + |v|²) (orange), the
exact damped LLG eigenvalues (gray crosses) and 2αE of a ferromagnet (line): the antiferromagnet damps up to
A₀/E₀ ≈ 4 times faster. (b) κ_xx with τ_n(k), the full Boltzmann solution and the Matthiessen rates coincide here
(point impurities scatter isotropically); a constant τ fitted at the lowest T drifts away. (c) The nonlinear heat
current κ^(2) (here the x;yy element): with τ_n(k) the τ² (Drude) term is only 15–40 % of what the τ̄ fitted to
κ_xx predicts; the intrinsic τ⁰ term moves by ~1 %. (d) Normal processes: full over Matthiessen κ_xx versus
γ_N over the mean momentum-relaxing rate. Gray: Callaway's formula.

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| Gilbert 1/τ over the grid (α = 10⁻⁴) | max deviation 1.1 × 10⁻⁸ | damped LLG eigenvalues |
| Gilbert at k = 0: Γ/α | 3.1 | A₀ = 3.1 (exchange enhanced, E₀ = 0.781) |
| Born rate of site impurities | max deviation 5 × 10⁻¹⁵ | 2π n V0² Σ_o \|t_o\|² ρ_o(E) |
| α ↔ β matrix elements | 0 | S^z conservation |
| κ_xx with τ_n(k), 6 temperatures | e.g. 3.8363 at T = 0.7 | Boltzmann sum, finite-difference velocities (10⁻⁶) |
| κ^(2) τ² term with τ_n(k) | deviation ≤ 2 × 10⁻⁹ | Boltzmann τ²(v·∇T)² ∂²_T f0 |
| κ^(2) Drude, τ_n(k) / fitted τ̄ | 0.42 (T = 0.4) … 0.15 (T = 1.2) | |
| normal processes, κ_xx (9 values of γ_N) | e.g. 1.97655 at γ_N = 0.3 | Callaway's formula (10⁻⁶) |
| full / Matthiessen, γ_N = 0.3, 3 | 3.3, 24.8 | |
| impurities + Gilbert: κ_full / κ(resistivities added) | 0.942 | ≤ 1 (Ziman) |

## Electron–phonon scattering (`check_electron_phonon.py`)

**Physics.** Equilibrium phonons scatter electrons by emission and absorption, 2π|g|²[(n+1)δ(E−E′−ω) + n δ(E−E′+ω)] with Fermi blocking. Two vertices: SSH bond stretching of any lattice electron model (t ∝ |d|^−β) and the continuum deformation potential D∇·u. Phonons come from any `[phonons]` model or an elastic continuum. The quasi-elastic Fermi-surface kernel 4π|g|² ω n(n+1)/T plugs into `Lifetimes` like the impurity channel. The fully inelastic operator works on energy shells (`shell_stack`, `ThermalLifetimes`).

**Result.** In 2D, ρ ∝ T⁴ below T_BG = 2ck_F (T⁵ is the 3D law). The relaxation-time approximation gives T² there: small-angle scattering barely relaxes the current, so only the full Boltzmann solution gets the law right. Above T_BG, ρ = 2πλ_tr T/(N_F⟨v_x²⟩), with λ_tr from Allen's α²_trF.

![Bloch–Grüneisen resistivity](../../docs/images/tutorial_47_electron_phonon.png)

**References:** E. H. Hwang and S. Das Sarma, PRB **77**, 115449 (2008); P. B. Allen, PRB **17**, 3725 (1978); J. M. Ziman, *Electrons and Phonons* (1960), Ch. 7 and 9.

    python tutorials/47_microscopic_lifetimes/check_electron_phonon.py     # ~1.5 min

## Phonons: Tamura, Casimir and three-phonon lifetimes, κ from RTA, Callaway and the full Boltzmann equation

**Physics.** In-plane phonons of the square lattice (central springs k₁ = 2, k₂ = 1, m = 1: isotropic sound, c_L = √3, c_T = 1) with cubic bond stretching V₃ = Σ λ s³/6 (λ₁ = 6, λ₂ = 3). Each scattering mechanism is a channel of `engines.lifetimes`:
* **mass disorder** (Tamura 1983): 1/τ = (π/2N) g ω² Σ |e*·e′|² δ(ω − ω′), the Rayleigh law ω^{d+1} (ω³ in 2D);
* **boundaries** (Casimir 1938): 1/τ = (1 − p)/(1 + p) |v|/L, so κ ∝ L T^d at low T;
* **three-phonon** normal and umklapp processes (golden rule, Togo et al. 2015). Normal processes conserve crystal momentum. The RTA treats them as resistive and underestimates κ. Callaway's model keeps the drift; the full linearized Boltzmann equation needs no model (symmetric collision matrix, Chaput 2013).

![Tamura, Casimir, normal/umklapp rates and κ(T) from RTA, Callaway and the full Boltzmann equation](../../docs/images/tutorial_47_phonon.png)

(a) Tamura rate vs the ω³ law. (b) Boundary-limited κ/L and the 2D Debye T² law. (c) Normal and umklapp rates; umklapp freezes out as e^{−Θ_U/T}, Θ_U = ω_max/2.8. (d) κ_xx(T): the RTA is 1.3–2.3 times too small; Callaway is within 20 % of the full solution.

| quantity | Qinetic | reference |
|---|---|---|
| Tamura at ω = 0.01 | 3.33337 × 10⁻⁹ | (gA_c/8) ω³ Σc⁻² = 3.33333 × 10⁻⁹ |
| Casimir κ_xx at T = 0.01 (L = 200) | 0.0181069 | (3ζ(3)/2π) L T² Σ1/c = 0.0181061 |
| ‖C_N q‖ (normal processes) | 10⁻¹⁷ | 0 (crystal momentum) |
| κT at T = 80 ÷ T = 40 | 0.99999 | 1 (classical 1/T) |
| umklapp freeze-out b = ω_max/Θ_U | 2.8 | 2–3 (Ziman) |

**References:** S. Tamura, PRB 27, 858 (1983); H. B. G. Casimir, Physica 5, 495 (1938); J. Callaway, Phys. Rev. 113, 1046 (1959); A. Togo, L. Chaput, I. Tanaka, PRB 91, 094306 (2015); L. Chaput, PRL 110, 265506 (2013).

    python tutorials/47_microscopic_lifetimes/check_phonon.py      # ~2 min on 12 cores


## Try next

* Raise the impurity density: the low-energy magnons (impurity limited) lose weight against the Gilbert-limited ones.
* Sublattice-resolved damping: `GilbertDamping([alpha_A, alpha_B])`.
* The spin Nernst and spin Seebeck responses with τ_n(k): `RS.linear(g, T, "spin", tau=life)`.
* Field `Bz` below the spin flop: α and β split, and their lifetimes differ.
