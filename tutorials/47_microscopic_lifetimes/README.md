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

## Extrinsic Hall of Bogoliubov magnons (`check_extrinsic_bdg.py`)

Side jump, anomalous distribution and skew scattering (Sinitsyn et al., PRB 75, 045315 (2007)) for the Néel
antiferromagnet: the T matrix uses para-unitary amplitudes, and hole columns enter as virtual states with sign −1.
α and β magnons are two sectors that never mix (Sᶻ is conserved). PT makes every β part the transpose of the α part:
the thermal Hall parts cancel, the spin Nernst parts add. At second order in ∇T, terms linear in one extrinsic
insertion are τ¹ and PT-odd. The τ⁰ competitors of the quantum-metric term are quadratic in the insertions and are
not computed yet (Atencia, Xiao & Culcer, PRB 108, L201115 (2023)).

```python
tr = IM.BogoliubovImpurityTransport(model, 18, IM.site_impurities(model, 0.02, 0.4, 0.4), (0, np.inf), 0.3)
tr.tensors(0.7, "spin")["hall"]; tr.tensors(0.7, "heat")["sectors"]["alpha"]; tr.second_order(0.7, "spin")
RS.second_order(g, T, "heat", "force", tau=tau_nk)["tau"]      # force / electric drives now take tau_n(k)
```

![Extrinsic Hall parts of α and β magnons; second-order sizes](../../docs/images/tutorial_47_extrinsic_bdg.png)

## Polar-optical (Fröhlich) scattering and phonon drag (`check_frohlich_drag.py`)

**Physics.** The LO phonon of a polar crystal carries a polarization whose Coulomb field couples to the electrons (Fröhlich): V|g|² = 2πe²ω_LO(1/ε_∞ − 1/ε₀)/q² in bulk, A|g|² ∝ 1/q for a 2D gas on a polar substrate, and in a polar monolayer a coupling that stays finite at q → 0, G₀ erfc²(qσ/2)/(κ + r_eff q)² (Sohier et al.). The vertices plug into the inelastic electron–phonon channel on energy shells. Below ω_LO only absorption, ∝ n_B(ω_LO), is left: the resistivity is activated.
Phonon drag: when the phonons are not clamped to equilibrium, the momentum they take from a temperature gradient is handed to the electrons. `PhononDrag2D` solves the coupled electron–phonon Boltzmann equation (exact momentum conservation, symmetric operator) and gives σ, the diffusion and drag thermopowers and the drag correction to σ.

![Polar-optical rates, activated resistivity, drag thermopower and the clamping of the phonons](../../docs/images/tutorial_47_frohlich_drag.png)

(a) Scattering rates of a parabolic band: absorption and emission (emission only above E = ω_LO) in 3D, and the 2D gas on a polar crystal. (b) Monolayer with constant coupling: the full Boltzmann ρ follows 12πmG e^{−ω_LO/T}/μ. (c) Drag thermopower vs T: Herring's formula, the 2D T³ law and Mott's S_diff. (d) Phonon relaxation γ_b: S_drag drops from C_ph/2n to 0 (clamped phonons) while ρ rises to the Bloch–Grüneisen value (Bailyn).

| quantity | Qinetic | reference |
|---|---|---|
| 3D rates at E = 0.5ω, 2ω | equal to 10⁻⁹ | golden-rule quadrature |
| 2D well, monolayer rates | ≤ 3 × 10⁻¹⁰ | elliptic K / quadrature |
| ρ(ω/12) / 12πmG e^{−ω/T}/μ | 0.99999 | 1 |
| S_drag / Herring (fast electrons) | 1.000000 | Herring 1954 |
| Herring / T³ law at 0.0125 T_BG | 1.002 | Cantrell & Butcher 1987 |
| Π_drag / T S_drag | 1 (10⁻⁹) | Kelvin–Onsager |
| clamped ρ_var / Bloch–Grüneisen | 1.00006 | Hwang & Das Sarma 2008 |
| ρ without momentum sinks | 7 × 10⁻⁷ ρ_clamped | 0 (Peierls) |

**References:** H. Fröhlich, Adv. Phys. 3, 325 (1954); T. Sohier, M. Calandra, F. Mauri, PRB 94, 085415 (2016); S. Das Sarma, B. A. Mason, Ann. Phys. 163, 78 (1985); C. Herring, Phys. Rev. 96, 1163 (1954); D. G. Cantrell, P. N. Butcher, J. Phys. C 20, 1985 (1987); M. Bailyn, Phys. Rev. 112, 1587 (1958).

    python tutorials/47_microscopic_lifetimes/check_frohlich_drag.py     # ~2.5 min


## Phonon drag with lattice phonons (`check_lattice_drag.py`)

**Physics.** `LatticeDrag2D` couples an isotropic 2D band (parabolic electrons, chiral Dirac electrons, or magnons) to a
full set of lattice phonons out of equilibrium: all branches from force constants or phonopy, each phonon state with
its own distribution, and the phonon collision operator of `phonon_scattering` (three-phonon full or Callaway,
isotopes, boundaries). Momentum conservation is exact; with one linear LA branch it is `PhononDrag2D`. The electrons
feel the dilation of the cell's centre of mass, so flexural (ZA) phonons do not couple at linear order; they act only
through phonon–phonon scattering.

![Reduction to the continuum, Herring's T³ law with lattice phonons, the drag peak versus sample size, and graphene](../../docs/images/tutorial_47_lattice_drag.png)

| quantity | Qinetic | reference |
|---|---|---|
| operator vs `PhononDrag2D` (LA only) | 1.3 × 10⁻¹³ | exact |
| lattice LA: S / Herring T³ law (0.01 T_BG) | 1.002 | Herring 1954, Cantrell & Butcher 1987 |
| Π_drag / T S_drag | 1 (10⁻⁸) | Kelvin–Onsager |
| T_peak for L = 5, 20, 80 | 1.50, 1.09, 0.75 | peak moves down with L |
| ZA coupling at linear order | 0 | z → −z symmetry |
| graphene: S ∝ T³ n^(−1/2) (1 K) | 0.995; n ratio 1.99 | Kubakaddi, PRB 79, 075417 (2009); Bhargavi, Kubakaddi & Ford (2017) |
| graphene 10 K, \|S_g\| | 13 µV/K (7 coupled) | ~20 µV/K (L > 10 µm) |

    python tutorials/47_microscopic_lifetimes/check_lattice_drag.py     # ~1 min on 12 cores

## Electric field: the field-corrected collision integral (`check_efield_nonlinear.py`)

Electrons in a uniform field with the Born collision integral and its field correction J_E (Atencia, Xiao and Culcer,
PRB 108, L201115 (2023), Eq. (3)). For massive Dirac fermions J_E acting on the equilibrium is the anomalous
distribution, equal to the side jump (Sinitsyn et al. 2007, Eq. (58)): J_E doubles the side jump. Its interband
(Fermi-sea) part is left out: in an insulator it would cancel the intrinsic Hall current.

![Linear Hall parts vs Sinitsyn; second-order τ⁰ susceptibility of a tilted Dirac cone vs Atencia et al.](../../docs/images/tutorial_47_efield_nonlinear.png)

| E_F | σ_xx Qinetic / Sinitsyn Eq. 54 | side jump / Eq. 58 | anomalous distribution from J_E / Eq. 58 |
|---|---|---|---|
| 0.45 | 1.50626 / 1.50424 | −0.024687 / −0.024711 | −0.024731 / −0.024711 |
| 0.8 | 3.83695 / 3.83966 | −0.036005 / −0.036003 | −0.035976 / −0.036003 |

Second order (tilted cone): mirror and PT selection rules hold with J_0; the τ⁰ value without J_E[ρ1] is −0.033 per
unit tilt at E_F = 0.7 (Atencia: −0.022). J_E acting on the first-order density matrix is not yet consistent (it
breaks PT), so the full second-order electric result is still open.

## Second-order electric response of a tilted Dirac cone (`check_efield_second_order.py`)

Dissipative field-corrected collision integral J_E = (J_E^R − J_E^A)/2 (the δ-outer form mixes retarded and advanced
factors and breaks the M_xT rule of one cone). One cone has a τ¹ nonlinear Hall part, which cancels between PT partners.

![second-order electric response](../../docs/images/tutorial_47_efield_second_order.png)

| quantity (E_F = 0.45, 0.7, 1.0) | Qinetic | reference |
|---|---|---|
| M_xT rule, dissipative J_E | violation < 1e-4 | exact |
| τ¹ X_yxx, dipole with τ_tr | −7.249, −4.416, −2.063 | −7.270, −4.418, −2.064 (Du et al. 2019, Eq. 3) |
| intrinsic χ_yxy | −0.02418, −0.006231, −0.001652 | −0.02427, −0.006240, −0.001653 (Atencia et al. 2023, Eq. 6) |

Constant relaxation time (`check_efield_constant_tau.py`, `ElectricNonlinear.set_collisions`): with J_DD = −1/τ and
Born side-jump/skew blocks, the τ¹ BCD equals Du et al. 2019 Eq. 3 to 0.5% and the total τ¹ nonlinear Hall
coefficient is 0.89–0.92 of Du (BCD + side jump + skew/3) + Xiao, Du & Niu 2019 Eq. 27. The extrinsic τ⁰ χ_yxy with
constant τ is 0.42/0.34/0.19 at E_F = 0.45/0.7/1.0; the exact-Born values printed by the script before the
measure-weighted conservation fix (see below) were wrong on this polar grid and are to be recomputed with the
paper-level run. Its BCD part rests on the s-wave tilt moment of the anomalous distribution M = Σ_k Ω n_sj: ours equals
the closed conserving form (Born 0.1214/0.04791/0.01563 vs 0.1221/0.04778/0.01557) and is opposite in sign to the
moment of Atencia et al.'s A0 (ratio −1.09/−1.24/−1.34); see Known limitations. PT pair: τ¹ cancels to 1e-11, τ⁰ doubles. The J_E2[N0] part depends on the energy window
(a Fermi-sea piece) and is not included.

    python tutorials/47_microscopic_lifetimes/check_efield_constant_tau.py     # ~75 min, 12 cores

    python tutorials/47_microscopic_lifetimes/check_efield_second_order.py     # ~13 min, 12 cores

## Drag couplings: two flexural phonons, optical phonons, screening, magnons (`check_drag_couplings.py`)

Two-flexural-phonon scattering of Dirac electrons (Mariani and von Oppen 2008; `engines.flexural_two_phonon`), the
optical deformation potential of MoS2 (Kaasbjerg et al. 2012; `models.mos2_kaasbjerg`), static screening of the
deformation potential (Thomas–Fermi, 2D Lindhard, graphene RPA) and magnon drag (Watzman et al. 2016).

![Flexural, optical, screened and magnon drag couplings](../../docs/images/tutorial_47_drag_couplings.png)

| quantity | Qinetic | reference |
|---|---|---|
| one LA phonon, same measure: ρ / Hwang–Das Sarma | 1.00002 | 1 |
| two-ZA, free membrane: d ln ρ / d ln T | 2.000 | 2 (Castro et al. 2010) |
| two-ZA, strain 1e-2, 10–20 K: slope | 3.2 | T⁴ → T² (Castro Fig. 2b) |
| MoS2 μ(300 K), μ(100 K), γ | 438, 2503 cm²/Vs, 1.68 | 410, ~2450, 1.69 (Kaasbjerg et al. 2012) |
| screened Herring drag slope; ratio to (20π²/7)(T/cq_TF)² | 4.99; 0.997 | T⁵ (Bhargavi, Kubakaddi & Ford) |
| magnon drag Fe(10 K), Co(100 K) | 0.50, 2.27 µV/K | Watzman et al. 2016, Fig. 3 |

Castro et al. Eq. (5), evaluated numerically, equals our absorb-one/emit-one process to 1e-4; the double absorption
and emission processes (Mariani–von Oppen Eq. (26)) double it at T ≫ T_BG. The leading logarithm of Eq. (5) is
D²T² ln(2k_F/q_c)/(16π κ² v_F k_F), with no ln T; their Eq. (7) has half of it and ln(T/ω_c), and the two differences
partly compensate (Eq. (5)/Eq. (7) = 0.86–1.15 at n = 1e12). The mobility coefficient γ = 1/(μT²) still depends on q_c
and n.

    python tutorials/47_microscopic_lifetimes/check_drag_couplings.py     # ~45 s

## Try next

* Raise the impurity density: the low-energy magnons (impurity limited) lose weight against the Gilbert-limited ones.
* Sublattice-resolved damping: `GilbertDamping([alpha_A, alpha_B])`.
* The spin Nernst and spin Seebeck responses with τ_n(k): `RS.linear(g, T, "spin", tau=life)`.
* Field `Bz` below the spin flop: α and β split, and their lifetimes differ.

## Every scattering mechanism as a lifetime channel (`check_channels.py`)

`qinetic.engines.channels` wraps the package's microscopic mechanisms as channels of `Lifetimes`: magnon–phonon
(exchange striction), electron–magnon (s-d; electron or magnon side) and four-magnon scattering (ferromagnet, Born),
next to impurities and Gilbert damping. The partner species stays in equilibrium; rates are the native rates.

    from qinetic.engines import channels as CH, lifetimes as LT, responses as RS
    st = LT.grid_states(model, N, (0, Emax), sigma, shift=0.5)
    chans = CH.all_channels(model, st, T, impurities=dict(density=0.01, V0=1.0), alpha=1e-3,
                            phonons=dict(model=ph, dJ=0.3, S=1.0, bonds=bonds, sigma=0.1, shift=0.5),
                            four_magnon=fm)           # FerromagnetQuartic; ferromagnets only
    life = LT.Lifetimes(st, chans, T=T)
    RS.linear(QKTGrid(model, N, shift=0.5), T, "heat", "gradient", tau=life)

![Rates per channel for the Néel AFM and the FM; κ_xx vs four-magnon strength: full, Callaway, Matthiessen, drift limit](../../docs/images/tutorial_47_channels.png)

Channel rates equal the native rates (10⁻¹⁵); the operators are symmetric and positive (detailed balance). Four-magnon
scattering conserves number and momentum, so Matthiessen fails: the full κ only drops to the Callaway drift limit.
Four-magnon scattering is available for one-site ferromagnets only.

## Extrinsic τ⁰ terms: Born disorder instead of 1/τ (`check_extrinsic_q0.py`)

The relaxation-time term is replaced by the Born disorder collision integral (Culcer, Sekine, MacDonald, PRB 96,
035106 (2017); Atencia, Xiao, Culcer, PRB 108, L201115 (2023)), acting on the inhomogeneous Wigner function (the
coordinate shift enters through ∂_q J_q), with the projectors of K = ηH for magnons (`engines.extrinsic_nonlinear`).
τ², τ¹ and τ⁰ are extracted exactly (Cauchy integral over the disorder strength).

Checks: Sinitsyn's massive-Dirac σ_xx and side jump; the relaxation-time limit equals
`responses.second_order(tau=τ_n(k))`; FM in BdG form = number conserving; PT (no τ¹ heat current); τ⁰ independent of n_i.

Result: for impurities on both sublattices the extrinsic τ⁰ heat coefficient is comparable to the intrinsic one
(|ext/int| = 0.8 at T = 0.4 J, 1.0–1.4 for T ≥ 0.7 J at D2 = 0.3 J), of opposite sign above T ≈ 0.5 J; it comes almost
entirely from the coordinate-shift terms. Gaussian Born disorder only (no crossed diagrams).

![Extrinsic vs intrinsic τ⁰ heat coefficient vs T and D2](../../docs/images/tutorial_47_extrinsic_q0.png)


### Beyond Gaussian point disorder (`check_extrinsic_beyond_born.py`)

Adds the third-order (V1³) skew scattering of Sinitsyn et al. (2007) (`third=True`), C3-symmetric star defects, the
energy renormalization (`principal=True`) and an estimate of the crossed diagrams of Ado et al. (2015). The extrinsic
τ⁰ heat coefficient stays comparable to the intrinsic one, with a sign that depends on the defect; V1³ skew of extended
defects adds a PT-allowed τ¹ (1/n_i) heat current.

![Extrinsic τ⁰ heat beyond Born](../../docs/images/tutorial_47_extrinsic_q0_beyond_born.png)

| check | Qinetic | reference |
|---|---|---|
| Dirac V1³ skew / Sinitsyn Eq. (72) | 0.997 | 1 |
| Born ladder skew / Sinitsyn Eq. (68) | 0.331 | 1/3 |
| FM star defect V1³ Hall, kinetic / semiclassical | 0.999997 | 1 |

## Flexural phonons (`check_flexural.py`)

A flat crystal is symmetric under z → −z, so no anharmonic process has an odd number of flexural (ZA) phonons
(Lindsay, Broido and Mingo, PRB 82, 115427 (2010)). Bending force constants give the quadratic branch
ω_ZA = √(κ/m) k² (`PS.flexural_blocks`); the bond-length expansion of the central springs gives the membrane cubic
term (k_L/2r) s dz² (`PS.membrane_bonds`, `ThreePhononTriples(..., flexural=...)`), the allowed ZA + ZA ↔ LA/TA
processes.

![ZA branch, three-phonon lifetimes, ZA share of κ](../../docs/images/tutorial_47_flexural.png)

| quantity | Qinetic | reference |
|---|---|---|
| ZA dispersion vs κ(4 − 2cos kx − 2cos ky)²/m | 3·10⁻¹³ | exact |
| ω/k² at small k | 0.316225 | √κ = 0.316228 |
| vertex with one or three ZA phonons | 0 | reflection symmetry |
| ZA rates without / with the membrane term | 0 / all finite | selection rule |
| ZA share of κ (RTA), T = 0.25 → 1.4 | 0.77 → 0.36 | ZA dominate (LBM, graphene) |

## Four-magnon scattering in antiferromagnets (`check_afm_four_magnon.py`)

Quartic Holstein–Primakoff scattering of Bogoliubov magnons (`magnon_interactions.AntiferromagnetQuartic`) as a
lifetime channel (`channels.FourMagnonChannel`).

* Square AFM: Hartree–Fock Z_c = 1.158 (Oguchi), Goldstone-safe vertex equal on shell to the Dyson–Maleev form of
  Harris et al. (1971); low-T Born rate Γ = T³F(ck/T), Γ ∝ k at ck ≪ T (Bayrakci et al. 2013), two-in/two-out only.
* Néel honeycomb (J1, D2, K_z): four-magnon scattering lowers κ_xx by ×0.3 at T = 0.7J and shrinks the Drude/intrinsic
  ratio of the second-order heat current from ~400 to ~35.

![four-magnon](../../docs/images/tutorial_47_afm_four_magnon.png)

On a cluster the heavy parts run as an array: `AFM4M_PART=<square|T0.4|T0.7|T1|K0..K7>` caches each part; a plain run
then assembles the checks and the figure.

### Sigma-model limit (`check_afm_sigma_model.py`)

At T ≪ J the on-shell vertex is the O(3) sigma-model amplitude (tests), and the Born rate is
Γ = T^{2d−1}/(c^{2d−4}ρ_s²) f_d(ck/T) (d = 2: T³/ρ_s²; d = 3: T⁵/(c²ρ_s²)), with f_d a closed-form integral computed
here. In 3D at small x, f_3 → x²[ln(1/x)/(18π) + 0.00743], which is exactly regime B of Harris, Kumar, Halperin &
Hohenberg (1971, Eq. 3.50, τ³ ≪ ε_k ≪ τ) in our units (c = ω_E/2, ρ_s = ω_E S/4, τ/k = T/ck; their Γ is the amplitude
rate, ours the occupation rate 2Γ): the closed form reaches it to 3·10⁻⁴ at ck/T = 0.003 and 10⁻³ at 0.01. Their regime
A (ε_k ≪ τ³, a = 16π²/9, a′ ≈ 16.1) has the logarithm cut off by the bcc band curvature and is not checked. The
lattice rate is integrated on the energy shell itself (`engines.afm_born_shell`, polar/spherical q grids aligned with k
and refined towards collinear kinematics). At T = 0.05 J the square lattice gives 1.001–1.002 of f_2 and the simple cubic
lattice 1.003–1.005 of f_3 for ck/T = 0.1–0.8; at T = 0.1–0.15 J the lattice corrections grow as (T/J)² (up to 2%).
The earlier triangle/tetrahedron integration interpolated |M|² off shell and was off by up to 2× near collinear
kinematics. About 15 minutes on 12 cores.

1-3 / 3-1 on the shell: empty for the nearest-neighbour square AFM at any gap; on the honeycomb AFM with DMI the
shells of a zone-boundary magnon have several curved components. They are found by flood fill on a grid of the
reciprocal cell, and every shell crossing along each ray is counted. The result equals the triangle method to 0.1%
(0.33117 vs 0.33117 at k = (−1.159, 2.124), T = J); the earlier straight-segment test gave +7%. The rate grows as the
gap closes, because a zone-boundary magnon decays more easily into soft magnons.

![sigma model](../../docs/images/tutorial_47_afm_sigma_model.png)

## Known limitations

* **Extrinsic τ⁰ of the tilted Dirac cone (Atencia et al. 2023).** Not reproduced. Their Eq. 7 rests on the s-wave
  tilt moment A0 of the anomalous distribution. In ours, J_E[N0] equals the semiclassical side-jump source of
  Sinitsyn et al. (2007, Eq. 24) and Du et al. (2019) state by state (to 2e-6). Elastic scattering leaves the s-wave
  part free (a zero mode); number conservation on every energy shell fixes it from the untilted anomalous
  distribution: M/t = −(1/4π)∫dε Ω'(ε) ε k² Γ(ε)(−f0'), Γ = −2Δ/(ε(k² + 4Δ²)), reproduced to 0.6 % (Born) and 0.5 %
  (constant τ_tr, as in Du et al.) (`test_anomalous_distribution_tilt_moment_is_conserving`). This moment is opposite
  in sign to that of A0 (ratio −1.09, −1.24, −1.34 at E_F = 0.45, 0.7, 1.0); no sign convention of the seven papers
  compared (charge, force, chirality, mass) changes it. Their Supplemental Material (Eqs. 1–2, 27–29) clarifies the
  steps: the source is J_E⁽¹⁾ + J_E⁽³⁾, the coordinate-shift source, which is ours; J_E⁽²⁾ is left out because it
  cancels the bare collision integral acting on the intrinsic linear distribution (we keep the same Fermi-surface
  terms; that cancellation does not hold in a band insulator, see "Fermi-sea terms" below); and J(n) = source is
  solved to first order in the tilt with angular harmonics relaxed by τ_tr and τ_sp. An s-wave part on an energy shell
  is a zero mode of elastic scattering (in- and out-scattering cancel), so it is fixed by number conservation on the
  shell rather than relaxed with τ_sp; the A0 of the main text, which carries τ_sp/τ, changes the number of carriers on
  each shell at first order in E, and its derivative term has the opposite sign to the conserving one. The τ⁰ value
  also depends on the collision model at O(tilt): quote exact-Born values with the collision model used. The thermal
  (statistical) drive has no J_E and is not affected.
* **Conservation constraint (fixed).** Up to this version the bordered solves imposed number conservation without
  the k-measure, which fixed the zero modes wrongly on non-uniform (polar, continuum) grids; uniform Brillouin-zone
  grids were not affected. Paper-level τ⁰ numbers of the polar-grid scripts printed before the fix are to be rerun.
* **τ¹ nonlinear Hall with constant τ.** Total within 8–11 % of Du et al. (2019) + Xiao, Du & Niu (2019); the residual
  sits in the skew-scattering block, which contains only the Born-ladder (Gaussian) part of the skew diagrams.
  Crossed (X, Ψ) diagrams (König et al. 2019; Ado et al. 2015) are absent here, as in the non-crossing literature.
* **Born forms (legacy in these scripts).** The electric and extrinsic τ⁰ checks of this tutorial pin
  `form="redfield", fourth=False`: the Born–Markov collision integral of versions ≤ 1.1, whose skew ladder is part (c)
  of Sinitsyn's ω^(4a) (the 1/3 row above). The default is now the stationary form (Atencia, Xiao & Culcer 2023),
  which carries the whole ω^(4a) and cancels the Fermi-sea terms at first order (`engines.extrinsic_nonlinear`, BORN
  FORMS; `tests/test_born_forms.py`; tutorial 67, section 7). In the Redfield form the Fermi-sea parts of J_E and J_E2
  are left out (Fermi-surface projection), and so is the τ⁰ J_E2[N0] part of χ_yxy.
* **Fermi-sea terms at second order.** With the stationary form a band insulator has the clean first-order Hall
  conductivity (up to O(σ²)), and the spurious τ¹ second-order current falls as N^-4.8; the τ⁰ second-order current
  does not yet vanish (`tests/test_extrinsic_electric.py::test_insulator_fermi_sea_terms_cancel`, strict xfail). The clean filled-band current does vanish (`test_insulator_clean_second_order_vanishes`).
* **Four-magnon AFM rate in 2D.** The 2D prefactor of Tyc & Halperin (1990) was not accessible; the comparison uses
  the sigma-model closed form and the Harris et al. (1971) regime-B limit.
* **1-3 shells.** For a resolved shell at low T, the all-crossings ray scan and the one-root quadrature differ by
  0.4 % on a coarse outer grid (`test_component_search_merges_one_component`, tolerance 5e-3).
