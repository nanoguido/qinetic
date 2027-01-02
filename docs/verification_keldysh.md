# Keldysh as the reference: verification matrix

The Keldysh Green's functions contain every kinetic description of the package as a limit:

**Keldysh** (G<sup>R</sup>, G<sup>A</sup>, G<sup><</sup>, self-energy Σ(ω))
→ equal times, Markov (on-shell) collisions → **Wigner / quantum kinetic equation** (ρ<sup>(n)</sup>, coherences)
→ no interband coherences → **Boltzmann**.

So a kinetic routine is checked by computing the same response from the Green's functions
(`engines/keldysh.py` for fermions, `engines/keldysh_bosons.py` for Bogoliubov bosons) in the limit where the two must
agree (Γ → 0, the same Born order), and by locating where they part (Γ ~ gap, sub-gap tails, higher Born orders).
Every row has a fast test in `tests/test_keldysh_crosscheck.py` (ID in the last column); a new kinetic routine adds a
row here and a test there.

| response | kinetic routine | Keldysh check | agreement | where they part | tutorial | test |
|---|---|---|---|---|---|---|
| linear Hall, fermions, intrinsic | `responses.linear` (ρ<sup>(1)</sup>, electric drive) | `keldysh.kubo_bastin` (constant Γ, closed energy integrals), Středa I + II | Bastin (Γ = 10⁻³) / Berry curvature 1.00007; clean Kubo / `responses.linear` 0.99999 (Haldane, N = 120); ju_WIP 10⁻¹²–10⁻¹⁴ | O(Γ²) in the gap, O(Γ) Fermi-surface term in a metal | [72](../tutorials/72_keldysh_kubo_bastin_streda) | K1 |
| linear Hall, fermions, Born disorder | `wigner.FullCollision`, `extrinsic_nonlinear`, `impurity` (side jump, skew ω<sup>(4a)</sup>) | `keldysh.BornDisorder` (Born Σ, ladder vertex), Kubo–Středa | ladder / Sinitsyn et al. Eq. (68) 0.999999; stationary-Born kinetic / Kubo–Středa 0.9982 | the Redfield (Born–Markov) form kept 1/3 of ω<sup>(4a)</sup>: found here, fixed; on-shell ladder at Γ/Δ = 0.47: 0.70 of the weak-disorder limit | [72](../tutorials/72_keldysh_kubo_bastin_streda) | K2 |
| second order, fermions, shift current | `photogalvanic.shift_current` (Sipe–Shkrebtii) | `keldysh.photocurrent` (all vertices, constant Γ) | Γ → 0 / exact: 4 × 10⁻⁴ (Rice–Mele); ju_WIP 10⁻¹³ | Γ/E<sub>gap</sub> = 0.064: 0.875; below the gap: sub-gap tails (1.89) | [73](../tutorials/73_keldysh_second_order_photocurrents) | K3 |
| second order, fermions, injection | `photogalvanic.injection_current` | `keldysh.photocurrent` | 2Γ tr χ / tr η = 1.0032; Weyl quantum 0.10 % | 1/2Γ law for Γ ≪ ω | [73](../tutorials/73_keldysh_second_order_photocurrents) | (test_keldysh_photo) |
| linear thermal Hall κ<sub>xy</sub>, magnons (number conserving and Bogoliubov) | `responses.linear` (local + magnetization), `kinetic.linear_MM` | `keldysh_bosons.transport_hall` (Smrčka–Středa moments with the Bose function, vacuum subtracted) | Γ → 0 / Matsumoto–Murakami and / `responses.linear`: 1 to rounding (kagome FM; honeycomb AFM in a field, N = 40); deviation ∝ Γ^1.94–2.00 | O(Γ²): 1 % at Γ/Δ<sub>min</sub> ≈ 0.13 (kagome), 0.087 (AFM + field) | [75](../tutorials/75_keldysh_bosons_magnon_hall) | K4, K5 |
| linear spin Nernst α<sup>s</sup><sub>xy</sub>, magnons | `responses.linear` (spin), `kinetic.linear_MM` | `keldysh_bosons.transport_hall(..., 'spin')` | Γ → 0 / kinetic: 1 to rounding (PT honeycomb AFM; κ<sub>xy</sub>/α<sup>s</sup> = 9 × 10⁻¹⁶ by symmetry) | O(Γ²): 1 % at Γ/Δ<sub>min</sub> ≈ 0.047 (PT AFM) | [75](../tutorials/75_keldysh_bosons_magnon_hall) | K4 |
| magnon lifetimes (Born impurities, Gilbert) | `lifetimes.Lifetimes`, `gilbert_rates` | `keldysh_bosons.onshell_rates` of Σ<sup>R</sup>(ω) (Born + Gilbert, BdG metric) | rounding (10⁻¹⁵); k = 0 AFM linewidth = αA₀ (Kamra et al. 2018) | off shell: the full A(k, ω) | [75](../tutorials/75_keldysh_bosons_magnon_hall) | K6 |
| κ<sub>xy</sub>, α<sup>s</sup> with Σ(ω) (Born + Gilbert) | `responses.linear(..., tau=Lifetimes)` (intrinsic Hall: τ-independent) | `keldysh_bosons.transport_hall_sigma` (Bastin density with G′ = −G(η − Σ′)G; Born with its Kramers–Kronig shift) | number-conserving magnons (kagome FM, Gilbert α = 0.02): ε route = μ route, −1.06 % from the clean value; Bogoliubov magnets, `projection="quasiparticle"` (diagonal of T<sup>†</sup>ΣT, the kinetic rates): tends to the kinetic value as Σ → 0 (4 % at T = 0.5, 1/τ = 0.21–0.43 J, AFM + field) | **open**: the full Σ of a Bogoliubov magnet (Gilbert ∝ 𝟙, site impurities) mixes α and β modes; the bare bubble then gains a term independent of the damping strength (κ<sub>xy</sub> of the wrong sign, same at Σ/4). Needs the vertex corrections of the same Σ before it is a prediction | [75](../tutorials/75_keldysh_bosons_magnon_hall) | test_keldysh_bosons |

## Pending

| response | kinetic routine | Keldysh check needed |
|---|---|---|
| second order in ∇T (nonlinear thermal Hall, the paper's κ<sup>(n)</sup>) | `responses.second_order` | bosonic Keldysh at second order: Luttinger vertices ε v and ε² w, Bose weights (the photocurrent machinery of `keldysh.photocurrent` with ε-dependent vertices) |
| second order with Born disorder | `extrinsic_nonlinear` (open xfail) | ladder vertex at second order; energy-dependent Σ has no closed energy integrals |
| magnon Hall with disorder vertex (side jump, skew for magnons) | `impurity.BogoliubovImpurityTransport` | bosonic ladder (the fermionic `BornDisorder` ladder with the metric η) |
| κ<sub>xy</sub> with the full Σ of a Bogoliubov magnet (α–β mixing by Gilbert damping and site impurities) | none yet (the kinetic theory keeps only the diagonal rates) | vertex corrections of the same Σ (impurity ladder; bath vertex of the Gilbert term), then decide whether the damping-independent term of tutorial 75 survives |
| finite q (nonlocal, space–time) | `spacetime`, `wigner` at finite q | G(k ± q/2, ω ± Ω/2) bubbles |
| interfaces (spin pumping, spin Seebeck g<sub>s</sub>) | `accumulation`, `nonlocal_pt` | NEGF with lead self-energies (stage 5) |

References: Bastin et al., J. Phys. Chem. Solids 32, 1811 (1971); Smrčka and Středa, J. Phys. C 10, 2153 (1977);
Crépieux and Bruno, PRB 64, 014416 (2001); Sinitsyn et al., PRB 75, 045315 (2007); Sipe and Shkrebtii, PRB 61, 5337
(2000); Matsumoto and Murakami, PRL 106, 197202 (2011); Qin, Niu and Shi, PRL 107, 236601 (2011); Kamra, Troncoso,
Belzig and Brataas, PRB 98, 184402 (2018); Klingler et al., APL 110, 092409 (2017).
