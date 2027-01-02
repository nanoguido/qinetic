# 67 · Full collision operator of the density matrix: populations and coherences

**Goal:** replace the relaxation rates of the interband coherences in the Wigner equation (tutorial 65) with the
microscopic collision operator of the whole magnon density matrix, built from the same processes as the population
operator of the package.

**Physics.**
* **Born–Markov collisions.** Disorder at second order, Markov limit:
  J[N] = −∫₀^∞ dt ⟨[W, [e^{−iKt} W e^{iKt}, N]]⟩ with W = ηU (the bosonic metric enters through K = ηH). It is
  the quantum kinetic equation of Culcer, Sekine and MacDonald. Exact in q: the impurity transfers the same
  momentum to both sides of the Wigner pair k ± q/2.
* **Its blocks.** On the populations it is the golden rule of `Lifetimes`, entry by entry. On a coherence it is
  the dephasing (Γ_m + Γ_n)/2 plus in-scattering. Between them it couples populations and coherences: the
  disorder-induced coherence (side jump) and its feedback (skew).
* **Gilbert damping, exactly.** The LLG equation in the boson basis gives C_G[N] = A H₊ N + N ηH₋Aη. For a
  ferromagnet this is the relaxation-time form. For a BdG basis it is not.
* **Who relaxes to what.** The bath channels (Gilbert, phonons) relax to the local equilibrium N_loc. Impurities
  are elastic and know no temperature: they act on N itself. Their term (J_q − J₀)[N_loc] is the anomalous
  distribution.
* **Boltzmann = Wigner on the populations.** With the linear drift and decoupled coherences, the Wigner equation is
  the space-time Boltzmann equation of tutorial 64, to round-off. The coherences enter the populations as a
  self-energy (a Schur complement, Nakajima–Zwanzig).

**References:**
* D. Culcer, A. Sekine and A. H. MacDonald, PRB **96**, 035106 (2017); A. Sekine, D. Culcer and A. H. MacDonald,
  PRB **96**, 235134 (2017)
* N. A. Sinitsyn, A. H. MacDonald, T. Jungwirth, V. K. Dugaev and J. Sinova, PRB **75**, 045315 (2007)
* M. Simoncelli, N. Marzari and F. Mauri, PRX **12**, 041011 (2022); G. Caldarelli, M. Simoncelli, N. Marzari,
  F. Mauri and L. Benfatto, PRB **106**, 024312 (2022)
* A. Cepellotti and N. Marzari, PRX **6**, 041013 (2016); T. L. Gilbert, IEEE Trans. Magn. **40**, 3443 (2004)

## Run

```bash
python tutorials/67_full_coherence_collisions/check.py results/tutorial_67     # ~6 min on 12 cores (quick mode: ~17 s)
```

## Input

`input.toml`: the honeycomb ferromagnet `[fm]` and antiferromagnet `[afm]` of tutorial 65, and one table per check
(grid, T, disorder, Gilbert α, DMI values for the gap scan, the massive Dirac shell). From Python:

```python
from qinetic.engines import wigner as WG, impurity as IM
wg = WG.WignerGrid(model, N=24, shift=0.5)
fc = WG.FullCollision(wg, IM.white_noise(model, 0.25), sigma=0.2, alpha=2e-3)   # impurities + Gilbert
sol = WG.WignerSolver(wg, T=0.4, coherences=fc)                                # populations are inside fc
st = sol.solve(np.array([0.0, 0.01]), 0.0, "injection:spin")
fc.pinned(), fc.schur(local=True), fc.population_operator()                    # Boltzmann limit, NZ, RTA reference
WG.WignerSolver(wg, 0.4, populations=WG.MatrixCollision.from_spacetime(stb, idx, size), drift="linear")
```

## Reference figure

![Wigner against space-time Boltzmann; coherence corrections against Gamma/Delta; thermal Hall against the gap](../../docs/images/tutorial_67_full_coherence_collisions.png)

(a) Spin response to injection against q l: space-time Boltzmann (gray), Wigner with the linear drift (dots) and
exact in q (dashed). (b) Their differences: round-off for the linear drift; the exact-in-q drift and the
coherences grow with q l. (c) Coherence correction to the diffusion constant against Γ/Δ, relaxation-time
coherences and the full operator. (d) Local thermal Hall coefficient over the clean intrinsic value, against Δ/Γ.

## Comparison (`check.py`)

| Check | Qinetic | Reference |
|---|---|---|
| Population block vs `Lifetimes` C (AFM, BdG; impurities + Gilbert), max rel. diff. | 3.3e-15 | 0 (same golden rule) |
| Coherence self-rate − (Γ_m + Γ_n)/2 − forward in-scattering, / Γ | 2.9e-16 | 0 |
| Population ↔ coherence block / population block (Frobenius) | 0.38 | side jump and skew live here |
| FM Gilbert: full LLG operator vs relaxation rates 2αε | 2.5e-16 | 0 (unit metric) |
| Local spin created by impurity collisions, q = 0 and q = (0.07, −0.04), FM / AFM | ≤ 5e-17 | 0 (trace of a commutator) |
| min Re eig(C) / max \|eig\| at q = 0, FM / AFM | 9e-17 / −1e-15 | ≥ 0 (dissipative) |
| Onsager spin–heat, coherences pinned (Boltzmann), ratio − 1 | −4.6e-10 | 0 |
| Onsager, full operator, ratio − 1 (coherence term of the local-equilibrium drive) | 1.3e-4 | ∝ α², same as RTA coherences (ratio 3.996 for α → α/2; full/RTA − 1 = 3e-11) |
| Wigner (linear drift) vs `engines.spacetime`: χ(q, ω), q l = 0.01–10, ω = 0, 0.05 | 3.6e-15 | 0 (same equation) |
| D_eff(q), Wigner vs spacetime | 3.2e-13 | 0 |
| Longest relaxation length: Wigner pole on imaginary q / spacetime pencil | 6.53262 / 6.53262 | equal |
| Exact-in-q drift vs linear drift, \|χ ratio − 1\| at q l = 0.1 / 1 / 3 | 6.5e-5 / 0.038 / 0.41 | O(q³) of the drift |
| RTA coherences on vs pinned, at q l = 0.1 / 1 / 3 | 3.8e-7 / 2.6e-4 / 3.1e-3 | |
| D correction, RTA coherences, Δ/Γ = 16.4 → 3.2 | −7.7e-9 → −2.3e-8 | |
| D correction, full operator, Δ/Γ = 16.4 → 3.2 | −1.3e-4 → −1.0e-4 | no single power of Γ/Δ |
| Local κ_xy / clean intrinsic, RTA vs full, Δ/Γ = 16.4 | 0.9702 vs 0.9744 | |
| Local κ_xy / clean intrinsic, RTA vs full, Δ/Γ = 3.2 | 0.9515 vs 0.9540 | |
| Schur complement (Nakajima–Zwanzig) D / full solve D − 1 | −1.9e-15 | 0 (exact projection) |
| k-local coherence self-energy: D correction / full correction | 0.997 | in-scattering of coherences ≈ 0.3% |
| Massive Dirac: σ_xx (full Wigner) / Boltzmann (Born populations) | 0.9991 | 1 |
| Massive Dirac: extrinsic σ_xy (τ⁰, full (fourth=True) − RTA coherences) / kinetic parts (stationary) | 0.9990 | 1 |
| Massive Dirac: extrinsic σ_xy / Sinitsyn et al.: σ^sj + σ^adist + σ^sk(4a) | 0.9966 | 1 (Eqs. 58, 68; O(σ²) broadening shift) |
| Massive Dirac, Redfield ladder only (fourth=False) / σ^sj + σ^adist + σ^sk(4a)/3 | 0.9980 | 1 (ladder part (c) = 1/3 of 4a) |


Numbers of the full run: `results/tutorial_67` (printed table).

## Born forms and the fourth-order skew rates

The Born collision integral comes in two forms that agree on the populations and differ on the coherences:

* **Born–Markov (Redfield)**, J[N] = −∫₀^∞ dt ⟨[W, [W(−t), N]]⟩ (Culcer, Sekine & MacDonald 2017), used by
  `FullCollision`. Its out-scattering of a coherence sits at the energy of the partner state. Its skew ladder is
  only part (c) of Sinitsyn's Gaussian ω^(4a), one third of it.
* **Stationary**, g = (1/2πi)∫dε G^R [U, N] G^A and J = (i/ħ)⟨[U, g]⟩ (Atencia, Xiao & Culcer 2023, Eq. 2). It is
  exact for a stationary density matrix, and it is the default of `ExtrinsicNonlinear`/`ElectricNonlinear`. Its
  ladder is the whole ω^(4a), (a) + (b) + (c). It also makes the Fermi-sea sources of the electric drive cancel
  state by state: a band insulator keeps its clean Hall conductivity (tutorial 72).

`FullCollision(..., fourth=True)` and `ExtrinsicNonlinear(form="redfield")` (where fourth is on by default) add the
missing (a) + (b) rates as a population superoperator. Their Hall response then equals the stationary one (massive
Dirac: 2.5e-5 apart). Section 7 checks all three against Sinitsyn et al.

| massive Dirac, window at E0 = 0.7, σ = 0.03 | total σ_xy / Sinitsyn (int + sj + adist + sk(4a)) |
|---|---|
| stationary (default) | 0.99817 |
| Redfield + (a + b) (`fourth=True`) | 0.99820 |
| Redfield, ladder only (v ≤ 1.1) | 0.8586 (the (a + b) rates it lacks: 0.9956 × 2/3 sk(4a)) |
| stationary, Richardson in σ² (σ = 0.03, 0.02) | 0.999997 |

The deviation at finite σ is the O(σ²) shift of the Gaussian energy δ (σ = 0.03, 0.02, 0.015: 0.99817, 0.99919,
0.99954). The grid is converged (n_φ = 24 → 32 leaves six digits unchanged).

**References:** R. B. Atencia, D. Xiao and D. Culcer, PRB **108**, L201115 (2023). For a careful Keldysh derivation of the
interband collision terms (band non-diagonal self-energies, a symmetrized Kadanoff–Baym ansatz), see E. Trukhan and
N. H. Protik, arXiv:2512.04835 (2025), who also find occupations and coherences interdependent.

## Known limitations

* **Dense operator.** C has (P d²)² entries: grids up to N ≈ 36 for two bands.
* **Inelastic channels.** Magnon–magnon and magnon–phonon operators act on the coherences only through their
  secular dephasing (Γ_m + Γ_n)/2.
* **Born, no principal part.** Band renormalization and crossed (pair-of-impurities) diagrams are left out, as in
  Culcer et al. and Sinitsyn et al.

## Try next

* `FullCollision(..., populations=MatrixCollision.from_linear_boltzmann(C, W, idx, size))`: add a four-magnon or
  magnon–phonon operator (tutorials 47, 33) to the impurities.
* The spin Nernst edge accumulation of tutorial 65 with the full-operator coefficients.
