# 13 · Nonlocal transport and the spin Seebeck effect

**Goal:** turn the bulk magnon coefficients of a magnet into the two classic Pt-contact signals: the nonlocal
voltage between two strips and the longitudinal spin Seebeck effect (LSSE).

**Physics.** Magnons carry spin; their chemical potential μ diffuses through the film and relaxes over λ_m. A Pt
strip injects μ by the spin Hall effect, and a second strip at distance d detects it, so the signal decays as
e^{−d/λ_m}. In the LSSE a temperature gradient across the film drives a magnon spin current (coefficient L) into
the Pt on top. It grows as d² for thin films and saturates once d ≫ λ_m.

**Publication:** L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine, B. J. van Wees, Phys. Rev. B
**94**, 014412 (2016), Eqs. 30–32 and Table II; fit function of L. J. Cornelissen *et al.*, Nat. Phys. **11**,
1022 (2015).

## Run

```bash
qkt run tutorials/13_nonlocal_and_spin_seebeck/input.toml -o results/tutorial_13      # about 2 s
python tutorials/13_nonlocal_and_spin_seebeck/check.py
```

Output: `experiment_1_nonlocal.json` (`d_m`, `R_1w` and `R_2w` per unit strip length, `sigma_m`) and
`experiment_<n>_spin_seebeck.json` (`T`, `sigma_m`, `L`, `lambda_m`, `g_s`, `sigma_sse` in V/K, `V`).

## What to look at

* The magnet is a YIG stand-in: square ferromagnetic layers with the YIG spin-wave stiffness. The engine computes
  σ_m and L from the bands with `tau = "0.1 ps"`. Here σ_m = 9.9×10⁵ S/m and L = 3.7×10³ A/m; Table I of the
  paper gives 5×10⁵ S/m and 1.6×10⁴ A/m for 3D YIG. λ_m = 9.4 µm and the Pt values of Table II are inputs.
* `pt = {...}`: geometry and interface conductance g_s of the strips. The other Pt constants are those of Table II
  (σ_e = 2×10⁶ S/m, λ_s = 1.5 nm, θ = 0.11).
* `distances_um` are centre-to-centre distances. The film is 210 nm thick and the strips are 300 nm × 7 nm
  (geometry B of the paper).
* Several `[[experiment]]` tables of the same type are allowed; here three film thicknesses for the LSSE.

## Comparison with the publication (`check.py`)

| quantity | Qinetic | publication |
|---|---|---|
| nonlocal: decay length from the Nat. Phys. fit | 9.53 µm | λ_m = 9.4 µm |
| σ_SSE, film 0.25 / 0.5 / 200 µm | 0.0359 / 0.1434 / 100.42 nV/K | tanh(t/2λ_s) × Eq. 30, equal to 1e-6 |
| σ_SSE(0.5 µm)/σ_SSE(0.25 µm) | 3.995 | 4 (∝ d², d ≪ λ_m) |
| saturation | 100.4 nV/K | Eq. 32: 101.5 nV/K (transparent limit, 1 % off because g_s λ_m/σ_m ≈ 90) |

The factor tanh(t/2λ_s) is the finite Pt thickness, which Eq. 30 leaves out (t ≫ λ_s). The paper's 9.6 and 7.7 µV
injector accumulations, the SMR estimate and the closed 1D limits are checked in
`benchmarks/cornelissen2016_nonlocal_pt` (Python interface).

## Part 2: temperature dependence

```bash
python tutorials/13_nonlocal_and_spin_seebeck/check_temperature.py results/tutorial_13      # ~30 min on 12 cores
```

First with a constant τ (top row): the engine's σ_m(T), the LSSE of three films with λ_m = 9.4 µm, and λ_m(T)
from Gilbert damping. Then with **microscopic lifetimes τ(E, T)** (bottom row): four scattering channels of the
same magnons (`engines.lifetimes`, `engines.channels`), summed with Matthiessen's rule and put inside the Drude sums
(`bulk_from_engine(g, T, tau)` with `tau(k, E)`):

| channel | what sets it |
|---|---|
| site impurities (Born) | n = 0.06 per cell, V₀ = 10 meV: the one fitted number (it places the peak) |
| Gilbert damping | 2αE, α = 10⁻³ |
| magnon–phonon | exchange striction dJ/dr = 0.2 meV/a, square-lattice phonons (LA up to 12 meV) in equilibrium |
| four-magnon | Born, Dyson vertex of the same ferromagnet (normal processes) |

```python
from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS
fs = [SS.rate_of_energy(states.E, channel.rates(states)) for channel in channels]   # Gamma_c(E) on a coarse grid
b = NL.bulk_from_engine(g, T, SS.tau_of_energy(fs, energy_unit), alpha_G=1e-3, **units)   # tau(k, E) inside
```

![Magnon conductivity, LSSE and relaxation length against temperature; channel rates; LSSE with microscopic τ(T)](../../docs/images/tutorial_13_temperature.png)

| quantity (`check_temperature.py`) | Qinetic | reference |
|---|---|---|
| ζT/σ at 0.5, 1, 2 K | to 0.04, 0.1, 0.3 % | 2D parabolic band: [2T Li₂(z) − Δ ln(1−z)] / [−ln(1−z)], z = e^{−Δ/T} |
| impurity rate, 2–8 meV magnons | 1.099 meV | 2πnV₀²ρ(E), exact square-lattice DOS: 1.096 meV |
| magnon–phonon rate, 300 K / 150 K (1–4 meV magnons) | 2.07 | 2 (classical phonons) |
| **thick film (1 mm): LSSE peak** | **77 K**, then down to 0.65 of the peak at 300 K | ~75 K (Kikkawa et al. 2015) |
| peak vs thickness: 1 mm, 50, 5, 0.5 µm | 77, 78, 113, 119 K | moves up in thinner films (Kikkawa et al. 2015, Fig. 7) |
| σ_m(5 K)/σ_m(300 K) | 0.010 (constant τ: 0.007) | 0.14 measured (YIG, Cornelissen et al. 2016) |
| λ_m(T), microscopic | 9.4 µm (300 K) → 12.3 µm (10–20 K) | 9.6 µm (293 K), 5.5 µm (30 K) |

**How the peak arises.** At low T the impurity rate dominates, τ is constant and the signal grows with the thermal
magnon population. Magnon–phonon and four-magnon scattering grow with T and overtake the impurities near 100 K:
τ falls and the signal falls with it. In a thin film the signal is limited by d/λ_m instead (σ_SSE ∝ d²/λ_m² for
d ≪ λ_m), which does not depend on τ, so the peak moves to higher T. This is the explanation of Kikkawa et al.
(2015).

**What does not match.** σ_m of YIG falls much less on cooling than here, and the measured λ_m decreases on cooling
while ours increases slightly. Both point to physics missing from this 2D stand-in: the 3D density of states, the
subthermal magnons that dominate the measured transport, and the true magnon-number relaxation. Gilbert damping
(α = 10⁻³) alone gives λ_m ≈ 0.05 µm; the measured 9.4 µm needs a number relaxation 4·10⁴ times weaker. That
strength is fixed by λ_m(300 K) = 9.4 µm; only its temperature dependence is microscopic.

## Part 3: a 3D YIG magnon branch

```bash
python tutorials/13_nonlocal_and_spin_seebeck/check_yig3d.py results/tutorial_13      # ~15 s
```

`experiments/yig_magnons.py` replaces the 2D stand-in by the 3D acoustic branch of YIG: ε = Δ + Dk² with
D = 8.458×10⁻⁴⁰ J m² (Cornelissen et al. 2016, Table II), the in-plane Kittel gap, and one mode per primitive cell (k_D = 0.40 Å⁻¹). The rates are
LA-phonon scattering through exchange striction (exact kinematics, c_L = 7.2 km/s), boundaries at the film
thickness, an optional elastic floor, and a Gilbert-form number relaxation. They go into 3D Boltzmann sums.

![σ_m, λ_m and LSSE of the 3D YIG model](../../docs/images/tutorial_13_yig3d.png)

| quantity | Qinetic | reference |
|---|---|---|
| constant τ: σ_m and L at 300 K | equal to 2·10⁻³ | CPBDW Table I closed forms |
| physical model (b = 3, 210 nm): σ_m(293 K) | 6.9×10⁷ S/m | 5.1×10⁵ S/m (Cornelissen, Shan, van Wees 2016) |
| physical model: σ_m(5 K)/σ_m(293 K) | 0.009 | 0.14 |
| fit (b, floor, α_mr to σ_m(293 K), σ_m(5 K), λ_m(293 K)): λ_m(30 K) | 41 µm | 5.5 ± 0.7 µm |
| fitted model: LSSE peak, 1 mm / 50 / 5 / 0.5 µm | 15 / 20 / 150 / 250 K | ~75 K for thick films, moving up in thinner ones (Kikkawa et al. 2015) |

**What does not match, and why.** With physical couplings the 3D model conducts far too well. Exchange-striction
scattering grows like k⁴, so it barely touches the subthermal magnons. Through the log(k_BT/Δ) of the gapped 3D
band these magnons carry most of σ_N. Reaching 5.1×10⁵ S/m takes b ≈ 2.6×10³, against b ~ 1–10 for exchange
striction. A much stronger channel is missing: candidates are four-magnon scattering, anisotropic magnetoelastic
(B₁, B₂) coupling and the optical magnon branches. With that fit, λ_m rises on cooling (the data fall to a minimum
at 30 K) and the thick-film LSSE peak sits at 15 K. The 3D band is the right starting point. Part 2's 2D model,
with its one fitted impurity rate, still places the LSSE peak better. [Tutorial 68](../68_realistic_yig_magnon_transport/README.md)
tests those candidates with literature couplings and nothing fitted (`YIGMagnons.literature()`).

## Try next

* Flip the magnet (`spins = [-1]`, `Bz = -0.0862`): the LSSE changes sign (odd in M).
* `R_2w` is the thermally driven (second-harmonic) nonlocal signal, a prediction not compared with the paper.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_13_bands.png)

**`experiment_1_nonlocal.png`**: virtual experiment 1 (nonlocal)

![virtual experiment 1 (nonlocal)](../../docs/images/tutorial_13_experiment_1_nonlocal.png)

**`experiment_2_spin_seebeck.png`**: virtual experiment 2 (spin seebeck)

![virtual experiment 2 (spin seebeck)](../../docs/images/tutorial_13_experiment_2_spin_seebeck.png)

**`experiment_3_spin_seebeck.png`**: virtual experiment 3 (spin seebeck)

![virtual experiment 3 (spin seebeck)](../../docs/images/tutorial_13_experiment_3_spin_seebeck.png)

**`experiment_4_spin_seebeck.png`**: virtual experiment 4 (spin seebeck)

![virtual experiment 4 (spin seebeck)](../../docs/images/tutorial_13_experiment_4_spin_seebeck.png)
<!-- /figures -->
