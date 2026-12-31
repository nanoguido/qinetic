# 64 · Space-time Boltzmann equation: from collision operators to lengths

**Goal:** get diffusion constants, relaxation lengths and real-space profiles of a source from the collision
operators themselves, instead of putting them into a drift-diffusion model by hand. Three cases: a gray model with
closed forms, lattice magnons with the package's full collision operator, and nonlocal magnon transport in YIG.

**Physics.**
* **Equation.** With a drift term, the linearized Boltzmann equation of the band distribution reads
  W(∂_t + v·∇)φ = −Cφ + bS. For fields ∝ e^{i(q·r − ωt)} it becomes (C − iωW + iW q·v)φ = bS, exact in q. The
  response of a density o·φ is χ(q, ω). At q = 0 it is the bulk kinetics of tutorial 52. Large q is the ballistic
  regime.
* **Relaxons.** C is decomposed once in the eigenmodes of W^{-1/2}CW^{-1/2} (Cepellotti and Marzari 2016). Their
  velocity matrices V make every (q, ω) cheap. For q along one direction and fixed ω, one more eigen-decomposition
  gives χ for all |q| at once. At ω = 0 its eigenvalues are real lengths ℓ_j. A plane source then gives an exact sum
  of exponentials Σ_j c_j e^{−|x|/ℓ_j}/ℓ_j (Chiloyan et al. 2021). The longest ℓ_j is the decay length of every
  nonlocal signal far from the source.
* **Diffusion.** The slowest relaxon (rate Γ) spreads with D = Σ_j V_{0j}²/(Λ_j − Γ). For a conserved number this is
  the Einstein relation D = σ/χ, and λ = √(D/Γ) is the diffusive relaxation length. A finite λ needs a channel that
  relaxes the number (Gilbert damping for magnons).
* **Closed forms (gray model, one speed v, one rate γ that conserves the number).** The angular average of
  1/(a + iqv cos θ), with a = γ + γ_r − iω, gives χ = F/(1 − γF):
  * 3D: F = arctan(qv/a)/(qv). This is Eqs. 7–8 of Hua and Minnich (2014) for one phonon group.
  * 3D pole: setting ω = −iΓ gives Γ(q) = γ(1 − x cot x), x = qv/γ. The pole exists for x < π/2.
  * 3D static response: D_eff/D = 3(x/arctan x − 1)/x².
  * 2D: F = 1/√(a² + q²v²). The static pole q = i/λ gives λ = v/√(γ_r(2γ + γ_r)).

**References:**
* A. Cepellotti and N. Marzari, PRX **6**, 041013 (2016): relaxons, velocity matrices
* V. Chiloyan, S. Huberman, Z. Ding, J. Mendoza, A. A. Maznev, K. A. Nelson and G. Chen, PRB **104**, 245424 (2021):
  Green's function of the Boltzmann equation with the full scattering matrix
* C. Hua and A. J. Minnich, PRB **89**, 094302 (2014): gray and spectral transient-grating solution (arXiv:1402.1449)
* L. J. Cornelissen, J. Liu, R. A. Duine, J. Ben Youssef and B. J. van Wees, Nat. Phys. **11**, 1022 (2015):
  nonlocal magnon transport in YIG, λ = 9.4 ± 0.6 µm (arXiv:1505.06325)
* L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB **94**, 014412 (2016):
  magnon diffusion theory and its length scales (arXiv:1604.03706)

## Run

```bash
python tutorials/64_spacetime_boltzmann_magnons/check.py results/tutorial_64     # ~45 s on 12 cores
```

No `qkt` run is needed: `check.py` reads `input.toml` and works in Python.

## Input

`input.toml` has one table per section: `[gray]` (speed, rates, angles), `[magnons]` (the square-lattice ferromagnet
of tutorial 52 with four-magnon, magnon–phonon and Gilbert channels, q points, FFT grid), `[yig]` (temperature,
measured σ_m and λ, film thickness, FMR damping, grids). In Python:

```python
from qinetic.engines import lifetimes as LT, spacetime as STB
life = LT.Lifetimes(states, {"4m": ch4, "mp": mp, "gilbert": LT.GilbertDamping(1e-4)}, T=T)
stb = STB.SpaceTimeBoltzmann.from_lifetimes(life)       # or (C, W, v), or from_linear_boltzmann(lb, v)
b, o = STB.lifetimes_vectors(life)["number"]            # also 'energy', 'number_current', 'energy_current'
stb.response(o, b, q, omegas)                           # chi(q, omega); method 'relaxon' | 'pencil' | 'direct'
stb.relaxon_diffusion()                                 # Gamma, D, sqrt(D / Gamma) of the slowest relaxon
stb.relaxation_lengths(o, b)["longest"]                 # exact static decay length along x
stb.effective_diffusion(o, b, q); stb.slowest_mode(q)   # D_eff(q); diffusion pole mu(q)
stb.profile_1d(o, b, x)                                 # plane source, exact; profile_1d_fft for any omega
stb.profile_2d_fft(o, b, L, N)                          # point source in the plane
STB.conserving_relaxation(w, rates, "number")           # relaxation-time operator that conserves the number
```

Conventions: fields e^{i(q·r − ωt)}, as `ac_response`; ħ = k_B = 1 in sections 1–2 (lattice units); YIG in ps and
µm. All (q, ω) points run on `parallel.pmap` with the same numbers for any number of workers.

## Reference figure

![gray closed forms, magnon diffusivity, 2D point source, YIG nonlocal decay](../../docs/images/tutorial_64_spacetime_boltzmann_magnons.png)

(a) Gray 3D model: static effective diffusivity, engine against Hua and Minnich (2014), and the diffusion pole.
(b) Lattice magnons with four-magnon and phonon scattering: D_eff(q) from diffusive to ballistic. (c) Point source
in the plane with Gilbert damping (λ ≈ 1200 lattice units). (d) YIG at 300 K: the profile of a line source, the
measured decay, and the prediction with the FMR damping (λ = 0.23 µm, below the frame after a few µm).

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| gray 3D: χ(q, ω) / Hua–Minnich, Kn 0.1–3, ωτ 0–1 | 3e-14 (max deviation) | Eqs. 7–8 |
| gray 3D: diffusion pole Γ(q) / γ(1 − x cot x) | 2e-14 | closed form above |
| gray 2D: longest length / v/√(γ_r(2γ+γ_r)) | 1.000000000 | closed form above |
| magnons: χ_NN(q=0, ω) / LinearBoltzmann.ac | 2e-13 | tutorial 52 |
| magnons: χ_JJ(0, 0) / Lifetimes.conductivity | 1.000000 | static Boltzmann solution |
| magnons: relaxon D / Einstein σ_N/χ_N | 1.000000 | Einstein relation |
| magnons + Gilbert: slowest rate / ⟨2αE⟩ | 0.995 | first-order perturbation |
| magnons + Gilbert: √(D/Γ) / exact longest length | 1.007 | diffusion limit |
| YIG: decay length, fit 10–40 µm | 9.34 µm (α_mr fitted) | 9.4 ± 0.6 µm (Cornelissen 2015) |
| YIG: exact length / drift-diffusion √(σ_N/R) | 0.999999 | Cornelissen et al. 2016 |
| YIG: λ with the FMR α = 1e-4, no fit | 0.23 µm | 0.1–1 µm estimate of Cornelissen et al. 2016; 9.4 µm measured |

**Inputs and outputs for YIG (be careful here).** The magnon band (stiffness, gap) and the phonon parameters come from
`experiments/yig_magnons`. Two numbers are fitted, with the drift-diffusion formulas: the exchange-striction strength
b = 3.6×10³ to σ_m = 5×10⁵ S/m (Cornelissen et al. 2016, Table II), and the number-relaxation α_mr = 6.9×10⁻⁹ to
λ = 9.4 µm. So the 9.34 µm row is a consistency check, not a prediction (the 0.6 % gap is the coarser k grid). What the
space-time solution adds is the statement that drift diffusion is exact here: every other length is below 0.6 µm,
because the magnon mean free path at 300 K is nanometers. The only number that comes out without a fit is the one
with the FMR damping: 0.23 µm, forty times shorter than measured. Cornelissen et al. (2016) found the same gap with
their own estimate (0.1–1 µm) and concluded that thermal magnons lose their number much more slowly than the FMR
damping suggests.

**Known limitations.**
* Band-diagonal distribution only: no interband coherences (Berry-curvature and magnetization currents are phase B,
  `engines/wigner.py`).
* Infinite medium: Fourier only, no slabs, boundaries or contacts. Boundary scattering enters as a rate v/L_b.
* Linear response only.
* The dense relaxon decomposition costs O(P³) once. Beyond a few thousand states use method 'direct' (sparse LU
  per point). Truncating to the slowest relaxons (`n_relaxons`) is a Galerkin reduction: check it converges, and keep
  degenerate groups whole.
* The YIG model is isotropic (one acoustic branch, q along one axis). Elastic and magnon–phonon channels are
  conserving relaxation-time operators built from the microscopic rates, not the full microscopic operators. The
  lattice-magnon section uses the full operators.
* Static profiles need every relaxon to decay. With an exactly conserved quantity, use ω ≠ 0 or add the relaxing
  channel.

## Try next

* Set `alpha_mr` to the FMR value and lower T: where does the magnon mean free path reach the micron scale?
* Use `profile_1d_fft(..., omega=...)` for the frequency dependence of a nonlocal signal.
* Replace the gray model with the phonon operator of tutorial 47 (`LinearBoltzmann.from_phonons`) for a transient
  grating.
