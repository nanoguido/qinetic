# 49 · Two-particle problems: Bethe–Salpeter bound states, Raman, excitons and RPA

**Goal:** go from one quasiparticle to two. Solve the two-particle (Bethe–Salpeter / ladder) equation for magnon
pairs and electron–hole pairs, and sum the RPA bubbles of an interacting electron system.

**Physics** (`qinetic.engines.bethe_salpeter`).
* **Two-magnon bound states.** The two-magnon sector of the XXZ ferromagnet with single-ion anisotropy is solved
  exactly (`FerromagnetTwoMagnon`). The kernel is the four-magnon vertex of tutorial 39 plus the exact kinematic
  correction: hopping onto an occupied site has amplitude −J√(S(2S−1)) instead of the boson value −JS√2. Bound
  states are the zeros of det[1 − 2G(E)M] outside the continuum (T-matrix with lattice Green functions);
  `mesh_spectrum` diagonalizes the same equation on a finite lattice.
* **Two-magnon Raman (B1g)** of the square-lattice Néel AFM (`SquareAFMRaman`). Linear spin waves plus the ladder
  sum of the final-state interaction: R ∝ −Im[I/(1 + I/4S)].
* **Excitons** of a massive Dirac (hBN/TMD-like) or parabolic two-band model (`IsotropicExcitons`). The BSE with a
  Coulomb or Rytova–Keldysh interaction is solved per angular momentum m, with the Bloch form factors. Optical
  weights follow the valley selection rules: σ^τ couples to s excitons, σ^−τ to d excitons (m = −2τ).
* **Exciton Berry curvature and exciton Hall effect** (`FiniteMomentumExcitons`). An exciton moving with
  centre-of-mass momentum Q carries a Berry curvature Ω_X(Q), inherited from the electron and hole bands. A force
  on the exciton (a gradient of its energy) then gives an anomalous velocity −Q̇ × Ω_X, opposite in the two valleys:
  an exciton valley Hall current. The BSE is solved at finite Q and Ω_X is computed from gauge-invariant Wilson
  loops of the exciton states.
* **RPA.** Lindhard bubble, Stoner and Néel instabilities of the Hubbard model (U χ₀ = 1), and the 2D plasmon,
  1 = v_q Re χ₀(q, ω).

**References:**
* H. Bethe, Z. Phys. **71**, 205 (1931); M. Wortis, Phys. Rev. **132**, 85 (1963)
* R. Silberglitt and J. B. Torrance, PRB **2**, 772 (1970) (single-ion bound states)
* C. M. Canali and S. M. Girvin, PRB **45**, 7127 (1992); A. V. Chubukov and D. M. Frenkel, PRB **52**, 9760 (1995) [CF]
* M. Shinada and S. Sugano, J. Phys. Soc. Jpn. **21**, 1936 (1966) (2D hydrogen); L. V. Keldysh, JETP Lett. **29**, 658 (1979)
* W. Yao, D. Xiao and Q. Niu, PRB **77**, 235406 (2008) (valley optical selection)
* E. C. Stoner, Proc. R. Soc. A **165**, 372 (1938); F. Stern, PRL **18**, 546 (1967)
* W. Yao and Q. Niu, PRL **101**, 106401 (2008) (exciton Berry curvature, Eq. (1); exciton Hall effect) [YN]
* J. Zhou, W.-Y. Shan, W. Yao and D. Xiao, PRL **115**, 166803 (2015) (Berry curvature of excitons in TMDs)
* T. Fukui, Y. Hatsugai and H. Suzuki, J. Phys. Soc. Jpn. **74**, 1674 (2005) (lattice Wilson loops)

## Run

```bash
qkt check tutorials/49_bethe_salpeter_bound_states/input.toml     # the square-lattice ferromagnet
python tutorials/49_bethe_salpeter_bound_states/check.py results/tutorial_49   # ~15 min on 12 cores (Raman meshes n = 600 and 300)
```

## Input

`input.toml` holds the square-lattice ferromagnet (S = 1/2, |J| = 1) of panel (b). The other models are set in
`check.py`. From Python:

```python
from qinetic.engines import bethe_salpeter as BS
fm = BS.FerromagnetTwoMagnon.from_config(cfg)            # or (d=1, S=1, J=1, Delta=1, D=0.5)
fm.bound_states(K), fm.continuum(K), fm.mesh_spectrum(nK, N)
R = BS.SquareAFMRaman(S=0.5, J=1.0); R.intensity(w), R.peak()
X = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=2.0, r0=0.0, valley=+1)
E, a, k, w = X.solve(m=0); X.absorption(omega, pol=+1)
BS.lindhard_static(e_k, e_kq, mu, T); BS.ElectronGas2D().plasmon(q)
F = BS.FiniteMomentumExcitons(X, N=40, n_phi=24)              # BSE at finite centre-of-mass momentum Q
E, b, uc, uv = F.solve([Qx, Qy], n_states=1)
Omega, E_Q = F.berry_curvature([Qx, Qy]); F.band_term([Qx, Qy])   # exact (Wilson loop) and YN band term
BS.exciton_hall_coefficient(Qs, Omega_Q, E_Q, T, density_zeta=0.1)
```

## Reference figure

![Bethe-Salpeter bound states and RPA](../../docs/images/tutorial_49_bethe_salpeter.png)

(a) Chain: two-magnon continuum, Bethe's bound state (S = 1/2) and the two bound states of S = 1 with D = 0.5 J.
(b) Square lattice: bound states split off near the zone boundary. (c) B1g Raman line, bare and with final-state
interactions. (d) Dirac excitons of one valley: the s series in σ+. σ− reaches only the m = −2 channel (weak, scaled
up); its first d exciton, n = 3, merges with the band edge. (e) 2D plasmon. (f) RPA U_c(T), Stoner and Néel.

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| HP four-magnon vertex | identical to `FerromagnetQuartic` | tutorial 39 |
| two-magnon spectra: 12-site chain (S = 1/2), 8-site chain (S = 1, D = 0.5 J), 4×4 (S = 1/2) | spin ED to 4·10⁻¹¹ | exact diagonalization in the spin basis |
| chain S = 1/2, bound state E_b(K) at K = π/2, 2π/3, π | 0.5, 0.75, 1 (exact) | Bethe (1931): JS(1 − cos K) |
| chain S = 1/2, XXZ Δ = 1.5, E_b(π/2) | 1.16667 | J(Δ² − cos² K/2)/Δ |
| chain S = 1, 3/2 with D: bound-state energies | T-matrix = Wortis cubic to 10⁻¹⁴ | Wortis (1963); Silberglitt–Torrance (1970) |
| square lattice, K = (π, π) | two bound states at 2zJS − J | Wortis (1963) |
| square lattice, K = (3π/4)(1, 1): T-matrix vs 32×32 lattice | 1.4·10⁻⁸ | finite lattice |
| B1g pair density, 0.2 < ω̄ < 0.99 | 3·10⁻⁴ (mesh n = 600) | CF Eq. (46) |
| B1g peak with final-state interactions, ω̄ = ω/8JS | 0.704616 (2D mesh, n = 600) | 0.704620 (CF Eq. (47), 1D integral) |
| B1g peak, S = 1/2 (CF / LSWT vertex) | 2.818 J / 2.814 J | 2.7 J Parkinson; 2.78 J CF Eq. (49); 2.92 J Canali–Girvin |
| bare B1g spectrum | divergence at 4J | CF Eq. (40) |
| 2D hydrogen: 1s, 2s, 3s, 2p, 3d | −4, −0.4444, −0.16, −0.4444, −0.16 Ry* (≤ 10⁻⁵) | −1/(n − ½)² |
| \|ψ₁ₛ(0)\|² πa*², oscillator strength 2s/1s | 8, 1/27 | Shinada–Sugano (1966) |
| massive Dirac 1s / 4Ry*, α = 0.4 … 0.0125 | 0.959 → 0.9995 | parabolic (hydrogen) limit |
| 2p(+1) − 2p(−1) splitting, valley K (α = 0.5) | +0.070 Ry* | Berry-phase splitting, Zhou *et al.* (2015) |
| interband circular polarization η(k), both valleys | 3·10⁻¹⁶ | Yao, Xiao and Niu (2008) |
| valley K: σ+ couples only to s, σ− only to d (m = −2) | exact | Xiao *et al.* (2012) |
| Rytova–Keldysh, r₀ = 2.5a*: 1s, 2s | −0.164049, −0.0503135 Ry* | independent real-space solver (H₀ − Y₀), 2·10⁻⁶ |
| Stoner χ₀ˢ, filling 0.6, T = 0.1 | 0.139685 | ∫ρ(−f′), exact DOS |
| Stoner U_c | 7.15898 (RPA = mean field) | tutorial 31 |
| Néel U_c, half filling, T = 0.1 | 1.47745 | 1 = U∫ρ tanh(ε/2T)/2ε (Hirsch 1985) |
| 2D plasmon, q = 0.01 … 0.3 k_F | 1.3·10⁻¹¹ | Stern (1967) closed form |
| ω_p(q)/√(2πnq/εm), q → 0 | 1 | Stern (1967) |

The B1g peak position depends on how the ladder is treated. Summed exactly at S = 1/2 (this tutorial) it is at
2.82 J. Chubukov and Frenkel expand in 1/S and find 2.78 J (their Eq. 49). The published values range from 2.7 J
(Parkinson) to 2.92 J (Canali–Girvin), so `check.py` asks only for a peak inside this range. The reference for the
numerics is the one-dimensional CF integral, Eq. (47), which the mesh reproduces to 7·10⁻⁶.

## Exciton Berry curvature and the exciton Hall effect (`check_exciton_hall.py`)

```bash
python tutorials/49_bethe_salpeter_bound_states/check_exciton_hall.py results/tutorial_49     # ~1 min (check.py runs it too)
```

The massive Dirac excitons of panel (d) (α = e²/εħv = 0.5), 1s state, units Δ = v = ħ = 1. The electron carries
the fraction α_e = m_e/M of Q, the hole the rest (½ each here).

![Exciton Berry curvature, dispersion and valley Hall coefficient](../../docs/images/tutorial_49_exciton_hall.png)

(a) Ω_X(Q) in the two valleys, exact and the band term of YN Eq. (1) (band curvatures weighted by |F_Q(k)|²); the
difference is the Q dependence of the envelope. (b) Exciton dispersion. (c) Valley Hall coefficient per exciton,
(σ_K − σ_K′)/n_X, for a gas with fugacity ζ = 0.1.

| quantity (`check_exciton_hall.py`) | Qinetic | reference |
|---|---|---|
| finite-Q BSE at Q = 0: 1s, 2p(−1), 2s, 2p(+1) | to 5·10⁻⁶ | radial BSE of `check.py` |
| conduction-band curvature, plaquette | −1.06725 | −τv²Δ/4d³ = −1.06725 |
| Ω_X(Q = 0) | −0.793126 | YN Eq. (1) band term −0.793127 (envelope terms vanish at Q = 0) |
| Ω_X(0.2) / band term | −0.7468 / −0.7557 | envelope terms: 1 % at Q = 0.2, 4 % at Q = 0.4 |
| random gauge of every Bloch state | 2·10⁻¹² | Wilson loop: gauge invariant |
| valley K′ / K | −1 | time reversal (valley-odd) |
| flux of the band term (Q = 0 envelope) / 2π | −1.0002 | −τ: two half-quantized Dirac fluxes |
| cold gas: σ_K / (n_X Ω_X(0)), T = 0.002Δ | 0.993 | YN: J = F × (1/ħ)∫ f Ω_X |
| exciton mass from E(Q), small Q | 1.205 | free pair m_e + m_h = 1 (reported, not checked) |

The curvature belongs to the exciton band, not to the band edges alone. At Q = 0 it is ¼(Ω_e + Ω_h) for equal
masses, averaged over the 1s envelope: −0.79 instead of the band-edge value ¼(Ω_e + Ω_h)(k = 0) = −1, because the
envelope spreads over k ~ 1/a*. The total Hall response of both valleys vanishes; the valley Hall
response does not.

## Try next

* `FerromagnetTwoMagnon(d=3, ...)`: where in the zone do bound states survive in 3D? (Use `n=400` in `bound_states`.)
* `vertex="hp"`: the truncated Holstein–Primakoff vertex; compare its bound states with the exact ones as S grows.
* `IsotropicExcitons(..., r0=...)`: the non-hydrogenic Rydberg series of a screened monolayer.
* `FiniteMomentumExcitons(X, alpha=0.3)`: unequal electron and hole masses; or `berry_curvature(Q, state=1)` for the
  2p(−1) exciton, whose curvature differs from the 1s one.
