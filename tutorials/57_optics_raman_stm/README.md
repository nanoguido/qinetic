# 57 · Lab spectra of bound states and superconductors: absorption, Raman, STM

**Goal:** turn bound states the code already has (excitons, magnon pairs) and a mean-field superconductor into the
spectra an optics or STM lab measures, with linewidths, thermal factors and units.

**Physics** (`qinetic.experiments.optical`, `qinetic.experiments.stm`).
* **Absorbance of a 2D layer.** A = Re σ/(ε₀c) = 4πα Re σ/(e²/ħ), with Re σ from the Bethe–Salpeter excitons of
  `IsotropicExcitons` (bound states and discretized continuum, each line a Lorentzian). Circular light picks the
  valley (σ^τ couples to s excitons in valley τ).
* **Two-magnon Raman.** The B1g ladder spectrum of `SquareAFMRaman` times n_B + 1 (Stokes) or n_B (anti-Stokes),
  convolved with the instrument line, in cm⁻¹.
* **STM.** dI/dV = ∫N_s(E)[−f′(E − eV)]dE. N_s from the lattice BCS mean field (each Bogoliubov level broadened by
  Γ) or from the Dynes formula |Re[(E + iΓ)/√((E + iΓ)² − Δ²)]|.

**References:**
* M. Shinada and S. Sugano, J. Phys. Soc. Jpn. **21**, 1936 (1966) (2D Elliott formula)
* W. Yao, D. Xiao and Q. Niu, PRB **77**, 235406 (2008); D. Xiao *et al.*, PRL **108**, 196802 (2012) (MoS₂ k·p)
* T. C. Berkelbach, M. S. Hybertsen and D. R. Reichman, PRB **88**, 045318 (2013) (MoS₂ excitons, r₀)
* A. V. Chubukov and D. M. Frenkel, PRB **52**, 9760 (1995) (B1g Raman)
* R. C. Dynes, V. Narayanamurti and J. P. Garno, PRL **41**, 1509 (1978); BCS, Phys. Rev. **108**, 1175 (1957)

## Run

```bash
qkt check tutorials/57_optics_raman_stm/input.toml
python tutorials/57_optics_raman_stm/check.py results/tutorial_57      # ~1 min
```

## Input

`input.toml` is the square-lattice Hubbard model of tutorial 31 (kinetic part, U = −1.5 set in `check.py`): the
superconductor of the STM part. The exciton and magnon models are set in `check.py`. From Python:

```python
from qinetic.experiments import optical as OP, stm as ST
D, v = OP.a_u(Delta_eV=1.66, hbar_v_eVA=3.51)                   # to atomic units
X = BS.IsotropicExcitons("dirac", Delta=D, v=v, eps=1.0, r0=41.47 / OP.BOHR_A)
A, sigma = OP.absorbance(X, omega_au, pol=+1, gamma=0.05 / OP.HARTREE_EV)
I_S, I_AS = OP.raman_spectrum(BS.SquareAFMRaman(), shift_cm, J_meV=130, T_K=300, fwhm=40)
G = ST.conductance(V, E, ST.dynes_dos(E, Delta, Gamma), T)      # or ST.bdg_dos(meanfield_model, E, Gamma, k)
```

## Reference figure

![Absorption, Raman and STM spectra](../../docs/images/tutorial_57_optics_stm.png)

(a) σ⁺ absorbance of one MoS₂-like valley, free-standing (no screening by a substrate), 50 meV lines: the 1s, 2s, 3s
excitons and the continuum. The thin-sheet formula assumes A ≪ 1, so read the 1s peak as an upper bound.
(b) Two-magnon B1g line for J = 130 meV (log scale): anti-Stokes is e^{−ħω/kT} ≈ 10⁻⁶ weaker at 300 K.
(c) Lattice BCS DOS against Dynes (Γ = 0.2Δ), and dI/dV at T = 0.1 T_c.

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| Elliott spectrum at 1s, 2s, edge + 1 Ry*, edge + 4 Ry* | 50.966, 2.518, 2.0041, 1.9199 | same (≤ 3·10⁻⁵), Shinada–Sugano lines + Sommerfeld continuum |
| Re σ/(e²/ħ), free Dirac valley, σ±, ω = 1.5Δ, 2.5Δ | 0.16863, 0.12171, 0.007284, 0.02238 | (1/16)(1 ± Δ/ω)², Lorentzian-broadened, to 0.2 % |
| massless absorbance per valley and spin | 0.0057313 | πα/4 |
| MoS₂-like 1s binding energy | 0.550 eV | 0.54 eV, Berkelbach *et al.* (parabolic μ = 0.25 mₑ) |
| Raman I_AS/I_S e^{ħω/kT} − 1 | 4·10⁻¹⁶ | 0 (detailed balance) |
| Raman peak in the lab spectrum (40 cm⁻¹ line) | 2956 cm⁻¹ | 2.818 J × 130 meV = 2955 cm⁻¹ |
| 2Δ(0)/k_BT_c (lattice mean field) | 3.524 | 3.528 (BCS) |
| lattice N_s/N_n at E = 0, Δ, 2Δ (Γ = 0.2Δ) | 0.1957, 1.271, 1.133 | Dynes: 0.1961, 1.292, 1.147 |
| G(0)/G_N of the BCS DOS at T = Δ/3 | 0.225725 | series 2(Δ/T)Σ(−1)ⁿ⁺¹nK₁(nΔ/T) |
| dI/dV at eV = 0.5Δ, Δ, 1.5Δ | to 10⁻⁹ | quadrature of Dynes × thermal window |
| dI/dV coherence peak at T = 0.1 T_c | 1.08 Δ | above Δ by the thermal smearing |

The lattice DOS differs from Dynes by 1–2 % at the coherence peak: the normal DOS of the square lattice is not
constant over a few Δ (van Hove point at E = 0, the chemical potential at −t). The MoS₂ binding energy uses the
massive Dirac model (Bloch form factors, μ = 0.257 mₑ) and is compared loosely (10 %) with the parabolic model of
Berkelbach *et al.*

## Try next

* `r0` and `eps` for a substrate (hBN encapsulation): the 1s binding energy and the Rydberg series change.
* `raman_spectrum(..., T_K=...)`: the temperature at which anti-Stokes becomes visible.
* `ST.bdg_dos(model, E, Gamma, k, electrons=range(n))` of the Néel mean field of tutorial 31 (a normal model: all
  orbitals are electrons): the tunnelling gap of an antiferromagnet.
