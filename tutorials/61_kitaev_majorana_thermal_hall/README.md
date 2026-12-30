# 61 · Kitaev Majoranas and the half-quantized thermal Hall effect

**Goal:** the thermal Hall conductivity of the matter Majoranas of Kitaev's honeycomb model, its half-quantized
plateau κ_xy/T = ½ (π/6) k_B²/ħ per layer — the signature of Ising anyons — and how it compares with α-RuCl₃.

**Physics.**
* **Exactly solvable.** In Kitaev's honeycomb model each spin splits into four Majoranas. In the flux-free sector
  (the ground state) the bond variables are static and the matter Majoranas c are free fermions,
  H = ½ Σ_k Ψ_k† h(k) Ψ_k with h = [[Δ, i f], [−i f*, −Δ]], f(k) = 2(J_z + J_x e^{ik·a_x} + J_y e^{ik·a_y}).
* **A field opens a gap.** The three-spin term κ (κ ~ h_x h_y h_z / Δ_v², third order in the field) adds
  Δ(k) = 4κ[sin k·a₁ − sin k·a₂ + sin k·(a₂ − a₁)]. The Dirac points at K, K′ acquire the gap 6√3|κ| and the lower
  band a Chern number ν = ±1.
* **Half a fermion.** A Majorana is half a complex fermion. The model is an ordinary fermion model for the engines,
  with species weight ½ (as for a Bogoliubov–de Gennes superconductor). The thermal Hall plateau is therefore half
  that of an integer quantum Hall edge: κ_xy/T = (ν/2)(π/6) k_B²/ħ, chiral central charge ½.
* **Finite T.** The free-Majorana κ_xy(T)/T leaves the plateau at T ≈ 0.3 × gap (5 % lower).

**What is beyond the code.** Only the flux-free sector. Thermally excited fluxes (visons) proliferate above
T* ≈ 0.012 J (in the units of Nasu, Yoshitake & Motome 2017) and wash out the plateau. That needs the sign-problem-free
Monte Carlo over flux configurations of Nasu et al. Not included either: phonons and their own thermal Hall
effect, interlayer coupling, and the non-Kitaev terms of real materials (Γ, J₃). Its interpretation in α-RuCl₃ is
still discussed: a value close to half-quantization was found again in other samples (Bruin et al. 2022), and a
phonon Hall effect was reported in the same material (Lefrançois et al. 2022). Tutorial 61 checks what the Majorana picture predicts, not which interpretation is right.

**References:**
* A. Kitaev, Ann. Phys. **321**, 2 (2006): the model, the Majorana spectrum, κ ~ h³, ν = ±1 and c = ½
* J. Nasu, J. Yoshitake and Y. Motome, PRL **119**, 127204 (2017): thermal transport at finite T with fluxes
* Y. Kasahara et al., Nature **559**, 227 (2018): half-integer plateau in α-RuCl₃
* J. A. N. Bruin et al., Nat. Phys. **18**, 401 (2022); É. Lefrançois et al., PRX **12**, 021025 (2022): the
  plateau in other samples, and a phonon Hall effect in α-RuCl₃
* L. Smrčka and P. Středa, J. Phys. C **10**, 2153 (1977); T. Qin, Q. Niu and J. Shi, PRL **107**, 236601 (2011):
  the free-fermion κ_xy(T) used as the independent check

## Run

```bash
python tutorials/61_kitaev_majorana_thermal_hall/check.py results/tutorial_61     # ~30 s
```

`check.py` builds the model and computes everything in Python (no `qkt run` table).

## Input

`input.toml` holds a `[kitaev]` table: J, the values of κ, the k grid and the temperatures (units of J,
k_B = ħ = 1). From Python:

```python
from qinetic.models import kitaev_honeycomb as KH
from qinetic.engines import responses as RS
from qinetic.engines.kinetic import QKTGrid
g = QKTGrid(KH.kitaev_majorana_model(J=1.0, kappa=0.1), N=96)
kxy_over_T = RS.linear(g, T, "heat", "gradient")["hall"] / (g.cell_area * T)   # per layer, k_B^2/hbar
KH.majorana_gap(0.1); KH.plateau(nu=1); KH.kappa_xy_si(kxy_over_T)              # 6 sqrt3 kappa, pi/12, W/(K^2 m)
```

## Reference figure

![Majorana bands with and without kappa; |kappa_xy|/T in units of (pi/6) k_B^2/hbar versus T for three kappa, with the free-fermion formula and the half-quantized value; Majorana gap versus kappa against 6 sqrt3 kappa](../../docs/images/tutorial_61_kitaev_majorana_thermal_hall.png)

(a) Majorana bands along Γ–K–M–Γ: gapless Dirac points at K for κ = 0 (dashed), gap 6√3κ for κ = 0.1 J.
(b) |κ_xy|/T per layer in units of (π/6)k_B²/ħ: the plateau ½ below the gap (dashed line), then the decrease;
dotted: the free-fermion formula written in `check.py`. (c) Majorana gap versus κ: minimum of ε(k) (dots) and 6√3κ.

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| H(k) of the model vs Kitaev's h(k) | 9 × 10⁻¹⁶ | 0 |
| Majorana gap / 6√3κ (κ = 0.005 … 0.15) | 1 (max deviation 2 × 10⁻¹⁶) | Kitaev 2006 |
| Chern number of the lower band (κ = 0.02, 0.05, 0.1) | 0.99999, 1, 1 | ν = 1 |
| κ_xy/T at T = 0.003 J, units (π/6)k_B²/ħ | −0.50003, −0.5, −0.5 | −ν/2 (Kitaev 2006) |
| κ_xy(T)/T vs the free-fermion formula, T ≥ 0.02 J | max deviation 6 × 10⁻⁵ | Smrčka–Středa / Qin–Niu–Shi |
| plateau, units (π/6)k_B²/ħ | 0.5 | α-RuCl₃: 0.5 within 3 % (Kasahara 2018) |
| bulk κ_xy/T, layer distance 5.72 Å | 8.27 × 10⁻⁴ W K⁻² m⁻¹ | — |

Sign: Qinetic's semiclassical convention gives κ_xy/T = −ν(π/12) (as σ_xy = −C in tutorial 18); the measured sign
depends on the field direction. Kasahara et al. measured at 4.5–5 T (tilted field) and 3.7–5.6 K. The numbers taken
from that paper (½ within 3 %, d = 5.72 Å) are from its main text.

## Try next

* Anisotropic couplings J_x ≠ J_y ≠ J_z: the gapped A phase (|J_z| > |J_x| + |J_y|) has ν = 0 and no plateau.
* Compare the free-Majorana curve with the finite-T result of Nasu et al. (2017), where fluxes are included.
* Phonon thermal Hall of the same sample (tutorial 21): what a phonon background adds.
