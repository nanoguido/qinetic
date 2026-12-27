# 42 · Spin pumping and inverse spin Hall detection: ferromagnets and antiferromagnets

**Goal:** turn a precessing magnet into a dc spin current in Pt and a voltage you can measure. Do it for a driven
permalloy film, for a magnon mode of a dipolar ferromagnetic film, and for the two modes of an antiferromagnet.

**Physics.**
* **Pumping** (Tserkovnyak, Brataas and Bauer 2002): a moving magnetization pumps
  **j_s = (ħ/4π)[g_r m × ṁ − g_i ṁ]** into the metal. Its dc part along the precession axis is
  (ħωg_r/4π) sin²θ for a circular cone, and (ħωg_r/4π) m_x m_y for an ellipse.
* **Damping:** the lost angular momentum adds **Δα = gμ_B g_r / 4πM_s d** to the Gilbert damping. Measuring the extra
  linewidth gives back g_r.
* **ISHE:** in Pt, the spin current becomes a transverse charge field, E = θ_SH⟨J⟩/σ_N, with
  ⟨J⟩ = (2e/ħ)j_s (λ/t_N) tanh(t_N/2λ). For a strip of length L this gives Mosendz et al.'s Eq. 10.
* **Driven film:** the in-plane film precesses on the Kittel ellipse. The exact linearized LLG reproduces Ando et
  al.'s closed form, which is smaller than the circular-cone estimate by ω(H + 4πM)/γ(2H + 4πM)².
* **From a magnon mode:** a coherent mode with n magnons per spin S gives ⟨m × ṁ⟩ = −2ωn/S for a ferromagnet,
  whatever its ellipticity (u² − v² = 1).
* **Antiferromagnets** (Cheng, Xiao, Niu and Brataas 2014): j_s ∝ g_r(n × ṅ + m × ṁ), so each sublattice pumps
  like a ferromagnet. The two k = 0 modes (spin ±1, at ω₀ ∓ γB, Keffer–Kittel) pump opposite spins. The Néel cone
  is wide, so per magnon they pump (ω_E + ω_A)/ω₀ times more than a ferromagnet.

**References:**
* Y. Tserkovnyak, A. Brataas and G. E. W. Bauer, PRL **88**, 117601 (2002)
* O. Mosendz, J. E. Pearson, F. Y. Fradin, G. E. W. Bauer, S. D. Bader and A. Hoffmann, PRL **104**, 046601 (2010)
* K. Ando, S. Takahashi, J. Ieda, Y. Kajiwara, H. Nakayama, T. Yoshino, K. Harii, Y. Fujikawa, M. Matsuo, S. Maekawa
  and E. Saitoh, J. Appl. Phys. **109**, 103913 (2011)
* R. Cheng, J. Xiao, Q. Niu and A. Brataas, PRL **113**, 057601 (2014)
* F. Keffer and C. Kittel, Phys. Rev. **85**, 329 (1952); F. M. Johnson and A. H. Nethercot, Phys. Rev. **114**, 705
  (1959) (MnF₂ resonance)

## Run

```bash
qkt check tutorials/42_spin_pumping_ishe/input.toml
qkt bands tutorials/42_spin_pumping_ishe/input.toml -o results/tutorial_42
python tutorials/42_spin_pumping_ishe/check.py results/tutorial_42          # a few seconds
```

## Input

An MnF₂ stand-in: a square-lattice Néel antiferromagnet, S = 5/2, with MnF₂'s exchange and anisotropy fields
(H_E = 526 kOe, H_A = 8.2 kOe → ω_E = 4JS = 1472.8 GHz, ω_A = −K(2S − 1) = 22.96 GHz) and 10 kOe along the easy axis.
Energies in GHz. `check.py` adds the ferromagnets (Py|Pt from Mosendz et al.; a YIG film from
`qinetic.models.dipolar`) and the Pt strip (`experiments.nonlocal_pt.PtContact`). From Python:

```python
from qinetic.experiments import spin_pumping as SP
js = SP.pumped_current(omega, g_r, cone=theta)                     # J/m^2
V = SP.ishe_voltage(js, PtContact(thickness=15e-9, sigma_e=2.42e6, theta=0.0067, lambda_s=10e-9, length=1e-3))
SP.gilbert_enhancement(g_r, Ms, d); SP.mixing_conductance_from_linewidth(dH, dH0, f, Ms, d)
p = SP.driven_film_precession(omega, H, fourpiM, h_rf, alpha)        # exact LLG ellipse; p["cross"] = <m x dm/dt>
SP.pumping_from_mode(model, n, g_r, energy_J, band=0, S=S)           # from an LSWT mode (FM, AFM, BdG or collinear)
```

![Py|Pt ISHE voltage across the resonance (driven LLG vs the circular-cone estimate); Keffer–Kittel modes of the MnF₂ stand-in vs field, LSWT points; spin current pumped by the two antiferromagnetic modes vs a ferromagnet](../../docs/images/tutorial_42_spin_pumping.png)

## Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| Py\|Pt: V_ISHE (µV per mm of strip) | 1092.44 | Mosendz et al. Eq. 10 |
| Py\|Pt: j_s of the driven LLG film (J/m²) | 3.98099·10⁻⁸ | Ando et al. closed form |
| elliptical / circular-cone pump | 0.129808 | ω(H + 4πM)/γ(2H + 4πM)² × θ²/sin²θ |
| Δα → linewidth → g_r | 2.1·10¹⁹ m⁻² | input g_r |
| YIG film, k = 0 magnon (GHz), 1/L → 0 | 4.64201 | Kittel √(h(h + ω_M)) = 4.64203 |
| precession ellipse \|m_z\|/\|m_y\|, 1/L → 0 | 0.603025 | √(h/(h + ω_M)) = 0.603023 |
| pumped spin per magnon / (2ωn/S) | 1 | u² − v² = 1 |
| AFM modes (GHz) | 233.071, 289.071 | ω₀ ∓ γB (Keffer–Kittel) |
| MnF₂ ω₀ (GHz) | 261.07 | 260.8 (8.7 cm⁻¹, measured) |
| cone² down/up sublattice, lower mode | 1.42289 | classical two-sublattice LLG |
| pumped spin per magnon / ferromagnet | 5.72932 | (ω_E + ω_A)/ω₀ (Cheng et al.) |
| sign of the pumped spin, spin +1 / −1 mode | +, − | opposite |

**Try next:** a compensated vs an uncompensated interface (`sites=` in `pumping_from_mode`); the spin-flop field,
where the spin +1 mode goes soft; the backward-volume magnons of tutorial 41 as the pumping mode (k ≠ 0).
