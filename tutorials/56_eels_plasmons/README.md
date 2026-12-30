# 56 · Virtual EELS: plasmons and Landau damping of a 2D electron gas

**Goal:** compute the momentum-resolved energy-loss map of a two-dimensional electron gas and follow its plasmon
until it dies in the particle–hole continuum.

**Physics** (`qinetic.experiments.eels`).
* **Loss function.** EELS measures −Im 1/ε(q, ω). In the RPA ε = 1 − v_q χ₀ with v_q = 2πe²/(ε_b q).
* **Lindhard function.** χ₀ of the 2D gas in Stern's closed form (complex square roots), checked against the
  independent k-space quadrature of `engines.bethe_salpeter.ElectronGas2D`.
* **Plasmon.** A pole of 1/ε above the continuum, ω_pl → √(2πne²q/ε_b m) at small q (the 2D √q law).
* **Landau damping.** Inside the continuum the plasmon decays into electron–hole pairs: the sharp line becomes a
  broad hump. The crossing momentum q_c follows from Re χ₀ at the upper edge in closed form.
* **f-sum rule.** ∫ω(−Im 1/ε)dω = (π/2)ω_p(q)², with or without the pole: a check of the whole loss function.

**References:**
* F. Stern, PRL **18**, 546 (1967)
* G. F. Giuliani and G. Vignale, *Quantum Theory of the Electron Liquid* (2005), Ch. 4
* D. Pines and P. Nozières, *The Theory of Quantum Liquids* (1966), Ch. 3

## Run

```bash
qkt check tutorials/56_eels_plasmons/input.toml
python tutorials/56_eels_plasmons/check.py results/tutorial_56      # ~5 s
```

## Input

`input.toml` holds a square-lattice band with the GaAs lattice constant whose bottom is the GaAs conduction band
(m* = 0.067 mₑ), filled to n = 3·10¹¹ cm⁻². `check.py` reads m* and E_F from it and adds ε_b = 12.9. From Python:

```python
from qinetic.experiments import eels as EE
gas = EE.Gas2D.lab(n_cm2=3e11, m_star=0.067, eps_b=12.9)        # atomic units inside
w_pl, weight = gas.plasmon(q)                                    # pole and its weight pi / (d eps/d omega)
L = gas.eels_map(q_grid, omega_grid, dE=..., gamma=...)          # loss map, resolution and damping
q_invA, omega_meV = EE.Gas2D.to_lab(q, omega)
```

## Reference figure

![EELS map of a GaAs 2DEG](../../docs/images/tutorial_56_eels.png)

(a) Loss map (3 % energy resolution, small plasmon damping): the √q plasmon above the particle–hole continuum,
entering it at q_c = 1.03 k_F. (b) Loss spectra at 0.2 k_F (sharp plasmon) and 1.23 k_F (Landau damped).

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| m*, n from `input.toml` | 0.0670 mₑ, 3.000·10¹¹ cm⁻² | GaAs, n = m*E_F/πħ² |
| Re χ₀(0.3 k_F, ω) / N₀ above the continuum | 0.230876, 0.0449542 | quadrature (`ElectronGas2D`) |
| χ₀(q < 2k_F, 0) / N₀ | −1 | Stern (1967) |
| plasmon at 0.1 k_F | 6.02941 meV | 6.02941 meV (`ElectronGas2D.plasmon`) |
| plasmon at 10⁻³ k_F / √(2πnq/εm) | 1.0005 | 1 (Stern, q → 0) |
| f-sum at q = 0.1, 0.5 (pole), 2.5 k_F (no pole) | 1 (10⁻⁶) | (π/2)ω_p(q)² |
| q_c / k_F (plasmon enters the continuum) | 1.02578 | 1.02580, closed form |

No measured dispersion is compared yet: the published EELS data we found (e.g. Nagao *et al.*, PRL **86**, 5747
(2001), a surface-state band on Si(111)) need band parameters we could not take from the paper itself.

## Try next

* A smaller ε_b or a lower density: where does the plasmon enter the continuum?
* `gas.fsum(q)` with a damping γ in `eels_map`: the f-sum rule does not care how the weight is spread.
