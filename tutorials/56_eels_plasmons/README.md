# 56 · Virtual EELS: plasmons and Landau damping of a 2D electron gas

> **Lesson 3.13** · level 3, nonlinear, light, lab · ⏱ 40 minutes · 🔬 virtual experiment (⚡ electrons)
> **Before:** [lesson 3.12](../54_arpes_kink_polarons) (virtual ARPES) · **Next:** [lesson 3.14](../57_optics_raman_stm) (optics, Raman and STM spectra)

## 🎯 What you will learn

* what an electron energy-loss spectrometer measures: the loss function −Im 1/ε(q, ω);
* the Lindhard function of a 2D electron gas and the random-phase approximation (RPA);
* the 2D plasmon: ω ∝ √q at small q, and how it dies (Landau damping) when it enters the particle–hole continuum;
* the f-sum rule, a check of the whole loss function.

**References:** F. Stern, PRL **18**, 546 (1967); G. F. Giuliani and G. Vignale, *Quantum Theory of the Electron
Liquid* (2005), Ch. 4; D. Pines and P. Nozières, *The Theory of Quantum Liquids* (1966), Ch. 3.

## 📐 The physics, from the density response to the loss spectrum

Hartree atomic units (ħ = e² = m<sub>e</sub> = 1) inside the module; `Gas2D.lab` and `to_lab` convert.

**1. What EELS measures.** A fast electron passing through (or reflected from) the sample transfers momentum q and
energy ω to its charge density. By the golden rule and the fluctuation–dissipation theorem the scattering rate is a
kinematic factor times the loss function (Pines and Nozières, Ch. 3)

$$
L(q,\omega) = -\mathrm{Im}\,\frac{1}{\varepsilon(q,\omega)} .
$$

The kinematic factor (∝ 1/q² in transmission, the surface loss function in reflection) is left out, as the
instrument constants of the neutron module.

**2. The Lindhard function.** The density response of the free 2D gas at T = 0, per area, with spin degeneracy
g<sub>s</sub> (Stern 1967; Giuliani and Vignale, Eq. (4.27)):

$$
\chi_0(q,\omega) = -N_0\Big[1-\frac{k_F}{q}\big(s(\nu_+)-s(\nu_-)\big)\Big],\qquad
N_0 = \frac{g_s m}{2\pi},\quad \nu_\pm = \frac{\omega+i0}{qv_F}\pm\frac{q}{2k_F},\quad s(\nu) = \sqrt{\nu-1}\sqrt{\nu+1} .
$$

χ₀(q, 0) = −N₀ for q < 2k<sub>F</sub>. Im χ₀ ≠ 0 in the particle–hole continuum
max(0, q²/2m − qv<sub>F</sub>) < ω < q²/2m + qv<sub>F</sub>.

**3. RPA and the plasmon.** The electrons screen the Coulomb interaction of the 2D sheet, v<sub>q</sub> = 2π/(ε<sub>b</sub>q):

$$
\varepsilon(q,\omega) = 1 - v_q\,\chi_0(q,\omega) .
$$

Above the continuum, ε = 0 is a pole of 1/ε: the plasmon. At small q, χ₀ → nq²/mω², so

$$
\omega_{pl}(q) \to \sqrt{\frac{2\pi n\,q}{\varepsilon_b\,m}} .
$$

This is the 2D √q law (Stern 1967): a 2D plasmon has no gap, unlike the 3D one. At larger q the plasmon meets the
upper edge of the continuum at q<sub>c</sub> and decays into electron–hole pairs: the sharp line becomes a broad hump
(Landau damping).

**4. The f-sum rule.** For any density response obeying particle conservation,

$$
\int_0^\infty \omega\,L(q,\omega)\,d\omega = \frac{\pi}{2}\,\omega_p(q)^2,\qquad \omega_p(q)^2 = \frac{2\pi n q}{\varepsilon_b m} ,
$$

whether the weight is in the plasmon pole, in the continuum, or both. The module docstring of
`src/qinetic/experiments/eels.py` has all of this in the package's notation.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `statistics = "fermi"`, `mu = -7.107121` | μ = −4t + E<sub>F</sub> with E<sub>F</sub> = 10.719 meV |
| `[lattice]` | square, a = 5.653 Å (GaAs) | only the band bottom matters |
| `[[hopping]]` | t = 1.77946 eV (entered as −t) | m* = 3.80998/(ta²) = 0.067 m<sub>e</sub>, the GaAs conduction band |
| `[charges]` | `charge = [1]` | |

`check.py` reads m* and E<sub>F</sub> from the input (n = m*E<sub>F</sub>/πħ² = 3 × 10¹¹ cm⁻²) and adds ε<sub>b</sub> = 12.9.

## ▶️ Run it

```bash
qkt check tutorials/56_eels_plasmons/input.toml
python tutorials/56_eels_plasmons/check.py results/tutorial_56      # about 5 s
```

**What `qkt check` tells you:**

```
fermions   : mu = -7.10712; energies measured from mu (bottom of the bands -0.01072)
bands      : -0.010719 to 14.225 from mu; mu crosses a band (metal)
```

**What to look at in the figure:** (a) the loss map (3 % energy resolution, small plasmon damping): the √q plasmon
above the particle–hole continuum, entering it at q<sub>c</sub> = 1.03 k<sub>F</sub>. (b) Loss spectra at 0.2 k<sub>F</sub> (sharp
plasmon) and 1.23 k<sub>F</sub> (Landau damped).

![EELS map of a GaAs 2DEG](../../docs/images/tutorial_56_eels.png)

## 🐍 The same from Python

```python
from qinetic.experiments import eels as EE

gas = EE.Gas2D.lab(n_cm2=3e11, m_star=0.067, eps_b=12.9)        # atomic units inside
w_pl, weight = gas.plasmon(0.1 * gas.kF)                         # pole and its weight pi / (d eps/d omega)
print(EE.Gas2D.to_lab(q=gas.kF)[0], EE.Gas2D.to_lab(omega=w_pl)[1])   # 0.013729 1/Å, 6.0294 meV
L = gas.eels_map(q_grid, omega_grid, dE=..., gamma=...)          # loss map with resolution and damping
```

## 📏 Convergence and common mistakes

* **Closed form, no grid.** χ₀ is analytic; the only grids are those of the map and of the f-sum integral.
* **The square-root branches.** s(ν) uses principal roots with the cut on [−1, 1]; a naive √(ν² − 1) gives the
  wrong sign of Im χ₀ below the real axis.
* **ε<sub>b</sub> matters.** The background dielectric constant of the host (12.9 for GaAs) lowers the plasmon by
  √ε<sub>b</sub> at small q.
* **Finding q<sub>c</sub>.** The plasmon search is done 10⁻¹² above the square-root edge of the continuum; a coarse
  ω grid misses the crossing.

## 🧪 From the model to a real experiment

High-resolution EELS in reflection (or momentum-resolved EELS in a TEM) measures L(q, ω) times the kinematic factor,
blurred by the energy resolution. No measured dispersion is compared yet: the published EELS data we found (e.g.
Nagao *et al.*, PRL **86**, 5747 (2001), a surface-state band on Si(111)) need band parameters we could not take from
the paper itself. The √q law and Landau damping are generic: the same analysis applies to any 2D metal once m*, n
and ε<sub>b</sub> are known.

## 📊 Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| m*, n from `input.toml` | 0.0670 mₑ, 3.000·10¹¹ cm⁻² | GaAs, n = m*E_F/πħ² |
| Re χ₀(0.3 k_F, ω) / N₀ above the continuum | 0.230876, 0.0449542 | quadrature (`ElectronGas2D`) |
| χ₀(q < 2k_F, 0) / N₀ | −1 | Stern (1967) |
| plasmon at 0.1 k_F | 6.02941 meV | 6.02941 meV (`ElectronGas2D.plasmon`) |
| plasmon at 10⁻³ k_F / √(2πnq/εm) | 1.0005 | 1 (Stern, q → 0) |
| f-sum at q = 0.1, 0.5 (pole), 2.5 k_F (no pole) | 1 (10⁻⁶) | (π/2)ω_p(q)² |
| q_c / k_F (plasmon enters the continuum) | 1.02578 | 1.02580, closed form |

```
chi0(q < 2k_F, 0) / N0                                 -1           -1  ok   (Stern 1967)
plasmon at 0.1 k_F (meV)                          6.02941      6.02941  ok   (ElectronGas2D.plasmon)
plasmon at 1e-3 k_F / sqrt(2 pi n q / eps m)      1.00052            1  ok   (Stern 1967 (small q))
f-sum at q = 2.5 k_F (pole: no)                         1            1  ok   ((pi/2) omega_p(q)^2)
q_c / k_F: plasmon enters the continuum           1.02578       1.0258  ok   (closed form below (plasmon() tests 1e-12 above the square-root edge))
```

## ✍️ Exercises

1. **The √q law.** Compute ω<sub>pl</sub>(0.04 k<sub>F</sub>)/ω<sub>pl</sub>(0.01 k<sub>F</sub>).
   <details><summary>Solution</summary>2.031, close to √4 = 2. The excess is the first correction to the √q law,
   which raises the plasmon as q grows.</details>
2. **A lower density.** n = 1 × 10¹¹ cm⁻²: the plasmon at 0.1 and 0.5 k<sub>F</sub>, and q<sub>c</sub>.
   <details><summary>Solution</summary>2.590 and 6.529 meV (6.029 and 16.36 meV at 3 × 10¹¹), and q<sub>c</sub> ≈ 1.39 k<sub>F</sub>
   (1.03 k<sub>F</sub> before). In units of k<sub>F</sub> a dilute gas is more strongly coupled (r<sub>s</sub> larger), so the plasmon
   stays out of the continuum longer.</details>
3. **Less screening.** ε<sub>b</sub> = 4 and ε<sub>b</sub> = 1 at n = 3 × 10¹¹ cm⁻².
   <details><summary>Solution</summary>ε<sub>b</sub> = 4: 10.46 and 25.02 meV at 0.1 and 0.5 k<sub>F</sub>, q<sub>c</sub> ≈ 1.95 k<sub>F</sub>.
   ε<sub>b</sub> = 1: 20.67 and 47.04 meV, and the plasmon does not enter the continuum below 4 k<sub>F</sub> (the end of the
   scan). At small q the ratio follows √ε<sub>b</sub>: 6.029 × √(12.9/4) = 10.83 against 10.46.</details>
4. **The f-sum rule with damping.** Why is the f-sum 1 at 2.5 k<sub>F</sub>, where there is no plasmon?
   <details><summary>Solution</summary>The sum rule is a property of the density response, not of the plasmon: beyond
   q<sub>c</sub> all the weight sits in the continuum, and the integral is still (π/2)ω<sub>p</sub>(q)². <code>gas.fsum(q)</code>
   returns the integral and the exact value: 1.7424 × 10⁻⁶ both (atomic units) at 2.5 k<sub>F</sub>.</details>

## 🔗 What comes next

* [Lesson 3.14](../57_optics_raman_stm): optical absorption, Raman and STM spectra.
* [Lesson 4.12](../50_finite_frequency): the optical conductivity and its sum rules.
* [Lesson 4.11](../49_bethe_salpeter_bound_states): the two-particle (Bethe–Salpeter) problems behind excitons and
  RPA.
