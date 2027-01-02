# 42 · Spin pumping and inverse spin Hall detection: ferromagnets and antiferromagnets

> **Lesson 4.5** · level 4, interactions and collisions · ⏱ 40 minutes · 🧲 magnons + ⚡ electrons
> **Before:** [lesson 4.4](../41_dipolar_yig_film_bec) (dipolar magnons of a YIG film) · **Next:** [lesson 4.6](../46_impurity_extrinsic_hall) (impurity scattering and extrinsic Hall)

## 🎯 What you will learn

* how a precessing magnet pumps a spin current into an adjacent metal, and what it costs in damping;
* how the inverse spin Hall effect (ISHE) of Pt turns that spin current into a voltage;
* to get the pumped spin current from a magnon mode of any LSWT model, ferromagnet or antiferromagnet;
* why the two modes of an antiferromagnet pump opposite spins, and more per magnon than a ferromagnet.

**Publications:** Y. Tserkovnyak, A. Brataas and G. E. W. Bauer, Phys. Rev. Lett. **88**, 117601 (2002);
O. Mosendz, J. E. Pearson, F. Y. Fradin, G. E. W. Bauer, S. D. Bader and A. Hoffmann, Phys. Rev. Lett. **104**,
046601 (2010), Eq. (10); R. Cheng, J. Xiao, Q. Niu and A. Brataas, Phys. Rev. Lett. **113**, 057601 (2014).

## 📐 The physics, step by step

*Background:* the review Y. Tserkovnyak, A. Brataas, G. E. W. Bauer and B. I. Halperin, Rev. Mod. Phys. **77**,
1375 (2005); the Landau–Lifshitz–Gilbert equation in T. L. Gilbert, IEEE Trans. Magn. **40**, 3443 (2004).

**1. Pumping.** A magnetization direction **m**(t) moving at the interface with a normal metal emits the spin
current (Tserkovnyak, Brataas and Bauer 2002)

$$
\mathbf j_s = \frac{\hbar}{4\pi}\Big(g_r\,\mathbf m\times\dot{\mathbf m} - g_i\,\dot{\mathbf m}\Big),
$$

with the real and imaginary parts g<sub>r</sub>, g<sub>i</sub> of the spin-mixing conductance per area. Averaged over a
period, only the part along the precession axis survives: (ħωg<sub>r</sub>/4π) sin²θ for a circular cone of angle
θ, and (ħωg<sub>r</sub>/4π) m<sub>x</sub>m<sub>y</sub> for an ellipse of semi-axes m<sub>x</sub>, m<sub>y</sub>.

**2. Damping.** The angular momentum that leaves the magnet adds to the Gilbert damping of a film of thickness d
(Tserkovnyak, Brataas and Bauer 2002):

$$
\Delta\alpha = \frac{g\mu_B\,g_r}{4\pi M_s d}.
$$

Measuring the extra linewidth gives back g<sub>r</sub>.

**3. ISHE.** In Pt of thickness t<sub>N</sub> and spin-diffusion length λ, the spin current decays and is converted into
a transverse charge field E = θ<sub>SH</sub>⟨J⟩/σ<sub>N</sub>, with the thickness-averaged charge current
⟨J⟩ = (2e/ħ) j<sub>s</sub> (λ/t<sub>N</sub>) tanh(t<sub>N</sub>/2λ). Over a strip of length L this is the voltage of
Mosendz et al., Eq. (10).

**4. The driven film is an ellipse.** An in-plane film precesses on the Kittel ellipse. The exact linearized LLG
reproduces the closed form of K. Ando *et al.*, J. Appl. Phys. **109**, 103913 (2011), smaller than the circular-cone
estimate by ω(H + 4πM)/γ(2H + 4πM)².

**5. From a magnon mode.** A coherent mode with n magnons per spin S precesses with ⟨**m** × **ṁ**⟩ = −2ωn/S for a
ferromagnet, whatever its ellipticity, because u² − v² = 1 (para-unitarity; J. H. P. Colpa, Physica A **93**, 327
(1978)). `SP.pumping_from_mode` reads the precession of every site from the LSWT eigenvector.

**6. Antiferromagnets** (Cheng, Xiao, Niu and Brataas 2014): j<sub>s</sub> ∝ g<sub>r</sub>(**n** × **ṅ** +
**m** × **ṁ**), so each sublattice pumps like a ferromagnet. The two k = 0 modes of an easy-axis antiferromagnet carry
spin ±1 and sit at (F. Keffer and C. Kittel, Phys. Rev. **85**, 329 (1952))

$$
\omega_\mp = \omega_0 \mp \gamma B,\qquad \omega_0 = \sqrt{\omega_A(2\omega_E+\omega_A)},
$$

and pump opposite spins. The Néel cone is wide (the two sublattices precess with different cones), so per magnon
they pump (ω<sub>E</sub> + ω<sub>A</sub>)/ω₀ = u² + v² times more than a ferromagnet.

## 🧾 The input, line by line (`input.toml`)

An MnF₂ stand-in: H<sub>E</sub> = 526 kOe, H<sub>A</sub> = 8.2 kOe, energies in GHz (γ = 2.80 GHz/kOe).

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 2.5` | Mn²⁺ |
| `[lattice]` | two-site checkerboard cell, `spins = [1, -1]` | Néel order along z |
| `[[interaction]]` heisenberg | `J = 147.28`: ω<sub>E</sub> = 4JS = 1472.8 GHz | antiferromagnetic |
| `[anisotropy]` | `K = -5.74`: ω<sub>A</sub> = −K(2S − 1) = 22.96 GHz | easy axis; the (2S − 1) is the quantum single-ion factor |
| `[field]` | `Bz = 28.0` (10 kOe along the easy axis) | splits the two modes by 2γB |

`check.py` adds the ferromagnets (Py\|Pt from Mosendz et al.; a YIG film from `qinetic.models.dipolar`) and the Pt
strip (`experiments.nonlocal_pt.PtContact`).

## ▶️ Run it

```bash
qkt check tutorials/42_spin_pumping_ishe/input.toml
qkt bands tutorials/42_spin_pumping_ishe/input.toml -o results/tutorial_42
python tutorials/42_spin_pumping_ishe/check.py results/tutorial_42          # a few seconds
```

**What `check.py` prints** (excerpt):

```
Py|Pt: V_ISHE from j_s and the Pt strip (uV per mm)         1092.44      1092.44  ok   (Mosendz et al. Eq. 10)
  elliptical / circular-cone estimate                      0.129808     0.129808  ok   (w (H + 4piM) / gamma (2H + 4piM)^2 x cone^2 / sin^2 cone)
AFM k = 0 modes: lower (GHz)                                233.071      233.071  ok   (Keffer-Kittel w_0 - gamma B)
AFM k = 0 modes: upper (GHz)                                289.071      289.071  ok   (w_0 + gamma B)
MnF2 antiferromagnetic resonance w_0 (GHz)                  261.071      260.819  ok   (8.7 cm^-1, Johnson and Nethercot 1959)
  pumped spin per magnon / ferromagnet (u^2 + v^2)          5.72932      5.72932  ok   (Cheng et al.: (w_E + w_A) / w_0)
  the two modes pump opposite spins                +0.0534, -0.0662               ok   (spin +1 / -1 magnons)
  ISHE voltage of the lower mode (uV per mm)  211 for 0.0001 magnons per cell     ok   (sign of the spin +1 mode)
```

the elliptical film pumps 13 % of the cone estimate; the antiferromagnetic modes sit at ω₀ ∓ γB and pump opposite
spins, 5.7 times more per magnon than a ferromagnet.


![Py|Pt ISHE voltage across the resonance (driven LLG vs the circular-cone estimate); Keffer–Kittel modes of the MnF₂ stand-in vs field, LSWT points; spin current pumped by the two antiferromagnetic modes vs a ferromagnet](../../docs/images/tutorial_42_spin_pumping.png)

**What to look at.** Left: the ISHE voltage of Py\|Pt across the resonance; the driven LLG (ellipse) is well below the
circular-cone estimate. Middle: the two Keffer–Kittel modes against the field, with the LSWT points; the lower one
goes soft at the spin-flop field γB = ω₀. Right: the spin current pumped by each antiferromagnetic mode, opposite in
sign, against a ferromagnet with the same number of magnons.

## 🐍 The same from Python

```python
import math
from qinetic.experiments import spin_pumping as SP
from qinetic.experiments.nonlocal_pt import PtContact

w = 2 * math.pi * 4e9                                              # 4 GHz
js = SP.pumped_current(w, 2.1e19, cone=4.5 / 16.9)                 # J/m^2: g_r = 2.1e19 m^-2, theta = h_rf/dH
pt = PtContact(thickness=15e-9, sigma_e=2.42e6, theta=0.0067, lambda_s=10e-9, length=1e-3)
print(js, SP.ishe_voltage(js, pt) * 1e6)                           # 3.066823e-07  1092.438   (J/m^2, µV)
# SP.gilbert_enhancement(g_r, Ms, d); SP.mixing_conductance_from_linewidth(dH, dH0, f, Ms, d)
# p = SP.driven_film_precession(omega, H, fourpiM, h_rf, alpha)    exact LLG ellipse; p["cross"] = <m x dm/dt>
# SP.pumping_from_mode(model, n, g_r, energy_J, band=0, S=S)        from an LSWT mode (FM, AFM, BdG or collinear)
```

## 📏 Convergence and common mistakes

* **Cone vs ellipse.** The circular-cone formula overestimates the pumped current of an in-plane film; use the driven
  LLG (`driven_film_precession`) or the LSWT mode.
* **Which interface?** `pumping_from_mode(..., sites=...)` selects the sites that touch the metal: a compensated
  antiferromagnetic interface pumps both sublattices, an uncompensated one only one.
* **Signs.** The sign of the ISHE voltage follows the sign of θ<sub>SH</sub> and the direction of the pumped spin:
  the two antiferromagnetic modes give opposite voltages.
* **Units.** `[field]` is in the energy unit (GHz here); the mixing conductance is per area (m⁻²).

## 🧪 From the model to a material

The Py\|Pt numbers are those of Mosendz et al. (Table I: M<sub>s</sub> = 852 G, 4 GHz, h<sub>rf</sub> = 4.5 Oe,
ΔH = 16.9 Oe, g<sub>r</sub> = 2.1 × 10¹⁹ m⁻², θ<sub>SH</sub> = 0.0067, λ = 10 nm). The MnF₂ stand-in gives
ω₀ = 261 GHz against the measured 8.7 cm⁻¹ (F. M. Johnson and A. H. Nethercot, Phys. Rev. **114**, 705 (1959)):
antiferromagnetic pumping works in the sub-THz range, where the Pt detector of Vaidya *et al.*
([lesson 3.10](../16_thz_photodetection)) reads it out.

## 📊 Comparison with the publication (`check.py`)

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

## ✍️ Exercises

1. **Thickness of the Pt strip.** With the Py\|Pt spin current above, compute V<sub>ISHE</sub> for Pt thicknesses of
   5, 10, 15, 20, 30 and 60 nm. How does it depend on the thickness, and why?
   <details><summary>Solution</summary>

| d<sub>Pt</sub> (nm) | 5 | 10 | 15 | 20 | 30 | 60 |
|---|---|---|---|---|---|---|
| V<sub>ISHE</sub> (µV) | 1263.759 | 1192.242 | 1092.438 | 982.440 | 778.414 | 427.866 |

The voltage falls with thickness over the whole range. The charge current converted in the Pt grows as
λ<sub>s</sub> tanh(d/2λ<sub>s</sub>), which saturates once d ≫ λ<sub>s</sub> = 10 nm, while the Pt shunts it with a
conductance ∝ d. In this model (fixed σ and λ<sub>s</sub>, no backflow) V therefore falls monotonically, as 1/d at
large d; a maximum at finite d appears only when σ or λ<sub>s</sub> change in thin films.

</details>

2. **Damping of thinner films.** Compute Δα and the extra linewidth at 4 GHz for Py films of 5, 15 and 30 nm.
   <details><summary>Solution</summary>

| Py thickness (nm) | Δα | extra linewidth at 4 GHz (Oe) |
|---|---|---|
| 5 | 7.27608 × 10⁻³ | 10.3972 |
| 15 | 2.42536 × 10⁻³ | 3.4657 |
| 30 | 1.21268 × 10⁻³ | 1.7329 |

Δα = gμ<sub>B</sub>g<sub>r</sub>/(4πM<sub>s</sub>d) ∝ 1/d: pumping is an interface effect, so it damps a thin film most.

</details>

3. **Towards the spin flop.** Compute the two antiferromagnetic modes for B<sub>z</sub> = 0, 28, 100, 200 and 255 GHz,
   from Keffer–Kittel and from the LSWT model. Which spin does each mode pump?
   <details><summary>Solution</summary>

| B<sub>z</sub> (GHz) | Keffer–Kittel (GHz) | LSWT (GHz) | spin pumped by lower / upper mode |
|---|---|---|---|
| 0 | 261.0711, 261.0711 | 261.0711, 261.0711 | −1 / +1 |
| 28 | 233.0711, 289.0711 | 233.0711, 289.0711 | +1 / −1 |
| 100 | 161.0711, 361.0711 | 161.0711, 361.0711 | +1 / −1 |
| 200 | 61.0711, 461.0711 | 61.0711, 461.0711 | +1 / −1 |
| 255 | 6.0711, 516.0711 | 6.0711, 516.0711 | +1 / −1 |

The modes split linearly, ω<sub>0</sub> ∓ B<sub>z</sub>, and the LSWT model agrees with Keffer–Kittel. The lower mode softens
towards the spin flop at B<sub>z</sub> = ω<sub>0</sub> = 261 GHz. The two modes have opposite handedness, so they pump
opposite spin. At B<sub>z</sub> = 0 the two are degenerate and the label "lower/upper" is arbitrary (the printed signs
just follow the engine's order).

</details>

4. **Softer anisotropy, stronger pumping.** Divide ω<sub>A</sub> by 10 and by 100. How do ω₀ and the pumping
   enhancement change?
   <details><summary>Solution</summary>

| ω<sub>A</sub> | ω<sub>0</sub> (GHz) | enhancement (ω<sub>E</sub> + ω<sub>A</sub>)/ω<sub>0</sub> | √(ω<sub>E</sub>/2ω<sub>A</sub>) |
|---|---|---|---|
| ×1 (22.96 GHz) | 261.0711 | 5.7293 | 5.6633 |
| ×0.1 | 82.2701 | 17.9299 | 17.9090 |
| ×0.01 | 26.0070 | 56.6398 | 56.6332 |

ω<sub>0</sub> = √(ω<sub>A</sub>(2ω<sub>E</sub> + ω<sub>A</sub>)) falls as √ω<sub>A</sub>, and the exchange enhancement of the
pumped current grows as √(ω<sub>E</sub>/2ω<sub>A</sub>): a softer antiferromagnet pumps much more per
unit of cone angle, at a lower frequency.

</details>


## 🔗 What comes next

* [Lesson 4.6](../46_impurity_extrinsic_hall): scattering off impurities, and the Hall effects it adds.
* [Lesson 3.7](../13_nonlocal_and_spin_seebeck): thermally driven magnon spin currents detected by Pt.
* [Lesson 4.13](../51_torques_and_orbitronics): the reverse process, spin-orbit torques on the magnet.
