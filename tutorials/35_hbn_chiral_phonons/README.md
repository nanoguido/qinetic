# 35 · Chiral phonons of hexagonal boron nitride

> **Lesson 2.8** · level 2, linear response and topology · ⏱ 35 minutes · 🎵 phonons
> **Before:** [lesson 2.7](../21_phonon_hall_chirality) (phonon Hall effect) · **Next:** [lesson 2.9](../26_corner_states) (corner states)

## 🎯 What you will learn

* that phonons at the K and K′ valleys of a honeycomb crystal with two different atoms are circularly polarized;
* the angular momentum l<sub>n</sub>(**k**) of a phonon and why it is opposite at K and K′ (valley contrast);
* the pseudo angular momentum of a phonon, a C₃ eigenvalue, and why it depends on the rotation centre;
* why the total angular momentum is zero with time reversal, and how a Raman term makes it finite.

**Publications:** L. Zhang and Q. Niu, Phys. Rev. Lett. **112**, 085503 (2014) (angular momentum of phonons) and
Phys. Rev. Lett. **115**, 115502 (2015) (valley chiral phonons, pseudo angular momentum); observation:
H. Zhu *et al.*, Science **359**, 579 (2018).

## 📐 The physics, step by step

Textbook background: the harmonic crystal and its normal modes in Ashcroft & Mermin, *Solid State Physics* (1976),
Chs. 22–23.

**1. The model.** In-plane phonons of a honeycomb lattice, boron on site A and nitrogen on site B, with
longitudinal and transverse springs on the first and second neighbours (lesson 2.7). The two masses differ, so
inversion is broken; there is no magnetism, so time reversal holds.

**2. Phonon angular momentum** (Zhang and Niu 2014). A mode with polarization vector ε (per site and direction,
normalized) rotates each atom on an ellipse. Its angular momentum along z, in units of ħ, is

$$
l_n(\mathbf k) = \varepsilon^\dagger M\varepsilon,\qquad M = \bigoplus_{\text{sites}}\begin{pmatrix}0&-i\\ i&0\end{pmatrix},
$$

with l = +1 for pure counter-clockwise motion and −1 for clockwise. The crystal holds
J = Σ<sub>n**k**</sub> l<sub>n</sub>(**k**) [n<sub>B</sub>(ω) + ½] (their Eq. (1)).

**3. Time reversal.** It maps **k** → −**k** and reverses the rotation: l<sub>n</sub>(−**k**) = −l<sub>n</sub>(**k**),
so J = 0 and l is opposite at K and K′ = −K.

**4. C₃ at the valleys** (Zhang and Niu 2015). At K the three-fold rotation about a point of the lattice maps a mode
to itself up to a phase, C₃ε = e<sup>−i2πl<sub>ph</sub>/3</sup>ε. The integer l<sub>ph</sub> (mod 3) is the pseudo
angular momentum. It has a spin part (the circular motion of the atoms) and an orbital part (the Bloch phase between
sites), so it changes with the rotation centre. With different masses one mode at K moves only N and one only B:
both purely circular.

**5. Breaking time reversal.** A Raman term h (lesson 2.7) makes J finite and odd in h.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `hamiltonian = "phonons"` | |
| `[lattice]` | `type = "honeycomb"`: A (boron) at (0, 0), B (nitrogen) at (0, −1) | the nearest-neighbour distance is 1 |
| `[phonons]` | `masses = [10.811, 14.007]` (amu), `directions = "xy"` | `"xyz"` adds the flexural modes, which decouple |
| `[[force]]` shell 1 | `longitudinal = 1.0`, `transverse = 0.25` | k<sub>T</sub>/k<sub>L</sub> = 0.25 as in Zhang and Niu's Fig. 1 |
| `[[force]]` shell 2 | `longitudinal = 0.1`, `transverse = 0.02` | illustrative, not a fit to hBN |
| `[calculation]` | `temperatures = [0.1, 0.3]` | for J(T) in `check.py` |

Frequencies are in units of √(k<sub>L1</sub>/amu).

## ▶️ Run it

```bash
qkt check tutorials/35_hbn_chiral_phonons/input.toml
qkt bands tutorials/35_hbn_chiral_phonons/input.toml -o results/tutorial_35
python tutorials/35_hbn_chiral_phonons/check.py results/tutorial_35      # about 2 s
```

**What `qkt check` tells you:**

```
stable     : yes (min eigenvalue of H(k) = -5.558e-17)
note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step
chern      : +0, +0, +0, +0  (particle bands, engine order)
bands      : gap = 0.00806197, top of the band = 0.554335 (energy units of the input)
```

Chern numbers 0, as time reversal requires.

**What to look at.** The four frequencies at K are 0.320923, 0.415227, 0.472635 and 0.541115. In `check.py`, at K:

| band (increasing ω) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| l | +0.2685 | −1 (only N moves, clockwise) | +1 (only B moves, counter-clockwise) | −0.2685 |
| l<sub>ph</sub> about the hexagon centre | 0 | 1 | −1 | 0 |
| l<sub>ph</sub> about the B atom | −1 | 0 | 1 | −1 |

At K′ every l and l<sub>ph</sub> is reversed. J/Σ|l|(n<sub>B</sub> + ½) is 2.7 × 10<sup>−17</sup> and 1.8 ×
10<sup>−17</sup> at T = 0.1 and 0.3: zero.

![hBN phonons from K′ to K coloured by l_n(k) (blue +1, orange −1; values at K marked), and the equilibrium angular momentum J(h) with a Raman term](../../docs/images/tutorial_35_chiral_phonons.png)

## 🐍 The same from Python

```python
from qinetic import QKTGrid, analysis as AN
from qinetic.inputs import config

model = config.model_from_config(config.load("tutorials/35_hbn_chiral_phonons/input.toml"))
g = QKTGrid(model, N=48, shift=0.37)
r = AN.phonon_angular_momentum(g, T=0.3)       # r["l"]: (48, 48, 4), l per k and band
print(r["J"])                                   # 1.97195e-18: zero (time reversal)
```

The pseudo angular momentum is computed in `check.py` (function `pseudo`): the rotation acts as
(C₃u)(**r**) = R₃ u(**c** + R₃⁻¹(**r** − **c**)) on u<sub>α</sub>(**R**) = ε<sub>α</sub>e<sup>i**k**·(**R**+**r**<sub>α</sub>)</sup>,
with K = (4π/3a, 0) and the centre **c** at the hexagon centre (√3/2, −1/2), Zhang and Niu's choice.

## 📏 Convergence and common mistakes

* **Equal masses.** With B and N equally heavy, inversion returns and bands 2 and 3 become degenerate at K (exercise
  1). Then `qkt check` should not be trusted for Chern numbers: it prints `+0, +1, -1, +0` although time reversal
  forces 0. The touching point is not on the shifted grid, so the check misses it.
* **Rotation centre.** l<sub>ph</sub> is only defined with its centre; quote it with the centre.
* **Mechanical vs canonical J.** With a Raman term they differ (lesson 2.7); without it they coincide.
* **Units.** J is per cell in units of ħ.

## 🧪 From the model to a material

The masses are those of B (10.811 amu) and N (14.007 amu). The force constants are illustrative; for real hBN,
import force constants from first principles (lesson 5.1, phonopy import) and keep the rest. Valley chiral phonons
were observed in monolayer WSe₂ by Zhu *et al.* (2018) with circularly polarized optical transitions, which select
the pseudo angular momentum of step 4.

## 📊 Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| Zhang–Niu model: frequencies at K, package vs dynamical matrix | 0.8246, 1.2500, 1.3693, 1.6606 (dev. 2·10⁻¹⁵) | independent D(k) |
| Zhang–Niu model: (s_A, s_B) of bands 2, 3 at K | (0, −1), (1, 0) | (0, −1), (1, 0) (Fig. 1) |
| Zhang–Niu model: bands 1, 4 at K | (−0.425, +0.575), (−0.575, +0.425) | A left, B right, \|s\| < 1 |
| Zhang–Niu model: l_ph, bands 1–4, K / K′ | 0, 1, −1, 0 / 0, −1, 1, 0 | Fig. 1(c) |
| hBN: l_n(K′) + l_n(K) | 0 | 0 (time reversal) |
| hBN: l of the N-only and B-only modes at K | −1, +1 (exact to 10⁻¹⁰) | ∓1 |
| hBN: l of the mixed modes at K | +0.2685, −0.2685 | \|l\| < 1 |
| hBN: l_ph about hexagon / B / N at K | [0, 1, −1, 0] / [−1, 0, 1, −1] / [1, −1, 0, 1] | Fig. 1(c); shift ∓τ |
| `phonon_angular_momentum` vs explicit formula | identical | |
| l_n(−k) + l_n(k) on the grid | 3·10⁻¹³ | 0 |
| J / Σ\|l\|(n_B + ½), T = 0.1, 0.3 | 4·10⁻¹⁷, 1·10⁻¹⁶ | 0 |
| Raman h = ±0.02, T = 0.3: J (mechanical) | ±0.04167; J(−h)/J(h) = −1 | ≠ 0, odd in h |
| same, mechanical and canonical J vs equations of motion | +0.04167, −0.5288 (identical) | q̈ + 2Aq̇ + Dq = 0 |
| xyz: flexural modes at K, l | 2·10⁻³² | 0 (no L^z) |

## ✍️ Exercises

1. **Equal masses.** Set `masses = [12.0, 12.0]` and look at the bands at K.
   <details><summary>Solution</summary>The four frequencies at K are 0.327872, 0.448609, 0.448609, 0.543139: bands
   2 and 3 are degenerate. With inversion the N-only and B-only circular modes have the same frequency, and the
   valley selection by frequency is lost.</details>
2. **Pseudo angular momentum about an atom.** Read the `check.py` lines for C₃ about the N atom at K. How do they
   follow from the hexagon values?
   <details><summary>Solution</summary>[1, −1, 0, 1], compared with [0, 1, −1, 0] about the hexagon centre: every
   value is shifted by the same integer (mod 3). Moving the centre changes only the orbital (Bloch-phase) part, the
   same for all bands.</details>
3. **Break time reversal.** `check.py` adds a Raman term h = 0.02. What is J at T = 0.3, and how does it split?
   <details><summary>Solution</summary>J = +0.041675 per cell (ħ): a thermal part −0.08046 and a zero-point part
   +0.1221. With h = −0.02, J changes sign exactly. The canonical J is −0.528821.</details>
4. **Time reversal on the grid.** What does `r["J"]` give from Python without a Raman term?
   <details><summary>Solution</summary>1.97 × 10<sup>−18</sup>: zero to rounding. Time reversal makes l<sub>n</sub>(−**k**) =
   −l<sub>n</sub>(**k**), and the sum over the zone cancels.</details>

## 🔗 What comes next

* [Lesson 2.9](../26_corner_states): states bound to the corners of a finite flake.
* [Lesson 4.1](../08_phonons_and_polarons): phonons hybridized with magnons.
* [Lesson 5.1](../45_first_principles_imports): phonons from phonopy force constants.
