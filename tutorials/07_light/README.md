# 07 · Light: a dc spin current from magnons

> **Lesson 3.3** · level 3, nonlinear, light, lab · ⏱ 45 minutes · 💡 light → 🧲 magnons
> **Before:** [lesson 3.2](../19_nonlinear_hall) (nonlinear Hall effect) · **Next:** [lesson 3.4](../29_floquet_light) (Floquet engineering)

## 🎯 What you will learn

* how light of frequency ω creates *pairs* of magnons out of the ground state of an antiferromagnet;
* why, without inversion symmetry, these pairs carry a **dc** spin current at second order in the field (a shift
  current), and when there is also an injection current;
* the three ways the field of light can couple to magnons in Qinetic (`coupling = "striction"`, `"ac"`,
  `"zeeman_z"`);
* to read `light.json` and compare with a closed formula and with its clean limit.

**Publication:** K. Fujiwara, S. Kitamura and T. Morimoto, PRB **107**, 064403 (2023), Sec. III.2.1, Fig. 3
(2SJ = 1, 2SδJ = 0.2, 2SΠ = 1, 2SδΠ = 0.1), Eqs. (19) and (33).

## 📐 The physics, step by step

**1. The magnet.** A Néel chain with alternating bonds J ∓ δJ (Fujiwara *et al.*, Sec. III.2.1):

$$
H = \sum_i \big(J + (-1)^{i}\,\delta J\big)\,\mathbf S_i\cdot\mathbf S_{i+1} .
$$

The alternation breaks the inversion about a site; the inversion about a bond centre exchanges the up and down
sublattices, so the Néel order breaks it too. Holstein–Primakoff and a
Bogoliubov transformation (Colpa, Physica A **93**, 327 (1978)) give one doubly degenerate magnon branch
(their Eqs. (31)–(32), with 2S = 1):

$$
E_k = \sqrt{J^2-\delta J^2}\;|\sin k| ,
$$

gapless at k = 0 (the Goldstone mode) and with a top √(J² − δJ²) = 0.98.

**2. How light couples.** The electric field enters through the exchange-striction polarization of each bond
(their Eq. (29)): the bond exchange depends on the field,

$$
H'(t) = E_x(t)\sum_i \big(\Pi + (-1)^i\,\delta\Pi\big)\,\mathbf S_i\cdot\mathbf S_{i+1} ,
$$

a second "exchange" with Π in place of J. After the Bogoliubov transformation this vertex has anomalous parts
b<sup>†</sup>b<sup>†</sup>: a photon of energy ω creates two magnons of opposite k with E<sub>k</sub> + E<sub>−k</sub> = ω. The
two-magnon band therefore runs from 0 to 2√(J² − δJ²) = 1.96.

**3. A dc current at second order.** With E(t) = E e<sup>−iωt</sup> + c.c., the density matrix is expanded to
second order in E (the standard perturbative scheme of nonlinear optics: R. W. Boyd, *Nonlinear Optics*, 3rd ed.
(2008), Ch. 3; for solids, Sipe and Shkrebtii, PRB **61**, 5337 (2000)). The time-independent part of the
second-order density matrix gives a dc spin current (their Eqs. (17)–(19)),

$$
J^z_x = \sigma(\omega)\,|E|^2 .
$$

Its off-diagonal (coherence) part is the **shift current**, independent of the damping. The diagonal part, the
population, grows as 1/γ: the **injection current**. For linearly polarized light the injection current vanishes
in this model (Sec. III), so σ is a pure shift current.

**4. The formula.** With damping δ the conductivity is their Eq. (19); as δ → 0 the resonant part survives
(Eq. (23)) and has a closed form (Eq. (33), with 2S = 1):

$$
\sigma(\omega) = -\frac{\delta J\,(J\,\delta\Pi-\delta J\,\Pi)^2\,\omega}{(J^2-\delta J^2)^2\,\sqrt{4(J^2-\delta J^2)-\omega^2}},
\qquad 0<\omega<2\sqrt{J^2-\delta J^2} .
$$

Three things to read off: σ is odd in δJ (inversion reverses the current); it vanishes when
Π<sub>e</sub>/Π<sub>o</sub> = J<sub>e</sub>/J<sub>o</sub>, because the vertex is then proportional to H and creates no pairs; and it
diverges as 1/√ at the top of the two-magnon band, where the density of pair states does.

**5. In the package.** `engines/optics.py` (`photocurrent`) solves the same second-order density matrix on the k
grid: first order (−iω + i[K, ·] + γ)N₁ = −i[V, N₀]; the dc second-order coherences relax at γ₂ (shift, γ⁰), the
populations at γ₂ (injection, 1/γ₂). γ₂ = γ by default (Fujiwara *et al.* use 2δ at second order; `check.py` feeds
the same damping to both).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 0.5` | with 2S = 1 the products 2SJ, 2SΠ of the paper are the bare couplings |
| `[lattice]` | two-site cell along x (`a1 = [2, 0]`), `a2 = [0, 1]` with no bonds along y; `spins = [1, -1]` | the current per unit length along y is then the per-chain current |
| `[[interaction]]` × 2 | J<sub>e</sub> = 0.8 on bond even→odd, J<sub>o</sub> = 1.2 on odd→next even (`bonds = [[i, j, n1, n2]]`) | J ∓ δJ with J = 1, δJ = 0.2 |
| `[calculation]` | `temperatures = 1e-6` | the paper's T = 0 |
| `[light]` `coupling = "striction"`, `striction = [...]` | Π<sub>e</sub> = 0.9, Π<sub>o</sub> = 1.1 on the same bonds | written like `[[interaction]]` tables, with Π in place of J |
| `[light]` `omega`, `polarization`, `gamma` | ω = 0.4 … 1.9; `"x"` (E along the chain) and `"y"`; γ = 0.02 | `"y"` has no Π bond: an exact zero |
| `[light]` `N = [400, 1]` | k points only along the chain | the chain is gapless: the grid is shifted by half a step |

## ▶️ Run it

```bash
qkt check tutorials/07_light/input.toml
qkt run tutorials/07_light/input.toml -o results/tutorial_07      # about 2 s
python tutorials/07_light/check.py results/tutorial_07
```

**What `qkt check` tells you:**

```
stable     : yes (min eigenvalue of H(k) = 0)
note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step
magnons    : gap = 0.032058, top of the band = 0.979271 (energy units of the input)
```

The "gap" is the lowest grid point, half a step from k = 0; the top is √(J² − δJ²).

**What `light.json` holds** (per polarization and frequency: `current`, `shift`, `injection` as (J_x, J_y), and
`absorption`):

```
pol x spin T = 1e-06
  w = 0.4: current = (-0.002018351, 0)  shift_x = -0.002018351  injection_x = -2.89e-16  absorption = 0.000201329
  w = 1: current = (-0.002302089, 0)  shift_x = -0.002302089  injection_x = 2.49e-16  absorption = 0.00329354
  w = 1.6: current = (-0.003788339, 0)  shift_x = -0.003788339  injection_x = 7.82e-16  absorption = 0.0197461
  w = 1.9: current = (-0.008231466, 0)  shift_x = -0.008231466  injection_x = -9.24e-16  absorption = 0.0745064
```

current = shift, injection = 10⁻¹⁶, and `pol y` gives exact zeros.

**What to look at in `light_spectra.png`:** the absorption grows towards the two-magnon edge at 1.96, and so does
|σ|.

![absorption spectra](../../docs/images/tutorial_07_light_spectra.png)

## 🐍 The same from Python

```python
from qinetic import QKTGrid
from qinetic.engines import responses as R
from qinetic.inputs import config as C

cfg = C.load("tutorials/07_light/input.toml")
m = C.model_from_config(cfg)
C.set_striction_light(m, cfg, cfg["light"]["striction"])           # the Pi vertex of [light]
g = QKTGrid(m, N=(400, 1), shift=C.grid_shift(m))
r = R.light(g, 1.0, (1.0, 0.0), 1e-6, gamma=0.02, observable="spin")
print(r["current"][0], r["injection"][0], r["absorption"])         # -0.0023021, 2.5e-16, 0.0032935
```

## 📏 Convergence and common mistakes

* **Damping and grid go together.** The δ-like resonances have width γ, so the k grid must resolve γ:
  N = 400 for γ = 0.02, N = 3000 for γ = 0.005.
* **Eq. (19) or Eq. (33)?** Eq. (19) keeps a term ∝ γ that dominates at low ω; Eq. (33) is the clean limit. With
  γ = 0.02, σ(0.4) = −0.00202 (Eq. (19): −0.00202) while Eq. (33) gives −0.00045 (exercise 2).
* **Above the band edge** the clean limit is zero, but a damped calculation is not (exercise 4).
* **Couplings.** `coupling = "ac"` (the default) is the Aharonov–Casher phase of moving magnetic moments,
  K(k) → K(k + A) with A = λE × ẑ; it acts on bonds with a component along A. `coupling = "zeeman_z"` with `g = [...]` is
  an ac magnetic field along the order (`examples/afm_chain_zeeman_light.toml`).

## 🧪 From the model to a real experiment

Here everything is in units of 2SJ and the field amplitude is 1. To reach a measurable signal you need the size of
Π (the magnetoelectric coupling of a bond, in C m), the field of the laser and a detector: lesson 3.10 follows a
light-driven magnon spin current into a Pt contact and gives the inverse spin Hall voltage in volts. It shows that
the Aharonov–Casher vertex alone is far too small to measure, while an exchange-striction vertex like this one is
the relevant one (`benchmarks/wang2024_ac_spin_photogalvanic`).

## 📊 Comparison with the publication (`check.py`)

| ω (units of 2SJ) | 0.4 | 1.0 | 1.6 | 1.9 |
|---|---|---|---|---|
| σ, Qinetic (γ = 0.02) | −0.0020176 | −0.0023019 | −0.0037883 | −0.0082314 |
| σ, Eq. (19) (δ = γ) | −0.0020180 | −0.0023020 | −0.0037883 | −0.0082315 |
| σ, Eq. (33) (δ → 0) | −0.00045 | −0.00129 | −0.00307 | −0.00860 |

The package and Eq. (19) agree to 10⁻⁴ (relative; the rest is the k grid). Eq. (33) is the clean limit: near the
two-magnon edge (1.96) the resonant part dominates and the damped value is within 5 % of it; at low ω the term
∝ γ that Eq. (19) keeps dominates (see `benchmarks/fujiwara2023_magnon_spin_shift_current/README.md`).

```
sigma(w = 1.9), gamma = 0.02                            -0.00823147  -0.00823147  ok   (Eq. (19))
sigma near the band edge, w = 1.9                       -0.00823147   -0.0085976  ok   (Eq. (33), Fig. 3(b): about -0.009)
injection current (linear light)                        9.23706e-16            0  ok   (shift current only (Sec. III))
```

## ✍️ Exercises

1. **No pairs, no current.** Set the striction couplings to Π<sub>e</sub> = 0.8, Π<sub>o</sub> = 1.2 (the same ratio as J).
   What happens, and why?
   <details><summary>Solution</summary>σ = −1.0 × 10⁻¹⁷ at ω = 0.4 and the absorption is 10⁻³¹: zero. The vertex is
   then proportional to H, which commutes with itself: light creates no magnon pairs. In Eq. (33),
   JδΠ − δJΠ = 0.</details>
2. **Towards the clean limit.** `gamma = 0.005` and `N = [3000, 1]`. Compare σ with Eq. (33).
   <details><summary>Solution</summary>σ = −0.000855, −0.001548, −0.003263, −0.008703 at ω = 0.4, 1, 1.6, 1.9,
   against −0.00202, −0.00230, −0.00379, −0.00823 at γ = 0.02 and −0.000453, −0.001288, −0.003069, −0.008598 from
   Eq. (33). The part ∝ γ shrinks; near the edge the two already agree.</details>
3. **Inversion.** Swap J<sub>e</sub> ↔ J<sub>o</sub> and Π<sub>e</sub> ↔ Π<sub>o</sub> (J = 1.2, 0.8; Π = 1.1, 0.9).
   <details><summary>Solution</summary>σ changes sign at every ω (+0.002018, +0.002302, +0.003788, +0.008231) and
   the absorption is unchanged: the swapped chain is the mirror image of the first (δJ → −δJ, δΠ → −δΠ), and the
   current is a polar vector. Eq. (33) is odd in δJ at fixed (JδΠ − δJΠ)².</details>
4. **Beyond the band edge.** `omega = [1.9, 1.95, 2.0, 2.2]`.
   <details><summary>Solution</summary>σ = −0.00823, −0.00891, then +0.00196 at 2.0 and +0.00131 at 2.2, with
   absorption 0.0745, 0.1145, 0.0218, 0.0017. Above 2√(J² − δJ²) = 1.96 there are no pairs and Eq. (33) is zero;
   what remains is the Lorentzian tail of width γ, and its off-resonant part has the opposite sign.</details>
5. **Read the band top.** From `qkt check`, predict the two-magnon edge and compare with the absorption spectrum.
   <details><summary>Solution</summary>The top of the one-magnon band is 0.979271 = √(1 − 0.04); a pair costs at
   most twice that, 1.9596. Of the four frequencies of exercise 4, the absorption is largest at 1.95, just below
   that edge.</details>

## 🔗 What comes next

* [Lesson 3.4](../29_floquet_light): light far from resonance does not create pairs, but it changes the bands
  (Floquet engineering).
* [Lesson 3.5](../43_photogalvanic_shift_injection): the shift and injection currents of electrons, and their
  geometry.
* [Lesson 3.10](../16_thz_photodetection): from a light-driven magnon spin current to a voltage.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_07_bands.png)

**`light_spectra.png`**: absorption spectra ([light])

![absorption spectra ([light])](../../docs/images/tutorial_07_light_spectra.png)
<!-- /figures -->
