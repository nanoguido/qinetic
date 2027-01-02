# 30 · Majorana nanowire and Josephson junctions

> **Lesson 4.17** · level 4, interactions and collisions · ⏱ 60 minutes · 🌀 superconductors
> **Before:** [lesson 4.16](../28_kitaev_chain_majoranas) (Kitaev chain) · **Next:** [lesson 4.18](../61_kitaev_majorana_thermal_hall) (Kitaev Majoranas and the thermal Hall effect)

## 🎯 What you will learn

* how a semiconductor wire with spin-orbit coupling, a Zeeman field and induced s-wave pairing becomes a Kitaev chain;
* the topological criterion V<sub>z</sub> > √(Δ² + μ²) and why the gap at k = 0 must close to cross it;
* Andreev bound states of a Josephson junction and the current I = (2e/ħ) dF/dφ;
* the textbook limits (Kulik–Omelyanchuk, Beenakker, Ambegaokar–Baratoff), and the 4π-periodic level of a
  topological junction.

**Publications:** R. M. Lutchyn, J. D. Sau and S. Das Sarma, Phys. Rev. Lett. **105**, 077001 (2010); Y. Oreg,
G. Refael and F. von Oppen, Phys. Rev. Lett. **105**, 177002 (2010); C. W. J. Beenakker, Phys. Rev. Lett. **67**, 3836
(1991); H.-J. Kwon, K. Sengupta and V. M. Yakovenko, Eur. Phys. J. B **37**, 349 (2004).

## 📐 The physics, step by step

*Textbook background:* M. Tinkham, *Introduction to Superconductivity*, 2nd ed. (McGraw-Hill, 1996), Ch. 6 (the
Josephson effect, the Ambegaokar–Baratoff formula); J. Alicea, Rep. Prog. Phys. **75**, 076501 (2012) (Majorana
wires and the 4π Josephson effect).

**1. The wire.** A chain with two orbitals per site (spin ↑, ↓), hopping t, Rashba spin-orbit coupling α, a Zeeman
energy V<sub>z</sub> perpendicular to the spin-orbit field, and an s-wave pairing Δ induced by a nearby superconductor:

$$
H = \sum_j\Big[c^\dagger_j(-t + i\alpha\sigma_y)c_{j+1} + {\rm h.c.}\Big]
+ \sum_j c^\dagger_j(V_z\sigma_z - \mu_0)c_j + \Delta\sum_j\big(c^\dagger_{j\uparrow}c^\dagger_{j\downarrow} + {\rm h.c.}\big) .
$$

Near the band bottom it is the continuum model of Lutchyn, Sau and Das Sarma and of Oreg, Refael and von Oppen,
H = (k²/2m − μ)τ<sub>z</sub> + αkσ<sub>y</sub>τ<sub>z</sub> + V<sub>z</sub>σ<sub>z</sub> + Δτ<sub>x</sub>, with μ = μ<sub>0</sub> + 2t measured from the k = 0 band
energy (here μ<sub>0</sub> = −1.7, t = 1: μ = 0.3).

**2. Why it is topological.** V<sub>z</sub> splits the two spin bands. If μ lies in the Zeeman gap, only one band crosses the
Fermi level: effectively spinless fermions. α tilts their spins in opposite directions at ±k, so the s-wave pairing
becomes p-wave pairing within that band: a Kitaev chain (lesson 4.16). At k = 0 the BdG gap is
|V<sub>z</sub> − √(Δ² + μ²)|; it closes at

$$
V_z^{c} = \sqrt{\Delta^2 + \mu^2},
$$

and Kitaev's Majorana number flips from +1 to −1 above it (Lutchyn *et al.* 2010; Oreg *et al.* 2010). In the
topological phase a finite wire has one Majorana at each end and a normal lead sees G(0) = 2e²/h for any barrier
(Law, Lee and Ng 2009). Below it, G(0) → 0 as τ<sub>N</sub>² behind a barrier of normal transmission τ<sub>N</sub>.

**3. A Josephson junction.** Cut the wire at one bond, put a barrier U there, and give the pairing of the right side a
phase φ (`geometries.josephson`). Bound states form in the junction, the Andreev levels E<sub>n</sub>(φ). The free energy of
the BdG spectrum (both spins, each E<sub>n</sub> > 0 once) and the current are

$$
F(\varphi) = -T\sum_{E_n>0}\ln\Big[2\cosh\frac{E_n}{2T}\Big],\qquad I(\varphi) = \frac{2e}{\hbar}\frac{dF}{d\varphi} .
$$

**4. The s-wave limits.** For a short junction (length ≪ ξ) with one spin-degenerate channel of normal-state
transmission τ (Beenakker 1991):

$$
E(\varphi) = \Delta\sqrt{1 - \tau\sin^2(\varphi/2)},\qquad
I(\varphi) = \frac{e\Delta^2\tau}{2\hbar}\,\frac{\sin\varphi}{E}\tanh\frac{E}{2T} .
$$

τ = 1 is Kulik–Omelyanchuk (I = (eΔ/ħ) sin(φ/2) at T = 0); τ ≪ 1 gives the Ambegaokar–Baratoff product
I<sub>c</sub>R<sub>N</sub> = (πΔ/2e) tanh(Δ/2T) with R<sub>N</sub> = h/(2e²τ) (Tinkham, Ch. 6). The level is 2π periodic and never reaches zero
for τ < 1: its minimum is Δ√(1 − τ).

**5. The topological junction.** Two Majoranas face each other across the barrier, and their coupling gives
(Kwon, Sengupta and Yakovenko 2004; Kitaev 2001)

$$
E(\varphi) = \pm\Delta_0\sqrt{\tau}\cos(\varphi/2) .
$$

The level crosses zero at φ = π. The crossing is protected by fermion parity: at fixed parity the system follows
the same branch through the crossing, so E(φ + 2π) = −E(φ) and the level returns only after **4π**. This is the
fractional (4π) Josephson effect. The closed forms hold for Δ/E<sub>F</sub> → 0; `check.py` computes at two values of Δ and
extrapolates linearly.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | fermions, `mu = -1.7` | μ is measured from zero energy; the topological criterion uses μ + 2t = 0.3 |
| `[lattice]` | two orbitals at the same point: 0 = ↑, 1 = ↓; no bonds along `a2` | a wire |
| `[[onsite]]` × 2 | V<sub>z</sub>σ<sub>z</sub>: +0.6 on ↑, −0.6 on ↓ | V<sub>z</sub> = 0.6 > 0.3606: topological |
| `[[hopping]]` | −t on both spins, ±α between ↑ and ↓ (`[0, 1, 1, 0, 0.4]`, `[1, 0, 1, 0, -0.4]`) | the pair (+α, −α) is iασ<sub>y</sub> |
| `[[pairing]]` | `[0, 1, 0, 0, 0.2]`: Δ c<sup>†</sup><sub>↑</sub>c<sup>†</sup><sub>↓</sub> on the same site, Δ = 0.2 | on-site s-wave pairing |
| `[finite]` | 150 sites | ξ is long here: 100 sites are not enough for a tiny splitting |
| `[transport]` | normal lead \| U = 1 \| 5 sites \| semi-infinite wire, bias −0.3 … 0.3 | as in lesson 4.16 |
| `[josephson]` | `n_left = 80` per side, `barrier = 1.0`, `phases = [0.05, 4.05, 41]` (units of π), `levels = 4`, `follow = true` | the phase grid avoids φ = π, 3π exactly (the zero crossings) |
| `[calculation]` | `temperatures = [0.0, 0.05]`: I(φ) at T = 0 and T = Δ/4 | — |

## ▶️ Run it

```bash
qkt check tutorials/30_majorana_nanowire_josephson/input.toml
qkt run   tutorials/30_majorana_nanowire_josephson/input.toml -o results/tutorial_30      # ~20 s
python tutorials/30_majorana_nanowire_josephson/check.py results/tutorial_30               # ~1 min
```

**What `qkt check` tells you:** `majorana   : M = -1  (topological: a Majorana zero mode at each end; ...)`.

**What `qkt run` adds:**

```
[finite] flake 150 x 1 cells (600 states): 0 corner states (> 0.5 of the weight within the corner radius)
  lowest Bogoliubov pair +-2.985e-08: as two Majoranas, weight in the left half 1.0000 and 0.0000, separation 0.950 of the length
[transport] normal metal - superconductor junction, 1 cells across, barrier U = 1, 5 superconducting layers
  G(E = 0) = 2 e^2/h  (Andreev reflection R_he = 1; a Majorana end mode gives 2 for any barrier)
[josephson] S (80) | barrier U = 1 | S (80) cells along a1, 1 across; 640 BdG components, 41 phases 0.05 pi .. 4.05 pi, T = 0, 0.05
  T = 0: critical current hbar I_c / e = max |I| = 0.0636529 at phi = 2.95 pi
  T = 0.05: critical current hbar I_c / e = max |I| = 0.0296905 at phi = 1.45 pi
  level followed at fixed fermion parity: E(0.05 pi) = +0.13598, E(4.05 pi) = +0.13598; sign changes between 0.95 pi and 1.05 pi, 2.95 pi and 3.05 pi (a topological junction: 4 pi periodic)
```

The followed level changes sign at φ = π and 3π and comes back to +0.13598 only after 4π. The normal-state
transmission of the same junction is τ<sub>N</sub>(0) = 0.824489.

**What to look at in `josephson.png`** (reference below): the BdG levels ±E<sub>n</sub>(φ) in gray, the followed level in black
crossing zero at π and 3π, and the current at the two temperatures.

![Topological junction from the wire: BdG levels ±E_n(φ) (gray) with the level followed at fixed fermion parity (black, 4π periodic), and the current ħI/e at T = 0 and 0.05](../../docs/images/tutorial_30_josephson.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic import analysis as AN
from qinetic.geometries import josephson as JJ
from qinetic.inputs import config as C

m = C.model_from_config(C.load("tutorials/30_majorana_nanowire_josephson/input.toml"))
print(AN.majorana_number(m)["M"])                              # -1
J = JJ.junction(m, n_left=80, n_right=80, barrier=1.0)          # or n_normal=... for an S N S junction
phis = np.pi * np.array([0.5, 1.5, 2.5, 3.5])
print(J.follow(phis)["E"])                                     # [ 0.09358776 -0.09358776  0.09358776 -0.09358776]
print(J.normal_transmission(0.0))                              # [0.82448854]
```

`J.spectrum(phis)`, `J.andreev_levels(phis)`, `J.current(phis, T)` and `J.free_energy(phis, T)` give the rest;
currents are ħI/e (an energy).

## 📏 Convergence and common mistakes

* **Long enough superconductors.** The two sides must be much longer than ξ = ħv<sub>F</sub>/Δ. With Δ = 0.2 the
  Majorana splitting is 1.6 × 10⁻⁶ at 100 sites and 3 × 10⁻⁸ at 150.
* **Δ/E<sub>F</sub> corrections.** The closed forms are the Δ → 0 limit; at finite Δ the Andreev levels deviate by O(Δ/E<sub>F</sub>).
  `check.py` extrapolates from two Δ values.
* **Do not put a phase point on the crossing.** At φ = π exactly the two topological levels are degenerate and
  "following" is ambiguous; the default grid is shifted by 0.05π.
* **μ is not measured from the band bottom in the input.** The criterion uses μ + 2t (exercise 2).
* **M looks only at k = 0 and π.** Without spin-orbit coupling the bulk gap closes near k<sub>F</sub> while M still reads −1:
  check the gap over the whole zone (exercise 3).

## 🧪 From the model to a material

The proposals of Lutchyn *et al.* and Oreg *et al.* use semiconductor nanowires with strong spin-orbit coupling and
a large g factor (InAs, InSb) in contact with a conventional superconductor. To model one, add `[units]` (meV, nm)
and take t from the effective mass, t = ħ²/2m*a² on a grid of spacing a; α, V<sub>z</sub> = gμ<sub>B</sub>B/2 and the induced Δ then
come from the material and the device. The signatures are those of this lesson: a zero-bias conductance peak of
2e²/h (lesson 4.16) and the 4π-periodic junction. A zero-bias peak alone is not proof; the Alicea review discusses
the caveats and the tests.

## 📊 Comparison with the publications (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| V<sub>z</sub> where M flips | 0.360555 | √(Δ² + μ²) = 0.360555 |
| M for V<sub>z</sub> = 0, 0.2, 0.6, 1 | 1, 1, −1, −1 | −1 above the transition |
| gap at k = 0, V<sub>z</sub> = 0.6 | 0.239445 | \|V<sub>z</sub> − √(Δ² + μ²)\| |
| Majoranas, 150 sites | one per end; E₀ 1.6 × 10⁻⁶ → 3 × 10⁻⁸ (100 → 150 sites); trivial V<sub>z</sub> = 0.2: 0.1297 → 0.1299 | e<sup>−L/ξ</sup>; finite |
| G(0), barrier 0, 1, 3 | 2, 2, 2 e²/h | 2e²/h (Law, Lee, Ng) |
| G(0), trivial, U = 3, 6, 12 | 1.96 × 10⁻², 1.46 × 10⁻³, 9.76 × 10⁻⁵; G/τ<sub>N</sub>² 0.174 → 0.168 | ∝ τ<sub>N</sub>² |
| τ<sub>N</sub>, δ barrier U = 1 | 0.814471 | v²/(v² + U²) |
| ABS/Δ, τ = 1, φ = π/2 | 0.706894 | cos(φ/2) = 0.707107 (KO) |
| ABS/Δ, U = 1, φ = π/2, π | 0.769895, 0.430134 | 0.769912, 0.430731 (Beenakker) |
| ħI/eΔ, τ = 1, T = 0, φ = π/2 | 0.710613 | sin(φ/2) = 0.707107 (KO) |
| ħI/eΔ, U = 1, T = Δ/2, φ = π/2 | 0.339455 | 0.342158 (Beenakker) |
| I = (2e/ħ) dF/dφ | 0.0586412 | 0.0586412 (exact) |
| I<sub>c</sub>R<sub>N</sub>/(πΔ/2e), τ = 0.011, T = 0, Δ/2 | 1.00065, 0.760443 | tanh(Δ/2T) = 1, 0.761594 (AB) |
| Kitaev junction E(0)/(Δ₀√τ) | 1.00096 | 1 (Kwon, Sengupta, Yakovenko) |
| topological level E(2π)/E(0), E(4π)/E(0) | −1, 1 (Kitaev chain and nanowire) | 4π periodic |
| s-wave level, φ = π → 3π | stays ≥ 0.4505Δ, returns | 2π periodic, gap Δ√(1 − τ) |
| `qkt run` [josephson]: levels, current | identical to the API | `JosephsonJunction` |
| `qkt run`: followed level, max\|E(φ+2π) + E(φ)\|/E | 9.6 × 10⁻¹⁵ | 0 (4π periodic) |

```
transition V_z where M flips (bisection)                  0.360555        0.360555  ok   (sqrt(Delta^2 + mu^2), LSD / ORvO)
ABS / Delta, U = 1, phi = 0.5 pi (Delta -> 0)             0.769895        0.769912  ok   (sqrt(1 - tau sin^2(phi/2)), Beenakker)
current, U = 1, T = Delta/2, phi = pi/2 (Delta -> 0)      0.339455        0.342158  ok   (Beenakker 1991)
Kitaev junction: E(2 pi) / E(0), level followed                 -1              -1  ok   (4 pi periodic (Kitaev 2001))
nanowire junction (V_z = 0.6, U = 1): E(2 pi) / E(0)            -1              -1  ok   (4 pi periodic)
```

## ✍️ Exercises

The answers come from `qkt check` / `qkt run` on modified copies of `input.toml` and from short Python scripts
(`majorana_number` and the eigenvalues of `m.H(k)` on 20 001 k points).

**1. Below the transition.** Lower the Zeeman energy to V<sub>z</sub> = 0.3 (on-site ±0.3). Topological or not?

<details><summary>Solution</summary>

```
majorana   : M = +1  (trivial; Kitaev's Pfaffian invariant of the wire)
```

V<sub>z</sub> = 0.3 < √(Δ² + μ²) = √(0.04 + 0.09) = 0.3606: trivial. The transition is at 0.360555 (`check.py`).
</details>

**2. Where is μ measured from?** Set `mu = -2.0` and V<sub>z</sub> = 0.25. Predict M before running.

<details><summary>Solution</summary>

μ = μ<sub>0</sub> + 2t = −2 + 2 = 0 (the band bottom at k = 0), so the criterion is V<sub>z</sub> > √(Δ² + 0) = 0.2: topological.

```
majorana   : M = -1  (topological: a Majorana zero mode at each end; Kitaev's Pfaffian invariant of the wire)
```

Using μ<sub>0</sub> = −2 in the formula would have given √(0.04 + 4) = 2.01 and the wrong answer.
</details>

**3. No spin-orbit coupling.** Set α = 0 (the ±0.4 spin-flip bonds to 0). `qkt check` still prints `M = -1`. Is the
wire topological?

<details><summary>Solution</summary>

```
majorana   : M = -1  (topological: a Majorana zero mode at each end; Kitaev's Pfaffian invariant of the wire)
alpha 0.4 H shape (1, 4, 4) M -1 bulk gap min_k |E| = 0.1553984305740637 at k = -1.1821813155458392 gap at k = 0: 0.2394448724536009
alpha 0.1 H shape (1, 4, 4) M -1 bulk gap min_k |E| = 0.05346999747218951 at k = 0.9830043413082459 gap at k = 0: 0.2394448724536009
alpha 0.0 H shape (1, 4, 4) M -1 bulk gap min_k |E| = 0.0002105465152334035 at k = -0.9676105373056565 gap at k = 0: 0.2394448724536009
```

No. The Pfaffian formula looks only at k = 0 and π, where the gap is 0.239 whatever α is. But the bulk gap at finite
k, near the Fermi momentum, is set by α: 0.155 at α = 0.4, 0.053 at α = 0.1, and zero at α = 0 (2 × 10⁻⁴ is the
k-grid resolution). Without spin-orbit coupling the s-wave pairing cannot pair the single spin-polarized band
(Section 2): the wire is a gapless superconductor, and M is meaningless. The invariant is only defined when the gap
is open everywhere; check it, as here.
</details>

**4. A trivial junction.** Run the full input with V<sub>z</sub> = 0.2 (trivial). Compare the end modes, G(0) and the followed
Josephson level with the topological wire.

<details><summary>Solution</summary>

```
majorana   : M = +1  (trivial; Kitaev's Pfaffian invariant of the wire)
  lowest Bogoliubov pair +-1.299e-01: as two Majoranas, weight in the left half 0.5008 and 0.4992, separation 0.027 of the length
  G(E = 0) = 0.543669 e^2/h  (Andreev reflection R_he = 0.271834; a Majorana end mode gives 2 for any barrier)
  T = 0: critical current hbar I_c / e = max |I| = 0.0504471 at phi = 3.45 pi
  level followed at fixed fermion parity: E(0.05 pi) = +0.117742, E(4.05 pi) = +0.117742; sign changes between none (no zero crossing: 2 pi periodic)
```

No end modes (the lowest pair is at the gap scale, 0.13, spread over the wire), G(0) = 0.54 e²/h instead of 2, and the
followed level never crosses zero: an ordinary 2π-periodic junction. In the topological wire the same level crosses
zero at π and 3π.
</details>

**5. The topological level at four phases.** With the Python block, follow the level at φ = π/2, 3π/2, 5π/2, 7π/2.

<details><summary>Solution</summary>

```
followed {'phi': array([ 1.57079633,  4.71238898,  7.85398163, 10.99557429]), 'E': array([ 0.09358776, -0.09358776,  0.09358776, -0.09358776]), 'junction': array([0.43004225, 0.43004225, 0.43004225, 0.43004225])}
I(T=0) [ 0.04223405 -0.04223405  0.04223405 -0.04223405]
```

E(φ + 2π) = −E(φ): after one period the level is on the other branch, and it returns only after 4π. The current at
fixed parity changes sign with it: the fractional Josephson effect.
</details>

## 🔗 What comes next

* [Lesson 4.18](../61_kitaev_majorana_thermal_hall): Majoranas in two dimensions, in Kitaev's spin liquid.
* [Lesson 4.15](../31_mean_field_bcs_hubbard): where a Δ comes from: the self-consistent BCS gap.
* [Lesson 6.6](../72_keldysh_kubo_bastin_streda): Green's functions, the language behind the Andreev conductance.

