# 28 · Superconductors and Majorana zero modes

> **Lesson 4.16** · level 4, interactions and collisions · ⏱ 45 minutes · 🌀 superconductors
> **Before:** [lesson 4.15](../31_mean_field_bcs_hubbard) (self-consistent mean field) · **Next:** [lesson 4.17](../30_majorana_nanowire_josephson) (Majorana nanowire and Josephson junctions)

## 🎯 What you will learn

* to write a superconductor: `[[pairing]]` bonds and the Bogoliubov–de Gennes (BdG) basis;
* the Kitaev chain, its topological phase |μ| < 2t and Kitaev's Majorana number M;
* why a finite topological chain has one Majorana zero mode at each end, split only by e<sup>−L/ξ</sup>;
* how a normal lead sees a Majorana: a zero-bias conductance of exactly 2e²/h for any tunnel barrier;
* two more checks of the same machinery: an s-wave junction (BTK) and the half-quantized thermal Hall effect of a
  chiral p-wave superconductor.

**Publications:** A. Yu. Kitaev, Phys. Usp. **44**, 131 (2001) (the chain and the Majorana number); K. T. Law,
P. A. Lee and T. K. Ng, Phys. Rev. Lett. **103**, 237001 (2009) (2e²/h); G. E. Blonder, M. Tinkham and
T. M. Klapwijk, Phys. Rev. B **25**, 4515 (1982); N. Read and D. Green, Phys. Rev. B **61**, 10267 (2000).

## 📐 The physics, step by step

*Textbook background:* M. Tinkham, *Introduction to Superconductivity*, 2nd ed. (McGraw-Hill, 1996), Ch. 3
(BCS theory, Bogoliubov quasiparticles); B. A. Bernevig and T. L. Hughes, *Topological Insulators and Topological
Superconductors* (Princeton University Press, 2013), the chapters on topological superconductors; the review of
J. Alicea, Rep. Prog. Phys. **75**, 076501 (2012) (the Kitaev chain, Majorana wires, and how to test them).

**1. The Kitaev chain.** Spinless fermions on a chain, hopping t, p-wave pairing Δ between neighbours (Kitaev 2001):

$$
H = \sum_j\Big[-\mu\,c^\dagger_jc_j - t\,(c^\dagger_jc_{j+1} + {\rm h.c.}) + \Delta\,(c^\dagger_jc^\dagger_{j+1} + {\rm h.c.})\Big] .
$$

Pairing does not conserve the particle number, so Qinetic doubles the basis to Ψ<sub>k</sub> = (c<sub>k</sub>, c<sup>†</sup><sub>−k</sub>) and writes
H = ½ Σ<sub>k</sub> Ψ<sup>†</sup><sub>k</sub> H<sub>BdG</sub>(k) Ψ<sub>k</sub>:

$$
H_{\rm BdG}(k) = \begin{pmatrix}\xi_k & \pm 2i\Delta\sin k\\ \mp 2i\Delta\sin k & -\xi_k\end{pmatrix},\qquad
\xi_k = -2t\cos k - \mu,\qquad E_\pm(k) = \pm\sqrt{(2t\cos k + \mu)^2 + 4\Delta^2\sin^2 k} .
$$

The bands come in ±E pairs (particle–hole symmetry); the negative half is filled. Each state is counted twice in
the doubled basis, so every sum carries a factor ½ (the species weight of a BdG model).

**2. The Majorana number.** Write each fermion as two Majoranas, c<sub>j</sub> = (γ<sub>j,1</sub> + iγ<sub>j,2</sub>)/2. At the two momenta that
particle–hole symmetry maps onto themselves (k = 0, π), H<sub>BdG</sub> becomes a real antisymmetric matrix A(k), and

$$
M = \operatorname{sgn}\big[\operatorname{Pf}A(0)\,\operatorname{Pf}A(\pi)\big] .
$$

At k = 0 and π the pairing term sin k vanishes, so each Pfaffian is proportional to the normal band energy there,
ξ<sub>0</sub> = −2t − μ and ξ<sub>π</sub> = 2t − μ. Hence M = sgn(μ² − 4t²): M = −1 exactly when |μ| < 2t
(Kitaev 2001, the Majorana number; `analysis.majorana_number`). M can change only where the gap closes, at
μ = ±2t.

**3. Majoranas at the ends.** In the topological phase a finite chain has two eigenstates at E ≈ 0, one localized at
each end, each a Majorana (γ = γ<sup>†</sup>). They overlap only through their exponential tails, so the splitting falls as
e<sup>−L/ξ</sup>. At μ = 0 the amplitude of each Majorana falls by (t − Δ)/(t + Δ) every two sites, so the splitting
goes as [(t − Δ)/(t + Δ)]<sup>L/2</sup>, as `check.py` verifies (E₀(20)/E₀(10) = ((t − Δ)/(t + Δ))⁵). At the
"sweet spot" μ = 0, Δ = t the Majoranas sit on a single site and the splitting is exactly zero (exercise 4).

**4. Andreev reflection.** An electron from a normal lead that hits a superconductor below the gap is reflected as a
hole, and a Cooper pair enters the superconductor (Andreev reflection, probability R<sub>he</sub>). The conductance is
(Blonder, Tinkham and Klapwijk 1982; `geometries.transport.andreev_conductance`)

$$
G = \frac{e^2}{h}\big(N_e - R_{ee} + R_{he}\big) = \frac{e^2}{h}\big(2R_{he} + T_e\big) .
$$

A Majorana at the end of the wire makes the reflection resonant: R<sub>he</sub> = 1 at zero bias **for any barrier**, so
G(0) = 2e²/h, while the peak gets narrower as the barrier grows (Law, Lee and Ng 2009). A trivial wire gives
G(0) → 0 behind a barrier. For an s-wave superconductor and a transparent contact, G = 2G<sub>N</sub> below the gap (each
electron transfers two charges) and G<sub>N</sub> far above it.

**5. Two dimensions: half a quantum of heat.** The chiral p + ip superconductor has Chern number C and C chiral
Majorana edge modes. A Majorana is half a fermion, so the thermal Hall conductance is half that of a quantum Hall
edge: κ<sub>xy</sub> = (C/2)(π²k<sub>B</sub>²T/3h) (Read and Green 2000). Lesson 4.18 meets the same half in Kitaev's honeycomb
spin liquid.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | fermions, `mu = 1.0` | \|μ\| < 2t: topological |
| `[lattice]` | one site; `a2` has no bonds, so the model is a chain | — |
| `[[hopping]]` | t = 1 (entered as −1.0) | — |
| `[[pairing]]` | `[0, 0, 1, 0, 0.6]`: Δ c<sup>†</sup><sub>j</sub>c<sup>†</sup><sub>j+1</sub> + h.c., Δ = 0.6 | one `[[pairing]]` line turns the model into a BdG superconductor; for s-wave pairing use two orbitals (↑, ↓) and R = 0 |
| `[finite]` | a 30-site chain (`geometry = "flake"`, `Nx = 30`, `Ny = 1`) | long enough that e<sup>−L/ξ</sup> is tiny |
| `[transport]` | `andreev = true`: normal lead \| barrier U = 1 \| 5 superconducting sites \| semi-infinite wire; bias −0.8 … 0.8 | `lead_mu` gives the lead its own chemical potential (needed if the wire is trivial with \|μ\| > 2t) |

## ▶️ Run it

```bash
qkt check tutorials/28_kitaev_chain_majoranas/input.toml
qkt run   tutorials/28_kitaev_chain_majoranas/input.toml -o results/tutorial_28
python tutorials/28_kitaev_chain_majoranas/check.py results/tutorial_28
```

**What `qkt check` tells you** (last lines):

```
fermions   : mu = 1; energies measured from mu (bottom of the bands -3)
bands      : -3 to 3 from mu; mu in a gap (insulator)
superconductor: Bogoliubov-de Gennes bands, +-E pairs; the negative-energy half is filled
majorana   : M = -1  (topological: a Majorana zero mode at each end; Kitaev's Pfaffian invariant of the wire)
```

**What `qkt run` adds:**

```
[finite] flake 30 x 1 cells (60 states): 0 corner states (> 0.5 of the weight within the corner radius)
  lowest Bogoliubov pair +-6.537e-10: as two Majoranas, weight in the left half 1.0000 and 0.0000, separation 0.977 of the length
[transport] normal metal - superconductor junction, 1 cells across, barrier U = 1, 5 superconducting layers
  G(E = 0) = 2 e^2/h  (Andreev reflection R_he = 1; a Majorana end mode gives 2 for any barrier)
```

The lowest pair is at ±6.5 × 10⁻¹⁰: two Majoranas, one entirely in the left half and one in the right half. The
junction conducts 2e²/h at zero bias although the barrier U = 1 is as large as the hopping.

**What to look at in the figures:** in `finite.png`, the 60 BdG levels with the isolated pair at zero and the
weights of the two Majoranas at the two ends; in `andreev.png`, G(E) with the 2e²/h peak at zero bias inside the
gap.

![Majorana end modes and Andreev conductance](../../docs/images/tutorial_28_majoranas.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic import analysis as AN
from qinetic.geometries import finite, transport
from qinetic.inputs import config as C

m = C.model_from_config(C.load("tutorials/28_kitaev_chain_majoranas/input.toml"))
print(AN.majorana_number(m))            # {'M': -1, 'pf': (-3.0, 1.0)}
G = transport.andreev_conductance(m, 1, np.array([0.0, 0.05]), Nx=5, barrier=1.0)
print(G["G"])                            # [1.9999998  1.96170633]
```

`geometries.finite.majorana_modes(model, L)` gives the end modes of a chain of L cells.

## 📏 Convergence and common mistakes

* **The chain must be long.** The splitting is e<sup>−L/ξ</sup> with ξ ≈ v<sub>F</sub>/Δ; a small Δ means a long ξ (exercise 2). If the
  lowest pair is not small, lengthen `Nx`.
* **The gap must be open at k = 0 and π.** At μ = ±2t the invariant is undefined and `majorana_number` says so.
* **Trivial wire, no conductance.** With |μ| > 2t the wire is also an insulator in the normal state; give the lead a
  metallic chemical potential with `lead_mu`, otherwise nothing enters.
* **BdG double counting.** Response sums of a BdG model carry the species weight ½ automatically; do not add it
  again by hand.

## 🧪 From the model to a material

No material is a Kitaev chain, but it is the low-energy limit of real proposals: a semiconductor wire with
spin-orbit coupling, a Zeeman field and induced s-wave pairing (lesson 4.17), or a chain of magnetic atoms on a
superconductor. The measurable signature is the one of this lesson: a zero-bias conductance peak of height 2e²/h
that does not depend on the tunnel barrier. Peaks of smaller height, or ones that change with the barrier, can come
from trivial Andreev bound states; the Alicea review discusses these tests.

## 📊 Comparison with the publications (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| bands vs closed form | 4 × 10⁻¹⁶ | ±√((2t cos k + μ)² + 4Δ² sin² k) |
| M for μ = −2.5, −1.9, 0, 1, 1.9, 2.1, 3 | 1, −1, −1, −1, −1, 1, 1 | −1 for \|μ\| < 2t (Kitaev) |
| 30 sites: Majoranas | left-half weights 1.0000, 0.0000 | one per end |
| μ = 0: splitting E₀(20)/E₀(10) | 0.000976558 | ((t − Δ)/(t + Δ))⁵ = 0.000976562 |
| G(0), barrier U = 0, 1, 3 | 2, 2, 2 e²/h | 2e²/h (Law, Lee, Ng) |
| peak width: G(0.05) for U = 0, 1, 3 | 2.000, 1.962, 1.263 | narrows with the barrier |
| trivial wire (μ = 2.5): G(0) | 1.8 × 10⁻¹⁰ | 0 |
| s-wave, transparent: G below / far above the gap | 3.98866 / 2.01558 | 2G<sub>N</sub> = 4 / G<sub>N</sub> = 2 (BTK) |
| p + ip: κ<sub>xy</sub>/(π²T/3h) | −0.5 | −C/2 (Read and Green) |

```
Majorana number for mu = -2.5, -1.9, 0, 1, 1.9, 2.1, 3             [1, -1, -1, -1, -1, 1, 1]  [1, -1, -1, -1, -1, 1, 1]  ok   (M = -1 for |mu| < 2t)
mu = 0: splitting E0(20) / E0(10)                                                0.000976558                0.000976562  ok   (((t - Delta)/(t + Delta))^(L/2))
the peak narrows with the barrier: G(0.05) for U = 0, 1, 3               2.000, 1.962, 1.263                             ok   (Law, Lee, Ng)
s-wave, transparent: G below the gap (e^2/h)                                         3.98866                          4  ok   (2 G_N, G_N = 2 (spin))
p + ip: kappa_xy / (pi^2 T / 3h)                                                        -0.5                       -0.5  ok   (half quantum, -C/2 (Read, Green))
```

The sign of κ<sub>xy</sub> follows Qinetic's semiclassical convention (σ<sub>xy</sub> = −C, as in lesson 1.5).

## ✍️ Exercises

The answers come from `qkt check` / `qkt run` on modified copies of `input.toml` and from the Python block.

**1. Leave the topological phase.** Set `mu = 2.5` (> 2t). Predict M, the lowest Bogoliubov pair and G(0).

<details><summary>Solution</summary>

```
majorana   : M = +1  (trivial; Kitaev's Pfaffian invariant of the wire)
  lowest Bogoliubov pair +-5.217e-01: as two Majoranas, weight in the left half 0.5679 and 0.4321, separation 0.075 of the length
  G(E = 0) = 3.77299e-18 e^2/h  (Andreev reflection R_he = 5.88845e-34; a Majorana end mode gives 2 for any barrier)
```

M = +1, the lowest pair sits at the gap scale (0.52), and its two Majorana halves are spread over the whole wire
(left weights 0.57 and 0.43): no end modes. G(0) vanishes, but here partly because the lead, at the same μ = 2.5, is
itself an insulator; `check.py` gives the lead a metallic `lead_mu` and still finds 1.8 × 10⁻¹⁰.
</details>

**2. Weak pairing.** Set Δ = 0.2 (keep μ = 1, 30 sites). What happens to the Majoranas?

<details><summary>Solution</summary>

```
majorana   : M = -1  (topological: a Majorana zero mode at each end; Kitaev's Pfaffian invariant of the wire)
  lowest Bogoliubov pair +-8.316e-04: as two Majoranas, weight in the left half 0.9979 and 0.0021, separation 0.885 of the length
  G(E = 0) = 2 e^2/h  (Andreev reflection R_he = 1; a Majorana end mode gives 2 for any barrier)
```

Still topological (M depends only on μ), but the splitting grows from 6.5 × 10⁻¹⁰ to 8.3 × 10⁻⁴: ξ ≈ v<sub>F</sub>/Δ is three
times longer, and the two end modes start to overlap. For a clean zero mode lengthen `Nx`.
</details>

**3. A higher barrier.** Set `barrier = 3.0` in `[transport]`. Does G(0) change?

<details><summary>Solution</summary>

```
[transport] normal metal - superconductor junction, 1 cells across, barrier U = 3, 5 superconducting layers
  G(E = 0) = 2 e^2/h  (Andreev reflection R_he = 1; a Majorana end mode gives 2 for any barrier)
```

No: resonant Andreev reflection through the Majorana gives 2e²/h for any barrier. What changes is the width of the
peak: G(0.05) = 1.263 at U = 3 against 1.962 at U = 1 (`check.py`).
</details>

**4. The sweet spot.** Set μ = 0, Δ = t = 1. What is the lowest pair?

<details><summary>Solution</summary>

```
[finite] flake 30 x 1 cells (60 states): 7 corner states (> 0.5 of the weight within the corner radius)
  lowest Bogoliubov pair +-5.083e-16: as two Majoranas, weight in the left half 1.0000 and 0.0000, separation 1.000 of the length
```

The splitting is zero to machine precision and the Majoranas sit on the two end sites (separation 1.000): the
factor (t − Δ)/(t + Δ) of Section 3 is 0. All other levels are at E = ±2 (flat bands), which is why `[finite]` also
lists levels at ±2 as "corner states". At exactly Δ = t, `[transport]` stops with `input error: [transport] Singular
matrix`: the BdG hopping matrix between cells has determinant Δ² − t² = 0, and the lead–wire matching needs its inverse.
Use the sweet spot for `[finite]` only.
</details>

**5. Splitting versus length.** With the Python block, compute E₀ for L = 10, 20, 30 at μ = 1, Δ = 0.6.

<details><summary>Solution</summary>

```
L 10 E0 0.0005835386824741868
L 20 E0 5.577842317439374e-08
L 30 E0 6.537273948362129e-10
```

From 10 to 20 sites E₀ falls by 10⁴: exponential in L. From 20 to 30 only by ~85: at μ ≠ 0 the Majorana wavefunction
oscillates as well as decays (the decay factor per site solves (t + Δ)x² + μx + (t − Δ) = 0: complex, |x| = ½), so the
splitting falls as 2<sup>−L</sup> on average (10⁶ over 20 sites) times an oscillating factor.
</details>

## 🔗 What comes next

* [Lesson 4.17](../30_majorana_nanowire_josephson): a real recipe for a Kitaev chain (the Rashba nanowire), and
  Josephson junctions with 4π-periodic levels.
* [Lesson 4.18](../61_kitaev_majorana_thermal_hall): Majoranas in a spin liquid and the half-quantized thermal Hall effect.
* [Lesson 2.10](../27_landauer_edge_transport): the Landauer method behind `andreev_conductance`, for normal leads.
