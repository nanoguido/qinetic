# 01 · Bands and topology

> **Lesson 1.1** · level 1, first steps · ⏱ 30 minutes · 🧲 magnons
> **Before:** [lesson 0.1](../00_install) (installation) · **Next:** [lesson 1.2](../04_lattices_and_orders) (lattices and orders)

## 🎯 What you will learn

* to write a magnet in a text file: lattice, spins, interactions, field;
* how a spin Hamiltonian becomes magnon bands (Holstein–Primakoff, the Bloch Hamiltonian);
* why a Dzyaloshinskii–Moriya interaction opens a gap at the Dirac points, and what the Chern number of a band is;
* to read `qkt check` and `qkt bands`, and to check a result against a closed formula.

**Publication:** S. A. Owerre, J. Appl. Phys. **120**, 043903 (2016), Fig. 2: honeycomb ferromagnet with S = 1/2,
J = 1, J′ = D = 0.1 J, field h = 0.1 J.

## 📐 The physics, step by step

*Textbook background:* A. Auerbach, *Interacting Electrons and Quantum Magnetism* (Springer, 1994), Ch. 7
(spin representations) and Ch. 11 (spin-wave theory); Berry phases in D. Xiao, M.-C. Chang and Q. Niu,
Rev. Mod. Phys. **82**, 1959 (2010).

**1. The spin Hamiltonian.** Spins S on a honeycomb lattice (two sublattices, A and B), all pointing up:

$$
H = -J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j \;-\; J'\sum_{\langle\langle ij\rangle\rangle}\mathbf S_i\cdot\mathbf S_j
\;+\; \sum_{\langle\langle ij\rangle\rangle}\nu_{ij} D\,\hat z\cdot(\mathbf S_i\times\mathbf S_j) \;-\; h\sum_i S^z_i ,
$$

with ν<sub>ij</sub> = ±1 depending on whether the path i → j turns left or right. The DMI lives on the
next-nearest-neighbour bonds (A–A and B–B): it is allowed there because the midpoint of such a bond is not an
inversion centre (Owerre 2016, Eq. (1)).

**2. From spins to bosons.** A magnon is one quantum of spin deviation. Holstein–Primakoff to lowest order,
S<sup>z</sup> = S − a†a, S<sup>+</sup> ≈ √(2S) a, turns H into a quadratic form of bosons (T. Holstein and H. Primakoff, Phys. Rev. **58**, 1098 (1940);
Auerbach, Ch. 7). In a ferromagnet
the number of magnons is conserved, so there are no anomalous a a terms and no Bogoliubov transformation is needed
(it will be in the antiferromagnet of lesson 2.1; J. H. P. Colpa, Physica A **93**, 327 (1978)).

**3. The Bloch Hamiltonian.** After a Fourier transform, each k gives a 2×2 matrix in the basis (a<sub>kA</sub>,
a<sub>kB</sub>), which is a vector **h**(k) on the Pauli matrices:

$$
H(\mathbf k) = h_0(\mathbf k)\,\sigma_0 + \mathbf h(\mathbf k)\cdot\boldsymbol\sigma ,\qquad
\varepsilon_\pm(\mathbf k) = h_0(\mathbf k) \pm |\mathbf h(\mathbf k)| .
$$

* h<sub>x</sub> − i h<sub>y</sub> = −JS Σ<sub>δ</sub> e<sup>i**k**·**δ**</sup>: hopping A ↔ B through the
  nearest-neighbour exchange. It vanishes at the K points: without DMI the two bands touch there (a Dirac cone).
* h<sub>z</sub> = 2DS Σ<sub>a</sub> sin(**k**·**a**): the DMI acts as a sublattice-dependent "mass". It is odd in
  k and has opposite signs at K and K′.
* h<sub>0</sub> contains the field and J′; it shifts both bands together and does not change any gap between them.

**4. The two gaps.**
* at Γ: ε<sub>−</sub>(Γ) = h, the Zeeman energy (Goldstone mode lifted by the field);
* at K: ε<sub>+</sub> − ε<sub>−</sub> = 2|h<sub>z</sub>(K)| = 6√3 DS.

(Bloch Hamiltonian and bands: Owerre 2016, Eqs. (3)–(4).)

**5. Berry curvature and Chern number.** Each band has a Berry curvature Ω<sub>±</sub>(k); for a two-band model it is
the solid angle swept by the unit vector **ĥ** = **h**/|**h**|,

$$
\Omega_\pm = \mp\tfrac12\,\hat{\mathbf h}\cdot\left(\partial_{k_x}\hat{\mathbf h}\times\partial_{k_y}\hat{\mathbf h}\right),
\qquad C_\pm = \frac{1}{2\pi}\int_{\rm BZ}\Omega_\pm\, d^2k .
$$

(Berry curvature: Xiao, Chang and Niu, Sec. I; Chern number: Owerre 2016, Eq. (9); the two-band solid-angle form:
J. K. Asbóth, L. Oroszlány and A. Pályi, *A Short Course on Topological Insulators*, Lect. Notes Phys. **919**
(Springer, 2016), Ch. 2; the lattice computation: T. Fukui, Y. Hatsugai and H. Suzuki, J. Phys. Soc. Jpn. **74**, 1674
(2005).)

Because h<sub>z</sub> has opposite signs at K and K′, **ĥ** wraps the sphere once: the two bands have Chern numbers
±1, opposite to each other (with the DMI orientation of Qinetic the lower band has C = −1). The Chern number
is an integer: it cannot change unless the gap closes (D → 0), which is why it is called topological. It is the
origin of the thermal Hall effect of lesson 1.4 and of the chiral edge magnons of lesson 2.4.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | name, spin length `S = 0.5` | S enters every energy: bands scale with S |
| `[lattice]` | primitive vectors `a1`, `a2`; the two `sites` (A, B); `spins = [1, 1]` (both up) | nearest-neighbour distance 1: the length unit |
| `[[interaction]]` heisenberg, `shell = 1` | J on the 3 nearest neighbours | **sign:** Qinetic writes +J **S**<sub>i</sub>·**S**<sub>j</sub>, so a ferromagnet has J < 0: the paper's J = 1 is `J = -1.0` |
| `[[interaction]]` heisenberg, `shell = 2` | J′ on the 6 next-nearest neighbours | same sign rule |
| `[[interaction]]` dmi, `shell = 2` | D on the next-nearest-neighbour bonds, with the ν<sub>ij</sub> pattern built for you | the sign of D fixes the sign of the Chern numbers |
| `[field]` | `Bz = 0.1`, Zeeman energy in the units of J | a field against the spins makes the order unstable |

Shells are found by distance, so you never list bonds by hand; `qkt check` prints them.

## ▶️ Run it

```bash
qkt check tutorials/01_bands_and_topology/input.toml
qkt bands tutorials/01_bands_and_topology/input.toml -o results/tutorial_01
python tutorials/01_bands_and_topology/check.py
```

**What `qkt check` tells you:**

```
  shell 1: |d| = 1, 3 bonds per cell
  shell 2: |d| = 1.73205, 6 bonds per cell
stable     : yes (min eigenvalue of H(k) = 0.1)
chern      : -1, +1  (increasing energy)
magnons    : gap = 0.1, top of the band = 3.1 (energy units of the input)
```

the neighbour shells, that the order is stable (the smallest eigenvalue of H(k) is positive: it is the gap at Γ),
the Chern numbers from the lowest band up, and the bottom and top of the spectrum.

**What to look at in `bands.png`** (reference below): the lower band starts at 0.1 at Γ (the field); the two bands
come closest at K, where they are 0.52 apart (the DMI); the top of the spectrum is 3.1. Open `bands.csv` to get
the numbers (columns: path coordinate, kx, ky, then one column per band), and `topology.json` for the Chern
numbers.

![magnon bands along Γ–M–K–Γ](../../docs/images/tutorial_01_bands.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic import QKTGrid, analysis
from qinetic.inputs import config

cfg = config.load("tutorials/01_bands_and_topology/input.toml")   # a checked dict
m = config.model_from_config(cfg)                                 # the Hamiltonian
g = QKTGrid(m, N=60)                                              # 60 x 60 k grid, diagonalized
print(np.round(analysis.chern_numbers(g)))                        # [-1.  1.]  lowest band first

for D in (0.05, 0.1, 0.2):                                        # D changes the gap, not the topology
    cfg["interaction"][2]["D"] = D
    print(D, np.round(analysis.chern_numbers(QKTGrid(config.model_from_config(cfg), N=60))))
```

Lesson 1.3 goes further with the Python interface.

## 📏 Convergence and common mistakes

* **Chern numbers need a gap.** `analysis.chern_numbers` integrates the Berry curvature on the k grid: it is an
  integer only when the grid resolves the curvature, which is sharp at K when the gap is small. If you make D very
  small, increase `N`, or use `analysis.chern_numbers_fhs` (the lattice method of Fukui, Hatsugai and Suzuki, an
  integer on any grid that resolves the gap).
* **Wrong sign of J.** `J = +1.0` with `spins = [1, 1]` is an antiferromagnetic exchange on a ferromagnetic order:
  `qkt check` stops with "the magnon Hamiltonian is not positive".
* **Field against the spins.** `Bz = -0.1` makes the lower band negative near Γ: the same error. Flip the spins or
  the field.
* **The sign of C.** The sign of the Chern numbers depends on the orientation of the DMI vectors, and papers are not
  always explicit about it (see `benchmarks/owerre2016_honeycomb_fm/README.md`). The sign that is measurable, that
  of κ<sub>xy</sub>, is checked in lesson 1.4.

## 🧪 From the model to a material

Here energies are in the unit of J. To go to a real magnet, add `[units] energy_meV = 1.0` and give the couplings
with their unit (`J = "-2 meV"`, `Bz = "0.05 meV"`); temperatures can then be written in kelvin. Lesson 1.2 does
exactly this for a kagome magnet. The honeycomb ferromagnet CrI₃ was studied
with exactly this model: its neutron spectra show a gap at the Dirac points that was attributed to a DMI
(L. Chen *et al.*, Phys. Rev. X **8**, 041028 (2018)). With S = 3/2 and a D of a few tenths of a meV, 6√3 DS is a few
meV: the scale that neutrons resolve (lesson 1.6).

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | Owerre (2016) |
|---|---|---|
| bands on the path | Eq. (4) to 4e-15 | Eq. (4) |
| gap at Γ, at K | 0.1, 0.519615 | h, 6√3 DS |
| \|C\| of the two bands | 1, 1 (opposite) | 1, 1 (opposite) |

## ✍️ Exercises

1. **The field.** Set `Bz = 0.3`. Which gap changes, and by how much? Which one does not?
   <details><summary>Solution</summary><code>qkt check</code> gives gap = 0.3 and top = 3.3: the whole spectrum moved
   up by 0.2. The gap at K stays 0.52: the field enters h<sub>0</sub> only, which shifts both bands together.</details>
2. **J′ does nothing to the gaps.** Set the second exchange to `J = -0.3`. Look at `bands.png` and at the gaps.
   <details><summary>Solution</summary>The bands change shape (J′ enters h<sub>0</sub>; the top moves from 3.1 to
   3.38), but the gap at Γ is still h and the gap at K is still 6√3 DS: J′ is not in **h**(k), so it cannot open or close a gap between the two bands,
   and the Chern numbers stay ∓1.</details>
3. **Closing the gap.** Set `D = 0.0`. What does `qkt check` say about the Chern numbers? Then try `D = -0.1`.
   <details><summary>Solution</summary>At D = 0, <code>qkt check</code> prints <code>chern : n/a, n/a</code>: the
   bands touch at K and the Chern numbers are not defined. At D = −0.1 the gap reopens and the Chern numbers are
   flipped to (+1, −1): the topology changed by passing through a gap
   closing.</details>
4. **Linear in D.** Predict the gap at K for `D = 0.05` and check it in `bands.csv` (the row of K, upper minus
   lower band).
   <details><summary>Solution</summary>6√3 × 0.05 × 0.5 = 0.2598. The Chern numbers stay (−1, +1): D changes the
   size of the gap, not the topology, as long as it does not pass through zero.</details>
5. **Three bands.** Run `qkt check` on the kagome ferromagnet of lesson 1.2
   (`tutorials/04_lattices_and_orders/input.toml`). How many bands, and what are their Chern numbers? What do they
   add up to?
   <details><summary>Solution</summary>Three bands (three sites per cell) with Chern numbers (1, −2, 1) (Mook, Henk &
   Mertig, PRB 89, 134409 (2014)). They add up to zero, as the Chern numbers of all the bands always do.</details>

## 🔗 What comes next

* [Lesson 1.2](../04_lattices_and_orders): other lattices, several sublattices, physical units.
* [Lesson 1.4](../02_thermal_hall): the Berry curvature of these bands, weighted by the Bose function, is the
  thermal Hall conductivity κ<sub>xy</sub>(T).
* [Lesson 2.4](../10_finite_geometries): cut the lattice into a ribbon and the Chern numbers become chiral edge
  magnons.
