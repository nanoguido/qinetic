# 24 · A two-dimensional topological multiferroic

> **Lesson 4.22** · level 4, interactions and collisions · ⏱ 30 minutes · ⚡ electrons
> **Before:** [lesson 4.21](../23_spin_resolved_polarization) (spin-resolved polarization) · **Next:** [lesson 4.23](../25_ferroelectric_magnon_valley) (ferroelectric magnon valleys)

## 🎯 What you will learn

* the 2D version of lesson 4.21: a polarization vector (P<sub>x</sub>, P<sub>y</sub>) per spin, from Wilson loops along a<sub>1</sub> and a<sub>2</sub>;
* why inversion symmetry quantizes a polarization to 0 or ½, and how that makes it a topological invariant;
* how breaking inversion releases both a charge dipole and a spin dipole;
* to follow "the lowest band of each spin" when the spin bands overlap in energy (`[polarization]`).

**Publication:** P. Vergara, G. Saez, M. A. Castro, S. Allende and A. S. Nunez, *Emerging Topological Multiferroics
from the 2D Rice-Mele Model*, Research Square preprint (2024), doi:10.21203/rs.3.rs-3971057/v1, Eq. (2), Figs. 3
and 5.

## 📐 The physics, step by step

*Textbook background:* D. Vanderbilt, *Berry Phases in Electronic Structure Theory* (Cambridge University Press,
2018), Ch. 4 (polarization, Wannier centres, the role of inversion); the 2D SSH model: F. Liu and K. Wakabayashi,
Phys. Rev. Lett. **118**, 076803 (2017).

**1. The lattice.** A square cell with four sites: 1 (top left), 2 (top right), 3 (bottom left), 4 (bottom right), at
(∓¼, ±¼). Hopping w inside the cell and u between cells, along both directions: the 2D Su–Schrieffer–Heeger
lattice of Liu and Wakabayashi (lesson 2.5). Here w = 2, u = 4.

**2. Moments and potentials.** Each site has a spin-up and a spin-down orbital. Three on-site terms (Vergara *et al.*,
Eq. (2)), with z<sub>x</sub> = ±1 for left/right columns and z<sub>y</sub> = ±1 for top/bottom rows:
* antiferromagnetic moments in a checkerboard, coupled by the s–d exchange: sΔ z<sub>x</sub>z<sub>y</sub> (Δ = 2);
* a checkerboard potential V<sub>s</sub> z<sub>x</sub>z<sub>y</sub> (V<sub>s</sub> = 1);
* a potential alternating between rows, V<sub>d</sub><sup>y</sup> z<sub>y</sub> (V<sub>d</sub><sup>y</sup> = 2.5).

S<sup>z</sup> is conserved, and each spin s = ±1 is a 4×4 Bloch Hamiltonian:

$$
H_s(\mathbf k) = \begin{pmatrix}
m_s + V_d & w + u e^{-ik_x} & w + u e^{ik_y} & 0\\
\cdot & -m_s + V_d & 0 & w + u e^{ik_y}\\
\cdot & 0 & -m_s - V_d & w + u e^{-ik_x}\\
\cdot & \cdot & \cdot & m_s - V_d
\end{pmatrix},\qquad m_s = V_s + s\Delta ,
$$

(lower triangle: Hermitian conjugate). It is a 2D Rice–Mele model with mass m<sub>s</sub>: spin up sees V<sub>s</sub> + Δ = 3,
spin down V<sub>s</sub> − Δ = −1.

**3. Polarization in 2D.** For a band with no Chern number, P<sub>x</sub> is the Zak phase along k<sub>x</sub>, averaged over
k<sub>y</sub>, plus the orbital positions (Vanderbilt, Sec. 4.2):

$$
P_x = \frac{1}{2\pi}\int_0^{2\pi}\frac{dk_y}{2\pi}\oint dk_x\,\langle u_{\mathbf k}|i\partial_{k_x}u_{\mathbf k}\rangle
+ \sum_\alpha x_\alpha \bar n_\alpha \pmod 1 ,
$$

and the same for P<sub>y</sub>. Qinetic computes each Zak phase as a Wilson loop.

**4. Inversion quantizes it.** Inversion maps a dipole P to −P. If the crystal is inversion symmetric, P = −P modulo
1, so each component is 0 or ½. It cannot change continuously: it is a topological (ℤ₂) index, changed only by
closing the gap (Vanderbilt, Ch. 4; Liu and Wakabayashi 2017, where P = (½, ½) for |u| > |w|). Here:
* the checkerboard terms (Δ, V<sub>s</sub>) keep inversion: site 1 ↔ 4 and 2 ↔ 3 have the same z<sub>x</sub>z<sub>y</sub>;
* the row potential V<sub>d</sub><sup>y</sup> breaks it (z<sub>y</sub> flips under inversion).

So with V<sub>d</sub> = 0 the lowest band of each spin has P<sub>↑</sub> = P<sub>↓</sub> = (½, ½) for |u| > |w| and (0, 0) otherwise, and
P<sub>e</sub> = P<sub>↑</sub> + P<sub>↓</sub> and P<sub>s</sub> = P<sub>↑</sub> − P<sub>↓</sub> vanish modulo 1 (Vergara *et al.*, Fig. 5(c) and Sec. C).
With V<sub>d</sub> ≠ 0 both become nonzero and unquantized (Fig. 3), and P<sub>e</sub> is odd in V<sub>d</sub>.

**5. Lowest band per spin.** Spin-up and spin-down bands overlap in energy, so no chemical potential fills "the lowest
band of each spin". The `[polarization]` table diagonalizes H block by block, one block per S<sup>z</sup>, and follows the
lowest `bands_per_sector` bands of each block (`analysis.polarization_by_charge(g, "sz", per_sector=1)`).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | fermions, `mu = 0.0` (half filling) | the `mu` result (two bands per spin) is printed too, but the paper's quantity is the lowest band per spin |
| `[lattice]` | square cell, eight orbitals: site n has orbitals 2(n − 1) (up) and 2(n − 1) + 1 (down) | the positions (±¼, ±¼) enter P |
| `[[onsite]]` × 8 | (V<sub>s</sub> + sΔ) z<sub>x</sub>z<sub>y</sub> + V<sub>d</sub><sup>y</sup> z<sub>y</sub>: site 1 ↑ 5.5, ↓ 1.5; site 2 ↑ −0.5, ↓ 3.5; … | write them out by hand from the formula: exercise 1 does it for V<sub>d</sub> = 0 |
| `[[hopping]]` | intracell w = 2, intercell u = 4, both spins | the intercell bonds of the bottom row go to the top row of the cell below (`0, -1`) |
| `[charges]` | `sz` | the sectors of the spin-resolved polarization |
| `[polarization]` | `charge = "sz"`, `bands_per_sector = 1`, `N = 60` | the result goes to `topology.json` under `polarization_per_sector` |

## ▶️ Run it

```bash
qkt check tutorials/24_2d_multiferroic/input.toml
qkt bands tutorials/24_2d_multiferroic/input.toml -o results/tutorial_24
python tutorials/24_2d_multiferroic/check.py results/tutorial_24
```

**What `qkt check` tells you** (last lines):

```
bands      : -12.9104 to 12.9104 from mu; mu in a gap (insulator)
chern      : +0, +0, +0, +0, +0, +0, +0, +0  (increasing energy)
polarization: -0.0000, +0.1814  (filled bands, units of the charge times a1, a2; mod 1)
  by sz      : -0.5: +0.0000, +0.1179; 0.5: +0.0000, +0.0635  (filled bands per sector {'-0.5': 2, '0.5': 2})
polarization: lowest 1 band(s) of every sz sector: -0.5: (+0.4541, -0.3385); 0.5: (-0.3826, -0.3251)
```

All Chern numbers vanish, so the polarization is defined. The last line is the one of the paper: P<sub>↑</sub> =
(−0.3826, −0.3251) and P<sub>↓</sub> = (+0.4541, −0.3385) for the lowest band of each spin. Then
P<sub>e</sub> = P<sub>↑</sub> + P<sub>↓</sub> = (0.0716, 0.3363) and P<sub>s</sub> = P<sub>↑</sub> − P<sub>↓</sub> = (0.1633, 0.0134) modulo 1, as `check.py`
prints. The lines above (μ = 0, two bands per spin) are a different quantity: the half-filled insulator.

**What to look at in `bands.png`:** eight bands symmetric about zero, with spin-up and spin-down bands interleaved.

![bands of the 2D AFM Rice–Mele model](../../docs/images/tutorial_24_bands.png)

## 🐍 The same from Python

```python
from qinetic import QKTGrid, analysis as AN
from qinetic.inputs import config as C

m = C.model_from_config(C.load("tutorials/24_2d_multiferroic/input.toml"))
g = QKTGrid(m, N=60)
px = AN.polarization_by_charge(g, "sz", per_sector=1, direction=0)   # P_x of the lowest band of each spin
py = AN.polarization_by_charge(g, "sz", per_sector=1, direction=1)   # P_y
print(px["sectors"], py["sectors"])
# {-0.5: 0.4541350370340863, 0.5: -0.38255699742971605} {-0.5: -0.3385128993040105, 0.5: -0.32513864446780205}
```

## 📏 Convergence and common mistakes

* **Mod 1, per component.** (½, ½) and (−½, ½) are the same polarization. `check.py` compares |P| − ½.
* **Check the Chern numbers first.** With a nonzero Chern number the Zak phase winds across the zone and P is not
  defined; `qkt check` prints the Chern numbers for that reason (here all zero).
* **Lowest band per spin ≠ filled bands.** Without `[polarization]` you get the bands below `mu`. Here μ = 0 fills
  two bands of each spin and gives a different (also unquantized) result.
* **k points.** `qkt` uses the Wilson loop (error ∝ Δk², ~10⁻⁵ at N = 60); the discrete Berry phase of `check.py`
  needs 240 points for the same accuracy.

## 🧪 From the model to a material

The paper uses this model as a minimal picture of a 2D magnet whose nonmagnetic environment (here V<sub>d</sub><sup>y</sup>) breaks
inversion: the antiferromagnetic order then comes with a spin dipole, and a charge dipole appears on top of it. The
same two lines, `[charges] sz = [...]` and `[polarization]`, apply to a Wannier Hamiltonian of a real layered
antiferromagnet (lesson 5.1), as long as spin-orbit coupling is weak enough for S<sup>z</sup> to be conserved.

## 📊 Comparison with the publication (`check.py`)

The independent reference is a 4×4 Bloch Hamiltonian per spin written in `check.py`, with a discrete Berry phase on
a 240 × 240 grid.

| quantity | Qinetic | reference |
|---|---|---|
| P<sub>↑</sub> (x, y), V<sub>d</sub><sup>y</sup> = 2.5 | (−0.382557, −0.325139) | (−0.382563, −0.325144) (4×4 H, here) |
| P<sub>↓</sub> (x, y) | (0.454135, −0.338513) | (0.454138, −0.338519) |
| V<sub>d</sub> = 0, u = 4, w = 2: max \|P\| − ½ | 2 × 10⁻¹⁶ | 0 (Fig. 5(c)) |
| V<sub>d</sub> = 0, u = 3, w = 2: max \|P\| − ½ | 2 × 10⁻¹⁶ | 0 |
| V<sub>d</sub> = 0, u = 2, w = 3: max \|P\| | 9 × 10⁻¹⁶ | 0 |
| V<sub>d</sub> = 0: P<sub>e</sub>, P<sub>s</sub> (mod 1) | 3 × 10⁻¹⁶, 0 | 0 (Sec. C) |
| V<sub>d</sub><sup>y</sup> = 2.5: P<sub>e</sub> | (+0.0716, +0.3363) | nonzero (Fig. 3) |
| V<sub>d</sub><sup>y</sup> = 2.5: P<sub>s</sub> | (+0.1633, +0.0134) | nonzero (Fig. 3) |
| P<sub>e</sub> odd in V<sub>d</sub> | 6 × 10⁻¹⁷ | 0 |

```
P_up   (x), V_d^y = 2.5                                      -0.382557    -0.382563  ok   (4x4 Bloch H, here)
V_d = 0, u = 4, w = 2: max |P_up,down| - 0.5               1.66533e-16            0  ok   (Fig. 5(c): quantized)
V_d^y = 2.5: charge dipole P_e                P_e = (+0.0716, +0.3363)               ok   (Fig. 3: nonzero)
V_d^y = 2.5: spin dipole P_s                  P_s = (+0.1633, +0.0134)               ok   (Fig. 3: nonzero)
P_e odd in V_d                                             5.55112e-17            0  ok   (V_d -> -V_d)
```

The paper's spin-polarized corner states of a 14 × 14 flake are the subject of [lesson 2.9](../26_corner_states).

## ✍️ Exercises

The answers come from `qkt check` on modified copies of `input.toml` (N = 60) and from the Python block.

**1. Restore inversion.** Set V<sub>d</sub><sup>y</sup> = 0: write the eight on-site energies (V<sub>s</sub> + sΔ)z<sub>x</sub>z<sub>y</sub> by hand and run
`qkt check`. What is the polarization of the lowest band of each spin?

<details><summary>Solution</summary>

With V<sub>s</sub> + Δ = 3 and V<sub>s</sub> − Δ = −1: sites 1–4 up 3, −3, −3, 3 and down −1, 1, 1, −1, i.e. in the order of the
input 3, −1, −3, 1, −3, 1, 3, −1.

```
polarization: lowest 1 band(s) of every sz sector: -0.5: (+0.5000, +0.5000); 0.5: (+0.5000, +0.5000)
```

Both spins are quantized at (½, ½) (|u| > |w|), so P<sub>e</sub> = (1, 1) ≡ 0 and P<sub>s</sub> = 0 modulo 1: inversion forbids any
dipole, as Section 4 says.
</details>

**2. The trivial phase.** Keep V<sub>d</sub> = 0 and swap the hoppings: w = 3 inside the cell, u = 2 between cells.

<details><summary>Solution</summary>

```
chern      : +0, +2, -2, +0, +0, -1, +1, +0  (increasing energy)
polarization: lowest 1 band(s) of every sz sector: -0.5: (+0.0000, +0.0000); 0.5: (+0.0000, +0.0000)
```

The Wannier centres sit at the cell centre: P = (0, 0). The lowest band of each spin has C = 0, so its polarization is
defined; some higher bands now carry Chern numbers (±2, ±1). Going from (½, ½) to (0, 0) needs a gap closing
(|u| = |w|).
</details>

**3. Reverse the row potential.** Set V<sub>d</sub><sup>y</sup> = −2.5 (flip the sign of the z<sub>y</sub> term in all eight energies).

<details><summary>Solution</summary>

```
polarization: lowest 1 band(s) of every sz sector: -0.5: (-0.4541, +0.3385); 0.5: (+0.3826, +0.3251)
```

Both sectors change sign: P<sub>↑</sub> → −P<sub>↑</sub>, P<sub>↓</sub> → −P<sub>↓</sub>. So P<sub>e</sub> and P<sub>s</sub> are odd in V<sub>d</sub>: V<sub>d</sub> → −V<sub>d</sub> is inversion
of the whole crystal (`check.py`: 6 × 10⁻¹⁷).
</details>

**4. Mod 1 arithmetic.** The Python block with `direction=0` returns `total` and `weighted`. Recover P<sub>s,x</sub> = 0.1633
from them.

<details><summary>Solution</summary>

```
{'sectors': {-0.5: 0.4541350370340863, 0.5: -0.38255699742971605}, 'filled': {-0.5: 1, 0.5: 1}, 'total': 0.07157803960437026, 'weighted': -0.4183460172319012}
```

`total` = P<sub>↑</sub> + P<sub>↓</sub> = 0.0716 = P<sub>e,x</sub>. `weighted` = ½P<sub>↑</sub> − ½P<sub>↓</sub> = −0.4183, so P<sub>↑</sub> − P<sub>↓</sub> = −0.8367, which is
+0.1633 modulo 1: the value in the `check.py` table. Always wrap differences back into (−½, ½].
</details>

## 🔗 What comes next

* [Lesson 4.23](../25_ferroelectric_magnon_valley): ferroelectricity acting on magnons instead of electrons.
* [Lesson 2.9](../26_corner_states): the corner states of the same model in a finite flake.
* [Lesson 2.5](../20_polarization_wilson_loops): Wilson loops and the 2D SSH model without moments.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_24_bands.png)
<!-- /figures -->
