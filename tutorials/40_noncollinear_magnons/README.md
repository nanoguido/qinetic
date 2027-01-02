# 40 · Non-collinear magnons: 120° state, spirals, canted antiferromagnets, skyrmion crystals

> **Lesson 4.3** · level 4, interactions and collisions · ⏱ 50 minutes · 🧲 magnons
> **Before:** [lesson 4.2](../39_magnon_interactions) (magnon–magnon interactions) · **Next:** [lesson 4.4](../41_dipolar_yig_film_bec) (dipolar magnons of a YIG film)

## 🎯 What you will learn

* to expand around an order whose spins point in different directions: one local frame per site;
* why the order must be a classical stationary point (no torque), and how `relax` finds one;
* to treat an incommensurate spiral on the chemical cell with the rotating frame, and to read its laboratory-frame
  branches ω(k), ω(k ± Q);
* to get magnon bands, Chern numbers and κ<sub>xy</sub> of a skyrmion crystal.

**Publications:** S. Toth and B. Lake, J. Phys.: Condens. Matter **27**, 166002 (2015) (rotating frame, SpinW);
A. L. Chernyshev and M. E. Zhitomirsky, Phys. Rev. B **79**, 144416 (2009) (120° state); M. E. Zhitomirsky and
A. L. Chernyshev, Phys. Rev. Lett. **82**, 4536 (1999) (canted antiferromagnet); A. Roldán-Molina, A. S. Nunez and
J. Fernández-Rossier, New J. Phys. **18**, 045015 (2016) (skyrmion crystal).

## 📐 The physics, step by step

*Textbook background:* A. Auerbach, *Interacting Electrons and Quantum Magnetism* (Springer, 1994), Ch. 11; the
general non-collinear LSWT in Toth and Lake (2015).

**1. Local frames.** Give each site i an orthonormal frame (e¹<sub>i</sub>, e²<sub>i</sub>, e³<sub>i</sub>) with
e³<sub>i</sub> ∥ ⟨**S**<sub>i</sub>⟩ and expand Holstein–Primakoff in that frame,

$$
\mathbf S_i \simeq (S-a_i^\dagger a_i)\,\mathbf e^3_i + \sqrt{S}\,\big(\mathbf n_i\,a_i + \mathbf n_i^*\,a_i^\dagger\big),
\qquad \mathbf n_i = \frac{\mathbf e^1_i - i\,\mathbf e^2_i}{\sqrt2}
$$

(the expansion of Toth and Lake 2015, which also introduces the rotating frame of step 4). Any bilinear exchange **S**<sub>i</sub><sup>T</sup> 𝐉<sub>ij</sub> **S**<sub>j</sub>
(Heisenberg, DMI, Kitaev/Γ), single-ion terms and fields then give a bosonic BdG Hamiltonian, diagonalized with the
metric η as in lesson 2.1 (J. H. P. Colpa, Physica A **93**, 327 (1978)).

**2. No torque.** The terms linear in a, a<sup>†</sup> cancel only if every spin is parallel to its local field: the
order must be a classical stationary point. `noncollinear.build_model` rejects an order with a torque;
`relax = true` (or `relax_directions`, `ground_state`) moves the spins to the nearest stationary point inside the
magnetic cell.

**3. The 120° state.** The triangular antiferromagnet in its √3 × √3 cell (three sites) has, unfolded to the
chemical zone, one branch (CZ 2009, linear spin-wave section)

$$
\omega_{\mathbf k} = 3JS\sqrt{(1-\gamma_{\mathbf k})(1+2\gamma_{\mathbf k})},\qquad
\gamma_{\mathbf k} = \tfrac13\sum_{\boldsymbol\delta}\cos(\mathbf k\cdot\boldsymbol\delta),
$$

gapless at Γ and ±K; the three-site cell shows it folded: ω(k), ω(k + Q), ω(k − Q), Q = K. Its maximum,
at γ = ¼, is 9JS/(2√2) = 3.182 JS.

**4. Single-q spirals: the rotating frame.** If S<sub>i</sub>(R) = R<sub>n</sub>(Q·r) d<sub>i</sub> (a rotation about
the axis n by the angle Q·r) and the Hamiltonian is invariant about n, every bond tensor becomes J R<sub>n</sub>(Q·d)
and the model lives on the chemical cell, exactly, for any incommensurate Q (Toth and Lake 2015). Terms that are
not invariant about n are replaced by their axial average, as in SpinW (`extra["spiral"]["exact"]` says which case
applies). In the laboratory frame the spectrum contains ω(k) and ω(k ± Q) (Toth and Lake, Eq. (40); `lab_branches`).
For a J₁–J₂ chain the classical helix has cos Q = −J₁/4J₂ when J₂ > J₁/4 (A. Yoshimori, J. Phys. Soc. Jpn. **14**,
807 (1959)).

**5. A canted antiferromagnet.** A field B on a Néel antiferromagnet without anisotropy cants the spins towards B,
sin θ = B/2zJS. One branch keeps the Goldstone mode, the other starts at the Larmor frequency ω(0) = B (Zhitomirsky
and Chernyshev 1999).

**6. Skyrmion crystal** (Roldán-Molina, Nunez and Fernández-Rossier, Eq. (1)):

$$
H = -J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j + \sum_{\langle ij\rangle}\mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j)
- K\sum_i (S^z_i)^2 - h\sum_i S^z_i,\qquad \mathbf D_{ij} = D\,\hat z\times\mathbf e_{ij},
$$

on the triangular lattice, relaxed in an L × L supercell from a Néel-skyrmion guess (`textures.skyrmion_crystal`).
The skyrmion number uses the lattice solid angles of B. Berg and M. Lüscher, Nucl. Phys. B **190**, 412 (1981). The
magnon bands of the texture are those of step 1, with Chern numbers and κ<sub>xy</sub> from the usual engines.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 1.0` | |
| `[lattice]` | √3 × √3 cell: `a1`, `a2`, three `sites` A, B, C | nearest neighbours at distance 1 |
| `angles` | coplanar guess [θ, φ] in degrees: (90, 10), (90, 130), (90, 250) | any common rotation is fine |
| `relax = true` | moves the guess to the nearest classical stationary point | without it, a guess with a torque is rejected |
| `[[interaction]]` heisenberg | `J = 1.0`, `shell = 1` | antiferromagnetic |

Everything else (spirals, canted AFM, skyrmion crystal) is set up in Python in `check.py`.

## ▶️ Run it

```bash
qkt check tutorials/40_noncollinear_magnons/input.toml        # relaxed 120-degree order, stability
qkt bands tutorials/40_noncollinear_magnons/input.toml -o results/tutorial_40
python tutorials/40_noncollinear_magnons/check.py              # about 5 min (skyrmion crystal), writes the figure
```

**What `qkt check` tells you:**

```
  site 0 (A): r = [0. 0.], spin along [+0.984794, +0.173725, -0.000454] (theta = 90.0260, phi = 10.0044 deg)
  site 1 (B): r = [1. 0.], spin along [-0.642847, +0.765994, -0.000324] (theta = 90.0186, phi = 130.0045 deg)
  site 2 (C): r = [0.5       0.8660254], spin along [-0.341947, -0.939719, +0.000778] (theta = 89.9554, phi = -109.9955 deg)
order      : rotated local frames, bosonic BdG (classical stationary point checked)
stable     : yes (min eigenvalue of H(k) = -1.06e-11)
magnons    : gap = 0.079642, top of the band = 3.18198 (energy units of the input)
```

the relaxed spins (120° apart; the tiny out-of-plane components are a common rotation, which costs no energy), the
Goldstone modes (the "gap" is the lowest energy of the shifted grid) and the top of the band, 9JS/(2√2) = 3.18198.
**What `check.py` prints** (full mode, excerpt):

```
J1-J2 helix: cos Q                                             -0.416667    -0.416667  ok   (Yoshimori 1959; cos Q = -J1/4J2)
canting sin(theta) along the tilted field                         0.2875       0.2875  ok   (B / 2zJS)
Larmor mode omega(k = 0)                                             2.3          2.3  ok   (Larmor theorem)
skyrmion number per magnetic cell                                      1            1  ok   (Berg-Luscher)
skyrmion crystal below the saturated state           -3.95634 < -3.86000               ok   (RNF Fig. 1)
Chern numbers, bands 1-3                                       [0, 0, 1]    [0, 0, 1]  ok   (RNF 2016)
total Chern number of bands 4-6                                       -1           -1  ok   (RNF 2016)
```


![Non-collinear magnons](../../docs/images/tutorial_40_noncollinear_magnons.png)

**What to look at.** (a) The 120° state as a one-site spiral: ω(k) and ω(k ± Q) (blue), with the closed form for
ω(k) (gray, dashed). (b) J₁–J₂ chain helix: Goldstone modes at k = 0 and ±Q. (c) The relaxed skyrmion crystal (2×2
magnetic cells; colour m<sub>z</sub>, arrows the in-plane components); inset: its thermal Hall conductivity
κ<sub>xy</sub>(T), sheet value with k<sub>B</sub> = ħ = J = 1. (d) Its lowest magnon bands with their Chern numbers.

## 🐍 The same from Python

```python
import numpy as np
from qinetic.inputs import config as C
from qinetic.models.lattice import preset
from qinetic.models.spins import noncollinear as NC, spiral as SP, textures as TX

z = np.array([0.0, 0.0, 1.0])
tri = preset("triangular")
bonds = [NC.Bond(i, j, (n1, n2), np.eye(3)) for (i, j, n1, n2, _) in tri.shell(1)]   # J = 1
Q, d, E = SP.optimal_q(tri, bonds, 1.0, z, ngrid=24)        # classical spiral on the chemical cell
print(Q, E)                                                 # [2.0943951  3.62759873] -1.5  (a K point, 120°)
m = SP.build_spiral_model(tri, d, Q, z, 1.0, bonds)         # QuadraticModel in the rotating frame
print(SP.lab_branches(m, np.array([[np.pi, np.pi / 3**0.5]])))   # omega(k), omega(k +- Q) at M: [[2. 3.16227766 3.16227766]]
# d, E = NC.relax_directions(lat, guess, bonds, S, K, axes, B)    any magnetic cell
# sk = TX.skyrmion_crystal(L=8, J=1, D=1, K=0.5, h=0.36); m = TX.skyrmion_model(sk)
```

## 📏 Convergence and common mistakes

* **A guess that is not stationary.** Without `relax = true`, an order with a torque is rejected ("not a classical
  stationary point"). `relax` finds the nearest stationary point, which need not be the ground state: compare
  energies (`NC.ground_state` tries several starts).
* **Zero modes.** Non-collinear orders have Goldstone modes at Γ and at the ordering vectors; grids are shifted,
  and the smallest energy on the grid is not a gap.
* **Rotating frame beyond symmetry.** Terms that are not invariant about the rotation axis are averaged; check
  `extra["spiral"]["exact"]` before trusting a spiral with anisotropy or an in-plane field, or use a supercell.
* **Skyrmion cells.** The band topology of an atomic-scale skyrmion crystal depends on the magnetic cell (note 1
  below). Chern numbers of nearly degenerate bands (bands 4 and 5 come within 0.003 J) are fragile.

## 🧪 From the model to a material

The 120° state is the classical order of triangular antiferromagnets such as Ba₃CoSb₂O₉ and of the hexagonal
manganites; incommensurate spirals are common in frustrated and DMI magnets (MnSi, Cu₂OSeO₃ helices; multiferroic
TbMnO₃). With `[units] energy_meV` the spectra of this lesson go straight into the neutron structure factor of
lesson 1.6. Skyrmion crystals of atomic size were seen in Fe/Ir(111) monolayers; the micron-size skyrmion lattices of
B20 compounds need the continuum (or a coarse-grained lattice like the YIG cells of lesson 4.4).

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| 120° state, 3-site cell: ω² vs closed form | < 10⁻⁹ | Chernyshev & Zhitomirsky (2009) |
| one-site spiral: optimal Q, E/spin | K point, −1.5 JS² | 120°, 3JS² cos 120° |
| rotating frame ω(k); lab branches ω(k), ω(k ± Q) vs 3-site bands | < 10⁻⁹ | Toth & Lake (2015) |
| J₁–J₂ helix (J₂ = 0.6J₁): cos Q, ω_k | −0.416667, < 10⁻⁹ | −J₁/4J₂, closed form |
| canted AFM, field along (0.3, −0.5, 0.8): sin θ, ω±(k), ω(0) | B/2zJS, < 10⁻⁸, B | Zhitomirsky & Chernyshev (1999) |
| skyrmion crystal (L = 8): Q_sk | −1 | one skyrmion per cell |
| Chern numbers of bands 1–8 | 0, 0, +1, −3, +2, 0, +3, +1 | 0, 0, +1, 0, +1, −2, 3, 1 |
| total Chern number of bands 4–6 | −1 | −1 |

<details><summary>Notes on the comparison</summary>

1. The paper does not state its magnetic cell or spin length. Here S = 1, the large-S single-ion term
   (`quantum_anisotropy = False`, as in the classical-frame expansion), and the 8×8 cell. That cell fits the
   periodic length 8 of the paper's 97×8 strip. With these choices bands 1–3, 7 and 8 match, and so does the total
   of bands 4–6 (−1). The individual values of bands 4–6 do not: bands 4 and 5 come within 0.003 J of each other
   (printed by `check.py`), so their split of the total is fragile, and the isolated band 6 has C = 0 here against
   −2 in the paper. The classical optimum of the free cell size is L = 9 (E/spin printed by `check.py`), and its
   Chern sequence differs again. At these atomic scales the band topology depends on the cell, which the paper does
   not give, so this is the most likely source of the difference.
2. κ_xy(T) (inset of panel c: −0.91, −1.32, −7.7 ×10⁻³ at k_BT = 0.05, 0.1, 0.2 J) is a prediction, not a
   comparison: Roldán-Molina et al. report bands, Chern numbers and edge modes, not the thermal Hall effect. It comes
   from the same Matsumoto–Murakami engine that lessons 1.1 and 1.4 check against published values, and it is small
   at low T because bands 1–2 have zero Chern number.
3. The lowest band starts at 0.02 J at Γ. It is the gyration (translation) mode, pinned by the lattice.
4. The incommensurate J₁–J₂ helix needs no supercell: the rotating frame is exact because the Hamiltonian is
   invariant about z.

</details>

## ✍️ Exercises

1. **The 120° spectrum at M and K.** What are the three energies of the √3 × √3 cell at Γ, at M = (π, π/√3) and at
   K = (4π/3, 0)? Check with ω<sub>k</sub> above.
   <details><summary>Solution</summary>

The script prints (J = S = 1)

```
ex 120: bands at Gamma [2.82089370e-11 8.99214004e-08 6.90525526e-06]  at M [2.         3.16227766 3.16227766]  at K [8.17328209e-11 4.36249998e-08 6.90523630e-06]
ex 120: max over random k of the 3-site bands 3.1819805145390596  closed form 9/(2 sqrt2) = 3.181980515339464
```

At Γ and K all three energies vanish (to the grid and relaxation accuracy): the three Goldstone modes of the 120°
state, because K and K ± Q fold onto Γ of the √3 × √3 cell. At M, γ<sub>M</sub> = −1/3 gives
ω = 3√(4/3 · 1/3) = 2, and the two partners M ± Q give √10 = 3.16228. The top of the band is 9/(2√2) = 3.18198.

</details>

2. **When does the chain become a helix?** Find the classical Q of the J₁–J₂ chain for J₂ = 0.1, 0.25, 0.4, 0.6 and
   1.0 (J₁ = 1).
   <details><summary>Solution</summary>

| J₂ | Q | cos Q | −J₁/4J₂ | E/spin |
|---|---|---|---|---|
| 0.1 | 3.141593 | −1 | −2.5 | −0.9 |
| 0.25 | 3.141465 | −1 | −1 | −0.75 |
| 0.4 | 2.245928 | −0.625 | −0.625 | −0.7125 |
| 0.6 | 4.282614 | −0.416667 | −0.416667 | −0.808333 |
| 1.0 | 4.459709 | −0.25 | −0.25 | −1.125 |

Below J₂ = J₁/4 the chain stays Néel (Q = π, cos Q = −1); above it cos Q = −J₁/4J₂, a helix (Q and 2π − Q are the
same state). J₂ = 0.25 is the Lifshitz point.

</details>

3. **Canting and the Larmor mode.** Relax the square Néel antiferromagnet in the tilted field of `check.py` for
   B = 1, 2.3, 4, 6 and 7.9 (J = S = 1, z = 4). Compare sin θ with B/2zJS and the k = 0 energies with B.
   <details><summary>Solution</summary>

| B | sin θ | B/2zJS | ω(k = 0) |
|---|---|---|---|
| 1.0 | 0.125 | 0.125 | 8.8 × 10⁻⁸, 1.0 |
| 2.3 | 0.2875 | 0.2875 | 1.0 × 10⁻⁷, 2.3 |
| 4.0 | 0.5 | 0.5 | 6.4 × 10⁻⁸, 4.0 |
| 6.0 | 0.75 | 0.75 | 1.1 × 10⁻⁵, 6.0 |
| 7.9 | 0.9875 | 0.9875 | 7.0 × 10⁻⁶, 7.9 |

sin θ = B/2zJS exactly (saturation at B = 8). At k = 0 one mode is the Goldstone mode of the rotation about the field
and the other sits at ω = B for every field: Larmor's theorem (a uniform field only precesses the total spin).

</details>

4. **Is the skyrmion crystal stable at other fields?** Relax `TX.skyrmion_crystal(8, h=h)` for h = 0.2, 0.36 and 0.6
   and compare its energy per spin with the saturated state.
   <details><summary>Solution</summary>

| h | Q<sub>sk</sub> | E/spin | saturated |
|---|---|---|---|
| 0.2 | −1 | −3.894967 | −3.70 |
| 0.36 | −1 | −3.956344 | −3.86 |
| 0.6 | 0 | −4.100000 | −4.10 |

At h = 0.2 and 0.36 the skyrmion crystal survives and lies below the saturated state. At h = 0.6 the relaxation
unwinds it (Q<sub>sk</sub> = 0) into the saturated state. (The sign of Q<sub>sk</sub> follows the orientation
convention of `textures`; `check.py` compares its absolute value.)

</details>


## 🔗 What comes next

* [Lesson 4.2](../39_magnon_interactions): in a non-collinear order the cubic vertex survives and magnons decay.
* [Lesson 4.4](../41_dipolar_yig_film_bec): long-range dipolar couplings in the same BdG language.
* [Lesson 1.6](../11_neutron_scattering): the structure factor of these spectra.
