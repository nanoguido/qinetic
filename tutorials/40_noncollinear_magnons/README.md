# 40 · Non-collinear magnons: 120° state, spirals, canted antiferromagnets, skyrmion crystals

**Goal:** compute magnons of non-collinear orders: a magnetic cell with any spin directions, an incommensurate spiral
on the chemical cell, and a skyrmion crystal with Chern numbers and thermal Hall conductivity.

**Physics.**
* Every site gets a local frame e³ ∥ ⟨S⟩. Holstein–Primakoff in each frame gives a bosonic BdG model
  (`noncollinear.build_model`). It takes any exchange tensor (Heisenberg, DMI, Kitaev/Γ), single-ion terms and
  fields. The builder rejects an order whose classical torque is nonzero, i.e. whose linear terms do not cancel.
  `relax_directions` and `ground_state` find the stationary point inside the magnetic cell.
* Single-q spirals use the rotating frame of Toth and Lake (`spiral.build_spiral_model`): S_i(R) = R_n(Q·r) d_i.
  For terms invariant about n, the bond tensors become J R_n(Q·d), and the model lives on the chemical cell, exact
  for any incommensurate Q. Other terms are replaced by their axial average, as in SpinW (`extra["spiral"]["exact"]`
  says which case applies). The laboratory-frame spectrum contains ω(k) and ω(k ± Q) (`lab_branches`).
* Skyrmion crystal (`textures.skyrmion_crystal`): triangular lattice with H = −J ΣS·S + ΣD_ij·(S_i×S_j)
  − KΣ(S^z)² − hΣS^z and D_ij = D ẑ×e_ij. It is relaxed in an L×L supercell from a Néel-skyrmion guess. The skyrmion
  number uses the Berg–Lüscher solid angles. The magnon bands carry Chern numbers, and κ_xy follows from the
  package's usual engines.

**References:**
* S. Toth and B. Lake, J. Phys.: Condens. Matter **27**, 166002 (2015) (rotating frame, SpinW)
* A. L. Chernyshev and M. E. Zhitomirsky, PRB **79**, 144416 (2009) (120° state, ω_k = 3JS√((1−γ)(1+2γ)))
* M. E. Zhitomirsky and A. L. Chernyshev, PRL **82**, 4536 (1999) (canted antiferromagnet in a field)
* A. Roldán-Molina, A. S. Nunez and J. Fernández-Rossier, New J. Phys. **18**, 045015 (2016) (skyrmion crystal)
* B. Berg and M. Lüscher, Nucl. Phys. B **190**, 412 (1981) (lattice skyrmion number)

## Run

```bash
qkt check tutorials/40_noncollinear_magnons/input.toml        # relaxed 120-degree order, stability
qkt bands tutorials/40_noncollinear_magnons/input.toml -o results/tutorial_40
python tutorials/40_noncollinear_magnons/check.py              # about 5 min (skyrmion crystal), writes the figure
```

## Input

`input.toml` holds the 120° state in its √3×√3 cell (`angles`, `relax = true`). Everything else is set up in Python:

```python
from qinetic.models.spins import noncollinear as NC, spiral as SP, textures as TX
Q, d, E = SP.optimal_q(lat, bonds, S, axis=[0, 0, 1])          # classical spiral (chemical cell)
m = SP.build_spiral_model(lat, d, Q, [0, 0, 1], S, bonds)       # QuadraticModel, rotating frame
SP.lab_branches(m, k)                                           # omega(k), omega(k +- Q)
d, E = NC.relax_directions(lat, guess, bonds, S, K, axes, B)    # any magnetic cell
sk = TX.skyrmion_crystal(L=8, J=1, D=1, K=0.5, h=0.36)          # relaxed skyrmion crystal
m = TX.skyrmion_model(sk); QKTGrid(m, N=24)                     # bands, Chern numbers, kappa_xy
```

![Non-collinear magnons](../../docs/images/tutorial_40_noncollinear_magnons.png)

(a) The 120° state as a one-site spiral: ω(k) and ω(k ± Q) (blue), with the closed form for ω(k) (gray, dashed).
(b) J₁–J₂ chain helix: Goldstone modes at k = 0 and ±Q. (c) The relaxed skyrmion crystal (2×2 magnetic cells;
color m_z, arrows in-plane components); inset: its thermal Hall conductivity κ_xy(T), sheet value with k_B = ħ = J = 1.
(d) Its lowest magnon bands with their Chern numbers.

## Comparison (`check.py`)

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

**Notes.**
1. The paper does not state its magnetic cell or spin length. Here S = 1, the large-S single-ion term
   (`quantum_anisotropy = False`, as in the classical-frame expansion), and the 8×8 cell. That cell fits the
   periodic length 8 of the paper's 97×8 strip. With these choices bands 1–3, 7 and 8 match, and so does the total
   of bands 4–6 (−1). The individual values of bands 4–6 do not: bands 4 and 5 come within 0.003 J of each other
   (printed by `check.py`), so their split of the total is fragile, and the isolated band 6 has C = 0 here against
   −2 in the paper. The classical optimum of the free cell size is L = 9 (E/spin printed by `check.py`), and its
   Chern sequence differs again. At these atomic scales the band topology depends on the cell, which the paper does
   not give, so this is the most likely source of the difference.
2. κ_xy(T) (inset of panel c: −0.91, −1.32, −7.7 ×10⁻³ at k_BT = 0.05, 0.1, 0.2 J) is a prediction, not a
   comparison: Roldán-Molina et al. report bands, Chern numbers and edge modes, not the thermal Hall effect. It comes from the same Matsumoto–Murakami engine that tutorials 01–02
   check against published values, and it is small at low T because bands 1–2 have zero Chern number.
3. The lowest band starts at 0.02 J at Γ. It is the gyration (translation) mode, pinned by the lattice.
4. The incommensurate J₁–J₂ helix needs no supercell: the rotating frame is exact because the Hamiltonian is
   invariant about z.

## Try next

* Conical spiral: add a field along the rotation axis and tilt `d` towards it (exact in the rotating frame).
* `NC.ground_state(lat, bonds, S, K, axes, B)` on a kagome or honeycomb cell with Kitaev/Γ tensors
  (`type = "exchange"`, `frame = "kitaev"`).
* Thermal Hall of the skyrmion crystal versus field h: the Chern numbers change where bands touch.
