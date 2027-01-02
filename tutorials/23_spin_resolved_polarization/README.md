# 23 · Spin-resolved polarization: a nonrelativistic multiferroic chain

> **Lesson 4.21** · level 4, interactions and collisions · ⏱ 30 minutes · ⚡ electrons
> **Before:** [lesson 4.20](../38_viscosity_afm_kagome) (viscosity beyond shear) · **Next:** [lesson 4.22](../24_2d_multiferroic) (a 2D topological multiferroic)

## 🎯 What you will learn

* what the polarization of a band insulator is: a Berry phase (Zak phase) plus the positions of the orbitals;
* how a conserved spin S<sup>z</sup> splits it into P<sub>↑</sub> and P<sub>↓</sub>, and why their sum is a charge dipole and their
  difference a spin dipole;
* how antiferromagnetic moments alone, with no spin-orbit coupling, make a chain ferroelectric (a multiferroic);
* to read the spin-resolved polarization from `qkt check` and `topology.json`.

**Publication:** G. Saez, M. A. Castro, S. Allende and A. S. Nunez, Phys. Rev. Lett. **131**, 226801 (2023),
Eqs. (3)–(4) and Fig. 2: the antiferromagnetic Rice–Mele (AFM-RM) chain.

## 📐 The physics, step by step

*Textbook background:* D. Vanderbilt, *Berry Phases in Electronic Structure Theory* (Cambridge University Press,
2018), Ch. 4 (the Berry-phase theory of polarization) and Ch. 5 (Rice–Mele, pumping); the original papers are
R. D. King-Smith and D. Vanderbilt, Phys. Rev. B **47**, 1651 (1993) and R. Resta, Rev. Mod. Phys. **66**, 899 (1994).

**1. The model.** Electrons hop on a dimerized chain, intracell v = 1.3 and intercell w = 0.7. Two sites per cell,
A at x = −ζ/2 and B at +ζ/2 (ζ = 1/3). Each site carries a local moment, antiparallel on A and B, coupled to the
electron spin by an s–d exchange Δ. With a staggered potential V as well,

$$
H = \sum_{j,s}\Big[-v\,c^\dagger_{jAs}c_{jBs} - w\,c^\dagger_{jBs}c_{j+1,As} + {\rm h.c.}\Big]
+ \sum_{j,s}\big[(s\Delta + V)\,n_{jAs} - (s\Delta + V)\,n_{jBs}\big],\qquad s = \pm 1 .
$$

There is no spin-orbit coupling, so S<sup>z</sup> is conserved and each spin is an ordinary **Rice–Mele chain** (M. J. Rice
and E. J. Mele, Phys. Rev. Lett. **49**, 1455 (1982)) with staggered potential Δ<sub>s</sub> = sΔ + V:

$$
H_s(k) = \begin{pmatrix}\Delta_s & -v - w e^{-ik}\\ -v - w e^{ik} & -\Delta_s\end{pmatrix},\qquad
\varepsilon_{s,\pm}(k) = \pm\sqrt{\Delta_s^2 + v^2 + w^2 + 2vw\cos k} .
$$

Spin up sees Δ + V on A, spin down sees V − Δ (Saez *et al.*, Eq. (1) and the text below it).

**2. Polarization as a Berry phase.** For a filled band with periodic Bloch functions u<sub>k</sub>, the dipole per cell is
(King-Smith and Vanderbilt 1993; Vanderbilt, Sec. 4.2)

$$
P = \frac{e}{2\pi}\oint dk\;\langle u_k|i\partial_k u_k\rangle \;+\; e\sum_\alpha x_\alpha\,\bar n_\alpha
\pmod{e} ,
$$

the Zak phase plus the positions x<sub>α</sub> of the orbitals weighted by their mean occupations n̄<sub>α</sub>. It is
defined only modulo one charge per cell: moving a whole electron by one cell changes nothing physical. Qinetic
computes the Zak phase as a discrete Wilson loop (`analysis.polarization`, `analysis.zak_phase`).

**3. Resolving it by spin.** Project the filled bands on S<sup>z</sup> = ±½ and compute one Berry phase per sector
(Saez *et al.*, Eq. (3); `analysis.polarization_by_charge`):

$$
P_e = P_\uparrow + P_\downarrow \quad(\text{charge dipole}),\qquad
P_s = P_\uparrow - P_\downarrow \quad(\text{spin dipole, units of } \hbar/2) .
$$

**4. What symmetry says.**
* **V = 0.** Spin down is spin up with A and B swapped (Δ<sub>↓</sub> = −Δ<sub>↑</sub>). This is the combined PT symmetry of
  the antiferromagnet, and it gives P<sub>↓</sub> = −P<sub>↑</sub>: no charge dipole, but a spin dipole P<sub>s</sub> ≠ 0, odd in Δ
  (Saez *et al.*, Eq. (4)).
* **V ≠ 0.** The two sectors are no longer mirror images: P<sub>e</sub> ≠ 0, odd in V. The chain is ferroelectric
  because it is antiferromagnetic: a multiferroic without spin-orbit coupling.
* **One electron per cell.** If the lower spin-up band lies entirely below the lower spin-down band, a chemical
  potential between them fills only spin up. The condition is top of ε<sub>↑,−</sub> < bottom of ε<sub>↓,−</sub>:

$$
(\Delta+V)^2 + (v-w)^2 > (V-\Delta)^2 + (v+w)^2 \iff \Delta V > v w .
$$

  Then the magnetization is quantized to ½ħ per cell and P<sub>e</sub> = P<sub>↑</sub>.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `hamiltonian = "quadratic"`, `statistics = "fermi"`, `mu = 0.0` | μ = 0 sits in the gap: one band of each spin filled |
| `[lattice]` | a chain along `a1`; four orbitals, (A↑, A↓) at x = −1/6 and (B↑, B↓) at +1/6 | two orbitals at the same position make a spinful site; the positions enter P |
| `[[onsite]]` × 4 | A↑: Δ + V = 0.7, A↓: −Δ + V = −0.3, B↑: −Δ − V = −0.7, B↓: Δ − V = 0.3 | Δ = 0.5, V = 0.2; the signs follow the moments (up on A, down on B) |
| `[[hopping]]` | intracell −1.3, intercell −0.7, spin conserving | no bond along `a2`: a 1D chain |
| `[charges]` | `sz = [0.5, -0.5, 0.5, -0.5]` | any charge with more than one value is resolved automatically |

## ▶️ Run it

```bash
qkt check tutorials/23_spin_resolved_polarization/input.toml
qkt bands tutorials/23_spin_resolved_polarization/input.toml -o results/tutorial_23
python tutorials/23_spin_resolved_polarization/check.py results/tutorial_23
```

**What `qkt check` tells you** (last lines):

```
fermions   : mu = 0; energies measured from mu (bottom of the bands -2.119)
bands      : -2.11896 to 2.11896 from mu; mu in a gap (insulator)
chern      : +0, +0, +0, +0  (increasing energy)
polarization: +0.0499, +0.0000  (filled bands, units of the charge times a1, a2; mod 1)
  by sz      : -0.5: -0.0611, +0.0000; 0.5: +0.1110, +0.0000  (filled bands per sector {'-0.5': 1, '0.5': 1})
```

μ = 0 is in the gap; the two filled bands (one per spin) have P<sub>↑</sub> = +0.1110 and P<sub>↓</sub> = −0.0611. Their sum is the
charge dipole P<sub>e</sub> = +0.0499 (the `polarization` line), their difference the spin dipole P<sub>s</sub> = 0.1721.
`topology.json` holds the same numbers under `polarization_by_charge`.

**What to look at in `bands.png`:** four bands, symmetric about zero; the gap at μ = 0 is between the two lower and
the two upper bands, and the bottom of the spectrum is −2.119 = −√((Δ+V)² + (v+w)²).

![bands of the AFM Rice–Mele chain](../../docs/images/tutorial_23_bands.png)

## 🐍 The same from Python

```python
from qinetic import QKTGrid, analysis as AN
from qinetic.inputs import config as C

m = C.model_from_config(C.load("tutorials/23_spin_resolved_polarization/input.toml"))
g = QKTGrid(m, N=(120, 1))                       # a chain: k points along a1 only
p = AN.polarization_by_charge(g, "sz")           # filled bands projected on S^z = +1/2 and -1/2
print(p["sectors"])              # {-0.5: -0.06107385959554501, 0.5: 0.1110220876813941}
print(p["total"], p["weighted"]) # 0.04994822808584909 0.08604797363846955
```

`total` is P<sub>e</sub>, `weighted` is Σ<sub>s</sub> s P<sub>s</sub> = P<sub>s</sub>/2 (ħ units). With `per_sector=n` you get the n lowest bands of
each spin instead of the filled ones (lesson 4.22).

## 📏 Convergence and common mistakes

* **Mod 1.** Every polarization is defined modulo 1 (one charge times a<sub>1</sub>). Qinetic returns it in (−½, ½]. Compare
  differences and sums after wrapping them back into this interval.
* **Orbital positions matter.** The Berry phase depends on where you put the orbitals; only the total (Berry phase +
  Σ x<sub>α</sub>n̄<sub>α</sub>) is physical. Putting A and B at the same point changes P.
* **k points.** The discrete Wilson loop converges as (Δk)²: about 10⁻⁵ with the 60 points of `qkt bands`,
  2.5 × 10⁻⁶ with 120.
* **The charge must commute with H.** `polarization_by_charge` refuses a charge that is not diagonal; with spin-orbit
  coupling S<sup>z</sup> is not conserved and P<sub>↑</sub>, P<sub>↓</sub> are not defined.

## 🧪 From the model to a material

The AFM-RM chain is the minimal form of a broader idea: in a collinear antiferromagnet whose two sublattices sit in
inequivalent environments, the exchange field alone (no spin-orbit coupling) separates spin-up and spin-down
charge centres; the chain is the simplest model where this can be computed exactly. To go to a
real compound, replace the four orbitals by Wannier functions of the magnetic ion (lesson 5.1 imports them) and keep
the `[charges] sz` line: the spin-resolved polarization works for any S<sup>z</sup>-conserving Hamiltonian.

## 📊 Comparison with the publication (`check.py`)

The reference is a 2×2 Rice–Mele chain written inside `check.py` (Berry phase in the periodic gauge plus intracell
positions, with no Qinetic code), and the statements of the paper.

| quantity | Qinetic | reference |
|---|---|---|
| P<sub>↑</sub> (Δ + V on A) | 0.11101 | 0.111025 (Rice–Mele, here) |
| P<sub>↓</sub> (V − Δ on A) | −0.0610636 | −0.0610761 |
| V = 0: P<sub>↑</sub> + P<sub>↓</sub> | 0 | 0 (Eq. (4), PT) |
| V = 0: P<sub>↑</sub> − P<sub>↓</sub> | +0.1811 | nonzero |
| spin dipole odd in Δ | −3 × 10⁻¹⁷ | 0 |
| V = 0.2: P<sub>e</sub> | +0.0499 | nonzero (Fig. 2(d, e)) |
| P<sub>e</sub> odd in V | −9.5 × 10⁻⁷ | 0 (Fig. 2(e)) |
| Δ = 1.5, V = 0.8: filled bands (↑, ↓); magnetization | (1, 0); 0.5 | (1, 0); ½ (ΔV > vw) |
| one electron per cell: P<sub>e</sub> = P<sub>↑</sub> | 0.156817 | 0.156819 |

```
P_up   (D + V on A)                                                      0.11101     0.111025  ok   (Rice-Mele, here)
P_down (V - D on A)                                                   -0.0610636   -0.0610761  ok   (Rice-Mele, here)
case 1 (V = 0): charge dipole P_up + P_down                                    0            0  ok   (Eq. (4), PT symmetry)
case 1 (V = 0): spin dipole P_up - P_down                                +0.1811               ok   (nonzero)
one electron per cell: P_e = P_up                                       0.156817     0.156819  ok   (Rice-Mele, here)
```

The 10⁻⁵ differences are the (Δk)² error of the 60-point Wilson loop against the 400-point reference.

## ✍️ Exercises

The answers below come from `qkt check` on modified copies of `input.toml` and from the Python block, run with
N = 120 (the `qkt check` lines use 60 k points).

**1. The pure antiferromagnet.** Set V = 0 (on-site energies 0.5, −0.5, −0.5, 0.5). What happens to P<sub>e</sub> and to
P<sub>↑</sub>, P<sub>↓</sub>?

<details><summary>Solution</summary>

```
polarization: +0.0000, +0.0000
  by sz      : -0.5: -0.0905, +0.0000; 0.5: +0.0905, +0.0000
```

P<sub>↓</sub> = −P<sub>↑</sub> (PT symmetry, Section 4), so the charge dipole vanishes, and the spin dipole is
P<sub>s</sub> = P<sub>↑</sub> − P<sub>↓</sub> = 0.1811, the value in the `check.py` table.
</details>

**2. Reverse the Néel order.** Keep V = 0 and change Δ → −Δ (on-site energies −0.5, 0.5, 0.5, −0.5). Predict P<sub>↑</sub>
and P<sub>↓</sub> before running.

<details><summary>Solution</summary>

```
  by sz      : -0.5: +0.0905, +0.0000; 0.5: -0.0905, +0.0000
```

Both sectors change sign: the spin dipole is odd in Δ, i.e. it follows the Néel vector. Reversing the antiferromagnet
reverses the spin polarization, the magnetoelectric coupling of this multiferroic.
</details>

**3. Is P<sub>e</sub> odd in V?** With the Python block, loop over (Δ, V) = (0.5, 0.2) and (0.5, −0.2).

<details><summary>Solution</summary>

```
D 0.5 V 0.2 {-0.5: -0.06107385959554501, 0.5: 0.1110220876813941} total 0.04994822808584909 weighted 0.08604797363846955
D 0.5 V -0.2 {-0.5: -0.1110220876813941, 0.5: 0.061073859595544934} total -0.049948228085849165 weighted 0.08604797363846951
```

V → −V exchanges the two sectors with a sign (P<sub>↑</sub> ↔ −P<sub>↓</sub>): P<sub>e</sub> changes sign, the spin dipole does not.
The ferroelectric polarization is switched by the staggered potential, the spin dipole by the Néel order.
</details>

**4. One electron per cell.** Take Δ = 1.5, V = 0.8 (on-site energies 2.3, −0.7, −2.3, 0.7) and μ = −2.248. Check the
condition ΔV > vw, then read the filled bands per sector.

<details><summary>Solution</summary>

ΔV = 1.2 > vw = 0.91, so the lower spin-up band lies below the lower spin-down band.

```
bands      : -0.79995 to 5.29595 from mu; mu in a gap (insulator)
polarization: +0.1568, +0.0000
  by sz      : -0.5: +0.0000, +0.0000; 0.5: +0.1568, +0.0000  (filled bands per sector {'-0.5': 0, '0.5': 1})
```

Only spin up is filled: magnetization ½ħ per cell and P<sub>e</sub> = P<sub>↑</sub> = 0.1568 (0.156817 in `check.py`).
</details>

**5. Swap the bonds.** Exchange v and w (intracell 0.7, intercell 1.3), keeping the orbital positions. Does the
polarization just shift by a constant?

<details><summary>Solution</summary>

```
polarization: -0.0901, +0.0000
  by sz      : -0.5: -0.3990, +0.0000; 0.5: +0.3089, +0.0000
```

No. The strong bond now joins neighbouring cells, so the Wannier centres move toward the cell boundary:
|P<sub>↑</sub>| and |P<sub>↓</sub>| grow, and P<sub>e</sub> even changes sign. Because the orbitals sit at ±1/6 and not at ±1/4, swapping
v and w is not a relabelling of the cell, and the result is not the old one shifted by ½ (Section 2 and "Orbital
positions matter" above).
</details>

## 🔗 What comes next

* [Lesson 4.22](../24_2d_multiferroic): the same idea in two dimensions, where inversion quantizes P<sub>↑</sub> and P<sub>↓</sub>.
* [Lesson 2.5](../20_polarization_wilson_loops): Zak phases and Wilson loops in more detail.
* [Lesson 2.6](../22_thouless_pump): move V and Δ around a loop and the polarization changes by an integer: a pump.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_23_bands.png)
<!-- /figures -->
