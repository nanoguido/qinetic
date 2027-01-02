# 32 · Hall bars: multi-terminal Landauer–Büttiker transport

> **Lesson 2.11** · level 2, linear response and topology · ⏱ 45 minutes · ⚡ electrons
> **Before:** [lesson 2.10](../27_landauer_edge_transport) (Landauer transport) · **Next:** [lesson 3.1](../05_second_order) (second-order responses)

## 🎯 What you will learn

* to measure R<sub>xx</sub> and R<sub>xy</sub> the way an experiment does: a finite bar with six contacts, current
  through two, voltages on the others;
* the Büttiker equations, which turn a transmission matrix into four-terminal resistances;
* why a Chern insulator gives R<sub>xx</sub> = 0 and R<sub>xy</sub> = −h/(Ce²), even with disorder;
* the reciprocity T<sub>pq</sub>(B) = T<sub>qp</sub>(−B), and the thermal Hall bar.

**Publications:** M. Büttiker, Phys. Rev. Lett. **57**, 1761 (1986) and Phys. Rev. B **38**, 9375 (1988);
X.-L. Qi, Y.-S. Wu and S.-C. Zhang, Phys. Rev. B **74**, 085308 (2006) (the QWZ model); D. R. Hofstadter, Phys. Rev.
B **14**, 2239 (1976); D. J. Thouless, M. Kohmoto, M. P. Nightingale and M. den Nijs, Phys. Rev. Lett. **49**, 405
(1982); C. L. Kane and M. P. A. Fisher, Phys. Rev. B **55**, 15832 (1997).

## 📐 The physics, step by step

Textbook background: S. Datta, *Electronic Transport in Mesoscopic Systems* (Cambridge University Press, 1995),
Ch. 2 (multi-terminal conductance) and Ch. 4 (quantum Hall effect); the QWZ model in J. K. Asbóth, L. Oroszlány and
A. Pályi, *A Short Course on Topological Insulators*, Lecture Notes in Physics **919** (Springer, 2016), Ch. 6.

**1. The model** (Qi, Wu and Zhang 2006; Asbóth et al., Ch. 6):

$$
H(\mathbf k) = \sin k_x\,\sigma_x + \sin k_y\,\sigma_y + (m + \cos k_x + \cos k_y)\,\sigma_z ,
$$

topological for 0 < |m| < 2; here m = −1, the filled band has C = +1 and the bulk gap is |E| < 1.

**2. The device.** A bar of Nx × Ny cells is cut from the Bloch table; semi-infinite leads of the same material are
attached on its edges (left, right, two on the bottom, two on the top). With the self-energies of all leads, the
transmission from lead q into lead p is T<sub>pq</sub>(E) = Tr[Γ<sub>p</sub>GΓ<sub>q</sub>G†], as in lesson 2.10.

**3. Büttiker equations** (Büttiker 1986; Datta, Ch. 2):

$$
I_p = \frac{e^2}{h}\sum_q\left(T_{qp}V_p - T_{pq}V_q\right).
$$

Fix the current between a source and a drain, let the voltage probes float (I = 0), and solve for the voltages:
every four-terminal resistance R<sub>mn,kl</sub> follows.

**4. Chiral edges** (Büttiker 1988). In the gap each edge carries |C| chiral channels: T is a cyclic permutation,
T<sub>p,p+1</sub> = |C|. Then R<sub>xx</sub> = 0 and R<sub>xy</sub> = −h/(Ce²) exactly, and disorder cannot change
it (nothing runs backwards on an edge).

**5. Hofstadter plateaus.** A square lattice with flux 1/5 per plaquette splits into five bands (Hofstadter 1976). In
gap r, the Hall conductance is t<sub>r</sub>e²/h with r = 5s<sub>r</sub> + t<sub>r</sub> (the TKNN Diophantine
equation, Thouless et al. 1982): plateaus R<sub>xy</sub> = −1/t<sub>r</sub>.

**6. Reciprocity and heat.** Time reversal (B → −B, or H → H*) gives T<sub>pq</sub>(B) = T<sub>qp</sub>(−B) and
R<sub>mn,kl</sub>(B) = R<sub>kl,mn</sub>(−B) (Büttiker 1986), with or without disorder. The same T gives the thermal
Hall bar: each channel carries κ₀ = π²k<sub>B</sub>²T/3h (Kane and Fisher 1997).

**Sign.** With the current along +x, R<sub>xy</sub> = (V<sub>B1</sub> − V<sub>T1</sub>)/I = E<sub>y</sub>/j<sub>x</sub>
= ρ<sub>yx</sub> = 1/σ<sub>xy</sub>. Qinetic's σ<sub>xy</sub> = −(e²/h)C<sub>filled</sub> (lesson 1.5), so
R<sub>xy</sub> = −h/(Ce²). For C > 0 the edge channels run clockwise.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | fermions, `mu = 0.2` | in the bulk gap; energies are measured from μ |
| `[lattice]` | square, two orbitals on every site | `sites = [[0, 0], [0, 0]]` |
| `[[onsite]]` | ±m: m σ<sub>z</sub> with m = −1 | |
| `[[hopping]]` | t<sub>x</sub> = (σ<sub>z</sub> − iσ<sub>x</sub>)/2, t<sub>y</sub> = (σ<sub>z</sub> − iσ<sub>y</sub>)/2 | `[i, j, n1, n2, re, im]` |
| `[charges]` | `charge = [1, 1]` | its sign does not enter R |

The Hall bar itself is built in Python (next sections).

## ▶️ Run it

```bash
qkt check tutorials/32_hall_bar_multiterminal/input.toml
qkt bands tutorials/32_hall_bar_multiterminal/input.toml -o results/tutorial_32
python tutorials/32_hall_bar_multiterminal/check.py results/tutorial_32     # about 20 s
```

**What `qkt check` tells you:**

```
bands      : -3.2 to 2.8 from mu; mu in a gap (insulator)
chern      : +1, -1  (increasing energy)
polarization: undefined (Chern), undefined (Chern)  (filled bands, units of the charge times a1, a2; mod 1)
```

The filled band has C = +1; at Γ the bands are at −1.2 and 0.8 from μ (−1 and +1), the gap is 2.

**What to look at.** `check.py` runs the QWZ bar, with and without disorder, the Hofstadter bar, a square-lattice
metal and the Haldane model, and draws the figure below.

![Left: six-terminal transmission of the QWZ Hall bar in the gap, one chiral channel from lead p to p+1. Right: Hofstadter Hall bar at flux 1/5, R_xy on the TKNN plateaus and R_xx = 0 in every gap.](../../docs/images/tutorial_32_hall_bar.png)

Left: six-terminal transmission of the QWZ Hall bar in the gap, one chiral channel from lead p to p+1. Right: Hofstadter Hall bar at flux 1/5, R_xy on the TKNN plateaus and R_xx = 0 in every gap.

## 🐍 The same from Python

```python
import numpy as np
from qinetic.inputs import config
from qinetic.geometries import multiterminal as MT

model = config.model_from_config(config.load("tutorials/32_hall_bar_multiterminal/input.toml"))
leads = MT.hall_bar_leads(30, 12, width=8)          # L, B1, B2, R, T2, T1 (counterclockwise)
bar = MT.MultiTerminal(model, 30, 12, leads, disorder=0.0)
res = bar.transmission([0.0])                       # T[i, p, q]: from lead q into lead p; N[i, p]: channels
print(np.round(res["T"][0], 4))
print(MT.hall_bar_resistances(res["T"][0]))         # Rxx 4.6e-10, Rxy -1.0000001, R2t 1.0000001, Rnl -7.2e-09
```

The transmission matrix (rows p, columns q, in the order L, B1, B2, R, T2, T1):

```
[[-0.  1.  0.  0.  0.  0.]
 [ 0.  0.  1.  0.  0.  0.]
 [ 0.  0.  0.  1.  0.  0.]
 [ 0.  0.  0. -0.  1.  0.]
 [ 0.  0.  0.  0.  0.  1.]
 [ 1.  0.  0.  0.  0.  0.]]
```

a cyclic permutation: from B1 into L, from B2 into B1, …, from L into T1: the channel runs clockwise. Any other
resistance: `MT.resistance(MT.conductance_matrix(T), source, drain, plus, minus)`. A lead is
`dict(edge="left"|"right"|"bottom"|"top", start=..., width=...)`; side leads are ribbons along **a**<sub>2</sub>, so
any lattice works (for a sheared cell the device is a parallelogram).

## 📏 Convergence and common mistakes

* **Finite size.** Narrow leads or a narrow bar hybridize opposite edges; the leakage falls as e<sup>−w/ξ</sup>. The
  second Landau gap of the Hofstadter bar needs a bar 28 sites wide.
* **Side leads** must stay one hopping range away from the corners and from each other.
* **Channel thresholds.** Do not put E exactly at a band edge of a lead: the surface Green function is singular
  there. The code warns when N<sub>p</sub> is not an integer.
* **Broadening.** The resistances carry an error of order η (default 10<sup>−8</sup>; `check.py` uses
  10<sup>−10</sup>).

## 🧪 From the model to a material

The quantized anomalous Hall effect, R<sub>xy</sub> = h/e² with R<sub>xx</sub> → 0 and no external field, was
measured in Hall bars of Cr-doped (Bi,Sb)₂Te₃ films (C.-Z. Chang *et al.*, Science **340**, 167 (2013)), the
experiment this lesson mimics. For a real sample, replace the QWZ table by a Wannier model (lesson 5.1) and the bar
size by the device's.

## 📊 Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| sum rules Σ_q T_pq = Σ_q T_qp = N_p | 3 × 10⁻⁹ | 0 (unitarity) |
| QWZ: channels per lead | 1 | \|C\| = 1 |
| QWZ: max \|T − chiral permutation\| | 4 × 10⁻⁶ | 0 |
| QWZ: R_xx, R_xy, R_2t (h/e²) | 5 × 10⁻¹⁰, −1, 1 | 0, −1/C, 1/\|C\| |
| QWZ: all 4-terminal R vs ideal chiral edges | 1.3 × 10⁻⁶ | 0 (Büttiker 1988) |
| QWZ, W = 2, 3 samples: R_xx, R_xy + 1 | 1.4 × 10⁻⁷, 1.3 × 10⁻⁹ | 0, 0 |
| QWZ, H → H*: R_xy | +1 | +1 |
| metal, disorder: T_pq(H) − T_qp(H*) | 1.2 × 10⁻¹² | 0 (Onsager–Büttiker) |
| thermal R_xy (1/κ₀), K/κ₀ − G | −1, 1.1 × 10⁻⁶ | −1/C, 0 |
| Hofstadter 1/5, gaps 1–4: R_xy | −1, −1/2, +1/2, +1 | −1/t_r, t_r = 1, 2, −2, −1 |
| Hofstadter: R_xx (all gaps) | ≤ 6 × 10⁻⁷ | 0 |
| Hofstadter, flux reversed: R_xy | +1, +1/2, −1/2, −1 | +1/t_r |
| square metal, B = 0: R_xy; T − Tᵀ with W = 2 | 2 × 10⁻¹⁴; 3 × 10⁻¹¹ | 0; 0 |
| Haldane (honeycomb, C = −1): R_xy, R_xx | 1, 8 × 10⁻⁷ | +1, 0 |

## ✍️ Exercises

1. **Disorder.** Build the bar with `disorder=2.0` and seeds 0, 1, 2.
   <details><summary>Solution</summary>Still one channel per lead, R<sub>xy</sub> = −1.0000001 and
   R<sub>xx</sub> at most 1.4 × 10<sup>−7</sup> (4.7 × 10<sup>−8</sup> for seed 0): the chiral channels cannot
   backscatter.</details>
2. **Reverse the field.** Build it with `conjugate=True` (H → H*).
   <details><summary>Solution</summary>R<sub>xy</sub> = +1.0000001. R<sub>xx</sub> and the nonlocal R<sub>nl</sub>
   exchange their values (−7.2 × 10<sup>−9</sup> and 4.6 × 10<sup>−10</sup>): reciprocity swaps current and voltage
   contacts.</details>
3. **Narrow leads.** Use `MT.hall_bar_leads(30, 12, width=4)`.
   <details><summary>Solution</summary>R<sub>xx</sub> = 2.0 × 10<sup>−9</sup>, R<sub>xy</sub> = −1.0000002: still
   quantized, with slightly larger deviations than for width 8.</details>
4. **A metal.** Set `cfg["model"]["mu"] = 2.5` (above the gap) and rebuild.
   <details><summary>Solution</summary>R<sub>xx</sub> = 0.0939, R<sub>xy</sub> = −0.0041, R<sub>2t</sub> = 0.325,
   R<sub>nl</sub> = 0.192: no quantization, a finite longitudinal resistance, and a nonlocal signal from bulk
   states.</details>

## 🔗 What comes next

* [Lesson 3.1](../05_second_order): responses of second order in the drive, and their symmetry analysis.
* [Lesson 4.16](../28_kitaev_chain_majoranas): conductance of Majorana modes.
* [Lesson 3.15](../58_phonon_transport_experiments): a virtual thermal Hall bar for phonons.
