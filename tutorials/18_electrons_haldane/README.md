# 18 · Electrons: the quantum Hall effect without a field

> **Lesson 1.5** · level 1, first steps · ⏱ 30 minutes · ⚡ electrons
> **Before:** [lesson 1.4](../02_thermal_hall) (thermal Hall effect) · **Next:** [lesson 1.6](../11_neutron_scattering) (neutron scattering)

## 🎯 What you will learn

* to write a tight-binding model of electrons (`hamiltonian = "quadratic"`, `statistics = "fermi"`) with the same
  input format as a magnet;
* why a complex hopping that breaks time reversal gives a Chern insulator (the Haldane model);
* that the Hall conductivity of a filled Chern band is quantized, σ<sub>xy</sub> = C e²/h (TKNN);
* that the electronic thermal Hall conductivity follows the Wiedemann–Franz law, and when it stops doing so.

**Publications:** F. D. M. Haldane, Phys. Rev. Lett. **61**, 2015 (1988); D. J. Thouless, M. Kohmoto, M. P.
Nightingale and M. den Nijs, Phys. Rev. Lett. **49**, 405 (1982).

## 📐 The physics, step by step

Textbook background: Bloch electrons and their semiclassical dynamics in Ashcroft & Mermin, *Solid State Physics*
(1976), Chs. 8, 12 and 13; Berry curvature and Chern numbers in Xiao, Chang and Niu, Rev. Mod. Phys. **82**, 1959
(2010).

**1. The Haldane model.** Spinless electrons on the honeycomb lattice: nearest-neighbour hopping t<sub>1</sub>, a
staggered potential ±M on the two sublattices, and a next-nearest-neighbour hopping t<sub>2</sub>e<sup>±iφ</sup>
whose phase has opposite signs on A and B (Haldane 1988). In the basis (c<sub>**k**A</sub>, c<sub>**k**B</sub>),
with φ = π/2 as here,

$$
H(\mathbf k) = \begin{pmatrix} d_z(\mathbf k) & -t_1\sum_{\boldsymbol\delta}e^{i\mathbf k\cdot\boldsymbol\delta}\\ \text{c.c.} & -d_z(\mathbf k)\end{pmatrix},
\qquad d_z(\mathbf k) = M - 2t_2\sum_{j=1}^{3}\sin(\mathbf k\cdot\mathbf b_j),
$$

with **δ** the three A→B bonds and **b**<sub>j</sub> the three A→A bonds that carry +it<sub>2</sub> (this is the
matrix written out in `check.py`). The net flux through each hexagon is zero, but the phase breaks time reversal.

**2. Two Dirac masses.** The off-diagonal term vanishes at K and K′, where
d<sub>z</sub> = M ∓ 3√3 t<sub>2</sub>. The gaps are 2|M − 3√3 t<sub>2</sub>| and 2|M + 3√3 t<sub>2</sub>|. If
|M| < 3√3 t<sub>2</sub> the two masses have opposite signs and the filled band has |C| = 1; if |M| > 3√3 t<sub>2</sub>
they have the same sign and C = 0 (Haldane's phase diagram). Here M = 0.2 and
3√3 t<sub>2</sub> = 0.52: a Chern insulator.

**3. Quantized Hall conductivity** (TKNN 1982). With the chemical potential in the gap, the Kubo formula for
σ<sub>xy</sub> is the Berry curvature of the filled bands integrated over the zone. With Qinetic's conventions
(**ṙ** = **v** − **k̇** × **Ω**, **k̇** = q**E**, **Ω** = ∇ × **A**, **A** = i⟨u|∇u⟩):

$$
\sigma_{xy} = -\frac{e^2}{\hbar}\int_{\rm BZ}\frac{d^2k}{(2\pi)^2}\sum_n f_n\,\Omega_n = -\frac{e^2}{h}\,C_{\rm filled}.
$$

**4. Wiedemann–Franz.** The same electrons carry heat. At low T the Sommerfeld expansion gives
κ = (π²/3)(k<sub>B</sub>/e)² T σ for any elastic transport (Ashcroft & Mermin, Ch. 13). For the anomalous
(Berry-curvature) Hall response it holds too, once the magnetization current is removed (Qin, Niu and Shi, Phys.
Rev. Lett. **107**, 236601 (2011)):

$$
\kappa_{xy} = \frac{\pi^2}{3}\frac{k_B^2}{e^2}\,T\,\sigma_{xy}\qquad (k_BT \ll \text{gap}).
$$

In an insulator the local heat current vanishes; all of κ<sub>xy</sub> comes from the magnetization correction of
lesson 1.4.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `hamiltonian = "quadratic"`, `statistics = "fermi"`, `mu = 0.0` | energies are measured from μ |
| `[lattice]` | `type = "honeycomb"` | no `spins`: this is not a spin model |
| `[[onsite]]` ×2 | `eps = ±0.2` on sites 0 and 1: the mass M | |
| `[[hopping]]` nearest neighbours | `bonds = [[i, j, n1, n2, amplitude], ...]`: from site i in cell 0 to site j in cell n1·**a**<sub>1</sub> + n2·**a**<sub>2</sub> | t<sub>1</sub> = 1 enters as −1 (H = Σ t c†c); each bond once, the Hermitian conjugate is added |
| `[[hopping]]` next-nearest neighbours | `[i, j, n1, n2, re, im]`: +0.1i on A–A, −0.1i on B–B | the sign of the imaginary part fixes the sign of C |
| `[charges]` | `charge = [1, 1]`: charge per site, in units of e | makes `"charge"` an observable and `"electric"` a drive |
| `[calculation]` | `temperatures = [0.01, 0.02]`, units of t<sub>1</sub> | k<sub>B</sub>T must be far below the gap |
| `[bulk]` | `N = 120`; `observables = ["charge", "heat"]`; `drives = ["electric", "gradient"]` | j = σ**E** and j<sup>Q</sup> = −κ∇T |

## ▶️ Run it

```bash
qkt check tutorials/18_electrons_haldane/input.toml        # bands, mu in the gap, Chern numbers
qkt run   tutorials/18_electrons_haldane/input.toml -o results/tutorial_18
python tutorials/18_electrons_haldane/check.py results/tutorial_18
```

**What `qkt check` tells you:**

```
species    : fermi, number conserving, charges ['charge']
fermions   : mu = 0; energies measured from mu (bottom of the bands -3.007)
bands      : -3.00666 to 3.00666 from mu; mu in a gap (insulator)
chern      : -1, +1  (increasing energy)
polarization: undefined (Chern), undefined (Chern)  (filled bands, units of the charge times a1, a2; mod 1)
```

fermions, μ in a gap, the filled band has C = −1. The polarization of a Chern band is not defined (lesson 2.5).

**What to look at.** In `bulk.json`, `linear_charge_electric.hall` is σ<sub>xy</sub> per cell (e = ħ = 1): divide
by the cell area 3√3/2 and multiply by 2π to get units of e²/h. Here that gives 0.999983.
`linear_heat_gradient.hall_local` is −5.75 × 10<sup>−34</sup>: zero, as it must be in an insulator. In `bands.png`
the two bands are ±0.7196 at K, but the path Γ–M–K–Γ passes through only one of the two valleys. The smaller gap is
at K′, 2(3√3 t<sub>2</sub> − M) = 0.64 (exercise 5).

![bands of the Haldane model](../../docs/images/tutorial_18_bands.png)

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_18_bands.png)

**`bulk_charge.png`**: bulk charge

![bulk charge](../../docs/images/tutorial_18_bulk_charge.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_18_bulk_heat.png)
<!-- /figures -->

## 🐍 The same from Python

```python
import numpy as np
from qinetic import QKTGrid, responses, analysis
from qinetic.inputs import config

cfg = config.load("tutorials/18_electrons_haldane/input.toml")
g = QKTGrid(config.model_from_config(cfg), N=120)
print(np.round(analysis.chern_numbers(g), 4))                  # [-1.  1.]
T = 0.01
s = responses.linear(g, T, "charge", "electric")
k = responses.linear(g, T, "heat", "gradient")
print(s["hall"] / g.cell_area * 2 * np.pi)                     # 0.99998   sigma_xy in e^2/h
print(k["hall"] / (T * s["hall"]))                             # 3.28992   (pi^2/3 = 3.28987)
```

## 📏 Convergence and common mistakes

* **T against the gap.** Quantization and Wiedemann–Franz need k<sub>B</sub>T ≪ gap (0.64 here). At T = 0.2
  σ<sub>xy</sub> is already 0.923 (exercise 4).
* **k grid.** σ<sub>xy</sub> = 0.999983 at N = 120; the Berry curvature is concentrated near the valley with the
  smaller gap. Close to a phase boundary (|M| → 3√3 t<sub>2</sub>) that gap is small and N must grow.
* **Sign of σ<sub>xy</sub>.** The sign depends on the conventions for **Ω** and the charge; `check.py` computes C
  from its own 2×2 Hamiltonian. The sign of `charge` does not enter σ (it appears squared).
* **Hopping sign.** `[[hopping]]` amplitudes enter H as written: a hopping "t<sub>1</sub> = 1" in the paper is
  `-1.0` here.

## 🧪 From the model to a material

The energy unit is t<sub>1</sub>; for electrons it is of the order of eV, and e²/h = 38.7 μS. The Haldane model was
realized with ultracold fermions in a shaken optical lattice (G. Jotzu *et al.*, Nature **515**, 237 (2014)). In
solids, the quantum anomalous Hall effect, a Chern insulator without a Landau level, was observed in magnetically
doped (Bi,Sb)₂Te₃ films (C.-Z. Chang *et al.*, Science **340**, 167 (2013)); their band structure is not the
Haldane model, but σ<sub>xy</sub> = C e²/h is the same statement.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| C of the filled band | −1 | −1 (Kubo formula, computed in `check.py`) |
| σ_xy / (e²/h) | 0.99998 | 1 |
| κ_xy / (T σ_xy) | 3.28992 | π²/3 = 3.28987 |

## ✍️ Exercises

1. **A metal.** Set `mu = -1.5`. Is σ<sub>xy</sub> still quantized? Does Wiedemann–Franz still hold?
   <details><summary>Solution</summary><code>qkt check</code>: <code>mu crosses a band (metal)</code>.
   σ<sub>xy</sub> = 0.042070 e²/h at T = 0.01: not quantized, only the occupied part of the lower band counts.
   The longitudinal Lorenz ratio κ<sub>xx</sub>/(Tσ<sub>xx</sub>) is 3.2458 at T = 0.01 and 3.2802 at T = 0.02,
   close to π²/3 = 3.2899; the Hall ratio is 3.3079.</details>
2. **A trivial insulator.** Set the staggered potential to `eps = ±0.6` (above 3√3 t<sub>2</sub> = 0.52).
   <details><summary>Solution</summary><code>chern : +0, +0</code>, still an insulator, and now a polarization is defined (<code>+0.3333, +0.3333</code>, lesson 2.5). σ<sub>xy</sub> = 0.002475 e²/h at T = 0.01 on the 120 × 120 grid and 0.000228 on 240 × 240: zero up to the resolution of the small gap, 2(0.6 − 3√3 t<sub>2</sub>) = 0.16 at K′. Passing through |M| = 3√3 t<sub>2</sub> closed that gap and changed C.</details>
3. **Reverse the flux.** Change the sign of every imaginary part of the second-neighbour hoppings.
   <details><summary>Solution</summary><code>chern : +1, -1</code> and σ<sub>xy</sub> = −0.999983 e²/h; the Lorenz
   ratio is unchanged, 3.289924. Reversing the flux is time reversal of the hopping: it flips the Chern
   number.</details>
4. **Heat it up.** Set `temperatures = [0.05, 0.1, 0.2]`. When do quantization and Wiedemann–Franz fail?
   <details><summary>Solution</summary>σ<sub>xy</sub> = 0.999749, 0.990325, 0.923093 e²/h and
   κ<sub>xy</sub>/(Tσ<sub>xy</sub>) = 3.2745, 3.0607, 2.3635. Both degrade once k<sub>B</sub>T is a sizeable
   fraction of the 0.64 gap: electrons are excited into the upper band (C = +1), and the Sommerfeld expansion
   behind Wiedemann–Franz no longer applies.</details>
5. **The other valley.** Diagonalize the model at K and K′ from Python (`m["H"](k[None, :])[0]`, lesson 1.3) and
   compare with the gaps of step 2.
   <details><summary>Solution</summary>At K = (2.418399, 0): ±0.719615, gap 1.439230 = 2(M + 3√3 t<sub>2</sub>). At K′ = −K: ±0.319615, gap 0.639230 = 2(3√3 t<sub>2</sub> − M). The band path of <code>qkt bands</code> only shows the first one; the insulating gap is the second.</details>

## 🔗 What comes next

* [Lesson 1.6](../11_neutron_scattering): back to magnons, and to what neutrons see.
* [Lesson 2.5](../20_polarization_wilson_loops): the topology of time-reversal-symmetric insulators: Zak phases and
  Wilson loops.
* [Lesson 2.10](../27_landauer_edge_transport): the chiral edge channel of this Chern insulator, in a Landauer
  calculation.
