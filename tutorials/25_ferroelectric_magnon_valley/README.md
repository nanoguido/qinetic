# 25 · Ferroelectric switching of magnon valleys

> **Lesson 4.23** · level 4, interactions and collisions · ⏱ 45 minutes · 🧲 magnons
> **Before:** [lesson 4.22](../24_2d_multiferroic) (a 2D topological multiferroic) · **Next:** [lesson 4.24](../44_parameter_fitting) (fitting model parameters to data)

## 🎯 What you will learn

* how a ferroelectric polarization breaks inversion in a ferromagnet without spin-orbit coupling, and gaps the
  magnon Dirac cones;
* why such a magnet has no thermal Hall effect but a **valley** Hall effect and an **orbital** Hall effect;
* what switching the polarization does to each of them;
* how uniaxial strain turns on a Berry-curvature-dipole (nonlinear) Hall effect, and which symmetry forbids it
  without strain.

**Publication:** Q. Du, J. Lu, X. Wan, Z. Zhang and Z. Jiang, Appl. Phys. Lett. **128**, 152901 (2026), Eq. (2),
Table I (J1 = −30, J21 = −10, J22 = −5 meV), Figs. 3 and 4: monolayer Ti₂F₃.

## 📐 The physics, step by step

*Textbook background:* Berry curvature, valley contrast and the anomalous velocity: D. Xiao, M.-C. Chang and
Q. Niu, Rev. Mod. Phys. **82**, 1959 (2010); the magnon thermal Hall formula: R. Matsumoto and S. Murakami, Phys.
Rev. Lett. **106**, 197202 (2011); the valley Hall effect of a gapped honeycomb: D. Xiao, W. Yao and Q. Niu, Phys.
Rev. Lett. **99**, 236809 (2007); the Berry curvature dipole: I. Sodemann and L. Fu, Phys. Rev. Lett. **115**, 216806
(2015) (lessons 3.1–3.2).

**1. The magnet.** In monolayer Ti₂F₃ the Ti spins form a ferromagnetic honeycomb. The two Ti of a cell sit in
different F cages (tetrahedral Ti<sub>t</sub> and octahedral Ti<sub>o</sub>), so their second-neighbour couplings differ, J21 ≠ J22. The
ferroelectric polarization decides which Ti is which: switching it swaps J21 ↔ J22.

**2. The magnon Hamiltonian.** Linear spin-wave theory gives a 2×2 Bloch Hamiltonian (Du *et al.*, Eq. (2), in
Qinetic's Fourier convention):

$$
H(\mathbf k) = S\begin{pmatrix}-3J_1 + J_{21}f_{\mathbf k} & J_1\gamma_{\mathbf k}\\ J_1\gamma^*_{\mathbf k} & -3J_1 + J_{22}f_{\mathbf k}\end{pmatrix},\qquad
\gamma_{\mathbf k} = \sum_{\boldsymbol\delta}e^{i\mathbf k\cdot\boldsymbol\delta},\qquad
f_{\mathbf k} = \sum_{\boldsymbol\mu}2\cos\mathbf k\cdot\boldsymbol\mu - 6 ,
$$

with δ the three nearest-neighbour and μ the three second-neighbour vectors (J < 0 ferromagnetic). At K,
γ<sub>K</sub> = 0 and f<sub>K</sub> = −9, so the two bands are split by

$$
\Delta_K = 9S\,|J_{21} - J_{22}| = 45\ \text{meV}
$$

("about 45 meV" in the paper). J21 − J22 acts as a sublattice mass, like the staggered potential of hBN.

**3. Valley Hall, no thermal Hall.** The mass has the same sign at K and K′, so the Berry curvature of a band is
opposite in the two valleys and integrates to zero: the Chern numbers vanish and time reversal (combined with the
lattice symmetries) kills the thermal Hall conductivity κ<sub>xy</sub>. Weighting the curvature by the valley, +1 near K and
−1 near K′, gives the valley Hall coefficient (Matsumoto–Murakami form, `analysis.valley_hall`):

$$
\kappa_v = -T\sum_n\int_{\rm BZ}\frac{d^2k}{(2\pi)^2}\,\tau_{\mathbf k}\,c_2(\rho_n)\,\Omega_n(\mathbf k),\qquad \tau_{\mathbf k} = \pm1 \text{ near } K, K' ,
$$

with c₂ the Matsumoto–Murakami weight of the Bose function (Du *et al.*, Eq. (7); Xiao, Yao and Niu 2007 for electrons). Switching the polarization changes the sign of the mass
and reverses κ<sub>v</sub>. The **orbital** Hall effect replaces Ω<sub>n</sub> by Ω<sub>n</sub>L<sub>n</sub>, with L<sub>n</sub> the orbital moment (self-rotation) of the magnon wavepacket (Du *et al.*, Eq. (9)); L<sub>n</sub> is odd in the valley as
well, so Ω<sub>n</sub>L<sub>n</sub> needs no valley weight. Switching flips both Ω<sub>n</sub> and L<sub>n</sub>, so κ<sub>o</sub> keeps its sign.

**4. The nonlinear Hall effect under strain.** The second-order response with one power of τ is the Berry
curvature dipole D<sub>a</sub> = ∫ n ∂<sub>a</sub>Ω. D is a vector, and C₃ forbids any in-plane vector: without strain it vanishes.
Uniaxial strain breaks C₃, and the dipole appears, linear in the strain, odd in tension vs compression and reversed
by ferroelectric switching (Du *et al.*, Fig. 4). The paper does not give how J1 depends on the bond length; here
J(d) = J(d₀/d)³ (`strain_exponent = 3`).

**5. A sign convention.** The paper writes γ<sub>k</sub> = Σ e<sup>−ik·δ</sup>. With the usual Fourier convention
a<sub>r</sub> = N<sup>−1/2</sup> Σ<sub>k</sub> e<sup>ik·r</sup>a<sub>k</sub> (Qinetic's) the A–B element is Σ e<sup>+ik·δ</sup>. The two differ by k → −k, which exchanges
K and K′: in the paper's convention FE-up gives κ<sub>v</sub> < 0 (its Fig. 3(c)); in Qinetic's it gives +0.0597.
`check.py` verifies both.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]` | honeycomb, S = 1, site 0 = Ti<sub>t</sub>, site 1 = Ti<sub>o</sub>, both spins up | energies in meV, k<sub>B</sub> = 1 |
| `[[interaction]]` J1 | −30 meV, shell 1, `strain_exponent = 3.0` | the exponent only matters with `[strain]` |
| `[[interaction]]` J21 | −10 meV, shell 2, `sites = [0]` | a second-neighbour coupling on sublattice 0 only |
| `[[interaction]]` J22 | −5 meV, shell 2, `sites = [1]` | FE-dn: swap the two values |
| `[calculation]` | T = 7.5, 15, 22.5, 30 meV (T/\|J1\| = 0.25 … 1) | — |
| `[bulk]` | N = 120, heat, gradient, orders 1 and 2 | order 2 gives the nonlinear responses (τ⁰, τ¹, τ²) |

For the nonlinear Hall effect add uniaxial strain:

```toml
[strain]
uniaxial = 0.03      # 3 %; compressive: negative
angle = 90           # along y
```

## ▶️ Run it

```bash
qkt check tutorials/25_ferroelectric_magnon_valley/input.toml
qkt run tutorials/25_ferroelectric_magnon_valley/input.toml -o results/tutorial_25     # ~10 s
python tutorials/25_ferroelectric_magnon_valley/check.py results/tutorial_25            # ~30 s
```

**What `qkt check` tells you:**

```
stable     : yes (min eigenvalue of H(k) = -1.421e-14)
note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step
chern      : +0, +0  (increasing energy)
magnons    : gap = 0.107061, top of the band = 189.092 (energy units of the input)
```

No field and no anisotropy: the ferromagnet has a Goldstone mode at Γ, and Qinetic shifts its k grids by half a step.
The Chern numbers vanish, as argued above. (`gap` is the lowest energy on the shifted grid, not the gap at K.)

**What `qkt run` writes:** `bulk.json` with the linear and second-order heat responses. The thermal Hall coefficient is
zero to rounding (`"hall": 5.9e-18` at T = 7.5 meV), and every second-order component is below 3 × 10⁻¹³: C₃ forbids
them.

**What to look at in the figure** (from `check.py`): the valley and orbital Hall coefficients against temperature
for both polarizations (Fig. 3(c, f)), and the strain-induced Berry-dipole Hall coefficient at k<sub>B</sub>T = 0.75|J₁|
(Fig. 4(d)).

![Valley and orbital Hall coefficients against temperature for both ferroelectric polarizations (Fig. 3c, f), and the strain-induced Berry-dipole Hall coefficient at k_BT = 0.75|J₁| (Fig. 4d).](../../docs/images/tutorial_25_valley_switching.png)

## 🐍 The same from Python

```python
from qinetic import QKTGrid, analysis as AN
from qinetic.inputs import config as C

m = C.model_from_config(C.load("tutorials/25_ferroelectric_magnon_valley/input.toml"))
g = QKTGrid(m, N=120, shift=0.37)
K = (2 * m.lattice.b1 + m.lattice.b2) / 3                 # the valley K
print(AN.valley_hall(g, 15.0, K))         # {'valley': 0.05966852809500776, 'total': 2.4310046800700857e-17}
print(AN.valley_hall(g, 15.0, K, orbital=True))   # {'valley': -1.02e-15, 'total': 0.6694154883915515}
```

`valley_hall` returns the valley part (`'valley'`) and the plain total (`'total'`, κ<sub>xy</sub>); with `orbital=True` the
total is the orbital Hall coefficient. The nonlinear response is `engines.responses.second_order(g, T, "heat",
"gradient")`.

## 📏 Convergence and common mistakes

* **Goldstone mode.** Without a gap, the k grid must avoid Γ (`shift`); the Bose function diverges there.
* **Which valley is K?** The label depends on the Fourier convention (Section 5). Compare signs only within one
  convention, or compare |κ<sub>v</sub>| and the switching behaviour.
* **The valley split.** `valley_hall` assigns each k to the nearer of K and K′; the split must not cut through a
  region of large curvature (it does not here: the curvature is concentrated at K and K′).
* **Strain exponent.** The size of the nonlinear Hall effect scales with `strain_exponent`; its sign and symmetry do
  not.

## 🧪 From the model to a material

The numbers are those of the paper's first-principles Table I for Ti₂F₃, so the energies are already in meV. The
valley Hall current is a transverse heat flow of opposite sign from the two valleys, so it gives no net transverse
heat current; it shows up as valley accumulation at the edges (as in lesson 3.8 for the spin Nernst effect) or, once
strain breaks C₃, in a second-order (2ω) Hall signal, detected as in lesson 3.9. Both reverse with the ferroelectric polarization, which
is what makes the system an electrically switchable magnon valley device.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | check |
|---|---|---|
| gap at K | 45 meV | text: "about 45 meV" = 9S\|J21 − J22\| |
| κ<sub>xy</sub> | 2 × 10⁻¹⁷ | 0 (no thermal Hall effect) |
| κ<sub>v</sub> (T/\|J1\| = 0.5), FE-up | 0.0596685 | 0.0596685 (Eq. (2) and the Kubo curvature, written in `check.py`) |
| the same with the paper's e<sup>−ik·δ</sup> | −0.0596685 | −0.0596685 (Fig. 3(c): +P negative) |
| κ<sub>v</sub>, FE-dn | −0.0596685 | −κ<sub>v</sub> (Fig. 3(c)) |
| κ<sub>o</sub> (FE-up, FE-dn) | +0.669415, 0.669415 | nonzero, unchanged by switching (Fig. 3(f)) |
| κ⁽¹⁾<sub>y;xx</sub> without strain (`qkt run`) | 6 × 10⁻¹⁶ | 0 (C₃) |
| 3 % strain along y: κ⁽¹⁾<sub>y;xx</sub> (FE-up, FE-dn) | −0.4819, +0.481916 | nonzero, reversed by switching (Fig. 4(c)) |
| compressive vs tensile | +0.4499 vs −0.4819 | opposite signs (Fig. 4(d)) |
| χ(3 %)/χ(1.5 %) | 2.02935 | 2, linear in the strain (Fig. 4(d)) |

```
gap at K (meV)                                                  45           45  ok   (text: about 45 meV = 9 S |J21 - J22|)
kappa_xy (time reversal)                                 2.431e-17            0  ok   (no thermal Hall effect)
valley Hall kappa_v, FE-up, T/J1 = 0.5                   0.0596685    0.0596685  ok   (Eq. (2) and Kubo curvature, here)
  the same with the paper's exp(-ik.delta) (K <-> K')   -0.0596685   -0.0596685  ok   (Fig. 3(c): +P negative)
orbital Hall unchanged by switching                       0.669415     0.669415  ok   (Fig. 3(f))
3% strain along y: kappa^(1)_{y;xx}                        -0.4819               ok   (Fig. 4(c): nonzero)
linear in the strain: chi(3%) / chi(1.5%)                  2.02935            2  ok   (Fig. 4(d))
```

## ✍️ Exercises

The answers come from `qkt check` on modified inputs and from the Python block (N = 120, T in meV).

**1. The gap at K by hand.** Use γ<sub>K</sub> = 0 and f<sub>K</sub> = −9 to get the two magnon energies at K. Check them with
`FT.magnon_frequencies(m, [K, -K])` (from `qinetic.analysis.fitting`).

<details><summary>Solution</summary>

S(−3J₁ + J₂₁f<sub>K</sub>) = 90 + 90 = 180 meV (Ti<sub>t</sub>) and 90 + 45 = 135 meV (Ti<sub>o</sub>):

```
J22 -5.0 bands at K and K' [[135. 180.]
 [135. 180.]] gap at K 45.0 9S|J21-J22| 45.0
```

K and K′ have the same energies (time reversal); only the Berry curvature tells them apart.
</details>

**2. Shrink the mass.** Set J22 = −8 meV (gap 18 meV). How does κ<sub>v</sub> at T = 15 meV change?

<details><summary>Solution</summary>

```
J22 -8.0 bands at K and K' [[162. 180.]
 ...] gap at K 18.0 9S|J21-J22| 18.0
J22 -8.0 kappa_v(T=15) 0.018651200729258726
```

κ<sub>v</sub> drops from 0.0597 to 0.0187. The valley Chern number of each band stays ±½ whatever the mass, but the
lower band at K moves up from 135 to 162 meV, so fewer thermal magnons carry its curvature.
</details>

**3. No mass, no valley Hall.** Set J22 = J21 = −10 meV (no ferroelectric distortion). What do `qkt check` and κ<sub>v</sub> say?

<details><summary>Solution</summary>

```
chern      : +0, +1  (increasing energy)
J22 -10.0 bands at K and K' [[180. 180.]
J22 -10.0 kappa_v(T=15) -8.995013043385296e-18
```

The Dirac cones close (gap 0) and κ<sub>v</sub> vanishes. The "+1" Chern number is meaningless: the bands touch at K, which
the shifted grid just misses. Always check the gap before trusting Chern numbers.
</details>

**4. Switch the polarization.** Swap J21 ↔ J22 (FE-dn) and compute κ<sub>v</sub> and κ<sub>o</sub> at T = 15 meV.

<details><summary>Solution</summary>

```
FE-dn: valley {'valley': np.float64(-0.059668528095007535), 'total': np.float64(1.9144161855551925e-16)} orbital {'valley': np.float64(-6.660952823392035e-15), 'total': np.float64(0.6694154883915419)}
```

κ<sub>v</sub> → −κ<sub>v</sub>, κ<sub>o</sub> unchanged, κ<sub>xy</sub> = 0 in both: Fig. 3(c, f) of Du *et al.*
</details>

**5. Temperature dependence.** Loop over T = 7.5 … 30 meV. Which grows faster, κ<sub>v</sub> or κ<sub>o</sub>?

<details><summary>Solution</summary>

```
T 7.5 kappa_v 0.0015216009303116837 kappa_o 0.001648710388340712
T 15.0 kappa_v 0.05966852809500776 kappa_o 0.6694154883915515
T 22.5 kappa_v 0.41456184177523653 kappa_o 6.673483308722474
T 30.0 kappa_v 1.0822546478419008 kappa_o 19.222968289067403
```

Both are thermally activated: the valley magnons sit at 135–180 meV, far above T. From 7.5 to 30 meV κ<sub>v</sub> grows
by a factor 711 and κ<sub>o</sub> by 11 700: the orbital Hall coefficient is the larger and faster-growing signal.
</details>

## 🔗 What comes next

* [Lesson 4.24](../44_parameter_fitting): fit J's like these to measured dispersions.
* [Lesson 3.1](../05_second_order): the second-order responses and their symmetry analysis in detail.
* [Lesson 2.8](../35_hbn_chiral_phonons): the same valley physics for phonons of hBN.
