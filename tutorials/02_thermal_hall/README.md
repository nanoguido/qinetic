# 02 · Thermal Hall effect

> **Lesson 1.4** · level 1, first steps · ⏱ 30 minutes · 🧲 magnons
> **Before:** [lesson 1.3](../17_python_api) (the Python API) · **Next:** [lesson 1.5](../18_electrons_haldane) (electrons: the Haldane model)

## 🎯 What you will learn

* why neutral magnons show a Hall effect: the Berry curvature bends their wave packets;
* why the measured κ<sub>xy</sub> is not the local heat current, and how the magnetization current fixes it;
* to run a temperature sweep with `qkt run` and read `bulk.json` and the CSV table;
* to convert κ<sub>xy</sub> from code units to a per-area value, and to write temperatures in kelvin.

**Publication:** S. A. Owerre, J. Appl. Phys. **120**, 043903 (2016), Eq. (12), with the Fig. 2 parameters of
lesson 1.1.

## 📐 The physics, step by step

Textbook background: Berry phases and the semiclassical dynamics of wave packets in D. Xiao, M.-C. Chang and
Q. Niu, Rev. Mod. Phys. **82**, 1959 (2010).

**1. A magnon wave packet has an anomalous velocity.** A wave packet of band n centred at **k** moves with
(Xiao, Chang and Niu, Sec. I)

$$
\dot{\mathbf r} = \frac{\partial\varepsilon_n}{\hbar\,\partial\mathbf k} - \dot{\mathbf k}\times\boldsymbol\Omega_n(\mathbf k) .
$$

A magnon has no charge, so there is no Lorentz force. But near an edge or in a slowly varying potential
**k̇** ≠ 0, and the second term pushes it sideways. The Berry curvature Ω<sub>n</sub> is the one of lesson 1.1.
The first magnon Hall theory is H. Katsura, N. Nagaosa and P. A. Lee, Phys. Rev. Lett. **104**, 066403 (2010); the
first observation is Y. Onose *et al.*, Science **329**, 297 (2010), in the pyrochlore ferromagnet Lu₂V₂O₇.

**2. A temperature gradient is not a force.** ∇T does not enter the Hamiltonian. Luttinger's trick (J. M.
Luttinger, Phys. Rev. **135**, A1505 (1964)) replaces it by a fictitious gravitational potential that does. The
Kubo (local) current then contains a circulating part, the curl of an energy magnetization **M**<sub>E</sub>,
which flows in equilibrium and is not transport. The measurable coefficient is the local one minus
this circulating part, a correction set by **M**<sub>E</sub> and its temperature derivative (T. Qin, Q. Niu and
J. Shi, Phys. Rev. Lett. **107**, 236601 (2011)), as worked out for electrons by D. Xiao, Y. Yao, Z. Fang and Q. Niu, Phys. Rev. Lett. **97**, 026603 (2006) and for
magnons by R. Matsumoto and S. Murakami, Phys. Rev. Lett. **106**, 197202 (2011) and Phys. Rev. B **84**, 184406
(2011). `bulk.json` keeps both numbers (`hall` and
`hall_local`).

**3. The result** (Matsumoto and Murakami; Owerre, Eq. (12)):

$$
\kappa_{xy} = -\frac{k_B^2T}{\hbar}\sum_n\int_{\rm BZ}\frac{d^2k}{(2\pi)^2}\,c_2\big(\rho_n\big)\,\Omega_n(\mathbf k),
\qquad c_2(x) = (1+x)\ln^2\frac{1+x}{x} - \ln^2 x - 2\,\mathrm{Li}_2(-x),
$$

with ρ<sub>n</sub> = 1/(e<sup>ε<sub>n**k**</sub>/k<sub>B</sub>T</sup> − 1). It is intrinsic: no scattering time
appears. c<sub>2</sub> is largest for the lowest energies, so κ<sub>xy</sub> is dominated by the Berry curvature of
the thermally populated bottom of the spectrum.

**4. Limits.** At high T, κ<sub>xy</sub> saturates at a T-independent value, proportional to
Σ<sub>n</sub>∫ε<sub>n</sub>Ω<sub>n</sub> d²k (Owerre, Eq. (13)). At low T only magnons near Γ are excited; κ<sub>xy</sub> vanishes as a power of T
(exercise 4).

**5. Sign.** Here the lower band has C = −1 (lesson 1.1) and κ<sub>xy</sub> > 0: κ<sub>xy</sub>·C<sub>lower</sub> < 0,
as in the paper (which has C<sub>−</sub> = +1 and κ<sub>xy</sub> < 0).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]`, `[[interaction]]`, `[field]` | the honeycomb ferromagnet of lesson 1.1 | ferromagnetic J < 0 |
| `[calculation]` | `temperatures = [0.2, 0.5, 1.0, 2.0, 5.0]` | in units of J (k<sub>B</sub> = 1) unless `[units]` is given |
| `[bulk]` `N = 90` | the k grid, 90 × 90 | check convergence (exercise 5) |
| `[bulk]` `observables = ["heat"]`, `drives = ["gradient"]` | heat current driven by ∇T | `"spin"` and `"zeeman"` are other choices (lesson 2.1) |
| `[bulk]` `orders = [1]` | linear response | `[1, 2]` adds the second order (lesson 3.1) |
| `[bulk]` `transport` (not written) | default `true`: remove magnetization currents | at linear order both numbers are always written (`hall` corrected, `hall_local` not); the switch acts on the second-order tensors |
| `[output]` `plots = true` | writes `bulk_heat.png` | |

## ▶️ Run it

```bash
qkt run tutorials/02_thermal_hall/input.toml -o results/tutorial_02      # a few seconds
python tutorials/02_thermal_hall/check.py
```

**What `qkt run` tells you** (after the `qkt check` summary of lesson 1.1):

```
chern      : -1, +1  (increasing energy)
magnons    : gap = 0.1, top of the band = 3.1 (energy units of the input)
[bulk] k grid (90, 90), T = [0.2, 0.5, 1, 2, 5]
  figure -> results/tutorial_02/bulk_heat.png
[bulk] results -> results/tutorial_02/bulk.json and bulk_*.csv
```

**What to look at.** `bulk_heat_gradient.csv` (columns explained in `meta.json`):

```
T,linear_hall,linear_hall_local,linear_drude_xx
0.2,0.0034440253776268446,0.013597860530257926,0.07588463665392975
0.5,0.11398073754684215,0.1513395977596764,0.24168584092793174
```

`linear_hall` is κ<sub>xy</sub> **per unit cell** (k<sub>B</sub> = ħ = 1); divide by the cell area 3√3/2 for the
per-area value of Eq. (12): 0.0034440/2.598 = 1.3256 × 10<sup>−3</sup> at T = 0.2. `linear_hall_local` is the
local current before the magnetization correction, four times larger at T = 0.2. `linear_drude_xx` is
κ<sub>xx</sub>/τ. In `bulk_heat.png`, κ<sub>xy</sub> rises from zero and saturates at high T.

![heat-current coefficients vs temperature](../../docs/images/tutorial_02_bulk_heat.png)

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_02_bands.png)

**`bulk_heat.png`**: heat-current coefficients vs temperature (qkt run, [bulk])

![heat-current coefficients vs temperature (qkt run, [bulk])](../../docs/images/tutorial_02_bulk_heat.png)
<!-- /figures -->

## 🐍 The same from Python

```python
from qinetic import QKTGrid, responses
from qinetic.inputs import config

cfg = config.load("tutorials/02_thermal_hall/input.toml")
g = QKTGrid(config.model_from_config(cfg), N=cfg["bulk"]["N"])
for T in cfg["calculation"]["temperatures"]:
    r = responses.linear(g, T, "heat", "gradient")
    print(T, r["hall"] / g.cell_area, r["hall_local"] / g.cell_area)
# 0.2  0.0013256  0.0052338
# 0.5  0.043871   0.058251
# 1.0  0.10095    0.11369
# 2.0  0.12852    0.14027
# 5.0  0.13794    0.14944
```

## 📏 Convergence and common mistakes

* **k grid.** With the gap at Γ (0.1) and at K (0.52) this model converges fast: N = 30 gives the same
  κ<sub>xy</sub> as N = 90 to eight digits. At zero field and low T the Goldstone mode makes the integrand sharp at
  Γ; `qkt` then shifts the grid by half a step and warns "check convergence in N".
* **Per cell vs per area.** All coefficients in `bulk.json` are per unit cell. A per-area value needs the cell
  area; a 3D value also needs the interlayer distance (`[units] length_A`).
* **The local current is not the answer.** `hall_local` is what a Kubo formula without the Luttinger correction
  gives. It has the wrong low-T law (exercise 4).
* **Units of T.** Without `[units]`, temperatures are in the energy unit of the couplings (k<sub>B</sub> = 1).

## 🧪 From the model to a material

For a real magnet add `[units] energy_meV = ...` and write temperatures in kelvin (exercise 1). A per-layer 2D
κ<sub>xy</sub> in W/K is κ (code units, per area) × k<sub>B</sub>·(energy unit)/ħ, as lesson 1.2 does for the
kagome magnet. The first magnon thermal Hall effect was measured in Lu₂V₂O₇ (Onose *et al.*, Science **329**, 297
(2010)); for honeycomb ferromagnets such as CrI₃ (lesson 1.1) the DMI that makes the Berry curvature is inferred
from the neutron gap at the Dirac points.

## 📊 Comparison with the publication (`check.py`)

| T (units of J) | 0.2 | 0.5 | 1 | 2 | 5 |
|---|---|---|---|---|---|
| κ_xy, Qinetic = Eq. (12) | 1.3256e-3 | 0.043871 | 0.10095 | 0.12852 | 0.13794 |

They agree to better than 1e-4 (relative). The sign is fixed by the product κ<sub>xy</sub>·C<sub>−</sub> < 0, as in
the paper. The full comparison (30 temperatures, the high-T limit, the low-T law, sign maps) is in
`benchmarks/owerre2016_honeycomb_fm`.

## ✍️ Exercises

1. **Kelvin.** Add `[units] energy_meV = 1.0` (J = 1 meV) and write `temperatures = ["2 K", "5 K", "10 K", "20 K"]`.
   What temperatures appear in `bulk.json`, and what is κ<sub>xy</sub> per cell at 10 K?
   <details><summary>Solution</summary>T = 0.172347, 0.430867, 0.861733, 1.72347 (k<sub>B</sub>T in meV). At 10 K,
   <code>hall</code> = 0.23583854 per cell, between the values at T = 0.5 and T = 1 of the original run, as it
   should be.</details>
2. **A larger field.** Set `Bz = 0.3`. How does κ<sub>xy</sub> change at T = 0.2 and at T = 5?
   <details><summary>Solution</summary>Per cell: 0.0034440 → 0.0016342 at T = 0.2 (halved: the gap at Γ went from
   0.1 to 0.3, fewer magnons), but 0.35838 → 0.35738 at T = 5 (the high-T limit barely depends on the field).
   </details>
3. **Local vs transport.** Compare `linear_hall` and `linear_hall_local` of the original run at T = 0.2 and T = 5.
   <details><summary>Solution</summary>T = 0.2: 0.0034440 vs 0.013598 (the local value is four times larger).
   T = 5: 0.35838 vs 0.38826. The magnetization correction matters most at low T.</details>
4. **Low-T laws.** Set `Bz = 0.0`, `N = 240` and `temperatures = [0.02, 0.04, 0.08]`. By which powers of T do
   `hall` and `hall_local` grow?
   <details><summary>Solution</summary>From T = 0.02 to 0.04, <code>hall</code> grows from 5.81 × 10<sup>−8</sup> to 1.06 × 10<sup>−6</sup> and <code>hall_local</code> from 5.48 × 10<sup>−5</sup> to 2.40 × 10<sup>−4</sup>: local exponents d ln κ/d ln T = 4.19 and 2.13 (4.50 and 2.30 between 0.04 and 0.08). The transport κ<sub>xy</sub> goes as T⁴, the local current as T²: the magnetization current cancels the T² term (benchmark README, item 1).</details>
5. **The sign of D.** Set `D = -0.1` and run again. What happens to κ<sub>xy</sub> and to the Chern numbers?
   <details><summary>Solution</summary><code>qkt</code> prints <code>chern : +1, -1</code>, and every κ<sub>xy</sub> in <code>bulk.json</code> changes sign with the same magnitude (−0.0034440 per cell at T = 0.2). κ<sub>xx</sub>/τ does not change. The product κ<sub>xy</sub>·C<sub>lower</sub> stays negative.</details>

## 🔗 What comes next

* [Lesson 1.5](../18_electrons_haldane): the same engine for electrons: a quantized Hall conductivity and the
  Wiedemann–Franz law.
* [Lesson 2.1](../03_spin_nernst): an antiferromagnet, where the Hall effect carries spin instead of heat.
* [Lesson 2.4](../10_finite_geometries): the magnetization current made visible as edge currents of a ribbon.
