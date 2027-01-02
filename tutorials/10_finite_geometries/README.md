# 10 · Finite geometries: ribbon, torus, flake

> **Lesson 2.4** · level 2, linear response and topology · ⏱ 45 minutes · 🧲 magnons
> **Before:** [lesson 2.3](../06_multilayers_and_strain) (multilayers, sliding, strain) · **Next:** [lesson 2.5](../20_polarization_wilson_loops) (polarization and Wilson loops)

## 🎯 What you will learn

* to solve the kinetic equation of a finite sample in real space, with the temperature set on every site;
* what a ribbon, a torus and a flake each tell you, and how they connect to the bulk coefficients;
* why a second-order transverse heat current has no net value around a torus, so that edges decide the net
  current of a strip;
* to check exact conservation laws (spin and energy on every site) in a finite calculation.

**Publication:** G. Sáez, A. Qaiumzadeh and R. E. Troncoso (2026), the PT-symmetric Néel antiferromagnet of
`examples/afm_honeycomb.toml`: J₁ = 1, D₂ = 0.3, K = −0.1, S = 1; Table IV at k<sub>B</sub>T = J₁.

## 📐 The physics, step by step

Textbook background: the Boltzmann equation in the relaxation-time approximation in Ashcroft & Mermin, *Solid State
Physics* (1976), Ch. 13; the Néel magnons as in lesson 2.1 (Colpa, Physica A **93**, 327 (1978)).

**1. A PT-symmetric antiferromagnet.** The Néel honeycomb magnet with an easy axis K and second-neighbour DMI D₂.
PT (inversion times time reversal) is a symmetry: the Berry curvature vanishes at every **k**, so there is no
linear thermal Hall effect and no equilibrium magnetization. The first transverse heat response is of second order
in ∇T.

**2. The second-order bulk coefficient** (Sáez, Qaiumzadeh and Troncoso, Table IV):

$$
j_x = \kappa_{x;yy}\,(\partial_yT)^2 + \dots,\qquad
\kappa_{x;yy} = \kappa^{(2)}\tau^2 + \kappa^{(1)}\tau + \kappa^{(0)},
$$

with a Drude-like τ² part, a Berry-curvature-dipole τ¹ part (zero here: PT) and an intrinsic τ⁰ part. C₃ fixes the
pattern of the tensor, x;yy = −x;xx = y;xy (the "trefoil").

**3. No gradient expansion in a finite sample.** In a ribbon, torus or flake Qinetic solves the kinetic equation
of the magnon distribution in real space, site by site, with the actual temperature T(**r**) and a relaxation
time τ. Far from the edges the local current must reduce to the bulk series of step 2.

**4. The torus: no net current.** On a ribbon closed along y with T(y) = T₀ + (g/q) sin(qy), the second-order
transverse current is a total derivative, j = d/dy[μ(T) T′]. Its average over the torus vanishes exactly. The
local coefficient (from the cos 2qy harmonic) reaches the bulk value as (q l)² → 0, with l the mean free path. So
the net current through a strip comes from its edges.

**5. Exact checks.** Spin and energy are conserved on every site of a flake (continuity equations), and with PT
the magnetization vanishes everywhere.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]`, `[[interaction]]`, `[anisotropy]` | the Néel antiferromagnet, **a**<sub>1</sub> along x | ribbons are periodic along **a**<sub>1</sub> (zigzag edges), finite along y |
| `[calculation]` | `temperatures = 1.0` | |
| `[bulk]` | `N = 120`, heat, gradient, `orders = [2]` | the reference series κ⁽²⁾, κ⁽¹⁾, κ⁽⁰⁾ |
| `[ribbon]` | `Ny = 30` cells across, `Nkx = 40` k points along, `tau = [1.0]`, `profile = "plateau"` | the plateau: a uniform gradient in the centre fading at the edges |
| `[torus]` | `Ny = 192`, `Nkx = 40`, `tau = [1.0]` | T = T₀ + (g/q) sin(qy), no edges |
| `[flake]` | `Nx = Ny = 10` cells, `tau = 1.0`, gradient along y | open on all sides |
| `[output]` | `plots = true` | `ribbon_profiles.png`, `flake_maps.png` |

## ▶️ Run it

```bash
qkt run tutorials/10_finite_geometries/input.toml -o results/tutorial_10      # about 10 s
python tutorials/10_finite_geometries/check.py
```

**What `qkt run` tells you:**

```
[ribbon] Ny = 30, Nkx = 40, tau = [1.0], T = [1]
  note: the centre reaches the bulk value only when the ribbon is much wider than the mean free path (edge channels are ~ v tau wide); increase Ny until the 'centre' value stops changing
  T = 1 tau = 1 heat/gradient: centre second-order coefficient +0.161943, equilibrium M at the centre -1.25507e-10 (0.3 s)
[torus] Ny = 192, Nkx = 40, tau = [1.0], T = [1]
  note: the local coefficient converges to the bulk as (q l)^2, q = 2 pi / width, l = mean free path; compare two widths (Ny, 2 Ny) and extrapolate
  T = 1 tau = 1 heat: net current through a section -4.0e-13, local coefficient +0.162075 (4.0 s)
[flake] 10 x 10 cells (200 sites), tau = 1.0, gradient along y
  T = 1: continuity error 1.2e-14; net current through the central cut, orders 1 and 2: spin -0.069, +0.07406; heat +0.2297, -0.8053 (0.1 s)
```

**What to look at.** The bulk series in `bulk.json`: κ⁽²⁾<sub>x;yy</sub> = 0.202617, κ⁽⁰⁾<sub>x;yy</sub> = −0.040346,
κ⁽¹⁾ ≈ 10<sup>−17</sup>, so at τ = 1 the bulk value is 0.1623. The ribbon centre (0.161943) and the torus local
coefficient (0.162075) approach it; the torus net current is 4 × 10<sup>−13</sup>, zero. `ribbon_profiles.png`
shows the current across the ribbon, `flake_maps.png` the accumulations on the flake.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_10_bands.png)

**`flake_maps.png`**: flake: accumulation maps ([flake])

![flake: accumulation maps ([flake])](../../docs/images/tutorial_10_flake_maps.png)

**`ribbon_profiles.png`**: ribbon: current profiles ([ribbon])

![ribbon: current profiles ([ribbon])](../../docs/images/tutorial_10_ribbon_profiles.png)
<!-- /figures -->

## 🐍 The same from Python

The result files are plain JSON:

```python
import json
rib = json.load(open("results/tutorial_10/ribbon.json"))[0]
tor = json.load(open("results/tutorial_10/torus.json"))[0]
print(rib["centre"], rib["magnetization_centre"])   # 0.16194281506592265 -1.255069768744004e-10
print(tor["local"], tor["mean"])                    # 0.1620747786714472 -3.9872142046371017e-13
```

The geometries are also available as objects (`qinetic.realspace`, `qinetic.heater`); `qkt run` is the simplest
way to set them up.

## 📏 Convergence and common mistakes

* **Width against mean free path.** The centre of a ribbon or the local coefficient of a torus reaches the bulk
  only when the width is much larger than the mean free path l ∼ vτ. For the torus at τ = 1 the local coefficient
  is 0.142606, 0.157812, 0.162075 for Ny = 48, 96, 192 (exercise 3): compare two widths and extrapolate.
* **Larger τ needs larger samples** (exercise 2).
* **Flake net currents are not bulk coefficients.** They depend on the edges; use them for edge physics, and the
  torus or ribbon centre for bulk comparisons.
* **Broken PT.** With a field, a linear transverse response appears and the local profile also carries
  magnetization currents; the log says so and the centre value is then not the bulk transport coefficient
  (exercise 1).

## 🧪 From the model to a material

Energies are in units of J₁ and lengths in the nearest-neighbour distance; τ is in units of ħ/J₁. A PT-symmetric
Néel honeycomb antiferromagnet with second-neighbour DMI is the situation of MnPS₃ (lesson 2.1). For a real
device, give `[units]` and τ in physical units, and compare the ribbon width with the magnon mean free path of the
material (lesson 4.7 computes τ microscopically).

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | Sáez *et al.* |
|---|---|---|
| bulk κ⁽²⁾_{x;yy}, κ⁽⁰⁾_{x;yy}, κ⁽¹⁾ | 0.20262, −0.040346, 0 | 0.203, −0.0403, 0 (Table IV) |
| ribbon centre, τ = 1 (Ny = 30) | 0.16194 | κ⁽²⁾ + κ⁽⁰⁾ = 0.1627 |
| torus local coefficient, τ = 1 (Ny = 192) | 0.16208 | 0.1627 |
| torus net current / peak current | 6e-12 | 0 (total derivative) |
| flake continuity error (spin, energy) | 2e-15, 1e-14 | 0 |
| ribbon magnetization at the centre | 1e-10 | 0 (PT) |

The ribbon and torus agree with the bulk to 0.5 %; the rest is the finite width.

## ✍️ Exercises

1. **Break PT with a field.** Append `[field]` with `Bz = 0.2`. What happens to the magnetization at the ribbon
   centre and to the log?
   <details><summary>Solution</summary>The gap drops from 0.781025 to 0.581025 (Zeeman), and the magnetization at
   the ribbon centre becomes −0.0100783 (from −1.3 × 10<sup>−10</sup>). The log adds: "linear transverse response
   present: the local profile also carries magnetization currents ... so the centre value is not the bulk
   transport coefficient". The centre value is 0.160946; the torus still has no net current (−4.0 ×
   10<sup>−13</sup>).</details>
2. **A longer mean free path.** Set `tau = [5.0]` in `[ribbon]` and `[torus]` and `tau = 5.0` in `[flake]`.
   Compare with the bulk κ⁽²⁾τ² + κ⁽⁰⁾.
   <details><summary>Solution</summary>The bulk value is 0.202617 × 25 − 0.040346 = 5.025. The ribbon centre
   gives 1.92805 and the torus 4.1716: with l five times longer, 30 and 192 cells are no longer wide enough. The
   flake continuity error is still 1.7 × 10<sup>−14</sup>: conservation does not depend on the size.</details>
3. **Torus convergence.** Set the torus to `Ny = 48` and `Ny = 96`. How does the local coefficient approach the
   bulk 0.1623?
   <details><summary>Solution</summary>0.142606 (Ny = 48), 0.157812 (Ny = 96) and 0.162075 (Ny = 192). The distance to the bulk
   value 0.162271 falls from 0.0197 to 0.0045 to 0.0002 as the width doubles. The net current stays below
   10<sup>−12</sup> for every width.</details>

## 🔗 What comes next

* [Lesson 2.5](../20_polarization_wilson_loops): topology without Berry curvature, from Wilson loops.
* [Lesson 3.8](../14_edge_accumulation): edge accumulation measured with a virtual experiment.
* [Lesson 4.10](../48_surface_interface_accumulation): accumulation at surfaces and interfaces, and the net
  second-order heat through a cut.
