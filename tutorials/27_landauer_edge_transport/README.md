# 27 · Landauer transport through edge channels

> **Lesson 2.10** · level 2, linear response and topology · ⏱ 40 minutes · ⚡ electrons
> **Before:** [lesson 2.9](../26_corner_states) (corner states) · **Next:** [lesson 2.11](../32_hall_bar_multiterminal) (Hall bars)

## 🎯 What you will learn

* to connect a ribbon to two leads and compute its transmission T(E) (`[transport]`);
* why T counts open channels, and why T = |C| = 1 in the gap of a Chern insulator;
* why the chiral edge channel survives disorder while the bulk bands do not;
* to get the conductance, the Seebeck coefficient, the heat conductance and the Lorenz number from T(E).

**Publications:** R. Landauer, IBM J. Res. Dev. **1**, 223 (1957); M. Büttiker, Phys. Rev. Lett. **57**, 1761 (1986);
C. Caroli, R. Combescot, P. Nozières and D. Saint-James, J. Phys. C **4**, 916 (1971); B. I. Halperin, Phys. Rev. B
**25**, 2185 (1982). The model is the Haldane model of lesson 1.5.

## 📐 The physics, step by step

Textbook background: S. Datta, *Electronic Transport in Mesoscopic Systems* (Cambridge University Press, 1995),
Ch. 2 (conductance from transmission), Ch. 4 (quantum Hall effect) and Ch. 8 (Green functions).

**1. Landauer.** A device between two reservoirs at μ<sub>L</sub> and μ<sub>R</sub> carries
I = (e/h) ∫ dE T(E) [f<sub>L</sub>(E) − f<sub>R</sub>(E)] (Landauer 1957; Büttiker 1986; Datta, Ch. 2). T(E) is the
sum of the transmission probabilities of all channels: a clean wire with N open channels has T = N.

**2. T from Green functions** (Caroli et al. 1971; D. S. Fisher and P. A. Lee, Phys. Rev. B **23**, 6851 (1981)):

$$
T(E) = \mathrm{Tr}\left[\Gamma_L\,G\,\Gamma_R\,G^\dagger\right],\qquad
G = \left(E - H_D - \Sigma_L - \Sigma_R\right)^{-1},\quad \Gamma = i(\Sigma - \Sigma^\dagger),
$$

with Σ the self-energies of the semi-infinite clean leads and H<sub>D</sub> the device (Datta, Ch. 8).

**3. Edge channels.** In the gap of a Chern insulator, |C| chiral channels run along each edge, in opposite directions
on the two edges (Halperin 1982). Then T = |C|. Disorder cannot backscatter them: the channel that runs the other way
is on the far edge. In the bands, the bulk states backscatter freely.

**4. Thermoelectric coefficients.** With L<sub>n</sub> = ∫ dE T(E)(E − μ)<sup>n</sup>(−∂f/∂E):
G = (e²/h) L₀, S ∝ L₁/(T L₀) and κ = (L₂ − L₁²/L₀)/(hT). When T(E) is flat near μ, κ/(GT) = (π²/3)(k<sub>B</sub>/e)²,
the Wiedemann–Franz law (Datta, Ch. 2). A single channel carries κ₀ = π²k<sub>B</sub>²T/3h.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]`, `[[onsite]]`, `[[hopping]]` | the Haldane model: t₁ = 1, t₂ = 0.1i, M = 0.2 | `mu = 0.15`, in the gap (\|μ\| < 3√3t₂ − M = 0.32) |
| `[calculation]` | `temperatures = [0.005, 0.01]` | the log gives G, S, κ and the Lorenz number at each |
| `[transport]` `Ny = 16` | ribbon 16 cells wide, transport along **a**<sub>1</sub> (zigzag edges) | |
| `Nx = 30` | 30 principal layers of device between the leads | the disorder lives only here |
| `energies = [-3.525, 3.475, 141]` | E − μ from −3.525 to 3.475 in steps of 0.05 | avoid points exactly at band edges |
| `disorder = 1.0`, `samples = 8` | Anderson on-site energies uniform in [−W/2, W/2], averaged over 8 samples | |

A commented line `charge = "sz"` resolves T by the spin arriving in the right lead.

## ▶️ Run it

```bash
qkt run tutorials/27_landauer_edge_transport/input.toml     # -> results/tutorial_27
python tutorials/27_landauer_edge_transport/check.py results/tutorial_27
```

**What `qkt run` tells you:**

```
bands      : -3.15666 to 2.85666 from mu; mu in a gap (insulator)
chern      : -1, +1  (increasing energy)
[transport] ribbon 16 cells across, leads along a1, device 30 layers, Anderson disorder W = 1, 8 samples, 141 energies
  T = 0.005: G = 0.999718, S = 7.242e-05, kappa = 0.016434, kappa_over_kappa0 = 0.999067, lorenz = 3.28773
  T = 0.01: G = 0.999669, S = 0.000285847, kappa = 0.0328617, kappa_over_kappa0 = 0.998876, lorenz = 3.28726
```

The filled band has C = −1: one channel, G ≈ e²/h even with disorder, and a Lorenz number 3.288 against
π²/3 = 3.2899.

**What to look at.** The transmission figure: integer steps for the clean ribbon; with disorder, T stays at 1 in the
gap and drops in the bands.

![transmission](../../docs/images/tutorial_27_transport.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic.inputs import config
from qinetic.geometries import transport as TR

model = config.model_from_config(config.load("tutorials/27_landauer_edge_transport/input.toml"))
E = np.array([0.0, 0.1, 0.25, 1.0, 1.5])                          # E - mu
print(TR.transmission(model, 16, E, Nx=30)["T"])                   # clean: 1, 1, 1, 14, 11
T = np.mean([TR.transmission(model, 16, E, Nx=30, disorder=1.0, seed=s)["T"] for s in range(8)], axis=0)
print(T)                                                           # 0.9997, 0.9954, 0.6065, 2.3148, 3.324
Eg = np.linspace(-0.6, 0.6, 1201)
print(TR.landauer(Eg, TR.transmission(model, 16, Eg, Nx=1)["T"], 0.005))   # G 1.0, lorenz 3.28987 (clean)
```

## 📏 Convergence and common mistakes

* **The dip at the centre of the gap.** A finite ribbon has a dip at E − μ = −0.15, where the channels of the two
  edges cross and hybridize. Its size falls as e<sup>−W/ξ</sup> with the width (exercise 2).
* **Close to the band edge.** The edge channel penetrates deeper into the bulk near the band edges, so disorder and
  finite width act there first: at E − μ = 0.25 the disordered T is already 0.61 (exercise 1).
* **Energies at a channel threshold.** The lead self-energy is singular at a band edge of the lead; move the grid
  slightly (this is why the grid starts at −3.525).
* **Samples.** Disorder averages need several samples; quote the spread when T is not quantized.

## 🧪 From the model to a material

The Haldane model was realized with ultracold fermions in a shaken optical lattice (G. Jotzu *et al.*, Nature
**515**, 237 (2014)); quantized edge transport of a Chern insulator was measured in magnetic topological insulator
films (C.-Z. Chang *et al.*, Science **340**, 167 (2013)). For magnons, the same `[transport]` table works with a
bosonic model: the Chern magnon insulator of lesson 1.4 has one edge magnon in its gap, and only κ is given; in a
gapless band κ tends to the quantum π²k<sub>B</sub>²T/3h.

## 📊 Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| clean T(E) | integers (within 10⁻⁵) | open channels |
| T in the gap, clean | 1 | \|C\| = 1 |
| T in the gap, W = 1 | 0.9998 | no backscattering |
| T in the bands, W = 1 | 0.22 × clean | backscattering |
| trivial phase (M = 0.7) | 0 | C = 0 |
| G at T = 0.005 | 0.9997 e²/h | one channel |
| Lorenz number | 3.2877 | π²/3 = 3.2899 |

## ✍️ Exercises

1. **Stronger disorder.** Use `disorder=3.0` in the Python loop.
   <details><summary>Solution</summary>T = 0.9809, 0.5366, 0.4343, 0.3977, 0.0707 at E − μ = 0, 0.1, 0.25, 1, 1.5.
   Deep in the gap the channel still passes (0.98); closer to the band edge it is penetrating the disordered bulk
   and starts to scatter; in the bands transport collapses.</details>
2. **The hybridization dip.** Compute the clean T at E − μ = −0.15 and 0 for `Ny = 8, 16, 24` (`Nx=1`).
   <details><summary>Solution</summary>T(0) = 1 for all widths. At −0.15: 0.0, 0.0 and 0.00094. At this energy the
   two edge channels hybridize and open a small gap; it shrinks with the width, and at 24 cells a little
   transmission comes back.</details>
3. **Clean Wiedemann–Franz.** Compare `TR.landauer` on the clean T(E) with the `qkt run` log (disordered).
   <details><summary>Solution</summary>Clean: G = 1.0, S = 0, lorenz = 3.28987 (= π²/3 to 5 digits) at both
   temperatures. Disordered: G = 0.9997, lorenz = 3.2877: the small energy dependence of T from disorder gives a
   small S and a Lorenz number slightly below π²/3.</details>
4. **The trivial phase.** `check.py` sets M = 0.7. Why is T = 0 in the gap?
   <details><summary>Solution</summary>M = 0.7 > 3√3t₂ = 0.52: the gap is trivial, C = 0, there are no edge
   channels, and T = 2 × 10<sup>−15</sup>.</details>

## 🔗 What comes next

* [Lesson 2.11](../32_hall_bar_multiterminal): six leads and four-terminal resistances.
* [Lesson 4.16](../28_kitaev_chain_majoranas): Andreev conductance of Majorana modes.
* [Lesson 1.5](../18_electrons_haldane): the bulk Hall conductivity of the same model.
