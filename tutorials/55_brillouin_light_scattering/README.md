# 55 · Brillouin light scattering by magnons

> **Lesson 3.11** · level 3, nonlinear, light, lab · ⏱ 45 minutes · 🔬 virtual experiment (🧲 magnons, 💡 light)
> **Before:** [lesson 3.10](../16_thz_photodetection) (THz photodetection) · **Next:** [lesson 3.12](../54_arpes_kink_polarons) (virtual ARPES)

## 🎯 What you will learn

* which magnon a laser beam sees: momentum transfer q = (4π/λ) sin θ in backscattering;
* how the BLS spectrum follows from the magnon structure factor and the magneto-optical coupling;
* why the Stokes and anti-Stokes lines have different weights: the thermal factor, magneto-optical interference,
  and surface (Damon–Eshbach) modes;
* to compare the lowest line of a YIG film with the Damon–Eshbach and Kalinikos–Slavin formulas.

**References:** W. Wettling, M. G. Cottam and J. R. Sandercock, J. Phys. C **8**, 211 (1975); P. Grünberg and
F. Metawe, PRL **39**, 1561 (1977); R. E. Camley, P. Grünberg and C. M. Mayr, PRB **26**, 2609 (1982);
S. O. Demokritov, B. Hillebrands and A. N. Slavin, Phys. Rep. **348**, 441 (2001); R. W. Damon and J. R. Eshbach,
J. Phys. Chem. Solids **19**, 308 (1961); B. A. Kalinikos and A. N. Slavin, J. Phys. C **19**, 7013 (1986).

## 📐 The physics, from magnons to the photon counts

**1. Kinematics.** A photon of wavelength λ hits the film at angle θ and comes back (backscattering). Only the
in-plane momentum is conserved in a thin film, so the magnon created or absorbed has (Demokritov *et al.*, Sec. 2)

$$
q = \frac{4\pi}{\lambda}\sin\theta ,\qquad f_{\rm out} = f_{\rm in} \mp f_{\rm magnon} .
$$

For 532 nm at 45°, q = 1.67 × 10⁵ rad/cm: q d = 0.84 for a 50 nm film. The shifts are a few GHz on a photon of
5.6 × 10⁵ GHz, so a tandem Fabry–Pérot interferometer is needed to resolve them.

**2. The magneto-optical coupling.** The magnetization m = m₀ + δm changes the dielectric tensor, to first and second
order (Wettling *et al.*; M. G. Cottam and D. J. Lockwood, *Light Scattering in Magnetic Solids* (1986), Ch. 4):

$$
\delta\varepsilon_{ij} = iK\,\epsilon_{ijk}\,\delta m_k + G\,(m_{0i}\,\delta m_j + \delta m_i\,m_{0j}) .
$$

The scattered amplitude E<sub>out</sub>* · δε · E<sub>in</sub> = c · δm defines the optical vector

$$
\mathbf c = iK\,(\mathbf E_{\rm out}^*\times\mathbf E_{\rm in}) + G\big[(\mathbf E_{\rm out}^*\cdot\mathbf m_0)\mathbf E_{\rm in} + (\mathbf E_{\rm in}\cdot\mathbf m_0)\mathbf E_{\rm out}^*\big] .
$$

**3. The spectrum.** By the golden rule, with δm<sub>b</sub> ∝ S<sup>b</sup> and the LSWT structure factor of lesson 1.6,

$$
I(\mathbf q,\omega) = \sum_{ab} c_a^*\,c_b\,S^{ab}(\mathbf q,\omega) .
$$

ω > 0 is the Stokes line (a magnon of momentum q is created, weight n<sub>B</sub> + 1); ω < 0 is anti-Stokes (a magnon
of momentum −q is absorbed, weight n<sub>B</sub>). For a circularly precessing mode the Stokes amplitude is c · e⁺ and the
anti-Stokes one c · e⁻:

$$
\frac{I_{AS}}{I_S} = e^{-hf/k_BT}\,\frac{|\mathbf c\cdot\mathbf e^-|^2}{|\mathbf c\cdot\mathbf e^+|^2} .
$$

With the linear term only the ratio is the thermal factor e<sup>−hf/k<sub>B</sub>T</sup>, 0.99911 at 300 K and 5.56 GHz;
when the linear and quadratic terms interfere the lines differ even in the bulk.

**4. Surface modes.** Light probes a depth δ below the surface (amplitude e<sup>−z/δ</sup>). The Damon–Eshbach mode at
+q lives near one surface and the one at −q near the other (Damon and Eshbach 1961), so Stokes and anti-Stokes see
different amplitudes (Grünberg and Metawe 1977; Camley *et al.* 1982). Reversing q (or m₀) swaps them: the
asymmetry R(q) = e<sup>hf/k<sub>B</sub>T</sup> I<sub>AS</sub>/I<sub>S</sub> obeys R(q)R(−q) = 1 exactly.

**5. The Damon–Eshbach line.** Without exchange, for a film of thickness d magnetized in plane with k ⊥ M
(f<sub>H</sub> = γH, f<sub>M</sub> = γ4πM<sub>s</sub>; Damon and Eshbach 1961):

$$
f_{DE}(q) = \sqrt{f_H(f_H+f_M) + \frac{f_M^2}{4}\big(1-e^{-2qd}\big)} .
$$

It runs from the Kittel frequency at q = 0 to f<sub>H</sub> + f<sub>M</sub>/2 at qd → ∞. Kalinikos and Slavin (1986, Eq. 45)
add exchange. The package has neither formula built in: it diagonalizes a film of coarse-grained layers with the
dipolar sums of lesson 4.4. The full derivation is in the docstring of `src/qinetic/experiments/bls.py`.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | one coarse-grained YIG layer, S = 910.86 (M<sub>s</sub>l³/2μ<sub>B</sub>, 4πM<sub>s</sub> = 1750 G) | energies in GHz, lengths in cells of l = 4.95 nm |
| `[lattice]` | square, `directions = [[1, 0, 0]]` | in-plane magnetization along x |
| `[[interaction]]` | `J = -0.064834`: \|J\|S = 59.05 GHz = ρ<sub>ex</sub>/l² | the exchange stiffness of YIG |
| `[field]` | `B = [2.7992, 0, 0]`: γH for H = 1000 Oe | along the magnetization |
| `[film]` | `thickness_nm = 50`, `field_Oe = 1000`, `cells = [4, 2]` | two discretizations (L = 10, 20 layers): `check.py` extrapolates in 1/L |

The optical set-up (532 nm, 45°, 300 K, δ = 20 nm) is in `check.py`.

## ▶️ Run it

```bash
qkt check tutorials/55_brillouin_light_scattering/input.toml
python tutorials/55_brillouin_light_scattering/check.py results/tutorial_55      # about 5 s
```

**What `qkt check` tells you:**

```
order      : rotated local frames, bosonic BdG (classical stationary point checked)
stable     : yes (min eigenvalue of H(k) = 2.799)
magnons    : gap = 2.7992, top of the band = 475.237 (energy units of the input)
```

The single layer has the gap γH = 2.80 GHz; the film's dipolar fields come in `check.py`.

**What to look at in the figure:** (a) the BLS spectrum at q d = 0.84: the Damon–Eshbach line (5.56 GHz) and the
first thickness mode, Stokes and anti-Stokes, for uniform optical weight and for a 20 nm optical depth. (b) The
frequency of the lowest line against Kalinikos–Slavin (with exchange) and Damon–Eshbach (without).

![BLS spectra of a YIG film](../../docs/images/tutorial_55_bls.png)

## 🐍 The same from Python

```python
from qinetic.experiments import bls as BL

q = BL.bls_wavevector(45.0, 532.0)          # 1.67026e7 1/m
T = BL.kelvin_to_model(300.0)               # 300 K in GHz (the model's energy unit)
```

`check.py` then builds the film (`models.dipolar.yig_film`, `film_ferromagnet`) and calls
`BL.optical_vector(E_in, E_out, m0, K, G)`, `BL.bls_spectrum(film, q, f, c, T, delta, fwhm)` and
`BL.line_weights(film, q, c, T, delta)` (frequency, Stokes and anti-Stokes weights of a line).

## 📏 Convergence and common mistakes

* **Layers.** The film is L coarse-grained layers; the line at L = 10 and 20 is extrapolated to 1/L = 0.
* **q in the right unit.** `bls_wavevector` returns 1/m; the model needs it in inverse cells (multiply by l).
* **T in model units.** `kelvin_to_model` converts K to GHz; passing kelvin directly gives nonsense weights.
* **k ⊥ M.** The Damon–Eshbach geometry needs q perpendicular to the in-plane magnetization; q ∥ M gives the
  backward-volume branch (lesson 4.4).

## 🧪 From the model to a real experiment

A BLS set-up scans the Fabry–Pérot and counts photons against frequency shift; the angle θ selects q, and rotating
the field or the sample reverses q × m₀. In thick YIG films the Damon–Eshbach mode is strongly surface-localized and
one of the two lines almost disappears. In a 50 nm film exchange stiffens the mode, so it is only weakly localized
and the asymmetry is about 10 %, which this lesson reproduces.

## 📊 Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| q, 532 nm at 45° | 1.67026·10⁵ rad/cm | (4π/λ) sin θ |
| Damon–Eshbach line, q d = 0.835 (L = 10, 20 → 1/L = 0) | 5.556 GHz | 5.593 GHz Kalinikos–Slavin Eq. 45; 5.140 GHz DE (no exchange) |
| I_AS/I_S, uniform depth, 300 K | 0.99911 | e^{−hf/k_BT} |
| I_AS/I_S, linear + quadratic MO (G/K = 0.5) | 0.11105 | e^{−hf/k_BT} \|c·e⁻\|²/\|c·e⁺\|² |
| R(q) R(−q), R = e^{hf/kT} I_AS/I_S, δ = 20 nm | 1 (10⁻⁸) | q → −q swaps the surfaces |
| R(q) at δ = 20 nm | 0.896 | ≠ 1: surface-localized mode |
| \|ln R\| for δ = 200, 50, 20, 5 nm | 0.012, 0.048, 0.110, 0.226 | grows as the probe gets shallower |

The 0.7 % gap to Kalinikos–Slavin is their diagonal approximation, which drops the coupling of the lowest mode to
the first thickness mode (strongest in the Damon–Eshbach geometry; see tutorial 41). Exchange stiffens a 50 nm YIG
film so much that its Damon–Eshbach mode is only weakly localized: the asymmetry is ~10 %, not the near-total
asymmetry of thick films.

```
q = (4 pi/lambda) sin theta (rad/cm)                          167026       167026  ok   (backscattering, 532 nm, 45 deg)
Damon-Eshbach line at q d = 0.835 (GHz)                      5.55555      5.59293  ok   (Kalinikos-Slavin Eq. 45 (n = 0))
  vs Damon-Eshbach (no exchange) (GHz)                       5.55555      5.13991  ok   (DE 1961; exchange raises it)
I_AS / I_S, uniform depth                                    0.99911      0.99911  ok   (exp(-h f / k_B T))
I_AS / I_S, linear + quadratic MO (layer)                   0.111054     0.111054  ok   (e^{-hf/kT} |c.e^-|^2/|c.e^+|^2)
R(q) R(-q), R = e^{hf/kT} I_AS/I_S (delta = 20 nm)                 1            1  ok   (q -> -q swaps the surfaces)
  R(q) != 1: surface modes                                 R = 0.896               ok   (Camley et al. 1982)
```

## ✍️ Exercises

1. **Choosing q.** Compute q and qd (d = 50 nm) for 532 nm at 20° and 90°, and for 488 nm at 45°.
   <details><summary>Solution</summary><code>bls_wavevector</code>: 8.079 × 10⁴ rad/cm (qd = 0.404) at 20°,
   2.362 × 10⁵ rad/cm (qd = 1.181) at 90°, the largest backscattering q, and 1.821 × 10⁵ rad/cm (qd = 0.910)
   for 488 nm at 45°.</details>
2. **The Damon–Eshbach limits.** With f<sub>H</sub> = 2.7992 GHz and f<sub>M</sub> = 4.9 GHz, evaluate step 5 at qd = 0, 0.835
   and ∞.
   <details><summary>Solution</summary>4.642 GHz (Kittel), 5.140 GHz, 5.249 GHz (f<sub>H</sub> + f<sub>M</sub>/2). The
   film's 5.556 GHz lies above all of them: exchange (ρ<sub>ex</sub>q² and the thickness quantization) stiffens the
   50 nm film.</details>
3. **A cold BLS experiment.** What is I<sub>AS</sub>/I<sub>S</sub> of the 5.556 GHz line at 77 K and 4 K (linear coupling,
   uniform depth)?
   <details><summary>Solution</summary>e<sup>−hf/k<sub>B</sub>T</sup> = 0.99654 at 77 K and 0.93551 at 4 K. Even at 4 K the
   two lines are nearly equal: hf = 0.27 K. BLS thermometry of magnons needs very low T or a driven magnon gas.</details>
4. **Which surface?** Why does R(q)R(−q) = 1 hold exactly, whatever δ?
   <details><summary>Solution</summary>For a real optical vector the anti-Stokes (hole) branch at q is the conjugate of the
   Stokes (particle) branch at −q (Colpa's BdG structure), so I<sub>AS</sub>(q)/n<sub>B</sub> = I<sub>S</sub>(−q)/(n<sub>B</sub> + 1).
   The check finds 1 to 10⁻⁸, and R(q) = 0.896 at δ = 20 nm.</details>

## 🔗 What comes next

* [Lesson 3.12](../54_arpes_kink_polarons): photoemission, where light kicks out an electron.
* [Lesson 4.4](../41_dipolar_yig_film_bec): the dipolar YIG film itself, all its branches, and magnon BEC.
* [Lesson 1.6](../11_neutron_scattering): the same structure factor probed by neutrons at large q.
