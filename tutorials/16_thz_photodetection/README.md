# 16 · THz photodetection of a magnon spin current

> **Lesson 3.10** · level 3, nonlinear, light, lab · ⏱ 45 minutes · 🔬 virtual experiment (🧲 magnons, 💡 light)
> **Before:** [lesson 3.9](../15_lockin_2omega) (lock-in 2ω detection) · **Next:** [lesson 3.11](../55_brillouin_light_scattering) (Brillouin light scattering)

## 🎯 What you will learn

* how the electric field of light couples to magnons (the Aharonov–Casher phase) and drives a DC spin current,
  quadratic in the field;
* how that bulk current reaches a Pt side contact, and how spin back-flow limits what crosses the interface;
* the inverse spin Hall detector of Vaidya *et al.*, Eq. (4): from the spin current to a voltage;
* why this signal is tiny, and what kind of coupling would make it measurable.

**Publication:** detector: P. Vaidya *et al.*, Science **368**, 160 (2020), Eq. (4) and its Pt parameters
(d<sub>N</sub> = 4 nm, θ = 0.08, λ = 1.4 nm, σ = 4 × 10⁶ S/m, g<sub>r</sub> = 2.86 × 10¹⁸ m⁻²). Magnet: the breathing kagome
ferromagnet of Y. Wang, Z.-G. Zhu and G. Su, arXiv:2307.10882 (2024), "Magnon spin photogalvanic effect induced by
Aharonov–Casher phase".

## 📐 The physics, from the light field to the voltage

**1. The light field.** E(t) = a<sub>E</sub> e e<sup>−iωt</sup> + c.c. with |e| = 1: a linearly polarized wave has peak field
E₀ = 2a<sub>E</sub>, and intensity I = 2nc ε₀ a<sub>E</sub>² (the convention of lesson 3.3).

**2. The Aharonov–Casher coupling.** A magnetic moment moving in an electric field picks up a phase (the dual of
the Aharonov–Bohm phase; F. Meier and D. Loss, PRL **90**, 167204 (2003)). For magnons hopping from i to j,

$$
\theta_{ij} = \frac{g\mu_B}{\hbar c^2}\int_i^j (\mathbf E\times\hat z)\cdot d\mathbf r
\quad\Longleftrightarrow\quad H(\mathbf k)\to H(\mathbf k + \lambda\,\mathbf E\times\hat z),\qquad
\lambda = \frac{g\mu_B}{\hbar c^2} = 1.95\times10^{-6}\ \mathrm{m^{-1}\ per\ V/m} .
$$

It is minimal coupling with a vector potential A = λE × ẑ, so the engine amplitude is λa<sub>E</sub>L<sub>u</sub> (L<sub>u</sub> the
length unit in m) and the engine polarization is e × ẑ, rotated by 90°.

**3. The DC spin photocurrent.** At second order in the field, the engine of lesson 3.3 gives the rectified current
(Wang, Zhu and Su; for the general framework of second-order photocurrents, Sipe and Shkrebtii, PRB **61**, 5337
(2000)):

$$
j^{\rm dc}_c = \sigma_{c;ab}(\omega)\,E_a E_b^{*} .
$$

`J_code` is this current per unit engine amplitude, in code units. In SI, per layer and per unit width,
j<sub>2D</sub> = J<sub>code</sub> a² E<sub>u</sub>/L<sub>u</sub> (in units of ħ per magnon), and j<sub>3D</sub> = j<sub>2D</sub>/(layer spacing).
A breathing kagome lattice has C₃ symmetry: the response is trigonal, and it has no polarization-independent part.

**4. From the bulk to the contact.** The current flows to a side contact. On the way, the magnon chemical potential
V = μ/e builds up and relaxes (the simplest form of Cornelissen *et al.*, PRB **94**, 014412 (2016)):

$$
j = j_{\rm ph} - \sigma_m\,\partial_x V,\qquad \partial_x j = -\frac{\sigma_m}{\lambda_m^2}\,V .
$$

The contact takes j<sub>s0</sub> = G<sub>eff</sub>V, with the spin back-flow of the Pt in series with the interface
(Vaidya Eq. (4); Y. Tserkovnyak *et al.*, PRL **88**, 117601 (2002)):

$$
G_{\rm eff} = \frac{G_s}{1+G_s r_N},\qquad G_s = \frac{e^2}{h}\,g_r,\qquad r_N = \frac{2\lambda_N}{\sigma_N}\coth\frac{d_N}{2\lambda_N} .
$$

**5. The inverse spin Hall voltage.** The spin current entering the Pt decays over λ<sub>N</sub>; averaged over the
thickness d<sub>N</sub> it gives a charge current along ē = n × s, and an open-circuit voltage over a length L
(O. Mosendz *et al.*, PRB **82**, 214403 (2010); K. Ando *et al.*, JAP **109**, 103913 (2011); Vaidya Eq. (4)):

$$
\langle j_c\rangle = \theta_{SH}\,\frac{2e}{\hbar}\,j_{s0}\,\frac{\lambda_N}{d_N}\tanh\frac{d_N}{2\lambda_N},\qquad V = \frac{\langle j_c\rangle L}{\sigma_N} .
$$

The ISHE vanishes when the spin current flows along its polarization (n ∥ s): a magnet ordered along z needs a
side contact. Every step is one function in `src/qinetic/experiments/photocurrent_detection.py`, whose docstring
states the conventions.

**6. Why the number is tiny.** The Aharonov–Casher vertex is relativistic: compared with the Zeeman coupling of the
same light it is of order Ja/(ħc) ≈ 10⁻⁶ (`ac_to_zeeman_ratio`). A magnetoelectric vertex (electric dipole,
`coupling = "dipole"`, for example exchange striction as in lesson 3.3) gives measurable numbers through the same
chain (`examples/experiments/photocurrent_detection.py`).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]` | breathing kagome, S = 1, up triangle of side 1 + δ (δ = 0.03) | the breathing breaks inversion: needed for a DC current |
| `[[interaction]]` × 4 | J<sub>±</sub> and D<sub>±</sub> on the two bond shells (η = 2) | ferromagnetic: J < 0 in Qinetic's +J S·S |
| `[field]` | `Bz = 0.01` meV | a small gap makes the order stable |
| `[units]` | `length_A = 3.512` (Lu₂V₂O₇), `layer_spacing_A = 4.06` | set the SI size of the current |
| `[[experiment]] type = "photodetector"` | `omega` (photon energy, meV), `T` (K), `gamma` (magnon damping, meV), `E0_V_per_m` (peak field), `pol_angle` (°) | 0.15 meV = 36 GHz, 1 meV = 242 GHz |
| `coupling` | `"ac"` (default) or `"dipole"` with `dipole` in C m | |
| `pt_length_mm` | distance between the voltage leads | the Pt constants, the side contact, an illuminated length of 20 µm and σ<sub>m</sub> = 3.7 × 10⁵ S/m, λ<sub>m</sub> = 9.4 µm are fixed by the set-up |

## ▶️ Run it

```bash
qkt check tutorials/16_thz_photodetection/input.toml
qkt run tutorials/16_thz_photodetection/input.toml -o results/tutorial_16      # about 2 s
python tutorials/16_thz_photodetection/check.py results/tutorial_16
```

**What `qkt check` tells you:** `chern : -1, +0, +1` and `magnons : gap = 0.01, top of the band = 7.04923`: three
topological bands, gapped by the field.

**What the experiment files hold:**

```
--- experiment_1_photodetector.json
  omega (3,) = [0.15 0.5  1.  ]
  J_code (3,) = [ 0.118834  0.072989 -0.078225]
  V_ISHE (3,) = [-2.286433e-19 -1.404345e-19  1.505085e-19]
--- experiment_2_photodetector.json
  omega (1,) = [0.15]
  J_code (1,) = [0.118834]
  V_ISHE (1,) = [-9.145734e-19]
--- experiment_3_photodetector.json
  omega (1,) = [0.15]
  J_code (1,) = [0.118834]
  V_ISHE (1,) = [-4.572867e-19]
```

10⁻¹⁹ V at 1 MV/m: step 6 in numbers. `J_code` is per unit engine amplitude, so it does not change with the field
or the leads; V does.

**What to look at in `experiment_1_photodetector.png`:** |V| against photon energy.

![ISHE voltage vs photon energy](../../docs/images/tutorial_16_experiment_1_photodetector.png)

## 🐍 The same from Python

```python
from qinetic.experiments import photocurrent_detection as PD

print(PD.LAMBDA_AC_PER_G)        # the Aharonov-Casher constant per g (m^-1 per V/m)
help(PD.PtDetector)              # Pt constants of Vaidya et al. (defaults), back-flow, ISHE
help(PD.detect)                  # the chain of steps 3-5, as qkt run calls it
```

## 📏 Convergence and common mistakes

* **`N` and `gamma`.** The photocurrent is a resonant sum with a magnon damping γ; the k grid must resolve the
  resonances of width γ. N = 60 with γ = 0.04 meV is enough below 1 meV; the band-edge resonances of exercise 4
  need a finer grid for converged peak heights.
* **Field convention.** `E0_V_per_m` is the peak field of the linear wave, E₀ = 2a<sub>E</sub>.
* **The AC phase rotates the polarization by 90°:** the current driven by light along x is that of a vector
  potential along −y.
* **Back-flow conventions** differ between papers (next section): here they change V by 3 × 10⁻⁶ only.

## 🧪 From the model to a real experiment

Vaidya *et al.* detected sub-THz spin pumping from an insulating antiferromagnet (MnF₂) into Pt, with the detector of step 5. A magnon
photocurrent would add to the same voltage but is six orders of magnitude too small with the Aharonov–Casher
vertex. Materials with a large magnetoelectric coupling (multiferroics, exchange-striction magnets) are where to
look; the same input with `coupling = "dipole"` estimates them.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | Eq. (4) |
|---|---|---|
| V(2E₀)/V(E₀) | 4 | 4 (V ∝ B⊥², i.e. ∝ field²) |
| V(2L)/V(L) | 2 | 2 (V ∝ L) |
| V/J over three photon energies | constant to 2e-16 | linear detector |
| V at 0.15 meV | −2.28643e-19 V | −2.28643e-19 V (back-flow and ISHE factors of Eq. 4) |

**Back-flow convention.** Eq. (4) uses r_N = 2λ coth(d_N/2λ)/σ, so G_s r_N = 0.087 for these numbers. Tserkovnyak's
form with coth(d_N/λ) gives 0.078. The package follows Eq. (4). In this set-up the magnon side limits the injection
(σ_m/λ_m ≈ 4×10¹⁰ S/m² ≪ G_eff ≈ 10¹⁴ S/m²), so the two conventions change V by only 3e-6. The spin-pumping
measurement itself (25 nV, g_r from Eq. 4, and the lead distance L ≈ 0.1 mm that it implies) is checked in
`benchmarks/vaidya2020_subthz_spin_pumping_pt` with the Python interface.

```
V(2 E0) / V(E0)                                    4             4  ok   (Eq. (4): V ~ (field)^2)
V(2 L) / V(L)                                      2             2  ok   (Eq. (4): V ~ L)
spread of V / J over 3 photon energies   2.00195e-16             0  ok   (linear detector)
V_ISHE at 0.15 meV (V)                  -2.28643e-19  -2.28643e-19  ok   (Eq. (4) chain)
```

## ✍️ Exercises

1. **Field and leads.** Predict V for E₀ = 2 MV/m and for leads 2 mm apart, at 0.15 meV.
   <details><summary>Solution</summary>V ∝ E₀² and V ∝ L: 4 × (−2.286433 × 10⁻¹⁹) = −9.145734 × 10⁻¹⁹ V and
   2 × (−2.286433 × 10⁻¹⁹) = −4.572867 × 10⁻¹⁹ V, as tables 2 and 3 give.</details>
2. **Rotate the polarization by 90°.** `pol_angle = 90.0` in table 1.
   <details><summary>Solution</summary>Every sign flips (J<sub>code</sub> = −0.118834, −0.072989, +0.078225; V = +2.286 × 10⁻¹⁹ V
   at 0.15 meV). A second-order response E<sub>a</sub>E<sub>b</sub> with no polarization-independent part goes as cos 2θ and
   sin 2θ, both odd under θ → θ + 90°.</details>
3. **45°.** `pol_angle = 45.0`.
   <details><summary>Solution</summary>J<sub>code</sub> = 0.001198, −0.007715, −0.023605: the cos 2θ part vanishes and only
   the sin 2θ part is left. It is 1 % of the 0° signal at 0.15 meV, 10 % at 0.5 meV and 30 % at 1 meV: the magnetic point group of
   the ordered, DMI-coupled lattice allows this second part.</details>
4. **The spectrum.** `omega = { start = 0.1, stop = 7.0, num = 30 }`.
   <details><summary>Solution</summary>V changes sign three times: between 0.58 and 0.81 meV, between 1.77 and
   2.00 meV, and between 4.86 and 5.10 meV. The largest |V| is 1.97 × 10⁻¹⁷ V at 3.43 meV, about 86 times the 0.15 meV
   value: resonant interband transitions inside the band (top at 7.05 meV) dominate. Check convergence in N before
   reading peak heights.</details>

## 🔗 What comes next

* [Lesson 3.11](../55_brillouin_light_scattering): light scattered by magnons.
* [Lesson 4.5](../42_spin_pumping_ishe): spin pumping into Pt and the same ISHE detector.
* [Lesson 3.3](../07_light): the light-driven magnon currents themselves, and the exchange-striction vertex.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_16_bands.png)

**`experiment_1_photodetector.png`**: virtual experiment 1 (photodetector)

![virtual experiment 1 (photodetector)](../../docs/images/tutorial_16_experiment_1_photodetector.png)

**`experiment_2_photodetector.png`**: virtual experiment 2 (photodetector)

![virtual experiment 2 (photodetector)](../../docs/images/tutorial_16_experiment_2_photodetector.png)

**`experiment_3_photodetector.png`**: virtual experiment 3 (photodetector)

![virtual experiment 3 (photodetector)](../../docs/images/tutorial_16_experiment_3_photodetector.png)
<!-- /figures -->
