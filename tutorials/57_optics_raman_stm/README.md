# 57 · Lab spectra of bound states and superconductors: absorption, Raman, STM

> **Lesson 3.14** · level 3, nonlinear, light, lab · ⏱ 60 minutes · 🔬 virtual experiment (⚡ electrons, 🧲 magnons, 🌀 superconductors)
> **Before:** [lesson 3.13](../56_eels_plasmons) (virtual EELS) · **Next:** [lesson 3.15](../58_phonon_transport_experiments) (phonon transport experiments)

## 🎯 What you will learn

* how the excitons of a 2D semiconductor become an absorbance spectrum, and why circular light picks a valley;
* how the two-magnon bound states of an antiferromagnet become a Raman spectrum in cm⁻¹, with Stokes and
  anti-Stokes thermal factors;
* how a tunnelling microscope sees a superconducting gap: dI/dV as the density of states smeared by the Fermi
  window;
* to compare each spectrum with its classic closed form: Elliott, detailed balance, BCS and Dynes.

**References:** M. Shinada and S. Sugano, J. Phys. Soc. Jpn. **21**, 1936 (1966) (2D Elliott formula); W. Yao, D. Xiao
and Q. Niu, PRB **77**, 235406 (2008); D. Xiao *et al.*, PRL **108**, 196802 (2012) (MoS₂ k·p); T. C. Berkelbach,
M. S. Hybertsen and D. R. Reichman, PRB **88**, 045318 (2013) (MoS₂ excitons, r₀); A. V. Chubukov and D. M. Frenkel,
PRB **52**, 9760 (1995) (B1g Raman); R. C. Dynes, V. Narayanamurti and J. P. Garno, PRL **41**, 1509 (1978); J. Bardeen,
L. N. Cooper and J. R. Schrieffer, Phys. Rev. **108**, 1175 (1957).

## 📐 The physics, from bound states to the three spectra

**1. Absorbance of a 2D layer.** A sheet of optical conductivity σ(ω), thin compared with the wavelength, absorbs a
fraction (valid for A ≪ 1)

$$
A(\omega) = \frac{\mathrm{Re}\,\sigma(\omega)}{\varepsilon_0 c} = 4\pi\alpha\,\frac{\mathrm{Re}\,\sigma(\omega)}{e^2/\hbar} .
$$

Re σ comes from the Bethe–Salpeter excitons of `IsotropicExcitons` (lesson 4.11): each bound state n and each state
of the discretized continuum contributes a Lorentzian line with the oscillator strength |ψ<sub>n</sub>(r = 0)|². For a
parabolic band and a Coulomb interaction the result is the 2D Elliott formula (Shinada and Sugano 1966; H. Haug and
S. W. Koch, *Quantum Theory of the Optical and Electronic Properties of Semiconductors*, 5th ed. (2009), chapter on
excitons):

$$
E_n = E_g - \frac{\mathrm{Ry}^*}{(n-\tfrac12)^2},\qquad |\psi_n(0)|^2 = \frac{1}{\pi a^{*2}(n-\tfrac12)^3},\qquad
\text{continuum} \propto \frac{2}{1+e^{-2\pi/\sqrt{(\omega-E_g)/\mathrm{Ry}^*}}} .
$$

In a massive Dirac valley (MoS₂-like) circular light σ<sup>τ</sup> couples to the s excitons of valley τ (Yao, Xiao and
Niu 2008); without interactions Re σ/(e²/ħ) = (1/16)(1 ± Δ/ω)².

**2. Two-magnon Raman.** In a square-lattice antiferromagnet, light flips two neighbouring spins: the B1g spectrum is a two-magnon density of states reshaped by the magnon–magnon
interaction, peaked near 2.8 J (Chubukov and Frenkel 1995; the package finds 2.818 J). `SquareAFMRaman` computes it with a ladder
(Bethe–Salpeter) sum. The lab spectrum adds the thermal factors and the instrument line:

$$
I_S(\omega) \propto [n_B(\omega)+1]\,R(\omega),\qquad I_{AS}(\omega) \propto n_B(\omega)\,R(\omega)
\quad\Rightarrow\quad \frac{I_{AS}}{I_S} = e^{-\hbar\omega/k_BT},
$$

with ω in cm⁻¹ (1 meV = 8.0655 cm⁻¹).

**3. STM.** The tunnelling current between a normal tip and the sample gives (M. Tinkham, *Introduction to
Superconductivity*, 2nd ed. (1996), Ch. 3)

$$
\frac{dI}{dV}(V) \propto \int N_s(E)\,\big[-f'(E-eV)\big]\,dE .
$$

N<sub>s</sub> is either the lattice BCS mean field of lesson 4.15 (each Bogoliubov level broadened by Γ) or the Dynes
formula (Dynes *et al.* 1978)

$$
\frac{N_s(E)}{N_n} = \left|\mathrm{Re}\,\frac{E+i\Gamma}{\sqrt{(E+i\Gamma)^2-\Delta^2}}\right| .
$$

At zero bias the BCS density of states gives the closed series G(0)/G<sub>N</sub> = 2(Δ/T)Σ<sub>n</sub>(−1)ⁿ⁺¹nK₁(nΔ/T). The
conventions are in `src/qinetic/experiments/optical.py` and `stm.py`.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | square-lattice Hubbard model, kinetic part, `mu = -1.0` (filling about 0.6) | U = −1.5 (attractive) is set in `check.py` |
| `[lattice]` | two orbitals at the same site: spin up and spin down | |
| `[[hopping]]` | t = 1 for both spins | units of t |
| `[charges]` | `charge = [1, 1]`, `sz = [0.5, -0.5]` | |

This is the superconductor of the STM part. The exciton models (2D Elliott, free Dirac valley, MoS₂-like) and the
magnon model (J = 130 meV, 300 K, 40 cm⁻¹ instrument line) are set in `check.py`.

## ▶️ Run it

```bash
qkt check tutorials/57_optics_raman_stm/input.toml
python tutorials/57_optics_raman_stm/check.py results/tutorial_57      # about 1 min
```

**What `qkt check` tells you:**

```
fermions   : mu = -1; energies measured from mu (bottom of the bands -3)
bands      : -3 to 5 from mu; mu crosses a band (metal)
chern      : n/a, n/a  (increasing energy; n/a: the band touches another one somewhere on the grid)
```

The n/a is expected: the spin-up and spin-down bands coincide.

**What to look at in the figure:** (a) the σ⁺ absorbance of one MoS₂-like valley, free-standing (no screening by a
substrate), 50 meV lines: the 1s, 2s, 3s excitons and the continuum. The thin-sheet formula assumes A ≪ 1, so read
the 1s peak as an upper bound. (b) The two-magnon B1g line for J = 130 meV (log scale): anti-Stokes is
e<sup>−ħω/kT</sup> ≈ 10⁻⁶ weaker at 300 K. (c) The lattice BCS DOS against Dynes (Γ = 0.2Δ), and dI/dV at T = 0.1 T<sub>c</sub>.

![Absorption, Raman and STM spectra](../../docs/images/tutorial_57_optics_stm.png)

## 🐍 The same from Python

```python
from qinetic.experiments import optical as OP, stm as ST
from qinetic.engines import bethe_salpeter as BS

D, v = OP.a_u(Delta_eV=1.66, hbar_v_eVA=3.51)                   # to atomic units
X = BS.IsotropicExcitons("dirac", Delta=D, v=v, eps=1.0, r0=41.47 / OP.BOHR_A)
A, sigma = OP.absorbance(X, omega_au, pol=+1, gamma=0.05 / OP.HARTREE_EV)
I_S, I_AS = OP.raman_spectrum(BS.SquareAFMRaman(), shift_cm, J_meV=130, T_K=300, fwhm=40)
G = ST.conductance(V, E, ST.dynes_dos(E, Delta, Gamma), T)      # or ST.bdg_dos(meanfield_model, E, Gamma, k)
print(ST.zero_bias_bcs(1.0, 1 / 3))                             # G(0)/G_N at T = Delta/3: 0.225725
```

## 📏 Convergence and common mistakes

* **Exciton continuum.** The continuum is discretized (`N` states); the lines must be broader than their spacing
  near the edge, or the Sommerfeld factor shows up as ripples.
* **Absorbance above a few percent.** A = Re σ/ε₀c is the thin-sheet limit; a real film needs the reflection and the
  substrate (Fresnel).
* **Raman units.** Shifts in cm⁻¹, temperatures in cm⁻¹ for the Bose factor (k<sub>B</sub> × 1 K = 0.695 cm⁻¹).
* **STM at finite T.** The coherence peak of dI/dV sits above Δ (1.08Δ at T = 0.1 T<sub>c</sub>): thermal smearing, not a
  larger gap.
* **Lattice vs Dynes.** The lattice DOS differs from Dynes by 1–2 % at the coherence peak: the normal DOS is not
  constant over a few Δ (van Hove point at E = 0, μ at −t).

## 🧪 From the model to a real experiment

The MoS₂-like 1s binding energy (0.550 eV, free-standing) matches the 0.54 eV of Berkelbach *et al.*; on a substrate
or in hBN, screening (`eps`, `r0`) lowers it. The two-magnon peak at 2.8 J is a common way to read J
of square-lattice antiferromagnets such as the cuprate parent compounds from a Raman spectrum (J ≈ 130 meV gives about 2956 cm⁻¹). In STM, Γ is fitted to
real gap spectra to absorb lifetime broadening; the thermal window at T = 0.1 T<sub>c</sub> already shifts the peak by 8 %.

## 📊 Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| Elliott spectrum at 1s, 2s, edge + 1 Ry*, edge + 4 Ry* | 50.966, 2.518, 2.0041, 1.9199 | same (≤ 3·10⁻⁵), Shinada–Sugano lines + Sommerfeld continuum |
| Re σ/(e²/ħ), free Dirac valley, σ±, ω = 1.5Δ, 2.5Δ | 0.16863, 0.12171, 0.007284, 0.02238 | (1/16)(1 ± Δ/ω)², Lorentzian-broadened, to 0.2 % |
| massless absorbance per valley and spin | 0.0057313 | πα/4 |
| MoS₂-like 1s binding energy | 0.550 eV | 0.54 eV, Berkelbach *et al.* (parabolic μ = 0.25 mₑ) |
| Raman I_AS/I_S e^{ħω/kT} − 1 | 4·10⁻¹⁶ | 0 (detailed balance) |
| Raman peak in the lab spectrum (40 cm⁻¹ line) | 2956 cm⁻¹ | 2.818 J × 130 meV = 2955 cm⁻¹ |
| 2Δ(0)/k_BT_c (lattice mean field) | 3.524 | 3.528 (BCS) |
| lattice N_s/N_n at E = 0, Δ, 2Δ (Γ = 0.2Δ) | 0.1957, 1.271, 1.133 | Dynes: 0.1961, 1.292, 1.147 |
| G(0)/G_N of the BCS DOS at T = Δ/3 | 0.225725 | series 2(Δ/T)Σ(−1)ⁿ⁺¹nK₁(nΔ/T) |
| dI/dV at eV = 0.5Δ, Δ, 1.5Δ | to 10⁻⁹ | quadrature of Dynes × thermal window |
| dI/dV coherence peak at T = 0.1 T_c | 1.08 Δ | above Δ by the thermal smearing |

The lattice DOS differs from Dynes by 1–2 % at the coherence peak: the normal DOS of the square lattice is not
constant over a few Δ (van Hove point at E = 0, the chemical potential at −t). The MoS₂ binding energy uses the
massive Dirac model (Bloch form factors, μ = 0.257 mₑ) and is compared loosely (10 %) with the parabolic model of
Berkelbach *et al.*

```
Elliott spectrum at 1s                                  50.9665      50.9665  ok   (Shinada-Sugano 1966 (2D hydrogen + Sommerfeld))
massless limit: absorbance per valley and spin       0.00573133   0.00573133  ok   (pi alpha / 4 (graphene: pi alpha for 4 flavours))
MoS2-like valley: 1s binding energy Delta - E_1s (eV)  0.550462         0.54  ok   (Berkelbach et al. 2013 (parabolic, mu = 0.25): 0.54 eV)
Raman: peak of the lab spectrum (cm^-1)                  2956.2      2955.21  ok   (SquareAFMRaman peak 2.818 J x J)
2 Delta(0) / k_B T_c                                     3.5242      3.52775  ok   (BCS 1957: 3.528)
G(0)/G_N, BCS DOS (closed form) at T = Delta/3         0.225725     0.225725  ok   (2 (Delta/T) sum (-1)^{n+1} n K_1(n Delta/T))
dI/dV coherence peak just above Delta (thermal smearing)    eV/Delta = 1.080  ok   (Tinkham Eq. (3.82))
```

## ✍️ Exercises

1. **Seeing anti-Stokes.** I<sub>AS</sub>/I<sub>S</sub> of the 2956 cm⁻¹ two-magnon peak at 300, 600 and 1000 K.
   <details><summary>Solution</summary>e<sup>−hcν̃/k<sub>B</sub>T</sup> = 6.97 × 10⁻⁷, 8.35 × 10⁻⁴, 1.42 × 10⁻². A magnon
   pair at 0.37 eV is frozen out even at 1000 K; anti-Stokes two-magnon scattering is essentially invisible.</details>
2. **The 2D Rydberg series.** With E<sub>n</sub> = −Ry*/(n − ½)², what is the ratio of the 1s to the 2s binding energy,
   and of their oscillator strengths?
   <details><summary>Solution</summary>(3/2)²/(1/2)² = 9 for the energies and (3/2)³/(1/2)³ = 27 for
   |ψ<sub>n</sub>(0)|². The check's Elliott spectrum, 50.97 at 1s and 2.52 at 2s, has a ratio of 20, lower than 27 because
   the 0.2 Ry* lines overlap the continuum and each other.</details>
3. **Zero-bias conductance.** G(0)/G<sub>N</sub> of the BCS density of states at T = Δ/2, Δ/3, Δ/5.
   <details><summary>Solution</summary><code>zero_bias_bcs</code>: 0.4736, 0.2257, 0.0401. It falls exponentially at low T: only thermally
   excited quasiparticles conduct inside the gap.</details>
4. **Dynes broadening.** N<sub>s</sub>(0)/N<sub>n</sub> and the height and position of the peak for Γ = 0.05Δ and 0.2Δ.
   <details><summary>Solution</summary>N(0) = Γ/√(Γ² + Δ²) = 0.0499 and 0.1961. The peak: 2.66 at |E| = 1.03Δ and 1.50
   at |E| = 1.14Δ (on a grid of step 5 × 10⁻⁴Δ). Without Γ the DOS diverges at E = Δ. A broad peak above Δ can be
   Γ, or T (exercise 3): fit both.</details>

## 🔗 What comes next

* [Lesson 3.15](../58_phonon_transport_experiments): thermal measurements of phonons.
* [Lesson 4.11](../49_bethe_salpeter_bound_states): the excitons and two-magnon bound states themselves.
* [Lesson 4.15](../31_mean_field_bcs_hubbard): the self-consistent BCS mean field used here.
