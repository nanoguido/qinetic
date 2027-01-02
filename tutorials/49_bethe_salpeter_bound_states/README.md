# 49 · Two-particle problems: Bethe–Salpeter bound states, Raman, excitons and RPA

> **Lesson 4.11** · level 4, interactions and collisions · ⏱ 75 minutes · 🔗 magnons + ⚡ electrons
> **Before:** [lesson 4.10](../48_surface_interface_accumulation) (accumulation at surfaces and interfaces) · **Next:** [lesson 4.12](../50_finite_frequency) (finite frequency)

## 🎯 What you will learn

* to go from one quasiparticle to two: the two-particle (Bethe–Salpeter, ladder) equation as a T-matrix;
* exact two-magnon bound states of ferromagnets (Bethe, Wortis, single-ion anisotropy);
* how final-state interactions move the two-magnon Raman line of an antiferromagnet;
* excitons of 2D semiconductors (hydrogen, Rytova–Keldysh, Dirac), their valley selection rules, Berry curvature
  and valley Hall effect;
* the RPA bubble sum: Stoner and Néel instabilities, the 2D plasmon.

**Publications:** H. Bethe, Z. Phys. **71**, 205 (1931); M. Wortis, Phys. Rev. **132**, 85 (1963); A. V. Chubukov and
D. M. Frenkel, Phys. Rev. B **52**, 9760 (1995) [CF]; W. Yao and Q. Niu, Phys. Rev. Lett. **101**, 106401 (2008) [YN];
F. Stern, Phys. Rev. Lett. **18**, 546 (1967).

## 📐 The physics, step by step

*Textbook background:* the ladder (T-matrix) and RPA sums in A. L. Fetter and J. D. Walecka, *Quantum Theory of
Many-Particle Systems* (McGraw-Hill, 1971); the electron liquid and plasmons in G. F. Giuliani and G. Vignale,
*Quantum Theory of the Electron Liquid* (Cambridge, 2005).

**1. The two-particle problem.** Two quasiparticles with total momentum K and a pair interaction M scatter
repeatedly. Summing the ladder gives the T-matrix T = M + M G(E) T, with G the two-particle Green function of the
non-interacting pair; bound states are the poles of T outside the two-particle continuum:

$$
\det\big[1 - 2\,G(E)\,M\big] = 0 .
$$

**2. Two magnons of a ferromagnet** (`FerromagnetTwoMagnon`). For the XXZ ferromagnet with single-ion anisotropy D the
two-magnon sector is solved exactly. The kernel is the four-magnon vertex of lesson 4.2 plus the exact kinematic
correction: hopping onto an occupied site has amplitude −J√(S(2S−1)) instead of the boson value −JS√2. Results:
* S = ½ chain: Bethe's bound state E<sub>b</sub>(K) = JS(1 − cos K) (Bethe 1931); with XXZ anisotropy Δ,
  E<sub>b</sub> = J(Δ² − cos²(K/2))/Δ;
* S ≥ 1 with D: an extra single-ion bound state (Wortis 1963; R. Silberglitt and J. B. Torrance, Phys. Rev. B **2**,
  772 (1970));
* square lattice: bound states split off near the zone boundary; at K = (π, π), two at 2zJS − J (Wortis 1963).

**3. Two-magnon Raman (B1g)** of the square-lattice Néel antiferromagnet (`SquareAFMRaman`): linear spin waves plus the
ladder sum of the final-state interaction,

$$
R(\omega) \propto -\operatorname{Im}\frac{I(\omega)}{1+I(\omega)/4S},
$$

with I the bare pair bubble of the B1g vertex (CF Eqs. (40)–(47); C. M. Canali and S. M. Girvin, Phys. Rev. B **45**,
7127 (1992)). The attraction moves the peak from the bare van Hove edge 8JS down to ≈ 2.8 J at S = ½.

**4. Excitons** (`IsotropicExcitons`). An electron–hole pair of a massive Dirac (hBN/TMD-like) or parabolic two-band
model, bound by a Coulomb or Rytova–Keldysh interaction (L. V. Keldysh, JETP Lett. **29**, 658 (1979)), solved per
angular momentum m with the Bloch form factors. In the parabolic limit the 2D hydrogen series is
E<sub>n</sub> = −Ry*/(n − ½)² (M. Shinada and S. Sugano, J. Phys. Soc. Jpn. **21**, 1936 (1966)). Optical weights
follow the valley selection rules: σ<sup>τ</sup> couples to s excitons, σ<sup>−τ</sup> to d excitons (m = −2τ)
(W. Yao, D. Xiao and Q. Niu, Phys. Rev. B **77**, 235406 (2008)); the Berry phase splits 2p(±1) (J. Zhou, W.-Y. Shan,
W. Yao and D. Xiao, Phys. Rev. Lett. **115**, 166803 (2015)).

**5. Exciton Berry curvature and the exciton Hall effect** (`FiniteMomentumExcitons`). An exciton moving with
centre-of-mass momentum **Q** carries a Berry curvature Ω<sub>X</sub>(**Q**), inherited from the electron and hole
bands and averaged over its envelope (YN Eq. (1)). A force on the exciton then gives an anomalous velocity
−**Q̇** × Ω<sub>X</sub>, opposite in the two valleys: an exciton valley Hall current. Ω<sub>X</sub> is computed from
gauge-invariant Wilson loops of the finite-Q exciton states (T. Fukui, Y. Hatsugai and H. Suzuki, J. Phys. Soc. Jpn.
**74**, 1674 (2005)).

**6. RPA.** Summing the bubbles of a contact (Hubbard U) or Coulomb interaction,

$$
\chi(\mathbf q,\omega) = \frac{\chi_0(\mathbf q,\omega)}{1 - U\chi_0(\mathbf q,\omega)},
$$

diverges at Uχ₀ = 1: the Stoner instability at q → 0 (E. C. Stoner, Proc. R. Soc. A **165**, 372 (1938)) and the Néel
instability at (π, π) (J. E. Hirsch, Phys. Rev. B **31**, 4403 (1985)). With v<sub>q</sub> = 2πe²/εq the zero of
1 − v<sub>q</sub>Re χ₀(q, ω) is the 2D plasmon, ω<sub>p</sub> → √(2πne²q/εm) as q → 0 (Stern 1967).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 0.5` | |
| `[lattice]` | square lattice, one site, `spins = [1]` | |
| `[[interaction]]` heisenberg | `J = -1.0`, `shell = 1` | ferromagnetic, \|J\| = 1 |
| `[output]` | `plots = true` | |

`FerromagnetTwoMagnon.from_config` reads this file (panel b). The chain, the Raman, exciton and RPA models are set in
`check.py`.

## ▶️ Run it

```bash
qkt check tutorials/49_bethe_salpeter_bound_states/input.toml     # the square-lattice ferromagnet
python tutorials/49_bethe_salpeter_bound_states/check.py results/tutorial_49   # ~4 min on 12 cores (Raman meshes n = 600 and 300)
```

**What `check.py` prints** (excerpt; the exciton Hall table comes first):

```
[    29 s] Raman peaks (J): CF vertex 2.818462290218923  LSWT vertex 2.8142106936603786
[    32 s] Raman peak / 4J, mesh n = 300 / 600, dispersion integral: 0.7046203637494692 0.7046155725547307 0.704620361701485
...
two-magnon spectrum vs exact diagonalization, 12, S = 0.5, D = 0: max dev     3.64555e-11        0  ok   (spin ED)
chain S = 1/2, E_b(K = 1 pi)                                                            1        1  ok   (Bethe 1931)
square lattice (input.toml), K = (pi, pi): two bound states at 2zJS - J       8.88178e-16        0  ok
B1g peak with final-state interactions, S = 1/2 (CF vertex / LSWT vertex)   2.818 J / 2.814 J     ok
2D hydrogen, 2s: E / Ry*                                                        -0.444445  -0.444444  ok   (-1/(n - 1/2)^2)
2p(+1) - 2p(-1) splitting in valley K (Berry phase)                           +0.0704 Ry*          ok   (Zhou et al. 2015)
Neel: U_c = 1/chi0_s(pi, pi) at half filling, T = 0.1                             1.47745    1.47745  ok
exciton Hall section (check_exciton_hall.py)                                     all pass             ok

all checks pass
```


![Bethe-Salpeter bound states and RPA](../../docs/images/tutorial_49_bethe_salpeter.png)

**What to look at.** (a) Chain: two-magnon continuum, Bethe's bound state (S = ½) and the two bound states of S = 1
with D = 0.5 J. (b) Square lattice: bound states split off near the zone boundary. (c) B1g Raman line, bare and with
final-state interactions. (d) Dirac excitons of one valley: the s series in σ+. σ− reaches only the m = −2 channel
(weak, scaled up); its first d exciton, n = 3, merges with the band edge. (e) 2D plasmon. (f) RPA U<sub>c</sub>(T),
Stoner and Néel.

## 🐍 The same from Python

```python
import numpy as np
from qinetic.engines import bethe_salpeter as BS
from qinetic.inputs import config as C

fm = BS.FerromagnetTwoMagnon.from_config(C.load("tutorials/49_bethe_salpeter_bound_states/input.toml"), d=2)
print(fm.bound_states((np.pi, np.pi)), fm.continuum((np.pi, np.pi)))    # [3. 3.] (4.0, 4.0)
chain = BS.FerromagnetTwoMagnon(d=1, S=0.5)                             # or (d=1, S=1, J=1, Delta=1, D=0.5)
print(chain.bound_states(np.pi / 2))                                    # [0.5]
# R = BS.SquareAFMRaman(S=0.5, J=1.0); R.intensity(w), R.peak()
# X = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=2.0, r0=0.0, valley=+1); E, a, k, w = X.solve(m=0)
# BS.lindhard_static(e_k, e_kq, mu, T); BS.ElectronGas2D().plasmon(q)
# F = BS.FiniteMomentumExcitons(X, N=40, n_phi=24); Omega, E_Q = F.berry_curvature([Qx, Qy])
```

## 📏 Convergence and common mistakes

* **Where the peak of the Raman line sits depends on how the ladder is treated.** Summed exactly at S = ½ (this lesson)
  it is at 2.82 J. Chubukov and Frenkel expand in 1/S and find 2.78 J (their Eq. 49). The published values range from
  2.7 J (Parkinson) to 2.92 J (Canali–Girvin), so `check.py` asks only for a peak inside this range. The numerical
  reference is the one-dimensional CF integral, Eq. (47), which the mesh reproduces to 7·10⁻⁶.
* **Bound states near the continuum** have long tails: `bound_states(K, n=...)` needs larger meshes where E<sub>b</sub>
  approaches the continuum edge (in 3D use `n=400`).
* **Truncated Holstein–Primakoff.** `vertex="hp"` drops the kinematic correction; its bound states differ from the
  exact ones at small S.
* **Exciton basis.** The radial k mesh (`solve(m, N)`) must resolve the Bohr radius and extend beyond it; the Dirac 1s
  state approaches the hydrogen value only as α → 0.

## 🧪 From the model to a material

Two-magnon bound states appear in the far-infrared and neutron spectra of anisotropic ferromagnetic chains, and the
B1g two-magnon line at ≈ 2.8 J is the classic Raman signature of the cuprate parent compounds (for J ≈ 0.13 eV,
2.8 J is about 2900 cm⁻¹). The
exciton models with r₀ of a few nm describe monolayer TMDs (MoS₂, WSe₂), whose s series is non-hydrogenic
(exercise 3); lesson 3.14 turns them into absorption spectra, lesson 3.13 turns the plasmon into an EELS spectrum.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| HP four-magnon vertex | identical to `FerromagnetQuartic` | lesson 4.2 |
| two-magnon spectra: 12-site chain (S = 1/2), 8-site chain (S = 1, D = 0.5 J), 4×4 (S = 1/2) | spin ED to 4·10⁻¹¹ | exact diagonalization in the spin basis |
| chain S = 1/2, bound state E_b(K) at K = π/2, 2π/3, π | 0.5, 0.75, 1 (exact) | Bethe (1931): JS(1 − cos K) |
| chain S = 1/2, XXZ Δ = 1.5, E_b(π/2) | 1.16667 | J(Δ² − cos² K/2)/Δ |
| chain S = 1, 3/2 with D: bound-state energies | T-matrix = Wortis cubic to 10⁻¹⁴ | Wortis (1963); Silberglitt–Torrance (1970) |
| square lattice, K = (π, π) | two bound states at 2zJS − J | Wortis (1963) |
| square lattice, K = (3π/4)(1, 1): T-matrix vs 32×32 lattice | 1.4·10⁻⁸ | finite lattice |
| B1g pair density, 0.2 < ω̄ < 0.99 | 3·10⁻⁴ (mesh n = 600) | CF Eq. (46) |
| B1g peak with final-state interactions, ω̄ = ω/8JS | 0.704616 (2D mesh, n = 600) | 0.704620 (CF Eq. (47), 1D integral) |
| B1g peak, S = 1/2 (CF / LSWT vertex) | 2.818 J / 2.814 J | 2.7 J Parkinson; 2.78 J CF Eq. (49); 2.92 J Canali–Girvin |
| bare B1g spectrum | divergence at 4J | CF Eq. (40) |
| 2D hydrogen: 1s, 2s, 3s, 2p, 3d | −4, −0.4444, −0.16, −0.4444, −0.16 Ry* (≤ 10⁻⁵) | −1/(n − ½)² |
| \|ψ₁ₛ(0)\|² πa*², oscillator strength 2s/1s | 8, 1/27 | Shinada–Sugano (1966) |
| massive Dirac 1s / 4Ry*, α = 0.4 … 0.0125 | 0.959 → 0.9995 | parabolic (hydrogen) limit |
| 2p(+1) − 2p(−1) splitting, valley K (α = 0.5) | +0.070 Ry* | Berry-phase splitting, Zhou *et al.* (2015) |
| interband circular polarization η(k), both valleys | 3·10⁻¹⁶ | Yao, Xiao and Niu (2008) |
| valley K: σ+ couples only to s, σ− only to d (m = −2) | exact | Xiao *et al.* (2012) |
| Rytova–Keldysh, r₀ = 2.5a*: 1s, 2s | −0.164049, −0.0503135 Ry* | independent real-space solver (H₀ − Y₀), 2·10⁻⁶ |
| Stoner χ₀ˢ, filling 0.6, T = 0.1 | 0.139685 | ∫ρ(−f′), exact DOS |
| Stoner U_c | 7.15898 (RPA = mean field) | lesson 4.15 |
| Néel U_c, half filling, T = 0.1 | 1.47745 | 1 = U∫ρ tanh(ε/2T)/2ε (Hirsch 1985) |
| 2D plasmon, q = 0.01 … 0.3 k_F | 1.3·10⁻¹¹ | Stern (1967) closed form |
| ω_p(q)/√(2πnq/εm), q → 0 | 1 | Stern (1967) |

"Xiao *et al.* (2012)" is D. Xiao, G.-B. Liu, W. Feng, X. Xu and W. Yao, Phys. Rev. Lett. **108**, 196802 (2012).

<details><summary><b>Exciton Berry curvature and the exciton Hall effect</b> (<code>check_exciton_hall.py</code>, ~1 min; <code>check.py</code> runs it too)</summary>

```bash
python tutorials/49_bethe_salpeter_bound_states/check_exciton_hall.py results/tutorial_49
```

The massive Dirac excitons of panel (d) (α = e²/εħv = 0.5), 1s state, units Δ = v = ħ = 1. The electron carries
the fraction α_e = m_e/M of Q, the hole the rest (½ each here).

![Exciton Berry curvature, dispersion and valley Hall coefficient](../../docs/images/tutorial_49_exciton_hall.png)

(a) Ω_X(Q) in the two valleys, exact and the band term of YN Eq. (1) (band curvatures weighted by |F_Q(k)|²); the
difference is the Q dependence of the envelope. (b) Exciton dispersion. (c) Valley Hall coefficient per exciton,
(σ_K − σ_K′)/n_X, for a gas with fugacity ζ = 0.1.

| quantity (`check_exciton_hall.py`) | Qinetic | reference |
|---|---|---|
| finite-Q BSE at Q = 0: 1s, 2p(−1), 2s, 2p(+1) | to 5·10⁻⁶ | radial BSE of `check.py` |
| conduction-band curvature, plaquette | −1.06725 | −τv²Δ/4d³ = −1.06725 |
| Ω_X(Q = 0) | −0.793126 | YN Eq. (1) band term −0.793127 (envelope terms vanish at Q = 0) |
| Ω_X(0.2) / band term | −0.7468 / −0.7557 | envelope terms: 1 % at Q = 0.2, 4 % at Q = 0.4 |
| random gauge of every Bloch state | 2·10⁻¹² | Wilson loop: gauge invariant |
| valley K′ / K | −1 | time reversal (valley-odd) |
| flux of the band term (Q = 0 envelope) / 2π | −1.0002 | −τ: two half-quantized Dirac fluxes |
| cold gas: σ_K / (n_X Ω_X(0)), T = 0.002Δ | 0.993 | YN: J = F × (1/ħ)∫ f Ω_X |
| exciton mass from E(Q), small Q | 1.205 | free pair m_e + m_h = 1 (reported, not checked) |

The curvature belongs to the exciton band, not to the band edges alone. At Q = 0 it is ¼(Ω_e + Ω_h) for equal
masses, averaged over the 1s envelope: −0.79 instead of the band-edge value ¼(Ω_e + Ω_h)(k = 0) = −1, because the
envelope spreads over k ~ 1/a*. The total Hall response of both valleys vanishes; the valley Hall
response does not.
</details>

## ✍️ Exercises

1. **Bethe's bound state.** Compute E<sub>b</sub>(K) of the S = ½ chain at K = π/3, π/2, 2π/3 and π, and the XXZ bound
   state at K = π/2 for Δ = 1, 1.5 and 2.
   <details><summary>Solution</summary>

| K | E<sub>b</sub> | JS(1 − cos K) | continuum |
|---|---|---|---|
| π/3 | 0.25 | 0.25 | 0.268 … 3.732 |
| π/2 | 0.5 | 0.5 | 0.586 … 3.414 |
| 2π/3 | 0.75 | 0.75 | 1 … 3 |
| π | 1 | 1 | 2 (a point) |

The bound state lies below the continuum at every K ≠ 0 and splits off furthest at the zone boundary. XXZ at
K = π/2: E<sub>b</sub> = 0.5, 1.16667 and 1.75 for Δ = 1, 1.5 and 2, equal to J(Δ² − cos²(K/2))/Δ.

</details>

2. **Single-ion bound states.** For the S = 1 chain at K = π, compare D = 0, 0.5 and 1. How many bound states, and
   where?
   <details><summary>Solution</summary>

| D | bound states at K = π | continuum |
|---|---|---|
| 0 | 3 | 4 |
| 0.5 | 4, 4 | 5 |
| 1 | 4, 5 | 6 |

At D = 0 there is the exchange bound state, 1 below the continuum. The anisotropy moves the continuum up by 2D and
the exchange bound state with it (3 + 2D), and it adds a second, single-ion bound state (Wortis; Silberglitt and
Torrance), here at 4 for both D. At D = 0.5 the two happen to coincide.

</details>

3. **A screened exciton.** For the parabolic model, compute the 1s and 2s energies for r₀ = 0, 1, 2.5 and 5 a*. Why
   does the ratio 1s/2s drop below the hydrogen value 9?
   <details><summary>Solution</summary>

| r₀ (a*) | 1s (Ry*) | 2s (Ry*) | 1s/2s |
|---|---|---|---|
| 0 | −4.000000 | −0.444445 | 9.0000 |
| 1 | −1.535890 | −0.311121 | 4.9366 |
| 2.5 | −0.976390 | −0.250998 | 3.8900 |
| 5 | −0.656197 | −0.201254 | 3.2605 |

r₀ = 0 is the 2D hydrogen series (−4, −4/9). The Rytova–Keldysh potential is weaker than Coulomb at r < r₀, where the
compact 1s state lives; the larger 2s state feels mostly the Coulomb tail. So 1s loses much more binding than 2s, and
the ratio falls below 9: the non-hydrogenic series of 2D semiconductors.

</details>

4. **RPA instabilities.** Compute the Néel U<sub>c</sub> at half filling for T = 0.05, 0.1, 0.2 and the Stoner
   U<sub>c</sub> at T = 0.1 for fillings 0.3, 0.6, 0.9.
   <details><summary>Solution</summary>

Néel at half filling: U<sub>c</sub> = 1.14722, 1.47745 and 1.97519 at T = 0.05, 0.1 and 0.2: it falls as T falls: the nested
Fermi surface makes χ₀(π, π) grow without bound as T → 0. Stoner at T = 0.1:
U<sub>c</sub> = 9.75489, 7.15898 and 4.29716 at fillings 0.3, 0.6 and 0.9, that is 1/χ₀ˢ, the inverse of the
thermally smeared density of states at the Fermi level, which grows with filling in this range.

</details>


## 🔗 What comes next

* [Lesson 4.12](../50_finite_frequency): the two-magnon continuum and its final-state interactions at finite frequency.
* [Lesson 3.14](../57_optics_raman_stm): exciton absorbance and two-magnon Raman in laboratory units.
* [Lesson 4.15](../31_mean_field_bcs_hubbard): the mean-field side of the Stoner and Néel instabilities.
