# 33 · Collisions between species: electron–magnon, magnon–phonon, magnon drag

> **Lesson 4.8** · level 4, interactions and collisions · ⏱ 50 minutes · 🔗 electrons + magnons + phonons
> **Before:** [lesson 4.7](../47_microscopic_lifetimes) (microscopic lifetimes) · **Next:** [lesson 4.9](../37_afm_collisions) (collisions in a Néel antiferromagnet)

## 🎯 What you will learn

* to scatter one species off another with the Fermi golden rule: an electron absorbs a magnon, a magnon emits a
  phonon;
* where the coupling vertices come from (s-d exchange, exchange striction) and what they conserve;
* to build the linearized collision operator of two species and check the H theorem and the conservation laws;
* to solve the coupled Boltzmann equations, so that magnons drag electrons, and to check Onsager reciprocity.

**Publications:** J. M. Ziman, *Electrons and Phonons* (Oxford, 1960), Ch. 7; P. B. Allen, Phys. Rev. B **17**,
3725 (1978); S. Streib, N. Vidal-Silva, K. Shen and G. E. W. Bauer, Phys. Rev. B **99**, 184442 (2019).

## 📐 The physics, step by step

*Textbook background:* Ziman (1960), Ch. 7 (the Boltzmann equation of coupled electrons and phonons, drag).

**1. Three-particle vertices.** A carrier γ (electron or magnon) absorbs or emits one boson β (magnon or phonon):

$$
H_{\rm int} = \frac{1}{\sqrt N}\sum_{\mathbf k,\mathbf q} g(\mathbf k,\mathbf q)\,
\gamma^\dagger_{\mathbf k+\mathbf q}\gamma_{\mathbf k}\,\beta_{\mathbf q} + {\rm h.c.}
$$

The coupling model supplies g (`models/vertices.py`):
* **s-d exchange** −J<sub>sd</sub> **S**·**s** (T. Kasuya, Prog. Theor. Phys. **16**, 45 (1956)): with
  S<sup>−</sup> ≈ √(2S) a<sup>†</sup>, an up electron absorbs a magnon and flips down, \|g\|² = J<sub>sd</sub>²S/2;
* **exchange striction** J(r) = J + J′(r − a): the bond exchange depends on the bond length, which gives
  one-phonon scattering that conserves the magnon number (Streib et al. 2019; A. Rückriegel, P. Kopietz,
  D. A. Bozhko, A. A. Serga and B. Hillebrands, Phys. Rev. B **89**, 184413 (2014), for YIG).

**2. Golden rule.** The rate of each process is

$$
W = \frac{2\pi}{N}|g|^2\,\delta(E_f - E_i - \omega)
$$

times the Bose/Fermi factors, evaluated on shell so that detailed balance holds exactly. The δ is a Gaussian whose
width follows the grid step (adaptive smearing, J. R. Yates, X. Wang, D. Vanderbilt and I. Souza, Phys. Rev. B **75**,
195121 (2007)). For the up electron at k<sub>F</sub> absorbing a magnon of gap Δ and stiffness D, the quasi-elastic
limit is

$$
\frac1\tau = \frac{J_{sd}^2 S}{2\pi v_F}\sqrt{\frac{\pi T}{D}}\sum_{j\ge0}\frac{e^{-(2j+1)\Delta/T}}{\sqrt{2j+1}},
$$

activated below the gap and linear in T above it (derived in `check.py`).

**3. The linearized operator.** Linearizing the collision integral around equilibrium gives
C = Σ<sub>processes</sub> P **e** **e**<sup>T</sup>, with P the equilibrium rate of the process and **e** its
occupation change (+1 for the outgoing modes, −1 for the incoming). C is symmetric and positive semidefinite (the
H theorem); it conserves particle number, S<sup>z</sup> and crystal momentum exactly for normal processes, and
energy up to the δ width (the error falls as width²) (Ziman, Ch. 7; Allen 1978).

**4. Drag.** Each species also has its own intrinsic relaxation time τ. The Onsager matrix of the coupled equations is

$$
L = \frac{B\,C_{\rm tot}^{-1}B}{N A_c T},
$$

with B the currents carried by each mode. The off-diagonal block is drag: heat carried by magnons pushes electrons.
Onsager: L<sup>e,Q<sub>m</sub></sup> = L<sup>Q<sub>m</sub>,e</sup>, so the magnon-drag thermopower equals the drag Peltier
coefficient divided by T. At weak coupling the drag is −τ<sub>e</sub>τ<sub>m</sub> V<sub>e</sub>·C<sub>em</sub>·V<sub>m</sub>/(NA<sub>c</sub>T).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]` | square ferromagnet, `S = 1`, `spins = [1]` | energies in units of t |
| `[[interaction]]` heisenberg | `J = -0.2`: D = \|J\|S = 0.2 | ferromagnetic (J < 0) |
| `[field]` | `Bz = 0.02` | the magnon gap Δ |
| `[collisions]` `partner = "electrons"`, `vertex = "sd"` | spin-up and spin-down orbitals on every site, hopping `t = 1`, `mu = -3`, `J_sd = 0.05` | J<sub>sd</sub> also sets the mean-field splitting J<sub>sd</sub>S of the electron bands |
| `temperatures`, `points` | five temperatures; the up Fermi point k<sub>F</sub> = arccos[(3 − J<sub>sd</sub>S/2 − 2)/2] along x | change `points` when you change J<sub>sd</sub> or μ |
| `N_rate`, `sigma_rate`, `adaptive` | magnon grid of the rates (1000²), floor and adaptive width of the δ | |
| `N`, `sigma`, `T_drag`, `tau_A`, `tau_B` | common grid of the operator and the drag (32²), width, temperature, electron and magnon relaxation times | |

`partner = "phonons"` (`k_L`, `k_T`, `mass`, `dJ`) gives the magnon–phonon part. `check.py` builds both partners with
the Python API and compares:

| partner | model | coupling |
|---|---|---|
| electrons | `build_quadratic`, t = 1, μ = −3, spin split J_sd S | `vertices.sd_exchange(el, mag, J_sd=0.05, S)` |
| phonons | `build_phonons`, k_L = 0.04, k_T = 0.01 (c_L = 0.2, c_T = 0.1) | `vertices.exchange_striction(mag, ph, dJ=0.5, S, bonds)` |

## ▶️ Run it

```bash
qkt check tutorials/33_interspecies_collisions/input.toml
qkt bands tutorials/33_interspecies_collisions/input.toml -o results/tutorial_33
qkt run tutorials/33_interspecies_collisions/input.toml -o results/tutorial_33       # [collisions]: electrons
python tutorials/33_interspecies_collisions/check.py results/tutorial_33      # about 5 min on 12 cores
```

**What `qkt run` prints** (the `[collisions]` block):

```
[collisions] magnons + electrons (s-d exchange); rates of 1 carrier state(s) on a 1000^2 boson grid (sigma 0.0001, adaptive 0.5), T = [0.004, 0.006, 0.01, 0.02, 0.04]
  T = 0.004: 1/tau = 3.79435e-07
  T = 0.006: 1/tau = 2.47288e-06
  T = 0.01: 1/tau = 1.22711e-05
  T = 0.02: 1/tau = 5.08552e-05
  T = 0.04: 1/tau = 0.000142096
  operator on a 32^2 grid at T = 0.1: 143478 processes, asymmetry 0.0e+00, min eigenvalue -6.4e-18 (relative); drag L[charge, heat_B]_xx = -3.5508e-05 ...
```

**What `check.py` prints** (excerpt):

```
e-m: 1/tau of an up electron at k_F, T = 0.004                   3.79257e-07   3.78259e-07  ok   (quadrature, exact delta)
e-m: activation energy d ln(tau^-1 T^-1/2) / d(-1/T), T << gap     0.0200627          0.02  ok   (magnon gap Bz (activated law))
m-p: 1/tau of the magnon k = 0.8, T = 0.0001                       0.0361795     0.0362166  ok   (quadrature, exact delta (Cherenkov emission))
operator: |C x| / (|C| |x|), x = total S^z                       1.75849e-15             0  ok   (conserved per process)
operator: energy residual (2.0e-04 on 32^2), ratio grid 64 / 32 (width / 2)   0.278662   0.25  ok   (exact on shell; ~ width^2)
drag Onsager: L^{e,Q_m}_xx = L^{Q_m,e}_xx                        -3.5508e-05   -3.5508e-05  ok   (drag thermopower = drag Peltier / T)
qkt run: drag thermopower                                       -0.000120075  -0.000120075  ok   (L^{e,Q_m}/(T L^{ee}))

all checks pass
```


![Rates against the reference quadrature](../../docs/images/tutorial_33_interspecies.png)

**What to look at.** Left: the s-d spin-flip rate of an up electron at k<sub>F</sub>. Grid points (Qinetic) against
the exact-δ quadrature and the quasi-elastic closed form: activated below the gap, linear in T above it. Right: the
magnon–phonon rate of a magnon faster than sound. At T → 0 it is spontaneous Cherenkov emission; it then grows with
the equipartition slope.

## 🐍 The same from Python

```python
from qinetic.engines import interspecies as IS
B = IS.Bands(mag, 1000)                                    # bosons: unshifted grid
IS.carrier_rate_at(el, k, band, B, vertex, T, sigma=1e-4, adaptive=0.5)    # 1/tau of one mode, any k
coll = IS.Interspecies(IS.Bands(el, 32, shift=0.5), IS.Bands(mag, 32), vertex, sigma=0.02, adaptive=0.5)
coll.rates(T); coll.operator(T)                            # all mode rates; the linearized operator
IS.coupled_response(coll, T, tau_e, tau_m, charges)        # Onsager matrix with drag
```

with `el`, `mag` and `vertex` built as in `check.py` (`build_quadratic`, the magnet of `input.toml`,
`vertices.sd_exchange`).

## 📏 Convergence and common mistakes

* **The δ on a grid.** Rates need a fine boson grid (1000² here) and a small width; `adaptive` scales the width with
  the local grid step and `sigma_rate` is its floor. Compare with the exact-δ quadrature of `check.py` before trusting
  a new regime.
* **Energy conservation** of the operator holds only up to the width: the residual falls as width² (ratio 0.28 from
  32² to 64², against 0.25).
* **The drag grid is a demonstration.** The magnon-drag thermopower on the 32² grid, about −1.2 × 10⁻⁴ k<sub>B</sub>/e
  at T = 0.1, is not converged in the grid.
* **Scope.** Only three-particle processes (one boson absorbed or emitted) are included. The `[collisions]` partners
  live on the magnet's sites and bonds (one neighbour shell); other partner lattices need the Python API. Bogoliubov
  carriers (antiferromagnetic magnons) are in lesson 4.9. Two-magnon (S<sup>z</sup>s<sup>z</sup>) vertices are not
  implemented yet.

## 🧪 From the model to a material

Magnon drag is measured as a contribution to the thermopower of ferromagnetic metals: S. J. Watzman *et al.*, Phys.
Rev. B **94**, 144407 (2016), for Fe, Co and Ni (lesson 4.7 compares with their numbers). The magnon–phonon rates of
this lesson, with Kittel's magnetoelastic coupling instead of exchange striction, set the magnon lifetime in YIG films
(Rückriegel et al. 2014). Give the couplings in meV with `[units]` to get rates in s⁻¹ and thermopowers in µV/K.

## 📊 Comparison with the publication (`check.py`)

The reference quadrature integrates the same golden-rule expression with an exact δ: the energy shell is found by
root finding. Its dispersions and vertices are written independently of the package.

| quantity | Qinetic | reference |
|---|---|---|
| e–m 1/τ at k_F, T = 0.004 … 0.04 | 3.793e-7 … 1.421e-4 | quadrature 3.783e-7 … 1.419e-4 (≤ 0.3 %) |
| quadrature vs closed form (J_sd²S/2πv_F)√(πT/D) Σ e^{−(2j+1)Δ/T}/√(2j+1) | — | 1.7 % (T = 0.004), 0.4 % (T = 0.04) |
| activation energy, T ≪ Δ | 0.02006 | Δ = 0.02 |
| m–p 1/τ, k = 0.8, T → 0 (Cherenkov) | 0.03618 | 0.03622 |
| m–p 1/τ, T = 0.02 … 0.2 | 0.0464 … 0.4996 | 0.0466 … 0.5016 (≤ 0.6 %) |
| m–p (1/τ)/T at T = 2 | 2.919 | classical limit 2.934 |
| magnon slower than sound, 1/τ(T → 0) | 3.7e-7 of the fast one, ∝ dq² (ratio 0.248 for N/2) | 0 (no Cherenkov) |
| C symmetric, min eigenvalue | 0, −2e-18 | H theorem |
| C·x for number, S^z, momentum | ≤ 1e-15 | 0 |
| energy residual, grid 32 → 64 | ratio 0.28 | width² → 0.25 |
| drag L^{e,Q_m} vs L^{Q_m,e} | equal to 1e-16 | Onsager |
| drag vs weak-coupling −τ_eτ_m V_e·C_em·V_m/(N A_c T) | −3.551e-5 | −3.558e-5 |
| drag with τ_m → 0; ratio for τ_m/10 | 0; 0.1000 | 0; 0.1 |
| `qkt run` [collisions]: rates at k_F (5 T), drag, closed form, thermopower | = Python API (10⁻¹⁰, 10⁻⁸) | — |

## ✍️ Exercises

1. **A larger magnon gap.** Set `Bz = 0.04` and rerun `qkt run`. How do the rates at the two lowest temperatures
   change?
   <details><summary>Solution</summary>

| T | 1/τ, B<sub>z</sub> = 0.02 | 1/τ, B<sub>z</sub> = 0.04 | ratio |
|---|---|---|---|
| 0.004 | 3.79435 × 10⁻⁷ | 2.59812 × 10⁻⁹ | 0.0068 |
| 0.006 | 2.47288 × 10⁻⁶ | 8.91582 × 10⁻⁸ | 0.036 |
| 0.01 | 1.22711 × 10⁻⁵ | 1.65584 × 10⁻⁶ | 0.13 |
| 0.02 | 5.08552 × 10⁻⁵ | 1.74732 × 10⁻⁵ | 0.34 |
| 0.04 | 1.42096 × 10⁻⁴ | 7.23001 × 10⁻⁵ | 0.51 |

At the lowest T the rate drops by e<sup>−ΔB/T</sup> = e<sup>−5</sup> ≈ 0.0067: fewer thermal magnons to absorb. At
T ≫ Δ the gap matters less. (The drag coefficient on the 32² grid changes from −3.5508 × 10⁻⁵ to −3.25301 × 10⁻⁵.)

</details>

2. **A stronger s-d coupling.** Set `J_sd = 0.1` (and move `points` to the new k<sub>F</sub> = 1.07597). By how much
   does the rate grow?
   <details><summary>Solution</summary>

| T | 1/τ, J<sub>sd</sub> = 0.05 | 1/τ, J<sub>sd</sub> = 0.1 | ratio |
|---|---|---|---|
| 0.004 | 3.79435 × 10⁻⁷ | 1.32232 × 10⁻⁶ | 3.49 |
| 0.01 | 1.22711 × 10⁻⁵ | 4.61174 × 10⁻⁵ | 3.76 |
| 0.04 | 1.42096 × 10⁻⁴ | 5.52021 × 10⁻⁴ | 3.88 |

The vertex gives J<sub>sd</sub>², a factor 4. The rest comes from the electron bands, which also change: the spin
splitting J<sub>sd</sub>S doubles and moves k<sub>F</sub> and v<sub>F</sub>. The drag coefficient grows from
−3.5508 × 10⁻⁵ to −1.40947 × 10⁻⁴ (×3.97).

</details>

3. **Drag needs long-lived magnons.** Set `tau_B = 0.5` (ten times shorter). What happens to the drag coefficient?
   <details><summary>Solution</summary>

The rates do not change (they are rates of one electron state off equilibrium magnons), but the drag coefficient
goes from −3.5508 × 10⁻⁵ to −3.55152 × 10⁻⁶: exactly ten times smaller, as `check.py`'s ratio 0.1000 says. At
weak coupling drag is linear in τ<sub>m</sub>: magnons that relax fast hand less of their momentum to the electrons.

</details>


## 🔗 What comes next

* [Lesson 4.9](../37_afm_collisions): the same collisions for the Bogoliubov magnons of an antiferromagnet, with pair
  processes.
* [Lesson 4.7](../47_microscopic_lifetimes): these mechanisms as lifetime channels (`engines.channels`) and phonon
  drag.
* [Lesson 6.5](../67_full_coherence_collisions): collision operators with band coherences.
