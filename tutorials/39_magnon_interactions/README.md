# 39 · Magnon–magnon interactions: Hartree–Fock, four-magnon scattering, three-magnon decay

> **Lesson 4.2** · level 4, interactions and collisions · ⏱ 60 minutes · 🧲 magnons
> **Before:** [lesson 4.1](../08_phonons_and_polarons) (phonons and magnon polarons) · **Next:** [lesson 4.3](../40_noncollinear_magnons) (non-collinear magnons)

## 🎯 What you will learn

* what the next terms of the Holstein–Primakoff expansion (cubic and quartic in the bosons) do to linear spin waves;
* to renormalize the spectrum self-consistently at temperature T (Hartree–Fock, order 1/S): Oguchi's Z<sub>c</sub>
  of the antiferromagnet and Dyson's T<sup>5/2</sup> softening of the ferromagnet;
* to compute a magnon lifetime from four-magnon collisions with the Fermi golden rule;
* why magnons of a non-collinear magnet decay spontaneously at T = 0, and where in the zone they do.

**Publications:** T. Oguchi, Phys. Rev. **117**, 117 (1960); F. J. Dyson, Phys. Rev. **102**, 1217 and 1230 (1956);
A. L. Chernyshev and M. E. Zhitomirsky, Phys. Rev. B **79**, 144416 (2009) [CZ], Eqs. (22), (55), Figs. 5 and 7.

## 📐 The physics, step by step

*Textbook background:* A. Auerbach, *Interacting Electrons and Quantum Magnetism* (Springer, 1994), Ch. 11
(spin-wave theory and its 1/S corrections); the review M. E. Zhitomirsky and A. L. Chernyshev, Rev. Mod. Phys.
**85**, 219 (2013), for magnon decays.

**1. Beyond quadratic order.** Holstein–Primakoff to the next order (T. Holstein and H. Primakoff, Phys. Rev. **58**,
1098 (1940); Auerbach, Ch. 11),

$$
S^z = S - a^\dagger a,\qquad S^+ = \sqrt{2S}\Big(1-\frac{a^\dagger a}{4S}+\dots\Big)a ,
$$

turns H into H₂ + H₃ + H₄ + …: H₂ gives the linear spin waves of levels 1–3, H₄ (quartic, order 1/S relative to H₂)
scatters two magnons into two, and H₃ (cubic) turns one magnon into two. In a collinear magnet H₃ vanishes by
symmetry; in a non-collinear one (the 120° state) it does not.

**2. Hartree–Fock.** Decoupling H₄ with the thermal averages n = ⟨a<sup>†</sup>a⟩, χ = ⟨a<sub>i</sub><sup>†</sup>a<sub>j</sub>⟩
and Δ = ⟨a<sub>i</sub>b<sub>j</sub>⟩, self-consistently at T, multiplies every bond by

$$
1-\frac{n-\chi}{S}\ \ (\text{parallel spins}),\qquad 1-\frac{n+\Delta}{S}\ \ (\text{antiparallel}).
$$

* Square-lattice Néel antiferromagnet, T = 0: the velocity is multiplied by Z<sub>c</sub> = 1 + r/2S,
  r = 1 − ⟨√(1 − γ<sub>k</sub>²)⟩ = 0.157947 (Oguchi 1960; J. Igarashi, Phys. Rev. B **46**, 10763 (1992)).
  At low T, thermal magnons near k = 0 and (π, π) lower it:
  Z<sub>c</sub>(T) − Z<sub>c</sub>(0) = −(√2 ζ(3)/πS)(T/c)³, c = 2√2 JSZ<sub>c</sub> (derived in the docstring of
  `check.py`).
* Simple-cubic ferromagnet: the stiffness softens as D(T)/D(0) = 1 − (π/S) ζ(5/2)(T/4πD)<sup>5/2</sup> (Dyson
  1956; F. Keffer, *Handbuch der Physik* XVIII/2 (Springer, 1966)), plus a T<sup>7/2</sup> term derived in
  `check.py`.

**3. Four-magnon collisions.** Write the quartic term as H₄ = (1/N) Σ V(1,2;3,4) a<sup>†</sup><sub>1</sub>a<sup>†</sup><sub>2</sub>a<sub>3</sub>a<sub>4</sub>,
symmetrized under 1 ↔ 2 and 3 ↔ 4. The golden rule gives the relaxation rate of the occupation of mode k (module
text of `engines/magnon_interactions.py`; the amplitude decays at 1/2τ<sub>k</sub>),

$$
\frac{1}{\tau_{\mathbf k}} = \frac{16\pi}{N^2}\sum_{\mathbf q,\mathbf k'}|V|^2\,
\delta(\varepsilon_{\mathbf k}+\varepsilon_{\mathbf q}-\varepsilon_{\mathbf k'}-\varepsilon_{\mathbf q'})\,
\big[n_{\mathbf q}(1+n_{\mathbf k'}+n_{\mathbf q'})-n_{\mathbf k'}n_{\mathbf q'}\big],
$$

with q′ = k + q − k′. At long wavelength Dyson's vertex is V = −(D/2S) k₁·k₂. In 2D the energy shell of the
outgoing pair has the same measure π/2D for every incoming pair, and for ε<sub>k</sub> ≫ T the rate takes the
closed form 1/τ<sub>k</sub> = k²T² Li₂(e<sup>−h/T</sup>)/(16πS²D) (gap h; derivation in `check.py`). The energy δ
is integrated with the linear triangle method (G. Lehmann and M. Taut, phys. stat. sol. (b) **54**, 469 (1972)).

**4. Spontaneous decay in the 120° state.** In the triangular antiferromagnet, H₃ couples one magnon to two with
the vertex of CZ Eq. (22), built here from the Bogoliubov transformation. A magnon can decay at T = 0 where energy
and momentum allow it, ε<sub>k</sub> > min<sub>q</sub>(ε<sub>q</sub> + ε<sub>k−q</sub>), and its on-shell Born rate
is (CZ Eq. (55))

$$
\Gamma_{\mathbf k} = \frac{\pi}{2}\int\frac{d^2q}{A_{\rm BZ}}\,|M_{\mathbf q,\mathbf k-\mathbf q;\mathbf k}|^2\,
\delta(\varepsilon_{\mathbf k}-\varepsilon_{\mathbf q}-\varepsilon_{\mathbf k-\mathbf q}).
$$

ε<sub>k</sub> is of order JS and Γ<sub>k</sub> of order J: the decay is a 1/S effect, but a large one at S = ½.

**5. Antiferromagnets** (continued in [lesson 4.7](../47_microscopic_lifetimes)). The same engine builds the
quartic and cubic vertices of collinear Bogoliubov magnets (Heisenberg, out-of-plane DMI, single-ion anisotropy,
field) and gives the four-magnon Born rate of every band,
`relaxation_rate(k, band, T, processes=("2-2", "1-3", "3-1"), method="triangle")` or `method="shell"` (on-shell
quadrature, `engines.afm_born_shell`).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 0.5` | the 1/S corrections are largest here |
| `[lattice]` | `type = "square_neel"`, `spins = [1, -1]` | two-site checkerboard cell |
| `[[interaction]]` heisenberg | `J = 1.0`, `shell = 1` | antiferromagnetic |
| `[output]` | `plots = true` | |

`check.py` takes S and J from this file; the temperatures, meshes and the other models (cubic ferromagnet, square
ferromagnet, triangular antiferromagnet) are set in `check.py`.

## ▶️ Run it

```bash
qkt check tutorials/39_magnon_interactions/input.toml        # the square-lattice AFM at the LSWT level
python tutorials/39_magnon_interactions/check.py             # full mode: about 10 min (12 cores), writes the figure
QKT_QUICK=1 python tutorials/39_magnon_interactions/check.py # quick mode (coarse meshes, ~10 s): regression only
```

**What `qkt check` tells you:**

```
order      : collinear (along z), S^z conserved (metric diag(+1, -1): down spins carry the hole block)
stable     : yes (min eigenvalue of H(k) = 0)
note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step
magnons    : gap = 0.0654382, top of the band = 2 (energy units of the input)
```

the linear spin waves 4JS√(1 − γ<sub>k</sub>²), gapless (Goldstone) with top 4JS = 2. **What `check.py` prints**
(full mode, excerpt):

```
square AFM, T = 0: Z_c                                          1.15795       1.15795  ok   (Oguchi 1960)
square AFM: moment reduction S - <S^z> (Richardson N = 64, 128) 0.196602      0.196602  ok   (Hamer et al. 1992)
cubic FM: 1 - D(T)/D(0), T = 0.1 JS                          2.4464e-05   2.44323e-05  ok   (Dyson 1956 (+ T^7/2))
cubic vertex: max |M|^2 / (27/2 J^2 S G1^2) - 1             1.01696e-13             0  ok   (CZ Eq. (22))
Gamma_k on G-K: median |ours - CZ| / CZ (Gamma > 0.01 J)     0.00441724             0  ok   (CZ Fig. 7)
M point stable, 0.2 pi on Gamma-K decays         decay region: 0.65 of the zone                ok   (CZ Sec. V)
```

![Magnon-magnon interactions](../../docs/images/tutorial_39_magnon_interactions.png)

**What to look at.** (a) Hartree–Fock softening: cubic FM 1 − D(T)/D(0) with Dyson's T<sup>5/2</sup> law (gray) and
the T<sup>7/2</sup> correction (dotted); square AFM Z<sub>c</sub>(0) − Z<sub>c</sub>(T) with its T³ law.
(b) Four-magnon rate of the square-lattice FM against ε<sub>k</sub>/k<sub>B</sub>T (gap h = 0.2 k<sub>B</sub>T):
continuum Born integral (line), lattice (circles), and the ε<sub>k</sub> ≫ T closed form (dashed). (c) Γ<sub>k</sub>
of the triangular AFM along Γ–K and M–Γ, against CZ's Fig. 7 (gray): the peak at k<sub>x</sub> = 0.608π is a
logarithmic singularity where the decay surface touches a van Hove line. (d) The decay region.

## 🐍 The same from Python

```python
import numpy as np
from qinetic.engines import magnon_interactions as MI

hf = MI.hartree_fock(MI.square_afm(S=0.5, J=1.0), T=0.0, N=128)   # hf.factors, hf.spectrum(k), hf.energy
print(float(hf.factors[0]))                                       # 1.157947
fm = MI.FerromagnetQuartic.square(S=1, J=1, h=0.002)
# fm.relaxation_rate(k, T, q_patch, kp_patch)                     # 1/tau_k, Born; patches: MI.Patch.square
tr = MI.TriangularAFM(S=0.5, J=1.0)
print(tr.decay_rate(np.array([0.5 * np.pi, 0.0]), n=600))         # 0.07451 (printed to 5 digits)
k, eps, E2 = tr.decay_map(120)                                    # decay region: E2 < eps
print(np.mean(E2 < eps - 1e-12))                                  # 0.65
```

## 📏 Convergence and common mistakes

* **Goldstone modes.** The Hartree–Fock sums use a shifted mesh (`shift=0.5`); the T = 0 moment reduction converges
  as 1/N and is Richardson-extrapolated from N = 64 and 128 in `check.py`.
* **Vertices near Goldstone modes.** The three-magnon vertex diverges as q<sup>−1/2</sup>. Mesh points exactly on 0
  or ±Q are left out (a set of measure zero). Γ<sub>k</sub> close to K (|k − Q| ≲ 0.1) is not resolved by the
  whole-zone mesh; small k needs `tr.small_k_patches(k)`.
* **Order 1/S only.** Hartree–Fock and the Born rates are the first order in 1/S; there is no self-consistent damping
  (no Γ inside the decay rate, no off-shell broadening). Near the decay threshold and the Γ–K log peak this is where
  CZ's 1/S theory itself becomes inaccurate.
* **Scope.** `FerromagnetQuartic` covers Bravais ferromagnets with Heisenberg exchange; anisotropy, DMI and several
  sites go through the collinear Bogoliubov engine of [lesson 4.7](../47_microscopic_lifetimes). Three-magnon decay
  is coded for the triangular 120° state only; other non-collinear states have LSWT
  ([lesson 4.3](../40_noncollinear_magnons)) but no cubic vertex yet. Temperatures and meshes are set in `check.py`,
  not in `input.toml`.

## 🧪 From the model to a material

The square-lattice S = ½ antiferromagnet is the model of the cuprate parent compounds (La₂CuO₄), whose neutron
spectra show the velocity renormalization Z<sub>c</sub> ≈ 1.18 of quantum spin-wave theory. Magnon decays of the
triangular-lattice type are discussed for Ba₃CoSb₂O₉ and similar compounds in the review of Zhitomirsky and
Chernyshev (2013). The four-magnon rate enters transport as a k-dependent lifetime: feed 1/τ<sub>k</sub> from
`fm.relaxation_rate` into a response as `tau=` (lesson 4.7).

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| square AFM, Z_c (T = 0) | 1.157947 | 1 + r/2S = 1.157947 (Oguchi) |
| square AFM, S − ⟨S^z⟩ (LSWT, Richardson) | 0.196602 | 0.196602 (Hamer et al.) |
| square AFM, Z_c(0.05J) − Z_c(0) | −3.091·10⁻⁵ | −3.080·10⁻⁵ (T³ law) |
| cubic FM, 1 − D(T)/D(0) at T = 0.05, 0.1 JS | 4.2652·10⁻⁶, 2.4464·10⁻⁵ | 4.2638·10⁻⁶, 2.4432·10⁻⁵ (Dyson + T^{7/2}) |
| FM four-magnon rate, lattice / continuum, ε_k/T = 0.45, 1.2, 4.2 | 0.9988, 0.9969, 0.9971 | 1 |
| FM four-magnon rate, continuum / closed form, ε_k/T → ∞ | 1.0001 | 1 |
| triangular LSWT c₀, c₁, c₂, δS | 1.57473, −0.104254, 0.344446, 0.261303 | CZ App. A, same digits |
| cubic vertex \|M\|² vs (27/2)J²S Γ̃₁² | 10⁻¹³ | CZ Eq. (22) |
| Γ_k on Γ–K, Γ > 0.01 J: median / max deviation | 0.4 % / 2.5 % | CZ Fig. 7 |
| Γ_k on M–Γ, Γ > 0.01 J: median / max deviation | 0.5 % / 2.8 % | CZ Fig. 7 |
| Γ_k near Γ (Fig. 5 dots, k_x ≤ 0.26π): max deviation | 4.4 % | CZ Fig. 5 |
| Γ_k/k² as k → 0 | 0.0862 J (constant to 0.03 %) | Γ ∝ k² (CZ) |

<details><summary>Notes on the comparison</summary>

1. The closed forms of the four-magnon rows and the finite-T rows are derived in the docstring of `check.py`. In 2D
   the energy shell of the outgoing pair has the same measure π/2D for every incoming pair, so with Dyson's vertex the
   Born rate is a 3D integral. For ε_k ≫ T it becomes 1/τ_k = k²T² Li₂(e^{−h/T}) / 16πS²D. The approach is
   1 + 0.69/x (x = k√(D/T)), extrapolated in 1/x.
2. Remaining deviations come from O(T) lattice corrections (four magnons) and O(T²) and O(T^{9/2}) terms (rows 3–4).
   The tolerances in `check.py` state them.
3. The CZ curves were read from the vector EPS files of the arXiv source (`cz2009_digitized.csv`, page coordinates
   to 10⁻⁴; the header gives the axis mapping). The Γ–K peak (logarithmic singularity at k_x = 0.608π, 0.39 J) and the
   continuum edges are skipped within ±0.02.
4. CZ's Eq. (63) reads Γ_k ≈ 0.789 J k². Their Fig. 5 draws this asymptote as "0.8 k²" against k/π, which in
   lattice units is 0.080 J k². The dots of that figure agree with Qinetic within 4 %. Qinetic's k → 0 limit,
   0.0862 J k², is 8 % above 0.080; the difference sits in the asymptotic coefficient, not in the computed rates.
5. The vertex near a Goldstone mode diverges as q^{−1/2}. Mesh points exactly on 0 or ±Q are left out (a set of
   measure zero). Γ_k close to K (|k − Q| ≲ 0.1) is not resolved by the whole-zone mesh, so it is not compared.
6. `FerromagnetQuartic` covers Bravais ferromagnets with Heisenberg exchange; anisotropy, DMI and several sites are
   handled by the collinear Bogoliubov engine of the antiferromagnets (lesson 4.7).

</details>

## ✍️ Exercises

1. **Larger spins.** Compute Z<sub>c</sub> and the moment reduction S − ⟨S<sup>z</sup>⟩ of the square AFM for
   S = ½, 1 and 5/2 (`MI.hartree_fock(MI.square_afm(S=S), 0.0, N=128)`). Which one depends on S?
   <details><summary>Solution</summary>

| S | Z<sub>c</sub> | 1 + r/2S (r = 0.157947) | ⟨S<sup>z</sup>⟩ | S − ⟨S<sup>z</sup>⟩ |
|---|---|---|---|---|
| ½ | 1.157947 | 1.157947 | 0.305407 | 0.194593 |
| 1 | 1.078974 | 1.078974 | 0.805407 | 0.194593 |
| 5/2 | 1.031589 | 1.031589 | 2.305407 | 0.194593 |

Z<sub>c</sub> − 1 falls as 1/S (it is a 1/S correction to the velocity). The moment reduction does not depend on S at
this order: it is the zero-point ⟨a†a⟩ of linear spin waves, 0.196602 in `check.py` after the
Richardson extrapolation in N; one mesh, N = 128, gives 0.194593.

</details>

2. **The T³ law.** Compute Z<sub>c</sub>(T) − Z<sub>c</sub>(0) at T = 0.05, 0.1, 0.2 J (N = 256) and compare with
   −(√2 ζ(3)/πS)(T/c)³.
   <details><summary>Solution</summary>

| T (J) | Z<sub>c</sub>(T) − Z<sub>c</sub>(0) | T³ law |
|---|---|---|
| 0.05 | −3.0908 × 10⁻⁵ | −3.0805 × 10⁻⁵ |
| 0.1 | −2.5034 × 10⁻⁴ | −2.4644 × 10⁻⁴ |
| 0.2 | −2.1371 × 10⁻³ | −1.9715 × 10⁻³ |

The law holds to 0.3 % at T = 0.05 J and to 8 % at 0.2 J: at higher T the thermal magnons leave the linear
(Goldstone) part of the spectrum, where c alone sets their number.

</details>

3. **Where magnons decay.** What fraction of the zone of the triangular AFM lies in the decay region (`decay_map(120)`)?
   <details><summary>Solution</summary>

`np.mean(E2 < eps - 1e-12)` on the 120 mesh gives 0.6500: about two thirds of the zone. Those magnons can decay
into two, so their lifetime is finite already at T = 0.

</details>

4. **Decay is a 1/S effect.** Compute ε<sub>k</sub> and Γ<sub>k</sub> at k = (π/2, 0) for S = ½, 1 and 5/2.
   <details><summary>Solution</summary>

| S | k = (π/2, 0): ε | Γ | Γ/ε | k = (π, 0): ε | Γ | Γ/ε |
|---|---|---|---|---|---|---|
| ½ | 1.52009 | 0.07451 | 0.04902 | 1.00000 | 0.02115 | 0.02115 |
| 1 | 3.04017 | 0.07459 | 0.02454 | 2.00000 | 0.02124 | 0.01062 |
| 5/2 | 7.60043 | 0.07464 | 0.00982 | 5.00000 | 0.02130 | 0.00426 |

ε grows as S while Γ stays almost the same (0.0745 and 0.021), so Γ/ε ∝ 1/S: decay is a 1/S effect, largest
for S = ½.

</details>


## 🔗 What comes next

* [Lesson 4.3](../40_noncollinear_magnons): linear spin waves of any non-collinear order (spirals, canted states,
  skyrmion crystals).
* [Lesson 4.7](../47_microscopic_lifetimes): four-magnon scattering of antiferromagnetic magnons as a lifetime channel
  in transport.
* [Lesson 4.11](../49_bethe_salpeter_bound_states): the same quartic vertex, summed to all orders for two magnons
  (bound states).
