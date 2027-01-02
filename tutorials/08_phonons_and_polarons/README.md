# 08 · Phonons and magnon polarons

> **Lesson 4.1** · level 4, interactions and collisions · ⏱ 40 minutes · 🎵 phonons + 🧲 magnons
> **Before:** [lesson 3.17](../60_spin_orbital_ultrafast_experiments) (spin-orbit torques, Kerr, ultrafast) · **Next:** [lesson 4.2](../39_magnon_interactions) (magnon–magnon interactions)

## 🎯 What you will learn

* to add lattice vibrations to a magnet in the input file: masses, springs and a magnetoelastic coupling;
* why a coupling linear in the spin deviation and in the displacement mixes magnons and phonons into one bosonic
  Bogoliubov problem (magnon polarons);
* how the anticrossings can carry Chern numbers although magnons and phonons alone have none;
* to predict |C| = 0, 1 or 2 from where the magnon lies relative to the phonon at Γ, X and M.

**Publication:** G. Go, S. K. Kim and K.-J. Lee, Phys. Rev. Lett. **123**, 237207 (2019), Eqs. (1)–(4), (14)–(19)
and Fig. 1(b): square ferromagnet, S = 3/2, ħω₀ = 10 meV; here J = 2.5 meV and H_eff = 2 meV (the |C| = 2 phase).

## 📐 The physics, step by step

*Textbook background:* the quantized harmonic crystal in N. W. Ashcroft and N. D. Mermin, *Solid State Physics*
(Saunders, 1976), Ch. 22–23; spin waves in A. Auerbach, *Interacting Electrons and Quantum Magnetism* (Springer,
1994), Ch. 11.

**1. Magnons.** A square-lattice ferromagnet with exchange J and an effective field H_eff = K S + B along z has one
magnon branch (Go, Kim and Lee, Eq. (1)):

$$
\omega_m(\mathbf k) = 2JS\,(2-\cos k_x-\cos k_y) + H_{\rm eff}.
$$

**2. Flexural phonons.** One mass M per site, nearest-neighbour springs for the out-of-plane displacement u<sup>z</sup>
(Eq. (2)):

$$
\omega_p(\mathbf k) = \omega_0\sqrt{4-2\cos k_x-2\cos k_y},\qquad M\omega_0^2 = \text{spring constant}.
$$

Quantized as u<sub>j</sub> = (b<sub>j</sub> + b<sub>j</sub><sup>†</sup>)/√(2Mω₀) (Ashcroft and Mermin, Ch. 23), the
phonon is a boson like the magnon.

**3. The magnetoelastic coupling** (C. Kittel, Phys. Rev. **110**, 836 (1958); Go, Kim and Lee, Eqs. (3)–(4)):

$$
H_{mp} = \kappa\sum_i\sum_{\mathbf e=\hat x,\hat y}(\mathbf S_i\cdot\mathbf e)\,\big(u^z_i-u^z_{i+\mathbf e}\big).
$$

Qinetic writes any such term as H<sub>mp</sub> = Σ δ**S**<sub>i</sub><sup>T</sup> Λ<sub>ij</sub> **u**<sub>j</sub>, one 3 × 3
matrix Λ per bond (rows: spin components, columns: displacement components), with δS<sup>x</sup> ≈ √(S/2)(a + a<sup>†</sup>)
from Holstein–Primakoff (`models/magnetoelastic.py`). Because δS and u both contain a creation and an annihilation
operator, the coupling gives a<sup>†</sup>b **and** a<sup>†</sup>b<sup>†</sup> terms: the magnon number is not
conserved, and the hybrid is a bosonic Bogoliubov (BdG) problem with the metric η = diag(1, …, −1, …) (J. H. P. Colpa,
Physica A **93**, 327 (1978)).

**4. Chern numbers of bosonic bands.** The para-unitary eigenvectors T (T<sup>†</sup>ηT = η) define a Berry
curvature with η in every overlap (R. Shindou, R. Matsumoto, S. Murakami and J. Ohe, Phys. Rev. B **87**, 174427
(2013)); C<sub>n</sub> = (1/2π)∫Ω<sub>n</sub>d²k as in lesson 1.1.

**5. Where the topology comes from.** Near the crossing lines the two branches form a two-band model with
d<sub>z</sub> = (ω<sub>m</sub> − ω<sub>p</sub>)/2 and an in-plane (d<sub>x</sub>, d<sub>y</sub>) from the coupling,
which vanishes at Γ, X and M. Counting how d̂ wraps the sphere gives (Go, Kim and Lee, Eqs. (14)–(19))

$$
C = \tfrac12\big[-\operatorname{sgn}d_z(\Gamma) + 2\operatorname{sgn}d_z(X) - \operatorname{sgn}d_z(M)\big].
$$

Here ω<sub>m</sub> − ω<sub>p</sub> = +2 at Γ, 17 − 20 = −3 at X and 32 − 28.28 = +3.7 at M, so |C| = 2: the magnon
lies below the phonon at X only. The size of κ does not enter, as long as the anticrossings stay open.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 1.5`, `quantum_anisotropy = false` | energies in meV |
| `[lattice]` | square lattice, one site, `spins = [1]` | ferromagnet along z |
| `[[interaction]]` heisenberg | `J = -2.5`, `shell = 1` | Qinetic writes +J **S**<sub>i</sub>·**S**<sub>j</sub>: the paper's J = 2.5 meV is `J = -2.5` |
| `[field]` | `Bz = 2.0` | H<sub>eff</sub>, the magnon gap at Γ |
| `[phonons]` | `masses = [1.0]`, `directions = "z"` | only the flexural branch u<sup>z</sup>; `"xyz"` adds the in-plane ones |
| `[[force]]` | `shell = 1`, `out_of_plane = 100.0` | M ω₀² = 100 meV², so ħω₀ = 10 meV |
| `[[magnetoelastic]]` | four bonds `[i, j, n1, n2, Λ (9 numbers)]` | Λ[x, z] = −κ on +x, +κ on −x, and the same with y; κ = 2.5 here (the benchmark uses 0.6) |

## ▶️ Run it

```bash
qkt check tutorials/08_phonons_and_polarons/input.toml
qkt bands tutorials/08_phonons_and_polarons/input.toml -o results/tutorial_08      # about 1 s
python tutorials/08_phonons_and_polarons/check.py
```

**What `qkt check` tells you:**

```
order      : rotated local frames, bosonic BdG (classical stationary point checked)
stable     : yes (min eigenvalue of H(k) = 0)
note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step
chern      : +2, -2  (particle bands, engine order)
hybrid     : magnons and phonons coupled by the magnetoelastic term (magnon polarons)
bands      : gap = 0.817365, top of the band = 31.9686 (energy units of the input)
```

the hybrid BdG model, the acoustic zero mode at Γ (hence the shifted grid; the "gap" is the lowest energy on that
grid, not the magnon gap), and the Chern numbers in engine order (highest band first): +2 for the upper polaron
band, −2 for the lower one.

**What to look at in `bands.png`** (reference below): the magnon branch starts at H<sub>eff</sub> = 2 at Γ, the
phonon at 0. They cross between Γ and X and between M and Γ, and the coupling opens both crossings (the smallest
separation on the path is 0.895 meV, printed by `check.py`). At Γ, X and M the coupling vanishes and the bands are
the bare ones: (0, 2), (17, 20), (28.28, 32).

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_08_bands.png)
<!-- /figures -->

## 🐍 The same from Python

```python
import numpy as np
from qinetic import QKTGrid, analysis
from qinetic.inputs import config

cfg = config.load("tutorials/08_phonons_and_polarons/input.toml")
m = config.model_from_config(cfg)                     # magnons + phonons + coupling: one BdG model
print(np.diag(m["metric"]))                           # [ 1.  1. -1. -1.]
g = QKTGrid(m, N=60, shift=0.5)                       # shifted: the acoustic phonon vanishes at k = 0
print(analysis.chern_numbers(g))                      # [ 2.003 -1.99   1.99  -2.003]
print(analysis.chern_numbers_fhs(g))                  # [ 2. -2.  2. -2.]
```

## 📏 Convergence and common mistakes

* **Small couplings need fine grids.** The Berry curvature sits in the anticrossings, whose width is set by κ. With
  the benchmark's κ = 0.6 the plain sum `chern_numbers` on 60 × 60 points is not an integer; `chern_numbers_fhs`
  (Fukui–Hatsugai–Suzuki) is, as long as the grid resolves the gaps (exercise 3).
* **Acoustic zero mode.** The phonon vanishes at Γ: always use a shifted grid (`shift=0.5`; `qkt` does it for you).
* **Sign of J.** `J = +2.5` with `spins = [1]` is an antiferromagnetic exchange on a ferromagnetic order: `qkt check`
  stops with "the magnon Hamiltonian is not positive".
* **Λ is per bond and directed.** The coupling is a difference u<sub>i</sub> − u<sub>i+e</sub>: the ±x bonds carry
  opposite signs. With the same sign on both, the net coupling at small k vanishes differently and the phase
  changes.

## 🧪 From the model to a material

The numbers of this lesson are meV: S = 3/2, ħω₀ = 10 meV and J of a few meV are the scales of the van der Waals
ferromagnets (CrI₃, Cr₂Ge₂Te₆) that Go, Kim and Lee had in mind; the coupling κ would come from magnetostriction
measurements or first-principles calculations. A Berry curvature from magnon–phonon hybridization was proposed
earlier for three-dimensional magnets by R. Takahashi and N. Nagaosa, Phys. Rev. Lett. **117**, 217205 (2016).
The thermal Hall effect of these polarons is computed with `examples/square_fm_magnon_polarons.toml` (add
`[calculation]` and `[bulk]` as in lesson 1.4), and the YIG polarons of [lesson 6.7](../74_yig_magnon_polarons_wigner) use the same coupling
(`benchmarks/go2019_magnon_polarons` has the whole phase diagram).

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | Go, Kim and Lee (2019) |
|---|---|---|
| bands at Γ, X, M (coupling vanishes) | 0, 2; 17, 20; 28.28, 32 (to 1e-12) | Eqs. (1)-(2) |
| \|C\| of the two polaron bands | 2, 2 (opposite) | ½[−sgn d_z(Γ) + 2 sgn d_z(X) − sgn d_z(M)] = 2 |

The index is the paper's two-band d-vector model, with d_z = ω_m − ω_p. The whole phase diagram, and where its
C = 2 ↔ 0 boundary differs from the figure, is in `benchmarks/go2019_magnon_polarons`.

## ✍️ Exercises

1. **The |C| = 1 phase.** Set `J = -1.0` and `Bz = 4.0`. Predict the sign of ω<sub>m</sub> − ω<sub>p</sub> at X and
   M, then run `qkt check`.
   <details><summary>Solution</summary>

The magnon moves down: ω<sub>m</sub> − ω<sub>p</sub> = −10 at X and −12.28 at M (Γ stays at +B<sub>z</sub> = +4). The
index gives ½[−1 + 2(−1) − (−1)] = −1, so \|C\| = 1. `qkt check` prints `chern : +1, -1` (gap 0.878894), and
`chern_numbers` on N = 60 gives [1, −0.997, 0.997, −1].

</details>

2. **The trivial phase.** Set `J = -4.2` and `Bz = 7.0`.
   <details><summary>Solution</summary>

Now the magnon lies above the phonon everywhere: +7 at Γ, +12.2 at X, +29.1 at M. The index is
½[−1 + 2 − 1] = 0, and `qkt check` prints `chern : +0, +0` (gap 0.90011). The anticrossings are still open, but the
magnon never goes below the phonon, so d̂ does not wrap the sphere.

</details>

3. **A weaker coupling.** Replace every ±2.5 in `[[magnetoelastic]]` by ±0.6 (the benchmark value). Compare
   `analysis.chern_numbers` on N = 60 and N = 200 with `analysis.chern_numbers_fhs` on N = 60.
   <details><summary>Solution</summary>

The anticrossings become narrow, so the Berry curvature is concentrated in thin lines:

| κ | `chern_numbers`, N = 60 | `chern_numbers`, N = 200 | `chern_numbers_fhs`, N = 60 |
|---|---|---|---|
| 0.6 | [1.85, −1.85, 1.85, −1.85] | [1.998, −1.998, 1.998, −1.998] | [2, −2, 2, −2] |
| 1.0 | [1.888, −1.886, 1.886, −1.888] | [2, −2, 2, −2] | [2, −2, 2, −2] |
| 2.5 | [2.003, −1.99, 1.99, −2.003] | [2, −1.996, 1.996, −2] | [2, −2, 2, −2] |

The topology does not change (|C| = 2); only the curvature sum needs a finer grid. The Fukui–Hatsugai–Suzuki
link method is exactly integer on the coarse grid.

</details>

4. **Moving the magnon gap.** Set `Bz = 0.5`. What does the two-band index predict, and what does `qkt check` give?
   <details><summary>Solution</summary>

Lowering B<sub>z</sub> by 1.5 shifts ω<sub>m</sub> − ω<sub>p</sub> to +0.5 (Γ), −4.5 (X) and +2.2 (M): the same signs,
so the two-band index still says \|C\| = 2. But `qkt check` prints `chern : +1, -1` (gap 0.258692). The index assumes
one magnon branch crossing one phonon branch near each of its points; with the magnon this close to the acoustic
phonons at small k that picture is no longer enough, and the full Berry-curvature calculation is the answer to
trust. It is a good reminder to check an index against the computed Chern numbers.

</details>


## 🔗 What comes next

* [Lesson 4.2](../39_magnon_interactions): interactions among magnons themselves, beyond quadratic order.
* [Lesson 4.8](../33_interspecies_collisions): magnons and phonons as two species that collide (rates and drag)
  instead of hybridizing.
* [Lesson 1.4](../02_thermal_hall): add `[bulk]` to get the thermal Hall effect of the polaron bands.
