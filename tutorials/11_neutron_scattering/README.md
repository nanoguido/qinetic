# 11 · Inelastic neutron scattering

> **Lesson 1.6** · level 1, first steps · ⏱ 30 minutes · 🔬 virtual experiment
> **Before:** [lesson 1.5](../18_electrons_haldane) (electrons: the Haldane model) · **Next:** [lesson 2.1](../03_spin_nernst) (spin Nernst effect)

## 🎯 What you will learn

* what a neutron sees in a magnet: the dynamical structure factor S<sup>ab</sup>(**q**, ω);
* the spin waves of an antiferromagnet (Anderson's dispersion) and why they need a Bogoliubov transformation;
* to run a virtual experiment (`[[experiment]] type = "neutron"`) with resolution, temperature and form factor;
* to check an intensity map against closed formulas by integrating energy cuts.

**Publications:** P. W. Anderson, Phys. Rev. **86**, 694 (1952) (dispersion); the one-magnon structure factor as in
A. B. Harris, D. Kumar, B. I. Halperin and P. C. Hohenberg, Phys. Rev. B **3**, 961 (1971). S = 1/2, J = 1.

## 📐 The physics, step by step

Textbook background: spin-wave theory of antiferromagnets in A. Auerbach, *Interacting Electrons and Quantum
Magnetism* (Springer, 1994), Ch. 11; magnetic neutron scattering in G. L. Squires, *Introduction to the Theory of
Thermal Neutron Scattering* (Cambridge, 3rd ed., 2012), Chs. 7 (basic theory, form factor) and 8 (magnetically
ordered crystals, spin waves).

**1. The Néel antiferromagnet.** H = J Σ<sub>⟨ij⟩</sub> **S**<sub>i</sub>·**S**<sub>j</sub> with J > 0 on the
square lattice, spins up on sublattice A and down on B. Each site gets a local frame with its z axis along its
classical spin; Holstein–Primakoff is done in that frame.

**2. Anomalous terms and Bogoliubov.** On an antiferromagnetic bond the spin flip S<sup>+</sup><sub>i</sub>
S<sup>+</sup><sub>j</sub> (in the local frames) creates two magnons: H contains a<sub>**k**</sub>b<sub>−**k**</sub>
terms. The magnon number is not conserved, and H(**k**) is diagonalized with the bosonic metric
η = diag(1, 1, −1, −1) (Colpa, Physica A **93**, 327 (1978)): this is the BdG basis of `bdg = true`. The result is
Anderson's dispersion (Anderson 1952):

$$
\varepsilon(\mathbf q) = 4JS\sqrt{1-\gamma_{\mathbf q}^2},\qquad \gamma_{\mathbf q} = \tfrac12(\cos q_x + \cos q_y),
$$

two degenerate branches, linear (Goldstone) at Γ and at M = (π, π), the ordering vector.

**3. What a neutron measures.** The unpolarized magnetic cross section is (Squires, Ch. 7; Toth and Lake, J. Phys.:
Condens. Matter **27**, 166002 (2015))

$$
\frac{d^2\sigma}{d\Omega\,dE} \propto \frac{k_f}{k_i}\,|F(Q)|^2\sum_{ab}\big(\delta_{ab}-\hat Q_a\hat Q_b\big)\,S^{ab}(\mathbf Q,\omega),
$$

with S<sup>ab</sup> the Fourier transform of ⟨S<sup>a</sup>(t)S<sup>b</sup>(0)⟩ and F the magnetic form factor of
the ion. Neutrons see only spin components perpendicular to **Q**. Qinetic returns the intensity
I = |F|² Σ(δ<sub>ab</sub> − Q̂<sub>a</sub>Q̂<sub>b</sub>) S<sup>ab</sup> without the set-up constants.

**4. The one-magnon weight.** In linear spin-wave theory each branch is a δ line at ε(**q**), with weight (Harris
et al. 1971)

$$
S^{xx}(\mathbf q,\omega) = S^{yy}(\mathbf q,\omega) = \frac S2\sqrt{\frac{1-\gamma_{\mathbf q}}{1+\gamma_{\mathbf q}}}\;\big[1+n_B(\varepsilon)\big]\,\delta(\omega-\varepsilon(\mathbf q)),
$$

and S<sup>zz</sup> has no one-magnon part. For an in-plane **Q** the polarization factor gives
(2 − |Q̂|²)S<sup>xx</sup> = S<sup>xx</sup>. The weight diverges at M (the magnons there are fluctuations of the
staggered order) and vanishes at Γ. The thermal factor 1 + n<sub>B</sub> is detailed balance for energy loss.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 0.5`, `bdg = true` | the structure factor needs the BdG basis with local spin frames |
| `[lattice]` | `type = "square_neel"`, `spins = [1, -1]` | a two-site cell; the magnetic Brillouin zone is half the square one |
| `[[interaction]]` | `J = 1.0`, `shell = 1` | J > 0: antiferromagnetic |
| `[units]` | `energy_meV = 1.0`, `length_A = 3.9` | every `[[experiment]]` needs physical units; `length_A` only enters the form factor |
| `[[experiment]]` `type = "neutron"` | the measurement | |
| `path`, `labels`, `n` | Γ–X–M–Γ in Cartesian **q** (inverse lattice units), 60 points per segment | |
| `omega` | 0 to 3 meV, 301 points | the window must contain the top of the band, 4JS = 2 |
| `T` | 0 K | in kelvin |
| `fwhm` | 0.1 meV Gaussian energy resolution | it changes heights, not areas |
| `ion` (not written) | e.g. `"Cu2+"`: magnetic form factor (dipole approximation) | default: F = 1 |

## ▶️ Run it

```bash
qkt check tutorials/11_neutron_scattering/input.toml
qkt run tutorials/11_neutron_scattering/input.toml -o results/tutorial_11      # about 1 s
python tutorials/11_neutron_scattering/check.py
```

**What `qkt check` tells you:**

```
order      : rotated local frames, bosonic BdG (classical stationary point checked)
stable     : yes (min eigenvalue of H(k) = 5.551e-16)
note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step
chern      : n/a, n/a  (particle bands, engine order; n/a: the band touches another one somewhere on the grid)
magnons    : gap = 0.0654382, top of the band = 2 (energy units of the input)
```

BdG in local frames, Goldstone modes (so the "gap" is only the lowest energy of the shifted grid), no Chern numbers
(the two branches are degenerate), and the top of the band 4JS = 2.

**What to look at in the map** (`experiment_1_neutron.json`: `x`, `ticks`, `omega`, `intensity[q][ω]`, and the
figure below). The line starts at zero energy at Γ, reaches its top 4JS = 2 meV at X, and goes back to zero at M. The intensity is
largest near M, where the weight diverges. Integrating each energy cut:

| q | area | mean energy |
|---|---|---|
| X = (π, 0) | 0.250000 | 2.000000 |
| (π/2, 0) | 0.144338 | 1.732051 |
| (π, π/2) | 0.433013 | 1.732050 |

![virtual experiment 1 (neutron)](../../docs/images/tutorial_11_experiment_1_neutron.png)

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_11_bands.png)

**`experiment_1_neutron.png`**: virtual experiment 1 (neutron)

![virtual experiment 1 (neutron)](../../docs/images/tutorial_11_experiment_1_neutron.png)
<!-- /figures -->

## 🐍 The same from Python

```python
import numpy as np
from qinetic.inputs import config
from qinetic.experiments import neutron

m = config.model_from_config(config.load("tutorials/11_neutron_scattering/input.toml"))
Q = np.array([[np.pi, 0.0], [np.pi / 2, 0.0], [np.pi, np.pi / 2]])
E, W = neutron.mode_intensities(m, Q, T=0.0)     # unbroadened: energies and neutron weights of every mode
print(np.round(E[:, :2], 6))   # [[2. 2.] [1.732051 1.732051] [1.732051 1.732051]]   two degenerate branches
print(np.round(W[:, :2], 6))   # [[0.125 0.125] [0.072169 0.072169] [0.216506 0.216506]]
omega = np.linspace(0, 3, 301)
I = neutron.intensity(m, Q[:1], omega, T=0.0, fwhm=0.1)
print(omega[I[0].argmax()], np.trapezoid(I[0], omega))  # 2.0 0.25
```

The two branches share the weight: 2 × 0.125 = 0.25 = (S/2)√((1−γ)/(1+γ)) at X. The hole columns of `E`
(negative energies) carry zero weight at T = 0.

## 📏 Convergence and common mistakes

* **Energy window and grid.** A line must lie inside `omega` with a few `fwhm` to spare, and the ω step must
  resolve the line shape (here 0.01 for a FWHM of 0.1). On 166 path points the largest errors are
  2 × 10<sup>−6</sup> (energy) and 6 × 10<sup>−6</sup> (weight).
* **Near Γ and M.** The energy goes to zero and the weight at M diverges: the line is cut by ω = 0 and the map has
  a huge maximum (about 5 × 10<sup>6</sup>, near M). `check.py` keeps only 0.3 < ε < 2.7.
* **`bdg = true` is required.** Without it the structure factor has no spin frames to work with.
* **Wrong sign of J.** `J = -1.0` with `spins = [1, -1]`: `qkt check` stops with
  `the magnon Hamiltonian is not positive (min eigenvalue -4): the order given in [lattice] is not stable for these interactions`.

## 🧪 From the model to a material

With `[units] energy_meV = 1.0` the map is in meV and T in kelvin; scale J to the material. This is the model of
the parent cuprates, S = 1/2 Cu²⁺ on a square lattice: the spin waves of La₂CuO₄ were measured over the whole zone
by R. Coldea *et al.*, Phys. Rev. Lett. **86**, 5377 (2001). A sharp test of the nearest-neighbour model is the
zone boundary: there γ = 0 and the energy is 4JS everywhere on it, e.g. at (π, 0) and at (π/2, π/2); a
difference between the two measures couplings beyond J. The zero-point reduction of the ordered moment,
ΔS = 0.197 (Anderson), is checked in `benchmarks/anderson1952_square_afm_neutron`.

## 📊 Comparison with the publication (`check.py`)

The check integrates each energy cut: area = line weight, mean energy = ε(q), first moment = 2JS²(1−γ).

| q | ε, Qinetic = closed | weight, Qinetic = closed |
|---|---|---|
| (π, 0) | 2 | 0.25 |
| (π/2, 0) | 1.73205 | 0.144338 |
| (π, π/2) | 1.73205 | 0.433013 |

On 166 path points (0.3 < ε < 2.7) the largest errors are 2e-6 (energy) and 6e-6 (weight), set by the
energy grid.

## ✍️ Exercises

1. **Temperature.** Set `T = 10.0` (K; J = 1 meV). By how much does the area of the line at X grow? At (π/2, 0)?
   <details><summary>Solution</summary>k<sub>B</sub> × 10 K = 0.86173 meV. The area at X goes from 0.250000 to
   0.277219 (× 1.108875) and at (π/2, 0) from 0.144338 to 0.166670 (× 1.154726): exactly 1 + n<sub>B</sub>(ε) at
   ε = 2 and 1.732. Lower-energy magnons gain more: × 1.240328 at (π/4, π/4), ε = 1.414.</details>
2. **The form factor.** Add `ion = "Cu2+"` to the `[[experiment]]` table. What happens at X and at (π, π/2)?
   <details><summary>Solution</summary>The area at X drops from 0.250000 to 0.234745: |F|² = 0.938981 at
   |Q| = π/3.9 Å = 0.8055 Å<sup>−1</sup>. At (π, π/2), |Q| = 0.9006 Å<sup>−1</sup> and |F|² = 0.924462 (area
   0.400304). The energies do not change.</details>
3. **Resolution.** Set `fwhm = 0.3`. What happens to the height and to the area of the line at X?
   <details><summary>Solution</summary>The peak height drops from 2.348593 to 0.782864 (a factor 3, as 1/fwhm),
   the area stays 0.250000 and the mean energy 2.000000. Resolution redistributes intensity; it does not create or
   remove it.</details>
4. **Spin length.** Set `S = 1.0` and widen the window to `stop = 6.0, num = 601`. Predict the energy and the
   weight at X.
   <details><summary>Solution</summary>ε = 4JS√(1 − γ²) and the weight (S/2)√((1−γ)/(1+γ)) are both linear in S: at X the line is at 4.000000 with area 0.500000, at (π/2, 0) at 3.464103 with area 0.288675, twice the S = 1/2 values. <code>qkt check</code> prints <code>top of the band = 4</code>.</details>
5. **A ferromagnetic J on a Néel order.** Set `J = -1.0`. What does `qkt check` say, and why?
   <details><summary>Solution</summary><code>input error: the magnon Hamiltonian is not positive (min eigenvalue
   -4)</code>. The classical Néel state is a stationary point of the ferromagnetic Hamiltonian, but not a minimum:
   the spin waves around it would have negative energies. Flip the order (<code>spins = [1, 1]</code>) or the
   sign of J.</details>

## 🔗 What comes next

* [Lesson 2.1](../03_spin_nernst): the same Bogoliubov magnons carry spin, and a temperature gradient drives a
  transverse spin current.
* [Lesson 3.6](../12_nv_relaxometry): another probe of magnon fluctuations, the relaxation of an NV centre.
* [Lesson 4.3](../40_noncollinear_magnons): neutron maps of non-collinear orders (120° state, spirals).
