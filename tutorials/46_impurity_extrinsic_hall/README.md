# 46 · Impurity scattering and the extrinsic anomalous Hall effect

> **Lesson 4.6** · level 4, interactions and collisions · ⏱ 60 minutes · ⚡ electrons + 🧲 magnons
> **Before:** [lesson 4.5](../42_spin_pumping_ishe) (spin pumping and ISHE) · **Next:** [lesson 4.7](../47_microscopic_lifetimes) (microscopic lifetimes)

## 🎯 What you will learn

* to compute scattering rates and transport times from impurities with the Born approximation and Bloch form
  factors, solving the linearized Boltzmann equation instead of assuming one relaxation time;
* the three disorder (extrinsic) contributions to an anomalous Hall effect: side jump, anomalous distribution and
  skew scattering, and how each scales with the impurity concentration;
* to check them against the closed forms of the massive Dirac model;
* to use the same engine for magnons (thermal Hall κ<sub>xy</sub>) by integrating over energy with Bose weights.

**Publication:** N. A. Sinitsyn, A. H. MacDonald, T. Jungwirth, V. K. Dugaev and J. Sinova, Phys. Rev. B **75**,
045315 (2007), Eqs. (2), (54), (58), (68), (71), (72), (94): the massive Dirac model.

## 📐 The physics, step by step

*Background:* the review N. Nagaosa, J. Sinova, S. Onoda, A. H. MacDonald and N. P. Ong, Rev. Mod. Phys. **82**,
1539 (2010); the semiclassical theory in N. A. Sinitsyn, J. Phys.: Condens. Matter **20**, 023201 (2008).
Elastic impurity scattering and the Boltzmann equation: J. M. Ziman, *Electrons and Phonons* (Oxford, 1960), Ch. 7.

**1. Disorder.** Impurities V(**r**) = Σ<sub>i</sub> V<sub>i</sub> U δ(**r** − **R**<sub>i</sub>), with concentration
n<sub>i</sub>, ⟨V<sub>i</sub>²⟩ = V0², ⟨V<sub>i</sub>³⟩ = V1³ and an orbital profile U. The Born rate between Bloch
states l = (n, **k**) and l′ on the same energy shell is

$$
\omega_{ll'} = 2\pi\, n_i V_0^2\,\big|\langle u_l|U|u_{l'}\rangle\big|^2\,\delta(E_l-E_{l'}) .
$$

The form factor ⟨u<sub>l</sub>|U|u<sub>l′</sub>⟩ makes it anisotropic, so the transport time comes from solving the
linearized Boltzmann equation (for the Dirac model: Sinitsyn et al., Eq. (54)).

**2. Side jump.** In each scattering event the wave packet is displaced by the coordinate shift (N. A. Sinitsyn,
Q. Niu and A. H. MacDonald, Phys. Rev. B **73**, 075318 (2006))

$$
\delta\mathbf r_{l'l} = \mathbf A_{l'} - \mathbf A_l - (\partial_{\mathbf k'}+\partial_{\mathbf k})\arg\langle u_{l'}|U|u_l\rangle ,
$$

with **A** the Berry connection. The rate-weighted shifts give a side-jump velocity Σ ω δ**r**; and because a
particle gains the energy **F**·δ**r** in the jump, the distribution is also shifted: the anomalous distribution. For
the Dirac model the two are equal (Eq. (68)).

**3. Skew scattering.** The antisymmetric part of the rates, ω<sub>ll′</sub> ≠ ω<sub>l′l</sub>, deflects the current
sideways. Its third-order part is ∝ n<sub>i</sub>V1³ (non-Gaussian disorder); the fourth-order part ∝
(n<sub>i</sub>V0²)² survives Gaussian disorder and needs the other band as a virtual state. For the Dirac model
(Eq. (71))

$$
\omega^{(4a)}_{\mathbf k\mathbf k'} = \frac{3\pi\Delta(E^2-\Delta^2)}{4E^3}\,(n_iV_0^2)^2\,\sin(\phi-\phi') .
$$

The V1³ skew conductivity grows as 1/n<sub>i</sub> (like σ<sub>xx</sub>); side jump, anomalous distribution and the
Gaussian skew part are independent of n<sub>i</sub>.

**4. The total.** σ<sub>xy</sub> = σ<sup>int</sup> + σ<sup>sj</sup> + σ<sup>adist</sup> + σ<sup>sk</sup>, with the
intrinsic −Δ/4πE<sub>F</sub> (Eq. (58)) for E<sub>F</sub> in the upper band (Eq. (2); its Gaussian part is Eq. (94)).

**5. Magnons.** Elastic scattering conserves energy, so a magnon thermal Hall coefficient is the Bose-weighted
energy integral of the same kernel s(E):

$$
\kappa = \frac1T\int dE\, E^2\Big(-\frac{\partial n_B}{\partial E}\Big)\, s(E).
$$

Conventions: ħ = k<sub>B</sub> = 1; σ per unit q² (e²/h = 1/2π); J<sub>a</sub> = L<sub>ab</sub>F<sub>b</sub>, Hall part
(L<sub>xy</sub> − L<sub>yx</sub>)/2; coefficients per unit area.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]`, `[lattice]`, `[[interaction]]` | honeycomb ferromagnet, `J = -1`, DMI `D = 0.2` (shell 2), `K = -0.1` | the magnon Haldane model of lessons 1.1 and 1.4 |
| `[calculation]` | `temperatures = [0.4, 0.7, 1.0]` | units of J |
| `[impurity.dirac]` | `v`, `Delta = 0.1`, `nV2 = 0.01` (= n<sub>i</sub>V0²), `nV3 = 0.0005` (= n<sub>i</sub>V1³), Fermi energies, masses, `n_phi` | read by `check.py`; −0.3: the lower band |
| `[impurity.magnon_cone]` | a Dirac cone of magnons at `eps0 = 1.0`, bandwidth `W`, `n_energy`, `n_phi` | Gauss–Legendre in energy |
| `[impurity.lattice]` | substitutional defects (a site A and its 3 neighbours): `densities`, `V0`, `V1`, `kappa`, `N`, `sigma`, `N_intrinsic` | σ is the Gaussian width of the energy δ; it must exceed \|v\|Δk |

`qkt check` warns that `[impurity]` is ignored: it is read by `check.py`, which does the transport in Python. The
substitutional defect is a foreign spin on A: U = Σ<sub>bonds</sub>[[1, −1], [−1, 1]] + κ e<sub>A</sub>e<sub>A</sub><sup>T</sup>
on (A, B₁, B₂, B₃).

## ▶️ Run it

```bash
qkt check tutorials/46_impurity_extrinsic_hall/input.toml
qkt bands tutorials/46_impurity_extrinsic_hall/input.toml -o results/tutorial_46
python tutorials/46_impurity_extrinsic_hall/check.py results/tutorial_46     # a few minutes (honeycomb grid)
```

**What `check.py` prints** (excerpt; `qkt check` first warns `unknown table [impurity]; it is ignored`, since the
tables are for `check.py`):

```
E_F = 0.3: tau_tr                                                    1000          1000  ok   (Sinitsyn et al. 2007, Eq. 54)
E_F = 0.3: sigma_xy intrinsic                                  -0.0265258    -0.0265258  ok   (Sinitsyn et al. 2007, Eq. 58)
E_F = 0.3: sigma_xy side_jump                                  -0.0353678    -0.0353678  ok   (side jump, Eq. 68)
E_F = 0.3: sigma_xy skew3                                      -0.0353678    -0.0353678  ok   (V1^3 skew, Eq. 72)
E_F = 0.3: sigma_xy total                                       -0.167997     -0.167997  ok   (Sinitsyn et al. 2007, Eq. 2)
omega^(4a): max |ours - Eq. 71| / max |Eq. 71|                1.74713e-15             0  ok   (Sinitsyn et al. 2007, Eq. 71)
magnon cone, T = 0.2: kappa skew3                              0.00925455    0.00925455  ok   (Bose integral of Sinitsyn et al. 2007)
honeycomb, site impurities: max |skew3|, |skew4| / kappa_xx   2.31291e-20             0  ok   (rank-1 T matrix)
honeycomb, T = 0.7: kappa_xy skew3, n_i = 0.04 / 0.01                0.25          0.25  ok   (~ 1/n_i)
```

At E<sub>F</sub> = 0.3 the four extrinsic parts happen to be equal for these parameters; each has its own closed
form and they separate as E<sub>F</sub>, Δ or n<sub>i</sub> change (exercises).


![Massive Dirac fermions: intrinsic, side jump + anomalous distribution and skew parts of sigma_xy against Sinitsyn et al.; the magnon Dirac cone; intrinsic and extrinsic kappa_xy of the honeycomb ferromagnet versus the defect concentration](../../docs/images/tutorial_46_impurity_extrinsic_hall.png)

**What to look at.** (a) σ<sub>xy</sub> parts versus E<sub>F</sub>/Δ; gray lines: Sinitsyn et al.; markers:
Qinetic. (b) The same versus the mass at fixed E<sub>F</sub>. (c) Magnon Dirac cone: κ<sub>xy</sub> parts versus T;
gray lines: the Bose integral of the closed forms. (d) Honeycomb ferromagnet at k<sub>B</sub>T = 0.7 J: the
intrinsic κ<sub>xy</sub> (Matsumoto–Murakami) and the extrinsic parts versus the defect concentration. Only the V1³
skew part grows as 1/n<sub>i</sub>; it dominates in clean samples.

## 🐍 The same from Python

```python
import numpy as np
from qinetic.engines import impurity as IM, lifetimes as LT

H, dH = IM.dirac_hamiltonian(v=1.0, Delta=0.1)
st = IM.shell(H, 0.3, band=1, n_phi=128, dH=dH, k_max=4.0)    # states on the Fermi circle (exact quadrature)
ch = IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(0.01), np.cbrt(0.0005))   # U, n_i, V0, V1
t = IM.ImpurityTransport(st, [ch]).tensors()                  # drude, side_jump, adist, skew3, skew4, hall{...}
print(t["hall"])                                              # side_jump, adist, skew4, skew3: -0.0353678 each (drude_xx 21.2207)
print(IM.dirac_closed_forms(0.3, 0.1, 1.0, 0.01, 0.0005))    # Sinitsyn's closed forms, same keys
# a lattice model on a k grid:
# st = LT.grid_states(model, N=48, window=(0, np.inf), sigma=0.15)
# ch = IM.site_impurities(model, 0.02, V0=0.5, V1=0.5)       or cluster_impurity, white_noise
# IM.ImpurityTransport(st, ch).tensors(T, "heat")            kappa parts, per unit area
# tau = IM.tau_on_grid(model, N, ch, window, sigma); LT.drude_tensor(QKTGrid(model, N), T, tau, "heat")
```

## 📏 Convergence and common mistakes

* **The energy δ on a grid.** On a k grid the δ is a Gaussian of width σ, and the extrinsic parts converge as σ → 0.
  On the QWZ model (tests) all parts are within 0.5 % of the exact Fermi-line result at N = 600, σ = 0.02
  (E<sub>F</sub> − Δ = 0.2). The thermal window must be padded by the δ cutoff so that every state keeps its
  scattering partners (`grid_states` does this). The exact Fermi lines (`shell`, `model_shell`) and
  `thermal_average` avoid σ altogether.
* **Both pieces of ω<sup>(4a)</sup>.** The fourth-order skew rate has two pieces: the self energy next to a virtual
  interband state (2/3 of Eq. (71) for the Dirac model) and the cross term of on-shell and virtual intermediate
  states in \|T<sup>(2)</sup>\|² (1/3). Both are needed.
* **Rank-1 impurities have no skew scattering.** A single-orbital impurity has a factorized T matrix,
  T<sub>ll′</sub> = u<sub>l</sub>(o)* t(E) u<sub>l′</sub>(o); its \|T\|² is symmetric to all orders (and in this model
  its side jump vanishes too, 2 × 10⁻¹⁹). A bond defect has skew scattering, but its third-order rate has no
  C₃-invariant part: the three bond orientations cancel exactly. The substitutional defect (rank 4) gives every part.
* **Crossed diagrams are left out**, as in Sinitsyn et al.; they are discussed by I. A. Ado, I. A. Dmitriev,
  P. M. Ostrovsky and M. Titov, EPL **111**, 37004 (2015).

## 🧪 From the model to a material

The massive Dirac model describes a magnetically doped topological-insulator surface or one valley of a gapped
graphene-like layer. Conductivities here are in units of e²/ħ (e²/h = 1/2π): multiply by 2π to read them
in e²/h, e.g. σ<sup>int</sup> = −0.0265 at E<sub>F</sub> = 0.3 is −Δ/2E<sub>F</sub> = −0.167 e²/h. For magnons, the substitutional defect is a foreign spin (a
non-magnetic or different magnetic ion): its concentration is the knob that separates the intrinsic κ<sub>xy</sub>
(independent of n<sub>i</sub>) from the V1³ skew part (∝ 1/n<sub>i</sub>) in an experiment.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| Dirac, 1/τ_tr, σ_xx (9 Fermi energies, both bands) | = closed form (10⁻⁶) | Eq. (54) |
| σ_xy^int, E_F = 0.11 … 1.2 (Δ = 0.1) | e.g. −0.0265258 at E_F = 0.3 | −Δ/4πE_F, Eq. (58) |
| σ^sj = σ^adist | −0.0353678 at E_F = 0.3 | Eq. (68) |
| σ^sk, Gaussian (V0⁴) and V1³ | −0.0353678, −0.0353678 at E_F = 0.3 | Eq. (72) |
| σ_xy total; Gaussian total at E_F = 0.5 | −0.167997 (E_F = 0.3); −0.105562 | Eq. (2); Eq. (94) |
| σ^sj, σ^sk versus Δ at E_F = 0.4 (6 masses) | = closed form | Eqs. (68), (72) |
| ω^(4a)(φ, φ′) | max relative deviation 2 × 10⁻¹⁵ | Eq. (71) |
| lower band (E_F = −0.3) | σ^sj, σ^adist, σ^sk(V0⁴) even, σ^sk(V1³) odd in E_F | σ_z(H + V)σ_z = −(H(−Δ) − V) |
| magnon cone: κ_xx, κ^sj, κ^adist, κ^sk (4 temperatures) | = Bose integral (10⁻⁷) | Eqs. (54), (68), (72) |
| honeycomb: κ_xy^int, band formula vs Kubo + magnetization | 0.0197514 at T = 0.4 | package, lesson 1.4 |
| honeycomb: κ_xx / κ_yy, symmetric part of κ_xy^ext / κ_xx (3 temperatures) | 1, 5 × 10⁻¹⁶ | C3 |
| honeycomb: κ^sj, κ^adist, κ^sk(V0⁴) at n_i × 4 | ratio 1 | ∝ n_i⁰ |
| honeycomb: κ^sk(V1³), κ_xx at n_i × 4 | ratio 0.25 | ∝ 1/n_i |
| honeycomb: single-site impurities, skew / κ_xx | 2 × 10⁻²⁰ | 0 (rank-1 T matrix) |
| honeycomb: bond defects, V1³ skew of the 3 orientations / 1 orientation | 3 × 10⁻¹⁶ | 0 (C3 average) |

Honeycomb ferromagnet, k_BT = 0.7 J, κ_xy per unit area (k_B²/ħ):

| n_i | intrinsic | side jump | adist | skew (V0⁴) | skew (V1³) | κ_xx |
|---|---|---|---|---|---|---|
| 0.01 | 0.1021 | 0.0227 | 0.0245 | 0.0149 | −1.076 | 82.6 |
| 0.04 | 0.1021 | 0.0227 | 0.0245 | 0.0149 | −0.269 | 20.6 |

The lower band of the Dirac model sees the upper band of the opposite mass and the opposite impurity potential, so
the V1³ skew changes sign with the carrier type and the Gaussian parts do not.

## ✍️ Exercises

1. **Twice as many impurities.** At E<sub>F</sub> = 0.3, double the density at fixed V0 and V1 (`nV2 = 0.02`,
   `nV3 = 0.001`). Which parts change, and by how much?
   <details><summary>Solution</summary>

| part | n<sub>i</sub> | 2n<sub>i</sub> |
|---|---|---|
| τ<sub>tr</sub> | 1000 | 500 |
| σ<sub>xx</sub> | 21.2207 | 10.6103 |
| intrinsic | −0.0265258 | −0.0265258 |
| side jump, anomalous distribution, Gaussian skew | −0.0353678 each | −0.0353678 each |
| V1³ skew | −0.0353678 | −0.0176839 |
| total | −0.167997 | −0.150313 |

σ<sub>xx</sub> ∝ τ halves. The intrinsic, side-jump, anomalous-distribution and Gaussian skew parts are independent of
the density (τ⁰ in the Hall conductivity), while the V1³ skew part goes as n<sub>i</sub>V1³/(n<sub>i</sub>V0²)² ∝ 1/n<sub>i</sub>
and halves. Measuring σ<sub>xy</sub> against σ<sub>xx</sub> separates the two families.

</details>

2. **Gaussian disorder.** Set `nV3 = 0` at E<sub>F</sub> = 0.5 and compare the total with Eq. (94),
   −2ΔE(E² + Δ²)/π(E² + 3Δ²)².
   <details><summary>Solution</summary>

At E<sub>F</sub> = 0.5 with n V1³ = 0: intrinsic −0.0159155, side jump −0.0272837, anomalous distribution
−0.0272837, Gaussian skew −0.035079, total −0.105562. Eq. (94) gives −0.10556195: the same number. For Gaussian
disorder the total Hall conductivity no longer depends on the disorder at all.

</details>

3. **Holes.** Repeat at E<sub>F</sub> = −0.3 (lower band). Which parts change sign?
   <details><summary>Solution</summary>

At E<sub>F</sub> = −0.3 (same |E<sub>F</sub>|, lower band) the extrinsic parts are: side jump, anomalous distribution
and Gaussian skew −0.0353678 each (unchanged), V1³ skew +0.0353678 (sign changed); σ<sub>xx</sub> = 21.2207 and
τ<sub>tr</sub> = 1000 are unchanged. Only the V1³ skew part, the one odd in V1, changes sign. (The script skips the intrinsic part here: `fermi_sea_hall` handles a band filled inside
a Fermi radius, not the hole pocket of the lower band.)

</details>

4. **Far from the gap.** Scan E<sub>F</sub> = 0.11 … 2. How do σ<sup>int</sup> and σ<sup>sj</sup> fall off, and which
   part dominates?
   <details><summary>Solution</summary>

| E<sub>F</sub> | σ<sup>int</sup> | σ<sup>sj</sup> | σ<sup>sk4</sup> | σ<sup>sk3</sup> | total |
|---|---|---|---|---|---|
| 0.11 | −0.0723432 | −0.00721713 | −0.000540 | −0.000198 | −0.0875154 |
| 0.2 | −0.0397887 | −0.0341046 | −0.0219244 | −0.0146163 | −0.144539 |
| 0.3 | −0.0265258 | −0.0353678 | −0.0353678 | −0.0353678 | −0.167997 |
| 0.5 | −0.0159155 | −0.0272837 | −0.035079 | −0.0584651 | −0.164027 |
| 1.0 | −0.00795775 | −0.0152974 | −0.022055 | −0.0735167 | −0.134124 |
| 2.0 | −0.00397887 | −0.00787876 | −0.0117008 | −0.0780056 | −0.109443 |

σ<sup>int</sup> = −Δ/4πE<sub>F</sub> falls as 1/E<sub>F</sub>, and so does the side jump at large E<sub>F</sub>. The V1³ skew
part saturates and dominates far from the gap; near the gap (E<sub>F</sub> = 0.11) the intrinsic part dominates.

</details>


## 🔗 What comes next

* [Lesson 4.7](../47_microscopic_lifetimes): the same impurities as a lifetime channel τ<sub>n</sub>(k) of
  antiferromagnetic magnons, and the extrinsic Hall parts of Bogoliubov magnons.
* [Lesson 1.4](../02_thermal_hall): the intrinsic κ<sub>xy</sub> that this lesson adds to.
* [Lesson 6.5](../67_full_coherence_collisions): the Born collision integral with full band coherences.
