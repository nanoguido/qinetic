# 41 · Dipolar magnons of a YIG film and condensation at ±k_min

> **Lesson 4.4** · level 4, interactions and collisions · ⏱ 45 minutes · 🧲 magnons
> **Before:** [lesson 4.3](../40_noncollinear_magnons) (non-collinear magnons) · **Next:** [lesson 4.5](../42_spin_pumping_ishe) (spin pumping and ISHE)

## 🎯 What you will learn

* to add the long-range magnetic dipole–dipole interaction to a spin-wave model (Ewald sums, films);
* to recover the classic film modes: Kittel, Damon–Eshbach and backward volume;
* why the backward-volume branch has two minima ±k<sub>min</sub>, where pumped magnons condense in YIG;
* to count a 2D magnon gas of two pockets and to ask where its condensate sits.

**Publications:** B. A. Kalinikos and A. N. Slavin, J. Phys. C **19**, 7013 (1986), Eq. (45); S. O. Demokritov,
V. E. Demidov, O. Dzyapko, G. A. Melkov, A. A. Serga, B. Hillebrands and A. N. Slavin, Nature **443**, 430 (2006).

## 📐 The physics, step by step

*Textbook background:* D. D. Stancil and A. Prabhakar, *Spin Waves: Theory and Applications* (Springer, 2009), the
chapters on magnetostatic modes of films; Ewald summation in N. W. Ashcroft and N. D. Mermin, *Solid State Physics*
(Saunders, 1976), App. F.

**1. Dipoles on a lattice.** Every pair of spins couples through

$$
H_{\rm dip} = \frac12\sum_{i\neq j}E_d\,\mathbf S_i^{\rm T}\,\frac{1-3\hat{\mathbf r}_{ij}\hat{\mathbf r}_{ij}}{r_{ij}^3}\,\mathbf S_j,
\qquad E_d = \frac{\mu_0(g\mu_B)^2}{4\pi l^3}.
$$

Its Bloch sum converges slowly (1/r³ in 2D and 3D), so `qinetic.models.dipolar` computes it by Ewald summation: in
3D (bulk, with a demagnetizing tensor for the k = 0 shape term) and for films of any number of layers, whose
demagnetizing field comes out of the sums. The tensor enters the BdG Hamiltonian like any other bilinear exchange.

**2. YIG on a coarse lattice.** Following A. Kreisel, F. Sauli, L. Bartosch and P. Kopietz, Eur. Phys. J. B **71**, 59
(2009), YIG is a simple-cubic lattice of 12.376 Å cells with S = 14.2. Cells of 4³ (and 2³) unit cells keep M<sub>s</sub>
and the exchange stiffness: exact for kl ≪ 1. A film of thickness d is L = d/l layers.

**3. Film modes** (in-plane M, lowest thickness mode, Kalinikos and Slavin Eq. (45)):

$$
\omega^2 = (h+\omega_{\rm ex}k^2)\,\big(h+\omega_{\rm ex}k^2+\omega_M F_{00}\big),\qquad
F_{00} = P + \sin^2\!\theta\Big[1-P(1+\cos^2\phi) + \frac{\omega_M P(1-P)\sin^2\phi}{h+\omega_{\rm ex}k^2}\Big],
$$

P = 1 − (1 − e<sup>−kd</sup>)/kd, h = γH, ω<sub>M</sub> = γ4πM<sub>s</sub>, φ the angle between k and M, θ = π/2
in plane.
* k → 0: Kittel's √(h(h + ω<sub>M</sub>)) (C. Kittel, Phys. Rev. **73**, 155 (1948));
* k ⊥ M: the Damon–Eshbach surface mode √(h(h + ω<sub>M</sub>) + (ω<sub>M</sub>²/4)(1 − e<sup>−2kd</sup>)),
  which rises with k (R. W. Damon and J. R. Eshbach, J. Phys. Chem. Solids **19**, 308 (1961));
* k ∥ M: the backward-volume mode, which first **falls** (the dynamic surface charges weaken) until exchange,
  ω<sub>ex</sub>k², turns it up. The result is two degenerate minima at ±k<sub>min</sub>.

**4. Condensation at ±k<sub>min</sub>.** Pumped magnons thermalize to the bottom of the spectrum, and above a critical
density they pile up at ±k<sub>min</sub> (Demokritov et al. 2006). Near each minimum the pocket is parabolic with
masses m<sub>x</sub> (along M) and m<sub>y</sub>, so a 2D gas of two pockets has

$$
n = -\frac{2mT}{2\pi}\ln\!\big(1-e^{(\mu-E_{\min})/T}\big),\qquad m = \sqrt{m_xm_y},
$$

which diverges only logarithmically as μ → E<sub>min</sub>: a strictly 2D gas does not condense, the thickness
modes and interactions decide (lesson 4.14). The ideal gas shares the condensate equally between ±k<sub>min</sub>.
With a contact repulsion, a single condensate costs less (W = 4B > 2A); in YIG the dipolar four-magnon terms decide,
and they are not in this contact model (I. S. Tupitsyn, P. C. E. Stamp and A. L. Burin, Phys. Rev. Lett. **100**,
257202 (2008); F. Li, W. M. Saslow and V. L. Pokrovsky, Sci. Rep. **3**, 1372 (2013)).

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 910.86` = M<sub>s</sub>l³/2μ<sub>B</sub> of a cell of 4³ YIG unit cells (l = 4.95 nm) | energies in GHz (h × 1 GHz), lengths in l |
| `[lattice]` | square layer, one site, `directions = [[1, 0, 0]]` | magnetization in plane, along x |
| `[[interaction]]` heisenberg | `J = -0.064834`: \|J\|S = 59.05 GHz = ρ<sub>ex</sub>/l² | ferromagnetic (J < 0); keeps the YIG stiffness |
| `[field]` | `B = [2.7992, 0, 0]`: γH for H = 1000 Oe along M | |
| `[film]` | `thickness_nm = 50`, `field_Oe = 1000`, `cells = [4, 2]` | read by `check.py` only: two discretizations (L = 10, 20) for the 1/L extrapolation |

`qkt bands` shows the exchange-only layer; `check.py` stacks the layers and adds the dipoles.

## ▶️ Run it

```bash
qkt check tutorials/41_dipolar_yig_film_bec/input.toml          # warns that [film] is read by check.py only
qkt bands tutorials/41_dipolar_yig_film_bec/input.toml -o results/tutorial_41     # one layer, exchange only
python tutorials/41_dipolar_yig_film_bec/check.py results/tutorial_41             # ~1 min
```

**What `check.py` prints** (excerpt):

```
uniform mode (GHz), L = 10, 20 -> 1/L = 0                  4.64205      4.64203  ok   (Kittel sqrt(h (h + w_M)))
backward volume, kd = 0.5 (GHz)                            4.47732      4.47708  ok   (Kalinikos-Slavin Eq. 45 (n = 0))
Damon-Eshbach, kd = 0.5 (GHz)                              5.19086      5.20994  ok   (KS Eq. 45; n = 0-1 coupling neglected there)
backward-volume minimum k_min d                           0.458869     0.459389  ok   (KS Eq. 45)
  k_min (rad/cm)                                           92693.3      92798.3  ok   (two minima at +-k_min)
  depth below Kittel (GHz)                                0.166006     0.166192  ok   (KS Eq. 45)
condensate in the two minima +-k_min    k = (+0.0461, +0.0000), (-0.0461, +0.0000) / l   ok   (Demokritov et al. 2006)
  shared equally (ideal gas): n(+k) / n(-k)                      1            1  ok   (E(k) = E(-k))
  contact repulsion: one condensate (W = 4B > 2A)      W/A = 4.000               ok   (exchange term; YIG: dipolar quartic terms decide)
```

the film reproduces Kittel and the backward-volume branch of Kalinikos–Slavin; the Damon–Eshbach rows differ by the
thickness-mode coupling that Eq. (45) leaves out (see Convergence).


![YIG film dispersions (Ewald lattice vs Kalinikos–Slavin) with the backward-volume minimum; the two pockets at ±k_min in the (k_x, k_y) plane with the condensate; two-pocket magnon density against the parabolic formula](../../docs/images/tutorial_41_dipolar_yig_bec.png)

**What to look at.** Left: the lattice film (points) on the Kalinikos–Slavin curves: Damon–Eshbach rising, backward
volume dipping below Kittel (dashed) to the minimum at k<sub>min</sub>d ≈ 0.46. Middle: the two pockets in the
(k<sub>x</sub>, k<sub>y</sub>) plane, elongated across M (m<sub>y</sub> ≠ m<sub>x</sub>), with the condensate.
Right: the two-pocket density against the parabolic formula.

## 🐍 The same from Python

```python
import numpy as np
from qinetic.models import dipolar as DP

p = DP.yig_film(50e-9, 1000.0, cell=4)                   # L, l, S, J, Ed, h, wM, wex, d
print(p["L"], p["h"], p["wM"])                           # 10.0 2.799249 4.898686   (layers; h and wM in GHz)
print(DP.kittel(p["h"], p["wM"], (0, 1, 0)))             # 4.642029293490544   (GHz)
film = DP.film_ferromagnet(p["L"], p["S"], p["J"], B=p["h"], Ed=p["Ed"])    # or DP.add_dipolar(model, Ed)
print(DP.bdg_energies(film, np.zeros((1, 2)))[0, 0])     # the uniform mode of the 10-layer film
bv = DP.backward_volume_minimum(1.0, p["h"], p["wM"], p["wex"] / p["d"] ** 2)   # k in units of 1/d
# DP.kalinikos_slavin(k, d, h, wM, wex, phi); DP.pocket(film, kmax); B.MagnonGas.window(...) for the gas
```

## 📏 Convergence and common mistakes

* **Thickness modes.** Kalinikos–Slavin Eq. (45) keeps only the lowest thickness mode. For k ∥ M the lattice agrees
  with it to 10⁻³. For k ⊥ M (Damon–Eshbach, and the transverse mass m<sub>y</sub>) the dipolar coupling to the first
  thickness mode, which Eq. (45) leaves out, shifts the lattice result; the shift grows with the thickness.
* **Discretization.** The surface layers make the film energies converge as 1/L: `check.py` extrapolates from L = 10
  and 20. Cells must stay small against 1/k.
* **Field units.** `[field]` is in the energy unit (GHz here): γH = 2.80 GHz per kOe, not the field in Oe.
* **Thick films.** Demokritov's 5 µm film needs cell = 32 or more, and many thickness modes then cross the
  backward-volume branch: the single-mode formula is no longer enough.

## 🧪 From the model to a material

The numbers here are YIG's: 4πM<sub>s</sub> = 1750 G, exchange stiffness 5.17 × 10⁻¹³ Oe m², and a 1000 Oe field.
Brillouin light scattering (lesson 3.11) measures exactly these branches, and Demokritov et al. saw the condensate at
±k<sub>min</sub> ≈ 10⁵ rad/cm in a 5.1 µm film pumped by microwaves. Change `thickness_nm` and `field_Oe` to follow
k<sub>min</sub> and the depth of the minimum (exercises 2–3).

## 📊 Comparison with the publication (`check.py`, d = 49.5 nm, L = 10 and 20 → 1/L = 0)

| quantity | Qinetic | expected |
|---|---|---|
| one layer + Ewald dipoles, uniform mode (GHz) | 4.75623 | √(h(h + 3/2 cSE_d)), c = 9.0336 |
| uniform mode of the film (GHz) | 4.64205 | Kittel 4.64203 |
| backward volume, kd = 0.5, 1 (GHz) | 4.47732, 4.69000 | KS 4.47708, 4.68907 |
| Damon–Eshbach, kd = 0.1, 0.5 (GHz) | 4.76484, 5.19086 | KS 4.76604, 5.20994 |
| k_min d (rad/cm) | 0.45887 (9.27·10⁴) | KS 0.45939 (9.28·10⁴) |
| E_min, depth below Kittel (GHz) | 4.47604, 0.16601 | KS 4.47584, 0.16619 |
| pocket mass m_x (1/GHz d²) | 0.65922 | KS 0.66003 |
| m_y lattice/KS − 1, d = 25, 50, 100 nm | +0.3%, +2.4%, +7.2% | → 0 for thin films |
| two-pocket density, δ/T = 1, 0.3, 0.1 | 7.522, 22.16, 38.66 (·10⁻⁷) | 7.511, 22.11, 38.52 (parabolic) |
| condensate at ±k_min, n(+k)/n(−k) | 1 | 1 (ideal gas) |
| contact coefficients A₊/A₋, B/A | 1, 1 | mirror symmetry |

## ✍️ Exercises

1. **Kittel in a field.** Compute the uniform mode of the 50 nm film for H = 500, 1000 and 2000 Oe
   (`DP.yig_film(50e-9, H, cell=4)`, `DP.kittel`).
   <details><summary>Solution</summary>

| H (Oe) | h (GHz) | ω<sub>M</sub> (GHz) | Kittel f (GHz) |
|---|---|---|---|
| 500 | 1.3996 | 4.8987 | 2.96905 |
| 1000 | 2.7992 | 4.8987 | 4.64203 |
| 2000 | 5.5985 | 4.8987 | 7.66606 |

ω<sub>M</sub> = γ4πM<sub>s</sub> does not depend on the field; h = γH does. In-plane magnetization: f = √(h(h + ω<sub>M</sub>)),
which grows more slowly than h at low field.

</details>

2. **Thicker films, deeper minima.** Find k<sub>min</sub> and the depth of the backward-volume minimum for
   d = 25, 50, 100, 200 and 1000 nm at 1000 Oe (`DP.backward_volume_minimum`).
   <details><summary>Solution</summary>

| d (nm) | k<sub>min</sub>d | k<sub>min</sub> (rad/cm) | E<sub>min</sub> (GHz) | depth (GHz) |
|---|---|---|---|---|
| 25 | 0.13140 | 5.2561 × 10⁴ | 4.59379 | 0.04824 |
| 50 | 0.45939 | 9.1878 × 10⁴ | 4.47584 | 0.16619 |
| 100 | 1.27643 | 1.2764 × 10⁵ | 4.20133 | 0.44070 |
| 200 | 2.69086 | 1.3454 × 10⁵ | 3.82195 | 0.82008 |
| 1000 | 9.18388 | 9.1839 × 10⁴ | 3.17682 | 1.46521 |

The dipolar dip below Kittel deepens with d (its scale is kd), while exchange (∝ k²) limits how far out the
minimum can move: k<sub>min</sub> in rad/cm is largest near d = 200 nm and falls again for the 1 µm film. Thick films
have the deep minimum in which Demokritov et al. condensed magnons (their films were several µm thick).

</details>

3. **Surface vs volume waves.** At kd = 0.1, 0.5, 1 and 2, compare the backward-volume and Damon–Eshbach
   frequencies of the 50 nm film. Where does the Damon–Eshbach mode go at large kd without exchange?
   <details><summary>Solution</summary>

| kd | backward volume (GHz) | Damon–Eshbach (GHz) | DE without exchange (GHz) |
|---|---|---|---|
| 0.1 | 4.57665 | 4.76604 | 4.75772 |
| 0.5 | 4.47708 | 5.20994 | 5.03396 |
| 1 | 4.68907 | 5.80315 | 5.17067 |
| 2 | 6.12955 | 7.60354 | 5.23811 |

The backward-volume mode first drops below Kittel (4.642) and then rises; the Damon–Eshbach mode rises from the
start. Without exchange it saturates at h + ω<sub>M</sub>/2 = 5.24859 GHz, the surface-wave limit of Damon and
Eshbach; with exchange it keeps growing as k².

</details>

4. **The lattice film in a stronger field.** Build the 10-layer film at 2000 Oe and compare its uniform mode with
   Kittel.
   <details><summary>Solution</summary>

The 10-layer film at 2000 Oe gives a uniform mode at 7.68004 GHz against Kittel's 7.66606 GHz: 0.18 % above. The difference is a finite-thickness effect of the
discrete layers: `check.py` reaches Kittel (4.64205 vs 4.64203 at 1000 Oe) only after extrapolating L = 10 and 20 to
1/L → 0.

</details>


## 🔗 What comes next

* [Lesson 4.5](../42_spin_pumping_ishe): pumping a spin current into Pt from these modes.
* [Lesson 4.14](../34_magnon_bec_josephson): magnon Bose–Einstein condensation and Josephson effects.
* [Lesson 3.11](../55_brillouin_light_scattering): measuring the Damon–Eshbach line with light.
