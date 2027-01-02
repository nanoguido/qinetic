# 44 · Fitting model parameters to data

> **Lesson 4.24** · level 4, interactions and collisions · ⏱ 45 minutes · 📈 data analysis (🧲 magnons)
> **Before:** [lesson 4.23](../25_ferroelectric_magnon_valley) (ferroelectric magnon valleys) · **Next:** [lesson 5.1](../45_first_principles_imports) (first-principles imports)

## 🎯 What you will learn

* to turn measured magnon dispersions (inelastic neutron scattering, INS) and thermal Hall curves κ<sub>xy</sub>(T) into the
  parameters of an input file (J, D, K, B), with error bars;
* where the error bars come from (the Jacobian at the optimum) and how to check them (Monte Carlo);
* how the correlation matrix tells you what the data cannot separate;
* a real case: the exchange constants of MnPS₃ from published neutron data, and a bound on a second-neighbour DMI.

**Publications:** least squares and Gauss–Newton errors: W. H. Press, S. A. Teukolsky, W. T. Vetterling and
B. P. Flannery, *Numerical Recipes*, 3rd ed. (Cambridge University Press, 2007), Sec. 15.5. MnPS₃: A. R. Wildes
*et al.*, J. Phys.: Condens. Matter **10**, 6417 (1998); A. R. Wildes *et al.*, Phys. Rev. B **74**, 094422 (2006);
A. R. Wildes, H. Okamoto and D. Xiao, Phys. Rev. B **103**, 024424 (2021).

## 📐 The physics, step by step

*Textbook background:* *Numerical Recipes* (3rd ed.), Ch. 15 (modelling of data: least squares, the covariance matrix,
confidence limits); linear spin-wave theory of the Néel state: A. Auerbach, *Interacting Electrons and Quantum
Magnetism* (Springer, 1994), Ch. 11. The formulas below are in the docstring of `src/qinetic/analysis/fitting.py`.

**1. The forward model.** A trial set of parameters p is written into the input dictionary (each parameter is a
dotted path, e.g. `interaction.1.D`), the model is rebuilt, and linear spin-wave theory gives ω<sub>n</sub>(k) at the
measured k, or the Matsumoto–Murakami κ<sub>xy</sub>(T) on a k grid.

**2. Least squares.** With data y<sub>i</sub> ± σ<sub>i</sub>, `scipy.optimize.least_squares` minimizes

$$
\chi^2(p) = \sum_i r_i^2,\qquad r_i = \frac{y^{\rm model}_i(p) - y_i}{\sigma_i} ,
$$

over all data sets together (Numerical Recipes, Sec. 15.5). A good fit has χ²/dof ≈ 1, dof = (number of data) −
(number of parameters).

**3. Error bars from the Jacobian.** Near the optimum χ² is quadratic in p, and

$$
\mathrm{Cov}(p) = s^2\,(J^TJ)^{-1},\qquad J_{ij} = \frac{\partial r_i}{\partial p_j} ,
$$

with s² = 1 if the σ<sub>i</sub> are true measurement errors (`absolute_sigma=True`), or s² = χ²/dof if they are only relative
weights (the default, as `scipy.optimize.curve_fit`). The correlations C<sub>jk</sub> = Cov<sub>jk</sub>/√(Cov<sub>jj</sub>Cov<sub>kk</sub>) near ±1
flag parameter combinations the data cannot separate.

**4. A textbook degeneracy.** In a collinear ferromagnet an easy-axis anisotropy and a field along the moments shift
every magnon by the same constant: ω(k) → ω(k) + B + const·K. No dispersion measurement, and no κ<sub>xy</sub>(T), can tell
them apart. The fit reports |corr(K, B)| = 1.

**5. MnPS₃.** A honeycomb Néel antiferromagnet with S = 5/2, exchanges J₁, J₂, J₃ and a single-ion anisotropy.
Two closed forms help to read the fit (check_mnps3.py):

$$
\omega(K) = S\,(3J_1 + 3J_3 - 9J_2) + \kappa,\qquad \kappa = -K(2S - 1)\ \text{(the anisotropy field)} ,
$$

so the zone corner fixes mainly 3J₁ + 3J₃ − 9J₂, and the gap at Γ fixes κ(3J₁ + 3J₃). A second-neighbour DMI D₂
(Kane–Mele type) keeps the two branches degenerate (PT symmetry) but shifts both by SD₂ν(k), odd in k: the corners
K and K′ = −K then differ by 6√3 S D₂ = 26 D₂, while the edge centre M does not move. Unpolarized neutrons see this.

## 🧾 The input, line by line

`input.toml` is the "true" model of part 1:

| table | what it says | watch out |
|---|---|---|
| `[model]` | S = 1, `quantum_anisotropy = true` | K(S<sup>z</sup>)² enters as −K(2S − 1)n |
| `[lattice]` | honeycomb, `spins = [1, -1]`: Néel order | two magnon branches |
| `[[interaction]]` | J = 1 (antiferromagnetic), DMI D = 0.3 on shell 2 | — |
| `[anisotropy]`, `[field]` | K = −0.1 (easy axis), B<sub>z</sub> = 0.2 | the field splits the two branches |
| `[calculation]` | T = 0.3 … 2.0: the temperatures of the synthetic κ<sub>xy</sub>(T) data | — |

`mnps3.toml` (part 2) is MnPS₃: S = 5/2, J₁ = 1.54, J₂ = 0.14, J₃ = 0.36 meV, D₂ = 0, K = −0.00215 meV, lengths in
units of the Mn–Mn distance 3.51 Å. The package counts each bond once with J > 0 antiferromagnetic; the published
values (−0.77, −0.07, −0.18 meV with H = Σ J S·S over ordered pairs) become 2|J|.

The fit itself is set up in Python, each parameter as a path into the input:

```python
from qinetic.analysis import fitting as FT
P = {"J": "interaction.0.J", "D": "interaction.1.D", "K": "anisotropy.K", "B": "field.Bz"}
data = [FT.Dispersion(k, omega, sigma),                 # k (M, 2) Cartesian; omega (M,) with band=..., or (M, n_bands)
        FT.HallCurve(T, kappa_xy, sigma, N=36)]         # kappa_xy per unit area (Matsumoto-Murakami formula)
fit = FT.fit_parameters(cfg, P, data, x0=[1.2, 0.2, -0.15, 0.1], absolute_sigma=True)
fit["table"]          # {name: (value, error)};  fit["correlation"], fit["chi2_red"], fit["unidentifiable"]
```

For real data, give k in the length unit of the input (Cartesian) and ω in its energy unit.

## ▶️ Run it

```bash
qkt check tutorials/44_parameter_fitting/input.toml
qkt bands tutorials/44_parameter_fitting/input.toml -o results/tutorial_44
python tutorials/44_parameter_fitting/check.py results/tutorial_44          # ~10 s (40 Monte Carlo fits)
python tutorials/44_parameter_fitting/check_mnps3.py results/tutorial_44    # a few seconds
```

**What `qkt check` tells you:** `magnons : gap = 0.581025, top of the band = 4.85885`: the Néel state is stable and
gapped by the easy axis.

**Part 1, synthetic data** (`check.py`): both Néel branches at 25 k points along Γ–M–K–Γ, with Gaussian noise
σ = 0.01 J, and a κ<sub>xy</sub>(T) curve with 2 % noise. The fit must give the known parameters back:

```
INS, noise-free: max |fit - true| over J, D, K, B                  3.51108e-13            0  ok   (from x0 = 1.3, 0.18, -0.15, 0.14)
INS, noise 0.01: J = 0.9980 +- 0.0012                              -1.58 sigma               ok   (true 1)
INS, noise 0.01: D = 0.3000 +- 0.0009                              +0.01 sigma               ok   (true 0.3)
INS, noise 0.01: K = -0.1008 +- 0.0010                             -0.79 sigma               ok   (true -0.1)
INS, noise 0.01: B = 0.2015 +- 0.0014                              +1.03 sigma               ok   (true 0.2)
INS: chi^2 / dof                                                         0.761               ok   (dof = 46)
INS: Monte Carlo spread (40 fits) / Jacobian error bar, J D K B  0.87, 0.81, 0.88, 0.92     ok   (1 within the 40-sample scatter (~ +-0.11 per 1 sigma)
kappa_xy(T) only (2 % noise): D = 0.3004 +- 0.0019                 +0.23 sigma               ok   (true 0.3)
ferromagnet: K and B along the moments not separable          corr(K, B) = +1.000000         ok   (omega -> omega + B - 2KS(...) uniformly)
```

Every parameter is within 2σ of the truth, χ²/dof = 0.76, and the Jacobian error bars agree with the scatter of 40
fits to independent noise (ratios 0.81–0.92, within the ±0.11 statistical spread of 40 samples).

![Synthetic INS data of the two Néel branches with the fitted bands, and κ_xy(T) data with the fit of D](../../docs/images/tutorial_44_parameter_fitting.png)

**Part 2, MnPS₃** (`check_mnps3.py`). 25 magnon energies of MnPS₃ (triple-axis data of Wildes *et al.* 1998),
digitized from Fig. 13 of Wildes *et al.* 2006 (open copy), each with the published error bar (where visible) plus a
digitization error; q converted from r.l.u. to Cartesian k (`qinetic.analysis.experimental_data`). The zone-boundary
energies and widths come from Table I of Wildes, Okamoto and Xiao 2021. These numbers are read from figures and
tables: quote the original papers, not this file.

```
fit: J1 = 1.551(0.292), J2 = 0.144(0.099), J3 = 0.384(0.024) meV, K = -0.00214(0.00032) meV, kappa = 8.58(1.26) ueV
correlation:
 [[ 1.    0.99 -0.46  0.99]
 [ 0.99  1.   -0.36  0.99]
 [-0.46 -0.36  1.   -0.38]
 [ 0.99  0.99 -0.38  1.  ]]
```

J₁, J₂ and the anisotropy are correlated at |r| = 0.99: the dispersion fixes mainly 3J₁ + 3J₃ − 9J₂ (the zone corner)
and κ(3J₁ + 3J₃) (the gap), as Section 5 says.

![MnPS3 magnons: digitized data, the published model and this fit; 95 % bounds on the second-neighbour DMI](../../docs/images/tutorial_44_mnps3_fit.png)

## 🐍 The same from Python

```python
import numpy as np
from qinetic.analysis import fitting as FT
from qinetic.cli.main import band_path
from qinetic.inputs import config as C

cfg = C.load("tutorials/44_parameter_fitting/input.toml")
P = {"J": "interaction.0.J", "D": "interaction.1.D", "K": "anisotropy.K", "B": "field.Bz"}
model = C.model_from_config(cfg)
k, x, ticks, labels = band_path(model.lattice, 8)                        # 25 points along Gamma-M-K-Gamma
data = FT.synthetic([FT.Dispersion(k, np.zeros((len(k), 2)))], model, noise=0.01, seed=7)
fit = FT.fit_parameters(cfg, P, data, x0=[1.3, 0.18, -0.15, 0.14], absolute_sigma=True)
print(fit["values"], fit["stderr"])
# rounded: [0.998 0.3 -0.1008 0.2015] [0.0012 0.0009 0.001 0.0014]  (true: 1, 0.3, -0.1, 0.2)
```

MnPS₃:

```python
from qinetic.analysis import experimental_data as ED
d = ED.mnps3_dispersion()          # k, omega, sigma, provenance
fit = FT.fit_parameters(cfg_mnps3, {"J1": "interaction.0.J", "J2": "interaction.1.J", "J3": "interaction.2.J",
                                    "K": "anisotropy.K"}, [FT.Dispersion(d["k"], d["omega"], d["sigma"])])
```

## 📏 Convergence and common mistakes

* **A poor start can find a wrong minimum.** Start from literature values or a coarse scan; check χ²/dof.
* **Absolute or relative σ?** With `absolute_sigma=True` the error bars assume the σ's are right; if χ²/dof is far
  from 1, either the model or the σ's are wrong. Without it, the error bars are scaled by √(χ²/dof).
* **Correlations near ±1** mean the data constrain a combination, not the individual parameters. Add data that break
  the degeneracy (e.g. κ<sub>xy</sub>(T) for D, points near Γ for K and B), or fix one parameter.
* **Conventions.** Translate published exchange constants to the package convention (each bond once, J > 0
  antiferromagnetic) before using them as a start.
* **Digitized data carry a digitization error**; add it to the published error bar, as `experimental_data` does.

## 🧪 From the model to a material

Part 2 is the material case. The 1998 dispersion cannot pin down a second-neighbour DMI D₂: a free fit gives
D₂ = 33(38) µeV, i.e. |D₂| < 108 µeV at 95 %. The 2021 IN8 measurement of the J and N points (K and −K) does much
better: the J/N asymmetry at P (M), where D₂ cannot act, measures the set-up offset (92(14) µeV); subtracting it
leaves 19(19) µeV, i.e. |D₂| < 2.1 µeV at 95 %, consistent with Wildes, Okamoto and Xiao's "substantially less than
0.01 meV". The same workflow applies to any magnet with INS data: write the model, point `P` at the parameters, fit,
and read the correlation matrix before quoting numbers.

## 📊 Comparison with the publications

**Part 1** (`check.py`, synthetic round trip):

| quantity | Qinetic | check |
|---|---|---|
| noise-free INS data, J D K B from a poor start | 3.5 × 10⁻¹³ from the truth | true values to 10⁻⁸ |
| noisy INS (σ = 0.01 J) | all within 1.6σ; χ²/dof = 0.761 (46 dof) | within 4σ; χ²/dof ≈ 1 |
| Jacobian error bars vs 40 Monte Carlo fits | ratios 0.87, 0.81, 0.88, 0.92 | 1 within ±0.11 |
| κ<sub>xy</sub>(T) alone (2 % noise) | D = 0.3004 ± 0.0019 | D within 4σ |
| INS + κ<sub>xy</sub> jointly | J 0.9980(11), D 0.3000(8), K −0.1009(10), B 0.2004(11) | every parameter within 4σ, smaller error bar on D |
| ferromagnet, K and B along the moments | corr(K, B) = +1.000000 | not separable |

**Part 2** (`check_mnps3.py`):

| quantity | Qinetic fit | published (package convention) |
|---|---|---|
| J₁ (meV) | 1.55(29) | 1.54(18) |
| J₂ (meV) | 0.14(10) | 0.14(6) |
| J₃ (meV) | 0.384(24) | 0.36(2) |
| anisotropy field κ (µeV) | 8.6(1.3) | 8.6(9) (gμ<sub>B</sub>H<sub>A</sub>) |
| χ²/dof | 2.77 (21 dof) | errors scaled by √(χ²/dof) |
| ω(Γ), ω(K) with the published J's | 0.495, 11.11 meV | 0.499(3) meV; 11.12 meV (Fig. 13) |

<details><summary>The second-neighbour DMI D₂: all bounds</summary>

| 95 % bound on \|D₂\| | value | data |
|---|---|---|
| dispersion fit with D₂ free | 108 µeV (D₂ = 33(38) µeV) | 1998 dispersion |
| J/N widths (if domains mix J and N, a doublet) | 12 µeV | IN8 widths vs resolution, 2021 |
| **J/N energies at ±Q, corrected by the same difference at P** | **2.1 µeV** | IN8 2021 Table I: 19(19) µeV |
| Wildes, Okamoto and Xiao (2021) | "substantially less than 0.01 meV" | |

```
omega(K) - omega(-K) per unit D2                                             25.9808      25.9808  ok   (2 S |nu(K)| = 6 sqrt3 S)
dispersion fit with D2 free: D2 = 33.0(38.4) ueV, consistent with 0        0.0329518            0  ok   (2 sigma)
IN8 J/N asymmetry corrected by P: 19(19) ueV, consistent with 0            0.0185185            0  ok   (PRB 103, 024424, Table I)
95 % bound from the J/N centres: |D2| < 2.1 ueV      (widths, if domains mix J and N: 12.1 ueV; dispersion fit: 108 ueV)   ok
width bound: no excess width over the resolution           W = 1.075(0.019), W_res = 1.085(0.04) meV               ok   (PRB 103, 024424, Table I)
```
</details>

## ✍️ Exercises

The answers come from the Python block (25 k points along Γ–M–K–Γ, both branches, seed 7,
`absolute_sigma=True`) and from `check_mnps3.py`. Values are rounded to four digits.

**1. Three times the noise.** Repeat the fit with `noise=0.03`. How do the values, error bars and χ²/dof change?

<details><summary>Solution</summary>

```
noise 0.01 values [ 0.998   0.3    -0.1008  0.2015] stderr [0.0012 0.0009 0.001  0.0014] chi2_red 0.761
noise 0.03 values [ 0.9941  0.3    -0.1024  0.2044] stderr [0.0037 0.0028 0.003  0.0042] chi2_red 0.761
```

The error bars triple (the Jacobian is the same, σ is three times larger), and so do the deviations from the truth:
the same seed draws the same noise, only scaled. χ²/dof does not change for the same reason. The correlations do not
change either: they depend on the Jacobian, not on σ.
</details>

**2. Who fixes K?** Keep only the k points with |k| > 1 (drop the region around Γ).

<details><summary>Solution</summary>

```
points kept far from Gamma: 17 of 25
no Gamma: values [ 1.0024  0.2982 -0.0937  0.2022] stderr [0.0042 0.0011 0.0087 0.0017]
 correlation
 [[ 1.   -0.7   0.96 -0.  ]
```

The error bar of K grows ninefold (0.0010 → 0.0087) and corr(J, K) jumps from 0.58 to 0.96. The easy-axis anisotropy
shows up mainly in the gap at Γ; far from Γ its effect looks like a change of J.
</details>

**3. K and B in the antiferromagnet.** In the ferromagnet K and B are inseparable (corr = +1). Look at the correlation
matrix of the Néel fit: are they separable here?

<details><summary>Solution</summary>

```
 correlation
 [[ 1.   -0.79  0.58 -0.  ]
 [-0.79  1.   -0.27  0.  ]
 [ 0.58 -0.27  1.    0.  ]
 [-0.    0.    0.    1.  ]]
```

Yes: B is uncorrelated with everything (last row). In the Néel state the field along the moments shifts the two
branches in opposite directions (±B, they carry opposite S<sup>z</sup>), while K changes the gap of both. Measuring both
branches separates them exactly. J and D remain correlated (−0.79): both shape the dispersion away from Γ.
</details>

**4. Absolute or scaled error bars?** `check_mnps3.py` also fits MnPS₃ with `absolute_sigma=True`. Relate its
err(J₁) to the default one.

<details><summary>Solution</summary>

```
fit: J1 = 1.551(0.292), J2 = 0.144(0.099), J3 = 0.384(0.024) meV, K = -0.00214(0.00032) meV, kappa = 8.58(1.26) ueV
fit: chi^2/dof = 2.77 (21 dof)
fit with absolute sigmas: same values          err(J1) = 0.175 meV
```

The values are the same; only the error bars differ by √(χ²/dof) = √2.77 = 1.66: 0.175 × 1.66 = 0.29 meV. A χ²/dof of
2.8 says the quoted σ's (published error bars plus digitization) are too small, or the model misses something, so the
scaled (larger) error bars are the honest ones.
</details>

**5. Why only a bound on D₂?** `check_mnps3.py` prints ω(K) − ω(−K) = 25.98 D₂. With the IN8 J/N asymmetry corrected by
P, 19(19) µeV, what is D₂?

<details><summary>Solution</summary>

```
omega(K) - omega(-K) per unit D2                                             25.9808      25.9808  ok   (2 S |nu(K)| = 6 sqrt3 S)
IN8 J/N asymmetry corrected by P: 19(19) ueV, consistent with 0            0.0185185            0  ok   (PRB 103, 024424, Table I)
95 % bound from the J/N centres: |D2| < 2.1 ueV
```

D₂ = 19(19) µeV / 25.98 = 0.7(0.7) µeV, consistent with zero; the 95 % bound is |D₂| < 2.1 µeV. The factor 26 is
what makes the J/N energies so sensitive: a splitting of the corners measures D₂ twenty-six times magnified.
</details>

## 🔗 What comes next

* [Lesson 5.1](../45_first_principles_imports): start from first principles instead of fitting.
* [Lesson 1.6](../11_neutron_scattering): the neutron structure factor, i.e. which branches INS actually sees.
* [Lesson 2.1](../03_spin_nernst): the spin Nernst effect of the same honeycomb antiferromagnet, which a D₂ would
  produce.
