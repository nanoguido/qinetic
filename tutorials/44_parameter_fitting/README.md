# 44 · Fitting model parameters to data

**Goal:** turn measured magnon dispersions (inelastic neutron scattering) and thermal Hall curves κ_xy(T) into the
parameters of an input file (J, D, K, B), with error bars.

**Physics.** Each trial set of parameters is written into the input dictionary and the model is rebuilt by linear
spin-wave theory. Its predictions are compared with the data, and `scipy.optimize.least_squares` minimizes
χ² = Σ (model − data)²/σ². The error bars come from the Jacobian at the optimum, Cov = (JᵀJ)⁻¹ (Gauss–Newton). The
correlation matrix shows what the data cannot separate. In a ferromagnet, an easy-axis anisotropy and a field along
the moments shift every magnon by the same amount, so ω(k) alone fixes only their sum.

**Data.** Part 1 uses **synthetic** data, generated from `input.toml` (the Néel
honeycomb antiferromagnet, J = 1, D = 0.3, K = −0.1, B = 0.2) with Gaussian noise. The fit must give the known
parameters back. Part 2 fits published neutron data of MnPS₃. For real data, give k in the length unit of the
input (Cartesian) and ω in its energy unit.

## Run

```bash
qkt check tutorials/44_parameter_fitting/input.toml
qkt bands tutorials/44_parameter_fitting/input.toml -o results/tutorial_44
python tutorials/44_parameter_fitting/check.py results/tutorial_44       # ~1-2 min (40 Monte Carlo fits)
```

## Input

`input.toml` is the "true" model. The fit is set up in Python, each parameter given as a path into the input:

```python
from qinetic.analysis import fitting as FT
P = {"J": "interaction.0.J", "D": "interaction.1.D", "K": "anisotropy.K", "B": "field.Bz"}
data = [FT.Dispersion(k, omega, sigma),                 # k (M, 2); omega (M,) with band=..., or (M, n_bands)
        FT.HallCurve(T, kappa_xy, sigma, N=36)]         # kappa_xy per unit area (Matsumoto-Murakami formula)
fit = FT.fit_parameters(cfg, P, data, x0=[1.2, 0.2, -0.15, 0.1], absolute_sigma=True)
fit["table"]          # {name: (value, error)};  fit["correlation"], fit["chi2_red"], fit["unidentifiable"]
```

`absolute_sigma=True` treats σ as measurement errors. Without it, the error bars are scaled by χ²/dof, as in
`scipy.optimize.curve_fit`.

![Synthetic INS data of the two Néel branches with the fitted bands, and κ_xy(T) data with the fit of D](../../docs/images/tutorial_44_parameter_fitting.png)

## Comparison (`check.py`)

| quantity | check |
|---|---|
| noise-free INS data, J D K B from a poor start | true values to 10⁻⁸ |
| noisy INS (σ = 0.01 J) | each parameter within 4σ of the truth; χ²/dof ≈ 1 |
| Jacobian error bars | equal to the scatter of 40 fits to independent noise |
| κ_xy(T) alone (2 % noise) | D within 4σ |
| INS + κ_xy jointly | every parameter within 4σ, smaller error bar on D |
| ferromagnet, K and B along the moments | correlation −1: not separable |

## Part 2: MnPS₃ from published neutron data

```bash
python tutorials/44_parameter_fitting/check_mnps3.py results/tutorial_44      # ~30 s
```

**Data and provenance** (`qinetic.analysis.experimental_data`). 25 magnon energies of MnPS₃ (triple-axis data of
Wildes et al., J. Phys.: Condens. Matter **10**, 6417 (1998)), digitized from Fig. 13 of A. R. Wildes *et al.*,
PRB **74**, 094422 (2006) (open copy). Each point carries the published error bar (where visible) plus a
digitization error; q is converted from r.l.u. to Cartesian k. The zone-boundary energies and widths come from
Table I of A. R. Wildes, H. Okamoto and D. Xiao, PRB **103**, 024424 (2021). These are read from figures and tables:
quote the original papers, not this file.

**Model** (`mnps3.toml`). Honeycomb Néel antiferromagnet, S = 5/2, J₁, J₂, J₃ and a single-ion anisotropy K
(`quantum_anisotropy`: field κ = −K(2S−1)). The package counts each bond once with J > 0 antiferromagnetic; the
published values (−0.77, −0.07, −0.18 meV, H = Σ J S·S over ordered pairs) become 2|J|.

```python
from qinetic.analysis import experimental_data as ED, fitting as FT
d = ED.mnps3_dispersion()          # k, omega, sigma, provenance
fit = FT.fit_parameters(cfg, {"J1": "interaction.0.J", "J2": "interaction.1.J", "J3": "interaction.2.J",
                              "K": "anisotropy.K"}, [FT.Dispersion(d["k"], d["omega"], d["sigma"])])
```

![MnPS3 magnons: digitized data, the published model and this fit; 95 % bounds on the second-neighbour DMI](../../docs/images/tutorial_44_mnps3_fit.png)

| quantity (`check_mnps3.py`) | Qinetic fit | published (package convention) |
|---|---|---|
| J₁ (meV) | 1.55(29) | 1.54(18) |
| J₂ (meV) | 0.14(10) | 0.14(6) |
| J₃ (meV) | 0.384(24) | 0.36(2) |
| anisotropy field κ (µeV) | 8.6(1.3) | 8.6(9) (gμ_B H_A) |
| χ²/dof | 2.8 (21 dof) | errors scaled by √(χ²/dof) |
| ω(Γ), ω(K) with the published J's | 0.495, 11.11 meV | 0.499(3) meV; 11.12 meV (Fig. 13) |

J₁, J₂ and the anisotropy are strongly correlated (|r| ≈ 0.99): the dispersion fixes mainly 3J₁ + 3J₃ − 9J₂ (the
zone corner) and κ(3J₁ + 3J₃) (the gap).

**The second-neighbour DMI D₂ (Kane–Mele type).** In the collinear Néel state it keeps the two magnon branches
degenerate (PT symmetry) and shifts both by S D₂ ν(k), odd in k. The corners K and K′ = −K (the J and N points)
then differ by 6√3 S D₂ = 26 D₂; the edge centre M (P) does not move. Unpolarized neutrons see this shift, but the
fit of the 1998 dispersion cannot pin it down.

| 95 % bound on \|D₂\| | value | data |
|---|---|---|
| dispersion fit with D₂ free | 108 µeV (D₂ = 33(38) µeV) | 1998 dispersion |
| J/N widths (if domains mix J and N, a doublet) | 12 µeV | IN8 widths vs resolution, 2021 |
| **J/N energies at ±Q, corrected by the same difference at P** | **2.1 µeV** | IN8 2021 Table I: 19(19) µeV |
| Wildes, Okamoto and Xiao (2021) | "substantially less than 0.01 meV" | |

The J/N asymmetry at P, where D₂ cannot act, measures the set-up offset (92(14) µeV); subtracting it leaves
19(19) µeV, i.e. |D₂| < 2.1 µeV at 95 %.

## Try next

* Fit J₂ too: add a second-neighbour Heisenberg term to the input and `"J2": "interaction.2.J"` to P.
* Fewer k points near Γ: watch the error bars of K and B grow.
