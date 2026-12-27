# 44 · Fitting model parameters to data

**Goal:** turn measured magnon dispersions (inelastic neutron scattering) and thermal Hall curves κ_xy(T) into the
parameters of an input file (J, D, K, B), with error bars.

**Physics.** Each trial set of parameters is written into the input dictionary and the model is rebuilt by linear
spin-wave theory. Its predictions are compared with the data, and `scipy.optimize.least_squares` minimizes
χ² = Σ (model − data)²/σ². The error bars come from the Jacobian at the optimum, Cov = (JᵀJ)⁻¹ (Gauss–Newton). The
correlation matrix shows what the data cannot separate. In a ferromagnet, an easy-axis anisotropy and a field along
the moments shift every magnon by the same amount, so ω(k) alone fixes only their sum.

**Data.** No published data set is shipped: **all data here are synthetic**, generated from `input.toml` (the Néel
honeycomb antiferromagnet, J = 1, D = 0.3, K = −0.1, B = 0.2) with Gaussian noise. The fit must give the known
parameters back. For real data, give k in the length unit of the input (Cartesian) and ω in its energy unit.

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

## Try next

* Fit J₂ too: add a second-neighbour Heisenberg term to the input and `"J2": "interaction.2.J"` to P.
* Fewer k points near Γ: watch the error bars of K and B grow.
