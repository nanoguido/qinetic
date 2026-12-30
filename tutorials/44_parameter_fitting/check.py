"""Tutorial 44: fitting model parameters to data (analysis.fitting).  Synthetic data from the model of input.toml (no
published data set is shipped: every number here is a round trip on a known model).  Checks:
  * INS: both magnon branches of the Neel honeycomb antiferromagnet along Gamma-M-K-Gamma.  Noise-free data give the
    true J, D, K, B back to 1e-8; with noise (0.01 J) the fit agrees within the Gauss-Newton error bars, chi^2/dof ~ 1,
    and the error bars agree with the spread of 40 fits to independent noise realizations (Monte Carlo);
  * kappa_xy(T) (Matsumoto-Murakami band formula): D from the thermal Hall curve alone (2 % noise), and a joint fit of
    the dispersion and kappa_xy;
  * a ferromagnet: a uniform easy-axis anisotropy and a field along the moments shift every magnon by the same amount,
    so omega(k) cannot separate them: the fit reports a correlation of -1 (or an unidentifiable pair).
Error bars: Cov = s^2 (J^T J)^-1 from the Jacobian of the weighted residuals (Numerical Recipes, Sec. 15.5), s^2 = 1
with absolute sigmas."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, save_figure, style, pick  # noqa: E402

from qinetic.analysis import fitting as FT                     # noqa: E402
from qinetic.cli.main import band_path                         # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_44")
cfg = inputs(HERE)
r = Report("Tutorial 44: parameter fitting (synthetic INS and kappa_xy data, round trip)")

P = {"J": "interaction.0.J", "D": "interaction.1.D", "K": "anisotropy.K", "B": "field.Bz"}
true = np.array([FT.get_path(cfg, p) for p in P.values()])
model = C.model_from_config(cfg)
k, x, ticks, labels = band_path(model.lattice, 8)              # 25 points along Gamma-M-K-Gamma
template = [FT.Dispersion(k, np.zeros((len(k), 2)))]
x0 = true * np.array([1.3, 0.6, 1.5, 0.7])                     # a poor starting point

# ------------------------------------------------------------------ 1. INS dispersion
clean = FT.synthetic(template, model)
f0 = FT.fit_parameters(cfg, P, clean, x0=x0, absolute_sigma=True)
r.close("INS, noise-free: max |fit - true| over J, D, K, B", np.max(np.abs(f0["values"] - true)), 0.0, atol=1e-8,
        source=f"from x0 = {', '.join(f'{v:g}' for v in x0)}")
noise = 0.01
data = FT.synthetic(template, model, noise=noise, seed=7)
f = FT.fit_parameters(cfg, P, data, x0=x0, absolute_sigma=True)
z = (f["values"] - true) / f["stderr"]
for n, v, e, t in zip(P, f["values"], f["stderr"], true):
    r.true(f"INS, noise {noise}: {n} = {v:.4f} +- {e:.4f}", abs(v - t) < 4 * e, f"{(v - t) / e:+.2f} sigma",
           source=f"true {t:g}")
r.true("INS: chi^2 / dof", 0.5 < f["chi2_red"] < 1.6, f"{f['chi2_red']:.3f}", source=f"dof = {f['dof']}")
mc = np.array([FT.fit_parameters(cfg, P, FT.synthetic(template, model, noise=noise, seed=100 + s), x0=true,
                                 absolute_sigma=True)["values"] for s in range(pick(40, 4))])
ratio = mc.std(0, ddof=1) / f["stderr"]
r.true("INS: Monte Carlo spread (40 fits) / Jacobian error bar, J D K B", np.all((ratio > 0.65) & (ratio < 1.45)),
       ", ".join(f"{v:.2f}" for v in ratio), source="1 within the 40-sample scatter (~ +-0.11 per 1 sigma)")

# ------------------------------------------------------------------ 2. thermal Hall curve
Ts = np.array(cfg["calculation"]["temperatures"], float)
hall = FT.synthetic([FT.HallCurve(Ts, np.zeros(len(Ts)), N=pick(36, 12))], model, noise=0.02, seed=3, relative=True)
fD = FT.fit_parameters(cfg, {"D": P["D"]}, hall, x0=[0.15], absolute_sigma=True)
r.true(f"kappa_xy(T) only (2 % noise): D = {fD['values'][0]:.4f} +- {fD['stderr'][0]:.4f}",
       abs(fD["values"][0] - true[1]) < 4 * fD["stderr"][0], f"{(fD['values'][0] - true[1]) / fD['stderr'][0]:+.2f} sigma",
       source=f"true {true[1]:g}")
fj = FT.fit_parameters(cfg, P, data + hall, x0=x0, absolute_sigma=True)
r.true("joint INS + kappa_xy fit: every parameter within 4 sigma", np.all(np.abs(fj["values"] - true) < 4 * fj["stderr"]),
       ", ".join(f"{n} {v:.4f}+-{e:.4f}" for n, v, e in zip(P, fj["values"], fj["stderr"])))
r.true("joint fit: error bar of D below the INS-only one", fj["stderr"][1] <= 1.02 * f["stderr"][1],
       f"{fj['stderr'][1]:.4f} vs {f['stderr'][1]:.4f}", source="more data (Jacobians at slightly different optima: 2 % margin)")

# ------------------------------------------------------------------ 3. a degenerate pair (ferromagnet)
fm = copy.deepcopy(cfg)
fm["lattice"]["spins"] = [1, 1]
fm["interaction"][0]["J"] = -1.0
mfm = C.model_from_config(fm)
kf, _, _, _ = band_path(mfm.lattice, 8)
dfm = FT.synthetic([FT.Dispersion(kf, np.zeros((len(kf), 2)))], mfm, noise=0.005, seed=11)
ff = FT.fit_parameters(fm, {"K": "anisotropy.K", "B": "field.Bz"}, dfm, absolute_sigma=True)
corr = ff["correlation"][0, 1]
r.true("ferromagnet: K and B along the moments not separable", np.all(ff["unidentifiable"]) or abs(corr) > 0.999,
       "unidentifiable" if np.all(ff["unidentifiable"]) else f"corr(K, B) = {corr:+.6f}",
       source="omega -> omega + B - 2KS(...) uniformly")

# ------------------------------------------------------------------ reference figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3))
mfit = FT.model_with(cfg, P, f["values"])
kd, xd, td, ld = band_path(model.lattice, 60)
wfit = FT.magnon_frequencies(mfit, kd)
for b in range(2):
    ax[0].errorbar(x, data[0].omega[:, b], yerr=noise, fmt="o", ms=2.5, color=MUTED, lw=0.8,
                   label="synthetic INS data" if b == 0 else None)
    ax[0].plot(xd, wfit[:, b], color=COLOR["spin"], lw=1.2, label="fit" if b == 0 else None)
ax[0].set_xticks(td); ax[0].set_xticklabels(ld); ax[0].set_ylabel(r"$\hbar\omega$ ($J$)")
ax[0].legend(fontsize=7)
ax[0].set_title(", ".join(f"{n} = {v:.3f}±{e:.3f}" for n, v, e in zip(P, f["values"], f["stderr"])), fontsize=7)
Tf = np.linspace(0.2, 2.2, pick(21, 5))
kfit = FT.HallCurve(Tf, np.zeros(len(Tf)), N=pick(36, 12)).predict(FT.model_with(cfg, {"D": P["D"]}, fD["values"]))
ax[1].errorbar(Ts, hall[0].kappa, yerr=hall[0].sigma, fmt="o", ms=3, color=MUTED, lw=0.8, label="synthetic data")
ax[1].plot(Tf, kfit, color=COLOR["heat"], lw=1.2, label=f"fit: D = {fD['values'][0]:.3f}±{fD['stderr'][0]:.3f}")
ax[1].set_xlabel(r"$k_BT$ ($J$)"); ax[1].set_ylabel(r"$\kappa_{xy}$ ($k_B^2/\hbar$ per area)")
ax[1].legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_44_parameter_fitting", out)
r.finish()
