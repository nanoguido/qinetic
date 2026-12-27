"""Tutorial 13, part 2: temperature dependence of the nonlocal and spin Seebeck signals (Python interface:
experiments.nonlocal_pt.bulk_from_engine, experiments.spin_seebeck.lsse_from_engine).  Checks:
  * the engine's bulk coefficients at low temperature against the closed forms of a two-dimensional parabolic magnon
    band eps = Delta + D k^2 (the square ferromagnetic layer of input.toml for k_B T << J S), constant tau:
        L T / (e sigma_m) ... in engine units  zeta T / sigma = [2 T Li2(z) - Delta ln(1 - z)] / [-ln(1 - z)],
    z = exp(-Delta / T) (the 2D density of states is constant and v_x^2 = 2 D (eps - Delta) / hbar^2, so that
    sum v_x^2 (-dn/de) F(eps) reduces to Bose integrals; written here); lattice corrections O(k_B T / J S);
  * sigma_m(T) falls on cooling, as measured (Cornelissen, Shan and van Wees, PRB 94, 180402(R) (2016):
    5.1e5 S/m at 293 K to 0.7e5 S/m at 5 K);
  * the relaxation length from Gilbert damping, lambda_m^2 = sigma_N / R (bulk_from_engine(alpha_G=...)), depends
    only weakly on T (sigma_N and R carry the same Bose factors), as measured (9.6 um at 293 K, 5.5 um at 30 K);
  * the LSSE coefficient sigma_SSE(T) for three film thicknesses (lambda_m = 9.4 um): it rises monotonically with T.
    The measured LSSE of Pt/YIG (Kikkawa et al., PRB 92, 064413 (2015), Figs. 5 and 7) rises from low T as well, but
    peaks (about 75 K for a 1 mm slab, higher in thinner films) and decreases towards 300 K: that needs a
    temperature-dependent tau (magnon-phonon and magnon-magnon scattering, tutorial 47), not in this constant-tau
    model.  The comparison is qualitative (see README)."""
import os
import sys

import numpy as np
from scipy.special import spence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, save_figure, style  # noqa: E402

from qinetic.engines.kinetic import QKTGrid                    # noqa: E402
from qinetic.experiments import nonlocal_pt as NL              # noqa: E402
from qinetic.experiments import spin_seebeck as SS             # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from scipy.constants import k as K_B                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_13")
cfg = inputs(HERE)
r = Report("Tutorial 13, part 2: temperature dependence (nonlocal and LSSE)")
MEV = 1.602176634e-22
model = C.model_from_config(cfg)
g = QKTGrid(model, N=600, shift=C.grid_shift(model))      # fine grid: thermal k ~ 0.1 at 0.5 K
units = dict(energy_unit=cfg["units"]["energy_meV"] * MEV, length_unit=cfg["units"]["length_A"] * 1e-10,
             layer_spacing=cfg["units"]["layer_spacing_A"] * 1e-10)
tau = 1e-13
gap = float(np.min(np.linalg.eigvalsh(model.H(np.zeros((1, 2))))))   # meV: magnon gap at Gamma (Zeeman)
JS = -cfg["interaction"][0]["J"] * cfg["model"]["S"]           # meV


# ------------------------------------------------------------------ 1. low-T closed form (2D parabolic band)
def ratio_closed(Tm):
    """zeta T / sigma for eps = Delta + D k^2 in 2D (energies in meV): [2 T Li2(z) - Delta ln(1-z)] / [-ln(1-z)]."""
    z = np.exp(-gap / Tm)
    li2 = spence(1 - z)                                        # Li2(z) = spence(1 - z) in scipy
    return (2 * Tm * li2 - gap * np.log1p(-z)) / (-np.log1p(-z))


devs = []
for TK in (0.5, 1.0, 2.0):
    Tm = K_B * TK / MEV
    bb = NL.band_boltzmann(g, Tm)
    ours = abs(bb["zeta"]) * Tm / bb["sigma"]                # |q| = 1
    devs.append(abs(ours / ratio_closed(Tm) - 1))
    r.close(f"zeta T / sigma at {TK:g} K (meV)", ours, ratio_closed(Tm), rtol=0.03,
            source=f"2D parabolic band; k_B T / J S = {Tm / JS:.3f}")
r.true("deviation shrinks as T -> 0 (lattice corrections)", devs[0] < devs[1] < devs[2],
       ", ".join(f"{x:.1e}" for x in devs))

# ------------------------------------------------------------------ 2. sweeps
Ts = np.array([3.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 250.0, 300.0])
bulk = [NL.bulk_from_engine(g, T, tau, alpha_G=1e-3, **units) for T in Ts]
sig_m = np.array([b.sigma_m for b in bulk]); lam_T = np.array([b.lambda_m for b in bulk])
r.true("sigma_m(T) decreases on cooling (constant tau)", np.all(np.diff(sig_m) > 0),
       f"sigma_m(5 K)/sigma_m(300 K) = {sig_m[1] / sig_m[-1]:.3f}",
       source="measured 0.14 (Cornelissen et al. 2016)")
ex = cfg["experiment"][1]
pt = NL.PtContact(thickness=ex["pt"]["thickness_nm"] * 1e-9, g_s=ex["pt"]["g_s"])
films = [0.5e-6, 5e-6, 50e-6]
fixed = {f: SS.lsse_from_engine(g, Ts, tau, f, pt, lambda_m=ex["lambda_m_um"] * 1e-6, **units) for f in films}
for f in films:
    s = fixed[f]["sigma_sse"]
    r.true(f"LSSE, lambda_m fixed, film {f * 1e6:g} um: rises monotonically with T", np.all(np.diff(s) > 0),
           f"sigma_SSE(300 K) = {s[-1] * 1e9:.3g} nV/K")
thin = fixed[films[0]]["sigma_sse"]
r.true("thin film: sigma_SSE rises from low T", thin[0] / thin[-1] < 0.1,
       f"sigma_SSE(3 K)/sigma_SSE(300 K) = {thin[0] / thin[-1]:.3f}", source="Kikkawa et al. 2015: rise below the peak")
spread = np.max(lam_T) / np.min(lam_T)
r.true("lambda_m(T) from Gilbert damping: weak T dependence", spread < 1.5,
       f"max/min over 3-300 K = {spread:.2f}", source="measured 9.6/5.5 = 1.7 (Cornelissen et al. 2016)")

# ------------------------------------------------------------------ reference figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))
ax[0].loglog(Ts, sig_m / sig_m[-1], "o-", color=COLOR["spin"], ms=3, label=r"$\sigma_m(T)/\sigma_m(300\,$K)")
ax[0].loglog([5, 293], [0.7 / 5.1, 1.0], "s", color=MUTED, label="YIG, Cornelissen et al. 2016")
ax[0].set_xlabel("T (K)"); ax[0].legend(fontsize=7); ax[0].set_title("magnon spin conductivity (τ = 0.1 ps)", fontsize=8)
for f, ls in zip(films, ("-", "--", ":")):
    ax[1].loglog(Ts, fixed[f]["sigma_sse"] * 1e9, ls, color=COLOR["spin"], label=f"{f * 1e6:g} µm")
ax[1].set_xlabel("T (K)"); ax[1].set_ylabel(r"$\sigma_{SSE}$ (nV/K)"); ax[1].legend(fontsize=7)
ax[1].set_title(r"LSSE, $\lambda_m$ = 9.4 µm fixed", fontsize=8)
ax[2].semilogx(Ts, lam_T / lam_T[-1], "o-", color=COLOR["spin"], ms=3, label="Gilbert damping (engine)")
ax[2].semilogx([30, 293], [5.5 / 9.6, 1.0], "s", color=MUTED, label="YIG, Cornelissen et al. 2016")
ax[2].set_ylim(0, 1.5); ax[2].set_xlabel("T (K)"); ax[2].set_ylabel(r"$\lambda_m(T)/\lambda_m(300\,$K)")
ax[2].legend(fontsize=7); ax[2].set_title("magnon relaxation length", fontsize=8)
fig.tight_layout()
save_figure(fig, "tutorial_13_temperature", out)
print("T", Ts)
print("sigma_m (S/m)", np.array2string(sig_m, precision=3))
print("lambda_m(T) (um)", np.array2string(lam_T * 1e6, precision=3))
for f in films:
    print(f"film {f * 1e6:g} um fixed lam sigma_SSE (nV/K)", np.array2string(fixed[f]["sigma_sse"] * 1e9, precision=3))
r.finish()
