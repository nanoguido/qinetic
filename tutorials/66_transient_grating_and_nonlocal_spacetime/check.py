"""Tutorial 66: transient gratings and nonlocal transport with the space-time Boltzmann equation.
  1. Nonlocal magnon transport in YIG (experiments.nonlocal_pt, transport = "spacetime"): sigma_m, L and lambda_m
     from the space-time solver of YIGMagnons.spacetime against the drift-diffusion coefficients of the same model
     (L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB 94, 014412 (2016)),
     the non-invasive thin-film nonlocal signal of the exact profile against drift diffusion; then the FMR damping,
     where lambda is comparable to the mean free path and drift diffusion fails.
  2. Transient thermal grating in Si (experiments.transient_grating): the Maznev closed form of a ballistic group
     (PRB 84, 195206 (2011)), the Fourier limit, and the period dependence of kappa_eff against J. A. Johnson et al.,
     PRL 110, 025901 (2013) (400 nm membranes, 300 K; MHS phonon card, package defaults, no fit).
  3. Spin (magnon) transient grating in YIG: a prediction.
Writes docs/images/tutorial_66_transient_grating_and_nonlocal_spacetime.png."""
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style  # noqa: E402

from qinetic.experiments import nonlocal_pt as NL                  # noqa: E402
from qinetic.experiments import transient_grating as TG            # noqa: E402
from qinetic.experiments import three_omega as TO                  # noqa: E402
from qinetic.experiments.yig_magnons import YIGMagnons             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_66")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 66: transient gratings and nonlocal transport with the space-time Boltzmann equation")
fig = {}
# golden_rtol of the YIG rows: their relaxon rates span ~13 decades (tol = 0), so the decomposition, and with it the
# last digits, depend on the BLAS build and thread count (tutorial 64 shows the same at the 1e-6 level)
GR = 1e-4


def stamp(what):
    print(f"[{time.time() - t0:7.1f} s] {what}", flush=True)


# ====================================================================== 1. nonlocal transport in YIG
y = cfg["yig"]
T = y["T"]
model = replace(YIGMagnons(L_b=y["film"]).calibrate(y["sigma_m"], T, y["lambda_m"]), n_k=y["n_k"])
tr = model.spacetime(T, y["n_angles"])                         # transport = "spacetime"
c, dd = tr.coefficients(), model.coefficients(T)
print(f"YIG 300 K: sigma_m = {c.sigma_m:.4g} S/m (drift diffusion {dd.sigma_m:.4g}), L = {c.L:.4g} A/m, "
      f"lambda_m = {c.lambda_m * 1e6:.4f} um (drift diffusion {dd.lambda_m * 1e6:.4f}), D = {c.extra['D']:.3g} m^2/s")
r.close("YIG: sigma_m (relaxon D x chi_N) / drift-diffusion sigma_m", c.sigma_m / dd.sigma_m, 1.0, rtol=1e-5,
        source="Einstein relation; CPBDW 2016 Boltzmann coefficients", golden_rtol=GR)
r.close("YIG: L (q = 0 space-time solution) / drift-diffusion L", c.L / dd.L, 1.0, rtol=1e-8,
        source="CPBDW 2016 Boltzmann coefficients")
r.close("YIG: lambda_m (longest relaxation length) / drift-diffusion sqrt(sigma_N / R)", c.lambda_m / dd.lambda_m,
        1.0, rtol=1e-4, source="CPBDW 2016 diffusion theory", golden_rtol=GR)
pt = NL.PtContact()
d = np.asarray(y["distances_um"], float) * 1e-6
R_st = NL.nonlocal_noninvasive(pt, pt, tr, d, y["film"], current=y["current"])["R_per_length"]
R_dd = NL.nonlocal_noninvasive(pt, pt, dd, d, y["film"], current=y["current"], model="diffusion")["R_per_length"]
r.close(f"YIG: max |R_nl(space time) / R_nl(drift diffusion) - 1|, d = {d[0] * 1e6:g}-{d[-1] * 1e6:g} um",
        float(np.max(np.abs(R_st / R_dd - 1))), 0.0, atol=2e-3, source="short mean free path: diffusion exact", golden_rtol=GR)
ch_st, ch_dd = tr.channel(), dd.channel()
lat = [NL.lateral_nonlocal(pt, pt, ch, 10e-6, y["film"]).R_per_length for ch in (ch_st, ch_dd)]
r.close("YIG: lateral (absorbing contacts) R_nl(10 um) with the space-time channel / input channel",
        lat[0] / lat[1], 1.0, rtol=1e-4, source="same sigma_m, lambda_m")
# the FMR damping: lambda ~ mean free path
mf = replace(model, alpha_mr=y["alpha_fmr"])
tf = mf.spacetime(T, y["n_angles"])
cf, df = tf.coefficients(), mf.coefficients(T)
df_ = NL.MagnonChannel(sigma_m=df.sigma_m, lambda_m=df.lambda_m)
dfm = np.asarray(y["distances_fmr_um"], float) * 1e-6
Rf_st = NL.nonlocal_noninvasive(pt, pt, tf, dfm, y["film"], current=y["current"])["R_per_length"]
Rf_dd = NL.nonlocal_noninvasive(pt, pt, df_, dfm, y["film"], current=y["current"], model="diffusion")["R_per_length"]
print(f"YIG, FMR alpha = {y['alpha_fmr']:g}: lambda exact = {cf.lambda_m * 1e9:.0f} nm, diffusive sqrt(D/Gamma) = "
      f"{cf.extra['lambda_diffusive'] * 1e9:.0f} nm, drift diffusion sqrt(sigma_N/R) = {df.lambda_m * 1e9:.0f} nm")
print("   R_nl(space time) / R_nl(drift diffusion) at d (um) " +
      ", ".join(f"{a * 1e6:g}: {b:.3g}" for a, b in zip(dfm, Rf_st / Rf_dd)))
r.true("YIG, FMR damping: exact lambda > 2 x drift-diffusion sqrt(sigma_N / R) (lambda ~ mean free path)",
       cf.lambda_m > 2 * df.lambda_m, f"{cf.lambda_m / df.lambda_m:.2f}", source="ballistic regime")
r.true(f"YIG, FMR damping: R_nl(space time) / R_nl(drift diffusion) at {dfm[-1] * 1e6:g} um > 10 (slow-magnon tail)",
       Rf_st[-1] / Rf_dd[-1] > 10, f"{Rf_st[-1] / Rf_dd[-1]:.3g}", source="ballistic regime")
fig["nl"] = dict(d=d, R_st=R_st, R_dd=R_dd, dfm=dfm, Rf_st=Rf_st, Rf_dd=Rf_dd)
stamp("1 nonlocal YIG")

# ====================================================================== 2. transient thermal grating in Si
tg = cfg["ttg"]
Cr, Lr, Cb, Lb = tg["two_group"]
s2, w2 = TG.two_group_kappa(Cr, Lr, Cb, Lb)
q2 = np.asarray(tg["two_group_q"], float)
e2 = s2.effective_diffusion(w2, w2, q2)
ref2 = (Cr * Lr / 3 + Cb * Lb / 3 * TG.maznev_suppression(q2 * Lb)) / w2.sum()
r.close("two-group medium: max |kappa_eff / (kappa_r + kappa_b A(q Lambda_b)) - 1|, q Lambda_b 0.1-10",
        float(np.max(np.abs(e2["D_eff"] / ref2 - 1))), 0.0, atol=1e-3,
        source="Maznev, Johnson and Nelson, PRB 84, 195206 (2011); Johnson et al. 2013, Eq. 3")
L = np.asarray(tg["periods_um"], float) * 1e-6
iref = int(np.argmin(np.abs(L - tg["reference_um"] * 1e-6)))
runs = {}
for name, mem, normal in (("bulk, RTA", None, "rta"), ("membrane, RTA", tg["membrane"], "rta"),
                          ("bulk, Callaway", None, "callaway"), ("membrane, Callaway", tg["membrane"], "callaway")):
    pg = TG.phonon_grating(T=tg["T"], membrane=mem, n_k=tg["n_k"], n_angles=tg["n_angles"], normal=normal)
    k_s, g = pg.kappa_eff(L)
    runs[name] = dict(pg=pg, k=k_s, k_fit=pg.C * g["rate_fit"] / g["q"] ** 2)
    print(f"Si {name}: kappa(q -> 0) = {pg.solver.relaxon_diffusion()['D'] * 1e-3 * pg.C:.1f} W/mK; kappa_eff(L) = "
          + ", ".join(f"{a * 1e6:g}: {b:.1f}" for a, b in zip(L, k_s)))
pb = runs["bulk, RTA"]["pg"]
r.close("Si bulk (RTA): relaxon D x C / sum C v_x^2 tau", pb.solver.relaxon_diffusion()["D"] * 1e-3 * pb.C / pb.kappa_rta,
        1.0, rtol=1e-8, source="Fourier limit")
kc = sum(a for a, _ in TO.kappa_branches_closed_form(TO.SILICON, tg["T"], n=tg["n_k"], method="rta"))
r.close("Si bulk (RTA): kappa_RTA / three_omega.kappa_branches_closed_form (same radial grid)", pb.kappa_rta / kc,
        1.0, rtol=1e-8, source="MHS model, independent radial integral")
k_long, _ = pb.kappa_eff([1e-2])
r.close("Si bulk (RTA): kappa_eff(L = 1 cm) / kappa_RTA", float(k_long[0]) / pb.kappa_rta, 1.0, rtol=1e-3,
        source="diffusive limit (the 4 mm boundary phonons need L >> 100 um)", golden_rtol=1e-4)
# golden_rtol: at q = 2 pi / 1 cm the solve of Lambda + i q V with the zero (energy) relaxon is ill conditioned
# (pivot ~ D q^2), so the last digits depend on the BLAS thread count; 1e-4 is far below the checked 1e-3
for name in runs:
    k = runs[name]["k"]
    r.true(f"Si {name}: kappa_eff falls monotonically as the period shrinks", bool(np.all(np.diff(k) > 0)),
           f"{k[0] / k[iref]:.3f} at {L[0] * 1e6:g} um", source="Johnson et al. 2013, Fig. 3")
dev = {k: float(np.max(np.abs(v["k_fit"] / v["k"] - 1)[L >= 2.4e-6])) for k, v in runs.items()}
print("Si: max |kappa(fitted decay) / kappa(quasi-static) - 1|, L >= 2.4 um: "
      + ", ".join(f"{k}: {v:.3g}" for k, v in dev.items()))
r.close("Si bulk (RTA): max |kappa from the fitted decay / quasi-static kappa_eff - 1|, L >= 2.4 um", dev["bulk, RTA"],
        0.0, atol=0.01,
        source="Hua and Minnich 2014: quasi-static description of the TTG decay")
# Johnson et al. 2013, Fig. 3A (digitized): each membrane normalized by its plateau
J = tg["johnson"]
data = []
for key in ("m1", "m2"):
    LJ, kJ = np.asarray(J[key + "_L"], float), np.asarray(J[key + "_k"], float)
    data.append((LJ, kJ / kJ[LJ >= J["plateau_from_um"]].mean(), kJ[LJ >= J["plateau_from_um"]].mean()))
print("Johnson 2013 plateaus kappa_eff / kappa_bulk (membranes 1, 2): "
      f"{data[0][2]:.3f}, {data[1][2]:.3f}; theory 400 nm {J['theory_400nm_plateau']}")
rows = []
for name in ("membrane, RTA", "membrane, Callaway"):
    k = runs[name]["k"]
    model_ratio = np.interp([2.4, 4.9, 10.0], L * 1e6, k / k[iref])
    meas = [np.mean([np.interp(x, dL, dk) for dL, dk, _ in data]) for x in (2.4, 4.9, 10.0)]
    rows.append((name, model_ratio, meas))
    print(f"Si {name}: kappa_eff(L) / kappa_eff(25 um) at 2.4, 4.9, 10 um = "
          + ", ".join(f"{a:.3f}" for a in model_ratio) + "  (measured " + ", ".join(f"{a:.3f}" for a in meas) + ")")
for name, mem in (("RTA", "membrane, RTA"), ("Callaway", "membrane, Callaway")):
    b = "bulk, " + name
    print(f"Si {name}: membrane / bulk kappa (L = 100 um) = {runs[mem]['k'][-1] / runs[b]['k'][-1]:.3f} "
          f"(Johnson et al. theory, 400 nm: {J['theory_400nm_plateau']})")
fig["ttg"] = dict(L=L, runs={k: v["k"] / v["k"][iref] for k, v in runs.items()}, data=data, iref=iref)
stamp("2 transient thermal grating")

# ====================================================================== 3. spin transient grating (prediction)
mt = cfg["magnon_tg"]
Lm = np.asarray(mt["periods_um"], float) * 1e-6
gm = TG.magnon_grating(tr, Lm)
r.close(f"magnon TG: D_eff(L = {Lm[-1] * 1e6:g} um) / relaxon D", gm["D_eff"][-1] / gm["D"], 1.0, rtol=1e-3,
        source="diffusive limit", golden_rtol=GR)
r.close("magnon TG: static Gamma / slowest relaxon rate", gm["Gamma"] / gm["Gamma_relaxon"], 1.0, rtol=1e-6,
        source="q = 0 limit", golden_rtol=GR)
print("magnon TG prediction (YIG 300 K): decay rate (1/s) at L (um) "
      + ", ".join(f"{a * 1e6:g}: {b:.3g}" for a, b in zip(Lm, gm["rate_static"]))
      + f"; Gamma_m = {gm['Gamma']:.3g} 1/s, D = {gm['D']:.3g} m^2/s")
fig["mtg"] = gm
stamp("3 magnon TG")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
f, ax = plt.subplots(1, 4, figsize=(15, 3.4))
n = fig["nl"]
ax[0].semilogy(n["d"] * 1e6, n["R_dd"], "-", color=MUTED, lw=2.5, label="drift diffusion")
ax[0].semilogy(n["d"] * 1e6, n["R_st"], "o--", color=COLOR["spin"], ms=3, lw=1.2, label="space time")
ax[0].set_xlabel("d (µm)"); ax[0].set_ylabel(r"$R_{\rm nl}$/length (Ω/m)")
ax[0].set_title(r"(a) YIG, fitted $\alpha_{mr}$: $\lambda$ ≫ mean free path", fontsize=9); ax[0].legend(fontsize=7)
ax[1].semilogy(n["dfm"] * 1e6, n["Rf_dd"], "-", color=MUTED, lw=2.5, label="drift diffusion")
ax[1].semilogy(n["dfm"] * 1e6, n["Rf_st"], "o--", color=COLOR["spin"], ms=3, lw=1.2, label="space time")
ax[1].set_xlabel("d (µm)"); ax[1].set_title(r"(b) YIG, FMR $\alpha$: $\lambda$ ~ mean free path", fontsize=9)
ax[1].legend(fontsize=7)
t = fig["ttg"]
for (lbl, k), st in zip(t["runs"].items(), ("-", "--", ":", "-.")):
    if "membrane" in lbl:
        ax[2].plot(t["L"] * 1e6, k, st, color=COLOR["heat"], lw=1.4, label=lbl)
for (dL, dk, _), mk in zip(t["data"], ("s", "o")):
    ax[2].plot(dL, dk, mk, color=MUTED, ms=4, mfc="none")
ax[2].plot([], [], "s", color=MUTED, mfc="none", label="Johnson et al. 2013")
ax[2].set_xlim(0, 27); ax[2].set_ylim(0.6, 1.05)
ax[2].set_xlabel("grating period L (µm)"); ax[2].set_ylabel(r"$\kappa_{\rm eff}(L)/\kappa_{\rm eff}$(25 µm)")
ax[2].set_title("(c) Si membrane 400 nm, 300 K: TTG", fontsize=9); ax[2].legend(fontsize=7)
g = fig["mtg"]
q2 = g["q"] ** 2 * 1e-12
ax[3].loglog(q2, g["rate_static"], "o-", color=COLOR["spin"], ms=3, lw=1.2, label="space time")
ax[3].loglog(q2, g["Gamma"] + g["D"] * g["q"] ** 2, "--", color=MUTED, lw=1.2, label=r"$\Gamma_m + Dq^2$")
ax[3].set_xlabel(r"$q^2$ (µm$^{-2}$)"); ax[3].set_ylabel("decay rate (1/s)")
ax[3].set_title("(d) YIG spin grating: prediction", fontsize=9); ax[3].legend(fontsize=7)
f.tight_layout()
save_figure(f, "tutorial_66_transient_grating_and_nonlocal_spacetime", out)
stamp("figure")
r.finish()
