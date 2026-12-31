"""Tutorial 68: YIG magnon transport with literature couplings and nothing fitted (experiments.yig_magnons,
YIGMagnons.literature()).
  1. Closed forms of the new channels: magnetoelastic angular weights and the classical-phonon rate (B_par vertex of
     A. Rueckriegel et al., PRB 89, 184413 (2014), Eq. (3.32a)), the disorder mean free path of B. Flebus et al.,
     PRB 95, 144420 (2017), Eq. (32), and the Callaway formula against the full space-time operator.
  2. Rates of every channel against the film-boundary rate (210 nm).
  3. sigma_m(T), lambda_m(T) (drift diffusion and the space-time solver) against L. J. Cornelissen, J. Shan and
     B. J. van Wees, PRB 94, 180402(R) (2016); the LSSE peak against film thickness against T. Kikkawa et al., PRB 92,
     064413 (2015); the exchange-striction fit of tutorial 13 for comparison.
  4. What the nonlocal data constrain: the signal of the theory sigma_m against the extracted one (same lambda_m,
     same Pt and interface).
The comparisons with the data are printed; the rows below check the closed forms and state the findings.
Writes docs/images/tutorial_68_realistic_yig_magnon_transport.png."""
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
from scipy.constants import hbar as HBAR, k as K_B

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style  # noqa: E402

from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS      # noqa: E402
from qinetic.experiments import yig_magnons as YM                          # noqa: E402
from qinetic.experiments.magnon_polarons import YIGPolarons, mean_free_path  # noqa: E402
from qinetic.experiments.yig_magnons import YIGMagnons                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_68")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 68: YIG magnon transport with literature couplings")
SRC = "Cornelissen, Shan, van Wees 2016"
g, tr, dat = cfg["grid"], cfg["conductivity"], cfg["data"]
film = tr["film"]
lit = YIGMagnons.literature(n_k=g["n_k"], n_q=g["n_q"], n_4m=g["n_4m"], L_b=film)


def stamp(what):
    print(f"[{time.time() - t0:6.1f} s] {what}", flush=True)


# ====================================================================== 1. closed forms
w = YM.magnetoelastic_angular_weights()
r.close("<|q.Q.e|^2> LA", w["LA"], 0.8, 1e-12, source="(1 - 3 cos^2)^2 averaged")
r.close("<|q.Q.e|^2> TA1", w["TA1"], 1.2, 1e-12, source="9 cos^2 sin^2 averaged")
r.close("<|q.Q.e|^2> TA2", w["TA2"], 0.0, atol=1e-14, source="in-plane polarization does not couple")
mcl = replace(lit, q_ph=None)
k, T = 1.0e9, 1.0e4
tot = 0.0
for c, A2 in ((mcl.c_L, 0.8), (mcl.c_T, 1.2)):
    hc = HBAR * c
    lo, hi, he = max(hc / mcl.D - 2 * k, 0.0), hc / mcl.D + 2 * k, 2 * k - hc / mcl.D
    a = K_B * T / hc                                  # N = 1/x - 1/2 + x/12 (x = hbar c q / k_B T << 1)
    tot += A2 / c * (a * (hi ** 2 - lo ** 2) / 2 - (hi ** 3 - lo ** 3) / 6 + (hi ** 4 - lo ** 4) / (48 * a)
                     + a * he ** 2 / 2 + he ** 3 / 6 + he ** 4 / (48 * a))
ref = mcl.G_me ** 2 / (8 * math.pi * k * mcl.rho * mcl.D) * tot
r.close("magnetoelastic rate, classical phonons (k = 1e9 1/m, 1e4 K) / closed form", mcl.magnetoelastic_rate(k, T)[0]
        / ref, 1.0, 1e-7, source="golden rule, exact kinematics")
kk = np.array([1e8, 1e9])
l_dis = float(np.mean(lit.velocity(kk) / lit.disorder_rate(kk)))
l_fsk = mean_free_path(YIGPolarons(D=lit.D / HBAR, v2_mag=lit.X_dis))
r.close("disorder mean free path (um)", l_dis * 1e6, l_fsk * 1e6, 1e-12, source="FSK Eq. (32): 4 pi D^2 / X")
sp = cfg["spacetime"]
mst = replace(lit, n_k=sp["n_k"])
c_cal = mst.coefficients(293.0)
c_st = mst.spacetime(293.0, sp["n_angles"]).coefficients()
r.close("Callaway sigma_N (293 K) / space-time o_J C^-1 o_J", c_cal.sigma_N / c_st.extra["sigma_N_current"], 1.0,
        1e-6, source="Sherman-Morrison of the momentum-conserving operator", golden_rtol=1e-4)
stamp("closed forms")

# ====================================================================== 2. rates against the boundary rate
print("\nRates (1/s) of the literature model, 210 nm film")
names = ("phonon", "magnetoelastic", "disorder", "number", "four_magnon", "boundary")
rate_tab = {}
for T in (30.0, 293.0):
    kT = math.sqrt(K_B * T / lit.D)
    rr = lit.rates(np.array([0.1 * kT, kT]), T)
    rate_tab[T] = rr
    for i, f in enumerate((0.1, 1.0)):
        print(f"  T = {T:5g} K, k = {f:g} k_T: " + ", ".join(f"{n} {rr[n][i]:.2g}" for n in names))
bulk_below = all(float(np.max(rate_tab[T][n] / rate_tab[T]["boundary"])) < 0.1
                 for T in rate_tab for n in ("phonon", "magnetoelastic", "disorder", "number"))
r.true("momentum-relaxing bulk rates < 0.1 x boundary rate (k = 0.1, 1 k_T; 30, 293 K)", bulk_below,
       source="exchange striction, B_par, disorder, Gilbert")
G_me = float(lit.rates(np.array([math.sqrt(K_B * 293.0 / lit.D)]), 293.0)["magnetoelastic"][0])
r.true("magnetoelastic rate of thermal magnons (293 K) in 1e4-1e7 1/s", 1e4 < G_me < 1e7, f"{G_me:.3g} 1/s",
       source="Rueckriegel et al. 2014: magnon-phonon lifetimes >= 480 ns in films")

# ====================================================================== 3. sigma_m, lambda_m vs T
Ts = np.asarray(tr["temperatures"], float)
models = {"literature, Callaway": lit, "literature, no four-magnon": replace(lit, four_magnon="off"),
          "boundary + Gilbert only": replace(lit, b=0.0, B_par=0.0, X_dis=0.0, four_magnon="off")}
co = {name: [m.coefficients(T) for T in Ts] for name, m in models.items()}
fit = YIGMagnons(n_k=g["n_k"], n_q=g["n_q"], L_b=film).calibrate(dat["sigma"][1], 293.0, dat["lambda_um"][1] * 1e-6,
                                                                  sigma_cold=dat["sigma"][0], T_cold=5.0)
co["exchange-striction fit (tutorial 13)"] = [fit.coefficients(T) for T in Ts]
stamp("sigma_m(T)")
sig = {n: np.array([c.sigma_m for c in v]) for n, v in co.items()}
lam = {n: np.array([c.lambda_m for c in v]) * 1e6 for n, v in co.items()}
i5, i30, i293 = (int(np.argmin(np.abs(Ts - t))) for t in (5.0, 30.0, 293.0))
L0 = "literature, Callaway"
s293, ratio = sig[L0][i293], sig[L0][i5] / sig[L0][i293]
tau_need = dat["sigma"][1] / NL.parabolic_coefficients(lit.D, 293.0, 1.0)["sigma_m"]
v_th = NL.parabolic_coefficients(lit.D, 293.0, 1.0)["v_th"]
print(f"\nconstant-tau parabolic band: sigma_m(293 K) = 5.1e5 S/m needs tau = {tau_need * 1e12:.3g} ps, "
      f"thermal mean free path {tau_need * v_th * 1e9:.2g} nm")
k, wk = lit.k_grid()
cfrac = YIGMagnons.literature(n_k=g["n_k"], n_q=g["n_q"], n_4m=g["n_4m"], L_b=film, four_magnon="off")
x = cfrac.energy(k) / (K_B * 293.0)
dens = wk * k ** 2 * cfrac.velocity(k) ** 2 * np.exp(-x) / np.expm1(-x) ** 2 / cfrac.rates(k, 293.0)["total"]
frac_sub = float(np.sum(dens[k < 0.3 * math.sqrt(K_B * 293.0 / lit.D)]) / np.sum(dens))
print(f"share of sigma_N(293 K, RTA) carried by magnons with k < 0.3 k_T: {frac_sub:.2f}")
r.true("literature model: sigma_m(293 K) > 30 x the extracted 5.1e5 S/m", s293 > 30 * dat["sigma"][1],
       f"{s293:.3g} S/m", source=SRC)
r.true("literature model: sigma_m(5 K) / sigma_m(293 K) < 0.05 (measured 0.14)", ratio < 0.05, f"{ratio:.3g}",
       source=SRC)
r.true("film boundaries set sigma_m: bulk channels change sigma_m(293 K) by < 10 %",
       abs(sig[L0][i293] / sig["boundary + Gilbert only"][i293] - 1) < 0.1,
       f"{sig[L0][i293] / sig['boundary + Gilbert only'][i293]:.3f}", source="Casimir v / L_b")
st_lam = {}
for T in sp["temperatures"]:
    st_lam[T] = replace(lit, n_k=sp["n_k"]).spacetime(T, sp["n_angles"]).coefficients().lambda_m * 1e6
stamp("space-time lambda")
lam_rise = lam[L0][i30] > lam[L0][i293]
r.true("literature model: lambda_m rises from 293 K to 30 K (data fall to a minimum at 30 K)", lam_rise,
       f"{lam[L0][i293]:.3g} -> {lam[L0][i30]:.3g} um", source=SRC)
r.true("FMR damping: lambda_m(293 K) < measured 9.6 um (drift diffusion and space time)",
       lam[L0][i293] < 9.6 and st_lam[293.0] < 9.6, f"{lam[L0][i293]:.3g}, {st_lam[293.0]:.3g} um", source=SRC)

# ------------------------------------------------------------------ LSSE vs film thickness
ls = cfg["lsse"]
TL = np.asarray(ls["temperatures"], float)
pt = NL.PtContact()
lsse, peaks = {}, {}
for d_um in ls["thickness_um"]:
    md = replace(lit, L_b=d_um * 1e-6)
    s = np.array([abs(SS.lsse_1d(d_um * 1e-6, md.coefficients(T).channel(), pt)["sigma_sse"]) for T in TL])
    lsse[d_um], peaks[d_um] = s, float(TL[int(np.argmax(s))])
stamp("LSSE")
pk = [peaks[d] for d in ls["thickness_um"]]
r.true("LSSE peak does not move down as the film thins (1 mm -> 0.31 um)", all(np.diff(pk) >= 0),
       " / ".join(f"{p:g}" for p in pk) + " K", source="Kikkawa et al. 2015, Fig. 7a")

# ====================================================================== 4. what the nonlocal signal constrains
nl = cfg["nonlocal"]
lam_meas = dat["lambda_um"][1] * 1e-6
ptg = NL.PtContact(g_s=dat["g_s"])
R = lambda s, p: NL.lateral_nonlocal(p, p, NL.MagnonChannel(sigma_m=s, lambda_m=lam_meas, T=293.0),
                                     nl["d_um"] * 1e-6, film).R_per_length
R_meas = R(dat["sigma"][1], ptg)
R_th = R(s293, ptg)
from scipy.optimize import brentq                                              # noqa: E402
lg = brentq(lambda u: math.log(R(s293, NL.PtContact(g_s=10 ** u)) / R_meas), 8.0, 14.0, xtol=1e-4)
gs_eq = 10 ** lg
print(f"\nnonlocal R(d = {nl['d_um']:g} um, 293 K), lambda_m = 9.6 um, g_s = 1.5e13 S/m^2: theory sigma_m gives "
      f"{R_th / R_meas:.3g} x the signal of the extracted sigma_m; the same signal needs g_s = {gs_eq:.3g} S/m^2")
r.true("theory sigma_m over-predicts the 293 K nonlocal signal at the SMR interface conductance (> 10 x)",
       R_th / R_meas > 10, f"{R_th / R_meas:.3g}", source="CPBDW finite-volume model, Pt of CPBDW Table II")
r.true("a more opaque interface than the SMR estimate restores it (sigma_m and g_s trade off)",
       gs_eq < dat["g_s"], f"g_s = {gs_eq:.3g} S/m^2", source="g_s(293 K) = 1.5e13 S/m^2 from SMR")

print("\nComparison with the data (printed, not checked)")
rows = [("sigma_m(293 K) (S/m)", L0, f"{s293:.3g}", "5.1e5 +- 0.2e5"),
        ("sigma_m(293 K) (S/m)", "exchange-striction fit", f"{sig['exchange-striction fit (tutorial 13)'][i293]:.3g}",
         "5.1e5 (fitted)"),
        ("sigma_m(5 K)/sigma_m(293 K)", L0, f"{ratio:.3g}", "0.14 +- 0.08"),
        ("lambda_m(293 K) (um), drift diffusion", L0, f"{lam[L0][i293]:.3g}", "9.6 +- 0.9"),
        ("lambda_m(293 K) (um), space time", L0, f"{st_lam[293.0]:.3g}", "9.6 +- 0.9"),
        ("lambda_m(30 K) (um), drift diffusion", L0, f"{lam[L0][i30]:.3g}", "5.5 +- 0.7"),
        ("lambda_m(30 K) (um), space time", L0, f"{st_lam[30.0]:.3g}", "5.5 +- 0.7"),
        ("lambda_m(30 K) (um)", "exchange-striction fit", f"{lam['exchange-striction fit (tutorial 13)'][i30]:.3g}",
         "5.5 +- 0.7"),
        ("LSSE peak, 1 mm slab (K)", L0, f"{peaks[ls['thickness_um'][0]]:g}", f"~{ls['slab_peak_K']:g}"),
        ("LSSE peaks 1 mm / 10.4 / 1.09 / 0.31 um (K)", L0, " / ".join(f"{p:g}" for p in pk), "move up")]
for a, b, c, d in rows:
    print(f"  {a:42s} {b:24s} {c:>22s}   measured {d}")
print(f"  fitted exchange striction: b = {fit.b:.3g}, gamma0 = {fit.gamma0:.3g} 1/s, alpha_mr = {fit.alpha_mr:.3g}")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
kT293 = math.sqrt(K_B * 293.0 / lit.D)
kp = np.geomspace(1e-2, 1.8, 60) * kT293
rr = lit.rates(kp, 293.0)
sty = {"boundary": (MUTED, "-"), "four_magnon": (COLOR["spin"], ":"), "phonon": (COLOR["heat"], "-"),
       "magnetoelastic": (COLOR["heat"], "--"), "disorder": (INK, "-."), "number": (COLOR["spin"], "-")}
lab = {"boundary": "boundary v/210 nm", "four_magnon": "four-magnon (normal)", "phonon": "exchange striction (b = 3)",
       "magnetoelastic": r"magnetoelastic $B_\parallel$", "disorder": "disorder (FSK X)", "number": r"Gilbert $\alpha$ = 1e-4"}
for n, (cc, ls_) in sty.items():
    ax[0, 0].loglog(kp / kT293, rr[n], ls_, color=cc, lw=1.3, label=lab[n])
ax[0, 0].set_xlabel(r"$k / k_T$ (293 K)"); ax[0, 0].set_ylabel(r"rate (s$^{-1}$)"); ax[0, 0].legend(fontsize=7)
ax[0, 0].set_title("(a) channels at 293 K", fontsize=9)
for (n, s), (cc, ls_) in zip(sig.items(), ((COLOR["spin"], "o-"), (COLOR["spin"], "--"), (MUTED, ":"),
                                           (COLOR["heat"], "s-"))):
    ax[0, 1].loglog(Ts, s, ls_, color=cc, ms=3, lw=1.2, label=n)
ax[0, 1].errorbar(dat["sigma_T"], dat["sigma"], yerr=dat["sigma_err"], fmt="D", color=INK, ms=5, label=SRC)
ax[0, 1].set_xlabel("T (K)"); ax[0, 1].set_ylabel(r"$\sigma_m$ (S/m)"); ax[0, 1].legend(fontsize=7)
ax[0, 1].set_title("(b) magnon spin conductivity, 210 nm", fontsize=9)
ax[1, 0].semilogx(Ts, lam[L0], "o-", color=COLOR["spin"], ms=3, lw=1.2, label="literature, drift diffusion")
ax[1, 0].semilogx(list(st_lam), list(st_lam.values()), "^", color=COLOR["spin"], ms=6, label="literature, space time")
ax[1, 0].semilogx(Ts, lam["exchange-striction fit (tutorial 13)"], "s-", color=COLOR["heat"], ms=3, lw=1.2,
                  label="exchange-striction fit")
ax[1, 0].errorbar(dat["lambda_T"], dat["lambda_um"], yerr=dat["lambda_err_um"], fmt="D", color=INK, ms=5, label=SRC)
ax[1, 0].set_yscale("log")
ax[1, 0].set_xlabel("T (K)"); ax[1, 0].set_ylabel(r"$\lambda_m$ ($\mu$m)"); ax[1, 0].legend(fontsize=7)
ax[1, 0].set_title("(c) magnon relaxation length", fontsize=9)
for (d_um, s), al in zip(lsse.items(), (1.0, 0.75, 0.5, 0.3)):
    ax[1, 1].plot(TL, s / s.max(), "o-", color=COLOR["heat"], alpha=al, ms=3, lw=1, label=f"{d_um:g} um")
ax[1, 1].axvline(ls["slab_peak_K"], color=MUTED, ls="--", lw=1, label="1 mm slab peak, Kikkawa 2015")
ax[1, 1].set_xlabel("T (K)"); ax[1, 1].set_ylabel(r"$\sigma_{SSE}$ / max"); ax[1, 1].legend(fontsize=7)
ax[1, 1].set_title("(d) LSSE vs film thickness (literature model)", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_68_realistic_yig_magnon_transport", out)
stamp("done")
r.finish()
