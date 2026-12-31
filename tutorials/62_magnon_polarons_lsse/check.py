"""Tutorial 62: magnon polarons in the longitudinal spin Seebeck effect (LSSE) of YIG, with the magnon-polaron
Boltzmann theory of B. Flebus et al., PRB 95, 144420 (2017) (qinetic.experiments.magnon_polarons).  Checks:
  * the touching fields: c^2 / (4 D gamma) without the dipolar term, and 2.64 T at theta = pi/2 (Flebus et al.);
  * the scattering scale X = L^3 |v_mag|^2 / hbar^2 = 1e-5 m^3/s^2 (Flebus et al.): magnon mean free path 4 pi D^2 / X,
    and zeta_xx = (2 pi / 9) D k_B^2 T / (X hbar^2) (B = 0, no dipolar term, no coupling; derived here);
  * transport coefficients without coupling against Flebus et al. Figs. 4, 5(a), 6(a), 8 (values read off the
    figures);
  * the anomalies of zeta_xx: fields against the peaks measured by T. Kikkawa et al., PRL 117, 207203 (2016)
    (~2.6 T, ~9.3 T at 50 K), heights against Flebus et al. Fig. 5(b), the peak/dip rule in eta = |v_mag/v_ph|^2
    (Fig. 5(a)) and the temperature dependence (LA anomaly gone at low T, Kikkawa et al. Fig. 3; Flebus Fig. 5(b));
  * the LSSE voltage: bulk spin current into the Pt (Flebus et al. Sec. IV C) -> peak, as measured; the same
    coefficients in the diffusive film model (spin_seebeck.lsse_1d) -> the sign of the anomaly at H_TA and why.
Writes docs/images/tutorial_62_magnon_polarons_lsse.png."""
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
from scipy.constants import hbar as HBAR, k as K_B

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style  # noqa: E402

from qinetic.experiments import magnon_polarons as MP          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_62")
p = inputs(HERE)["polarons"]
t0 = time.time()
r = Report("Tutorial 62: magnon polarons in the spin Seebeck effect of YIG (Flebus et al. 2017)")
T, T_eta = p["T"], p["T_eta"]
base = MP.YIGPolarons(eta=100.0, v2_mag=p["v2_mag"], n_mu=p["n_mu"], dk_fine=p["dk_fine"], n_coarse=p["n_coarse"],
                      n_omega=p["n_omega"])
nomec = replace(base, coupling=False)
rng = lambda w: [float(x) for x in np.round(np.arange(w[0], w[1] + 1e-9, w[2]), 6)]
d_film = p["film_thickness"]

# ------------------------------------------------------------------ 1. touching fields
B0_T = base.c_T ** 2 / (4 * base.D * base.gamma)
r.close("TA touching field without dipolar term (T)", MP.touching_field(replace(base, dipolar=False), base.c_T),
        B0_T, rtol=1e-6, source="c_T^2 / 4 D gamma, Flebus et al. Sec. III A")
BT90 = MP.touching_field(base, base.c_T, mu=0.0)
r.close("TA touching field at theta = pi/2, with dipolar term (T)", BT90, 2.64, rtol=0.02,
        source="Flebus et al. Fig. 2(b): 2.64 T")

# ------------------------------------------------------------------ 2. scattering scale, closed form
mfp = MP.mean_free_path(base)
r.true("magnon mean free path 4 pi D^2 / X of order 100 um", 30e-6 < mfp < 300e-6, detail=f"{mfp * 1e6:.1f} um",
       source="Flebus Sec. IV A/C: X fixed by the observed ~100 um (Boona & Heremans 2014)")
m0 = replace(nomec, dipolar=False)
zcf = 2 * math.pi / 9 * m0.D * K_B ** 2 * T_eta / (m0.X * HBAR ** 2)
r.close(f"zeta_xx, B = 0, no dipolar term, no coupling, {T_eta:g} K (1/(K s m))", m0.coefficients(0.0, T_eta)["zeta_N"],
        zcf, rtol=3e-3, source="(2 pi/9) D k_B^2 T / (X hbar^2), FSK Eqs. (30), (32)")

# ------------------------------------------------------------------ 3. coefficients without coupling vs Flebus figures
fig_vals = [("zeta_N", 10.0, 10.0, 2.7e22, 1.0, "zeta_xx (1/(K s m))", "Fig. 5(a) triangles: 2.7e22"),
            ("zeta_N", 50.0, 10.0, 3.35e23, 1.0, "zeta_xx (1/(K s m))", "Fig. 4: 3.35e23"),
            ("sigma_N", 50.0, 10.0, 1.47e46, 1.0, "sigma_xx (1/(J s m))", "Fig. 6(a): 1.47e46"),
            ("lambda_m", 10.0, 3.0, 19.5, 1e6, "lambda_n (um)", "Fig. 8: 19.5 um"),
            ("lambda_m", 50.0, 10.0, 13.9, 1e6, "lambda_n (um)", "Fig. 8: 13.9 um")]
for key, Tf, Bf, ref, scale, name, src in fig_vals:
    val = nomec.coefficients(Bf, Tf)[key] * scale
    r.close(f"{name}, eta = 1 / no coupling, {Tf:g} K, {Bf:g} T", val, ref, rtol=0.05,
            source=f"Flebus et al. {src} (read off)")

# ------------------------------------------------------------------ 4. field sweeps (all coefficient calls at once)
f_ov, f_TA, f_LA = rng(p["fields"]), rng(p["window_TA"]), rng(p["window_LA"])
fields = sorted(set(f_ov) | set(f_TA) | set(f_LA))
Ts = sorted(set(p["temperatures"]) | {T, T_eta})
keys = [(None, t) for t in Ts] + [(100.0, t) for t in Ts] + [(e, T_eta) for e in p["eta"] if e != 100.0] + \
       [(0.01, T)]
keys = list(dict.fromkeys(keys))
models = {key: (nomec if key[0] is None else replace(base, eta=key[0])) for key in keys}
jobs = [(models[key], B, key[1]) for key in keys for B in fields]
rows = MP.coefficients_many(jobs)
res = {key: rows[n * len(fields):(n + 1) * len(fields)] for n, key in enumerate(keys)}
Bf = np.array(fields)
col = lambda key, q: np.array([c[q] for c in res[key]])
dzeta = lambda eta, t: col((eta, t), "zeta_N") - col((None, t), "zeta_N")
wTA, wLA = (p["window_TA"][0], p["window_TA"][1]), (p["window_LA"][0], p["window_LA"][1])


def extreme(y, window):
    sel = (Bf >= window[0]) & (Bf <= window[1])
    i = np.where(sel)[0][np.argmax(np.abs(y[sel]))]
    return i, y[i]


# anomaly fields and heights at T (Kikkawa et al., Fig. 2; Flebus et al., Fig. 5(b))
dz = dzeta(100.0, T)
B_TA = MP.peak_field(Bf, dz, wTA)
B_LA = MP.peak_field(Bf, dz, wLA)
r.close(f"eta = 100, {T:g} K: TA anomaly of zeta_xx (T)", B_TA, 2.6, rtol=0.05,
        source="Kikkawa et al. 2016: ~2.6 T (50 K)")
r.close(f"eta = 100, {T:g} K: LA anomaly of zeta_xx (T)", B_LA, 9.3, rtol=0.05,
        source="Kikkawa et al. 2016: ~9.3 T (50 K)")
iT, hTA = extreme(dz, wTA)
iL, hLA = extreme(dz, wLA)
r.close(f"eta = 100, {T:g} K: height of the TA anomaly, zeta - zeta_0 (1/(K s m))", hTA, 2.85e21, rtol=0.2,
        source="Flebus et al. Fig. 5(b): 2.85e21 (read off)")
r.close(f"eta = 100, {T:g} K: height of the LA anomaly (1/(K s m))", hLA, 3.75e21, rtol=0.2,
        source="Flebus et al. Fig. 5(b): 3.75e21 (read off)")
i1 = int(np.argmin(np.abs(Bf - 1.0)))
r.close(f"eta = 100, {T:g} K: polaron background at {Bf[i1]:g} T, zeta - zeta_0 (1/(K s m))", dz[i1], 0.65e21,
        rtol=0.3, source="Flebus et al. Fig. 5(b): ~0.65e21 at 1 T (read off)")
dz01 = dzeta(0.01, T)
r.close(f"eta = 0.01, {T:g} K: depth of the TA dip (1/(K s m))", extreme(dz01, wTA)[1], -3.65e21, rtol=0.2,
        source="Flebus et al. Fig. 5(b): -3.65e21 (read off)")

# peak / dip rule at T_eta (Flebus et al., Fig. 5(a))
ext = {e: extreme(dzeta(e, T_eta), wTA)[1] / col((None, T_eta), "zeta_N")[extreme(dzeta(e, T_eta), wTA)[0]]
       for e in p["eta"]}
r.true(f"{T_eta:g} K: peaks grow with eta (eta = 1000 > 100 > 0)", ext[1000.0] > ext[100.0] > 0,
       detail=f"{ext[1000.0]:+.2%}, {ext[100.0]:+.2%}", source="Flebus Fig. 5(a)")
r.true(f"{T_eta:g} K: eta = 1, no anomaly (< 5 % of eta = 100)", abs(ext[1.0]) < 0.05 * ext[100.0],
       detail=f"{ext[1.0]:+.3%}", source="Flebus Fig. 5(a); Kikkawa Fig. 4(a)")
r.true(f"{T_eta:g} K: eta = 0.01, dip", ext[0.01] < 0, detail=f"{ext[0.01]:+.2%}", source="Flebus Fig. 5(a)")

# temperature dependence (eta = 100): the LA anomaly needs magnons at 0.53 THz = 26 K
temp = {}
for t in p["temperatures"]:
    d = dzeta(100.0, t)
    iT_, hT_ = extreme(d, wTA)
    temp[t] = dict(TA=hT_, LA=extreme(d, wLA)[1], rel=hT_ / col((None, t), "zeta_N")[iT_], i=iT_)
tl, th = min(temp), max(temp)
r.true(f"LA / TA anomaly: < 0.5 at {tl:g} K, > 1 at {th:g} K", temp[tl]["LA"] / temp[tl]["TA"] < 0.5 <
       1 < temp[th]["LA"] / temp[th]["TA"],
       detail=f"{temp[tl]['LA'] / temp[tl]['TA']:.2f}, {temp[th]['LA'] / temp[th]['TA']:.2f}",
       source="Flebus Fig. 5(b); Kikkawa Fig. 3(e): LA peak gone below ~10 K")
r.true(f"relative TA anomaly of zeta_xx larger at {tl:g} K than at {th:g} K", temp[tl]["rel"] > temp[th]["rel"],
       detail=f"{temp[tl]['rel']:+.2%} vs {temp[th]['rel']:+.2%}", source="Kikkawa Fig. 3(d): sharpest at low T")

# ------------------------------------------------------------------ 5. LSSE voltage at H_TA
lsse = {}
for t in p["temperatures"]:
    i = temp[t]["i"]
    c1, c0 = res[(100.0, t)][i], res[(None, t)][i]
    lsse[t] = dict(
        zeta=c1["zeta_N"] / c0["zeta_N"] - 1, sigma=c1["sigma_N"] / c0["sigma_N"] - 1,
        bulk=base.lsse(Bf[i], t, coefficients=c1) / nomec.lsse(Bf[i], t, coefficients=c0) - 1,
        film=base.lsse(Bf[i], t, d_film, coefficients=c1, model="diffusive")
        / nomec.lsse(Bf[i], t, d_film, coefficients=c0, model="diffusive") - 1,
        lam=c0["lambda_m"])
    print(f"{t:5.1f} K at {Bf[i]:.3f} T: zeta {lsse[t]['zeta']:+.2%}, sigma {lsse[t]['sigma']:+.2%}, "
          f"LSSE bulk {lsse[t]['bulk']:+.2%}, diffusive 4 um film {lsse[t]['film']:+.2%} "
          f"(lambda_n {lsse[t]['lam'] * 1e6:.1f} um)")
L = lsse[T]
r.true(f"{T:g} K: LSSE (bulk spin current into Pt) at H_TA is a peak", L["bulk"] > 0, detail=f"{L['bulk']:+.2%}",
       source="Kikkawa et al. Fig. 2(d): peak")
r.close(f"{T:g} K: bulk LSSE anomaly = zeta_xx anomaly", L["bulk"], L["zeta"], rtol=1e-9,
        source="Flebus Sec. IV C: V proportional to zeta_xx")
r.true(f"{T:g} K: sigma_xx anomaly exceeds the zeta_xx anomaly", L["sigma"] > L["zeta"],
       detail=f"sigma {L['sigma']:+.2%}, zeta {L['zeta']:+.2%}", source="Flebus Figs. 4, 6(a)")
r.true(f"{T:g} K: diffusive 4 um film (lambda_n = {L['lam'] * 1e6:.0f} um) follows zeta/sigma: dip",
       L["film"] < 0, detail=f"{L['film']:+.2%}; zeta - sigma: {L['zeta'] - L['sigma']:+.2%}",
       source="spin_seebeck.lsse_1d with FSK coefficients")
r.true("magnon mean free path exceeds the film thickness (diffusive film model outside its range)", mfp > d_film,
       detail=f"{mfp * 1e6:.0f} um > {d_film * 1e6:.0f} um", source="Flebus Sec. IV C")

# the film signal versus the disorder scale: all rates scale with X at fixed eta, so sigma, zeta ~ 1/X,
# lambda_n ~ X^(-1/2), mean free path ~ 1/X (g_mu does not depend on X)
def scaled(c, s):
    c = dict(c)
    for q in ("sigma_N", "zeta_N", "kappa_m", "sigma_m", "L"):
        c[q] /= s
    c["lambda_m"] /= math.sqrt(s)
    return c


iT50 = temp[T]["i"]
c1, c0 = res[(100.0, T)][iT50], res[(None, T)][iT50]
film = lambda s: (base.lsse(Bf[iT50], T, d_film, coefficients=scaled(c1, s), model="diffusive")
                  / nomec.lsse(Bf[iT50], T, d_film, coefficients=scaled(c0, s), model="diffusive") - 1)
s_grid = np.geomspace(1.0, 1e6, 61)
f_grid = np.array([film(s) for s in s_grid])
flip = np.where(np.diff(np.sign(f_grid)) != 0)[0]
if len(flip):
    from scipy.optimize import brentq
    s_star = brentq(lambda ls: film(10 ** ls), math.log10(s_grid[flip[0]]), math.log10(s_grid[flip[0] + 1]))
    l_star = mfp / 10 ** s_star
    r.true(f"{T:g} K, 4 um film, 5 nm Pt: voltage peak at H_TA only for a magnon mean free path below",
           l_star < d_film, detail=f"{l_star * 1e6:.3g} um (lambda_n {c0['lambda_m'] / math.sqrt(10 ** s_star) * 1e6:.3g}"
           " um)", source="spin_seebeck.lsse_1d, X scaled")
else:
    l_star = float("nan")
    r.true(f"{T:g} K, 4 um film: sign change of the voltage anomaly with the mean free path", False,
           detail="none found", source="spin_seebeck.lsse_1d, X scaled")

# golden rule (FSK Eq. (31)) against the local weighting of the bare rates (behind FSK Eq. (36))
loc = replace(base, rates="local")
h_loc = loc.coefficients(Bf[iT50], T)["zeta_N"] - c0["zeta_N"]
r.close(f"{T:g} K: TA anomaly with local rates / golden rule", h_loc / (c1["zeta_N"] - c0["zeta_N"]), 1.0, rtol=0.05,
        source="FSK Eq. (31) vs Eq. (36)")
print(f"\n({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.6))
axs = axs.ravel()
ax = axs[0]
kl = np.linspace(1.0e8, 6.0e8, 400)
rt = base.relaxation_times(2.6, T_eta, kl, mu=0.0)
hyb = np.array([np.where(row < 0.5)[0][:2] for row in rt["P"][:, 2, :]])   # the two modes without LA (sin 2t = 0)
for j, (lab, c) in enumerate((("polaron, lower", COLOR["spin"]), ("polaron, upper", COLOR["light"]))):
    ax.semilogy(kl / 1e8, rt["tau"][np.arange(len(kl)), hyb[:, j]], "-", color=c, lw=1.2, label=lab)
ax.semilogy(kl / 1e8, rt["tau_magnon"], ":", color=MUTED, lw=1.0, label="magnon")
ax.semilogy(kl / 1e8, rt["tau_TA"], "--", color=MUTED, lw=1.0, label="TA phonon")
ax.set_xlabel(r"$k$ ($10^8$ m$^{-1}$)"); ax.set_ylabel(r"$\tau$ (s)")
ax.set_title(r"(a) 2.6 T, $\theta=\pi/2$, $\eta$ = 100", fontsize=9); ax.legend(fontsize=6)
ax = axs[1]
styles = {1000.0: ("-.", INK), 100.0: ("-", COLOR["spin"]), 1.0: ("--", COLOR["spin"]), 0.01: (":", COLOR["spin"])}
for e in p["eta"]:
    ls, c = styles.get(e, ("-", MUTED))
    ax.plot(Bf, col((e, T_eta), "zeta_N"), ls, color=c, lw=1.0, label=rf"$\eta$ = {e:g}")
ax.plot(Bf[::3], col((None, T_eta), "zeta_N")[::3], "^", color=MUTED, ms=3, mfc="none", label="no coupling")
ax.set_xlabel(r"$\mu_0H$ (T)"); ax.set_ylabel(r"$\zeta_{xx}$ (m$^{-1}$s$^{-1}$K$^{-1}$)")
ax.set_title(rf"(b) $T$ = {T_eta:g} K", fontsize=9); ax.legend(fontsize=6)
ax = axs[2]
shades = np.linspace(0.35, 1.0, len(p["temperatures"]))
for t, a in zip(p["temperatures"], shades):
    ax.plot(Bf, dzeta(100.0, t) / 1e21, "-", color=COLOR["spin"], alpha=a, lw=1.0, label=f"{t:g} K")
ax.plot(Bf, dz01 / 1e21, ":", color=COLOR["spin"], lw=1.0, label=rf"{T:g} K, $\eta$ = 0.01")
ax.axhline(0, color=MUTED, lw=0.6)
for Bk in (2.6, 9.3):
    ax.axvline(Bk, color=MUTED, lw=0.6, ls=":")
ax.set_xlabel(r"$\mu_0H$ (T)"); ax.set_ylabel(r"$\zeta_{xx}-\zeta_{xx}^{(0)}$ ($10^{21}$ m$^{-1}$s$^{-1}$K$^{-1}$)")
ax.set_title(r"(c) polaron part, $\eta$ = 100; dotted: Kikkawa", fontsize=9); ax.legend(fontsize=6)
ax = axs[3]
ts = sorted(lsse)
ax.plot(ts, [100 * lsse[t]["bulk"] for t in ts], "o-", color=COLOR["spin"], ms=3, lw=1.2,
        label=r"LSSE, bulk ($\propto\zeta_{xx}$)")
ax.plot(ts, [100 * lsse[t]["film"] for t in ts], "s--", color=COLOR["spin"], ms=3, lw=1.0,
        label=r"LSSE, diffusive 4 $\mu$m film")
ax.plot(ts, [100 * lsse[t]["sigma"] for t in ts], "^:", color=MUTED, ms=3, lw=1.0, label=r"$\sigma_{xx}$")
ax.axhline(0, color=MUTED, lw=0.6)
ax.set_xscale("log"); ax.set_xticks(ts); ax.set_xticklabels([f"{t:g}" for t in ts]); ax.minorticks_off()
ax.set_xlabel(r"$T$ (K)"); ax.set_ylabel(r"anomaly at $H_{TA}$ (%)")
ax.set_title(r"(d) peak or dip at $H_{TA}$, $\eta$ = 100", fontsize=9); ax.legend(fontsize=6)
ax = axs[4]
ax.semilogx(mfp / s_grid * 1e6, 100 * f_grid, "-", color=COLOR["spin"], lw=1.2, label="diffusive 4 $\\mu$m film")
ax.axhline(100 * L["bulk"], color=COLOR["spin"], lw=1.0, ls="--", label=r"bulk ($\propto\zeta_{xx}$)")
ax.axhline(0, color=MUTED, lw=0.6)
ax.axvline(mfp * 1e6, color=MUTED, lw=0.6, ls=":")
ax.axvline(d_film * 1e6, color=MUTED, lw=0.6, ls="-.")
ax.set_xlabel(r"magnon mean free path $4\pi D^2/X$ ($\mu$m)"); ax.set_ylabel(r"LSSE anomaly at $H_{TA}$ (%)")
ax.set_title(rf"(e) {T:g} K; dotted: Flebus $X$, dash-dot: film", fontsize=9); ax.legend(fontsize=6)
ax = axs[5]
for t, a in zip(p["temperatures"], shades):
    ax.plot(Bf, col((100.0, t), "lambda_m") * 1e6, "-", color=COLOR["spin"], alpha=a, lw=1.0, label=f"{t:g} K")
    ax.plot(Bf, col((None, t), "lambda_m") * 1e6, "--", color=MUTED, alpha=a, lw=0.8)
ax.set_xlabel(r"$\mu_0H$ (T)"); ax.set_ylabel(r"$\lambda_n$ ($\mu$m)")
ax.set_title(r"(f) $\lambda_n$, $\eta$ = 100 (dashed: no coupling)", fontsize=9); ax.legend(fontsize=6)
fig.tight_layout()
save_figure(fig, "tutorial_62_magnon_polarons_lsse", out)
r.finish()
