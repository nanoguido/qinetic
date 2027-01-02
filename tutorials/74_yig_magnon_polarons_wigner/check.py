"""Tutorial 74: magnon polarons of YIG in the matrix Wigner equation: the magnon-phonon hybridization kept as
coherences between the magnon and the acoustic phonons (qinetic.experiments.yig_polarons, engines.wigner_hybrid),
against the Boltzmann (mixed-band population) theory of B. Flebus et al., PRB 95, 144420 (2017) (tutorial 62) and the
measurements of T. Kikkawa et al., PRL 117, 207203 (2016) (LSSE) and L. J. Cornelissen et al., PRB 96, 104441 (2017)
(nonlocal).  Checks:
  * the 4 x 4 Hamiltonian (magnon + Cartesian acoustic phonons): polaron branches of Flebus et al. plus the dark TA
    phonon; chiral selectivity along M;
  * coherences off (populations, band spin) = the Boltzmann coefficients of tutorial 62 to rounding;
  * the scales: anticrossing gap Delta_mp at H_TA against the golden-rule broadening;
  * the LSSE anomalies at H_TA and H_LA (field, height) in Wigner and Boltzmann, against Kikkawa;
  * where the band picture fails: broadening scan at H_TA (the Boltzmann anomaly is blind to the overall rate scale,
    the coherent one is suppressed once hbar Gamma ~ Delta_mp);
  * temperature dependence with the literature magnon linewidth of tutorial 68 at the crossing, against Kikkawa
    Fig. 3(d) (read off);
  * nonlocal signal at 300 K: enhancement factors of sigma and zeta, f_zeta / f_sigma and the peak -> dip distance,
    against Cornelissen et al.;
  * the finite-q LSSE kernel (exact Wigner pair) -> the gradient coefficient for q -> 0.
Writes docs/images/tutorial_74_yig_magnon_polarons_wigner.png."""
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.experiments import magnon_polarons as MP            # noqa: E402
from qinetic.experiments import yig_polarons as YP               # noqa: E402
from qinetic.experiments.nonlocal_pt import MagnonChannel       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_74")
p = inputs(HERE)["polarons"]
t0 = time.time()
r = Report("Tutorial 74: YIG magnon polarons with interband coherences (matrix Wigner equation)")
T = p["T"]
base = MP.YIGPolarons(eta=p["eta"], v2_mag=p["v2_mag"], n_mu=p["n_mu"], dk_fine=p["dk_fine"],
                      n_coarse=p["n_coarse"], n_omega=p["n_omega"])
hyb = YP.YIGHybrid(polarons=base)
uncoupled = lambda m: replace(m, polarons=replace(m.polarons, coupling=False))
rng = lambda w: [float(x) for x in np.round(np.arange(w[0], w[1] + 1e-9, w[2]), 6)]
WIG, POPW, SEC, BOL, BAND = ("full", "weyl"), ("populations", "weyl"), ("secular", "weyl"), ("populations", "band"), \
    ("full", "band")
LABEL = {WIG: "Wigner (coherences)", POPW: "populations, Weyl spin current", SEC: "secular coherences",
         BOL: "Boltzmann (Flebus)", BAND: "coherences + band spin"}

# ------------------------------------------------------------------ 1. Hamiltonian
k = np.linspace(1e8, 6e8, 9)
dev = 0.0
for mu in (0.1, 0.5, 0.9):
    kv = np.stack([k * math.sqrt(1 - mu ** 2), 0 * k, k * mu], -1)
    L = np.linalg.eigvalsh(hyb.hamiltonian(kv, 2.6))
    ref = np.sort(np.concatenate([base.spectrum(k, np.full_like(k, mu), 2.6)[0], (base.c_T * k)[:, None]], 1), 1)
    dev = max(dev, float(np.max(np.abs(L / ref - 1))))
r.true("4 x 4 polaron spectrum = Flebus 3 branches + dark TA (max rel. deviation < 1e-12)", dev < 1e-12,
       detail=f"{dev:.1e}", source="Flebus et al. Eqs. (9), (19), (33)")
G = hyb.hamiltonian(np.array([[0.0, 0.0, base.k_T]]), 2.6)[0][1:, 0]
dark = abs(np.vdot(np.array([1, 1j, 0]) / math.sqrt(2), G)) / np.linalg.norm(G)
r.true("k || M: no coupling to the counter-rotating TA phonon (< 1e-12 of the total)", dark < 1e-12,
       detail=f"{dark:.1e}", source="chiral selectivity, Williams & Flebus arXiv:2512.02222")

# ------------------------------------------------------------------ 2. coherences off = Boltzmann of tutorial 62
B_chk = 2.68
c = hyb.coefficients(B_chk, T, modes=("populations",), observables=("band",))
ref = base.coefficients(B_chk, T)
dz_, ds_ = c[BOL]["zeta_N"] / ref["zeta_N"] - 1, c[BOL]["sigma_N"] / ref["sigma_N"] - 1
r.true(f"coherences off: zeta_xx = tutorial 62 ({T:g} K, {B_chk} T; |rel. diff.| < 1e-9)", abs(dz_) < 1e-9,
       detail=f"{dz_:.1e}", source="Flebus Eq. (30), tutorial 62")
r.true(f"coherences off: sigma_xx = tutorial 62 ({T:g} K, {B_chk} T; |rel. diff.| < 1e-9)", abs(ds_) < 1e-9,
       detail=f"{ds_:.1e}", source="Flebus Eq. (30), tutorial 62")

# ------------------------------------------------------------------ 3. scales at the TA touching point
B_TA = MP.touching_field(base, base.c_T, mu=0.0)
Delta, kstar = YP.hybridization_gap(hyb, B_TA)
rt = base.relaxation_times(B_TA, T, np.array([kstar]), mu=0.0)
Gam = float(1 / rt["tau_magnon"][0])
print(f"H_TA(theta=90) = {B_TA:.3f} T, k* = {kstar:.3e} 1/m, Delta_mp = {Delta:.3e} rad/s "
      f"({Delta / 2 / math.pi / 1e9:.3f} GHz), golden-rule magnon rate {Gam:.3e} 1/s")
r.true("Flebus disorder: Delta_mp / Gamma_magnon >> 1 at H_TA (band picture justified)", Delta / Gam > 5,
       detail=f"{Delta / Gam:.1f}", source="Flebus et al. Table I, Eq. (32)")

# ------------------------------------------------------------------ 4. field sweeps at T: all treatments at once
f_TA, f_LA = rng(p["window_TA"]), rng(p["window_LA"])
fields = sorted(set(f_TA) | set(f_LA))
models = {"c": hyb, "0": uncoupled(hyb)}
jobs = [(models[t], B, T) for t in ("c", "0") for B in fields]
rows = hyb.zeta_many(jobs)
res = {t: rows[n * len(fields):(n + 1) * len(fields)] for n, t in enumerate(("c", "0"))}
Bf = np.array(fields)


def rel(rows_c, rows_0, key, q="zeta_N"):
    return np.array([a[key][q] / b[key][q] - 1 for a, b in zip(rows_c, rows_0)])


anom = {key: rel(res["c"], res["0"], key) for key in (WIG, POPW, SEC, BOL, BAND)}
wTA, wLA = (p["window_TA"][0], p["window_TA"][1]), (p["window_LA"][0], p["window_LA"][1])
peak = {}
for key in (WIG, BOL):
    for name, w in (("TA", wTA), ("LA", wLA)):
        sel = (Bf >= w[0]) & (Bf <= w[1])
        i = np.where(sel)[0][np.argmax(anom[key][sel])]
        peak[(key, name)] = (MP.peak_field(Bf, anom[key], w), float(anom[key][i]), i)
for name, Bexp in (("TA", 2.6), ("LA", 9.3)):
    r.close(f"{T:g} K: {name} anomaly of zeta_xx, Wigner (T)", peak[(WIG, name)][0], Bexp, rtol=0.05,
            source=f"Kikkawa et al. Fig. 3: ~{Bexp} T")
    r.close(f"{T:g} K: {name} anomaly field, Wigner / Boltzmann", peak[(WIG, name)][0] / peak[(BOL, name)][0], 1.0,
            rtol=0.01, source="same touching geometry")
hW, hB = peak[(WIG, "TA")][1], peak[(BOL, "TA")][1]
print(f"{T:g} K, relative TA anomaly: Wigner {hW:+.3%}, Boltzmann {hB:+.3%}; LA: Wigner {peak[(WIG, 'LA')][1]:+.3%},"
      f" Boltzmann {peak[(BOL, 'LA')][1]:+.3%}")
r.true(f"{T:g} K: TA anomaly is a peak in both treatments", hW > 0 and hB > 0, detail=f"{hW:+.2%} / {hB:+.2%}",
       source="Kikkawa et al. Fig. 3(d): peak")
r.close(f"{T:g} K: TA anomaly, Wigner / Boltzmann (Flebus rates)", hW / hB, 1.0, rtol=0.5,
        source="Delta_mp >> hbar Gamma: coherences a correction")
iT = peak[(BOL, "TA")][2]
sig = {key: rel(res["c"], res["0"], key, "sigma_N") for key in (WIG, POPW, SEC, BOL, BAND)}
r.close(f"{T:g} K: coherence effect on the TA zeta anomaly, Wigner / populations (same spin current)",
        anom[WIG][iT] / anom[POPW][iT], 1.0, rtol=0.02, source="Delta_mp / hbar Gamma = 22")
r.close(f"{T:g} K: coherence effect on the TA sigma anomaly, Wigner / populations (same spin current)",
        sig[WIG][iT] / sig[POPW][iT], 1.0, rtol=0.02, source="Delta_mp / hbar Gamma = 22")
print(f"  {T:g} K at {Bf[iT]:.2f} T: anomaly of sigma / zeta (%):")
for key in (BOL, POPW, SEC, WIG, BAND):
    print(f"    {LABEL[key]:34s} {100 * sig[key][iT]:+8.3f}  {100 * anom[key][iT]:+8.3f}")
r.true(f"{T:g} K: sigma_xx anomaly exceeds the zeta_xx anomaly at H_TA (Wigner)", sig[WIG][iT] > anom[WIG][iT],
       detail=f"sigma {sig[WIG][iT]:+.2%}, zeta {anom[WIG][iT]:+.2%}",
       source="Cornelissen et al. 2017: f_zeta / f_sigma < 1")

# line shape: slow rise below H_TA, steep drop above (Kikkawa et al.: "drops steeply" above H_TA)
iw = np.where((Bf >= wTA[0]) & (Bf <= wTA[1]))[0]
ipk = peak[(WIG, "TA")][2]
lo, hi = int(np.argmin(np.abs(Bf - (Bf[ipk] - 0.1)))), int(np.argmin(np.abs(Bf - (Bf[ipk] + 0.1))))
r.true(f"{T:g} K: TA line asymmetric, anomaly 0.1 T below the peak > 0.1 T above (Wigner)",
       anom[WIG][lo] > anom[WIG][hi], detail=f"{anom[WIG][lo]:+.3%} vs {anom[WIG][hi]:+.3%}",
       source="Kikkawa et al.: steep drop above H_TA")
r.true(f"{T:g} K: spin-current operator: sigma anomaly with the Weyl current below the band-spin (Flebus) one",
       sig[POPW][iT] < sig[BOL][iT], detail=f"{sig[POPW][iT]:+.2%} vs {sig[BOL][iT]:+.2%} (populations only)",
       source="spin-current operator of a non-conserved spin")
del iw

# ------------------------------------------------------------------ 5. broadening at H_TA
B_pk = float(Bf[iT])
# (i) every rate scaled by s at fixed eta (magnetic AND elastic disorder): Boltzmann is blind to s (tutorial 62)
svals = p["disorder_scale"]
jobs = [(replace(m, polarons=replace(m.polarons, v2_mag=m.polarons.v2_mag * s)), B_pk, T)
        for s in svals for m in (hyb, uncoupled(hyb))]
rows = hyb.zeta_many(jobs)
scan = {key: np.array([rows[2 * n][key]["zeta_N"] / rows[2 * n + 1][key]["zeta_N"] - 1 for n in range(len(svals))])
        for key in (WIG, POPW, SEC, BOL)}
g_arr = np.array(svals) * Gam
for s, a, b, c_ in zip(svals, scan[WIG], scan[BOL], scan[SEC]):
    print(f"  disorder x {s:8.1e} (Gamma_m/Delta = {s * Gam / Delta:8.3f}): Wigner {a:+.3%}, secular {c_:+.3%}, "
          f"Boltzmann {b:+.3%}")
r.close(f"disorder scaled x {svals[-1]:g} at fixed eta: Boltzmann TA anomaly / unscaled", scan[BOL][-1] / scan[BOL][0], 1.0,
        rtol=1e-6, source="Flebus: only eta matters (tutorial 62)")
ratio = scan[WIG] / scan[POPW]                                  # the coherence effect alone (same spin current)
r.close(f"disorder scaled x {svals[-1]:g}: populations (Weyl current) TA anomaly / unscaled", scan[POPW][-1] / scan[POPW][0],
        1.0, rtol=1e-6, source="band picture: only eta matters")
half = np.where(ratio < 0.5 * ratio[0])[0]
if len(half) and half[0] > 0:                                   # log-linear interpolation of the half point
    i = half[0]
    x0, x1 = math.log(g_arr[i - 1]), math.log(g_arr[i])
    g_half = math.exp(x0 + (0.5 * ratio[0] - ratio[i - 1]) * (x1 - x0) / (ratio[i] - ratio[i - 1]))
else:
    g_half = float("nan")
r.true("disorder scan: band picture holds while hbar Gamma_m < Delta_mp (Wigner / populations > 0.9 there)",
       bool(np.all(ratio[g_arr < Delta] > 0.9)), detail=" ".join(f"{x:.3f}" for x in ratio[g_arr < Delta]),
       source="matrix Wigner equation")
r.true("disorder scan: the coherent anomaly halves only beyond the gap (Gamma_1/2 > Delta_mp)", g_half > Delta,
       detail=f"Gamma_1/2 = {g_half:.2e} 1/s = {g_half / Delta:.1f} Delta_mp", source="matrix Wigner equation")
r.true(f"disorder scan: at Gamma_m = {g_arr[-1] / Delta:.0f} Delta_mp the coherent anomaly < 20 % of the band one",
       ratio[-1] < 0.2, detail=f"{ratio[-1]:.3f}", source="matrix Wigner equation")
# (ii) extra magnon rate only (phonons stay clean)
gms = p["broadening"]
jobs = [(replace(m, gamma_m=g), B_pk, T) for g in gms for m in (hyb, uncoupled(hyb))]
rows = hyb.zeta_many(jobs)
gscan = {key: np.array([rows[2 * n][key]["zeta_N"] / rows[2 * n + 1][key]["zeta_N"] - 1 for n in range(len(gms))])
         for key in (WIG, POPW, SEC, BOL)}
gm_arr = np.array(gms) + Gam
for g, a, b in zip(gms, gscan[WIG], gscan[BOL]):
    print(f"  gamma_m = {g:8.1e} 1/s (Gamma_m/Delta = {(g + Gam) / Delta:7.3f}): Wigner {a:+.3%}, Boltzmann {b:+.3%}")
r.true("magnon-only broadening up to 10 Delta: the coherent anomaly survives (> 50 % of the band one; clean phonons)",
       gscan[WIG][-1] > 0.5 * gscan[POPW][-1], detail=f"{gscan[WIG][-1]:+.3%} vs {gscan[POPW][-1]:+.3%}",
       source="matrix Wigner equation")

# ------------------------------------------------------------------ 6. temperature dependence, literature linewidth
temps = p["temperatures"]
lw = {t: YP.magnon_linewidth(t, kstar, B=B_pk)[0] for t in temps}
jobs = []
for t in temps:
    for m in (hyb, uncoupled(hyb)):
        jobs += [(replace(m, gamma_m=lw[t]), B, t) for B in f_TA]
rows = hyb.zeta_many(jobs)
nT = len(f_TA)
BT = np.array(f_TA)
temp = {}
for n, t in enumerate(temps):
    rc, r0 = rows[2 * n * nT:(2 * n + 1) * nT], rows[(2 * n + 1) * nT:(2 * n + 2) * nT]
    temp[t] = {key: rel(rc, r0, key) for key in (WIG, POPW, BOL)}
read = YP.TOUCH_READOFF["kikkawa2016_fig3d_TA_relative"]
print("  T (K)   linewidth (1/s)  Gamma/Delta   Wigner    Boltzmann   Kikkawa (read off)")
for t in temps:
    kk = min(read, key=lambda x: abs(x - t))
    print(f"  {t:5.1f}   {lw[t]:10.3e}   {lw[t] / Delta:9.3f}   {np.max(temp[t][WIG]):+.2%}   "
          f"{np.max(temp[t][BOL]):+.2%}   {read[kk]:+.0%} ({kk:g} K)")
tl, th = min(temps), max(temps)
r.true(f"relative TA anomaly larger at {tl:g} K than at {th:g} K (Wigner, literature linewidth)",
       np.max(temp[tl][WIG]) > np.max(temp[th][WIG]),
       detail=f"{np.max(temp[tl][WIG]):+.2%} vs {np.max(temp[th][WIG]):+.2%}", source="Kikkawa Fig. 3(d)")
rw = [np.max(temp[t][WIG]) / np.max(temp[t][BOL]) for t in temps]
r.true("literature linewidth (Gamma_lit < Delta_mp): Wigner and Boltzmann TA peaks within 25 % at every T",
       all(0.75 < x < 1.25 for x in rw), detail=" ".join(f"{x:.3f}" for x in rw), source="Gamma_lit / Delta < 1")

# ------------------------------------------------------------------ 7. acoustic quality
qs_ac = p["Q_ac"]
jobs = [(replace(m, Q_ac=q), B_pk, T) for q in qs_ac for m in (hyb, uncoupled(hyb))]
rows = hyb.zeta_many(jobs)
qscan = {key: np.array([rows[2 * n][key]["zeta_N"] / rows[2 * n + 1][key]["zeta_N"] - 1
                        for n in range(len(qs_ac))]) for key in (WIG, BOL)}
r.true("acoustic quality: the TA peak shrinks with the acoustic damping (both treatments)",
       bool(np.all(np.diff(qscan[WIG]) < 0) and np.all(np.diff(qscan[BOL]) < 0)),
       detail=f"Q = {qs_ac}: Wigner {np.round(100 * qscan[WIG], 3)} %, Boltzmann {np.round(100 * qscan[BOL], 3)} %",
       source="Kikkawa et al.: the anomaly measures the acoustic quality")

# ------------------------------------------------------------------ 8. nonlocal signal at 300 K (Cornelissen 2017)
Tn = p["T_nonlocal"]
lwn = YP.magnon_linewidth(Tn, kstar, B=B_pk)[0]
jobs = [(replace(m, gamma_m=lwn), B_pk, Tn) for m in (hyb, uncoupled(hyb))]
c1, c0 = hyb.zeta_many(jobs)
fac = {}
for key in (WIG, POPW, BOL):
    fs, fz = c1[key]["sigma_N"] / c0[key]["sigma_N"], c1[key]["zeta_N"] / c0[key]["zeta_N"]
    fac[key] = (fs, fz, math.sqrt(fs))                  # lambda = sqrt(sigma / g_mu), g_mu unchanged (Flebus Eq. (45))
chan = MagnonChannel(sigma_m=3.7e5, lambda_m=9.4e-6, L=500.0, T=Tn)       # Cornelissen et al. 2017, FEM baseline
dists = p["distances"]
nl = {kk: YP.nonlocal_factors(chan, dists, *fac[kk], film_thickness=2.5e-6) for kk in fac}
for kk in fac:
    fs, fz, _ = fac[kk]
    print(f"  {Tn:g} K, literature linewidth {lwn:.2e} 1/s, {LABEL[kk]:32s}: f_sigma - 1 = {fs - 1:+.3%}, "
          f"f_zeta - 1 = {fz - 1:+.3%}, f_zeta/f_sigma = {fz / fs:.4f}; nonlocal anomaly vs d: "
          + " ".join(f"{x:+.2%}" for x in nl[kk]))
dd = np.array(dists)
near, far = int(np.argmin(np.abs(dd - 2e-6))), dd >= 5e-6
fs, fz, _ = fac[BOL]
y = nl[BOL]
r.true(f"{Tn:g} K, Boltzmann: f_zeta / f_sigma < 1 (sigma enhanced more than zeta)", fz / fs < 1,
       detail=f"{fz / fs:.4f}", source="Cornelissen et al. 2017: 0.5 < delta < 1")
r.true(f"{Tn:g} K, Boltzmann: nonlocal enhancement at 2 um, suppression at d >= 5 um",
       bool(y[near] > 0 and np.all(y[far] < 0)),
       detail=f"{100 * y[near]:+.2f} % / " + " ".join(f"{100 * v:+.2f}" for v in y[far]) + " %",
       source="Cornelissen Fig. 3(a): peak d <= 2 um, dip d >= 5 um")
fs, fz, _ = fac[WIG]
r.true(f"{Tn:g} K, Weyl spin current (with or without coherences): f_zeta / f_sigma > 1, outside Cornelissen's range",
       fz / fs > 1 and fac[POPW][1] / fac[POPW][0] > 1, detail=f"{fz / fs:.4f} / {fac[POPW][1] / fac[POPW][0]:.4f}",
       source="Cornelissen et al. 2017: 0.5 < delta < 1 selects the band spin W_n v_n")

# ------------------------------------------------------------------ 9. finite-q kernel
kq = p["kernel_q"]
win = (0.5 * base.k_T, 3.0 * base.k_T)                     # the hybridized shell
ker = hyb.thermal_kernel(B_pk, T, [1.0] + list(kq), n_phi=p["n_phi"], k_window=win)
kg = base.grids(T)[0]
sel = (kg >= win[0]) & (kg <= win[1])
cz = hyb.coefficients(B_pk, T, modes=("full", "populations"), observables=("weyl", "band"), resolved=True)
zW, zB = float(np.sum(cz["zeta_k"][WIG][sel])), float(np.sum(cz["zeta_k"][BOL][sel]))
r.close("finite-q Wigner kernel, q -> 0 / gradient coefficient (k window)", ker["wigner"][0].real / zW, 1.0,
        rtol=1e-4, source="exact Wigner pair k +- q/2")
r.close("finite-q Boltzmann kernel, q -> 0 / Flebus coefficient (k window)", ker["boltzmann"][0].real / zB, 1.0,
        rtol=1e-4, source="space-time Boltzmann, linear drift")
sup = {"wigner": np.real(ker["wigner"][1:]) / zW, "boltzmann": np.real(ker["boltzmann"][1:]) / zB}
print("  q (1/m)   zeta(q)/zeta(0): Wigner  Boltzmann")
for qq, a, b in zip(kq, sup["wigner"], sup["boltzmann"]):
    print(f"  {qq:8.1e}   {a:.4f}   {b:.4f}")
r.true("finite-q kernel decreases with q (ballistic suppression, q l_mfp > 1)",
       bool(sup["wigner"][-1] < sup["wigner"][0] and sup["boltzmann"][-1] < sup["boltzmann"][0]),
       detail=f"{sup['wigner'][-1]:.3f} / {sup['boltzmann'][-1]:.3f} at q = {kq[-1]:.0e} 1/m",
       source="Hua & Minnich suppression")
print(f"\n({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.6))
axs = axs.ravel()
sty = {WIG: ("-", COLOR["spin"]), POPW: ("--", COLOR["spin"]), BOL: ("-", MUTED)}
for ax, w, name in ((axs[0], wTA, "TA"), (axs[1], wLA, "LA")):
    sel = (Bf >= w[0]) & (Bf <= w[1])
    for key in (BOL, POPW, WIG):
        ls, col = sty[key]
        ax.plot(Bf[sel], 100 * anom[key][sel], ls, color=col, lw=1.2, label=LABEL[key])
        if name == "TA":
            ax.plot(Bf[sel], 100 * sig[key][sel], ls, color=col, lw=0.7, alpha=0.5)
    ax.axvline(2.6 if name == "TA" else 9.3, color=MUTED, lw=0.6, ls=":")
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.set_xlabel(r"$\mu_0H$ (T)"); ax.set_ylabel(r"$\zeta_{xx}/\zeta_{xx}^{(0)}-1$ (%)")
    ax.set_title(f"({'a' if name == 'TA' else 'b'}) {name} anomaly, {T:g} K"
                 + ("; thin: $\\sigma_{xx}$" if name == "TA" else "; dotted: Kikkawa"), fontsize=9)
axs[0].legend(fontsize=6)
ax = axs[2]
ax.semilogx(g_arr / Delta, 100 * scan[WIG], "o-", color=COLOR["spin"], ms=3, label="Wigner, all rates x s")
ax.semilogx(g_arr / Delta, 100 * scan[POPW], "^--", color=COLOR["spin"], ms=3, label="populations, all rates x s")
ax.semilogx(gm_arr / Delta, 100 * gscan[WIG], "o-", color=COLOR["heat"], ms=3, mfc="none",
            label="Wigner, magnon rate only")
ax.semilogx(gm_arr / Delta, 100 * gscan[POPW], "^--", color=COLOR["heat"], ms=3, mfc="none",
            label="populations, magnon rate only")
ax.axvline(1.0, color=MUTED, lw=0.6, ls=":")
ax.set_xlabel(r"$\Gamma_{magnon}$ / $\Delta_{mp}$"); ax.set_ylabel("TA anomaly of $\\zeta_{xx}$ (%)")
ax.set_title(rf"(c) broadening at $H_{{TA}}$, {T:g} K", fontsize=9); ax.legend(fontsize=6)
ax = axs[3]
ax.semilogy(temps, [100 * np.max(temp[t][WIG]) for t in temps], "o-", color=COLOR["spin"], ms=3,
            label="Wigner, literature linewidth")
ax.semilogy(temps, [100 * max(np.max(temp[t][BOL]), 1e-9) for t in temps], "^--", color=MUTED, ms=3,
            label="Boltzmann (Flebus)")
ax.semilogy(list(read), [100 * v for v in read.values()], "D", color=INK, ms=4, mfc="none",
            label="Kikkawa (read off)")
ax.set_xlabel(r"$T$ (K)"); ax.set_ylabel("TA peak of $\\zeta_{xx}$ / LSSE (%)")
ax.set_title("(d) TA peak vs temperature", fontsize=9); ax.legend(fontsize=6)
ax = axs[4]
for kk, (ls, col) in ((BOL, ("^-", MUTED)), (POPW, ("s--", COLOR["spin"])), (WIG, ("o-", COLOR["spin"]))):
    ax.plot(np.array(dists) * 1e6, 100 * nl[kk], ls, color=col, ms=3, label=LABEL[kk])
cor = YP.TOUCH_READOFF["cornelissen2017_fig3a_300K_relative"]
ax.plot(np.array(list(cor)) * 1e6, [100 * v for v in cor.values()], "D", color=INK, ms=4, mfc="none",
        label="Cornelissen (read off)")
ax.axhline(0, color=MUTED, lw=0.5)
ax.set_ylim(-15, 15)
ax.set_xlabel(r"$d$ ($\mu$m)"); ax.set_ylabel(r"nonlocal SSE anomaly at $H_{TA}$ (%)")
ax.set_title(f"(e) nonlocal SSE, {Tn:g} K", fontsize=9); ax.legend(fontsize=6)
ax = axs[5]
ax.semilogx(kq, sup["wigner"], "o-", color=COLOR["spin"], ms=3, label="Wigner (exact q)")
ax.semilogx(kq, sup["boltzmann"], "^--", color=MUTED, ms=3, label="Boltzmann")
ax.set_xlabel(r"$q$ (m$^{-1}$)"); ax.set_ylabel(r"$\zeta(q)/\zeta(0)$, hybridized shell")
ax.set_title(rf"(f) finite-$q$ LSSE kernel, {B_pk:.2f} T", fontsize=9); ax.legend(fontsize=6)
fig.tight_layout()
save_figure(fig, "tutorial_74_yig_magnon_polarons_wigner", out)
r.finish()
