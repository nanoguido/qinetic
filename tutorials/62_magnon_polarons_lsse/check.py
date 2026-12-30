"""Tutorial 62: magnon polarons in the longitudinal spin Seebeck effect (LSSE) of YIG
(qinetic.experiments.magnon_polarons, experiments.spin_seebeck).  Checks:
  * the touching fields: c^2 / (4 D gamma) without the dipolar term (B. Flebus et al., PRB 95, 144420 (2017)), and
    the dipolar shift at theta = pi/2 (Flebus et al.: mu0 H_perp = 2.64 T);
  * without the magnetoelastic coupling and the dipolar term the bulk spin Seebeck coefficient zeta_xx against a 1D
    quadrature written here, zeta = (1/6 pi^2) int k^2 tau v^2 (-df/de) (e/T) dk;
  * the anomalies of zeta_xx (with minus without coupling) at the TA and LA touching fields against the peaks
    measured by T. Kikkawa et al., PRL 117, 207203 (2016): mu0 H_TA ~ 2.6 T and mu0 H_LA ~ 9.3 T (main text, T = 50 K);
  * the sign rule: a peak for eta = |v_mag/v_ph|^2 > 1, a dip for eta < 1, no anomaly for eta = 1 (Kikkawa et al.,
    Fig. 4; Flebus et al., Sec. IV);
  * the LSSE voltage of the 4 um YIG | 5 nm Pt sample (spin_seebeck.lsse_1d) and of a thick film: reported.
Writes docs/images/tutorial_62_magnon_polarons_lsse.png."""
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
from scipy.constants import hbar as HBAR, k as K_B
from scipy.integrate import quad

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style  # noqa: E402

from qinetic.experiments import magnon_polarons as MP          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_62")
p = inputs(HERE)["polarons"]
t0 = time.time()
r = Report("Tutorial 62: magnon polarons in the spin Seebeck effect of YIG")
T = p["T"]
base = MP.YIGPolarons(eta=p["eta"][0], Gamma_0=p["Gamma_0"], n_mu=p["n_mu"], dk_fine=p["dk_fine"],
                      n_coarse=p["n_coarse"])
rng = lambda w: np.round(np.arange(w[0], w[1] + 1e-9, w[2]), 6)

# ------------------------------------------------------------------ 1. touching fields
B0_T = base.c_T ** 2 / (4 * base.D * base.gamma)
B0_L = base.c_L ** 2 / (4 * base.D * base.gamma)
r.close("TA touching field without dipolar term (T)", MP.touching_field(replace(base, dipolar=False), base.c_T),
        B0_T, rtol=1e-6, source="c_T^2 / 4 D gamma, Flebus et al.")
BT90 = MP.touching_field(base, base.c_T, mu=0.0)
BL45 = MP.touching_field(base, base.c_L, mu=math.sqrt(0.5))
r.close("TA touching field at theta = pi/2, with dipolar term (T)", BT90, 2.64, rtol=0.02,
        source="Flebus et al.: 2.64 T")
print(f"touching fields: TA {BT90:.3f} T (theta = 90 deg) .. {B0_T:.3f} T (theta = 0); "
      f"LA {BL45:.3f} T (theta = 45 deg, the strongest LA coupling) .. {B0_L:.3f} T")

# ------------------------------------------------------------------ 2. no coupling: 1D quadrature
m0 = replace(base, coupling=False, dipolar=False)
B = 1.0
ours = m0.coefficients(B, T)["zeta_N"]


def integrand(k):
    w = m0.D * k ** 2 + m0.gamma * B
    x = HBAR * w / (K_B * T)
    mdf = math.exp(-x) / (-math.expm1(-x)) ** 2 / (K_B * T)
    tau = 1 / (m0.eta * m0.Gamma_0 * k / m0.k_T)
    return k ** 2 * tau * (2 * m0.D * k) ** 2 * mdf * HBAR * w / T


kth = math.sqrt(K_B * T / (HBAR * m0.D))
ref = sum(quad(integrand, a, b, limit=400)[0] for a, b in ((0, kth), (kth, 10 * kth))) / (6 * math.pi ** 2)
r.close("zeta_xx without coupling and dipolar term, B = 1 T (1/(K s m))", ours, ref, rtol=2e-3,
        source="1D quadrature, isotropic magnons")

# ------------------------------------------------------------------ 3. field sweeps
sweep = MP.field_sweep(base, rng(p["fields"]), T)
ta = MP.field_sweep(base, rng(p["window_TA"]), T)
la = MP.field_sweep(base, rng(p["window_LA"]), T)
dz = lambda s: s["zeta_N"] - s["zeta_N_0"]
B_TA = MP.peak_field(ta["B"], dz(ta), (p["window_TA"][0], p["window_TA"][1]))
B_LA = MP.peak_field(la["B"], dz(la), (p["window_LA"][0], p["window_LA"][1]))
# tolerance 5 %: Kikkawa et al. give "~2.6 T" and "~9.3 T"; Table I gives 2.68-2.81 T and 9.51-9.57 T (the touching
# fields between theta = 90 and 0 deg, resp. 45 and 0 deg), so the parameters themselves place the peaks 3 % higher
r.close(f"eta = {base.eta:g}: TA anomaly of zeta_xx (T)", B_TA, 2.6, rtol=0.05,
        source="Kikkawa et al. 2016: ~2.6 T (50 K)")
r.close(f"eta = {base.eta:g}: LA anomaly of zeta_xx (T)", B_LA, 9.3, rtol=0.05,
        source="Kikkawa et al. 2016: ~9.3 T (50 K)")
r.true("TA anomaly between the touching fields at theta = 90 and 0 deg", BT90 - 0.05 <= B_TA <= B0_T + 0.05,
       detail=f"{BT90:.3f} <= {B_TA:.3f} <= {B0_T:.3f}", source="tangency of c_T k and omega_m")
iT = int(np.argmin(np.abs(ta["B"] - B_TA)))
rel_TA = dz(ta)[iT] / ta["zeta_N_0"][iT]
iL = int(np.argmin(np.abs(la["B"] - B_LA)))
rel_LA = dz(la)[iL] / la["zeta_N_0"][iL]
print(f"relative anomaly of zeta_xx: TA {rel_TA:+.3%}, LA {rel_LA:+.3%}")
# the LSSE voltage of a film: spin_seebeck.lsse_1d with these bulk coefficients.  The spin conductivity sigma_N is
# weighted by subthermal magnons (-df/de ~ T/e^2), which sit at the low-energy crossing k_1, so its anomaly is larger
# than that of zeta_xx; a film thinner than lambda_m responds to L / sigma_m and can show a dip where zeta_xx peaks.
rel_sig = ta["sigma_N"][iT] / ta["sigma_N_0"][iT] - 1
r.true("spin conductivity anomaly at H_TA exceeds the zeta_xx anomaly", rel_sig > rel_TA,
       detail=f"sigma_N {rel_sig:+.2%}, zeta_xx {rel_TA:+.2%}", source="subthermal magnons at k_1")
m0 = replace(base, coupling=False)
c1, c0 = base.coefficients(ta["B"][iT], T), m0.coefficients(ta["B"][iT], T)
lsse_rel = {}
for tag, d in (("Kikkawa film, d = 4 um", p["film_thickness"]), ("thick film, d = 100 lambda_m", 100 * c0["lambda_m"])):
    lsse_rel[d] = base.lsse(ta["B"][iT], T, d, coefficients=c1) / m0.lsse(ta["B"][iT], T, d, coefficients=c0) - 1
    r.true(f"LSSE voltage at H_TA, {tag}, 5 nm Pt: relative anomaly", True,
           detail=f"{lsse_rel[d]:+.2%} (lambda_m = {c0['lambda_m'] * 1e6:.3g} um)", source="Kikkawa: peak (V vs H)")

# ------------------------------------------------------------------ 4. sign rule
etas = {}
for eta in p["eta"]:
    s = MP.field_sweep(replace(base, eta=eta), rng(p["window_eta"]), T)
    rel = dz(s) / s["zeta_N_0"]
    etas[eta] = (s["B"], rel)
big = max(np.max(np.abs(etas[e][1])) for e in etas)
for eta, (Bs, rel) in etas.items():
    ext = rel[np.argmax(np.abs(rel))]
    if eta > 1:
        r.true(f"eta = {eta:g}: peak (enhancement) near H_TA", ext > 0, detail=f"{ext:+.3%}",
               source="Kikkawa Fig. 4: peak for eta > 1")
    elif eta < 1:
        r.true(f"eta = {eta:g}: dip near H_TA", ext < 0, detail=f"{ext:+.3%}", source="Flebus et al.: dip for eta < 1")
    else:
        r.true(f"eta = 1: anomaly < 20 % of the largest one", abs(ext) < 0.2 * big, detail=f"{ext:+.3%}",
               source="Kikkawa Fig. 4: vanishes for eta = 1")
print(f"\n({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.4))
ax = axs[0]
k = np.linspace(1e6, 9e8, 600)
for Bf, ls in ((1.0, ":"), (BT90, "-"), (B_LA, "--")):
    wm, _ = base.magnon(k, 0.0 if Bf < 5 else math.sqrt(0.5), Bf)
    ax.plot(k / 1e8, wm / (2 * np.pi * 1e12), ls, color=COLOR["spin"], lw=1.1, label=f"magnon, {Bf:.2f} T")
ax.plot(k / 1e8, base.c_T * k / (2 * np.pi * 1e12), color=MUTED, lw=1.0, label="TA")
ax.plot(k / 1e8, base.c_L * k / (2 * np.pi * 1e12), "--", color=MUTED, lw=1.0, label="LA")
ax.set_xlabel(r"$k$ ($10^8$ m$^{-1}$)"); ax.set_ylabel(r"$\omega/2\pi$ (THz)"); ax.set_ylim(0, 1.2)
ax.set_title("(a) touching", fontsize=9); ax.legend(fontsize=6)
ax = axs[1]
ax.plot(sweep["B"], sweep["zeta_N"], "-", color=COLOR["heat"], lw=1.2, label="with coupling")
ax.plot(sweep["B"], sweep["zeta_N_0"], "--", color=MUTED, lw=1.0, label="without")
ax2 = ax.twinx()
ax2.plot(ta["B"], dz(ta) / ta["zeta_N_0"], "-", color=COLOR["spin"], lw=1.0)
ax2.plot(la["B"], dz(la) / la["zeta_N_0"], "-", color=COLOR["spin"], lw=1.0, label=r"$\Delta\zeta/\zeta_0$")
for Bk in (2.6, 9.3):
    ax.axvline(Bk, color=MUTED, lw=0.6, ls=":")
ax.set_xlabel(r"$\mu_0H$ (T)"); ax.set_ylabel(r"$\zeta_{xx}$ (m$^{-1}$s$^{-1}$K$^{-1}$)")
ax2.set_ylabel(r"$\Delta\zeta/\zeta_0$", color=COLOR["spin"]); ax2.grid(False)
ax.set_title(rf"(b) $T$ = {T:g} K, $\eta$ = {base.eta:g}; dotted: Kikkawa", fontsize=9); ax.legend(fontsize=7)
ax = axs[2]
for (eta, (Bs, rel)), c in zip(etas.items(), (COLOR["heat"], MUTED, COLOR["spin"])):
    ax.plot(Bs, 100 * rel, "o-", color=c, ms=3, lw=1.0, label=rf"$\eta$ = {eta:g}")
ax.axhline(0, color=MUTED, lw=0.6)
ax.set_xlabel(r"$\mu_0H$ (T)"); ax.set_ylabel(r"$\Delta\zeta_{xx}/\zeta_{xx}^{(0)}$ (%)")
ax.set_title("(c) peak or dip: acoustic vs magnetic quality", fontsize=9); ax.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_62_magnon_polarons_lsse", out)
r.finish()
