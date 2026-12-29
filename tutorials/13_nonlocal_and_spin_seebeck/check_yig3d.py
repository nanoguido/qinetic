"""Tutorial 13, part 3: YIG with a three-dimensional acoustic magnon branch (qinetic.experiments.yig_magnons).
Checks: the constant-tau limit reproduces the closed forms of Cornelissen, Peters, Bauer, Duine and van Wees,
PRB 94, 014412 (2016), Table I; the fit below reproduces its three targets.
Then two models are compared with the nonlocal data of L. J. Cornelissen, J. Shan and B. J. van Wees, PRB 94,
180402(R) (2016) (210 nm film) and with the LSSE of T. Kikkawa et al., PRB 92, 064413 (2015):
  * 'physical': exchange-striction magnon-phonon scattering with b = 3, boundaries at the film thickness, no floor;
  * 'fitted': b to sigma_m(293 K) = 5.1e5 S/m, an elastic floor gamma0 to sigma_m(5 K) = 0.7e5 S/m, the
    magnon-number relaxation alpha_mr to lambda_m(293 K) = 9.6 um; then lambda_m(T) and the LSSE peak vs film
    thickness are predictions.  The predictions are printed and plotted, not checked: they disagree with the data
    (README, 'What does not match').
Writes docs/images/tutorial_13_yig3d.png."""
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, save_figure, style  # noqa: E402

from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS  # noqa: E402
from qinetic.experiments.yig_magnons import YIGMagnons                # noqa: E402

out = results_folder("tutorial_13")
t0 = time.time()
r = Report("Tutorial 13, part 3: YIG with a 3D magnon branch")
SRC = "Cornelissen, Shan, van Wees 2016"

# constant tau, no gap, large Debye sphere: CPBDW Table I (sigma_m with zeta(3/2) to the first power)
tau = 1e-12
mc = YIGMagnons(b=0.0, gamma0=1 / tau, L_b=np.inf, alpha_mr=0.0, B=1e-9, mu0Ms=0.0, a=1e-10, n_k=4000)
c300, ref = mc.coefficients(300.0), NL.parabolic_coefficients(mc.D, 300.0, tau)
r.close("constant tau: sigma_m(300 K) / CPBDW Table I", c300.sigma_m / ref["sigma_m"], 1.0, 2e-3,
        source="Cornelissen et al. 2016, Table I")
r.close("constant tau: L(300 K) / CPBDW Table I", c300.L / ref["L"], 1.0, 2e-3, source="Cornelissen et al. 2016")

phys = YIGMagnons(b=3.0, alpha_mr=1e-7)
m = YIGMagnons().calibrate(5.1e5, 293.0, 9.6e-6, sigma_cold=0.7e5, T_cold=5.0)
r.close("fit: sigma_m(293 K) (S/m)", m.coefficients(293.0).sigma_m, 5.1e5, 2e-2, source=SRC)
r.close("fit: sigma_m(5 K) (S/m)", m.coefficients(5.0).sigma_m, 0.7e5, 2e-2, source=SRC)
r.close("fit: lambda_m(293 K) (um)", m.coefficients(293.0).lambda_m * 1e6, 9.6, 1e-3, source=SRC)

Ts = np.array([3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 250, 293.0])
sig_p = np.array([phys.coefficients(T).sigma_m for T in Ts])
co = [m.coefficients(T) for T in Ts]
sig = np.array([c.sigma_m for c in co])
lam = np.array([c.lambda_m for c in co]) * 1e6
i5, i30, i293 = (int(np.flatnonzero(Ts == t)[0]) for t in (5, 30, 293))
print(f"\nfitted: b = {m.b:.3g} (exchange striction: b ~ 1-10), gamma0 = {m.gamma0:.3g} 1/s, "
      f"alpha_mr = {m.alpha_mr:.3g}; gap = {m.gap / 1.602176634e-22 * 1e3:.2f} ueV, k_D = {m.k_D * 1e-10:.3f} 1/A")
for T in (30.0, 293.0):
    k = np.sqrt(1.380649e-23 * T / m.D)
    for name, mod in (("physical", phys), ("fitted", m)):
        rr = mod.rates(k, T)
        print(f"  {name:8s} T = {T:g} K, thermal k: " + ", ".join(f"{n} {float(v[0]):.3g}" for n, v in rr.items())
              + " 1/s")

pt = NL.PtContact()
thick = {"1 mm": 1e-3, "50 um": 50e-6, "5 um": 5e-6, "0.5 um": 0.5e-6}
TL = np.array([5, 7, 10, 15, 20, 30, 40, 50, 60, 70, 80, 100, 120, 150, 200, 250, 300.0])
lsse, peaks = {}, {}
for name, d in thick.items():
    md = replace(m, L_b=d)
    s = np.array([abs(SS.lsse_1d(d, md.coefficients(T).channel(), pt)["sigma_sse"]) for T in TL])
    lsse[name] = s
    peaks[name] = float(TL[int(np.argmax(s))])

print("\nPredictions and comparisons (not checks)")
rows = [("sigma_m(293 K), physical model (S/m)", f"{sig_p[i293]:.3g}", "5.1e5"),
        ("sigma_m(5 K)/sigma_m(293 K), physical model", f"{sig_p[i5] / sig_p[i293]:.3f}", "0.14"),
        ("lambda_m(30 K), fitted model (um)", f"{lam[i30]:.1f}", "5.5 +- 0.7"),
        ("lambda_m: minimum over 3-293 K (um, at K)", f"{lam.min():.1f} at {Ts[np.argmin(lam)]:g}", "5.5 at 30"),
        ("LSSE peak, 1 mm film (K)", f"{peaks['1 mm']:g}", "~75 (Kikkawa 2015)"),
        ("LSSE peaks 1 mm / 50 / 5 / 0.5 um (K)", " / ".join(f"{p:g}" for p in peaks.values()),
         "move up in thinner films")]
for a, b, c in rows:
    print(f"  {a:48s} {b:>18s}   measured {c}")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
ax[0].loglog(Ts, sig_p, "--", color=COLOR["spin"], lw=1.2, label=r"physical ($b = 3$, 210 nm)")
ax[0].loglog(Ts, sig, "o-", color=COLOR["spin"], ms=3, lw=1.2, label="fitted (3 numbers)")
ax[0].errorbar([5, 293], [0.7e5, 5.1e5], yerr=[0.4e5, 0.2e5], fmt="s", color=MUTED, ms=5,
               label="Cornelissen et al. 2016")
ax[0].set_xlabel("T (K)"); ax[0].set_ylabel(r"$\sigma_m$ (S/m)"); ax[0].legend(fontsize=7)
ax[0].set_title("(a) magnon spin conductivity", fontsize=9)
ax[1].semilogx(Ts, lam, "o-", color=COLOR["spin"], ms=3, lw=1.2, label="fitted model (prediction)")
ax[1].errorbar([30, 293], [5.5, 9.6], yerr=[0.7, 0.9], fmt="s", color=MUTED, ms=5, label="Cornelissen et al. 2016")
ax[1].set_xlabel("T (K)"); ax[1].set_ylabel(r"$\lambda_m$ ($\mu$m)"); ax[1].legend(fontsize=7)
ax[1].set_title("(b) magnon relaxation length", fontsize=9)
for (name, s), a in zip(lsse.items(), (1.0, 0.75, 0.5, 0.3)):
    ax[2].plot(TL, s / s.max(), "o-", color=COLOR["heat"], alpha=a, ms=3, lw=1, label=name)
ax[2].axvline(75, color=MUTED, ls="--", lw=1, label="thick-film peak, Kikkawa 2015")
ax[2].set_xlabel("T (K)"); ax[2].set_ylabel(r"$\sigma_{SSE}$ / max"); ax[2].legend(fontsize=7)
ax[2].set_title("(c) LSSE vs film thickness (fitted model)", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_13_yig3d", out)
print(f"({time.time() - t0:.0f} s)")
r.finish()
