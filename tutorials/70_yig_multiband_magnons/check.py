"""Tutorial 70: YIG on its full 20-band magnon spectrum (models.yig_garnet, experiments.yig_multiband).
  1. The model: 20 Fe spins of the primitive bcc cell, the exchange shells of A. J. Princep et al., npj Quantum Mater.
     2, 63 (2017) (J3a / J3b split by the threefold axis of the a site), Zeeman + dipolar gap.  Closed forms: Larmor
     theorem, S^z of every branch, Hellmann-Feynman velocities, Bloch's T^3/2 law, exact zone volume, the parabolic
     limit against experiments.yig_magnons, the classical sum rule of the pumping correlator.
  2. Against measurements: stiffness (Cornelissen et al. 2016), optical gap and band top (Princep et al. INS, Plant),
     parabolicity, M(293 K).
  3. Chirality: thermal population of the opposite-chirality (beta) branches, their share of sigma_m (adds), of the
     spin Seebeck coefficient and of Barker and Bauer's interface pumping (subtracts), sigma_m(T) with the rates of
     tutorial 68 applied per branch against L. J. Cornelissen, J. Shan and B. J. van Wees, PRB 94, 180402(R) (2016).
  4. Four-magnon scattering on the true bands: normal / umklapp, intra / interbranch, against the boundary rate.
Writes docs/images/tutorial_70_yig_multiband_magnons.png."""
import math
import os
import sys
import time

import numpy as np
from scipy.constants import e as QE, hbar as HBAR, k as K_B

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import QUICK, Report, inputs, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines.magnon_interactions import Box                         # noqa: E402
from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS       # noqa: E402
from qinetic.experiments import yig_multiband as YMB                        # noqa: E402
from qinetic.experiments.yig_magnons import YIGMagnons                      # noqa: E402
from qinetic.models import yig_garnet as YG                                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_70")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 70: YIG magnons on the full 20-band spectrum")
MEV = 1e-3 * QE
EXCHANGE = {"Princep2017": YG.PRINCEP_2017, "Saga1993": YG.SAGA_1993}
mc, qd, tr, ref = cfg["garnet"], cfg["quadrature"], cfg["conductivity"], cfg["reference"]
g = YG.YIGGarnet(J=EXCHANGE[mc["exchange"]], B=mc["B"], mu0Ms=mc["mu0Ms"])
PRINCEP, CPBDW, CSVW = "Princep et al. 2017", "Cornelissen et al. 2016 (PRB 94, 014412)", "Cornelissen, Shan, van Wees 2016"


def stamp(what):
    print(f"[{time.time() - t0:6.1f} s] {what}", flush=True)


# ====================================================================== 1. the model and its closed forms
bonds, orbits = YG.shells(with_signatures=True)
r.true("every exchange shell is one orbit (environment signature)", all(v == 1 for v in orbits.values()),
       ", ".join(f"{k} {v}" for k, v in sorted(orbits.items())), source="Ia-3d, Fe on 16a and 24d")
coord = {}
for b in bonds:
    for x in (b["i"], b["j"]):
        coord.setdefault((b["label"], g.kind[x]), []).append(x)
count = lambda lab, kd: len(coord.get((lab, kd), [])) // (8 if kd == "a" else 12)
r.equal("J1 (a-d, 3.46 A) neighbours of an a / d site", (count("J1", "a"), count("J1", "d")), (6, 4))
r.equal("J3a / J3b (a-a, 5.36 A) neighbours of an a site", (count("J3a", "a"), count("J3b", "a")), (6, 2),
        source=PRINCEP + ": J3b along the threefold axis (D3), J3a C2")
E_G, s_G = g.gamma_energies()
kittel = YG.HBAR_GAMMA_MEV * math.sqrt(g.B * (g.B + g.mu0Ms))
r.close("acoustic mode at Gamma / Kittel energy hbar gamma sqrt(B (B + mu0 Ms))", E_G[0] / kittel, 1.0, 1e-6,
        source="uniform precession of a collinear ferrimagnet")
kr = np.array([[0.11, -0.07, 0.23], [0.31, 0.2, -0.12]])
sp = g.spin_per_band(kr)
r.equal("branches with S^z = -1 / +1 (from t^dag eta t)", (int(np.sum(sp[0] < -0.999)), int(np.sum(sp[0] > 0.999))),
        (12, 8), source="12 d (majority) and 8 a sites")
E_r, v_r, _ = g.bands(kr)
fd = (g.energies(kr + [1e-5, 0, 0]) - g.energies(kr - [1e-5, 0, 0])) / 2e-5
r.close("Hellmann-Feynman velocity - finite difference (max, meV A)", float(np.max(np.abs(v_r[..., 0] - fd))), 0.0,
        atol=1e-4, source="central difference, h = 1e-5 1/A")

mb = YMB.YIGMultiband(garnet=g, L_b=tr["film"], alpha=tr["alpha"], X_dis=tr["X_dis"], n_face=qd["n_face"],
                      n_log=qd["n_log"], n_lin=qd["n_lin"])
st = mb.states()
k_lo = 1e-3 * math.sqrt(g.Bz * MEV / mb.D_ref) * 1e-10
vbz = (2 * math.pi) ** 3 / g.cell_volume
r.close("zone quadrature: sum of weights / zone volume", st["w"].sum() * (2 * math.pi) ** 3 * 1e-30
        / (vbz - 4 * math.pi / 3 * k_lo ** 3), 1.0, 1e-10, source="rhombic dodecahedron = 12 pyramids")
stamp("model")
D_meV = g.stiffness()
D_SI = g.stiffness_SI()
from mpmath import polylog                                                    # noqa: E402
T_b = 0.5
kTb = K_B * T_b / MEV
bloch = g.cell_volume * (kTb / (4 * math.pi * D_meV)) ** 1.5 * float(polylog(1.5, math.exp(-g.Bz / kTb))) / 10.0
r.close("1 - M(0.5 K)/M(0) / Bloch T^3/2 law", (1 - mb.magnetization(T_b)) / bloch, 1.0, 2e-2,
        source="V_c (k_B T / 4 pi D)^3/2 Li_3/2(e^-Delta/T) / 10")
par = YMB.YIGMultiband(garnet=g, bands="parabolic", L_b=tr["film"], alpha=tr["alpha"], X_dis=tr["X_dis"],
                       n_face=6, n_log=48, n_lin=8)
yref = YIGMagnons(b=0.0, alpha_mr=tr["alpha"], X_dis=tr["X_dis"], L_b=tr["film"], n_k=600)
r.close("parabolic branch in the zone / experiments.yig_magnons: sigma_N (30 K)", par.coefficients(30.0)["sigma_s"]
        / yref.coefficients(30.0).sigma_N, 1.0, 1e-4, source="same channels, independent code (tutorial 68)")
pc = YMB.pumping_correlator(g, 300.0, N=4, classical=True)
r.close("pumping correlator, classical occupations / (2 k_B T / hbar S)(sum sigma / N_c)", pc["total"]
        / pc["classical_closed_form"], 1.0, 1e-10, source="completeness sum_b c_b |t_ib|^2 = sigma_i")
stamp("closed forms")

# ====================================================================== 2. against measurements
print("\nLSWT model against measurements")
kH = 2 * math.pi / g.a
E_H = np.sort(g.energies(kH * np.array([0.0, 0.0, 1.0])))
top = float(np.max(g.energies(g.bz_mesh(pick(8, 4)))))
beta_G = float(np.min(E_G[s_G > 0]))
alpha_opt_G = float(np.min(E_G[1:][s_G[1:] < 0]))
frac = g.parabolic_range()
Ms0 = 10 * HBAR * 1.76085963e11 / (g.cell_volume * 1e-30)                    # A/m: net spin 10 per cell
mu0Ms_293 = 4e-7 * math.pi * Ms0 * float(mb.magnetization(293.0))
r.true("stiffness D within 10 % of CPBDW Table II (8.458e-40 J m^2)", abs(D_SI / ref["D"] - 1) < 0.1,
       f"{D_SI:.4g} J m^2 ({D_meV:.1f} meV A^2)", source=CPBDW)
r.true("lowest optical mode at Gamma: opposite chirality, 28-36 meV", 28 < beta_G < 36 and alpha_opt_G > beta_G,
       f"beta {beta_G:.1f} meV, next alpha {alpha_opt_G:.1f} meV",
       source=PRINCEP + ": ~30 meV; Plant (83 K): ~8 THz = 33 meV")
r.true("top of the spectrum 90-110 meV", 90 < top < 110, f"{top:.1f} meV", source=PRINCEP + ": nearly 100 meV")
r.true("LSWT M(293 K) x mu0 M(0) within 10 % of mu0 Ms(RT) = 0.18 T", abs(mu0Ms_293 / ref["mu0Ms_RT"] - 1) < 0.1,
       f"{mu0Ms_293:.4g} T (mu0 M(0) = {4e-7 * math.pi * Ms0:.4g} T)", source="room-temperature YIG")
saga = YG.YIGGarnet(J=YG.SAGA_1993, B=mc["B"], mu0Ms=mc["mu0Ms"])
Es, ss = saga.gamma_energies()
rows = [("stiffness D (1e-40 J m^2)", f"{D_SI * 1e40:.3f}", f"{saga.stiffness_SI() * 1e40:.3f}", "8.458 (CPBDW)"),
        ("lowest beta (opposite chirality) at Gamma (meV)", f"{beta_G:.1f}", f"{float(np.min(Es[ss > 0])):.1f}",
         "~30 (Princep), 33 (Plant, 83 K)"),
        ("lowest optical alpha at Gamma (meV)", f"{alpha_opt_G:.1f}", f"{float(np.min(Es[1:][ss[1:] < 0])):.1f}", "-"),
        ("acoustic branch at H (meV)", f"{E_H[0]:.1f}", f"{float(np.sort(saga.energies(kH * np.array([0, 0, 1.0])))[0]):.1f}", "-"),
        ("top of the spectrum (meV)", f"{top:.1f}", f"{float(np.max(saga.energies(saga.bz_mesh(pick(8, 4))))):.1f}",
         "~100 (Princep)"),
        ("parabolic (5 %) range along Gamma-H", f"{frac:.3f}", f"{saga.parabolic_range():.3f}", "0.148 (Princep)"),
        ("M(293 K)/M(0), LSWT", f"{float(mb.magnetization(293.0)):.3f}",
         f"{float(saga.magnetization(293.0, N=pick(12, 6))):.3f}", f"{ref['mu0Ms_RT']:.2f} T / {4e-7 * math.pi * Ms0:.3f} T")]
print(f"  {'quantity':48s} {'Princep 2017':>14s} {'Saga 1993':>12s}   measured")
for a, b, c, d in rows:
    print(f"  {a:48s} {b:>14s} {c:>12s}   {d}")
stamp("measurements")

# ====================================================================== 3. chirality, populations, transport
Ts = np.asarray(tr["temperatures"], float)
co = [mb.coefficients(T) for T in Ts]
ac = YMB.YIGMultiband(garnet=g, bands="acoustic", L_b=tr["film"], alpha=tr["alpha"], X_dis=tr["X_dis"],
                      n_face=qd["n_face"], n_log=qd["n_log"], n_lin=qd["n_lin"])
ac._cache["st"] = dict(st, E=st["E"][:, [g.acoustic]], v=st["v"][:, [g.acoustic]], s=st["s"][:, [g.acoustic]],
                       kE=st["kE"][:, [g.acoustic]])
pb = YMB.YIGMultiband(garnet=g, bands="parabolic", L_b=tr["film"], alpha=tr["alpha"], X_dis=tr["X_dis"],
                      n_face=qd["n_face"], n_log=qd["n_log"], n_lin=qd["n_lin"])
co_ac = [ac.coefficients(T) for T in Ts]
co_pb = [pb.coefficients(T) for T in Ts]
stamp("transport")
sig = np.array([c["sigma_m"] for c in co])
sig_ac = np.array([c["sigma_m"] for c in co_ac])
sig_pb = np.array([c["sigma_m"] for c in co_pb])
zs = np.array([c["zeta_s"] for c in co])
za = np.array([c["zeta_alpha"] for c in co])
nratio = np.array([c["n_beta"] / c["n_alpha"] for c in co])
i5, i293 = int(np.argmin(np.abs(Ts - 5.0))), int(np.argmin(np.abs(Ts - 293.0)))
c293 = co[i293]
red_zeta = 1 - zs[i293] / za[i293]
gain_sig = c293["sigma_s"] / c293["sigma_alpha"] - 1
Tp = np.asarray(cfg["pumping"]["temperatures"], float)
pump = [YMB.pumping_correlator(g, T, N=cfg["pumping"]["N"]) for T in Tp]
red_pump = np.array([-p["beta"] / p["alpha"] for p in pump])
i300 = int(np.argmin(np.abs(Tp - 300.0)))
print(f"\nChirality at 293 K: n_beta / n_alpha = {nratio[i293]:.3g}; sigma_s / sigma_alpha = 1 + {gain_sig:.3g} "
      f"(beta adds); zeta_s / zeta_alpha = 1 - {red_zeta:.3g} (beta subtracts); pumping S / S_alpha at 300 K = "
      f"1 - {red_pump[i300]:.3g}")
r.true("beta branches carry S^z = +1 and are thermally populated at 293 K (n_beta / n_alpha > 5 %)",
       nratio[i293] > 0.05, f"{nratio[i293]:.3g}", source="Barker and Bauer 2016: optical mode occupied at RT")
r.true("they lower the spin Seebeck coefficient at 293 K by 10-40 %", 0.1 < red_zeta < 0.4, f"{red_zeta:.3g}",
       source="zeta_s = zeta_alpha - zeta_beta")
r.true("and Barker-Bauer's interface pumping at 300 K by 10-40 %", 0.1 < red_pump[i300] < 0.4,
       f"{red_pump[i300]:.3g}", source="Barker and Bauer 2016, Eq. (6)")
r.true("the pumping reduction grows with T", bool(np.all(np.diff(red_pump) > 0)),
       " / ".join(f"{x:.2f}" for x in red_pump), source="Barker and Bauer 2016: optical modes matter above 300 K")
r.true("beta branches add to sigma_m (spin-accumulation drive), < 10 % at 293 K", 0 < gain_sig < 0.1,
       f"{gain_sig:.3g}", source="sigma_s = sigma_alpha + sigma_beta")
ratio = sig[i5] / sig[i293]
r.true("20-band sigma_m(293 K) stays within 20 % of the parabolic band (boundary limited)",
       abs(sig[i293] / sig_pb[i293] - 1) < 0.2, f"{sig[i293]:.3g} vs {sig_pb[i293]:.3g} S/m", source=CSVW + ": 5.1e5")
r.true("sigma_m(5 K) / sigma_m(293 K) < 0.05 (measured 0.14)", ratio < 0.05, f"{ratio:.3g}", source=CSVW)
ls = {}
for name, chan in (("spin", c293["channel"]), ("alpha only", mb.one_band_channel(293.0, "alpha"))):
    ls[name] = abs(SS.lsse_1d(tr["film"], chan.channel(), NL.PtContact())["sigma_sse"])
print(f"LSSE of the 210 nm film at 293 K (lsse_1d): spin-weighted / alpha-only = {ls['spin'] / ls['alpha only']:.3g}")
stamp("chirality")

# ====================================================================== 4. four-magnon scattering on the true bands
fm = cfg["four_magnon"]
bands = tuple(fm["bands"])
kT_of = lambda T: math.sqrt(K_B * T / D_SI) * 1e-10                          # 1/A
xdir = np.array([1.0, 0.0, 0.0])


def summarize(res):
    keys = [kk for kk in res if kk != "total"]
    U = sum(res[kk] for kk in keys if kk[1] == "U")
    inter = sum(res[kk] for kk in keys if kk[2] == "inter")
    both = sum(res[kk] for kk in keys if kk[1] == "U" or kk[2] == "inter")        # each process once
    return dict(total=res["total"], U=U, inter=inter, res=both)


def v_ac(k):
    return float(np.linalg.norm(g.bands(k)[1][g.acoustic])) * MEV * 1e-10 / HBAR


fmr = {}
for T in fm["temperatures"]:
    for f in fm["f"]:
        k = f * kT_of(T) * xdir
        fmr[(T, f)] = summarize(YMB.four_magnon_rate(g, k, g.acoustic, T, bands=bands, n_q=fm["n_q"],
                                                     n_kp=fm["n_kp"]))
        fmr[(T, f)].update(E=float(g.energies(k)[g.acoustic]) * MEV, boundary=v_ac(k) / tr["film"])
TL = fm["T_low"]
kl = kT_of(TL)
low = summarize(YMB.four_magnon_rate(g, kl * xdir, g.acoustic, TL, bands=bands, n_q=fm["n_q"], n_kp=fm["n_kp"],
                                     q_patch=Box.cube(np.zeros(3), fm["patch"] * kl, fm["n_q"]),
                                     kp_patch=Box.cube(np.zeros(3), fm["patch"] * kl, fm["n_kp"])))
low.update(boundary=v_ac(kl * xdir) / tr["film"])
stamp("four-magnon")
T0 = fm["temperatures"][0]
hot = fmr[(T0, 1.0)]
print(f"\nFour-magnon (2-2) rates of the acoustic magnon at k_T along (1,0,0), bands {bands}, mesh "
      f"({fm['n_q']}, {fm['n_kp']}):")
for (T, f), x in sorted(fmr.items()):
    print(f"  T = {T:5g} K, k = {f:g} k_T: total {x['total']:.3g}, umklapp {x['U']:.3g}, interbranch {x['inter']:.3g}, "
          f"boundary |v|/L_b {x['boundary']:.3g} 1/s")
print(f"  T = {TL:5g} K, k = 1 k_T (patches): total {low['total']:.3g}, umklapp {low['U']:.3g}, interbranch "
      f"{low['inter']:.3g}, boundary {low['boundary']:.3g} 1/s")
r.true(f"umklapp + interbranch rate at k_T ({T0:g} K) above the true boundary rate |v(k_T)| / L_b",
       hot["res"] > hot["boundary"],
       f"{hot['res']:.3g} vs {hot['boundary']:.3g} 1/s", source="Casimir |v| / 210 nm")
r.true(f"umklapp + interbranch rate at k_T ({TL:g} K) < 1e-3 x boundary", low["res"] < 1e-3 * low["boundary"],
       f"{low['res']:.3g} vs {low['boundary']:.3g} 1/s", source="exponentially rare zone-boundary magnons")

# momentum-relaxing four-magnon rate in the transport (upper estimate: umklapp + all interbranch processes)
TT = sorted({T for T, _ in fmr})


def gamma_res(E, T):
    """Umklapp + interbranch rate of a state of energy E at the nearest computed T: log-log interpolation between the
    computed energies, flat above them, and below the lowest one a power law E^p with the slope p of the two lowest
    points (p = 2 with a single point: the umklapp and interbranch phase space closes at small k).  0 below the
    lowest computed temperature."""
    if T < min(TT) - 1e-9:
        return np.zeros_like(E)
    Tn = min(TT, key=lambda x: abs(x - T))
    pts = sorted((x["E"], max(x["res"], 1e-30)) for (Tk, f), x in fmr.items() if Tk == Tn)
    e, gm = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    p = (gm[1] - gm[0]) / (e[1] - e[0]) if len(e) > 1 else 2.0
    x = np.log(np.maximum(E, 1e-300))
    return np.exp(np.where(x < e[0], gm[0] + p * (x - e[0]), np.interp(x, e, gm)))


mbU = YMB.YIGMultiband(garnet=g, L_b=tr["film"], alpha=tr["alpha"], X_dis=tr["X_dis"], n_face=qd["n_face"],
                       n_log=qd["n_log"], n_lin=qd["n_lin"], umklapp=gamma_res)
mbU._cache["st"] = st
sigU = {T: mbU.coefficients(T)["sigma_m"] for T in TT}
print("sigma_m with the umklapp + interbranch rate added (Matthiessen): " + ", ".join(
    f"{T:g} K {sigU[T]:.3g} S/m (without {sig[int(np.argmin(np.abs(Ts - T)))]:.3g})" for T in TT))
if 293.0 in sigU:
    r.true("with umklapp and interbranch collisions sigma_m(293 K) drops, but stays > 10 x the extracted 5.1e5 S/m",
           sig[i293] > sigU[293.0] > 10 * 5.1e5, f"{sigU[293.0]:.3g} S/m", source=CSVW)
    r.true("and sigma_m(5 K) / sigma_m(293 K) rises, but stays below the measured 0.14",
           ratio < sig[i5] / sigU[293.0] < 0.14, f"{sig[i5] / sigU[293.0]:.3g}", source=CSVW)

print("\nComparison with the data (printed, not checked)")
cmp = [("sigma_m(293 K) (S/m), 20 bands", f"{sig[i293]:.3g}", "5.1e5 +- 0.2e5"),
       ("sigma_m(293 K) (S/m), acoustic branch only", f"{sig_ac[i293]:.3g}", ""),
       ("sigma_m(293 K) (S/m), parabolic band", f"{sig_pb[i293]:.3g}", ""),
       ("sigma_m(5 K)/sigma_m(293 K), 20 bands", f"{ratio:.3g}", "0.14 +- 0.08"),
       ("lambda_m(293 K) (um), Gilbert alpha on every branch", f"{c293['lambda_m'] * 1e6:.3g}", "9.6 +- 0.9")]
for a, b, c in cmp:
    print(f"  {a:52s} {b:>12s}   measured {c}")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
P = {"N": kH * np.array([0.5, 0.5, 0.0]), "G": np.zeros(3), "H": kH * np.array([0.0, 0.0, 1.0]),
     "P": kH * np.array([0.5, 0.5, 0.5])}
path = ["N", "G", "H", "P", "G"]
npt = pick(60, 6)
xs, Ek, Sk, ticks = [], [], [], [0.0]
x0 = 0.0
for a_, b_ in zip(path[:-1], path[1:]):
    seg = np.linspace(0, 1, npt)[:, None] * (P[b_] - P[a_]) + P[a_]
    L = np.linalg.norm(P[b_] - P[a_])
    xs.append(x0 + np.linspace(0, L, npt))
    e_, t_ = g.modes(seg + 1e-6)
    Ek.append(e_)
    x0 += L
    ticks.append(x0)
xs, Ek = np.concatenate(xs), np.concatenate(Ek)
for b in range(g.n):
    col = COLOR["spin"] if b < g.n_plus else COLOR["heat"]
    ax[0, 0].plot(xs, Ek[:, b], color=col, lw=1.0 if b != g.acoustic else 1.8)
ax[0, 0].axhline(K_B * 293.0 / MEV, color=MUTED, ls="--", lw=1)
ax[0, 0].set_xticks(ticks, [{"G": r"$\Gamma$"}.get(p, p) for p in path])
ax[0, 0].set_ylabel("E (meV)")
ax[0, 0].set_title(r"(a) 20 branches: blue $S^z=-1$, orange $S^z=+1$; dashed $k_BT$ (293 K)", fontsize=9)
ax[0, 1].semilogy(Ts, np.maximum(nratio, 1e-6), "o-", color=COLOR["heat"], ms=3, label=r"$n_\beta / n_\alpha$")
ax[0, 1].set_ylim(1e-4, 1)
ax[0, 1].set_xlabel("T (K)")
ax[0, 1].set_ylabel(r"$n_\beta / n_\alpha$")
axm = ax[0, 1].twinx()
axm.plot(Ts, [mb.magnetization(T) for T in Ts], "-", color=COLOR["spin"], label="M(T)/M(0), LSWT")
axm.set_ylabel("M(T)/M(0)")
ax[0, 1].set_title("(b) opposite-chirality population and magnetization", fontsize=9)
ax[0, 1].legend(loc="upper left", fontsize=7)
axm.legend(loc="lower left", fontsize=7)
ax[1, 0].loglog(Ts, sig, "o-", color=COLOR["spin"], ms=3, label="20 bands (spin)")
ax[1, 0].loglog(Ts, sig_ac, "--", color=COLOR["spin"], label="acoustic branch")
ax[1, 0].loglog(Ts, sig_pb, ":", color=MUTED, label="parabolic band (tutorial 68)")
ax[1, 0].loglog(TT, [sigU[T] for T in TT], "s", color=COLOR["heat"], ms=6, label="+ umklapp + interbranch")
ax[1, 0].errorbar(ref["sigma_T"], ref["sigma"], yerr=ref["sigma_err"], fmt="D", color=INK, ms=5, label=CSVW)
ax[1, 0].set_xlabel("T (K)")
ax[1, 0].set_ylabel(r"$\sigma_m$ (S/m)")
ax[1, 0].legend(fontsize=7)
ax[1, 0].set_title("(c) magnon spin conductivity, 210 nm film", fontsize=9)
ax[1, 1].plot(Ts, zs / za, "o-", color=COLOR["heat"], ms=3, label=r"spin Seebeck $\zeta_s / \zeta_\alpha$")
ax[1, 1].plot(Tp, [p["total"] / p["alpha"] for p in pump], "s-", color=COLOR["spin"], ms=3,
              label=r"interface pumping $S / S_\alpha$")
ax[1, 1].set_xlabel("T (K)")
ax[1, 1].set_ylabel("with / without the beta branches")
ax[1, 1].legend(fontsize=7)
ax[1, 1].set_title("(d) what the opposite chirality removes", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_70_yig_multiband_magnons", out)
stamp("done")
r.finish()
