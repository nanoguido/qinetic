"""Tutorial 51, section 5: magnon spin-transfer torque through an insulating spacer and magnetization switching
(qinetic.experiments.magnon_torque), in the geometry of Wang et al., Science 366, 1125 (2019) (Bi2Se3 / NiO / NiFe).
Checks:
  1. the closed-form transmitted spin current = drift-diffusion of engines.accumulation (spin Hall layer | g_1 |
     magnon spacer | g_2 | free magnet);
  2. no spacer, transparent interfaces: the spin-orbit torque theta j_c (1 - sech(t/lambda_s)) of the source;
     thick spacer: decay length lambda_m;
  3. polarization: FM spacer passes p.m_1 only and the torque on m goes as sin angle(m_1, m); AFM spacer filters the
     transverse components with lambda_perp (Khymyn et al., PRB 93, 224421 (2016));
  4. switching: the linear instability of the LLG-Slonczewski macrospin = the in-plane critical current of Sun,
     PRB 62, 570 (2000) / Liu et al., PRL 106, 036601 (2011); macrospin runs below it, in the precession window
     above it, and beyond reversal; the perpendicular criterion of Lee et al., APL 102, 112410 (2013) against the
     saddle-node of the macrospin fixed point.
  5. field-like torque from Im g: in-plane threshold closed form alpha(B_K + B_d/2)/(1 - alpha beta) (or the saddle at |beta| B_J ~ B_K);
     beta = 0 reproduces section 4; perpendicular static threshold vs beta;
  6. NiO thickness (Wang et al. 2019): tunneling electron torque + magnon torque through a film whose Neel order
     follows finite-size scaling: minimum near the ordering thickness, rise, magnon decay; an inhomogeneous film
     (roughness, spread of T_N) averaged over its columns smooths the rise (inhomogeneous_thickness_series).
Materials numbers are inputs (typical values, not fits).  Writes docs/images/tutorial_51_magnon_torque.png and
tutorial_51_magnon_torque_thickness.png."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from checks import Report, save_figure, style, pick  # noqa: E402

from qinetic.experiments import magnon_torque as MT                 # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else None
r = Report("Tutorial 51 (5): magnon spin-transfer torque and switching")
nm = 1e-9
# inputs: Bi2Se3-like source (theta of order 1, sigma ~ 5.7e4 S/m), NiO spacer, NiFe(6 nm) free layer
src = MT.SpinHallSource(theta=1.0, sigma=5.7e4, lambda_s=2 * nm, thickness=8 * nm, name="Bi2Se3 (input)")
g1 = g2 = 5e13                                                       # S/m^2, electron-magnon interface conductances
sig_m = 1e5                                                          # S/m, NiO magnon spin conductivity (input)
jc = 1e10                                                            # A/m^2 (1e6 A/cm^2)
nife = dict(alpha=0.01, Ms=8.0e5, t_F=6 * nm, mu0HK=0.5e-3, mu0Meff=1.0)
spacer = lambda d, lam=10 * nm, **kw: MT.MagnonSpacer(d=d, sigma_m=sig_m, lambda_m=lam, g_1=g1, g_2=g2, **kw)

# ---------------------------------------------------------------- 1-2. transport
mu0, GN = src.accumulation(jc), src.conductance()
worst = max(abs(MT.transmitted_current(mu0, GN, spacer(d)) / MT.stack_check(src, spacer(d), jc) - 1)
            for d in (0.0, 5 * nm, 10 * nm, 25 * nm, 50 * nm))
r.true("closed-form J_d = drift-diffusion (solve_stack), d = 0-50 nm", worst < 1e-9, f"max rel. dev. {worst:.1e}")
sp_t = MT.MagnonSpacer(d=0.0, sigma_m=sig_m, lambda_m=10 * nm, g_1=1e22, g_2=1e22)
r.close("no spacer, transparent: J_d / theta j_c (1 - sech(t/lambda_s))",
        MT.transmitted_current(mu0, GN, sp_t) / src.direct_torque_current(jc), 1.0, rtol=1e-6,
        source="spin-orbit torque limit")
Jd = lambda d, lam=10 * nm: MT.transmitted_current(mu0, GN, spacer(d, lam))
r.close("thick spacer: decay length of J_d (nm)", 10 * nm / math.log(Jd(60 * nm) / Jd(70 * nm)) / nm, 10.0, rtol=1e-6,
        source="lambda_m (input 10 nm)")

# ---------------------------------------------------------------- 3. polarization
fm = spacer(10 * nm, kind="fm", axis=(0, 1, 0))
angles = np.linspace(0, np.pi, pick(37, 7))
J1 = MT.polarization_filter(mu0, GN, fm, (0, 1, 0))
tq = np.array([MT.magnon_torque(J1, (math.sin(a), math.cos(a), 0))["damping_like"] for a in angles])
r.close("FM spacer: |T(m)| / ((hbar/2e) J_d sin angle(m_1, m)), max deviation",
        1 + np.max(np.abs(tq - MT.HBAR / (2 * MT.E_CHARGE) * np.linalg.norm(J1) * np.sin(angles))) / tq.max(), 1.0,
        rtol=1e-12, source="Slonczewski 1996")
r.close("  source polarization at 60 deg from m_1: transmitted / aligned",
        np.linalg.norm(MT.polarization_filter(mu0, GN, fm, (math.sin(math.pi / 3), 0.5, 0))) / np.linalg.norm(J1), 0.5,
        rtol=1e-12, source="p . m_1")
afm = spacer(25 * nm, kind="afm", axis=(0, 0, 1), lambda_perp=3 * nm)
r.close("AFM spacer, p perpendicular to n: J_d / J_d(lambda_perp)",
        np.linalg.norm(MT.polarization_filter(mu0, GN, afm, (0, 1, 0))) / Jd(25 * nm, 3 * nm), 1.0, rtol=1e-12,
        source="Khymyn et al. 2016 (evanescent)")

# ---------------------------------------------------------------- 4. switching
kw_ip = dict(p=(0, 1, 0), alpha=nife["alpha"], BK=nife["mu0HK"], easy=(0, 1, 0), Bd=nife["mu0Meff"], normal=(0, 0, 1))
BJc = MT.linear_threshold(**kw_ip)
r.close("in-plane NiFe: linear instability B_J / alpha (B_K + B_d/2)", BJc,
        nife["alpha"] * (nife["mu0HK"] + nife["mu0Meff"] / 2), rtol=1e-6, source="Sun 2000; Liu et al. 2011")
m0 = np.array([0.03, -1.0, 0.0]); m0 /= np.linalg.norm(m0)
traj = {}
for f_ in (0.8, 1.2, 1.5):
    traj[f_] = MT.run_macrospin(m0, f_ * BJc, pick(200e-9, 50e-9), n_out=pick(800, 400), **kw_ip)
mp_end = {f_: traj[f_][1][-1, 1] for f_ in traj}
r.true("  macrospin: 0.8 j_c0 stays, 1.5 j_c0 reverses",
       mp_end[0.8] < -0.99 and mp_end[1.5] > 0.99, f"m.p = {mp_end[0.8]:+.3f}, {mp_end[1.5]:+.3f}")
prec = traj[1.2][1][-200:, 1]
r.true("  1.2 j_c0: large-angle precession, no reversal (Bazaliy et al. 2004)", prec.max() < 0 and prec.min() < -0.9
       and prec.max() - prec.min() > 0.2, f"m.p in [{prec.min():+.2f}, {prec.max():+.2f}]")
BK, Bx, a_p = 0.1, 0.01, 0.1
lee = BK / 2 - Bx / math.sqrt(2)
kw_st = dict(p=(0, 1, 0), BK=BK, easy=(0, 0, 1), Bd=0.0, normal=(0, 0, 1), Bext=(Bx, 0, 0))
ST = lambda *a, **k: MT.static_threshold(*a, n=pick(3001, 301), **k)      # continuation steps (3001: the default)
st = min(abs(ST((0, 0, 1), sg * 1.5 * lee, **kw_st)[0]) for sg in (1, -1))
r.close("perpendicular (B_K = 0.1 T, B_x = 10 mT): static threshold / Lee et al. formula", st / lee, 1.0, rtol=1e-2,
        source="Lee et al. 2013 (first order in B_x/B_K)")
r.close("  B_x = 0: static threshold / (B_K / 2)", ST((0, 0, 1), 0.75 * BK, **dict(kw_st, Bext=(0, 0, 0)))[0]
        / (BK / 2), 1.0, rtol=1e-3, source="exact")
kw_pp = dict(kw_st, alpha=a_p)
mz0 = np.array([0.0, 0.0, 1.0])
switch = lambda BJ: MT.run_macrospin(mz0 + [0.01, 0, 0], BJ, 40e-9, n_out=50, **kw_pp)[1][-1, 2] < 0
sgn = 1.0 if switch(1.5 * lee) else -1.0
lo, hi = 0.0, 1.5 * lee
for _ in range(pick(16, 4)):
    mid = 0.5 * (lo + hi)
    lo, hi = (lo, mid) if switch(sgn * mid) else (mid, hi)
print(f"perpendicular macrospin with alpha = {a_p}: dynamic switching threshold = {0.5 * (lo + hi) / lee:.3f} x Lee et al. "
      f"(precessional overshoot; the static saddle-node is {st / lee:.4f})")

# ---------------------------------------------------------------- 5. field-like torque (Im g)
betas = np.array([0.0, 0.1, -0.1, -0.5, -1.0])
worst_b = max(abs(MT.linear_threshold(beta=b, **kw_ip) / MT.inplane_threshold(nife["alpha"], nife["mu0HK"],
                                                                              nife["mu0Meff"], b) - 1) for b in betas)
r.true("in-plane NiFe with field-like beta: linear threshold = damping or saddle closed form",
       worst_b < 1e-6, f"max rel. dev. {worst_b:.1e}")
r.close("  beta = 0 reproduces the damping-like threshold", MT.linear_threshold(beta=0.0, **kw_ip), BJc, rtol=1e-12,
        source="section 4")
print("\nfield-like ratio beta = -Im g / Re g (|Im g/Re g| ~ 0.1 or less: Jia et al. 2011):")
print("  beta   in-plane B_J^c (mT)   perpendicular static / Lee formula")
bp = np.linspace(-1.0, 1.0, pick(21, 5))
perp_b = []
for b in bp:
    perp_b.append(min(abs(ST((0, 0, 1), sg * 2 * lee, beta=b, **kw_st)[0]) for sg in (1, -1)) / lee)
for b in betas:
    pb = min(abs(ST((0, 0, 1), sg * 2 * lee, beta=b, **kw_st)[0]) for sg in (1, -1)) / lee
    print(f"  {b:+.2f}  {MT.inplane_threshold(nife['alpha'], nife['mu0HK'], nife['mu0Meff'], b) * 1e3:10.4f}"
          f"            {pb:.4f}")
r.true("  perpendicular: |beta| = 1 lowers the static threshold (even in beta)",
       perp_b[0] < perp_b[len(bp) // 2] and perp_b[-1] < perp_b[len(bp) // 2]
       and abs(perp_b[0] - perp_b[-1]) < 1e-3 * perp_b[len(bp) // 2], f"{perp_b[len(bp) // 2]:.4f} -> {perp_b[-1]:.4f}")

# ---------------------------------------------------------------- 6. NiO thickness: Neel order of the film
# inputs: T = 300 K, T_N(bulk NiO) = 523 K, xi0 = 6 nm, nu = 0.7, beta_c = 0.35, sigma_m(bulk) = 1e6 S/m,
# lambda_m = 100 nm, tunneling decay of the electron torque ell = 2 nm
TW, TNb, xi0, ell = 300.0, 523.0, 6 * nm, 2 * nm
dw = np.linspace(1, 50, pick(197, 50)) * nm
ser = MT.thickness_series(dw, src, TW, 1e6, 100 * nm, TNb, xi0, g1, g2, ell, j_c=jc)
dc = xi0 * (1 - TW / TNb) ** (-0.7)
imin = int(np.argmin(ser["total"])); imax = imin + int(np.argmax(ser["total"][imin:]))
r.close("film: T_N(d_c) = T at d_c = xi0 (1 - T/T_N)^-nu", float(MT.neel_temperature_film(dc, TNb, xi0)), TW, rtol=1e-10,
        source="finite-size scaling")
r.true("torque vs NiO thickness: minimum, then a rise once the film orders, then the magnon decay",
       abs(dw[imin] - dc) < 1 * nm and dw[imax] > dw[imin] and ser["total"][-1] < ser["total"][imax],
       f"min {dw[imin] / nm:.1f} nm, max {dw[imax] / nm:.1f} nm", source="Wang et al. 2019: min ~10 nm, rise to 25 nm")
print(f"\nNiO thickness series (inputs above): minimum at {dw[imin] / nm:.1f} nm (d_c = {dc / nm:.1f} nm), maximum at "
      f"{dw[imax] / nm:.1f} nm, theta(25 nm)/theta(max) = {np.interp(25 * nm, dw, ser['total']) / ser['total'][imax]:.2f}, "
      f"theta(25 nm)/theta(1 nm) = {np.interp(25 * nm, dw, ser['total']) / ser['total'][0]:.2f}")
# inhomogeneous film (inputs: roughness sigma_d = 3 nm, grain-to-grain spread of T_N sigma_TN = 10 %): the area average
# of the local torque smooths the ordering onset (the two widths are inputs, not fits)
SD, STN = 3 * nm, 0.10
inh = {sd: MT.inhomogeneous_thickness_series(dw, src, TW, 1e6, 100 * nm, TNb, xi0, g1, g2, ell, sigma_d=sd,
                                             sigma_TN=(STN if sd > 0 else 0.0), j_c=jc) for sd in (0.0, 1.5 * nm, SD)}
r.close("inhomogeneous film with sigma_d = sigma_TN = 0 = homogeneous series (max rel. dev.)",
        float(np.max(np.abs(inh[0.0]["total"] / ser["total"] - 1))), 0.0, atol=1e-13, source="same closed form")
rw0, rw = MT.rise_width(dw / nm, ser["total"]), MT.rise_width(dw / nm, inh[SD]["total"])
r.true(f"roughness {SD / nm:.0f} nm + 10 % T_N spread: the rise (10-90 %) widens and the maximum moves to thicker NiO",
       rw["width"] > 3 * rw0["width"] and rw["d_max"] > rw0["d_max"] + 2,
       f"{rw0['d_lo']:.1f}-{rw0['d_hi']:.1f} nm -> {rw['d_lo']:.1f}-{rw['d_hi']:.1f} nm, max {rw0['d_max']:.1f} -> {rw['d_max']:.1f} nm",
       source="Wang et al. 2019: gradual rise from ~10 to 25 nm")
print("\nNiO thickness, homogeneous vs inhomogeneous film (rise = 10-90 % of the increase after the minimum):")
print("  sigma_d (nm)  sigma_TN   minimum (nm)  rise (nm)        maximum (nm)")
for sd, s_ in inh.items():
    q = MT.rise_width(dw / nm, s_["total"])
    print(f"  {sd / nm:10.1f}  {s_['sigma_TN']:7.2f}   {q['d_min']:10.1f}   {q['d_lo']:5.1f}-{q['d_hi']:5.1f}      {q['d_max']:6.1f}")

# ---------------------------------------------------------------- magnon torque efficiency and J_c vs NiO thickness
ds = np.linspace(0, 40, pick(81, 21)) * nm
lams = (5 * nm, 10 * nm, 20 * nm)
th = {lam: np.array([MT.torque_efficiency(src, spacer(d, lam), jc) for d in ds]) for lam in lams}
th0 = MT.torque_efficiency(src, spacer(0.0), jc)
jc0 = lambda theta: MT.critical_current_inplane(nife["alpha"], nife["Ms"], nife["t_F"], nife["mu0HK"],
                                                nife["mu0Meff"], theta)
def lam_half(sm):
    """lambda_m for which the torque through 25 nm is half the no-spacer one (None if even lambda_m -> inf, the
    conserved channel J = mu_0 / (1/G_1 + d/sigma_m + 1/G_2), stays below 1/2)."""
    sp_ = lambda lam: MT.MagnonSpacer(d=25 * nm, sigma_m=sm, lambda_m=lam, g_1=g1, g_2=g2)
    if MT.torque_efficiency(src, sp_(1e3), jc) / th0 < 0.5:
        return None
    lo, hi = 0.1 * nm, 1e3
    for _ in range(pick(200, 40)):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if MT.torque_efficiency(src, sp_(mid), jc) / th0 < 0.5 else (lo, mid)
    return math.sqrt(lo * hi)


print(f"\nsource: mu_0 = {mu0 * 1e3:.3f} mV, G_N = {GN:.3e} S/m^2 at j_c = 1e6 A/cm^2; theta_eff without spacer "
      f"{th0:.3f} (direct contact {src.direct_torque_current(jc) / jc:.3f})")
for lam in lams:
    i25 = np.argmin(abs(ds - 25 * nm))
    print(f"  lambda_m = {lam / nm:4.0f} nm: theta_eff(25 nm NiO) = {th[lam][i25]:.4f} = {th[lam][i25] / th0:.3f} x no "
          f"spacer;  J_c0(NiFe 6 nm) = {jc0(th[lam][i25]) * 1e-4:.2e} A/cm^2 (no spacer {jc0(th0) * 1e-4:.2e})")
for sm in (1e5, 1e6, 1e7):
    lh = lam_half(sm)
    print(f"  sigma_m = {sm:.0e} S/m: torque through 25 nm = 1/2 of no spacer (Wang et al.: comparable) needs lambda_m = "
          + (f"{lh / nm:.1f} nm" if lh else "(unreachable: spacer resistance d/sigma_m too large)"))

# ---------------------------------------------------------------- figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
a = ax[0]
for lam, ls in zip(lams, ("-", "--", ":")):
    a.plot(ds / nm, th[lam] / th0, ls, color=COLOR["spin"], label=rf"$\lambda_m$ = {lam / nm:.0f} nm")
dm = np.array([0, 10, 20, 30, 40]) * nm
a.plot(dm / nm, [MT.stack_check(src, spacer(d), jc) / MT.stack_check(src, spacer(0.0), jc) for d in dm], "o",
       color=MUTED, ms=4, label="drift-diffusion (10 nm)")
a.axvline(25, color=MUTED, lw=0.8, ls="--")
a.set_yscale("log"); a.set_xlabel("NiO thickness d (nm)"); a.set_ylabel(r"$\theta_{eff}(d)/\theta_{eff}(0)$")
a.set_title("magnon torque through the spacer", fontsize=9); a.legend(fontsize=7)
a = ax[1]
a.plot(np.rad2deg(angles), tq / tq.max(), color=COLOR["spin"], label="FM spacer, p = m$_1$")
a.plot(np.rad2deg(angles), np.sin(angles), color=MUTED, lw=2.5, alpha=0.5, label=r"sin $\angle(m_1, m)$")
a.set_xlabel(r"angle between $m_1$ and $m$ (deg)"); a.set_ylabel(r"$|T_{DL}|$ / max")
a.set_title("FM/FM: Slonczewski angular law", fontsize=9); a.legend(fontsize=7)
a = ax[2]
for f_, c in ((0.8, MUTED), (1.2, INK), (1.5, COLOR["spin"])):
    t, m = traj[f_]
    a.plot(t * 1e9, m[:, 1], color=c, lw=0.8, label=rf"$B_J$ = {f_} $B_J^c$")
a.set_xlabel("t (ns)"); a.set_ylabel(r"$m\cdot p$")
a.set_title("NiFe macrospin (in plane)", fontsize=9); a.legend(fontsize=7)
a = ax[3]
for lam, ls in zip(lams, ("-", "--", ":")):
    a.plot(ds / nm, jc0(th[lam]) * 1e-4, ls, color=COLOR["spin"], label=rf"$\lambda_m$ = {lam / nm:.0f} nm")
a.axvline(25, color=MUTED, lw=0.8, ls="--")
a.set_yscale("log"); a.set_xlabel("NiO thickness d (nm)"); a.set_ylabel(r"$J_{c0}$ (A/cm$^2$)")
a.set_title("macrospin critical current, NiFe 6 nm", fontsize=9); a.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_51_magnon_torque", out)

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
a = ax[0]
a.plot(dw / nm, ser["total"], color=COLOR["spin"], label="total")
a.plot(dw / nm, ser["electron"], "--", color=MUTED, label="electron (tunneling)")
a.plot(dw / nm, ser["magnon"], ":", color=COLOR["spin"], label="magnon")
a.plot(dw / nm, inh[SD]["total"], color=INK, lw=1.6,
       label=rf"total, rough film ($\sigma_d$ = {SD / nm:.0f} nm, $\sigma_{{T_N}}$ = {STN * 100:.0f} %)")
a.axvline(25, color=MUTED, lw=0.8, ls="--")
a2 = a.twinx(); a2.plot(dw / nm, ser["T_N"], color=INK, lw=0.8, alpha=0.6); a2.axhline(TW, color=INK, lw=0.5, ls=":")
a2.set_ylabel(r"$T_N(d)$ (K)")
a.set_xlabel("NiO thickness d (nm)"); a.set_ylabel(r"$\theta_{eff}$"); a.legend(fontsize=7)
a.set_title("torque vs NiO thickness (inputs, qualitative)", fontsize=9)
a = ax[1]
a.plot(bp, perp_b, color=COLOR["spin"], label="perpendicular, static")
a.plot(bp, [MT.inplane_threshold(nife["alpha"], nife["mu0HK"], nife["mu0Meff"], b) / BJc for b in bp], "--",
       color=INK, label="in-plane NiFe")
a.set_yscale("log"); a.set_xlabel(r"field-like ratio $\beta = -\mathrm{Im}\,g/\mathrm{Re}\,g$")
a.set_ylabel(r"threshold / ($\beta = 0$ value)"); a.legend(fontsize=7)
a.set_title("field-like torque and switching", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_51_magnon_torque_thickness", out)
r.finish()
