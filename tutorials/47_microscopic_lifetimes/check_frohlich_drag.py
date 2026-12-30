"""Tutorial 47, Frohlich and phonon-drag section (qinetic.engines.electron_phonon).  Checks:
  * polar-optical (Frohlich) scattering of a parabolic band: the 3D closed forms (absorption ~ n(omega_LO), emission
    ~ n + 1 above the threshold E = omega_LO; H. Frohlich, Adv. Phys. 3, 325 (1954); M. Lundstrom, Fundamentals of
    Carrier Transport (2000), Ch. 2) against an angular quadrature of the golden rule written here; the activated RTA
    mobility;  2D electrons through the engine (ElectronPhononChannel on energy shells): bulk LO phonons (elliptic-
    integral closed form; S. Das Sarma and B. A. Mason, Ann. Phys. 163, 78 (1985)) and the screened monolayer
    vertex (T. Sohier, M. Calandra and F. Mauri, PRB 94, 085415 (2016));  the full Boltzmann conductivity of a
    constant coupling against its energy integral and the activated law rho -> 12 pi m G e^(-omega/T) / mu;
  * phonon drag (PhononDrag2D: coupled electron-phonon Boltzmann equation with the phonons out of equilibrium):
    momentum conservation, Landau damping, Herring's thermopower (C. Herring, Phys. Rev. 96, 1163 (1954); 2D: D. G.
    Cantrell and P. N. Butcher, J. Phys. C 20, 1985 (1987)) and its T^3 law, zero drag for clamped phonons, Kelvin-
    Onsager Pi = T S, Mott diffusion thermopower, the Bloch-Gruneisen resistivity, rho -> 0 without momentum sinks.
Conventions: hbar = k_B = 1, charge q = +1 (electrons: S of the opposite sign), one spin, rho per unit 1/q^2.
Writes docs/images/tutorial_47_frohlich_drag.png."""
import os
import sys
import time

import numpy as np
from scipy.special import zeta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import electron_phonon as EP              # noqa: E402
from qinetic.engines import lifetimes as LT                    # noqa: E402
from qinetic.engines.statistics import bose, fermi             # noqa: E402

out = results_folder("tutorial_47")
t0 = time.time()
r = Report("Tutorial 47: Frohlich (polar LO) scattering and phonon drag")
SRC_F, SRC_H = "Frohlich 1954 / Lundstrom", "Herring 1954, Cantrell-Butcher 1987"


def parabola(m, mu):
    H = lambda k: (np.sum(np.atleast_2d(k) ** 2, axis=1) / (2 * m) - mu)[:, None, None].astype(complex)
    dH = lambda k, a: (np.atleast_2d(k)[:, a] / m)[:, None, None].astype(complex)
    return H, dH


# ------------------------------------------------------------------ 1. 3D bulk: closed forms vs golden rule
W3, M3, T3 = 0.1, 0.3, 0.04
bulk = EP.FrohlichBulk(W3, eps_inf=2.0, eps_0=5.0)
A3 = bulk.alpha(M3)


def golden_rule_3d(E, absorb, n_u=pick(4001, 401)):
    """2 pi occ int d^3k'/(2 pi)^3 (2 pi e2_p omega / |k - k'|^2) delta(E' - E -+ omega) [1, 1 - k.k'/k^2]."""
    k = np.sqrt(2 * M3 * E)
    kp2 = k ** 2 + (2 if absorb else -2) * M3 * W3
    if kp2 <= 0:
        return 0.0, 0.0
    kp = np.sqrt(kp2)
    u, wu = np.polynomial.legendre.leggauss(n_u)
    g2 = 2 * np.pi * bulk.e2p * W3 / (k ** 2 + kp ** 2 - 2 * k * kp * u)
    occ = bose(W3, T3) + (0 if absorb else 1)
    pref = 2 * np.pi * occ * M3 * kp / (2 * np.pi) ** 3 * 2 * np.pi
    return pref * np.sum(wu * g2), pref * np.sum(wu * g2 * (1 - kp * u / k))


ys = np.geomspace(0.02, 6, pick(60, 8))
cf = bulk.rates(ys * W3, T3, M3)
for y in (0.5, 2.0):
    c = bulk.rates(y * W3, T3, M3)
    ga, ma = golden_rule_3d(y * W3, True)
    ge, me = golden_rule_3d(y * W3, False)
    r.close(f"3D: 1/tau_abs(E = {y:g} omega_LO) / alpha omega", c["abs"][0] / (A3 * W3), ga / (A3 * W3), 1e-9,
            source="golden-rule quadrature")
    r.close(f"3D: 1/tau_m (E = {y:g} omega_LO) / alpha omega", c["momentum"][0] / (A3 * W3), (ma + me) / (A3 * W3),
            1e-9, source="golden-rule quadrature")
    if y > 1:
        r.close(f"3D: 1/tau_em(E = {y:g} omega_LO) / alpha omega", c["em"][0] / (A3 * W3), ge / (A3 * W3), 1e-9,
                source="golden-rule quadrature")
r.true("3D: no emission below E = omega_LO", np.all(cf["em"][ys < 1] == 0) and np.all(cf["em"][ys > 1] > 0),
       "threshold at E = omega_LO", source=SRC_F)
mu_r = [EP.polar_optical_mobility_3d(W3 / x, W3, A3, M3) for x in (400, 200)]
r.close("3D RTA mobility: (mu/mu_low - 1) / (T/omega), T = omega/400", (mu_r[0][0] / mu_r[0][1] - 1) * 400, 0.75,
        0.03, source="1/tau_m = (2/3) alpha omega n (1 - 3E/10 omega)")

# ------------------------------------------------------------------ 2. 2D electrons through the engine
m2, w2, T2, nphi = 0.5, 0.1, 0.05, pick(192, 32)
NSH, NML, NML_IN = pick((24, 20, 14), (10, 8, 4))     # shells: quantum well, monolayer, monolayer compared
h2 = w2 / 4
eb = (np.arange(NSH) + 0.5) * h2                                     # band energies of the shells


def stack(mu, n):
    H, dH = parabola(m2, mu)
    return EP.shell_stack(H, eb[:n] - mu, 0, n_phi=nphi, dH=dH, k_max=3.0)


qw = EP.FrohlichQuantumWell(w2, eps_inf=1.0, eps_0=2.0)
qw_eng, qw_ref = {}, {}
for mu in (-0.5, 0.25):
    st = stack(mu, NSH)
    rate = EP.ElectronPhononChannel(qw, T2, mode="inelastic").rates(st).reshape(NSH, nphi)[:, 0]
    ref = EP.polar_optical_rates_qw(eb, w2, qw.alpha(m2), m2, T2, mu=mu)
    inside = np.arange(NSH) + 4 < NSH
    dev = np.max(np.abs(rate[inside] / ref["total"][inside] - 1))
    r.close(f"quantum well (mu = {mu:g}): max |engine / closed form - 1|", dev, 0.0, atol=1e-6,
            source="elliptic K, Das Sarma-Mason 1985")
    qw_eng[mu], qw_ref[mu] = rate, ref
r.close("quantum well, band bottom: 1/tau_abs / (pi alpha omega n)",
        EP.polar_optical_rates_qw(1e-12, w2, 0.7, m2, T2)["abs"][0] / (np.pi * 0.7 * w2 * bose(w2, T2)), 1.0, 1e-5)
ml = EP.FrohlichMonolayer(w2, Z=1.2, mass=3.0, cell_area=5.0, kappa=2.5, r_eff=4.0, sigma=1.5)
st = stack(0.3, NML)
rate = EP.ElectronPhononChannel(ml, 0.03, mode="inelastic").rates(st).reshape(NML, nphi)[:NML_IN, 0]
ref = EP.polar_optical_rates_2d(eb[:NML_IN], w2, ml.g2, m2, 0.03, mu=0.3)["total"]
r.close("screened monolayer (r_eff, sigma): max |engine / quadrature - 1|", np.max(np.abs(rate / ref - 1)), 0.0,
        atol=1e-7, source="Sohier et al. 2016 vertex")

# constant coupling (monolayer, r_eff = 0): activated resistivity
mC, muC, wC, GC = 0.5, 1.0, 0.1, 0.01
fr0 = EP.FrohlichMonolayer(wC, G0=GC)
HC, dHC = parabola(mC, muC)
xs = np.array(pick([3, 4, 5, 6, 8, 10, 12], [4, 10, 12]))         # omega_LO / T (4, 12 and the last two used below)
rho_eng = []
for x in xs:
    T = wC / x
    h = T / 4
    I = int(np.ceil((wC + 25 * T) / h))
    E = h * np.arange(-I, I + 1)
    stC = EP.shell_stack(HC, E, 0, n_phi=8, dH=dHC, k_max=3.0)
    life = LT.Lifetimes(stC, {"frohlich": EP.ElectronPhononChannel(fr0, T, mode="inelastic")}, T=T)
    rho_eng.append(1 / life.conductivity(T)[0, 0])
rho_eng = np.array(rho_eng)
xd = np.linspace(2.5, 13, pick(80, 8))
rho_int = np.array([1 / EP.frohlich_monolayer_conductivity(wC / x, muC, mC, wC, GC)[0] for x in xd])
rho_low = 12 * np.pi * mC * GC * np.exp(-xd) / muC
for x, rh in zip(xs, rho_eng):
    if x in (4, 12):
        r.close(f"constant coupling: rho(T = omega/{x}), full Boltzmann", rh,
                1 / EP.frohlich_monolayer_conductivity(wC / x, muC, mC, wC, GC)[0], 1e-7,
                source="energy integral, psi = v/Gamma")
r.close("rho(omega/12) / (12 pi m G e^(-omega/T) / mu)", rho_eng[-1] / (12 * np.pi * mC * GC * np.exp(-12) / muC),
        1.0, 1e-3, source="activated law")
r.close("Arrhenius slope d ln rho / d(omega/T)", np.log(rho_eng[-1] / rho_eng[-2]) / (xs[-1] - xs[-2]), -1.0, 2e-3,
        source="rho ~ exp(-omega_LO/T)")

# ------------------------------------------------------------------ 3. phonon drag
M, MU, C, RHO, DP = 0.5, 1.0, 0.02, 1.0, 0.05                       # k_F = 1, v_F = 2, T_BG = 0.04
KF = np.sqrt(2 * M * MU); VF = KF / M; TBG = 2 * C * KF; NE = M * MU / (2 * np.pi)
drag = lambda T, ge, gb: EP.PhononDrag2D(M, MU, C, T, gamma_e=ge, gamma_b=gb, D=DP, density=RHO)
GE_FAST, GB = 1e2, 1e-3
T0 = 0.05 * TBG
pd = drag(T0, 0.0, 0.0)
x = pd.drift()
r.close("|C . (k, q)| / |C| |(k, q)| (momentum conservation)",
        np.linalg.norm(pd.operator() @ x) / (np.linalg.norm(pd.operator()) * np.linalg.norm(x)), 0.0, atol=1e-12)
sel = pd.omega <= 15 * T0
dev = np.max(np.abs(pd.phonon_decay_rate()[sel] / EP.phonon_decay_rate_2d(pd.q[sel], T0, M, MU, C, DP, RHO) - 1))
r.close("Landau damping 1/tau_pe(q): max |engine / energy integral - 1|", dev, 0.0, atol=1e-6)
for gb in (0.0, 1e-5, 1e-3):
    p = drag(T0, GE_FAST, gb)
    r.close(f"S_drag (fast electrons, gamma_b = {gb:g}) / Herring", p.transport()["S_drag"] / p.herring(), 1.0, 1e-5,
            source=SRC_H)
S_sat = drag(T0, GE_FAST, 0.0).transport()["S_drag"]
r.close("S_drag (gamma_b = 0) / (C_ph / 2n), 2D Debye", S_sat / (6 * zeta(3) * T0 ** 2 / (2 * np.pi * C ** 2) / (2 * NE)),
        1.0, 1.5e-3, source="saturation")
S_l, S_low = EP.herring_drag_2d(0.0125 * TBG, M, MU, C, DP, RHO, 0.1)
r.close("Herring S at 0.0125 T_BG / pi^2 m D^2 T^3 / (30 n rho v_F c^3 gamma_b)", S_l / S_low, 1.0, 3e-3,
        source="2D T^3 law")
Sp = [drag(t * TBG, GE_FAST, 0.1).transport()["S_drag"] for t in (0.0125, 0.025)]
r.close("engine S_drag exponent (0.0125-0.025 T_BG)", np.log(Sp[1] / Sp[0]) / np.log(2), 3.0, 0.01)
Sc = [drag(T0, 1e-4, gb).transport()["S_drag"] * gb for gb in (1e1, 1e2)]
r.close("clamped phonons: gamma_b S_drag at gamma_b = 10 / at 100", Sc[0] / Sc[1], 1.0, 1e-3,
        source="S_drag ~ 1/gamma_b -> 0")
p = drag(T0, 1e-4, 1e-4)
tr, cl = p.transport(), p.transport(clamped=True)
r.close("Kelvin-Onsager: Pi_drag / (T S_drag), separate solves", p.peltier_drag() / (T0 * p.seebeck_drag()), 1.0, 1e-9)
r.equal("clamped=True: S_drag", float(cl["S_drag"]), 0.0)
r.close("Mott: S_diff (fast electrons) / (pi^2 T / 3 mu)", drag(T0, GE_FAST, GB).transport()["S_diff"] /
        (np.pi ** 2 * T0 / (3 * MU)), 1.0, 1e-5, source="constant tau, 2D")
pv = drag(T0, 0.0, 0.0)
rv = pv.variational_resistivity(clamped=True)
r.close("clamped rho_var / Bloch-Gruneisen (quasi-elastic)", rv / EP.bloch_gruneisen_2d(T0, KF, VF, DP, RHO, C,
                                                                                   n=pick(4001, 401))["rho"][0],
        1.0, 1e-2, source="Hwang-Das Sarma 2008; inelastic O(mc/k_F)")
rho_cl = pv.transport(clamped=True)["rho"]
pg = drag(T0, 1e-11, 1e-11)
r.close("no momentum sinks (gamma = 1e-11): rho / rho_clamped", pg.transport()["rho"] / rho_cl, 0.0, atol=1e-4,
        source="Peierls: rho -> 0")

# curves for the figure
Ts = np.geomspace(0.01, 0.3, pick(10, 4)) * TBG
S_fast, S_slow, S_her, S_diff = [], [], [], []
for T in Ts:
    pf = drag(T, GE_FAST, GB)
    tf = pf.transport()
    S_fast.append(tf["S_drag"]); S_her.append(pf.herring()); S_diff.append(tf["S_diff"])
    S_slow.append(drag(T, 1e-6, GB).transport()["S_drag"])
Td = np.geomspace(0.01, 0.3, pick(60, 8)) * TBG
S_t3 = np.pi ** 2 * M * DP ** 2 * Td ** 3 / (30 * NE * RHO * VF * C ** 3 * GB)
gbs = np.geomspace(1e-8, 1e-1, pick(15, 4))
gpe_T = M * DP ** 2 * (4 * T0 / C) / (2 * np.pi * RHO * VF)          # Landau damping at q = 4 T / c
S_gb, H_gb, R_gb, Rv_gb = [], [], [], []
rv_cl = drag(T0, 0.0, 1.0).variational_resistivity(clamped=True)
for gb in gbs:
    pf = drag(T0, GE_FAST, gb)
    S_gb.append(pf.transport()["S_drag"]); H_gb.append(pf.herring())
    pe = drag(T0, 0.0, gb)
    R_gb.append(pe.transport()["rho"] / rho_cl); Rv_gb.append(pe.variational_resistivity() / rv_cl)
S_gb, H_gb = np.array(S_gb) / S_sat, np.array(H_gb) / S_sat
r.true("drifting phonons lower rho (all gamma_b)", np.all(np.array(R_gb) <= 1 + 1e-10),
       f"rho/rho_clamped = {min(R_gb):.3g} .. {max(R_gb):.3g}", source="Bailyn 1958")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.2))
ax = axs[0]
ax.plot(ys, cf["abs"] / (A3 * W3), "-", color=MUTED, lw=1.1, label="3D closed form")
ax.plot(ys, cf["em"] / (A3 * W3), "-", color=MUTED, lw=1.1)
ys_pts = np.array([0.1, 0.3, 0.6, 0.9, 1.2, 2, 3, 5])
ax.plot(ys_pts, [golden_rule_3d(y * W3, True)[0] / (A3 * W3) for y in ys_pts], "o", color=COLOR["heat"], ms=3.5,
        mfc="none", label="3D golden rule (abs)")
ax.plot(ys_pts, [golden_rule_3d(y * W3, False)[0] / (A3 * W3) for y in ys_pts], "s", color=COLOR["heat"], ms=3.5,
        label="3D golden rule (em)")
aq = qw.alpha(m2)
ax.plot(eb / w2, qw_ref[-0.5]["total"] / (aq * w2), "--", color=MUTED, lw=1.1, label="2D well, closed form")
ok = np.arange(NSH) + 4 < NSH
ax.plot((eb / w2)[ok], qw_eng[-0.5][ok] / (aq * w2), "o", color=COLOR["spin"], ms=3, label="2D well, Qinetic")
ax.axvline(1, color=MUTED, lw=0.6, ls=":")
ax.set_xlabel(r"$E/\omega_{LO}$"); ax.set_ylabel(r"$1/\tau\ /\ \alpha\omega_{LO}$")
ax.set_title(r"(a) polar-optical rates, $k_BT = 0.4\,\omega_{LO}$", fontsize=9); ax.legend(fontsize=6)
ax = axs[1]
ax.semilogy(xd, rho_int, "-", color=MUTED, lw=1.1, label="energy integral")
ax.semilogy(xd, rho_low, "--", color=MUTED, lw=1, label=r"$12\pi mG\,e^{-\omega_{LO}/T}/\mu$")
ax.semilogy(xs, rho_eng, "o", color=COLOR["spin"], ms=4, label="Qinetic (full Boltzmann)")
ax.set_xlabel(r"$\omega_{LO}/k_BT$"); ax.set_ylabel(r"$\rho$")
ax.set_title("(b) activated resistivity, monolayer", fontsize=9); ax.legend(fontsize=7)
ax = axs[2]
ax.loglog(Ts / TBG, S_her, "-", color=MUTED, lw=1.1, label="Herring")
ax.loglog(Td / TBG, S_t3, "--", color=MUTED, lw=1, label=r"$T^3$ law")
ax.loglog(Ts / TBG, S_fast, "o", color=COLOR["heat"], ms=4, label=r"$S_{drag}$, fast electrons")
ax.loglog(Ts / TBG, S_slow, "s", color=COLOR["heat"], mfc="none", ms=4, label=r"$S_{drag}$, $\gamma_e = 10^{-6}$")
ax.loglog(Ts / TBG, S_diff, ":", color=COLOR["spin"], lw=1.3, label=r"$S_{diff}$ (Mott)")
ax.set_ylim(1e-6, None)
ax.set_xlabel(r"$T/T_{BG}$"); ax.set_ylabel(r"$S$ ($k_B/q$)")
ax.set_title(r"(c) thermopower, $\gamma_b = 10^{-3}$", fontsize=9); ax.legend(fontsize=6)
ax = axs[3]
ax.semilogx(gbs / gpe_T, H_gb, "-", color=MUTED, lw=1.1, label="Herring")
ax.semilogx(gbs / gpe_T, S_gb, "o", color=COLOR["heat"], ms=4, label=r"$S_{drag}/S_{sat}$")
ax.semilogx(gbs / gpe_T, Rv_gb, "--", color=MUTED, lw=1, label="variational (Bailyn)")
ax.semilogx(gbs / gpe_T, R_gb, "s", color=COLOR["spin"], ms=4, label=r"$\rho/\rho_{clamped}$")
ax.set_xlabel(r"$\gamma_b / \gamma_{pe}(q = 4T/c)$"); ax.set_ylim(-0.05, 1.05)
ax.set_title(r"(d) clamping the phonons, $T = 0.05\,T_{BG}$", fontsize=9); ax.legend(fontsize=6)
fig.tight_layout()
save_figure(fig, "tutorial_47_frohlich_drag", out)
print(f"S_sat = {S_sat:.4g}, S_diff(T0) = {np.pi ** 2 * T0 / 3:.4g}; rho/rho_clamped at gamma_b -> 0: {R_gb[0]:.3g}")
print(f"({time.time() - t0:.0f} s)")
r.finish()
