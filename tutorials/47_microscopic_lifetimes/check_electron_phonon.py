"""Tutorial 47, electron-phonon section (qinetic.engines.electron_phonon).  Checks:
  * a 2D metal (parabolic band) with a deformation potential D to 2D longitudinal acoustic phonons: the Bloch-Gruneisen
    resistivity rho(T) of the full linearized Boltzmann equation and the RTA rate, against the closed-form angular
    integral and its limits: rho ~ T^4 below T_BG = 2 c k_F (E. H. Hwang and S. Das Sarma, PRB 77, 115449 (2008);
    the 3D law of Bloch, Ziman and Grimvall is T^5), RTA ~ T^2 (small-angle scattering), rho = 2 pi lambda_tr T /
    (N_F <v_x^2>) above, with lambda_tr from Allen's alpha^2_tr F (P. B. Allen, PRB 17, 3725 (1978)) and
    lambda_tr = N_F D^2 / (rho c^2);
  * the inelastic operator (energy shells, Bose and Fermi factors): its energy integral is the quasi-elastic kernel
    (variational resistivity) and the full solution obeys the variational bound rho <= rho_var (Ziman, Electrons and
    Phonons (1960), Ch. 7);
  * a square-lattice metal with SSH bond-stretching coupling to its lattice phonons: T^4 at low T, Allen's high-T slope.
Conventions: hbar = k_B = 1, rho per unit 1/q^2, one spin.  Writes docs/images/tutorial_47_electron_phonon.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import electron_phonon as EP              # noqa: E402
from qinetic.engines import lifetimes as LT                    # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from qinetic.models.lattice import preset                      # noqa: E402
from qinetic.models.quadratic import build_quadratic           # noqa: E402

out = results_folder("tutorial_47")
t0 = time.time()
r = Report("Tutorial 47: electron-phonon scattering, Bloch-Gruneisen resistivity of a 2D metal")
SRC_BG, SRC_A = "Hwang & Das Sarma 2008", "Allen 1978"

# ------------------------------------------------------------------ 1. 2D metal + Debye continuum
MASS, EF, C_L, RHO, DPOT = 0.5, 1.0, 0.02, 1.0, 0.05            # k^2/2m - E_F; LA phonons c q; D div u
KF = np.sqrt(2 * MASS * EF); VF = KF / MASS; TBG = 2 * C_L * KF


def parabola(EF=EF):
    H = lambda k: (np.sum(np.atleast_2d(k) ** 2, axis=1) / (2 * MASS) - EF)[:, None, None].astype(complex)
    dH = lambda k, a: (np.atleast_2d(k)[:, a] / MASS)[:, None, None].astype(complex)
    return H, dH


H, dH = parabola()
st = LT.shell(H, 0.0, 0, n_phi=pick(2048, 256), dH=dH, k_max=3 * KF)
ph = EP.ContinuumPhonons(C_L, None, RHO)
ch = EP.ElectronPhononChannel(EP.DeformationPotential(ph, DPOT), TBG)
ch.spectral(st)

ts = np.geomspace(0.01, 30, pick(28, 5))
rho_full, rho_rta = [], []
for t in ts:
    life = LT.Lifetimes(st, {"electron-phonon": ch.at(t * TBG)})
    rho_full.append(1 / life.conductivity()[0, 0])
    rho_rta.append(1 / life.conductivity(full=False)[0, 0])
rho_full, rho_rta = np.array(rho_full), np.array(rho_rta)
ref = EP.bloch_gruneisen_2d(ts * TBG, KF, VF, DPOT, RHO, C_L)
NV2 = ref["N_F"] * VF ** 2 / 2                                     # sum m v_x^2
rho_qp_ref = ref["inv_tau_qp"] / NV2
for t in (0.02, 0.3, 1.0, 10.0):
    i = int(np.argmin(np.abs(ts - t)))
    r.close(f"rho(T = {ts[i]:.3g} T_BG), full Boltzmann", rho_full[i], ref["rho"][i], 1e-6, source="closed form")
    r.close(f"rho(T = {ts[i]:.3g} T_BG), RTA", rho_rta[i], rho_qp_ref[i], 1e-6, source="closed form")
slope = lambda y: np.log(y[1] / y[0]) / np.log(ts[1] / ts[0])
r.close("low-T exponent d ln rho / d ln T (full)", slope(rho_full[:2]), 4.0, 0.01, source=SRC_BG + ", 2D: T^4")
r.close("low-T exponent, RTA", slope(rho_rta[:2]), 2.0, 0.01, source="small-angle: T^2")
r.close("rho(0.01 T_BG) / Bloch-Gruneisen T^4 law", rho_full[0] / (ref["low_tr"][0] / NV2), 1.0, 5e-3,
        source="24 zeta(4) prefactor")
r.close("RTA / full at 0.01 T_BG (closed form)", rho_rta[0] / rho_full[0], rho_qp_ref[0] / ref["rho"][0], 1e-6)
el = EP.eliashberg(st, ch)
lam = ref["N_F"] * DPOT ** 2 / (RHO * C_L ** 2)
r.close("lambda_tr from alpha^2_tr F", el["lam_tr"][0], lam, 1e-8, source=SRC_A + ", N_F D^2/rho c^2")
r.close("rho(30 T_BG) / (2 pi lambda_tr T / N_F<v_x^2>)", rho_full[-1] / (2 * np.pi * lam * ts[-1] * TBG / NV2),
        1.0, 1e-3, source=SRC_A)
r.close("RTA / full at 30 T_BG (isotropic, high T)", rho_rta[-1] / rho_full[-1], 1.0, 1e-3)

# ------------------------------------------------------------------ 2. inelastic operator on energy shells
EF4 = 4.0
kF4 = np.sqrt(2 * MASS * EF4)
H4, dH4 = parabola(EF4)
fs4 = LT.shell(H4, 0.0, 0, n_phi=pick(64, 16), dH=dH4, k_max=3 * kF4)
inel = []
for t in (1.0, 3.0):
    T = t * 2 * C_L * kF4
    stk = EP.shell_stack(H4, np.linspace(-8 * T, 8 * T, pick(65, 17)), 0, n_phi=pick(64, 16), dH=dH4, k_max=3 * kF4)
    chi = EP.ElectronPhononChannel(EP.DeformationPotential(ph, DPOT), T, mode="inelastic")
    life = EP.ThermalLifetimes(stk, {"electron-phonon": chi}, T)
    rv, rf = EP.variational_resistivity(life, T), 1 / life.conductivity(T)[0, 0]
    rq = 1 / LT.Lifetimes(fs4, {"ep": EP.ElectronPhononChannel(EP.DeformationPotential(ph, DPOT), T)}).conductivity()[0, 0]
    r.close(f"inelastic rho_var / quasi-elastic rho, T = {t:g} T_BG", rv / rq, 1.0, 1e-2,
            source="energy integral, dE = T/4")
    r.true(f"inelastic full <= variational, T = {t:g} T_BG", rf <= rv * (1 + 1e-10), f"{rf / rv:.4f}",
           source="Ziman Ch. 7")
    inel.append((t, rf / rq, rv / rq))

# ------------------------------------------------------------------ 3. square-lattice metal, SSH coupling
lat = preset("square")
elm = build_quadratic(lat, hoppings=[(0, 0, 1, 0, -1.0), (0, 0, 0, 1, -1.0)], statistics="fermi", mu=-3.6)
phm = C.model_from_config({"model": {"hamiltonian": "phonons"}, "lattice": {"type": "square"},
                           "phonons": {"masses": [2500.0], "directions": "xy"},
                           "force": [{"shell": 1, "longitudinal": 1.0, "transverse": 0.5}]})
sq = LT.model_shell(elm, 0.0, 0, n_phi=pick(768, 96), k_max=1.5)
chs = EP.ElectronPhononChannel(EP.BondStretching(elm, EP.LatticePhonons(phm), beta=2.0), 1e-3)
chs.spectral(sq)
Tl = np.geomspace(2.5e-4, 0.5, pick(22, 5))
rho_sq = np.array([1 / LT.Lifetimes(sq, {"ep": chs.at(T)}).conductivity()[0, 0] for T in Tl])
els = EP.eliashberg(sq, chs)
sl = np.log(rho_sq[2] / rho_sq[1]) / np.log(Tl[2] / Tl[1])
r.close("square lattice, low-T exponent", sl, 4.0, 0.03, source=SRC_BG)
life = LT.Lifetimes(sq, {"ep": chs.at(2.0)})
allen = 2 * np.pi * els["lam_tr"][0] * 2.0 / float(sq.m @ sq.v[:, 0] ** 2)
r.close("square lattice, rho_var(T >> Theta) / Allen", EP.variational_resistivity(life) / allen, 1.0, 1e-4,
        source=SRC_A)
r.true("square lattice, full <= variational", 1 / life.conductivity()[0, 0] <= EP.variational_resistivity(life),
       f"{1 / life.conductivity()[0, 0] / EP.variational_resistivity(life):.4f}")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
ax = axs[0]
s0 = ref["rho"][np.argmin(np.abs(ts - 1))]
ax.loglog(ts, ref["rho"] / s0, "-", color=MUTED, lw=1.1, label="closed form")
ax.loglog(ts, rho_qp_ref / s0, "--", color=MUTED, lw=1.1)
ax.loglog(ts, rho_full / s0, "o", color=COLOR["spin"], ms=3.5, label="full Boltzmann")
ax.loglog(ts, rho_rta / s0, "s", color=INK, mfc="none", ms=3.5, label="RTA")
ax.loglog(ts[:8], ref["low_tr"][:8] / NV2 / s0, ":", color=MUTED, lw=1)
ax.loglog(ts[-10:], 2 * np.pi * lam * ts[-10:] * TBG / NV2 / s0, ":", color=MUTED, lw=1)
ax.text(0.03, 2e-6, r"$T^4$", fontsize=8); ax.text(0.03, 2e-2, r"$T^2$", fontsize=8)
ax.text(3, 30, r"$2\pi\lambda_{tr}T$", fontsize=8)
ax.set_xlabel(r"$T/T_{BG}$"); ax.set_ylabel(r"$\rho/\rho(T_{BG})$")
ax.set_title("(a) 2D metal, deformation potential", fontsize=9); ax.legend(fontsize=7)
ax = axs[1]
NW = pick(300, 60)
w = (np.arange(NW) + 0.5) * (2.2 * C_L * KF / NW)
a2 = EP.eliashberg(st, ch, omega=w)
ax.plot(w / (C_L * KF), a2["a2F"], "-", color=COLOR["heat"], label=r"$\alpha^2F$")
ax.plot(w / (C_L * KF), a2["a2F_tr"], "-", color=COLOR["spin"], label=r"$\alpha^2_{tr}F$")
ax.set_xlabel(r"$\omega/(c k_F)$"); ax.set_title(r"(b) Eliashberg functions, $\lambda_{tr}$ = %.3f" % lam, fontsize=9)
ax.legend(fontsize=7)
ax = axs[2]
ax.loglog(Tl, rho_sq / rho_sq[-1], "o-", color=COLOR["spin"], ms=3, lw=1, label="SSH, square lattice")
ax.loglog(Tl[:6], rho_sq[1] / rho_sq[-1] * (Tl[:6] / Tl[1]) ** 4, ":", color=MUTED, label=r"$T^4$")
ax.loglog(Tl[-8:], rho_sq[-1] / rho_sq[-1] * Tl[-8:] / Tl[-1], "--", color=MUTED, label=r"$T$")
ax.set_xlabel(r"$k_BT/t$"); ax.set_ylabel(r"$\rho/\rho(T_{max})$")
ax.set_title("(c) lattice metal + lattice phonons", fontsize=9); ax.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_47_electron_phonon", out)
print(f"inelastic/quasi-elastic (T/T_BG, full, variational): {inel}")
print(f"({time.time() - t0:.0f} s)")
r.finish()
