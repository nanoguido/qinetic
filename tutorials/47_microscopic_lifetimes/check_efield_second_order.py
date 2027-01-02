"""Tutorial 47, second-order electric response of one tilted massive Dirac cone, H = t k_x + k.sigma + Delta sigma_z,
with the Born collision integral and the dissipative field-corrected collision integral (engines.extrinsic_electric):
  * M_x T selection rule: chi_xxx, chi_xyy, chi_yxy have only even powers of tau, chi_yxx, chi_xxy, chi_yyy only odd;
    the delta-outer J_E[rho1] breaks it, (J_E^R - J_E^A)/2 restores it;
  * tau^1 nonlinear Hall part: Berry curvature dipole (I. Sodemann and L. Fu, PRL 115, 216806 (2015); Z. Z. Du et al.,
    Nat. Commun. 10, 3047 (2019), Eq. (3));
  * intrinsic tau^0 chi_yxy: R. B. Atencia, D. Xiao and D. Culcer, PRB 108, L201115 (2023), Eq. (6);
  * extrinsic tau^0 chi_yxy against their Eqs. (7), (9), (10) (open, see the README).
Writes docs/images/tutorial_47_efield_second_order.png."""
import os
import sys
import time

import numpy as np

# the Born-Markov (Redfield) collision integral without the fourth-order rates: the theory these checks document
# (engines.extrinsic_nonlinear, BORN FORMS; README "Born forms")
LEGACY = dict(form="redfield", fourth=False)
from scipy.special import erfc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, pick, save_figure, style  # noqa: E402

from qinetic.engines import extrinsic_electric as EE  # noqa: E402
from qinetic.engines import extrinsic_nonlinear as EX  # noqa: E402
from qinetic.engines import impurity as IM            # noqa: E402

t0 = time.time()
r = Report("Tutorial 47: second-order electric response of a tilted Dirac cone")
DELTA, NV2, WS, SIG, TILT = 0.3, 0.05, 0.04, 0.03, 0.05
E_F = pick([0.45, 0.7, 1.0], [0.7])
CH = [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(NV2))]
SPAN = 4 * WS + 6 * SIG


class Window:
    name = "fermi"

    def __init__(self, mu):
        self.mu = mu

    def occ(self, L, T):
        return 0.5 * erfc((L - self.mu) / (np.sqrt(2) * WS))

    def occ_dT(self, L, T):
        return np.exp(-0.5 * ((L - self.mu) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS), np.zeros_like(L)


def cone(mu, k_lo, k_hi, n_r, n_phi, tilt):
    H0, dH0 = IM.dirac_hamiltonian(1.0, DELTA)
    H = lambda k: H0(np.atleast_2d(k)) + tilt * np.atleast_2d(k)[:, 0, None, None] * np.eye(2)
    dH = lambda k, a: dH0(np.atleast_2d(k), a) + (tilt * np.eye(2) if a == 0 else 0.0)
    k, w = EX.polar_grid(k_lo, k_hi, n_r, n_phi)
    return EX.Bands.continuum(H, dH, k, w, stats=Window(mu), deriv=EX.PolarDerivative(k_lo, k_hi, n_r, n_phi))


kof = lambda E: np.sqrt(max(E ** 2 - DELTA ** 2, 1e-12))


def wavg(E0, f):
    Es = np.linspace(E0 - 6 * WS, E0 + 6 * WS, pick(4001, 401))
    Es = Es[Es > DELTA]
    w = np.exp(-0.5 * ((Es - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS) * (Es[1] - Es[0])
    return float(np.sum(w * f(Es)))


def atencia(E):
    """Atencia et al. 2023, Eqs. (6), (7), (9), (10), chi_yxy per unit tilt (j_y = chi E_x E_y, e = hbar = v = 1)."""
    xi = DELTA / E
    rho = E / (2 * np.pi)
    Ls, Lt = 1 / (1 + xi ** 2), 1 / (1 + 3 * xi ** 2)
    pre = rho / E ** 3 * xi ** 2 * (1 - xi ** 2)
    c = dict(int=-pre / 8, bcd=pre / 2 * (2 + xi ** 2) / (1 + xi ** 2) ** 2)
    c["sj"] = pre / 2 * Ls * Lt * ((1 - xi ** 2) ** 2 * Ls - 8 * xi ** 2 * (1 - xi ** 2) * Ls * Lt + 3 * (1 - xi ** 2)
                                   - 24 * xi ** 2 * Lt - 24 * xi ** 2 * (1 - xi ** 2) * Lt ** 2)
    c["sk"] = 1.5 * pre * Lt ** 2 * (3 * (1 - xi ** 2) - 16 * xi ** 2 * Lt + 15 * (1 - xi ** 2) ** 2 * Lt
                                     - 112 * xi ** 2 * (1 - xi ** 2) * Lt ** 2 - 12 * xi ** 2 * (1 - xi ** 2) * Ls * Lt
                                     + 64 * xi ** 4 * (1 + xi ** 2) * Ls * Lt ** 2
                                     - 48 * xi ** 4 * (1 - xi ** 2) ** 2 * Lt ** 3 + 128 * xi ** 6 * Lt ** 3)
    c["ext"] = c["bcd"] + 2 * c["sj"] + c["sk"]
    return c


def du_int(E):
    """Du et al. 2019, Eq. (3), as X_yxx per unit tilt (X = -2 chi, e^3 / h = 1 / 2 pi)."""
    m = DELTA
    return -2 * m / NV2 / (2 * np.pi) * 3 * (E ** 2 - m ** 2) / (2 * E ** 3 * (E ** 2 + 3 * m ** 2))


CASES = [("rta", dict(je1=False, je=None)), ("full", dict(je1=True, je="delta")),
         ("full", dict(je1=True, je="dissipative")), ("full", dict(je1=True, je="dissipative", je2=True))]
LAB = ["RTA", "J_E delta-outer", "J_E dissipative", "J_E diss. + J_E2"]
rows = {}
NR_INT, NPHI_INT = pick(1500, 200), pick(48, 16)                 # intrinsic part: the whole Fermi sea
for E0 in E_F:
    lo, hi = kof(max(E0 - SPAN, DELTA + 0.02)), kof(E0 + SPAN)
    res, bc = {}, {}
    for t in (TILT, -TILT):
        ex = EE.ElectricNonlinear(cone(E0, lo, hi, pick(30, 8), pick(24, 6), t), CH, SIG, h=2e-4, **LEGACY)   # h: residue ~ h^2
        for i, (v, kw) in enumerate(CASES):
            res[i, t] = ex.run_electric2(1.0, (v,), sea=False, **kw)[v]["second"]
        ttr = 4 * ex.b.L[:, 1] / (NV2 * (ex.b.L[:, 1] ** 2 + 3 * DELTA ** 2))
        bc[t] = (EE.bcd_second_order(ex.b, 1.0, ex.tau[:, 1], 1), EE.bcd_second_order(ex.b, 1.0, ttr, 1))
    X = [{m: (res[i, TILT][m] - res[i, -TILT][m]) / (2 * TILT) for m in (-1, 0)} for i in range(len(CASES))]
    viol = []
    for i in range(len(CASES)):
        scale = np.abs(EE.mirror_split(X[i][0])[0]).max()
        viol.append(max(np.abs(EE.mirror_split(X[i][-1])[0]).max(), np.abs(EE.mirror_split(X[i][0])[1]).max()) / scale)
    r.true(f"E_F = {E0}: M_x T rule broken by the delta-outer J_E[rho1]", viol[1] > 0.1, f"{viol[1]:.2g}",
           source="pinched R x A products")
    r.true(f"E_F = {E0}: M_x T rule with the dissipative J_E (+ J_E2)", max(viol[2], viol[3]) < 1e-3,
           f"{viol[2]:.1e}, {viol[3]:.1e}", source="(J_E^R - J_E^A)/2")
    Bq = (bc[TILT][0] - bc[-TILT][0]) / (2 * TILT)
    Bt = (bc[TILT][1] - bc[-TILT][1]) / (2 * TILT)
    r.close(f"E_F = {E0}: RTA tau^1 X_yxx / Berry curvature dipole (same tau)", X[0][-1][1, 0, 0] / Bq[1, 0, 0], 1.0,
            3e-3, source="Sodemann-Fu 2015")
    r.close(f"E_F = {E0}: dipole with tau_tr, X_yxx per tilt", Bt[1, 0, 0], wavg(E0, du_int), 1e-2,
            source="Du et al. 2019, Eq. (3)")
    Xi = (EE.intrinsic_second_order(cone(E0, kof(max(E0 - 0.35, DELTA + 0.005)), 15.0, NR_INT, NPHI_INT, TILT), 1.0)
          - EE.intrinsic_second_order(cone(E0, kof(max(E0 - 0.35, DELTA + 0.005)), 15.0, NR_INT, NPHI_INT, -TILT), 1.0)) / (
              2 * TILT)
    A = {k: wavg(E0, lambda E, k=k: atencia(E)[k]) for k in ("int", "ext")}
    r.close(f"E_F = {E0}: intrinsic chi_yxy", -2 * Xi[1, 0, 1], A["int"], 2e-2, source="Atencia et al. 2023, Eq. (6)")
    rows[E0] = dict(ext=A["ext"], born=[-2 * X[i][0][1, 0, 1] for i in range(len(CASES))])
    print(f"E_F = {E0}: extrinsic tau^0 chi_yxy (per tilt) " + ", ".join(
        f"{LAB[i]} {rows[E0]['born'][i]:.4g}" for i in range(len(CASES))) + f"; Atencia Eqs. 7+2x9+10: {A['ext']:.4g}")
    print(f"   [{time.time() - t0:.0f} s]")

style()
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.plot(E_F, [rows[E]["ext"] for E in E_F], "o--", color="0.5", label="Atencia et al., Eqs. (7)+(9)+(10)")
for i, c in ((2, "tab:blue"), (3, "tab:green")):
    ax.plot(E_F, [rows[E]["born"][i] for E in E_F], "s-", color=c, label=f"Born, {LAB[i]}")
ax.axhline(0, color="0.8", lw=0.6)
ax.set_xlabel(r"$E_F$")
ax.set_ylabel(r"$\tau^0\ \chi_{yxy}$ per unit tilt")
ax.legend(fontsize=7, frameon=False)
save_figure(fig, "tutorial_47_efield_second_order")
r.finish()
