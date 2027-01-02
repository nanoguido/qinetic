"""Tutorial 47, section: electric field with the Born collision integral and its field correction J_E
(qinetic.engines.extrinsic_nonlinear, linear_parts(drive='electric') and run_electric).
  * J_E: R. B. Atencia, D. Xiao and D. Culcer, PRB 108, L201115 (2023), Eq. (3): the first order in the field of the
    Born collision integral, with the fluctuating density matrix propagated by H0 + eE.r.
  * Linear order, massive Dirac fermions with Gaussian white-noise disorder: J_E acting on the equilibrium is the
    anomalous distribution of the side-jump theory, equal to the side jump (N. A. Sinitsyn et al., PRB 75, 045315
    (2007), Eq. (58); "J_E doubles the side jump", R. B. Atencia, Q. Niu and D. Culcer, PRR 4, 013001 (2022)).
    Its interband part (the virtual screening cloud of the filled band, a Fermi-sea term) is left out: in an insulator
    it would cancel the intrinsic Hall current state by state.
  * Second order, tilted massive Dirac cone (PT symmetric, Atencia et al. Eq. (4)): powers of tau (Laurent
    coefficients in the disorder strength) and the tau^0 extrinsic nonlinear Hall susceptibility against Atencia et
    al. Eqs. (7), (9), (10).
Conventions: hbar = e = v = 1, electron charge -1, force F = -E; per unit area; Hall = (L_xy - L_yx)/2; the second-order
current j_c = chi_cab E_a E_b with chi symmetric in a, b.  A smooth Fermi function of width WS (-f' a Gaussian) and a
polar annulus around the Fermi surface; closed forms are averaged over the same window.
Writes docs/images/tutorial_47_efield_nonlinear.png."""
import os
import sys
import time

import numpy as np

# the Born-Markov (Redfield) collision integral without the fourth-order rates: the theory these checks document
# (engines.extrinsic_nonlinear, BORN FORMS; README "Born forms")
LEGACY = dict(form="redfield", fourth=False)
from scipy.special import erfc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import extrinsic_nonlinear as EX            # noqa: E402
from qinetic.engines import impurity as IM                        # noqa: E402

out = results_folder("tutorial_47")
os.makedirs(out, exist_ok=True)
t0 = time.time()
r = Report("Tutorial 47, section: electric field, Born collision integral with the field correction J_E")

DELTA, NV2 = 0.3, 0.05                  # Dirac mass, n_i V0^2 (white noise)
WS, SIG = 0.04, 0.03                    # Fermi-window width, width of the energy delta
E_LIN = [0.45, 0.6, 0.8, 1.0]          # Fermi energies of the linear-order scan
E_NL, TILT = 0.7, 0.05                  # second order: Fermi energy, tilt (antisymmetrized in +-TILT)
hall = lambda L: 0.5 * (L[0, 1] - L[1, 0])


def bands(mu, E_lo, E_hi, n_r=pick(40, 12), n_phi=pick(24, 8), tilt=0.0):
    """(Tilted) massive Dirac cone H = t k_x + k.sigma + Delta sigma_z on a polar annulus E_lo < E < E_hi of the upper
    band, smooth Fermi function of width WS at mu."""
    class Window:
        name = "fermi"

        @staticmethod
        def occ(L, T):
            return 0.5 * erfc((L - mu) / (np.sqrt(2) * WS))

        @staticmethod
        def occ_dT(L, T):
            return np.exp(-0.5 * ((L - mu) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS), np.zeros_like(L)

    H0, dH0 = IM.dirac_hamiltonian(1.0, DELTA)
    H = lambda k: H0(k) + tilt * np.atleast_2d(k)[:, 0, None, None] * np.eye(2)
    dH = lambda k, a: dH0(k, a) + (tilt * np.eye(2) if a == 0 else 0.0)
    k_lo, k_hi = np.sqrt(E_lo ** 2 - DELTA ** 2), np.sqrt(E_hi ** 2 - DELTA ** 2)
    k, w = EX.polar_grid(k_lo, k_hi, n_r, n_phi)
    return EX.Bands.continuum(H, dH, k, w, stats=Window(), deriv=EX.PolarDerivative(k_lo, k_hi, n_r, n_phi))


def window_average(E0, f):
    Es = np.linspace(E0 - 6 * WS, E0 + 6 * WS, pick(2001, 201))
    Es = Es[Es > DELTA]
    w = np.exp(-0.5 * ((Es - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS) * (Es[1] - Es[0])
    return np.sum(w * f(Es))


CH = [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(NV2))]
SPAN = 4 * WS + 6 * SIG

# ---------------------------------------------------------------- linear order: J_E = anomalous distribution
lin = {}
for E0 in E_LIN:
    ex = EX.ExtrinsicNonlinear(bands(E0, max(E0 - SPAN, DELTA + 0.02), E0 + SPAN), CH, SIG, **LEGACY)
    lp = ex.linear_parts(1.0, "number", drive="electric")
    cf = {key: window_average(E0, lambda E, key=key: IM.dirac_closed_forms(E, DELTA, 1.0, NV2, 0.0)[key])
          for key in ("sigma_xx", "sj", "adist")}
    lin[E0] = (lp, cf)
    r.close(f"Dirac E_F = {E0}: sigma_xx", lp["drude"][0, 0], cf["sigma_xx"], rtol=5e-3,
            source="Sinitsyn 2007, Eq. (54)")
    r.close(f"Dirac E_F = {E0}: side jump (disorder-induced coherence)", hall(lp["side_jump"]), cf["sj"], rtol=1e-2,
            source="Sinitsyn 2007, Eq. (58)")
    r.close(f"Dirac E_F = {E0}: anomalous distribution from J_E[N0]", hall(lp["adist"]), cf["adist"], rtol=1e-2,
            source="Sinitsyn Eq. (58); Atencia 2023 Eq. (3)")
print(f"  linear order done ({time.time() - t0:.0f} s)", flush=True)

ins = EX.ExtrinsicNonlinear(bands(0.0, 0.55, 0.85), CH, SIG, **LEGACY)          # Fermi level in the gap, empty band
a = ins.linear_parts(1.0, "number", drive="electric")
b = ins.linear_parts(1.0, "number", drive="electric", fermi_surface=False)
r.true("insulator: Fermi-surface J_E gives no population", abs(hall(a["adist"])) < 1e-4 * abs(hall(a["intrinsic"])),
       f"{hall(a['adist']):.1e}", source="no carriers at the Fermi level")
r.close("insulator: interband (sea) J_E / intrinsic coherence current, same states", -hall(b["adist"]),
        hall(b["intrinsic"]), rtol=1e-2, source="why the sea part is left out")
print(f"  insulator done ({time.time() - t0:.0f} s)", flush=True)

# ---------------------------------------------------------------- second order: tilted Dirac cone
def atencia(E, t=1.0):
    """Atencia, Xiao and Culcer 2023, Eqs. (6), (7), (9), (10), hbar = e = v = 1, rho = E / 2 pi (one cone)."""
    xi = DELTA / E
    rho = E / (2 * np.pi)
    Ls, Lt = 1 / (1 + xi ** 2), 1 / (1 + 3 * xi ** 2)
    pre = t * rho / E ** 3 * xi ** 2 * (1 - xi ** 2)
    c = dict(int=-pre / 8, bcd=pre / 2 * (2 + xi ** 2) / (1 + xi ** 2) ** 2)
    c["sj"] = pre / 2 * Ls * Lt * ((1 - xi ** 2) ** 2 * Ls - 8 * xi ** 2 * (1 - xi ** 2) * Ls * Lt + 3 * (1 - xi ** 2)
                                   - 24 * xi ** 2 * Lt - 24 * xi ** 2 * (1 - xi ** 2) * Lt ** 2)
    c["sk"] = 1.5 * pre * Lt ** 2 * (3 * (1 - xi ** 2) - 16 * xi ** 2 * Lt + 15 * (1 - xi ** 2) ** 2 * Lt
                                     - 112 * xi ** 2 * (1 - xi ** 2) * Lt ** 2 - 12 * xi ** 2 * (1 - xi ** 2) * Ls * Lt
                                     + 64 * xi ** 4 * (1 + xi ** 2) * Ls * Lt ** 2
                                     - 48 * xi ** 4 * (1 - xi ** 2) ** 2 * Lt ** 3 + 128 * xi ** 6 * Lt ** 3)
    c["ext"] = c["bcd"] + 2 * c["sj"] + c["sk"]                        # the J_E side jump doubles Eq. (9)
    return c


nl = {}
for t in (TILT, -TILT):
    ex = EX.ExtrinsicNonlinear(bands(E_NL, E_NL - SPAN, E_NL + SPAN, pick(30, 12), pick(24, 8), tilt=t), CH, SIG, **LEGACY)
    nl[t] = ex.run_electric(1.0, ("coherent",), sea=False)       # 'full' (+ J_E[rho1]): open, README
print(f"  second order done ({time.time() - t0:.0f} s)", flush=True)
chi = {}                                                            # chi_yxy = -X_yxy (charge -1, F = -E), odd in t
for v in ("coherent",):
    for m in (-2, -1, 0):
        X = [nl[t][v]["second"][m] for t in (TILT, -TILT)]
        chi[(v, m)] = -0.5 * (X[0] - X[1]) / TILT                   # per unit tilt
scale = {m: np.max(np.abs(chi[("coherent", m)])) for m in (-2, -1, 0)}
mirror = max(np.max(np.abs(chi[("coherent", m)][[0, 1, 1], [0, 0, 1], [1, 0, 1]])) / scale[m] for m in (-2, 0))
r.true("tilted Dirac, Born J_0: mirror y -> -y (chi_xxy = chi_yxx = chi_yyy = 0), tau^2 and tau^0", mirror < 1e-6,
       f"{mirror:.1e}", source="symmetry")
allowed = lambda X: np.abs(X[[0, 0, 1], [0, 1, 0], [0, 1, 1]])          # chi_xxx, chi_xyy, chi_yxy
r.true("tilted Dirac, Born J_0: PT symmetry, no tau^1 term (mirror-allowed components)",
       np.max(allowed(chi[("coherent", -1)])) < 1e-6 * np.max(allowed(chi[("coherent", 0)])),
       f"{np.max(allowed(chi[('coherent', -1)])) / np.max(allowed(chi[('coherent', 0)])):.1e}",
       source="Atencia 2023: only even powers of tau")
print(f"  open: tau^1 residue in the mirror-forbidden components, max {np.max(np.abs(chi[('coherent', -1)])):.2e}"
      f" (tau^0 scale {scale[0]:.2e})")
ref = {k: window_average(E_NL, lambda E, k=k: atencia(E)[k]) for k in ("int", "bcd", "sj", "sk", "ext")}
ours = chi[("coherent", 0)][1, 0, 1]
print("\nSecond order, tilted massive Dirac cone, E_F = %.2f, per unit tilt:" % E_NL)
print(f"  Qinetic, Born J_0 without J_E, tau^0 chi_yxy (Fermi surface, sea=False): {ours:.4e}")
print(f"  Atencia et al. 2023: intrinsic Eq. (6) {ref['int']:.4e}, extrinsic BCD Eq. (7) {ref['bcd']:.4e}, "
      f"side jump 2 x Eq. (9) {2 * ref['sj']:.4e}, skew Eq. (10) {ref['sk']:.4e}, extrinsic sum {ref['ext']:.4e}")
np.savez(os.path.join(out, "efield_nonlinear.npz"), chi_coherent=np.array([chi[("coherent", m)] for m in (-2, -1, 0)]), ref=np.array([ref[k] for k in ref]))

# ---------------------------------------------------------------- figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
Ec = np.linspace(0.35, 1.1, pick(200, 10))
cfc = IM.dirac_closed_forms(Ec, DELTA, 1.0, NV2, 0.0)
ax[0].plot(Ec, cfc["sj"], color=MUTED, lw=1.5, label="Sinitsyn 2007 (side jump = adist)")
ax[0].plot(E_LIN, [hall(lin[E][0]["side_jump"]) for E in E_LIN], "o", color=COLOR["spin"], label="side jump")
ax[0].plot(E_LIN, [hall(lin[E][0]["adist"]) for E in E_LIN], "s", mfc="none", color=COLOR["light"],
           label=r"anomalous distribution, $J_E$")
ax[0].set_xlabel(r"$E_F$ ($\Delta = 0.3$)")
ax[0].set_ylabel(r"$\sigma_{xy}$ ($e^2/\hbar$)")
ax[0].set_title("linear order", color=INK)
ax[0].legend(frameon=False, fontsize=8)
names = ["BCD", "side jump x2", "skew", "extrinsic", "Born $J_0$"]
vals = [ref["bcd"], 2 * ref["sj"], ref["sk"], ref["ext"], ours]
ax[1].bar(range(5), vals, color=[MUTED] * 4 + [COLOR["light"]])
ax[1].set_xticks(range(5), names, rotation=20, fontsize=8)
ax[1].axhline(0, color=INK, lw=0.6)
ax[1].set_ylabel(r"$\chi^{(0)}_{yxy}$ / tilt")
ax[1].set_title(f"second order, $E_F$ = {E_NL}", color=INK)
fig.tight_layout()
save_figure(fig, "tutorial_47_efield_nonlinear", out)
print(f"({time.time() - t0:.0f} s)")
r.finish()
