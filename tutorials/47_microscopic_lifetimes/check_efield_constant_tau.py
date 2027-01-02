"""Tutorial 47, extrinsic second-order electric response of one tilted massive Dirac cone, H = t k_x + k.sigma + Delta
sigma_z (v = 1), term by term against the literature, with two models of the population block of the Born collision
integral (engines.extrinsic_electric, ElectricNonlinear.set_collisions):
  * exact Born J_0 (energy conservation on the tilted shells: the scattering time is anisotropic at O(t));
  * a relaxation time for the populations, the semiclassical prescription: a constant tau (Z. Z. Du et al., Nat.
    Commun. 10, 3047 (2019); C. Xiao, Z. Z. Du and Q. Niu, PRB 100, 165422 (2019)) or the transport time of the
    untilted cone per state, 1/tau_tr = n V0^2 (eps0^2 + 3 Delta^2) / (4 eps0) (R. B. Atencia, D. Xiao and D.
    Culcer, PRB 108, L201115 (2023)); the coherence blocks of J_0 and the field correction J_E stay Born.
Comparisons:
  tau^1 (nonlinear Hall effect of one cone, X_yxx per unit tilt, constant tau):
      Berry curvature dipole            Du et al. 2019, Eq. (3)
      side jump (velocity + distribution) + interband field correction of the scattering rate
                                        Du et al. 2019, Eq. (4) + Xiao, Du and Niu 2019, Eq. (27)
      Born (ladder) skew scattering     1/3 of Du et al. 2019, Eq. (5) chi^sk,1 (the Born collision integral holds
                                        the ladder diagram of omega^(4a), 1/3 for massive Dirac fermions:
                                        check_extrinsic_beyond_born.py)
  tau^0 (chi_yxy per unit tilt): Atencia et al. 2023, Eqs. (7), (9), (10), exact Born and relaxation-time models.
  PT partners (H(k_x, k_y) and H(k_x, -k_y), Atencia et al.): the odd powers of tau cancel, the even ones double.
Conventions: hbar = e = 1, X[c, a, b] with j_c = sum X F_a F_b (particle current, F = qE): the 2 omega coefficient of
Du et al. is chi_yxx = -X_yxx / 2 (e^3/h = 1/2 pi), the dc coefficient Xi of Xiao et al. is -X_yxx; chi_yxy of
Atencia et al. is -2 X_yxy.  The Fermi window is a Gaussian of width WS (literature values averaged over it).
Writes docs/images/tutorial_47_efield_constant_tau.png."""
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
r = Report("Tutorial 47: extrinsic second-order response of a tilted Dirac cone, Born vs relaxation time")
DELTA, NV2, WS, SIG, TILT = 0.3, 0.05, 0.04, 0.03, 0.05
E_F = [float(x) for x in os.environ.get("EF_LIST", pick("0.45,0.7,1.0", "0.7")).split(",")]
NR, NPHI = int(os.environ.get("NR", pick(30, 8))), int(os.environ.get("NPHI", pick(24, 6)))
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


def cone(mu, k_lo, k_hi, n_r, n_phi, tilt, sy=1.0):
    """Tilted cone; sy = -1 the PT partner H(k_x, -k_y) (the sign of the k_y sigma_y term reversed)."""
    H0, dH0 = IM.dirac_hamiltonian(1.0, DELTA)
    fl = np.array([1.0, sy])
    H = lambda k: H0(np.atleast_2d(k) * fl) + tilt * np.atleast_2d(k)[:, 0, None, None] * np.eye(2)
    dH = lambda k, a: fl[a] * dH0(np.atleast_2d(k) * fl, a) + (tilt * np.eye(2) if a == 0 else 0.0)
    k, w = EX.polar_grid(k_lo, k_hi, n_r, n_phi)
    return EX.Bands.continuum(H, dH, k, w, stats=Window(mu), deriv=EX.PolarDerivative(k_lo, k_hi, n_r, n_phi))


kof = lambda E: np.sqrt(max(E ** 2 - DELTA ** 2, 1e-12))
tau_tr = lambda E: 4 * E / (NV2 * (E ** 2 + 3 * DELTA ** 2))       # transport time of the untilted cone


def wavg(E0, f):
    Es = np.linspace(E0 - 6 * WS, E0 + 6 * WS, pick(4001, 401))
    Es = Es[Es > DELTA]
    w = np.exp(-0.5 * ((Es - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS) * (Es[1] - Es[0])
    return float(np.sum(w * f(Es)))


def du_xiao(E, tc):
    """X_yxx per unit tilt from Du et al. 2019, Eqs. (3)-(5), and Xiao et al. 2019, Eq. (27), at constant tau = tc:
    each formula is written with its power p of tau (Du et al. insert 1/tau = n V0^2 (E^2 + 3 m^2)/(4E)), rescaled by
    (tc / tau_tr(E))^p.  X = -2 chi (2 omega coefficient), X = -Xi (dc)."""
    m, h = DELTA, 1 / (2 * np.pi)
    s = tc / tau_tr(E)
    chi_in = h * m / NV2 * 3 * (E ** 2 - m ** 2) / (2 * E ** 3 * (E ** 2 + 3 * m ** 2)) * s
    chi_sj = h * m / NV2 * (E ** 2 - m ** 2) * (E ** 2 - 25 * m ** 2) / (2 * E ** 3 * (E ** 2 + 3 * m ** 2) ** 2) * s ** 2
    chi_sk = -h * m / NV2 * (E ** 2 - m ** 2) ** 2 * (13 * E ** 2 + 77 * m ** 2) / (
        4 * E ** 3 * (E ** 2 + 3 * m ** 2) ** 3) * s ** 3
    xi_a = -h * m / NV2 * 3 * (E ** 2 - m ** 2) ** 2 / (E ** 3 * (E ** 2 + 3 * m ** 2) ** 2) * s ** 2
    return dict(bcd=-2 * chi_in, sj=-2 * chi_sj, sk1=-2 * chi_sk, xi_a=-xi_a)


def atencia(E):
    """Atencia et al. 2023, Eqs. (6), (7), (9), (10), chi_yxy per unit tilt (e = hbar = v = 1)."""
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
    return c


# tau^1 decomposition: populations with the constant tau, blocks of J_0 and J_E switched on one after the other
STEPS = [("A", dict(blocks=(), je1=False, je=None)),                      # Berry curvature dipole (Drude + BCD)
         ("B", dict(blocks=("OD",), je1=False, je=None)),                 # + side-jump velocity
         ("C", dict(blocks=("OD",), je1=True, je="dissipative")),         # + field-corrected collision integral
         ("D", dict(blocks=("OD", "DO"), je1=True, je="dissipative")),    # + Born skew / coherence feed-back
         ("E", dict(blocks=("OD", "DO", "OO"), je1=True, je="dissipative"))]   # + coherence damping (= full)
PIECES = ("bcd", "sj_od", "sj_je", "sk", "je_drude", "sjv_drift", "je_sjv", "sk_rest", "oo")
rows = {}
for E0 in E_F:
    lo, hi = kof(max(E0 - SPAN, DELTA + 0.02)), kof(E0 + SPAN)
    tc = tau_tr(E0)
    res = {}
    for t in (TILT, -TILT):
        ex = EE.ElectricNonlinear(cone(E0, lo, hi, NR, NPHI, t), CH, SIG, h=2e-4, **LEGACY)
        eps = ex.b.L                                                      # (P, 2): tilted energies
        eps0 = np.abs(eps - t * ex.b.k[:, 0, None])                       # untilted |eps0|
        models = {"born": None, "ctau": tc, "tau_e0": tau_tr(eps0), "tau_e": tau_tr(np.abs(eps))}
        for name, tau in models.items():
            ex.set_collisions(tau)
            res[t, "parts", name] = ex.second_order_parts(1.0)
            res[t, "full", name] = ex.run_electric2(1.0, ("full",), sea=False)["full"]["second"]
        for name, kw in STEPS:
            kw = dict(kw)
            ex.set_collisions(tc, kw.pop("blocks"))
            res[t, "step", name] = ex.run_electric2(1.0, ("full",), sea=False, **kw)["full"]["second"]
        ex.set_collisions(None)
        # PT partner (exact Born, dissipative J_E): H(k_x, -k_y)
        exm = EE.ElectricNonlinear(cone(E0, lo, hi, NR, NPHI, t, sy=-1.0), CH, SIG, h=2e-4, **LEGACY)
        res[t, "mirror"] = exm.run_electric2(1.0, ("full",), sea=False)["full"]["second"]
    pt2 = lambda key, name: {m: (res[TILT, key, name][m] - res[-TILT, key, name][m]) / (2 * TILT) for m in (-1, 0)}
    parts = {name: {p: -2 * (res[TILT, "parts", name][p] - res[-TILT, "parts", name][p])[1, 0, 1] / (2 * TILT)
                    for p in PIECES} for name in ("born", "ctau", "tau_e0", "tau_e")}
    full = {name: pt2("full", name) for name in ("born", "ctau", "tau_e0", "tau_e")}
    steps = {name: pt2("step", name) for name, _ in STEPS}
    ref1 = {k: wavg(E0, lambda E, k=k: du_xiao(E, tc)[k]) for k in ("bcd", "sj", "sk1", "xi_a")}
    A = {k: wavg(E0, lambda E, k=k: atencia(E)[k]) for k in ("bcd", "sj", "sk")}
    X1 = {name: steps[name][-1][1, 0, 0] for name in steps}
    rows[E0] = dict(X1=X1, ref1=ref1, parts=parts, A=A, full={n: -2 * full[n][0][1, 0, 1] for n in full})

    print(f"\n=== E_F = {E0} (tau_c = {tc:.4g}) [{time.time() - t0:.0f} s]")
    print("tau^1 X_yxx per tilt, constant tau:")
    print(f"  A  BCD                         {X1['A']: .5g}   Du Eq.3          {ref1['bcd']: .5g}")
    print(f"  B-A side-jump velocity         {X1['B'] - X1['A']: .5g}")
    print(f"  C-B field-corrected J_E        {X1['C'] - X1['B']: .5g}")
    print(f"  C-A (sj + new term)            {X1['C'] - X1['A']: .5g}   Du Eq.4 + Xiao Eq.27 {ref1['sj'] + ref1['xi_a']: .5g}"
          f"  (Du sj {ref1['sj']: .5g}, Xiao new {ref1['xi_a']: .5g}, Xiao new sign-flipped: {ref1['sj'] - ref1['xi_a']: .5g})")
    print(f"  D-C Born skew + feed-back      {X1['D'] - X1['C']: .5g}   Du Eq.5 sk1/3    {ref1['sk1'] / 3: .5g}  (sk1 {ref1['sk1']: .5g})")
    print(f"  E-D coherence damping          {X1['E'] - X1['D']: .3g}")
    print(f"  E total                        {X1['E']: .5g}   sum (sk1/3)      {ref1['bcd'] + ref1['sj'] + ref1['xi_a'] + ref1['sk1'] / 3: .5g}")
    print(f"  exact-Born full tau^1 X_yxx    {full['born'][-1][1, 0, 0]: .5g}")
    print("tau^0 chi_yxy per tilt, pieces (born | ctau | tau_tr(eps0) | tau_tr(eps)) vs Atencia:")
    for p in PIECES:
        ref = {"bcd": A["bcd"], "sj_od": A["sj"], "sj_je": A["sj"], "sk": A["sk"]}.get(p)
        print(f"  {p:10s} " + " ".join(f"{parts[n][p]: .5g}" for n in parts)
              + (f"   Atencia {ref: .5g}" if ref is not None else ""))
    print("  sum(4 listed) " + " ".join(f"{sum(parts[n][p] for p in ('bcd', 'sj_od', 'sj_je', 'sk')): .5g}" for n in parts)
          + f"   Atencia 7+2x9+10 {A['bcd'] + 2 * A['sj'] + A['sk']: .5g}")
    print("  full run_electric2 tau^0 chi_yxy: " + " ".join(f"{n} {rows[E0]['full'][n]: .5g}" for n in full))
    # PT partners
    one = {m: (res[TILT, "full", "born"][m] - res[-TILT, "full", "born"][m]) / (2 * TILT) for m in (-1, 0)}
    mir = {m: (res[TILT, "mirror"][m] - res[-TILT, "mirror"][m]) / (2 * TILT) for m in (-1, 0)}
    tot = {m: one[m] + mir[m] for m in (-1, 0)}
    ev1, od1 = EE.mirror_split(one[-1])
    ev0, od0 = EE.mirror_split(one[0])
    sc1, sc0 = np.abs(one[-1]).max(), np.abs(one[0]).max()
    r.close(f"E_F = {E0}: PT pair, tau^1 cancels", float(np.abs(tot[-1]).max() / sc1), 0.0, atol=5e-3,
            source="Atencia et al. 2023: PT -> even powers of tau")
    r.close(f"E_F = {E0}: PT pair, tau^0 doubles (max |X_pair - 2 X_one| / max|X_one|)",
            float(np.abs(tot[0] - 2 * ev0).max() / sc0), 0.0, atol=1e-5,
            source="M_y maps the partners; residual = the M_xT-odd tau^0 part of one cone, ~1e-6 from the Laurent extraction")
    print(f"  PT pair: tau^1 max {np.abs(tot[-1]).max():.2e} (one cone {sc1:.3e}); tau^0 chi_yxy pair "
          f"{-2 * tot[0][1, 0, 1]: .5g} = 2 x {-2 * one[0][1, 0, 1]: .5g}")
    r.close(f"E_F = {E0}: constant tau, BCD / Du et al. Eq. (3)", X1["A"] / ref1["bcd"], 1.0, 1e-2,
            source="Du et al. 2019")

style()
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
Es = E_F
ax[0].plot(Es, [rows[E]["X1"]["A"] for E in Es], "s-", color="tab:blue", label="Berry dipole")
ax[0].plot(Es, [rows[E]["ref1"]["bcd"] for E in Es], "o--", color="0.5")
ax[0].plot(Es, [rows[E]["X1"]["C"] - rows[E]["X1"]["A"] for E in Es], "s-", color="tab:orange", label="side jump + J_E")
ax[0].plot(Es, [rows[E]["ref1"]["sj"] + rows[E]["ref1"]["xi_a"] for E in Es], "o--", color="0.5", label="Du 2019 / Xiao 2019")
ax[0].plot(Es, [rows[E]["X1"]["D"] - rows[E]["X1"]["C"] for E in Es], "s-", color="tab:green", label="Born skew")
ax[0].plot(Es, [rows[E]["ref1"]["sk1"] / 3 for E in Es], "o--", color="0.5")
ax[0].set_xlabel(r"$E_F$"); ax[0].set_ylabel(r"$\tau^1\ X_{yxx}$ per tilt (constant $\tau$)")
ax[0].legend(fontsize=6, frameon=False)
for n, c in (("born", "tab:blue"), ("tau_e0", "tab:orange")):
    ax[1].plot(Es, [sum(rows[E]["parts"][n][p] for p in ("bcd", "sj_od", "sj_je", "sk")) for E in Es], "s-", color=c,
               label=f"Born pieces, {n}")
ax[1].plot(Es, [rows[E]["A"]["bcd"] + 2 * rows[E]["A"]["sj"] + rows[E]["A"]["sk"] for E in Es], "o--", color="0.5",
           label="Atencia et al. 7+2x9+10")
ax[1].axhline(0, color="0.85", lw=0.6)
ax[1].set_xlabel(r"$E_F$"); ax[1].set_ylabel(r"$\tau^0\ \chi_{yxy}$ per tilt")
ax[1].legend(fontsize=6, frameon=False)
save_figure(fig, "tutorial_47_efield_constant_tau")
r.finish()
