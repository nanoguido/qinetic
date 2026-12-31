"""Tutorial 65: the matrix Wigner equation in Fourier space with interband coherences (qinetic.engines.wigner).
Checks:
  1. q -> 0: the force (Luttinger) drive gives the QKT rho^(1) of engines/kinetic.py at finite tau (Drude, Berry and
     1/tau terms), FM heat and AFM spin currents (reference with the exact D N0, divided differences, written here);
  2. first order in q: the temperature drive gives kinetic.realgrad_exact (the Moyal drift); the local thermal Hall
     coefficient plus dM_E/dT (T. Qin, Q. Niu and J. Shi, PRL 107, 236601 (2011)) is the closed form of R. Matsumoto
     and S. Murakami, PRL 106, 197202 (2011) (kinetic.linear_MM);
  3. a closed ribbon of geometries/realspace (torus_profile) is the infinite medium at +-q, exponentially in the width;
     the interior of a wide open ribbon (ribbon_profile) carries the bulk current when l << W;
  4. magnon spin injected on a line: decay length against lambda = sqrt(D tau_s) (L. J. Cornelissen, K. J. H. Peters,
     G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB 94, 014412 (2016); H. Zhang and R. Cheng, Phys. Rev. Applied
     16, 034035 (2021)); the interband-coherence correction to D; the open-edge spin Nernst accumulation of Zhang and
     Cheng (Eq. 8) with the Wigner coefficients.
Writes docs/images/tutorial_65_wigner_interband_coherences.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402,F401

from qinetic.inputs import config as C                                    # noqa: E402
from qinetic.engines.kinetic import QKTGrid, linear_MM                    # noqa: E402
from qinetic.engines import wigner as WG, responses as R                  # noqa: E402
from qinetic.geometries import realspace as RS                            # noqa: E402
from qinetic.experiments import edge_accumulation as EA                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_65")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 65: matrix Wigner equation, exact in q (interband coherences)")
fm, afm = C.model_from_config(cfg["fm"]), C.model_from_config(cfg["afm"])
EX, EY = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def richardson(f, q):
    """f(q) = f0 + O(q^2) -> f0 + O(q^4)."""
    return (4 * f(q) - f(2 * q)) / 3


def qkt_first_order(g, T, tau, e, a, kind):
    """kinetic.py first order at finite tau, rho = (i[K, .] + 1/tau)^-1 S0, S0 = -(1/2){K, e.D N0}, with the exact
    D N0 = T [w(L_m) - w(L_n)] / (L_m - L_n) (T^-1 e.V T) T^-1 (w' on degenerate pairs)."""
    Vt = g.to_qp(e[0] * g.V[0] + e[1] * g.V[1])
    w, wp = g.occ(g.L, T), g.stats.docc_dE(g.L, T)
    dL = g.L[..., :, None] - g.L[..., None, :]
    same = np.abs(dL) < 1e-9
    W = np.where(same, 0.5 * (wp[..., :, None] + wp[..., None, :]),
                 (w[..., :, None] - w[..., None, :]) / np.where(same, 1.0, dL))
    DN0 = g.from_qp(W * Vt)
    return g.current(g.solve_exact(-0.5 * (g.K @ DN0 + DN0 @ g.K), 1, tau), a, kind)


# ------------------------------------------------------------------ 1-2. limits q -> 0 and O(q)
p = cfg["limits"]
T, tau, q = p["T"], p["tau"], p["q"]
for name, model, kind in (("FM", fm, "heat"), ("AFM", afm, "spin")):
    g = QKTGrid(model, N=p["N"], shift=0.5)
    sol = WG.WignerSolver(WG.WignerGrid(model, N=p["N"], shift=0.5), T, tau=tau)
    for e, el in ((EX, "x"), (EY, "y")):
        rho1 = g.realgrad_exact(T, e, tau)[0]
        for a, al in ((0, "x"), (1, "y")):
            ref = qkt_first_order(g, T, tau, e, a, kind)
            w = richardson(lambda s: sol.solve(s * e, 0.0, "luttinger").current(a, kind) / (-1j * s), q)
            atol = 1e-9 * (abs(ref) + 1e-3)
            if abs(ref) > 1e-8 or name == "FM":
                r.close(f"1. {name} {kind} j_{al}, force along {el}, q -> 0 / QKT rho^(1) (tau = {tau:g})", w.real, ref,
                        rtol=1e-7, atol=atol, source="kinetic first order, exact D N0")
            ref = g.current(rho1, a, kind)
            w = richardson(lambda s: sol.solve(s * e, 0.0, "temperature").current(a, kind) / (1j * s), q)
            if abs(ref) > 1e-8 or name == "FM":
                r.close(f"2. {name} {kind} j_{al}, grad T along {el}, O(q) / realgrad_exact", w.real, ref, rtol=1e-7,
                        atol=atol, source="kinetic real gradient (Moyal drift)")
print(f"limits ({time.time() - t0:.0f} s)", flush=True)

# thermal Hall: local coefficient from the Wigner O(q) current, plus the magnetization current
g = QKTGrid(fm, N=p["N_hall"], shift=0.5)
sol = WG.WignerSolver(WG.WignerGrid(fm, N=p["N_hall"], shift=0.5), T, tau=p["tau_hall"])
cxy = richardson(lambda s: sol.solve(s * EY, 0.0, "temperature").current(0, "heat") / (1j * s), p["q_hall"])
cyx = richardson(lambda s: sol.solve(s * EX, 0.0, "temperature").current(1, "heat") / (1j * s), p["q_hall"])
hall_local = -g.cell_area * 0.5 * (cxy.real - cyx.real)                 # responses convention, per cell
lin = R.linear(g, T, "heat", "gradient")
r.close("2. FM kappa_xy local (Wigner, tau = 1000) / responses hall_local (tau^0)", hall_local, lin["hall_local"],
        rtol=1e-4, source="kinetic linear_realgrad; 1/tau^2 terms ~1e-6")
dM = R.magnetization(g, T, "heat", dT=True)
kxy_MM, _ = linear_MM(g, T)
r.close("2. FM kappa_xy = local + dM_E/dT (Qin-Niu-Shi), per area / Matsumoto-Murakami", (hall_local + dM) / g.cell_area,
        kxy_MM, rtol=1e-4, source="Matsumoto and Murakami 2011, c2 formula")
r.close("2. FM magnetization-current share of the local kappa_xy", -dM / hall_local, -dM / hall_local,
        source="this model")

# ------------------------------------------------------------------ 3a. closed ribbon = infinite medium
p = cfg["closed_ribbon"]
T, tau = p["T"], p["tau"]
diffs, tor = [], None
for Ny in p["widths"]:
    yrow, rows, q = RS.torus_profile(fm, Ny, T, tau, Nkx=p["Nkx"], kind="heat")
    wg, qv = WG.WignerGrid.torus(fm, p["Nkx"], Ny)
    sol = WG.WignerSolver(wg, T, tau=tau)
    Ap = sol.solve(qv, 0.0, "temperature").current(0, "heat", "left", per_orbital=True)
    Am = sol.solve(-qv, 0.0, "temperature").current(0, "heat", "left", per_orbital=True)
    y = RS.Ribbon(fm, Ny, periodic=True).r[:, 1]
    orb = np.tile(np.arange(wg.d), Ny)
    site = np.real((np.exp(1j * q * y) * Ap[orb] - np.exp(-1j * q * y) * Am[orb]) / (2j * q))
    rowsW = site.reshape(Ny, -1).sum(-1)
    diffs.append(float(np.max(np.abs(rowsW - rows[1])) / np.max(np.abs(rows[1]))))
    tor = (yrow, rows[1], rowsW, Ny)
    print(f"torus Ny = {Ny}: max |Wigner - real space| / max = {diffs[-1]:.2e}", flush=True)
r.true("3. closed ribbon vs Wigner at +-q: difference decreases with the width", np.all(np.diff(np.log(diffs)) < -2),
       detail=" ".join(f"{d:.1e}" for d in diffs), source="aliased d_T N0 of a finite torus, exponential in Ny")
r.close(f"3. closed ribbon Ny = {p['widths'][-1]}: max |Wigner - realspace.torus_profile| / max", diffs[-1], 0.0,
        atol=pick(1e-8, 1e-6), source="geometries/realspace, exact")

p = cfg["open_ribbon"]
T = p["T"]
rib_plot = None
for tau in p["taus"]:
    rib = RS.Ribbon(fm, p["Ny"])
    yrow, rows, _ = RS.ribbon_profile(rib, T, tau, Nkx=p["Nkx"])
    sol = WG.WignerSolver(WG.WignerGrid(fm, N=p["Nkx"], shift=0.5), T, tau=tau)
    bulk = richardson(lambda s: sol.solve(s * EY, 0.0, "temperature").current(0, "heat") / (1j * s), 1e-4).real
    mid = rows[1][p["Ny"] // 2 - 1: p["Ny"] // 2 + 1].mean()
    vmax = np.max(np.abs(np.real(np.diagonal(sol.grid.base["Ti"] @ sol.grid.velocity(sol.grid.k)[1] @
                                             sol.grid.base["T"], axis1=-2, axis2=-1))))
    r.close(f"3. open ribbon W = {rib.W:.0f}, tau = {tau:g} (l_max = {vmax * tau:.1f}): centre j_x / bulk Wigner",
            mid / bulk, 1.0, rtol=1e-5 if tau < 3 else 5e-3, source="realspace.ribbon_profile; edge layer ~ exp(-W/2l)")
    if rib_plot is None:
        rib_plot = (yrow, rows[1], bulk, tau)
print(f"geometries ({time.time() - t0:.0f} s)", flush=True)

# ------------------------------------------------------------------ 4. magnon spin decay length (Mermin relaxation)
p = cfg["spin"]
T, Gam, N = p["T"], p["Gamma"], p["N"]
g = QKTGrid(afm, N=N, shift=0.5)
Qt = g.to_qp(np.broadcast_to(g.Q, g.K.shape).astype(complex))
qn = np.real(np.diagonal(Qt, axis1=-2, axis2=-1))
nB = 1 / np.expm1(np.abs(g.L) / T)
wq = nB * (1 + nB) / T                                                  # -dn/de
vy = np.real(np.diagonal(g.to_qp(g.V[1]), axis1=-2, axis2=-1))
chi = float(np.sum(qn ** 2 * wq)) * g.meas * g.nambu                     # Boltzmann closed forms (per area)
sigma_B = float(np.sum(qn ** 2 * wq * vy ** 2)) * g.meas * g.nambu / Gam
D_B = sigma_B / chi
l = np.sqrt(D_B / Gam)                                                  # v_rms / Gamma
gam_s = D_B / (p["ratio"] * l) ** 2                                     # spin relaxation rate 1/tau_s
lam_B = np.sqrt(D_B / gam_s)
Ly = p["box"] * lam_B
print(f"AFM spin: chi {chi:.5e}, D {D_B:.5f}, l {l:.3f}, tau_s {1 / gam_s:.1f}, lambda {lam_B:.3f}, box {Ly:.1f}")
wg = WG.WignerGrid(afm, N=N, shift=0.5)
sol = WG.WignerSolver(wg, T, tau=1 / Gam, conserved=[("spin", gam_s)])
nmax = int(np.ceil(p["ql_max"] * Ly / (2 * np.pi * l)))
ns = np.arange(-nmax, nmax + 1)
qs = np.stack([np.zeros(len(ns)), 2 * np.pi * ns / Ly], -1)
s_q = sol.responses(qs, 0.0, "injection:spin", (("density", "spin"),))[:, 0]
r.close("4. uniform injection: gamma_s s(q = 0) / chi (Boltzmann closed form)", s_q[nmax].real * gam_s, chi,
        rtol=1e-10, source="Mermin relaxation: spin relaxes at gamma_s only")


def D_wigner(solver, qq=2e-3):
    f = lambda s: (chi / solver.solve(s * EY, 0.0, "injection:spin").density("spin").real - gam_s) / s ** 2
    return richardson(f, qq)


D_pin = D_wigner(WG.WignerSolver(wg, T, tau=1 / Gam, coherences=WG.CoherenceRTA(tau=1e-6),
                                 conserved=[("spin", gam_s)]))
r.close("4. D (coherences pinned to local equilibrium) / Boltzmann sigma/chi", D_pin, D_B, rtol=1e-5,
        source="populations = Boltzmann equation")
corr = []
for G in p["gammas_coh"]:
    D_BG = sigma_B * Gam / G / chi
    gs = D_BG / (p["ratio"] * np.sqrt(D_BG / G)) ** 2
    sG = WG.WignerSolver(wg, T, tau=1 / G, conserved=[("spin", gs)])
    f = lambda s: (chi / sG.solve(s * EY, 0.0, "injection:spin").density("spin").real - gs) / s ** 2
    corr.append(richardson(f, 2e-3) / D_BG - 1)
    r.close(f"4. coherence correction to D, Gamma = {G:g}: D_Wigner / D_Boltzmann - 1", corr[-1], corr[-1],
            source="interband coherences (this work)")
r.close("4. coherence correction ratio Gamma = 0.4 / 0.2 (Gamma^2 law: 4)", corr[2] / corr[1], 4.0, rtol=0.1,
        source="(Gamma / 2E)^2 scaling of the interband term")
D_W = D_B * (1 + corr[1]) if abs(Gam - p["gammas_coh"][1]) < 1e-12 else D_wigner(sol)

y = np.linspace(0, Ly / 2, 601)
s_y = np.real(WG.profile(qs, s_q / Ly, np.stack([np.zeros_like(y), y], -1)))
s_diff = chi / (2 * np.sqrt(D_B * gam_s)) * np.cosh((Ly / 2 - y) / lam_B) / np.sinh(Ly / (2 * lam_B))   # + images
sel = (y > 3 * l) & (y < 3 * lam_B)
lam_fit = -1 / np.polyfit(y[sel], np.log(s_y[sel]), 1)[0]
lam_W = np.sqrt(D_W / gam_s)
r.close(f"4. decay length (fit {3 * l:.0f} < y < {3 * lam_B:.0f}) / sqrt(D tau_s), Boltzmann D", lam_fit, lam_B,
        rtol=pick(0.01, 0.02), source="Cornelissen et al. 2016; Zhang and Cheng 2021: lambda = sqrt(D tau_s)")
r.close("4. decay length / sqrt(D_Wigner tau_s)", lam_fit, lam_W, rtol=pick(0.01, 0.02),
        source="ballistic corrections O((l/lambda)^2)")

# open-edge spin Nernst accumulation (Zhang and Cheng, Eq. 8) with the coefficients of the Wigner solution
linA = R.linear(g, T, "spin", "gradient")
alpha_tr, alpha_loc = -linA["hall"] / g.cell_area, -linA["hall_local"] / g.cell_area     # j^Q_y = alpha d_xT
W = p["width"] * lam_B
magW = EA.MagnonSpinTransport.from_length(alpha_tr, D_W * chi, chi, lam_fit)
magB = EA.MagnonSpinTransport.from_length(alpha_tr, sigma_B, chi, lam_B)
ye = np.linspace(-W / 2, W / 2, 201)
edgeW, edgeB = EA.open_edge_profile(magW, W, 1.0, ye), EA.open_edge_profile(magB, W, 1.0, ye)
r.close("4. edge spin accumulation s(W/2), W = 3 lambda: Wigner coefficients / Boltzmann", edgeW[-1] / edgeB[-1], 1.0,
        rtol=0.05, source="Zhang and Cheng 2021, Eq. 8 (coherence correction to D included)")
r.true("4. the transport alpha (with dM/dT) and the local one have opposite signs here", alpha_tr * alpha_loc < 0,
       detail=f"{alpha_tr:.3e} vs {alpha_loc:.3e}", source="the edge accumulation follows the transport current")
# in an infinite homogeneous medium the Hall current of a temperature field has no divergence: no accumulation
qy = 2 * np.pi / Ly
ds = (sol.solve(np.array([1e-5, qy]), 0.0).density("spin", deviation=True)
      - sol.solve(np.array([-1e-5, qy]), 0.0).density("spin", deviation=True)) / 2e-5
scale = chi * abs(alpha_loc) * qy / (sigma_B * qy ** 2 + gam_s * chi)
r.close("4. infinite medium, T = x cos(q y): |d s/d q_x| / (accumulation of a Hall current with a divergence)",
        abs(ds) / scale, 0.0, atol=1e-2, source="div(z x grad T) = 0: edges are needed (next round)")
print(f"spin ({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 4, figsize=(13.0, 3.1))
ax = axs[0]
yrow, rows1, rowsW, Ny = tor
ax.plot(yrow, rows1, "o", color=MUTED, ms=3, label="closed ribbon (real space)")
ax.plot(yrow, rowsW, "-", color=COLOR["heat"], lw=1.2, label=r"Wigner, $\pm q$")
ax.set_xlabel("y"); ax.set_ylabel(r"$j^E_x$ per $g$"); ax.legend(fontsize=7)
ax.set_title(f"(a) torus, $T = T_0 + g\\,\\sin(qy)/q$, $N_y$ = {Ny}", fontsize=9)
ax = axs[1]
yrow, rows1, bulk, tau_r = rib_plot
ax.plot(yrow, rows1, "o", color=MUTED, ms=3, label="open ribbon (real space)")
ax.axhline(bulk, color=COLOR["heat"], lw=1.2, label="bulk, Wigner $O(q)$")
ax.set_ylim(-4 * abs(bulk), 4 * abs(bulk))
ax.set_xlabel("y"); ax.set_ylabel(r"$j^E_x$ per $\partial_y T$"); ax.legend(fontsize=7)
ax.set_title(fr"(b) open ribbon, $\tau$ = {tau_r:g}", fontsize=9)
ax = axs[2]
qp = qs[nmax + 1:, 1]
ax.loglog(qp * l, s_q[nmax + 1:].real, "-", color=COLOR["spin"], label="Wigner (coherences)")
ax.loglog(qp * l, chi / (D_B * qp ** 2 + gam_s), "--", color=MUTED, label=r"diffusion $\chi/(Dq^2 + 1/\tau_s)$")
ax.set_xlabel(r"$q\,l$"); ax.set_ylabel(r"$s(q)$ per injected spin"); ax.legend(fontsize=7)
ax.set_title("(c) spin response to injection", fontsize=9)
ax = axs[3]
ax.semilogy(y / lam_B, s_y, "-", color=COLOR["spin"], label="Wigner")
ax.semilogy(y / lam_B, s_diff, "--", color=MUTED, label=r"$e^{-|y|/\lambda}$, $\lambda = \sqrt{D\tau_s}$")
ax.set_xlabel(r"$y/\lambda$"); ax.set_ylabel("spin accumulation"); ax.legend(fontsize=7)
ax.set_title(fr"(d) line source, $\lambda/l$ = {p['ratio']:g}", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_65_wigner_interband_coherences", out)
r.finish()
