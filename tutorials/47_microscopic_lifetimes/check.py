"""Tutorial 47: microscopic lifetimes tau_n(k) of magnons in the Neel antiferromagnet on the honeycomb lattice
(qinetic.engines.lifetimes, impurity, responses).  Checks:
  * Gilbert damping in linear spin-wave theory, 1/tau = 2 alpha E (|u|^2 + |v|^2), against the eigenvalues of the
    damped linearized LLG equation lambda (1 + i alpha eta) t = K t (T. L. Gilbert, IEEE Trans. Magn. 40, 3443
    (2004)); at k = 0 the exchange-enhanced Gamma = alpha A_0 of antiferromagnets (A. Kamra, R. E. Troncoso,
    W. Belzig and A. Brataas, PRB 98, 184402 (2018));
  * Born rates of site impurities with para-unitary (Colpa) amplitudes: the Fermi golden rule with rank-1 matrix
    elements, 2 pi n V0^2 sum_o |t_o|^2 rho_o(E), rho_o from an independent diagonalization (bogoliubov_modes);
  * kappa_xx and the second-order (nonlinear) heat current with tau_n(k) from impurities + Gilbert damping: the
    kinetic engine (responses.linear / second_order with tau) against the Boltzmann sums with finite-difference
    velocities; a constant tau fitted to kappa_xx versus the k-dependent tau in the tau^2 (Drude) term;
  * Matthiessen versus the full Boltzmann equation: normal (momentum-conserving) processes in the Callaway model
    (J. Callaway, Phys. Rev. 113, 1046 (1959)) against Callaway's formula, and the deviation from Matthiessen's rule
    of impurities + Gilbert damping (resistivities do not add: rho >= rho_1 + rho_2, Ziman, Electrons and Phonons
    (1960), Sec. 9.14);
  * the other sections of the tutorial (check_electron_phonon.py, check_phonon.py, check_frohlich_drag.py,
    check_extrinsic_bdg.py), run as separate scripts when present.
Conventions: hbar = k_B = 1, kappa per unit area (k_B^2/hbar), J_a = -kappa_ab d_b T,
j_c = -sum kappa^(2)_{c;ab} d_aT d_bT.  Writes docs/images/tutorial_47_microscopic_lifetimes.png."""
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, run_subscripts, save_figure, style  # noqa: E402

from qinetic.engines import impurity as IM                    # noqa: E402
from qinetic.engines import lifetimes as LT                   # noqa: E402
from qinetic.engines import responses as RS                   # noqa: E402
from qinetic.engines.interspecies import bogoliubov_modes     # noqa: E402
from qinetic.engines.kinetic import QKTGrid                   # noqa: E402
from qinetic.inputs import config as C                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_47")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 47: microscopic lifetimes of Neel-antiferromagnet magnons (impurities, Gilbert damping, "
           "normal processes)")

p = cfg["lifetimes"]
N, sig = p["N"], p["sigma"]
model = C.model_from_config(cfg)
Ts = cfg["calculation"]["temperatures"]
Ac = model.lattice.cell_area
g = QKTGrid(model, N=N)
eta = np.asarray(g.eta, float)
eta = eta if eta.ndim == 2 else np.diag(eta)

# ------------------------------------------------------------------ 1. Gilbert damping against the damped LLG
a_chk = p["alpha_llg_check"]
ours = LT.gilbert_rates(g, a_chk)
lam = np.linalg.eigvals(np.linalg.inv(np.eye(g.d) + 1j * a_chk * eta) @ g.K)
lam = np.take_along_axis(lam, np.argsort(-lam.real, axis=-1), -1)          # columns ordered as g.L (descending)
ref_llg = -2 * lam.imag
dev = float(np.max(np.abs(ours / ref_llg - 1)))
r.close(f"Gilbert, alpha = {a_chk:g}: max |1/tau / 2(-Im lambda_LLG) - 1| over the grid", dev, 0.0, atol=10 * a_chk,
        source="damped LLG, first order in alpha")
A0 = float(np.real(model.H(np.zeros((1, 2)))[0, 0, 0]))
E0 = float(g.L[0, 0, 0])
r.close("Gilbert, k = 0: Gamma / alpha", ours[0, 0, 0] / (2 * a_chk), A0, rtol=1e-9,
        source="Gamma = alpha A_0, Kamra et al. 2018")
print(f"k = 0: E_0 = {E0:.5f} J, A_0 = {A0:.5f} J: exchange enhancement of the damping A_0/E_0 = {A0 / E0:.3f}")

# ------------------------------------------------------------------ 2. Born rates of site impurities
st = LT.grid_states(model, N, (0.0, np.inf), sig)
imps = IM.site_impurities(model, p["impurity_density"], p["V0"])
gil = LT.GilbertDamping(p["alpha"])
life = LT.Lifetimes(st, {"impurity A": imps[0], "impurity B": imps[1], "gilbert": gil})
rates = life.rates()
rimp = rates["impurity A"] + rates["impurity B"]
# reference: rank-1 matrix elements Gamma_XX' = conj(t_o(X)) t_o(X'), so 1/tau = 2 pi n V0^2 sum_o |t_o|^2 rho_o(E)
Eb, ub, wb, _, _ = bogoliubov_modes(model, g.k.reshape(-1, 2))                # independent diagonalization
w2 = np.abs(ub) ** 2 + np.abs(wb) ** 2                                        # (M, d, nb) weight of site o
Ex, ux, wx, _, _ = bogoliubov_modes(model, st.k)
kind = np.where(np.linalg.norm(st.u, axis=1) > 0, 0, 1)                      # band 0: alpha, 1: beta magnon
idx = np.arange(st.P)
assert np.allclose(Ex[idx, kind], st.E, rtol=1e-9)
tX = np.abs(ux[idx, :, kind]) ** 2 + np.abs(wx[idx, :, kind]) ** 2          # (P, d)
ref_imp = np.zeros(st.P)
for b in (0, 1):                     # S^z is conserved: an alpha magnon scatters into alpha magnons only
    sel = kind == b
    x = st.E[sel, None] - Eb[:, b][None, :]
    delta = np.where(np.abs(x) < 5 * sig, np.exp(-0.5 * (x / sig) ** 2) / (np.sqrt(2 * np.pi) * sig), 0.0)
    rho = delta @ w2[:, :, b] / N ** 2                                       # sum_X' |t_o(X')|^2 delta(E - E')
    ref_imp[sel] = 2 * np.pi * p["impurity_density"] * p["V0"] ** 2 * np.sum(tX[sel] * rho, axis=1)
r.close("Born rate of site impurities: max relative deviation", float(np.max(np.abs(rimp / ref_imp - 1))), 0.0,
        atol=1e-8, source="golden rule, rank-1 matrix elements")
alpha_m = np.linalg.norm(st.u, axis=1) > 0
G = imps[0].amplitudes(st)
r.close("S^z conservation: max |Gamma_(alpha, beta)|", float(np.max(np.abs(G[np.ix_(alpha_m, ~alpha_m)]))), 0.0,
        atol=0.0, source="reduced (a, b^dag) basis")

# ------------------------------------------------------------------ 3. transport times on the grid
tau_tr = life.on_grid(full=True)
tau_qp = life.on_grid(full=False)
bad = ~(np.isfinite(tau_tr) & (tau_tr > 0))
tau_k = np.where(bad, tau_qp, tau_tr)          # tau^tr = psi.v/|v|^2 is undefined where v = 0 (k = Gamma)
print(f"transport times: {int(bad.sum())} grid columns with v = 0 take the quasiparticle time")


def bands(k):
    """Signed energies of K = eta H, descending (the column order of the grid), by direct diagonalization."""
    lam = np.linalg.eigvals(np.einsum("ij,...jk->...ik", eta, model.H(k))).real
    return -np.sort(-lam, axis=-1)


h = 1e-5
vfd = [(bands(g.k + h * e) - bands(g.k - h * e)) / (2 * h) for e in np.eye(2)]
L = g.L
meas = g.meas


def boltzmann_kxx(T, tau):
    """kappa_xx = sum_n int d^2k/(2pi)^2 L v_x^2 tau dw/dT, w = 1/(e^{L/T} - 1) (signed energies: both columns)."""
    xx = L / T
    w = 1 / np.expm1(xx)
    return float(np.sum(L * vfd[0] ** 2 * tau * w * (1 + w) * xx / T)) * meas


def boltzmann_k2(T, tau):
    """kappa^(2)_{c;ab} (tau^2 term) = -sum int L v_c v_a v_b tau^2 d^2w/dT^2 (g2 = tau^2 (v.grad T)^2 d_T^2 f0)."""
    xx = L / T
    w = 1 / np.expm1(xx)
    d2w = w * (1 + w) * (xx / T ** 2) * ((1 + 2 * w) * xx - 2)
    out = np.zeros((2, 2, 2))
    for c in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                out[c, a, b] = -float(np.sum(L * vfd[c] * vfd[a] * vfd[b] * tau ** 2 * d2w)) * meas
    return out


res = {}
for T in Ts:
    lin = RS.linear(g, T, "heat", "gradient", tau=tau_k)
    s2 = RS.second_order(g, T, "heat", "gradient", tau=tau_k)
    kx = lin["drude_xx_tau"] / Ac
    coef = lin["drude_xx"] / Ac                                               # per unit tau
    full = life.conductivity(T, "heat")
    res[T] = dict(kxx=kx, coef=coef, kyy=lin["drude_tau"][1, 1] / Ac, full=full[0, 0],
                  rta=life.conductivity(T, "heat", full=False)[0, 0],
                  k2=s2["tau"][2] / Ac, k2coef=s2[2] / Ac, k0=s2["tau"][0] / Ac, k0coef=s2[0] / Ac,
                  k1=s2["tau"][1] / Ac)
    r.close(f"T = {T:g}: kappa_xx with tau_n(k), engine vs Boltzmann sum", kx, boltzmann_kxx(T, tau_k), rtol=1e-6,
            source="finite-difference velocities")
    r.close(f"T = {T:g}: kappa_yy / kappa_xx (C3)", res[T]["kyy"] / kx, 1.0, rtol=1e-8, source="C3")
    bk2 = boltzmann_k2(T, tau_k)
    sc = np.max(np.abs(bk2))
    r.close(f"T = {T:g}: kappa^(2) tau^2 term with tau_n(k), max deviation / max", float(np.max(np.abs(
        res[T]["k2"] - bk2))) / sc, 0.0, atol=1e-6, source="Boltzmann, tau^2 (v.grad T)^2 d_T^2 f0")
    r.close(f"T = {T:g}: kappa_xx, full Boltzmann solution / Matthiessen rates (RTA)", res[T]["full"] / res[T]["rta"],
            1.0, rtol=1e-3, source="point impurities: isotropic, no vertex correction")
    r.close(f"T = {T:g}: kappa_xx with a constant tau = 1: linear()['drude_xx'] / A_c", LT.drude_tensor(g, T, 1.0)[0, 0],
            coef, rtol=1e-9, source="drude_tensor")
# the largest component of the tau^2 tensor (C3: one independent element per orientation)
c2 = np.unravel_index(np.argmax(np.abs(res[Ts[0]]["k2coef"])), (2, 2, 2))
lab2 = "xy"[c2[0]] + ";" + "xy"[c2[1]] + "xy"[c2[2]]
print(f"\nkappa per unit area (k_B^2/hbar); tau-bar = kappa_xx[tau_n(k)] / kappa_xx[tau = 1]; component kappa^(2)_{lab2}")
print(f"{'T':>5} {'kxx tau(k)':>11} {'kxx full':>11} {'kxx RTA':>11} {'tau-bar':>9} {'k2 tau(k)':>11} "
      f"{'tau-bar^2 k2':>12} {'ratio':>7} {'k0 tau(k)':>11} {'k0 const':>11}")
for T in Ts:
    q = res[T]
    tb = q["kxx"] / q["coef"]
    q["taubar"] = tb
    q["ratio2"] = q["k2"][c2] / (tb ** 2 * q["k2coef"][c2])
    q["ratio0"] = q["k0"][c2] / q["k0coef"][c2]
    print(f"{T:5.2f} {q['kxx']:11.4e} {q['full']:11.4e} {q['rta']:11.4e} {tb:9.3f} {q['k2'][c2]:11.4e} "
          f"{tb ** 2 * q['k2coef'][c2]:12.4e} {q['ratio2']:7.3f} {q['k0'][c2]:11.4e} {q['k0coef'][c2]:11.4e}")
r.true("kappa^(2) Drude: a constant tau fitted to kappa_xx misses the tau_n(k) result by > 5 %",
       max(abs(res[T]["ratio2"] - 1) for T in Ts) > 0.05,
       detail=f"ratio {min(res[T]['ratio2'] for T in Ts):.3f} .. {max(res[T]['ratio2'] for T in Ts):.3f}",
       source="tau_n(k) of impurities + Gilbert")

# ------------------------------------------------------------------ 4. Matthiessen versus the full solution
pc = p["callaway"]
Tc, ac = pc["T"], pc["alpha"]
gilc = LT.GilbertDamping(ac)
gR = gilc.rates(st)
mw = st.m * st.weights(Tc)
kmom = st.momentum()
X = st.E / Tc


def callaway(gN):
    """Callaway's formula (Callaway 1959), general rates: psi = tau_c (X v + gN k.c), tau_c = 1/(gN + gR),
    (G - gN M) c = <k, tau_c X v>, G = <k, k>, M = <k, tau_c k> in the metric m (-df0/dE) gN.  Returns kappa_xx."""
    tc = 1 / (gN + gR)
    if gN == 0:
        ps = tc * X * st.v[:, 0]
    else:
        w = mw * gN
        Gm = kmom.T @ (w[:, None] * kmom)
        M = kmom.T @ ((w * tc)[:, None] * kmom)
        cvec = np.linalg.solve(Gm - gN * M, kmom.T @ (w * tc * X * st.v[:, 0]))
        ps = tc * (X * st.v[:, 0] + gN * kmom @ cvec)
    return float(np.sum(mw * st.E * st.v[:, 0] * ps))


cal = {}
gbar = float(np.sum(mw * st.E ** 2 * st.v[:, 0] ** 2 * gR) / np.sum(mw * st.E ** 2 * st.v[:, 0] ** 2))
for gN in pc["gamma_N"]:
    ch = {"gilbert": gilc} if gN == 0 else {"normal": LT.NormalProcesses(gN, Tc), "gilbert": gilc}
    lc = LT.Lifetimes(st, ch)
    kf, kr = lc.conductivity(Tc, "heat")[0, 0], lc.conductivity(Tc, "heat", full=False)[0, 0]
    li = LT.Lifetimes(st, dict(ch, **{"impurity A": imps[0], "impurity B": imps[1]}))
    kfi, kri = li.conductivity(Tc, "heat")[0, 0], li.conductivity(Tc, "heat", full=False)[0, 0]
    cal[gN] = dict(full=kf, rta=kr, ref=callaway(gN), full_imp=kfi, rta_imp=kri)
    r.close(f"Callaway, gamma_N = {gN:g}: kappa_xx full Boltzmann", kf, cal[gN]["ref"], rtol=1e-6,
            source="Callaway 1959")
print(f"\nnormal processes at T = {Tc:g} (Gilbert alpha = {ac:g}, thermal mean momentum-relaxing rate {gbar:.3e} J)")
print(f"{'gamma_N':>9} {'kappa full':>11} {'Matthiessen':>11} {'ratio':>8} {'+imp full':>11} {'+imp Matth.':>11} "
      f"{'ratio':>8}")
for gN, q in cal.items():
    print(f"{gN:9.4f} {q['full']:11.4e} {q['rta']:11.4e} {q['full'] / q['rta']:8.2f} {q['full_imp']:11.4e} "
          f"{q['rta_imp']:11.4e} {q['full_imp'] / q['rta_imp']:8.2f}")
gmax = max(pc["gamma_N"])
r.true(f"Matthiessen underestimates kappa_xx with normal processes (gamma_N = {gmax:g})",
       cal[gmax]["full"] / cal[gmax]["rta"] > 10, detail=f"full / Matthiessen = {cal[gmax]['full'] / cal[gmax]['rta']:.1f}",
       source="momentum conservation")
# deviation from Matthiessen's rule: impurities + Gilbert (different energy dependence)
Tm = Tc
k_imp = LT.Lifetimes(st, {"impurity A": imps[0], "impurity B": imps[1]}).conductivity(Tm, "heat")[0, 0]
k_gil = LT.Lifetimes(st, {"gilbert": gil}).conductivity(Tm, "heat")[0, 0]
k_both = life.conductivity(Tm, "heat")[0, 0]
k_res = 1 / (1 / k_imp + 1 / k_gil)
k_rta = life.conductivity(Tm, "heat", full=False)[0, 0]
print(f"\nimpurities + Gilbert at T = {Tm:g}: kappa_imp {k_imp:.4e}, kappa_Gilbert {k_gil:.4e}, full {k_both:.4e}, "
      f"resistivities added {k_res:.4e} (ratio full/added {k_both / k_res:.3f}), Matthiessen rates (RTA) {k_rta:.4e}")
r.true("impurities + Gilbert: rho >= rho_imp + rho_Gilbert (full kappa below the added resistivities)",
       k_both <= k_res * (1 + 1e-9), detail=f"kappa_full / kappa_added = {k_both / k_res:.3f}", source="Ziman, Sec. 9.14")
print(f"\n({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(2, 2, figsize=(8.2, 6.2))
blue, orange = COLOR["spin"], COLOR["heat"]
# (a) rates versus energy
ax = axs[0, 0]
sub = slice(None, None, 3)
ax.plot(st.E[sub], rimp[sub], ".", color=blue, ms=2, label="site impurities (Born)")
ax.plot(st.E[sub], rates["gilbert"][sub], ".", color=orange, ms=2, label=rf"Gilbert, $\alpha$ = {p['alpha']:g}")
Ls = np.abs(L).reshape(-1)
ax.plot(Ls[::7], (p["alpha"] / a_chk) * ref_llg.reshape(-1)[::7], "x", color=MUTED, ms=3, label="damped LLG")
ax.plot(Ls[::7], 2 * p["alpha"] * Ls[::7], "-", color=MUTED, lw=0.8, label=r"$2\alpha E$ (ferromagnet)")
ax.set_xlabel(r"$E$ (J)"); ax.set_ylabel(r"$1/\tau$ (J/$\hbar$)")
ax.set_title("(a) mode-resolved rates", fontsize=9); ax.legend(fontsize=7)
# (b) kappa_xx versus T
ax = axs[0, 1]
Tf = np.array(Ts)
ax.plot(Tf, [res[T]["kxx"] for T in Ts], "o-", color=orange, ms=4, label=r"$\tau_n(\mathbf{k})$ (transport times)")
ax.plot(Tf, [res[T]["full"] for T in Ts], "s", color=INK, ms=4, mfc="none", label="full Boltzmann solution")
tb0 = res[Ts[0]]["taubar"]
ax.plot(Tf, [tb0 * res[T]["coef"] for T in Ts], "--", color=MUTED, label=rf"constant $\tau$ = {tb0:.1f}")
ax.plot(Tf, [res[T]["rta"] for T in Ts], ":", color=blue, label="Matthiessen rates (RTA)")
ax.set_xlabel(r"$k_BT$ (J)"); ax.set_ylabel(r"$\kappa_{xx}$ ($k_B^2/\hbar$)")
ax.set_title("(b) linear: impurities + Gilbert", fontsize=9); ax.legend(fontsize=7)
# (c) nonlinear: tau(k) vs a constant tau fitted to kappa_xx
ax = axs[1, 0]
ax.plot(Tf, [res[T]["ratio2"] for T in Ts], "o-", color=orange, ms=4, label=r"$\tau^2$ (Drude) term")
ax.plot(Tf, [res[T]["ratio0"] for T in Ts], "s--", color=INK, ms=4, label=r"$\tau^0$ (intrinsic) term")
ax.axhline(1.0, color=MUTED, lw=0.8)
ax.set_xlabel(r"$k_BT$ (J)")
ax.set_ylabel(r"$\kappa^{(2)}[\tau_n(\mathbf{k})]\,/\,\kappa^{(2)}[\bar\tau]$")
ax.set_title(rf"(c) nonlinear $\kappa^{{(2)}}_{{{lab2}}}$, $\bar\tau$ fitted to $\kappa_{{xx}}$", fontsize=9)
ax.legend(fontsize=7)
# (d) Matthiessen versus full with normal processes
ax = axs[1, 1]
gNs = np.array([gN for gN in pc["gamma_N"] if gN > 0])
ax.plot(gNs / gbar, [cal[gN]["ref"] / cal[gN]["rta"] for gN in gNs], "-", color=MUTED, lw=1.1, label="Callaway formula")
ax.plot(gNs / gbar, [cal[gN]["full"] / cal[gN]["rta"] for gN in gNs], "o", color=orange, ms=4,
        label="Gilbert + normal")
ax.plot(gNs / gbar, [cal[gN]["full_imp"] / cal[gN]["rta_imp"] for gN in gNs], "s", color=blue, ms=4,
        label="Gilbert + normal + impurities")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$\gamma_N / \bar\gamma_R$"); ax.set_ylabel(r"$\kappa_{xx}^{\rm full} / \kappa_{xx}^{\rm Matthiessen}$")
ax.set_title(rf"(d) normal processes, $k_BT$ = {Tc:g} J", fontsize=9); ax.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_47_microscopic_lifetimes", out)

# ------------------------------------------------------------------ the electron-phonon and phonon sections
for script, what in (("check_electron_phonon.py", "electron-phonon section"), ("check_phonon.py", "phonon section"),
                     ("check_frohlich_drag.py", "Frohlich / drag section"),
                     ("check_extrinsic_bdg.py", "extrinsic Hall of Bogoliubov magnons"),
                     ("check_channels.py", "scattering channels section"),
                     ("check_extrinsic_q0.py", "extrinsic tau^0 second-order section"),
                     ("check_extrinsic_beyond_born.py", "extrinsic beyond Born section"),
                     ("check_afm_four_magnon.py", "four-magnon AFM section"),
                     ("check_afm_sigma_model.py", "four-magnon AFM: sigma-model and Harris et al. limits"),
                     ("check_lattice_drag.py", "phonon drag with lattice phonons"),
                     ("check_efield_nonlinear.py", "electric field, field-corrected collision integral"),
                     ("check_efield_second_order.py", "second-order electric response of a tilted cone"),
                     ("check_drag_couplings.py", "flexural, optical, screened and magnon drag couplings"),
                     ("check_efield_constant_tau.py", "tilted Dirac cone: Born versus relaxation-time collisions"),
                     ("check_flexural.py", "flexural section")) if run_subscripts() else ():
    path = os.path.join(HERE, script)
    if not os.path.exists(path):
        continue
    print(f"\n==================== {script}")
    sys.stdout.flush()
    rc = subprocess.call([sys.executable, path] + sys.argv[1:2])
    r.true(f"{what} ({script})", rc == 0, detail="all checks pass" if rc == 0 else f"exit code {rc}",
           golden=False)                    # the sub-scripts store their own golden rows
r.finish()
