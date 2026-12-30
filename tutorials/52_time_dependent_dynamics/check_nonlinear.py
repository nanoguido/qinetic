"""Tutorial 52, nonlinear section: the full (nonlinear) Boltzmann equation of interacting bosons in real time.

  5. Antiferromagnetic magnons (Neel honeycomb AFM of examples/afm_honeycomb.toml: S = 1, J = 1, Kane-Mele D2 = 0.3,
     easy axis K = -0.1; Bogoliubov alpha (S^z = -1) and beta (S^z = +1) magnons) with the four-magnon Born processes
     of magnon_interactions.AntiferromagnetQuartic (time_dependent.afm_four_magnon_processes).  A pump adds alpha
     magnons.  The 2-2 processes conserve N_alpha and N_beta exactly: the populations reach a Bose-Einstein state
     with two chemical potentials mu_alpha != mu_beta.  The 1-3 processes (alpha <-> alpha alpha beta) conserve only
     S^z = N_beta - N_alpha: the final state has one chemical potential, mu_beta = -mu_alpha (conjugate to S^z).
  6. Phonons (in-plane phonons of the square lattice, cubic bond anharmonicity; the model of section 1) with the
     three-phonon processes of phonon_scattering.ThreePhononTriples (time_dependent.three_phonon_processes).  Normal
     processes conserve energy and crystal momentum: a hot, drifting population relaxes to a drifting Planck
     distribution n = 1/(e^{(w - u.q)/T} - 1).  Umklapp processes then relax the drift.  With fast normal and slow
     umklapp processes this is Callaway's two-step picture (J. Callaway, Phys. Rev. 113, 1046 (1959)) and the
     hydrodynamic window of phonons (R. A. Guyer and J. A. Krumhansl, Phys. Rev. 148, 766 (1966); A. Cepellotti,
     G. Fugallo, L. Paulatto, M. Lazzeri, F. Mauri and N. Marzari, Nat. Commun. 6, 6400 (2015)): the drift outlives
     every single-phonon lifetime and decays at the rate of momentum loss <q, C_U q> / <q, W q> of the linearized
     umklapp operator.
Checks: conservation laws to machine precision, H theorem (entropy production >= 0), linearization = the collision
operators of the package (process_matrix, ThreePhononTriples.matrix) and their LinearBoltzmann rates, generalized
Gibbs end states fixed by the conserved quantities, and the hydrodynamic drift decay rate.
Writes docs/images/tutorial_52_nonlinear_dynamics.png."""
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style, pick  # noqa: E402

from qinetic.engines import channels as CH                    # noqa: E402
from qinetic.engines import lifetimes as LT                   # noqa: E402
from qinetic.engines import magnon_interactions as MI         # noqa: E402
from qinetic.engines import phonon_scattering as PS           # noqa: E402
from qinetic.engines import time_dependent as TD              # noqa: E402
from qinetic.models.lattice import preset                     # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_52")
cfg = inputs(HERE)
p = cfg.get("nonlinear", {})
t0 = time.time()
r = Report("Tutorial 52 (nonlinear): AFM magnons and phonons with the full collision integrals")


def stamp(what):
    print(f"[{time.time() - t0:7.1f} s] {what}", flush=True)


def rel_drift(x):
    x = np.asarray(x, float)
    return float(np.max(np.abs(x - x[0])) / max(np.max(np.abs(x)), 1e-300))


# ====================================================================== 5. antiferromagnetic magnons
pa = p.get("afm", {})
N, T, sig = pa.get("N", pick(8, 5)), pa.get("T", 0.7), pa.get("sigma", 0.3)
hc = MI.AntiferromagnetQuartic.honeycomb()
st = LT.grid_states(hc.quadratic_model(), N, (0.0, np.inf), sig, shift=0.0)
E, m, one = st.E, st.m, np.ones(st.P)
alpha = (hc.spin[st.grid[3]] < 0).astype(float)
beta = 1.0 - alpha
Sz = beta - alpha
Q2 = np.c_[alpha, beta]

# linearization at equilibrium = the process matrix of magnon_interactions and its LinearBoltzmann rates
pr = TD.afm_four_magnon_processes(hc, st, processes=("2-2", "1-3"), balance_T=T)
neq = MI.bose(E, T)
W = neq * (1 + neq)
Clin = TD.linearized_operator(pr, neq, one).toarray()
Cref = hc.process_matrix(st, T, sig, processes=("2-2", "1-3", "3-1"))
r.close("AFM: linearized nonlinear processes / AntiferromagnetQuartic.process_matrix, max |diff| / max",
        float(np.abs(Clin - Cref).max() / np.abs(Cref).max()), 0.0, atol=1e-11, source="golden rule, one entry per process")
life = LT.Lifetimes(st, {"4m": CH.FourMagnonChannel(hc, T, processes=("2-2", "1-3", "3-1"))}, T=T)
lr = np.sort(TD.LinearBoltzmann.from_lifetimes(life, mode="eigen").rates)
mr = np.sort(TD.LinearBoltzmann(Clin, W, mode="eigen").rates)
r.close("AFM: relaxation rates of the linearization / LinearBoltzmann.from_lifetimes(FourMagnonChannel), max dev",
        float(np.max(np.abs(mr - lr)) / lr.max()), 0.0, atol=1e-10, source="LinearBoltzmann")
nb = TD.NonlinearBoltzmann(E, one, m)
for x in pr:
    nb.add(x)
h = 1e-7
Jcols = [(nb.derivative(neq + h * W * np.eye(st.P)[j]) - nb.derivative(neq - h * W * np.eye(st.P)[j])) / (2 * h)
         for j in (0, st.P // 3, 2 * st.P // 3)]
jdev = max(float(np.max(np.abs(c + Clin[:, j]))) for c, j in zip(Jcols, (0, st.P // 3, 2 * st.P // 3)))
r.close("AFM: numerical Jacobian of the nonlinear dynamics = -C W^-1 (three columns), max dev / max C",
        jdev / np.abs(Clin).max(), 0.0, atol=1e-6, source="linearization")
stamp("5 linearization")

# stage 1: pumped alpha magnons, 2-2 processes only
n0 = neq + pa.get("pump_amp", 0.3) * alpha * np.exp(-0.5 * ((E - pa.get("pump_E", 2.0)) / pa.get("pump_width", 0.3)) ** 2)
Tg1, mug1 = TD.gibbs_fit(E, n0, 1.0, Q2, m)                     # Gibbs state with the initial E, N_alpha, N_beta
p22 = TD.afm_four_magnon_processes(hc, st, processes=("2-2",), balance_T=Tg1)
nb1 = TD.NonlinearBoltzmann(E, one, m)
nb1.add(p22[0])
lin1 = TD.LinearBoltzmann(TD.linearized_operator(p22, MI.bose(E, Tg1), one), MI.bose(E, Tg1) * (1 + MI.bose(E, Tg1)),
                          mode="eigen")
rate1 = float(np.median(lin1.rates[lin1.rates > 0]))
t1 = np.linspace(0.0, pa.get("t1", 60.0) / rate1, 61)
n1 = nb1.evolve(n0, t1, rtol=1e-10, atol=1e-14, method="LSODA")
for name, q in (("N_alpha", alpha), ("N_beta", beta), ("S^z", Sz)):
    r.close(f"AFM 2-2: {name} conserved, max |X(t) - X(0)| / |X|", rel_drift(n1 @ (m * q)), 0.0, atol=1e-12,
            source="2-2 processes")
sig1 = np.array([nb1.entropy_production(x) for x in n1])
r.true("AFM 2-2: entropy production >= 0 (H theorem)", bool(np.all(sig1 >= -1e-15 * sig1.max())),
       f"min {sig1.min():.1e}", source="Boltzmann H theorem")
T1, mu1 = TD.gibbs_fit(E, n1[-1], 1.0, Q2, m)
dev1 = float(np.max(np.abs(n1[-1] - TD.gibbs_occupation(E, 1.0, T1, mu1, Q2))) / np.max(n1[-1]))
r.close("AFM 2-2: end state = Bose-Einstein with mu_alpha, mu_beta, max |n - n_G| / max n", dev1, 0.0, atol=1e-4,
        source="Bose-Einstein end point (two potentials)")
r.true("AFM 2-2: two different chemical potentials (alpha pumped)", mu1[0] - mu1[1] > 1e-2,
       f"mu_alpha = {mu1[0]:.4f}, mu_beta = {mu1[1]:.4f}", source="N_alpha, N_beta conserved")
r.close("AFM 2-2: T of the end state / T of the Gibbs state with the initial (E, N_alpha, N_beta)", T1, Tg1, rtol=1e-2,
        source="conservation (energy up to the delta width)")
r.close("AFM 2-2: mu_alpha - mu_beta of the end state / Gibbs prediction", mu1[0] - mu1[1], mug1[0] - mug1[1], rtol=3e-2,
        source="conservation (energy up to the delta width)")
stamp("5 stage 1")

# stage 2: add the 1-3 processes
pall = TD.afm_four_magnon_processes(hc, st, processes=("2-2", "1-3"), balance_T=T1,
                                    scale={"2-2": 1.0, "1-3": pa.get("scale_13", 1.0)})
nb2 = TD.NonlinearBoltzmann(E, one, m)
for x in pall:
    nb2.add(x)
W1 = MI.bose(E, T1) * (1 + MI.bose(E, T1))
lin2 = TD.LinearBoltzmann(TD.linearized_operator(pall, MI.bose(E, T1), one), W1, mode="eigen")
r.equal("AFM 2-2 + 1-3: S^z conserved, N_alpha and N_alpha + N_beta not (linearized operator)",
        (lin2.is_conserved(Sz, 1e-9), lin2.is_conserved(alpha, 1e-6), lin2.is_conserved(alpha + beta, 1e-6)),
        (True, False, False), source="1-3 processes")
rate2 = lin2.relaxation_rate(alpha + beta)                        # Rayleigh estimate of the slow stage (upper bound)
t2 = np.linspace(0.0, pa.get("t2", 40.0) / rate2, 61)
n2 = nb2.evolve(n1[-1], t2, rtol=1e-10, atol=1e-14, method="LSODA")
r.close("AFM 2-2 + 1-3: S^z conserved, max |S^z(t) - S^z(0)| / N", float(np.max(np.abs(n2 @ (m * Sz) - n2[0] @ (m * Sz))))
        / float(n2[0] @ m), 0.0, atol=1e-12, source="1-3 processes")
sig2 = np.array([nb2.entropy_production(x) for x in n2])
r.true("AFM 2-2 + 1-3: entropy production >= 0", bool(np.all(sig2 >= -1e-15 * sig2.max())), f"min {sig2.min():.1e}",
       source="Boltzmann H theorem")
fits2 = [TD.gibbs_fit(E, x, 1.0, Q2, m) for x in n2]
T2, mu2 = fits2[-1]
r.close("AFM 2-2 + 1-3: end state has one potential, |mu_alpha + mu_beta| / |mu_alpha - mu_beta|",
        abs(mu2[0] + mu2[1]) / abs(mu2[0] - mu2[1]), 0.0, atol=1e-3, source="S^z the only conserved charge")
Ts, mus = TD.gibbs_fit(E, n2[-1], 1.0, Sz[:, None], m)
dev2 = float(np.max(np.abs(n2[-1] - TD.gibbs_occupation(E, 1.0, Ts, mus, Sz[:, None]))) / np.max(n2[-1]))
r.close("AFM 2-2 + 1-3: end state = Bose-Einstein with mu S^z, max |n - n_G| / max n", dev2, 0.0, atol=1e-4,
        source="Bose-Einstein end point (one potential)")
# with the finite delta width the off-shell part of the processes exchanges energy with the balance reservoir at
# T_b = T1 (S - E/T_b never decreases): over the slow 1-3 stage the end state is the Gibbs state at T_b with the
# conserved S^z, not the one with the energy of n1
Sz_tot = float(n1[-1] @ (m * Sz))
Emin = float(np.min(E))
mu_pred = brentq(lambda x: float(TD.gibbs_occupation(E, 1.0, T1, [x], Sz[:, None]) @ (m * Sz)) - Sz_tot,
                 -0.999 * Emin, 0.999 * Emin)
r.close("AFM 2-2 + 1-3: T of the end state / balance temperature T_b", Ts, T1, rtol=2e-3,
        source="maximum of S - E/T_b at fixed S^z")
r.close("AFM 2-2 + 1-3: mu of the end state / mu of the Gibbs state at T_b with the conserved S^z", mus[0], mu_pred,
        rtol=1e-2, source="maximum of S - E/T_b at fixed S^z")
mu_t = np.array([f[1] for f in fits2])
late = slice(len(t2) // 2, None)
rate_mu = -np.polyfit(t2[late], np.log(np.abs(mu_t[late, 0] + mu_t[late, 1])), 1)[0]
# linearization at the end state: the slowest eigenmode that overlaps the pattern N_alpha + N_beta sets the late decay
lin_end = TD.LinearBoltzmann(TD.linearized_operator(pall, n2[-1], one), n2[-1] * (1 + n2[-1]), mode="eigen")
wgt = (lin_end.V.T @ (lin_end.W * (alpha + beta)[lin_end.active])) ** 2
rate_lin = float(np.min(lin_end.rates[(lin_end.rates > 0) & (wgt > 1e-6 * wgt.sum())]))
r.close("AFM 2-2 + 1-3: late decay rate of mu_alpha + mu_beta / slowest mode of the linearization overlapping "
        "N_alpha + N_beta", rate_mu, rate_lin, rtol=5e-2, source="linearized operator at the end state")
stamp("5 stage 2")
fig = dict(afm=dict(t1=t1 * rate1, t2=(t1[-1] + t2) * rate1, mu1=np.array([TD.gibbs_fit(E, x, 1.0, Q2, m)[1]
                                                                             for x in n1]),
                    mu2=mu_t, cons1=[n1 @ (m * q) for q in (alpha, beta, Sz)], cons2=[n2 @ (m * q) for q in (alpha, beta, Sz)]))

# ====================================================================== 6. phonons
pp = p.get("phonons", {})
lat = preset("square")
blocks = [(i, j, a, b, spring_block(d, kL=2.0)) for (i, j, a, b, d) in lat.shell(1)] + \
         [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in lat.shell(2)]
dyn = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
sp_ = PS.grid_states(dyn, pp.get("N", pick(9, 6)), sigma=pp.get("sigma", 0.3))
tr = PS.ThreePhononTriples(sp_, dyn, PS.cubic_bonds(dyn.lattice, {1: 6.0, 2: 3.0}))
Tp = pp.get("T", 1.0)
w, mp, onep, q = sp_.E, sp_.m, np.ones(sp_.P), sp_.q
n_eq = MI.bose(w, Tp)
Wp = n_eq * (1 + n_eq)
prN = TD.three_phonon_processes(tr, "normal", balance_T=Tp)
prU = TD.three_phonon_processes(tr, "umklapp", balance_T=Tp)
Cp = TD.linearized_operator([prN, prU], n_eq, onep).toarray()
Cp_ref = Wp[:, None] * tr.matrix(Tp, "all")
r.close("phonons: linearized processes / W ThreePhononTriples.matrix, max |diff| / max", float(np.abs(Cp - Cp_ref).max()
        / np.abs(Cp_ref).max()), 0.0, atol=1e-12, source="Chaput 2013 symmetric form")
chs = {"normal": PS.ThreePhononChannel(tr, processes="normal"), "umklapp": PS.ThreePhononChannel(tr, processes="umklapp")}
lr = np.sort(TD.LinearBoltzmann.from_phonons(sp_, chs, Tp, mode="eigen").rates)
mr = np.sort(TD.LinearBoltzmann(Cp, Wp, mode="eigen").rates)
r.close("phonons: relaxation rates of the linearization / LinearBoltzmann.from_phonons, max dev", float(np.max(np.abs(mr - lr))
        / lr.max()), 0.0, atol=1e-10, source="LinearBoltzmann")
stamp("6 linearization")

# relaxation to Planck (normal + umklapp, equal weight)
bump = pp.get("bump_amp", 0.3) * np.exp(-0.5 * ((w - pp.get("bump_E", 2.5)) / 0.3) ** 2)
n0p = n_eq + bump
Tg, _ = TD.gibbs_fit(w, n0p, 1.0, None, mp)
nbp = TD.NonlinearBoltzmann(w, onep, mp)
nbp.add(TD.three_phonon_processes(tr, "normal", balance_T=Tg))
nbp.add(TD.three_phonon_processes(tr, "umklapp", balance_T=Tg))
rN = tr.rates(Tg, "normal") + tr.rates(Tg, "umklapp")
rmed = float(np.median(rN[rN > 0]))
lin_all = TD.LinearBoltzmann(Cp, Wp, mode="eigen")
slow_p = float(np.min(lin_all.rates[lin_all.rates > 1e-6 * lin_all.rates.max()]))
tp = np.linspace(0.0, 30.0 / slow_p, 41)
npl = nbp.evolve(n0p, tp, rtol=1e-10, atol=1e-14, method="LSODA")
sigp = np.array([nbp.entropy_production(x) for x in npl])
r.true("phonons N + U: entropy production >= 0 (H theorem)", bool(np.all(sigp >= -1e-15 * sigp.max())),
       f"min {sigp.min():.1e}", source="Boltzmann H theorem")
TpE, _ = TD.gibbs_fit(w, npl[-1], 1.0, None, mp)
devp = float(np.max(np.abs(npl[-1] - MI.bose(w, TpE))) / np.max(npl[-1]))
r.close("phonons N + U: end state = Planck, max |n - n_P(T)| / max n", devp, 0.0, atol=1e-4, source="Planck end point")
r.close("phonons N + U: T of the end state / T of the Planck state with the initial energy", TpE, Tg, rtol=1e-2,
        source="energy conservation (up to the delta width)")
stamp("6 Planck")

# Callaway two-step: fast normal, slow umklapp
sU = pp.get("scale_U", 0.01)
u0 = pp.get("drift", 0.15)
n0c = TD.gibbs_occupation(w, 1.0, Tp, [u0, 0.0], q) + bump
Tc0, uc0 = TD.gibbs_fit(w, n0c, 1.0, q, mp)
nbc = TD.NonlinearBoltzmann(w, onep, mp)
nbc.add(TD.three_phonon_processes(tr, "normal", balance_T=Tc0))
nbc.add(TD.three_phonon_processes(tr, "umklapp", scale=sU, balance_T=Tc0))
nbn = TD.NonlinearBoltzmann(w, onep, mp)                                 # normal processes alone
nbn.add(TD.three_phonon_processes(tr, "normal", balance_T=Tc0))
CU = TD.linearized_operator([TD.three_phonon_processes(tr, "umklapp", scale=sU, balance_T=Tc0)], MI.bose(w, Tc0),
                            onep).toarray()
WU = MI.bose(w, Tc0) * (1 + MI.bose(w, Tc0))
gamma_P = TD.LinearBoltzmann(CU, WU, mode="eigen").relaxation_rate(q[:, 0])     # <q, C_U q> / <q, W q>
rNc = tr.rates(Tc0, "normal")
rN_med = float(np.median(rNc[rNc > 0]))
tc = np.r_[np.linspace(0.0, 20.0 / rN_med, 21), np.linspace(20.0 / rN_med, 4.0 / gamma_P, 41)[1:]]
nc = nbc.evolve(n0c, tc, rtol=1e-10, atol=1e-14, method="LSODA")
linN = TD.LinearBoltzmann(TD.linearized_operator([TD.three_phonon_processes(tr, "normal", balance_T=Tc0)],
                                                 MI.bose(w, Tc0), onep), WU, mode="eigen")
slowN = float(np.min(linN.rates[linN.rates > 0]))                       # slowest non-conserved mode of N processes
tn = np.linspace(0.0, 30.0 / slowN, 31)
nn = nbn.evolve(n0c, tn, rtol=1e-10, atol=1e-14, method="LSODA")
Pn = nn @ (mp[:, None] * q)
r.close("phonons N only: crystal momentum conserved, max |P(t) - P(0)| / |P|", float(np.max(np.abs(Pn - Pn[0])) /
        np.max(np.abs(Pn[0]))), 0.0, atol=1e-12, source="normal processes")
Tn, un = TD.gibbs_fit(w, nn[-1], 1.0, q, mp)
devn = float(np.max(np.abs(nn[-1] - TD.gibbs_occupation(w, 1.0, Tn, un, q))) / np.max(nn[-1]))
r.close("phonons N only: end state = drifting Planck 1/(e^{(w - u.q)/T} - 1), max |n - n_D| / max n", devn, 0.0,
        atol=2e-3, source="Callaway 1959 (drifting distribution)")
r.close("phonons N only: drift u of the end state / u of the Gibbs state with the initial (E, P)", un[0], uc0[0],
        rtol=2e-2, source="momentum and energy conservation")
Pc = nc @ (mp[:, None] * q)[:, 0]
late = tc > 1.0 / gamma_P
rate_P = -np.polyfit(tc[late], np.log(Pc[late]), 1)[0]
r.close("Callaway: late decay rate of P_x / <q, C_U q>/<q, W q> (hydrodynamic drift, umklapp/normal = scale_U)",
        rate_P, gamma_P, rtol=5e-2, source="Callaway 1959; Guyer-Krumhansl 1966")
r.true("Callaway: drift lifetime >> single-phonon lifetimes (hydrodynamic window, Cepellotti et al. 2015)",
       gamma_P < 0.05 * rN_med, f"Gamma_P / median Gamma_N = {gamma_P / rN_med:.2e}", source="Cepellotti 2015 (qualitative)")
devc = []
for x in nc:
    Tx, ux = TD.gibbs_fit(w, x, 1.0, q, mp)
    devc.append(np.max(np.abs(x - TD.gibbs_occupation(w, 1.0, Tx, ux, q))) / np.max(x))
devc = np.array(devc)
stamp("6 Callaway")
fig["ph"] = dict(t=tc, P=Pc / Pc[0], gP=gamma_P, rN=rN_med, dev=devc)

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
f, ax = plt.subplots(1, 3, figsize=(12.0, 3.6))
d = fig["afm"]
a = ax[0]
a.plot(d["t1"], d["mu1"][:, 0], color=COLOR["spin"], label=r"$\mu_\alpha$")
a.plot(d["t1"], d["mu1"][:, 1], "--", color=COLOR["spin"], label=r"$\mu_\beta$")
a.plot(d["t2"], d["mu2"][:, 0], color=COLOR["spin"])
a.plot(d["t2"], d["mu2"][:, 1], "--", color=COLOR["spin"])
a.axvline(d["t1"][-1], color=MUTED, lw=0.8)
a.axhline(0.0, color=MUTED, lw=0.6)
a.set_xlabel(r"$t\,\bar\Gamma_{2\text{-}2}$")
a.set_ylabel("chemical potential")
a.set_title("(a) AFM magnons: 2-2, then 2-2 + 1-3", fontsize=9)
a.legend(fontsize=7)
a = ax[1]
for (lab, ls), y1, y2 in zip(((r"$N_\alpha$", "-"), (r"$N_\beta$", "--"), (r"$S^z$", ":")), d["cons1"], d["cons2"]):
    a.plot(np.r_[d["t1"], d["t2"]], np.r_[y1, y2] / y1[0], ls, color=COLOR["spin"] if lab != r"$S^z$" else INK, label=lab)
a.axvline(d["t1"][-1], color=MUTED, lw=0.8)
a.set_xlabel(r"$t\,\bar\Gamma_{2\text{-}2}$")
a.set_ylabel("X(t) / X(0)")
a.set_title("(b) conserved numbers: two stages", fontsize=9)
a.legend(fontsize=7)
d = fig["ph"]
a = ax[2]
a.semilogy(d["t"] * d["gP"], d["P"], color=COLOR["heat"], label=r"$P_x(t)/P_x(0)$ (nonlinear)")
a.semilogy(d["t"] * d["gP"], np.exp(-d["t"] * d["gP"]), "--", color=MUTED, label=r"$e^{-\Gamma_P t}$, $\Gamma_P=\langle q C_U q\rangle/\langle qWq\rangle$")
a.semilogy(d["t"] * d["gP"], np.maximum(d["dev"], 1e-8), ":", color=INK, label="distance to drifting Planck")
a.set_xlabel(r"$\Gamma_P t$")
a.set_title("(c) phonons: Callaway two-step relaxation", fontsize=9)
a.legend(fontsize=7)
f.tight_layout()
save_figure(f, "tutorial_52_nonlinear_dynamics", out)
stamp("figure")
r.finish()
