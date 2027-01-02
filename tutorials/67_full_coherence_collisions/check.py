"""Tutorial 67: the full collision operator of the magnon density matrix in the Wigner equation (qinetic.engines.wigner
.FullCollision): Born-Markov impurity scattering (D. Culcer, A. Sekine and A. H. MacDonald, PRB 96, 035106 (2017))
and Gilbert damping on populations AND interband coherences, instead of relaxation rates on the coherences.
Checks:
  1. its population block is the Lifetimes operator C of the same channels (entry by entry); its coherence block is
     the dephasing (Gamma_m + Gamma_n)/2 plus in-scattering (exact decomposition of the self-rate);
  2. Gilbert damping of a ferromagnet (unit metric): the full LLG operator is the relaxation-time one, exactly;
  3. conservation of the local spin at any q, dissipation (Re eig >= 0), Onsager reciprocity of the spin-heat
     cross coefficients (exact for the populations; the coherences break it at O(alpha^2) through the
     local-equilibrium drive, the same with relaxation-time coherences);
  4. Boltzmann = Wigner projected on the populations: with drift 'linear' the Wigner chi(q, omega), D_eff(q) and the
     longest relaxation length equal engines.spacetime (same operator, relaxons shared) diffusive to ballistic;
     the exact-in-q drift and the coherences, against q;
  5-6. coherence corrections to the magnon diffusion constant D and to the thermal Hall coefficient against the gap
     Delta / Gamma: relaxation-time coherences against the full operator;
  7. massive Dirac fermions with white-noise disorder: the extrinsic (tau^0) Hall conductivity of the full Wigner
     operator against the side jump, anomalous distribution and ladder skew scattering of N. A. Sinitsyn,
     A. H. MacDonald, T. Jungwirth, V. K. Dugaev and J. Sinova, PRB 75, 045315 (2007), Eqs. (58), (68).
Writes docs/images/tutorial_67_full_coherence_collisions.png."""
import copy
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402,F401

from qinetic.inputs import config as C                                     # noqa: E402
from qinetic.engines.kinetic import QKTGrid                                # noqa: E402
from qinetic.engines import wigner as WG, responses as R                   # noqa: E402
from qinetic.engines import impurity as IM, lifetimes as LT, spacetime as ST  # noqa: E402
from qinetic.engines import extrinsic_nonlinear as EX                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_67")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 67: full collision operator of populations and coherences (Wigner equation)")
fm, afm = C.model_from_config(cfg["fm"]), C.model_from_config(cfg["afm"])
EX_, EY_ = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def richardson(f, q):
    """Even part (f(q) + f(-q))/2 = f0 + O(q^2) (non-reciprocal bands), then Richardson -> f0 + O(q^4)."""
    fs = lambda s: 0.5 * (f(s) + f(-s))
    return (4 * fs(q) - fs(2 * q)) / 3


def at_q(solvers, e, q, fn):
    """fn(solver, s) for every solver, the q values s = +-q, +-2q in the outer loop (one Born matrix per q, shared
    by the solvers of one FullCollision).  Returns the Richardson value of every solver."""
    vals = {s: [fn(sol, s) for sol in solvers] for s in (q, -q, 2 * q, -2 * q)}
    out_ = []
    for i in range(len(solvers)):
        fs = lambda s: 0.5 * (vals[s][i] + vals[-s][i])
        out_.append((4 * fs(q) - fs(2 * q)) / 3)
    return out_


# ------------------------------------------------------------------ 1. blocks of the full operator (AFM, BdG metric)
p = cfg["blocks"]
T, sig, N = p["T"], p["sigma"], p["N"]
chs = IM.site_impurities(afm, p["impurities"], p["V0"])
wg = WG.WignerGrid(afm, N=N, shift=0.5)
fc = WG.FullCollision(wg, chs, sigma=sig, alpha=p["alpha"])
sol = WG.WignerSolver(wg, T, coherences=fc)
P, d = wg.P, wg.d
C6 = fc.matrix(sol.context(np.zeros(2))).reshape(P, d, d, P, d, d)
Cp = np.einsum("kmmlnn->kmln", C6).reshape(P * d, P * d)
st = LT.grid_states(afm, N, (0.0, np.inf), sig, shift=0.5, cutoff=8.0)
life = LT.Lifetimes(st, dict({c.name: c for c in chs}, gilbert=LT.GilbertDamping(p["alpha"])))
ik = st.grid[2]
Ls = np.where(np.any(np.abs(st.u) > 0, axis=1), st.E, -st.E)                 # signed: beta magnons are hole columns
idx = ik * d + np.argmin(np.abs(wg.base["L"][ik] - Ls[:, None]), axis=1)
ref = np.asarray(life.operator())
r.close("1. AFM population block of the full operator vs Lifetimes C (impurities + Gilbert), max rel. difference",
        float(np.max(np.abs(Cp[np.ix_(idx, idx)] - ref)) / np.max(np.abs(ref))), 0.0, atol=1e-10,
        source="lifetimes.Lifetimes, same states (golden rule)")
g = np.real(np.einsum("kmmkmm->km", C6))
coh = np.real(C6[np.arange(P), 0, 1, np.arange(P), 0, 1])
Ti0, T0 = wg.base["Ti"], wg.base["T"]
fwd = 0.0
for ch in chs:
    Wd = np.real(np.diagonal(Ti0 @ (wg.eta[:, None] * ch.U) @ T0, axis1=-2, axis2=-1))
    fwd = fwd + np.pi / (np.sqrt(2 * np.pi) * sig) * ch.nV2 * wg.meas[0] * (Wd[:, 0] - Wd[:, 1]) ** 2
r.close("1. coherence self-rate - (Gamma_m + Gamma_n)/2 - forward in-scattering, max / Gamma",
        float(np.max(np.abs(coh - 0.5 * (g[:, 0] + g[:, 1]) - fwd)) / np.max(g)), 0.0, atol=1e-10,
        source="Born-Markov kernel (module text)")
pop = np.zeros((d, d), bool); pop[np.arange(d), np.arange(d)] = True
C4 = C6.reshape(P, d * d, P, d * d)
blk = lambda a, b: float(np.linalg.norm(C4[:, a.ravel()][:, :, :, b.ravel()]))
nPP, nPQ, nQQ = blk(pop, pop), blk(pop, ~pop), blk(~pop, ~pop)
r.close("1. size of the population <-> coherence block / population block (Frobenius)", nPQ / nPP, nPQ / nPP,
        source="side jump and skew-type couplings (absent in the relaxation-time form)")
print(f"blocks ({time.time() - t0:.0f} s)", flush=True)

# ------------------------------------------------------------------ 2. Gilbert FM: full LLG = relaxation-time
wgf = WG.WignerGrid(fm, N=N, shift=0.5)
full = WG.WignerSolver(wgf, T, coherences=WG.FullCollision(wgf, alpha=p["alpha"]))
rta = WG.WignerSolver(wgf, T, populations=WG.RelaxationRates(alpha=p["alpha"]))
dev = 0.0
for q, om, drive in (([0.1, 0.05], 0.01, "luttinger"), ([0.0, 0.2], 0.0, "temperature")):
    x, y = full.solve(np.array(q), om, drive), rta.solve(np.array(q), om, drive)
    dev = max(dev, float(np.max(np.abs(x.N - y.N)) / np.max(np.abs(y.N))))
r.close("2. FM Gilbert damping: full LLG operator vs relaxation rates 2 alpha eps (CoherenceRTA), max rel. difference",
        dev, 0.0, atol=1e-11, source="unit metric: C_G = alpha (L_m + L_n), exactly")

# ------------------------------------------------------------------ 3. conservation, dissipation, Onsager
rng = np.random.default_rng(3)
for name, m in (("FM", fm), ("AFM", afm)):
    w_ = WG.WignerGrid(m, N=N, shift=0.5)
    f_ = WG.FullCollision(w_, IM.site_impurities(m, p["impurities"], p["V0"]), sigma=sig)
    s_ = WG.WignerSolver(w_, T, coherences=f_)
    X = rng.normal(size=(w_.P, w_.d, w_.d)) + 1j * rng.normal(size=(w_.P, w_.d, w_.d))
    for lab, qv in (("q = 0", np.zeros(2)), ("q = (0.07, -0.04)", np.array([0.07, -0.04]))):
        ctx = s_.context(qv)
        CX = f_.apply(ctx, X)
        scale = w_.nambu * np.sum(w_.meas[:, None, None] * np.abs(CX))
        viol = abs(s_._charge_functional(ctx, "spin")(CX)) / scale
        r.close(f"3. {name}: spin created by the impurity collisions at {lab}, |sum Tr[Q C X]| / scale", viol, 0.0,
                atol=1e-12, source="local scatterer: Tr of a commutator")
    ev = np.linalg.eigvals(f_.matrix(s_.context(np.zeros(2))))
    r.close(f"3. {name}: min Re eig(C) / max |eig| at q = 0 (dissipation)", float(np.min(ev.real) / np.max(np.abs(ev))),
            0.0, atol=1e-10, source="positive Gaussian energy kernel")
fcf = WG.FullCollision(wgf, IM.site_impurities(fm, p["impurities"], p["V0"]), sigma=sig, alpha=p["alpha"])
solf = WG.WignerSolver(wgf, T, coherences=fcf)


def onsager(sol, q=p["q"]):
    """dj^Q_x/d(d_x mu_s) / (T dj^s_x/d(d_x T)) - 1 (Richardson in q)."""
    v = {s: (sol.solve(s * EX_, 0.0, "chemical_potential:spin").current(0, "heat") / (1j * s),
             sol.solve(s * EX_, 0.0, "temperature").current(0, "spin") / (1j * s)) for s in (q, -q, 2 * q, -2 * q)}
    e = lambda i, s: 0.5 * (v[s][i] + v[-s][i])
    return float(((4 * e(0, q) - e(0, 2 * q)) / (T * (4 * e(1, q) - e(1, 2 * q)))).real - 1)


r.close("3. FM Onsager, coherences pinned (Boltzmann): dj^Q_x/d(d_x mu_s) / (T dj^s_x/d(d_x T)) - 1",
        onsager(WG.WignerSolver(wgf, T, coherences=fcf.pinned())), 0.0, atol=1e-8,
        source="Onsager reciprocity L_12 = L_21 (residual: O(q^4) of the q steps)")
ons_full = onsager(solf)
r.close("3. FM Onsager, full operator (impurities + Gilbert): ratio - 1", ons_full, ons_full,
        source="O(alpha^2) coherence term of the local-equilibrium drive, as with RTA coherences")
gil = [WG.WignerSolver(wgf, T, coherences=WG.FullCollision(wgf, (), alpha=a)) for a in (p["alpha"], p["alpha"] / 2)]
gil_rta = WG.WignerSolver(wgf, T, populations=WG.RelaxationRates(alpha=p["alpha"]),
                          coherences=WG.CoherenceRTA(WG.RelaxationRates(alpha=p["alpha"])))
o_g = [onsager(sl) for sl in gil]
r.close("3. FM Onsager - 1, full Gilbert operator: alpha / (alpha / 2)", o_g[0] / o_g[1], 4.0, rtol=1e-2,
        source="quadratic in Gamma / Delta (up to O(alpha^2)): the local-equilibrium source of the coherences")
r.close("3. FM Onsager - 1, full Gilbert operator / RTA coherences (same alpha) - 1",
        abs(o_g[0] / onsager(gil_rta) - 1), 0.0, atol=1e-8,
        source="the full operator adds no Onsager violation (FM Gilbert = RTA)")
print(f"conservation ({time.time() - t0:.0f} s)", flush=True)

# ------------------------------------------------------------------ 4. Boltzmann = Wigner projected on populations
p = cfg["spacetime"]
T = p["T"]
wg = WG.WignerGrid(fm, N=p["N"], shift=0.5)
L = wg.base["L"]
W = -wg.stats.docc_dE(L, T).ravel()
Cst = ST.conserving_relaxation(W, p["gamma"], "number") + np.diag(W * 2 * p["alpha"] * np.abs(L.ravel()))
v = wg.band_velocities().reshape(-1, 2)
stb = ST.SpaceTimeBoltzmann(Cst, W, v, tol=0.0, w_floor=0.0, workers=1)
pops = WG.MatrixCollision.from_spacetime(stb, np.arange(wg.P * wg.d), wg.P * wg.d)
lin = WG.WignerSolver(wg, T, populations=pops, drift="linear")
b = np.real(np.diagonal(wg.base["Ti"] @ wg.X_chemical("spin", T) @ wg.base["T"], axis1=-2, axis2=-1)).ravel()
o = (wg.nambu * wg.meas[:, None] * wg.band_charges(wg.Q)).ravel() * W
nd = EY_
l_mfp = float(np.sqrt(np.sum(W * v[:, 1] ** 2) / np.sum(W))) / p["gamma"]
s_q = np.array(p["ql"]) / l_mfp
chi_st = stb.response(o, b, s_q, [0.0, p["omega"]], method="relaxon", direction=nd)
chi_lin = np.stack([lin.responses(np.outer(s_q, nd), om, "injection:spin", (("density", "spin"),), workers=1)[:, 0]
                    for om in (0.0, p["omega"])], 1)
r.close("4. Wigner (drift 'linear') vs spacetime chi(q, omega), q l = 0.01-10, omega = 0 and 0.05: max rel. difference",
        float(np.max(np.abs(chi_lin - chi_st) / np.abs(chi_st))), 0.0, atol=1e-10,
        source="engines.spacetime, same C and W (relaxons shared)")
De = stb.effective_diffusion(o, b, s_q, direction=nd)
chi0 = lin.solve(np.zeros(2), 0.0, "injection:spin").density("spin").real
D_w = (De["chi_s"] / chi_lin[:, 0].real - De["chi_s"] / chi0) / s_q ** 2
r.close("4. D_eff(q), q l = 0.01-10: Wigner vs spacetime, max rel. difference",
        float(np.max(np.abs(D_w / De["D_eff"] - 1))), 0.0, atol=1e-8, source="spacetime.effective_diffusion")
lam_st = stb.relaxation_lengths(o, b, direction=nd)["longest"]
f_inv = lambda x: (1.0 / lin.solve(1j * x * nd, 0.0, "injection:spin").density("spin")).real
lo, hi = 0.8 / lam_st, 1.2 / lam_st
if f_inv(lo) * f_inv(hi) > 0:
    lo, hi = -hi, -lo
lam_w = 1.0 / abs(brentq(f_inv, lo, hi, xtol=1e-15, rtol=1e-15))
r.close("4. longest relaxation length: Wigner pole on the imaginary q axis / spacetime pencil", lam_w, lam_st,
        rtol=1e-8, source="spacetime.relaxation_lengths (Chiloyan et al. 2021)")
exa = WG.WignerSolver(wg, T, populations=pops)                                  # exact in q, RTA coherences
pin = WG.WignerSolver(wg, T, populations=pops, coherences=WG.CoherenceRTA(tau=1e-12))
chi_ex = exa.responses(np.outer(s_q, nd), 0.0, "injection:spin", (("density", "spin"),), workers=1)[:, 0]
chi_pin = pin.responses(np.outer(s_q, nd), 0.0, "injection:spin", (("density", "spin"),), workers=1)[:, 0]
drift_dev = np.abs(chi_pin / chi_lin[:, 0] - 1)
coh_dev = np.abs(chi_ex / chi_pin - 1)
for i, ql in enumerate(p["ql"]):
    if ql in (0.1, 1.0, 3.0):
        r.close(f"4. q l = {ql:g}: exact-in-q drift vs linear drift (coherences pinned), |chi ratio - 1|",
                float(drift_dev[i]), float(drift_dev[i]), source="O(q^3) terms of L(k + q/2) - L(k - q/2)")
        r.close(f"4. q l = {ql:g}: RTA coherences on vs pinned (exact drift), |chi ratio - 1|", float(coh_dev[i]),
                float(coh_dev[i]), source="mixed-basis overlaps at k +- q/2")
print(f"spacetime ({time.time() - t0:.0f} s)", flush=True)

# ------------------------------------------------------------------ 5-6. coherence corrections against the gap
p = cfg["gap"]
T, N, q, qH = p["T"], p["N"], p["q"], p["q_hall"]
gap_rows = []
for Ddm in p["D"]:
    cm = copy.deepcopy(cfg["fm"])
    cm["interaction"][2]["D"] = Ddm
    m = C.model_from_config(cm)
    wg = WG.WignerGrid(m, N=N, shift=0.5)
    fc = WG.FullCollision(wg, IM.white_noise(m, p["W"]), sigma=p["sigma"], alpha=p["alpha"])
    popop = fc.population_operator()
    sols = [WG.WignerSolver(wg, T, coherences=fc), WG.WignerSolver(wg, T, coherences=fc.pinned()),
            WG.WignerSolver(wg, T, populations=popop),
            WG.WignerSolver(wg, T, populations=popop, coherences=WG.CoherenceRTA(tau=1e-12))]
    L = wg.base["L"]
    wth = -wg.stats.docc_dE(L, T)
    Gam = float(np.sum(wth * popop.diag.reshape(L.shape)) / np.sum(wth))
    Delta = float(np.min(L[:, 0] - L[:, 1]))
    chi_s = float(np.real(wg.nambu * np.sum(wg.meas[:, None, None] * np.swapaxes(wg.Q, -1, -2)
                                            * wg.X_chemical("spin", T))))
    c0 = [sl.solve(np.zeros(2), 0.0, "injection:spin").density("spin").real for sl in sols]
    Ds = at_q(sols, EY_, q, lambda sl, s: (chi_s / sl.solve(s * EY_, 0.0, "injection:spin").density("spin").real
                                           - chi_s / c0[sols.index(sl)]) / s ** 2)
    cxy = at_q(sols[:3:2], EY_, qH, lambda sl, s: sl.solve(s * EY_, 0.0, "temperature").current(0, "heat") / (1j * s))
    cyx = at_q(sols[:3:2], EX_, qH, lambda sl, s: sl.solve(s * EX_, 0.0, "temperature").current(1, "heat") / (1j * s))
    hall = [-wg.cell_area * 0.5 * (a - b).real for a, b in zip(cxy, cyx)]
    h_int = R.linear(QKTGrid(m, N=N, shift=0.5), T, "heat", "gradient")["hall_local"]
    row = dict(D=Ddm, Gamma=Gam, Delta=Delta, full=Ds[0] / Ds[1] - 1, rta=Ds[2] / Ds[3] - 1,
               pinq=Ds[1] / Ds[3] - 1, h_full=hall[0] / h_int, h_rta=hall[1] / h_int)
    gap_rows.append(row)
    tag = f"Delta/Gamma = {Delta / Gam:.2f}"
    r.close(f"5. {tag}: D with RTA coherences / D pinned - 1", row["rta"], row["rta"],
            source="relaxation-time coherences")
    r.close(f"5. {tag}: D with the full operator / D pinned - 1", row["full"], row["full"], source="this work")
    r.close(f"5. {tag}: D pinned, population block of J_q / of J_0 - 1", row["pinq"], row["pinq"],
            source="q dependence of the Born population block")
    r.close(f"6. {tag}: kappa_xy local, RTA coherences / clean intrinsic", row["h_rta"], row["h_rta"],
            source="responses.linear hall_local")
    r.close(f"6. {tag}: kappa_xy local, full operator / clean intrinsic", row["h_full"], row["h_full"],
            source="intrinsic + extrinsic (side jump, skew-type)")
    print(f"gap D = {Ddm}: Delta {Delta:.3f} Gamma {Gam:.4f} ({time.time() - t0:.0f} s)", flush=True)
# Nakajima-Zwanzig: populations with the coherence self-energy, exact and with the k-local coherence block
nz = [WG.WignerSolver(wg, T, coherences=fc.schur()), WG.WignerSolver(wg, T, coherences=fc.schur(local=True))]
c0n = [sl.solve(np.zeros(2), 0.0, "injection:spin").density("spin").real for sl in nz]
Dn = at_q(nz, EY_, q, lambda sl, s: (chi_s / sl.solve(s * EY_, 0.0, "injection:spin").density("spin").real
                                    - chi_s / c0n[nz.index(sl)]) / s ** 2)
r.close("5. Schur complement (populations + coherence self-energy) D / full solve D - 1 (smallest gap)",
        Dn[0] / Ds[0] - 1, 0.0, atol=1e-8, source="Nakajima-Zwanzig projection, exact")
r.close("5. k-local coherence self-energy: D correction / full D correction (smallest gap)",
        (Dn[1] / Ds[1] - 1) / (Ds[0] / Ds[1] - 1), (Dn[1] / Ds[1] - 1) / (Ds[0] / Ds[1] - 1),
        source="in-scattering of coherences from k' != k dropped")
x_g = np.array([rw["Gamma"] / rw["Delta"] for rw in gap_rows])
for key, lab in (("rta", "RTA"), ("full", "full")):
    y_g = np.abs([rw[key] for rw in gap_rows])
    r.close(f"5. |D correction|, {lab} coherences: largest / smallest over the gap scan", float(y_g.max() / y_g.min()),
            float(y_g.max() / y_g.min()), source="no single power of Gamma/Delta: the DMI changes the whole band")

# ------------------------------------------------------------------ 7. massive Dirac: extrinsic Hall vs Sinitsyn
p = cfg["dirac"]
Delta, E0, ws, sg = p["Delta"], p["E0"], p["window"], p["sigma"]


class Window:
    """Shell kernel: d_T N0 replaced by a normalized Gaussian window at E0 (as tests/test_extrinsic_nonlinear)."""
    name = "fermi"

    @staticmethod
    def occ_dT(L, T):
        return np.exp(-0.5 * ((L - E0) / ws) ** 2) / (np.sqrt(2 * np.pi) * ws), np.zeros_like(L)

    @staticmethod
    def occ(L, T):
        return np.zeros_like(L)

    @staticmethod
    def docc_dE(L, T):
        return -Window.occ_dT(L, T)[0]


H, dH = IM.dirac_hamiltonian(1.0, Delta)
span = 4 * ws + 6 * sg
kk, wk = EX.polar_grid(np.sqrt((E0 - span) ** 2 - Delta ** 2), np.sqrt((E0 + span) ** 2 - Delta ** 2), p["n_r"],
                       p["n_phi"])
ch = [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(p["nV2"]))]
wgd = WG.WignerGrid.continuum(H, dH, kk, wk, stats=Window())
# weak bath: no pile-up; fourth=True: the (a + b) skew rates of omega^(4a) beyond the Redfield ladder (c)
fcd = WG.FullCollision(wgd, ch, sigma=sg, populations=WG.RelaxationRates(tau=1.0 / p["bath"]), fourth=True)
# reference (RTA coherences): the Born population operator without the skew rates, so that full - reference is the
# whole extrinsic part
pd = WG.FullCollision(wgd, ch, sigma=sg, populations=WG.RelaxationRates(tau=1.0 / p["bath"])).population_operator()
dsols = [WG.WignerSolver(wgd, 1.0, coherences=fcd), WG.WignerSolver(wgd, 1.0, coherences=fcd.scaled(2.0)),
         WG.WignerSolver(wgd, 1.0, populations=pd), WG.WignerSolver(wgd, 1.0, populations=WG.MatrixCollision(2 * pd.C))]
qd = p["q"]
cxx = at_q(dsols[:1], EX_, qd, lambda sl, s: sl.solve(s * EX_, 0.0, "temperature").current(0, "number") / (1j * s))[0]
dxy = at_q(dsols, EY_, qd, lambda sl, s: sl.solve(s * EY_, 0.0, "temperature").current(0, "number") / (1j * s))
dyx = at_q(dsols, EX_, qd, lambda sl, s: sl.solve(s * EX_, 0.0, "temperature").current(1, "number") / (1j * s))
hd = [0.5 * (a - b).real for a, b in zip(dxy, dyx)]
bd = EX.Bands.continuum(H, dH, kk, wk, stats=Window())
lp = EX.ExtrinsicNonlinear(bd, ch, sg).linear_parts(1.0, "number")
sgn = float(np.sign(cxx.real / lp["drude"][0, 0]))
hall = lambda Lm: 0.5 * (Lm[0, 1] - Lm[1, 0])
ext_w = sgn * ((2 * hd[0] - hd[1]) - (2 * hd[2] - hd[3]))                       # tau^0: a0 = 2 f(n) - f(2n)
ext_born = sum(hall(lp[kx]) for kx in ("side_jump", "adist", "skew", "skew4ab", "coherence"))
# the Born-Markov (Redfield) theory without the fourth-order rates (versions <= 1.1): ladder part (c) only
lpr = EX.ExtrinsicNonlinear(bd, ch, sg, form="redfield", fourth=False).linear_parts(1.0, "number")
ext_red = sum(hall(lpr[kx]) for kx in ("side_jump", "adist", "skew", "coherence"))
Es = np.linspace(E0 - 6 * ws, E0 + 6 * ws, 2001)
wt = np.exp(-0.5 * ((Es - E0) / ws) ** 2) / (np.sqrt(2 * np.pi) * ws) * (Es[1] - Es[0])
cf = IM.dirac_closed_forms(Es, Delta, 1.0, p["nV2"], 0.0)
sin = float(np.sum(wt * (2 * cf["sj"] + cf["sk4"])))
sin_c = float(np.sum(wt * (2 * cf["sj"] + cf["sk4"] / 3)))
print(f"Dirac: ext Wigner {ext_w:.5e}, Born parts {ext_born:.5e} (sj {hall(lp['side_jump']):.4e} adist "
      f"{hall(lp['adist']):.4e} skew {hall(lp['skew']):.4e} coh {hall(lp['coherence']):.4e} skew4ab {hall(lp['skew4ab']):.4e}), "
      f"Redfield {ext_red:.5e}, Sinitsyn {sin:.5e}")
r.close("7. Dirac sigma_xx (full Wigner, n V0^2 = 0.05) / Boltzmann (Born populations)", sgn * cxx.real
        / lp["drude"][0, 0], 1.0, rtol=pick(0.02, 0.1), source="extrinsic_nonlinear.linear_parts drude")
r.close("7. Dirac extrinsic sigma_xy (tau^0, full (fourth=True) - RTA coherences) / kinetic parts (stationary form)",
        ext_w / ext_born, 1.0, rtol=pick(0.02, 0.2), source="extrinsic_nonlinear.linear_parts (Redfield + (a + b) = stationary)")
r.close("7. Dirac extrinsic sigma_xy (tau^0) / Sinitsyn 2007: sj + adist + sk^(4a)", ext_w / sin, 1.0,
        rtol=pick(0.05, 0.3), source="Sinitsyn et al., PRB 75, 045315 (2007), Eqs. (58), (68)")
r.close("7. Dirac, Redfield Born ladder only (fourth=False) / Sinitsyn sj + adist + sk^(4a)/3", ext_red / sin_c, 1.0,
        rtol=pick(0.02, 0.2), source="ladder part (c) of omega^(4a): 1/3 (Sinitsyn et al. 2007, Sec. IV.C)")
print(f"dirac ({time.time() - t0:.0f} s)", flush=True)

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 4, figsize=(13.0, 3.1))
ql = np.array(cfg["spacetime"]["ql"])
ax = axs[0]
ax.loglog(ql, chi_st[:, 0].real / chi0, "-", color=MUTED, lw=2.5, label="spacetime (Boltzmann)")
ax.loglog(ql, chi_lin[:, 0].real / chi0, "o", color=COLOR["spin"], ms=4, label="Wigner, linear drift")
ax.loglog(ql, chi_ex.real / chi0, "--", color=COLOR["spin"], lw=1.2, label="Wigner, exact in q")
ax.set_xlabel(r"$q\,l$"); ax.set_ylabel(r"$\chi(q)/\chi(0)$"); ax.legend(fontsize=7)
ax.set_title("(a) spin response to injection", fontsize=9)
ax = axs[1]
ax.loglog(ql, np.maximum(np.abs(chi_lin[:, 0] / chi_st[:, 0] - 1), 1e-17), "o-", color=MUTED, ms=3,
          label="Wigner linear vs spacetime")
ax.loglog(ql, np.maximum(drift_dev, 1e-17), "s-", color=COLOR["spin"], ms=3, label="exact vs linear drift")
ax.loglog(ql, np.maximum(coh_dev, 1e-17), "^-", color=COLOR["light"], ms=3, label="coherences on vs pinned")
ax.set_xlabel(r"$q\,l$"); ax.set_ylabel(r"$|\chi/\chi_{ref} - 1|$"); ax.legend(fontsize=7)
ax.set_title("(b) Boltzmann = Wigner on populations", fontsize=9)
ax = axs[2]
ax.loglog(x_g, np.abs([rw["rta"] for rw in gap_rows]), "o-", color=MUTED, label="RTA coherences")
ax.loglog(x_g, np.abs([rw["full"] for rw in gap_rows]), "s-", color=COLOR["spin"], label="full operator")
ax.set_xlabel(r"$\Gamma/\Delta$"); ax.set_ylabel(r"$|D/D_{\rm pinned} - 1|$"); ax.legend(fontsize=7)
ax.set_title("(c) coherence correction to D", fontsize=9)
ax = axs[3]
xg = 1 / x_g
ax.semilogx(xg, [rw["h_rta"] for rw in gap_rows], "o-", color=MUTED, label="RTA coherences")
ax.semilogx(xg, [rw["h_full"] for rw in gap_rows], "s-", color=COLOR["heat"], label="full operator")
ax.axhline(1.0, color=INK, lw=0.6, ls=":")
ax.set_xlabel(r"$\Delta/\Gamma$"); ax.set_ylabel(r"$\kappa_{xy}/\kappa_{xy}^{\rm int}$"); ax.legend(fontsize=7)
ax.set_title("(d) thermal Hall (local)", fontsize=9)
from matplotlib.ticker import FixedLocator, NullFormatter, FormatStrFormatter  # noqa: E402
for a_, ticks in ((axs[2], [0.05, 0.1, 0.2, 0.3]), (axs[3], [3, 5, 10, 15])):
    a_.xaxis.set_major_locator(FixedLocator(ticks))
    a_.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    a_.xaxis.set_minor_formatter(NullFormatter())
fig.tight_layout()
save_figure(fig, "tutorial_67_full_coherence_collisions", out)
r.finish()
