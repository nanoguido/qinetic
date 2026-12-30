"""Tutorial 52: time-dependent kinetics (qinetic.engines.time_dependent).  Checks:
  1. Relaxation and the Kubo limit.  The linearized Boltzmann equation in real time on the collision operators of the
     package (Callaway normal processes + a resistive rate for electrons; three-phonon normal + umklapp + boundary for
     phonons): conserved quantities as zero modes, H theorem, the Fourier transform of the impulse response equals the
     AC tensor and its omega -> 0 limit the DC solution (Lifetimes.conductivity, thermal_conductivity); the coherent
     density-matrix dynamics of the Haldane model against ac_response.linear_ac (Drude + interband + Hall).
  2. Pump-probe.  Electron-phonon energy coupling of the square-lattice Holstein model from the collision operator
     against the Kaganov-Lifshitz-Tanatarov / Allen integral with the exact (elliptic) density of states and Allen's
     high-temperature G = pi N_F lambda<omega^2> (P. B. Allen, PRL 59, 1460 (1987)); the nonlinear real-time
     dynamics of hot electrons and phonons with fast thermalization against the two-temperature model (Anisimov et al.
     1974); the three-temperature model (Beaurepaire et al., PRL 76, 4250 (1996)) and the M3TM (Koopmans et al.,
     Nat. Mater. 9, 259 (2010)) in reduced units (qualitative).
  3. Magnons after a pulse.  Four-magnon thermalization (number, momentum conserved; Bose end point fixed by N and E),
     number-conserving cooling by exchange-striction phonons (a positive magnon chemical potential, Demokritov et al.,
     Nature 443, 430 (2006)) and its Gilbert relaxation at sum w 2 alpha E / sum w (Cornelissen et al., PRB 94,
     014412 (2016), qualitative); the conservation laws of the antiferromagnetic four-magnon processes.
  4. Optical pulse.  Real-time optical Bloch dynamics against the golden-rule shift charge (Rice-Mele chain) and the
     magnetic injection current (PT-symmetric antiferromagnet) of engines.photogalvanic (Sipe and Shkrebtii, PRB 61,
     5337 (2000)).
Writes docs/images/tutorial_52_time_dependent_dynamics.png."""
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style, pick  # noqa: E402

from qinetic.engines import ac_response as AC                 # noqa: E402
from qinetic.engines import channels as CH                    # noqa: E402
from qinetic.engines import interspecies as IS                # noqa: E402
from qinetic.engines import lifetimes as LT                   # noqa: E402
from qinetic.engines import magnon_interactions as MI         # noqa: E402
from qinetic.engines import phonon_scattering as PS           # noqa: E402
from qinetic.engines import photogalvanic as PG               # noqa: E402
from qinetic.engines import time_dependent as TD              # noqa: E402
from qinetic.engines.kinetic import QKTGrid                   # noqa: E402
from qinetic.inputs import config as C                        # noqa: E402
from qinetic.models.lattice import Lattice, preset            # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402
from qinetic.models.quadratic import build_quadratic          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_52")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 52: time-dependent kinetics (relaxation, pump-probe, magnons after a pulse, optical pulses)")
fig = {}


def stamp(what):
    print(f"[{time.time() - t0:7.1f} s] {what}", flush=True)


def square(n=1):
    return Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((n, 2)))


# ====================================================================== 1. relaxation and the Kubo limit
p = cfg["relaxation"]
T = p["T"]
model = C.model_from_config(cfg)
st = LT.grid_states(model, p["N"], (-8.0, 8.0), p["sigma"])
life = LT.Lifetimes(st, {"normal": LT.NormalProcesses(p["gamma_N"], T), "resistive": LT.ConstantRate(p["gamma_R"])},
                    T=T)
lb = TD.LinearBoltzmann.from_lifetimes(life)
b, o = TD.LinearBoltzmann.lifetimes_vectors(life, "charge")
w = np.asarray(p["omegas"], float)
chi = lb.ac(o[0], b[0], w)
r.close("electrons: omega -> 0 of the real-time solution / Lifetimes.conductivity (Callaway N + R)",
        lb.dc(o[0], b[0]), life.conductivity(T, "charge")[0, 0], rtol=1e-6,          # Lifetimes.solve: eta = 1e-9
        source="static Boltzmann solution")
t_imp = np.linspace(0.0, 25.0 / p["gamma_R"], pick(250001, 25001))
imp = lb.signal(o[0], b[0], t_imp, "delta")
ft = TD.fourier(t_imp, imp, w)
r.close("electrons: max |FT[impulse response] - chi(omega)| / |chi(0)|", float(np.max(np.abs(ft - chi)) / abs(chi[0])),
        0.0, atol=1e-6, source="Kubo: response = FT of the impulse response")
only_N = TD.LinearBoltzmann.from_lifetimes(LT.Lifetimes(st, {"normal": LT.NormalProcesses(p["gamma_N"], T)}, T=T))
kk = st.momentum()
r.equal("normal processes alone: zero modes (conserved crystal momentum k_x, k_y)",
        (only_N.n_zero_modes(), only_N.is_conserved(kk[:, 0]) and only_N.is_conserved(kk[:, 1])), (2, True),
        source="Callaway 1959")
phi = lb.propagate(np.random.default_rng(7).normal(size=st.P), np.linspace(0.0, 60.0, 121))
dS = lb.entropy_deficit(phi)
sig = lb.entropy_production(phi)
r.true("free relaxation: entropy production >= 0 and entropy deficit non-increasing (H theorem)",
       np.all(sig >= -1e-14 * sig.max()) and np.all(np.diff(dS) <= 1e-14 * dS[0]),
       f"min sigma/max = {sig.min() / sig.max():.1e}", source="Boltzmann H theorem")
# single relaxation time: the Drude form and ac_response
tau = p["tau_drude"]
life1 = LT.Lifetimes(st, {"c": LT.ConstantRate(1 / tau)}, T=T)
lb1 = TD.LinearBoltzmann.from_lifetimes(life1)
b1, o1 = TD.LinearBoltzmann.lifetimes_vectors(life1, "charge")
chi1 = lb1.ac(o1[0], b1[0], w)
g = QKTGrid(model, N=p["N"])
D = LT.drude_tensor(g, T, 1.0, "charge")[0, 0]
r.close("single tau: max |chi(omega) - D/(1/tau - i omega)| / (D tau)",
        float(np.max(np.abs(chi1 - D / (1 / tau - 1j * w))) / (D * tau)), 0.0, atol=1e-10, source="Drude")
ac = AC.linear_ac(g, w, T, tau, "charge", "electric")["drude"][:, 0, 0] / g.cell_area
ratio = chi1 / ac
r.close("single tau: chi(omega) / ac_response Drude part, spread over omega", float(np.ptp(np.abs(ratio))), 0.0,
        atol=1e-10, source="ac_response.linear_ac")
r.close("single tau: Drude weight Boltzmann sum / ac_response (O(N^-2) grid difference)", float(np.real(ratio[0])),
        1.0, rtol=1e-2, source="ac_response.linear_ac")
fig["a"] = dict(t=t_imp[::50], imp=imp[::50], w=w, chi=chi, ft=ft)
fig["rates"] = np.sort(lb.rates)
stamp("1a electrons")

# phonons: three-phonon normal + umklapp + boundary
pp = p["phonons"]
lat = preset("square")
blocks = [(i, j, a, bb, spring_block(d, kL=2.0)) for (i, j, a, bb, d) in lat.shell(1)] + \
         [(i, j, a, bb, spring_block(d, kL=1.0)) for (i, j, a, bb, d) in lat.shell(2)]
dyn = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
sp_ = PS.grid_states(dyn, pp["N"], sigma=pp["sigma"])
tr = PS.ThreePhononTriples(sp_, dyn, PS.cubic_bonds(dyn.lattice, {1: pp["cubic"][0], 2: pp["cubic"][1]}))
Tp = pp["T"]
chs = {"normal": PS.ThreePhononChannel(tr, processes="normal"), "umklapp": PS.ThreePhononChannel(tr, processes="umklapp"),
       "boundary": PS.BoundaryScattering(pp["boundary"])}
lbp = TD.LinearBoltzmann.from_phonons(sp_, chs, Tp)
bp, op = TD.LinearBoltzmann.phonon_heat_vectors(sp_, Tp)
r.close("phonons: omega -> 0 of the real-time solution / thermal_conductivity('full')", lbp.dc(op[0], bp[0]),
        PS.thermal_conductivity(sp_, chs, Tp, "full")[0, 0], rtol=1e-8, source="phonon Boltzmann solution")
lbn = TD.LinearBoltzmann.from_phonons(sp_, {"normal": chs["normal"]}, Tp)
q = sp_.q
r.true("phonons, normal processes alone: crystal momentum conserved (q_x, q_y zero modes)",
       lbn.is_conserved(q[:, 0], 1e-9) and lbn.is_conserved(q[:, 1], 1e-9) and lbn.n_zero_modes() >= 2,
       f"{lbn.n_zero_modes()} zero modes", source="normal three-phonon processes")
eps = lbn.relaxation_rate(sp_.E) / np.median(lbn.rates[lbn.rates > 0])
r.true("phonons: energy nearly conserved (Rayleigh rate of phi = omega / median rate; delta width sigma)", eps < 0.1,
       f"{eps:.2e}", source="energy on shell")
stamp("1b phonons")

# coherent density-matrix dynamics against ac_response (Haldane model)
cp = cfg["coherent"]
hcfg = {"model": {"name": "Haldane", "hamiltonian": "quadratic", "statistics": "fermi", "mu": cp["mu"]},
        "lattice": {"type": "honeycomb"},
        "onsite": [{"site": 0, "eps": cp["M"]}, {"site": 1, "eps": -cp["M"]}],
        "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]},
                    {"bonds": [[0, 0, 1, 0, 0.0, cp["t2"]], [0, 0, -1, 1, 0.0, cp["t2"]], [0, 0, 0, -1, 0.0, cp["t2"]],
                               [1, 1, 1, 0, 0.0, -cp["t2"]], [1, 1, -1, 1, 0.0, -cp["t2"]],
                               [1, 1, 0, -1, 0.0, -cp["t2"]]]}],
        "charges": {"charge": [1, 1]}}
gh = QKTGrid(C.model_from_config(hcfg), N=cp["N"])
cr = TD.CoherentResponse(gh, cp["T"], cp["tau"], "charge", "electric", gamma=cp["gamma"])
tt = np.arange(-10 * cp["pulse_width"], 20.0 / cp["gamma"], 0.005)
F = TD.gaussian_pulse(tt, 0.0, cp["pulse_width"])
J = cr.current(tt, F, b=0)
wc = np.array([0.0, 0.3, 0.8, 1.4])
rat = TD.fourier(tt, J, wc) / TD.fourier(tt, F, wc)[:, None]
ref = AC.linear_ac(gh, wc, cp["T"], cp["tau"], "charge", "electric", gamma=cp["gamma"])["sigma"]
sc = np.max(np.abs(ref[:, 0, 0]))
r.close("Haldane metal: max |J_x(w)/E(w) - sigma_xx(w)| / max|sigma_xx| (density matrix in real time)",
        float(np.max(np.abs(rat[:, 0] - ref[:, 0, 0])) / sc), 0.0, atol=2e-3, source="ac_response.linear_ac")
r.close("Haldane metal: max |J_y(w)/E(w) - sigma_yx(w)| / max|sigma_xx| (Hall part)",
        float(np.max(np.abs(rat[:, 1] - ref[:, 1, 0])) / sc), 0.0, atol=2e-3, source="ac_response.linear_ac")
stamp("1c coherent")

# ====================================================================== 2. pump-probe: electrons and phonons
q2 = cfg["ttm"]
mu, w0, gc, N2 = q2["mu"], q2["omega0"], q2["g"], q2["N"]
el = build_quadratic(square(), hoppings=[(0, 0, 1, 0, -1.0), (0, 0, 0, 1, -1.0)], statistics="fermi", mu=mu,
                     charges={"charge": [-1]})
phE = build_quadratic(square(), onsite=[(0, w0)], statistics="bose")
A, B = IS.Bands(el, N2, shift=0.5), IS.Bands(phE, N2)
coll = IS.Interspecies(A, B, TD.holstein_vertex(gc), sigma=q2["sigma"], window=(-q2["window"], q2["window"]))
stamp(f"2 Holstein processes: {coll.n_processes}")
NF = float(TD.square_lattice_dos(mu))
lw2 = 2 * gc ** 2 * NF * w0                                     # alpha^2F = g^2 N_F delta(Omega - omega0)
Gtab = []
for Tx in q2["temperatures"]:
    Gm = TD.interspecies_coupling(coll, Tx)
    Gr = TD.holstein_coupling(Tx, gc, w0, mu)
    x = w0 / Tx
    Ga = TD.allen_coupling(NF, lw2) * x ** 2 * np.exp(x) / np.expm1(x) ** 2
    Gtab.append((Tx, Gm, Gr, Ga))
    r.close(f"Holstein G(T = {Tx:g}): collision operator / KLT integral with the exact DOS", Gm, Gr, rtol=3e-3,
            source="Kaganov-Lifshitz-Tanatarov 1957; Allen 1987")
Tx, Gm, Gr, Ga = Gtab[-1]
r.close(f"Holstein G(T = {Tx:g}) / Allen pi N_F lambda<w^2> x^2 e^x/(e^x-1)^2 (constant DOS N_F(mu))", Gm / Ga, 1.0,
        rtol=5e-2, source="Allen, PRL 59, 1460 (1987)")
r.close("Allen: G / C_e (Sommerfeld) = 3 lambda<w^2> / (pi T_e)", TD.allen_coupling(NF, lw2) / (np.pi ** 2 / 3 * NF * 0.25),
        TD.allen_rate(lw2, 0.25), rtol=1e-12, source="Allen, PRL 59, 1460 (1987)")

# nonlinear real time, electrons and phonons with thermalizers, against the two-temperature model
nA, nB = coll.nA, coll.nB
Ee, Ep = A.E.ravel(), B.E.ravel()
Eall = np.r_[Ee, Ep]
sall = np.r_[-np.ones(nA), np.ones(nB)]
mall = np.full(nA + nB, 1.0 / (A.Nk * A.cell_area))
n0 = np.r_[TD.occupation(-1, Ee, q2["Te0"]), TD.occupation(1, Ep, q2["Tl0"])]
t2 = np.linspace(0.0, q2["t_end"], 61)
Ne, Ee0, El0 = float(np.sum(n0[:nA])), float(Ee @ n0[:nA]), float(Ep @ n0[nA:])


def mu_at(T_):
    return brentq(lambda x: np.sum(TD.occupation(-1, Ee, T_, x)) - Ne, -1.0, 1.0, xtol=1e-14)


def total_energy(T_):
    return Ee @ TD.occupation(-1, Ee, T_, mu_at(T_)) + Ep @ TD.occupation(1, Ep, T_)


# detailed balance at the final temperature (energy conservation): the grid equilibrium is then exactly stationary
Tfin = brentq(lambda x: total_energy(x) - Ee0 - El0, q2["Tl0"], q2["Te0"], xtol=1e-12)
procs = TD.interspecies_processes(coll, np.arange(nA), nA + np.arange(nB))
for pr in procs:
    pr.set_balance((Eall, Tfin))


def temperatures(Eel, Eph, guess=None):
    Te, mue = TD.thermal_from_sums(Ee, Ne, Eel, -1, guess=guess)
    Tl, _ = TD.thermal_from_sums(Ep, 0.0, Eph, 1, conserve_number=False)
    return Te, mue, Tl


state = {"g": (q2["Te0"], 0.0)}


def ttm_rhs(tt_, y):
    Te, mue, Tl = temperatures(y[0], y[1], state["g"])
    state["g"] = (Te, mue)
    pB, pA = TD.interspecies_power(coll, Te, Tl, mue, side="both", balance_T=Tfin)
    return [-A.Nk * pA, A.Nk * pB]


sol = solve_ivp(ttm_rhs, (0.0, t2[-1]), [Ee0, El0], t_eval=t2, rtol=1e-7, atol=1e-9 * abs(Ee0), method="LSODA")
ttm = np.array([temperatures(a, bb) for a, bb in sol.y.T])
stamp("2 TTM ODE")
micro = {}
for rate in q2["rates_ee"]:
    nb = TD.NonlinearBoltzmann(Eall, sall, mall)
    for pr in procs:
        nb.add(pr)
    nb.add(TD.Thermalizer(np.arange(nA), Ee, rate, -1, conserve_number=True))
    nb.add(TD.Thermalizer(nA + np.arange(nB), Ep, q2["rate_pp"], 1, conserve_number=False))
    n = nb.evolve(n0, t2, rtol=1e-7, atol=1e-12)
    Tm = np.array([temperatures(Ee @ x[:nA], Ep @ x[nA:]) for x in n])
    micro[rate] = (Tm, nb.entropy_production(n[len(n) // 2]))
    stamp(f"2 micro rate_ee = {rate:g} ({nb.n_calls} calls)")
dT0 = q2["Te0"] - q2["Tl0"]
errs = [float(np.max(np.abs(micro[x][0][:, 0] - ttm[:, 0]))) / dT0 for x in q2["rates_ee"]]
r.close(f"micro (thermalization rate {q2['rates_ee'][-1]:g}) vs TTM: max |T_e - T_e^TTM| / (T_e0 - T_l0)", errs[-1],
        0.0, atol=2e-2, source="two-temperature model (Anisimov 1974)")
r.true("micro -> TTM as the electron thermalization gets faster", errs[-1] < errs[0],
       f"{errs[0]:.3f} -> {errs[-1]:.3f}", source="fast e-e thermalization limit")
Tf = micro[q2["rates_ee"][-1]][0]


def late_rate(Tarr):
    """Decay rate of T_e - T_l once it is below 5 % of its initial value (linear regime)."""
    dd = Tarr[:, 0] - Tarr[:, 2]
    sel = (dd < 0.05 * dd[0]) & (dd > 5e-3 * dd[0])
    return -np.polyfit(t2[sel], np.log(dd[sel]), 1)[0], Tarr[sel][-1]


rate_ttm, (Tend, muend, _) = late_rate(ttm)
rate_micro, _ = late_rate(Tf)
Ce = TD.heat_capacity(Ee, np.full(nA, 1.0 / A.Nk), -1, Tend, muend, fixed="number")
Cl = TD.heat_capacity(Ep, np.full(nB, 1.0 / A.Nk), 1, Tend)
Gl = TD.interspecies_coupling(coll, Tend)
print(f"late rates: micro {rate_micro:.5f}, TTM ODE {rate_ttm:.5f}, G (1/Ce + 1/Cl) {Gl * (1 / Ce + 1 / Cl):.5f}")
r.close("TTM ODE: late rate of T_e - T_l / G (1/C_e + 1/C_l) (on-shell G, grid power: <= 1 % apart)", rate_ttm,
        Gl * (1 / Ce + 1 / Cl), rtol=2e-2, source="linearized TTM")
r.close("micro: late rate of T_e - T_l / TTM ODE late rate", rate_micro, rate_ttm, rtol=2e-2,
        source="two-temperature model (Anisimov 1974)")
# the balanced processes still exchange energy off shell (delta of width sigma): the total energy drifts slightly
# T_e - T_l has decayed by e^-15 at t_end; what is left is carried by the slow off-shell energy mode (the total energy
# still creeps towards that of T_final), which keeps a small heat flux between the species
r.close("end state: T_e = T_l, |T_e - T_l|(t_end) / (T_e0 - T_l0) (slow off-shell energy mode)",
        abs(Tf[-1, 0] - Tf[-1, 2]) / dT0, 0.0, atol=1e-3, source="equilibrium")
r.close("end state vs T_final of energy conservation, |T - T_final| / (T_e0 - T_l0) (energy conserved within sigma)",
        float(abs(Tf[-1, 0] - Tfin)) / dT0, 0.0, atol=1e-2, source="energy conservation")
r.true("micro: entropy production > 0", all(v[1] > 0 for v in micro.values()), "", source="H theorem")
fig["ttm"] = dict(t=t2, ttm=ttm, micro={k: v[0] for k, v in micro.items()})

# three-temperature model and M3TM (reduced units, qualitative)
p3 = cfg["three_temperature"]
t3 = np.linspace(0.0, 20.0, 4001)
src = lambda x: p3["fluence"] * TD.gaussian_pulse(x, 0.2, 0.05)
r3 = TD.three_temperature(t3, lambda x: p3["gamma_e"] * x, p3["C_s"], p3["C_l"], p3["G_el"], p3["G_es"], p3["G_sl"],
                          source=src, T0=(p3["T0"],) * 3)
Etot = 0.5 * p3["gamma_e"] * r3["Te"] ** 2 + p3["C_s"] * r3["Ts"] + p3["C_l"] * r3["Tl"]
from scipy.special import erf  # noqa: E402
absorbed = p3["fluence"] * 0.5 * (erf((t3 - 0.2) / (np.sqrt(2) * 0.05)) - erf(-0.2 / (np.sqrt(2) * 0.05)))
r.close("3TM: energy balance (C_e T_e^2/2 + C_s T_s + C_l T_l - absorbed) / absorbed at the end",
        float((Etot[-1] - Etot[0] - absorbed[-1]) / absorbed[-1]), 0.0, atol=1e-6, source="Beaurepaire et al. 1996")
m3 = TD.m3tm(t3, lambda x: p3["gamma_e"] * x, p3["C_l"], p3["G_el"], p3["R"], p3["Tc"], source=src,
             T0=(p3["T0"], p3["T0"]))
meq = TD.weiss_magnetization([m3["Tl"][-1]], p3["Tc"])[0]
r.close("M3TM: m(t_end) / Weiss m(T_l(t_end)) (recovery to the mean-field fixed point)", m3["m"][-1], meq, rtol=2e-2,
        source="Koopmans et al. 2010")
r.true("M3TM: ultrafast demagnetization (m drops below its final value)", m3["m"].min() < meq,
       f"min m = {m3['m'].min():.3f}, final {meq:.3f}", source="Koopmans et al. 2010")
fig["3tm"] = dict(t=t3, r3=r3, m3=m3)
stamp("2 3TM, M3TM")

# ====================================================================== 3. magnons after a pulse
mg = cfg["magnons"]
fm = MI.FerromagnetQuartic.square(S=1.0, J=1.0, h=0.1)
mmod = CH.ferromagnet_model(fm)
sm = LT.grid_states(mmod, mg["N"], (0.0, mg["window"]), mg["sigma"], shift=0.5, pad=0.0)
Tmag = mg["T"]
neq = MI.bose(sm.E, Tmag)
nm0 = neq + mg["pump_amp"] * np.exp(-0.5 * ((sm.E - mg["pump_E"]) / mg["pump_width"]) ** 2)
Tp_, mup_ = TD.thermal_fit(sm.E, nm0, 1.0)
pr4 = TD.four_magnon_processes(fm, sm, scale=mg["scale_4m"], balance_T=Tp_)
nb4 = TD.NonlinearBoltzmann(sm.E, np.ones(sm.P), sm.m)
nb4.add(pr4)
t4 = np.linspace(0.0, 600.0, 61)
n4 = nb4.evolve(nm0, t4, rtol=1e-10, method="LSODA")
N4 = nb4.number(n4)
r.close("four magnons: max |N(t)/N(0) - 1|", float(np.max(np.abs(N4 / N4[0] - 1))), 0.0, atol=1e-8,
        source="number-conserving 2-2 processes")
r.close("four magnons: max |P(t)| / N(0) (crystal momentum of the pumped shell, zero)",
        float(np.max(np.abs(n4 @ (sm.m[:, None] * sm.momentum())))) / N4[0], 0.0, atol=1e-8, source="normal processes")
s4 = np.array([nb4.entropy_production(x) for x in n4])
r.true("four magnons: entropy production >= 0 along the relaxation", np.all(s4 >= -1e-15), f"min {s4.min():.1e}",
       source="H theorem")
T4, mu4 = TD.thermal_fit(sm.E, n4[-1], 1.0)
dev4 = np.max(np.abs(n4[-1] - TD.occupation(1.0, sm.E, T4, mu4))) / np.max(n4[-1])
r.close("four magnons: end state = Bose, max |n - n_B(T, mu)| / max n", float(dev4), 0.0, atol=1e-3,
        source="Bose-Einstein end point")
r.close("four magnons: T of the end state / T fixed by the conserved N and E", T4, Tp_, rtol=2e-2,
        source="conservation of N and E")
r.close("four magnons: mu of the end state / mu fixed by N and E", mu4, mup_, rtol=5e-2, atol=2e-3,
        source="conservation of N and E")
E4 = nb4.energy(n4)
r.close("four magnons: energy drift |E(t_end)/E(0) - 1| (delta width, balance at the end temperature)",
        float(abs(E4[-1] / E4[0] - 1)), 0.0, atol=2e-2, source="energy on shell")
stamp("3 four magnons")

# + exchange-striction phonons (bath at T): number-conserving cooling -> mu > 0
phm = build_phonons(mmod.lattice, [1.0], [(0, 0, a, bb, spring_block([a, bb], kL=mg["kL"], kT=mg["kT"]))
                                          for a, bb in ((1, 0), (-1, 0), (0, 1), (0, -1))], directions="xy")
mp = CH.magnon_phonon_channel(mmod, phm, mg["dJ"], 1.0, [(0, 0, 1, 0), (0, 0, 0, 1)], sm, Tmag, mg["sigma"],
                              shift=0.5, window=(0.0, mg["window"]))
cm = mp.coll
iA = np.full(cm.nA, sm.P)                                   # modes outside the states: one frozen dummy slot
iA[mp.modes(sm)] = np.arange(sm.P)
iB = sm.P + 1 + np.arange(cm.nB)
Eg = np.r_[sm.E, 0.0, cm.B.E.ravel()]
validB = cm.B.valid.ravel()
ng0 = np.r_[nm0, 0.0, np.where(validB, MI.bose(np.where(validB, cm.B.E.ravel(), 1.0), Tmag), 0.0)]
dynamic_mask = np.r_[np.ones(sm.P, bool), False, np.zeros(cm.nB, bool)]
mg_m = np.full(len(Eg), sm.m[0])


def magnon_system(gilbert=None):
    nb = TD.NonlinearBoltzmann(Eg, np.ones(len(Eg)), mg_m, dynamic=dynamic_mask)
    p4 = TD.four_magnon_processes(fm, sm, scale=mg["scale_4m"], balance_T=Tmag)
    nb.add(p4)
    for pr in TD.interspecies_processes(cm, iA, iB, "magnon-phonon"):
        pr.set_balance((Eg, Tmag))
        nb.add(pr)
    if gilbert:
        nb.add(TD.BathRelaxation(np.arange(sm.P), sm.E, 2 * gilbert * sm.E, Tmag))
    return nb


tm = np.linspace(0.0, mg["t_end"], 61)
nbm = magnon_system()
nmp = nbm.evolve(ng0, tm, rtol=1e-9, method="LSODA")
fits = np.array([TD.thermal_fit(sm.E, x[:sm.P], 1.0) for x in nmp])
Nmag = float(np.sum(nm0))
mu_pred = brentq(lambda x: np.sum(TD.occupation(1.0, sm.E, Tmag, x)) - Nmag, -5.0, sm.E.min() - 1e-12, xtol=1e-14)
r.close("magnon-phonon: magnon number conserved, max |N(t)/N(0) - 1|",
        float(np.max(np.abs(nmp[:, :sm.P].sum(1) / Nmag - 1))), 0.0, atol=1e-8, source="1 -> 1 magnon processes")
r.close("magnon-phonon: end temperature / phonon temperature", fits[-1, 0], Tmag, rtol=1e-3,
        source="energy relaxation to the lattice")
r.close("magnon-phonon: end chemical potential / mu with N conserved at the lattice T (> 0)", fits[-1, 1], mu_pred,
        rtol=1e-2, source="Demokritov et al. 2006 (qualitative)")
stamp("3 magnon-phonon")

# + Gilbert damping: the chemical potential relaxes at sum w 2 alpha E / sum w
alpha = mg["alpha"]
pat = lambda k, T: CH.default_patches(fm, k, T, n_q=6, n_kp=12)
ch4 = CH.FourMagnonChannel(fm, Tmag, patches=pat, scale=mg["scale_4m"])
fast = TD.LinearBoltzmann.from_lifetimes(LT.Lifetimes(sm, {"4m": ch4, "mp": mp}, T=Tmag))
r.equal("four magnons + phonons: zero modes (only the magnon number)",
        (fast.n_zero_modes(), fast.is_conserved(np.ones(sm.P), 1e-9)), (1, True), source="conservation laws")
lbg = TD.LinearBoltzmann.from_lifetimes(LT.Lifetimes(sm, {"4m": ch4, "mp": mp, "gilbert": LT.GilbertDamping(alpha)},
                                                     T=Tmag))
wm = sm.weights(Tmag)
Gmu = float(np.sum(wm * 2 * alpha * sm.E) / np.sum(wm))
fast_rate = float(np.sort(fast.rates)[1])
print(f"slowest non-conserved rate of 4m + phonons {fast_rate:.3e}, Gamma_mu = {Gmu:.3e}")
r.close(f"+ Gilbert: slowest rate / sum w 2 alpha E / sum w (Gamma_mu / next rate = {Gmu / fast_rate:.2f})",
        float(np.sort(lbg.rates)[0]), Gmu, rtol=3e-2, source="Cornelissen et al. 2016 (qualitative)")
nbg = magnon_system(gilbert=alpha)
tg = np.linspace(0.0, 5.0 / Gmu, 81)
ngil = nbg.evolve(ng0, tg, rtol=1e-9, method="LSODA")
fg = np.array([TD.thermal_fit(sm.E, x[:sm.P], 1.0) for x in ngil])
lateg = tg > 1.0 / Gmu
rate_mu = -np.polyfit(tg[lateg], np.log(np.abs(fg[lateg, 1])), 1)[0]
r.close("+ Gilbert, nonlinear: late decay rate of mu(t) / sum w 2 alpha E / sum w", rate_mu, Gmu, rtol=5e-2,
        source="Cornelissen et al. 2016 (qualitative)")
fig["mag"] = dict(t4=t4, f4=np.array([TD.thermal_fit(sm.E, x, 1.0) for x in n4]), tm=tm, fits=fits, tg=tg, fg=fg,
                  Gmu=Gmu, fast=fast_rate)
stamp("3 Gilbert")

# antiferromagnet: conservation laws of the four-magnon processes
pa = cfg["afm"]
hc = MI.AntiferromagnetQuartic.honeycomb()
sa = LT.grid_states(hc.quadratic_model(), pa["N"], (0.0, np.inf), pa["sigma"], shift=0.0)
Na = (np.sum(np.abs(sa.hole) ** 2, axis=1) < 1e-12).astype(float)           # alpha magnons (S^z = -1)
Nb = 1.0 - Na
cons = {}
for key, procs in (("2-2", ("2-2",)), ("all", ("2-2", "1-3", "3-1"))):
    cha = CH.FourMagnonChannel(hc, pa["T"], processes=procs)
    lba = TD.LinearBoltzmann.from_lifetimes(LT.Lifetimes(sa, {"4m": cha}, T=pa["T"]))
    cons[key] = (lba.is_conserved(Na, 1e-9), lba.is_conserved(Nb, 1e-9), lba.is_conserved(Nb - Na, 1e-9))
r.equal("AFM 2-2 processes conserve N_alpha, N_beta (and S^z)", cons["2-2"], (True, True, True),
        source="collinear AFM four-magnon")
r.equal("AFM with 1-3 / 3-1 processes: only S^z = N_beta - N_alpha", cons["all"], (False, False, True),
        source="collinear AFM four-magnon")
stamp("3 AFM")

# ====================================================================== 4. optical pulse
rm = cfg["pulse"]["rice_mele"]
H0 = np.array([[rm["D"], rm["t"] + rm["d"]], [rm["t"] + rm["d"], -rm["D"]]], complex)
H1 = np.array([[0, 0], [rm["t"] - rm["d"], 0]], complex)
tab = PG.BlochTable({(0,): H0, (1,): H1, (-1,): H1.conj().T}, [[1.0]], [[0.0], [0.5]])
k1, w1 = tab.grid(rm["N"], shift=0.5)
tp = np.arange(-6 * rm["tau"], 6 * rm["tau"] + 1e-9, rm["dt"])
o_rm = TD.second_order_pulse(tab, tp, rm["E0"], rm["omega"], rm["tau"], direction=(1.0,), k=k1, weights=w1)
inj_rm, sh_rm = TD.pulse_references(tab, rm["omega"], rm["tau"], rm["E0"], ["xxx"], k=k1, weights=w1)["xxx"]
r.close("Rice-Mele: shift charge int J dt / 2 sigma^xxx E0^2 sqrt(pi) tau", o_rm["charge"][0], sh_rm, rtol=1e-2,
        source="Sipe-Shkrebtii 2000 (photogalvanic.shift_current)")
r.close("Rice-Mele: current after the pulse / shift charge rate scale (no injection: time reversal)",
        abs(o_rm["injection"][0]) * rm["tau"] / abs(sh_rm), 0.0, atol=1e-3, source="time-reversal selection rule")
stamp("4 Rice-Mele")
pt = cfg["pulse"]["pt_afm"]
tab2 = PG.honeycomb_neel_table()
k2, w2 = tab2.grid(pt["N"], shift=0.5)
tq = np.arange(-6 * pt["tau"], 6 * pt["tau"] + 1e-9, pt["dt"])
o_pt = TD.second_order_pulse(tab2, tq, pt["E0"], pt["omega"], pt["tau"], direction=(1.0, 0.0), k=k2, weights=w2)
refs = TD.pulse_references(tab2, pt["omega"], pt["tau"], pt["E0"], ["xxx", "yxx"], k=k2, weights=w2)
big = max(abs(refs["xxx"][0]), abs(refs["yxx"][0]))
for a, c in enumerate(("xxx", "yxx")):
    r.close(f"PT AFM: injection current J^{c[0]}(after) / eta^{c} E0^2 sqrt(pi) tau", o_pt["injection"][a], refs[c][0],
            rtol=1e-2, atol=1e-3 * big, source="Sipe-Shkrebtii 2000 (photogalvanic.injection_current)")
r.close("PT AFM: linear shift charge (PT forbids it) / injection scale", abs(refs["xxx"][1]) / (big * pt["tau"]), 0.0,
        atol=1e-8, source="PT selection rule (Watanabe-Yanase 2021)")
fig["pulse"] = dict(t1=tp, J1=o_rm["J"][:, 0], tau1=rm["tau"], t2=tq, J2=o_pt["J"][:, 0], tau2=pt["tau"],
                    inj=refs["xxx"][0], sh=sh_rm)
stamp("4 PT AFM")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
f, ax = plt.subplots(2, 3, figsize=(12.0, 6.6))
a = ax[0, 0]
d = fig["a"]
a.plot(d["t"] * cfg["relaxation"]["gamma_R"], d["imp"] / d["imp"][0], color=COLOR["spin"])
a.set_xlabel(r"$\gamma_R t$")
a.set_ylabel(r"impulse response $J_x(t)/J_x(0^+)$")
a.set_title("(a) relaxation: impulse response", fontsize=9)
ins = a.inset_axes([0.45, 0.45, 0.5, 0.45])
ins.plot(d["w"], d["chi"].real, color=MUTED, lw=2.5, label=r"$\chi(\omega)$")
ins.plot(d["w"], d["ft"].real, "o", color=COLOR["spin"], ms=3, label="FT")
ins.plot(d["w"], d["chi"].imag, color=MUTED, lw=2.5, ls="--")
ins.plot(d["w"], d["ft"].imag, "s", color=COLOR["spin"], ms=3)
ins.set_xlabel(r"$\omega$", fontsize=7)
ins.tick_params(labelsize=6)
ins.legend(fontsize=6)
a = ax[0, 1]
d = fig["ttm"]
a.plot(d["t"], d["ttm"][:, 0], color=MUTED, lw=2.5, label="TTM")
a.plot(d["t"], d["ttm"][:, 2], color=MUTED, lw=2.5)
for rate, ls in zip(q2["rates_ee"], (":", "-")):
    a.plot(d["t"], d["micro"][rate][:, 0], ls, color=COLOR["heat"], label=rf"micro $T_e$, $\gamma_{{ee}}$={rate:g}")
    a.plot(d["t"], d["micro"][rate][:, 2], ls, color=INK, label=rf"micro $T_l$" if rate == q2["rates_ee"][-1] else None)
a.set_xlabel("t")
a.set_ylabel("temperature")
a.set_title("(b) hot electrons + Holstein phonons", fontsize=9)
a.legend(fontsize=7)
a = ax[0, 2]
d = fig["3tm"]
a.plot(d["t"], d["r3"]["Te"], color=COLOR["heat"], label=r"$T_e$")
a.plot(d["t"], d["r3"]["Ts"], color=COLOR["spin"], label=r"$T_s$")
a.plot(d["t"], d["r3"]["Tl"], color=INK, label=r"$T_l$")
a.set_xlabel("t")
a.set_ylabel("temperature (3TM)")
a.set_xlim(0.0, 8.0)
a2 = a.twinx()
a2.plot(d["t"], d["m3"]["m"], "--", color=COLOR["spin"], label="m (M3TM)")
a2.set_ylabel("m (M3TM)")
a.legend(fontsize=7, loc="upper right")
a2.legend(fontsize=7, loc="center right")
a.set_title("(c) three-temperature model and M3TM", fontsize=9)
a = ax[1, 0]
d = fig["mag"]
a.plot(d["tm"], d["fits"][:, 1], color=COLOR["spin"], label=r"$\mu$ (4m + phonons)")
a.plot(d["tm"], d["fits"][:, 0], color=COLOR["heat"], label=r"$T$ (4m + phonons)")
a.plot(d["t4"], d["f4"][:, 0], ":", color=COLOR["heat"], label=r"$T$ (4m only)")
a.plot(d["t4"], d["f4"][:, 1], ":", color=COLOR["spin"], label=r"$\mu$ (4m only)")
a.axhline(Tmag, color=MUTED, lw=0.8)
a.set_xlabel("t (1/J)")
a.set_title("(d) magnons after a pump: thermalization", fontsize=9)
a.legend(fontsize=7)
a = ax[1, 1]
a.semilogy(d["tg"] * d["Gmu"], np.abs(d["fg"][:, 1]), color=COLOR["spin"], label=r"$|\mu(t)|$ with Gilbert")
a.semilogy(d["tg"] * d["Gmu"], np.abs(d["fg"][0, 1]) * np.exp(-d["tg"] * d["Gmu"]), "--", color=MUTED,
           label=r"$e^{-\Gamma_\mu t}$, $\Gamma_\mu=\sum w\,2\alpha E/\sum w$")
a.set_xlabel(r"$\Gamma_\mu t$")
a.set_title("(e) chemical potential relaxation", fontsize=9)
a.legend(fontsize=7)
a = ax[1, 2]
d = fig["pulse"]
a.plot(d["t1"] / d["tau1"], d["J1"] / np.max(np.abs(d["J1"])), color=COLOR["light"], label="shift (Rice-Mele)")
a.plot(d["t2"] / d["tau2"], d["J2"] / abs(d["inj"]), "--", color=COLOR["light"], label="injection (PT AFM)")
a.axhline(np.sign(d["inj"]), color=MUTED, lw=0.8)
a.plot(d["t1"] / d["tau1"], np.exp(-(d["t1"] / d["tau1"]) ** 2), color=MUTED, lw=0.8, label=r"$|E(t)|^2$")
a.set_xlabel(r"$t/\tau$")
a.set_ylabel("second-order current (normalized)")
a.set_title("(f) photocurrents in a light pulse", fontsize=9)
a.legend(fontsize=7)
f.tight_layout()
save_figure(f, "tutorial_52_time_dependent_dynamics", out)
stamp("figure")
r.finish()
