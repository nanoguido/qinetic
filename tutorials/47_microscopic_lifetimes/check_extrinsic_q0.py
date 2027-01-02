"""Tutorial 47, section: extrinsic tau^0 contributions to the second-order heat current of Bogoliubov magnons
(qinetic.engines.extrinsic_nonlinear).  The relaxation-time term of the quantum kinetic equation is replaced by the
disorder collision integral in the Born approximation (D. Culcer, A. Sekine and A. H. MacDonald, PRB 96, 035106
(2017); for the nonlinear anomalous Hall effect of PT-symmetric Dirac fermions R. B. Atencia, D. Xiao and D. Culcer,
PRB 108, L201115 (2023)), adapted to the statistical drive (the collision integral acting on the inhomogeneous Wigner
function, which carries the coordinate shift) and to bosons (projectors of K = eta H).  The powers of tau are
extracted exactly with a Cauchy integral over complex disorder strengths.  Checks:
  * literature: massive Dirac fermions with white noise, energy-resolved linear response: the Born populations give
    sigma_xx and the disorder-induced interband coherence the side jump of N. A. Sinitsyn et al., PRB 75, 045315
    (2007), Eqs. (54), (58); the anomalous-distribution and skew parts are compared with Eqs. (58), (68);
  * relaxation-time limit = engines.responses.second_order(tau = tau_n(k)) at every power of tau;
  * a ferromagnet in BdG form = the number-conserving basis;
  * PT: no tau^1 heat current, a tau^1 spin current; tau^0 independent of the impurity concentration;
  * the linear spin Nernst side jump = the semiclassical one (engines.impurity);
  * the key result: the tau^0 heat coefficient with disorder (Born) against the intrinsic (relaxation-time) one of
    the paper, versus temperature and D2, Neel honeycomb antiferromagnet, impurities on both sublattices.
Conventions: hbar = k_B = 1; per cell, j_c = -sum kappa^(n)_{c;ab} d_aT d_bT (engines.responses).
Writes docs/images/tutorial_47_extrinsic_q0.png."""
import os
import sys
import time

import numpy as np

# the Born-Markov (Redfield) collision integral without the fourth-order rates: the theory these checks document
# (engines.extrinsic_nonlinear, BORN FORMS; README "Born forms")
LEGACY = dict(form="redfield", fourth=False)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import extrinsic_nonlinear as EX            # noqa: E402
from qinetic.engines import impurity as IM                        # noqa: E402
from qinetic.engines import responses as RS                       # noqa: E402
from qinetic.engines.kinetic import QKTGrid                       # noqa: E402
from qinetic.inputs import config as C                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_47")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 47, section: extrinsic tau^0 second-order heat current (Born quantum kinetics)")

# grid, delta width (sigma > v dk) and disorder of this section: impurities on both sublattices, density per cell
N, SIG = pick(24, 10), 0.3      # N = 30: tau^0 within 1e-4 per cell (convergence runs)
NI, V = 0.02, 0.4
TEMPS = [0.4, 0.55, 0.7, 0.85, 1.0, 1.2]
D2S = [0.1, 0.2, 0.3, 0.4]
T0 = 0.7


def afm(D=None, bdg=False):
    c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    c["model"] = dict(cfg["model"], bdg=bdg)
    c["interaction"] = [dict(x) for x in cfg["interaction"]]
    if D is not None:
        c["interaction"][1]["D"] = D
    return C.model_from_config(c)


def fm(bdg=False):
    c = {"model": {"name": "honeycomb FM", "S": 1.0, "bdg": bdg},
         "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [-0.8660254037844386, 1.5],
                     "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, 1]},
         "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}, {"type": "dmi", "D": 0.2, "shell": 2}],
         "anisotropy": {"K": [-0.1, -0.3]}, "field": {"Bz": 0.0}}
    return C.model_from_config(c)


def invariants(k):
    """The two C3 invariants of a second-order tensor k[c, a, b] (C3: kappa_xxx = -kappa_xyy = -kappa_yxy and
    kappa_yyy = -kappa_yxx = -kappa_xxy): averages over the four components of each."""
    A = (k[0, 0, 0] - k[0, 1, 1] - k[1, 0, 1] - k[1, 1, 0]) / 4
    B = (k[1, 1, 1] - k[1, 0, 0] - k[0, 0, 1] - k[0, 1, 0]) / 4
    return A, B


big = lambda X: float(np.max(np.abs(X)))
hall = lambda L: 0.5 * (L[0, 1] - L[1, 0])

# ------------------------------------------------------------------ 1. massive Dirac fermions (literature)
Delta, E0, WS, SD = 0.3, 0.7, 0.04, 0.03


class Window:
    """Energy window w(E) in place of d_T f0: the linear response is then int dE w(E) s(E) (shell kernels s)."""
    name = "fermi"

    @staticmethod
    def occ_dT(L, T):
        return np.exp(-0.5 * ((L - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS), np.zeros_like(L)


H, dH = IM.dirac_hamiltonian(1.0, Delta)
span = 4 * WS + 6 * SD
kd, wd = EX.polar_grid(np.sqrt((E0 - span) ** 2 - Delta ** 2), np.sqrt((E0 + span) ** 2 - Delta ** 2), pick(50, 14), pick(36, 10))
exd = EX.ExtrinsicNonlinear(EX.Bands.continuum(H, dH, kd, wd, stats=Window()),
                            [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(0.05))], SD, **LEGACY)
lp = exd.linear_parts(1.0, "number")
Es = np.linspace(E0 - 6 * WS, E0 + 6 * WS, pick(2001, 201))
wt = np.exp(-0.5 * ((Es - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS) * (Es[1] - Es[0])
cf = {k_: float(np.sum(wt * v_)) for k_, v_ in IM.dirac_closed_forms(Es, Delta, 1.0, 0.05, 0.0).items()}
r.close("Dirac: sigma_xx (Born populations) / Sinitsyn Eq. (54)", lp["drude"][0, 0] / cf["sigma_xx"], 1.0, rtol=2e-2,
        source="PRB 75, 045315")
r.close("Dirac: sigma_xy side jump (disorder-induced coherence) / Eq. (58)", hall(lp["side_jump"]) / cf["sj"], 1.0,
        rtol=2e-2, source="PRB 75, 045315")
print("\nDirac, energy-resolved linear Hall parts (window at E0 = %g, Delta = %g), per q^2:" % (E0, Delta))
for key in ("side_jump", "adist", "coherence", "skew", "intrinsic"):
    print(f"  Born kinetic {key:10s} {hall(lp[key]): .5e}")
print(f"  Sinitsyn: sj {cf['sj']: .5e}  adist {cf['adist']: .5e}  sk4 (Gaussian) {cf['sk4']: .5e}")
print(f"  adist + coherence = {hall(lp['adist']) + hall(lp['coherence']): .5e}")
print(f"  ({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ 2. consistency (small grid)
model = afm()
N_S = pick(12, 6)                   # one grid for the kinetic and the semiclassical side
gs = QKTGrid(model, N=N_S)
exs = EX.ExtrinsicNonlinear(EX.Bands.from_grid(gs), IM.site_impurities(model, NI, V, V), SIG, **LEGACY)
tau = exs.tau.reshape(gs.L.shape)
res = exs.coefficients([T0], ("heat", "spin"), ("rta", "full"))
for o in ("heat", "spin"):
    ref = RS.second_order(gs, T0, o, "gradient", tau=tau)["tau"]
    # spin: zero at every order (PT, alpha/beta degenerate with opposite S^z): measured against the heat tau^0 size
    for n in (2, 0):
        scale = big(ref[n]) if o == "heat" else big(res["rta"][T0]["heat"][0])
        r.close(f"relaxation-time limit, {o} tau^{n}: max |Born-kinetic('rta') - responses| / scale",
                big(res["rta"][T0][o][n] - ref[n]) / scale, 0.0, atol=1e-8,
                source="responses.second_order(tau=tau_n(k))")
heat, spin = res["full"][T0]["heat"], res["full"][T0]["spin"]
r.close("PT: heat tau^1 / heat tau^0 (Born, full)", big(heat[1]) / big(heat[0]), 0.0, atol=1e-8,
        source="odd number of PT-odd factors")
r.true("PT: spin tau^1 survives (side jump, anomalous distribution)", big(spin[1]) > 1e-3 * big(heat[0]),
       f"{big(spin[1]):.3e}")
ex2 = EX.ExtrinsicNonlinear(EX.Bands.from_grid(gs), IM.site_impurities(model, 2 * NI, V, V), SIG, **LEGACY)
h2 = ex2.coefficients([T0], ("heat",), ("full",))["full"][T0]["heat"]
r.close("n_i -> 2 n_i: heat tau^0 ratio (Gaussian disorder: independent of n_i)", big(h2[0]) / big(heat[0]), 1.0,
        rtol=1e-7)
r.close("n_i -> 2 n_i: heat tau^2 ratio", big(h2[2]) / big(heat[2]), 0.25, rtol=1e-7)
lps = exs.linear_parts(T0, "spin")
scs = IM.BogoliubovImpurityTransport(model, N_S, IM.site_impurities(model, NI, V, V), (0.0, np.inf), SIG,
                                    cutoff=8.0).tensors(T0, "spin")
r.close("linear spin Nernst: side jump (Born coherence) / semiclassical", -hall(lps["side_jump"]) / scs["hall"]["side_jump"],
        1.0, rtol=1e-6, source="engines.impurity (Sinitsyn 2007)")
fmres = {}
for b_ in (False, True):
    mf = fm(b_)
    gf = QKTGrid(mf, N=pick(9, 5), shift=0.5)
    fmres[b_] = EX.ExtrinsicNonlinear(EX.Bands.from_grid(gf), IM.site_impurities(mf, NI, V, V), SIG, **LEGACY).coefficients(
        [T0], ("heat",), ("full",))["full"][T0]["heat"]
r.close("FM in BdG form - number conserving: heat tau^0, max |difference| / max", big(fmres[True][0] - fmres[False][0])
        / big(fmres[False][0]), 0.0, atol=1e-6, source="hole columns never connected")   # floor: eps/h^2 in J2
print(f"  ({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ 3. key result: extrinsic vs intrinsic tau^0 heat
def scan(D, temps, sigma=SIG):
    m_ = afm(D)
    g_ = QKTGrid(m_, N=N)
    ex_ = EX.ExtrinsicNonlinear(EX.Bands.from_grid(g_), IM.site_impurities(m_, NI, V, V), sigma, n_cauchy=8, **LEGACY)
    res_ = ex_.coefficients(temps, ("heat",), ("rta", "coherent", "full"))
    return {T_: {v: invariants(res_[v][T_]["heat"][0])[0] for v in ("rta", "coherent", "full")} for T_ in res_["rta"]}


rows = scan(0.3, TEMPS)
rowsD = {D: (rows[T0] if D == 0.3 else scan(D, [T0])[T0]) for D in D2S}
rows_s = scan(0.3, [0.4, T0, 1.0], sigma=SIG + 0.1)                    # width of the delta: robustness
print(f"\nkappa^(0)_xxx = -kappa^(0)_xyy = -kappa^(0)_yxy per cell (C3 invariant), N = {N}, sigma = {SIG}, "
      f"impurities on both sublattices (Born: independent of n_i and V0)")
print(f"  {'T':>5s} {'D2':>5s} {'intrinsic (RTA)':>16s} {'Born, no shift':>15s} {'Born, full':>12s} {'extrinsic':>12s}"
      f" {'|ext/int|':>9s}")
for T_ in TEMPS:
    x = rows[T_]
    print(f"  {T_:5.2f} {0.3:5.2f} {x['rta']:16.4e} {x['coherent']:15.4e} {x['full']:12.4e} {x['full'] - x['rta']:12.4e}"
          f" {abs(x['full'] - x['rta']) / abs(x['rta']):9.2f}")
for D in D2S:
    x = rowsD[D]
    print(f"  {T0:5.2f} {D:5.2f} {x['rta']:16.4e} {x['coherent']:15.4e} {x['full']:12.4e} {x['full'] - x['rta']:12.4e}"
          f" {abs(x['full'] - x['rta']) / abs(x['rta']):9.2f}")
for T_, x in rows_s.items():
    print(f"  sigma = {SIG + 0.1:g}: T = {T_:4.2f}  intrinsic {x['rta']: .4e}  full {x['full']: .4e}  extrinsic "
          f"{x['full'] - x['rta']: .4e}   (sigma = {SIG:g}: {rows[T_]['full'] - rows[T_]['rta']: .4e})")
# mechanisms at T0 (the variants do not commute: the parts depend on the order of insertion, module text)
m3 = afm(0.3)
ex3 = EX.ExtrinsicNonlinear(EX.Bands.from_grid(QKTGrid(m3, N=N)), IM.site_impurities(m3, NI, V, V), SIG, n_cauchy=8, **LEGACY)
dec = {v: invariants(ex3.coefficients([T0], ("heat",), (v,))[v][T0]["heat"][0])[0] for v in EX.VARIANTS}
dec["full, J1 only"] = invariants(ex3.coefficients([T0], ("heat",), ("full",), 1.0, 0.0)["full"][T0]["heat"][0])[0]
dec["full, J2 only"] = invariants(ex3.coefficients([T0], ("heat",), ("full",), 0.0, 1.0)["full"][T0]["heat"][0])[0]
print(f"\nmechanisms, T = {T0:g}, D2 = 0.3 (kappa^(0)_xxx per cell):")
for k_, v_ in dec.items():
    print(f"  {k_:16s} {v_: .4e}")
ratio = np.array([abs(rows[T_]["full"] - rows[T_]["rta"]) / abs(rows[T_]["rta"]) for T_ in TEMPS])
r.true("extrinsic tau^0 heat comparable to the intrinsic one (|ext/int| > 0.3 at some T)", np.max(ratio) > 0.3,
       f"max |ext/int| = {np.max(ratio):.2f}", source="this section")
print(f"  ({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
ax = axs[0]
ax.plot(TEMPS, [rows[T_]["rta"] for T_ in TEMPS], "o-", color=MUTED, label="intrinsic (relaxation time)")
ax.plot(TEMPS, [rows[T_]["full"] - rows[T_]["rta"] for T_ in TEMPS], "s-", color=COLOR["heat"], alpha=0.55,
        label="extrinsic (Born)")
ax.plot(TEMPS, [rows[T_]["full"] for T_ in TEMPS], "D-", color=COLOR["heat"], label="total (Born)")
ax.axhline(0, color=INK, lw=0.6)
ax.set_xlabel(r"$k_BT$ (J)")
ax.set_ylabel(r"$\kappa^{(0)}_{xxx}$ per cell")
ax.set_title(r"(a) $\tau^0$ heat coefficient, $D_2 = 0.3$ J", fontsize=9)
ax.legend(fontsize=7)
ax = axs[1]
ax.plot(D2S, [rowsD[D]["rta"] for D in D2S], "o-", color=MUTED, label="intrinsic")
ax.plot(D2S, [rowsD[D]["full"] - rowsD[D]["rta"] for D in D2S], "s-", color=COLOR["heat"], alpha=0.55,
        label="extrinsic")
ax.plot(D2S, [rowsD[D]["full"] for D in D2S], "D-", color=COLOR["heat"], label="total")
ax.axhline(0, color=INK, lw=0.6)
ax.set_xlabel(r"$D_2$ (J)")
ax.set_title(rf"(b) versus $D_2$, $k_BT$ = {T0:g} J", fontsize=9)
ax.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_47_extrinsic_q0", out)
print(f"\n({time.time() - t0:.0f} s)")
r.finish()
