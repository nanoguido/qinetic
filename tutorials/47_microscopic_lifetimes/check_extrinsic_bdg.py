"""Tutorial 47, section: extrinsic (disorder) Hall responses of Bogoliubov magnons (qinetic.engines.impurity,
sector_states / BogoliubovImpurityTransport).  The side jump, anomalous distribution and skew scattering of
N. A. Sinitsyn et al., PRB 75, 045315 (2007), with para-unitary amplitudes: the T matrix uses the resolvent
(E - K0)^-1 eta = sum_n s_n t_n t_n^dag / (E - L_n) over particle and hole columns, the wave packet the Berry connection
i t^dag eta d_k t (R. Matsumoto and S. Murakami, PRL 106, 197202 (2011)).  Checks (independent of each other):
  * a ferromagnet written in the BdG basis gives exactly the number-conserving result (all parts, first and second
    order in the gradient);
  * the Neel antiferromagnet in the reduced basis (two sectors, alpha and beta) equals the BdG basis (one sector);
  * PT symmetry (impurities on both sublattices, star defects on A and on B): the beta tensors are the transposed
    alpha ones, so the heat Hall parts cancel (no thermal Hall without a field) and the spin Nernst parts add;
  * scaling with the impurity concentration: side jump, anomalous distribution and Gaussian skew independent of
    n_i, the V1^3 skew and kappa_xx proportional to 1/n_i;
  * second order in grad T: the Boltzmann Drude term against the kinetic engine (relaxation-time limit), and the
    size of the extrinsic terms linear in one insertion (tau^1 spin current) against the intrinsic tau^1 spin and
    tau^0 heat coefficients with the same tau_n(k).
Conventions: hbar = k_B = 1; linear J = L (-grad T), per unit area; second order per cell as engines.responses,
j_c = -sum kappa^(2)_{c;ab} d_aT d_bT.  Writes docs/images/tutorial_47_extrinsic_bdg.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import impurity as IM                    # noqa: E402
from qinetic.engines import lifetimes as LT                   # noqa: E402
from qinetic.engines import responses as RS                   # noqa: E402
from qinetic.engines.kinetic import QKTGrid                   # noqa: E402
from qinetic.inputs import config as C                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_47")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 47, section: extrinsic Hall of Bogoliubov magnons (side jump, anomalous distribution, skew)")

# disorder of this section: density per cell, V0 = V1 (J); grid and delta width
N, SIG, T = pick(18, 8), 0.3, 0.7
NI, V = 0.02, 0.4
WINDOW = (0.0, np.inf)


def afm(bdg=False):
    c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    c["model"] = dict(cfg["model"], bdg=bdg)
    return C.model_from_config(c)


def fm(bdg=False):
    c = {"model": {"name": "honeycomb FM", "S": 1.0, "bdg": bdg},
         "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [-0.8660254037844386, 1.5],
                     "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, 1]},
         "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}, {"type": "dmi", "D": 0.2, "shell": 2}],
         "anisotropy": {"K": -0.1}, "field": {"Bz": 0.0}}
    return C.model_from_config(c)


# AFM star defect: exchange changed on the three bonds of a site (dJ S_i.S_j -> [[1, 1], [1, 1]] in the reduced basis
# (a, b^dag)) plus an on-site term on the centre; C3 symmetric, conserves S^z.
U_STAR = np.array([[3.7, 1, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], float)


def star(model, centre, n=NI):
    if centre == "A":
        return IM.cluster_impurity(model, U_STAR, [(0, 0), (0, 0), (0, 1), (-1, 1)], n, V, V, "star A",
                                   orbitals=[0, 1, 1, 1])
    return IM.cluster_impurity(model, U_STAR, [(0, 0), (0, 0), (0, -1), (1, -1)], n, V, V, "star B",
                               orbitals=[1, 0, 0, 0])


def maxrel(a, b, keys=IM.PARTS):
    scale = max(np.max(np.abs(a["drude"])), 1e-300)
    return max(float(np.max(np.abs(a[k] - b[k]))) for k in keys) / scale


# ------------------------------------------------------------------ 1. ferromagnet in BdG form
nc, bd = fm(False), fm(True)
M = np.array([[1.6, -1.0 + 0.3j], [-1.0 - 0.3j, 1.0]])
Z = np.zeros((2, 2))
ch_nc = IM.site_impurities(nc, NI, V, V) + [IM.cluster_impurity(nc, M, [(0, 0), (0, 1)], NI, V, V)]
ch_bd = IM.site_impurities(bd, NI, V, V) + [IM.cluster_impurity(bd, np.block([[M, Z], [Z, M.T]]),
                                                                 [(0, 0), (0, 1), (0, 0), (0, 1)], NI, V, V)]
tr_nc = IM.ImpurityTransport(LT.grid_states(nc, N, WINDOW, SIG), ch_nc)
tr_bd = IM.BogoliubovImpurityTransport(bd, N, ch_bd, WINDOW, SIG)
r.close("FM in BdG form - number conserving: max |difference| / kappa_xx (linear, all parts)",
        maxrel(tr_nc.tensors(T, "heat"), tr_bd.tensors(T, "heat")), 0.0, atol=1e-8,
        source="hole columns never connected: exact")
r.close("FM in BdG form - number conserving: second order, max |difference| / Drude",
        maxrel(tr_nc.second_order(T, "heat"), tr_bd.second_order(T, "heat")), 0.0, atol=1e-8)

# ------------------------------------------------------------------ 2. reduced basis = BdG basis (antiferromagnet)
kap = 0.7
res = {}
for b in (False, True):
    model = afm(b)
    if b:
        Mb, Dl = np.diag([1 + kap, 1.0]), np.array([[0.0, 1.0], [1.0, 0.0]])
        U = np.block([[Mb, Dl], [Dl, Mb]])
    else:
        U = np.array([[1 + kap, 1.0], [1.0, 1.0]])
    bond = IM.cluster_impurity(model, U, [(0, 0)] * U.shape[0], NI, V, V, "bond")
    tr = IM.BogoliubovImpurityTransport(model, N, IM.site_impurities(model, NI, V, V) + [bond], WINDOW, SIG)
    res[b] = (tr.tensors(T, "heat"), tr.tensors(T, "spin"), list(tr.sectors))
r.equal("AFM sectors: reduced basis / BdG basis", f"{res[False][2]} / {res[True][2]}", "['alpha', 'beta'] / ['bdg']")
r.close("AFM reduced basis - BdG basis: heat, max |difference| / kappa_xx", maxrel(res[False][0], res[True][0]), 0.0,
        atol=1e-6, source="two exact representations")
r.close("AFM reduced basis - BdG basis: spin Nernst, max |difference| / alpha_xx", maxrel(res[False][1], res[True][1]),
        0.0, atol=1e-6)

# ------------------------------------------------------------------ 3. PT symmetry
model = afm(False)
A = model.lattice.cell_area
chs = IM.site_impurities(model, NI, V, V) + [star(model, "A"), star(model, "B")]
trA = IM.BogoliubovImpurityTransport(model, N, chs, WINDOW, SIG)
heat, spin = trA.tensors(T, "heat"), trA.tensors(T, "spin")
ha, hb = heat["sectors"]["alpha"], heat["sectors"]["beta"]
kxx = ha["drude"][0, 0]
parts = ("side_jump", "adist", "skew3", "skew4")
for key in parts:
    r.close(f"PT: kappa_xy^{key}, (alpha + beta) / |alpha|", (ha["hall"][key] + hb["hall"][key]) / abs(ha["hall"][key]),
            0.0, atol=1e-6, source="beta = alpha^T")
    r.close(f"PT: spin Nernst alpha_xy^{key}, total / alpha sector", spin["hall"][key]
            / spin["sectors"]["alpha"]["hall"][key], 2.0, rtol=1e-6)
print("\nLinear Hall parts (per cell, T = %g J, n_i = %g per cell for every channel):" % (T, NI))
print(f"  {'part':10s} {'kappa_xy alpha':>15s} {'kappa_xy beta':>15s} {'alpha_xy spin':>15s}")
for key in parts:
    print(f"  {key:10s} {A * ha['hall'][key]:15.4e} {A * hb['hall'][key]:15.4e} {A * spin['hall'][key]:15.4e}")
print(f"  kappa_xx (Boltzmann, both sectors) = {A * heat['drude'][0, 0]:.4e}")

# ------------------------------------------------------------------ 4. scaling with the concentration
sc = [IM.bogoliubov_hall(model, N, [star(model, "A", n)], WINDOW, SIG, T, "spin") for n in (NI, 2 * NI)]
for key, ratio in (("side_jump", 1.0), ("adist", 1.0), ("skew4", 1.0), ("skew3", 2.0)):
    r.close(f"n_i -> 2 n_i: alpha_xy^{key}(n_i) / alpha_xy^{key}(2 n_i)", sc[0]["hall"][key] / sc[1]["hall"][key],
            ratio, rtol=1e-6, source="Sinitsyn 2007: sj, adist, Gaussian skew ~ n_i^0; V1^3 skew ~ 1/n_i")
r.close("n_i -> 2 n_i: alpha_xx ratio", sc[0]["drude"][0, 0] / sc[1]["drude"][0, 0], 2.0, rtol=1e-6)

# ------------------------------------------------------------------ 5. second order in grad T
g = QKTGrid(model, N=N)
gam = 0.4
rta = IM.BogoliubovImpurityTransport(model, N, [LT.ConstantRate(gam)], WINDOW, SIG).second_order(T, "heat")
ref = RS.second_order(g, T, "heat", "gradient", tau=1 / gam)["tau"][2]
r.close("second order, relaxation-time limit: Boltzmann Drude / engine tau^2 term (max component)",
        float(np.max(np.abs(-A * rta["drude"]))) / float(np.max(np.abs(ref))), 1.0, rtol=1e-6,
        source="kinetic engine, gradient drive")
s2h, s2s = trA.second_order(T, "heat"), trA.second_order(T, "spin")
tau = IM.tau_on_grid(model, N, chs, WINDOW, SIG, full=False)                  # Matthiessen tau_n(k) > 0
intr_h = RS.second_order(g, T, "heat", "gradient", tau=tau)["tau"]
intr_s = RS.second_order(g, T, "spin", "gradient", tau=tau)["tau"]
big = lambda X: float(np.max(np.abs(X)))
for key in parts:
    r.close(f"second order, PT: heat {key} / heat Drude", big(s2h[key]) / big(s2h["drude"]), 0.0, atol=1e-8,
            source="terms linear in one insertion are PT odd")
print("\nSecond order (per cell, max |component| of kappa^(2)_{c;ab}, same disorder, tau_n(k) from tau_on_grid):")
print(f"  intrinsic heat tau^0 (quantum metric)   {big(intr_h[0]):.4e}")
print(f"  intrinsic heat tau^2 (Drude)             {big(intr_h[2]):.4e}   Boltzmann: {big(A * s2h['drude']):.4e}")
print(f"  intrinsic spin tau^1 (Berry dipole)      {big(intr_s[1]):.4e}   (zero: C3 forbids the dipole)")
ext = {}
for key in parts:
    ext[key] = big(A * s2s[key])
    print(f"  extrinsic spin {key:10s} (tau^{2 if key == 'skew3' else 1})   {ext[key]:.4e}"
          f"   ratio to the intrinsic heat tau^0 coefficient: {ext[key] / big(intr_h[0]):.3g}")
print("  extrinsic heat terms linear in one insertion: zero by PT; the tau^0 competitors of the quantum-metric term are"
      " quadratic in the insertions (module text) and are not computed")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
x = np.arange(len(parts))
ax = axs[0]
ax.bar(x - 0.27, [A * ha["hall"][k] for k in parts], 0.27, color=COLOR["heat"], label=r"$\alpha$ magnons")
ax.bar(x, [A * hb["hall"][k] for k in parts], 0.27, color=COLOR["heat"], alpha=0.45, label=r"$\beta$ magnons")
ax.bar(x + 0.27, [A * heat["hall"][k] for k in parts], 0.27, color=MUTED, label=r"sum (PT: 0)")
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(x); ax.set_xticklabels(["side jump", "anom. dist.", r"skew $V_1^3$", "skew Gauss."], fontsize=8)
ax.set_ylabel(r"$\kappa_{xy}$ per cell")
ax.set_title(rf"(a) extrinsic thermal Hall parts, $k_BT$ = {T:g} J", fontsize=9)
ax.legend(fontsize=7)
ax = axs[1]
vals = [big(intr_h[0]), 0.0, ext["side_jump"], ext["adist"], ext["skew3"], ext["skew4"]]
cols = [MUTED, COLOR["heat"]] + [COLOR["spin"]] * 4
ax.bar(np.arange(len(vals)), vals, color=cols)
ax.set_xticks(np.arange(len(vals)))
ax.set_xticklabels(["heat\nintrinsic\n" + r"$\tau^0$", "heat\nextrinsic\n(PT: 0)", "spin\nside jump",
                    "spin\nanom. d.", "spin\nskew " + r"$V_1^3$", "spin\nskew G."], fontsize=7)
ax.set_ylabel(r"max $|\kappa^{(2)}_{c;ab}|$, $|\alpha^{(2)}_{c;ab}|$ per cell")
ax.set_title("(b) second order: one extrinsic insertion", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_47_extrinsic_bdg", out)
print(f"\n({time.time() - t0:.0f} s)")
r.finish()
