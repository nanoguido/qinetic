"""Tutorial 48, microscopic check: accumulation at the edges of a kinetic ribbon against drift-diffusion.

Ferromagnetic honeycomb ribbon (examples/fm_honeycomb.toml: J = -1, D = 0.2, Bz = 0.1), zigzag edges along x, with the
temperature profile T = T0 + g y across it.  The kinetic ribbon of geometries.realspace (relaxation at rate 1/tau to
the local equilibrium of the bath, no gradient expansion) gives, at order g, the spin and energy deviations from the
local equilibrium near the edges (accumulation.ribbon_accumulation).  Drift-diffusion of the two coupled potentials
(magnon chemical potential mu and magnon temperature T_m; Cornelissen, Peters and van Wees, PRB 94, 014412 (2016)),
with the Boltzmann coefficients of the same bands (accumulation.bulk_channels) and relaxation time tau for both
densities, has no free parameter.  Checks:
  * interior current = bulk Boltzmann current (spin Seebeck and heat), sum rule int_0^{W/2} drho = tau j_y(0)
    (exact consequence of the kinetic equation, also obeyed by drift-diffusion);
  * edge values and decay lengths of the kinetic profiles against drift-diffusion: in the relaxation-time
    approximation the accumulation relaxes at the momentum rate, lambda is about one mean free path, and the
    diffusion closure is not controlled: the comparison measures how far it is off (reported, loose bounds).
Writes docs/images/tutorial_48_ribbon_kinetic.png and ribbon_kinetic.json in the results folder."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, save_figure, style, pick  # noqa: E402

from qinetic.analysis import tools as AN                       # noqa: E402
from qinetic.engines import accumulation as AC                # noqa: E402
from qinetic.engines.kinetic import QKTGrid                   # noqa: E402
from qinetic.geometries import realspace as RSP               # noqa: E402
from qinetic.inputs import config as C                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
out = results_folder("tutorial_48")
os.makedirs(out, exist_ok=True)
r = Report("Tutorial 48 (microscopic): kinetic ribbon against drift-diffusion, FM honeycomb")

T, Ny, Nkx, Nbulk = 1.0, pick(160, 40), pick(120, 30), pick(90, 30)
model = C.model_from_config(C.load(os.path.join(ROOT, "examples", "fm_honeycomb.toml")))
g = QKTGrid(model, N=Nbulk)
data = {}
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.3))
for tau, ls in ((2.0, "-"), (6.0, "--")):
    bc = AC.bulk_channels(g, T, tau, axis=1)
    # exact bulk current at this tau (site convention, interband included): j_y = -sigma / A per unit g
    j_exact = np.array([-AN.gradient_expansion(g, T, tau, comp=(1, 1), observable=o)["sigma"] / g.cell_area
                        for o in ("spin", "heat")])
    rib = RSP.Ribbon(model, Ny)
    y, res = AC.ribbon_accumulation(rib, T, tau, Nkx=Nkx)
    a2y = rib.lat.a2[1]
    W = rib.W
    dd, prof = AC.ribbon_prediction(bc, W, y, source=j_exact)
    lam = prof.lengths
    entry = dict(tau=tau, lengths=[float(x) for x in lam], y=y.tolist())
    mid = Ny // 2
    for k, (name, col) in enumerate((("spin", COLOR["spin"]), ("heat", COLOR["heat"]))):
        drho, jy = res[name]
        j_in = 0.5 * (jy[mid - 1] + jy[mid])                       # centre of the ribbon (between the two middle rows)
        r.close(f"tau = {tau:g}, {name}: interior j_y / exact bulk current", j_in, j_exact[k], rtol=1e-2,
                source="gradient_expansion (site)")
        print(f"tau = {tau:g}, {name}: Boltzmann (intraband) / exact bulk current = {bc.gradient_source[k] / j_exact[k]:.4f}")
        upper = drho[mid:].sum() * a2y
        r.close(f"tau = {tau:g}, {name}: accumulated per edge / (tau j_y(0))", upper / (tau * j_in), 1.0, rtol=2e-2,
                source="continuity (exact)")
        yf = np.linspace(0.0, W / 2, 20001)                     # the drift-diffusion profile on a fine grid
        dfin = (bc.chi @ prof.phi(yf))[k]
        dd_up = float(np.sum(0.5 * (dfin[1:] + dfin[:-1]) * np.diff(yf)))
        r.close(f"tau = {tau:g}, {name}: drift-diffusion accumulated per edge / (tau j_src)", dd_up / (tau * j_exact[k]),
                1.0, rtol=2e-2, source="continuity")
        edge_kin, edge_dd = drho[-1], dd[k][-1]
        dist = (y[-1] - y[mid:])
        ell_kin = np.sum(dist * drho[mid:]) / np.sum(drho[mid:])
        ell_dd = np.sum(dist * dd[k][mid:]) / np.sum(dd[k][mid:])
        r.true(f"tau = {tau:g}, {name}: edge value kinetic / drift-diffusion (0.3 - 3)", 0.3 < edge_kin / edge_dd < 3,
               f"{edge_kin / edge_dd:.3f}")
        r.true(f"tau = {tau:g}, {name}: decay length kinetic / drift-diffusion (0.3 - 3)", 0.3 < ell_kin / ell_dd < 3,
               f"{ell_kin:.3g} / {ell_dd:.3g} = {ell_kin / ell_dd:.3f}")
        entry[name] = dict(drho=drho.tolist(), jy=jy.tolist(), dd=dd[k].tolist(), j_bulk=float(j_exact[k]), j_boltzmann=float(bc.gradient_source[k]),
                           edge_ratio=float(edge_kin / edge_dd), length_kin=float(ell_kin), length_dd=float(ell_dd))
        a = ax[k]
        sel = y > y[-1] - 6 * max(lam)
        a.plot(y[-1] - y[sel], drho[sel] / (tau * j_exact[k]), "o", ms=2.5, color=col, ls="none",
               label=f"kinetic ribbon, $\\tau$ = {tau:g}")
        a.plot(y[-1] - y[sel], dd[k][sel] / (tau * j_exact[k]), ls, color=MUTED,
               label=f"drift-diffusion, $\\tau$ = {tau:g}")
    data[f"tau_{tau:g}"] = entry
for k, name in enumerate(("magnon spin", "energy")):
    ax[k].set_xlabel("distance from the edge (a)")
    ax[k].set_ylabel(r"$\delta\rho / (\tau j_y^{\rm bulk})$ (per $a$)")
    ax[k].set_title(f"{name} accumulation, FM ribbon, gradient across", fontsize=9)
    ax[k].legend(frameon=False, fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_48_ribbon_kinetic", out)
with open(os.path.join(out, "ribbon_kinetic.json"), "w") as f:
    json.dump(data, f, indent=1)
r.finish()
