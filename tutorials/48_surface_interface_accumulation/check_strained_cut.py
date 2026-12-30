"""Tutorial 48, net second-order heat current through a cut of a strained Neel antiferromagnet.

Model: input.toml (Neel AFM on the honeycomb lattice, J1 = 1, Kane-Mele D2 = 0.3, K = -0.1; Saez, Qaiumzadeh and
Troncoso 2026) plus a bond strain u on the vertical (y) bond, J_y = J1 (1 + u).  Strain breaks C3 and keeps PT and
the mirror M_y, so the second-order heat tensor (j_c = -kappa_cab d_aT d_bT, per cell, T = 1, tau = 2) has the
components x;xx, x;yy, y;xy.  The quantity asked for is Delta = kappa_xyy - kappa_yxy, the part that is not totally
symmetric (it vanishes with C3 and is odd in u).

What a cut measures.  A ribbon along e = (cos theta, sin theta) with T = T0 + g n.r (n normal to e) carries a net
current along e through its cross-section.  In a homogeneous medium the local current is a total derivative,
j_c = d_b[mu_cab(T) d_aT], and the net current per width tends, for W -> infinity, to
        I/W = (interior coefficient) + (1/2) d/dT [J_top^(1) - J_bottom^(1)],
the interior value being the bulk local coefficient e.kappa(n, n) and the second term the temperature derivative of
the first-order currents carried by the two edges (analysis.ribbon_edge_decomposition).  That term is a boundary
accumulation of the linear edge response, not a bulk quadrupole: it does not depend on W and it depends on the edge.

The totally symmetric part S of kappa deposits heat and is measured without edges (local heater, thermal grating;
tutorial 35 of the heater module); with M_y the remainder is fixed by Delta alone (accumulation.delta), so a ribbon
coefficient f(theta) and S give Delta = (f - S(theta)) / ((2/3) cos theta).  Two ribbons: zigzag edges along x
(theta = 0, measures kappa_x;yy) and zigzag edges along a2 (theta = 60 degrees, the same crystal rotated,
accumulation.rotated_config).  Delta is compared:
    bulk (Weyl local current, analysis.second_order_exact),
    ribbon interiors (site convention, = analysis.gradient_expansion of the same orientation),
    net current through the cut, W -> infinity (edges included).
Checks: rotated bulk tensor = rotation of the tensor (exact, same k points), interior = gradient_expansion (site),
net(W) -> limit; the u-odd part of Delta from every route is printed with its ratio to the bulk value.
Writes docs/images/tutorial_48_strained_cut.png and strained_cut.json in the results folder."""
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, save_figure, style, pick  # noqa: E402

from qinetic.analysis import tools as AN                       # noqa: E402
from qinetic.engines import accumulation as AC                 # noqa: E402
from qinetic.engines.kinetic import QKTGrid                    # noqa: E402
from qinetic.geometries import realspace as RSP                # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_48")
os.makedirs(out, exist_ok=True)
r = Report("Tutorial 48 (strained cut): net second-order heat current and kappa_xyy - kappa_yxy")
t0 = time.time()

T, TAU, U = 1.0, 2.0, 0.1
NK, NYS, NKX = pick(96, 30), pick((120, 200), (30, 50)), pick(60, 20)
base = C.load(os.path.join(HERE, "input.toml"))


def config(u, theta):
    cfg = copy.deepcopy(base)
    if u:
        cfg["interaction"] = list(cfg["interaction"]) + [dict(type="heisenberg", J=float(u), shell=1, direction=[0.0, 1.0])]
    if theta == 0:
        return cfg
    new, ang = AC.rotated_config(cfg, along=(0, 1), partner=(-1, 1))
    assert abs(ang - theta) < 1e-9, ang
    return new


rows = {}
for u in (U, -U, 0.0):
    g0 = QKTGrid(C.model_from_config(config(u, 0)), N=NK)
    kap = AN.second_order_exact(g0, T, TAU)                 # Weyl, per cell, [c, a, b]
    S = AC.symmetric_part(kap)
    rec = dict(kappa=kap.tolist(), delta_bulk=AC.delta(kap), S=S.tolist())
    for theta in (0, 60):
        m = C.model_from_config(config(u, theta))
        g = g0 if theta == 0 else QKTGrid(m, N=NK)
        if theta:
            kr = AN.second_order_exact(g, T, TAU)
            r.close(f"u = {u:+g}: rotated bulk kappa_x;yy (60 deg) / rotation of the tensor", kr[0, 1, 1],
                    AC.ribbon_component(kap, theta), rtol=1e-7, source="tensor rotation")
        ge = AN.gradient_expansion(g, T, TAU, comp=(0, 1))
        dec = {}
        for Ny in NYS:
            d = AN.ribbon_edge_decomposition(RSP.Ribbon(m, Ny), T, TAU, order=2, Nkx=NKX)
            dec[Ny] = d
            r.close(f"u = {u:+g}, theta = {theta}, Ny = {Ny}: interior / gradient_expansion (site)", d["interior"],
                    ge["kappa"], rtol=2e-3, source="local current = bulk")
        W = [RSP.Ribbon(m, Ny).W for Ny in NYS]
        net = [dec[Ny]["net"] for Ny in NYS]
        net_inf = float(np.polyfit(1.0 / np.array(W), net, 1)[1])
        lim = dec[NYS[-1]]["limit"]
        r.close(f"u = {u:+g}, theta = {theta}: net I/W extrapolated / interior + edge term", net_inf, lim, rtol=2e-2,
                atol=2e-3, source="ribbon_edge_decomposition")
        r.close(f"u = {u:+g}, theta = {theta}: gradient_expansion Weyl value / rotated bulk tensor", ge["weyl_kappa"],
                AC.ribbon_component(kap, theta), rtol=1e-6, source="second_order_exact")
        rec[theta] = dict(site=ge["kappa"], weyl=ge.get("weyl_kappa"), interior=dec[NYS[-1]]["interior"], net_inf=net_inf,
                          limit=lim, net={str(Ny): dec[Ny]["net"] for Ny in NYS},
                          edge_top=dec[NYS[-1]]["edge_top"], edge_bottom=dec[NYS[-1]]["edge_bottom"],
                          delta_interior=AC.delta_from_ribbon(dec[NYS[-1]]["interior"], theta, S),
                          delta_net=AC.delta_from_ribbon(lim, theta, S),
                          delta_site=AC.delta_from_ribbon(ge["kappa"], theta, S))
    rows[u] = rec
    print(f"u = {u:+g} done ({time.time() - t0:.0f} s)", flush=True)

odd = lambda f: 0.5 * (f(rows[U]) - f(rows[-U]))
d_bulk = odd(lambda q: q["delta_bulk"])
print(f"\nT = {T}, tau = {TAU}, u = +-{U}: per cell, sign of kappa^(n)")
print(f"{'route':42s} {'Delta(+u)':>11s} {'Delta(-u)':>11s} {'Delta(0)':>11s} {'odd part':>11s} {'odd/bulk':>9s}")
table = [("bulk, Weyl local current", lambda q: q["delta_bulk"])]
for th in (0, 60):
    table += [(f"ribbon {th} deg, site bulk (gradient_expansion)", lambda q, th=th: q[th]["delta_site"]),
              (f"ribbon {th} deg, interior", lambda q, th=th: q[th]["delta_interior"]),
              (f"ribbon {th} deg, net through the cut (W->inf)", lambda q, th=th: q[th]["delta_net"])]
summary = []
for lab, f in table:
    o = odd(f)
    print(f"{lab:42s} {f(rows[U]):+11.5f} {f(rows[-U]):+11.5f} {f(rows[0.0]):+11.5f} {o:+11.5f} {o / d_bulk:9.3f}")
    summary.append(dict(route=lab, plus=f(rows[U]), minus=f(rows[-U]), zero=f(rows[0.0]), odd=o, ratio=o / d_bulk))
# C3 at u = 0: exact for the tensor; the finite k grid (N = 96, finite-difference velocities) leaves ~1e-7
r.close("bulk Delta (Weyl) at u = 0 (C3)", rows[0.0]["delta_bulk"], 0.0, atol=1e-6, source="C3")
even = 0.5 * (rows[U]["delta_bulk"] + rows[-U]["delta_bulk"])
r.true("bulk Delta: even part O(u^2), small next to the odd part", abs(even) < 0.2 * abs(d_bulk),
       f"odd {d_bulk:+.6f}, even {even:+.6f}")
for th in (0, 60):
    r.close(f"Delta from the Weyl value of the {th} deg ribbon direction / bulk", AC.delta_from_ribbon(rows[U][th]["weyl"], th,
            np.array(rows[U]["S"])), rows[U]["delta_bulk"], rtol=0, atol=2e-6,
            source="M_y: kappa = S + R(Delta); the two Weyl routes agree to ~1e-6 absolute")
# the site convention of the ribbons assigns pair currents to their first site: not C3 covariant, and the intracell
# term it adds is of the size of Delta itself (reported, not a pass/fail comparison)
r.true("site convention: Delta(u = 0) of the 0 and 60 deg interiors (C3 would give 0)", True,
       f"{rows[0.0][0]['delta_interior']:+.5f}, {rows[0.0][60]['delta_interior']:+.5f}")
for th in (0, 60):
    o = odd(lambda q: q[th]["delta_net"])
    r.true(f"net current through the cut ({th} deg): edge dominated, |Delta_net odd| > 10 |Delta_bulk odd|",
           abs(o) > 10 * abs(d_bulk), f"{o:+.4f} vs {d_bulk:+.6f}")
with open(os.path.join(out, "strained_cut.json"), "w") as fh:
    json.dump(dict(T=T, tau=TAU, u=U, rows={str(k): v for k, v in rows.items()}, summary=summary), fh, indent=1)

# figure: second-order current across the theta = 0 ribbon (u = +-U) and the Delta routes
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
A = C.model_from_config(config(U, 0)).lattice.cell_area
for u, ls in ((U, "-"), (-U, "--")):
    m = C.model_from_config(config(u, 0))
    y, prof, _ = RSP.ribbon_profile(RSP.Ribbon(m, NYS[-1]), T, TAU, Nkx=NKX)
    ax[0].plot(y, -A * prof[2], ls, color=COLOR["heat"], label=f"u = {u:+g}")
    ax[0].axhline(rows[u][0]["site"], color=MUTED, lw=0.8, ls=ls)
ax[0].set_xlabel("y (a)"); ax[0].set_ylabel(r"$j_x^{(2)}$ per $(\partial_yT)^2$ (per cell)")
ax[0].set_title(r"zigzag ribbon, $\tau$ = 2: interior = bulk (gray), edge layers", fontsize=9)
ax[0].legend(frameon=False, fontsize=8)
labs = [s["route"].replace("ribbon ", "").replace(" (gradient_expansion)", "") for s in summary]
ax[1].barh(range(len(summary)), [s["odd"] for s in summary],
           color=[MUTED] + [COLOR["heat"] if "net" in s["route"] else INK for s in summary[1:]])
ax[1].set_yticks(range(len(summary))); ax[1].set_yticklabels(labs, fontsize=7); ax[1].invert_yaxis()
ax[1].axvline(d_bulk, color=MUTED, lw=0.8)
ax[1].set_xlabel(r"odd part in $u$ of $\Delta = \kappa_{x;yy} - \kappa_{y;xy}$ (per cell)")
ax[1].set_title(f"u = $\\pm${U}: local (bulk, interiors) vs net through the cut", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_48_strained_cut", out)
print(f"time {time.time() - t0:.0f} s")
r.finish()
