"""Tutorial 41: dipolar spin waves of a YIG film (qinetic.models.dipolar) and magnon condensation at the two minima
+-k_min of the backward-volume branch (qinetic.analysis.bec).  Checks:
  * the layer of input.toml is the coarse-grained YIG of yig_film (Kreisel et al., EPJ B 71, 59 (2009)), and with
    the Ewald dipolar sums its uniform mode is sqrt(h (h + 3/2 c S E_d)), c = sum' 1/R^3 = 9.0336 (Zucker 1974);
  * films of L = 10 and 20 layers (d = 50 nm), extrapolated in 1/L to the continuum: Kittel's uniform mode
    sqrt(h (h + w_M)), the backward-volume (k || M) and Damon-Eshbach (k perpendicular to M) branches, the minimum
    +-k_min, its depth and the pocket masses against the lowest mode of Kalinikos and Slavin, J. Phys. C 19, 7013 (1986),
    Eq. 45 (diagonal approximation; its neglected coupling to the first thickness mode shows in the Damon-Eshbach
    geometry and shrinks with the film thickness);
  * the magnon gas of the two pockets (MagnonGas.window): densities n(mu) against the two-pocket parabolic formula
    -(2 m T / 2 pi) ln(1 - e^{(mu - E_min)/T}), the condensate shared equally by +-k_min (ideal gas, Demokritov et al.,
    Nature 443, 430 (2006)), and the contact-interaction coefficients of the two condensates.
Writes docs/images/tutorial_41_dipolar_yig_bec.png."""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from checks import Report, inputs, save_figure, style, pick  # noqa: E402

from qinetic.analysis import bec as B                             # noqa: E402
from qinetic.inputs import config as C                            # noqa: E402
from qinetic.models import dipolar as DP                          # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else None
r = Report("Tutorial 41: dipolar magnons of a YIG film and condensation at +-k_min")
t0 = time.time()
cfg = inputs(HERE)
film = cfg["film"]
d_m, H_Oe = film["thickness_nm"] * 1e-9, film["field_Oe"]

# ------------------------------------------------------------------------------------------------ 1. the layer
p = DP.yig_film(d_m, H_Oe, cell=film["cells"][0])
r.close("input.toml S = M_s l^3 / 2 mu_B", cfg["model"]["S"], p["S"], rtol=1e-5, source="yig_film (Kreisel et al.)")
r.close("input.toml |J| S = rho_ex / l^2 (GHz)", abs(cfg["interaction"][0]["J"]) * cfg["model"]["S"], p["wex"],
        rtol=1e-5, source="YIG stiffness 5.17e-13 Oe m^2")
r.close("input.toml gamma H (GHz)", cfg["field"]["B"][0], p["h"], rtol=1e-4, source="2.80 GHz/kOe x 1000 Oe")
layer = DP.add_dipolar(C.model_from_config(cfg), p["Ed"])
S, h = cfg["model"]["S"], cfg["field"]["B"][0]
r.close("one layer + Ewald dipoles: uniform mode (GHz)", DP.bdg_energies(layer, np.zeros((1, 2)))[0, 0],
        math.sqrt(h * (h + 1.5 * DP.square_lattice_sum() * S * p["Ed"])), rtol=1e-10,
        source="sqrt(h (h + 3/2 c S E_d)), c = 4 zeta(3/2) beta(3/2)")


# ------------------------------------------------------------------------------------------------ 2. films
def build(d, cell):
    q = DP.yig_film(d, H_Oe, cell=cell)
    return q, DP.film_ferromagnet(q["L"], q["S"], q["J"], B=q["h"], Ed=q["Ed"])


def extrap(f1, f2):
    """1/L Richardson extrapolation from L and 2L (surface layers: O(1/L))."""
    return 2 * f2 - f1


films = [build(d_m, c) for c in film["cells"]]                   # L = 10, 20
p1, m1 = films[0]
p2, m2 = films[1]
L1, L2 = p1["L"], p2["L"]
h, wM = p1["h"], p1["wM"]
wex_d = p1["wex"] / p1["d"] ** 2                                  # exchange in units of (1/d)^2: same for every cell
ks = DP.backward_volume_minimum(1.0, h, wM, wex_d)                # continuum film, k in units of 1/d
E0 = [DP.bdg_energies(m, np.zeros((1, 2)))[0, 0] for m in (m1, m2)]
r.close(f"uniform mode (GHz), L = {L1}, {L2} -> 1/L = 0", extrap(*E0), DP.kittel(h, wM, (0, 1, 0)), rtol=1e-4,
        source="Kittel sqrt(h (h + w_M))")


def branch(m, q, kd, phi):
    k = kd / q["d"] * np.array([math.cos(phi), math.sin(phi)])
    return DP.bdg_energies(m, k[None])[0, 0]


for kd in (0.5, 1.0):
    E = extrap(branch(m1, p1, kd, 0.0), branch(m2, p2, kd, 0.0))
    r.close(f"backward volume, kd = {kd} (GHz)", E, DP.kalinikos_slavin(kd, 1.0, h, wM, wex_d, phi=0.0), rtol=1e-3,
            source="Kalinikos-Slavin Eq. 45 (n = 0)")
for kd, tol in ((0.1, 1e-3), (0.5, 1e-2)):
    E = extrap(branch(m1, p1, kd, math.pi / 2), branch(m2, p2, kd, math.pi / 2))
    r.close(f"Damon-Eshbach, kd = {kd} (GHz)", E, DP.kalinikos_slavin(kd, 1.0, h, wM, wex_d, phi=math.pi / 2),
            rtol=tol, source="KS Eq. 45; n = 0-1 coupling neglected there")

pk = [DP.pocket(m, 4 * ks["k_min"] / q["d"]) for q, m in films]
kmin = extrap(*[x["k_min"] * q["d"] for x, (q, _) in zip(pk, films)])           # in 1/d
Emin = extrap(*[x["E_min"] for x in pk])
mx = extrap(*[x["m_par"] * q["d"] ** 2 for x, (q, _) in zip(pk, films)])         # in 1/(GHz d^2)
my = extrap(*[x["m_perp"] * q["d"] ** 2 for x, (q, _) in zip(pk, films)])
r.close("backward-volume minimum k_min d", kmin, ks["k_min"], rtol=3e-3, source="KS Eq. 45")
d_lat = p1["d"] * p1["l"]                                       # L l (m): the film thickness of the lattice
r.close("  k_min (rad/cm)", kmin / d_lat * 1e-2, ks["k_min"] / d_lat * 1e-2, rtol=3e-3, source="two minima at +-k_min")
r.close("  E_min (GHz)", Emin, ks["E_min"], rtol=3e-4, source="KS Eq. 45")
r.close("  depth below Kittel (GHz)", extrap(*E0) - Emin, ks["depth"], rtol=1e-2, source="KS Eq. 45")
r.close("  pocket mass along M, m_x (1/GHz d^2)", mx, ks["m_x"], rtol=3e-3, source="KS Eq. 45")
dev = {}
for dn in (25.0, 50.0, 100.0):                                    # m_y: the transverse curvature (Damon-Eshbach side)
    qq = [build(dn * 1e-9, c) for c in (4, 2)]
    ksd = DP.backward_volume_minimum(1.0, qq[0][0]["h"], qq[0][0]["wM"], qq[0][0]["wex"] / qq[0][0]["d"] ** 2)
    myd = extrap(*[DP.pocket(m, 4 * ksd["k_min"] / q["d"])["m_perp"] * q["d"] ** 2 for q, m in qq])
    dev[dn] = myd / ksd["m_y"] - 1
r.true("  m_y lattice / KS - 1 for d = 25, 50, 100 nm", dev[25.0] < dev[50.0] < dev[100.0] and dev[25.0] < 0.01,
       ", ".join(f"{dev[x]:+.2%}" for x in dev), source="KS neglects n = 0-1 mixing (sin phi): grows with d")

# ------------------------------------------------------------------------------------------------ 3. magnon gas
gm = m1                                                           # L = 10: the gas of the lattice model itself
g1 = pk[0]
Tg = ks["depth"] / 100                                            # well inside the pockets (parabolic to O(T/depth))
wx = math.sqrt(2 * g1["m_par"] * 20 * Tg)                         # pocket half widths at E_min + 20 T
wy = math.sqrt(2 * g1["m_perp"] * 20 * Tg)
a = g1["k_min"] + wx
Nx, Ny = 2 * int(round(a / (wx / pick(60, 15)))), pick(121, 31)                     # odd Ny: k_y = 0 on the grid
gas = B.MagnonGas.window(gm, (-a, a), (-wy, wy), N=(Nx, Ny), bands=1)
mpk = math.sqrt(g1["m_par"] * g1["m_perp"])
r.close("lowest state of the window (GHz)", gas.E0, g1["E_min"], rtol=1e-6, source="pocket minimum")
dens = {}
for x in (1.0, 0.3, 0.1):
    dens[x] = gas.density_below(x * Tg, Tg)
    r.close(f"two-pocket density, (E_min - mu)/T = {x}", dens[x],
            B.parabolic_density_2d(gas.E0 - x * Tg, Tg, mpk, gas.E0, g=2), rtol=1e-2,
            source="parabolic pockets, m = sqrt(m_x m_y); non-parabolicity O(T/depth) = 1e-2")
dist = gas.condensate_distribution(5 * gas.critical_density(Tg), Tg)
k_a, k_b = dist[0]["k"], dist[1]["k"]
r.true("condensate in the two minima +-k_min", np.allclose(k_a, -k_b) and abs(abs(k_a[0]) - g1["k_min"]) < a / Nx * 1.01,
       f"k = ({k_a[0]:+.4f}, {k_a[1]:+.4f}), ({k_b[0]:+.4f}, {k_b[1]:+.4f}) / l", source="Demokritov et al. 2006")
r.close("  shared equally (ideal gas): n(+k) / n(-k)", dist[0]["n"] / dist[1]["n"], 1.0, rtol=1e-6,
        source="E(k) = E(-k)")
n_cond = dist[0]["n"] + dist[1]["n"]
r.true("  condensate fraction at 5 n_c (grid)", n_cond / (5 * gas.critical_density(Tg)) > 0.8,
       f"{n_cond / (5 * gas.critical_density(Tg)):.3f}", source="> 1 - n_c/n = 0.8")
A1, A2, Bc, Cc = B.contact_coefficients(gm, k_a, k_b)
r.close("contact coefficients: A(+k) / A(-k)", A1 / A2, 1.0, rtol=1e-10, source="mirror symmetry of the film")
r.close("  B / A (overlap of the two condensates)", Bc / A1, 1.0, rtol=1e-10, source="same thickness profile")
split = B.two_condensate_split(1.0, A1, A2, Bc, Cc, U=1.0)
r.true("  contact repulsion: one condensate (W = 4B > 2A)", not split["shared"], f"W/A = {split['W'] / A1:.3f}",
       source="exchange term; YIG: dipolar quartic terms decide")

# ------------------------------------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(12.0, 3.6))
a0 = ax[0]
kd = np.linspace(0.0, 3.0, pick(121, 11))
a0.plot(kd, DP.kalinikos_slavin(kd, 1.0, h, wM, wex_d, phi=0.0), color=COLOR["spin"], label="backward volume (k ∥ M)")
a0.plot(kd, DP.kalinikos_slavin(kd, 1.0, h, wM, wex_d, phi=math.pi / 2), color=COLOR["heat"],
        label="Damon–Eshbach (k ⊥ M)")
kl = np.linspace(0.0, 3.0, pick(16, 3))
for phi, c in ((0.0, COLOR["spin"]), (math.pi / 2, COLOR["heat"])):
    a0.plot(kl, [branch(m2, p2, x, phi) for x in kl], "o", color=c, ms=3, mfc="none")
a0.plot([], [], "o", color=INK, ms=3, mfc="none", label=f"lattice, L = {L2} (Ewald)")
a0.axhline(DP.kittel(h, wM, (0, 1, 0)), color=MUTED, ls="--", lw=1, label="Kittel")
a0.plot([ks["k_min"]], [ks["E_min"]], "v", color=INK, ms=5)
a0.set_xlabel("k d"); a0.set_ylabel("f (GHz)"); a0.legend(fontsize=7)
a0.set_title(f"YIG film, d = {film['thickness_nm']:.0f} nm, H = {H_Oe:.0f} Oe (KS lines)", fontsize=9)
a1 = ax[1]
E = gas.E.reshape(Nx, Ny)
KX = gas.k[:, 0].reshape(Nx, Ny) * L1                             # k d
KY = gas.k[:, 1].reshape(Nx, Ny) * L1
cs = a1.contourf(KX, KY, (E - gas.E0) / Tg, levels=np.linspace(0, 20, 11), cmap="Blues_r")
fig.colorbar(cs, ax=a1, label=r"$(E - E_{\min})/k_BT$")
for q in dist[:2]:
    a1.plot(q["k"][0] * L1, q["k"][1] * L1, "o", color=COLOR["light"], ms=6)
a1.set_xlabel(r"$k_x d$ (along M)"); a1.set_ylabel(r"$k_y d$")
a1.set_title(r"two pockets at $\pm k_{\min}$, condensate (green)", fontsize=9)
a2 = ax[2]
xs = np.geomspace(0.02, 3.0, 25)
a2.plot(xs, [gas.density_below(x * Tg, Tg) for x in xs], "o", color=COLOR["spin"], ms=3, label="window gas (lattice)")
a2.plot(xs, [B.parabolic_density_2d(gas.E0 - x * Tg, Tg, mpk, gas.E0, g=2) for x in xs], color=MUTED,
        label="two parabolic pockets")
a2.set_xscale("log"); a2.set_xlabel(r"$(E_{\min} - \mu)/k_BT$"); a2.set_ylabel(r"$n$ (per $l^2$)")
a2.legend(fontsize=7); a2.set_title(r"magnon density, $k_BT$ = depth/100", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_41_dipolar_yig_bec", out)
print(f"({time.time() - t0:.0f} s)")
r.finish()
