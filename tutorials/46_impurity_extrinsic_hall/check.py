"""Tutorial 46: impurity scattering and the extrinsic anomalous Hall effect of fermions and magnons
(qinetic.engines.impurity).  Checks:
  * massive 2D Dirac fermions with delta impurities, against the closed forms of N. A. Sinitsyn, A. H. MacDonald,
    T. Jungwirth, V. K. Dugaev and J. Sinova, PRB 75, 045315 (2007): transport time (Eq. 54), intrinsic (Eq. 58),
    side jump + anomalous distribution (Eq. 68), skew scattering, Gaussian fourth order and non-Gaussian third order
    (Eq. 72), total (Eq. 2 = Eq. 94), versus the Fermi energy and versus the mass; the fourth-order skew rate (Eq. 71);
  * a Dirac cone of magnons (bosons): the extrinsic thermal Hall conductivities from the same engine, against the
    Bose-weighted energy integrals of the same closed forms (elastic scattering conserves energy);
  * the honeycomb ferromagnet with DMI and bond defects (three directions, C3): intrinsic (Matsumoto-Murakami) +
    extrinsic decomposition of kappa_xy, C3 symmetry, the scaling with the concentration (side jump, anomalous
    distribution and Gaussian skew independent of n_i, non-Gaussian skew ~ 1/n_i, kappa_xx ~ 1/n_i), and the absence
    of skew scattering for single-site (rank-1) impurities.
Conventions: hbar = k_B = 1, sigma per unit q^2 (e^2/h = 1/2 pi), J_a = L_ab F_b, Hall part (L_xy - L_yx)/2.
Writes docs/images/tutorial_46_impurity_extrinsic_hall.png."""
import os
import sys
import time

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style, pick  # noqa: E402

from qinetic.engines import impurity as IM                    # noqa: E402
from qinetic.engines import responses as RS                   # noqa: E402
from qinetic.engines.kinetic import QKTGrid, linear_MM        # noqa: E402
from qinetic.engines.lifetimes import grid_states              # noqa: E402
from qinetic.inputs import config as C                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_46")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 46: impurity scattering, extrinsic anomalous Hall effect (Sinitsyn et al., PRB 75, 045315)")
SRC = "Sinitsyn et al. 2007"

# ------------------------------------------------------------------ 1. massive Dirac fermions
p = cfg["impurity"]["dirac"]
v, D0, nV2, nV3, nphi = p["v"], p["Delta"], p["nV2"], p["nV3"], p["n_phi"]
chan = lambda: [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(nV2), np.cbrt(nV3), "delta impurities")]
PARTS = (("side_jump", "sj", "side jump, Eq. 68"), ("adist", "adist", "anomalous distribution, Eq. 68"),
         ("skew4", "sk4", "Gaussian skew, Eq. 72"), ("skew3", "sk3", "V1^3 skew, Eq. 72"))


def dirac_point(E, Delta):
    H, dH = IM.dirac_hamiltonian(v, Delta)
    st = IM.shell(H, E, 1 if E > 0 else 0, n_phi=nphi, dH=dH, k_max=10 * abs(E) / v + 1)
    t = IM.ImpurityTransport(st, chan())
    res = t.tensors()
    res["tau_tr"] = float(np.mean(t.transport_times()))
    res["int"] = IM.fermi_sea_hall(H, E, dH, n_phi=8, n_r=300, scale=abs(Delta)) if E > 0 else np.nan
    return res


ours_E = {}
for E in p["fermi_energies"]:
    res = dirac_point(E, D0)
    ours_E[E] = res
    ref = IM.dirac_closed_forms(E, D0, v, nV2, nV3)
    lab = f"E_F = {E:g}"
    r.close(f"{lab}: tau_tr", res["tau_tr"], ref["tau_tr"], rtol=1e-6, source=SRC + ", Eq. 54")
    r.close(f"{lab}: sigma_xx", res["drude"][0, 0], ref["sigma_xx"], rtol=1e-6, source="Drude, full Boltzmann")
    if E > 0:
        r.close(f"{lab}: sigma_xy intrinsic", res["int"], ref["int"], rtol=1e-6, source=SRC + ", Eq. 58")
    for ours, theirs, src in PARTS:
        r.close(f"{lab}: sigma_xy {ours}", res["hall"][ours], ref[theirs], rtol=1e-6, source=src)
    if E > 0:
        tot = res["int"] + sum(res["hall"][o] for o, _, _ in PARTS)
        r.close(f"{lab}: sigma_xy total", tot, ref["total"], rtol=1e-6, source=SRC + ", Eq. 2")

# Gaussian total: -2 Delta E (E^2 + Delta^2) / pi (E^2 + 3 Delta^2)^2  (Eq. 94; Ado et al., EPL 111, 37004, nc)
E = 0.5
res = ours_E.get(E) or dirac_point(E, D0)
gauss = res["int"] + sum(res["hall"][o] for o in ("side_jump", "adist", "skew4"))
r.close("E_F = 0.5: Gaussian total (int + sj + adist + sk4)", gauss,
        -2 * D0 * E * (E ** 2 + D0 ** 2) / (np.pi * (E ** 2 + 3 * D0 ** 2) ** 2), rtol=1e-6, source=SRC + ", Eq. 94")

# versus the mass at a fixed Fermi energy
EF = p["fermi_energy_mass_scan"]
ours_M = {}
for M in p["masses"]:
    res = dirac_point(EF, M)
    ours_M[M] = res
    ref = IM.dirac_closed_forms(EF, M, v, nV2, nV3)
    for ours, theirs, src in PARTS[::2]:
        r.close(f"E_F = {EF:g}, Delta = {M:g}: sigma_xy {ours}", res["hall"][ours], ref[theirs], rtol=1e-6, source=src)

# the fourth-order skew rate itself, Eq. (71): 3 pi Delta k^2 (n V0^2)^2 sin(phi - phi') / 4 E^3
H, dH = IM.dirac_hamiltonian(v, D0)
E = 0.3
st = IM.shell(H, E, 1, n_phi=32, dH=dH, k_max=2.0)
om4 = IM.skew_rates_fourth(st, chan())
phi = np.arctan2(st.k[:, 1], st.k[:, 0])
ref = 3 * np.pi * D0 * (E ** 2 - D0 ** 2) * nV2 ** 2 / (4 * E ** 3) * np.sin(phi[:, None] - phi[None, :])
r.close("omega^(4a): max |ours - Eq. 71| / max |Eq. 71|", np.max(np.abs(om4 - ref)) / np.max(np.abs(ref)), 0.0,
        atol=1e-10, source=SRC + ", Eq. 71")

# ------------------------------------------------------------------ 2. a Dirac cone of magnons (bosons)
q = cfg["impurity"]["magnon_cone"]
e0, Dm, W, mV2, mV3 = q["eps0"], q["Delta"], q["W"], q["nV2"], q["nV3"]
Hm, dHm = IM.dirac_hamiltonian(1.0, Dm, eps0=e0)
chm = [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(mV2), np.cbrt(mV3))]
x, wx = np.polynomial.legendre.leggauss(q["n_energy"])
Eg = Dm + (W - Dm) * 0.5 * (x + 1); wE = (W - Dm) * 0.5 * wx       # |E| from the cone point, both bands
energies, weights, kern = [], [], []
KEYS = ("drude_xx", "side_jump", "adist", "skew4", "skew3")
for band, sign in ((1, 1.0), (0, -1.0)):
    for Ej, wj in zip(Eg, wE):
        stj = IM.shell(Hm, e0 + sign * Ej, band, n_phi=q["n_phi"], dH=dHm, k_max=2 * W + 1)
        tj = IM.ImpurityTransport(stj, chm).tensors()
        energies.append(e0 + sign * Ej); weights.append(wj)
        kern.append([tj["drude"][0, 0]] + [tj["hall"][k] for k in KEYS[1:]])
kern = np.array(kern)


def cone_reference(T, key):
    """(1/T) int d eps eps^2 n(1 + n)/T s(|eps - eps0|) over both bands, s the closed form."""
    name = {"drude_xx": "sigma_xx", "side_jump": "sj", "adist": "adist", "skew4": "sk4", "skew3": "sk3"}[key]
    f = lambda e: (e ** 2 / T) * IM.minus_df0("bose", e, T) * IM.dirac_closed_forms(e - e0, Dm, 1.0, mV2, mV3)[name]
    up = quad(f, e0 + Dm, e0 + W, epsabs=0, epsrel=1e-12, limit=200)[0]
    lo = quad(f, e0 - W, e0 - Dm, epsabs=0, epsrel=1e-12, limit=200)[0]
    return up + lo


cone = {}
for T in q["temperatures"]:
    vals = IM.thermal_average(energies, weights, kern, T, "bose", "heat")
    cone[T] = dict(zip(KEYS, vals))
    for key, val in zip(KEYS, vals):
        r.close(f"magnon cone, T = {T:g}: kappa {key}", val, cone_reference(T, key), rtol=1e-7,
                source="Bose integral of " + SRC)

# ------------------------------------------------------------ 3. honeycomb ferromagnet with substitutional defects
lp = cfg["impurity"]["lattice"]
model = C.model_from_config(cfg)
Ts = cfg["calculation"]["temperatures"]
gI = QKTGrid(model, N=lp["N_intrinsic"])
Ac = model.lattice.cell_area
kint = {T: linear_MM(gI, T)[0] for T in Ts}                                         # per area
for T in Ts[:1]:
    r.close(f"honeycomb, T = {T:g}: kappa_xy^int, band formula vs Kubo + magnetization", kint[T],
            RS.linear(gI, T, "heat", "gradient")["hall"] / Ac, rtol=1e-4, source="Matsumoto-Murakami (package)")
st = grid_states(model, lp["N"], (0.0, np.inf), lp["sigma"])
kap = lp["kappa"]
NEIGH = [(0, 0), (1, 1), (0, 1)]                  # B of cells 0, a1 + a2, a2: the three neighbours of A in cell 0
Ustar = np.array([[3.0 + kap, -1, -1, -1], [-1, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]])


def star_defects(n):
    return [IM.cluster_impurity(model, Ustar, [(0, 0)] + NEIGH, n, lp["V0"], lp["V1"], "substitution",
                                orbitals=[0, 1, 1, 1])]


lat = {}
for n in lp["densities"]:
    tr = IM.ImpurityTransport(st, star_defects(n))
    lat[n] = {T: tr.tensors(T, "heat") for T in Ts}
# two simpler defects at the first density.  Single sites (rank 1): a factorized T matrix, no skew at any order.
n0, n1, T1 = lp["densities"][0], lp["densities"][-1], Ts[1]
site = IM.ImpurityTransport(st, IM.site_impurities(model, n0, lp["V0"], lp["V1"])).tensors(T1, "heat")
r.close("honeycomb, site impurities: max |skew3|, |skew4| / kappa_xx", max(abs(site["hall"]["skew3"]),
        abs(site["hall"]["skew4"])) / site["drude"][0, 0], 0.0, atol=1e-12, source="rank-1 T matrix")
print(f"site impurities, T = {T1:g}: kappa_xy side jump {site['hall']['side_jump']:.4e}, adist {site['hall']['adist']:.4e}")
# Bonds A-B_j (rank 2): each orientation has a V1^3 skew rate, but it has no C3-invariant part: the three cancel.
Ubond = np.array([[1 + kap, -1.0], [-1.0, 1 + kap]])
bonds = [IM.cluster_impurity(model, Ubond, [(0, 0), c], n0, lp["V0"], lp["V1"], f"bond {i}")
         for i, c in enumerate(NEIGH)]
one = IM.ImpurityTransport(st, bonds[:1]).tensors(T1, "heat")
three = IM.ImpurityTransport(st, bonds).tensors(T1, "heat")
r.close("honeycomb, bond defects: |skew3| (3 orientations) / |skew3| (1 orientation)",
        abs(three["hall"]["skew3"]) / abs(one["hall"]["skew3"]), 0.0, atol=1e-10, source="C3 average")
for T in Ts:
    a, b = lat[n0][T], lat[n1][T]
    r.close(f"honeycomb, T = {T:g}: kappa_xx / kappa_yy (C3)", a["drude"][0, 0] / a["drude"][1, 1], 1.0, rtol=1e-8,
            source="C3")
    r.close(f"honeycomb, T = {T:g}: symmetric part of kappa_xy^ext / kappa_xx",
            abs(a["total"][0, 1] + a["total"][1, 0]) / a["drude"][0, 0], 0.0, atol=1e-10, source="C3")
    for key in ("side_jump", "adist", "skew4"):
        r.close(f"honeycomb, T = {T:g}: kappa_xy {key}, n_i = {n1:g} / {n0:g}", b["hall"][key] / a["hall"][key], 1.0,
                rtol=1e-6, source="~ n_i^0")
    r.close(f"honeycomb, T = {T:g}: kappa_xy skew3, n_i = {n1:g} / {n0:g}", b["hall"]["skew3"] / a["hall"]["skew3"],
            n0 / n1, rtol=1e-6, source="~ 1/n_i")
    r.close(f"honeycomb, T = {T:g}: kappa_xx, n_i = {n1:g} / {n0:g}", b["drude"][0, 0] / a["drude"][0, 0], n0 / n1,
            rtol=1e-6, source="~ 1/n_i")
    r.close(f"honeycomb, T = {T:g}: |kappa_xy skew3| / kappa_xx > 0", float(abs(a["hall"]["skew3"]) > 1e-6 *
            a["drude"][0, 0]), 1.0, source="C3-symmetric rank-4 defect")
print("\nhoneycomb ferromagnet, kappa_xy per unit area (k_B^2 / hbar), intrinsic + extrinsic:")
print(f"{'T':>5} {'n_i':>6} {'int':>11} {'side jump':>11} {'adist':>11} {'skew4':>11} {'skew3':>11} {'kappa_xx':>11}")
for T in Ts:
    for n in lp["densities"]:
        h = lat[n][T]["hall"]
        print(f"{T:5.2f} {n:6.3f} {kint[T]:11.4e} {h['side_jump']:11.4e} {h['adist']:11.4e} {h['skew4']:11.4e} "
              f"{h['skew3']:11.4e} {lat[n][T]['drude'][0, 0]:11.4e}")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(2, 2, figsize=(8.2, 6.2))
MK = {"int": ("o", "-", "intrinsic"), "sj+adist": ("s", "--", "side jump + adist"),
      "skew4": ("^", ":", "Gaussian skew"), "skew3": ("v", "-.", r"$V_1^3$ skew")}
blue, orange = COLOR["spin"], COLOR["heat"]
# (a) versus the Fermi energy
ax = axs[0, 0]
Ef = np.geomspace(1.01 * D0, 1.3, 200)
cf = IM.dirac_closed_forms(Ef, D0, v, nV2, nV3)
curves = {"int": cf["int"], "sj+adist": cf["sj"] + cf["adist"], "skew4": cf["sk4"], "skew3": cf["sk3"]}
for key, (m, ls, lab) in MK.items():
    ax.plot(Ef / D0, 2 * np.pi * curves[key], ls, color=MUTED, lw=1.1)
    pts = [(E, ours_E[E]) for E in p["fermi_energies"] if E > 0]
    y = [res["int"] if key == "int" else res["hall"]["side_jump"] + res["hall"]["adist"] if key == "sj+adist"
         else res["hall"][key] for _, res in pts]
    ax.plot([E / D0 for E, _ in pts], 2 * np.pi * np.array(y), m, color=blue, ms=4, label=lab)
ax.set_xscale("log"); ax.set_xlabel(r"$E_F/\Delta$"); ax.set_ylabel(r"$\sigma_{xy}$ ($e^2/h$)")
ax.set_title("(a) massive Dirac fermions", fontsize=9); ax.legend(fontsize=7)
# (b) versus the mass
ax = axs[0, 1]
Ms = np.linspace(0.005, 0.395, 200)
cfm = IM.dirac_closed_forms(EF, Ms, v, nV2, nV3)
curves = {"sj+adist": cfm["sj"] + cfm["adist"], "skew4": cfm["sk4"], "skew3": cfm["sk3"]}
for key in curves:
    m, ls, lab = MK[key]
    ax.plot(Ms / EF, 2 * np.pi * curves[key], ls, color=MUTED, lw=1.1)
    y = [ours_M[M]["hall"]["side_jump"] + ours_M[M]["hall"]["adist"] if key == "sj+adist" else ours_M[M]["hall"][key]
         for M in p["masses"]]
    ax.plot(np.array(p["masses"]) / EF, 2 * np.pi * np.array(y), m, color=blue, ms=4, label=lab)
ax.set_xlabel(r"$\Delta/E_F$"); ax.set_ylabel(r"$\sigma_{xy}$ ($e^2/h$)")
ax.set_title(rf"(b) versus the mass, $E_F$ = {EF:g}", fontsize=9); ax.legend(fontsize=7)
# (c) magnon cone
ax = axs[1, 0]
Tf = np.linspace(0.06, max(q["temperatures"]) * 1.05, pick(40, 4))
for key, lk in (("side_jump", "sj+adist"), ("skew4", "skew4"), ("skew3", "skew3")):
    m, ls, lab = MK[lk]
    fac = 2.0 if key == "side_jump" else 1.0                       # adist = side jump for the Dirac cone
    ax.plot(Tf, [fac * cone_reference(T, key) for T in Tf], ls, color=MUTED, lw=1.1)
    y = [cone[T]["side_jump"] + cone[T]["adist"] if key == "side_jump" else cone[T][key] for T in q["temperatures"]]
    ax.plot(q["temperatures"], y, m, color=orange, ms=4, label=lab)
ax.set_xlabel(r"$k_BT$"); ax.set_ylabel(r"$\kappa_{xy}$ ($k_B^2/\hbar$)")
ax.set_title(r"(c) magnon Dirac cone, $\varepsilon_0$ = %g" % e0, fontsize=9); ax.legend(fontsize=7)
# (d) honeycomb: decomposition versus n_i
ax = axs[1, 1]
T = Ts[1]
ns = np.array(lp["densities"])
parts = {"int": [kint[T]] * len(ns),
         "sj+adist": [lat[n][T]["hall"]["side_jump"] + lat[n][T]["hall"]["adist"] for n in ns],
         "skew4": [lat[n][T]["hall"]["skew4"] for n in ns], "skew3": [lat[n][T]["hall"]["skew3"] for n in ns]}
for key, y in parts.items():
    m, ls, lab = MK[key]
    ax.plot(ns, y, m + ls, color=orange if key != "int" else INK, ms=4, lw=1.1, label=lab)
tot = np.sum([parts[k] for k in parts], axis=0)
ax.plot(ns, tot, "D-", color=INK, ms=3.5, lw=1.4, label="total")
ax.set_xscale("log"); ax.set_xlabel(r"substitutional defects per cell $n_i$")
ax.set_ylabel(r"$\kappa_{xy}$ ($k_B^2/\hbar a^2$)")
ax.set_title(rf"(d) honeycomb ferromagnet, $k_BT$ = {T:g} J", fontsize=9); ax.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_46_impurity_extrinsic_hall", out)
print(f"\n({time.time() - t0:.0f} s)")
r.finish()
