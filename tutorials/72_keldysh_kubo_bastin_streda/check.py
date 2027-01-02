"""
Tutorial 72: Green's-function (Keldysh) linear response, qinetic.engines.keldysh, as an independent check of the
package's kinetic theory.

  1. Kubo-Bastin with constant broadening Gamma and analytic energy integrals (Haldane model of tutorial 18): the
     Smrcka-Streda split sigma = sigma^I (Fermi surface) + sigma^II (Fermi sea) holds to round-off; Gamma -> 0 gives
     the Berry-curvature value of the package (responses.linear); in the Chern insulator the Fermi sea carries the
     quantized sigma_xy = -C e^2/h and the Fermi-surface term is an O(Gamma) broadening correction.
  2. Code to code against ju_WIP (M. D. Merte, Dissertation RWTH Aachen (2025), doi:10.18154/RWTH-2026-04169):
     its kubo_Bastin_DC_ahc for its Rashba + exchange k-space model and for the Haldane model exported from Qinetic
     as Wannier90 files, recomputed here on the same k points (numbers of the ju_WIP runs in ju_wip_reference.json).
  3. Massive Dirac fermions with white-noise disorder: on-shell Born self-energy and the ladder vertex.  The
     non-crossing Kubo-Streda result of N. A. Sinitsyn et al., PRB 75, 045315 (2007) (intrinsic + side jump +
     anomalous distribution + skew omega^(4a)); the package's semiclassical Boltzmann theory with the fourth-order
     rates (impurity.ImpurityTransport) gives the same number; the Born-Markov kinetic equation
     (extrinsic_nonlinear.linear_parts, engines.wigner.FullCollision, tutorial 67) keeps one third of omega^(4a).
     For Gamma ~ Delta: what the weak-disorder (tau^0) limit misses (off-shell broadening, principal part).
  4. The band insulator of tests/test_extrinsic_electric.py with Born disorder: the Keldysh linear response has no
     Fermi-surface term and its Fermi-sea term tends to the clean value; the Born-Markov kinetic equation with its
     Fermi-sea terms gives a tau^0 first-order current that does not (the root of that file's open xfail).
"""
import json
import os
import sys
import time
from functools import partial

import numpy as np
from scipy.special import erfc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402,F401

from qinetic import config as C                                              # noqa: E402
from qinetic.engines import keldysh as KE, impurity as IM                    # noqa: E402
from qinetic.engines import extrinsic_nonlinear as EX, extrinsic_electric as EE   # noqa: E402
from qinetic.engines import responses as RS                                  # noqa: E402
from qinetic.engines.kinetic import QKTGrid                                  # noqa: E402
from qinetic.engines.photogalvanic import BlochTable                         # noqa: E402

cfg = inputs(HERE)
out = results_folder("tutorial_72")
r = Report("Tutorial 72: Keldysh / Kubo-Bastin / Smrcka-Streda against the kinetic theory and ju_WIP")
TWO_PI = 2 * np.pi
HA, BOHR = 27.211385, 0.52917721092                  # ju_WIP's constants (src/constants.f90)
t0 = time.time()

# ------------------------------------------------------------------ 1. constant broadening, Haldane model
p = cfg["haldane"]
hcfg = C.load(os.path.join(HERE, p["model"]))
model = C.model_from_config(hcfg)
ks = KE.KSpace.from_model(model, N=p["N"], shift=p["shift"])
gams = np.array(p["gammas"], float)
mus = [p["mu_gap"], p["mu_metal"]]
res = KE.kubo_bastin(ks, mus, gams, workers=1)
res4 = KE.kubo_bastin(ks, mus, gams[:2], workers=4)
dev = np.max(np.abs(res["bastin"] - res["surface"] - res["sea"])) / np.max(np.abs(res["bastin"]))
r.close("1. |Bastin - (Streda I + II)| / |sigma|, largest", dev, 0.0, atol=1e-10,
        source="identity for constant Gamma (Crepieux and Bruno, PRB 64, 014416 (2001))")
r.true("1. workers 1 and 4: identical numbers", np.array_equal(res4["bastin"], res["bastin"][:, :2]),
       source="fixed chunk order (parallel.pmap)")
hb, hs, hsea = (KE.hall(res, key) * TWO_PI for key in ("bastin", "surface", "sea"))
hin = KE.hall(res, "intrinsic") * TWO_PI
r.close("1. insulator: sigma_xy / (e^2/h), Bastin, smallest Gamma", hb[0, 0], 1.0, atol=1e-4,
        source="TKNN: -C, C = -1 (tutorial 18)")
r.close("1. insulator: Fermi-sea part / (e^2/h), smallest Gamma", hsea[0, 0], 1.0, atol=1e-2,
        source="Streda: the sea carries the quantized value")
r.close("1. insulator: Fermi-surface part / Gamma, two smallest Gamma (ratio)", (hs[0, 1] / gams[1]) /
        (hs[0, 0] / gams[0]), 1.0, rtol=2e-2, source="O(Gamma): Lorentzian tails of the bands at mu")
r.close("1. insulator: |Bastin - quantized|, smallest Gamma", abs(hb[0, 0] - 1.0), 0.0, atol=1e-5,
        source="O(Gamma^2): the surface and sea corrections cancel at O(Gamma)")
r.close("1. metal: Bastin (smallest Gamma) / Berry-curvature value", hb[1, 0] / hin[1], 1.0, rtol=3e-3,
        source="Gamma -> 0 (O(Gamma) and the grid: Gamma below the level spacing at the Fermi line)")
mcfg = {**hcfg, "model": {**hcfg["model"], "mu": p["mu_metal"]}}
g = QKTGrid(C.model_from_config(mcfg), N=p["N"], shift=p["shift"])
ref_pkg = RS.linear(g, p["T_package"], "charge", "electric")["hall"] / g.cell_area
ours_T = float(KE.hall(KE.intrinsic(ks, p["mu_metal"], T=p["T_package"]), "intrinsic")[0])
r.close(f"1. metal: clean Kubo (T = {p['T_package']}) / package responses.linear", ours_T / ref_pkg, 1.0, rtol=3e-5,
        source="rho^(1) of the kinetic theory (tutorial 18); it differentiates N0(k) on the grid, error O(N^-4)")
print(f"haldane ({time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ 2. ju_WIP, same k points
p = cfg["ju_wip"]
ju = json.load(open(os.path.join(HERE, p["reference"])))
gi, ei = list(p["gamma_index"]), list(p["ef_index"])
ju_rows = {}
# Rashba + exchange, ju_WIP's k-space model 0 in atomic units; ju_WIP hands the relative k point to its k-space
# models (k in the box |k_i| < k_cutoff / 2, atomic units) and divides the sum by N_k V_cell
c = ju["rashba"]
aR, Vex, a, Nr = c["aR_eV_Angstrom"] / (HA * BOHR), c["Vex_eV"] / HA, c["a_bohr"], c["mp_grid"][0]
nm = np.array(c["nMag"], float)
SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.diag([1.0, -1.0]).astype(complex)


def rashba(k):
    kx, ky = k[:, 0, None, None], k[:, 1, None, None]
    H = 0.5 * (kx ** 2 + ky ** 2) * np.eye(2) + aR * (ky * SX - kx * SY) + 0.5 * Vex * (nm[0] * SX + nm[1] * SY
                                                                                     + nm[2] * SZ)
    return H, [kx * np.eye(2) - aR * SY + 0 * H, ky * np.eye(2) + aR * SX + 0 * H]


kr = (2 * np.arange(1, Nr + 1) - Nr - 1) / (2 * Nr)
KX, KY = np.meshgrid(kr, kr, indexing="ij")
ksr = KE.KSpace(rashba, np.c_[KX.ravel(), KY.ravel()], 1.0 / (a * a * Nr * Nr))
ef, sm = np.array(c["ef_Ha"])[ei], np.array(c["gamma_Ha"])[gi]
rr = KE.kubo_bastin(ksr, ef, sm, pairs=KE.HALL, chunk=4000)
jx = np.array(c["sigma_xy"])[ei][:, gi]
ju_rows["rashba"] = (sm * HA, np.abs(jx / (np.pi * KE.hall(rr)) - 1).max(axis=0))
r.close("2. ju_WIP Rashba + exchange: max |ju_WIP / (pi sigma_xy) - 1|", float(ju_rows["rashba"][1].max()), 0.0,
        atol=1e-10, source="ju_WIP kubo_Bastin_DC_ahc, every E_F and Gamma recomputed")
# the 2D conductivity in e^2/hbar from ju_WIP's number: sigma = ju_WIP V_cell / (4 pi^3) (k-space mode)
# Haldane model exported as hal_hr.dat (+ hal_r.dat), eV and Angstrom, layer height c: sigma = c ju_WIP / pi
m0 = C.model_from_config(hcfg)
tab = BlochTable.from_model(m0, charge=1.0)
for name, pos in (("haldane_lattice", 0.0 * tab.positions), ("haldane_centres", tab.positions)):
    c = ju[name]
    tb = BlochTable({R: M for R, M in zip(tab.Rs, tab.mats)}, tab.lattice, pos, charge=1.0)
    kh = KE.KSpace.from_table(tb, N=c["mp_grid"][0], shift=0.5)
    ef, sm = np.array(c["ef_Ha"])[ei] * HA, np.array(c["gamma_Ha"])[gi] * HA
    rh = KE.kubo_bastin(kh, ef, sm, pairs=KE.HALL, chunk=4000)
    jx = np.array(c["sigma_xy"])[ei][:, gi] * (c["c_Angstrom"] / BOHR) / np.pi
    ju_rows[name] = (sm, np.abs(jx / KE.hall(rh) - 1).max(axis=0))
    if name == "haldane_lattice":
        r.close("2. ju_WIP Haldane (hr file): max |ju_WIP c / (pi sigma_xy) - 1|", float(ju_rows[name][1].max()),
                0.0, atol=1e-10, source="ju_WIP kubo_Bastin_DC_ahc, same 200 x 200 mesh")
        iz = int(np.argmin(np.abs(ef)))
        r.close(f"2. ju_WIP Haldane, E_F = {ef[iz]:.1f} eV, smallest Gamma: c ju_WIP / pi x 2 pi",
                float(jx[iz, 0]) * TWO_PI, 1.0, atol=1e-4, source="quantized: C = -1")
    else:
        big = sm > 0.05
        r.close("2. ju_WIP Haldane (hr + r files, Wannier centres), Gamma > 0.05 eV: max deviation",
                float(ju_rows[name][1][big].max()), 0.0, atol=1e-8, source="same model, position gauge")
        r.true("2. ju_WIP Haldane (Wannier centres), Gamma = 0.01 eV: deviation below 1e-3 (k-grid level)",
               float(ju_rows[name][1][~big].max()) < 1e-3 if np.any(~big) else True,
               detail=f"{float(ju_rows[name][1][~big].max()) if np.any(~big) else 0.0:.2e}",
               source="intracell-position convention, changes only the discretization (README)")
print(f"ju_wip ({time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ 3. massive Dirac, Born self-energy + ladder
p = cfg["dirac"]
D, MU = p["Delta"], p["mu"]
H, dH = IM.dirac_hamiltonian(1.0, D)
chan = lambda nV2: IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(nV2))        # noqa: E731


def kubo_dirac(mu, nV2, kind="onshell"):
    """Fermi-surface Kubo-Streda with the Born self-energy at mu and the ladder vertex: (ladder, bare, sigma_xx)."""
    kF = np.sqrt(mu ** 2 - D ** 2)
    k, w = KE.lorentzian_polar_grid(kF, nV2 * mu / 4 * mu / kF, p["n_r"], p["n_phi"], k_max=p["k_max"])
    kd = KE.KSpace.continuum(H, dH, k, w)
    if kind == "onshell":
        S = KE.dirac_born_self_energy(mu, D, 1.0, nV2)
    else:                                                 # with the principal part (cutoff k_max)
        k2, w2 = KE.lorentzian_polar_grid(kF, p["eta_full"] * mu / kF, 200, p["n_phi"], k_max=p["k_max"])
        S = KE.BornDisorder(KE.KSpace.continuum(H, dH, k2, w2), [chan(nV2)]).self_energy(mu, "full",
                                                                                         eta=p["eta_full"])
    s = KE.streda_surface(kd, mu, S, disorder=KE.BornDisorder(kd, [chan(nV2)]))
    return KE.hall_of(s, "surface"), KE.hall_of(s, "bare"), 0.5 * (s["surface"][0] + s["surface"][3])


n1, n2 = p["nV2"]
a1, a2 = kubo_dirac(MU, n1), kubo_dirac(MU, n2)
rich = lambda f1, f2: (n1 * f2 - n2 * f1) / (n1 - n2)                       # noqa: E731  linear in n V0^2
kubo0 = rich(a1[0], a2[0])
cf = IM.dirac_closed_forms(MU, D, 1.0, 1.0)
sin_tot = float(cf["int"] + cf["sj"] + cf["adist"] + cf["sk4"])
r.close("3. Dirac: Kubo-Streda (Born + ladder, n V0^2 -> 0) / Sinitsyn et al. total", kubo0 / sin_tot, 1.0,
        rtol=5e-4, source="PRB 75, 045315 (2007), Eq. (68): int + sj + adist + sk(4a)")
r.close("3. Dirac: sigma_xx n V0^2 (ladder) / Sinitsyn et al.", a2[2] * n2 / float(cf["sigma_xx"]), 1.0, rtol=2e-3,
        source="Drude with the transport time")
st = IM.shell(H, MU, 1, n_phi=96, dH=dH, k_max=10 * MU + 1)
th = IM.ImpurityTransport(st, [chan(n2)]).tensors()["hall"]
semi = IM.fermi_sea_hall(H, MU, dH, n_phi=8, n_r=400, scale=D) + th["side_jump"] + th["adist"] + th["skew4"]
r.close("3. Dirac: package Boltzmann (impurity.ImpurityTransport, 4th-order rates) / Kubo-Streda", semi / kubo0, 1.0,
        rtol=1e-3, source="Kubo-Streda = Boltzmann (Sinitsyn et al. 2007)")
kc = KE.KSpace.continuum(H, dH, *KE.lorentzian_polar_grid(np.sqrt(MU ** 2 - D ** 2), 0.01, 200, p["n_phi"],
                                                          k_max=1e4))
rc = KE.kubo_bastin(kc, MU, [2e-3], pairs=KE.HALL)
r.close("3. Dirac: constant Gamma = 2e-3, Bastin / sigma^int", float(KE.hall(rc)[0, 0]) / float(cf["int"]), 1.0,
        rtol=1e-3, source="-Delta / (4 pi mu)")
r.close("3. Dirac: constant Gamma = 2e-3, Fermi sea / sigma^int", float(KE.hall(rc, "sea")[0, 0]) / float(cf["int"]),
        0.0, atol=5e-3, source="sigma^II = 0 with mu in a band (Sinitsyn et al. 2007)")
# the Born-Markov kinetic equation, Gaussian energy window at mu (as tutorial 67)
q, ws = p["qkt"], p["window"]


class Window:
    """-df0/dE replaced by a normalized Gaussian window at mu (tutorial 67)."""
    name = "fermi"

    @staticmethod
    def occ_dT(L, T):
        return np.exp(-0.5 * ((L - MU) / ws) ** 2) / (np.sqrt(TWO_PI) * ws), np.zeros_like(L)

    @staticmethod
    def occ(L, T):
        return np.zeros_like(L)

    @staticmethod
    def docc_dE(L, T):
        return -Window.occ_dT(L, T)[0]


span = 4 * ws + 6 * q["sigma"]
kk, wk = EX.polar_grid(np.sqrt((MU - span) ** 2 - D ** 2), np.sqrt((MU + span) ** 2 - D ** 2), q["n_r"], q["n_phi"])
bdq = EX.Bands.continuum(H, dH, kk, wk, stats=Window())
lp = EX.ExtrinsicNonlinear(bdq, [chan(q["nV2"])], q["sigma"]).linear_parts(1.0, "number")          # stationary form
# the Born-Markov (Redfield) form of versions <= 1.1, without the fourth-order (a + b) rates
lpr = EX.ExtrinsicNonlinear(bdq, [chan(q["nV2"])], q["sigma"], form="redfield", fourth=False).linear_parts(1.0, "number")
hallm = lambda L: 0.5 * (L[0, 1] - L[1, 0])                                  # noqa: E731
sgn = float(np.sign(lp["drude"][0, 0]))
qkt = sgn * hallm(lp["total0"])
qkt_red = sgn * hallm(lpr["total0"])
xs, wxs = np.polynomial.hermite_e.hermegauss(p["n_window"])
wxs = wxs / wxs.sum()
kw = float(np.dot(wxs, [rich(kubo_dirac(MU + ws * x, n1)[0], kubo_dirac(MU + ws * x, n2)[0]) for x in xs]))
cw = IM.dirac_closed_forms(MU + ws * xs, D, 1.0, 1.0)
cw = {key: float(np.dot(wxs, cw[key])) for key in ("int", "sj", "adist", "sk4")}
pred = (cw["int"] + cw["sj"] + cw["adist"] + cw["sk4"] / 3) / (cw["int"] + cw["sj"] + cw["adist"] + cw["sk4"])
r.close("3. Dirac, window: Kubo-Streda / Sinitsyn et al.", kw / (cw["int"] + cw["sj"] + cw["adist"] + cw["sk4"]), 1.0,
        rtol=5e-4, source="Eq. (68), averaged over the window")
r.close("3. Dirac, window: kinetic theory (stationary Born form) / Kubo-Streda", qkt / kw, 1.0, rtol=pick(3e-3, 3e-2),
        source="whole omega^(4a) in the stationary Born ladder; O(sigma^2) broadening shift (-1.8e-3 at sigma = 0.03)")
r.close("3. Dirac, window: Redfield Born-Markov kinetic theory / Kubo-Streda", qkt_red / kw, pred, rtol=pick(5e-3, 3e-2),
        source="kinetic theory keeps sk(4a)/3 (ladder part c); ratio (int+sj+adist+sk/3)/(int+sj+adist+sk)")
r.close("3. Dirac, window: (Kubo-Streda - Redfield kinetic theory) / (2/3 sk(4a))", (kw - qkt_red) / (2 * cw["sk4"] / 3), 1.0,
        rtol=pick(3e-2, 0.2), source="the T(1)* T(3) self-energy terms (a, b) of omega^(4a)")
strong = []
for nV2 in p["strong"]:
    on, fu = kubo_dirac(MU, nV2), kubo_dirac(MU, nV2, "full")
    strong.append((nV2 * MU / 4 / D, on[0], fu[0], on[1]))
strong = np.array(strong)
r.true("3. Dirac, Gamma ~ Delta: on-shell ladder moves away from the tau^0 limit", abs(strong[-1, 1] / kubo0 - 1) >
       abs(strong[0, 1] / kubo0 - 1), detail=f"Gamma/Delta = {strong[-1, 0]:.2f}: {strong[-1, 1] / kubo0:.3f} x",
       source="off-shell broadening: beyond the weak-disorder limit")
print(f"dirac ({time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ 4. band insulator with Born disorder
p = cfg["insulator"]
N, nV2 = p["N"], p["nV2"]
alpha, mm, Bb, tilt, WS = 0.4, 0.6, 1.0, 0.3, 0.04                 # INS and WS of tests/test_extrinsic_electric.py


def ins_H(k):
    k = np.atleast_2d(k)
    kx, ky = k[:, 0, None, None], k[:, 1, None, None]
    return ((np.sin(kx) + alpha * (1 - np.cos(ky))) * SX + np.sin(ky) * SY
            + (mm + Bb * (2 - np.cos(kx) - np.cos(ky))) * SZ + tilt * np.sin(kx) * np.eye(2))


def ins_dH(k, a):
    k = np.atleast_2d(k)
    kx, ky = k[:, 0, None, None], k[:, 1, None, None]
    if a == 0:
        return np.cos(kx) * SX + Bb * np.sin(kx) * SZ + tilt * np.cos(kx) * np.eye(2)
    return alpha * np.sin(ky) * SX + np.cos(ky) * SY + Bb * np.sin(ky) * SZ


qf = 1j * np.fft.fftfreq(N, 1.0 / N)
qf[N // 2] = 0.0


def spectral(X, F):
    X = np.asarray(X)
    Y = X.reshape((N, N) + X.shape[1:])
    ex = (1,) * (Y.ndim - 2)
    res_ = sum(F[a] * np.fft.ifft(qf.reshape(((-1, 1) if a == 0 else (1, -1)) + ex) * np.fft.fft(Y, axis=a), axis=a)
               for a in (0, 1) if F[a] != 0)
    return np.asarray(res_).reshape(X.shape)


class Occ:
    name = "fermi"

    def occ(self, L, T):
        return 0.5 * erfc(L / (np.sqrt(2) * WS))

    def occ_dT(self, L, T):
        return np.exp(-0.5 * (L / WS) ** 2) / (np.sqrt(TWO_PI) * WS), np.zeros_like(L)


gk = TWO_PI * (np.arange(N) + 0.5) / N
GX, GY = np.meshgrid(gk, gk, indexing="ij")
kins = np.c_[GX.ravel(), GY.ravel()]
bands = EX.Bands.continuum(ins_H, ins_dH, kins, np.full(len(kins), 1.0 / N ** 2), stats=Occ(), deriv=spectral)
ins_first = {}
for form in ("stationary", "redfield"):           # Fermi-sea terms kept: interband drift and interband J_E[N0]
    ex = EE.ElectricNonlinear(bands, [chan(nV2)], p["sigma"], form=form, fourth=False)
    cc = ex.coll
    cc.field_correction_equilibrium = partial(type(cc).field_correction_equilibrium, cc, fermi_surface=False)
    X0 = ex.run_electric2(1.0, ("full",), sea=True, je1=True, je="dissipative", je2=False)["full"]["first"][0]
    ins_first[form] = (0.5 * (X0[0, 1] - X0[1, 0]), 0.5 * (X0[0, 1] + X0[1, 0]))
qkt_hall, qkt_sym = ins_first["stationary"]
red_hall, red_sym = ins_first["redfield"]
ksi = KE.KSpace.continuum(ins_H, ins_dH, kins, 1.0 / N ** 2)
clean = float(KE.hall(KE.intrinsic(ksi, 0.0), "intrinsic")[0])


def keldysh_ins(lam):
    bd = KE.BornDisorder(ksi, [chan(lam)])
    sea = KE.streda_sea_contour(ksi, 0.0, sigma=lambda z: (bd._dress(bd.local_green(z)), bd.dself_energy(z)),
                                pairs=KE.PAIRS_2D, n_y=40)
    S0 = bd.self_energy(0.0, "full", eta=1e-9)
    surf = KE.streda_surface(ksi, 0.0, S0 - 1e-9j * np.eye(2), pairs=KE.PAIRS_2D, disorder=bd)
    return KE.hall_of(sea, "sea"), KE.hall_of(surf, "surface"), 0.5 * (sea["sea"][1] + sea["sea"][2])


k1, k2 = keldysh_ins(nV2), keldysh_ins(nV2 / 2)
kel0 = 2 * k2[0] - k1[0]                                          # n V0^2 -> 0 (Richardson, linear)
scale = max(abs(clean), abs(k1[0]), 1e-3)
r.close("4. insulator: Keldysh Fermi-surface term (Born + ladder, mu in the gap)", abs(k1[1]), 0.0, atol=1e-6 * scale,
        source="no spectral weight at mu")
r.close("4. insulator: Keldysh sigma_xy (n V0^2 -> 0) - clean value, same grid", kel0 - clean, 0.0,
        atol=2e-2 * scale, source="continuity of the Fermi sea in the disorder (quantized for N -> infinity)")
r.close("4. insulator: Keldysh symmetric off-diagonal part", abs(k1[2]), 0.0, atol=1e-9, source="Onsager")
spur = abs(red_hall - clean)
r.close("4. insulator: kinetic theory (stationary), tau^0 first-order Hall - clean, / Redfield spurious part",
        abs(qkt_hall - clean) / spur, 0.0, atol=3e-2, source="Fermi-sea sources cancel state by state; O(sigma^2) rest")
r.close("4. insulator: kinetic theory (stationary), symmetric off-diagonal part / Redfield spurious part",
        abs(qkt_sym) / spur, 0.0, atol=1e-2, source="Onsager (Keldysh: 0)")
r.true("4. insulator: Redfield Born-Markov theory, tau^0 first-order Hall - clean value (spurious)",
       spur > 10 * abs(kel0 - clean) + 1e-6,
       detail=f"{red_hall - clean:.3e} (Keldysh {kel0 - clean:.1e}); symmetric part {red_sym:.3e}",
       source="the Redfield J_0 feeds real populations from the Fermi-sea coherence")
print(f"insulator N = {N}: clean {clean:.5e}, Keldysh(nV2) {k1[0]:.5e}, Keldysh(0) {kel0:.5e}, kinetic tau^0 Hall "
      f"{qkt_hall:.5e} sym {qkt_sym:.5e} Redfield {red_hall:.5e} sym {red_sym:.5e} ({time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 4, figsize=(14.0, 3.2))
ax = axs[0]
ax.semilogx(gams, hb[1], "o-", color=COLOR["spin"], ms=3, label="Bastin (metal)")
ax.semilogx(gams, hs[1], "--", color=COLOR["spin"], lw=1.2, label="Fermi surface")
ax.semilogx(gams, hsea[1], ":", color=COLOR["spin"], lw=1.5, label="Fermi sea")
ax.semilogx(gams, hb[0], "s-", color=COLOR["heat"], ms=3, label="Bastin (insulator)")
ax.axhline(hin[1], color=MUTED, lw=2.5, alpha=0.6, zorder=0, label="Berry curvature")
ax.axhline(1.0, color=MUTED, lw=2.5, alpha=0.6, zorder=0)
ax.set_xlabel(r"$\Gamma$ (units of $t_1$)"); ax.set_ylabel(r"$\sigma_{xy}\ (e^2/h)$"); ax.legend(fontsize=6.5)
ax.set_title("(a) Haldane: Bastin = surface + sea", fontsize=9)
ax = axs[1]
lab = {"rashba": "Rashba + exchange (k space)", "haldane_lattice": "Haldane, hr file",
       "haldane_centres": "Haldane, hr + r (centres)"}
for (key, (gx, dv)), mk in zip(ju_rows.items(), ("o", "s", "^")):
    ax.loglog(gx, np.maximum(dv, 1e-16), mk + "-", color=COLOR["light"] if key != "haldane_centres" else MUTED,
              ms=4, label=lab[key])
ax.set_xlabel(r"$\Gamma$ (eV)"); ax.set_ylabel(r"max $|\sigma^{\rm ju\_WIP}/\sigma^{\rm Qinetic} - 1|$")
ax.legend(fontsize=6.5); ax.set_title("(b) code to code: ju_WIP", fontsize=9)
ax = axs[2]
ax.semilogx(strong[:, 0], strong[:, 1] / abs(cf["int"]), "o-", color=COLOR["spin"], ms=4, label="Kubo-Streda, ladder")
ax.semilogx(strong[:, 0], strong[:, 2] / abs(cf["int"]), "s--", color=COLOR["spin"], ms=3, lw=1,
            label="ladder, Born with principal part")
ax.semilogx(strong[:, 0], strong[:, 3] / abs(cf["int"]), ":", color=COLOR["spin"], lw=1.2, label="no vertex")
ax.axhline(sin_tot / abs(cf["int"]), color=MUTED, lw=2.5, alpha=0.6, zorder=0, label="Sinitsyn et al. = Boltzmann")
qk_mu = (cf["int"] + cf["sj"] + cf["adist"] + cf["sk4"] / 3) / abs(cf["int"])
ax.axhline(qk_mu, color=COLOR["heat"], lw=1.5, ls="--", label="Redfield kinetic theory (v1.1)")
ax.axhline(sin_tot / abs(cf["int"]), color=COLOR["heat"], lw=1.0, label="stationary kinetic theory")
ax.set_xlabel(r"$\Gamma/\Delta$"); ax.set_ylabel(r"$\sigma_{xy}/|\sigma^{\rm int}_{xy}|$"); ax.legend(fontsize=6.5)
ax.set_title("(c) massive Dirac, white noise", fontsize=9)
ax = axs[3]
vals = [clean, kel0, k1[0], qkt_hall, red_hall]
names = ["clean", "Keldysh\n" + r"$nV_0^2\to0$", "Keldysh\n" + f"$nV_0^2$={nV2:g}", "kinetic\n" + r"$\tau^0$",
         "Redfield\n" + r"$\tau^0$"]
ax.bar(range(5), vals, color=[MUTED, COLOR["spin"], COLOR["spin"], COLOR["heat"], "none"], edgecolor=[MUTED, COLOR["spin"], COLOR["spin"], COLOR["heat"], COLOR["heat"]])
ax.axhline(0.0, color=INK, lw=0.6)
ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=7)
ax.set_ylabel(r"$\sigma_{xy}\ (e^2/\hbar)$"); ax.set_title(f"(d) band insulator, Born disorder (N = {N})", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_72_keldysh_kubo_bastin_streda", out)
print(f"total {time.time() - t0:.1f} s")
r.finish()
