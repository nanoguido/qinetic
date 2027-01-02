"""
Tutorial 73: second-order photocurrents from the Keldysh functions with constant broadening Gamma
(qinetic.engines.keldysh.photocurrent), an independent route to the shift and injection currents of tutorial 43.

  1. Rice-Mele chain (tutorial 43): the gauge identity K(0) = 0 (a static A is a pure gauge) holds with the one-,
     two- and three-photon vertices; the triangle alone gives no sigma^xxx; Gamma -> 0 gives the Sipe-Shkrebtii
     shift current of engines.photogalvanic and its exact closed form.
  2. Weyl semimetal (tutorial 43): the injection current grows as 1/Gamma; 2 Gamma chi -> eta (populations relax at
     2 Gamma) and the circular trace is the quantum q^3 C / (4 pi) of F. de Juan, A. G. Grushin, T. Morimoto and
     J. E. Moore, Nat. Commun. 8, 15995 (2017), Eq. (1).
  3. Code to code against ju_WIP (M. D. Merte, Dissertation RWTH Aachen (2026), doi:10.18154/RWTH-2026-04169): its
     Keldysh electric photocurrent (src/keldysh.f90, energy integrals of Freimuth, Bluegel and Mokrousov, PRB 94,
     144432 (2016), App. B) and its photoC (src/photo.f90) for the Rashba + exchange model of its photocurrent test and
     for gapped graphene exported from Qinetic as a wannier90 file (numbers in ju_wip_reference.json).
  4. Gamma ~ gap: where the kinetic (Sipe-Shkrebtii with Lorentzian broadening) result departs from Keldysh.
  5. The dc limit omega -> 0 of a band insulator with constant Gamma (model of tests/test_extrinsic_electric.py).
Conventions: E(t) = E e^{-i w t} + c.c., J^a = chi^{abc} E^b E^{c*}; linear shift conductivity sigma^{abc} =
Re(chi^{abc} + chi^{acb}) / 4 (J^a = 2 sigma^{abc} Re E^b E^{c*}); dJ^a/dt = eta^{abc} E^b E^{c*}; hbar = e = 1, q = +1.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402,F401

from qinetic import config as C                                              # noqa: E402
from qinetic.engines import keldysh as KE                                    # noqa: E402
from qinetic.engines import photogalvanic as PG                              # noqa: E402

cfg = inputs(HERE)
out = results_folder("tutorial_73")
r = Report("Tutorial 73: second-order Keldysh photocurrents against the kinetic theory, de Juan et al. and ju_WIP")
HA, BOHR = 27.211385, 0.52917721092                  # ju_WIP's constants (src/constants.f90)
t0 = time.time()

# ------------------------------------------------------------------ 1. Rice-Mele chain: shift current
p = cfg["rice_mele"]
rcfg = C.load(os.path.join(HERE, p["model"]))
tab = PG.BlochTable.from_model(C.model_from_config(rcfg))
De = rcfg["onsite"][0]["eps"]
tin, tout = rcfg["hopping"][0]["bonds"][0][4], rcfg["hopping"][0]["bonds"][1][4]
t, dl = (tin + tout) / 2, (tin - tout) / 2
E_gap = 2 * np.sqrt(4 * dl ** 2 + De ** 2)


def closed_exact(om):
    """Sipe-Shkrebtii sigma^xxx of the Rice-Mele chain with the delta function done exactly (tutorial 43)."""
    c = (om ** 2 / 4 - 2 * (t ** 2 + dl ** 2) - De ** 2) / (2 * (t ** 2 - dl ** 2))
    return np.where(np.abs(c) < 1, -t * dl * De / (4 * om ** 2 * (t ** 2 - dl ** 2) *
                                                   np.sqrt(np.clip(1 - c ** 2, 1e-300, None))), 0.0)


def rm_space(N):
    return KE.KSpace.from_table(tab, N=(N, 1), shift=0.5)


# gauge identity and the vertex split (coarse grid: the identity is a Brillouin-zone total derivative)
kg = rm_space(p["N_gauge"])
Gg = p["gamma_gauge"]
full = KE.photocurrent(kg, [0.0, 2.8], 0.0, Gg, components=["xxx"], workers=1)
para = KE.photocurrent(kg, [0.0, 2.8], 0.0, Gg, components=["xxx"], vertices="paramagnetic", workers=1)
full4 = KE.photocurrent(kg, [0.0, 2.8], 0.0, Gg, components=["xxx"], workers=4)
Kf, Kp = KE.photo_component(full, "K", "xxx")[0, 0], KE.photo_component(para, "K", "xxx")[0, 0]
r.close("1. Rice-Mele: |K(0)| / |K(2.8)|, all vertices", abs(Kf[0]) / abs(Kf[1]), 0.0, atol=1e-9,
        source="a static A is a pure gauge: K(0) = d^2 J / dA^2 = 0")
GRA = {"model": {"hamiltonian": "quadratic", "statistics": "fermi"}, "lattice": {"type": "honeycomb"},
       "onsite": [{"site": 0, "eps": 0.5}, {"site": 1, "eps": -0.5}],
       "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]}], "charges": {"charge": [1, 1]}}
IN_PLANE = [a + b + c for a in "xy" for b in "xy" for c in "xy"]
kgg = KE.KSpace.from_table(PG.BlochTable.from_model(C.model_from_config(GRA)), N=pick(48, 24), shift=0.5)
gf = KE.photocurrent(kgg, [0.0, 2.5], [0.0, 1.5], Gg, components=IN_PLANE)
gp = KE.photocurrent(kgg, [0.0, 2.5], [0.0, 1.5], Gg, components=IN_PLANE, vertices="paramagnetic")
gK0, gK1 = np.max(np.abs(gf["K"][:, :, 0])), np.max(np.abs(gf["K"][:, :, 1]))
r.close("1. gapped graphene (gap and metal, 8 components): max |K(0)| / max |K(2.5)|, all vertices", gK0 / gK1, 0.0,
        atol=1e-9, source="gauge identity in two dimensions")
Kp0 = float(np.max(np.abs(gp["K"][:, :, 0])) / gK1)
r.close("1. velocity triangle alone: max |K(0)| / max |K(2.5)| (graphene), |K(0)| / |K(2.8)| (Rice-Mele)",
        max(Kp0, abs(Kp[0]) / abs(Kf[1])), 0.0, atol=1e-9, source="observed: the triangle alone also vanishes at w = 0 "
        "here (README)")
r.true("1. workers 1 and 4: identical numbers", np.array_equal(full["chi"][..., 1:, :], full4["chi"][..., 1:, :]),
       source="fixed chunk order (parallel.pmap)")
r.close("1. |surface + sea - chi| / |chi|", float(np.max(np.abs(full["surface"] + full["sea"] - full["chi"])[..., 1:, :]
                                                    / np.abs(full["chi"][..., 1:, :]))), 0.0, atol=1e-12,
        source="identity (module text)")

# spectrum at small Gamma against the kinetic (Sipe-Shkrebtii) result with the same Lorentzian
ks = rm_space(p["N"])
G = p["gamma"]
w = np.linspace(p["omega_min"], p["omega_max"], p["n_omega"])
res = KE.photocurrent(ks, w, 0.0, G, components=["xxx"])
chi = KE.photo_component(res, "chi", "xxx")[0, 0]
sig_k = chi.real / 2
sig_pg = PG.shift_current(tab, w, mu=0.0, N=(p["N"], 1), shift=0.5, broadening=2 * G, kind="lorentzian",
                          components=["xxx"])["sigma"]["xxx"]
r.close("1. Rice-Mele: |Im chi^xxx| / max |chi^xxx|", float(np.max(np.abs(chi.imag)) / np.max(np.abs(chi))), 0.0,
        atol=1e-12, source="chi^{acb} = conj chi^{abc} (real current)")
dev_pg = float(np.max(np.abs(sig_k - sig_pg)) / np.max(np.abs(sig_pg)))
r.close(f"1. Rice-Mele, Gamma = {G}: Keldysh vs kinetic shift current (Lorentzian 2 Gamma), max dev. / max", dev_pg,
        0.0, atol=pick(0.03, 0.08), source="Sipe and Shkrebtii, PRB 61, 5337 (2000); off-resonant O(Gamma) terms")
full_s = KE.photocurrent(ks, [2.8], 0.0, G, components=["xxx"])
para_s = dict(full_s, chi=full_s["paramagnetic"])                           # the triangle of the same run
ratio_para = float(KE.photo_component(para_s, "chi", "xxx").real.ravel()[0]
                   / KE.photo_component(full_s, "chi", "xxx").real.ravel()[0])
r.close(f"1. Rice-Mele, w = 2.8, Gamma = {G}: velocity triangle alone / all vertices, xxx", abs(ratio_para), 0.0,
        atol=1e-10, source="the triangle gives no sigma^aaa here (also with orbitals at the cell origin; README)")
tab0 = PG.BlochTable({R: M for R, M in zip(tab.Rs, tab.mats)}, tab.lattice, 0 * tab.positions)   # lattice gauge
k0 = KE.KSpace.from_table(tab0, N=(len(ks.k), 1), shift=0.5)
lat = KE.photocurrent(k0, [2.8], 0.0, G, components=["xxx"])
chi_lat = float(lat["chi"].real.ravel()[0])
ratio_lat = float(lat["paramagnetic"].real.ravel()[0]) / chi_lat
r.close(f"1. Rice-Mele, orbitals at the cell origin: triangle / all vertices, xxx", abs(ratio_lat), 0.0, atol=1e-10,
        source="same with the lattice-gauge vertices of ju_WIP")
pos_ratio = chi_lat / float(KE.photo_component(full_s, "chi", "xxx").real.ravel()[0])
r.true("1. Rice-Mele: shift current with orbitals at the cell origin / with the model positions (w = 2.8)",
       np.isfinite(pos_ratio), detail=f"{pos_ratio:.4f}",
       source="intracell positions are part of a tight-binding model (README)")
# Gamma -> 0 against the exact closed form
wx = np.array(p["omega_exact"], float)
g1, g2 = p["gamma_limit"]
c1 = KE.photo_component(KE.photocurrent(ks, wx, 0.0, g1, components=["xxx"]), "chi", "xxx")[0, 0].real / 2
c2 = KE.photo_component(KE.photocurrent(ks, wx, 0.0, g2, components=["xxx"]), "chi", "xxx")[0, 0].real / 2
ext = (g1 * c2 - g2 * c1) / (g1 - g2)
exact = closed_exact(wx)
r.close("1. Rice-Mele: Keldysh (Gamma -> 0) / exact Sipe-Shkrebtii, max |ratio - 1| at w = "
        + ", ".join(f"{x:g}" for x in wx), float(np.max(np.abs(ext / exact - 1))), 0.0, atol=pick(5e-3, 5e-2),
        source=f"exact: {', '.join(f'{x:.5f}' for x in exact)} (tutorial 43); linear extrapolation in Gamma")
print(f"rice-mele ({time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ 2. Weyl node: injection current
p = cfg["weyl"]
lam, om = p["lam"], p["omega"]


def weyl(lam):
    """The Weyl semimetal of tutorial 43: d = (sin kx, sin ky, 2 - cos kx - cos ky + cos kz), tilt lam sin kz."""
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0, -1.0]) + 0j
    H = {(0, 0, 0): 2 * sz, (0, 0, 1): sz / 2 + lam * np.eye(2) / 2j, (0, 0, -1): sz / 2 - lam * np.eye(2) / 2j}
    for e, sg in (((1, 0, 0), sx), ((0, 1, 0), sy)):
        H[e] = sg / 2j - sz / 2; H[tuple(-x for x in e)] = -sg / 2j - sz / 2
    return PG.BlochTable(H, np.eye(3), np.zeros((2, 3)))


wy = weyl(lam)
TRACE = ["xyz", "xzy", "yzx", "yxz", "zxy", "zyx"]                      # tr beta = (1/2) eps_ibc eta^{ibc}
sgn = np.array([1, -1, 1, -1, 1, -1])
quantum = PG.cpge_quantum(1.0, -1)                                     # C = -1 (tutorial 43)
wtr, etr = [], []
for g in p["gammas"]:
    kk, wk = KE.lorentzian_spherical_grid(om / 2, g, p["n_r"], p["n_theta"], p["n_phi"], k_max=p["k_max"],
                                          center=(0.0, 0.0, np.pi / 2))
    kw = KE.KSpace.from_table(wy, k=kk, weights=wk)
    X = KE.photocurrent(kw, om, lam, g, components=TRACE)["chi"][0, 0, 0]
    wtr.append(2 * g * 0.5 * np.dot(sgn, X))
    eta = PG.injection_current(wy, [om], mu=lam, k=kk, weights=wk, broadening=2 * g, kind="lorentzian")["trace"][0]
    etr.append(eta)
g1, g2 = p["gammas"]
tr0 = (g1 * wtr[1] - g2 * wtr[0]) / (g1 - g2)
r.close("2. Weyl node: 2 Gamma Im tr beta (Keldysh, Gamma -> 0) / (q^3 C / 4 pi)", tr0.imag / quantum.imag, 1.0,
        rtol=pick(5e-3, 2e-2), source="de Juan et al., Nat. Commun. 8, 15995 (2017), Eq. (1), C = -1")
r.close("2. Weyl node: 2 Gamma tr chi (Keldysh) / tr eta (kinetic, Lorentzian 2 Gamma), smallest Gamma",
        (wtr[1] / etr[1]).real, 1.0, rtol=pick(2e-2, 5e-2),
        source="injection: J = eta / (2 Gamma), populations relax at 2 Gamma")
r.close("2. Weyl node: |Re tr| / |quantum|", abs(tr0.real) / abs(quantum), 0.0, atol=1e-6, source="tr beta imaginary")
print(f"weyl ({time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ 3. ju_WIP, same k points
p = cfg["ju_wip"]
ju = json.load(open(os.path.join(HERE, p["reference"])))
ei, gi, hi = list(p["ef_index"]), list(p["gamma_index"]), list(p["hw_index"])
SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.diag([1.0, -1.0]).astype(complex)


def rashba_space(c, N):
    """ju_WIP's k-space model 0 on its k points: k = k_cutoff (2 i - N - 1) / (2 N), weights 1 / (N^2 V_cell)."""
    aR, Vex, nm = c["aR_eV_Angstrom"] / (HA * BOHR), c["Vex_eV"] / HA, np.array(c["nMag"], float)

    def der(k):
        kx, ky = k[:, 0, None, None], k[:, 1, None, None]
        H = (0.5 * (kx ** 2 + ky ** 2) * np.eye(2) + aR * (ky * SX - kx * SY)
             + 0.5 * Vex * (nm[0] * SX + nm[1] * SY + nm[2] * SZ))
        return H, [kx * np.eye(2) - aR * SY + 0 * H, ky * np.eye(2) + aR * SX + 0 * H]
    kr = c["k_cutoff"] * (2 * np.arange(1, N + 1) - N - 1) / (2 * N)
    KX, KY = np.meshgrid(kr, kr, indexing="ij")
    return KE.KSpace(der, np.c_[KX.ravel(), KY.ravel()], 1.0 / (c["a_bohr"] ** 2 * c["cell_height_bohr"] * N * N))


def stored(c, key, comps, sel):
    """ju_WIP array [comp][hw][smr][ef] (stored re, im) -> (nef, nsmr, nhw, ncomp) on the selected indices."""
    a = np.array([np.array(c[key][x]["re"]) + 1j * np.array(c[key][x]["im"]) for x in comps])   # (nc, nhw, ns, ne)
    hw_, sm_, ef_ = sel
    a = a[:, hw_][:, :, sm_][:, :, :, ef_]
    return np.transpose(a, (3, 2, 1, 0))


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


ju_rows = {}
# 3a. Rashba + exchange: Keldysh surf and sea
c = ju["rashba_kely"]
kr_ = rashba_space(c, c["mp_grid"][0])
ef, sm, hw = np.array(c["ef_Ha"])[ei], np.array(c["gamma_Ha"])[gi], np.array(c["hw_Ha"])[hi]
ours = KE.ju_wip_photo(kr_, hw, ef, sm, components=IN_PLANE, chunk=2048)
for part in ("surf", "sea"):
    ref = stored(c, part, IN_PLANE, (hi, gi, ei))
    ju_rows[f"Rashba + exchange, Keldysh {part}"] = rel(ours[part], ref)
    r.close(f"3. ju_WIP Rashba + exchange: Keldysh {part}, max |Qinetic - ju_WIP| / max", ju_rows[
        f"Rashba + exchange, Keldysh {part}"], 0.0, atol=1e-10, source="kely_epC_" + part + ".npy, same k points")
# 3b. Rashba + exchange: photoC (the formula of Y. Zhang et al., PRB 97, 241118(R) (2018)) of ju_WIP's photocurrent test, and the file that ships
eidx = list(p["eta_index"])
for name, N in (("rashba_photo", None), ("rashba_photo_shipped", None)):
    if name == "rashba_photo_shipped" and not p["shipped"]:
        continue
    c = ju[name]
    kk_ = rashba_space(c, c["mp_grid"][0])
    eta = np.array(c["eta_Ha"])[eidx]
    y = KE.ju_wip_photoc(kk_, c["hw_Ha"], c["ef_Ha"], eta, chunk=4096)[0, :, 0]          # (neta, 2, 2, 2)
    mine = np.array([y[:, "xy".index(x[0]), "xy".index(x[1]), "xy".index(x[2])] for x in IN_PLANE])
    ref = np.array([np.array(c["photoC"][x]["re"])[eidx] + 1j * np.array(c["photoC"][x]["im"])[eidx]
                    for x in IN_PLANE])
    ju_rows[name] = rel(mine, ref)
    r.close(f"3. ju_WIP {name.replace('_', ' ')}: photoC [c,a,b], max |Qinetic - ju_WIP| / max", ju_rows[name], 0.0,
            atol=1e-10, source="photoC2_naga.npy (src/photo.f90)")
c = ju["rashba_photo_shipped"]
sh = np.array([np.array(c["shipped"][x]["re"])[1:] + 1j * np.array(c["shipped"][x]["im"])[1:] for x in IN_PLANE])
rr_ = np.array([np.array(c["photoC"][x]["re"])[1:] + 1j * np.array(c["photoC"][x]["im"])[1:] for x in IN_PLANE])
fac = float((np.vdot(rr_, sh) / np.vdot(rr_, rr_)).real)
r.close("3. ju_WIP: shipped photoC_2nd.npy / rerun of config/Rashba/input.cfg (a constant factor)", fac, fac, rtol=1e-6,
        source="older normalization of the shipped file (README)")
r.close("3. ju_WIP: shipped / (factor x rerun), max deviation", rel(sh / fac, rr_), 0.0, atol=1e-8,
        source="same numbers up to the factor (eta > 0)")
# 3c. gapped graphene exported as gra_hr.dat (lattice gauge: orbital positions at the cell origin)
c = ju["graphene_kely"]
gcfg = {"model": {"hamiltonian": "quadratic", "statistics": "fermi"}, "lattice": {"type": "honeycomb"},
        "onsite": [{"site": 0, "eps": c["Delta_eV"]}, {"site": 1, "eps": -c["Delta_eV"]}],
        "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]}],
        "charges": {"charge": [1, 1]}}
gt = PG.BlochTable.from_model(C.model_from_config(gcfg))
gau = PG.BlochTable({R: M / HA for R, M in zip(gt.Rs, gt.mats)}, gt.lattice / BOHR, 0 * gt.positions)  # a.u.
kgr = KE.KSpace.from_table(gau, N=c["mp_grid"][0], shift=0.5)
cz = c["c_Angstrom"] / BOHR
ef, sm, hw = np.array(c["ef_Ha"])[ei], np.array(c["gamma_Ha"])[gi], np.array(c["hw_Ha"])[hi]
ours = KE.ju_wip_photo(kgr, hw, ef, sm, components=IN_PLANE, chunk=2048)
for part in ("surf", "sea"):
    ref = stored(c, part, IN_PLANE, (hi, gi, ei)) * cz
    ju_rows[f"graphene (hr file), Keldysh {part}"] = rel(ours[part], ref)
    r.close(f"3. ju_WIP graphene (hr file): Keldysh {part}, max |Qinetic - c ju_WIP| / max",
            ju_rows[f"graphene (hr file), Keldysh {part}"], 0.0, atol=1e-10, source="same 200 x 200 mesh")
c = ju["graphene_photo"]
y = KE.ju_wip_photoc(kgr, np.array(c["hw_Ha"])[hi], np.array(c["ef_Ha"])[ei], np.array(c["eta_Ha"])[gi],
                         chunk=4096)
mine = np.array([y[..., "xy".index(x[0]), "xy".index(x[1]), "xy".index(x[2])] for x in IN_PLANE])   # (nc, ne, ns, nw)
ref = np.transpose(stored(c, "photoC", IN_PLANE, (hi, gi, ei)), (3, 0, 1, 2)) * cz
ju_rows["graphene (hr file), photoC"] = rel(mine, ref)
r.close("3. ju_WIP graphene (hr file): photoC, max |Qinetic - c ju_WIP| / max", ju_rows["graphene (hr file), photoC"],
        0.0, atol=1e-10, source="photoC2_naga.npy")
# the physical current: ju_WIP's triangle against all vertices (Qinetic), same lattice-gauge model
c = ju["graphene_kely"]
i_ef, i_g, i_w = 0, len(gi) - 1, len(hi) - 1                           # E_F in the gap, largest Gamma and omega
P = stored(c, "surf", IN_PLANE, (hi, gi, ei)) + stored(c, "sea", IN_PLANE, (hi, gi, ei))
chi_ju = np.array([1j / (2 * np.pi) * (P[..., IN_PLANE.index(x[0] + x[2] + x[1])]
                                       - np.conj(P[..., IN_PLANE.index(x)])) for x in IN_PLANE])       # per volume
gall = KE.KSpace.from_table(gau, N=c["mp_grid"][0], shift=0.5)
fr = KE.photocurrent(gall, hw[i_w], ef[i_ef], sm[i_g], components=IN_PLANE, chunk=2048)
pr = dict(fr, chi=fr["paramagnetic"])                                   # the triangle of the same run
big_c = int(np.argmax(np.abs(pr["chi"][0, 0, 0].real)))
r.close(f"3. graphene: Qinetic velocity triangle = (i/2pi)(P_psq - conj P_pqs) of ju_WIP (x c), {IN_PLANE[big_c]}",
        pr["chi"][0, 0, 0, big_c].real / (chi_ju[big_c][i_ef, i_g, i_w].real * cz), 1.0, rtol=1e-9,
        source="conversion of the ju_WIP output to a current (module text)")
big_f = IN_PLANE.index("yxx")
tri_over_full = float(pr["chi"][0, 0, 0, big_f].real / fr["chi"][0, 0, 0, big_f].real)
yyy = IN_PLANE.index("yyy")
tri_yyy = float(abs(pr["chi"][0, 0, 0, yyy]) / abs(fr["chi"][0, 0, 0, yyy]))
lab = f"3. graphene (lattice gauge), E_F = {ef[i_ef] * HA:.2f} eV, w = {hw[i_w] * HA:.2f} eV, Gamma = {sm[i_g] * HA:.2f} eV"
r.close(lab + ": |triangle| / |all vertices|, yyy", tri_yyy, 0.0, atol=1e-10,
        source="the triangle gives no sigma^aaa here (README)")
r.true(lab + ": triangle / all vertices, yxx", np.isfinite(tri_over_full), detail=f"{tri_over_full:.4f}",
       source="the two- and three-photon vertices that ju_WIP leaves out")
print(f"ju_wip ({time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ 4. Gamma ~ gap: Keldysh against kinetic
p = cfg["broadening"]
kb = rm_space(p["N"])
wb = [p["omega_band"], p["omega_subgap"]]
gams = np.array(p["gammas"], float)
kel = KE.photo_component(KE.photocurrent(kb, wb, 0.0, gams, components=["xxx"]), "chi", "xxx")[0].real / 2   # (ng, 2)
kin = np.array([PG.shift_current(tab, wb, mu=0.0, N=(p["N"], 1), shift=0.5, broadening=2 * g, kind="lorentzian",
                                 components=["xxx"])["sigma"]["xxx"] for g in gams])
ratio = kel / kin
r.close(f"4. Gamma / E_gap = {gams[0] / E_gap:.3f}: Keldysh / kinetic at w = {wb[0]}", ratio[0, 0], 1.0,
        rtol=pick(0.02, 0.05), source="clean limit")
r.true(f"4. Gamma / E_gap = {gams[-1] / E_gap:.2f}: Keldysh / kinetic at w = {wb[0]} departs from 1 by > 10 %",
       abs(ratio[-1, 0] - 1) > 0.1, detail=f"{ratio[-1, 0]:.3f}", source="off-resonant and interband-coherence terms")
r.true(f"4. sub-gap w = {wb[1]}: Keldysh / kinetic departs from 1 by > 10 % at Gamma / E_gap = "
       f"{gams[-1] / E_gap:.2f}", abs(ratio[-1, 1] - 1) > 0.1, detail=f"{ratio[-1, 1]:.3f}",
       source="Lorentzian tails are not the Keldysh sub-gap response")
print(f"broadening ({time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ 5. band insulator, dc limit
p = cfg["insulator"]
alpha, mm, Bb, tilt = 0.4, 0.6, 1.0, 0.3                               # INS of tests/test_extrinsic_electric.py
I2 = np.eye(2)


def ins_higher(k):
    kx, ky = k[:, 0, None, None], k[:, 1, None, None]
    sx_, cx_, sy_, cy_ = np.sin(kx), np.cos(kx), np.sin(ky), np.cos(ky)
    H = (sx_ + alpha * (1 - cy_)) * SX + sy_ * SY + (mm + Bb * (2 - cx_ - cy_)) * SZ + tilt * sx_ * I2
    dx = cx_ * SX + Bb * sx_ * SZ + tilt * cx_ * I2
    dy = alpha * sy_ * SX + cy_ * SY + Bb * sy_ * SZ
    dxx = -sx_ * SX + Bb * cx_ * SZ - tilt * sx_ * I2
    dyy = alpha * cy_ * SX - sy_ * SY + Bb * cy_ * SZ
    dxxx = -cx_ * SX - Bb * sx_ * SZ - tilt * cx_ * I2
    dyyy = -alpha * sy_ * SX - cy_ * SY - Bb * sy_ * SZ
    Z = 0 * H
    return H, [dx, dy], [[dxx, Z], [Z, dyy]], [[[dxxx, Z], [Z, Z]], [[Z, Z], [Z, dyyy]]]


N = p["N"]
u = (np.arange(N) + 0.5) / N * 2 * np.pi
KX, KY = np.meshgrid(u, u, indexing="ij")
kin_ = KE.KSpace(lambda k: ins_higher(k)[:2], np.c_[KX.ravel(), KY.ravel()], 1.0 / N ** 2, higher=ins_higher)
oms = np.array(p["omegas"], float)
dc = []
for g in p["gammas"]:
    rr = KE.photocurrent(kin_, oms, 0.0, g, components=IN_PLANE)
    sym = np.array([(rr["chi"][0, 0, :, IN_PLANE.index(x)] + rr["chi"][0, 0, :, IN_PLANE.index(x[0] + x[2] + x[1])])
                    .real / 4 for x in IN_PLANE])                        # sigma^{abc}(w), (nc, nw)
    o1, o2 = oms[-2], oms[-1]
    dc.append((o1 ** 2 * sym[:, -1] - o2 ** 2 * sym[:, -2]) / (o1 ** 2 - o2 ** 2))   # even in w: extrapolate in w^2
dc = np.array(dc)
big = float(np.max(np.abs(dc[0])))
r.true(f"5. band insulator, Gamma = {p['gammas'][0]}: dc sigma^abc (w -> 0), largest component", big > 0,
       detail=f"{big:.3e} ({IN_PLANE[int(np.argmax(np.abs(dc[0])))]})",
       source="constant-Gamma bath: not zero (clean value 0; README)")
if len(p["gammas"]) > 1:
    r.close("5. band insulator: dc sigma(Gamma/2) / sigma(Gamma), largest component",
            float(dc[1][np.argmax(np.abs(dc[0]))] / dc[0][np.argmax(np.abs(dc[0]))]), 0.25, rtol=0.1,
            source="1/4: the dc response of the insulator grows as Gamma^2")
print(f"insulator ({time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ reference figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 4, figsize=(13, 3.1))
wf = np.linspace(1.5, 4.8, 600)
ax[0].plot(wf, closed_exact(wf), color=MUTED, lw=1.0, label="Sipe–Shkrebtii, exact δ")
ax[0].plot(w, sig_pg, "--", color=INK, lw=1.0, label=f"kinetic, Lorentzian 2Γ")
ax[0].plot(w, sig_k, color=COLOR["light"], lw=1.5, label=f"Keldysh, Γ = {G:g}")
ax[0].set_ylim(1.4 * np.min(closed_exact(w)), -0.4 * np.min(closed_exact(w)))
ax[0].set_xlabel(r"$\hbar\omega$ ($t$)"); ax[0].set_ylabel(r"$\sigma^{xxx}$ ($e^3/\hbar^2$)")
ax[0].set_title("(a) shift current, Rice–Mele", fontsize=9); ax[0].legend(fontsize=6.5)
gw = np.array(cfg["weyl"]["gammas"])
ax[1].plot(gw, [x.imag * 4 * np.pi for x in wtr], "o", color=COLOR["light"], label=r"Keldysh $2\Gamma\,\mathrm{tr}\,\chi$")
ax[1].plot([0.0], [tr0.imag * 4 * np.pi], "s", color=COLOR["light"], mfc="none", label=r"$\Gamma\to 0$")
ax[1].axhline(-1, color=MUTED, ls="--", lw=1.0, label=r"$C=-1$ (de Juan et al.)")
ax[1].set_xlim(-0.003, 1.2 * gw.max()); ax[1].set_ylim(-1.1, -0.85)
ax[1].set_xlabel(r"$\Gamma$ ($t$)"); ax[1].set_ylabel(r"$4\pi\,\mathrm{Im\,tr}\,\beta$")
ax[1].set_title("(b) injection, Weyl node", fontsize=9); ax[1].legend(fontsize=6.5)
labels = list(ju_rows)
ax[2].barh(range(len(labels)), [max(v, 1e-17) for v in ju_rows.values()], color=COLOR["light"])
ax[2].set_xscale("log"); ax[2].set_xlim(1e-17, 1e-8)
ax[2].set_yticks(range(len(labels))); ax[2].set_yticklabels(labels, fontsize=6)
ax[2].set_xlabel("max |Qinetic − ju_WIP| / max"); ax[2].set_title("(c) code to code: ju_WIP", fontsize=9)
ax[3].semilogx(gams / E_gap, ratio[:, 0], "o-", color=COLOR["light"], label=rf"$\omega={wb[0]}$ (band)")
ax[3].semilogx(gams / E_gap, ratio[:, 1], "s--", color=INK, label=rf"$\omega={wb[1]}$ (sub-gap)")
ax[3].axhline(1, color=MUTED, lw=0.8)
ax[3].set_xlabel(r"$\Gamma / E_{\rm gap}$"); ax[3].set_ylabel("Keldysh / kinetic")
ax[3].set_title(r"(d) $\Gamma\sim$ gap", fontsize=9); ax[3].legend(fontsize=6.5)
fig.tight_layout()
save_figure(fig, "tutorial_73_keldysh_second_order_photocurrents", out)
os.makedirs(out, exist_ok=True)
json.dump({"ju_rows": ju_rows, "weyl": [complex(x).imag for x in wtr], "weyl_limit": tr0.imag,
           "rice_mele_limit": ext.tolist(), "exact": exact.tolist(), "ratio": ratio.tolist(), "gammas": gams.tolist(),
           "E_gap": E_gap, "tri_over_full": tri_over_full, "ratio_para_rm": ratio_para, "dc": dc.tolist(),
           "Kpara0": Kp0, "Kfull0": abs(Kf[0]) / abs(Kf[1]), "dev_pg": dev_pg},
          open(os.path.join(out, "numbers.json"), "w"), indent=1)
r.finish()
