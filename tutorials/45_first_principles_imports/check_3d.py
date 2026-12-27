"""Tutorial 45, part 2: three-dimensional imports on the example files in data/ (written by data/make_files.py from
known models).  Checks:
  * Wannier90, weyl_hr.dat (cubic cell, a = 4 A): the imported 3D BlochTable has the bands of the model
    (E = +- |d(k)| + lam sin(kz a)) and its circular photogalvanic tensor, averaged over a frequency window inside the
    Pauli-allowed range with mu at one node, is quantized: tr beta = i q^3 C / (4 pi), C = -1 (de Juan, Grushin,
    Morimoto and Moore, Nat. Commun. 8, 15995 (2017), Eq. (1)); lengths in Angstrom do not change the quantum;
  * phonopy, cscl/phonopy.yaml + compact FORCE_CONSTANTS of a 4 x 4 x 4 supercell: the 3D PhononTable against the
    spring model built directly, three acoustic zeros at Gamma, the triply degenerate optical mode
    w^2 = 8 (k_L + 2 k_T) / (3 mu) (mu the reduced mass), the closed form at R = (pi/a)(1,1,1), where the two
    sublattices decouple: w^2 = 8 (k_L + 2 k_T) / (3 m_i); the heat capacity -> 6 k_B per cell (Dulong-Petit) and the
    isotropic (cubic) RTA thermal conductivity."""
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import photogalvanic as PG                # noqa: E402
from qinetic.inputs import phonopy as PH                       # noqa: E402
from qinetic.inputs import wannier90 as W90                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
spec = importlib.util.spec_from_file_location("make_files", os.path.join(DATA, "make_files.py"))
MK = importlib.util.module_from_spec(spec); spec.loader.exec_module(MK)
out = results_folder("tutorial_45")
r = Report("Tutorial 45, part 2: 3D Wannier90 and phonopy imports")
a = MK.A_CUBIC

# ------------------------------------------------------------------ 1. Wannier90, 3D Weyl semimetal
tb = W90.load(os.path.join(DATA, "weyl"))
r.true("Wannier90: weyl_hr.dat is a 3D BlochTable", isinstance(tb, PG.BlochTable) and tb.dim == 3, f"dim {tb.dim}")
lam = 0.5
k = np.random.default_rng(0).uniform(-1, 1, size=(300, 3))
x = k * a
d = np.stack([np.sin(x[:, 0]), np.sin(x[:, 1]), 2 - np.cos(x[:, 0]) - np.cos(x[:, 1]) + np.cos(x[:, 2])], -1)
E_ref = np.sort(np.c_[-np.linalg.norm(d, axis=1), np.linalg.norm(d, axis=1)] + lam * np.sin(x[:, 2])[:, None], -1)
r.close("Wannier90 3D: max |E_imported - E_model| (300 random k)", np.max(np.abs(np.linalg.eigvalsh(tb.H(k)) - E_ref)),
        0.0, atol=1e-9, source="10-decimal file")
box = ([0, 0, np.pi / (2 * a)], 1.0 / a)
inj = PG.injection_current(tb, [0.8], mu=lam, N=56, shift=0.5, box=box, broadening=0.1)
quantum = PG.cpge_quantum(1.0, -1)
r.close("Wannier90 3D: Im tr beta (window at w = 0.8), mu at the node", inj["trace"][0].imag, quantum.imag,
        rtol=2e-3, source="de Juan et al. 2017: i q^3 C / 4 pi, C = -1")

# ------------------------------------------------------------------ 2. phonopy, CsCl-type crystal
ph = PH.load(os.path.join(DATA, "cscl", "phonopy.yaml"))
r.true("phonopy: a 4 x 4 x 4 supercell gives a 3D PhononTable", isinstance(ph, PH.PhononTable), ph.name)
kL, kT = MK.SPRINGS_3D["kL"], MK.SPRINGS_3D["kT"]
m1, m2 = MK.MASSES_3D
frac = np.array([[0, 0, 0], [0.5, 0.5, 0.5]])
blocks = []
for sgn in np.array(np.meshgrid([1, -1], [1, -1], [1, -1], indexing="ij")).reshape(3, -1).T:
    dv = sgn * a / 2
    e = dv / np.linalg.norm(dv)
    X = -(kL * np.outer(e, e) + kT * (np.eye(3) - np.outer(e, e)))
    R = tuple(int(v) for v in (sgn - 1) // 2)                  # atom 1 at r_1 + R a = r_0 + dv
    blocks.append((0, 1, R, X)); blocks.append((1, 0, tuple(-v for v in R), X))
ref = PH.PhononTable(a * np.eye(3), frac @ (a * np.eye(3)), [m1, m2], blocks, name="springs")
G, X_, M_, R_ = (np.array(p) * np.pi / a for p in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]))
path = np.concatenate([np.linspace(P, Q, 30, endpoint=False) for P, Q in ((G, X_), (X_, M_), (M_, G), (G, R_))])
path = path + 1e-7 * np.array([1.0, 0.4, 0.2])                 # off Gamma: acoustic zeros
f_imp, f_ref = ph.frequencies(path), ref.frequencies(path)
r.close("phonopy 3D: max |w^2_imported - w^2_springs| / max w^2, Gamma-X-M-Gamma-R",
        np.max(np.abs(f_imp ** 2 - f_ref ** 2)) / np.max(f_ref ** 2), 0.0, atol=1e-12,
        source="FORCE_CONSTANTS with 15 decimals")
w0 = ph.frequencies(np.zeros(3))
mu = m1 * m2 / (m1 + m2)
r.close("phonopy 3D: three acoustic modes at Gamma, max |w|", np.max(np.abs(w0[:3])), 0.0, atol=1e-6,
        source="acoustic sum rule")
r.close("phonopy 3D: optical w(Gamma) (THz)", w0[3] * PH.TO_THZ, np.sqrt(8 * (kL + 2 * kT) / (3 * mu)) * PH.TO_THZ,
        rtol=1e-10, source="sqrt(8 (k_L + 2 k_T) / 3 mu), triply degenerate")
wR = ph.frequencies(R_)
r.close("phonopy 3D: w(R) of the light sublattice (THz)", wR[-1] * PH.TO_THZ,
        np.sqrt(8 * (kL + 2 * kT) / (3 * m1)) * PH.TO_THZ, rtol=1e-10, source="sublattices decouple at R")
r.close("phonopy 3D: w(R) of the heavy sublattice (THz)", wR[0] * PH.TO_THZ,
        np.sqrt(8 * (kL + 2 * kT) / (3 * m2)) * PH.TO_THZ, rtol=1e-10, source="sublattices decouple at R")
Ts = np.geomspace(5, 2000, 40)
Cv = ph.heat_capacity(Ts, N=10)
r.close("phonopy 3D: heat capacity at 1e5 K (k_B per cell)", ph.heat_capacity([1e5], N=10)[0], 6.0, rtol=1e-5,
        source="Dulong-Petit, 3 x 2 atoms")
kap = ph.thermal_conductivity_rta([300.0], 1e-12, N=10)[0]
r.close("phonopy 3D: RTA kappa (tau = 1 ps, 300 K), max off-diagonal / kappa_xx",
        np.max(np.abs(kap - np.diag(np.diag(kap)))) / kap[0, 0], 0.0, atol=1e-10, source="cubic: isotropic")
r.close("phonopy 3D: kappa_yy / kappa_xx", kap[1, 1] / kap[0, 0], 1.0, rtol=1e-10, source="cubic")

# ------------------------------------------------------------------ reference figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))
kz = np.linspace(-np.pi / a, np.pi / a, 200)
kk = np.c_[np.zeros_like(kz), np.zeros_like(kz), kz]
ax[0].plot(kz * a / np.pi, np.linalg.eigvalsh(tb.H(kk)), color=COLOR["spin"])
ax[0].axhline(lam, color=MUTED, lw=0.8, ls="--")
ax[0].set_xlabel(r"$k_z a/\pi$ ($k_x = k_y = 0$)"); ax[0].set_ylabel("E")
ax[0].set_title(f"weyl_hr.dat: tr β = {inj['trace'][0].imag:.5f} i (−1/4π = {-1 / (4 * np.pi):.5f})", fontsize=8)
xs = np.arange(len(path))
for b in range(6):
    ax[1].plot(xs, f_ref[:, b] * PH.TO_THZ, color=MUTED, lw=2.5, label="springs" if b == 0 else None)
    ax[1].plot(xs[::3], f_imp[::3, b] * PH.TO_THZ, "o", ms=2.5, color=COLOR["heat"],
               label="phonopy import (3D)" if b == 0 else None)
ax[1].set_xticks([0, 30, 60, 90, 119]); ax[1].set_xticklabels(["Γ", "X", "M", "Γ", "R"])
ax[1].set_ylabel(r"$\nu$ (THz)"); ax[1].legend(fontsize=7); ax[1].set_title("cscl/ (4×4×4 supercell)", fontsize=8)
ax[2].plot(Ts, Cv, color=COLOR["heat"])
ax[2].axhline(6, color=MUTED, ls="--", lw=0.8, label="Dulong–Petit")
ax[2].set_xscale("log"); ax[2].set_xlabel("T (K)"); ax[2].set_ylabel(r"$C_V$ ($k_B$ per cell)"); ax[2].legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_45_imports_3d", out)
r.finish()
