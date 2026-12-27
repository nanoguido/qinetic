"""Tutorial 45: first-principles imports (inputs.wannier90, inputs.phonopy) on the example files in data/, written by
data/make_files.py from known models.  Checks:
  * Wannier90 (graphene_tb_hr.dat + _centres.xyz + .win): the bands of the imported model against the tight-binding
    model of input.toml along Gamma-M-K-Gamma and at random k (to the 6 decimals of the hr.dat format: each H(k)
    element carries at most (number of terms) x 0.5e-6 eV of rounding), the Wannier centres, the Chern numbers
    (Haldane: |3 sqrt3 t2 sin phi| > Delta) and the shift current sigma^yyy (engines.photogalvanic);
  * phonopy (phonopy.yaml + compact FORCE_CONSTANTS of a 4 x 4 x 1 supercell): the phonon frequencies against the
    spring model built directly (models.phonons), three acoustic zeros at Gamma, and the closed forms at Gamma of
    nearest-neighbour springs on a honeycomb lattice: w_LO,TO^2 = 3 (k_L + k_T) / m, w_ZO^2 = 6 k_Z / m;
    frequencies in THz with phonopy's factor (inputs.phonopy.TO_THZ = 15.633302)."""
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, save_figure, style  # noqa: E402

from qinetic import QKTGrid, analysis as AN                    # noqa: E402
from qinetic.cli.main import band_path                         # noqa: E402
from qinetic.engines import photogalvanic as PG                # noqa: E402
from qinetic.engines.diagonalize import colpa_grid             # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from qinetic.inputs import phonopy as PH                       # noqa: E402
from qinetic.inputs import wannier90 as W90                    # noqa: E402
from qinetic.models.lattice import Lattice                     # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
spec = importlib.util.spec_from_file_location("make_files", os.path.join(DATA, "make_files.py"))
MK = importlib.util.module_from_spec(spec); spec.loader.exec_module(MK)
out = results_folder("tutorial_45")
cfg = inputs(HERE)
r = Report("Tutorial 45: Wannier90 and phonopy imports")

# ------------------------------------------------------------------ 1. Wannier90
orig = C.model_from_config(cfg)
w90 = W90.load(os.path.join(DATA, "graphene_tb"))
kp, xp, tp, lp = band_path(orig.lattice, 40)
kr = np.random.default_rng(0).uniform(-3, 3, size=(200, 2))
e_o, e_w = (np.linalg.eigvalsh(m.H(np.r_[kp, kr])) for m in (orig, w90))
n_terms = sum(np.count_nonzero(M) for M in orig.hoppings.values())
bound = n_terms * 0.5e-6 * np.sqrt(2)                          # |Re| and |Im| each rounded to 0.5e-6
r.close("Wannier90: max |E_imported - E_input| (eV), path + 200 random k", np.max(np.abs(e_o - e_w)), 0.0,
        atol=bound, source=f"6-decimal file: < {bound:.1e} eV")
r.close("Wannier90: Wannier centres vs orbital positions (A), max dev.", np.max(np.abs(w90.positions - orig.positions)),
        0.0, atol=1e-7, source="_centres.xyz, 8 decimals")
ch_o = AN.chern_numbers_fhs(QKTGrid(orig, N=48))
ch_w = AN.chern_numbers_fhs(QKTGrid(w90, N=48))
r.equal("Wannier90: Chern numbers (imported, input)", [int(round(c)) for c in ch_w], [int(round(c)) for c in ch_o],
        source="Haldane, |3 sqrt3 t2| = 0.52 > Delta = 0.4: +-1")
r.true("Chern numbers are +-1", sorted(int(round(c)) for c in ch_o) == [-1, 1], f"{ch_o}")
ws = np.linspace(0.5, 9.0, 35)
s_o, s_w = (PG.shift_current(PG.BlochTable.from_model(m), ws, N=72, broadening=0.15, components=["yyy", "xxx"])
            ["sigma"] for m in (orig, w90))
big = np.max(np.abs(s_o["yyy"]))
r.close("Wannier90: shift current sigma^yyy(w), max dev. / max", np.max(np.abs(s_w["yyy"] - s_o["yyy"])) / big, 0.0,
        atol=1e-4, source="rounding of the file (1e-6 eV in 0.1-2.7 eV)")

# ------------------------------------------------------------------ 2. phonopy
ph = PH.load(os.path.join(DATA, "phonopy.yaml"), os.path.join(DATA, "FORCE_CONSTANTS"))
st = PH.read_structure(os.path.join(DATA, "phonopy.yaml"))
Au, fu, _, mu = st["unit"]
ru = fu @ Au
lat = Lattice(Au[0, :2], Au[1, :2], ru[:, :2])
sp = MK.SPRINGS
ref = build_phonons(lat, mu, [(i, j, n1, n2, spring_block(d, sp["kL"], sp["kT"], sp["kZ"]))
                              for i, j, n1, n2, d in lat.shell(1)], directions="xyz")


def freqs(m, k):
    return np.sort(colpa_grid(m.H(k), np.diag(m.species.metric))[0][:, :6], -1)


kq, xq, tq, lq = band_path(lat, 40)
kq = kq + 1e-7 * np.array([1.0, 0.3])                          # off Gamma: acoustic zeros make H singular
f_ph, f_ref = freqs(ph, kq), freqs(ref, kq)
# squared frequencies: near Gamma the acoustic w = sqrt(w^2) amplifies the rounding of w^2 ~ 1e-15 (d w = d w^2 / 2w)
r.close("phonopy: max |w^2_imported - w^2_springs| / max w^2, Gamma-M-K-Gamma",
        np.max(np.abs(f_ph ** 2 - f_ref ** 2)) / np.max(f_ref ** 2), 0.0, atol=1e-12,
        source="FORCE_CONSTANTS with 15 decimals")
# frequencies at Gamma: w^2 = eigenvalues of D(0) = M + P (BdG blocks of models.phonons with w0 = 1)
H0 = ph.H(np.zeros(2))
n = H0.shape[0] // 2
Mb, Pb = H0[:n, :n], H0[:n, n:]
D0 = np.real(Mb + Pb)                                          # M + P = D / w0 (w0 = 1)
w2 = np.sort(np.linalg.eigvalsh(D0))
r.close("phonopy: three acoustic modes at Gamma, max |w^2| (eV/A^2/amu)", np.max(np.abs(w2[:3])), 0.0, atol=1e-10,
        source="acoustic sum rule")
w_inplane, w_zo = 3 * (sp["kL"] + sp["kT"]) / MK.MASS, 6 * sp["kZ"] / MK.MASS
r.close("phonopy: w_LO,TO(Gamma) (THz)", np.sqrt(w2[-1]) * PH.TO_THZ, np.sqrt(w_inplane) * PH.TO_THZ, rtol=1e-10,
        source="sqrt(3 (k_L + k_T) / m), doubly degenerate")
r.close("phonopy: w_ZO(Gamma) (THz)", np.sqrt(w2[3]) * PH.TO_THZ, np.sqrt(w_zo) * PH.TO_THZ,
        rtol=1e-10, source="sqrt(6 k_Z / m)")

# ------------------------------------------------------------------ reference figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3))
eo, ew = np.linalg.eigvalsh(orig.H(kp)), np.linalg.eigvalsh(w90.H(kp))
for b in range(2):
    ax[0].plot(xp, eo[:, b], color=MUTED, lw=2.5, label="input.toml" if b == 0 else None)
    ax[0].plot(xp[::3], ew[::3, b], "o", ms=2.5, color=COLOR["spin"], label="Wannier90 import" if b == 0 else None)
ax[0].set_xticks(tp); ax[0].set_xticklabels(lp); ax[0].set_ylabel("E (eV)"); ax[0].legend(fontsize=7)
ax[0].set_title(f"graphene_tb_hr.dat, C = {[int(round(c)) for c in ch_w]}", fontsize=8)
for b in range(6):
    ax[1].plot(xq, f_ref[:, b] * PH.TO_THZ, color=MUTED, lw=2.5, label="springs" if b == 0 else None)
    ax[1].plot(xq[::3], f_ph[::3, b] * PH.TO_THZ, "o", ms=2.5, color=COLOR["heat"],
               label="phonopy import" if b == 0 else None)
ax[1].set_xticks(tq); ax[1].set_xticklabels(lq); ax[1].set_ylabel(r"$\nu$ (THz)"); ax[1].legend(fontsize=7)
ax[1].set_title("phonopy.yaml + FORCE_CONSTANTS (4×4×1)", fontsize=8)
fig.tight_layout()
save_figure(fig, "tutorial_45_first_principles_imports", out)
r.finish()
