"""Writes data/si_pbesol_fc3_cut.npz, the quick-mode input of tutorial 69: the harmonic force constants of the
phono3py Si-PBEsol example (BSD-3-Clause, see data/LICENSE-phono3py) and its cubic force constants cut to triplets
whose three distances are all below `cutoff` (A).  Run once where fc2.hdf5 / fc3.hdf5 exist (they are made by
`phono3py-load phono3py_disp.yaml` in the example folder; README, section Run):

    python make_fixture.py <folder with phono3py_disp.yaml, fc2.hdf5, fc3.hdf5> [cutoff = 3.9]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from qinetic.inputs import phonopy as PH  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
folder = sys.argv[1]
cutoff = float(sys.argv[2]) if len(sys.argv) > 2 else 3.9
cr = PH.load_phono3py(os.path.join(folder, "phono3py_disp.yaml"), name="Si PBEsol (phono3py example)")
r = cr.positions[cr.kappa3][None, :, :] + cr.R3[:, :, 0, :] - cr.positions[:, None, :]      # (i, j, 3) shortest
dij = np.linalg.norm(r, axis=2)
djk = np.linalg.norm(r[:, :, None, :] - r[:, None, :, :], axis=3)
keep = (dij[:, :, None] <= cutoff) & (dij[:, None, :] <= cutoff) & (djk <= cutoff)
full = cr.fc3.copy()
cr.fc3 = full * keep[..., None, None, None]
kept = float(np.linalg.norm(cr.fc3) / np.linalg.norm(full))
asr = float(np.max(np.abs(cr.fc3.sum(axis=2))))
out = os.path.join(HERE, "data", f"si_pbesol_fc3_cut.npz")
cr.save(out)
print(f"cutoff {cutoff} A: {int(keep.sum())} of {keep.size} triplets kept, |fc3| kept {kept:.4f}, "
      f"max |sum_k fc3| {asr:.3g} eV/A^3 (full: {float(np.max(np.abs(full.sum(axis=2)))):.3g}); "
      f"{os.path.getsize(out) / 1024:.0f} kB -> {out}")
