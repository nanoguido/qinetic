"""Tutorial 00: the installation works: the package imports, the command line wrote the bands, and the bands are the
spin waves of a square-lattice ferromagnet, E(k) = 2|J|S (2 - cos kx - cos ky) + h."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder  # noqa: E402

import qinetic  # noqa: E402,F401

out = results_folder("tutorial_00")
d = np.loadtxt(os.path.join(out, "bands.csv"), delimiter=",")
k, E = d[:, 1:3], d[:, 3]
J, S, h = 1.0, 0.5, 0.1
exact = 2 * J * S * (2 - np.cos(k[:, 0]) - np.cos(k[:, 1])) + h

r = Report("Tutorial 00: installation check, square-lattice ferromagnet")
r.close("largest band difference on the path", np.abs(E - exact).max(), 0.0, atol=1e-10, source="Bloch spin waves")
r.close("gap at Gamma", E.min(), h, source="= h")
r.close("band top (M point)", E.max(), 8 * J * S + h, source="8|J|S + h")
r.finish()
