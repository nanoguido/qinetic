"""analysis.bec.lattice_gp: the buffered right-hand side gives bitwise the trajectory of the plain complex form
(same floating-point operations, so the same adaptive DOP853 steps), and lattice_gp_runs on several workers equals
the serial runs bitwise."""
import copy

import numpy as np
from scipy.integrate import solve_ivp

from qinetic.analysis import bec as B
from qinetic.inputs import config as C

BASE = {"model": {"S": 1.0}, "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]], "spins": [1]},
        "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}], "anisotropy": {"K": 0.05},
        "field": {"Bz": 0.2}}


def _plain(H, U, psi0, t, rtol=1e-10, atol=1e-12):
    n = len(psi0)

    def f(_, y):
        p = y[:n] + 1j * y[n:]
        dp = -1j * (H @ p + U * abs(p) ** 2 * p)
        return np.concatenate([dp.real, dp.imag])
    s = solve_ivp(f, (t[0], t[-1]), np.concatenate([psi0.real, psi0.imag]), t_eval=t, method="DOP853",
                  rtol=rtol, atol=atol)
    return (s.y[:n] + 1j * s.y[n:]).T


def test_lattice_gp_bitwise_and_parallel_runs():
    fm = C.model_from_config(copy.deepcopy(BASE))
    U = B.hartree_U_from_anisotropy(0.05)
    wl = B.weak_link_chain(fm, 10, 10, link=0.02)
    tm, info = B.two_mode_from_lattice(wl["H"], wl["left"], U)
    t = np.linspace(0, 6 / tm.K, 300)
    lc = B.TwoMode.lambda_c(0.9)
    psi0s = [B.lattice_initial(info, tm.NT_for_Lambda(f * lc), 0.9, 0.0) for f in (0.8, 1.25)]
    for p0 in psi0s:
        assert np.array_equal(B.lattice_gp(wl["H"], U, p0, t, rtol=1e-8), _plain(wl["H"], U, p0, t, rtol=1e-8))
    serial = B.lattice_gp_runs(wl["H"], U, psi0s, t, rtol=1e-8, workers=1)
    par = B.lattice_gp_runs(wl["H"], U, psi0s, t, rtol=1e-8, workers=4)
    assert all(np.array_equal(a, b) for a, b in zip(serial, par))
