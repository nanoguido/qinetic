"""Magnon polarons in the spin Seebeck effect (experiments.magnon_polarons, tutorial 62)."""
from dataclasses import replace
import math

import numpy as np

from qinetic.experiments import magnon_polarons as MP

M = MP.YIGPolarons(n_mu=6, dk_fine=1e6, n_coarse=60)


def test_touching_field_closed_form():
    m = replace(M, dipolar=False)
    assert math.isclose(MP.touching_field(m, m.c_T), m.c_T ** 2 / (4 * m.D * m.gamma), rel_tol=1e-6)
    # the dipolar term lowers the touching field by about mu0 Ms / 2 at theta = pi/2
    d = m.c_T ** 2 / (4 * m.D * m.gamma) - MP.touching_field(M, M.c_T, 0.0)
    assert 0.9 * M.mu0Ms / 2 < d < 1.1 * M.mu0Ms / 2


def test_modes_weights_and_uncoupled_limit():
    k, mu = np.array([[2.5e8]]), np.array([[0.3]])
    Om, v, P = M.modes(k, mu, 2.7)
    assert np.allclose(P.sum(-2), 1.0) and np.allclose(P.sum(-1), 1.0)
    Om0, v0, P0 = replace(M, coupling=False).modes(k, mu, 2.7)
    assert np.allclose(np.sort(P0[..., 0, :]), [[0, 0, 1]])
    wm, vm = M.magnon(k, mu, 2.7)
    assert np.isclose(Om0[P0[..., 0, :] > 0.5][0], wm[0, 0])


def test_peak_and_dip_at_touching_field():
    B = MP.touching_field(M, M.c_T, 0.0) + 0.02
    rel = {}
    for eta in (100.0, 0.01):
        m = replace(M, eta=eta)
        z, z0 = m.coefficients(B, 50.0)["zeta_N"], replace(m, coupling=False).coefficients(B, 50.0)["zeta_N"]
        rel[eta] = z / z0 - 1
    assert rel[100.0] > 0 > rel[0.01]
