"""Magnon polarons in the spin Seebeck effect (experiments.magnon_polarons, tutorial 62): Flebus et al., PRB 95,
144420 (2017)."""
from dataclasses import replace
import math

import numpy as np
from scipy.constants import hbar as HBAR, k as K_B

from qinetic.experiments import magnon_polarons as MP
from qinetic.experiments.nonlocal_pt import PtContact

M = MP.YIGPolarons(n_mu=6, dk_fine=1e6, n_coarse=60, n_omega=20000)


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


def test_polar_velocity_is_dipolar_derivative():
    """d Omega / d cos t of the uncoupled magnon (Hellmann-Feynman) against a finite difference of omega_m."""
    m = replace(M, coupling=False)
    k, mu, B, h = np.array([3e8]), np.array([0.4]), 1.0, 1e-6
    Om, vk, vmu, P = m.spectrum(k, mu, B)
    i = int(np.argmax(P[0, 0, :]))
    fd = (m.magnon(k, mu + h, B)[0] - m.magnon(k, mu - h, B)[0]) / (2 * h)
    assert np.isclose(vmu[0, i], fd[0], rtol=1e-6)


def test_bare_rates_are_flebus_eq32():
    """Without coupling and dipolar term the golden-rule rates are X k / (2 pi D) and (X/eta) k^2 / (pi c_T)."""
    m = replace(M, coupling=False, dipolar=False)
    r = m.relaxation_times(1.0, 20.0, np.array([2e8, 4e8]))
    kk = r["k"]
    assert np.allclose(r["tau_magnon"], 2 * math.pi * m.D / (m.X * kk), rtol=1e-10)
    assert np.allclose(r["tau_TA"], math.pi * m.c_T * m.eta / (m.X * kk ** 2), rtol=1e-10)
    i = np.argmax(r["W"], axis=1)                       # the magnon mode
    assert np.allclose(r["tau"][np.arange(2), i], r["tau_magnon"], rtol=1e-10)


def test_zeta_closed_form():
    """B = 0, no dipolar term, no coupling: zeta_xx = (2 pi / 9) D k_B^2 T / (X hbar^2)."""
    m = replace(M, coupling=False, dipolar=False, dk_fine=2e5)
    T = 10.0
    ref = 2 * math.pi / 9 * m.D * K_B ** 2 * T / (m.X * HBAR ** 2)
    assert math.isclose(m.coefficients(0.0, T)["zeta_N"], ref, rel_tol=2e-3)


def test_one_mode_factors():
    """FSK Eq. (37) against the explicit sum over the two modes; constant for eta = 1; peak/dip of y_1."""
    x = np.linspace(-3, 3, 13)
    for eta in (0.01, 1.0, 100.0):
        W1 = 0.5 * (1 + x / np.sqrt(1 + x ** 2))
        W2 = 1 - W1
        y0 = 1 / ((1 - W1) + eta * W1) + 1 / ((1 - W2) + eta * W2)
        y1 = W1 / ((1 - W1) + eta * W1) + W2 / ((1 - W2) + eta * W2)
        a0, a1 = MP.one_mode_factors(eta, x)
        assert np.allclose(a0, y0) and np.allclose(a1, y1)
    assert np.allclose(MP.one_mode_factors(1.0, x)[1], 1.0)
    assert MP.one_mode_factors(100.0, 0.0)[1] > MP.one_mode_factors(100.0, 3.0)[1]
    assert MP.one_mode_factors(0.01, 0.0)[1] < MP.one_mode_factors(0.01, 3.0)[1]


def test_peak_and_dip_at_touching_field():
    B = MP.touching_field(M, M.c_T, 0.0) + 0.02
    rel = {}
    for eta in (100.0, 0.01):
        m = replace(M, eta=eta)
        z, z0 = m.coefficients(B, 20.0)["zeta_N"], replace(m, coupling=False).coefficients(B, 20.0)["zeta_N"]
        rel[eta] = z / z0 - 1
    assert rel[100.0] > 0 > rel[0.01]


def test_lsse_bulk_is_zeta():
    """Bulk LSSE (FSK Sec. IV C): the ISHE field of the spin current 2 e zeta_xx |grad T|."""
    m = replace(M, coupling=False)
    c = m.coefficients(1.0, 20.0)
    pt = PtContact(thickness=5e-9)
    from scipy.constants import e
    assert math.isclose(m.lsse(1.0, 20.0, coefficients=c), pt.detection_field(2 * e * c["zeta_N"]), rel_tol=1e-12)
    assert m.lsse(1.0, 20.0, coefficients=c, model="diffusive") > 0


def test_rates_scale_with_disorder():
    """At fixed eta every rate is proportional to X: sigma, zeta ~ 1/X, g_mu independent of X."""
    c1 = M.coefficients(2.7, 20.0)
    c2 = replace(M, v2_mag=2 * M.v2_mag).coefficients(2.7, 20.0)
    assert math.isclose(c2["sigma_N"], c1["sigma_N"] / 2, rel_tol=1e-10)
    assert math.isclose(c2["zeta_N"], c1["zeta_N"] / 2, rel_tol=1e-10)
    assert math.isclose(c2["R"], c1["R"], rel_tol=1e-12)
