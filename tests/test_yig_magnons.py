"""3D YIG magnon transport (experiments.yig_magnons): constant-tau limit = CPBDW Table I closed forms, magnon-phonon
kinematics (no Cerenkov emission below the sound velocity, classical rate ~ T), and the calibration."""
import math

import numpy as np

from qinetic.experiments import nonlocal_pt as NL
from qinetic.experiments.yig_magnons import YIGMagnons
from scipy.constants import hbar as HBAR


def test_constant_tau_limit_is_cpbdw_table_one():
    """b = 0, no boundaries, gamma0 = 1/tau, a tiny gap and a large Debye sphere: sigma_m and L of the parabolic
    band with constant tau (Cornelissen et al., PRB 94, 014412 (2016), Table I; nonlocal_pt.parabolic_coefficients)."""
    tau = 1e-12
    m = YIGMagnons(b=0.0, gamma0=1 / tau, L_b=np.inf, alpha_mr=0.0, B=1e-9, mu0Ms=0.0, a=1e-10, n_k=4000)
    for T in (10.0, 300.0):
        c = m.coefficients(T)
        ref = NL.parabolic_coefficients(m.D, T, tau)
        assert math.isclose(c.sigma_m, ref["sigma_m"], rel_tol=2e-3), (T, c.sigma_m / ref["sigma_m"])
        assert math.isclose(c.L, ref["L"], rel_tol=2e-3), (T, c.L / ref["L"])


def test_magnon_phonon_kinematics():
    m = YIGMagnons(b=1.0)
    k_sound = HBAR * m.c_L / (2 * m.D)                           # magnon group velocity = c_L
    # T -> 0: slow magnons can neither absorb (no phonons) nor emit (subsonic)
    assert m.magnon_phonon_rate(0.5 * k_sound, 0.01)[0] < 1e-30
    # fast magnons emit at T -> 0
    assert m.magnon_phonon_rate(3 * k_sound, 0.01)[0] > 0
    # classical phonons (k_B T >> hbar c q for q up to 2k + hbar c / D): rate ~ T
    r1, r2 = m.magnon_phonon_rate(2 * k_sound, 5e3)[0], m.magnon_phonon_rate(2 * k_sound, 1e4)[0]
    assert abs(r2 / r1 - 2) < 0.05


def test_calibration_hits_targets():
    m = YIGMagnons(n_k=300, n_q=200).calibrate(5.1e5, 293.0, 9.6e-6, sigma_cold=0.7e5, T_cold=5.0)
    assert math.isclose(m.coefficients(293.0).sigma_m, 5.1e5, rel_tol=2e-2)
    assert math.isclose(m.coefficients(293.0).lambda_m, 9.6e-6, rel_tol=1e-6)
    assert math.isclose(m.coefficients(5.0).sigma_m, 0.7e5, rel_tol=2e-2)
