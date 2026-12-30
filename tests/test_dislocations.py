"""Phonon-dislocation scattering channels (engines.dislocations, tutorial 63)."""
import math

import numpy as np

from qinetic.engines import dislocations as DS
from qinetic.engines import phonon_scattering as PS
from qinetic.models.lattice import preset
from qinetic.models.phonons import build_phonons, spring_block


def _dyn():
    lat = preset("square")
    blocks = [(i, j, a, b, spring_block(d, kL=2.0)) for (i, j, a, b, d) in lat.shell(1)] + \
             [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in lat.shell(2)]
    return PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))


def test_closed_forms():
    assert math.isclose(DS.KLEMENS_STRAIN, 2 ** 1.5 / 3 ** 3.5)
    F = DS.edge_factor(0.25, math.sqrt(3), 1.0)
    assert math.isclose(F, 0.5 + (0.5 / 0.75) ** 2 * (1 + math.sqrt(2) * 3) ** 2 / 24)
    w = np.array([1.0, 2.0])
    assert np.allclose(DS.core_rate(w, 1e-2, 1.0, 1.0)[1] / DS.core_rate(w, 1e-2, 1.0, 1.0)[0], 8.0)
    s = DS.strain_rate(w, 2.0, N_screw=1e-2, b_screw=1.0)
    assert np.allclose(s, DS.KLEMENS_STRAIN * 4 * 1e-2 * w)


def test_channels_and_strain_limited_kappa():
    dyn = _dyn()
    T = 0.01
    st = PS.box_states(dyn, K=20 * T, n=60)
    ch = DS.DislocationStrain(0.01, 1.0, 2.0, "edge", nu=0.25, v_L=math.sqrt(3), v_T=1.0)
    assert np.allclose(ch.rates(st), ch.A * st.E)
    assert np.allclose(np.diag(ch.operator(st)), ch.rates(st))
    # kappa = int dw (shell sums): Gauss-Legendre in x = w/T on (0, 40), T low enough for the Debye limit
    Tl = 0.002
    x, w = np.polynomial.legendre.leggauss(24)
    k = sum(20 * wi * Tl * PS.thermal_conductivity(PS.shell_states(dyn, 20 * (xi + 1) * Tl, [0, 1], n_phi=24),
                                                   {"strain": ch}, Tl, "rta")[0, 0] for xi, wi in zip(x, w))
    assert abs(k / DS.strain_limited_kappa_2d(Tl, ch.A) - 1) < 5e-3
    core = DS.DislocationCore(0.01, 1.0)
    v = np.linalg.norm(st.v, axis=1)
    assert np.allclose(core.rates(st), 0.01 * st.E ** 3 / v ** 2)


def test_debye_callaway_calibration():
    B = DS.calibrate_umklapp(230.0, 300.0, 5000.0, 600.0)
    k = DS.debye_callaway_kappa_3d(300.0, 5000.0, 600.0, lambda w: DS.umklapp_rate(w, 300.0, B, 600.0))
    assert math.isclose(k, 230.0, rel_tol=1e-8)


def test_carruthers_rate():
    # Carruthers 1959: prefactor (12/pi) alpha^2 |cos| with (2 alpha)^2 = 1/2, |cos| = 1/sqrt2 -> ~1/3 (Eq. 50)
    assert math.isclose(DS.CARRUTHERS_TYPICAL, 3 / (2 * math.sqrt(2) * math.pi))
    assert abs(DS.CARRUTHERS_TYPICAL * 3 - 1) < 0.02
    # Klemens' coefficient against Carruthers' quotation of it (Eq. 51: x 15 x 1.1 = 1)
    assert abs(DS.KLEMENS_STRAIN * 16.5 - 1) < 0.01
    N, b, g = 1e14, 3e-10, 0.8
    L = math.log(N ** -0.5 / b)
    w = np.array([1e12, 2e13])
    assert np.allclose(DS.carruthers_rate(w, g, N, b), DS.CARRUTHERS_TYPICAL * g ** 2 * N * b * b * L * L * w)
    # nu-dependent alpha (Eq. 33), explicit R, orientation and scale
    a = DS.carruthers_alpha(0.25)
    assert math.isclose(a, 0.5 / 1.5)
    r = DS.carruthers_rate(1.0, g, N, b, R=1e-6, nu=0.25, cos_theta=1.0, orientation=0.5, scale=3.0)
    assert math.isclose(r, 3.0 * 0.5 * 12 / math.pi * a * a * g ** 2 * N * b * b * math.log(1e-6 / b) ** 2)
    assert DS.carruthers_rate(w, g, 0.0, b).tolist() == [0.0, 0.0]
    # ratio to Klemens grows as ln^2(R/b): much stronger at low density
    ratio = lambda n: DS.carruthers_rate(1.0, 1.0, n, b) / DS.strain_rate(1.0, 1.0, N_screw=n, b_screw=b)
    assert ratio(1e10) > ratio(1e14) > 50
    # channel: 1/tau = A omega on states
    st = PS.box_states(_dyn(), K=0.05, n=20)
    ch = DS.DislocationCarruthers(0.01, 1.0, 2.0)
    assert np.allclose(ch.rates(st), ch.A * st.E)
    assert math.isclose(ch.A, float(DS.carruthers_rate(1.0, 2.0, 0.01, 1.0)))
    assert np.allclose(np.diag(ch.operator(st)), ch.rates(st))
