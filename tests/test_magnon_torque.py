"""Magnon spin-transfer torque through an insulating spacer (qinetic.experiments.magnon_torque): closed-form
transmission = drift-diffusion of engines.accumulation, no-spacer limit = the spin-orbit torque of the source,
exponential decay in the spacer, FM/AFM polarization filters, Slonczewski torque geometry, and the switching
criteria (Sun 2000 / Liu et al. 2011 linear instability; Lee et al. 2013 perpendicular)."""
import math

import numpy as np
import pytest

from qinetic.experiments import magnon_torque as MT

SRC = MT.SpinHallSource(theta=1.0, sigma=5.7e4, lambda_s=2e-9, thickness=8e-9)


def _spacer(d, lam=10e-9, **kw):
    return MT.MagnonSpacer(d=d, sigma_m=1e5, lambda_m=lam, g_1=5e13, g_2=5e13, **kw)


@pytest.mark.parametrize("d", [0.0, 2e-9, 10e-9, 25e-9])
def test_closed_form_equals_drift_diffusion(d):
    sp = _spacer(d)
    J = MT.transmitted_current(SRC.accumulation(1e10), SRC.conductance(), sp)
    assert J == pytest.approx(MT.stack_check(SRC, sp, 1e10), rel=1e-9)


def test_no_spacer_limit_is_the_spin_orbit_torque():
    sp = MT.MagnonSpacer(d=0.0, sigma_m=1e5, lambda_m=1e-8, g_1=1e22, g_2=1e22)
    J = MT.transmitted_current(SRC.accumulation(1e10), SRC.conductance(), sp)
    assert J == pytest.approx(SRC.direct_torque_current(1e10), rel=1e-6)
    sp_thin = _spacer(1e-13)
    sp0 = _spacer(0.0)
    assert (MT.transmitted_current(1.0, SRC.conductance(), sp_thin)
            == pytest.approx(MT.transmitted_current(1.0, SRC.conductance(), sp0), rel=1e-3))


def test_exponential_decay_and_asymptote():
    lam = 5e-9
    J = lambda d: MT.transmitted_current(1.0, SRC.conductance(), _spacer(d, lam))
    d1, d2 = 60e-9, 70e-9
    assert -math.log(J(d2) / J(d1)) / (d2 - d1) == pytest.approx(1 / lam, rel=1e-6)
    assert J(40 * lam * (1 - 1e-6)) == pytest.approx(J(40 * lam * (1 + 1e-6)), rel=1e-3)      # branch switch is smooth


def test_polarization_filters_and_torque_geometry():
    mu, G = SRC.accumulation(1e10), SRC.conductance()
    fm = _spacer(10e-9, kind="fm", axis=(0, 1, 0))
    assert np.allclose(MT.polarization_filter(mu, G, fm, (1, 0, 0)), 0.0)
    th = np.deg2rad(30)
    J = MT.polarization_filter(mu, G, fm, (math.sin(th), math.cos(th), 0))
    assert np.allclose(J / np.linalg.norm(J), (0, 1, 0)) and np.linalg.norm(J) == pytest.approx(
        math.cos(th) * MT.transmitted_current(mu, G, fm), rel=1e-12)
    for ang in (0.0, 0.4, 1.2):                       # free magnet at angle ang from m_1 = y: |T| ~ sin ang
        m = (math.sin(ang), math.cos(ang), 0.0)
        T = MT.magnon_torque(J, m)
        scale = MT.HBAR / (2 * MT.E_CHARGE) * np.linalg.norm(J)
        assert abs(np.dot(T["T"], m)) < 1e-12 * scale
        assert T["damping_like"] == pytest.approx(scale * math.sin(ang), rel=1e-12, abs=1e-12 * scale)
    afm = _spacer(20e-9, kind="afm", axis=(0, 0, 1), lambda_perp=2e-9)
    Jp = MT.polarization_filter(mu, G, afm, (0, 1, 0))
    assert np.linalg.norm(Jp) == pytest.approx(MT.transmitted_current(mu, G, afm, 2e-9), rel=1e-12)
    afm_iso = _spacer(20e-9, kind="afm", axis=(0, 0, 1))
    assert np.linalg.norm(MT.polarization_filter(mu, G, afm_iso, (0, 1, 0))) == pytest.approx(
        np.linalg.norm(MT.polarization_filter(mu, G, afm_iso, (0, 0, 1))), rel=1e-12)


def test_inplane_threshold_is_the_linear_instability():
    alpha, BK, Bd = 0.01, 1e-3, 0.9
    kw = dict(p=(0, 1, 0), alpha=alpha, BK=BK, easy=(0, 1, 0), Bd=Bd, normal=(0, 0, 1))
    assert MT.linear_threshold(**kw) == pytest.approx(alpha * (BK + Bd / 2), rel=1e-6)
    jc = MT.critical_current_inplane(alpha, 8e5, 6e-9, BK, Bd, 0.5)
    assert MT.spin_torque_field(0.5, jc, 8e5, 6e-9) == pytest.approx(alpha * (BK + Bd / 2), rel=1e-12)


def test_perpendicular_static_threshold():
    """Saddle-node of the fixed point: B_K/2 at B_x = 0 (exact) and Lee et al. (2013) B_K/2 - B_x/sqrt 2 for small
    B_x (the polarity in which B_x assists)."""
    BK, Bx = 0.1, 0.01
    kw = dict(p=(0, 1, 0), BK=BK, easy=(0, 0, 1), Bd=0.0, normal=(0, 0, 1))
    assert MT.static_threshold((0, 0, 1), 0.75 * BK, **kw)[0] == pytest.approx(BK / 2, rel=1e-3)
    lee = BK / 2 - Bx / math.sqrt(2)
    st = min(abs(MT.static_threshold((0, 0, 1), s * 1.5 * lee, Bext=(Bx, 0, 0), **kw)[0]) for s in (1, -1))
    assert st == pytest.approx(lee, rel=1e-2)
    assert MT.critical_current_perpendicular(8e5, 1e-9, BK, Bx, 1.0) == pytest.approx(
        2 * MT.E_CHARGE / MT.HBAR * 8e5 * 1e-9 * lee, rel=1e-12)


@pytest.mark.parametrize("factor, switched", [(0.7, False), (1.4, True)])
def test_inplane_macrospin_switching(factor, switched):
    alpha, BK, Bd = 0.05, 0.01, 0.1
    kw = dict(p=(0, 1, 0), alpha=alpha, BK=BK, easy=(0, 1, 0), Bd=Bd, normal=(0, 0, 1))
    m0 = np.array([0.05, -1.0, 0.0]); m0 /= np.linalg.norm(m0)
    t, m = MT.run_macrospin(m0, factor * alpha * (BK + Bd / 2), 150e-9, **kw)
    assert (m[-1, 1] > 0.9) == switched


@pytest.mark.parametrize("beta", [0.0, 0.1, -0.1, -1.0])
def test_fieldlike_inplane_threshold(beta):
    kw = dict(p=(0, 1, 0), alpha=0.01, BK=0.5e-3, easy=(0, 1, 0), Bd=1.0, normal=(0, 0, 1))
    assert MT.linear_threshold(beta=beta, **kw) == pytest.approx(MT.inplane_threshold(0.01, 0.5e-3, 1.0, beta),
                                                                 rel=1e-6)
    if beta == 0.0:
        assert MT.inplane_threshold(0.01, 0.5e-3, 1.0) == pytest.approx(0.01 * (0.5e-3 + 0.5), rel=1e-12)


def test_fieldlike_torque_and_mixing():
    beta = MT.beta_from_mixing(1.0, 0.1)
    assert beta == pytest.approx(-0.1)
    T = MT.magnon_torque((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), beta=beta)
    assert T["field_like"] == pytest.approx(abs(beta) * T["damping_like"], rel=1e-12)
    assert MT.magnon_torque((0.0, 1.0, 0.0), (1.0, 0.0, 0.0))["field_like"] == 0.0
    BK, Bx = 0.1, 0.01
    kw = dict(p=(0, 1, 0), BK=BK, easy=(0, 0, 1), Bext=(Bx, 0, 0))
    lee = BK / 2 - Bx / math.sqrt(2)
    st0 = abs(MT.static_threshold((0, 0, 1), -2 * lee, **kw)[0])
    st1 = abs(MT.static_threshold((0, 0, 1), -2 * lee, beta=1.0, **kw)[0])
    assert st1 < st0                                        # the field-like torque helps perpendicular switching


def test_film_neel_order_and_thickness_series():
    TN, xi0, T = 523.0, 6e-9, 300.0
    assert MT.neel_temperature_film(1e-3, TN, xi0) == pytest.approx(TN, rel=1e-5)
    dc = xi0 * (1 - T / TN) ** (-0.7)                       # T_N(d_c) = T
    assert MT.neel_temperature_film(dc, TN, xi0) == pytest.approx(T, rel=1e-10)
    assert MT.order_parameter(T, MT.neel_temperature_film(0.9 * dc, TN, xi0)) == 0.0
    sp = MT.film_spacer(1e-3, T, 1e6, 100e-9, TN, xi0, 5e13, 5e13)
    assert sp.sigma_m == pytest.approx(1e6 * (1 - T / TN) ** 0.7, rel=1e-4)
    src = MT.SpinHallSource(1.0, 5.7e4, 2e-9, 8e-9)
    ds = np.linspace(1, 40, 79) * 1e-9
    r = MT.thickness_series(ds, src, T, 1e6, 100e-9, TN, xi0, 5e13, 5e13, 2e-9, j_c=1e10)
    assert np.allclose(r["total"], r["electron"] + r["magnon"])
    assert np.all(r["magnon"][ds < 0.99 * dc] == 0.0)
    i = int(np.argmin(r["total"]))
    assert abs(ds[i] - dc) < 1.5e-9 and r["total"][-1] > r["total"][i]


def test_inhomogeneous_film_reduces_to_homogeneous_and_smooths_the_rise():
    """sigma_d = sigma_TN = 0 is thickness_series; roughness and a T_N spread widen the rise of the torque after the
    ordering thickness (Wang et al. 2019: gradual rise between ~10 and 25 nm NiO)."""
    nm = 1e-9
    src = MT.SpinHallSource(theta=1.0, sigma=5.7e4, lambda_s=2 * nm, thickness=8 * nm)
    args = (src, 300.0, 1e6, 100 * nm, 523.0, 6 * nm, 5e13, 5e13, 2 * nm)
    ds = np.linspace(1, 50, 197) * nm
    hom = MT.thickness_series(ds, *args, j_c=1e10)
    z = MT.inhomogeneous_thickness_series(ds, *args, j_c=1e10)
    for key in ("electron", "magnon", "total"):
        assert np.allclose(z[key], hom[key], rtol=1e-13, atol=0)
    # vectorized transmission = scalar closed form
    for d, smul in ((5 * nm, 1.0), (30 * nm, 0.3), (0.0, 1.0)):
        sp_ = MT.MagnonSpacer(d=d, sigma_m=1e6 * smul, lambda_m=100 * nm, g_1=5e13, g_2=5e13)
        ref = MT.transmitted_current(src.accumulation(1e10), src.conductance(), sp_)
        vec = MT._transmitted_vec(src.accumulation(1e10), src.conductance(), d, 1e6 * smul, 100 * nm, 5e13, 5e13)
        assert float(vec) == pytest.approx(ref, rel=1e-14)
    w0 = MT.rise_width(ds / nm, hom["total"])["width"]
    rough = MT.inhomogeneous_thickness_series(ds, *args, sigma_d=3 * nm, sigma_TN=0.1, j_c=1e10)
    w1 = MT.rise_width(ds / nm, rough["total"])["width"]
    assert w1 > 3 * w0
    assert np.all(np.diff(rough["order"][ds > 20 * nm]) >= -1e-12)        # order grows with thickness
