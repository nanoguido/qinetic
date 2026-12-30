"""Two-flexural-phonon scattering of Dirac electrons (engines.flexural_two_phonon): normalization against the
one-phonon high-T resistivity of Hwang and Das Sarma, the leading logarithm and its D^2 = g^2/2 + g2^2 structure
(Castro et al., PRL 105, 266601 (2010)), the T^2 law of a free membrane, T^4 -> T^2 under tension, and the Herring
drag thermopower."""
import numpy as np

from qinetic.engines import flexural_two_phonon as F2

KW = dict(n_q1=140, n_chi=256, n_t=40)


def test_one_phonon_normalization_hwang_das_sarma():
    """Same quasi-elastic measure with one LA phonon: rho -> pi D^2 T / (4 rho c^2 v_F^2) at T >> T_BG (g_s = 4)."""
    D, rho, c, vF, kF = 1.0, 1.0, 0.01, 1.0, 1.0
    T = 50 * 2 * c * kF
    r = F2.one_phonon_dirac_resistivity(T, D, rho, c, vF, kF)
    assert np.isclose(r, np.pi * D ** 2 * T / (4 * rho * c ** 2 * vF ** 2), rtol=1e-3)


def membrane(g, g2, q_c, kF=0.05, **kw):
    return F2.FlexuralTwoPhonon(kappa=1.0, density=1.0, v_F=500.0, k_F=kF, g=g, g2=g2, q_c=q_c, **kw)


def test_leading_log_and_coupling_structure():
    """q_c << 2 k_F << q_T: d rho / d ln(1/q_c) = D^2 T^2 / (2 g_s kappa^2 v_F^2 k_F^2), D^2 = g^2/2 + g2^2
    (scalar part with the chirality factor, gauge part without)."""
    T, kF = 1.0, 0.05
    for g, g2 in ((1.0, 0.0), (0.0, 1.0)):
        r1 = membrane(g, g2, 1e-3 * kF).resistivity(T, **KW)
        r2 = membrane(g, g2, 1e-4 * kF).resistivity(T, **KW)
        D2 = g ** 2 / 2 + g2 ** 2
        slope = (r2 - r1) / np.log(10.0)
        ref = F2.flexural_high_T_resistivity(T, D2, 1.0, 500.0, kF, np.e ** -1 * 2 * kF)   # = coefficient of ln
        assert np.isclose(slope, ref, rtol=3e-2), (g, g2, slope / ref)


def test_free_membrane_t_squared_and_density():
    """No tension: rho ~ T^2 (q_T >> k_F) and, at fixed q_c / k_F, rho ~ 1/k_F^2 ~ 1/n (mobility independent of n:
    1/mu = gamma T^2, Castro et al.)."""
    g, g2 = 0.4, 1.0
    r = {T: membrane(g, g2, 1e-2 * 0.05).resistivity(T, **KW) for T in (0.5, 1.0)}
    assert abs(np.log(r[1.0] / r[0.5]) / np.log(2) - 2) < 0.05
    ga = membrane(g, g2, 1e-2 * 0.05).gamma(1.0, **KW)
    gb = membrane(g, g2, 1e-2 * 0.1, kF=0.1).gamma(1.0, **KW)
    assert np.isclose(ga, gb, rtol=0.05)


def test_tension_t4_at_low_t():
    """Built-in strain (omega ~ c q at q < q* = c / alpha): rho ~ T^4 for 2 k_F << T / c << q*, crossing over to the
    free-membrane T^2 above (Castro et al. Fig. 2b); and strain lowers the resistivity."""
    kF = 0.005
    m = membrane(0.4, 1.0, 1e-4 * kF, kF=kF, tension=1.0, v_L=1.0)          # c = 1, q* = 1
    r = {T: m.resistivity(T, **KW) for T in (0.04, 0.08)}
    slope = np.log(r[0.08] / r[0.04]) / np.log(2)
    assert 3.6 < slope < 4.4, slope
    free = membrane(0.4, 1.0, 1e-4 * kF, kF=kF).resistivity(0.08, **KW)
    assert r[0.08] < 0.2 * free


def test_drag_thermopower_linear_in_tau_and_positive():
    m = membrane(0.4, 1.0, 1e-2 * 0.05)
    s1 = m.drag_thermopower(1.0, 10.0, **KW)
    s2 = m.drag_thermopower(1.0, 20.0, **KW)
    assert s1 > 0 and np.isclose(s2, 2 * s1, rtol=1e-12)


def test_castro_eq5_equals_process_a_and_b_doubles_it():
    """Castro et al. 2010, Eq. (5) (absorb one ZA, emit the other) is our process (a); process (b) (absorb or emit
    both; Mariani-von Oppen 2010, Eq. (26)) gives the same at T >> T_BG; Eq. (5) has the leading log
    D^2 T^2 ln(2 k_F / q_c) / (16 pi kappa^2 v_F k_F) and is exactly ~ T^2 (no ln T)."""
    kF, T = 0.05, 1.0
    for g, g2 in ((1.0, 0.0), (0.0, 1.0)):
        m = membrane(g, g2, 1e-3 * kF)
        ra = m.scattering_rate(T, types=("a",), **KW)
        rb = m.scattering_rate(T, types=("b",), **KW)
        r5 = m.castro_eq5_rate(T)
        assert np.isclose(ra, r5, rtol=3e-3), (g, g2, ra / r5)
        assert np.isclose(rb, ra, rtol=3e-3), (g, g2, rb / ra)
        assert np.isclose(m.castro_eq5_rate(2 * T) / r5, 4.0, rtol=3e-3)
        e = {qc: membrane(g, g2, qc * kF).castro_eq5_rate(T) for qc in (1e-3, 1e-4)}
        D2 = g ** 2 / 2 + g2 ** 2
        slope = (e[1e-4] - e[1e-3]) / np.log(10.0)
        assert np.isclose(slope, D2 * T ** 2 / (16 * np.pi * 500.0 * kF), rtol=3e-2), (g, g2)
