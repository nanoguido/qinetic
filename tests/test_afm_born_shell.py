"""On-shell quadrature of the four-magnon Born rate of the Neel AFM (engines.afm_born_shell)."""
import numpy as np
import pytest

from qinetic.engines import afm_born_shell as AB
from qinetic.engines import magnon_interactions as MI

S = 0.5
C2 = 2 * np.sqrt(2) * S


def _bose(x):
    return 1.0 / np.expm1(x)


def closed_form_inner(k1, k2, T, c, rho, vc, n_s=20000):
    """Sigma-model value of sum_bands int d^2k3 |M|^2 delta(f) n2 (1 + n3)(1 + n4)(1 - e^{-E1/T}) at fixed k1, k2:
    pi c^3 / (v_c^2 rho^2 E1 E2) int dPhi_2 [s^2/2 + u^2] (1 + n3)(1 + n4) x n2 (1 - e^{-E1/T}), momenta in the units
    E = w / c, dPhi_2 = dtheta* / (8 pi sqrt s) (centre-of-mass angle)."""
    E1, E2 = np.linalg.norm(k1), np.linalg.norm(k2)
    P = k1 + k2
    Pn, Et = np.linalg.norm(P), E1 + E2
    s = Et ** 2 - Pn ** 2
    e = P / Pn
    ep = np.array([-e[1], e[0]])
    ts = 2 * np.pi * (np.arange(n_s) + 0.5) / n_s
    k3 = 0.5 * (Pn + Et * np.cos(ts))[:, None] * e + (0.5 * np.sqrt(s) * np.sin(ts))[:, None] * ep
    E3 = 0.5 * (Et + Pn * np.cos(ts))
    E4 = Et - E3
    u = (E1 - E4) ** 2 - np.sum((k1 - (P - k3)) ** 2, -1)
    X = (1 + _bose(c * E3 / T)) * (1 + _bose(c * E4 / T))
    I = np.sum((0.5 * s ** 2 + u ** 2) * X) * (2 * np.pi / n_s) / (8 * np.pi * np.sqrt(s))
    return np.pi * c ** 3 / (vc ** 2 * rho ** 2 * E1 * E2) * I * _bose(c * E2 / T) * -np.expm1(-c * E1 / T)


def test_shell_integral_is_the_sigma_model_one_at_low_temperature():
    """Away from collinear kinematics the on-shell k3 integral of the lattice (HP vertex, exact Bogoliubov energies)
    equals the O(3) sigma-model one at T = 0.02 J (lattice corrections ~ (T/J)^2)."""
    m = MI.AntiferromagnetQuartic.square(S=S)
    T = 0.02
    sr = AB.ShellRate(m, n_theta=128)
    k1 = 0.4 * T / C2 * np.array([1.0, 0.0])
    for ang, r in ((2.5, 0.5), (1.5, 2.0), (0.8, 0.5)):
        q = r * T / C2 * np.array([np.cos(ang), np.sin(ang)])
        lat = sr.integrand(k1, 0, T, q[None])[0]
        assert abs(lat / closed_form_inner(k1, q, T, C2, S ** 2, 2.0) - 1) < 2e-3


def test_shell_integral_equals_the_triangle_method_off_collinearity():
    """The linear triangle method of AntiferromagnetQuartic.relaxation_rate converges to the on-shell value for a
    pair (k1, k2) far from collinear (one tiny k2 cell)."""
    m = MI.AntiferromagnetQuartic.square(S=S)
    T = 0.3
    k = np.array([0.15, 0.05])
    q = np.array([-0.1, 0.25])
    mine = AB.ShellRate(m, n_theta=96).integrand(k, 0, T, q[None])[0]
    h = 1e-3
    qp = MI.Patch(q - h / 2, np.array([h, 0.0]), np.array([0.0, h]), 1)
    old = m.relaxation_rate(k, 0, T, processes=("2-2",), q_patch=qp, kp_patch=MI.Patch.square((0, 0), 2.5, 400))
    old *= m.bz_area ** 2 / (np.pi * h * h)
    assert abs(mine / old - 1) < 5e-3


def test_parallel_rate_equals_serial_and_model_method():
    m = MI.AntiferromagnetQuartic.square(S=S)
    T = 0.1
    sc, c = AB.sigma_model_scale(m, T)
    assert abs(c - C2) < 1e-14 and abs(sc - T ** 3 / S ** 4) < 1e-14
    k = 0.4 * T / c * np.array([np.cos(0.3), np.sin(0.3)])
    g = AB.polar_q_grid(k, T, c, n_r=2, n_chi=1)
    sr = AB.ShellRate(m, n_theta=16)
    a = sr.rate(k, 0, T, g, workers=1)
    b = sr.rate(k, 0, T, g, workers=2, parts=5)
    assert a > 0 and abs(a / b - 1) < 1e-13
    assert abs(m.shell_rate(k, 0, T, qgrid=g, n_theta=16, workers=1) / a - 1) < 1e-13


@pytest.mark.slow
def test_shell_rate_converges():
    m = MI.AntiferromagnetQuartic.square(S=S)
    T = 0.1
    sc, c = AB.sigma_model_scale(m, T)
    k = 0.4 * T / c * np.array([np.cos(0.3), np.sin(0.3)])
    a = AB.ShellRate(m, n_theta=32).rate(k, 0, T, AB.polar_q_grid(k, T, c, n_r=6, n_chi=4))
    fine = AB.ShellRate(m, n_theta=64).rate(k, 0, T, AB.polar_q_grid(k, T, c, n_r=12, n_chi=8))
    assert abs(a / fine - 1) < 2e-2 and a > 0


def test_cubic_shell_rate_runs():
    m = MI.AntiferromagnetQuartic.cubic(S=S)
    T = 0.1
    sc, c = AB.sigma_model_scale(m, T)
    assert abs(sc - T ** 5 / (c ** 2 * S ** 4)) < 1e-14
    k = 0.4 * T / c * np.array([0.6, 0.7, 0.3]) / np.linalg.norm([0.6, 0.7, 0.3])
    g = AB.spherical_q_grid(k, T, c, n_r=1, n_chi=1, n_psi=1)
    v = AB.ShellRate(m, n_theta=6, n_psi=4).rate(k, 0, T, g, workers=1)
    assert np.isfinite(v) and v > 0



def test_one_to_three_is_kinematically_empty_on_the_square_afm():
    """1 -> 3 / 3 -> 1 need E_1 = E_2 + E_3 + E_4 with k_1 = k_2 + k_3 + k_4: impossible for the convex, subadditive
    bands of the nearest-neighbour square AFM with or without easy-axis gap (the triangle method gives exactly 0 at
    K = -0.1, -0.05, T = 1 on (24, 64) ... (48, 128) grids); the shell finds no shell (min of E_a(w) + E_b(P - w) above
    E_t at every node) and computes no ray."""
    k = np.array([1.3, 0.6])
    for K in (0.0, -0.1):
        m = MI.AntiferromagnetQuartic.square(S=1.0, K=K)
        sr = AB.ShellRate(m, n_theta=16)
        r = sr.rate(k, 0, 1.0, AB.bz_q_grid(m, 4), processes=("1-3", "3-1"), by_process=True, workers=1)
        assert r == {"1-3": 0.0, "3-1": 0.0} and sr.nonstar == 0
        assert m.relaxation_rate(k, 0, 1.0, processes=("1-3", "3-1"), method="shell",
                                 qgrid=AB.bz_q_grid(m, 4), workers=1) == 0.0


def test_off_centre_shell_equals_the_triangle_method():
    """Honeycomb AFM with Kane-Mele DMI and easy axis: E_alpha(w) != E_alpha(-w), the shell of an alpha + beta final
    pair is centred at the minimum of E_a(w) + E_b(P - w), not at P/2.  One off-collinear pair (k1, k2): on-shell value
    = triangle method on a fine k3 patch."""
    m = MI.AntiferromagnetQuartic.honeycomb(S=1.0, D2=0.3, K=-0.1)
    sr = AB.ShellRate(m, n_theta=96)
    assert not sr._symmetric(0, 1)
    T = 0.5
    k = np.array([0.15, 0.05])
    q = np.array([-0.1, 0.25])
    mine = sr.integrand(k, 0, T, q[None])[0]
    assert sr.nonstar == 0 and mine > 0
    h = 1e-3
    qp = MI.Patch(q - h / 2, np.array([h, 0.0]), np.array([0.0, h]), 1)
    old = m.relaxation_rate(k, 0, T, processes=("2-2",), q_patch=qp, kp_patch=MI.Patch.square((0, 0), 2.0, 400))
    old *= m.bz_area ** 2 / (np.pi * h * h)
    assert abs(mine / old - 1) < 5e-3


def test_whole_zone_shells_are_flagged():
    """Over the whole zone the 2-2 shells of high-energy pairs wrap the zone (not star-shaped about the centre): the
    rate warns instead of returning silently."""
    m = MI.AntiferromagnetQuartic.square(S=1.0, K=-0.1)
    with pytest.warns(RuntimeWarning, match="star-shape"):
        AB.ShellRate(m, n_theta=16).rate(np.array([1.3, 0.6]), 0, 1.0, AB.bz_q_grid(m, 6), workers=1)


def test_component_search_merges_one_component():
    """components='all' with the grid connectivity: the extra Newton starts land in the one low-temperature shell (or
    in no region) and the rate is that of the single shell ('auto'), also for a shell smaller than the grid cell."""
    m = MI.AntiferromagnetQuartic.square(S=S)
    T = 0.1
    sc, c = AB.sigma_model_scale(m, T)
    k = 0.4 * T / c * np.array([np.cos(0.3), np.sin(0.3)])
    g = AB.polar_q_grid(k, T, c, n_r=2, n_chi=1)
    a = AB.ShellRate(m, n_theta=32).rate(k, 0, T, g, workers=1)
    sr = AB.ShellRate(m, n_theta=32, components="all", grid=48)
    b = sr.rate(k, 0, T, g, workers=1)
    assert a > 0 and abs(b / a - 1) < 5e-3, (a, b)


def test_component_labels_periodic_flood_fill():
    """_component_labels: a region crossing the cell boundary is one component (faces identified); a candidate
    outside the region gets a label of its own."""
    m = MI.AntiferromagnetQuartic.honeycomb(S=1.0, D2=0.3, K=-0.1)
    sr = AB.ShellRate(m, grid=64)
    P = np.zeros((1, 2))
    Et = np.array([2 * m.energies(np.zeros(2))[0] + 0.3])        # small region about w = 0 (= the cell corners)
    near = 0.02 * m.b[0][None]
    image = (m.b[0] + m.b[1])[None] - near                       # the same region seen across the corner
    far = 0.5 * (m.b[0] + m.b[1])[None]
    labs, grids = sr._component_labels(P, Et, 0, 1, [near, image, far])
    assert labs[0][0] > 0 and labs[0][0] == labs[1][0] and labs[2][0] != labs[0][0]


@pytest.mark.slow
def test_one_to_three_multi_component_shell_equals_the_triangle_method():
    """Honeycomb AFM with Kane-Mele DMI and easy axis: 1 -> 3 decay of a high-energy magnon, whose shells have several
    curved (not star-shaped) components.  Grid connectivity and all crossings per ray: within 1% of the triangle
    method (0.3310 converged: 0.33117 at 24/64, 0.33100 at 36/128); the earlier segment test gave +7%."""
    m = MI.AntiferromagnetQuartic.honeycomb(S=1.0, D2=0.3, K=-0.1)
    k, T = np.array([-1.1588, 2.1235]), 1.0
    tri = m.relaxation_rate(k, 0, T, processes=("1-3",), n_q=24, n_kp=64, by_process=True)["1-3"]
    sr = AB.ShellRate(m, n_theta=96, components="all")
    shell = sr.rate(k, 0, T, AB.bz_q_grid(m, 24), processes=("1-3",), by_process=True)["1-3"]
    assert sr.nonstar == 0
    assert tri > 0 and abs(shell / tri - 1) < 1e-2, (shell, tri)
