"""Green's-function (Keldysh) linear response, engines/keldysh.py: analytic energy integrals, the Bastin = Streda I +
Streda II identity, the clean (Berry curvature) and insulating (Chern) limits, the contour form of the Fermi sea,
the ju_WIP kernel, the Born self-energy and the ladder vertex against Sinitsyn et al., PRB 75, 045315 (2007)."""
import os

import numpy as np
import pytest
from scipy.integrate import quad

from qinetic import config as C
from qinetic.engines import keldysh as KE
from qinetic.engines import impurity as IM
from qinetic.engines import responses as RS
from qinetic.engines.kinetic import QKTGrid

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HALDANE = os.path.join(ROOT, "tutorials", "18_electrons_haldane", "input.toml")
AREA = 3 * np.sqrt(3) / 2


@pytest.fixture(scope="module")
def haldane():
    return C.model_from_config(C.load(HALDANE))


@pytest.fixture(scope="module")
def ks(haldane):
    return KE.KSpace.from_model(haldane, N=36, shift=0.37)


def _quad_J(a, b, mu):
    f = lambda e: 1.0 / ((e - a) ** 2 * (e - b))                       # noqa: E731
    lo = -np.inf
    re = quad(lambda e: f(e).real, lo, mu, limit=400, epsabs=1e-13, epsrel=1e-11)[0]
    im = quad(lambda e: f(e).imag, lo, mu, limit=400, epsabs=1e-13, epsrel=1e-11)[0]
    return re + 1j * im


@pytest.mark.parametrize("a,b,mu", [(0.3 - 0.1j, -0.5 - 0.2j, 0.1), (0.3 - 0.1j, 0.7 + 0.05j, 1.2),
                                    (-0.4 + 0.3j, -0.4 - 0.3j, -0.9), (0.2 - 0.05j, 0.2 - 0.05j + 1e-5, 0.6),
                                    (1.0 - 0.02j, 1.0 - 0.02j, -0.3), (0.5 + 0.2j, 0.9 + 0.1j, 0.7)])
def test_energy_integral_against_quadrature(a, b, mu):
    assert np.isclose(KE.energy_integral(a, b, mu), _quad_J(a, b, mu), rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("mu", [0.0, -1.2])                           # insulator (gap), metal (lower band)
def test_bastin_equals_streda_sum(ks, mu):
    r = KE.kubo_bastin(ks, mu, [0.02, 0.1, 0.4])
    assert np.allclose(r["bastin"], r["surface"] + r["sea"], rtol=1e-9, atol=1e-12)
    assert r["imag"] < 1e-10
    assert np.all(KE.component(r, "bastin", 0, 0) > 0)
    if mu == 0.0:       # insulator: no Fermi surface, no symmetric (Drude-like) off-diagonal part from the grid
        assert np.allclose(KE.component(r, "bastin", 0, 1), -KE.component(r, "bastin", 1, 0), atol=1e-6)


def test_clean_limit_is_the_package_berry_curvature(haldane, ks):
    """Gamma -> 0: Bastin -> -int f Omega, the package's intrinsic sigma_xy (responses.linear, T -> 0), in a metal."""
    mu = -1.2
    r = KE.kubo_bastin(ks, mu, [1e-3, 2e-3])
    intr = float(KE.hall(r, "intrinsic")[0])
    h = KE.hall(r)[0]
    assert np.isclose(h[0], intr, rtol=2e-2)
    assert abs(h[0] - intr) < abs(h[1] - intr)                          # converges as Gamma -> 0
    # the package's intrinsic Hall conductivity (rho^(1) of the kinetic theory) on the same k points, at a temperature
    # that smooths the Fermi line.  The kinetic theory differentiates N0(k) on the grid (4th-order finite
    # differences), the Kubo formula uses exact velocity matrix elements: the difference falls as N^-4.
    m = C.model_from_config({**C.load(HALDANE), "model": {**C.load(HALDANE)["model"], "mu": mu}})
    T = 0.05
    devs = []
    for N in (36, 72):
        g = QKTGrid(m, N=N, shift=0.37)
        ref = RS.linear(g, T, "charge", "electric")["hall"] / g.cell_area
        ours = float(KE.hall(KE.intrinsic(KE.KSpace.from_model(haldane, N=N, shift=0.37), mu, T=T), "intrinsic")[0])
        devs.append(abs(ours / ref - 1))
    assert devs[0] < 2e-3 and devs[1] < 2e-4, devs
    assert 10 < devs[0] / devs[1] < 25, devs                              # 2^4 = 16


def test_insulator_sea_is_chern_and_surface_vanishes(ks):
    r = KE.kubo_bastin(ks, 0.0, [1e-3, 1e-2, 2e-2])
    sea, surf = KE.hall(r, "sea")[0], KE.hall(r, "surface")[0]
    assert np.isclose(float(KE.hall(r, "intrinsic")[0]) * 2 * np.pi, 1.0, atol=2e-3)   # sigma_xy = -C e^2/h, C = -1
    assert np.isclose(sea[0] * 2 * np.pi, 1.0, atol=5e-3)
    # the Fermi-surface term of an insulator is a broadening correction, linear in Gamma (the tails of the spectral
    # functions at mu), and the total stays quantized up to O(Gamma^2)
    assert np.isclose(surf[1] / surf[0], 10.0, rtol=0.05) and np.isclose(surf[2] / surf[1], 2.0, rtol=0.05)
    dev = np.abs(sea + surf - 1 / (2 * np.pi))
    assert dev[0] < 1e-6 and dev[0] < dev[1] < dev[2]


def test_finite_temperature_smearing(ks):
    """sigma(T) = int dmu' (-f'(mu' - mu)) sigma(0, mu'): the Gauss-Legendre rule in tanh((mu' - mu)/2T)."""
    T, n_T = 0.02, 12
    rT = KE.kubo_bastin(ks, -1.2, [0.05], T=T, n_T=n_T)
    x, wx = np.polynomial.legendre.leggauss(n_T)
    r0 = KE.kubo_bastin(ks, -1.2 + 2 * T * np.arctanh(x), [0.05])
    assert np.allclose(rT["bastin"][0], np.tensordot(0.5 * wx, r0["bastin"], axes=(0, 0)), rtol=1e-12, atol=1e-14)
    # the Fermi-Dirac weights integrate to one and the result moves smoothly with T
    assert np.isclose(np.sum(0.5 * wx), 1.0)
    rt = KE.kubo_bastin(ks, -1.2, [0.05], T=1e-3, n_T=16)
    rz = KE.kubo_bastin(ks, -1.2, [0.05])
    assert np.isclose(KE.hall(rt)[0, 0], KE.hall(rz)[0, 0], rtol=1e-2)
    assert np.allclose(KE.component(rt, "bastin", 0, 0), KE.component(rz, "bastin", 0, 0), rtol=1e-3)


def test_workers_do_not_change_the_result(ks):
    a = KE.kubo_bastin(ks, [-1.2, 0.0], [0.05, 0.2], workers=1, chunk=200)
    b = KE.kubo_bastin(ks, [-1.2, 0.0], [0.05, 0.2], workers=4, chunk=200)
    for key in ("bastin", "surface", "sea", "intrinsic"):
        assert np.array_equal(a[key], b[key])


def test_sea_contour_matches_analytic_integrals(ks):
    for mu in (0.0, -1.2):
        r = KE.kubo_bastin(ks, mu, [0.1], pairs=KE.HALL)
        c = KE.streda_sea_contour(ks, mu, gamma=0.1, n_y=64, y_scale=1.0)
        assert np.isclose(KE.hall_of(c, "sea"), KE.hall(r, "sea")[0, 0], rtol=1e-6, atol=1e-9)


def test_matrix_surface_term_with_constant_broadening(ks):
    r = KE.kubo_bastin(ks, -1.2, [0.07])
    s = KE.streda_surface(ks, -1.2, -0.07j, vertex="bare")
    assert np.allclose(s["surface"], r["surface"][0, 0], rtol=1e-9, atol=1e-12)


def test_ju_wip_kernel_is_pi_times_bastin_hall(ks):
    w, E, v = ks.eigen((0, 5))
    for mu in (0.0, -1.2):
        for gam in (0.01, 0.3):
            ours = KE._bastin_chunk(np.ones(1), E[:1], v[:1], [mu], [gam], KE.HALL)["bastin"][0, 0]
            ju = KE.ju_wip_bastin_hall(E[0], v[0], mu, gam)
            assert np.isclose(ju, np.pi * 0.5 * (ours[0] - ours[1]).real, rtol=1e-8, atol=1e-12)


# ---------------------------------------------------------------- Born disorder, massive Dirac (Sinitsyn et al.)
DELTA, MU = 0.3, 0.7


def _dirac_ks(nV2, n_r=120, n_phi=8, k_max=12.0):
    H, dH = IM.dirac_hamiltonian(1.0, DELTA)
    kF = np.sqrt(MU ** 2 - DELTA ** 2)
    width = nV2 * MU / 4 * MU / kF                                     # Gamma / v_F
    k, w = KE.lorentzian_polar_grid(kF, width, n_r, n_phi, k_max=k_max)
    return KE.KSpace.continuum(H, dH, k, w)


def test_dirac_born_self_energy_numeric_vs_closed_form():
    H, dH = IM.dirac_hamiltonian(1.0, DELTA)
    kF = np.sqrt(MU ** 2 - DELTA ** 2)
    k, w = KE.polar_grid(kF - 0.3, kF + 0.3, 600, 8)
    ks = KE.KSpace.continuum(H, dH, k, w)
    ch = IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(0.05))
    S = KE.BornDisorder(ks, [ch]).self_energy(MU, "onshell", width=0.01)
    assert np.allclose(S, KE.dirac_born_self_energy(MU, DELTA, 1.0, 0.05), rtol=2e-3, atol=1e-6)


def test_dirac_ladder_reproduces_sinitsyn_kubo_streda():
    """Non-crossing Kubo-Streda (Born self-energy + ladder) = sigma^int + sj + adist + sk^(4a) (Eq. (68))."""
    hs = []
    for nV2 in (0.004, 0.002):
        ks = _dirac_ks(nV2)
        ch = IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(nV2))
        S = KE.dirac_born_self_energy(MU, DELTA, 1.0, nV2)
        s = KE.streda_surface(ks, MU, S, pairs=KE.PAIRS_2D, disorder=KE.BornDisorder(ks, [ch]))
        hs.append(KE.hall_of(s, "surface"))
    cf = IM.dirac_closed_forms(MU, DELTA, 1.0, nV2)
    tot = float(cf["int"] + cf["sj"] + cf["adist"] + cf["sk4"])
    assert np.isclose(hs[1], tot, rtol=5e-3), (hs, tot)
    assert np.isclose(2 * hs[1] - hs[0], tot, rtol=5e-4), (hs, tot)        # linear in n V0^2: Richardson
    # longitudinal: the ladder turns 1/tau into the transport time (Drude with tau_tr)
    sxx = 0.5 * (s["surface"][0] + s["surface"][3])
    assert np.isclose(sxx, float(cf["sigma_xx"]), rtol=1.5e-2)
    # without the vertex correction the Hall conductivity is different (no side jump, no skew)
    assert abs(KE.hall_of(s, "bare") - tot) > 0.2 * abs(tot)


def test_born_channels_with_offsets_are_refused():
    H, dH = IM.dirac_hamiltonian(1.0, DELTA)
    ks = KE.KSpace.continuum(H, dH, np.zeros((1, 2)), [1.0])
    ch = IM.ImpurityChannel(np.eye(2), 1.0, 0.1, offsets=[[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(NotImplementedError):
        KE.BornDisorder(ks, [ch])
