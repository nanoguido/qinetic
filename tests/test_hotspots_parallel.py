"""Parallel paths of the vectorized hotspots (realspace.torus_profile, transport.transmission, bec self-trapping
bisection, viscosity.MagnonGalerkin): workers = 4 equals workers = 1 to rounding (pmap returns ordered results; the
reductions add the same terms in the same order, so most are bitwise equal)."""
import numpy as np

from conftest import afm_model
from qinetic import realspace as RS
from qinetic.analysis import bec as B
from qinetic.engines import viscosity as V
from qinetic.geometries import transport as TR
from qinetic.inputs import config as C


def test_torus_profile_parallel(afm_cfg):
    m = afm_model(afm_cfg)
    a = RS.torus_profile(m, 12, 1.0, 1.0, Nkx=16, workers=1)
    b = RS.torus_profile(m, 12, 1.0, 1.0, Nkx=16, workers=4)
    for x, y in zip(a, b):
        np.testing.assert_allclose(y, x, rtol=1e-12, atol=1e-14 * float(np.max(np.abs(x))))


def test_transmission_parallel_and_scalar():
    chain = C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "bose"},
                                 "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]]},
                                 "onsite": [{"site": 0, "eps": 2.0}], "hopping": [{"bonds": [[0, 0, 1, 0, -1.0]]}]})
    E = np.linspace(0.05, 4.5, 301)
    a = TR.transmission(chain, 3, E, workers=1)["T"]
    b = TR.transmission(chain, 3, E, workers=4)["T"]
    assert np.array_equal(a, b)
    # the stacked decimation equals the energy-by-energy surface Green function
    H00, H01 = np.array([[2.0]]), np.array([[-1.0]])
    z = E[::30] + 1e-8j
    g = TR.surface_green(z, H00, H01)
    for i, zi in enumerate(z):
        np.testing.assert_allclose(g[i], TR.surface_green(complex(zi), H00, H01), rtol=1e-12, atol=1e-14)


def test_self_trapping_bisection_parallel():
    # speculative parallel bisection: the same midpoints as the serial one (the threshold itself: test_bec)
    a = B.self_trapping_threshold(0.6, 0.0, t_max=60.0, iters=8, workers=1)
    b = B.self_trapping_threshold(0.6, 0.0, t_max=60.0, iters=8, workers=4)
    assert a == b


def test_galerkin_parallel():
    a = V.MagnonGalerkin(0.3, n_radial=16, n_angle=24, workers=1)
    b = V.MagnonGalerkin(0.3, n_radial=16, n_angle=24, workers=4)
    for k in ("A0", "A1", "A2"):
        np.testing.assert_allclose(getattr(b, k), getattr(a, k), rtol=1e-12, atol=0.0)
