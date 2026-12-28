"""Mode-resolved transport times in the bulk magnon coefficients (experiments.nonlocal_pt.bulk_from_engine with an
array or callable tau) and the energy-resolved rates of experiments.spin_seebeck (rate_of_energy, tau_of_energy)."""
import numpy as np
import pytest

from qinetic.engines.kinetic import QKTGrid
from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS
from qinetic.models.lattice import Lattice
from qinetic.models.quadratic import build_quadratic

MEV = 1.602176634e-22
UNITS = dict(energy_unit=MEV, length_unit=1.2376e-9, layer_spacing=1.2376e-9)


def _grid(N=40):
    lat = Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((1, 2)))
    JS = 3.447
    fm = build_quadratic(lat, onsite=[(0, 4 * JS + 0.0862)], hoppings=[(0, 0, 1, 0, -JS), (0, 0, 0, 1, -JS)],
                         charges={"spin": [-1]}, statistics="bose")
    return QKTGrid(fm, N=N, shift=0.5)


def test_constant_array_and_callable_tau_equal_scalar():
    g = _grid()
    a = NL.bulk_from_engine(g, 100.0, 1e-13, alpha_G=1e-3, **UNITS)
    b = NL.bulk_from_engine(g, 100.0, np.full(g.L.shape, 1e-13), alpha_G=1e-3, **UNITS)
    c = NL.bulk_from_engine(g, 100.0, lambda k, E: np.full(E.shape, 1e-13), alpha_G=1e-3, **UNITS)
    for x in (b, c):
        for f in ("sigma_m", "L", "kappa_m", "lambda_m", "tau"):
            assert getattr(x, f) == pytest.approx(getattr(a, f), rel=1e-10)


def test_energy_dependent_tau_is_the_boltzmann_sum():
    g = _grid()
    T = 150.0
    tau = lambda k, E: 1e-13 / (1.0 + E / 5.0)
    b = NL.bulk_from_engine(g, T, tau, **UNITS)
    from scipy.constants import k as K_B
    bb = NL.band_boltzmann(g, K_B * T / MEV)
    tg = tau(g.k, np.abs(g.L))
    v = np.real(np.diagonal(g.to_qp(g.V[0]), axis1=-2, axis2=-1))
    weighted = float(np.sum(v ** 2 * bb["mdn"] * tg) / np.sum(v ** 2 * bb["mdn"]))
    assert b.tau == pytest.approx(weighted, rel=1e-6)                 # conductivity-weighted mean tau


def test_rate_of_energy_and_matthiessen_tau():
    E = np.linspace(0.1, 10.0, 500)
    f1 = SS.rate_of_energy(E, 0.5 + 0 * E)
    f2 = SS.rate_of_energy(E, 0.1 * E, n_bins=60)
    assert np.allclose(f1(np.array([0.01, 3.0, 20.0])), 0.5)
    assert f2(5.0) == pytest.approx(0.5, rel=0.02)
    tau = SS.tau_of_energy([f1, f2], MEV)
    from scipy.constants import hbar
    assert tau(None, np.array(5.0)) == pytest.approx(hbar / (MEV * (0.5 + f2(5.0))), rel=1e-12)
