"""Matter Majoranas of Kitaev's honeycomb model (models.kitaev_honeycomb): Bloch Hamiltonian, gap at K, Majorana
weight and the half-quantized thermal Hall plateau (tutorial 61)."""
import numpy as np

from qinetic.engines import responses as RS
from qinetic.engines.kinetic import QKTGrid
from qinetic.models import kitaev_honeycomb as KH


def test_bloch_hamiltonian_and_weight():
    m = KH.kitaev_majorana_model((1.0, 0.8, 1.2), 0.07)
    k = np.random.default_rng(0).uniform(-3, 3, (20, 2))
    assert np.allclose(m.H(k), KH.bloch_hamiltonian(k, (1.0, 0.8, 1.2), 0.07), atol=1e-13)
    assert m.species.nambu == 0.5 and m.species.statistics == "fermi"


def test_gap_at_K_and_particle_hole():
    for kap in (0.01, 0.1):
        e = np.linalg.eigvalsh(KH.kitaev_majorana_model(1.0, kap).H(KH.K_POINT[None]))[0]
        assert np.allclose(e, [-KH.majorana_gap(kap), KH.majorana_gap(kap)], rtol=1e-12)
    # Majorana particle-hole symmetry h(-k) = -h(k)^*
    k = np.array([[0.3, -1.1]])
    h = KH.bloch_hamiltonian(k, 1.0, 0.1)
    assert np.allclose(KH.bloch_hamiltonian(-k, 1.0, 0.1), -np.conj(h))


def test_half_quantized_plateau():
    g = QKTGrid(KH.kitaev_majorana_model(1.0, 0.1), N=48)
    T = 0.01
    kxy = RS.linear(g, T, "heat", "gradient")["hall"] / (g.cell_area * T)
    assert abs(abs(kxy) / (np.pi / 6) - 0.5) < 5e-3
    assert abs(KH.plateau(1) - np.pi / 12) < 1e-15
    assert np.isclose(float(KH.kappa_xy_si(np.pi / 12)), 8.27e-4, rtol=2e-3)
