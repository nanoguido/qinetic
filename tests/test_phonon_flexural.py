"""Flexural (out-of-plane) phonons in the three-phonon scattering (engines.phonon_scattering): quadratic ZA branch
of the bending force constants, the reflection selection rule of Lindsay, Broido and Mingo, PRB 82, 115427 (2010)
(no process with an odd number of flexural phonons) and the membrane vertex."""
import numpy as np
import pytest

from qinetic.engines import phonon_scattering as PS
from qinetic.models.lattice import Lattice
from qinetic.models.phonons import build_phonons, spring_block

KAPPA, KL, KT = 0.3, 2.0, 1.0


def _model(directions="xyz"):
    lat = Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((1, 2)))
    blocks = [(i, j, a, b, spring_block(d, kL=KL)) for (i, j, a, b, d) in lat.shell(1)] + \
             [(i, j, a, b, spring_block(d, kL=KT)) for (i, j, a, b, d) in lat.shell(2)]
    if "z" in directions:
        blocks += PS.flexural_blocks(lat, KAPPA)
    return lat, PS.Dynamics(build_phonons(lat, [1.0], blocks, directions=directions))


def _branches(dyn, k):
    om, e, _ = dyn.modes(np.atleast_2d(k))
    zw = np.abs(e[0, 2, :]) ** 2                                   # weight on z (directions 'xyz')
    za = int(np.argmax(zw))
    inplane = [s for s in range(3) if s != za]
    return om[0], za, inplane, zw


def test_za_dispersion_is_quadratic_and_exact():
    lat, dyn = _model()
    rng = np.random.default_rng(0)
    for k in rng.uniform(-np.pi, np.pi, (20, 2)):
        om, za, _, zw = _branches(dyn, k)
        assert zw[za] == pytest.approx(1.0, abs=1e-12)            # pure flexural mode
        assert om[za] ** 2 == pytest.approx(KAPPA * (4 - 2 * np.cos(k[0]) - 2 * np.cos(k[1])) ** 2, rel=1e-10)
    # k = 0.01: omega^2 ~ kappa k^4 = 3e-9 is far above the round-off of the dynamical matrix (~1e-15); the lattice
    # correction to omega / k^2 is k^2 / 12 ~ 1e-5
    om, za, _, _ = _branches(dyn, [1e-2, 0.0])
    assert om[za] / 1e-4 == pytest.approx(np.sqrt(KAPPA), rel=1e-4)


def test_reflection_selection_rule():
    lat, dyn = _model()
    bonds = PS.cubic_bonds(lat, {1: 5.0, 2: 2.0})
    flex = PS.membrane_bonds(lat, {1: KL, 2: KT})
    k1, k2 = np.array([0.7, 0.3]), np.array([-0.4, 0.9])
    k3 = -(k1 + k2)
    _, z1, p1, _ = _branches(dyn, k1)
    _, z2, p2, _ = _branches(dyn, k2)
    _, z3, p3, _ = _branches(dyn, k3)
    V = lambda s: PS.cubic_vertex(dyn, bonds, (k1, k2, k3), s, flexural=flex)
    scale = abs(V((p1[0], p2[0], p3[0])))
    assert scale > 0
    for s in ((z1, p2[0], p3[1]), (p1[1], z2, p3[0]), (z1, z2, z3)):           # odd number of flexural modes
        assert abs(V(s)) < 1e-12 * scale
    assert abs(V((z1, z2, p3[0]))) > 1e-3 * scale                               # two flexural: allowed
    assert abs(PS.cubic_vertex(dyn, bonds, (k1, k2, k3), (z1, z2, p3[0]))) < 1e-12 * scale   # needs the membrane term


def test_membrane_vertex_symmetric_and_coefficient():
    lat, dyn = _model()
    flex = PS.membrane_bonds(lat, {1: KL})
    assert all(b[4] == pytest.approx(KL / 2) for b in flex)                   # g = k_L / 2r, r = 1
    k1, k2 = np.array([0.5, -0.2]), np.array([0.1, 0.8])
    k3 = -(k1 + k2)
    _, z1, p1, _ = _branches(dyn, k1)
    _, z2, p2, _ = _branches(dyn, k2)
    _, z3, p3, _ = _branches(dyn, k3)
    V = lambda ks, s: PS.cubic_vertex(dyn, [], ks, s, flexural=flex)
    a = V((k1, k2, k3), (z1, z2, p3[0]))
    b = V((k3, k1, k2), (p3[0], z1, z2))
    assert a == pytest.approx(b, rel=1e-10)


def test_z_only_model_has_no_three_phonon_processes():
    lat, dyn = _model("z")
    st = PS.grid_states(dyn, 9, sigma=0.3)
    tr = PS.ThreePhononTriples(st, dyn, PS.cubic_bonds(lat, {1: 5.0}))
    assert np.all(tr.A == 0) and np.all(tr.rates(1.0) == 0)       # energy-allowed triples, all with zero vertex


def test_flexural_rates_finite_and_detailed_balance():
    lat, dyn = _model()
    st = PS.grid_states(dyn, 11, sigma=0.3)
    bonds = PS.cubic_bonds(lat, {1: 5.0})
    za = np.abs(st.u[:, 2]) ** 2 > 0.5
    T = 1.0
    r0 = PS.ThreePhononTriples(st, dyn, bonds).rates(T)
    trf = PS.ThreePhononTriples(st, dyn, bonds, flexural=PS.membrane_bonds(lat, {1: KL}))
    r1 = trf.rates(T)
    assert np.all(r0[za] == 0)                                    # stretching alone never scatters ZA phonons
    assert np.mean(r1[za] > 0) > 0.5
    Om = trf.matrix(T, symmetric=True)
    assert np.abs(Om - Om.T).max() < 1e-10 * np.abs(Om).max()
    assert np.linalg.eigvalsh(0.5 * (Om + Om.T)).min() > -1e-10 * np.abs(Om).max()
