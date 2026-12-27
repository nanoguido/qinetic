"""Mechanical phonon angular momentum J = sum u x du/dt (mass-weighted u; Zhang and Niu, PRL 112, 085503 (2014),
Eq. (1)) with the Raman term in the gauge form H = (pi - A q)^2 / 2 + q D q / 2, A = h J.  For an isotropic site
(D = W^2 on x, y) the two circular modes w = sqrt(W^2 + h^2) +- h carry, per quantum,
    canonical  l = q x pi    = +-1,
    mechanical l = q x qdot  = +-1 + h / sqrt(W^2 + h^2)          (qdot = pi - A q;  <q^2> = 1 / sqrt(W^2 + h^2)),
from the energy w = (qdot^2 + W^2 q^2) / 2 of a circular orbit of radius r: r^2 = 2 w / (w^2 + W^2)."""
import numpy as np
import pytest

from qinetic import QKTGrid
from qinetic import analysis as AN
from qinetic.inputs import config as C


def _raman_square(h, N=12, raman_sites=None):
    cfg = {"model": {"hamiltonian": "phonons"}, "lattice": {"type": "square"},
           "phonons": {"masses": [1.0], "directions": "xy", "raman": h},
           "force": [{"shell": 1, "longitudinal": 1.0, "transverse": 1.0}]}
    return QKTGrid(C.model_from_config(cfg), N=N, shift=0.37)


def test_mechanical_angular_momentum_closed_form():
    h, T = 0.3, 0.5
    g0, g = _raman_square(0.0), _raman_square(h)
    W = g0.L[..., 0]
    s0 = np.sqrt(W ** 2 + h ** 2)
    wp, wm = s0 + h, s0 - h
    m = AN.phonon_angular_momentum(g, T)                                  # default: mechanical
    c = AN.phonon_angular_momentum(g, T, definition="canonical")
    assert m["definition"] == "mechanical"
    assert np.allclose(c["l"], [1.0, -1.0], atol=1e-12)
    assert np.allclose(m["l"], np.stack([1 + h / s0, -1 + h / s0], -1), atol=1e-12)
    nb = lambda w: 1.0 / np.expm1(w / T)
    assert abs(m["J_thermal"] - np.mean(nb(wp) * (1 + h / s0) + nb(wm) * (-1 + h / s0))) < 1e-12
    assert abs(m["J_zero_point"] - np.mean(h / s0)) < 1e-12
    # mechanical - canonical = h <q^2>
    assert abs((m["J"] - c["J"]) - h * np.mean((nb(wp) + nb(wm) + 1) / s0)) < 1e-12


def test_definitions_agree_without_raman_and_mechanical_is_odd_in_h():
    T = 0.4
    g0 = _raman_square(0.0)
    a, b = (AN.phonon_angular_momentum(g0, T, definition=d) for d in ("mechanical", "canonical"))
    assert np.allclose(a["l"], b["l"], atol=1e-14) and abs(a["J"]) < 1e-12
    Jp, Jm = (AN.phonon_angular_momentum(_raman_square(h), T)["J"] for h in (0.2, -0.2))
    assert abs(Jp + Jm) < 1e-12 and abs(Jp) > 1e-3


def test_definition_must_be_known():
    with pytest.raises(ValueError, match="mechanical"):
        AN.phonon_angular_momentum(_raman_square(0.1), 0.5, definition="kinetic")
