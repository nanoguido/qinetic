"""Spin-orbit torques, Edelstein effects and spin/orbital Hall conductivities (qinetic.engines.torques):
closed forms of the 2D Rashba ferromagnet (Manchon and Zhang 2008, Boltzmann; Kurebayashi et al. 2014, intrinsic),
the Edelstein limit (Edelstein 1990), the universal intrinsic spin Hall conductivity e/8 pi of the Rashba gas
(Sinova et al. 2004), the orbital Edelstein effect of the L = 1 orbital Rashba model, the Chern number of the
Qi-Wu-Zhang model, and the s+p model of Go, Jo, Kim and Lee (2018).  Small grids; full curves in tutorial 51."""
import os

import numpy as np
import pytest

from qinetic.engines import torques as TQ

OPS = {"sx": TQ.PAULI[0], "sy": TQ.PAULI[1], "sz": TQ.PAULI[2]}


def _disk(kF, nk=3000, nphi=8):
    return TQ.polar_grid(kF + 0.5, nk, nphi)


@pytest.mark.parametrize("EF", [2.0, 0.3])          # both bands / only the lower band at the Fermi level
def test_rashba_ferromagnet_closed_forms(EF):
    a, D = 0.3, 0.5
    cf = TQ.rashba_closed_forms(a, D, EF)
    R = TQ.response(TQ.rashba_ferromagnet(a, D), _disk(cf["k_minus"]), OPS, EF, 0.01, (1, 0))
    assert R["sy"]["boltzmann_per_tau"] == pytest.approx(cf["sigma_y_boltzmann"], rel=2e-4)
    assert R["sx"]["intrinsic"] == pytest.approx(cf["sigma_x_intrinsic"], rel=2e-4)
    # m = z, E = x: the Boltzmann part has no sigma_x, the intrinsic part no sigma_y, nothing along z
    assert abs(R["sx"]["boltzmann_per_tau"]) < 1e-12 and abs(R["sy"]["intrinsic"]) < 1e-12
    assert abs(R["sz"]["boltzmann_per_tau"]) < 1e-12 and abs(R["sz"]["intrinsic"]) < 1e-12


def test_intrinsic_damping_like_torque_independent_of_exchange():
    """Kurebayashi et al. (2014): for Delta >> alpha k_F the torque Delta d<sigma_x> -> -e alpha m / 2 pi."""
    a = 0.1
    vals = [D * TQ.rashba_closed_forms(a, D, D + 1.0)["sigma_x_intrinsic"] for D in (5.0, 20.0, 80.0)]
    lim = -a * 0.5 / (2 * np.pi)
    errs = [abs(v / lim - 1) for v in vals]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 2e-3


def test_edelstein_sinova_and_orbital_edelstein():
    a, EF = 0.3, 2.0
    cf = TQ.rashba_closed_forms(a, 1e-12, EF)
    ops = dict(OPS, js=("current", TQ.PAULI[2] / 2, 1))
    R = TQ.response(TQ.rashba_ferromagnet(a, 0.0), _disk(cf["k_minus"]), ops, EF, 0.01, (1, 0))
    assert R["sy"]["boltzmann_per_tau"] == pytest.approx(-0.5 * a / (2 * np.pi), rel=2e-4)     # -e m alpha / 2 pi
    assert R["js"]["intrinsic"] == pytest.approx(1 / (8 * np.pi), rel=1e-6)                   # e / 8 pi
    L = TQ.p_matrices()
    Ro = TQ.response(TQ.orbital_rashba(a), _disk(cf["k_minus"] + 0.3), {"Ly": L[1]}, EF, 0.01, (1, 0))
    assert Ro["Ly"]["boltzmann_per_tau"] == pytest.approx(-0.5 * a / (2 * np.pi), rel=2e-4)


def test_p_orbital_algebra():
    Lx, Ly, Lz = TQ.p_matrices()
    assert np.allclose(Lx @ Ly - Ly @ Lx, 1j * Lz)
    assert np.allclose(Lx @ Lx + Ly @ Ly + Lz @ Lz, 2 * np.eye(3))                           # l(l+1) = 2
    assert np.allclose(np.linalg.eigvalsh(Lz), [-1, 0, 1])


def test_qwz_chern_hall_conductivity():
    s = TQ.PAULI
    hop = {(0, 0): -1.0 * s[2], (1, 0): (s[2] - 1j * s[0]) / 2, (-1, 0): (s[2] + 1j * s[0]) / 2,
           (0, 1): (s[2] - 1j * s[1]) / 2, (0, -1): (s[2] + 1j * s[1]) / 2}
    q = TQ.BlochTable(hop, np.eye(2))
    R = TQ.response(q, TQ.bz_grid(q, 60), {"jx": ("velocity", 0)}, 0.0, 0.0, (0, 1))
    sigma_xy = -1.0 * R["jx"]["intrinsic"]                    # current = charge (-1) x velocity
    assert abs(abs(sigma_xy * 2 * np.pi) - 1.0) < 1e-3       # |C| e^2 / h


def test_lattice_torques_and_broadening():
    lat = lambda m: TQ.rashba_lattice(1.0, 0.3, 0.5, m)
    g = TQ.bz_grid(lat((0, 0, 1)), 160)
    tq = TQ.spin_orbit_torque(lat, (0, 0, 1), g, -2.5, 0.02, 0.5)
    fl_b, dl_b = TQ.torque_components(tq["boltzmann"], (0, 0, 1))
    fl_i, dl_i = TQ.torque_components(tq["intrinsic"], (0, 0, 1))
    assert abs(dl_b) < 1e-12 * abs(fl_b) + 1e-14 and abs(fl_i) < 1e-12 * abs(dl_i) + 1e-14
    assert fl_b > 0 and dl_i > 0
    tg = TQ.spin_orbit_torque(lat, (0, 0, 1), g, -2.5, 0.0, 0.5, gamma=0.03)
    # Gamma-broadened interband -> intrinsic (O(Gamma^2)); Lorentzian intraband x 2 Gamma -> Boltzmann / tau
    assert TQ.torque_components(tg["intrinsic"], (0, 0, 1))[1] == pytest.approx(dl_i, rel=0.02)
    assert TQ.torque_components(tg["boltzmann"], (0, 0, 1))[0] * 2 * 0.03 == pytest.approx(fl_b, rel=0.1)


def test_quadratic_adapter_matches_tutorial_model():
    from qinetic.inputs import config as C
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = C.load_raw(os.path.join(here, "..", "tutorials", "51_torques_and_orbitronics", "input.toml"))
    mod = TQ.from_quadratic(C.model_from_config(cfg))
    ref = TQ.rashba_lattice(1.0, 0.3, 0.5, (0, 0, 1))
    k = np.random.default_rng(1).uniform(-np.pi, np.pi, (50, 2))
    mu = cfg["model"]["mu"]
    assert np.allclose(mod.H(k), ref.H(k) - mu * np.eye(2), atol=1e-12)
    for a in range(2):
        assert np.allclose(mod.dH(k)[a], ref.dH(k)[a], atol=1e-12)


def test_go2018_orbital_texture_model():
    L = TQ.p_orbital_operators(); S = TQ.spin_operators(4)
    ops = {"OH": ("current", L[2], 1), "SH": ("current", S[2], 1)}
    m0 = TQ.go2018_sp_cubic(alpha_so=0.0)
    g = TQ.bz_grid(m0, 20)
    R0 = TQ.response(m0, g, ops, -0.7, 0.03, (1, 0, 0))
    assert abs(R0["SH"]["intrinsic"]) < 1e-12 and abs(R0["OH"]["intrinsic"]) > 0.1      # OHE without SOC
    R1 = TQ.response(TQ.go2018_sp_cubic(alpha_so=0.1), g, ops, -0.7, 0.03, (1, 0, 0))
    assert R1["SH"]["intrinsic"] * R1["OH"]["intrinsic"] < 0                             # Go et al. Fig. 3(c)
    assert 0.12 < abs(R1["SH"]["intrinsic"] / R1["OH"]["intrinsic"]) < 0.3
    assert density_ok(m0, g)


def density_ok(model, g):
    n = TQ.density(model, g, TQ.chemical_potential(model, g, 2.5, 0.03), 0.03)
    return abs(n - 2.5) < 1e-6
