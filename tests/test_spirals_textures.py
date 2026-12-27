"""Non-collinear linear spin-wave theory beyond the three-sublattice orders of test_noncollinear.py:

  (a) single-q spirals in the rotating frame (Toth and Lake, J. Phys.: Condens. Matter 27, 166002 (2015)):
      triangular 120-degree state on the one-site cell, J1-J2 chain helix, ferromagnetic chain with DMI, against the
      closed form omega_k = S sqrt((J_k - L_Q)((L_{Q+k} + L_{Q-k})/2 - L_Q)), and against the three-site cell;
  (b) canted antiferromagnet in a field of arbitrary direction (relaxed from random directions) and the easy-plane
      antiferromagnet in an in-plane field, against omega_+- = zJS sqrt((1 -+ g cos 2th)(1 +- g + kappa));
  (c) skyrmion crystal of the triangular lattice: skyrmion number, stationarity, stable BdG spectrum, Chern numbers
      of the lowest isolated bands (0, 0, +1 as in Roldan-Molina, Nunez and Fernandez-Rossier, NJP 18, 045015 (2016)).
"""
import numpy as np
import pytest

from qinetic.models.lattice import Lattice, preset
from qinetic.models.spins import noncollinear as NC
from qinetic.models.spins import spiral as SP
from qinetic.models.spins import textures as TX

S3 = np.sqrt(3.0)
RNG = np.random.default_rng(7)


def iso_bonds(lat, J, shell=1):
    return [NC.Bond(i, j, (n1, n2), J * np.eye(3)) for (i, j, n1, n2, _) in lat.shell(shell)]


def chain(a2=40.0):
    return Lattice([1.0, 0.0], [0.0, a2], [[0.0, 0.0]])


def chain_bonds(J1, J2=0.0, D1=0.0):
    out = []
    for r, J, D in ((1, J1, D1), (2, J2, 0.0)):
        if J or D:
            T = J * np.eye(3) + NC.dmi_matrix([0.0, 0.0, D])
            out += [NC.Bond(0, 0, (r, 0), T), NC.Bond(0, 0, (-r, 0), T.T)]
    return out


# ------------------------------------------------------------------ helpers
def test_rotations_and_axial_average():
    n = np.array([0.2, -0.5, 0.8]); n /= np.linalg.norm(n)
    R = SP.rotation(n, 0.7)
    assert np.allclose(R @ R.T, np.eye(3)) and np.allclose(R @ n, n) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(SP.rotation([0, 0, 1], np.pi / 2) @ [1, 0, 0], [0, 1, 0])
    X = RNG.standard_normal((3, 3))
    A = SP.axial_average(X, n)
    for t in (0.3, 1.9):
        assert np.allclose(SP.rotation(n, t).T @ A @ SP.rotation(n, t), A)       # invariant
    assert np.allclose(SP.axial_average(A, n), A)                                # a projector
    assert SP.is_axially_invariant(2 * np.eye(3) + NC.dmi_matrix(0.3 * n), n)
    assert not SP.is_axially_invariant(np.diag([1.0, 2.0, 3.0]), n)


# ------------------------------------------------------------------ (a) spirals
def test_triangular_120_one_site_rotating_frame():
    lat = preset("triangular")
    bonds = iso_bonds(lat, 1.0)
    Q, dirs, E = SP.optimal_q(lat, bonds, 1.0, [0, 0, 1])
    assert np.allclose(np.cos([Q @ lat.a1, Q @ lat.a2]), -0.5, atol=1e-8)          # a K point: 120 degrees
    assert np.isclose(E, -1.5, atol=1e-10)                                        # 3 J S^2 cos(120 deg)
    Q = np.array([4 * np.pi / 3, 0.0])                                             # exact, for the 1e-10 comparison
    m = SP.build_spiral_model(lat, [[1.0, 0, 0]], Q, [0, 0, 1], 1.0, bonds)
    assert m.extra["spiral"]["exact"] and m["bdg"]
    k = RNG.uniform(-4, 4, (300, 2))
    g = lambda k: (np.cos(k[..., 0]) + 2 * np.cos(k[..., 0] / 2) * np.cos(S3 * k[..., 1] / 2)) / 3
    ana = 3 * np.sqrt(np.clip((1 - g(k)) * (1 + 2 * g(k)), 0, None))
    assert np.max(np.abs(SP.bdg_energies(m, k)[:, 0] - ana)) < 1e-10
    deltas = [d for (_, _, _, _, d) in lat.shell(1)]
    assert np.max(np.abs(SP.helix_dispersion(k, Q, 1.0, deltas, np.ones(6)) - ana)) < 1e-10


def test_rotating_frame_equals_three_site_cell():
    """Commensurate check: the lab-frame branches omega(k), omega(k +- Q) of the one-site spiral are the bands of
    the sqrt3 x sqrt3 three-sublattice model built in the laboratory frame."""
    lat1 = preset("triangular")
    b1 = iso_bonds(lat1, 1.0)
    m1 = SP.build_spiral_model(lat1, [[1.0, 0, 0]], [4 * np.pi / 3, 0.0], [0, 0, 1], 1.5, b1)
    lat3 = Lattice([1.5, S3 / 2], [0.0, S3], [[0, 0], [1, 0], [0.5, S3 / 2]])
    # the one-site spiral fixes the lab directions: R_z(Q . r_i) x
    dirs3 = np.array([SP.rotation([0, 0, 1], np.array([4 * np.pi / 3, 0]) @ r) @ [1, 0, 0] for r in lat3.sites])
    m3 = NC.build_model(lat3, dirs3, 1.5, iso_bonds(lat3, 1.0))
    k = RNG.uniform(-4, 4, (200, 2))
    assert np.max(np.abs(SP.lab_branches(m1, k) - SP.bdg_energies(m3, k))) < 1e-10


@pytest.mark.parametrize("J1,J2", [(1.0, 0.6), (-1.0, 0.5)])
def test_j1_j2_chain_helix(J1, J2):
    lat, bonds = chain(), chain_bonds(J1, J2)
    Q, dirs, _ = SP.optimal_q(lat, bonds, 1.0, [0, 0, 1])
    assert np.isclose(np.cos(Q[0]), -J1 / (4 * J2), atol=1e-6)                  # classical helix
    m = SP.build_spiral_model(lat, dirs, Q, [0, 0, 1], 1.0, bonds)
    k = np.column_stack([np.linspace(-np.pi, np.pi, 301), np.zeros(301)])
    deltas, Js = [[1, 0], [-1, 0], [2, 0], [-2, 0]], [J1, J1, J2, J2]
    w = SP.bdg_energies(m, k)[:, 0]
    # compare omega^2: near the Goldstone points omega = sqrt(.) amplifies the 1e-16 rounding to 1e-8
    assert np.max(np.abs(w ** 2 - SP.helix_dispersion(k, Q, 1.0, deltas, Js) ** 2)) < 1e-10
    # Goldstone modes at k = 0 and k = +-Q (rotation about z and about the in-plane axes)
    assert np.max(np.abs(SP.bdg_energies(m, np.array([[0.0, 0], Q, -Q]))[:, 0])) < 1e-6


def test_ferromagnetic_chain_with_dmi():
    J, D = -1.0, 0.4
    lat, bonds = chain(), chain_bonds(J, 0.0, D)
    Q, dirs, _ = SP.optimal_q(lat, bonds, 1.0, [0, 0, 1])
    assert np.isclose(np.exp(1j * Q[0]), np.exp(-1j * np.arctan2(D, -J)), atol=1e-6)                     # tan Q = -D/|J| (D.(S_i x S_j))
    m = SP.build_spiral_model(lat, dirs, Q, [0, 0, 1], 1.0, bonds)
    k = np.column_stack([np.linspace(-np.pi, np.pi, 301), np.zeros(301)])
    w = SP.bdg_energies(m, k)[:, 0]
    ana = SP.helix_dispersion(k, Q, 1.0, [[1, 0], [-1, 0]], [J, J], [D, -D])
    assert np.max(np.abs(w ** 2 - ana ** 2)) < 1e-10
    assert np.max(np.abs(w ** 2 - w[::-1] ** 2)) < 1e-10                                      # reciprocal (D along n)


def test_wrong_q_is_rejected_and_averaging_flagged():
    lat, bonds = chain(), chain_bonds(1.0, 0.6)
    with pytest.raises(ValueError):
        SP.build_spiral_model(lat, [[1.0, 0, 0]], [1.0, 0.0], [0, 0, 1], 1.0, bonds)
    # an XXZ chain helix is exact about z; an in-plane easy axis is only averaged
    Q, dirs, _ = SP.optimal_q(lat, bonds, 1.0, [0, 0, 1])
    m = SP.build_spiral_model(lat, dirs, Q, [0, 0, 1], 1.0, bonds, K=0.01, axes=[1.0, 0, 0])
    assert not m.extra["spiral"]["exact"]
    Ke, _ = SP.rotating_frame_onsite(lat, 1.0, 0.01, [1.0, 0, 0], None, [0, 0, 1])
    assert np.isclose(Ke[0], -0.005)                                               # K (S.x)^2 -> -K/2 (S^z)^2


# ------------------------------------------------------------------ (b) canted antiferromagnet
def _canted_reference(k, J, S, B, kappa, z=4):
    g = 0.5 * (np.cos(k[:, 0]) + np.cos(k[:, 1]))
    s = B / (2 * z * J * S); c2 = 1 - 2 * s ** 2
    wp = z * J * S * np.sqrt(np.clip((1 - g * c2) * (1 + g + kappa), 0, None))
    wm = z * J * S * np.sqrt(np.clip((1 + g * c2) * (1 - g + kappa), 0, None))
    return np.sort(np.column_stack([wp, wm]), -1), s


@pytest.mark.parametrize("bdir", [[0.0, 0.0, 1.0], [0.3, -0.5, 0.8], [1.0, 1.0, 0.0]])
def test_canted_afm_any_field_direction(bdir):
    J, S, B = 1.0, 1.0, 2.3
    lat = preset("square_neel")
    bonds = iso_bonds(lat, J)
    Bv = B * np.asarray(bdir) / np.linalg.norm(bdir)
    d, _ = NC.relax_directions(lat, RNG.standard_normal((2, 3)), bonds, S, B=Bv)
    s = B / (2 * 4 * J * S)                                                            # sin(canting)
    assert np.isclose(d[0] @ Bv / B, s, atol=1e-8) and np.isclose(d[1] @ Bv / B, s, atol=1e-8)
    m = NC.build_model(lat, d, S, bonds, B=Bv)
    k = RNG.uniform(-4, 4, (200, 2))
    ref, _ = _canted_reference(k, J, S, B, 0.0)
    assert np.max(np.abs(SP.bdg_energies(m, k) - ref)) < 1e-8
    assert np.isclose(SP.bdg_energies(m, np.zeros((1, 2)))[0, 1], B, atol=1e-8)     # Larmor mode


@pytest.mark.parametrize("phi", [0.0, 37.0])
def test_easy_plane_afm_in_plane_field(phi):
    J, S, B, K = 1.0, 1.5, 3.1, 0.2                                                  # K (S^z)^2: hard axis z
    lat = preset("square_neel")
    bonds = iso_bonds(lat, J)
    Bv = B * np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi)), 0.0])
    d0 = np.array([[-np.sin(np.radians(phi)), np.cos(np.radians(phi)), 0.0]]) * [[1], [-1]] + 0.1 * Bv / B
    d, _ = NC.relax_directions(lat, d0, bonds, S, K=K, axes=[0, 0, 1], B=Bv)
    m = NC.build_model(lat, d, S, bonds, K=K, axes=[0, 0, 1], B=Bv, quantum_anisotropy=False)
    k = RNG.uniform(-4, 4, (200, 2))
    ref, s = _canted_reference(k, J, S, B, 2 * K / (4 * J))
    assert np.isclose(d[0] @ Bv / B, s, atol=1e-8)
    assert np.max(np.abs(SP.bdg_energies(m, k) - ref)) < 1e-8


# ------------------------------------------------------------------ (c) skyrmion crystal
def test_supercell_reproduces_ferromagnet_bands():
    chem = preset("triangular")
    b = iso_bonds(chem, -1.0)
    lat = TX.supercell(chem, 2, 3)
    m = NC.build_model(lat, np.tile([0, 0, 1.0], (6, 1)), 1.0, TX.supercell_bonds(chem, b, 2, 3), B=[0, 0, 0.1])
    m1 = NC.build_model(chem, [[0, 0, 1.0]], 1.0, b, B=[0, 0, 0.1])
    k = RNG.uniform(-3, 3, (50, 2))
    fold = np.sort(np.concatenate([SP.bdg_energies(m1, k + a * chem.b1 / 2 + c * chem.b2 / 3)
                                   for a in range(2) for c in range(3)], -1), -1)        # k + G' of the 2 x 3 cell
    assert np.max(np.abs(SP.bdg_energies(m, k) - fold)) < 1e-10


def test_skyrmion_crystal_small_cell():
    sk = TX.skyrmion_crystal(8)
    assert abs(abs(sk["Q_sk"]) - 1) < 1e-8
    assert sk["E_per_spin"] < TX.ferromagnet_energy_per_spin()
    assert NC.stationarity(sk["lattice"], sk["dirs"], sk["bonds"], 1.0, sk["K"], sk["axes"], sk["B"]) < 1e-8
    m = TX.skyrmion_model(sk)
    from qinetic.engines.kinetic import QKTGrid
    from qinetic.analysis import tools as AN
    g = QKTGrid(m, N=16, shift=0.37)                                                  # Colpa: H(k) > 0 everywhere
    assert np.min(g.L[..., : g.d // 2]) > 0
    ch = AN.chern_numbers_fhs(g)[: g.d // 2][::-1]                                 # ascending energy
    assert np.allclose(ch[:3], [0, 0, 1], atol=1e-6)        # isolated lowest bands (Roldan-Molina et al.: 0, 0, +1)
