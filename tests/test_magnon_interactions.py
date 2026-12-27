"""Magnon-magnon interactions beyond LSWT (qinetic.engines.magnon_interactions): paraunitary diagonalization,
Hartree-Fock (1/S) renormalization of collinear magnets (Oguchi's Z_c of the square-lattice AFM, exact FM ground
state), the HP four-magnon vertex of a ferromagnet (Dyson's k1.k2 limit), and the cubic vertex and decay rate of the
120-degree triangular AFM against Chernyshev and Zhitomirsky, PRB 79, 144416 (2009)."""
from math import pi, sqrt

import numpy as np

from qinetic.engines import magnon_interactions as MI

R_OGUCHI = 0.157947          # 1 - <sqrt(1 - gamma^2)>, square lattice (Oguchi 1960; Hamer et al. 1992)


def test_colpa_is_paraunitary():
    rng = np.random.default_rng(3)
    n = 3
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    A = A @ A.conj().T + 4 * n * np.eye(n)
    B = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    B = 0.5 * (B + B.T)
    H = np.block([[A, B], [B.conj().T, A.T]])[None]
    E, T = MI.colpa(H)
    s3 = np.diag(np.r_[np.ones(n), -np.ones(n)])
    assert np.allclose(T[0].conj().T @ H[0] @ T[0], np.diag(E[0]), atol=1e-10)
    assert np.allclose(T[0].conj().T @ s3 @ T[0], s3, atol=1e-10)


def test_delta_integral_linear_is_exact():
    P = MI.Patch.square((0.0, 0.0), 1.0, 37)                   # square [-1, 1]^2
    V = P.vertices()
    f = V[..., 0] - 0.3 * V[..., 1] - 0.1                       # the line x = 0.1 + 0.3 y crosses y = -1 .. 1
    g = 1.0 + V[..., 1]
    ref = np.sqrt(1 + 0.3 ** 2) * 2.0 / np.sqrt(1 + 0.3 ** 2)   # int g ds / |grad f| = int_{-1}^{1} (1 + y) dy = 2
    assert abs(MI.delta_integral(f, g, P.area() / P.n ** 2) - ref) < 1e-12


def test_delta_integral_circle():
    # a curved surface is linearized on every triangle: second-order method, error ~ h^2 (3e-3 at h = 0.02)
    P = MI.Patch.square((0.1, -0.05), 2.0, 640)
    V = P.vertices()
    f = np.sum(V ** 2, -1) - 1.0
    assert abs(MI.delta_integral(f, np.ones(f.shape), P.area() / P.n ** 2) - pi) < 1e-3        # int delta(q^2-1) = pi
    g = V[..., 0] ** 2
    assert abs(MI.delta_integral(f, g, P.area() / P.n ** 2) - pi / 2) < 1e-3                  # <cos^2> = 1/2


def test_square_afm_oguchi():
    S = 0.5
    r = MI.hartree_fock(MI.square_afm(S, 1.0), 0.0, N=128)
    assert r.converged
    assert np.allclose(r.factors, 1 + R_OGUCHI / (2 * S), atol=2e-5)                         # Z_c = 1.157947
    assert abs(r.energy / 2 - (-2 * (S + R_OGUCHI / 2) ** 2)) < 5e-5                          # E/N, O(S^0) term
    # LSWT moment S - 0.196602; <n> has a 1/k Goldstone singularity, so the mesh error is O(1/N): Richardson
    m64 = MI.hartree_fock(MI.square_afm(S, 1.0), 0.0, N=64).magnetization
    assert np.allclose(2 * r.magnetization - m64, S - 0.196602, atol=2e-5)
    k = MI.kmesh(r.model.b, 7, 0.37)                                                           # uniform rescaling
    assert np.allclose(r.spectrum(k), r.factors[0] * r.lswt_spectrum(k), rtol=1e-10)


def test_ferromagnet_ground_state_is_exact():
    r = MI.hartree_fock(MI.square_fm(1.0, 1.0), 0.0, N=32)
    assert np.allclose(r.fields["n"], 0) and np.allclose(r.fields["chi"], 0) and np.allclose(r.factors, 1)
    rT = MI.hartree_fock(MI.square_fm(1.0, 1.0, h=0.05), 0.5, N=48)
    assert np.all(rT.factors < 1)                                                              # softening at T > 0


def test_cubic_ferromagnet_dyson_softening():
    # 1 - D(T)/D(0) = (pi/S) zeta(5/2) t^{5/2} + Gamma(7/2) zeta(7/2) T^{7/2} / (192 pi^2 S D^{7/2}) + O(T^{9/2}),
    # t = T/4 pi D (Dyson 1956; second term from the k^4 terms of the bond form factor and of eps_k)
    from scipy.special import gamma, zeta
    T, D, S = 0.05, 1.0, 1.0
    r = MI.hartree_fock(MI.cubic_fm(S, 1.0), T, N=48)
    ref = pi / S * zeta(2.5) * (T / (4 * pi * D)) ** 2.5 + gamma(3.5) * zeta(3.5) * T ** 3.5 / (192 * pi ** 2 * S * D ** 3.5)
    assert abs((1 - r.factors[0]) / ref - 1) < 1e-3


def test_four_magnon_vertex_dyson_limit():
    fm = MI.FerromagnetQuartic.square(S=1.5, J=1.0)
    D = fm.stiffness()
    assert abs(D - 1.5) < 1e-12
    rng = np.random.default_rng(0)
    for _ in range(5):                       # on-shell small momenta: k1.k2 = k3.k4, V -> -(D/2S) k1.k2
        k3, k4 = 1e-2 * rng.normal(size=2), 1e-2 * rng.normal(size=2)
        P, rel = k3 + k4, 0.5 * (k3 - k4)
        th = rng.uniform(0, 2 * pi)
        k1 = P / 2 + np.linalg.norm(rel) * np.array([np.cos(th), np.sin(th)])
        k2 = P - k1
        V = fm.vertex(k1, k2, k3, k4)
        assert abs(V - (-(D / (2 * fm.S)) * k1 @ k2)) < 1e-3 * abs(D / (2 * fm.S) * k1 @ k2) + 1e-12


def test_triangular_vertex_matches_cz():
    tr = MI.TriangularAFM(S=0.5, J=1.0)
    rng = np.random.default_rng(5)
    k, q = rng.uniform(-4, 4, (20, 2)), rng.uniform(-4, 4, (20, 2))
    M2 = np.abs(tr.decay_vertex(q, k - q, k)) ** 2
    cz = 13.5 * tr.J ** 2 * tr.S * tr.cz_vertex(q, k - q, k) ** 2
    assert np.allclose(M2, cz, rtol=1e-10)
    assert np.allclose(tr.decay_vertex(q, k - q, k), tr.decay_vertex(k - q, q, k))


def test_triangular_lswt_constants():
    # c_l = <gamma^l / omega> and dS carry the 1/k Goldstone singularity: mesh error O(1/N), removed by Richardson
    tr = MI.TriangularAFM(0.5)
    c6, c12 = tr.lswt_constants(600), tr.lswt_constants(1200)
    for key, ref in (("c0", 1.5747334), ("c1", -0.1042539), ("c2", 0.3444458), ("dS", 0.2613032)):   # CZ (A3), (30)
        assert abs(2 * c12[key] - c6[key] - ref) < 2e-5, (key, c6[key], c12[key])
    assert abs(c12["e1"] - 0.436824) < 2e-5


def test_triangular_lswt_matches_rotating_frame_spiral():
    # the same 120-degree order through the general non-collinear builder (one-site spiral, rotating frame)
    from qinetic.models.lattice import preset
    from qinetic.models.spins import noncollinear as NC
    from qinetic.models.spins import spiral as SP
    tr = MI.TriangularAFM(0.5, 1.0)
    lat = preset("triangular")
    bonds = [NC.Bond(i, j, (n1, n2), np.eye(3)) for (i, j, n1, n2, _) in lat.shell(1)]
    m = SP.build_spiral_model(lat, [[1.0, 0.0, 0.0]], tr.Q, [0.0, 0.0, 1.0], 0.5, bonds)
    k = np.random.default_rng(2).uniform(-4, 4, (50, 2))
    assert np.allclose(SP.bdg_energies(m, k)[:, 0] ** 2, tr.eps(k) ** 2, atol=1e-9)


def test_triangular_small_k_decay_rate():
    tr = MI.TriangularAFM(0.5)
    r = []
    for kx in (0.04, 0.08):
        k = np.array([kx, 0.0])
        r.append(tr.decay_rate(k, tr.small_k_patches(k, n=300)) / kx ** 2)
    assert abs(r[1] / r[0] - 1) < 0.01                                                         # Gamma_k ~ k^2 [CZ]
    k = np.array([0.2 * pi, 0.0])
    g = tr.decay_rate(k, tr.small_k_patches(k, n=400))
    assert abs(g / 0.025767 - 1) < 0.03          # CZ Fig. 5, dot at k_x = 0.2 pi (digitized from the vector figure)
    assert tr.threshold([pi, pi / sqrt(3)], N=150) <= 1e-12 < tr.threshold([0.2 * pi, 0.0], N=150)  # M stable
