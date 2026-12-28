"""Bethe-Salpeter / ladder / RPA module (qinetic.engines.bethe_salpeter): two-magnon bound states against exact
diagonalization of the spin Hamiltonian and Bethe's closed form, the Raman pair density against Chubukov and
Frenkel's closed form, 2D hydrogen excitons, valley selection rules, Stoner criterion and the 2D plasmon."""
import itertools
from math import pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ellipe, ellipk

from qinetic.engines import bethe_salpeter as BS
from qinetic.engines import magnon_interactions as MI


# ------------------------------------------------------------------ exact diagonalization, two spin deviations
def ed_two_deviations(L, d, S, J=1.0, Delta=1.0, D=0.0, h=0.0):
    """All eigenvalues (relative to the ferromagnetic state) of
    H = -J sum_<ij> [S^x S^x + S^y S^y + Delta S^z S^z] - D sum (S^z)^2 - h sum S^z on the periodic L^d lattice,
    in the sector with two spin deviations, built from the standard spin matrix elements."""
    sites = list(itertools.product(range(L), repeat=d))
    index = {s: i for i, s in enumerate(sites)}
    Ns = len(sites)
    bonds = [(index[s], index[tuple((s[a] + (1 if a == b else 0)) % L for a in range(d))])
             for s in sites for b in range(d)]
    nmax = int(round(2 * S))
    basis = []
    for i in range(Ns):
        for j in range(i, Ns):
            n = [0] * Ns
            n[i] += 1
            n[j] += 1
            if max(n) <= nmax:
                basis.append(tuple(n))
    pos = {b: i for i, b in enumerate(basis)}
    H = np.zeros((len(basis), len(basis)))
    mz = lambda n: S - n
    up = lambda m: sqrt(S * (S + 1) - m * (m + 1))       # S^+ |m>
    dn = lambda m: sqrt(S * (S + 1) - m * (m - 1))       # S^- |m>
    for a, n in enumerate(basis):
        m = [mz(x) for x in n]
        H[a, a] += sum(-J * Delta * m[i] * m[j] for i, j in bonds) - D * sum(x * x for x in m) - h * sum(m)
        for i, j in bonds:
            for p, q in ((i, j), (j, i)):                # S^+_p S^-_q: deviation moves from p to q
                if n[p] >= 1 and n[q] < nmax:
                    amp = up(m[p]) * dn(m[q])
                    nn = list(n)
                    nn[p] -= 1
                    nn[q] += 1
                    H[pos[tuple(nn)], a] += -0.5 * J * amp
    EF = -J * Delta * S * S * len(bonds) - D * S * S * Ns - h * S * Ns
    return np.sort(np.linalg.eigvalsh(H) - EF)


@pytest.mark.parametrize("L,d,S,Delta,D,h", [(10, 1, 0.5, 1.0, 0.0, 0.0), (8, 1, 1.0, 1.2, 0.4, 0.1),
                                              (6, 1, 1.5, 0.8, -0.3, 0.0), (4, 2, 0.5, 1.0, 0.0, 0.0),
                                              (4, 2, 1.0, 1.0, 0.3, 0.0)])
def test_mesh_bse_equals_exact_diagonalization(L, d, S, Delta, D, h):
    fm = BS.FerromagnetTwoMagnon(d=d, S=S, J=1.0, Delta=Delta, D=D, h=h)
    E = np.sort(np.concatenate([fm.mesh_spectrum(nK, L) for nK in itertools.product(range(L), repeat=d)]))
    ref = ed_two_deviations(L, d, S, 1.0, Delta, D, h)
    assert len(E) == len(ref)
    assert np.max(np.abs(E - ref)) < 1e-10


def test_hp_vertex_is_the_four_magnon_vertex_of_tutorial_39():
    fm = BS.FerromagnetTwoMagnon(d=2, S=1.0, J=1.0, vertex="hp")
    mi = MI.FerromagnetQuartic.square(S=1.0, J=1.0)
    rng = np.random.default_rng(1)
    k1, k2, k3 = rng.uniform(-pi, pi, (3, 50, 2))
    k4 = k1 + k2 - k3
    assert np.max(np.abs(fm.vertex(k1, k2, k3, k4) - mi.vertex(k1, k2, k3, k4))) < 1e-14
    # exact kinematic coupling c = JS(1 - sqrt(1 - 1/2S)) -> J/4 as S -> infinity
    assert abs(BS.FerromagnetTwoMagnon(d=1, S=200.0).c / 0.25 - 1) < 2e-3


@pytest.mark.parametrize("Delta", [1.0, 1.5])
def test_bethe_bound_state_chain(Delta):
    fm = BS.FerromagnetTwoMagnon(d=1, S=0.5, J=1.0, Delta=Delta)
    for K in (0.7, 1.9, 2.6, pi):
        c = np.cos(K / 2)
        Eb = fm.bound_states(K)
        assert len(Eb) == 1
        assert abs(Eb[0] - (Delta ** 2 - c * c) / Delta) < 1e-10


def test_tmatrix_against_large_mesh_spin_one():
    fm = BS.FerromagnetTwoMagnon(d=1, S=1.0, D=0.5)
    N, nK = 300, 100
    K = 2 * pi * nK / N
    Eb = fm.bound_states(K)
    E = fm.mesh_spectrum(nK, N)
    lo, _ = fm.continuum(K)
    below = E[E < lo - 1e-3]
    assert len(below) == len(Eb[Eb < lo]) >= 1
    assert np.max(np.abs(below - Eb[Eb < lo])) < 1e-9


def test_square_lattice_corner_and_mesh():
    fm = BS.FerromagnetTwoMagnon(d=2, S=0.5)
    Eb = fm.bound_states((pi, pi))
    assert np.allclose(Eb, [3.0, 3.0], atol=1e-10)                 # s and d pairs on a bond: 2 z J S - J
    K = 2 * pi * 12 / 32
    Eb = fm.bound_states((K, K))
    E = fm.mesh_spectrum((12, 12), 32)
    lo, _ = fm.continuum((K, K))
    Eb = Eb[Eb < lo - 0.05]
    assert len(Eb) >= 1
    assert np.max(np.abs(np.sort(E)[:len(Eb)] - Eb)) < 1e-6


def test_hilbert_transform_of_linear_density():
    nu = np.linspace(0, 1, 201)
    tent = lambda x: 0.5 - abs(x - 0.5)                               # piecewise linear on the grid: exact
    rho = tent(nu)
    z = np.array([1.5, -0.3, 0.4 + 0.2j])
    G = BS.hilbert_linear(nu, rho, z)
    ref = [quad(lambda x: (tent(x) / (zz - x)).real, 0, 1, points=[0.5])[0]
           + 1j * quad(lambda x: (tent(x) / (zz - x)).imag, 0, 1, points=[0.5])[0] for zz in z]
    assert np.max(np.abs(G - ref)) < 1e-10
    G = BS.hilbert_linear(nu, rho, np.array([0.3 + 1e-13j]))
    assert abs(G[0].imag + pi * 0.3) < 1e-8
    zz = np.array([1.5, -0.3, 0.4 + 0.2j, 0.3 + 1e-13j])                # flat density 1 on [0, 1]
    Gh = BS.hilbert_histogram(np.linspace(0, 1, 3001) ** 2, np.ones(3000), zz)
    assert np.max(np.abs(Gh - (np.log(zz) - np.log(zz - 1)))) < 1e-12


def test_triangle_density_matches_delta_integral():
    P = MI.Patch(np.zeros(2), np.array([1.0, 0.0]), np.array([0.3, 1.2]), 40)
    V = P.vertices()
    E = np.sin(2 * V[..., 0]) + V[..., 1] ** 2
    g = np.stack([np.cos(V[..., 0] * V[..., 1]), 1 + V[..., 0]])
    nu = np.linspace(-0.8, 1.9, 23)
    ours = BS.triangle_density(E, g, P.area() / P.n ** 2, nu)
    ref = np.array([[MI.delta_integral(x - E, gi, P.area() / P.n ** 2) for x in nu] for gi in g])
    assert np.max(np.abs(ours - ref)) < 1e-12
    # cumulative weight: total = int g over the patch (linear triangles), derivative = triangle density
    cell = P.area() / P.n ** 2
    fine = np.linspace(E.min() - 0.1, E.max() + 0.1, 4001)
    W = BS.triangle_cumulative(E, g, cell, fine)
    g00, g10, g01, g11 = g[:, :-1, :-1], g[:, 1:, :-1], g[:, :-1, 1:], g[:, 1:, 1:]
    tot = 0.5 * cell / 3 * np.sum(2 * g00 + g10 + 2 * g11 + g01, (1, 2))     # triangles (00,10,11), (00,11,01)
    assert np.max(np.abs(W[:, -1] - tot)) < 1e-12 and np.max(np.abs(W[:, 0])) == 0
    # linear energy and weight on the unit square: the triangle result is exact, W(nu) = int_{E < nu} g
    Q = MI.Patch(np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 16)
    X = Q.vertices()
    El, gl = 0.7 * X[..., 0] + 0.3 * X[..., 1], (1 + X[..., 0])[None]
    for x in (0.1, 0.35, 0.8):
        kinks = [p for p in (x / 0.7, (x - 0.3) / 0.7) if 0 < p < 1]
        ref = quad(lambda u: (1 + u) * np.clip((x - 0.7 * u) / 0.3, 0, 1), 0, 1, points=kinks or None, epsabs=1e-14)[0]
        assert abs(BS.triangle_cumulative(El, gl, Q.area() / Q.n ** 2, np.array([x]))[0, 0] - ref) < 1e-12


def test_raman_pair_density_closed_form():
    R = BS.SquareAFMRaman(0.5, 1.0, "cf")
    lad = R.ladder(n=240, n_nu=301)
    nu = lad.nu_mid
    ref = 8 * nu / pi ** 2 * ((2 - nu ** 2) * ellipk(nu ** 2) - 2 * ellipe(nu ** 2)) / np.sqrt(
        np.clip(1 - nu ** 2, 1e-300, None))
    sel = (nu > 0.3) & (nu < 0.95)                                   # below 0.3 rho ~ nu^5 is tiny
    assert np.max(np.abs(lad.rho[0, 0, sel] / ref[sel] - 1)) < 3e-3
    assert np.allclose(lad.rho[0, 0], 4 * lad.rho[1, 1], rtol=1e-12, atol=1e-14)
    # ladder with the rank-one kernel: chi = I / (1 + I/4S)
    w = np.array([0.4, 0.65, 0.8])
    G = lad.green(w)
    I = G[:, 0, 0]
    chi = lad.response(w, R.kernel())
    assert np.max(np.abs(chi - I / (1 + I / (4 * R.S)))) < 1e-12


def test_parabolic_excitons_are_2d_hydrogen():
    X = BS.IsotropicExcitons("parabolic", Eg=0.0, mu=0.5, eps=1.0)
    E, a, k, w = X.solve(0, 200)
    n = np.arange(1, 4)
    assert np.max(np.abs(E[:3] / X.rydberg + 1 / (n - 0.5) ** 2)) < 1e-4 * 4
    psi0 = np.sum((w * k)[:, None] * a[:, :3], 0) / (2 * pi)
    assert abs(psi0[0] ** 2 * pi * X.bohr ** 2 - 8) < 8e-3          # 1/(pi a^2 (1/2)^3)
    assert abs(psi0[1] ** 2 / psi0[0] ** 2 - 1 / 27) < 1e-4
    E1, *_ = X.solve(1, 200)
    assert abs(E1[0] / X.rydberg + 4 / 9) < 1e-4


def test_dirac_valley_selection_rules():
    Xp = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=2.5, valley=1)
    Xm = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=2.5, valley=-1)
    Ep, *_ = Xp.solve(1, 160)
    Em, *_ = Xm.solve(-1, 160)
    assert np.max(np.abs(Ep[:3] - Em[:3])) < 1e-12                   # E_m(K) = E_-m(K')
    E1, *_ = Xp.solve(-1, 160)
    assert abs(Ep[0] - E1[0]) > 1e-4                                 # Berry-phase splitting of 2p+-
    E, a, k, w = Xp.solve(0, 160)
    assert np.all(Xp.optical_amplitude(0, a, k, w, -1) == 0) and abs(Xp.optical_amplitude(0, a, k, w, 1)[0]) > 0
    kx = np.linspace(0, 3, 7)
    for X, tau in ((Xp, 1), (Xm, -1)):
        _, _, eta = X.interband_circular(kx, 0.3 * kx)
        ct = X.cos_theta(np.hypot(kx, 0.3 * kx))
        assert np.max(np.abs(eta - 2 * tau * ct / (1 + ct ** 2))) < 1e-12


def test_stoner_and_neel_rpa_square_lattice():
    t, T = 1.0, 0.2
    N = 400
    kk = 2 * pi * (np.arange(N) + 0.5) / N
    kx, ky = np.meshgrid(kk, kk, indexing="ij")
    e = -2 * t * (np.cos(kx) + np.cos(ky))
    mu = BS.chemical_potential(e, 0.6, T)
    chi = BS.lindhard_static(e, e, mu, T)
    ref = quad(lambda E: BS.square_lattice_dos(E) * BS.minus_fermi_derivative(E - mu, T), -4, 4, points=[0.0, mu],
               limit=400)[0]
    assert abs(chi / ref - 1) < 1e-7
    chiQ = BS.lindhard_static(e, -e, 0.0, T)                         # half filling, nesting e_k+Q = -e_k
    refQ = 2 * quad(lambda E: BS.square_lattice_dos(E) * np.tanh(E / (2 * T)) / (2 * E), 1e-12, 4, points=[1e-6],
                    limit=400)[0]
    assert abs(chiQ / refQ - 1) < 1e-6


def stern_re_chi0(q, w, m=1.0, kF=1.0):
    """Re chi0 of the 2D electron gas above the particle-hole continuum (Stern 1967; Giuliani-Vignale Eq. 4.27)."""
    vF = kF / m
    qb = q / kF
    nm, npl = w / (q * vF) - qb / 2, w / (q * vF) + qb / 2
    return -(m / pi) / qb * (qb + np.sqrt(nm ** 2 - 1) - np.sqrt(npl ** 2 - 1))


def test_plasmon_2deg():
    g = BS.ElectronGas2D()
    for q in (0.05, 0.2):
        for f in (1.2, 2.0, 5.0):
            w = f * g.continuum_edge(q)
            assert abs(np.real(g.chi0(q, w)[0]) / stern_re_chi0(q, w) - 1) < 1e-9
        wp = g.plasmon(q)
        assert abs(1 - g.coulomb(q) * stern_re_chi0(q, wp)) < 1e-8
    q = np.array([0.002, 0.004])
    r = np.array([g.plasmon(x) / g.plasmon_long_wavelength(x) for x in q])
    assert abs(r[0] - 1) < 0.01 and abs(r[0] - 1) < abs(r[1] - 1)


# ------------------------------------------------------------------ excitons at finite Q: Berry curvature
def _finite_q(tau=1, N=24, n_phi=16):
    X = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=2.0, valley=tau)
    return X, BS.FiniteMomentumExcitons(X, N=N, n_phi=n_phi)


def test_finite_q_excitons_at_q0_equal_radial_solver():
    X, F = _finite_q(N=40)
    E, *_ = F.solve([0.0, 0.0], 4)                                  # 1s, 2p(-1), 2s, 2p(+1) in valley K
    s_ = X.solve(0, 240)[0]
    ref = [s_[0], X.solve(-1, 240)[0][0], s_[1], X.solve(1, 240)[0][0]]
    assert np.allclose(E, ref, rtol=1e-4)


def test_band_berry_curvature_sign_and_value():
    X, _ = _finite_q()
    k0, d = np.array([0.25, -0.4]), 1e-3
    cs = [k0 + 0.5 * d * np.array(s) for s in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    u = [np.linalg.eigh(X.bloch(c[0], c[1]))[1][:, 1] for c in cs]
    loop = np.prod([np.vdot(u[a], u[(a + 1) % 4]) for a in range(4)])
    assert -np.angle(loop) / d ** 2 == pytest.approx(X.band_berry_curvature(*k0), rel=1e-5)


def test_exciton_berry_curvature_gauge_valley_and_q0():
    X, F = _finite_q()
    _, Fm = _finite_q(-1)
    Om, _ = F.berry_curvature([0.15, 0.0])
    Omg, _ = F.berry_curvature([0.15, 0.0], rng=np.random.default_rng(1))
    assert Omg == pytest.approx(Om, rel=1e-9)
    assert Fm.berry_curvature([0.15, 0.0])[0] == pytest.approx(-Om, rel=1e-8)
    assert F.berry_curvature([0.0, 0.0])[0] == pytest.approx(F.band_term([0.0, 0.0]), rel=1e-3)
    assert Om < 0                                                   # valley K, sign of Omega_c


def test_rigid_band_term_flux_is_minus_two_pi_tau():
    X, F = _finite_q()
    _, b0, _, _ = F.solve([0.0, 0.0], 1)
    w0 = np.abs(b0[:, 0]) ** 2
    w0 /= w0.sum()
    t, w = np.polynomial.legendre.leggauss(300)
    t, w = 0.5 * (t + 1), 0.5 * w
    Q = np.tan(0.5 * pi * t)
    wQ = w * 0.5 * pi / np.cos(0.5 * pi * t) ** 2
    band = [np.sum(w0 * (0.25 * X.band_berry_curvature(F.kx + 0.5 * q, F.ky)
                         + 0.25 * X.band_berry_curvature(F.kx - 0.5 * q, F.ky))) for q in Q]
    assert 2 * pi * np.sum(wQ * Q * band) == pytest.approx(-2 * pi, rel=3e-3)


def test_exciton_hall_coefficient_cold_gas():
    Q = np.linspace(0.0, 1.0, 401)
    E = 0.9 + Q ** 2 / 2
    Om = np.full_like(Q, -0.8)
    T, zeta = 0.01, 0.2
    mu = 0.9 + T * np.log(zeta)
    n = np.trapezoid(Q / np.expm1((E - mu) / T), Q) / (2 * pi) if hasattr(np, "trapezoid") else \
        np.trapz(Q / np.expm1((E - mu) / T), Q) / (2 * pi)
    assert BS.exciton_hall_coefficient(Q, Om, E, T, density_zeta=zeta) == pytest.approx(-0.8 * n, rel=1e-9)
    # Yao-Niu closed form: constant occupation over the curvature
    assert BS.yao_niu_hall(-2 * pi, zeta) == pytest.approx(-2 * pi * zeta / (4 * pi ** 2 * (1 - zeta)))
