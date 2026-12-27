"""Dipolar interaction (qinetic.models.dipolar): Ewald sums against closed forms and direct sums, the k-space spin-wave
assembly against the bond builder of noncollinear.py, and the magnon dispersions against Kittel, Herring-Kittel,
Damon-Eshbach and Kalinikos-Slavin."""
import numpy as np
import pytest

from qinetic.models import dipolar as DP
from qinetic.models.lattice import Lattice
from qinetic.models.spins import noncollinear as NC

SC = np.eye(3)


# --------------------------------------------------------------------------------------------- Ewald sums
def test_square_lattice_constant():
    """k = 0 sum of a square monolayer: T_zz = sum 1/R^3 = 4 zeta(3/2) beta(3/2), T_xx = T_yy = -T_zz/2."""
    T = DP.film_tensor(np.zeros((1, 2)), [1, 0], [0, 1], [[0, 0, 0]])[0, 0, 0]
    c = DP.square_lattice_sum()
    assert c == pytest.approx(9.0336217, abs=1e-6)
    assert np.allclose(T, np.diag([-c / 2, -c / 2, c]), atol=1e-12)


def test_film_eta_independence_and_direct_sum():
    """Two sites per cell in a rectangular lattice, three layers with offsets: Ewald independent of eta; against a
    plain direct sum at a generic k (the sum of 1/r^3 converges absolutely in 2D; truncation error ~ 2 pi / (A r))."""
    pos = [[0, 0, 0], [0.4, 0.3, 0.0], [0.1, 0.5, 0.8], [0.0, 0.0, 1.7]]
    a1, a2 = [1.0, 0.0], [0.2, 1.3]
    k = np.array([[0.7, -0.4], [2.1, 0.9], [0.0, 1e-3]])
    T1 = DP.film_tensor(k, a1, a2, pos, eta=1.1)
    T2 = DP.film_tensor(k, a1, a2, pos, eta=2.4)
    assert np.allclose(T1, T2, atol=1e-11, rtol=0)
    Td = DP.direct_tensor(k[:2], a1, a2, pos, rmax=80.0)
    assert np.allclose(T1[:2], Td, atol=2e-3)
    # Hermiticity of the Bloch sums: T_ji(k) = T_ij(k)^*T (real tensor in real space)
    assert np.allclose(T1, np.conj(np.transpose(T1, (0, 2, 1, 4, 3))), atol=1e-12)


def test_film_interlayer_poisson():
    """For z != 0 the in-plane sum is (2 pi / A) sum_G e^{-iQ.rho} e^{-Q|z|} [Q_a Q_b / Q, -i sgn(z) Q_a, -Q]."""
    a1, a2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    k = np.array([[0.3, 0.8]])
    rho, z = np.array([0.25, 0.1]), 0.9
    T = DP.film_tensor(k, a1, a2, [[0, 0, 0], [rho[0], rho[1], z]])[0, 0, 1]
    n = np.arange(-12, 13)
    G = 2 * np.pi * np.array([[i, j] for i in n for j in n], float)
    Q = k[0] + G
    q = np.linalg.norm(Q, axis=1)
    w = 2 * np.pi * np.exp(-1j * Q @ rho) * np.exp(-q * z)
    ref = np.zeros((3, 3), complex)
    ref[:2, :2] = np.einsum("g,ga,gb->ab", w / q, Q, Q)
    ref[:2, 2] = ref[2, :2] = -1j * np.einsum("g,ga->a", w, Q)
    ref[2, 2] = -np.sum(w * q)
    assert np.allclose(T, ref, atol=1e-12)


def test_bulk_lorentz_and_shape():
    """Simple-cubic lattice: T(k = 0) = (4 pi)(N - 1/3) (Lorentz cavity field of a cubic lattice + shape term);
    T(k -> 0) = 4 pi (k^ k^ - 1/3) for every direction of k (Cohen and Keffer 1955)."""
    for N in (np.zeros((3, 3)), np.eye(3) / 3, np.diag([0, 0, 1.0])):
        T = DP.bulk_tensor(np.zeros((1, 3)), SC, demag=N)[0, 0, 0]
        assert np.allclose(T, 4 * np.pi * (N - np.eye(3) / 3), atol=1e-11)
    kh = np.array([1.0, 2.0, 2.0]) / 3
    T = DP.bulk_tensor(1e-4 * kh[None], SC)[0, 0, 0]
    assert np.allclose(T, 4 * np.pi * (np.outer(kh, kh) - np.eye(3) / 3), atol=1e-6)
    T1 = DP.bulk_tensor([[0.4, 1.1, -0.3]], SC, eta=1.3)
    T2 = DP.bulk_tensor([[0.4, 1.1, -0.3]], SC, eta=2.6)
    assert np.allclose(T1, T2, atol=1e-11)


# --------------------------------------------------------------------------------------------- spin waves
def test_tensor_bdg_against_bond_builder():
    """A truncated dipolar tensor entered as bonds of noncollinear.build_model gives the same H(k) as tensor_bdg
    applied to its Bloch sum (in-plane magnetization along x, field along x)."""
    lat = Lattice([1.0, 0.0], [0.0, 1.0], [[0.0, 0.0]])
    Ed, S, B = 0.3, 1.5, 2.0
    bonds = []
    for n1 in range(-3, 4):
        for n2 in range(-3, 4):
            r = np.array([n1, n2, 0.0])
            rn = np.linalg.norm(r)
            if 0 < rn <= 3.0:
                bonds.append(NC.Bond(0, 0, (n1, n2), Ed * (np.eye(3) / rn ** 3 - 3 * np.outer(r, r) / rn ** 5)))
    dirs = np.array([[1.0, 0.0, 0.0]])
    Bv = np.array([[B, 0.0, 0.0]])
    full = NC.build_model(lat, dirs, S, bonds, B=Bv)
    zero = [NC.Bond(0, 0, (1, 0), np.zeros((3, 3))), NC.Bond(0, 0, (-1, 0), np.zeros((3, 3)))]
    bare = NC.build_model(lat, dirs, S, zero, B=Bv)
    k = np.array([[0.3, -1.2], [2.0, 0.5], [0.0, 0.0]])

    def X(q):
        return np.array([[[sum(b.Jt * np.exp(1j * q @ np.array(b.R, float)) for b in bonds)]] for q in q])
    nv = np.array([NC.spherical(d) for d in dirs])
    H = bare.H(k) + DP.tensor_bdg(X(k), X(-k), X(np.zeros((1, 2))), nv, S)
    assert np.allclose(H, full.H(k), atol=1e-12)


def test_bulk_kittel_and_herring_kittel():
    """3D simple-cubic ferromagnet: the uniform mode follows Kittel for a sphere (w = h), an in-plane film
    (sqrt(h (h + w_M))) and a perpendicular film (h - w_M); small k follows Herring-Kittel."""
    S, Ed, h = 2.0, 0.05, 2.0
    wM = 4 * np.pi * Ed * S
    E = lambda k, m, N: DP.bulk_ferromagnet(k, SC, S, Ed, h, m=m, demag=N)
    assert E(np.zeros((1, 3)), [0, 0, 1], np.eye(3) / 3)[0] == pytest.approx(h, abs=1e-10)
    assert E(np.zeros((1, 3)), [1, 0, 0], np.diag([0, 0, 1.0]))[0] == pytest.approx(DP.kittel(h, wM, (0, 1, 0)), abs=1e-10)
    assert DP.kittel(h, wM, (0, 1, 0)) == pytest.approx(np.sqrt(h * (h + wM)))
    assert E(np.zeros((1, 3)), [0, 0, 1], np.diag([0, 0, 1.0]))[0] == pytest.approx(h - wM, abs=1e-10)
    ex = lambda k: 0.5 * S * np.sum(2 * (1 - np.cos(k)), axis=1)
    for th in (0.0, 0.6, np.pi / 2):
        k = 1e-3 * np.array([[np.sin(th), 0.0, np.cos(th)]])
        Ek = DP.bulk_ferromagnet(k, SC, S, Ed, h, demag=np.eye(3) / 3, exchange=ex)[0]
        ref = DP.herring_kittel(1e-3, th, h, wM, 0.5 * S, Nz=1 / 3)
        assert Ek == pytest.approx(ref, abs=1e-6)


def test_film_kittel_and_kalinikos_slavin():
    """Film of L layers magnetized in plane (x): the k = 0 mode tends to Kittel (surface layers: O(1/L)), the lowest
    mode along y (Damon-Eshbach) and along x (backward volume) follows Kalinikos-Slavin at k d < 1 for strong
    exchange (thin film)."""
    S, J, Ed, h = 5.0, -4.0, 0.01, 0.3
    wM = 4 * np.pi * Ed * S
    w0 = []
    for L in (8, 16):
        m = DP.film_ferromagnet(L, S, J, B=h, Ed=Ed)
        ev = np.linalg.eigvals(np.diag(np.r_[np.ones(L), -np.ones(L)]) @ m.H(np.zeros(2))).real
        w0.append(np.min(ev[ev > 0]))
    rich = 2 * w0[1] - w0[0]                                      # 1/L extrapolation
    assert rich == pytest.approx(DP.kittel(h, wM, (0, 1, 0)), rel=2e-4)
    L = 10
    m = DP.film_ferromagnet(L, S, J, B=h, Ed=Ed)
    eta = np.diag(np.r_[np.ones(L), -np.ones(L)])
    for phi, kv in ((np.pi / 2, [0.0, 1.0]), (0.0, [1.0, 0.0])):
        for kd in (0.2, 0.6):
            k = kd / L * np.array(kv)
            ev = np.linalg.eigvals(eta @ m.H(k)).real
            ks = DP.kalinikos_slavin(kd / L, L, h, wM, abs(J) * S, phi=phi)
            assert np.min(ev[ev > 0]) == pytest.approx(ks, rel=3e-3)


def test_add_dipolar_rejects_unstable_order():
    """Magnetization tilted out of the plane without a field to hold it: not a stationary point."""
    with pytest.raises(ValueError):
        DP.film_ferromagnet(3, 1.0, -1.0, m=(1.0, 0.0, 1.0), B=0.0, Ed=0.1)


def test_yig_parameters():
    """YIG in the lattice form of Kreisel et al. (2009): S = M_s a^3 / mu = 14.2; w_M = 4.90 GHz (gamma 4 pi M_s);
    the coarse-grained cell keeps w_M and the stiffness."""
    p1 = DP.yig_film(0.5e-6, 700.0, cell=1)
    p4 = DP.yig_film(0.5e-6, 700.0, cell=4)
    assert p1["S"] == pytest.approx(14.2, abs=0.05)
    assert p1["wM"] == pytest.approx(p1["gamma"] * 1750.0, rel=1e-9)     # mu_0 (CODATA) = 4 pi 1e-7 (1 + 5e-10)
    assert p4["wM"] == pytest.approx(p1["wM"], rel=1e-12)
    assert p4["wex"] * p4["l"] ** 2 == pytest.approx(p1["wex"] * p1["l"] ** 2, rel=1e-12)


# --------------------------------------------------------------------------------------------- backward-volume minima
def test_backward_volume_minimum_thin_film_limit():
    """Kalinikos-Slavin n = 0 along M: for k d << 1, P = kd/2 and w^2 = (h + wex k^2)(h + wex k^2 + wM (1 - kd/2)),
    whose minimum is k_min = h wM d / (4 wex (2h + wM)) (relative corrections O(k d)); E_min is a stationary point
    below Kittel."""
    h, wM, wex, d = 1.0, 2.0, 100.0, 1.0
    r = DP.backward_volume_minimum(d, h, wM, wex)
    k0 = h * wM * d / (4 * wex * (2 * h + wM))
    assert r["k_min"] == pytest.approx(k0, rel=5 * k0 * d)
    assert r["E_kittel"] == pytest.approx(np.sqrt(h * (h + wM)))
    assert 0 < r["depth"] < 0.1 and r["m_x"] > 0 and r["m_y"] > 0
    f = lambda k: DP.kalinikos_slavin(k, d, h, wM, wex, phi=0.0)
    assert f(r["k_min"] * 1.01) > r["E_min"] and f(r["k_min"] * 0.99) > r["E_min"]
    # pocket masses against an independent five-point stencil of the closed form
    s_ = 1e-2 * r["k_min"]
    E = [f(r["k_min"] + j * s_) for j in (-2, -1, 0, 1, 2)]
    d2 = (-E[0] + 16 * E[1] - 30 * E[2] + 16 * E[3] - E[4]) / (12 * s_ * s_)
    assert r["m_x"] == pytest.approx(1 / d2, rel=1e-4)


def test_lattice_pocket_matches_kalinikos_slavin():
    """YIG film, d = 49.5 nm (L = 10 and 20 coarse-grained layers, 1/L extrapolation; L = 5 still has O(1/L^2) errors
    of 5e-3 in k_min): the lattice minimum +-k_min and the mass along M against Kalinikos-Slavin (Eq. 45 neglects the
    coupling to the other thickness modes: 1e-3 level here)."""
    res = []
    for cell in (4, 2):
        p = DP.yig_film(50e-9, 1000.0, cell=cell)
        m = DP.film_ferromagnet(p["L"], p["S"], p["J"], B=p["h"], Ed=p["Ed"])
        ks = DP.backward_volume_minimum(p["d"], p["h"], p["wM"], p["wex"])
        pk = DP.pocket(m, 4 * ks["k_min"])
        res.append((pk["k_min"] * p["d"], pk["E_min"], pk["m_par"] * p["d"] ** 2, ks, p))
    ex = lambda i: 2 * res[1][i] - res[0][i]
    ks, p = res[1][3], res[1][4]
    assert ex(0) == pytest.approx(ks["k_min"] * p["d"], rel=3e-3)
    assert ex(1) == pytest.approx(ks["E_min"], rel=3e-4)
    assert ex(2) == pytest.approx(ks["m_x"] * p["d"] ** 2, rel=5e-3)
