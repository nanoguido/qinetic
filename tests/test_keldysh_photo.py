"""Second-order Keldysh photocurrent, engines/keldysh.py (photocurrent, ju_wip_photo, pole_integral): the analytic
energy integrals against quadrature, the gauge identity K(0) = 0, the real-current symmetry, the Fermi-surface / sea
split, workers, the clean limit against the Sipe-Shkrebtii shift current of engines.photogalvanic, the injection
(1/Gamma) limit, and the conversion of ju_WIP's triangle tensors into a current."""
import os

import numpy as np
import pytest
from scipy.integrate import quad

from qinetic import config as C
from qinetic.engines import keldysh as KE
from qinetic.engines import photogalvanic as PG

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RICE_MELE = os.path.join(ROOT, "tutorials", "43_photogalvanic_shift_injection", "input.toml")


@pytest.fixture(scope="module")
def rm():
    return PG.BlochTable.from_model(C.model_from_config(C.load(RICE_MELE)))


def _quad(poles, mu):
    f = lambda e: np.prod([1.0 / (e - z) for z in poles])                # noqa: E731
    kw = dict(limit=800, epsabs=1e-14, epsrel=1e-12)
    edges = [-np.inf] + sorted({z.real for z in poles if z.real < mu}) + [mu]     # split at the peaks
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi > lo:
            tot += quad(lambda e: f(e).real, lo, hi, **kw)[0] + 1j * quad(lambda e: f(e).imag, lo, hi, **kw)[0]
    return tot


@pytest.mark.parametrize("poles,mu", [
    ((0.3 - 0.1j, -0.5 - 0.2j), 0.1), ((0.3 - 0.1j, 0.7 + 0.05j), 1.2), ((0.2 - 0.05j, 0.2 - 0.05j + 1e-6), 0.6),
    ((0.3 - 0.1j, -0.5 - 0.2j, 0.9 - 0.1j), 0.1), ((0.3 - 0.1j, -0.5 - 0.2j, 0.3 + 0.1j), 0.4),
    ((0.3 - 0.02j, 0.3 - 0.02j, 0.3 + 1e-7 - 0.02j), 1.0),                    # a cluster of three retarded poles
    ((0.3 - 0.02j, 0.31 - 0.02j, 0.3 - 0.02j), -0.4), ((0.3 - 0.02j, 0.3 + 0.02j, -1.1 - 0.02j), 0.2),
    ((0.5 + 0.2j, 0.9 + 0.1j, 0.7 - 0.3j), 0.7)])
def test_pole_integrals_against_quadrature(poles, mu):
    z = [np.complex128(x) for x in poles]
    assert np.isclose(KE.pole_integral(mu, *z), _quad(z, mu), rtol=1e-7, atol=1e-10)


def test_three_pole_integral_is_continuous_at_the_cluster_threshold():
    """The series (cluster) and the recursion agree where the switch happens."""
    base = 0.2 - 0.03j
    mu = 0.9
    u = abs(mu - base)
    for frac in (0.149, 0.151):
        d = frac * u
        a = KE.pole_integral(mu, base - d, base, base + d)
        b = _quad([base - d, base, base + d], mu)
        assert np.isclose(a, b, rtol=1e-9)


def test_gauge_identity_and_the_velocity_triangle(rm):
    """K(omega -> 0) = 0 with all vertices (a static A is a pure gauge); the triangle gives no sigma^xxx here."""
    ks = KE.KSpace.from_table(rm, N=(200, 1), shift=0.5)
    full = KE.photocurrent(ks, [0.0, 2.8], 0.0, 0.1, components=["xxx"])
    para = KE.photocurrent(ks, [0.0, 2.8], 0.0, 0.1, components=["xxx"], vertices="paramagnetic")
    Kf, Kp = full["K"][0, 0, :, 0], para["K"][0, 0, :, 0]
    assert abs(Kf[0]) < 1e-10 * abs(Kf[1])
    Kp1 = para["chi"][0, 0, 1, 0] / full["chi"][0, 0, 1, 0]
    assert abs(Kp[0]) < 1e-10 * abs(Kf[1]) and abs(Kp1) < 1e-10


def test_reality_split_and_workers(rm):
    ks = KE.KSpace.from_table(rm, N=(300, 1), shift=0.5)
    tb = PG.BlochTable({R: M for R, M in zip(rm.Rs, rm.mats)}, rm.lattice, rm.positions + np.array([[0, 0], [0, 0.2]]))
    k2 = KE.KSpace.from_table(tb, N=(12, 12), shift=0.5)
    comps = ["xxy", "xyx", "yxx", "yyy", "xyy"]
    r1 = KE.photocurrent(k2, [1.3, 2.9], [0.0, 0.8], [0.05, 0.2], components=comps, workers=1, chunk=40)
    r4 = KE.photocurrent(k2, [1.3, 2.9], [0.0, 0.8], [0.05, 0.2], components=comps, workers=4, chunk=40)
    assert np.array_equal(r1["chi"], r4["chi"])
    assert np.allclose(r1["surface"] + r1["sea"], r1["chi"], rtol=1e-12, atol=1e-14)
    assert np.allclose(r1["paramagnetic"] + r1["diamagnetic"], r1["chi"], rtol=1e-12, atol=1e-14)
    c = lambda x: KE.photo_component(r1, "chi", x)                          # noqa: E731
    assert np.allclose(c("xxy"), np.conj(c("xyx")), rtol=1e-10, atol=1e-14)   # chi^{acb} = conj chi^{abc}
    assert np.max(np.abs(c("yyy").imag)) < 1e-12 * np.max(np.abs(c("yyy")))
    r = KE.photocurrent(ks, [2.5], 0.0, 0.05, components=["xxx"])
    assert abs(r["chi"][0, 0, 0, 0].imag) < 1e-12 * abs(r["chi"][0, 0, 0, 0])


def test_clean_limit_is_the_sipe_shkrebtii_shift_current(rm):
    """Gamma -> 0: chi^xxx / 2 -> sigma^xxx of engines.photogalvanic with a Lorentzian of half width 2 Gamma."""
    N, G = 4000, 0.03
    ks = KE.KSpace.from_table(rm, N=(N, 1), shift=0.5)
    w = np.array([2.2, 2.8, 3.4])
    chi = KE.photocurrent(ks, w, 0.0, G, components=["xxx"])["chi"][0, 0, :, 0]
    sig = PG.shift_current(rm, w, mu=0.0, N=(N, 1), shift=0.5, broadening=2 * G, kind="lorentzian",
                           components=["xxx"])["sigma"]["xxx"]
    assert np.allclose(chi.real / 2, sig, rtol=0.1)
    assert np.all(np.sign(chi.real) == np.sign(sig))


def test_finite_temperature_tends_to_zero_temperature(rm):
    ks = KE.KSpace.from_table(rm, N=(400, 1), shift=0.5)
    r0 = KE.photocurrent(ks, [2.6], 0.0, 0.1, components=["xxx"])["chi"]
    rT = KE.photocurrent(ks, [2.6], 0.0, 0.1, components=["xxx"], T=1e-3, n_T=16)["chi"]
    assert np.allclose(rT, r0, rtol=1e-6)


def test_injection_current_grows_as_one_over_two_gamma():
    """Massive Dirac-like two-band lattice with circular light: 2 Gamma chi -> eta of engines.photogalvanic
    (Lorentzian 2 Gamma), the circular (imaginary antisymmetric) part, on a Weyl node of tutorial 43."""
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0, -1.0]) + 0j
    lam = 0.5
    H = {(0, 0, 0): 2 * sz, (0, 0, 1): sz / 2 + lam * np.eye(2) / 2j, (0, 0, -1): sz / 2 - lam * np.eye(2) / 2j}
    for e, sg in (((1, 0, 0), sx), ((0, 1, 0), sy)):
        H[e] = sg / 2j - sz / 2; H[tuple(-x for x in e)] = -sg / 2j - sz / 2
    wy = PG.BlochTable(H, np.eye(3), np.zeros((2, 3)))
    G = 0.02
    k, w = KE.lorentzian_spherical_grid(0.4, G, 50, 10, 10, k_max=1.0, center=(0, 0, np.pi / 2))
    ks = KE.KSpace.from_table(wy, k=k, weights=w)
    X = KE.photocurrent(ks, 0.8, lam, G, components=["zxy", "zyx"])["chi"][0, 0, 0]
    eta = PG.injection_current(wy, [0.8], mu=lam, k=k, weights=w, broadening=2 * G, kind="lorentzian")["eta"][0]
    ours = 2 * G * 0.5 * (X[0] - X[1])
    ref = 0.5 * (eta[2, 0, 1] - eta[2, 1, 0])
    assert abs(ours.imag / ref.imag - 1) < 0.08


def test_ju_wip_tensors_convert_to_the_velocity_triangle(rm):
    """chi_para^{pqs} = (i q^3 / 2 pi)(P_psq - conj P_pqs) with ju_WIP's P (surf + sea, already / omega^2)."""
    tb = PG.BlochTable({R: M for R, M in zip(rm.Rs, rm.mats)}, rm.lattice, 0 * rm.positions)
    ks = KE.KSpace.from_table(tb, N=(10, 10), shift=0.5)
    comps = ["xxx", "xxy", "xyx", "yxy"]
    ju = KE.ju_wip_photo(ks, [1.1, 2.7], [0.0, 0.5], [0.05, 0.3], components=comps + ["yyx"])
    P = ju["surf"] + ju["sea"]
    para = KE.photocurrent(ks, [1.1, 2.7], [0.0, 0.5], [0.05, 0.3], components=comps, vertices="paramagnetic")
    idx = {c: i for i, c in enumerate(ju["components"])}
    for i, c in enumerate(comps):
        psq = c[0] + c[2] + c[1]
        conv = 1j / (2 * np.pi) * (P[..., idx[psq]] - np.conj(P[..., idx[c]]))
        assert np.allclose(para["chi"][..., i], conv, rtol=1e-11, atol=1e-14)


def test_ju_wip_photoc_kernel_single_k_point():
    """The vectorized photoC kernel against the loop of src/photo.f90 at one k point."""
    rng = np.random.default_rng(3)
    n = 3
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); H = A + A.conj().T
    V = [rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(2)]
    V = [x + x.conj().T for x in V]
    ks = KE.KSpace(lambda k: (H[None], [V[0][None], V[1][None]]), np.zeros((1, 2)), 1.0)
    E, U = np.linalg.eigh(H)
    v = np.array([U.conj().T @ x @ U for x in V])
    occ = (E < 0.1).astype(float)
    om, eta = 0.7, 0.05
    ref = np.zeros((2, 2, 2), complex)
    for a in range(n):
        for m in range(n):
            for l_ in range(n):
                if l_ == a:
                    continue
                den = sum(1.0 / ((E[a] - E[m] - 1j * eta) * (E[a] - E[l_] + s * om - 1j * eta)) for s in (1, -1))
                ref += (occ[l_] - occ[a]) * den * np.einsum("a,b,c->cab", v[:, a, l_], v[:, l_, m], v[:, m, a])
    got = KE.ju_wip_photoc(ks, om, 0.1, eta)[0, 0, 0]
    assert np.allclose(got, ref, rtol=1e-12, atol=1e-14)


def test_continuum_without_second_derivatives_needs_paramagnetic():
    ks = KE.KSpace.continuum(lambda k: np.zeros((len(k), 2, 2)), lambda k, a: np.zeros((len(k), 2, 2)),
                             np.zeros((1, 2)), 1.0)
    with pytest.raises(ValueError):
        KE.photocurrent(ks, 1.0, 0.0, 0.1, components=["xxx"])
