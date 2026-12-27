"""Shift and injection currents of fermions (engines.photogalvanic): sum rule for r_{nm;a} against finite differences
in a parallel-transport gauge, gauge invariance, the Rice-Mele closed form, the C3v pattern of gapped graphene and
the quantized circular photogalvanic effect of a Weyl node (de Juan et al., Nat. Commun. 8, 15995 (2017))."""
import numpy as np
import pytest

from qinetic.engines import photogalvanic as PG
from qinetic.inputs import config as C


def rice_mele(t=1.0, dl=0.3, De=0.5):
    """A at x = 0, B at x = 1/2; d = (2t cos k/2, -2 dl sin k/2, De) in the position gauge."""
    return PG.BlochTable({(0,): [[De, t + dl], [t + dl, -De]], (1,): [[0, 0], [t - dl, 0]],
                          (-1,): [[0, t - dl], [0, 0]]}, [[1.0]], [[0.0], [0.5]])


def rice_mele_closed(k, w, t=1.0, dl=0.3, De=0.5, broadening=0.02):
    """sigma^{xxx}(w) = (q^3/8) int dk d.(d' x d'')/|d|^3 delta(2|d| - w),  d.(d' x d'') = -t dl De / 2."""
    d = np.sqrt(2 * (t ** 2 + dl ** 2) + De ** 2 + 2 * (t ** 2 - dl ** 2) * np.cos(k))
    g = -t * dl * De / 2 / d ** 3
    dk = 2 * np.pi / len(k)
    return np.array([np.sum(g * np.exp(-0.5 * ((2 * d - om) / broadening) ** 2)) / (np.sqrt(2 * np.pi) * broadening)
                     for om in w]) * dk / 8


def random_table(seed=3, n=3):
    rng = np.random.default_rng(seed)
    H = {}
    for R in [(1, 0), (0, 1), (1, 1), (2, -1)]:
        M = 0.3 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
        H[R] = M; H[(-R[0], -R[1])] = M.conj().T
    M = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    H[(0, 0)] = M + M.conj().T + np.diag([-2.0, 0.0, 2.0])
    return PG.BlochTable(H, [[1.0, 0.0], [0.4, 1.1]], rng.uniform(-0.5, 0.5, size=(n, 2)))


def test_sum_rule_matches_finite_differences():
    tb = random_table()
    for k in ([0.3, -1.1], [2.0, 0.7]):
        bq = PG.band_quantities(tb, np.array([k]))
        rd = PG.covariant_r(bq)[:, :, 0]
        for a in (0, 1):
            fd = PG.covariant_r_fd(tb, k, a)
            for b in (0, 1):
                off = ~np.eye(3, dtype=bool)
                scale = np.max(np.abs(rd[a, b][off]))
                assert np.max(np.abs(rd[a, b][off] - fd[b][off])) < 1e-6 * scale


def test_gauge_invariance_of_the_integrands():
    """Random U(1) phases of the eigenvectors change r_nm and r_{nm;a} by e^{i(th_m - th_n)}, the products
    r^b_mn r^c_{nm;a} not at all."""
    tb = random_table(5)
    k = np.array([[0.4, 0.9]])
    bq = PG.band_quantities(tb, k)
    th = np.array([0.3, 2.1, -1.2])
    ph = np.exp(1j * (th[None, :] - th[:, None]))                         # element (n, m): e^{i(th_m - th_n)}
    bq2 = dict(bq, v=bq["v"] * ph, w=bq["w"] * ph, r=bq["r"] * ph)
    r1, r2 = PG.covariant_r(bq), PG.covariant_r(bq2)
    for a in (0, 1):
        for b in (0, 1):
            p1 = np.swapaxes(bq["r"][b], -1, -2) * r1[a, b]
            p2 = np.swapaxes(bq2["r"][b], -1, -2) * r2[a, b]
            assert np.allclose(p1, p2, atol=1e-12)


def test_rice_mele_shift_current_closed_form():
    tb = rice_mele()
    N = 2000
    w = np.linspace(2.2, 4.2, 9)
    r = PG.shift_current(tb, w, mu=0.0, N=N, shift=0.5, broadening=0.05, components=["xxx"])
    k = 2 * np.pi * (np.arange(N) + 0.5) / N
    ref = rice_mele_closed(k, w, broadening=0.05)
    assert np.allclose(r["sigma"]["xxx"], ref, rtol=1e-8, atol=1e-12 * np.max(np.abs(ref)))
    flip = PG.shift_current(rice_mele(De=-0.5), w, N=N, shift=0.5, broadening=0.05, components=["xxx"])
    assert np.allclose(flip["sigma"]["xxx"], -r["sigma"]["xxx"], atol=1e-12)


def test_shift_sum_rule():
    """int dw sigma(w) = the delta-free integral (broadened delta, all transitions well above w = 0)."""
    tb = rice_mele()
    w = np.linspace(0.0, 8.0, 4001)
    r = PG.shift_current(tb, w, N=400, shift=0.5, broadening=0.05, components=["xxx"])
    trap = getattr(np, "trapezoid", None) or np.trapz
    assert abs(trap(r["sigma"]["xxx"], w) - r["integrated"]["xxx"]) < 1e-6 * abs(r["integrated"]["xxx"])


def _gapped_graphene(De):
    cfg = {"model": {"hamiltonian": "quadratic", "statistics": "fermi"}, "lattice": {"type": "honeycomb"},
           "onsite": [{"site": 0, "eps": De}, {"site": 1, "eps": -De}],
           "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]}],
           "charges": {"charge": [1, 1]}}
    return PG.BlochTable.from_model(C.model_from_config(cfg))


def test_gapped_graphene_c3v_pattern():
    w = np.array([1.2, 2.0, 3.0])
    r = PG.shift_current(_gapped_graphene(0.5), w, N=48, broadening=0.1)
    s = r["sigma"]
    big = np.max(np.abs(s["yyy"]))
    assert big > 1e-3
    for c in ("xxx", "xyy", "yxy", "yyx"):
        assert np.max(np.abs(s[c])) < 1e-10 * big                       # mirror x -> -x
    for c in ("yxx", "xxy", "xyx"):
        assert np.allclose(s[c], -s["yyy"], atol=1e-10 * big)          # C3
    r2 = PG.shift_current(_gapped_graphene(-0.5), w, N=48, broadening=0.1, components=["yyy"])
    assert np.allclose(r2["sigma"]["yyy"], -s["yyy"], atol=1e-10 * big)


def weyl_pair(lam=0.5):
    """H = sin kx sx + sin ky sy + (2 - cos kx - cos ky + cos kz) sz + lam sin kz: nodes at kz = +-pi/2 with
    energies +-lam; at kz = +pi/2 the Jacobian of d is diag(1, 1, -1): Chern number of the lower band -1."""
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0, -1.0]) + 0j
    I = np.eye(2)
    H = {(0, 0, 0): 2 * sz}
    for e, s in (((1, 0, 0), sx), ((0, 1, 0), sy)):
        H[e] = s / 2j - sz / 2
        H[tuple(-x for x in e)] = -s / 2j - sz / 2
    H[(0, 0, 1)] = sz / 2 + lam * I / 2j
    H[(0, 0, -1)] = sz / 2 - lam * I / 2j
    return PG.BlochTable(H, np.eye(3), np.zeros((2, 3)))


@pytest.mark.parametrize("N", [56])
def test_weyl_cpge_quantization(N):
    """Gaussian frequency window (w0 = 0.8, width 0.1) inside the Pauli window 0 < w < 4 lam: exact quantization of the
    window average; mu at the node at kz = +pi/2."""
    tb = weyl_pair(0.5)
    r = PG.injection_current(tb, [0.8], mu=0.5, T=0.0, N=N, shift=0.5, box=([0, 0, np.pi / 2], 1.0),
                             broadening=0.1)
    ref = PG.cpge_quantum(1.0, -1)
    assert abs(r["trace"][0] - ref) < 2e-3 * abs(ref)
