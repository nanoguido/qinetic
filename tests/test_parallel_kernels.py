"""Every kernel parallelized with qinetic.parallel.pmap gives the serial result with workers=4 (rtol 1e-12; the blocks
do not depend on the number of workers, so in practice the numbers are bitwise equal)."""
import numpy as np
import pytest

from qinetic import parallel
from qinetic.engines import ac_response as AC
from qinetic.engines import bethe_salpeter as BS
from qinetic.engines import channels as CH
from qinetic.engines import extrinsic_nonlinear as EX
from qinetic.engines import impurity as IM
from qinetic.engines import lifetimes as LT
from qinetic.engines import magnon_interactions as MI
from qinetic.engines.kinetic import QKTGrid

from test_ac_response import square_afm
from test_afm_quartic import honeycomb_cfg


def same(a, b, rtol=1e-12):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    scale = max(float(np.max(np.abs(a))), 1e-300)
    assert np.max(np.abs(a - b)) <= rtol * scale


@pytest.fixture(scope="module")
def hc():
    return MI.AntiferromagnetQuartic.from_config(honeycomb_cfg())


def test_afm_process_matrix_and_rates(hc):
    st = LT.grid_states(hc.quadratic_model(), 6, (0, np.inf), 0.3, shift=0.5)
    K1 = hc.process_matrix(st, 0.7, 0.3, workers=1, block=4)
    K4 = hc.process_matrix(st, 0.7, 0.3, workers=4, block=4)
    same(K1, K4)
    ks, bands = st.k[:5], st.band[:5]
    opts = dict(n_q=6, n_kp=12)
    same(hc.rates(ks, bands, 0.7, workers=1, **opts), hc.rates(ks, bands, 0.7, workers=4, **opts))


def test_four_magnon_channel_rates(hc):
    st = LT.grid_states(hc.quadratic_model(), 6, (0, np.inf), 0.3, shift=0.0)
    opts = dict(n_q=6, n_kp=12)
    r1 = CH.FourMagnonChannel(hc, 0.7, rate_options=opts, workers=1).rates(st)
    r4 = CH.FourMagnonChannel(hc, 0.7, rate_options=opts, workers=4).rates(st)
    same(r1, r4)


def test_susceptibility_pole_sums(monkeypatch):
    monkeypatch.setattr(AC, "_MIN_PARALLEL", 0)                    # force the pool on a small grid
    S = 0.5
    g = QKTGrid(square_afm(kappa=0.01, S=S), N=24, shift=0.5)
    fl = square_afm(S=S, vertex=True)
    w = np.linspace(0.5, 4.5, 97)
    inter = AC.square_afm_b1g_ladder(fl, S, 1.0, 0.01)
    res = {}
    for nw in (1, 4):
        monkeypatch.setenv("QKT_WORKERS", str(nw))
        res[nw] = AC.susceptibility(g, w, 0.0, fl, gamma=0.05, interaction=inter)
    for key in ("chi", "pair", "chi_interacting", "chi_bare"):
        same(res[1][key], res[4][key])
    # one denominator matrix for all columns = the former one-column pole sums
    L = np.linspace(-3, 3, 501)
    X = np.cos(3 * L) + 1j * np.sin(L) ** 2
    ref = 0.7 * np.array([np.sum(X / (L - x - 0.05j)) for x in w])
    same(AC._pole_sum(L, X, w, 0.05, 0.7), ref, rtol=1e-12)


def _dense_cumulative(E, g, cell_area, nu):
    """The former dense evaluation of triangle_cumulative (every triangle at every level)."""
    n1, n2 = E.shape[0] - 1, E.shape[1] - 1
    A = 0.5 * cell_area
    out = np.zeros((g.shape[0], len(nu)))
    for t in (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))):
        Ev = np.stack([E[i:i + n1, j:j + n2].ravel() for i, j in t], -1)
        Gv = np.stack([g[:, i:i + n1, j:j + n2].reshape(g.shape[0], -1) for i, j in t], -1)
        o = np.argsort(Ev, -1)
        Ev = np.take_along_axis(Ev, o, -1)
        Gv = np.take_along_axis(Gv, np.broadcast_to(o[None], Gv.shape), -1)
        e1, e2, e3 = Ev[:, 0], Ev[:, 1], Ev[:, 2]
        g1, g2, g3 = Gv[..., 0], Gv[..., 1], Gv[..., 2]
        full = A * (g1 + g2 + g3) / 3
        for s, x in enumerate(nu):
            with np.errstate(divide="ignore", invalid="ignore"):
                lo, hi, above = (e1 < x) & (x <= e2), (e2 < x) & (x <= e3), x > e3
                t21 = np.where(lo, (x - e1) / (e2 - e1), 0.0)
                t31 = np.where(lo | hi, (x - e1) / (e3 - e1), 0.0)
                t32 = np.where(hi, (x - e2) / (e3 - e2), 0.0)
            c_lo = (g1 + (g1 + t21 * (g2 - g1)) + (g1 + t31 * (g3 - g1))) / 3
            c_hi = (g3 + (g1 + t31 * (g3 - g1)) + (g2 + t32 * (g3 - g2))) / 3
            val = np.where(lo, A * t21 * t31 * c_lo, 0.0) + np.where(hi, full - A * (1 - t31) * (1 - t32) * c_hi, 0.0) \
                + np.where(above, full, 0.0)
            out[:, s] += val.sum(-1)
    return out


def test_triangle_cumulative_sparse_and_parallel():
    P = MI.Patch(np.zeros(2), np.array([np.pi, 0.0]), np.array([0.0, np.pi]), 30)
    V = P.vertices()
    E = np.sqrt(1 - (0.5 * (np.cos(V[..., 0]) + np.cos(V[..., 1]))) ** 2)
    E[3, 4] = E[3, 5]                                                 # a degenerate edge
    g = np.stack([np.cos(V[..., 0]) - np.cos(V[..., 1]), np.ones_like(E), np.sin(V[..., 0]) ** 2])
    nu = np.sin(0.5 * np.pi * np.linspace(0, 1, 301)) * 1.01
    nu = np.sort(np.r_[nu, E[3, 4], E[0, 0]])                         # levels exactly at vertex energies
    cell = P.area() / P.n ** 2
    ref = _dense_cumulative(E, g, cell, nu)
    same(BS.triangle_cumulative(E, g, cell, nu), ref, rtol=1e-13)
    a = BS.triangle_cumulative(E, g, cell, nu, block=97, workers=1)
    b = BS.triangle_cumulative(E, g, cell, nu, block=97, workers=4)
    same(a, b)
    same(a, ref, rtol=1e-13)


def test_exciton_berry_curvature_corners():
    X = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=2.0, valley=1)
    F = BS.FiniteMomentumExcitons(X, N=12, n_phi=8)
    o1 = F.berry_curvature([0.2, 0.0], workers=1, rng=np.random.default_rng(3))
    o4 = F.berry_curvature([0.2, 0.0], workers=4, rng=np.random.default_rng(3))
    same(o1[0], o4[0], rtol=1e-10)                                     # phase of a product of overlaps
    same(o1[1], o4[1])


def test_extrinsic_superoperator_rows():
    H, dH = IM.dirac_hamiltonian(1.0, 0.3)
    k, w = EX.polar_grid(0.3, 0.9, 6, 8)
    b = EX.Bands.continuum(H, dH, k, w)
    coll = EX.BornCollisions(b, [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(0.05))], 0.05)
    X = b.dT_N0(0.3)[0]
    X = X + 0.2j * (b.V[0] @ X - X @ b.V[1])
    for q in ([0.0, 0.0], [2e-3, -1e-3]):
        S1, r1 = coll.superoperator(q, workers=1, block=5)
        S4, r4 = coll.superoperator(q, workers=4, block=5)
        same(S1, S4)
        if r1 is not None:
            same(r1, r4)
        a = (S1 @ b.to_qp(X).reshape(-1)).reshape(X.shape)
        c = b.to_qp(coll.apply_q(X, q))
        assert np.max(np.abs(a - c)) < 1e-12 * np.max(np.abs(c))


def test_poles_channels_in_one_pass(monkeypatch):
    monkeypatch.setattr(AC, "_MIN_PARALLEL", 0)
    rng = np.random.default_rng(7)
    E = 3000
    L = rng.uniform(-4, 4, E)
    G = rng.uniform(0.01, 0.1, E)
    num = rng.standard_normal((4, E)) + 1j * rng.standard_normal((4, E))
    lab = rng.integers(0, 3, E)
    P = AC.Poles(L, G, num, {"drude": lab == 0, "interband": lab == 1, "pair": lab == 2}, 0.3)
    w = np.linspace(-5, 5, 77)
    one = P.evaluate_channels(w, workers=1)
    four = P.evaluate_channels(w, workers=4)
    for k in ("total", "drude", "interband", "pair"):
        same(one[k], four[k])
        ref = P.evaluate(w) if k == "total" else P.evaluate(w, P.channels[k])
        same(one[k], ref, rtol=1e-12)


def _small_dirac(n_r=6, n_phi=8):
    H, dH = IM.dirac_hamiltonian(1.0, 0.3)
    k, w = EX.polar_grid(0.3, 0.9, n_r, n_phi)
    return EX.Bands.continuum(H, dH, k, w)


def test_extrinsic_apply_field_correction_and_cauchy_points():
    b = _small_dirac()
    ch = [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(0.05))]
    coll = EX.BornCollisions(b, ch, 0.05)
    X = b.dT_N0(0.3)[0]
    X = X + 0.2j * (b.V[0] @ X - X @ b.V[1])
    same(coll.apply_q(X, [1e-3, 2e-3], workers=1, block=7), coll.apply_q(X, [1e-3, 2e-3], workers=4, block=7))
    for fs in (True, False):
        a = coll.field_correction_equilibrium(0.3, [1.0, 0.5], fermi_surface=fs, workers=1)
        c = coll.field_correction_equilibrium(0.3, [1.0, 0.5], fermi_surface=fs, workers=4, block=5)
        same(a, c)
    ex = EX.ExtrinsicNonlinear(b, ch, 0.05, n_cauchy=6)
    # the workers factorize with one BLAS thread; so does this process here, so that the LU round-off is the same.
    # (With threaded BLAS here the second-order coefficients of this small model, ~1e-11, differ by ~1e-13: LU
    # round-off of the solutions carried through the Cauchy sums, not the bookkeeping of the points.)
    with parallel.blas_threads(1):
        r1 = ex.run([0.3], ("heat",), ("rta", "full"), workers=1)
    r4 = ex.run([0.3], ("heat",), ("rta", "full"), workers=4)
    for v in ("rta", "full"):
        for part in ("first", "second"):
            same(np.stack([r1[v][0.3]["heat"][part][mm] for mm in (-2, -1, 0)]),
                 np.stack([r4[v][0.3]["heat"][part][mm] for mm in (-2, -1, 0)]))


def test_photogalvanic_chunks():
    from qinetic.engines import photogalvanic as PG
    from test_photogalvanic import random_table
    tab = random_table()
    w = np.linspace(0.5, 6.0, 23)
    for f in (PG.shift_current, PG.shift_tensor, PG.injection_current):
        a = f(tab, w, mu=0.0, T=0.1, N=14, chunk=17, workers=1)
        c = f(tab, w, mu=0.0, T=0.1, N=14, chunk=17, workers=4)
        for key, val in a.items():
            if key == "omega":
                continue
            if isinstance(val, dict):
                for kk in val:
                    np.testing.assert_array_equal(val[kk], c[key][kk])
            else:
                np.testing.assert_array_equal(val, c[key])


def test_torque_band_quantities_chunks():
    from qinetic.engines import torques as TQ
    lat = TQ.rashba_lattice(1.0, 0.3, 0.5, (0, 0, 1))
    g = TQ.bz_grid(lat, 40)
    ops = {"jx": ("velocity", 0)}
    for gamma in (None, 0.03):
        a = TQ.response(lat, g, ops, -2.5, 0.02, gamma=gamma, chunk=20000, workers=1)
        c = TQ.response(lat, g, ops, -2.5, 0.02, gamma=gamma, chunk=20000, workers=4)
        for key in a["jx"]:
            assert a["jx"][key] == c["jx"][key]


def test_exciton_berry_curvatures_batch():
    X = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=2.0, valley=1)
    F = BS.FiniteMomentumExcitons(X, N=12, n_phi=8)
    Qs = [[0.0, 0.0], [0.2, 0.0], [0.5, 0.1]]
    om, en = F.berry_curvatures(Qs, workers=4)
    for i, Q in enumerate(Qs):
        o, e = F.berry_curvature(Q, workers=1)
        same(om[i], o, rtol=1e-10)
        same(en[i], e)


def test_impurity_pair_rates_rows_and_sparse_operator():
    from test_impurity import _qwz
    st = LT.grid_states(_qwz(), 24, (-0.1, 0.1), sigma=0.05)
    ch = IM.ImpurityChannel(np.eye(2), 1.0, 0.2, offsets=np.array([[0.0, 0.0], [1.0, 0.0]]), orbitals=[0, 1])
    W = ch.pair_rates(st)
    idx = np.arange(3, st.P, 5)
    same(ch.pair_rates_rows(st, idx), W[idx], rtol=1e-13)
    ch.chunk_rows = 16
    S1 = ch.sparse_operator(st, workers=1).toarray()
    S4 = ch.sparse_operator(st, workers=4).toarray()
    same(S1, S4)
    same(S1, ch.operator(st), rtol=1e-12)
