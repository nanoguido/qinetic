"""Stationary and Redfield forms of the Born collision integral (engines/extrinsic_nonlinear.py, BORN FORMS) and the
fourth-order (a + b) skew rates: the superoperators against a direct pair-by-pair evaluation, the forms agree on
populations, the massive-Dirac anomalous Hall conductivity against N. A. Sinitsyn et al., PRB 75, 045315 (2007)
(whole omega^(4a) in the stationary form, (c) = 1/3 of it in the Redfield form, restored by fourth=True), and the
band insulator: the stationary form cancels the Fermi-sea terms of the first-order response (R. B. Atencia, D. Xiao
and D. Culcer, PRB 108, L201115 (2023)), the Redfield form does not."""
import numpy as np
import pytest

from qinetic.engines import extrinsic_electric as EE
from qinetic.engines import extrinsic_nonlinear as EX
from qinetic.engines import impurity as IM
from qinetic.engines import wigner as WG

from test_extrinsic_electric import _insulator

DELTA, E0, WS, SIG, NV2 = 0.3, 0.7, 0.04, 0.03, 0.05
CH = [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(NV2))]
HALL = lambda L: 0.5 * (L[0, 1] - L[1, 0])                                   # noqa: E731


class _Window:
    """d_T N0 replaced by a normalized Gaussian window at E0 (shell kernel, as tutorials 67 and 72)."""
    name = "fermi"

    @staticmethod
    def occ_dT(L, T):
        return np.exp(-0.5 * ((L - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS), np.zeros_like(L)

    @staticmethod
    def occ(L, T):
        return np.zeros_like(L)

    @staticmethod
    def docc_dE(L, T):
        return -_Window.occ_dT(L, T)[0]


def _dirac(n_r, n_phi, sig=SIG):
    H, dH = IM.dirac_hamiltonian(1.0, DELTA)
    span = 4 * WS + 6 * sig
    k, w = EX.polar_grid(np.sqrt((E0 - span) ** 2 - DELTA ** 2), np.sqrt((E0 + span) ** 2 - DELTA ** 2), n_r, n_phi)
    return EX.Bands.continuum(H, dH, k, w, stats=_Window())


def _sinitsyn():
    Es = np.linspace(E0 - 6 * WS, E0 + 6 * WS, 2001)
    wt = np.exp(-0.5 * ((Es - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS) * (Es[1] - Es[0])
    return {k: float(np.sum(wt * v)) for k, v in IM.dirac_closed_forms(Es, DELTA, 1.0, NV2, 0.0).items()}


def _direct_stationary(c, X, q):
    """J_q[X] of the stationary form pair by pair (module text: t1 ... t4 with I o on the whole products), in the
    position-including basis (a continuum model: the periodic one)."""
    b = c.b
    k, m = b.k, b.meas
    kp, km = k + 0.5 * q, k - 0.5 * q
    e0, ep, em = c._eig_pi(k), c._eig_pi(kp), c._eig_pi(km)
    W = lambda A, B: c._W(0, A, B)                                           # noqa: E731
    mul = lambda A, B: np.matmul(A, B)                                       # noqa: E731
    t1 = EX._pair_loop(m, W(kp, k), c._Y(e0, em, mul(W(k, kp), X[None])))
    t4 = EX._pair_loop(m, c._Y(ep, e0, mul(X[:, None], W(km, k))), W(k, km))
    t2 = EX._pair_loop(m, W(kp, kp), c._Y(ep, em, mul(X[:, None], W(km, km))))
    t3 = EX._pair_loop(m, c._Y(ep, em, mul(W(kp, kp), X[None])), W(km, km))
    return -c.channels[0].nV2 * (t1 - t2 - t3 + t4)


@pytest.mark.parametrize("q", [(0.0, 0.0), (0.02, -0.03)])
def test_stationary_superoperator_is_direct(q):
    """The stationary superoperator (q = 0 fast path and finite-q rows) equals the direct evaluation; at q = 0 the
    two forms agree on the population columns and differ on the coherence columns; the number is conserved."""
    b = _dirac(6, 8)
    c = EX.BornCollisions(b, CH, SIG, form="stationary")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(b.P, 2, 2)) + 1j * rng.normal(size=(b.P, 2, 2))
    q = np.asarray(q)
    ref = b.to_qp(_direct_stationary(c, X, q))
    S = c.superoperator(q)[0]
    ours = (S @ b.to_qp(X).reshape(-1)).reshape(ref.shape)
    assert np.max(np.abs(ours - ref)) < 1e-12 * np.max(np.abs(ref))
    if not np.any(q):
        R = EX.BornCollisions(b, CH, SIG, form="redfield").superoperator()[0]
        pop = np.tile(np.eye(2, dtype=bool).ravel(), b.P)
        assert np.max(np.abs(S[:, pop] - R[:, pop])) < 1e-13 * np.max(np.abs(R))
        assert np.max(np.abs(S[:, ~pop] - R[:, ~pop])) > 0.1 * np.max(np.abs(R[:, ~pop]))
        Jx = (S @ b.to_qp(X).reshape(-1)).reshape(b.P, 2, 2)
        assert abs(np.sum(b.meas * np.trace(Jx, axis1=1, axis2=2))) < 1e-13 * np.max(np.abs(Jx))


def test_stationary_finite_q_is_continuous():
    b = _dirac(6, 8)
    c = EX.BornCollisions(b, CH, SIG, form="stationary")
    S0 = c.superoperator()[0]
    d = [np.max(np.abs(c.superoperator(np.array([h, 0.3 * h]))[0] - S0)) for h in (1e-3, 1e-4)]
    assert 8 < d[0] / d[1] < 12 and d[1] < 1e-3 * np.max(np.abs(S0))


def test_dirac_anomalous_hall_is_sinitsyn():
    """Thermal window drive, massive Dirac fermions, white noise: the stationary form (default) gives
    int + sj + adist + sk(4a) of Sinitsyn et al.; its Born ladder is the whole omega^(4a).  The Redfield form keeps the
    ladder part (c), 1/3 of it; fourth=True adds the (a + b) rates (2/3) and gives the same total.  Tolerance: the
    Gaussian delta (sigma = 0.03) shifts the total by -1.8e-3 (O(sigma^2), tutorial 67 extrapolates it)."""
    b = _dirac(40, 24)
    cf = _sinitsyn()
    tot = cf["int"] + cf["sj"] + cf["adist"] + cf["sk4"]
    out = {}
    for key, kw in (("stationary", {}), ("redfield", dict(form="redfield", fourth=False)),
                    ("redfield+4", dict(form="redfield"))):
        lp = EX.ExtrinsicNonlinear(b, CH, SIG, **kw).linear_parts(1.0, "number")
        s = float(np.sign(lp["drude"][0, 0]))
        out[key] = {k: s * HALL(v) for k, v in lp.items()}
    assert abs(out["stationary"]["total0"] / tot - 1) < 2.5e-3
    assert abs(out["redfield+4"]["total0"] / tot - 1) < 2.5e-3
    assert abs(out["stationary"]["total0"] / out["redfield+4"]["total0"] - 1) < 1e-4
    assert np.isclose(out["stationary"]["skew"], cf["sk4"], rtol=1e-2)
    assert np.isclose(out["redfield"]["skew"], cf["sk4"] / 3, rtol=1e-2)
    assert np.isclose(out["redfield+4"]["skew4ab"], 2 * cf["sk4"] / 3, rtol=1e-2)
    pred = (tot - 2 * cf["sk4"] / 3) / tot
    assert np.isclose(out["redfield"]["total0"] / tot, pred, rtol=2.5e-3)
    # the stationary form moves the anomalous distribution from J1 into the feedback of the intrinsic coherence
    st = out["stationary"]
    assert abs(st["adist"]) < 2e-3 * abs(cf["adist"])
    assert np.isclose(st["coherence"], cf["adist"], rtol=5e-3)


def test_dirac_electric_sea_terms_stationary():
    """Electric drive on an annulus (smooth Fermi step): in the stationary form the Fermi-sea J_E[N0] (kept by
    default) and the feedback of the intrinsic coherence add up to Sinitsyn's anomalous distribution; with the Fermi
    level in the gap (annulus in the empty band) they cancel and the intrinsic coherence current is left."""
    from test_extrinsic_nonlinear import _dirac_window_bands
    span = 4 * WS + 6 * SIG
    cf = _sinitsyn()
    lp = EX.ExtrinsicNonlinear(_dirac_window_bands(E0, E0 - span, E0 + span, WS), CH, SIG).linear_parts(
        1.0, "number", drive="electric")
    assert np.isclose(HALL(lp["adist"]) + HALL(lp["coherence"]), cf["adist"], rtol=5e-3)
    assert np.isclose(HALL(lp["skew"]), cf["sk4"], rtol=1e-2)
    ins = EX.ExtrinsicNonlinear(_dirac_window_bands(0.0, 0.55, 0.85, WS), CH, SIG).linear_parts(
        1.0, "number", drive="electric")
    assert abs(HALL(ins["total0"]) / HALL(ins["intrinsic"]) - 1) < 2e-3


def test_insulator_first_order_is_clean():
    """Band insulator (tests/test_extrinsic_electric.py) with Born disorder: stationary form with the Fermi-sea terms
    (interband drift, interband J_E[N0]): the tau^0 Hall conductivity is the clean value up to O(sigma^2) and the
    symmetric off-diagonal part vanishes (Keldysh: engines.keldysh, tutorial 72); the Redfield form leaves a spurious
    current 50 times the clean value."""
    b = _insulator(14)
    ch = [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(0.1))]
    res = {}
    for key, sig, form in (("st15", 0.15, "stationary"), ("st10", 0.1, "stationary"), ("rf", 0.1, "redfield")):
        lp = EE.ElectricNonlinear(b, ch, sig, form=form).linear_parts(1.0, "number", drive="electric",
                                                                      fermi_surface=False)
        L = lp["total0"]
        res[key] = (HALL(L) - HALL(lp["intrinsic"]), 0.5 * (L[0, 1] + L[1, 0]), HALL(lp["adist"]))
    clean_scale = abs(res["st10"][2])                       # the size of either Fermi-sea term (they cancel)
    assert abs(res["rf"][0]) > 0.5 * clean_scale
    assert abs(res["st10"][0]) < 1e-2 * clean_scale and abs(res["st10"][1]) < 2e-3 * clean_scale
    assert 1.7 < res["st15"][0] / res["st10"][0] < 2.8               # O(sigma^2): (3/2)^2 = 2.25


def test_full_collision_fourth_scales_as_square():
    """FullCollision(fourth=True): the (a + b) block is momentum local and scales as (n V0^2)^2 under scaled(s)."""
    b = _dirac(4, 6)
    H, dH = IM.dirac_hamiltonian(1.0, DELTA)
    wg = WG.WignerGrid.continuum(H, dH, b.k, b.meas, stats=_Window())
    f0 = WG.FullCollision(wg, CH, sigma=SIG)
    f4 = WG.FullCollision(wg, CH, sigma=SIG, fourth=True)
    sol = WG.WignerSolver(wg, 1.0, coherences=f4)
    ctx = sol.context(np.zeros(2))
    C0, C4 = f0.matrix(ctx), f4.matrix(ctx)
    D4 = C4 - C0
    assert np.max(np.abs(D4)) > 1e-6 * np.max(np.abs(C0))
    assert np.allclose(f4.scaled(2.0).matrix(ctx), 2 * C0 + 4 * D4, rtol=0, atol=1e-12 * np.max(np.abs(C0)))
