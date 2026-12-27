"""Born-approximation quantum kinetics of the second-order thermal response (engines/extrinsic_nonlinear.py): the
collision superoperator against its direct application, the relaxation-time limit against engines.responses, the
golden-rule rates against engines.lifetimes, the side jump of the linear response against the semiclassical theory
(engines.impurity), a ferromagnet in BdG form against the number-conserving basis, PT selection rules, disorder
scaling, the Cauchy extraction of the powers of tau and the massive-Dirac closed forms (Sinitsyn et al. 2007)."""
import os

import numpy as np
import pytest

from qinetic.engines import extrinsic_nonlinear as EX
from qinetic.engines import impurity as IM
from qinetic.engines import lifetimes as LT
from qinetic.engines import responses as RS
from qinetic.engines.kinetic import QKTGrid
from qinetic.inputs import config as C

T = 0.7
SIG = 0.3
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _afm(bdg=False, D=0.3):
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    with open(os.path.join(ROOT, "tutorials", "47_microscopic_lifetimes", "input.toml"), "rb") as f:
        cfg = tomllib.load(f)
    cfg["model"] = dict(cfg["model"], bdg=bdg)
    cfg["interaction"][1]["D"] = D
    return C.model_from_config(cfg)


def _fm(bdg):
    c = {"model": {"name": "honeycomb FM", "S": 1.0, "bdg": bdg},
         "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [-0.8660254037844386, 1.5],
                     "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, 1]},
         "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}, {"type": "dmi", "D": 0.2, "shell": 2}],
         "anisotropy": {"K": [-0.1, -0.3]}, "field": {"Bz": 0.0}}
    return C.model_from_config(c)


@pytest.fixture(scope="module")
def afm_setup():
    model = _afm()
    g = QKTGrid(model, N=9)
    b = EX.Bands.from_grid(g)
    chs = IM.site_impurities(model, 0.02, 0.4, 0.4)
    return model, g, b, chs, EX.ExtrinsicNonlinear(b, chs, SIG, n_cauchy=10)


def test_superoperator_matches_direct_application(afm_setup):
    _, _, b, _, ex = afm_setup
    X = b.dT_N0(T)[0]
    X = X + 0.2j * (b.V[0] @ X - X @ b.V[1])
    for q in ([0.0, 0.0], [2e-3, 0.0], [1e-3, -1.5e-3]):
        Sq = ex.coll.superoperator(q)[0]
        a = (Sq @ b.to_qp(X).reshape(-1)).reshape(X.shape)
        c = b.to_qp(ex.coll.apply_q(X, q))
        assert np.max(np.abs(a - c)) < 1e-12 * np.max(np.abs(c)), q
    J0X = (ex.J0 @ b.to_qp(X).reshape(-1)).reshape(X.shape)
    assert abs(np.sum(b.meas * np.trace(J0X, axis1=1, axis2=2))) < 1e-14 * np.max(np.abs(J0X))   # particle number


def test_born_rates_match_lifetimes(afm_setup):
    model, g, _, chs, ex = afm_setup
    st = LT.grid_states(model, 9, (0.0, np.inf), SIG, cutoff=8.0)
    life = LT.Lifetimes(st, {c.name + str(i): c for i, c in enumerate(chs)})
    tg = life.on_grid(life.transport_times(False), fill=0.0)
    ours = ex.tau.reshape(g.L.shape)
    assert np.allclose(ours[tg > 0], tg[tg > 0], rtol=1e-10)


@pytest.mark.parametrize("observable", ["heat", "spin"])
def test_relaxation_time_limit_is_responses(afm_setup, observable):
    """Variant 'rta' with the Born tau_n(k): every power of tau equals responses.second_order(tau=tau_n(k))."""
    _, g, _, _, ex = afm_setup
    tau = ex.tau.reshape(g.L.shape)
    ours = ex.coefficients([T], (observable,), ("rta",))["rta"][T][observable]
    ref = RS.second_order(g, T, observable, "gradient", tau=tau)["tau"]
    # spin: the relaxation-time spin current vanishes at every order (PT: alpha and beta magnons degenerate, with
    # opposite S^z and equal Born tau); both sides are round-off (1e-12), so the floor is absolute
    for n in (2, 1, 0):
        scale = max(np.max(np.abs(ref[n])), 1e-6 * np.max(np.abs(ref[2])), 1e-2)
        assert np.max(np.abs(ours[n] - ref[n])) < 1e-8 * scale, n


def test_magnetization_curl_is_tau1_tensor(afm_setup):
    _, g, _, _, _ = afm_setup
    tau = 3.0 + np.cos(g.k[..., 0])[..., None] * np.ones(g.L.shape)
    v = np.stack([np.real(np.diagonal(g.to_qp(g.V[a]), axis1=-2, axis2=-1)) for a in (0, 1)])
    for o in ("heat", "spin"):
        assert np.allclose(EX.magnetization_curl(g, T, o, tau[None] * v), RS.tau1_magnetization_tensor(g, T, o, tau),
                           rtol=1e-12, atol=1e-15)


def test_cauchy_extraction_is_converged(afm_setup):
    _, _, b, chs, ex = afm_setup
    a = ex.coefficients([T], ("heat",), ("full",))["full"][T]["heat"]
    ex2 = EX.ExtrinsicNonlinear(b, chs, SIG, n_cauchy=14, radius=0.5 * ex.radius)
    c = ex2.coefficients([T], ("heat",), ("full",))["full"][T]["heat"]
    for n in (2, 0):
        assert np.max(np.abs(a[n] - c[n])) < 1e-8 * np.max(np.abs(a[n]))


def test_pt_selection_and_disorder_scaling(afm_setup):
    """PT (impurities on both sublattices): no tau^1 heat current, a tau^1 spin current; tau^0 independent of the
    concentration (Gaussian disorder), tau^2 proportional to 1/n_i^2."""
    model, _, b, _, ex = afm_setup
    r = ex.coefficients([T], ("heat", "spin"), ("full",))["full"][T]
    assert np.max(np.abs(r["heat"][1])) < 1e-8 * np.max(np.abs(r["heat"][0]))
    assert np.max(np.abs(r["spin"][1])) > 1e-3 * np.max(np.abs(r["heat"][0]))
    ex2 = EX.ExtrinsicNonlinear(b, IM.site_impurities(model, 0.04, 0.4, 0.4), SIG, n_cauchy=10)
    r2 = ex2.coefficients([T], ("heat",), ("full",))["full"][T]["heat"]
    assert np.allclose(r2[0], r["heat"][0], rtol=1e-7, atol=1e-9 * np.max(np.abs(r["heat"][0])))
    assert np.allclose(r2[2], r["heat"][2] / 4, rtol=1e-7)


def test_linear_side_jump_is_semiclassical(afm_setup):
    """Linear spin Nernst response: the disorder-induced interband coherence (side-jump velocity) equals the
    semiclassical side jump of impurity.BogoliubovImpurityTransport (spin counted with the opposite sign there)."""
    model, _, _, chs, ex = afm_setup
    lp = ex.linear_parts(T, "spin")
    sc = IM.BogoliubovImpurityTransport(model, 9, chs, (0.0, np.inf), SIG, cutoff=8.0).tensors(T, "spin")
    hall = lambda L: 0.5 * (L[0, 1] - L[1, 0])
    assert np.isclose(-hall(lp["side_jump"]), sc["hall"]["side_jump"], rtol=1e-6)
    assert np.allclose(lp["drude"], 0 * lp["drude"], atol=1e-12 * abs(sc["drude"][0, 0]) + 1e-14)   # spin: no drude
    lh = ex.linear_parts(T, "heat")
    sh = IM.BogoliubovImpurityTransport(model, 9, chs, (0.0, np.inf), SIG, cutoff=8.0).tensors(T, "heat")
    assert np.allclose(lh["drude"], sh["drude"], rtol=1e-6)


def test_fm_bdg_equals_number_conserving():
    out = {}
    for bdg in (False, True):
        model = _fm(bdg)
        g = QKTGrid(model, N=7, shift=0.5)
        ex = EX.ExtrinsicNonlinear(EX.Bands.from_grid(g), IM.site_impurities(model, 0.02, 0.4, 0.4), SIG,
                                   n_cauchy=10)
        out[bdg] = ex.coefficients([T], ("heat",), ("full",))["full"][T]["heat"]
    # tau^0 is built from J2 = (J_h - 2 J_0 + J_-h) / h^2: round-off eps / h^2 ~ 3e-11 of the collision scale,
    # ~1e-7 of the tau^0 current; 1e-6 is that floor, not a loosened physics tolerance
    for n in (2, 1, 0):
        assert np.max(np.abs(out[True][n] - out[False][n])) < 1e-6 * np.max(np.abs(out[False][n])) + 1e-12, n


def test_finite_difference_step_and_pair_channels(afm_setup):
    """The coordinate-shift terms J1, J2 do not depend on the difference step, and the particle-hole (pair) channels
    of the BdG delta are closed: with them the tail of the broadened delta breaks number conservation and the
    nearly singular kinetic operator amplifies it into a step-dependent, C3-breaking tau^0 current."""
    _, _, b, chs, ex = afm_setup
    assert ex.coll.pair_free
    r = ex.coefficients([T], ("heat",), ("full", "rta"))
    a, scale = r["full"][T]["heat"][0], np.max(np.abs(r["rta"][T]["heat"][0]))
    c = EX.ExtrinsicNonlinear(b, chs, SIG, h=1e-3, n_cauchy=10).coefficients([T], ("heat",), ("full",))
    # measured against the intrinsic size: at T = 0.7 the full tau^0 current is a near cancellation (module text)
    assert np.max(np.abs(c["full"][T]["heat"][0] - a)) < 1e-3 * scale


def test_dirac_side_jump_closed_form():
    """Massive Dirac fermions, white noise, energy-resolved kernel (Gaussian window at E0): the disorder-induced
    coherence gives sigma^sj of Sinitsyn et al., PRB 75, 045315 (2007), Eq. (58), and the populations sigma_xx."""
    Delta, E0, ws, sig = 0.3, 0.7, 0.04, 0.03

    class Window:
        name = "fermi"

        @staticmethod
        def occ_dT(L, T):
            return np.exp(-0.5 * ((L - E0) / ws) ** 2) / (np.sqrt(2 * np.pi) * ws), np.zeros_like(L)

    H, dH = IM.dirac_hamiltonian(1.0, Delta)
    span = 4 * ws + 6 * sig
    k, w = EX.polar_grid(np.sqrt((E0 - span) ** 2 - Delta ** 2), np.sqrt((E0 + span) ** 2 - Delta ** 2), 40, 24)
    b = EX.Bands.continuum(H, dH, k, w, stats=Window())
    ex = EX.ExtrinsicNonlinear(b, [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(0.05))], sig)
    lp = ex.linear_parts(1.0, "number")
    Es = np.linspace(E0 - 6 * ws, E0 + 6 * ws, 2001)
    wt = np.exp(-0.5 * ((Es - E0) / ws) ** 2) / (np.sqrt(2 * np.pi) * ws) * (Es[1] - Es[0])
    cf = IM.dirac_closed_forms(Es, Delta, 1.0, 0.05, 0.0)
    hall = lambda L: 0.5 * (L[0, 1] - L[1, 0])
    assert np.isclose(lp["drude"][0, 0], np.sum(wt * cf["sigma_xx"]), rtol=2e-2)
    assert np.isclose(hall(lp["side_jump"]), np.sum(wt * cf["sj"]), rtol=2e-2)
