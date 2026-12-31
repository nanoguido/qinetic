"""Matrix Wigner equation in Fourier space (engines/wigner.py): limits and identities, small grids (fast)."""
import numpy as np
import pytest
import scipy.sparse as sp

from qinetic.inputs import config as C
from qinetic.engines.kinetic import QKTGrid, linear_MM
from qinetic.engines import wigner as WG, responses as R
from qinetic.geometries import realspace as RS

HONEY = {"a1": [1.7320508075688772, 0.0], "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"]}
FM = {"model": {"name": "Owerre FM", "S": 0.5},
      "lattice": dict(HONEY, a2=[-0.8660254037844386, 1.5], spins=[1, 1]),
      "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}, {"type": "heisenberg", "J": -0.1, "shell": 2},
                      {"type": "dmi", "D": 0.1, "shell": 2}],
      "field": {"Bz": 0.1}}
AFM = {"model": {"name": "J-D honeycomb AFM", "S": 1.0},
       "lattice": dict(HONEY, a2=[0.8660254037844386, 1.5], spins=[1, -1]),
       "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": 0.2, "shell": 2}],
       "anisotropy": {"K": -0.02}}
SQUARE = {"model": {"name": "square FM", "S": 1.0},
          "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0.0, 0.0]], "names": ["A"], "spins": [1]},
          "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}],
          "field": {"Bz": 0.3}}
T, TAU = 0.4, 7.0


@pytest.fixture(scope="module")
def fm():
    return C.model_from_config(FM)


@pytest.fixture(scope="module")
def afm():
    return C.model_from_config(AFM)


def _richardson(f, q):
    """f(q) = f0 + f1 q + f2 q^2 + ...: the even part (f(q) + f(-q))/2 (non-reciprocal bands give f1 != 0), then
    Richardson -> f0 + O(q^4)."""
    fs = lambda s: 0.5 * (f(s) + f(-s))
    return (4 * fs(q) - fs(2 * q)) / 3


def _qkt_exact(g, e, a, kind):
    """kinetic first order at finite tau with the exact D N0 (divided differences in the eigenbasis of K)."""
    Vt = g.to_qp(e[0] * g.V[0] + e[1] * g.V[1])
    w = g.occ(g.L, T); wp = g.stats.docc_dE(g.L, T)
    dL = g.L[..., :, None] - g.L[..., None, :]
    same = np.abs(dL) < 1e-9
    W = np.where(same, 0.5 * (wp[..., :, None] + wp[..., None, :]),
                 (w[..., :, None] - w[..., None, :]) / np.where(same, 1.0, dL))
    DN0 = g.from_qp(W * Vt)
    return g.current(g.solve_exact(-0.5 * (g.K @ DN0 + DN0 @ g.K), 1, TAU), a, kind)


@pytest.mark.parametrize("which,kind", [("fm", "heat"), ("afm", "spin")])
def test_q0_force_drive_is_qkt_first_order(request, which, kind):
    """Luttinger drive, q -> 0: the QKT rho^(1) at finite tau (Drude, Berry and 1/tau terms) for E_T = -i q psi."""
    m = request.getfixturevalue(which)
    g = QKTGrid(m, N=12, shift=0.5)
    sol = WG.WignerSolver(WG.WignerGrid(m, N=12, shift=0.5), T, tau=TAU)
    for e in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        for a in (0, 1):
            f = lambda q: sol.solve(q * e, 0.0, "luttinger").current(a, kind) / (-1j * q)
            ref = _qkt_exact(g, e, a, kind)
            assert abs(_richardson(f, 1e-4) - ref) < 1e-7 * max(abs(ref), 1e-3)


@pytest.mark.parametrize("which,kind", [("fm", "heat"), ("afm", "spin")])
def test_first_order_in_q_is_real_gradient(request, which, kind):
    """Temperature drive: the O(q) current is kinetic.realgrad_exact (drift -(1/2){V, d_r rho}) with grad T = i q."""
    m = request.getfixturevalue(which)
    g = QKTGrid(m, N=12, shift=0.5)
    sol = WG.WignerSolver(WG.WignerGrid(m, N=12, shift=0.5), T, tau=TAU)
    for e in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        rho1 = g.realgrad_exact(T, e, TAU)[0]
        for a in (0, 1):
            f = lambda q: sol.solve(q * e, 0.0, "temperature").current(a, kind) / (1j * q)
            ref = g.current(rho1, a, kind)
            assert abs(_richardson(f, 1e-4) - ref) < 1e-7 * max(abs(ref), 1e-3)


def test_thermal_hall_with_magnetization_current_is_matsumoto_murakami(fm):
    """Local Hall coefficient from the Wigner O(q) current, plus dM_E/dT (Qin, Niu and Shi), equals the closed form of
    Matsumoto and Murakami (kinetic.linear_MM) at large tau."""
    g = QKTGrid(fm, N=16, shift=0.5)
    sol = WG.WignerSolver(WG.WignerGrid(fm, N=16, shift=0.5), T, tau=1e3)
    cxy = _richardson(lambda q: sol.solve(np.array([0, q]), 0.0, "temperature").current(0, "heat") / (1j * q), 1e-6)
    cyx = _richardson(lambda q: sol.solve(np.array([q, 0]), 0.0, "temperature").current(1, "heat") / (1j * q), 1e-6)
    hall_local = -g.cell_area * 0.5 * (cxy.real - cyx.real)
    assert hall_local == pytest.approx(R.linear(g, T, "heat", "gradient")["hall_local"], rel=1e-4)
    transport = hall_local + R.magnetization(g, T, "heat", dT=True)
    assert transport / g.cell_area == pytest.approx(linear_MM(g, T)[0], rel=1e-4)


def test_closed_ribbon_is_the_infinite_medium(fm):
    """A closed ribbon (realspace.torus_profile) with T = T0 + g sin(q y)/q is the Wigner equation at +-q on the same
    k set; the finite torus aliases d_T N0 (exponentially small in the width)."""
    Ny, Nkx, tau = 36, 8, 3.0
    yrow, rows, q = RS.torus_profile(fm, Ny, T, tau, Nkx=Nkx, kind="heat", workers=1)
    wg, qv = WG.WignerGrid.torus(fm, Nkx, Ny)
    assert qv[1] == pytest.approx(q, rel=1e-14)
    sol = WG.WignerSolver(wg, T, tau=tau)
    Ap = sol.solve(qv, 0.0, "temperature").current(0, "heat", "left", per_orbital=True)
    Am = sol.solve(-qv, 0.0, "temperature").current(0, "heat", "left", per_orbital=True)
    y = RS.Ribbon(fm, Ny, periodic=True).r[:, 1]
    orb = np.tile(np.arange(2), Ny)
    site = np.real((np.exp(1j * q * y) * Ap[orb] - np.exp(-1j * q * y) * Am[orb]) / (2j * q))
    assert np.max(np.abs(site.reshape(Ny, 2).sum(-1) - rows[1])) < 1e-6 * np.max(np.abs(rows[1]))


@pytest.mark.parametrize("gamma", [0.0, 3e-3])
def test_mermin_spin_continuity(afm, gamma):
    """Conserving relaxation: -i omega s = -i int Tr[(Q K_+ - K_- Q) N] - gamma s_dev at any (q, omega)."""
    wg = WG.WignerGrid(afm, N=10, shift=0.5)
    sol = WG.WignerSolver(wg, T, tau=4.0, conserved=[("spin", gamma)])
    for q, om in (([0.03, 0.05], 0.0), ([0.2, -0.1], 0.02)):
        st = sol.solve(np.array(q), om, "temperature")
        c = st.ctx
        w = wg.nambu * wg.meas[:, None, None]
        div = np.sum(w * np.swapaxes(wg.Q @ c.p["K"] - c.m["K"] @ wg.Q, -1, -2) * st.N)
        lhs = -1j * om * st.density("spin")
        rhs = -1j * div - gamma * st.density("spin", deviation=True)
        Jq = abs(q[0] * st.current(0, "spin")) + abs(q[1] * st.current(1, "spin"))     # scale of the divergence
        assert abs(lhs - rhs) < 1e-10 * max(abs(div), Jq, abs(st.density("spin")) * max(om, gamma)) + 1e-15


def test_injection_uniform_limit(afm):
    """A uniform spin injection relaxes only through gamma_s: s(q = 0) = chi / gamma_s."""
    wg = WG.WignerGrid(afm, N=10, shift=0.5)
    gamma = 2e-3
    sol = WG.WignerSolver(wg, T, tau=4.0, conserved=[("spin", gamma)])
    s = sol.solve(np.zeros(2), 0.0, "injection:spin").density("spin")
    chi = wg.nambu * np.sum(wg.meas[:, None, None] * np.swapaxes(wg.Q, -1, -2) * wg.X_chemical("spin", T))
    assert s == pytest.approx(chi / gamma, rel=1e-10)


def test_workers_identical(fm):
    sol = WG.WignerSolver(WG.WignerGrid(fm, N=10, shift=0.5), T, tau=TAU, conserved=[("heat", 0.01)])
    qs = np.array([[0.0, 0.1], [0.05, 0.02], [0.1, 0.0], [-0.07, 0.03]])
    obs = (("current", 0, "heat"), ("density", "heat"), ("mu", "heat"))
    a = sol.responses(qs, 0.3, "temperature", obs, workers=1)
    b = sol.responses(qs, 0.3, "temperature", obs, workers=4)
    assert np.array_equal(a, b)
    old = WG.PAR_MIN
    WG.PAR_MIN = 1                                     # force the k blocks of one solve onto the pool
    try:
        st1 = sol.solve(qs[1], 0.3, workers=1)
        st4 = sol.solve(qs[1], 0.3, workers=4)
    finally:
        WG.PAR_MIN = old
    assert np.array_equal(st1.N, st4.N)


def test_matrix_collision_diagonal_is_rta(afm):
    """A diagonal full operator (with the parallel-transport gauge at k +- q/2) reproduces the relaxation rates."""
    wg = WG.WignerGrid(afm, N=8, shift=0.5)
    P = wg.P * wg.d
    rta = WG.WignerSolver(wg, T, tau=4.0)
    mat = WG.WignerSolver(wg, T, populations=WG.MatrixCollision(np.eye(P) / 4.0))
    for q in ([0.1, 0.05], [0.0, 0.3]):
        a, b = rta.solve(np.array(q), 0.01), mat.solve(np.array(q), 0.01)
        for f in (lambda s: s.current(0, "spin"), lambda s: s.density("spin"), lambda s: s.current(1, "heat")):
            assert abs(f(a) - f(b)) < 1e-10 * max(abs(f(a)), 1e-12)


def test_single_band_full_operator_is_boltzmann():
    """One band: the Wigner populations are the Boltzmann equation in Fourier space with the exact energy difference,
    for a non-diagonal, number-conserving collision operator (and its sparse form)."""
    m = C.model_from_config(SQUARE)
    wg = WG.WignerGrid(m, N=12, shift=0.5)
    rng = np.random.default_rng(1)
    P = wg.P
    Wm = np.abs(rng.normal(size=(P, P))) * 0.02
    Wm = 0.5 * (Wm + Wm.T)
    Cm = np.diag(Wm.sum(1)) - Wm + 0.05 * np.eye(P)                 # elastic-like plus a weak non-conserving rate
    for Cop in (Cm, sp.csr_matrix(Cm)):
        sol = WG.WignerSolver(wg, T, populations=WG.MatrixCollision(Cop))
        q, om = np.array([0.3, -0.2]), 0.05
        st = sol.solve(q, om, "temperature")
        eps = lambda k: np.real(wg.K(k)[:, 0, 0])
        dE = eps(wg.k + q / 2) - eps(wg.k - q / 2)
        y = np.diagonal(sol._mixed(st.ctx, wg.X_temperature(T)), axis1=-2, axis2=-1)[:, 0]
        g = np.linalg.solve(Cm + np.diag(-1j * om + 1j * dE), Cm @ y)
        assert np.allclose(st.Nt[:, 0, 0], g, rtol=1e-10, atol=1e-14)
        gd = WG.diagonal_boltzmann(sol, q, om, (Cm @ y)[:, None])
        assert np.allclose(gd[:, 0], g, rtol=1e-10, atol=1e-14)


def test_match_states_round_trip(afm):
    wg = WG.WignerGrid(afm, N=6, shift=0.5)
    idx = WG.match_states(wg, wg.k + wg.lattice.b1, wg.base["L"][:, 0])
    assert np.array_equal(idx, np.arange(wg.P) * wg.d)


# ====================================================================== full (Born-Markov + Gilbert) collision operator
from qinetic import parallel                                                   # noqa: E402
from qinetic.engines import impurity as IM, lifetimes as LT, spacetime as ST   # noqa: E402

SIG = 0.3


def _pop_block(C, P, d):
    return np.einsum("kmmlnn->kmln", C.reshape(P, d, d, P, d, d))


def test_full_population_block_is_lifetimes(afm):
    """q = 0: the population block of the full operator (Born impurities + Gilbert) is the Lifetimes operator C of
    the same channels on the same states, entry by entry; the coherence self-rate is (Gamma_m + Gamma_n)/2 (from the
    population diagonal, which already contains the forward term) plus the forward (k' = k) in-scattering difference
    pi delta_sigma(0) m sum_ch n V0^2 (W_mm - W_nn)^2, W = T^-1 eta U T (an O(1/P) term)."""
    N, alpha = 6, 0.01
    wg = WG.WignerGrid(afm, N=N, shift=0.5)
    chs = IM.site_impurities(afm, 0.05, 0.5)
    fc = WG.FullCollision(wg, chs, sigma=SIG, alpha=alpha)
    sol = WG.WignerSolver(wg, T, coherences=fc)
    P, d = wg.P, wg.d
    C = fc.matrix(sol.context(np.zeros(2)))
    Cp = _pop_block(C, P, d).reshape(P * d, P * d)
    st = LT.grid_states(afm, N, (0.0, np.inf), SIG, shift=0.5, cutoff=8.0)
    life = LT.Lifetimes(st, dict({c.name: c for c in chs}, gilbert=LT.GilbertDamping(alpha)))
    ik, nb = st.grid[2], st.grid[3]
    Ls = np.where(np.any(np.abs(st.u) > 0, axis=1), st.E, -st.E)
    idx = ik * d + np.argmin(np.abs(wg.base["L"][ik] - Ls[:, None]), axis=1)
    assert len(np.unique(idx)) == P * d
    ref = np.asarray(life.operator())
    ours = Cp[np.ix_(idx, idx)]
    assert np.max(np.abs(ours - ref)) < 1e-10 * np.max(np.abs(ref))
    C6 = C.reshape(P, d, d, P, d, d)
    g = np.real(np.einsum("kmmkmm->km", C6))
    coh = np.real(C6[np.arange(P), 0, 1, np.arange(P), 0, 1])
    Ti, Tm = wg.base["Ti"], wg.base["T"]
    fwd = 0.0
    for ch in chs:
        Wd = np.real(np.diagonal(Ti @ (wg.eta[:, None] * ch.U) @ Tm, axis1=-2, axis2=-1))
        fwd = fwd + np.pi / (np.sqrt(2 * np.pi) * SIG) * ch.nV2 * wg.meas[0] * (Wd[:, 0] - Wd[:, 1]) ** 2
    assert np.max(np.abs(coh - 0.5 * (g[:, 0] + g[:, 1]) - fwd)) < 1e-10 * np.max(g)


def test_gilbert_ferromagnet_is_coherence_rta(fm):
    """Unit metric, uniform alpha: the full LLG operator is diagonal on the eigenbasis, C = alpha (L_+m + L_-n), i.e.
    exactly the relaxation-time rates of RelaxationRates(alpha) with CoherenceRTA, at any q and omega."""
    wg = WG.WignerGrid(fm, N=8, shift=0.5)
    a = 0.03
    full = WG.WignerSolver(wg, T, coherences=WG.FullCollision(wg, alpha=a))
    rta = WG.WignerSolver(wg, T, populations=WG.RelaxationRates(alpha=a))
    for q, om, drive in (([0.1, 0.05], 0.01, "luttinger"), ([0.0, 0.2], 0.0, "temperature")):
        x, y = full.solve(np.array(q), om, drive), rta.solve(np.array(q), om, drive)
        assert np.max(np.abs(x.N - y.N)) < 1e-11 * np.max(np.abs(y.N))


@pytest.mark.parametrize("which", ["fm", "afm"])
def test_full_operator_conserves_spin_at_any_q(request, which):
    """Site impurities conserve the local spin density: sum_k Tr[Q C[X]] = 0 for any X (no Gilbert), at any q
    (intermediate states of out- and in-scattering on the same shifted k set: the trace of a commutator)."""
    m = request.getfixturevalue(which)
    wg = WG.WignerGrid(m, N=6, shift=0.5)
    fc = WG.FullCollision(wg, IM.site_impurities(m, 0.05, 0.5), sigma=SIG)
    sol = WG.WignerSolver(wg, T, coherences=fc)
    rng = np.random.default_rng(3)
    for q in (np.zeros(2), 2 * wg.lattice.b1 / 6, np.array([0.07, -0.04])):
        ctx = sol.context(q)
        X = rng.normal(size=(wg.P, wg.d, wg.d)) + 1j * rng.normal(size=(wg.P, wg.d, wg.d))
        CX = fc.apply(ctx, X)
        F = sol._charge_functional(ctx, "spin")
        scale = wg.nambu * np.sum(wg.meas[:, None, None] * np.abs(CX))
        assert abs(F(CX)) < 1e-12 * scale


def test_full_operator_dissipative_and_hermitian(fm):
    """Unit metric, q = 0: C maps Hermitian density matrices to Hermitian ones and Re eig(C) >= 0 (impurities +
    Gilbert): the Born-Markov operator with a positive (Gaussian) energy kernel is dissipative."""
    wg = WG.WignerGrid(fm, N=6, shift=0.5)
    fc = WG.FullCollision(wg, IM.site_impurities(fm, 0.05, 0.5), sigma=SIG, alpha=0.01)
    ctx = WG.WignerSolver(wg, T, coherences=fc).context(np.zeros(2))
    rng = np.random.default_rng(4)
    X = rng.normal(size=(wg.P, wg.d, wg.d)) + 1j * rng.normal(size=(wg.P, wg.d, wg.d))
    X = X + _dagger_t(X)
    CX = fc.apply(ctx, X)
    assert np.max(np.abs(CX - _dagger_t(CX))) < 1e-12 * np.max(np.abs(CX))
    ev = np.linalg.eigvals(fc.matrix(ctx))
    assert np.min(ev.real) > -1e-10 * np.max(np.abs(ev))


def _dagger_t(X):
    return np.conj(np.swapaxes(X, -1, -2))


def test_full_workers_identical(afm):
    wg = WG.WignerGrid(afm, N=6, shift=0.5)
    fc = WG.FullCollision(wg, IM.site_impurities(afm, 0.05, 0.5), sigma=SIG, alpha=0.01)
    sol = WG.WignerSolver(wg, T, coherences=fc)
    qs = np.array([[0.0, 0.1], [0.05, 0.02], [0.1, 0.0]])
    obs = (("current", 0, "spin"), ("density", "spin"))
    a = sol.responses(qs, 0.02, "temperature", obs, workers=1)
    b = sol.responses(qs, 0.02, "temperature", obs, workers=4)
    assert np.array_equal(a, b)
    ctx = sol.context(qs[1])
    with parallel.blas_threads(1):
        fc1 = WG.FullCollision(wg, IM.site_impurities(afm, 0.05, 0.5), sigma=SIG, workers=1)
        fc4 = WG.FullCollision(wg, IM.site_impurities(afm, 0.05, 0.5), sigma=SIG, workers=4)
        assert np.array_equal(fc1.matrix(ctx), fc4.matrix(ctx))


def test_relaxon_solve_is_direct(afm):
    """MatrixCollision from a symmetric (C, W): the relaxon solve (engines.spacetime decomposition) equals the
    direct solve of the population matrix."""
    wg = WG.WignerGrid(afm, N=6, shift=0.5)
    n = wg.P * wg.d
    rng = np.random.default_rng(5)
    W = 0.5 + rng.random(n)
    G = 0.05 * rng.random(n) + 0.02
    C = ST.conserving_relaxation(W, G, "number") + np.diag(0.01 * W)
    mr = WG.MatrixCollision.from_linear_boltzmann(C, W, np.arange(n), n, method="relaxon")
    md = WG.MatrixCollision.from_linear_boltzmann(C, W, np.arange(n), n, method="direct")
    a = WG.WignerSolver(wg, T, populations=mr).solve(np.array([0.1, -0.05]), 0.03, "temperature")
    b = WG.WignerSolver(wg, T, populations=md).solve(np.array([0.1, -0.05]), 0.03, "temperature")
    assert np.max(np.abs(a.Nt - b.Nt)) < 1e-11 * np.max(np.abs(b.Nt))


def _spacetime_pair(fm, N=8, gamma=0.3, alpha=0.02):
    """FM grid, the same number-conserving relaxation + Gilbert-like decay on the populations for the Wigner equation
    (MatrixCollision.from_spacetime) and engines.spacetime; source and density weights of a spin injection."""
    wg = WG.WignerGrid(fm, N=N, shift=0.5)
    L = wg.base["L"]
    W = -wg.stats.docc_dE(L, T).ravel()
    C = ST.conserving_relaxation(W, gamma, "number") + np.diag(W * 2 * alpha * np.abs(L.ravel()))
    stb = ST.SpaceTimeBoltzmann(C, W, wg.band_velocities().reshape(-1, 2), tol=0.0, w_floor=0.0, workers=1)
    pops = WG.MatrixCollision.from_spacetime(stb, np.arange(wg.P * wg.d), wg.P * wg.d)
    b0 = wg.base
    b = np.real(np.diagonal(b0["Ti"] @ wg.X_chemical("spin", T) @ b0["T"], axis1=-2, axis2=-1)).ravel()
    qn = wg.band_charges(wg.Q)
    o = (wg.nambu * wg.meas[:, None] * qn).ravel() * W
    return wg, stb, pops, o, b


def test_linear_drift_is_spacetime_boltzmann(fm):
    """drift='linear', same population operator: the Wigner chi(q, omega) of a spin injection is the space-time
    Boltzmann response of engines.spacetime to round-off, diffusive to ballistic (q l ~ 0.01 .. 10) and at finite
    omega; so are D_eff(q)."""
    wg, stb, pops, o, b = _spacetime_pair(fm)
    sol = WG.WignerSolver(wg, T, populations=pops, drift="linear")
    s = np.array([1e-3, 0.03, 0.3, 1.0, 3.0])
    qs = np.outer(s, [0.6, 0.8])
    for om in (0.0, 0.05):
        ref = stb.response(o, b, qs, [om], method="relaxon")[:, 0]
        ours = sol.responses(qs, om, "injection:spin", (("density", "spin"),), workers=1)[:, 0]
        assert np.max(np.abs(ours - ref) / np.abs(ref)) < 1e-10
    De = stb.effective_diffusion(o, b, s, direction=[0.6, 0.8])
    chi0 = sol.solve(np.zeros(2), 0.0, "injection:spin").density("spin").real
    chiq = sol.responses(qs, 0.0, "injection:spin", (("density", "spin"),), workers=1)[:, 0].real
    D_w = (De["chi_s"] / chiq - De["chi_s"] / chi0) / s ** 2
    assert np.allclose(D_w, De["D_eff"], rtol=1e-8)


def test_schur_projection_is_full_solve(afm):
    """Nakajima-Zwanzig: populations with the coherence self-energy (Schur complement) give the full solution."""
    wg = WG.WignerGrid(afm, N=6, shift=0.5)
    fc = WG.FullCollision(wg, IM.site_impurities(afm, 0.05, 0.5), sigma=SIG, alpha=0.01)
    a = WG.WignerSolver(wg, T, coherences=fc).solve(np.array([0.05, 0.1]), 0.02, "temperature")
    b = WG.WignerSolver(wg, T, coherences=fc.schur()).solve(np.array([0.05, 0.1]), 0.02, "temperature")
    assert np.max(np.abs(a.Nt - b.Nt)) < 1e-10 * np.max(np.abs(a.Nt))


def test_onsager_populations_exact_coherences_alpha_squared(fm):
    """Spin-heat Onsager reciprocity dj^Q/d(grad mu_s) = T dj^s/d(grad T): exact (to the O(q^4) of the q steps) with
    the coherences pinned; with coherences the local-equilibrium drive breaks it at O(alpha^2), identically for the
    full Gilbert operator and for relaxation-time coherences.
    N = 12: the pinned residual is the k quadrature of the broadened elastic shell (impurities only; Gilbert alone
    5e-12): sigma = 0.3 gives 7e-6, 5e-8, 5e-10 at N = 6, 9, 12; it falls with larger sigma (2e-7 at N = 6,
    sigma = 0.6)."""
    wg = WG.WignerGrid(fm, N=12, shift=0.5)
    e = np.array([1.0, 0.0])

    def ons(sol, q=1e-4):
        v = {s: (sol.solve(s * e, 0.0, "chemical_potential:spin").current(0, "heat") / (1j * s),
                 sol.solve(s * e, 0.0, "temperature").current(0, "spin") / (1j * s)) for s in (q, -q, 2 * q, -2 * q)}
        f = lambda i, s: 0.5 * (v[s][i] + v[-s][i])
        return ((4 * f(0, q) - f(0, 2 * q)) / (T * (4 * f(1, q) - f(1, 2 * q)))).real - 1

    fc = WG.FullCollision(wg, IM.site_impurities(fm, 0.05, 0.5), sigma=SIG, alpha=0.01)
    assert abs(ons(WG.WignerSolver(wg, T, coherences=fc.pinned()))) < 1e-8
    o = [ons(WG.WignerSolver(wg, T, coherences=WG.FullCollision(wg, alpha=a))) for a in (0.01, 0.005)]
    rta = WG.RelaxationRates(alpha=0.01)
    assert abs(o[0] / ons(WG.WignerSolver(wg, T, populations=rta, coherences=WG.CoherenceRTA(rta))) - 1) < 1e-8
    assert abs(o[0] / o[1] - 4.0) < 0.04          # 4 (1 + O(alpha^2)): 3.982 at alpha = 0.02 / 0.01 (N = 12)
