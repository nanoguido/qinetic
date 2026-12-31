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
