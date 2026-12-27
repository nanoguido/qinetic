"""Microscopic lifetimes (engines/lifetimes.py): Gilbert damping of ferro- and antiferromagnetic magnons against the
damped linearized LLG equation, Bogoliubov (Neel antiferromagnet) states and Born rates in the reduced and in the BdG
basis, normal processes in the Callaway model against Callaway's formula, and the mode-resolved tau_n(k) in
responses.linear / second_order (backward compatible; against the Boltzmann sums)."""
import numpy as np
import pytest

from qinetic.engines import impurity as IM
from qinetic.engines import lifetimes as LT
from qinetic.engines import responses as RS
from qinetic.engines.kinetic import QKTGrid
from qinetic.inputs import config as C


def _afm(bdg=False, D=0.3, K=-0.1):
    """Neel antiferromagnet on the honeycomb lattice (examples/afm_honeycomb.toml, the paper's system)."""
    cfg = {"model": {"name": "Neel AFM", "S": 1.0, "bdg": bdg},
           "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [0.8660254037844386, 1.5],
                       "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, -1]},
           "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": D, "shell": 2}],
           "anisotropy": {"K": K}, "field": {"Bz": 0.0}}
    return C.model_from_config(cfg)


def _fm():
    cfg = {"model": {"name": "honeycomb FM", "S": 1.0},
           "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [-0.8660254037844386, 1.5],
                       "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, 1]},
           "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}, {"type": "dmi", "D": 0.1, "shell": 2}],
           "anisotropy": {"K": -0.05}, "field": {"Bz": 0.0}}
    return C.model_from_config(cfg)


def _damped_llg_rates(g, alpha):
    """Independent reference: eigenvalues of the damped LLG problem lambda (1 + i alpha eta) t = K t, matched to the
    grid columns by their real part; returns 2 (-Im lambda) of every column (shape of g.L)."""
    eta = np.diag(np.asarray(g.eta, float)) if np.ndim(g.eta) == 2 else np.asarray(g.eta, float)
    A = np.linalg.inv(np.eye(g.d) + 1j * alpha * np.diag(eta))
    lam = np.linalg.eigvals(np.einsum("ij,...jk->...ik", A, g.K))
    out = np.zeros(g.L.shape)
    Lf, lf, of = g.L.reshape(-1, g.d), lam.reshape(-1, g.d), out.reshape(-1, g.d)
    for p in range(len(Lf)):
        for n in range(g.d):
            j = np.argmin(np.abs(lf[p].real - Lf[p, n]))
            of[p, n] = -2 * lf[p, j].imag
    return out


def test_gilbert_ferromagnet_is_two_alpha_omega():
    g = QKTGrid(_fm(), N=10)
    a = 0.01
    assert np.allclose(LT.gilbert_rates(g, a), 2 * a * np.abs(g.L), rtol=1e-12)
    # exact damped LLG of a ferromagnet: Im lambda = -alpha omega / (1 + alpha^2)
    assert np.allclose(_damped_llg_rates(g, a), 2 * a * np.abs(g.L) / (1 + a ** 2), rtol=1e-9)


@pytest.mark.parametrize("D", [0.0, 0.3])
def test_gilbert_antiferromagnet_against_damped_llg(D):
    """1/tau = 2 alpha E t^dag t (first order in alpha) against the exact damped eigenvalues; without DMI
    Gamma = alpha A_k (exchange enhanced, A_k the diagonal of H)."""
    model = _afm(D=D)
    g = QKTGrid(model, N=9, shift=0.5)
    a = 1e-4
    ours = LT.gilbert_rates(g, a)
    ref = _damped_llg_rates(g, a)
    assert np.allclose(ours, ref, rtol=5e-4)
    assert np.min(ours / (2 * a * np.abs(g.L))) > 1.0                   # t^dag t > 1: exchange enhancement
    if D == 0.0:
        H = model.H(g.k)
        Akk = np.real(H[..., 0, 0])
        assert np.allclose(ours[..., 0], 2 * a * Akk, rtol=1e-8)
    st = LT.grid_states(model, (9, 9), (0, np.inf), 0.3, shift=0.5)
    life = LT.Lifetimes(st, [LT.GilbertDamping(a)])
    assert np.allclose(life.on_grid(life.rates()["gilbert"]), ours, rtol=1e-10)


def test_bogoliubov_states_reduced_basis():
    model = _afm()
    st = LT.grid_states(model, 12, (0, np.inf), 0.3)
    g = QKTGrid(model, N=12)
    assert st.P == g.L.size and np.all(st.E > 0)
    assert st.bogoliubov and st.amp == 1.0
    alpha = np.linalg.norm(st.hole, axis=1) == 0
    beta = np.linalg.norm(st.u, axis=1) == 0
    assert np.all(alpha ^ beta) and alpha.sum() == beta.sum()
    # beta modes: momentum -k of the grid point, energy -L
    N1, N2, ik, nb = st.grid
    kk = g.k.reshape(-1, 2)
    assert np.allclose(st.k[beta], -kk[ik[beta]]) and np.allclose(st.E[beta], -g.L.reshape(-1, 2)[ik[beta], nb[beta]])
    # para-unitary: |u|^2 - |v|^2 = 1 for both kinds
    s = np.abs(st.col[:, 0]) ** 2 - np.abs(st.col[:, 1]) ** 2
    assert np.allclose(np.abs(s), 1.0)
    # S^z conservation: no alpha <-> beta matrix elements; impurity on A: Gamma_aa' = conj(u_A) u_A'
    ch = IM.site_impurities(model, 0.02, 0.5)
    G = ch[0].amplitudes(st)
    assert np.max(np.abs(G[np.ix_(alpha, beta)])) == 0.0
    ua = st.u[alpha, 0]
    assert np.allclose(G[np.ix_(alpha, alpha)], np.conj(ua)[:, None] * ua[None, :])
    wb = st.hole[beta, 0]
    assert np.allclose(G[np.ix_(beta, beta)], np.conj(np.conj(wb)[:, None] * wb[None, :]))
    with pytest.raises(NotImplementedError):
        IM.ImpurityTransport(st, ch)


def test_bdg_basis_equals_reduced_basis():
    """The same antiferromagnet in the BdG basis (nambu 1/2, each mode once among the L > 0 columns, its partner at
    -k) gives the same Born rates, Gilbert rates and Drude tensor as the reduced basis."""
    T, N, sig = 0.8, 12, 0.3
    out = {}
    for bdg in (False, True):
        model = _afm(bdg=bdg)
        g = QKTGrid(model, N=N)
        ch = IM.site_impurities(model, 0.02, 0.5) + [LT.GilbertDamping(0.01)]
        st = LT.grid_states(model, N, (0, np.inf), sig)
        life = LT.Lifetimes(st, ch)
        tau = life.on_grid(full=False)
        out[bdg] = dict(E=np.sort(st.E), rate=np.sort(life.total_rate()), drude=LT.drude_tensor(g, T, tau),
                        kappa=life.conductivity(T, "heat", full=True), gil=np.sort(LT.gilbert_rates(g, 0.01).ravel()))
    a, b = out[False], out[True]
    assert np.allclose(a["E"], b["E"], rtol=1e-9)
    assert np.allclose(a["rate"], b["rate"], rtol=1e-7)
    assert np.allclose(a["drude"], b["drude"], rtol=1e-7)
    assert np.allclose(a["kappa"], b["kappa"], rtol=1e-6)
    assert np.allclose(np.sort(np.repeat(a["gil"], 2)), b["gil"], rtol=1e-8)


def test_afm_tau_on_grid_and_relaxation_time_conductivity():
    model = _afm()
    T, N, sig = 0.7, 14, 0.3
    ch = IM.site_impurities(model, 0.03, 0.5) + [LT.GilbertDamping(0.005)]
    tau = IM.tau_on_grid(model, N, ch, (0, np.inf), sig, full=False)
    g = QKTGrid(model, N=N)
    life = LT.Lifetimes(LT.grid_states(model, N, (0, np.inf), sig), ch)
    assert np.allclose(LT.drude_tensor(g, T, tau, "heat"), life.conductivity(T, "heat", full=False), rtol=1e-9)
    # constant tau: drude_tensor = responses.linear drude_xx (engine, reduced basis) * tau / cell area
    ref = RS.linear(g, T, "heat", "gradient")["drude_xx"] * 2.5 / model.lattice.cell_area
    assert np.isclose(LT.drude_tensor(g, T, 2.5)[0, 0], ref, rtol=1e-9)


def test_normal_processes_conserve_momentum_and_callaway_formula():
    model = _fm()
    T, N, sig = 0.5, 20, 0.25
    st = LT.grid_states(model, N, (0, 3.0), sig)
    gN, alpha = 0.05, 0.002
    nrm = LT.NormalProcesses(gN, T)
    CN = nrm.operator(st)
    k = st.momentum()
    mw = st.m * st.weights(T)
    rng = np.random.default_rng(1)
    psi = rng.normal(size=st.P)
    scale = np.sum(mw * np.abs(k).sum(axis=1) * np.abs(CN @ psi))
    assert np.allclose(k.T @ (mw * (CN @ psi)), 0.0, atol=1e-10 * scale)
    assert np.allclose(CN @ k, 0.0, atol=1e-10)                       # the drifting distribution is not relaxed
    gil = LT.GilbertDamping(alpha)
    life = LT.Lifetimes(st, {"normal": nrm, "gilbert": gil})
    kap = life.conductivity(T, "heat")
    # Callaway: psi = tau_c (X v + gN k.c), (G - gN M) c = <k, tau_c X v>
    gR = gil.rates(st)
    tc = 1 / (gN + gR)
    X = st.E / T
    w = mw * gN
    G = k.T @ (w[:, None] * k)
    M = k.T @ ((w * tc)[:, None] * k)
    ref = np.zeros((2, 2))
    for b in (0, 1):
        c = np.linalg.solve(G - gN * M, k.T @ (w * tc * X * st.v[:, b]))
        ps = tc * (X * st.v[:, b] + gN * k @ c)
        ref[:, b] = (mw * st.E * st.v.T) @ ps
    assert np.allclose(kap, ref, rtol=1e-6, atol=1e-9 * abs(ref[0, 0]))
    # thermal symmetrization s = m (-df0/dE): NormalProcesses is symmetric in it, the same solution
    lifeT = LT.Lifetimes(st, {"normal": nrm, "gilbert": gil}, T=T)
    assert np.allclose(lifeT.conductivity(T, "heat"), kap, rtol=1e-8, atol=1e-10 * abs(kap[0, 0]))

    class Inelastic(LT.ConstantRate):
        inelastic = True
    with pytest.raises(ValueError):
        LT.Lifetimes(st, [Inelastic(0.1)]).conductivity(T, "heat")
    assert np.allclose(LT.Lifetimes(st, [Inelastic(0.1)], T=T).conductivity(T, "heat"),
                       LT.Lifetimes(st, [LT.ConstantRate(0.1)]).conductivity(T, "heat"), rtol=1e-8)
    rta = life.conductivity(T, "heat", full=False)
    assert kap[0, 0] > 2 * rta[0, 0]                                   # Matthiessen underestimates
    with pytest.raises(ValueError):
        life.conductivity(T + 0.1, "heat")


@pytest.mark.parametrize("which", ["fm", "afm"])
def test_responses_tau_backward_compatible(which):
    model = _fm() if which == "fm" else _afm()
    g = QKTGrid(model, N=14, shift=0.5)
    T, tau = 0.8, 2.0
    base = RS.linear(g, T, "heat", "gradient")
    new = RS.linear(g, T, "heat", "gradient", tau=tau)
    for key in base:
        assert new[key] == base[key]
    assert new["drude_xx_tau"] == tau * base["drude_xx"]
    arr = RS.linear(g, T, "heat", "gradient", tau=np.full(g.L.shape, tau))
    assert np.allclose(arr["drude_tau"], new["drude_tau"], rtol=1e-10, atol=1e-14)
    # the grid shifted by half a step breaks C3 slightly (kappa_yy / kappa_xx = 1 - 7e-5 at N = 14)
    assert np.isclose(new["drude_tau"][0, 0], new["drude_tau"][1, 1], rtol=1e-3)
    s0 = RS.second_order(g, T, "heat", "gradient")
    s1 = RS.second_order(g, T, "heat", "gradient", tau=tau)
    s2 = RS.second_order(g, T, "heat", "gradient", tau=np.full(g.L.shape, tau))
    scale = max(np.max(np.abs(tau ** n * s0[n])) for n in (2, 1, 0))
    for n in (2, 1, 0):
        assert np.array_equal(s1[n], s0[n])
        assert np.array_equal(s1["tau"][n], tau ** n * s0[n])
        assert np.allclose(s2["tau"][n], tau ** n * s0[n], rtol=1e-9, atol=1e-10 * scale)


@pytest.mark.parametrize("which", ["fm", "afm"])
def test_responses_k_dependent_tau_against_boltzmann(which):
    """Linear Drude with tau_n(k) = drude_tensor; second-order tau^2 (Drude) term of the antiferromagnet (the
    ferromagnet is inversion symmetric: no Drude term) = the Boltzmann sum -A sum nambu Q_n v_c v_a v_b tau_n^2
    d_T^2 f0 (heat: Q = L; spin: the band spin charge, output sign -1; in the PT-symmetric antiferromagnet the alpha
    and beta magnons cancel in the spin Drude term)."""
    model = _fm() if which == "fm" else _afm()
    g = QKTGrid(model, N=14, shift=0.5)
    T = 0.8
    tau = 1.0 / (0.05 + LT.gilbert_rates(g, 0.02) + 0.03 * np.abs(g.L) ** 2)
    lin = RS.linear(g, T, "heat", "gradient", tau=tau)
    assert np.allclose(lin["drude_tau"] / model.lattice.cell_area, LT.drude_tensor(g, T, tau), rtol=1e-8,
                       atol=1e-12)
    if which == "fm":
        return
    heat, href = _second_order_drude(g, T, tau, "heat")
    scale = np.max(np.abs(href))
    assert scale > 0
    assert np.allclose(heat, href, rtol=1e-6, atol=1e-8 * scale)
    spin, sref = _second_order_drude(g, T, tau, "spin")
    assert np.allclose(spin, sref, rtol=1e-6, atol=1e-8 * max(scale / T, np.max(np.abs(sref))))


def _second_order_drude(g, T, tau, obs):
    """(engine tau^2 contribution, Boltzmann sum) of the second-order response with tau_n(k)."""
    res = RS.second_order(g, T, obs, "gradient", tau=tau)["tau"]
    v = [np.real(np.diagonal(g.to_qp(g.V[a]), axis1=-2, axis2=-1)) for a in (0, 1)]
    _, w2 = g.stats.occ_dT(g.L, T)
    if obs == "heat":
        Q, sg = g.L, 1.0
    else:
        Q = np.real(np.diagonal(g.to_qp(np.broadcast_to(g.charge("spin"), g.K.shape).astype(complex)),
                                axis1=-2, axis2=-1))
        sg = -1.0
    ref = np.zeros((2, 2, 2))
    for c in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                ref[c, a, b] = -g.cell_area * sg * np.sum(Q * v[c] * v[a] * v[b] * tau ** 2 * w2) * g.meas * g.nambu
    return res[2], ref


# ---------------------------------------------------------------- tau_n(k) with the mechanical drives
def _afm_charged():
    """The antiferromagnet with a 'charge' equal to its spin (a conserved charge) for the 'electric' drive."""
    model = _afm()
    model.species.charges["charge"] = np.asarray(model.spin, float)
    return model


def _tau_k(g):
    return 1.0 / (0.05 + LT.gilbert_rates(g, 0.02) + 0.03 * np.abs(g.L) ** 2)


@pytest.mark.parametrize("drive", ["force", "electric"])
def test_mechanical_drives_tau_backward_compatible(drive):
    """Scalar tau: exactly tau^n times the coefficients; a constant array: the same to round-off (the force's own
    tau^0 current included)."""
    g = QKTGrid(_afm_charged(), N=12, shift=0.5)
    T, tau = 0.8, 2.0
    obs = "heat"
    s0 = RS.second_order(g, T, obs, drive)
    s1 = RS.second_order(g, T, obs, drive, tau=tau)
    s2 = RS.second_order(g, T, obs, drive, tau=np.full(g.L.shape, tau))
    scale = max(np.max(np.abs(tau ** n * s0[n])) for n in (2, 1, 0))
    assert scale > 0
    for n in (2, 1, 0):
        assert np.array_equal(s1[n], s0[n])
        assert np.array_equal(s1["tau"][n], tau ** n * s0[n])
        assert np.allclose(s2["tau"][n], tau ** n * s0[n], rtol=1e-9, atol=1e-10 * scale), n
    if drive == "force":
        a = RS.second_order(g, T, obs, drive, relaxation="adiabatic", tau=np.full(g.L.shape, tau))
        b = RS.second_order(g, T, obs, drive, relaxation="adiabatic")
        for n in (2, 1, 0):
            assert np.allclose(a["tau"][n], tau ** n * b[n], rtol=1e-9, atol=1e-10 * scale), n


def _mechanical_drude_reference(g, T, tau, drive, obs):
    """Boltzmann tau^2 term of a mechanical drive with tau_n(k): rho2_n = tau o_n d_a (tau o_n d_b n0_n) symmetrized
    in (a, b), o_n = L_n (force) or the band charge (electric); current nambu sum Q_n v_c rho2_n, in the units of
    responses.second_order (force: -A sg / T^2, electric: A sg).  d_a by the grid's own finite difference on scalars."""
    v = [np.real(np.diagonal(g.to_qp(g.V[a]), axis1=-2, axis2=-1)) for a in (0, 1)]
    n0 = g.stats.occ(g.L, T)
    diag = lambda O: np.real(np.diagonal(g.to_qp(np.broadcast_to(O, g.K.shape).astype(complex)), axis1=-2,
                                         axis2=-1))
    o = g.L if drive == "force" else diag(g.charge("charge"))
    Q = g.L if obs == "heat" else diag(g.charge(obs))
    sg = -1.0 if obs == "spin" else 1.0
    unit = -g.cell_area * sg / T ** 2 if drive == "force" else g.cell_area * sg
    ref = np.zeros((2, 2, 2))
    for c in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                r_ab = tau * o * g.dk(tau * o * g.dk(n0, b), a)
                r_ba = tau * o * g.dk(tau * o * g.dk(n0, a), b)
                ref[c, a, b] = unit * np.sum(Q * v[c] * 0.5 * (r_ab + r_ba)) * g.meas * g.nambu
    return ref


@pytest.mark.parametrize("drive", ["force", "electric"])
def test_mechanical_drives_tau2_against_boltzmann(drive):
    """tau^2 (Drude) term of the force and electric drives with tau_n(k) against the Boltzmann sum
    tau o d_a(tau o d_b n0), d_k acting on tau_n(k) too.  The engine differentiates the density matrix before the
    band projection, the reference the band scalars: they agree to the finite-difference error, measured on the
    constant-tau case of the same grid."""
    g = QKTGrid(_afm_charged(), N=24, shift=0.5)
    T = 0.8
    tau = _tau_k(g)
    errs = {}
    for name, tt in (("const", np.full(g.L.shape, 2.0)), ("k", tau)):
        eng = RS.second_order(g, T, "heat", drive, transport=False, tau=tt)["tau"][2]
        ref = _mechanical_drude_reference(g, T, tt, drive, "heat")
        scale = np.max(np.abs(ref))
        assert scale > 0
        errs[name] = np.max(np.abs(eng - ref)) / scale
    assert errs["k"] < max(20 * errs["const"], 1e-6), errs


@pytest.mark.parametrize("drive", ["force", "electric"])
def test_mechanical_drives_tau_series_against_exact_solution(drive):
    """The series in tau with tau_n(k) (rho = W o Pd + G - Gamma o G^2 + ... at each order) against the exact
    second-order solution with the relaxation matrix Gamma_nm = (1/tau_n + 1/tau_m)/2 at finite tau: for
    tau_n(k) -> lambda tau_n(k) the difference falls at least as 1/lambda (here as 1/lambda^2) and is far below the
    tau^0 term, so the three orders are exact."""
    g = QKTGrid(_afm_charged(), N=12, shift=0.5)
    T = 0.8
    tau = _tau_k(g)
    form = "luttinger" if drive == "force" else "electric"
    ex = np.array([1.0, 0.0]); ey = np.array([0.0, 1.0])
    unit = (lambda X: -g.cell_area * X / T ** 2) if drive == "force" else (lambda X: g.cell_area * X)

    def exact(lam):
        Gam = 1.0 / RS._tau_weights(lam * tau)
        n1 = RS._solve_rates(g, g.DT(g.N0(T), ex, form), Gam)
        n2 = RS._solve_rates(g, g.DT(n1, ey, form), Gam)
        m1 = RS._solve_rates(g, g.DT(g.N0(T), ey, form), Gam)
        m2 = RS._solve_rates(g, g.DT(m1, ex, form), Gam)
        return unit(0.5 * (g.current(n2, 1, "heat") + g.current(m2, 1, "heat")))     # c = y, (a, b) = (x, y)

    res = []
    for lam in (20.0, 40.0):
        s = RS.second_order(g, T, "heat", drive, transport=False, tau=lam * tau)["tau"]
        res.append((abs(exact(lam) - s["total"][1, 0, 1]), abs(s[0][1, 0, 1])))
    assert res[1][1] > 0
    assert res[1][0] < 1e-3 * res[1][1], res
    assert res[0][0] / res[1][0] > 1.8, res
