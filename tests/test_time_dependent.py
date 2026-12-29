"""Real-time kinetics (engines.time_dependent): the linearized Boltzmann equation in time (eigenmodes, zero modes,
drives, H theorem) against direct integration and against the static and AC engines (Lifetimes.conductivity,
ac_response.linear_ac), the coherent density-matrix dynamics against ac_response, the nonlinear Boltzmann equation
(four-magnon thermalization, Gilbert relaxation of the magnon chemical potential, electron-phonon energy flow of the
Holstein model), the temperature models (two-, three-temperature and M3TM) and the optical Bloch dynamics of a pulse
against the golden-rule shift and injection currents of engines.photogalvanic."""
import numpy as np
import pytest

from qinetic.engines import ac_response as AC
from qinetic.engines import channels as CH
from qinetic.engines import interspecies as IS
from qinetic.engines import lifetimes as LT
from qinetic.engines import magnon_interactions as MI
from qinetic.engines import photogalvanic as PG
from qinetic.engines import time_dependent as TD
from qinetic.engines.kinetic import QKTGrid
from qinetic.inputs import config as C
from qinetic.models.lattice import Lattice
from qinetic.models.quadratic import build_quadratic


def honeycomb_fermions(M=0.0, t2=0.0, mu=0.0):
    cfg = {"model": {"name": "honeycomb electrons", "hamiltonian": "quadratic", "statistics": "fermi", "mu": mu},
           "lattice": {"type": "honeycomb"},
           "onsite": [{"site": 0, "eps": M}, {"site": 1, "eps": -M}],
           "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]}],
           "charges": {"charge": [1, 1]}}
    if t2:
        cfg["hopping"].append({"bonds": [[0, 0, 1, 0, 0.0, t2], [0, 0, -1, 1, 0.0, t2], [0, 0, 0, -1, 0.0, t2],
                                         [1, 1, 1, 0, 0.0, -t2], [1, 1, -1, 1, 0.0, -t2], [1, 1, 0, -1, 0.0, -t2]]})
    return C.model_from_config(cfg)


def _sq(n=1):
    return Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((n, 2)))


# ====================================================================== 1. linearized Boltzmann in real time
def _random_problem(P=12, n0=2, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(P, P - n0))
    C = X @ X.T                                                  # PSD with n0 zero modes
    W = rng.uniform(0.5, 2.0, P)
    return C, W, rng


def test_modes_drives_and_direct_integration():
    C, W, rng = _random_problem()
    lb = TD.LinearBoltzmann(C, W)
    assert lb.n_zero_modes() == 2
    Z = lb.zero_modes()
    assert np.allclose(Z.T @ (W[:, None] * Z), np.eye(2), atol=1e-10)            # W-orthonormal
    assert np.abs(C @ Z).max() < 1e-9 * np.abs(C).max()
    assert lb.raw_rates.min() > -1e-10 * lb.raw_rates.max()                    # positive semidefinite
    b, o = rng.normal(size=12), rng.normal(size=12)
    t = np.linspace(-1.0, 6.0, 141)
    for drive, F, kw in (("step", lambda x: float(x >= 0.0), {}),
                         ("gaussian", lambda x: TD.gaussian_pulse(x, 1.0, 0.4), dict(t0=1.0, width=0.4))):
        ref = lb.integrate(b, t, F) @ o
        ours = lb.signal(o, b, t, drive, **kw)
        assert np.max(np.abs(ours - ref)) < 1e-6 * np.max(np.abs(ref)), drive
    # free relaxation: the entropy deficit decreases, the production is >= 0, the zero modes stay
    phi = lb.propagate(rng.normal(size=12), np.linspace(0, 5, 51))
    dS = lb.entropy_deficit(phi)
    assert np.all(np.diff(dS) <= 1e-12) and np.all(lb.entropy_production(phi) >= -1e-12)
    assert np.allclose(phi @ (W[:, None] * Z), phi[0] @ (W[:, None] * Z), atol=1e-10)


def test_impulse_response_fourier_is_the_ac_tensor_and_the_drude_part_of_ac_response():
    """Single rate C = W / tau: sigma(omega) = D / (1/tau - i omega), the Drude part of ac_response.linear_ac (per
    unit area); the Fourier transform of the impulse response is the same function."""
    model = honeycomb_fermions(mu=0.6)
    N, T, tau = 24, 0.2, 3.0
    st = LT.grid_states(model, N, (-8.0, 8.0), 0.1)
    life = LT.Lifetimes(st, {"c": LT.ConstantRate(1 / tau)}, T=T)
    lb = TD.LinearBoltzmann.from_lifetimes(life)
    b, o = TD.LinearBoltzmann.lifetimes_vectors(life, "charge")
    w = np.array([0.0, 0.2, 0.7, 1.5])
    ours = lb.ac(o[0], b[0], w)
    g = QKTGrid(model, N=N)
    D = LT.drude_tensor(g, T, 1.0, "charge")[0, 0]                              # Boltzmann sum on the grid
    assert np.max(np.abs(ours - D / (1 / tau - 1j * w))) < 1e-10 * D * tau
    # ac_response's Drude part on the same grid: its Drude weight differs from the Boltzmann sum by 0.6 % at N = 24
    # (0.16 % at N = 48, O(N^-2): its discretization, not the time dependence); the frequency dependence is the same
    ref = AC.linear_ac(g, w, T, tau, "charge", "electric")["drude"][:, 0, 0] / g.cell_area
    assert np.max(np.abs(ours / ref - ours[0] / ref[0])) < 1e-10
    assert abs(ours[0] / ref[0] - 1) < 1e-2
    assert np.isclose(lb.dc(o[0], b[0]), life.conductivity(T, "charge")[0, 0], rtol=1e-10)
    t = np.linspace(0.0, 60.0, 30001)
    imp = lb.signal(o[0], b[0], t, "delta")
    ft = TD.fourier(t, imp, w)
    assert np.max(np.abs(ft - ours)) < 1e-6 * np.max(np.abs(ours))


def test_momentum_conserving_channel_zero_modes_and_dc():
    """Callaway normal processes + a resistive rate: the full operator solution (Lifetimes.conductivity) is the
    omega -> 0 limit; normal processes alone have the momentum zero modes and an infinite DC conductivity."""
    model = honeycomb_fermions(mu=0.6)
    T = 0.2
    st = LT.grid_states(model, 24, (-8.0, 8.0), 0.1)
    st_low = st                                                   # Callaway momentum of the folded states
    life = LT.Lifetimes(st, {"N": LT.NormalProcesses(0.5, T), "R": LT.ConstantRate(0.05)}, T=T)
    lb = TD.LinearBoltzmann.from_lifetimes(life)
    b, o = TD.LinearBoltzmann.lifetimes_vectors(life, "charge")
    assert np.isclose(lb.dc(o[0], b[0]), life.conductivity(T, "charge")[0, 0], rtol=1e-8)
    only_N = TD.LinearBoltzmann.from_lifetimes(LT.Lifetimes(st_low, {"N": LT.NormalProcesses(0.5, T)}, T=T))
    kk = st.momentum()
    assert only_N.is_conserved(kk[:, 0]) and only_N.is_conserved(kk[:, 1])
    assert only_N.n_zero_modes() == 2


def test_coherent_response_fourier_equals_linear_ac():
    """Haldane model metal: real-time Liouville dynamics of the poles (Drude + interband, Hall part) for a Gaussian
    field; J(omega)/F(omega) = ac_response.linear_ac sigma_xx and sigma_yx."""
    g = QKTGrid(honeycomb_fermions(M=0.2, t2=0.1, mu=0.9), N=18)
    T, tau, gam = 0.1, 4.0, 0.25
    cr = TD.CoherentResponse(g, T, tau, "charge", "electric", gamma=gam)
    t = np.arange(-12.0, 80.0, 0.005)
    F = TD.gaussian_pulse(t, 0.0, 1.2)
    J = cr.current(t, F, b=0)
    w = np.array([0.0, 0.4, 0.9, 1.6])
    ratio = TD.fourier(t, J, w) / TD.fourier(t, F, w)[:, None]
    ref = AC.linear_ac(g, w, T, tau, "charge", "electric", gamma=gam)["sigma"]
    scale = np.max(np.abs(ref[:, 0, 0]))
    assert np.max(np.abs(ratio[:, 0] - ref[:, 0, 0])) < 2e-3 * scale
    assert np.max(np.abs(ratio[:, 1] - ref[:, 1, 0])) < 2e-3 * scale
    assert np.max(np.abs(ref[:, 1, 0])) > 1e-3 * scale                          # a Hall part is there
    assert np.max(np.abs(J.imag)) < 1e-10 * np.max(np.abs(J.real))


# ====================================================================== 3. four magnons, Gilbert damping
@pytest.fixture(scope="module")
def fm_setup():
    fm = MI.FerromagnetQuartic.square(S=1.0, J=1.0, h=0.1)
    model = CH.ferromagnet_model(fm)
    st = LT.grid_states(model, 14, (0.0, 1.6), 0.2, shift=0.5, pad=0.0)
    return fm, model, st


def test_four_magnon_processes_rebuild_the_channel_operator(fm_setup):
    fm, model, st = fm_setup
    T = 0.3
    pr = TD.four_magnon_processes(fm, st)
    ch = CH.FourMagnonChannel(fm, T, patches=lambda k, T: CH.default_patches(fm, k, T, n_q=6, n_kp=12))
    n = MI.bose(st.E, T)
    l, a2 = pr.ins
    a3, a4 = pr.outs
    fw = n[l] * n[a2] * (1 + n[a3]) * (1 + n[a4])
    bw = n[a3] * n[a4] * (1 + n[l]) * (1 + n[a2])
    P = pr.rate * np.sqrt(fw * bw)
    K = np.zeros((st.P, st.P))
    for idx, sg in ((l, 1), (a2, 1), (a3, -1), (a4, -1)):
        np.add.at(K, (l, idx), sg * P)
    K = 0.5 * (K + K.T)
    ref = ch.process_matrix(st)
    assert np.abs(K - ref).max() < 1e-12 * np.abs(ref).max()


def test_four_magnon_thermalization_conserves_number_and_momentum(fm_setup):
    """A pumped (non-thermal) magnon population relaxes by four-magnon processes alone: number and crystal momentum
    conserved, entropy production >= 0, approach to the Bose distribution with the conserved number and energy
    (thermal_fit of the initial state).  The detailed-balance reference temperature is that
    expected final temperature (Processes balance): the energy drift of the finite delta width stays small."""
    fm, model, st = fm_setup
    T = 0.3
    n0 = MI.bose(st.E, T) + 0.4 * np.exp(-0.5 * ((st.E - 1.0) / 0.1) ** 2)    # pumped shell at E = 1
    Tp, mup = TD.thermal_fit(st.E, n0, 1.0)
    pr = TD.four_magnon_processes(fm, st, scale=50.0, balance_T=Tp)
    nb = TD.NonlinearBoltzmann(st.E, np.ones(st.P), st.m)
    nb.add(pr)
    assert np.max(np.abs(nb.derivative(TD.occupation(1.0, st.E, Tp, 0.3 * mup)))) < 1e-14
    t = np.linspace(0.0, 600.0, 13)
    n = nb.evolve(n0, t, rtol=1e-10)
    N = nb.number(n)
    assert np.max(np.abs(N / N[0] - 1)) < 1e-8
    k = st.momentum()
    assert np.max(np.abs(n @ (st.m[:, None] * k))) < 1e-8 * N[0]
    sig = np.array([nb.entropy_production(x) for x in n])
    assert np.all(sig >= -1e-15)
    E = nb.energy(n)
    assert abs(E[-1] / E[0] - 1) < 2e-2
    T1, mu1 = TD.thermal_fit(st.E, n[-1], 1.0)
    dev = np.max(np.abs(n[-1] - TD.occupation(1.0, st.E, T1, mu1))) / np.max(n[-1])
    assert dev < 1e-3
    assert abs(T1 / Tp - 1) < 2e-2 and abs(mu1 / mup - 1) < 5e-2


def test_gilbert_relaxes_the_chemical_potential(fm_setup):
    """Four-magnon processes (conserve number and energy) + exchange-striction magnon-phonon scattering (phonons in
    equilibrium: relaxes energy and momentum, conserves number) leave the number as the only zero mode; weak Gilbert
    damping then gives the slowest rate, the chemical-potential relaxation <1, C_G 1>_W / <1, 1>_W =
    sum w 2 alpha E / sum w.  Without the phonons number and energy are both slow: the 2 x 2 projection."""
    from qinetic.models.phonons import build_phonons, spring_block
    fm, model, st = fm_setup
    T, alpha = 0.3, 1e-5
    pat = lambda k, T: CH.default_patches(fm, k, T, n_q=6, n_kp=12)
    ch = CH.FourMagnonChannel(fm, T, patches=pat, scale=1e2)
    ph = build_phonons(model.lattice, [1.0], [(0, 0, a, b, spring_block([a, b], kL=0.5, kT=0.2))
                                               for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))], directions="xy")
    mp = CH.magnon_phonon_channel(model, ph, 0.5, 1.0, [(0, 0, 1, 0), (0, 0, 0, 1)], st, T, 0.2, shift=0.5,
                                  window=(0.0, 1.6))
    fast = TD.LinearBoltzmann.from_lifetimes(LT.Lifetimes(st, {"4m": ch, "mp": mp}, T=T))
    assert fast.n_zero_modes() == 1 and fast.is_conserved(np.ones(st.P), rtol=1e-9)
    life = LT.Lifetimes(st, {"4m": ch, "mp": mp, "gilbert": LT.GilbertDamping(alpha)}, T=T)
    lb = TD.LinearBoltzmann.from_lifetimes(life)
    w = st.weights(T)
    ref = np.sum(w * 2 * alpha * st.E) / np.sum(w)
    assert np.isclose(lb.relaxation_rate(np.ones(st.P)), ref, rtol=1e-10)
    assert lb.n_zero_modes() == 0 and abs(np.sort(lb.rates)[0] / ref - 1) < 2e-2
    only4 = TD.LinearBoltzmann.from_lifetimes(LT.Lifetimes(st, {"4m": ch}, T=T))
    assert only4.is_conserved(np.ones(st.P), rtol=1e-9)


# ====================================================================== 2. electron-phonon energy flow (Holstein)
@pytest.fixture(scope="module")
def holstein():
    mu, w0, g, N = -2.0, 0.2, 0.3, 96
    el = build_quadratic(_sq(), hoppings=[(0, 0, 1, 0, -1.0), (0, 0, 0, 1, -1.0)], statistics="fermi", mu=mu,
                         charges={"charge": [-1]})
    ph = build_quadratic(_sq(), onsite=[(0, w0)], statistics="bose")
    A, B = IS.Bands(el, N, shift=0.5), IS.Bands(ph, N)
    coll = IS.Interspecies(A, B, TD.holstein_vertex(g), sigma=0.06, window=(-2.0, 2.0))
    return dict(mu=mu, w0=w0, g=g, coll=coll)


def test_holstein_coupling_against_the_exact_density_of_states(holstein):
    """Linear coupling of the on-shell operator against the Kaganov-Lifshitz-Tanatarov / Allen integral with the
    exact (elliptic) density of states; the power of the grid processes, dP/dT_e, converges to it with the grid."""
    h = holstein
    for T in (0.12, 0.2):
        ours = TD.interspecies_coupling(h["coll"], T)
        ref = TD.holstein_coupling(T, h["g"], h["w0"], h["mu"])
        assert abs(ours / ref - 1) < 2e-3, (T, ours, ref)
        dT = 1e-3 * T
        p = (TD.interspecies_power(h["coll"], T + dT, T) - TD.interspecies_power(h["coll"], T - dT, T)) / (2 * dT)
        assert abs(p / ref - 1) < 1.5e-2


def test_nonlinear_electron_phonon_initial_power(holstein):
    """Hot electrons (Fermi at Te), phonons at Tl: the phonon energy changes at t = 0 at the rate
    interspecies_power(Te, Tl) (the same processes, nonlinear dynamics)."""
    coll = holstein["coll"]
    A, B = coll.A, coll.B
    nA, nB = coll.nA, coll.nB
    E = np.r_[A.E.ravel(), B.E.ravel()]
    s = np.r_[-np.ones(nA), np.ones(nB)]
    m = np.full(nA + nB, 1.0 / (A.Nk * A.cell_area))
    nb = TD.NonlinearBoltzmann(E, s, m)
    for p in TD.interspecies_processes(coll, np.arange(nA), nA + np.arange(nB)):
        nb.add(p)
    Te, Tl = 0.25, 0.1
    n0 = np.r_[TD.occupation(-1, A.E.ravel(), Te), TD.occupation(1, B.E.ravel(), Tl)]
    d = nb.derivative(n0)
    dEph = np.sum(d[nA:] * E[nA:]) / A.Nk
    assert np.isclose(dEph, TD.interspecies_power(coll, Te, Tl), rtol=1e-10)
    assert abs(np.sum(d[:nA])) < 1e-12 * np.sum(np.abs(d[:nA]))                 # electron number
    assert nb.entropy_production(n0) > 0


# ====================================================================== temperature models
def test_two_and_three_temperature_models_conserve_energy():
    gam, Cl, G = 0.5, 30.0, 4.0
    t = np.linspace(0, 20, 401)
    r = TD.two_temperature(t, lambda T: gam * T, Cl, G=G, T0=(3.0, 1.0))
    E = 0.5 * gam * r["Te"] ** 2 + Cl * r["Tl"]
    assert np.max(np.abs(E - E[0])) < 1e-7 * E[0]
    # small difference: rate G (1/Ce + 1/Cl)
    r = TD.two_temperature(t, 2.0, Cl, G=G, T0=(1.01, 1.0))
    d = r["Te"] - r["Tl"]
    rate = -np.polyfit(t[:100], np.log(d[:100]), 1)[0]
    assert np.isclose(rate, G * (1 / 2.0 + 1 / Cl), rtol=1e-6)
    r3 = TD.three_temperature(t, lambda T: gam * T, 5.0, Cl, 4.0, 3.0, 0.2, T0=(3.0, 1.0, 1.0))
    E3 = 0.5 * gam * r3["Te"] ** 2 + 5.0 * r3["Ts"] + Cl * r3["Tl"]
    assert np.max(np.abs(E3 - E3[0])) < 1e-7 * E3[0]
    Tf = r3["Tl"][-1]
    assert abs(r3["Te"][-1] - Tf) < 1e-3 and abs(r3["Ts"][-1] - Tf) < 1e-3


def test_m3tm_fixed_point_and_linear_rate():
    Tc, R = 1.0, 2.0
    T = np.array([0.3, 0.7, 0.95])
    m = TD.weiss_magnetization(T, Tc)
    assert np.allclose(m, np.tanh(m * Tc / T), atol=1e-13)
    assert np.allclose(TD.m3tm_rate(m, T, T, R, Tc), 0.0, atol=1e-12)
    # near the fixed point: dm/dt = -Gamma (m - m_eq), Gamma = R (T/Tc) [m Tc/T / sinh^2 - coth + ...] by differences
    Ti = 0.7
    me = float(TD.weiss_magnetization([Ti], Tc)[0])
    h = 1e-6
    slope = (TD.m3tm_rate(me + h, Ti, Ti, R, Tc) - TD.m3tm_rate(me - h, Ti, Ti, R, Tc)) / (2 * h)
    x = me * Tc / Ti
    ref = R * me * (Ti / Tc) * (-1 / np.tanh(x) + x / np.sinh(x) ** 2)
    assert np.isclose(slope, ref, rtol=1e-6) and slope < 0
    res = TD.m3tm(np.linspace(0, 10, 101), lambda T: 0.5 * T, 50.0, 5.0, R, Tc, T0=(0.9, 0.3))
    assert res["m"].min() < res["m"][0] and abs(res["m"][-1] - TD.weiss_magnetization([res["Tl"][-1]], Tc)[0]) < 2e-3


def test_allen_limits():
    """Einstein alpha^2F: KLT power -> G (Te - Tl) with Allen's G = pi N_F lambda<omega^2> at T >> Omega."""
    Om = np.linspace(0.0, 0.2, 4001)
    a2F = 0.3 * np.exp(-0.5 * ((Om - 0.1) / 0.01) ** 2)
    NF = 0.7
    lw2 = TD.lambda_omega2(Om, a2F)
    T = 30.0
    p = TD.klt_power(Om[1:], a2F[1:], NF, T + 0.01, T)
    assert np.isclose(p / 0.01, TD.allen_coupling(NF, lw2), rtol=1e-3)
    Ce = np.pi ** 2 / 3 * NF * T
    assert np.isclose(TD.allen_coupling(NF, lw2) / Ce, TD.allen_rate(lw2, T), rtol=1e-12)


def test_thermal_fit_and_heat_capacity():
    E = np.linspace(-3, 3, 4001)
    m = np.full(E.size, 1e-3)
    n = TD.occupation(-1, E, 0.3, 0.2)
    T, mu = TD.thermal_fit(E, n, -1)
    assert np.isclose(T, 0.3, rtol=1e-9) and np.isclose(mu, 0.2, atol=1e-9)
    Eb = np.linspace(0.1, 3, 500)
    nbos = TD.occupation(1, Eb, 0.5, 0.05)
    assert np.allclose(TD.thermal_fit(Eb, nbos, 1), (0.5, 0.05), atol=1e-9)
    h = 1e-5
    En = [np.sum(m * E * TD.occupation(-1, E, 0.3 + x, 0.2)) for x in (-h, h)]
    assert np.isclose(TD.heat_capacity(E, m, -1, 0.3, 0.2, fixed="mu"), (En[1] - En[0]) / (2 * h), rtol=1e-6)
    N0 = np.sum(TD.occupation(-1, E, 0.3, 0.2))
    Es = [np.sum(m * E * _fermi_at_number(E, 0.3 + x, N0)) for x in (-h, h)]
    assert np.isclose(TD.heat_capacity(E, m, -1, 0.3, 0.2, fixed="number"), (Es[1] - Es[0]) / (2 * h), rtol=1e-5)


def _fermi_at_number(E, T, N0):
    from scipy.optimize import brentq
    mu = brentq(lambda x: np.sum(TD.occupation(-1, E, T, x)) - N0, -2.9, 2.9, xtol=1e-14)
    return TD.occupation(-1, E, T, mu)


# ====================================================================== 4. optical Bloch dynamics of a pulse
def rice_mele(t=1.0, d=0.3, D=0.5):
    H0 = np.array([[D, t + d], [t + d, -D]], complex)
    H1 = np.array([[0, 0], [t - d, 0]], complex)                 # B(0) -> A(R = 1)
    return PG.BlochTable({(0,): H0, (1,): H1, (-1,): H1.conj().T}, [[1.0]], [[0.0], [0.5]])


def test_pulse_shift_charge_rice_mele():
    """Time-reversal symmetric Rice-Mele chain, linear polarization: no injection, the integrated current is the
    shift charge 2 sigma^{xxx} E0^2 sqrt(pi) tau with the pulse-broadened shift conductivity (Sipe-Shkrebtii)."""
    tab = rice_mele()
    tau, w0, E0 = 6.0, 2.6, 1e-3
    k, wk = tab.grid(240, shift=0.5)
    t = np.arange(-6 * tau, 6 * tau + 1e-9, 0.02)
    out = TD.second_order_pulse(tab, t, E0, w0, tau, direction=(1.0,), k=k, weights=wk)
    inj_ref, sh_ref = TD.pulse_references(tab, w0, tau, E0, ["xxx"], k=k, weights=wk)["xxx"]
    assert abs(inj_ref) < 1e-12 * abs(sh_ref) and abs(out["injection"][0]) < 1e-3 * abs(sh_ref) / tau
    assert abs(out["charge"][0] / sh_ref - 1) < 1e-2


def test_pulse_injection_pt_antiferromagnet():
    """PT-symmetric honeycomb Neel antiferromagnet, linear polarization: the current after the pulse is the
    (magnetic) injection current eta^{abb} E0^2 sqrt(pi) tau; no linear shift current (PT)."""
    tab = PG.honeycomb_neel_table()
    tau, w0, E0 = 5.0, 2.2, 1e-3
    k, wk = tab.grid(14, shift=0.5)
    t = np.arange(-6 * tau, 6 * tau + 1e-9, 0.025)
    out = TD.second_order_pulse(tab, t, E0, w0, tau, direction=(1.0, 0.0), k=k, weights=wk)
    refs = TD.pulse_references(tab, w0, tau, E0, ["xxx", "yxx"], k=k, weights=wk)
    big = max(abs(refs["xxx"][0]), abs(refs["yxx"][0]))
    assert big > 0
    for a, c in enumerate(("xxx", "yxx")):
        assert abs(out["injection"][a] - refs[c][0]) < 1e-2 * big
        assert abs(refs[c][1]) < 1e-8 * big * tau
