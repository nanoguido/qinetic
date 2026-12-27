"""Frohlich coupling to polar LO phonons and phonon drag (engines/electron_phonon.py).

Frohlich (H. Frohlich, Adv. Phys. 3, 325 (1954); Sohier, Calandra and Mauri, PRB 94, 085415 (2016)):
  * the 3D closed-form rates (absorption ~ n, emission ~ n + 1 above E = omega_LO) against an independent angular
    quadrature of the golden rule, and the activated RTA mobility;
  * 2D electrons with the bulk (quantum well) and the monolayer vertex through ElectronPhononChannel on energy
    shells, against the elliptic-integral closed form and an independent quadrature;
  * a constant (monolayer) coupling: full Boltzmann conductivity against its 1D energy integral and the activated
    law rho -> 12 pi m G e^(-omega/T) / mu.
Phonon drag (PhononDrag2D): momentum conservation, symmetry, Landau damping, Herring's limit and the T^3 law, clamped
phonons (no drag, Bloch-Gruneisen, Mott), Onsager (Kelvin) relation, rho -> 0 without momentum sinks."""
import numpy as np
import pytest
from scipy.special import zeta

from qinetic.engines import electron_phonon as EP
from qinetic.engines import lifetimes as LT
from qinetic.engines.statistics import bose, fermi


def parabola(m, mu):
    def H(k):
        k = np.atleast_2d(k)
        return (np.sum(k ** 2, axis=1) / (2 * m) - mu)[:, None, None].astype(complex)

    def dH(k, a):
        k = np.atleast_2d(k)
        return (k[:, a] / m)[:, None, None].astype(complex)
    return H, dH


# ====================================================================== 3D bulk: closed forms
def _golden_rule_3d(E, omega, e2p, m, T, absorb, n_u=4001):
    """2 pi occ int d^3k'/(2 pi)^3 V|g|^2 delta(E' - E -+ omega) [1, 1 - k.k'/k^2] by Gauss-Legendre in cos(theta)."""
    k = np.sqrt(2 * m * E)
    kp2 = k ** 2 + (2 if absorb else -2) * m * omega
    if kp2 <= 0:
        return 0.0, 0.0
    kp = np.sqrt(kp2)
    u, wu = np.polynomial.legendre.leggauss(n_u)
    g2 = 2 * np.pi * e2p * omega / (k ** 2 + kp ** 2 - 2 * k * kp * u)
    n = bose(omega, T)
    occ = n if absorb else n + 1
    pref = 2 * np.pi * occ * m * kp / (2 * np.pi) ** 3 * 2 * np.pi
    return pref * np.sum(wu * g2), pref * np.sum(wu * g2 * (1 - kp * u / k))


@pytest.mark.parametrize("y", [0.05, 0.3, 0.99, 1.01, 2.0, 5.0])
def test_bulk_rates_against_golden_rule(y):
    omega, T, m = 0.1, 0.04, 0.3
    fr = EP.FrohlichBulk(omega, eps_inf=2.0, eps_0=5.0)
    E = y * omega
    ours = fr.rates(E, T, m)
    ra, ma = _golden_rule_3d(E, omega, fr.e2p, m, T, True)
    re, me = _golden_rule_3d(E, omega, fr.e2p, m, T, False)
    assert np.isclose(ours["abs"][0], ra, rtol=1e-9)
    assert np.isclose(ours["m_abs"][0], ma, rtol=1e-9)
    assert np.isclose(ours["em"][0], re, rtol=1e-9, atol=1e-300)
    assert np.isclose(ours["m_em"][0], me, rtol=1e-9, atol=1e-300)
    assert (ours["em"][0] == 0) == (y < 1)                             # emission threshold E = omega_LO
    assert np.isclose(fr.alpha(m), fr.e2p * np.sqrt(m / (2 * omega)))


def test_bulk_absorption_bose_factor_and_activated_mobility():
    omega, m, alpha = 0.1, 0.3, 0.5
    E = np.array([0.2, 0.5]) * omega
    a1 = EP.polar_optical_rates_3d(E, omega, alpha, 0.02)["abs"]
    a2 = EP.polar_optical_rates_3d(E, omega, alpha, 0.05)["abs"]
    assert np.allclose(a1 / a2, bose(omega, 0.02) / bose(omega, 0.05), rtol=1e-12)
    # band bottom: 1/tau_m -> (2/3) alpha omega n (no cancellation in the series branch)
    tiny = EP.polar_optical_rates_3d(np.array([1e-9, 1e-5]) * omega, omega, alpha, 0.02)["m_abs"]
    assert np.allclose(tiny, 2 / 3 * alpha * omega * bose(omega, 0.02), rtol=1e-5)
    for T in (omega / 400, omega / 200):
        mu, mu_low = EP.polar_optical_mobility_3d(T, omega, alpha, m)
        # mu / mu_low = 1 + (3/4) T / omega + O((T/omega)^2): 1/tau_m = (2/3) alpha omega n (1 - (3/10) E / omega)
        assert abs((mu / mu_low - 1) / (T / omega) - 0.75) < 0.03, (T, mu / mu_low)
    # activated: ln mu linear in 1/T with slope omega
    Ts = np.array([omega / 30, omega / 25])
    mus = np.array([EP.polar_optical_mobility_3d(T, omega, alpha, m)[0] for T in Ts])
    slope = np.log(mus[0] / mus[1]) / (1 / Ts[0] - 1 / Ts[1])
    assert np.isclose(slope, omega, rtol=3e-2)


# ====================================================================== 2D electrons through the engine
def _stack(m, mu, h, n_lo, n_hi, n_phi):
    """Shells at band energies (j + 1/2) h (j = n_lo..n_hi - 1), energies from mu."""
    H, dH = parabola(m, mu)
    eb = (np.arange(n_lo, n_hi) + 0.5) * h
    st = EP.shell_stack(H, eb - mu, 0, n_phi=n_phi, dH=dH, k_max=2 * np.sqrt(2 * m * eb[-1]) + 1)
    return st, eb


@pytest.mark.parametrize("mu", [-0.5, 0.25])
def test_quantum_well_rates_closed_form(mu):
    """Bulk LO phonons on a 2D electron gas: emission threshold and the elliptic-integral rates, nondegenerate
    (mu below the band) and degenerate (Pauli factors of the final states)."""
    m, omega, T, n_phi = 0.5, 0.1, 0.05, 192
    h = omega / 4
    st, eb = _stack(m, mu, h, 0, 24, n_phi)
    fr = EP.FrohlichQuantumWell(omega, eps_inf=1.0, eps_0=2.0)
    ch = EP.ElectronPhononChannel(fr, T, mode="inelastic")
    rates = ch.rates(st).reshape(len(eb), n_phi)
    assert np.ptp(rates, axis=1).max() < 1e-10 * rates.max()          # isotropic
    ref = EP.polar_optical_rates_qw(eb, omega, fr.alpha(m), m, T, mu=mu)
    inside = np.arange(len(eb)) + 4 < len(eb)                          # absorption final state in the stack
    assert np.allclose(rates[inside, 0], ref["total"][inside], rtol=1e-6)
    assert np.isclose(EP.polar_optical_rates_qw(1e-12, omega, 0.7, m, T)["abs"][0], np.pi * 0.7 * omega * bose(omega, T),
                      rtol=1e-5)                                       # band bottom: pi alpha omega n
    below = eb < omega
    assert np.all(ref["em"][below] == 0) and np.all(ref["em"][~below] > 0)


def test_monolayer_screened_rates():
    """Sohier-Calandra-Mauri vertex with r_eff and thickness: engine rates against an angular Gauss-Legendre
    quadrature."""
    m, mu, omega, T, n_phi = 0.5, 0.3, 0.1, 0.03, 192
    h = omega / 4
    st, eb = _stack(m, mu, h, 0, 20, n_phi)
    fr = EP.FrohlichMonolayer(omega, Z=1.2, mass=3.0, cell_area=5.0, kappa=2.5, r_eff=4.0, sigma=1.5)
    assert np.isclose(fr.G0, (2 * np.pi * 1.2) ** 2 / (2 * 5.0 * 3.0 * omega))
    assert np.isclose(fr.g2(1e-9), fr.G0 / 2.5 ** 2, rtol=1e-8)        # finite at q -> 0 (2D)
    rates = EP.ElectronPhononChannel(fr, T, mode="inelastic").rates(st).reshape(len(eb), n_phi)
    ref = EP.polar_optical_rates_2d(eb, omega, fr.g2, m, T, mu=mu)
    # uniform rays converge as (k_</k_>)^n_phi (branch point of q at complex angle): shells j < 14 to 1e-8
    rows = np.arange(14)
    assert np.allclose(rates[rows, 0], ref["total"][rows], rtol=1e-7)


@pytest.fixture(scope="module")
def constant_coupling():
    m, mu, omega, G0 = 0.5, 1.0, 0.1, 0.01
    fr = EP.FrohlichMonolayer(omega, G0=G0)
    H, dH = parabola(m, mu)
    out = {}
    for x in (8, 10, 12):
        T = omega / x
        h = T / 4
        I = int(np.ceil((omega + 25 * T) / h))
        E = h * np.arange(-I, I + 1)
        st = EP.shell_stack(H, E, 0, n_phi=8, dH=dH, k_max=3.0)
        ch = EP.ElectronPhononChannel(fr, T, mode="inelastic")
        life = LT.Lifetimes(st, {"frohlich": ch}, T=T)
        out[x] = dict(T=T, E=E, h=h, st=st, ch=ch, sigma=life.conductivity(T)[0, 0])
    return dict(m=m, mu=mu, omega=omega, G=G0, runs=out)


def test_constant_coupling_conductivity_and_activation(constant_coupling):
    c = constant_coupling
    m, mu, omega, G = c["m"], c["mu"], c["omega"], c["G"]
    rho = {}
    for x, r in c["runs"].items():
        T, E, h = r["T"], r["E"], r["h"]
        j = int(round(omega / h))
        n = bose(omega, T)
        idx = np.arange(len(E))
        # the stack's own truncation: absorption / emission partners inside the stack
        gam = m * G * (np.where(idx + j < len(E), n + fermi(E + omega, T), 0.0)
                       + np.where(idx - j >= 0, n + 1 - fermi(E - omega, T), 0.0))
        rates = r["ch"].rates(r["st"]).reshape(len(E), -1)[:, 0]
        assert np.allclose(rates, gam, rtol=1e-10)
        sig_grid = np.sum(h * EP.minus_df0_fermi(E, T) * (E + mu) / gam) / (2 * np.pi)
        assert np.isclose(r["sigma"], sig_grid, rtol=1e-7)             # psi = v / Gamma (isotropic scattering)
        sig, rho_low = EP.frohlich_monolayer_conductivity(T, mu, m, omega, G)
        assert np.isclose(r["sigma"], sig, rtol=1e-7)
        rho[x] = (1 / r["sigma"], rho_low, T)
    # activated law: rho -> 12 pi m G e^(-omega/T) / mu, corrections O(e^(-omega/T))
    assert np.isclose(rho[12][0], rho[12][1], rtol=1e-3)
    slope = np.log(rho[10][0] / rho[12][0]) / (1 / rho[10][2] - 1 / rho[12][2])
    assert np.isclose(slope, -omega, rtol=2e-3)


# ====================================================================== phonon drag
M, MU, C, RHO, DP = 0.5, 1.0, 0.02, 1.0, 0.05                       # k_F = 1, v_F = 2, T_BG = 0.04
KF = np.sqrt(2 * M * MU); VF = KF / M; TBG = 2 * C * KF; NE = M * MU / (2 * np.pi)


def drag(T, gamma_e=0.0, gamma_b=0.0, **kw):
    return EP.PhononDrag2D(M, MU, C, T, gamma_e=gamma_e, gamma_b=gamma_b, D=DP, density=RHO, **kw)


def test_drag_operator_structure():
    pd = drag(0.05 * TBG)
    Cm = pd.operator()
    assert np.allclose(Cm, Cm.T, rtol=0, atol=1e-15 * np.abs(Cm).max())
    ev = np.linalg.eigvalsh(Cm)
    assert ev.min() > -1e-12 * ev.max()
    x = pd.drift()
    assert np.linalg.norm(Cm @ x) < 1e-12 * np.linalg.norm(Cm) * np.linalg.norm(x)   # momentum conservation
    assert np.isclose(pd.density(), NE, rtol=1e-8)


def test_landau_damping():
    T = 0.05 * TBG
    pd = drag(T)
    sel = pd.omega <= 15 * T
    g = pd.phonon_decay_rate()[sel]
    q = pd.q[sel]
    ex = EP.phonon_decay_rate_2d(q, T, M, MU, C, DP, RHO, exact=True)
    deg = EP.phonon_decay_rate_2d(q, T, M, MU, C, DP, RHO, exact=False)
    assert np.allclose(g, ex, rtol=1e-6)
    # degenerate limit: Sommerfeld correction (var/2) g''/g, var = omega^2/12 + pi^2 T^2/3 of the window f - f'
    mid = q < 0.5
    assert np.allclose(g[mid], deg[mid], rtol=1e-4)
    assert np.allclose(g, deg, rtol=5e-4)
    small = q < 0.2
    assert np.allclose(deg[small], (M * DP ** 2 * q / (2 * np.pi * RHO * VF))[small], rtol=1e-2)   # sin a -> 1
    assert np.all(pd.phonon_decay_rate()[pd.q > 2 * KF + 0.1] == 0)                  # no absorption beyond 2 k_F


@pytest.mark.parametrize("gamma_b", [0.0, 1e-5, 1e-3])
def test_herring_limit(gamma_b):
    """Fast electron relaxation: S_drag = (1/2n) sum_q C_q tau_p / tau_pe exactly (Herring 1954)."""
    T = 0.05 * TBG
    pd = drag(T, gamma_e=1e2, gamma_b=gamma_b)
    tr = pd.transport()
    assert np.isclose(tr["S_drag"], pd.herring(), rtol=1e-5)
    if gamma_b > 0:
        S, _ = EP.herring_drag_2d(T, M, MU, C, DP, RHO, gamma_b)
        assert np.isclose(pd.herring(), S, rtol=1e-4)
    else:                                                              # saturation: S = C_ph / 2n (2D Debye)
        # the q sum is a trapezoid of q C_q ~ q at q -> 0: relative error (1/12) (h/T)^2 / (6 zeta(3)) = 7e-4
        C_ph = 6 * zeta(3) * T ** 2 / (2 * np.pi * C ** 2)
        assert np.isclose(tr["S_drag"], C_ph / (2 * NE), rtol=1.5e-3)
    assert np.isclose(tr["S_diff"], np.pi ** 2 * T / (3 * MU), rtol=1e-5)          # Mott, constant tau


def test_herring_low_temperature_law():
    gb = 0.1
    # corrections: 1/|sin a| - 1 ~ <q^2> / 8 k_F^2 = 28 (T/c)^2 / 8 k_F^2 (2e-3 at T = 0.0125 T_BG), gamma_pe/gamma_b
    dev = []
    for T in (0.00625 * TBG, 0.0125 * TBG):
        S, S_low = EP.herring_drag_2d(T, M, MU, C, DP, RHO, gb)
        dev.append(S / S_low - 1)
        assert abs(dev[-1]) < 3e-3, (T, S / S_low)
    assert 2.5 < dev[1] / dev[0] < 5                                   # the correction is O(T^2)
    Ts = np.array([0.0125, 0.025]) * TBG
    S = np.array([drag(T, gamma_e=1e2, gamma_b=gb).transport()["S_drag"] for T in Ts])
    assert abs(np.log(S[1] / S[0]) / np.log(2) - 3) < 0.03            # S_drag ~ T^3 (2D)


def test_clamped_phonons_and_onsager():
    T = 0.05 * TBG
    S = []
    for gb in (1e1, 1e2):
        pd = drag(T, gamma_e=1e-4, gamma_b=gb)
        S.append(pd.transport()["S_drag"])
    assert np.isclose(S[0] * 1e1, S[1] * 1e2, rtol=1e-3)              # S_drag ~ 1/gamma_b: zero when clamped
    pd = drag(T, gamma_e=1e-4, gamma_b=1e-4)
    tr, cl = pd.transport(), pd.transport(clamped=True)
    assert cl["S_drag"] == 0 and tr["S_drag"] > 0
    assert np.allclose(tr["L"], tr["L"].T, rtol=1e-10, atol=1e-14 * np.abs(tr["L"]).max())
    assert np.isclose(pd.peltier_drag(), T * pd.seebeck_drag(), rtol=1e-9)        # Pi_drag = T S_drag (Kelvin)
    assert np.isclose(tr["Pi_drag"], T * tr["S_drag"], rtol=1e-9)
    assert tr["sigma"] >= cl["sigma"]                                  # drifting phonons: smaller resistivity
    assert 1 / tr["sigma"] <= pd.variational_resistivity() * (1 + 1e-10)


def test_bloch_gruneisen_and_momentum_conservation():
    T = 0.05 * TBG
    pd = drag(T)
    cl = pd.transport(clamped=True)
    rv = pd.variational_resistivity(clamped=True)
    bg = EP.bloch_gruneisen_2d(T, KF, VF, DP, RHO, C)["rho"][0]
    assert np.isclose(rv, bg, rtol=1e-2), rv / bg                    # inelastic corrections O(m c / k_F)
    assert cl["rho"] <= rv * (1 + 1e-10)
    # no momentum sinks: rho -> 0, linear in gamma, given by the drift (exact trial function as gamma -> 0)
    rho = []
    for g in (1e-10, 1e-11):
        p = drag(T, gamma_e=g, gamma_b=g)
        x = p.drift()
        ref = T * float(x @ (p.relax * x)) / float(p.B[:, 0] @ x) ** 2
        rho.append(p.transport()["rho"])
        assert np.isclose(rho[-1], ref, rtol=1e-3)
    assert np.isclose(rho[0] / rho[1], 10, rtol=1e-3)
    assert rho[0] < 1e-3 * cl["rho"]
