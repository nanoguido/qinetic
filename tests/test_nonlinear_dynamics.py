"""Nonlinear Boltzmann dynamics of antiferromagnetic magnons (four-magnon 2-2 and 1-3 processes) and of phonons
(three-phonon normal and umklapp processes): exact conservation laws, H theorem, linearization = the collision
operators of the package, generalized Gibbs end states (engines.time_dependent, section 3)."""
import numpy as np
import pytest

from qinetic.engines import channels as CH
from qinetic.engines import lifetimes as LT
from qinetic.engines import magnon_interactions as MI
from qinetic.engines import phonon_scattering as PS
from qinetic.engines import time_dependent as TD
from qinetic.models.lattice import preset
from qinetic.models.phonons import build_phonons, spring_block


# ====================================================================== generalized Gibbs fit
def test_gibbs_fit_recovers_temperature_and_potentials():
    rng = np.random.default_rng(1)
    E = rng.uniform(0.2, 3.0, 80)
    Q = np.c_[(np.arange(80) % 2 == 0), (np.arange(80) % 2 == 1)].astype(float)
    n = TD.gibbs_occupation(E, 1.0, 0.7, [0.1, -0.05], Q)
    T, mu = TD.gibbs_fit(E, n, 1.0, Q)
    assert abs(T - 0.7) < 1e-11 and np.max(np.abs(mu - [0.1, -0.05])) < 1e-11
    k = rng.normal(size=(80, 2))
    E2 = 1.0 + np.linalg.norm(k, axis=1)
    n2 = TD.gibbs_occupation(E2, 1.0, 0.5, [0.1, 0.02], k)                       # drifting Planck
    T2, u = TD.gibbs_fit(E2, n2, 1.0, k)
    assert abs(T2 - 0.5) < 1e-11 and np.max(np.abs(u - [0.1, 0.02])) < 1e-11
    T3, mu3 = TD.gibbs_fit(E, n, 1.0, np.ones((80, 1)))                       # = thermal_fit
    assert np.allclose((T3, mu3[0]), TD.thermal_fit(E, n, 1.0), rtol=1e-10)


# ====================================================================== antiferromagnet: four-magnon processes
@pytest.fixture(scope="module")
def afm():
    hc = MI.AntiferromagnetQuartic.honeycomb()                                # S = 1, J = 1, D2 = 0.3, K = -0.1
    st = LT.grid_states(hc.quadratic_model(), 6, (0.0, np.inf), 0.3, shift=0.0)
    alpha = (hc.spin[st.grid[3]] < 0).astype(float)
    return hc, st, alpha


def test_afm_processes_linearize_to_the_process_matrix(afm):
    """Each physical process listed once (rate 2 pi |M|^2 g / N^2 n_in! n_out!): the linearization at the Bose
    distribution equals AntiferromagnetQuartic.process_matrix, and the nonlinear Jacobian equals -C W^-1."""
    hc, st, alpha = afm
    T = 0.7
    pr = TD.afm_four_magnon_processes(hc, st, processes=("2-2", "1-3"), balance_T=T, workers=1)
    n = MI.bose(st.E, T)
    s = np.ones(st.P)
    C = TD.linearized_operator(pr, n, s).toarray()
    ref = hc.process_matrix(st, T, st.sigma, processes=("2-2", "1-3", "3-1"), workers=1)
    assert np.abs(C - ref).max() < 1e-11 * np.abs(ref).max()
    nb = TD.NonlinearBoltzmann(st.E, s, st.m)
    for p in pr:
        nb.add(p)
    assert np.abs(nb.derivative(n)).max() < 1e-12 * np.abs(C).max()           # Bose at T_b: stationary
    W = n * (1 + n)
    h = 1e-7
    for j in (0, st.P // 2, st.P - 1):
        dn = np.zeros(st.P); dn[j] = h * W[j]
        col = (nb.derivative(n + dn) - nb.derivative(n - dn)) / (2 * h)       # d(dn/dt)/d phi_j
        assert np.abs(col + C[:, j]).max() < 1e-6 * np.abs(C).max()
    lb = TD.LinearBoltzmann(C, W, mode="eigen")
    life = LT.Lifetimes(st, {"4m": CH.FourMagnonChannel(hc, T, processes=("2-2", "1-3", "3-1"))}, T=T)
    lb2 = TD.LinearBoltzmann.from_lifetimes(life, mode="eigen")
    assert np.allclose(np.sort(lb.rates), np.sort(lb2.rates), rtol=1e-8, atol=1e-10 * lb.rates.max())


def test_afm_two_stage_relaxation_conserves_numbers_then_spin(afm):
    """Pumped alpha magnons: the 2-2 processes conserve N_alpha and N_beta exactly (two chemical potentials in the
    end state), the 1-3 processes then leave only S^z = N_beta - N_alpha (one chemical potential, mu_beta =
    -mu_alpha); entropy production >= 0 throughout."""
    hc, st, alpha = afm
    beta = 1 - alpha
    T = 0.7
    n0 = MI.bose(st.E, T) + 0.3 * alpha * np.exp(-0.5 * ((st.E - 2.0) / 0.3) ** 2)
    Q2 = np.c_[alpha, beta]
    Sz = beta - alpha
    Tb, _ = TD.gibbs_fit(st.E, n0, 1.0, Q2, st.m)
    p22 = TD.afm_four_magnon_processes(hc, st, processes=("2-2",), balance_T=Tb, workers=1)
    nb = TD.NonlinearBoltzmann(st.E, np.ones(st.P), st.m)
    nb.add(p22[0])
    lam = TD.LinearBoltzmann(TD.linearized_operator(p22, MI.bose(st.E, Tb), np.ones(st.P)),
                             MI.bose(st.E, Tb) * (1 + MI.bose(st.E, Tb)), mode="eigen").rates
    slow = np.min(lam[lam > 0])
    t = np.linspace(0.0, 25.0 / slow, 11)
    n = nb.evolve(n0, t, rtol=1e-10, atol=1e-14, method="LSODA")
    for q in (alpha, beta, Sz):
        Nq = n @ (st.m * q)
        assert np.max(np.abs(Nq - Nq[0])) < 1e-12 * np.max(np.abs(Nq[0])) + 1e-15
    assert np.all([nb.entropy_production(x) >= -1e-15 for x in n])
    T1, mu1 = TD.gibbs_fit(st.E, n[-1], 1.0, Q2, st.m)
    dev = np.max(np.abs(n[-1] - TD.gibbs_occupation(st.E, 1.0, T1, mu1, Q2))) / np.max(n[-1])
    assert dev < 1e-4 and mu1[0] - mu1[1] > 1e-2
    # add the 1-3 processes: only S^z survives
    pall = TD.afm_four_magnon_processes(hc, st, processes=("2-2", "1-3"), balance_T=T1, workers=1)
    nb2 = TD.NonlinearBoltzmann(st.E, np.ones(st.P), st.m)
    for p in pall:
        nb2.add(p)
    W = MI.bose(st.E, T1) * (1 + MI.bose(st.E, T1))
    lb = TD.LinearBoltzmann(TD.linearized_operator(pall, MI.bose(st.E, T1), np.ones(st.P)), W, mode="eigen")
    assert lb.is_conserved(Sz, 1e-9) and not lb.is_conserved(alpha, 1e-6)
    slow2 = lb.relaxation_rate(alpha + beta)                  # Rayleigh quotient: an upper bound of the slow rate
    t2 = np.linspace(0.0, 40.0 / slow2, 11)
    n2 = nb2.evolve(n[-1], t2, rtol=1e-10, atol=1e-14, method="LSODA")
    S2 = n2 @ (st.m * Sz)
    assert np.max(np.abs(S2 - S2[0])) < 1e-12 * np.max(np.abs(n2 @ st.m))
    Na = n2 @ (st.m * alpha)
    assert abs(Na[-1] - Na[0]) > 1e-3 * Na[0]
    T2, mu2 = TD.gibbs_fit(st.E, n2[-1], 1.0, Q2, st.m)
    assert abs(mu2[0] + mu2[1]) < 1e-3 * abs(mu2[0] - mu2[1])
    assert abs(T2 / T1 - 1) < 2e-3                              # end state at the balance temperature
    assert np.all([nb2.entropy_production(x) >= -1e-15 for x in n2])


# ====================================================================== phonons: three-phonon processes
@pytest.fixture(scope="module")
def phonons():
    lat = preset("square")
    blocks = [(i, j, a, b, spring_block(d, kL=2.0)) for (i, j, a, b, d) in lat.shell(1)] + \
             [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in lat.shell(2)]
    dyn = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
    st = PS.grid_states(dyn, 7, sigma=0.3)
    tr = PS.ThreePhononTriples(st, dyn, PS.cubic_bonds(dyn.lattice, {1: 6.0, 2: 3.0}), workers=1)
    return dyn, st, tr


def test_three_phonon_processes_linearize_to_the_collision_operator(phonons):
    dyn, st, tr = phonons
    T = 1.0
    pr = [TD.three_phonon_processes(tr, p, balance_T=T) for p in ("normal", "umklapp")]
    n = MI.bose(st.E, T)
    W = n * (1 + n)
    C = TD.linearized_operator(pr, n, np.ones(st.P)).toarray()
    ref = W[:, None] * tr.matrix(T, "all")
    assert np.abs(C - ref).max() < 1e-12 * np.abs(ref).max()
    chs = {"normal": PS.ThreePhononChannel(tr, processes="normal"), "umklapp": PS.ThreePhononChannel(tr, processes="umklapp")}
    lb = TD.LinearBoltzmann.from_phonons(st, chs, T, mode="eigen")
    mine = TD.LinearBoltzmann(C, W, mode="eigen")
    assert np.allclose(np.sort(mine.rates), np.sort(lb.rates), rtol=1e-8, atol=1e-10 * lb.rates.max())


def test_normal_processes_conserve_momentum_and_relax_to_drifting_planck(phonons):
    dyn, st, tr = phonons
    T = 1.0
    q = st.q
    n0 = TD.gibbs_occupation(st.E, 1.0, T, [0.15, 0.0], q) + 0.2 * np.exp(-0.5 * ((st.E - 2.5) / 0.3) ** 2)
    Tb, u0 = TD.gibbs_fit(st.E, n0, 1.0, q, st.m)
    pN = TD.three_phonon_processes(tr, "normal", balance_T=Tb)
    nb = TD.NonlinearBoltzmann(st.E, np.ones(st.P), st.m)
    nb.add(pN)
    nB = MI.bose(st.E, Tb)
    lin = TD.LinearBoltzmann(TD.linearized_operator([pN], nB, np.ones(st.P)), nB * (1 + nB), mode="eigen")
    assert lin.n_zero_modes() == 2 and lin.is_conserved(q[:, 0], 1e-9) and lin.is_conserved(q[:, 1], 1e-9)
    t = np.linspace(0.0, 30.0 / np.min(lin.rates[lin.rates > 0]), 9)     # slowest non-conserved mode
    n = nb.evolve(n0, t, rtol=1e-10, atol=1e-14, method="LSODA")
    Pm = n @ (st.m[:, None] * q)
    assert np.max(np.abs(Pm - Pm[0])) < 1e-12 * np.max(np.abs(Pm[0]))
    assert np.all([nb.entropy_production(x) >= -1e-15 for x in n])
    T1, u1 = TD.gibbs_fit(st.E, n[-1], 1.0, q, st.m)
    dev = np.max(np.abs(n[-1] - TD.gibbs_occupation(st.E, 1.0, T1, u1, q))) / np.max(n[-1])
    assert dev < 2e-3 and abs(u1[0] / u0[0] - 1) < 2e-2 and abs(u1[1]) < 1e-10
