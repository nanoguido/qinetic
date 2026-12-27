"""Electron-phonon scattering (engines/electron_phonon.py): the Bloch-Gruneisen resistivity of a 2D metal against
the closed form and its asymptotes (rho ~ T^4 below T_BG, 2 pi lambda_tr T above; Hwang and Das Sarma, PRB 77, 115449
(2008); Allen, PRB 17, 3725 (1978)), the full linearized Boltzmann solution against the relaxation-time
approximation, the inelastic operator (detailed balance, energy integral, variational bound), the SSH vertex
against a frozen-phonon calculation in real space, and lattice phonons against the BdG phonon model."""
import numpy as np
import pytest

from qinetic.engines import electron_phonon as EP
from qinetic.engines import lifetimes as LT
from qinetic.engines.kinetic import QKTGrid
from qinetic.inputs import config as C
from qinetic.models.lattice import preset
from qinetic.models.quadratic import build_quadratic

# parabolic band k^2 / 2m - E_F, deformation potential D, LA phonons omega = c q, mass density rho
MASS, EF, C_L, RHO, DPOT = 0.5, 1.0, 0.02, 1.0, 0.05
KF = np.sqrt(2 * MASS * EF); VF = KF / MASS; TBG = 2 * C_L * KF


def parabola(m=MASS, EF=EF):
    def H(k):
        k = np.atleast_2d(k)
        return (np.sum(k ** 2, axis=1) / (2 * m) - EF)[:, None, None].astype(complex)

    def dH(k, a):
        k = np.atleast_2d(k)
        return (k[:, a] / m)[:, None, None].astype(complex)
    return H, dH


def continuum_channel(T, c_T=None):
    ph = EP.ContinuumPhonons(C_L, c_T, RHO)
    return EP.ElectronPhononChannel(EP.DeformationPotential(ph, DPOT), T)


@pytest.fixture(scope="module")
def fermi_circle():
    H, dH = parabola()
    st = LT.shell(H, 0.0, 0, n_phi=2048, dH=dH, k_max=3 * KF)
    ch = continuum_channel(TBG)
    ch.spectral(st)
    return st, ch


def _times(st, ch, T):
    life = LT.Lifetimes(st, {"electron-phonon": ch.at(T)})
    tr, qp = life.transport_times(full=True), life.transport_times(full=False)
    return tr, qp, life


@pytest.mark.parametrize("t", [0.02, 0.1, 1.0, 10.0])
def test_bloch_gruneisen_2d_closed_form(fermi_circle, t):
    """Full Boltzmann 1/tau_tr and RTA 1/tau_qp on the Fermi circle = the angular integrals of the closed form."""
    st, ch = fermi_circle
    T = t * TBG
    tr, qp, life = _times(st, ch, T)
    ref = EP.bloch_gruneisen_2d(T, KF, VF, DPOT, RHO, C_L)
    assert np.ptp(1 / tr) < 1e-9 * np.mean(1 / tr)                   # isotropic: psi = v exactly
    assert np.isclose(np.mean(1 / tr), ref["inv_tau_tr"][0], rtol=1e-6)
    assert np.isclose(np.mean(1 / qp), ref["inv_tau_qp"][0], rtol=1e-6)
    sxx = life.conductivity()[0, 0]
    assert np.isclose(1 / sxx, ref["rho"][0], rtol=1e-6)
    assert np.isclose(1 / sxx, EP.variational_resistivity(life), rtol=1e-8)


def test_bloch_gruneisen_asymptotes(fermi_circle):
    """T << T_BG: 1/tau_tr ~ T^4 (24 zeta(4) prefactor), RTA ~ T^2; T >> T_BG: 2 pi lambda_tr T, lambda_tr from
    Allen's alpha^2_tr F = N_F D^2 / rho c^2."""
    st, ch = fermi_circle
    lo = np.array([0.01, 0.02]) * TBG
    tr = np.array([np.mean(1 / _times(st, ch, T)[0]) for T in lo])
    qp = np.array([np.mean(1 / _times(st, ch, T)[1]) for T in lo])
    ref = EP.bloch_gruneisen_2d(lo, KF, VF, DPOT, RHO, C_L)
    slope = lambda y: np.log(y[1] / y[0]) / np.log(2)
    assert np.isclose(slope(tr), slope(ref["inv_tau_tr"]), atol=1e-4)
    assert np.isclose(slope(qp), slope(ref["inv_tau_qp"]), atol=1e-4)
    # the local exponents approach 4 and 2 with corrections O((T/T_BG)^2): about 4.007 and 2.002 here
    assert abs(slope(tr) - 4) < 0.02 and abs(slope(qp) - 2) < 0.01
    assert np.isclose(tr[0], ref["low_tr"][0], rtol=3e-3)
    assert np.isclose(qp[0], ref["low_qp"][0], rtol=3e-3)
    assert qp[0] / tr[0] > 100                                        # small-angle scattering: RTA fails at low T
    el = EP.eliashberg(st, ch)
    lam = ref["N_F"] * DPOT ** 2 / (RHO * C_L ** 2)
    assert np.isclose(el["N_F"], ref["N_F"], rtol=1e-10)
    assert np.allclose(el["lam_tr"], lam, rtol=1e-8)
    assert np.isclose(el["lam"], lam, rtol=1e-6)
    T = 20 * TBG
    tr_hi, qp_hi, _ = _times(st, ch, T)
    assert np.isclose(np.mean(1 / tr_hi), 2 * np.pi * lam * T, rtol=1e-3)   # F(x) = 1/x - x/12: x <= 0.1
    assert np.isclose(np.mean(1 / qp_hi), np.mean(1 / tr_hi), rtol=1e-3)   # RTA = full at high T (isotropic)


def test_alpha2F_integrates_to_lambda(fermi_circle):
    st, ch = fermi_circle
    dw = 2.2 * C_L * KF / 400
    w = (np.arange(400) + 0.5) * dw                                    # bin centres up to omega_max = 2 c k_F
    el = EP.eliashberg(st, ch, omega=w)
    lam_tr = 2 * np.sum(el["a2F_tr"] / w) * dw
    assert np.isclose(lam_tr, el["lam_tr"][0], rtol=2e-2)
    T = 0.3 * TBG                                                      # Allen's formula with the spectral function
    inv = 4 * np.pi * np.sum(el["a2F_tr"] * EP.thermal_factor(w / T)) * dw
    assert np.isclose(inv, EP.bloch_gruneisen_2d(T, KF, VF, DPOT, RHO, C_L)["inv_tau_tr"][0], rtol=2e-2)


def test_matthiessen_isotropic_continuum(fermi_circle):
    """Two isotropic channels: psi = v solves both, the transport rates add (Matthiessen exact)."""
    st, ch = fermi_circle
    T = 0.2 * TBG
    imp = LT.ConstantRate(3e-4, "boundary")
    both = LT.Lifetimes(st, {"electron-phonon": ch.at(T), "boundary": imp})
    tr = np.mean(1 / both.transport_times())
    assert np.isclose(tr, np.mean(1 / _times(st, ch, T)[0]) + 3e-4, rtol=1e-8)


# ---------------------------------------------------------------------- inelastic operator
@pytest.fixture(scope="module")
def stacked():
    """E_F = 4 (T << E_F), shells every T/4 in +-8 T."""
    EF4 = 4.0
    kF, vF = np.sqrt(2 * MASS * EF4), np.sqrt(2 * MASS * EF4) / MASS
    H, dH = parabola(EF=EF4)
    T = 2 * C_L * kF
    E = np.linspace(-8 * T, 8 * T, 65)
    st = EP.shell_stack(H, E, 0, n_phi=64, dH=dH, k_max=3 * kF)
    fs = LT.shell(H, 0.0, 0, n_phi=64, dH=dH, k_max=3 * kF)
    ph = EP.ContinuumPhonons(C_L, None, RHO)
    ch = EP.ElectronPhononChannel(EP.DeformationPotential(ph, DPOT), T, mode="inelastic")
    qe = EP.ElectronPhononChannel(EP.DeformationPotential(ph, DPOT), T)
    return st, fs, ch, qe, T


def test_inelastic_detailed_balance_and_quasielastic_limit(stacked):
    st, fs, ch, qe, T = stacked
    W = ch.pair_rates(st)
    s = st.m * st.weights(T)
    A = s[:, None] * W * st.m[None, :]
    assert np.allclose(A, A.T, rtol=1e-10, atol=1e-14 * np.max(A))  # w_l W_ll' = P_ll'/T symmetric
    life = EP.ThermalLifetimes(st, {"electron-phonon": ch}, T)
    rho_var = EP.variational_resistivity(life, T)
    rho_full = 1 / life.conductivity(T)[0, 0]
    rho_qe = 1 / LT.Lifetimes(fs, {"ep": qe}).conductivity()[0, 0]
    # energy integral of the inelastic kernel = the quasi-elastic kernel (trapezoid in E with step T/4)
    assert np.isclose(rho_var, rho_qe, rtol=1e-2), (rho_var, rho_qe)
    assert rho_full <= rho_var * (1 + 1e-10)                           # variational principle
    assert rho_full > 0.9 * rho_var
    rates = ch.rates(st)                                               # thermal average of the decay rate
    qe_rate = np.mean(qe.rates(fs))
    assert np.isclose(np.sum(s * rates) / np.sum(s), qe_rate, rtol=1e-2)


# ---------------------------------------------------------------------- lattice: phonons, SSH vertex, BG
def _phonons(lattice, masses, kL=1.0, kT=0.0, directions="xy"):
    cfg = {"model": {"hamiltonian": "phonons"}, "lattice": {"type": lattice},
           "phonons": {"masses": masses, "directions": directions},
           "force": [{"shell": 1, "longitudinal": kL, "transverse": kT}]}
    return C.model_from_config(cfg)


@pytest.mark.parametrize("lattice,dirs", [("square", "xy"), ("honeycomb", "xy")])
def test_lattice_phonons_match_bdg_model(lattice, dirs):
    model = _phonons(lattice, [1.0] if lattice == "square" else [1.0, 2.0], 1.0, 0.4, dirs)
    g = QKTGrid(model, N=6, shift=0.37)
    om, e = EP.LatticePhonons(model).modes(g.k)
    ref = np.sort(g.L, axis=-1)[..., om.shape[-1]:]
    assert np.allclose(np.sort(om, axis=-1), ref, atol=1e-9)
    D = EP.LatticePhonons(model).dynamical_matrix(g.k.reshape(-1, 2))
    ee = e.reshape(-1, *e.shape[-3:])[..., EP.LatticePhonons(model).comp].reshape(len(D), om.shape[-1], -1)
    lhs = np.einsum("pij,pnj->pni", D, ee)
    assert np.allclose(lhs, (om.reshape(len(D), -1) ** 2)[..., None] * ee, atol=1e-9)


def _haldane_electrons(mu=0.3):
    lat = preset("honeycomb")
    hop = [(0, 1, 0, 0, -1.0), (0, 1, -1, 1, -1.0), (0, 1, 0, 1, -1.0),
           (0, 0, 1, 0, 0.1j), (0, 0, -1, 1, 0.1j), (0, 0, 0, -1, 0.1j),
           (1, 1, 1, 0, -0.1j), (1, 1, -1, 1, -0.1j), (1, 1, 0, -1, -0.1j)]
    return build_quadratic(lat, onsite=[(0, 0.2), (1, -0.2)], hoppings=hop, statistics="fermi", mu=mu)


def _frozen_phonon(model, beta, Nc, k_i, u_i, q, A, eps=1e-6):
    """<psi_f| dH/du |psi_i> on a periodic Nc x Nc cluster, the hoppings t |d|^-beta of the displaced atoms."""
    lat, pos = model.lattice, np.asarray(model.positions, float)
    d = pos.shape[0]
    cells = [(a, b) for a in range(Nc) for b in range(Nc)]
    index = {c: n for n, c in enumerate(cells)}
    Lc = np.array([a * lat.a1 + b * lat.a2 for a, b in cells])

    def H(u):                                                          # u (Nc^2, d, 2) real displacements
        M = np.zeros((Nc * Nc * d, Nc * Nc * d), complex)
        for (n1, n2), X in model.hoppings.items():
            R = n1 * lat.a1 + n2 * lat.a2
            for i in range(d):
                for j in range(d):
                    d0 = pos[j] + R - pos[i]
                    if abs(X[i, j]) < 1e-12 or d0 @ d0 < 1e-12:
                        continue
                    for (a, b), L in index.items():
                        Lp = index[((a + n1) % Nc, (b + n2) % Nc)]
                        dn = d0 + u[Lp, j] - u[L, i]
                        M[L * d + i, Lp * d + j] += X[i, j] * (np.linalg.norm(dn) / np.linalg.norm(d0)) ** (-beta)
        return M

    def dH(u):
        return (H(eps * u) - H(-eps * u)) / (2 * eps)
    field = np.exp(1j * Lc @ q)[:, None, None] * A[None]               # (cells, d, 2) complex
    dHc = dH(field.real) + 1j * dH(field.imag)
    k_f = k_i + q
    E, U = np.linalg.eigh(model.H(k_f[None])[0])
    psi = lambda k, u: (np.exp(1j * Lc @ k)[:, None] * u[None]).ravel() / Nc
    out = []
    for n in range(d):
        out.append(np.conj(psi(k_f, U[:, n])) @ dHc @ psi(k_i, u_i))
    return np.array(out), U


def test_ssh_vertex_against_frozen_phonons():
    el = _haldane_electrons()
    ph = EP.LatticePhonons(_phonons("honeycomb", [1.0, 1.0], 1.0, 0.0))
    beta, Nc = 2.5, 4
    lat = el.lattice
    vert = EP.BondStretching(el, ph, beta)
    rng = np.random.default_rng(3)
    for (j1, j2), (m1, m2) in (((1, 2), (1, 0)), ((3, 1), (2, 3)), ((0, 0), (1, 1))):
        k_i = (j1 * lat.b1 + j2 * lat.b2) / Nc
        q = (m1 * lat.b1 + m2 * lat.b2) / Nc
        A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        Ei, Ui = np.linalg.eigh(el.H(k_i[None])[0])
        for n in range(2):
            ref, Uf = _frozen_phonon(el, beta, Nc, k_i, Ui[:, n], q, A)
            ours = [vert.amplitudes((k_i + q)[None], Uf[:, m][None], k_i[None], Ui[:, n][None],
                                    A[None, None, None])[0, 0, 0] for m in range(2)]
            assert np.allclose(ours, ref, atol=1e-7), (ours, ref)


@pytest.fixture(scope="module")
def square_metal():
    """Square lattice, t = 1 near the band bottom (k_F ~ 0.63), phonons c_L = 0.02, c_T = 0.014."""
    lat = preset("square")
    el = build_quadratic(lat, hoppings=[(0, 0, 1, 0, -1.0), (0, 0, 0, 1, -1.0)], statistics="fermi", mu=-3.6)
    ph = EP.LatticePhonons(_phonons("square", [2500.0], 1.0, 0.5))
    st = LT.model_shell(el, 0.0, 0, n_phi=768, k_max=1.5)
    ch = EP.ElectronPhononChannel(EP.BondStretching(el, ph, 2.0), 1e-3)
    ch.spectral(st)
    return st, ch


def test_lattice_bloch_gruneisen(square_metal):
    st, ch = square_metal
    rho = lambda T: 1 / LT.Lifetimes(st, {"ep": ch.at(T)}).conductivity()[0, 0]
    T1 = 5e-4                                                          # ~0.03 T_BG of the TA branch
    assert abs(np.log(rho(2 * T1) / rho(T1)) / np.log(2) - 4) < 0.1
    el = EP.eliashberg(st, ch)
    assert np.isclose(el["lam_tr"][0], el["lam_tr"][1], rtol=1e-6)    # C4
    T = 2.0                                                            # >> omega_max ~ 0.04
    life = LT.Lifetimes(st, {"ep": ch.at(T)})
    sig = life.conductivity()
    assert abs(sig[0, 1]) < 1e-10 * sig[0, 0] and np.isclose(sig[0, 0], sig[1, 1], rtol=1e-8)
    rho_var = EP.variational_resistivity(life)
    slope = 2 * np.pi * el["lam_tr"][0] / float(st.m @ st.v[:, 0] ** 2)
    assert np.isclose(rho_var / T, slope, rtol=1e-4)                  # Allen: rho = 2 pi lambda_tr T / (N_F <v_x^2>)
    assert 1 / sig[0, 0] <= rho_var * (1 + 1e-10) and 1 / sig[0, 0] > 0.95 * rho_var
