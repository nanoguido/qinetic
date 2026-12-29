"""Optical deformation potential, static screening and magnon drag in engines.electron_phonon:
LatticeDrag2D with an Einstein branch and the zeroth-order optical deformation potential against the exact isotropic
solution, the MoS2 rates and RTA mobility of Kaasbjerg, Thygesen and Jacobsen (PRB 85, 115317 (2012)), the
screened Herring drag of graphene (T^3 -> T^5, n^(-1/2) -> n^(-3/2); Bhargavi, Kubakaddi and Ford,
arXiv:1704.00210), and magnon drag (2D saturation C_m / n, weak-coupling T^(3/2) law; the 3D hydrodynamic formula
of Watzman et al., PRB 94, 144407 (2016))."""
import numpy as np
import pytest

from qinetic.engines import electron_phonon as EP
from qinetic.engines.lifetimes import ConstantRate
from qinetic.models.mos2_kaasbjerg import HBAR_EVS, KB_EV, MU_CM2, mos2_mobility, mos2_rate


# ----------------------------------------------------------------------------------- optical deformation potential
def test_einstein_odp_drag_equals_exact_isotropic_solution():
    """Parabolic band + Einstein branch with a constant (zeroth-order ODP) coupling, phonons clamped: the scattering is
    isotropic, so the exact conductivity is sum (-df/dE) (E + mu) / Gamma(E) / 2 pi with the Pauli-blocked rate of
    frohlich_monolayer_rate (G = D0^2 / 2 rho omega; Kaasbjerg Eq. (31) without Pauli factors)."""
    m, mu, T, rho, D0 = 1.0, 1.0, 0.05, 1.0, 0.3
    om = 2 * T                                              # = 16 h with steps = 8: the energy delta is exact
    ein = EP.EinsteinPhonons(om, density=rho)
    st = EP.polar_phonon_states(ein, 0.004, 1000, n_phi=4)
    cp = EP.OpticalDeformationPotential(ein, D0)
    assert np.allclose(cp.g2(st), D0 ** 2 / (2 * rho * om))
    ld = EP.LatticeDrag2D(EP.ParabolicBand(m, mu), st, cp, T, steps=8, window=10.0)
    sig = ld.transport(clamped=True)["sigma"]
    G = D0 ** 2 / (2 * rho * om)
    ref, _ = EP.frohlich_monolayer_conductivity(T, mu, m, om, G, energies=ld.E)
    # the energy cells h = T / steps of the Fermi window: deviation 2.4, 1.5, 0.9, 0.7 % for steps = 2, 4, 8, 16
    assert np.isclose(sig, ref, rtol=1.2e-2), sig / ref
    # no Pauli blocking, E > omega: Kaasbjerg's (m D0^2 / 2 rho omega) (2 N + 1)
    r = EP.optical_deformation_rate_2d(np.array([0.5 * om, 2 * om]), om, D0, rho, m, T)
    N = 1 / np.expm1(om / T)
    assert np.allclose(r, m * G * np.array([N, 2 * N + 1]))


def test_mos2_zeroth_order_rates_fig6():
    """Zeroth-order ODP rates (K LO + Gamma HP) at 300 K: Fig. 6 of Kaasbjerg et al. shows ~1.2e12 1/s below
    the emission threshold and ~7e12 1/s above.  Ours: 0.9e12 and 6.9e12 (the LO energy at K is read from their
    Fig. 3, so 25 % below threshold where the rate ~ e^(-omega/T) is sensitive to it)."""
    rate, m, T = mos2_rate(300, parts=("odp0",))
    below, above = rate(np.array([0.01, 0.1])) / HBAR_EVS
    assert 0.6e12 < below < 1.4e12, below
    assert np.isclose(above, 7e12, rtol=0.1), above


def test_mos2_rta_mobility():
    """Phonon-limited RTA mobility of n-type MoS2 at n = 1e11 cm^-2 (Kaasbjerg et al. 2012): ~410 cm^2/Vs at 300 K
    and ~2450 at 100 K, mu ~ T^-gamma with gamma = 1.69 near room temperature.  Ours: 438, 2503, 1.68.  Tolerance
    10 %: four intervalley phonon energies are read from their Fig. 3 (not tabulated)."""
    mob = {TK: mos2_mobility(TK) for TK in (100.0, 250.0, 300.0, 350.0)}
    assert np.isclose(mob[300.0], 410, rtol=0.1), mob
    assert np.isclose(mob[100.0], 2450, rtol=0.1), mob
    gam = -np.log(mob[350.0] / mob[250.0]) / np.log(350 / 250)
    assert np.isclose(gam, 1.69, rtol=0.05), gam


# ----------------------------------------------------------------------------------- screening
def test_dielectric_functions():
    kF, qTF = 1.0, 3.0
    q = np.array([0.5, 1.9, 2.5, 10.0])
    tf, li, di = EP.thomas_fermi_2d(qTF), EP.lindhard_2d_static(kF, qTF), EP.dirac_rpa_static(kF, qTF)
    assert np.allclose(li(q[:2]), tf(q[:2])) and np.allclose(di(q[:2]), tf(q[:2]))
    assert np.all(li(q[2:]) < tf(q[2:]))
    # graphene at q >> 2 k_F: Pi -> pi q / 8 k_F (interband), eps -> 1 + pi q_TF / 8 k_F
    assert np.isclose(di(1e4), 1 + np.pi * qTF / (8 * kF), rtol=1e-3)
    # graphene q_TF = 4 e2 k_F / (kappa v_F)
    assert np.isclose(EP.thomas_fermi_wavevector(4 * kF / (2 * np.pi * 1.0), e2=0.5), 2.0)


def test_screened_dirac_drag_t5_and_inverse_density_three_halves():
    """Herring drag of graphene with Thomas-Fermi screening, T << T_BG and thermal q << q_TF: S = S_bare
    (20 pi^2 / 7)(T / c q_TF)^2 ~ T^5, and with q_TF ~ k_F S ~ n^(-3/2) (Bhargavi, Kubakaddi and Ford)."""
    c, rho, D, vF, Lb, alpha_g = 0.02, 1.0, 0.002, 1.0, 200.0, 10.0
    cont = EP.ContinuumPhonons(c, density=rho)
    S, S0 = {}, {}
    for mu in (0.5, 1.0):
        band = EP.DiracBand(vF, mu)
        qTF = 4 * alpha_g * mu / vF
        for T in (2e-4, 4e-4):
            st = EP.polar_phonon_states(cont, T / (4 * c), 100, n_phi=8)
            kw = dict(phonon_channels={"b": ConstantRate(c / Lb)}, gamma_e=1.0, degeneracy=4)
            S0[mu, T] = EP.LatticeDrag2D(band, st, EP.LatticeDeformationPotential(cont, D), T, **kw).herring()
            cp = EP.LatticeDeformationPotential(cont, D, screening=EP.thomas_fermi_2d(qTF))
            S[mu, T] = EP.LatticeDrag2D(band, st, cp, T, **kw).herring()
            ratio = EP.screened_drag_ratio_low_T(T, c, qTF)
            assert np.isclose(S[mu, T] / S0[mu, T], ratio, rtol=2e-2), (mu, T, S[mu, T] / S0[mu, T] / ratio)
    assert abs(np.log(S[1.0, 4e-4] / S[1.0, 2e-4]) / np.log(2) - 5) < 0.06
    assert np.isclose(S[0.5, 2e-4] / S[1.0, 2e-4], 8.0, rtol=3e-2)          # ~ k_F^-3 = n^(-3/2)


# ----------------------------------------------------------------------------------- magnon drag
def magnon_problem(T, gamma_b=0.0, D=0.05, g2=1e-3, m=0.5, mu=1.0, dq=0.01, n_q=150):
    mag = EP.MagnonBranch(D, q_max=dq * n_q + 1e-9)
    st = EP.polar_phonon_states(mag, dq, n_q, n_phi=8)
    ch = {"b": ConstantRate(gamma_b)} if gamma_b else None
    ld = EP.LatticeDrag2D(EP.ParabolicBand(m, mu), st, EP.ContactCoupling(g2), T, phonon_channels=ch,
                          gamma_e=1e-2)
    return ld, st


def test_magnon_drag_saturates_at_heat_capacity_over_density():
    """Magnons that lose momentum only to the electrons (no magnon relaxation): Herring's drag saturates at
    S = (s/d) C_m / n = C_m / n for omega = D q^2 in 2D (all magnon momentum handed to the carriers; the 2D
    analogue of Watzman et al. Eq. (2) with tau_em / tau_m = 0)."""
    T = 0.005
    ld, st = magnon_problem(T)
    n = ld.band.density()
    N = 1 / np.expm1(st.E / T)
    C_grid = float(np.sum(st.m * st.E ** 2 * N * (N + 1))) / T ** 2
    S = ld.herring()
    assert np.isclose(abs(S), C_grid / n, rtol=1e-3), (S, C_grid / n)
    assert np.isclose(C_grid, EP.boson_heat_capacity_2d(T, 0.05), rtol=1e-2)


def test_magnon_drag_weak_coupling_t_three_halves():
    """Weak coupling (magnon boundary relaxation >> electron damping): S = tau_b (1/n) sum C_q gamma_me(q) / ...,
    with the Landau damping gamma_me = g2 m D q / (pi v_F): S ~ T^(3/2) (magnon_drag_herring_2d)."""
    D, g2, m, mu, gb = 0.05, 1e-4, 0.5, 1.0, 1e-2
    out = {}
    for T in (1e-3, 2e-3):
        ld, st = magnon_problem(T, gamma_b=gb, D=D, g2=g2, dq=0.004, n_q=250)
        out[T] = abs(ld.herring())
        ref = EP.magnon_drag_herring_2d(T, D, g2, m, np.sqrt(2 * mu / m), ld.band.density(), 1 / gb)
        assert np.isclose(out[T], ref, rtol=3e-2), (T, out[T] / ref)
    assert abs(np.log(out[2e-3] / out[1e-3]) / np.log(2) - 1.5) < 0.05


def test_watzman_hydrodynamic_magnon_drag():
    """Watzman et al. (2016) Eq. (2), alpha_md = (2/3) C_m / (n e): with the stiffness D = 2.7e-21 eV m^2 for Fe
    (n = 2.36e21 cm^-3) alpha(10 K) ~ 0.5 uV/K and with 4.3e-21 eV m^2 for Co (n = 8.1e21 cm^-3) alpha(100 K)
    ~ 2.3 uV/K, the dashed curves of their Fig. 3.  (The paper prints 2.7e-22 and 4.3e-22 eV m^2; the curves and
    the standard stiffness of Fe, ~280 meV A^2, correspond to ten times these values.)"""
    kB_over_e = 86.17333262                                     # uV/K
    fe = EP.magnon_drag_thermopower_3d(KB_EV * 10, 2.7e-21, 2.36e27) * kB_over_e
    co = EP.magnon_drag_thermopower_3d(KB_EV * 100, 4.3e-21, 8.1e27) * kB_over_e
    assert np.isclose(fe, 0.49, rtol=0.03), fe
    assert np.isclose(co, 2.27, rtol=0.03), co
    assert np.isclose(EP.magnon_heat_capacity_3d(1.0, 1.0), 0.112928, rtol=1e-5)
