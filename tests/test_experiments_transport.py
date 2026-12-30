"""Virtual transport experiments for phonons and electrons (tutorials 58-60): 3 omega, thermal Hall bar, chiral
phonon Zeeman splitting, nonlinear Hall lock-in, anomalous Hall of a metal, harmonic Hall SOT, Kerr microscopy of
edge accumulation, TR-MOKE.  Closed forms and round trips; all fast."""
import math

import numpy as np
import pytest

from qinetic.experiments import (three_omega as TO, thermal_hall_bar as TH, phonon_zeeman as PZ,
                                 nonlinear_hall_lockin as NH, anomalous_hall_metal as AH, harmonic_hall as HH,
                                 kerr_microscopy as KM, tr_moke as TM)
from qinetic.units import HBAR


# ------------------------------------------------------------------ 3 omega
def test_three_omega_slope_recovers_kappa():
    h = TO.LineHeater(b=5e-6, l=1e-3, R0=20.0, dRdT=0.05)
    kappa, C = 150.0, 1.63e6
    f = np.geomspace(100.0, 1000.0, 6)
    sw = TO.frequency_sweep(f, 10e-3, h, kappa, C)
    assert TO.kappa_from_slope(f, sw["V3"], 10e-3, h) == pytest.approx(kappa, rel=0.02)
    # out-of-phase part -P / (4 l kappa) in the linear regime
    assert np.imag(sw["dT"][0]) == pytest.approx(-sw["P"] / (4 * h.l * kappa), rel=0.03)
    # Cahill's rms two-frequency formula = the slope of the same two points
    v1, v3a, v3b = sw["V1"] / math.sqrt(2), np.real(sw["V3"][0]) / math.sqrt(2), np.real(sw["V3"][-1]) / math.sqrt(2)
    k2 = TO.kappa_from_slope(f[[0, -1]], sw["V3"][[0, -1]], 10e-3, h)
    assert TO.kappa_cahill_rms(v1, f[0], f[-1], v3a, v3b, h) == pytest.approx(k2, rel=1e-10)


def test_debye_callaway_engine_equals_radial_integral():
    # the single-cutoff Debye card (no normal processes): engine = radial integral, Callaway = RTA
    old = TO.SILICON_DEBYE
    k_engine = TO.kappa_debye(old, 300.0, n_k=200, n_dir=20)
    assert k_engine == pytest.approx(TO.kappa_debye_closed_form(old, 300.0, n=200), rel=1e-6)
    assert TO.kappa_debye(old, 300.0, L_boundary=1e-7, n_k=100, n_dir=8) < k_engine
    assert TO.kappa_debye(old, 300.0, method="callaway", n_k=100, n_dir=8) == pytest.approx(
        TO.kappa_debye(old, 300.0, n_k=100, n_dir=8), rel=1e-12)


def test_mhs_silicon_card():
    si = TO.SILICON
    # Callaway with one drift per branch (MHS Eqs. 3-4): engine = radial integrals
    k = TO.kappa_debye(si, 300.0, method="callaway", n_k=60, n_dir=8)
    assert k == pytest.approx(TO.kappa_debye_closed_form(si, 300.0, n=60, method="callaway"), rel=1e-8)
    assert k == pytest.approx(150.0, rel=0.1)            # measured ~1.5 W/cm/K (MHS Fig. 2)
    assert TO.kappa_debye(si, 300.0, n_k=60, n_dir=8) < 0.3 * k      # normal processes counted as resistive
    assert TO.kappa_debye(si, 300.0, method="callaway", n_k=60, n_dir=8, drift="common") < k
    # coefficients vs MHS Table III (two digits)
    ta = si.branches[1]
    assert si.B_U(ta) == pytest.approx(1.0e-19, rel=0.02) and si.B_N(ta) == pytest.approx(7.1e-13, rel=0.02)
    assert si.with_(coefficients="table").B_U(si.branches[0]) == 5.5e-20
    assert si.isotope_g() == pytest.approx(2.0e-4, rel=0.03)
    assert TO.GAN.isotope_g() == pytest.approx(2.74e-4, rel=0.01)
    ge = TO.GERMANIUM
    for br, bu, bn in ((ge.branches[0], 1.3e-19, 1.9e-23), (ge.branches[1], 1.6e-19, 3.7e-12)):
        assert ge.B_U(br) == pytest.approx(bu, rel=0.06) and ge.B_N(br) == pytest.approx(bn, rel=0.06)
    # isotope effect at 300 K (natural -> Gamma = 0) vs MHS Table III model column
    for c, ref in ((TO.GERMANIUM, 28.0), (si, 12.0), (TO.DIAMOND, 23.0)):
        kn = TO.kappa_debye_closed_form(c, 300.0, n=1000, method="callaway")
        kp = TO.kappa_debye_closed_form(c.with_(Gamma=0.0), 300.0, n=1000, method="callaway")
        assert 100 * (kp / kn - 1) == pytest.approx(ref, abs=2.0)
    # extra rates lower kappa; branch_rates keys
    r = TO.branch_rates(si, 1, np.array([1e13]), 300.0, 4e-3)
    assert set(r) == {"umklapp", "isotopes", "normal", "boundary"}
    k_x = TO.kappa_debye_closed_form(si, 300.0, n=200, method="callaway", extra={"x": lambda w, s: 1e-4 * w})
    assert k_x < TO.kappa_debye_closed_form(si, 300.0, n=200, method="callaway")


# ------------------------------------------------------------------ thermal Hall bar
def test_thermal_hall_bar_round_trip():
    bar = TH.HallBar(l=2e-3, w=1e-3, t=0.5e-3, offset_m=20e-6)
    K = np.array([[30.0, -0.08], [0.08, 30.0]])
    p = TH.bar_temperatures(1e-3, K, bar)
    m = TH.bar_temperatures(1e-3, K * np.array([[1, -1], [-1, 1]]), bar)     # -B: kxy -> -kxy
    r = TH.invert(1e-3, p["dTx"], p["dTy"], m["dTy"], bar)
    assert r["kxx"] == pytest.approx(30.0, rel=1e-5)
    assert r["kxy"] == pytest.approx(-0.08, rel=1e-5)          # the contact offset cancels in the odd part
    assert p["hall_angle"] == pytest.approx(-0.08 / 30.0)


# ------------------------------------------------------------------ chiral phonon Zeeman
def _diatomic_dynamics(M1, M2):
    from qinetic.inputs import config as C
    from qinetic.engines.phonon_scattering import Dynamics
    cfg = {"model": {"name": "diatomic", "hamiltonian": "phonons"}, "lattice": {"type": "honeycomb"},
           "phonons": {"masses": [M1, M2], "directions": "xy"},
           "force": [{"shell": 1, "longitudinal": 1.0, "transverse": 0.25}]}
    return Dynamics(C.model_from_config(cfg))


def test_phonon_moment_diatomic_and_zeeman_splitting():
    M1, M2, Z = 207.2, 127.6, 6.0
    dyn = _diatomic_dynamics(M1, M2)
    w0, eps, l = PZ.circular_doublet(dyn)
    assert np.sum(l) == pytest.approx(1.0, abs=1e-9)
    assert l[0] == pytest.approx(M2 / (M1 + M2), rel=1e-9)
    mu = PZ.phonon_moment(l, [Z, -Z], [M1, M2])["mu"]
    assert mu == pytest.approx(PZ.diatomic_moment(Z, M1, M2), rel=1e-9)
    unit = 2 * math.pi * 1e12                                    # code frequency 1 -> 1 THz
    w = PZ.zeeman_from_dynamics(dyn, [Z, -Z], 10.0, unit)
    pair = w[-2:]
    assert abs(pair[1] - pair[0]) == pytest.approx(2 * abs(mu) * 10.0 / HBAR, rel=1e-3)


# ------------------------------------------------------------------ nonlinear Hall
def test_nonlinear_hall_scaling_and_inversion():
    D, n, m = 0.5e-10, 1e17, 0.3 * 9.109e-31
    r = NH.r_parabolic(D, n, m)
    s = NH.hall_bar_signal(r, np.array([1e-6, 2e-6]), 1e-3, 5e-6, 3e-6)
    assert s["V2"][1] / s["V2"][0] == pytest.approx(4.0)
    assert NH.dipole_from_ratio(s["V2"][0], s["V1"][0], 5e-6, 3e-6, n, m) == pytest.approx(D, rel=1e-12)


# ------------------------------------------------------------------ anomalous Hall
def test_anomalous_hall_dheer_numbers():
    # Dheer (1967) as quoted by Yao et al. (2004): R_xy 4 pi M_s = 43.1e-13 Ohm cm/G x 21.6 kG, rho_xx = 9.5 uOhm cm
    rho_ah = 43.1e-13 * 21.6e3                                   # Ohm cm
    r = AH.rho_from_sigma(1032.0, 9.5)
    assert -r["rho_xy_leading"] * 100 == pytest.approx(rho_ah, rel=2e-3)
    assert r["rho_xy"] == pytest.approx(r["rho_xy_leading"], rel=1e-4)
    V = AH.hall_loop([-2.0, 2.0], 1e-3, 20e-9, 1e-9, B_sat=1.0)
    assert V[1] == pytest.approx(-V[0]) and V[1] == pytest.approx(1e-9 * 1e-3 / 20e-9)


# ------------------------------------------------------------------ harmonic Hall
@pytest.mark.parametrize("s", [1, -1])
def test_harmonic_hall_recovers_fields(s):
    dev = HH.Device(B_K=1.0, R_A=1.0, R_P=0.3, I0=1e-3, B_D=2e-3, B_F=3e-3, s=s)
    B = np.linspace(-0.08, 0.08, 9)
    res = HH.analyse(HH.sweep(dev, B, 0, n=16), HH.sweep(dev, B, 1, n=16), xi=0.3, s=s)
    assert res["Delta_L"] == pytest.approx(s * 2e-3, rel=0.03)
    assert res["Delta_T"] == pytest.approx(3e-3, rel=0.03)


def test_spin_hall_field_formula():
    # (hbar/2e) theta j / (Ms t): theta = 0.1, j = 1e11 A/m^2, Ms = 1e6 A/m, t = 1 nm -> 3.29 mT
    assert HH.fields_from_spin_hall(0.1, 1e11, 1e6, 1e-9) == pytest.approx(3.291e-3, rel=1e-3)


# ------------------------------------------------------------------ Kerr microscopy
def test_kerr_scan_narrow_probe_edge_value():
    from qinetic.engines.accumulation import open_bar_edge
    W, j, th, D, lam = 20e-6, 1e9, 0.01, 1e-3, 1e-6
    sc = KM.kerr_scan([0.0, W / 2 - 3 * lam], W, j, th, D, lam, C_MO=1e-20, w_probe=1e-8, thickness=1e-6, n=20001)
    assert abs(sc["theta_K"][0]) < 1e-12 * abs(sc["theta_K"][1])
    edge = open_bar_edge(th * j / 1.602176634e-19, D, lam, W) * math.exp(-3)
    assert sc["theta_K"][1] == pytest.approx(1e-20 * edge * 1e-6, rel=2e-3)
    assert KM.calibrate_C_MO(2e-7, 1e20, 1e-6) == pytest.approx(2e-21)


# ------------------------------------------------------------------ TR-MOKE
def test_trmoke_probe_and_energy():
    t = np.linspace(-0.5, 2.0, 501)
    assert np.allclose(TM.probe_convolve(t, np.ones_like(t), 0.1), 1.0)
    r = TM.trmoke_m3tm("Ni", 1.0, 0.3, 20e-9, t, tau_probe_ps=0.2)
    assert r["energy_density"] == pytest.approx(10.0 * 0.3 / 20e-9)
    assert r["features"]["m_min"] > r["features_true"]["m_min"]      # a long probe washes out the minimum
    assert TM.implied_absorptance(r["energy_density"], 1.0, 20e-9) == pytest.approx(0.3)
