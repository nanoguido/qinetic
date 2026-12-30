"""Ultrafast demagnetization with material parameters (engines/demagnetization.py): the spin-S level dynamics reduces
to Koopmans' S = 1/2 equation, the Weiss/Brillouin equilibrium is stationary, the 3TM conserves energy, Koopmans' R
formula reproduces the tabulated R, and the materials fall into Koopmans' type I (Ni, Co) and type II (Gd)."""
import numpy as np
import pytest

from qinetic.engines import demagnetization as DM
from qinetic.engines import time_dependent as TD


def test_spin_half_is_koopmans_equation():
    S, Tc, R = 0.5, 627.0, 17.2
    for m, Te, Tp in ((0.9, 400.0, 350.0), (0.5, 1500.0, 600.0), (0.2, 300.0, 900.0)):
        f = DM.level_populations(m, S, Tc)
        assert DM._levels(S) @ f / S == pytest.approx(m, rel=1e-12)
        dm = DM._levels(S) @ DM.spin_rates(f, S, Tc, R, Te, Tp) / S
        assert dm == pytest.approx(DM.m3tm_S_half_rate(m, Te, Tp, R, Tc), rel=1e-12)
        assert dm == pytest.approx(TD.m3tm_rate(m, Te, Tp, R, Tc), rel=1e-12)


@pytest.mark.parametrize("S", [0.5, 1.0, 3.5])
def test_weiss_equilibrium_is_stationary(S):
    Tc = 300.0
    for T in (100.0, 250.0, 295.0):
        m = float(DM.weiss_m(T, Tc, S)[0])
        assert m == pytest.approx(float(DM.brillouin(3 * S * Tc * m / ((S + 1) * T), S)), abs=1e-13)
        f = DM.level_populations(m, S, Tc)
        df = DM.spin_rates(f, S, Tc, 1.0, T, T)
        assert np.max(np.abs(df)) < 1e-11
    assert DM.weiss_m(0.5 * Tc, Tc, 0.5)[0] == pytest.approx(TD.weiss_magnetization(0.5 * Tc, Tc)[0], rel=1e-12)


def test_equilibrium_energy_is_the_2tm_end_state():
    mat = DM.material("Ni")
    E = DM.equilibrium_energy(mat, 300.0, 400.0)
    r = DM.m3tm(mat, np.linspace(-0.5, 30.0, 301), E, 0.05, T0=300.0)
    assert r["Te"][-1] == pytest.approx(400.0, rel=1e-5)
    assert r["Tp"][-1] == pytest.approx(400.0, rel=1e-5)


def test_three_temperature_energy_balance():
    t = np.linspace(-1.0, 20.0, 2001)
    gam, Cs, Cl = 6e3, 3e5, 2.2e6
    Q = 1e9
    r = DM.three_temperature_si(t, gam, Cs, Cl, 8e17, 6e17, 0.3e17, Q, 0.1, T0=300.0)
    E = 0.5 * gam * r["Te"] ** 2 + Cs * r["Ts"] + Cl * r["Tl"]
    assert E[-1] - E[0] == pytest.approx(Q, rel=1e-6)


def test_tables_and_koopmans_types():
    for name in ("Ni", "Co", "Gd"):
        mat = DM.material(name)
        assert mat.R_formula(mat.implied_g_ep()) == pytest.approx(mat.R, rel=1e-12)
    out = {}
    for name, T0 in (("Ni", 295.0), ("Co", 295.0), ("Gd", 120.0)):
        mat = DM.material(name)
        t = np.r_[np.linspace(-0.5, 5.0, 1101), np.linspace(5.05, 200.0, 800)]
        E = DM.equilibrium_energy(mat, T0, T0 + (100.0 if name != "Gd" else 80.0))
        r = DM.m3tm(mat, t, E, 0.05, T0=T0)
        f = DM.demag_features(r["t"], r["m"])
        out[name] = DM.koopmans_type(f, mat.tau_E(T0))
    assert out == {"Ni": "I", "Co": "I", "Gd": "II"}


def test_weiss_spin_heat_capacity_and_debye():
    n = 9.14e28
    T = np.array([200.0, 400.0, 600.0])
    E = lambda x: -1.5 * DM.KB * 631.0 * 0.5 * DM.weiss_m(x, 631.0) ** 2 / 1.5 * n      # S = 1/2: -(1/2) n kB Tc m^2
    h = 1e-3
    num = (E(T + h) - E(T - h)) / (2 * h)
    assert np.allclose(DM.weiss_spin_heat_capacity(T, 631.0, n), num, rtol=1e-6)
    assert DM.weiss_spin_heat_capacity(631.0 * (1 - 1e-7), 631.0, n)[0] == pytest.approx(1.5 * n * DM.KB, rel=1e-3)
    assert DM.weiss_spin_heat_capacity(700.0, 631.0, n)[0] == 0.0
    assert DM.debye_heat_capacity(5000.0, 450.0, n)[0] == pytest.approx(3 * n * DM.KB, rel=1e-3)
    lowT = DM.debye_heat_capacity(10.0, 450.0, n)[0]
    assert lowT == pytest.approx(12 * np.pi ** 4 / 5 * n * DM.KB * (10.0 / 450.0) ** 3, rel=1e-3)   # T^3 law


def test_lin2008_tables():
    G, Ce = DM.lin2008_table("Ni", "G"), DM.lin2008_table("Ni", "Ce")
    assert G(300.0) == pytest.approx(10.594e17) and Ce(300.0) == pytest.approx(3.6886e5)
    assert G(5000.0) < G(300.0) / 4                                   # Lin et al.: drop by 4.8 up to 5000 K
    assert DM.lin2008_table("Fe", "Ce")(300.0) == pytest.approx(3.5099e5)


def test_refined_m3tm_defaults_and_energy():
    """Defaults reproduce the Koopmans M3TM; with spin_heat the electrons pay the spin energy: total energy
    (electrons + phonons + mean-field spin energy) equals the absorbed energy."""
    mat = DM.material("Ni")
    t = np.linspace(-0.3, 6.0, 400)
    E = DM.equilibrium_energy(mat, 300.0, 380.0)
    a = DM.m3tm(mat, t, E, 0.05, T0=300.0)
    b = DM.m3tm(mat, t, E, 0.05, T0=300.0, g_ep=mat.g_ep, Ce=lambda T: mat.gamma_e * T)
    assert np.allclose(a["m"], b["m"], rtol=1e-6, atol=1e-8)
    c = DM.m3tm(mat, t, E, 0.05, T0=300.0, spin_heat=True, rtol=1e-10, atol=1e-12)
    n_at = 1 / mat.V_at
    Es = lambda m: -0.5 * 3 * DM.KB * mat.T_C * 0.5 / 1.5 * n_at * m ** 2
    tot = 0.5 * mat.gamma_e * (c["Te"] ** 2 - 300.0 ** 2) + mat.C_p * (c["Tp"] - 300.0) + Es(c["m"]) - Es(c["m0"])
    assert tot[-1] == pytest.approx(E, rel=1e-5)
    assert c["m"].min() > a["m"].min()                               # the spin energy cools the electrons


def test_beaurepaire_parameters_and_calibration():
    B = DM.BEAUREPAIRE_NI
    assert (B["gamma_e"], B["C_l"], B["G_el"], B["G_es"], B["G_sl"], B["T_C"]) == (6e3, 2.2e6, 8e17, 6e17, 3e16, 631.0)
    t = np.r_[np.linspace(-0.5, 5.0, 551), np.linspace(5.05, 12.0, 140)]
    r = DM.beaurepaire_3tm(t, "constant")
    assert r["features"]["Te_max"] == pytest.approx(675.0, abs=0.5)
    # energy conservation of the 3TM with C_e = gamma T and constant C_s, C_l
    s = r["Ts"][-1]
    tot = 0.5 * B["gamma_e"] * (r["Te"][-1] ** 2 - 300.0 ** 2) + B["C_s"] * (s - 300.0) + B["C_l"] * (r["Tl"][-1] - 300.0)
    assert tot == pytest.approx(r["E"], rel=1e-5)
