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
