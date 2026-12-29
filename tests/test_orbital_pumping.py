"""Orbital pumping, inverse spin/orbital Hall detection and spin rectification (qinetic.experiments.orbital_pumping,
rectification tools of qinetic.experiments.spin_pumping).  Closed forms and exact separability; the Keller et al.
(2025) sign pattern is in tutorial 51."""
import math

import numpy as np
import pytest

from qinetic.experiments import orbital_pumping as OP
from qinetic.experiments import spin_pumping as SP

NB = OP.NormalMetal("Nb", 1.1e6, 4e-9, -0.0087, 5.9e-9, 0.10, 5e-9)
NI = OP.Ferromagnet("Ni", 6.0e3, 4.8e5, 0.03, 5e6, 10e-9, 0.02, 0.15, 5e-9, 2e19)


def _stack(**kw):
    return OP.Stack(NB, NI, **kw)


def test_driven_film_response_reduces_to_precession():
    w, fpm = 2 * math.pi * 8e9, 6e3
    H = SP.kittel_field(w, fpm)
    a = SP.driven_film_precession(w, H, fpm, 2.0, 0.03)
    b = SP.driven_film_response(w, H, fpm, h_ip=2.0, alpha=0.03)
    assert np.isclose(a["mx"], b["mx"]) and np.isclose(a["my"], b["my"]) and a["cross"] == pytest.approx(b["cross"])


def test_pumping_voltage_is_mosendz_without_orbital_and_shunt():
    nm = OP.NormalMetal("Pt", 2.42e6, 15e-9, 0.0067, 10e-9, 0.0, 5e-9)
    fm = OP.Ferromagnet("Py", 1.07e4, 8.52e5, 0.01, 0.0, 15e-9, 0.0, 0.0, 5e-9, 2.1e19)
    st = OP.Stack(nm, fm, f=4e9, length=1e-3)
    w, cone = st.omega, 0.2
    js = SP.pumped_current(w, fm.g_r, cone=cone)
    V = OP.pumping_voltage(st, js)
    assert V["total"] == pytest.approx(SP.mosendz_voltage(0.0067, 2.1e19, 1e-3, 10e-9, w, 2.42e6, 15e-9, cone),
                                       rel=1e-12)
    assert V["orbital"] == 0.0


def test_sign_reversal_window():
    lo, hi = OP.sign_reversal_window(NB, 0.15, 0.05)
    for theta, sgn_ni, sgn_fecob in ((0.5 * (lo + hi), 1, -1), (0.5 * lo, -1, -1), (2 * hi, 1, 1)):
        nb = OP.NormalMetal("Nb", NB.sigma, NB.thickness, NB.theta_SH, NB.lambda_s, theta, NB.lambda_L)
        tot = lambda eta: (OP.detected_current(1.0, nb.theta_SH, nb.lambda_s, nb.thickness)
                           + OP.detected_current(eta, theta, nb.lambda_L, nb.thickness))
        assert np.sign(tot(0.15)) == sgn_ni and np.sign(tot(0.05)) == sgn_fecob


def test_angular_separation_is_exact_channel_by_channel():
    st = _stack(h_op=1.0, I_nl=2e-3 * np.exp(0.7j), I_st=1e-3 * np.exp(-0.4j), xi_dl=0.5)
    phis = np.deg2rad(np.arange(0, 360, 15) + 7.5)
    sim = OP.simulate(st, phis, n_field=161)
    tot = OP.separate(sim)["decomposition"]
    for ch in ("pump", "amr_nl", "amr_st_fmr"):
        own = OP.separate(sim, ch)["decomposition"]
        assert own["residual"] < 1e-12 * (1 + max(abs(own[c]) for c in SP.ANGULAR_BASIS))
        assert tot[ch] == pytest.approx(own[ch], rel=1e-9, abs=1e-18)
    # the pump channel is mostly symmetric (V_A / V_S = 6.5 % here: the field-swept precession of an in-plane film
    # is not an exact Lorentzian, its ellipticity changes across the line) and its V_S is the resonance value
    p = OP.separate(sim, "pump")
    i90 = np.argmin(abs(phis - math.pi / 2))
    assert abs(p["VA"][i90]) < 0.1 * abs(p["VS"][i90])
    js_r = sim["j_s"][len(sim["H"]) // 2]
    assert p["decomposition"]["pump"] == pytest.approx(OP.pumping_voltage(st, js_r)["total"], rel=0.03)


def test_orbital_ratio_thickness_and_shunt():
    thin, thick = OP.with_thickness(_stack(), 3e-9), OP.with_thickness(_stack(), 15e-9)
    assert OP.orbital_ratio(thin.fm) < OP.orbital_ratio(thick.fm) < NI.eta_L
    assert thick.sheet_conductance > thin.sheet_conductance


def test_hall_table_import(tmp_path):
    p = tmp_path / "hall.dat"
    p.write_text("# E  sigma_SH  sigma_OH  (hbar/e)(Ohm cm)^-1\n-0.5, -150, 3000\n0.0 -100 3200\n0.5 -50 3400\n")
    h = OP.load_hall_table(str(p))
    assert h.at(0.25) == pytest.approx((-75.0, 3300.0))
    ts, to = h.angles(1.1e6)                                     # theta = 2 sigma_H / sigma_xx
    assert ts == pytest.approx(2 * -100 * 100 / 1.1e6) and to == pytest.approx(2 * 3200 * 100 / 1.1e6)
    q = tmp_path / "one.dat"
    q.write_text("200 5000\n")
    h2 = OP.load_hall_table(str(q), units="hbar/2e per ohm cm")
    assert h2.at() == pytest.approx((100.0, 2500.0))
    nb = h.metal("Nb", 1.1e6, 4e-9, 5.9e-9, 5e-9, orbital_efficiency=0.1)
    assert nb.theta_OH == pytest.approx(0.1 * to)


def test_hall_table_from_model_units():
    from qinetic.engines import torques as TQ
    m = TQ.go2018_sp_cubic()
    h = OP.hall_table_from_model(m, TQ.bz_grid(m, 12), [-1.0, -0.7], a_m=3e-10, T=0.05)
    assert h.energy.shape == (2,) and np.all(np.isfinite(h.sigma_OH))
    assert abs(h.sigma_OH[0]) > 100                              # thousands of (hbar/e)(Ohm cm)^-1 at a = 3 A
