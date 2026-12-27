"""Spin pumping and ISHE detection (qinetic.experiments.spin_pumping): closed forms of Tserkovnyak-Brataas-Bauer,
Mosendz et al. and Ando et al.; precession cones from LSWT modes of a dipolar ferromagnetic layer and of a Neel
antiferromagnet (Cheng et al. 2014) against Kittel and Keffer-Kittel."""
import copy
import math

import numpy as np
import pytest

from qinetic.experiments import spin_pumping as SP
from qinetic.experiments.nonlocal_pt import PtContact
from qinetic.inputs import config as C
from qinetic.models import dipolar as DP
from qinetic.units import HBAR, MU_B


def test_cone_and_ellipse():
    w, g = 2 * math.pi * 4e9, 2.1e19
    th = 0.03
    assert SP.pumped_current(w, g, cone=th) == pytest.approx(SP.pumped_current(w, g, math.sin(th), math.sin(th)))
    assert SP.pumped_current(w, g, cone=th) == pytest.approx(HBAR * w * g / (4 * math.pi) * math.sin(th) ** 2)


def test_driven_film_at_resonance_is_ando():
    """Linearized LLG at the Kittel resonance: |m_x| = h / (alpha (2H + 4piM)), |m_y| = gamma (H + 4piM)|m_x|/w and
    the dc pump equals Ando et al.'s closed form (corrections O(alpha^2))."""
    fourpiM, f, h, alpha, g = 10706.0, 4e9, 4.5, 0.008, 2.1e19
    w = 2 * math.pi * f
    H = SP.kittel_field(w, fourpiM)
    assert (w / SP.GAMMA_E) ** 2 == pytest.approx(H * (H + fourpiM), rel=1e-12)
    p = SP.driven_film_precession(w, H, fourpiM, h, alpha)
    mx = h / (alpha * (2 * H + fourpiM))
    assert abs(p["mx"]) == pytest.approx(mx, rel=1e-4)
    assert abs(p["my"]) == pytest.approx(SP.GAMMA_E * (H + fourpiM) * mx / w, rel=1e-4)
    js = HBAR * g / (4 * math.pi) * p["cross"]
    assert js == pytest.approx(SP.ando_spin_current(w, fourpiM, h, alpha, g), rel=1e-4)
    assert js == pytest.approx(SP.pumped_current(w, g, abs(p["mx"]), abs(p["my"])), rel=1e-6)


def test_damping_enhancement_and_linewidth():
    """Delta alpha = g mu_B g_r / (4 pi M_s d); the half-width increase Delta alpha w / gamma gives g_r back."""
    g_r, Ms, d, f = 2.1e19, 8.52e5, 15e-9, 4e9
    da = SP.gilbert_enhancement(g_r, Ms, d, g=2.0)
    assert da == pytest.approx(2.0 * MU_B * g_r / (4 * math.pi * Ms * d))
    dH = da * 2 * math.pi * f / SP.GAMMA_E                          # Oe
    assert SP.mixing_conductance_from_linewidth(10.0 + dH, 10.0, f, Ms, d) == pytest.approx(g_r, rel=1e-12)


def test_ishe_voltage_is_mosendz_eq10():
    pt = PtContact(thickness=15e-9, sigma_e=2.42e6, theta=0.0067, lambda_s=10e-9, length=1e-3)
    w, g, th = 2 * math.pi * 4e9, 2.1e19, 0.02
    V = SP.ishe_voltage(SP.pumped_current(w, g, cone=th), pt)
    assert V == pytest.approx(SP.mosendz_voltage(0.0067, g, 1e-3, 10e-9, w, 2.42e6, 15e-9, th), rel=1e-12)


def test_ferromagnetic_layer_mode_pumping_and_ellipse():
    """Dipolar monolayer magnetized in plane (x): w = sqrt(h (h + 1.5 c S E_d)) (c = sum 1/R^3 of the square lattice),
    ellipse |m_z| / |m_y| = sqrt(h / (h + 1.5 c S E_d)), pump per magnon -2 w / S whatever the ellipticity."""
    S, Ed, h, n = 3.0, 0.02, 0.4, 1e-3
    m = DP.film_ferromagnet(1, S, -1.0, B=h, Ed=Ed)
    c = DP.square_lattice_sum()
    p = SP.precession_from_mode(m, n)
    assert p["omega"] == pytest.approx(np.sqrt(h * (h + 1.5 * c * S * Ed)), rel=1e-10)
    Z = p["Z"][0]
    assert abs(Z[0]) < 1e-12
    assert abs(Z[2]) / abs(Z[1]) == pytest.approx(np.sqrt(h / (h + 1.5 * c * S * Ed)), rel=1e-10)
    cross = SP.precession_from_mode(m, n, axis=(1, 0, 0))["cross"][0]
    assert cross == pytest.approx(-2 * p["omega"] * n / S, rel=1e-10)


NEEL = {"model": {"S": 1.0}, "lattice": {"a1": [1.0, 1.0], "a2": [1.0, -1.0], "sites": [[0, 0], [1, 0]],
                                         "spins": [1, -1]},
        "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}], "anisotropy": {"K": -0.05}, "field": {"Bz": 0.1}}


def test_antiferromagnet_modes_and_pumping():
    """Neel square lattice (w_E = 4JS = 4, w_A = 0.05, B = 0.1): the two k = 0 modes at w_0 -+ B (Keffer-Kittel);
    the spin +1 mode pumps +, the spin -1 mode -, each (u^2 + v^2) = (w_E + w_A)/w_0 times a ferromagnet per magnon
    per spin (sublattice average, Cheng et al. 2014); the BdG form of the same model agrees."""
    model = C.model_from_config(copy.deepcopy(NEEL))
    lo, hi = SP.keffer_kittel(4.0, 0.05, 0.1)
    n = 1e-3
    enh = SP.afm_pumping_enhancement(4.0, 0.05)
    p0 = SP.precession_from_mode(model, n, band=0, S=1.0)
    p1 = SP.precession_from_mode(model, n, band=1, S=1.0)
    assert p0["omega"] == pytest.approx(lo, rel=1e-10) and p1["omega"] == pytest.approx(hi, rel=1e-10)
    assert np.mean(p0["cross"]) == pytest.approx(+lo * n * enh, rel=1e-10)       # per site: (w n_c / S)(u^2 + v^2)/...
    assert np.mean(p1["cross"]) == pytest.approx(-hi * n * enh, rel=1e-10)
    cfg = copy.deepcopy(NEEL)
    cfg["lattice"].pop("spins")
    cfg["lattice"]["directions"] = [[0, 0, 1], [0, 0, -1]]
    bdg = C.model_from_config(cfg)
    if bdg.bdg:
        q = SP.precession_from_mode(bdg, n, band=0)
        assert np.mean(q["cross"]) == pytest.approx(np.mean(p0["cross"]), rel=1e-8)


def test_mnf2_resonance():
    """MnF2, H_E = 526 kOe, H_A = 8.2 kOe: w_0 / 2 pi = 2.80 GHz/kOe sqrt(H_A (2H_E + H_A)) = 261 GHz, the measured
    zero-field antiferromagnetic resonance (8.7 cm^-1, Johnson and Nethercot, Phys. Rev. 114, 705 (1959))."""
    g = 2.0 * MU_B / (2 * math.pi * HBAR) * 1e-4 * 1e3 / 1e9          # GHz per kOe
    f = SP.keffer_kittel(526.0, 8.2, gamma=g)[0]
    assert f == pytest.approx(8.7 * 29.9792458, rel=1e-2)
