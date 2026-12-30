"""Virtual spectroscopy: ARPES (electron-phonon kink, Franck-Condon replicas), Brillouin light scattering (Stokes /
anti-Stokes, magneto-optical selection, Damon-Eshbach asymmetry), EELS (2D RPA plasmon, f-sum rule), STM (Dynes,
zero-bias BCS conductance) and optical absorption / two-magnon Raman, against closed forms."""
import numpy as np
import pytest
from scipy.integrate import quad

from qinetic.engines import bethe_salpeter as BS
from qinetic.engines import electron_phonon as EP
from qinetic.experiments import arpes as AR
from qinetic.experiments import bls as BL
from qinetic.experiments import eels as EE
from qinetic.experiments import optical as OP
from qinetic.experiments import stm as ST
from qinetic.experiments import neutron as NE
from qinetic.models import dipolar as DP

TRAPZ = getattr(np, "trapezoid", None) or np.trapz


# ------------------------------------------------------------------ ARPES
def es_finite_band(w, lam, w0, EF, W):
    """T = 0 Engelsberg-Schrieffer self-energy of a flat band [-E_F, W] (Re Sigma(0) subtracted)."""
    a = 0.5 * lam * w0
    f = lambda x: a * (np.log(np.abs((x - w0) / (x - w0 - W))) + np.log(np.abs((x + w0 + EF) / (x + w0))))
    return f(w) - f(0.0)


@pytest.fixture(scope="module")
def ep():
    band = AR.Band(mass=1.0, E_F=0.5)
    return band, AR.PhononSelfEnergy(band, omega0=0.05, lam=0.6, T_K=2.0, W=2.0, gamma_imp=0.004, n_grid=3000)


def test_arpes_rate_is_electron_phonon_rate(ep):
    band, se = ep
    nu = np.array([-0.2, 0.01, 0.2])                  # final states inside the band: no masking
    g = EP.frohlich_monolayer_rate(nu, band.E_F, band.m_code, se.omega0, se.G, se.T)
    assert np.allclose(se.rate(nu), g, rtol=1e-12)
    assert np.allclose(-2 * np.imag(se(nu)) - se.gamma_imp, g, rtol=1e-6)
    assert abs(g[2] / (np.pi * se.lam * se.omega0) - 1) < 1e-6        # Gamma = pi lambda omega0 above omega0


def test_arpes_engelsberg_schrieffer(ep):
    band, se = ep
    w = np.array([-0.3, -0.12, -0.02, 0.015, 0.09, 0.4])
    ref = es_finite_band(w, se.lam, se.omega0, band.E_F, se.W)
    assert np.allclose(np.real(se(w)), ref, rtol=2e-3, atol=2e-5)
    lam_eff = se.lam * (1 - 0.5 * se.omega0 * (1 / (se.omega0 + se.W) + 1 / (se.omega0 + band.E_F)))
    assert abs(se.mass_enhancement() / lam_eff - 1) < 3e-3


def test_arpes_mdc_dispersion_gives_re_sigma(ep):
    band, se = ep
    k = np.linspace(0.3 * band.k_F, 1.4 * band.k_F, 4001)
    w = np.array([-0.15, -0.03, -0.01])
    I = AR.spectral_function(band, se, k, w)
    km = AR.mdc_peaks(k, I)
    assert np.allclose(w - band.xi(km), np.real(se(w)), atol=2e-4)


def test_franck_condon_poisson():
    w = np.linspace(-1.2, 0.3, 15001)
    A = AR.franck_condon(w, 0.0, a=1.3, omega0=0.1, fwhm=0.002)
    assert abs(TRAPZ(A, w) - 1) < 5e-3
    x, h = AR.edc_peaks(w, A)
    assert np.allclose(np.diff(x[:4]), -0.1, atol=2e-5)
    assert abs(h[1] / h[0] - 1.3) < 2e-3
    a = AR.huang_rhys(lambda q: np.full_like(q, 2.0), 0.5, 3.0)
    assert abs(a - 2.0 * 4.5 / (2 * np.pi) / 0.25) < 1e-10


# ------------------------------------------------------------------ BLS
def test_bls_thermal_ratio_and_circular_selection():
    p = DP.yig_film(5e-9, 1000.0, cell=1)
    model = DP.film_ferromagnet(1, p["S"], p["J"], B=p["h"])          # one layer, exchange only, m0 = x
    T = BL.kelvin_to_model(30.0)
    q = np.array([0.01, 0.0])
    c_lin = BL.optical_vector([1, 0, 0], [0, 1, 0], [1, 0, 0], K=1.0)   # i K (E_out x E_in) = -i K z, transverse
    E, IS, IAS = BL.line_weights(model, q, c_lin, T)
    assert abs(IAS / IS - np.exp(-E / T)) < 1e-10
    c = BL.optical_vector([1, 0, 0], [0, 1, 0], [1, 0, 0], K=1.0, G=0.4)        # -i K z + G y
    u = NE.spin_vertices(model, q[None])[0]                            # rows: e^+ (particle), e^- (hole)
    ratio = abs(np.dot(c, u[1])) ** 2 / abs(np.dot(c, u[0])) ** 2
    E, IS, IAS = BL.line_weights(model, q, c, T)
    assert abs(ratio - 1) > 0.1
    assert abs(IAS / IS / (np.exp(-E / T) * ratio) - 1) < 1e-8


def test_bls_damon_eshbach_surface_asymmetry():
    p = DP.yig_film(30e-9, 1000.0, cell=4)
    m = DP.film_ferromagnet(p["L"], p["S"], p["J"], B=p["h"], Ed=p["Ed"])
    c = np.array([0.0, 0.0, 1.0])                                       # polar geometry: one component
    q = np.array([0.0, 1.5 / p["d"]])                                   # k perpendicular to M (along y): DE
    E1, S1, A1 = BL.line_weights(m, q, c, T=100.0, delta=1.0)
    E2, S2, A2 = BL.line_weights(m, -q, c, T=100.0, delta=1.0)
    assert abs(E1 - E2) < 1e-9 * E1
    R1, R2 = A1 / S1 * np.exp(E1 / 100.0), A2 / S2 * np.exp(E2 / 100.0)     # thermal factor removed
    assert abs(R1 * R2 - 1) < 1e-8                                      # q -> -q swaps the two surfaces
    assert abs(np.log(R1)) > 0.05                                        # surface-localized modes: asymmetric
    Eu, Su, Au = BL.line_weights(m, q, c, T=100.0)                      # uniform depth: thermal ratio only
    assert abs(Au / Su - np.exp(-Eu / 100.0)) < 1e-8


def test_bls_wavevector():
    assert abs(BL.bls_wavevector(90.0, 532.0) - 4 * np.pi / 532e-9) < 1e-3


# ------------------------------------------------------------------ EELS
def test_lindhard_closed_form_against_quadrature():
    g = BS.ElectronGas2D(m=1.0, kF=1.0, eps=2.0)
    q = 0.3
    w = np.array([0.5, 0.9, 1.5])                                      # above the continuum edge 0.345
    ref = np.real(g.chi0(q, w))
    ours = np.real(EE.lindhard_2d(q, w, 1.0, 1.0, eta=0.0))
    assert np.allclose(ours, ref, rtol=1e-5)
    assert abs(EE.lindhard_2d(0.5, 0.0, 1.0, 1.0).real + 1 / np.pi) < 1e-12
    assert EE.lindhard_2d(0.3, 0.2, 1.0, 1.0).imag < 0                  # retarded, inside the continuum


def test_plasmon_and_f_sum():
    gas = EE.Gas2D(kF=1.0, m=1.0, eps_b=2.0)
    g = BS.ElectronGas2D(m=1.0, kF=1.0, eps=2.0)
    w, Z = gas.plasmon(0.3)
    assert abs(w / g.plasmon(0.3) - 1) < 1e-5
    assert abs(gas.plasmon(1e-4)[0] / gas.omega_p(1e-4) - 1) < 2e-2
    for q in (0.3, 2.5):                                               # with and without a pole
        s, ref = gas.fsum(q)
        assert abs(s / ref - 1) < 1e-6
    assert np.isnan(gas.plasmon(2.5)[0])


def test_gas_lab_units():
    gas = EE.Gas2D.lab(1e12, 0.067, 12.9)
    assert abs(gas.density / (EE.BOHR_A * 1e-8) ** 2 - 1e12) < 1e3


# ------------------------------------------------------------------ STM
def test_dynes_and_zero_bias():
    E = np.array([0.5, 1.5, 3.0, -1.5])
    assert np.allclose(ST.dynes_dos(E, 1.0), [0, 1.5 / np.sqrt(1.25), 3 / np.sqrt(8), 1.5 / np.sqrt(1.25)])
    assert abs(ST.dynes_dos(0.0, 1.0, 0.1) - 0.1 / np.sqrt(1.01)) < 1e-12
    for T in (0.1, 0.3, 1.0):
        num = 2 * quad(lambda u: np.cosh(u) * ST.thermal_window(np.cosh(u), T), 0, 40, limit=200, epsrel=1e-12)[0]
        assert abs(ST.zero_bias_bcs(1.0, T) / num - 1) < 1e-9
    assert abs(ST.zero_bias_bcs(1.0, 0.02) / (np.sqrt(2 * np.pi / 0.02) * np.exp(-50)) - 1) < 0.02
    Eg = np.linspace(-12, 12, 96001)
    G = ST.conductance([0.0, 4.0], Eg, ST.dynes_dos(Eg, 1.0, 1e-4), 0.3)
    assert abs(G[0] / ST.zero_bias_bcs(1.0, 0.3) - 1) < 3e-2 and abs(G[1] - 1.04) < 0.03


# ------------------------------------------------------------------ optics
def test_dirac_free_absorbance_and_raman_ratio():
    assert abs(OP.dirac_free_conductance(1.0, 0.0) * 4 * np.pi * OP.ALPHA - np.pi * OP.ALPHA / 4) < 1e-15
    r = BS.SquareAFMRaman(S=0.5, J=1.0)
    sh = np.linspace(500, 5000, 46)
    IS, IAS = OP.raman_spectrum(r, sh, J_meV=130.0, T_K=300.0, n=120, n_nu=401)
    T_cm = 300.0 * 0.0861733 * OP.CM_PER_MEV
    ok = IS > 0
    assert np.allclose(IAS[ok] / IS[ok], np.exp(-sh[ok] / T_cm), rtol=1e-3)


def test_bls_experiment_table():
    """The [[experiment]] type = "bls" path: YIG layer in GHz units (energy_meV = h x 1 GHz in meV), lengths in l."""
    p = DP.yig_film(5e-9, 1000.0, cell=1)
    model = DP.film_ferromagnet(1, p["S"], p["J"], B=p["h"])
    E_meV = 6.62607015e-34 * 1e9 / 1.602176634e-22
    out = BL.experiment(model, {"omega": {"start": -6.0, "stop": 6.0, "num": 241}, "T": 300.0, "fwhm": 0.1},
                        E_meV, p["l"] * 1e10)
    assert np.allclose(np.linalg.norm(out["q"]), BL.bls_wavevector(45.0, 532.0) * p["l"])
    assert abs(out["anti_stokes_weight"] / out["stokes_weight"] - np.exp(-out["frequency"] /
               BL.kelvin_to_model(300.0))) < 1e-10
    i = np.argmax(out["intensity"])
    assert abs(abs(out["omega"][i]) - out["frequency"]) < 0.06
