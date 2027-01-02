"""Keldysh Green's functions of Bogoliubov bosons, engines/keldysh_bosons.py: the clean limit of the Smrcka-Streda
thermal formula is the Matsumoto-Murakami kappa_xy and the spin Nernst coefficient of the kinetic theory
(responses.linear, kinetic.linear_MM) for a number-conserving kagome ferromagnet and for the Bogoliubov honeycomb
antiferromagnet (PT symmetric, and with a field); the closed-form (mu) and density (e) routes agree; workers do not
change the bits; the spectral function and its sum rule; the on-shell rates of the Gilbert and Born self-energies are
the rates of engines.lifetimes."""
import os

import numpy as np
import pytest

from qinetic.inputs import config as C
from qinetic.engines import impurity as IM
from qinetic.engines import keldysh_bosons as KB
from qinetic.engines import lifetimes as LT
from qinetic.engines import responses as RS
from qinetic.engines.kinetic import QKTGrid, linear_MM

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KAGOME = os.path.join(ROOT, "tutorials", "04_lattices_and_orders", "input.toml")
AFM = os.path.join(ROOT, "examples", "afm_honeycomb.toml")


def _model(path, Bz=None):
    cfg = C.load(path)
    if Bz is not None:
        cfg.setdefault("field", {})["Bz"] = Bz
    return C.model_from_config(cfg)


@pytest.fixture(scope="module")
def kagome():
    return QKTGrid(_model(KAGOME), N=12)


@pytest.fixture(scope="module")
def afm():
    return QKTGrid(_model(AFM), N=12)


@pytest.fixture(scope="module")
def afm_field():
    return QKTGrid(_model(AFM, Bz=0.2), N=12)


def test_weights_and_phi():
    """Phi_p(e) = int dmu mu^p (-n') [theta(mu - e) - theta(-e)] by quadrature, both signs of e."""
    T = 0.7
    x, w = KB._panels(0.0, 60 * T, 0.01, 8)
    for p in (1, 2):
        for e in (0.3, 1.5, -0.4, -2.0):
            if e > 0:
                sel = x > e
                ref = np.sum((w * KB.weight(x, T, p))[sel])
            else:                                      # -int_{-inf}^{e} = -int_{|e|}^{inf} of the reflected weight
                sel = x > -e
                ref = -np.sum((w * KB.weight(-x, T, p))[sel])
            assert np.isclose(KB.phi(e, T, p), ref, rtol=1e-6), (p, e)


@pytest.mark.parametrize("case,T", [("kagome", 5.0), ("afm_field", 0.5)])
def test_clean_limit_is_matsumoto_murakami(case, T, request):
    g = request.getfixturevalue(case)
    kmm, amm = linear_MM(g, T)
    assert np.isclose(KB.clean_transport(g, T, "heat"), kmm, rtol=1e-10, atol=1e-14)
    lin = RS.linear(g, T, "heat", "gradient")
    assert np.isclose(KB.clean_transport(g, T, "heat"), lin["hall"] / g.cell_area, rtol=1e-8)


def test_spin_nernst_clean_limit_pt_antiferromagnet(afm):
    """PT symmetric: kappa_xy = 0, spin Nernst finite; the Keldysh clean limit equals responses.linear (transport)."""
    T = 0.5
    lin = RS.linear(afm, T, "spin", "gradient")
    a = KB.clean_transport(afm, T, "spin")
    assert abs(a) > 1e-4
    assert np.isclose(a, lin["hall"] / afm.cell_area, rtol=1e-8)
    assert abs(KB.clean_transport(afm, T, "heat")) < 1e-12 * abs(a)


def test_gamma_to_zero_converges_to_the_kinetic_result(afm_field):
    T = 0.5
    r = KB.transport_hall(afm_field, T, [0.2, 0.1, 0.05], "heat")
    dev = np.abs(r["value"] / r["clean"] - 1)
    assert r["imag"] < 1e-10 * abs(r["clean"])
    assert dev[2] < dev[1] < dev[0] and dev[2] < 2e-2, dev
    assert 2.5 < dev[1] / dev[2] < 6, dev                   # O(Gamma^2)


def test_mu_and_energy_routes_agree(afm):
    """Constant Gamma: closed energy integrals + mu grid == Bastin density with G' on an energy grid."""
    T, gam = 0.5, 0.15
    bb = KB.BosonBands(afm)
    a = KB.transport_hall(afm, T, gam, "spin")["value"][0]
    b = KB.transport_hall_sigma(afm, T, KB.ConstantGamma(gam, bb.eta), "spin", width=0.05)
    assert b["imag"] < 1e-10 * abs(a)
    assert np.isclose(a, b["value"], rtol=1e-6)


def test_panel_width_converged(afm_field):
    T = 0.5
    a = KB.transport_hall(afm_field, T, 0.1, "heat")["value"][0]
    b = KB.transport_hall(afm_field, T, 0.1, "heat", width=0.05)["value"][0]
    assert np.isclose(a, b, rtol=1e-8)


def test_workers_do_not_change_the_bits(afm_field):
    a = KB.transport_hall(afm_field, 0.5, 0.1, "heat", workers=1, chunk=40)["value"]
    b = KB.transport_hall(afm_field, 0.5, 0.1, "heat", workers=3, chunk=40)["value"]
    assert np.array_equal(a, b)
    s = KB.hall_density(afm_field, [0.5, 1.5], KB.Gilbert(0.05, 2), "spin", workers=1, chunk=40)[0]
    t = KB.hall_density(afm_field, [0.5, 1.5], KB.Gilbert(0.05, 2), "spin", workers=3, chunk=40)[0]
    assert np.array_equal(s, t)


def test_spectral_function_lorentzians_and_sum_rule(afm):
    bb = KB.BosonBands(afm)
    gam = 0.05
    om = np.linspace(-4, 4, 4001)
    A = KB.spectral_function(bb.H[:4], bb.eta, om, KB.ConstantGamma(gam, bb.eta))
    ref = sum(2 * gam / ((om[:, None] - bb.L[None, :4, n]) ** 2 + gam ** 2) for n in range(bb.d))
    assert np.allclose(A, ref, rtol=1e-9, atol=1e-12)
    assert np.all(A > 0)
    # Gilbert (ohmic bath): peaks at both poles (the hole pole w < 0 included) are positive; a ferromagnetic mode
    # has A = 2 alpha w / ((w - w0)^2 + alpha^2 w^2), odd sign below w = 0 as a bosonic spectral function
    Ag = KB.spectral_function(bb.H[:1], bb.eta, om, KB.Gilbert(0.02, bb.d))[:, 0]
    for L in bb.L[0]:
        assert Ag[np.argmin(np.abs(om - L))] > 0
    w0 = 1.3
    Af = KB.spectral_function(np.array([[[w0]]]), np.eye(1), om, KB.Gilbert(0.02, 1))[:, 0]
    assert np.allclose(Af, 2 * 0.02 * om / ((om - w0) ** 2 + (0.02 * om) ** 2), rtol=1e-10, atol=1e-14)


def test_onshell_rates_are_the_lifetimes_rates():
    m = _model(AFM)
    N, sig = 10, 0.25
    g = QKTGrid(m, N=N)
    st = LT.grid_states(m, N, (0.0, np.inf), sig)
    imps = IM.site_impurities(m, 0.01, 1.0)
    life = LT.Lifetimes(st, {"A": imps[0], "B": imps[1], "gilbert": LT.GilbertDamping(0.01)})
    rt = life.rates()
    born = KB.onshell_rates(g, KB.BornSelfEnergy(g, imps, sig))
    gil = KB.onshell_rates(g, KB.Gilbert(0.01, g.d))
    assert np.allclose(born, life.on_grid(values=rt["A"] + rt["B"]), rtol=1e-10)
    assert np.allclose(gil, LT.gilbert_rates(g, 0.01), rtol=1e-12)
    # exchange enhancement at k = 0 (Kamra et al. 2018): Gamma = alpha A_0
    A0 = float(np.real(m.H(np.zeros((1, 2)))[0, 0, 0]))
    assert np.isclose(gil[0, 0, 0] / 2, 0.01 * A0, rtol=1e-9)


def test_analytic_born_is_kramers_kronig_of_the_onshell_one(afm):
    imps = IM.site_impurities(afm.model, 0.05, 1.0)
    an = KB.BornSelfEnergy(afm, imps, 0.25, kind="analytic")
    on = KB.BornSelfEnergy(afm, imps, 0.25, kind="onshell", cutoff=50.0)
    e = np.array([-2.0, -0.3, 0.4, 1.7])
    Sa, So = an(e), on(e)
    herm = lambda X: 0.5 * (X + np.conj(np.swapaxes(X, -1, -2)))          # noqa: E731
    assert np.allclose(Sa - herm(Sa), So, atol=1e-12)                    # same anti-Hermitian part
    h = 1e-5
    assert np.allclose(an.derivative(e), (an(e + h) - an(e - h)) / (2 * h), rtol=1e-6, atol=1e-9)
    # principal part: real part of the local G0 at a point far from all poles is the plain resolvent
    bb = KB.BosonBands(afm)
    z = 40.0
    G0 = np.einsum("kam,km,kbm->ab", bb.T, bb.s / (z - bb.L), np.conj(bb.T)) * bb.w[0]
    ref = sum(nV2 * U @ G0 @ np.conj(U).T for nV2, U in an.terms)
    assert np.allclose(an([z])[0], ref, rtol=1e-3)


def test_quasiparticle_projection_tends_to_kinetic_full_sigma_does_not(afm_field):
    """Gilbert damping in a Bogoliubov magnet: the diagonal of T^dag Sigma T (the kinetic rates) gives the kinetic
    kappa_xy as alpha -> 0; the full Sigma (alpha-beta mixing, bare bubble) adds a term independent of alpha."""
    T = 0.5
    cl = KB.clean_transport(afm_field, T, "heat")
    qp, full = [], []
    for al in (0.02, 0.01):
        sg = KB.Gilbert(al, afm_field.d)
        qp.append(KB.transport_hall_sigma(afm_field, T, sg, "heat", width=0.02, projection="quasiparticle")["value"])
        full.append(KB.transport_hall_sigma(afm_field, T, sg, "heat", width=0.02)["value"])
    dq = np.abs(np.array(qp) / cl - 1)
    assert dq[1] < dq[0] < 0.2
    assert abs(full[0] / cl - 1) > 0.5
    assert np.isclose(full[0] - cl, full[1] - cl, rtol=0.05)
