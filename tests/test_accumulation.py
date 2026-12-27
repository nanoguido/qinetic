"""Drift-diffusion accumulation at surfaces and interfaces (engines/accumulation.py): closed forms, stacks against
experiments.edge_accumulation, coupled channels, engine coefficients, the kinetic-ribbon sum rule, tensor tools."""
import os

import numpy as np
import pytest

from qinetic.analysis import tools as AN
from qinetic.engines import accumulation as AC
from qinetic.engines import lifetimes as LT
from qinetic.engines.kinetic import QKTGrid
from qinetic.experiments import edge_accumulation as EA
from qinetic.geometries import realspace as RSP
from qinetic.inputs import config as C

EX = os.path.join(os.path.dirname(__file__), "..", "examples")


def test_open_bar_closed_form_and_open_faces():
    lay = AC.Layer(10.0, 2.0, 1.5, 0.7, chi=3.0)
    p = AC.solve_stack([lay])
    y = np.linspace(0, 10, 101)
    assert np.allclose(p.phi(y), AC.open_bar_profile(0.7, 2.0, 1.5, 10.0, y - 5), rtol=0, atol=1e-13)
    assert abs(p.current(0.0)[0]) < 1e-13 and abs(p.current(10.0)[0]) < 1e-13
    assert np.isclose(p.phi(10.0)[0], AC.open_bar_edge(0.7, 2.0, 1.5, 10.0))
    assert np.allclose(p.density(y), 3.0 * p.phi(y))


def test_conserved_channel_hall_and_neutrality():
    p = AC.solve_stack([AC.Layer(4.0, 2.0, np.inf, 1.0), AC.Layer(2.0, 1.0, np.inf, 0.0)])
    y = np.linspace(0, 6, 61)
    assert np.allclose(p.current(y), 0.0, atol=1e-12)                 # nothing leaves, nothing relaxes
    assert abs(p.accumulated(0) + p.accumulated(1)) < 1e-12           # neutral
    assert np.isclose(p.phi(4.0)[0] - p.phi(0.0)[0], 1.0 * 4.0 / 2.0)


def test_sink_closed_forms():
    lam, d, sig, S = 1.0, 2.5, 3.0, 1.0
    perfect = AC.solve_stack([AC.Layer(d, sig, lam, S)], top=np.inf)
    assert np.isclose(perfect.current(d)[0], S * (1 - 1 / np.cosh(d / lam)))
    for G in (0.1, 1.0, 10.0):
        p = AC.solve_stack([AC.Layer(d, sig, lam, S)], top=G)
        eta = G * lam / sig
        c, s = np.cosh(d / lam), np.sinh(d / lam)
        assert np.isclose(p.current(d)[0], S * eta * (c - 1) / (s + eta * c))
        assert np.isclose(p.current(d)[0], G * p.phi(d)[0])


def test_interface_conductance_jump_and_continuity():
    G = 0.4
    p = AC.solve_stack([AC.Layer(3.0, 1.0, 1.0, 1.0), AC.Layer(2.0, 2.5, 0.7, -0.3)], interfaces=[G], bottom=0.2, top=0.0)
    phi1, j1 = p.face_values(1, -1)
    phi2, j2 = p.face_values(1, 1)
    assert np.isclose(j1, j2)
    assert np.isclose(j1, G * (phi1 - phi2))
    phib, jb = p.face_values(0, 1)
    assert np.isclose(-jb, 0.2 * phib)


def test_smr_against_chen():
    for d in (1e-9, 3e-9, 10e-9):
        num, _ = AC.spin_hall_magnetoresistance(0.1, 1.5e-9, d, 2e6, 4e14)
        assert np.isclose(num, AC.smr_closed_form(0.1, 1.5e-9, d, 2e6, 4e14), rtol=1e-5)


def test_side_contacts_match_edge_accumulation():
    mag = EA.MagnonSpinTransport.from_length(alpha_xy=2e19, sigma_m=1e22, chi=1e44, length=1e-6)
    pt = EA.MetalContact(G_s=1e28, thickness=5e-9, lambda_e=1.5e-9, sigma_c=2e6)
    w, dxT = 3e-6, 1e5
    res = EA.solve(mag, w, dxT, top=pt, bottom=None)
    metal = AC.Layer(pt.thickness, pt.sigma_e, pt.lambda_e, 0.0)
    bar = AC.Layer(w, mag.sigma_m, mag.length, mag.alpha_xy * dxT, mag.chi)
    st = AC.solve_stack([bar, metal], interfaces=[pt.G_s])
    yy = np.linspace(-0.45, 0.45, 6) * w
    assert np.allclose(st.phi(yy + w / 2), res.mu(yy), rtol=1e-8)
    assert np.isclose(st.face_values(1, -1)[1], res.j_top, rtol=1e-8)


def test_coupled_channels():
    # diagonal: two independent open bars
    p = AC.solve_coupled(np.diag([2.0, 1.0]), np.diag([2.0 / 1.5 ** 2, 1.0 / 0.5 ** 2]), [0.7, -0.2], 6.0)
    y = np.linspace(-3, 3, 31)
    assert np.allclose(p.phi(y)[0], AC.open_bar_profile(0.7, 2.0, 1.5, 6.0, y), atol=1e-12)
    assert np.allclose(p.phi(y)[1], AC.open_bar_profile(-0.2, 1.0, 0.5, 6.0, y), atol=1e-12)
    # a thermodynamic pair: Sigma = tau W diag(1, 1/T), relax = X diag(1, 1/T) with W, X symmetric positive
    Wm = np.array([[2.0, 0.6], [0.6, 1.5]]); X = np.array([[1.0, 0.3], [0.3, 0.8]]); Tt = 0.7
    S = Wm @ np.diag([1, 1 / Tt]); R = X @ np.diag([1, 1 / Tt]) / 3.0
    src = np.array([0.4, -0.9]); w = 5.0
    p = AC.solve_coupled(S, R, src, w)
    assert np.allclose(p.current(np.array([-w / 2, w / 2])), 0.0, atol=1e-12)
    h = 1e-3
    for y0 in (-1.3, 0.2, 2.0):
        d2 = (p.phi(y0 + h) - 2 * p.phi(y0) + p.phi(y0 - h))[:, 0] / h ** 2
        assert np.allclose(S @ d2, R @ p.phi(y0)[:, 0], rtol=1e-5, atol=1e-7)
        dj = (p.current(y0 + h) - p.current(y0 - h))[:, 0] / (2 * h)
        assert np.allclose(dj, -R @ p.phi(y0)[:, 0], rtol=1e-5, atol=1e-7)


@pytest.fixture(scope="module")
def afm_grid():
    return QKTGrid(C.model_from_config(C.load(os.path.join(EX, "afm_honeycomb.toml"))), N=36)


def test_engine_coefficients(afm_grid):
    g, T, tau = afm_grid, 1.0, 2.0
    bc = AC.bulk_channels(g, T, tau)
    assert np.isclose(bc.chi[0, 0], EA.spin_susceptibility(g, T) / g.cell_area, rtol=1e-10)
    assert np.isclose(bc.sigma[0, 0], LT.drude_tensor(g, T, tau, "spin")[1, 1], rtol=1e-10)
    assert np.isclose(bc.sigma[1, 1], LT.drude_tensor(g, T, tau, "heat")[1, 1], rtol=1e-10)
    assert np.allclose(bc.gradient_source, -bc.sigma[:, 1])
    assert abs(bc.chi[0, 1]) < 1e-10 * np.sqrt(bc.chi[0, 0] * bc.chi[1, 1])     # PT: spin and energy decouple
    tau_s = AC.spin_lifetime(g, T, LT.gilbert_rates(g, 0.01))
    assert tau_s > 0
    assert np.isclose(AC.spin_lifetime(g, T, np.full(g.L.shape, 1 / 3.0)), 3.0)
    orb = AC.orbital_channel(g, T, tau)
    assert orb["chi"] > 0 and abs(orb["gradient_source"]) < 1e-8 * orb["sigma"]    # PT: no orbital Seebeck source


def test_ribbon_sum_rule_and_bulk_current():
    m = C.model_from_config(C.load(os.path.join(EX, "fm_honeycomb.toml")))
    T, tau, Ny = 1.0, 1.0, 40
    rib = RSP.Ribbon(m, Ny)
    y, res = AC.ribbon_accumulation(rib, T, tau, Nkx=48)
    g = QKTGrid(m, N=48)
    A = g.cell_area
    mid = Ny // 2
    for k, name in enumerate(("spin", "heat")):
        drho, jy = res[name]
        j0 = 0.5 * (jy[mid - 1] + jy[mid])
        # exact bulk current (site convention, all orders in tau): j_y = -sigma / A in both sign conventions
        assert np.isclose(j0, -AN.gradient_expansion(g, T, tau, comp=(1, 1), observable=name)["sigma"] / A, rtol=1e-2)
        assert np.isclose(drho[mid:].sum() * rib.lat.a2[1], tau * j0, rtol=5e-2)
        assert np.sign(drho[-1]) == np.sign(j0) == -np.sign(drho[0])


def test_tensor_tools():
    rng = np.random.default_rng(1)
    A, B, Cc = rng.normal(size=3)
    k = np.zeros((2, 2, 2)); k[0, 0, 0] = A; k[0, 1, 1] = B; k[1, 0, 1] = k[1, 1, 0] = Cc
    S = AC.symmetric_part(k)
    assert np.isclose(S[0, 1, 1], (B + 2 * Cc) / 3) and np.isclose(S[0, 0, 0], A)
    D = AC.delta(k)
    assert np.isclose(D, B - Cc)
    for th in (0.0, 30.0, 60.0, -45.0):
        assert np.isclose(AC.delta_from_ribbon(AC.ribbon_component(k, th), th, S), D)
    assert np.isclose(AC.ribbon_component(k, 0.0), B)
    assert np.isclose(AC.ribbon_component(k, 60.0), B / 8 + 3 * (A - 2 * Cc) / 8)


def test_rotated_config_same_crystal():
    cfg = C.load(os.path.join(EX, "afm_honeycomb.toml"))
    cfg["interaction"] = list(cfg["interaction"]) + [dict(type="heisenberg", J=0.1, shell=1, direction=[0.0, 1.0])]
    new, ang = AC.rotated_config(cfg, along=(0, 1), partner=(-1, 1))
    assert np.isclose(ang, 60.0)
    assert np.allclose(new["lattice"]["a1"], [np.sqrt(3), 0.0])
    assert np.allclose(new["interaction"][-1]["direction"], [np.sqrt(3) / 2, 0.5])
    m0, m1 = C.model_from_config(cfg), C.model_from_config(new)
    e0 = np.sort(np.abs(QKTGrid(m0, N=12).L).ravel()); e1 = np.sort(np.abs(QKTGrid(m1, N=12).L).ravel())
    assert np.allclose(e0, e1, atol=1e-10)                              # the same k points, rotated
