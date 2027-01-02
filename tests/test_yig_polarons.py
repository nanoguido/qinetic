"""Magnon polarons of YIG in the matrix Wigner equation (experiments/yig_polarons.py, engines/wigner_hybrid.py)."""
import math
from dataclasses import replace

import numpy as np
import pytest

from qinetic.engines import wigner_hybrid as WH
from qinetic.experiments import magnon_polarons as MP
from qinetic.experiments import yig_polarons as YP

SMALL = dict(eta=100.0, n_mu=4, dk_fine=4e6, n_coarse=30, n_omega=4000)


@pytest.fixture(scope="module")
def model():
    return YP.YIGHybrid(polarons=MP.YIGPolarons(**SMALL))


def test_velocity_matrices_are_the_derivatives(model):
    rng = np.random.default_rng(3)
    kv = rng.normal(size=(6, 3)) * 2e8
    H, dH = model.hamiltonian(kv, 2.6, derivatives=True)
    assert np.allclose(H, np.conj(np.swapaxes(H, -1, -2)))
    h = 2e4
    for a in range(3):
        e = np.zeros(3); e[a] = h
        fd = (model.hamiltonian(kv + e, 2.6) - model.hamiltonian(kv - e, 2.6)) / (2 * h)
        assert np.max(np.abs(fd - dH[a])) < 1e-6 * np.max(np.abs(dH[a]))


def test_spectrum_is_fsk_plus_dark_ta(model):
    p = model.polarons
    k = np.linspace(1e8, 6e8, 9)
    for mu in (0.1, 0.5, 0.9):
        kv = np.stack([k * math.sqrt(1 - mu ** 2), 0 * k, k * mu], -1)
        L = np.linalg.eigvalsh(model.hamiltonian(kv, 2.6))
        Om = p.spectrum(k, np.full_like(k, mu), 2.6)[0]
        ref = np.sort(np.concatenate([Om, (p.c_T * k)[:, None]], 1), 1)
        assert np.max(np.abs(L / ref - 1)) < 1e-12


def test_chiral_selectivity_along_m(model):
    """k parallel to M: the magnon couples to one circular TA phonon, the other circular one stays dark."""
    H = model.hamiltonian(np.array([[0.0, 0.0, 2.5e8]]), 2.6)[0]
    G = H[1:, 0]
    plus, minus = np.array([1, 1j, 0]) / math.sqrt(2), np.array([1, -1j, 0]) / math.sqrt(2)
    assert abs(np.vdot(plus, G)) < 1e-12 * abs(np.vdot(minus, G))
    assert abs(G[2]) < 1e-12 * np.linalg.norm(G)


def test_rotational_covariance_of_the_xx_response(model):
    """Tr[j_x N_x] averaged over phi equals the x, y average at phi = 0 (the reduction used by coefficients)."""
    p = model.polarons
    dgrid, _ = model._dos_grid(2.68, 20.0)
    k, mu = 2.4e8, 0.4
    vals = []
    for phi in np.linspace(0, 2 * math.pi, 13)[:-1]:
        st = math.sqrt(1 - mu ** 2)
        kv = np.array([[k * st * math.cos(phi), k * st * math.sin(phi), k * mu]])
        H, dH = model.hamiltonian(kv, 2.68, derivatives=True)
        L, U = WH.eigh_sorted(H)
        G = WH.component_rates(U, model.projectors(kv), model.component_rates(L, 2.68, dgrid))
        Ud = np.conj(np.swapaxes(U, -1, -2))
        out = []
        for a in (0, 1):
            Vt = Ud @ dH[a] @ U
            x = YP._mdf(L, 20.0)
            N = WH.solve(L, L, G, G, WH.gradient_source(Vt, x)[:, None], 0.0, "full")[:, 0]
            Pm = np.zeros((4, 4)); Pm[0, 0] = 1
            j = model._observable(Ud @ Pm @ U, Vt)
            out.append(np.real(WH.trace_observable(j, N))[0])
        vals.append(out)
    vals = np.array(vals)
    assert np.mean(vals[:, 0]) == pytest.approx(0.5 * (vals[0, 0] + vals[0, 1]), rel=1e-10)


def test_populations_reproduce_flebus_boltzmann(model):
    """Coherences off + band spin current = the magnon-polaron Boltzmann theory (tutorial 62) to rounding."""
    p = model.polarons
    for B in (2.0, 2.68):
        c = model.coefficients(B, 20.0, modes=("populations",), observables=("band",))
        ref = p.coefficients(B, 20.0)
        assert c[("populations", "band")]["zeta_N"] == pytest.approx(ref["zeta_N"], rel=1e-9)
        assert c[("populations", "band")]["sigma_N"] == pytest.approx(ref["sigma_N"], rel=1e-9)
        assert c["R"] == pytest.approx(ref["R"], rel=1e-12)


def test_uncoupled_all_treatments_agree(model):
    m0 = replace(model, polarons=replace(model.polarons, coupling=False))
    c = m0.coefficients(2.68, 20.0)
    ref = c[("populations", "band")]["zeta_N"]
    for key in [k for k in c if isinstance(k, tuple)]:
        assert c[key]["zeta_N"] == pytest.approx(ref, rel=1e-10)


def test_liouvillian_modes():
    """secular = diagonal Liouvillian; populations keep only the population block; Hermitian N is preserved."""
    rng = np.random.default_rng(0)
    d = 3
    L = np.sort(rng.normal(size=(2, d)), axis=1)
    X = rng.normal(size=(2, d, d)) + 1j * rng.normal(size=(2, d, d))
    G = X @ np.conj(np.swapaxes(X, -1, -2)) + np.eye(d)                 # positive Hermitian rates (energy blind)
    A = WH.liouvillian(L, L, G, G, 0.0, "secular")
    assert np.allclose(A - np.diagonal(A, axis1=-2, axis2=-1)[..., None] * np.eye(d * d), 0)
    S = rng.normal(size=(2, d, d)) + 1j * rng.normal(size=(2, d, d))
    S = S + np.conj(np.swapaxes(S, -1, -2))
    N = WH.solve(L, L, G, G, S[:, None], 0.0, "full")[:, 0]
    assert np.allclose(N, np.conj(np.swapaxes(N, -1, -2)))
    Np = WH.solve(L, L, G, G, S[:, None], 0.0, "populations")[:, 0]
    assert np.allclose(Np - np.diagonal(Np, axis1=-2, axis2=-1)[..., None] * np.eye(d), 0)
    assert np.allclose(np.diagonal(Np, axis1=-2, axis2=-1), np.diagonal(S, axis1=-2, axis2=-1)
                       / np.real(np.diagonal(G, axis1=-2, axis2=-1)))


def test_wide_broadening_washes_out_the_polaron_anomaly(model):
    """Gamma >> Delta_mp: the coherent (full) anomaly of zeta_xx at H_TA shrinks, the band (Boltzmann) one does not
    (at fixed eta the relative Boltzmann anomaly does not depend on the overall scattering scale, tutorial 62)."""
    B = 2.68
    Delta, _ = YP.hybridization_gap(model, B)
    rel = {}
    for s in (1.0, 1e3):
        p = replace(model.polarons, v2_mag=model.polarons.v2_mag * s)
        m, m0 = replace(model, polarons=p), replace(model, polarons=replace(p, coupling=False))
        c, c0 = m.coefficients(B, 20.0), m0.coefficients(B, 20.0)
        rel[s] = {k: c[k]["zeta_N"] / c0[k]["zeta_N"] - 1 for k in (("full", "weyl"), ("populations", "band"))}
    assert rel[1e3][("populations", "band")] == pytest.approx(rel[1.0][("populations", "band")], rel=1e-6)
    assert abs(rel[1e3][("full", "weyl")]) < 0.5 * abs(rel[1.0][("full", "weyl")])
    assert Delta > 0


def test_thermal_kernel_small_q_limit(model):
    """zeta(q -> 0) of the exact-q Wigner pair = the gradient coefficient (full, weyl); Boltzmann kernel -> FSK."""
    B, T = 2.68, 20.0
    win = (0.5 * model.polarons.k_T, 4 * model.polarons.k_T)
    res = model.thermal_kernel(B, T, [1.0], n_phi=4, k_window=win)    # q l << 1: phonon-like polarons reach l ~ 0.4 mm
    k = model.polarons.grids(T)[0]
    sel = (k >= win[0]) & (k <= win[1])
    c = _windowed_zeta(model, B, T, sel)             # gradient coefficients restricted to the same k window
    assert res["wigner"][0].real == pytest.approx(c[0], rel=1e-5)
    assert res["boltzmann"][0].real == pytest.approx(c[1], rel=1e-5)


def _windowed_zeta(model, B, T, sel):
    c = model.coefficients(B, T, modes=("full", "populations"), observables=("weyl", "band"), resolved=True)
    zk = c["zeta_k"]
    return float(np.sum(zk[("full", "weyl")][sel])), float(np.sum(zk[("populations", "band")][sel]))


def test_parallel_identical(model):
    jobs = [(2.5, 20.0), (2.68, 20.0)]
    a = model.zeta_many(jobs, workers=1, modes=("full",), observables=("weyl",))
    b = model.zeta_many(jobs, workers=4, modes=("full",), observables=("weyl",))
    for x, y in zip(a, b):
        assert x[("full", "weyl")]["zeta_N"] == y[("full", "weyl")]["zeta_N"]
    blk = model.coefficients(2.68, 20.0, modes=("full",), observables=("weyl",), workers=4)
    one = model.coefficients(2.68, 20.0, modes=("full",), observables=("weyl",), workers=1)
    assert blk[("full", "weyl")]["zeta_N"] == one[("full", "weyl")]["zeta_N"]
