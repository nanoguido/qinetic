"""Full 20-band YIG magnon model (models.yig_garnet) and its transport (experiments.yig_multiband, tutorial 70):
crystal structure and exchange shells (coordinations, one orbit per shell, J3a / J3b geometry), Larmor theorem for the
acoustic mode, S^z of every branch from the eigenvectors, Hellmann-Feynman velocities, the exact zone quadrature,
Bloch's T^3/2 law, the parabolic limit against experiments.yig_magnons, the classical sum rule of the interface
pumping correlator, the chirality bookkeeping of the transport coefficients and the four-magnon split against
AntiferromagnetQuartic.relaxation_rate."""
import math

import numpy as np
import pytest
from scipy.constants import k as K_B
from scipy.special import zeta

from qinetic.experiments import yig_multiband as YMB
from qinetic.experiments.yig_magnons import YIGMagnons
from qinetic.models import yig_garnet as YG


@pytest.fixture(scope="module")
def garnet():
    return YG.YIGGarnet()


def test_cell_and_coordinations():
    """20 Fe per primitive cell (12 d, 8 a), cell volume a^3/2; coordinations of every shell; one orbit per shell."""
    A, pos, kind, sigma = YG.primitive_cell()
    assert len(pos) == 20 and kind.count("d") == 12 and int(np.sum(sigma)) == 4
    assert math.isclose(abs(np.linalg.det(A)), YG.A_YIG ** 3 / 2, rel_tol=1e-12)
    bonds, orbits = YG.shells(with_signatures=True)
    assert set(orbits) == {"J1", "J2", "J3a", "J3b", "J4", "J5", "J6", "J6dd"}
    assert all(v == 1 for v in orbits.values())
    want = {"J1": {"a": 6, "d": 4}, "J2": {"d": 4}, "J3a": {"a": 6}, "J3b": {"a": 2}, "J4": {"a": 6, "d": 4},
            "J5": {"d": 8}, "J6": {"a": 6}, "J6dd": {"d": 2}}
    for lab, per in want.items():
        cnt = np.zeros(20, int)
        for b in bonds:
            if b["label"] == lab:
                cnt[b["i"]] += 1
                cnt[b["j"]] += 1
        for k, n in per.items():
            sel = np.array([x == k for x in kind])
            assert np.all(cnt[sel] == n), (lab, k, cnt[sel])


def test_j3b_lies_on_the_threefold_axes():
    """J3b bonds are along the threefold axis of both a sites (bond group D3), J3a bonds of neither (C2)."""
    A, pos, kind, _ = YG.primitive_cell()
    axes = {i: YG.threefold_axis(A, pos, kind, i) for i in range(20) if kind[i] == "a"}
    for b in YG.shells():
        if b["label"] in ("J3a", "J3b"):
            u = b["d"] / b["r"]
            on = [abs(abs(u @ axes[x]) - 1) < 1e-9 for x in (b["i"], b["j"])]
            assert on == ([True, True] if b["label"] == "J3b" else [False, False])


def test_zone_quadrature_is_exact():
    """The 12 pyramids of the rhombic dodecahedron: weights add up to (2 pi)^3 / V_cell minus the ball k < k_lo (exact in
    the face variables; the radial Gauss-Legendre nodes in ln s converge exponentially)."""
    k_lo = 1e-4
    k, w = YMB.bz_quadrature(n_face=3, n_log=24, n_lin=6, k_lo=k_lo)
    vbz = (2 * math.pi) ** 3 / (YG.A_YIG ** 3 / 2)
    assert math.isclose(w.sum(), vbz - 4 * math.pi / 3 * k_lo ** 3, rel_tol=1e-10)
    n = k / np.linalg.norm(k, axis=1)[:, None]
    assert np.all(np.linalg.norm(k, axis=1) <= YG.bz_boundary_distance(n) * (1 + 1e-12))
    assert np.allclose(YG.fold_bz(k), k)


def test_larmor_gap_and_spin_of_every_branch(garnet):
    """Acoustic mode at Gamma = hbar gamma sqrt(B (B + mu0 Ms)) (uniform precession of a collinear ferrimagnet);
    S^z = -1 for the 12 alpha and +1 for the 8 beta branches, from t^dag eta t; w_d - w_a = t^dag eta t."""
    E, s = garnet.gamma_energies()
    assert math.isclose(E[0], YG.HBAR_GAMMA_MEV * math.sqrt(0.01 * 0.19), rel_tol=1e-6)
    k = np.array([[0.11, -0.07, 0.23], [0.3, 0.2, -0.1]])
    sp = garnet.spin_per_band(k)
    assert np.allclose(sp[:, :12], -1, atol=1e-10) and np.allclose(sp[:, 12:], 1, atol=1e-10)
    wd, wa = garnet.sublattice_weights(k)
    assert np.allclose(wd - wa, -sp, atol=1e-10)


def test_velocities_and_fast_modes(garnet):
    """Hellmann-Feynman velocities against central differences; time-reversal shortcut = AntiferromagnetQuartic."""
    rng = np.random.default_rng(3)
    k = rng.uniform(-0.3, 0.3, (4, 3))
    E, v, _ = garnet.bands(k)
    for ax in range(3):
        h = np.zeros(3)
        h[ax] = 1e-5
        fd = (garnet.energies(k + h) - garnet.energies(k - h)) / 2e-5
        assert np.max(np.abs(v[..., ax] - fd)) < 1e-4 * np.max(np.abs(fd))
    assert np.allclose(E, garnet.quartic.modes(k)[0], atol=1e-10)


def test_bloch_law(garnet):
    """M(T)/M(0) = 1 - V_c (k_B T / 4 pi D)^3/2 Li_3/2(e^-Delta/T) / (net spin) at low T (D from the model)."""
    from mpmath import polylog
    k, w = YMB.bz_quadrature(n_face=6, n_log=40, n_lin=4, k_lo=1e-5)
    T = 0.5
    m = garnet.magnetization(T, k=k, w=w)
    kT = K_B * T / (1e-3 * 1.602176634e-19)
    D = garnet.stiffness()
    nm = garnet.cell_volume * (kT / (4 * math.pi * D)) ** 1.5 * float(polylog(1.5, math.exp(-garnet.Bz / kT)))
    assert math.isclose(1 - m, nm / 10.0, rel_tol=1e-2)


def test_parabolic_limit_is_yig_magnons(garnet):
    """bands="parabolic" (one branch Bz + D k^2 in the zone) = YIGMagnons with the same channels at low T (the solid
    angle of the face quadrature converges exponentially in n_face: 2e-3 at n_face = 3, < 1e-4 at 6)."""
    ref = YIGMagnons(b=0.0, alpha_mr=1e-4, X_dis=1e-5, n_k=600)
    mb = YMB.YIGMultiband(garnet=garnet, bands="parabolic", n_face=6, n_log=48, n_lin=8)
    for T in (5.0, 30.0):
        c, cr = mb.coefficients(T), ref.coefficients(T)
        assert math.isclose(c["sigma_s"], cr.sigma_N, rel_tol=1e-4)
        assert math.isclose(c["zeta_s"], cr.zeta_N, rel_tol=1e-4)
        assert math.isclose(c["chi_b"].sum(), cr.chi, rel_tol=1e-4)


def test_pumping_classical_sum_rule(garnet):
    """Rayleigh-Jeans occupations: S = (2 k_B T / hbar S) sum_i sigma_i / N_c for any spectrum (completeness of the
    para-unitary eigenvectors); Bose occupations give less, and the beta branches subtract."""
    pc = YMB.pumping_correlator(garnet, 300.0, N=4, classical=True)
    assert math.isclose(pc["total"], pc["classical_closed_form"], rel_tol=1e-10)
    pb = YMB.pumping_correlator(garnet, 300.0, N=4)
    assert pb["beta"] < 0 < pb["alpha"] and math.isclose(pb["total"], pb["alpha"] + pb["beta"], rel_tol=1e-12)


def test_chirality_bookkeeping(garnet):
    """sigma_s = sigma_alpha + sigma_beta (both add), zeta_s = zeta_alpha - zeta_beta (beta subtracts)."""
    c = YMB.YIGMultiband(garnet=garnet, n_face=2, n_log=10, n_lin=6).coefficients(293.0)
    beta = c["s_b"] > 0
    assert int(np.sum(beta)) == 8
    assert math.isclose(c["sigma_s"], c["sigma_alpha"] + c["sigma_b"][beta].sum(), rel_tol=1e-12)
    assert math.isclose(c["zeta_s"], c["zeta_alpha"] - c["zeta_b"][beta].sum(), rel_tol=1e-12)
    assert c["zeta_s"] < c["zeta_alpha"] and c["sigma_s"] > c["sigma_alpha"]


def test_four_magnon_split_equals_quartic_rate(garnet):
    """The N/U x intra/inter parts add up to AntiferromagnetQuartic.relaxation_rate (2-2) with the same band set
    (its combos restricted on the instance)."""
    k = np.array([0.15, 0.04, -0.02])
    T = 300.0
    kT = K_B * T / (1e-3 * 1.602176634e-19)
    bands = (8, 9, 10, garnet.acoustic, garnet.beta_low)
    q = garnet.quartic
    full = q.combos
    q.combos = lambda p, b: [c for c in full(p, b) if all(x in bands for x in c)]
    try:
        r = YMB.four_magnon_rate(garnet, k, garnet.acoustic, T, bands=bands, n_q=2, n_kp=3, workers=1)
        ref = q.relaxation_rate(k, garnet.acoustic, kT, processes=("2-2",), n_q=2, n_kp=3)
    finally:
        del q.combos
    conv = 1e-3 * 1.602176634e-19 / 1.054571817e-34
    parts = sum(v for kk, v in r.items() if kk != "total")
    assert math.isclose(parts, r["total"], rel_tol=1e-12)
    assert r["total"] > 0 and math.isclose(r["total"], ref * conv, rel_tol=1e-8)
