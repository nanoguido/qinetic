"""Number-nonconserving magnon channels of YIG (experiments.yig_number_relaxation, tutorial 71) and the joint
re-extraction of sigma_m, lambda_m, g_s (experiments.nonlocal_extraction).  The golden-rule rates are checked against
independent parametrizations of the energy shell (isotropic band, analytic roots), detailed balance between splitting
and confluence on the dipolar band, and the golden-rule limit of the damped magnon-phonon conversion."""
import math

import numpy as np
import pytest
from scipy.constants import hbar as HBAR, k as K_B

from qinetic.experiments import nonlocal_extraction as NX
from qinetic.experiments.yig_magnons import B_PAR_YIG, B_PERP_YIG, YIGMagnons
from qinetic.experiments.yig_number_relaxation import (PRE, NumberChannels, YIGNumberRelaxation,
                                                       three_magnon_vertex)

LIT = YIGMagnons.literature(n_k=60, n_q=48, n_4m=8)


def _sphere(n_c, n_phi):
    c, wc = np.polynomial.legendre.leggauss(n_c)
    ph = 2 * math.pi * (np.arange(n_phi) + 0.5) / n_phi
    C, P = np.meshgrid(c, ph, indexing="ij")
    S = np.sqrt(1 - C ** 2)
    return C, S, P, wc[:, None] * (2 * math.pi / n_phi) * np.ones_like(P)


def _frame(ct):
    st = math.sqrt(1 - ct ** 2)
    return (np.array([st, 0, ct]), np.array([ct, 0, -st]), np.array([0.0, 1, 0]))


def test_splitting_matches_spherical_shell():
    """Isotropic band: daughters k1,2 = p/2 +- r n, r^2 = p^2/4 - gap/2D, Jacobian r/4D (shell centred on p/2)."""
    nc = NumberChannels(model=LIT, dipolar=False, n_x=96, n_beta=24)
    p, T, ct = 1.0e9, 100.0, 0.3
    ours = nc.split_rate([p], T, [ct])[0, 0]
    m = LIT
    e3, e1, e2 = _frame(ct)
    pv = p * e3
    r = math.sqrt(p ** 2 / 4 - m.gap / (2 * m.D))
    C, S, P, W = _sphere(200, 96)
    n = C[..., None] * e3 + S[..., None] * (np.cos(P)[..., None] * e1 + np.sin(P)[..., None] * e2)
    k1, k2 = pv / 2 + r * n, pv / 2 - r * n
    V = three_magnon_vertex(k1, nc.Om, m.nu) + three_magnon_vertex(k2, nc.Om, m.nu)
    occ = lambda kv: nc.occupation(nc.energy(kv), T)
    o = (1 + occ(k1)) * (1 + occ(k2)) / (1 + occ(pv))
    ref = PRE * 0.5 * r / (4 * m.D) * np.sum(W * np.abs(V) ** 2 * o)
    assert ours == pytest.approx(ref, rel=2e-3)


def test_confluence_matches_analytic_root():
    """Isotropic band: k' = gap / (2 D k cos g), int d^3k' delta(...) = int dk' dphi k' / (2 D k)."""
    nc = NumberChannels(model=LIT, dipolar=False, n_x=96, n_beta=24)
    k, T, ct = 3.0e7, 30.0, 0.6
    ours = nc.confluence_rate([k], T, [ct])[0, 0]
    m = LIT
    e3, e1, e2 = _frame(ct)
    kv = k * e3
    kmin, kmax = m.gap / (2 * m.D * k), min(m.k_D, math.sqrt(60 * K_B * T / m.D))
    u, wu = np.polynomial.legendre.leggauss(400)
    kp = np.exp(math.log(kmin) + (math.log(kmax) - math.log(kmin)) * (u + 1) / 2)
    wk = (math.log(kmax) - math.log(kmin)) / 2 * wu * kp
    phi = 2 * math.pi * (np.arange(64) + 0.5) / 64
    cg = m.gap / (2 * m.D * k * kp)
    sg = np.sqrt(1 - cg ** 2)
    K = kp[:, None, None] * (cg[:, None, None] * e3 + sg[:, None, None] * (np.cos(phi)[None, :, None] * e1
                                                                           + np.sin(phi)[None, :, None] * e2))
    V = three_magnon_vertex(kv, nc.Om, m.nu) + three_magnon_vertex(K, nc.Om, m.nu)
    occ = lambda q: nc.occupation(nc.energy(q), T)
    o = occ(K) * (1 + occ(kv + K)) / (1 + occ(kv))
    ref = PRE * np.sum((wk * kp / (2 * m.D * k))[:, None] * (2 * math.pi / 64) * np.abs(V) ** 2 * o)
    assert ours == pytest.approx(ref, rel=2e-3)


def test_anomalous_matches_analytic_cosine():
    """Isotropic band: at fixed |q| the energy delta of k + k' -> q (phonon) fixes cos(q, k) linearly, Jacobian
    2 D q k; trapezoid in |q| on a fine linear grid (no bisection, no interval search), LA and both TA."""
    nc = NumberChannels(model=LIT, dipolar=False, n_x=96, n_beta=24)
    k, T, ct = 1.0e8, 30.0, 0.5
    ours = nc.anomalous_rate([k], T, [ct])[0, 0]
    m = LIT
    e3, e1, e2 = _frame(ct)
    kv = k * e3
    phi = 2 * math.pi * (np.arange(64) + 0.5) / 64
    tot = 0.0
    for c, nb in ((m.c_L, 1), (m.c_T, 2)):
        hc = HBAR * c
        q = np.linspace(1e-4 * k, min(1.01 * (hc + 2 * m.D * k) / m.D, nc.q_max), 40000)
        cs = (2 * m.gap + 2 * m.D * k ** 2 + m.D * q ** 2 - hc * q) / (2 * m.D * q * k)
        ok1 = np.abs(cs) < 1
        csc = np.clip(cs, -1, 1)
        qh = csc[:, None, None] * e3 + np.sqrt(1 - csc ** 2)[:, None, None] * (
            np.cos(phi)[None, :, None] * e1 + np.sin(phi)[None, :, None] * e2)
        if nb == 1:
            pols = [qh]
        else:
            zc = np.cross(np.array([0, 0, 1.0]), qh)
            zc /= np.linalg.norm(zc, axis=-1)[..., None]
            pols = [zc, np.cross(qh, zc)]
        A2 = sum(np.abs(B_PAR_YIG * (qh[..., 0] * e[..., 0] - qh[..., 1] * e[..., 1])
                        - 1j * B_PERP_YIG * (qh[..., 0] * e[..., 1] + qh[..., 1] * e[..., 0])) ** 2 for e in pols)
        k2 = np.linalg.norm(q[:, None, None] * qh - kv, axis=-1)
        M2 = m.nu ** 2 * HBAR * q[:, None] * A2 / (2 * m.rho * c)
        occ = lambda e: nc.occupation(e, T)
        o = occ(m.gap + m.D * k2 ** 2) * (1 + occ(hc * q))[:, None] / (1 + occ(m.gap + m.D * k ** 2))
        f = np.where(ok1[:, None] & (k2 <= m.k_D), q[:, None] / (2 * m.D * k) * M2 * o, 0.0)
        fq = np.sum(f, axis=1) * 2 * math.pi / 64
        tot += float(np.sum(0.5 * (fq[1:] + fq[:-1]) * np.diff(q)))
    assert ours == pytest.approx(PRE * tot, rel=2e-3)


def test_detailed_balance_split_confluence_dipolar():
    """sum_k w Gamma_split = (1/2) sum_k w Gamma_conf: every process counted once from the parent and twice from the
    two merging magnons; on the dipolar band with its own measure."""
    nc = NumberChannels(model=LIT, n_theta=4, n_x=48, n_beta=12)
    r = nc.relaxation(30.0, n_k=20)
    assert r["R"]["split"] == pytest.approx(r["R"]["conf_half"], rel=0.05)
    assert r["R"]["three_magnon"] == pytest.approx((r["R"]["split"] + 2 * r["R"]["conf_half"]) / 3, rel=1e-12)


def test_conversion_golden_rule_limit():
    """gamma_ph >> g (2e10 vs ~1e9 1/s): the k integral of the damped-conversion rate tends to the delta-function
    limit (Lorentzian wings outside the k window and O((g / gamma)^2) corrections: ~2 %)."""
    nc = NumberChannels(model=LIT, n_theta=6, gamma_ph=2e10)
    T = 50.0
    ct, wc = nc._directions()
    k = np.linspace(2.5e8, 1.6e9, 30000)
    G = nc.conversion_rate(k, T, ct)
    p, _, _, _ = nc._frames(k, ct)
    x = nc.energy(p).reshape(G.shape) / (K_B * T)
    w = np.exp(-x) / np.expm1(-x) ** 2 / (K_B * T)
    f = k ** 2 / (2 * math.pi ** 2) * ((w * G) @ wc)
    R = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(k)))
    assert R == pytest.approx(nc.relaxation_conversion_golden(T, n_theta=6), rel=0.03)


def test_yig_number_relaxation_model():
    m = YIGNumberRelaxation.literature(n_k=60, n_q=48, n_4m=8, n_table=10, nc_theta=3, nc_x=24, nc_beta=8)
    assert m.alpha_mr == 0.0 and m.B_par == LIT.B_par and m.four_magnon == "callaway"
    k = np.geomspace(1e7, 3e9, 5)
    r = m.rates(k, 100.0)
    extra = r["number_three_magnon"] + r["number_anomalous"] + r["number_conversion"]
    assert np.allclose(r["number"], r["gilbert"] + extra)
    assert np.all(r["number_three_magnon"] > 0)
    c = m.coefficients(100.0)
    assert math.isfinite(c.lambda_m) and c.lambda_m > 0
    wg = YIGNumberRelaxation.literature(n_k=60, n_q=48, n_4m=8, n_table=10, nc_theta=3, nc_x=24,
                                                        nc_beta=8, alpha_mr=1e-4, channels=())
    assert np.allclose(wg.rates(k, 100.0)["number"], LIT.rates(k, 100.0)["number"])
    assert wg.alpha_mr == 1e-4


def test_joint_fit_recovers_synthetic_parameters(tmp_path):
    """noninvasive model: (sigma_m, lambda_m) at fixed g_s are fitted back from a distant start; with g_s free as well
    the noninvasive signal is a pure exponential whose amplitude fixes one combination of sigma_m and g_s, so the
    two are fully correlated; read_points parses the read-off CSV format."""
    d = np.array([3.5, 6.5, 10, 15, 20, 25, 27.5, 32.5]) * 1e-6
    true = dict(sigma_m=3e5, lambda_m=8e-6, g_s=4e12)
    R = NX.signal(d, true["sigma_m"], true["lambda_m"], true["g_s"], 200.0, model="noninvasive")
    f = tmp_path / "pts.csv"
    with open(f, "w") as fh:
        fh.write("# test\nT_K,d_um,d_read_um,R_ohm,R_lo_ohm,R_hi_ohm\n")
        for x, y in zip(d, R):
            fh.write(f"200,{x * 1e6},{x * 1e6},{y:.10e},{y * 0.9:.10e},{y * 1.1:.10e}\n")
    data = NX.read_points(str(f))[200.0]
    assert np.allclose(data.s_log, -np.log10(0.9))
    res = NX.fit(data, free=("sigma_m", "lambda_m"), fixed=dict(g_s=true["g_s"]), start=dict(sigma_m=1e6, lambda_m=12e-6),
                 model="noninvasive", s_read=0.0)
    for n in ("sigma_m", "lambda_m"):
        assert res.params[n] == pytest.approx(true[n], rel=1e-4)
    assert res.chi2 < 1e-8 and res.cov_log.shape == (2, 2)
    r3 = NX.fit(data, start=dict(sigma_m=1e6, lambda_m=12e-6, g_s=1e13), model="noninvasive", s_read=0.0)
    assert r3.chi2 < 1e-6 and r3.params["lambda_m"] == pytest.approx(true["lambda_m"], rel=1e-3)
    assert abs(r3.corr("sigma_m", "g_s")) > 0.99
