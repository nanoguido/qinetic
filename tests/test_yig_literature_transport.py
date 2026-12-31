"""YIG magnon transport with literature couplings (experiments.yig_magnons, tutorial 68): magnetoelastic angular
weights and classical closed form, Flebus disorder mean free path, the on-shell Dyson vertex and a Monte Carlo check of
the four-magnon golden rule, the Callaway formula against the space-time Boltzmann operator and its drift limit."""
import math

import numpy as np
from scipy.constants import hbar as HBAR, k as K_B

from qinetic.experiments import yig_magnons as YM
from qinetic.experiments.magnon_polarons import YIGPolarons, mean_free_path
from qinetic.experiments.yig_magnons import YIGMagnons


def test_magnetoelastic_angular_weights():
    """|q^ . diag(1,1,-2) . e|^2 averaged over phonon directions: LA 4/5, TA1 6/5, TA2 0."""
    w = YM.magnetoelastic_angular_weights()
    assert math.isclose(w["LA"], 0.8, rel_tol=1e-12)
    assert math.isclose(w["TA1"], 1.2, rel_tol=1e-12)
    assert abs(w["TA2"]) < 1e-14


def test_magnetoelastic_rate_classical_closed_form():
    """k_B T >> hbar c q: N = 1/x - 1/2 + x/12 + O(x^3), so int q^2 N dq and int q^2 (N + 1) dq are polynomials in the
    kinematic limits (absorption [hc/D - 2k, hc/D + 2k], emission [0, 2k - hc/D])."""
    m = YIGMagnons.literature(q_ph=None, n_q=64)
    k, T = 1.0e9, 1.0e4
    tot = 0.0
    for c, A2 in ((m.c_L, 0.8), (m.c_T, 1.2)):
        hc = HBAR * c
        lo, hi, he = hc / m.D - 2 * k, hc / m.D + 2 * k, 2 * k - hc / m.D
        lo = max(lo, 0.0)
        a = K_B * T / hc
        I = a * (hi ** 2 - lo ** 2) / 2 - (hi ** 3 - lo ** 3) / 6 + (hi ** 4 - lo ** 4) / (48 * a) \
            + a * he ** 2 / 2 + he ** 3 / 6 + he ** 4 / (48 * a)
        tot += A2 * I / c
    ref = m.G_me ** 2 / (8 * math.pi * k * m.rho * m.D) * tot
    assert math.isclose(m.magnetoelastic_rate(k, T)[0], ref, rel_tol=1e-7)


def test_disorder_mean_free_path_is_flebus():
    """v / Gamma_dis = 4 pi (D / hbar)^2 / X, the mean free path of FSK Eq. (32) (magnon_polarons.mean_free_path)."""
    m = YIGMagnons.literature()
    k = np.array([1e7, 1e8, 1e9])
    l = m.velocity(k) / m.disorder_rate(k)
    ref = mean_free_path(YIGPolarons(D=m.D / HBAR, v2_mag=m.X_dis))
    assert np.allclose(l, ref, rtol=1e-12)
    assert 70e-6 < ref < 90e-6


def test_literature_inputs():
    m = YIGMagnons.literature()
    fsk = YIGPolarons()
    assert m.B_par == 3.48e5 and m.X_dis == fsk.v2_mag and m.alpha_mr == fsk.alpha and m.four_magnon == "callaway"
    assert math.isclose(m.q_ph, m.k_D)
    # n B_perp of Rueckriegel et al. = hbar B_perp / a0^3 of FSK Table I
    assert math.isclose(HBAR * fsk.B_perp / fsk.a0 ** 3, YM.B_PERP_YIG, rel_tol=3e-3)
    # the legacy default stays the tutorial-13 model
    r = YIGMagnons().rates(np.array([1e9]), 300.0)
    assert set(r) == {"phonon", "boundary", "floor", "number", "total"}


def test_dyson_vertex_on_shell():
    """The symmetrized quartic exchange coefficient equals -k1 . k2 on the energy shell."""
    rng = np.random.default_rng(3)
    k1, k2 = rng.normal(size=(50, 3)), rng.normal(size=(50, 3))
    P, r = k1 + k2, np.linalg.norm(k1 - k2, axis=1)[:, None] / 2
    n = rng.normal(size=(50, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    k3, k4 = P / 2 + r * n, P / 2 - r * n
    assert np.allclose(np.sum(k1 ** 2 + k2 ** 2, 1), np.sum(k3 ** 2 + k4 ** 2, 1))
    assert np.allclose(YM.dyson_vertex(k1, k2, k3, k4), -np.sum(k1 * k2, 1), atol=1e-12)


def test_four_magnon_rate_monte_carlo():
    """Gamma_N(k1) of the shell reduction against a Monte Carlo of the 6D golden rule with a Gaussian energy delta:
    (4 pi D^2 nu^2 / hbar) int d^3k2 d^3k3 / (2 pi)^6 (k1.k2)^2 delta(E) n2 (1+n3)(1+n4) / (1+n1), all |k| < k_D."""
    m = YIGMagnons.literature(n_4m=40)
    T = 100.0
    kT = K_B * T
    k1 = math.sqrt(kT / m.D)
    ref = m.four_magnon_rate(k1, T)[0]
    kD = m.k_D
    occ = lambda kk: 1.0 / np.expm1((m.gap + m.D * kk) / kT)
    rng = np.random.default_rng(7)
    sig = 0.03 * kT
    K1 = np.array([0.0, 0.0, k1])
    vals = []

    def ball(nn):
        v = rng.normal(size=(nn, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        return v * kD * rng.random(nn)[:, None] ** (1 / 3)
    for _ in range(12):
        n_s = 1_000_000
        k2, k3 = ball(n_s), ball(n_s)
        k4 = K1 + k2 - k3
        s2, s3, s4 = (np.sum(v ** 2, 1) for v in (k2, k3, k4))
        dE = m.D * (k1 ** 2 + s2 - s3 - s4)
        delta = np.exp(-0.5 * (dE / sig) ** 2) / (sig * math.sqrt(2 * math.pi))
        f = (k2[:, 2] * k1) ** 2 * occ(s2) * (1 + occ(s3)) * (1 + occ(s4)) * delta * (s4 <= kD ** 2)
        vals.append(f)
    f = np.concatenate(vals)
    vol = 4 * math.pi * kD ** 3 / 3
    pref = 4 * math.pi * m.D ** 2 * m.nu ** 2 / HBAR / (2 * math.pi) ** 6 * vol ** 2 / (1 + occ(k1 ** 2))
    mc, se = pref * f.mean(), pref * f.std() / math.sqrt(f.size)
    assert abs(mc - ref) < max(4 * se, 0.01 * ref), (mc, se, ref)
    assert se < 0.06 * ref


def test_callaway_equals_spacetime_operator():
    """The Callaway closed form (Sherman-Morrison) = o_J C^-1 o_J of the full space-time operator with the momentum
    pattern conserved by the normal collisions (same grid)."""
    m = YIGMagnons.literature(n_k=24, n_q=64, n_4m=12)
    for T in (30.0, 293.0):
        c = m.coefficients(T)
        st = m.spacetime(T, n_angles=6).coefficients()
        assert math.isclose(st.extra["sigma_N_current"], c.sigma_N, rel_tol=1e-6), (T, st.extra["sigma_N_current"],
                                                                                     c.sigma_N)
        assert math.isclose(st.zeta_N, c.zeta_N, rel_tol=1e-6)
        assert c.sigma_N < c.extra["sigma_N_rta"]                # momentum sharing removes the subthermal excess


class _FastNormal(YIGMagnons):
    def four_magnon_rate(self, k, T):
        return np.full(np.shape(np.atleast_1d(k)), 1e30)


def test_callaway_drift_limit():
    """Gamma_N -> infinity: sigma_N = (sum w v k / 3)^2 / (sum w k^2 Gamma_R / 3) (drifting distribution)."""
    m = _FastNormal(**{f: getattr(YIGMagnons.literature(n_k=80, n_q=64), f) for f in YIGMagnons.__dataclass_fields__})
    T = 100.0
    k, w = m.k_grid()
    e, v = m.energy(k), m.velocity(k)
    x = e / (K_B * T)
    wt = w * k ** 2 / (2 * math.pi ** 2) * np.exp(-x) / (-np.expm1(-x)) ** 2 / (K_B * T) / 3
    GR = m.rates(k, T)["total"]
    ref = np.sum(wt * v * k) ** 2 / np.sum(wt * k ** 2 * GR)
    assert math.isclose(m.coefficients(T).sigma_N, ref, rel_tol=1e-6)
