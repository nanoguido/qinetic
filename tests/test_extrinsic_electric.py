"""Second-order electric response with the Born collision integral (engines.extrinsic_electric): the dissipative
field-corrected collision integral obeys the M_x T selection rule of one tilted massive Dirac cone, the tau^1 Hall
part in the relaxation-time limit is the Berry curvature dipole (Sodemann and Fu 2015; Z. Z. Du et al. 2019), and the intrinsic part is Eq. (6) of
R. B. Atencia, D. Xiao and D. Culcer, PRB 108, L201115 (2023)."""
import numpy as np
import pytest
from scipy.special import erfc

from qinetic.engines import extrinsic_electric as EE
from qinetic.engines import extrinsic_nonlinear as EX
from qinetic.engines import impurity as IM

DELTA, NV2, WS, SIG, TILT, E0 = 0.3, 0.05, 0.04, 0.03, 0.05, 0.7
CH = [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(NV2))]


class _Window:
    name = "fermi"

    def __init__(self, mu):
        self.mu = mu

    def occ(self, L, T):
        return 0.5 * erfc((L - self.mu) / (np.sqrt(2) * WS))

    def occ_dT(self, L, T):
        return np.exp(-0.5 * ((L - self.mu) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS), np.zeros_like(L)


def cone(k_lo, k_hi, n_r, n_phi, tilt):
    H0, dH0 = IM.dirac_hamiltonian(1.0, DELTA)
    H = lambda k: H0(np.atleast_2d(k)) + tilt * np.atleast_2d(k)[:, 0, None, None] * np.eye(2)
    dH = lambda k, a: dH0(np.atleast_2d(k), a) + (tilt * np.eye(2) if a == 0 else 0.0)
    k, w = EX.polar_grid(k_lo, k_hi, n_r, n_phi)
    return EX.Bands.continuum(H, dH, k, w, stats=_Window(E0), deriv=EX.PolarDerivative(k_lo, k_hi, n_r, n_phi))


def kof(E):
    return np.sqrt(E ** 2 - DELTA ** 2)


SPAN = 4 * WS + 6 * SIG
LO, HI = kof(E0 - SPAN), kof(E0 + SPAN)


def per_tilt(f):
    return (f(TILT) - f(-TILT)) / (2 * TILT)


@pytest.mark.slow
def test_mirror_time_selection_rule():
    """One tilted cone: components with an even number of y indices have only even powers of tau, odd ones only odd
    powers, with the dissipative J_E; the delta-outer J_E[rho1] (pinched products) breaks the rule."""
    def run(t, je):                                  # tutorial grid; coarser grids and h = 2e-3 leave a residue
        ex = EE.ElectricNonlinear(cone(LO, HI, 30, 24, t), CH, SIG, h=2e-4)
        return ex.run_electric2(1.0, ("full",), je1=True, je=je)["full"]["second"]
    for je, ok in (("dissipative", True), ("delta", False)):
        res = {t: run(t, je) for t in (TILT, -TILT)}
        X = {m: (res[TILT][m] - res[-TILT][m]) / (2 * TILT) for m in (-1, 0)}
        ev1 = np.abs(EE.mirror_split(X[-1])[0]).max()
        od0 = np.abs(EE.mirror_split(X[0])[1]).max()
        scale = np.abs(EE.mirror_split(X[0])[0]).max()
        if ok:
            assert ev1 < 1e-3 * scale and od0 < 1e-4 * scale, (ev1, od0, scale)
        else:
            assert ev1 > 0.1 * scale, (ev1, scale)


def test_tau1_hall_is_berry_curvature_dipole():
    """Relaxation-time variant: tau^1 X_yxx, X_xxy = Sodemann-Fu dipole with the same tau; with the transport time
    the dipole is Du et al. (2019), Eq. (3) (X_yxx = -2 chi, e^3/h = 1/2 pi)."""
    def run(t):
        ex = EE.ElectricNonlinear(cone(LO, HI, 16, 16, t), CH, SIG)
        X = ex.run_electric2(1.0, ("rta",), je1=False, je=None)["rta"]["second"][-1]
        return X, EE.bcd_second_order(ex.b, 1.0, ex.tau[:, 1], band=1)
    (Xp, Bp), (Xm, Bm) = run(TILT), run(-TILT)
    X, B = (Xp - Xm) / (2 * TILT), (Bp - Bm) / (2 * TILT)
    assert np.isclose(X[1, 0, 0], B[1, 0, 0], rtol=2e-3)
    assert np.isclose(X[0, 0, 1], B[0, 0, 1], rtol=2e-3)
    m = DELTA
    Es = np.linspace(E0 - 6 * WS, E0 + 6 * WS, 2001)
    wt = np.exp(-0.5 * ((Es - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS) * (Es[1] - Es[0])
    du = -2 * m / NV2 / (2 * np.pi) * 3 * (Es ** 2 - m ** 2) / (2 * Es ** 3 * (Es ** 2 + 3 * m ** 2))
    ttr = lambda b: 4 * b.L[:, 1] / (NV2 * (b.L[:, 1] ** 2 + 3 * m ** 2))
    D = per_tilt(lambda t: EE.bcd_second_order(cone(LO, HI, 16, 16, t), 1.0, ttr(cone(LO, HI, 16, 16, t)), 1))
    assert np.isclose(D[1, 0, 0], np.sum(wt * du), rtol=5e-3)


def test_intrinsic_second_order_is_atencia_eq6():
    """Disorder-free second order on a large annulus: chi_yxy = -2 X_yxy (charge -1, j_y = chi E_x E_y) equals
    Atencia et al. Eq. (6), -rho xi^2 (1 - xi^2) / (8 E^3), xi = Delta / E, rho = E / 2 pi (window averaged)."""
    X = per_tilt(lambda t: EE.intrinsic_second_order(cone(kof(E0 - 0.35), 10.0, 900, 32, t), 1.0))
    Es = np.linspace(E0 - 6 * WS, E0 + 6 * WS, 2001)
    wt = np.exp(-0.5 * ((Es - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS) * (Es[1] - Es[0])
    xi = DELTA / Es
    ref = np.sum(wt * (-(Es / (2 * np.pi)) / Es ** 3 * xi ** 2 * (1 - xi ** 2) / 8))
    assert np.isclose(-2 * X[1, 0, 1], ref, rtol=1e-2)
    assert np.abs(EE.mirror_split(X)[1]).max() < 1e-8


def test_constant_tau_population_model():
    """set_collisions: a constant relaxation time for the populations with no population <-> coherence blocks and no
    J_E gives tau^1 X_yxx = the Berry curvature dipole with that tau; set_collisions(None) restores the Born
    operator; the bordered (number-conserving) solve is not used with a relaxation time."""
    tc = 4 * E0 / (NV2 * (E0 ** 2 + 3 * DELTA ** 2))
    out = {}
    for t in (TILT, -TILT):
        ex = EE.ElectricNonlinear(cone(LO, HI, 16, 16, t), CH, SIG)
        A0 = ex.operator(0.3, "full")
        ex.set_collisions(tc, blocks=())
        assert ex._factor(0.3, "full")[1] == 0
        Dp = np.flatnonzero(ex.isD)
        A = ex.operator(0.3, "full")
        assert np.allclose(np.diag(A)[Dp], 0.3 / tc) and np.count_nonzero(A - np.diag(np.diag(A))) == 0
        X = ex.run_electric2(1.0, ("full",), je1=False, je=None)["full"]["second"][-1]
        out[t] = (X, EE.bcd_second_order(ex.b, 1.0, tc, band=1))
        ex.set_collisions(None)
        assert np.array_equal(ex.operator(0.3, "full"), A0)
    X = (out[TILT][0] - out[-TILT][0]) / (2 * TILT)
    B = (out[TILT][1] - out[-TILT][1]) / (2 * TILT)
    assert np.isclose(X[1, 0, 0], B[1, 0, 0], rtol=3e-3)
    assert np.isclose(X[0, 0, 1], B[0, 0, 1], rtol=3e-3)


# ---------------------------------------------------------------- band insulator: the Fermi-sea terms
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1.0, -1.0]).astype(complex)
INS = dict(m=0.6, B=1.0, alpha=0.4, tilt=0.3)          # trivial (C = 0) gap 2 m, indirect gap > 1.2; E_F = 0


def _insulator(N, m=0.6, B=1.0, alpha=0.4, tilt=0.3):
    """Lattice two-band insulator on an N x N grid of the Brillouin zone (2 pi periodic, spectral derivative):
    H = (sin kx + alpha (1 - cos ky)) sx + sin ky sy + (m + B (2 - cos kx - cos ky)) sz + tilt sin kx; alpha breaks
    inversion in the Bloch states, so second-order currents are allowed.  Fermi level 0 in the gap."""
    def H(k):
        k = np.atleast_2d(k)
        kx, ky = k[:, 0, None, None], k[:, 1, None, None]
        return ((np.sin(kx) + alpha * (1 - np.cos(ky))) * SX + np.sin(ky) * SY
                + (m + B * (2 - np.cos(kx) - np.cos(ky))) * SZ + tilt * np.sin(kx) * np.eye(2))

    def dH(k, a):
        k = np.atleast_2d(k)
        kx, ky = k[:, 0, None, None], k[:, 1, None, None]
        if a == 0:
            return np.cos(kx) * SX + B * np.sin(kx) * SZ + tilt * np.cos(kx) * np.eye(2)
        return alpha * np.sin(ky) * SX + np.cos(ky) * SY + B * np.sin(ky) * SZ

    q = 1j * np.fft.fftfreq(N, 1.0 / N)
    q[N // 2] = 0.0

    def deriv(X, F):
        X = np.asarray(X)
        Y = X.reshape((N, N) + X.shape[1:])
        ex = (1,) * (Y.ndim - 2)
        out = sum(F[a] * np.fft.ifft(q.reshape(((-1, 1) if a == 0 else (1, -1)) + ex) * np.fft.fft(Y, axis=a), axis=a)
                  for a in (0, 1) if F[a] != 0)
        return np.asarray(out).reshape(X.shape)

    g = 2 * np.pi * (np.arange(N) + 0.5) / N
    KX, KY = np.meshgrid(g, g, indexing="ij")
    k = np.c_[KX.ravel(), KY.ravel()]
    return EX.Bands.continuum(H, dH, k, np.full(len(k), 1.0 / N ** 2), stats=_Window(0.0), deriv=deriv)


def test_insulator_clean_second_order_vanishes():
    """A filled band carries no dc current at second order (the adiabatically dressed band is a periodic projector
    with unchanged Chern number, so its current is a Brillouin-zone total derivative).  The disorder-free density
    matrix to second order is S2 (intrinsic_second_order, the coherence) plus the population dressing of the
    projector, P2_D = (1 - 2 N0) diag(S1 S1) (from P^2 = P): S2 + P2 -> 0 on a lattice, S2 alone does not."""
    b = _insulator(30)
    jt = b.current_vertices("number")
    N0 = b.N0_at(b.k, 1.0)
    dL = b.L[:, :, None] - b.L[:, None, :]
    G = np.where(np.abs(dL) > 1e-9, 1.0 / np.where(np.abs(dL) > 1e-9, 1j * dL, 1.0), 0.0)
    sgn = (1 - 2 * b.stats.occ(b.L, 1.0))[:, :, None] * np.eye(2)[None]
    cur = []
    for F in EE.DIRS.values():
        S1 = G * b.to_qp(-b.covariant_dk(N0, F, b.dN0(1.0, F)))
        cur.append(np.real(b.current(jt, sgn * (S1 @ S1))))
    cx, cy, cs = cur
    cxy = 0.5 * (cs - cx - cy)
    P2 = np.array([[[cx[c], cxy[c]], [cxy[c], cy[c]]] for c in (0, 1)])
    S2 = EE.intrinsic_second_order(b, 1.0)
    scale = np.abs(S2).max()
    assert scale > 1e-4 and np.abs(P2).max() > 0.5 * scale
    assert np.abs(S2 + P2).max() < 1e-2 * scale, (np.abs(S2 + P2).max(), scale)


@pytest.mark.xfail(strict=True, reason=(
    "open at second order.  First order is fixed: with the stationary Born form (default) the sea J_E[N0] and the J_0 "
    "feed-back of the intrinsic coherence cancel state by state (tau^0 Hall = clean + O(sigma^2), no symmetric part; "
    "tests/test_born_forms.py).  Second order, nV2 = 0.1, sigma = 0.15: the tau^1 current now falls as N^-4.8 "
    "(1.5e-2, 5.6e-3, 1.7e-3, 4.1e-4 at N = 10, 14, 18, 24: a k-grid residue of that cancellation; N = 10 still fails "
    "the first assert), but the tau^0 current does not converge to zero (2.4e-3, 6.1e-4, 7.6e-4 at N = 14, 18, 24, "
    "the size of the clean S2, 7.9e-4, with other components): the sea J_E2[N0] term of Atencia et al. does not yet "
    "cancel the tau^0 sea sources (their Supplement, with the explicit J_E2 sea cancellation, was not available)."))
def test_insulator_fermi_sea_terms_cancel():
    """Atencia, Xiao and Culcer, PRB 108, L201115 (2023): J_E2[N0] cancels the Fermi-sea parts.  In a band insulator
    (Fermi level in the gap) every Fermi-sea term of the kinetic equation (interband drift sea=True, the interband
    J_E[N0] and J_E2[N0], fermi_surface=False) must leave no dc current at any power of the disorder (the clean
    value is zero, test above), and dropping J_E2 must spoil it."""
    from functools import partial
    ex = EE.ElectricNonlinear(_insulator(10), [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(0.1))], 0.15)
    c = ex.coll
    c.field_correction_equilibrium = partial(type(c).field_correction_equilibrium, c, fermi_surface=False)
    c.field_correction2_equilibrium = partial(type(c).field_correction2_equilibrium, c, fermi_surface=False)
    run = lambda je2: ex.run_electric2(1.0, ("full",), sea=True, je1=True, je="dissipative",
                                       je2=je2)["full"]["second"]
    full, no2 = run(True), run(False)
    scale = max(np.abs(no2[0]).max(), np.abs(EE.intrinsic_second_order(ex.b, 1.0)).max())
    assert np.abs(full[-2]).max() < 1e-3 * scale and np.abs(full[-1]).max() < 1e-2 * scale
    assert np.abs(full[0]).max() < 5e-2 * scale
    assert np.abs(no2[0]).max() > 0.2 * scale


def test_anomalous_distribution_tilt_moment_is_conserving():
    """Tilted massive Dirac cone, H = t k_x + k.sigma + Delta sigma_z, force along y.  The s-wave O(t) part of the
    anomalous distribution n_sj = -J_DD^-1 J_E[N0]_D is a zero mode of the elastic J_0; number conservation on every
    energy shell fixes it.  Its Berry-curvature moment M = sum_k meas Omega n_sj per unit tilt then equals the closed form
        M/t = -(1/4 pi) int de Omega'(e) e k^2 Gamma(e) (-f0'),  Gamma = -2 Delta / (e (k^2 + 4 Delta^2)),
    built from the untilted Sinitsyn et al. (PRB 75, 045315 (2007)) distribution.  The constraint rows must carry the
    k-measure (polar grid): without it the moment is off by ~40 %."""
    from scipy.special import erfc
    import scipy.linalg as sla
    D, NV2, WS, SIG, TILT, E0, NR, NPHI = 0.3, 0.05, 0.04, 0.03, 0.05, 0.7, 30, 24
    CH = [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(NV2))]
    kof = lambda E: np.sqrt(max(E ** 2 - D ** 2, 1e-12))
    span = 4 * WS + 6 * SIG

    class W:
        name = "fermi"
        def occ(self, L, T=1.0): return 0.5 * erfc((L - E0) / (np.sqrt(2) * WS))
        def occ_dT(self, L, T=1.0): return np.exp(-0.5 * ((L - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS), 0 * L

    def moment(t, weighted):
        H0, dH0 = IM.dirac_hamiltonian(1.0, D)
        H = lambda k: H0(np.atleast_2d(k)) + t * np.atleast_2d(k)[:, 0, None, None] * np.eye(2)
        dH = lambda k, a: dH0(np.atleast_2d(k), a) + (t * np.eye(2) if a == 0 else 0.0)
        lo, hi = kof(E0 - span), kof(E0 + span)
        k, w = EX.polar_grid(lo, hi, NR, NPHI)
        b = EX.Bands.continuum(H, dH, k, w, stats=W(), deriv=EX.PolarDerivative(lo, hi, NR, NPHI))
        ex = EE.ElectricNonlinear(b, CH, SIG, h=2e-4)
        src = b.to_qp(ex.coll.field_correction_equilibrium(1.0, np.array([0.0, 1.0]), fermi_surface=True))
        Dp = np.flatnonzero(ex.isD)
        UE = ex.energy_modes()
        keep = np.abs(UE[Dp]).sum(axis=0) > 0
        U = UE[Dp][:, keep]
        Wr = (ex._weighted(UE)[Dp][:, keep] if weighted else U)
        nc = U.shape[1]
        B = np.zeros((len(Dp) + nc,) * 2, complex)
        B[:len(Dp), :len(Dp)] = ex.J0[np.ix_(Dp, Dp)]
        B[:len(Dp), len(Dp):] = U
        B[len(Dp):, :len(Dp)] = Wr.T
        x = sla.solve(B, np.concatenate([src.reshape(-1)[Dp], np.zeros(nc)]))[:len(Dp)]
        n = -np.real(x).reshape(-1, 2)[:, 1]
        Om = -D / (2 * (np.sum(k ** 2, 1) + D ** 2) ** 1.5)
        return float(np.sum(w * Om * n))

    Es = np.linspace(E0 - 6 * WS, E0 + 6 * WS, 4001)
    wt = np.exp(-0.5 * ((Es - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS) * (Es[1] - Es[0])
    k2 = Es ** 2 - D ** 2
    Mc = float(np.sum(wt * (-(1 / (4 * np.pi)) * (3 * D / (2 * Es ** 4)) * Es * k2 * (-2 * D / (Es * (k2 + 4 * D ** 2))))))
    Mw = (moment(TILT, True) - moment(-TILT, True)) / (2 * TILT)
    Mu = (moment(TILT, False) - moment(-TILT, False)) / (2 * TILT)
    assert Mc > 0
    assert abs(Mw / Mc - 1) < 1e-2, (Mw, Mc)
    assert abs(Mu / Mc - 1) > 0.2, (Mu, Mc)          # the unweighted constraint fails (the test has teeth)
