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
    "open: in a band insulator the Born kinetic theory with its Fermi-sea terms (interband drift, sea J_E[N0], "
    "sea J_E2[N0]) leaves a tau^1 second-order current (tau^1 X_yxx = -3.6e-2 "
    "at nV2 = 0.1, N = 14, 18; sigma = 0.15) and a non-converging tau^0 one.  Root: at first order the sea J_E[N0] populations and the J_0 feed-back of the "
    "intrinsic coherence do not cancel state by state (they add; "
    "converged in N = 10-24 and sigma = 0.1-0.25), so J_E2 (which enters at tau^0) cannot remove "
    "the sea terms."))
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
