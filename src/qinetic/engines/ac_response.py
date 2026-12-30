"""
Finite-frequency (AC) response of a QKTGrid g: the linear conductivity sigma(omega) (Drude + interband, Hall part
included, magnetization currents of the thermal drive) for fermions and Bogoliubov bosons, Kubo susceptibilities of
quadratic operators (two-magnon / pair continuum, with final-state interactions summed in the ladder
approximation), the one-magnon magnetic susceptibility (antiferromagnetic resonance) and the second-order response at
2 omega and at zero frequency (rectification) for the electric, Zeeman and thermal (Luttinger) drives with a
mode-resolved tau_n(k).  The static limits are the DC engines (responses.linear,
responses.second_order, kinetic.QKTGrid.nonlinear_exact).

Conventions (hbar = k_B = 1, as the rest of the package)
--------------------------------------------------------
* Field F(t) = F e^{-i omega t} (+ c.c.); response X(t) = X(omega) e^{-i omega t} (+ c.c.).  With this sign the
  Drude term is D / (1/tau - i omega) and every response is analytic in the upper half plane.
* Liouville equation of kinetic.py at linear order, relaxation Gamma o (N - N0) in the eigenbasis of K = eta H:
      -i omega N1 + i [K, N1] + Gamma o N1 = S,      N1~_qp = S~_qp / (i L_qp - i omega + Gamma_qp),
  L_qp = L_q - L_p (signed energies; para-unitary T for BdG, X~ = T^-1 X T).  Gamma_qp = 1/tau for the band-diagonal
  (degenerate) block, which gives the Drude term, and gamma (default 1/tau) for the interband coherences.  A
  mode-resolved tau_n(k) (lifetimes.tau_grid) enters as Gamma_nm = (1/tau_n + 1/tau_m)/2, as in responses.py.
* Source of a uniform field along b (the drift term of kinetic.QKTGrid.DT, exact at any frequency for a uniform
  field; the length gauge, so no diamagnetic term and the f-sum rule hold):
      S_b = -(1/2) {O, D_b N0},    O = C (drive 'electric', charge 'charge'), eta S^z ('zeeman', a field gradient),
                                       K ('force', the Luttinger gravitational potential: thermal response),
  with the covariant derivative of the equilibrium density matrix taken analytically in the eigenbasis,
      (D_b N0)~_qp = V~^b_qp (f_q - f_p) / (L_q - L_p)     (f'(L) V~^b_qp inside a degenerate block),
  V^b = D_b K.  Current j_a = (1/2){O', V_a} of the observable O'.
* Output units: those of responses.linear for the same drive (per cell, i.e. per-area quantities times the cell area):
      electric: j_a = sigma_ab E_b (e^2/hbar with charges in units of e; sheet value = sigma / cell area);
      zeeman  : j_a = -sigma_ab d_b B;        force: j_a = -kappa_ab d_b T (local current, see below).
  The result is the conductivity tensor sigma_ab(omega) = sum over the poles,
      sigma_ab(omega) = c sum_k sum_qp  j~^a_pq S~^b_qp / (i L_qp - i omega + Gamma_qp),
  c = conv * nambu * int[dk].  The interband part is the Kubo formula with velocity matrix elements,
      sigma_ab = i sum_{q != p} (f_q - f_p) V^a_pq V^b_qp / [L_qp (L_qp - omega - i gamma)]   (charge 1),
  e.g. G. D. Mahan, Many-Particle Physics, 3rd ed. (2000), Sec. 8.1; its antisymmetric part is the AC Hall
  conductivity, which reduces to the TKNN value as omega, gamma -> 0.  It depends on omega only through
  omega + i gamma, so a closed form evaluated at the complex frequency is an exact reference for the broadened result.
* Bogoliubov bosons: with vacuum=True (default at finite frequency) the equilibrium includes the vacuum part of the
  Bose function (n(L) = -1 - n(|L|) on the hole columns), so pairs of quasiparticles are created out of the vacuum
  (the 'pair' channel, particle-hole column pairs) besides the thermal ('thermal', same-sign) and Drude channels.
  vacuum=False gives the vacuum-subtracted equilibrium of the DC engines (for the omega -> 0 comparison).
* The magnetization-curl correction of the thermal (force) Hall coefficient is a static quantity; the AC heat
  response is the local one (responses.linear(..., drive='force')['hall_local'] at omega -> 0).  See
  "Magnetization currents" below for the transport coefficient.

Magnetization currents (linear_ac(..., magnetization=True))
-----------------------------------------------------------
The Kubo (local) current of a statistical or gravitational drive contains the curl of the energy (or spin)
magnetization, which carries no net current through a sample; the transport coefficient subtracts it
(J. M. Luttinger, Phys. Rev. 135, A1505 (1964); N. R. Cooper, B. I. Halperin and I. M. Ruzin, PRB 55, 2344 (1997);
R. Matsumoto and S. Murakami, PRL 106, 197202 (2011); T. Qin, Q. Niu and J. Shi, PRL 107, 236601 (2011)).  In the
Luttinger scheme the correction comes from the equilibrium magnetization in the presence of the potential psi,
M(psi) = (1 + 2 psi) M + ..., i.e. from the static (equilibrium) response, while the whole frequency dependence is
in the Kubo term.  Prescription used here: kappa^tr_xy(omega) = kappa^Kubo_xy(omega) + [kappa^tr_xy - kappa^Kubo_xy]_DC,
with the static correction of responses.linear (force/heat: (2 M_Berry + M_self + M_mom)/T; zeeman or electric
drive of the heat current: the magnetization of the driven charge).  It is exact at omega -> 0, where
hall_transport equals responses.linear(...)['hall'] (= the Matsumoto-Murakami kappa_xy, kinetic.linear_MM); at
finite omega it assumes that the magnetization follows psi(t) adiabatically (omega small against the equilibration
of the magnetization), an assumption, not a derivation.  The longitudinal (symmetric) part has no magnetization term.

Sum rules
---------
* Tight-binding f-sum rule (P. F. Maldague, PRB 16, 2437 (1977); per cell, charge c uniform):
      int_0^inf Re sigma_aa(omega) d omega = (pi/2) c^2 nambu int[dk] Tr[(D_a D_a K) N0]
  = pi D_aa / 2 (Drude weight) + interband weight.  Every pole carries the weight (pi/2) Re(numerator) on (0, inf),
  so both sides are evaluated exactly (optical_weights, fsum_rule).
* Kramers-Kronig: Im sigma(omega) = -(2 omega/pi) P int_0^inf Re sigma(w') / (w'^2 - omega^2) dw' (kramers_kronig).

Second order (second_order_ac)
------------------------------
Field E(t) = E e^{-i omega t} + E* e^{+i omega t}; current J(t) = J(2 omega) e^{-2 i omega t} + c.c. + J(0), with
      J_c(2 omega) = chi^{2w}_cab E_a E_b,     J_c(0) = chi^{0}_cab (E_a E*_b + E*_a E_b),
so that chi^{2w} = chi^{0} = the static coefficient as omega -> 0 (responses.second_order, drive 'electric').
Exact: N1(+-omega) = R(+-omega) D(N0, E or E*), N2(2w) = R(2w) D(N1(w), E), N2(0) = R(0)[D(N1(w), E*) +
D(N1(-w), E)], R(w) X~_qp = X~_qp / (i L_qp - i w + 1/tau), D the drift term of kinetic.QKTGrid.DT (finite
differences, as the DC engine).  Series ('series'): the pieces of kinetic.QKTGrid.second_order with their frequency
factors for a first field at w1 and a second at w2 (W = w1 + w2):
      tau^2 Pd(DA)  : 1/[(1 - i w1 tau)(1 - i W tau)]      (nonlinear Drude)
      tau   G(DA)   : 1/(1 - i w1 tau)                    (Berry curvature dipole)
      tau   Pd(DB)  : 1/(1 - i W tau)
      Pd(DC)        : (1 - i w1 tau)/(1 - i W tau),   G(DB): 1,   -G^2(DA): (1 - i W tau)/(1 - i w1 tau)
valid for omega well below the interband gap (the semiclassical regime).  The Berry curvature dipole current
at 2 omega is tau chi^(1) / (1 - i omega tau) and its rectified part tau chi^(1) Re[1/(1 - i omega tau)]: the
structure of I. Sodemann and L. Fu, PRL 115, 216806 (2015) (their 1/(1 + i omega tau) is for e^{+i omega t}).
Drives and lifetimes: the same equations hold for every mechanical drive of kinetic.QKTGrid.DT, 'zeeman' (field
gradient) and 'force' (the Luttinger potential psi, grad psi = grad T/T: the AC thermal drive), and with a
mode-resolved tau_n(k), R(w) X~_qp = X~_qp / (i L_qp - i w + Gamma_qp), Gamma_nm = (1/tau_n + 1/tau_m)/2 (the
relaxation of responses.second_order(..., tau=...)); d_k then acts on tau_n(k) through N1, as in the DC engine.
omega -> 0 gives the DC currents: exactly QKTGrid.nonlinear_exact (constant tau), and the tau series of
responses.second_order(..., tau=tau_n(k)) up to its next order in 1/tau.

One-magnon (AFMR) susceptibility (magnetic_susceptibility)
----------------------------------------------------------
Linear spin waves of a spin model in the BdG basis (experiments.neutron.lswt_modes): per spin,
      chi^{ab}(q, omega) = sum_mu A^{ab}_mu(q) / (L_mu - omega - i gamma),   chi'' = pi sum_mu A_mu delta(omega - L_mu)
(harmonic magnons: temperature independent), A the neutron spectral weights.  For a uniaxial antiferromagnet the
q = 0 poles are the antiferromagnetic resonance omega = sqrt(H_A (2 H_E + H_A)) +- B (C. Kittel, Phys. Rev. 82,
565 (1951); F. Keffer and C. Kittel, Phys. Rev. 85, 329 (1952)); each branch absorbs one circular polarization and a
field along the easy axis is not absorbed (S^z conserved).  Absorbed power per spin for h(t) = h e^{-i omega t} + c.c.:
P = 2 omega Im(h* . chi . h).
"""
import itertools

import numpy as np

from .. import parallel
from .optics import _vertex_derivatives
from .responses import _sign, _tau_weights

DRIVE_CHARGE = {"electric": "charge", "zeeman": "spin", "force": "heat"}


# ------------------------------------------------------------------ equilibrium and its derivative (eigenbasis)
def _vacuum_default(g, vacuum):
    """vacuum: None -> True for Bogoliubov bosons (a metric that is not the identity), irrelevant for fermions."""
    return (g.stats.name == "bose" and not g.herm) if vacuum is None else bool(vacuum)


def occupation(g, T, vacuum=None):
    """Equilibrium occupation of every eigen-column: Fermi; Bose of the signed energy, with (vacuum=True) or without
    (vacuum=False, the DC engines) the vacuum part -1 of the hole columns."""
    if g.stats.name == "bose" and _vacuum_default(g, vacuum):
        return g.stats.n(g.L, T)
    return g.stats.occ(g.L, T)


def _vqp(g, a):
    """V~^a = T^-1 V^a T, cached on the grid."""
    key = ("ac_Vqp", a)
    if key not in g.cache:
        g.cache[key] = g.to_qp(g.V[a])
    return g.cache[key]


def divided_difference(g, T, vacuum=None):
    """(f_q - f_p) / (L_q - L_p) for every column pair (q, p), and f'(L_q) inside a degenerate block."""
    f = occupation(g, T, vacuum)
    df = g.stats.dn_dE(g.L, T)
    num = f[..., :, None] - f[..., None, :]
    return np.where(g.offmask, num / np.where(g.offmask, g.Lqp, 1.0), df[..., :, None] * np.ones_like(g.Lqp))


def dN0_qp(g, T, b, vacuum=None):
    """(D_b N0)~ in the eigenbasis, analytic (module text)."""
    return _vqp(g, b) * divided_difference(g, T, vacuum)


def _charge_qp(g, kind):
    """O~ of the charge 'kind' (heat: diag(L))."""
    if kind == "heat":
        return g.L[..., :, None] * np.eye(g.d)
    return g.to_qp(np.broadcast_to(g.charge(kind), g.K.shape).astype(complex))


def _anti(X, Y):
    return 0.5 * (X @ Y + Y @ X)


def source_qp(g, T, b, drive="electric", vacuum=None):
    """S~_b = -(1/2){O~, (D_b N0)~} of a uniform field along b (module text)."""
    if drive not in DRIVE_CHARGE:
        raise ValueError("drive must be 'electric', 'zeeman' or 'force'")
    return -_anti(_charge_qp(g, DRIVE_CHARGE[drive]), dN0_qp(g, T, b, vacuum))


def current_qp(g, a, observable="charge"):
    """j~_a = (1/2){O~, V~_a} of the observable (heat: O = K)."""
    return _anti(_charge_qp(g, observable), _vqp(g, a))


def _conv(g, T, observable, drive):
    """Factor from the engine current per unit field to the coefficient of responses.linear (per cell)."""
    sg, A = _sign(observable), g.cell_area
    if drive == "electric":
        return A * sg
    if drive == "zeeman":
        return -A * sg
    return A * sg / T


def rates(g, tau, gamma=None):
    """Gamma_qp: 1/tau (or (1/tau_n + 1/tau_m)/2 for a tau_n(k)) on the degenerate block, gamma (default: the same)
    on the interband coherences."""
    from .lifetimes import tau_grid
    tg = tau_grid(g, tau)
    if tg is None:
        raise ValueError("ac_response: give tau (the intraband relaxation time)")
    if np.ndim(tg) == 0:
        if tg <= 0:
            raise ValueError("tau must be positive")
        G = np.full(g.Lqp.shape, 1.0 / tg)
    else:
        if np.any(tg <= 0):
            raise ValueError("tau must be positive on every grid point")
        G = 1.0 / _tau_weights(tg)
    if gamma is not None:
        G = np.where(g.offmask, float(gamma), G)
    return G


# ------------------------------------------------------------------ sum over poles
class Poles:
    """sigma_ab(omega) = sum_e num_ab[e] / (i L[e] - i omega + Gamma[e]) over the column pairs e of every k point,
    split into channels (boolean masks over e).  Built by linear_ac; the sum is evaluated in chunks of omega."""

    def __init__(self, L, G, num, channels, pref):
        self.L, self.G, self.num, self.channels, self.pref = L, G, num, channels, pref

    def evaluate(self, omegas, mask=None, max_elements=2e7, workers=None):
        om = np.atleast_1d(np.asarray(omegas, float))
        L, G, num = (self.L, self.G, self.num) if mask is None else (self.L[mask], self.G[mask], self.num[:, mask])
        if L.size == 0:
            return np.zeros((len(om), num.shape[0]), complex)
        numT = num.T

        def block(w):
            return (1.0 / (1j * L[None, :] - 1j * w[:, None] + G[None, :])) @ numT
        return self.pref * _omega_blocks(block, om, L.size, numT.shape[1], max_elements, workers)

    def evaluate_channels(self, omegas, max_elements=2e7, workers=None):
        """evaluate() of the total and of every channel from one denominator matrix per block of frequencies:
        dict {'total': (n_omega, 4), channel: (n_omega, 4)}."""
        om = np.atleast_1d(np.asarray(omegas, float))
        names = list(self.channels)
        nq = self.num.shape[0]
        cols = np.concatenate([self.num] + [np.where(self.channels[k][None, :], self.num, 0) for k in names]).T
        L, G = self.L, self.G
        if L.size == 0:
            res = np.zeros((len(om), cols.shape[1]), complex)
        else:
            def block(w):
                return (1.0 / (1j * L[None, :] - 1j * w[:, None] + G[None, :])) @ cols
            res = self.pref * _omega_blocks(block, om, L.size, cols.shape[1], max_elements, workers)
        out = {"total": res[:, :nq]}
        for c, k in enumerate(names, 1):
            out[k] = res[:, c * nq:(c + 1) * nq]
        return out

    def window(self, lo, hi):
        """Average of Re sigma (components xx, xy, yx, yy) over the frequency window [lo, hi) in the limit of zero
        broadening: (pi/(hi - lo)) Re sum of the numerators of the poles with lo <= L < hi (each pole a delta
        function pi Re(num) delta(omega - L); exact for the symmetric part, no Lorentzian tails)."""
        m = (self.L >= lo) & (self.L < hi)
        return np.pi * self.pref * np.real(np.sum(self.num[:, m], axis=1)) / (hi - lo)

    def weight(self, mask=None):
        """int_0^inf Re of the summed response, (pi/2) Re sum num (each pole a unit-area line, even in omega)."""
        num = self.num if mask is None else self.num[:, mask]
        return 0.5 * np.pi * self.pref * np.real(np.sum(num, axis=1))


def _channels(g):
    """Masks (..., d, d) of the column pairs: 'drude' (degenerate block), 'interband' (the rest); Bogoliubov bosons
    also 'pair' (particle-hole pairs: creation of two quasiparticles) and 'thermal' (same-sign columns)."""
    intra = ~g.offmask
    ch = {"drude": intra, "interband": g.offmask}
    if not g.herm:
        s = np.sign(g.L)
        pair = (s[..., :, None] * s[..., None, :]) < 0
        ch["pair"] = g.offmask & pair
        ch["thermal"] = g.offmask & ~pair
    return ch


def poles(g, T, tau, observable="charge", drive="electric", gamma=None, vacuum=None, tol=0.0):
    """Poles of the linear response (Poles), components ab in the order xx, xy, yx, yy."""
    G = rates(g, tau, gamma)
    S = [source_qp(g, T, b, drive, vacuum) for b in (0, 1)]
    j = [current_qp(g, a, observable) for a in (0, 1)]
    num = np.array([np.swapaxes(j[a], -1, -2) * S[b] for a in (0, 1) for b in (0, 1)])   # j~_pq S~_qp
    num = num.reshape(4, -1)
    keep = np.max(np.abs(num), axis=0) > tol
    ch = {k: m.reshape(-1)[keep] for k, m in _channels(g).items()}
    pref = _conv(g, T, observable, drive) * g.meas * g.nambu
    return Poles(g.Lqp.reshape(-1)[keep], G.reshape(-1)[keep], num[:, keep], ch, pref)


def _tensor(x):
    return x.reshape(x.shape[:-1] + (2, 2))


def linear_ac(g, omegas, T, tau, observable="charge", drive="electric", gamma=None, vacuum=None,
              magnetization=False):
    """
    Linear AC coefficient tensor [omega, a, b] (j_a = sigma_ab(omega) F_b; units of responses.linear for the drive).
    Returns dict:
      sigma        : total, complex (n_omega, 2, 2)
      drude        : band-diagonal part, = drude_weight / (Gamma - i omega) for a constant tau
      interband    : the rest (Bogoliubov bosons: also 'pair' and 'thermal', see the module text)
      hall         : (sigma_xy - sigma_yx)/2, complex (n_omega,)
      drude_weight : D_ab = c sum_k sum_n j~^a_nn S~^b_nn (independent of tau; sigma_D = D / (1/tau - i omega) for a
                     constant tau, the Boltzmann value sum (-f') q^2 v_a v_b of lifetimes.drude_tensor for charges).
                     At a k point where bands are degenerate (|L_n - L_m| < degen_tol, e.g. a Dirac point that lies on
                     the grid) the sum runs over the whole degenerate block, sum_{n,m in block} j~_nm S~_mn: invariant
                     under rotations inside the block, whereas the diagonal v_n v_n of drude_tensor depends on the
                     eigenvectors chosen there.  The two differ by the weight of those k points only, O(N^-2) (graphene,
                     mu = 0.6, T = 0.2: +0.65 % at N = 24, +0.16 % at N = 48, 0 for N not a multiple of 3)
      weights      : int_0^inf Re sigma_aa d omega of every channel (the f-sum rule)
    magnetization=True adds (module text, "Magnetization currents")
      magnetization_correction : the static correction of responses.linear for this drive and observable
                                 (hall - hall_local; force/heat: 2 M_Berry + M_self + M_mom over T, Matsumoto-Murakami
                                 and Qin-Niu-Shi; electric/charge: 0)
      hall_transport           : hall + magnetization_correction (frequency-independent subtraction); at
                                 omega -> 0 (vacuum=False) the transport coefficient responses.linear(...)['hall']
    """
    om = np.atleast_1d(np.asarray(omegas, float))
    P = poles(g, T, tau, observable, drive, gamma, vacuum)
    ev = P.evaluate_channels(om)
    out = dict(omega=om, sigma=_tensor(ev["total"]))
    for name in P.channels:
        out[name] = _tensor(ev[name])
    out["hall"] = 0.5 * (out["sigma"][:, 0, 1] - out["sigma"][:, 1, 0])
    out["drude_weight"] = _tensor(P.pref * np.real(np.sum(P.num[:, P.channels["drude"]], axis=1)))
    out["weights"] = {name: _tensor(P.weight(m)) for name, m in P.channels.items()}
    out["weights"]["total"] = _tensor(P.weight())
    if magnetization:
        out["magnetization_correction"] = magnetization_correction(g, T, observable, drive)
        out["hall_transport"] = out["hall"] + out["magnetization_correction"]
    return out


def magnetization_correction(g, T, observable="heat", drive="force"):
    """Static magnetization-current correction of the Hall coefficient, responses.linear(...)['hall'] - ['hall_local']
    (vacuum-subtracted equilibrium, as the DC engine).  nan when the charge of the magnetization is not conserved."""
    from . import responses as RESP
    dc = RESP.linear(g, T, observable, drive)
    return float(dc["hall"] - dc["hall_local"])


def optical_weights(g, T, observable="charge", drive="electric", vacuum=None):
    """int_0^inf Re sigma_ab d omega of the Drude and interband channels (independent of tau and gamma), [2, 2]."""
    P = poles(g, T, 1.0, observable, drive, None, vacuum)
    w = {name: _tensor(P.weight(m)) for name, m in P.channels.items()}
    w["total"] = _tensor(P.weight())
    return w


def fsum_rule(g, T, a=0, vacuum=None):
    """Right-hand side of the tight-binding f-sum rule (module text) for the electric drive, per cell:
    (pi/2) c^2 nambu int[dk] Tr[(D_a D_a K) N0].  Needs the same charge c on every orbital."""
    C = np.linalg.solve(g.eta, np.asarray(g.charge("charge"), complex))          # the charge matrix per orbital
    c = float(np.real(C[0, 0]))
    if not np.allclose(C, c * np.eye(g.d)):
        raise ValueError("fsum_rule: the f-sum rule in this form needs one charge for every orbital")
    W, _ = _vertex_derivatives(g)
    f = occupation(g, T, vacuum)
    Wd = np.real(np.diagonal(g.to_qp(W[a][a]), axis1=-2, axis2=-1))
    return 0.5 * np.pi * c ** 2 * float(np.sum(f * Wd)) * g.meas * g.nambu * g.cell_area


# ------------------------------------------------------------------ Kramers-Kronig
def kramers_kronig(omega, re, omega_eval=None):
    """Im sigma at omega_eval from Re sigma on the grid omega (starting at 0, Re sigma even in omega):
        Im sigma(w) = -(2 w/pi) P int_0^W Re sigma(w') / (w'^2 - w^2) dw',
    principal value by subtracting Re sigma(w) (the subtracted term integrates in closed form,
    P int_0^W dw'/(w'^2 - w^2) = ln[(W - w)/(W + w)]/(2 w)).  The tail beyond W is neglected."""
    x = np.asarray(omega, float); y = np.asarray(re, float)
    ev = x if omega_eval is None else np.atleast_1d(np.asarray(omega_eval, float))
    Wm = x[-1]
    dy = np.gradient(y, x)
    out = np.zeros(len(ev))
    for i, w in enumerate(ev):
        if w <= 0:
            continue
        yw = np.interp(w, x, y)
        den = x ** 2 - w ** 2
        close = np.abs(den) < 1e-12 * max(1.0, w * w)
        integ = np.where(close, np.interp(w, x, dy) / (2 * w), (y - yw) / np.where(close, 1.0, den))
        P = np.trapezoid(integ, x) if hasattr(np, "trapezoid") else np.trapz(integ, x)
        P += yw * np.log((Wm - w) / (Wm + w)) / (2 * w)
        out[i] = -2 * w / np.pi * P
    return out


# ------------------------------------------------------------------ Kubo susceptibility of quadratic operators
def vertex_matrix(g, vertex):
    """Hamiltonian matrix M(k) on the grid of an operator O = nambu sum_k Psi^dag M(k) Psi (the convention of H):
    a QuadraticModel on the same lattice and basis (its H(k)), a callable k -> M(k), or an array of shape g.K."""
    if hasattr(vertex, "H"):
        return np.asarray(vertex.H(g.k), complex)
    if callable(vertex):
        return np.asarray(vertex(g.k), complex)
    return np.broadcast_to(np.asarray(vertex, complex), g.K.shape)


def _qp_vertex(g, vertex):
    """(eta M)~ = T^-1 eta M T of an operator given as vertex_matrix accepts."""
    return g.to_qp(np.einsum("ij,...jk->...ik", g.eta, vertex_matrix(g, vertex)))


_MIN_PARALLEL = 4e6          # (frequencies x poles) below which a pole sum stays in this process


def _omega_blocks(block, om, n_poles, n_cols, max_elements=2e7, workers=None):
    """Stack block(om[i:i + step]) over frequency blocks (rows), the blocks on parallel.pmap.  The blocks do not
    depend on the number of workers (at most 32 frequencies, at most max_elements denominators each), so the result is
    the same for any workers; small sums (frequencies x poles < _MIN_PARALLEL) stay serial."""
    step = max(1, min(int(max_elements // max(n_poles, 1)), 32))
    starts = list(range(0, len(om), step))
    nw = 1 if len(om) * n_poles < _MIN_PARALLEL else workers
    parts = parallel.pmap(lambda i: block(om[i:i + step]), starts, workers=nw)
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, n_cols), complex)


def _pole_sums(L, X, om, gamma, pref, workers=None):
    """pref sum_e X[e, c] / (L[e] - omega - i gamma) for every column c of X (n_poles, n_cols): (n_omega, n_cols).
    One denominator matrix per block of frequencies serves all the columns (all channels, all bubbles)."""
    X = np.asarray(X).reshape(len(L), -1)
    if L.size == 0:
        return np.zeros((len(om), X.shape[1]), complex)

    def block(w):
        return (1.0 / (L[None, :] - w[:, None] - 1j * gamma)) @ X
    return pref * _omega_blocks(block, om, L.size, X.shape[1], workers=workers)


def _pole_sum(L, X, om, gamma, pref):
    """pref sum_e X[e] / (L[e] - omega - i gamma), in chunks of omega."""
    return _pole_sums(L, np.asarray(X)[:, None], om, gamma, pref)[:, 0]


def susceptibility(g, omegas, T, A, B=None, gamma=0.02, vacuum=None, interaction=None):
    """
    Retarded Kubo susceptibility per cell, chi_AB(omega) = i int_0^inf dt e^{i omega t} <[A(t), B]> / N_cells, of two
    quadratic operators (vertex_matrix; B defaults to A): the response delta<A> = chi_AB F to delta H = -B F e^{-iwt}.
    From the Liouville equation with damping gamma,
        chi_AB = nambu int[dk] sum_qp (eta M_A)~_pq (eta M_B)~_qp (n_p - n_q) / (L_qp - omega - i gamma).
    Im chi_AA > 0 for omega > 0 (absorption).  Bogoliubov bosons with vacuum=True: the 'pair' channel is the
    two-quasiparticle continuum (two-magnon Raman / infrared absorption) present at T = 0; 'thermal' needs thermally
    excited quasiparticles.  Returns dict chi, the channels, 'weight': int_0^inf Im chi d omega / pi of every
    channel and 'moment1': int_0^inf omega Im chi d omega / pi (exact, from the poles at L_qp > 0).

    Final-state interactions (interaction = dict(channels=[Q_1, ...], kernel=Gamma, tda=True)): a separable
    interaction between the quasiparticle pairs created by the Hermitian quadratic operators Q_a,
        H_int = (1/N_cells) sum_ab Gamma_ab Q_a^+ Q_b^-        (Q^+ the pair-creation part of Q, Q^- = (Q^+)^dag),
    summed to all orders in the ladder (Bethe-Salpeter) approximation:
        chi = [(1 + X Gamma_aug)^-1 X]_AB,   X_ij(omega) the bare bubbles of the operators (A, B, Q_1, ...),
    Gamma_aug = Gamma on the channels and 0 on the probe (bethe_salpeter.SeparableLadder: G = -X, the same algebra).
    tda=True (default; Tamm-Dancoff) keeps in X only the resonant pair poles (pair channel, L_qp > 0), the ladder of
    Elliott and Thorpe (1969) and Canali and Girvin, PRB 45, 7127 (1992); tda=False uses the full bubbles (RPA with
    the anti-resonant terms).  The extra keys are 'chi_interacting' and 'chi_bare' (the bubble X_AB in the same
    approximation, i.e. the interacting result at Gamma = 0).  For the B1g Raman line of the square-lattice Neel AFM
    the channel and kernel of Chubukov and Frenkel, PRB 52, 9760 (1995), Eqs. (41)-(45), are square_afm_b1g_ladder.
    """
    om = np.atleast_1d(np.asarray(omegas, float))
    MA = _qp_vertex(g, A)
    MB = MA if B is None else _qp_vertex(g, B)
    f = occupation(g, T, vacuum)
    df = f[..., None, :] - f[..., :, None]                                   # n_p - n_q at [q, p]
    X = np.swapaxes(MA, -1, -2) * MB * df                                    # (eta M_A)~_pq (eta M_B)~_qp (n_p - n_q)
    pref = g.nambu * g.meas * g.cell_area
    ch = {k: v for k, v in _channels(g).items() if k != "drude"}
    Lf, Xf = g.Lqp.reshape(-1), X.reshape(-1)
    keep = (np.abs(Xf) > 0) & g.offmask.reshape(-1)
    Lf, Xf = Lf[keep], Xf[keep]
    masks = {k: m.reshape(-1)[keep] for k, m in ch.items()}

    # the total and every channel from one denominator matrix (columns: X, X on each channel's poles)
    cols = _pole_sums(Lf, np.stack([Xf] + [np.where(m, Xf, 0) for m in masks.values()], axis=1), om, gamma, pref)
    out = dict(omega=om, chi=cols[:, 0])
    pos = Lf > 0
    out["weight"] = {"total": pref * float(np.real(np.sum(Xf[pos])))}
    out["moment1"] = {"total": pref * float(np.real(np.sum(Xf[pos] * Lf[pos])))}
    for c, (k, m) in enumerate(masks.items(), 1):
        out[k] = cols[:, c]
        out["weight"][k] = pref * float(np.real(np.sum(Xf[pos & m])))
        out["moment1"][k] = pref * float(np.real(np.sum((Xf * Lf)[pos & m])))
    if interaction is not None:
        out.update(_ladder(g, om, MA, MB, df, gamma, pref, interaction))
    return out


def _ladder(g, om, MA, MB, df, gamma, pref, interaction):
    """Ladder sum of susceptibility (module text of susceptibility): bare bubbles of (A, B, Q_1, ...) on the kept
    poles, then [(1 + X Gamma_aug)^-1 X]_AB at every frequency."""
    chans = [_qp_vertex(g, Q) for Q in interaction["channels"]]
    Gam = np.atleast_2d(np.asarray(interaction["kernel"], complex))
    nc = len(chans)
    if Gam.shape != (nc, nc):
        raise ValueError(f"interaction: kernel must be {nc} x {nc} (one row per channel)")
    if interaction.get("tda", True):
        if g.herm:
            raise ValueError("interaction with tda=True: Tamm-Dancoff pairs need Bogoliubov quasiparticles "
                             "(a pair channel); use tda=False")
        sel = _channels(g)["pair"] & (g.Lqp > 0)
    else:
        sel = g.offmask
    sel = sel.reshape(-1)
    ops = [MA, MB] + chans
    n = len(ops)
    Lf = g.Lqp.reshape(-1)[sel]
    dff = df.reshape(-1)[sel]
    flat = [O.reshape(-1)[sel] for O in ops]                                 # O~_qp at the kept [q, p]
    flatT = [np.swapaxes(O, -1, -2).reshape(-1)[sel] for O in ops]           # O~_pq
    num = np.stack([flatT[i] * flat[j] * dff for i in range(n) for j in range(n)], axis=1)
    X = _pole_sums(Lf, num, om, gamma, pref).reshape(len(om), n, n)
    G = np.zeros((n, n), complex)
    G[2:, 2:] = Gam
    full = np.linalg.solve(np.eye(n)[None] + X @ G[None], X)
    return dict(chi_interacting=full[:, 0, 1], chi_bare=X[:, 0, 1])


def square_afm_b1g_ladder(vertex, S, J=1.0, kappa=0.0):
    """Final-state interaction of the B1g two-magnon Raman line of the square-lattice Neel AFM (J S_i.S_j, easy-axis
    anisotropy kappa (S^z)^2 with K = -kappa, LSWT A = 4JS + 2 kappa S, Omega_k = sqrt(A^2 - (4JS gamma_k)^2)), for
    susceptibility(..., interaction=...).  The interaction of Chubukov and Frenkel, PRB 52, 9760 (1995), Eq. (41),
    and Canali and Girvin, PRB 45, 7127 (1992), projected on B1g,
        H_int = -(8J/N) sum'_k sum'_l g~_k g~_l alpha^dag_k beta^dag_-k beta_-l alpha_l,  g~ = (cos k_x - cos k_y)/2,
    is H_int = (1/N_cells) Gamma Q^+ Q^- with Gamma = -4J (two sites per magnetic cell) and Q the Hermitian operator
    whose pair amplitude in the Bogoliubov basis is g~_k: the Fleury-Loudon B1g operator `vertex` (pair amplitude
    4S g~_k A/Omega_k, tutorial 50) times Omega_k/(4 S A).  Written in the site basis, so it does not depend on the
    phases of the eigenvectors.  Exact for kappa = 0 (the case of the references); kappa only opens the gap."""
    A0 = 4 * J * S + 2 * kappa * S

    def channel(k):
        k = np.asarray(k, float)
        gk = 0.5 * (np.cos(k[..., 0]) + np.cos(k[..., 1]))
        Om = np.sqrt(np.clip(A0 ** 2 - (4 * J * S * gk) ** 2, 0.0, None))
        M = np.asarray(vertex.H(k), complex) if hasattr(vertex, "H") else np.asarray(vertex(k), complex)
        return M * (Om / (4 * S * A0))[..., None, None]

    return dict(channels=[channel], kernel=np.array([[-4.0 * J]]), tda=True)


# ------------------------------------------------------------------ one-magnon magnetic susceptibility (AFMR)
def magnetic_susceptibility(model, omegas, gamma=0.01, q=(0.0, 0.0)):
    """chi^{ab}(q, omega) per spin (n_omega, 3, 3), Cartesian a, b, from the linear-spin-wave modes of a spin model in
    the BdG basis (module text).  Returns (chi, modes) with modes = experiments.neutron.Modes at q."""
    from ..experiments.neutron import lswt_modes
    md = lswt_modes(model, np.atleast_2d(np.asarray(q, float)), T=0.0)
    om = np.atleast_1d(np.asarray(omegas, float))
    L, A = md.energies[0], md.spectral[0]                                   # (2n,), (2n, 3, 3)
    den = 1.0 / (L[None, :] - om[:, None] - 1j * gamma)
    return np.einsum("wm,mab->wab", den, A), md


def magnetic_absorption(model, omegas, h, gamma=0.01, q=(0.0, 0.0)):
    """Absorbed power per spin of the field h(t) = h e^{-i omega t} + c.c. (h a complex 3-vector, Zeeman -h.S):
    P = 2 omega Im(h* . chi . h)."""
    chi, _ = magnetic_susceptibility(model, omegas, gamma, q)
    h = np.asarray(h, complex)
    om = np.atleast_1d(np.asarray(omegas, float))
    return 2 * om * np.imag(np.einsum("a,wab,b->w", np.conj(h), chi, h))


def resonance_weights(model, q=(0.0, 0.0), h=None, tol=1e-9):
    """Poles L_mu > 0 at q and their weights h* . A_mu . h (h: complex 3-vector; None: the 3x3 matrices)."""
    from ..experiments.neutron import lswt_modes
    md = lswt_modes(model, np.atleast_2d(np.asarray(q, float)), T=0.0)
    L, A = md.energies[0], md.spectral[0]
    pos = L > tol
    if h is None:
        return L[pos], A[pos]
    h = np.asarray(h, complex)
    return L[pos], np.real(np.einsum("a,mab,b->m", np.conj(h), A[pos], h))


# ------------------------------------------------------------------ second order at 2 omega and 0
_FORM = {"electric": "electric", "zeeman": "zeeman", "force": "luttinger"}
_OBS = {"electric": "charge", "zeeman": "spin", "force": "heat"}


def _resolvent_rates(g, X, w, G):
    """R(w) X: X~_qp / (i L_qp - i w + Gamma_qp), Gamma = rates(g, tau) (constant or mode-resolved tau)."""
    return g.from_qp(g.to_qp(X) / (1j * g.Lqp - 1j * w + G))


def _resolvent(g, X, w, tau):
    return _resolvent_rates(g, X, w, 1.0 / tau)


def _ccurrent(g, X, a, observable):
    """Complex nambu int[dk] Tr[j_a X]."""
    O = g.charge(observable)
    j = 0.5 * (O @ g.V[a] + g.V[a] @ O)
    return complex(np.sum(np.trace(j @ X, axis1=-2, axis2=-1))) * g.meas * g.nambu


def sodemann_fu_factors(omega, tau):
    """Frequency factors of the semiclassical second-order response for E(t) = E e^{-iwt} + c.c.:
    (Drude at 2w, BCD at 2w, Drude rectified, BCD rectified) = (1/[(1 - iwt)(1 - 2iwt)], 1/(1 - iwt),
    Re[1/(1 - iwt)], Re[1/(1 - iwt)]) (the rectified ones for a real symmetric tensor and linear polarization)."""
    a = 1.0 / (1 - 1j * omega * tau)
    return a / (1 - 2j * omega * tau), a, np.real(a), np.real(a)


_SERIES = (("tau2", 2), ("tau1_off", 1), ("tau1_diag", 1), ("tau0_diag", 0), ("tau0_oo", 0), ("tau0_corr", 0))


def _series_factor(piece, w1, w2, tau):
    W = w1 + w2
    a1, aW = 1 - 1j * w1 * tau, 1 - 1j * W * tau
    return {"tau2": 1 / (a1 * aW), "tau1_off": 1 / a1, "tau1_diag": 1 / aW,
            "tau0_diag": a1 / aW, "tau0_oo": 1.0, "tau0_corr": aW / a1}[piece]


def _engine_field(E, T, drive):
    """Engine field e of kinetic.QKTGrid.DT for the physical amplitude E (module text): E (electric), grad B
    (zeeman), -grad T / T (force, the Luttinger potential psi with grad psi = grad T / T)."""
    E = np.asarray(E, complex)
    return -E / T if drive == "force" else E


def second_order_ac(g, omega, T, tau, E=(1.0, 0.0), observable=None, method="exact", drive="electric", gamma=None):
    """
    Second-order currents (module text) for the drive F(t) = F e^{-i omega t} + c.c.: returns dict J2w (2,) complex:
    J(2 omega);  J0 (2,) real: the rectified current;  per cell, in the units of the currents of responses.
      drive 'electric' : F = E (uniform electric field), observable default 'charge';
            'zeeman'   : F = grad B (field gradient), default 'spin';
            'force'    : F = grad T through the Luttinger potential (the mechanical thermal drive; a uniform AC
                         temperature gradient T(r, t) is not a uniform state, so the AC thermal drive is psi(t)),
                         default 'heat'.  The state's own current only: the force's static tau^0 current
                         (responses.second_order(..., transport=True)) is not added.
    tau: a number, an array tau_n(k) of the shape of g.L, a callable tau(k, E) or a Lifetimes on the same grid
    (lifetimes.tau_grid); every order relaxes with Gamma_nm = (1/tau_n + 1/tau_m)/2 (relaxation 'same' of the DC
    engines; gamma: another rate for the interband coherences, as linear_ac).  method 'exact' (Liouville equation at
    finite omega and tau) or 'series' (constant tau only: the DC pieces with their frequency factors, valid below
    the interband gap).  omega -> 0: J2w = J0/2 = the DC current of kinetic.QKTGrid.nonlinear_exact (constant tau)
    and, for large tau, of responses.second_order(..., tau=tau_n(k))['tau']['total'] (the same series).
    """
    if drive not in _FORM:
        raise ValueError("drive must be 'electric', 'zeeman' or 'force'")
    observable = _OBS[drive] if observable is None else observable
    form = _FORM[drive]
    e = _engine_field(E, T, drive)
    ec = np.conj(e)
    conv = g.cell_area * _sign(observable)
    D = lambda X, v: g.DT(X, v, form)
    if method == "exact":
        G = rates(g, tau, gamma)
        N0 = g.N0(T)
        N1p = _resolvent_rates(g, D(N0, e), omega, G)
        N1m = _resolvent_rates(g, D(N0, ec), -omega, G)
        N2w = _resolvent_rates(g, D(N1p, e), 2 * omega, G)
        N20 = _resolvent_rates(g, D(N1p, ec) + D(N1m, e), 0.0, G)
        J2w = np.array([_ccurrent(g, N2w, c, observable) for c in (0, 1)])
        J0 = np.array([_ccurrent(g, N20, c, observable) for c in (0, 1)])
        return dict(J2w=conv * J2w, J0=conv * np.real(J0))
    if method != "series":
        raise ValueError("method: 'exact' or 'series'")
    if np.ndim(tau) != 0 or gamma is not None:
        raise ValueError("method 'series': constant tau and no separate gamma (use method 'exact')")
    ex = np.eye(2)
    P = {}
    for a, b in itertools.product((0, 1), repeat=2):
        s = g.second_order(T, ex[a], ex[b], form=form, relaxation="same")
        parts = dict(s["parts"], tau2=s["tau2"])
        P[a, b] = {k: np.array([g.current(parts[k], c, observable) for c in (0, 1)]) for k, _ in _SERIES}

    def contract(E1, E2, w1, w2):
        J = np.zeros(2, complex)
        for a, b in itertools.product((0, 1), repeat=2):
            for k, n in _SERIES:
                J += E1[a] * E2[b] * tau ** n * _series_factor(k, w1, w2, tau) * P[a, b][k]
        return conv * J

    J2w = contract(e, e, omega, omega)
    J0 = contract(e, ec, omega, -omega) + contract(ec, e, -omega, omega)
    return dict(J2w=J2w, J0=np.real(J0))


def second_order_ac_tensor(g, omega, T, tau, observable=None, method="exact", drive="electric", gamma=None):
    """Second-order coefficients at 2 omega and 0, arrays [c, a, b] symmetric in (a, b), from F = e_x, e_y and
    (e_x + e_y), in the convention of responses.second_order for the drive:
      electric, zeeman : J_c(2w) = chi^{2w}_cab F_a F_b,   J_c(0) = chi^{0}_cab (F_a F*_b + F*_a F_b);
      force            : J_c(2w) = -kappa^{2w}_cab d_aT d_bT,   J_c(0) = -kappa^{0}_cab (d_aT d_bT* + c.c.),
    so that both reduce to sum_n tau^n coefficient^(n) as omega -> 0."""
    dirs = {"x": (1.0, 0.0), "y": (0.0, 1.0), "s": (1.0, 1.0)}
    R = {k: second_order_ac(g, omega, T, tau, v, observable, method, drive, gamma) for k, v in dirs.items()}
    sgn = -1.0 if drive == "force" else 1.0
    out = {}
    for key, fac in (("J2w", 1.0), ("J0", 0.5)):
        t = np.zeros((2, 2, 2), complex)
        for c in (0, 1):
            xx, yy = fac * R["x"][key][c], fac * R["y"][key][c]
            xy = 0.5 * (fac * R["s"][key][c] - xx - yy)
            t[c] = [[xx, xy], [xy, yy]]
        out["2w" if key == "J2w" else "0"] = sgn * t
    return out
