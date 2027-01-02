"""
Keldysh Green's functions of Bogoliubov bosons (magnons): spectral functions, self-energies, on-shell rates and the
linear thermal Hall and spin Nernst coefficients with broadening; the bosonic counterpart of engines.keldysh
(fermions: Kubo-Bastin, Smrcka-Streda, photocurrents) and an independent check of the kinetic results of
engines.responses.linear and kinetic.linear_MM.

GREEN'S FUNCTIONS OF BOGOLIUBOV BOSONS
--------------------------------------
H = nambu sum_k Psi_k^dag H_k Psi_k with [Psi_i, Psi_j^dag] = eta_ij (metric eta = diag(+-1): a particle component
a_k, a hole component b^dag_-k), K = eta H = T diag(L) T^-1 with the para-unitary T^dag eta T = S = diag(s_n),
s_n = +-1 = sign(L_n) (J. H. P. Colpa, Physica A 93, 327 (1978)).  The retarded function
G^R(t) = -i theta(t) <[Psi_k(t), Psi_k^dag]> obeys (i d_t - K) G^R = eta delta(t), so (hbar = 1)

    G^R(w) = (w eta - H_k - Sigma^R(w))^-1,       clean:  G^R = T diag(s_n / (w - L_n + i0)) T^dag.

For eta = 1 it is the usual (w - H)^-1; the poles are the signed Colpa energies L_n (a hole column L < 0 is the
physical mode of energy -L at -k).  The weights s_n make G^R - G^A = -2 pi i T diag(s_n delta(w - L_n)) T^dag: the
spectral weight of a hole pole is negative in the H basis, positive after eta, so the spectral function is

    A(k, w) = -2 Im tr[eta G^R(k, w)]  =  sum_n 2 Gamma / ((w - L_n)^2 + Gamma^2)    (constant Gamma),

sum rule int dw A / 2 pi = d (every pole, particle or hole, weight one).  With an ohmic (Gilbert) bath the peaks stay
positive but A changes sign at w = 0, as a bosonic spectral function does (a ferromagnetic mode:
A = 2 alpha w / ((w - w0)^2 + alpha^2 w^2)).  Three self-energies Sigma^R(w) (H basis,
k independent, G^R = (w eta - H - Sigma)^-1):

  * wide-band bath, ConstantGamma:  Sigma^R = -i Gamma eta.  Each component decays at Gamma: i d_t a = eps a - i Gamma a
    and i d_t b^dag = -eps b^dag - i Gamma b^dag, i.e. w -> w + i Gamma in (w eta - H).
  * Gilbert damping, Gilbert:  Sigma^R = -i alpha w 1 (identity, not eta).  It is the linearized LLG equation
    i d_t psi = K psi + alpha eta d_t psi of engines.lifetimes (T. L. Gilbert, IEEE Trans. Magn. 40, 3443 (2004)):
    lambda (eta + i alpha) t = H t.  The hole component sees -alpha w > 0 at its pole w < 0: the ohmic bath of both
    components, Im Sigma^R odd in w, so that Sigma^K = (Sigma^R - Sigma^A) coth(w / 2T) is regular at w = 0.  In the
    para-unitary basis T^dag T != 1 for a Bogoliubov mode: the damping is exchange enhanced, Gamma = alpha E t^dag t
    (A. Kamra, R. E. Troncoso, W. Belzig and A. Brataas, PRB 98, 184402 (2018)).
  * point impurities in Born approximation, BornSelfEnergy (impurity.ImpurityChannel, on-site profiles U):
    Sigma^R(w) = sum_s n_s V0_s^2 U_s [int[dk] G0^R(k, w)] U_s^dag, with the band poles broadened by the
    Gaussian of lifetimes.grid_states.  kind 'onshell' keeps the anti-Hermitian part only,
        Sigma^R(w) = -i pi sum_s n_s V0_s^2 U_s [int[dk] T diag(s_m delta(w - L_m)) T^dag] U_s^dag
    (the Born-Markov rates of the kinetic theory, the Gaussian cut as there); kind 'analytic' adds the principal part
    (level shift) by Kramers-Kronig, -i pi delta -> -i sqrt(pi / 2) w(x / sqrt(2) width) / width with the Faddeeva
    function w, so that G^R is analytic in the upper half plane.  The Bastin formula needs the analytic one: with the
    on-shell Sigma its Fermi-sea terms are wrong (tutorial 75: kappa_xy of the wrong sign), as for fermions, where the
    on-shell Sigma enters only the Fermi-surface term (engines.keldysh).

ON-SHELL RATES
--------------
In the para-unitary basis T^dag (w eta - H - Sigma) T = S (w - L) - T^dag Sigma T, so to first order in Sigma the
pole near L_n is w = L_n + s_n (T^dag Sigma(L_n) T)_nn: the amplitude decays at
Gamma_n = -Im[s_n t_n^dag Sigma^R(L_n) t_n] and the occupation at 1/tau_n = 2 Gamma_n (onshell_rates).
Gilbert: 1/tau = 2 alpha E t^dag t; Born: 2 pi sum n V0^2 sum_m |t_n^dag U t_m|^2
delta(L_n - L_m) (s_n s_m = 1 on the shell), the golden rule of lifetimes.Lifetimes (tested to rounding).

LINEAR RESPONSE: KUBO-BASTIN FOR BOGOLIUBOV BOSONS
--------------------------------------------------
Bilinear observables Psi^dag X Psi turn the Kubo formula into traces of G's in the H basis; with G_H = G_K eta,
G_K = (w - K - eta Sigma)^-1, a trace Tr[a G_H b G_H] = Tr[(eta a) G_K (eta b) G_K]: the vertices of the K basis are
the ones of the kinetic engine, V_a = eta d_a H (velocity) and J_a = {Q, V_a}/2 (spin current, Q = eta S^z), and in the
para-unitary basis (V~ = T^-1 V T, G_K = T diag(g_n) T^-1) the formulas are the fermionic ones of engines.keldysh with
E_n -> L_n, v -> V~ (non-Hermitian; M_nm = V~^x_nm V~^y_mn).  Kubo-Bastin (A. Bastin et al., J. Phys. Chem. Solids
32, 1811 (1971); A. Crepieux and P. Bruno, PRB 64, 014416 (2001), Eq. (5)), T = 0 with a "Fermi level" mu:

    sigma_ij(mu) = i int[dk] int_{-inf}^{mu} de Tr[a_i G^R' b_j D - a_i D b_j G^A'],   D = (i / 2 pi)(G^R - G^A),

the energy-resolved Hall coefficient, sigma(mu) = (sigma_xy - sigma_yx) / 2.  Constant Gamma: the closed energy
integrals J(a, b; mu) of engines.keldysh (hall_spectrum).  Gamma -> 0: sigma(mu) = sum_n theta(mu - L_n) B_n,
B_n = -q_n Omega_n (Omega_n the para-unitary Berry curvature of kinetic.band_curvature, q_n = 1 for heat).

THERMAL TRANSPORT: SMRCKA-STREDA WITH THE BOSE FUNCTION
-------------------------------------------------------
For an energy-conserving self-energy every energy shell responds independently, and the transport coefficients,
magnetization (Streda) currents included, are moments of the T = 0 coefficient (L. Smrcka and P. Streda, J. Phys. C
10, 2153 (1977); the thermal Hall form for magnons with the energy magnetization of T. Qin, Q. Niu and J. Shi,
PRL 107, 236601 (2011)):

    L_p = (nambu / T) int dmu mu^p (-dn/dmu) [sigma_p(mu) - sigma_p(0)],      n = 1 / (e^{mu/T} - 1) for every real mu,

p = 2: kappa_xy (heat; j^E = -kappa grad T), p = 1: the spin Nernst coefficient (j^s = -alpha grad T; sigma_1 with the
spin-current vertex J).  The subtraction of sigma(0) is the vacuum: a Bogoliubov spectrum is filled up to the gap at
w = 0 (all hole poles), and the occupation of the kinetic theory is the vacuum-subtracted sign(L) n(|L|), i.e.
    sign(e) n(|e|) = int dmu (-dn/dmu) [theta(mu - e) - theta(-e)].
Without it the filled hole sea would add -(2 pi^2 T / 3) sum_holes Omega to kappa_xy, a T-linear "quantized"
term that bosons do not have.  Integrating by parts, L_p = (nambu / T) int de Phi_p(e) s(e), s = d sigma / d mu,
    Phi_2(e) = sign(e) T^2 c2(n(|e|)),      Phi_1(e) = T c1(n(|e|)),
c1, c2 of R. Matsumoto and S. Murakami, PRL 106, 197202 (2011) (kinetic._c1, _c2), from
c_p(n(E)) = int_E^inf dx (x/T)^p (-dn/dx) for E > 0 (substitute t = n(x): c_p(rho) = int_0^rho ln^p(1 + 1/t) dt).
With Gamma -> 0, s(e) = sum_n delta(e - L_n) B_n and L_2 =
-T sum_n sign(L_n) c2(n(|L_n|)) Omega_n nambu: the Matsumoto-Murakami kappa_xy (kinetic.linear_MM) band by band, holes
included.  Two routes, tested against each other:
  * constant Gamma (transport_hall): sigma(mu) in closed form on a Gauss-Legendre grid in mu (panels of width
    Gamma over the bands), weight mu^p (-n'), regular at mu = 0 after the subtraction;
  * any Sigma(e) (transport_hall_sigma): the Bastin density s(e) with G' = -G (eta - Sigma') G on an energy grid,
    weight Phi_p.  The Smrcka-Streda relation assumes an energy-conserving self-energy (wide-band bath, elastic Born
    disorder); with Gilbert damping, an inelastic bath, it is used in the same quasi-elastic form (Sigma at the energy
    of the carried quantum), as the kinetic theory with its rates 2 alpha E.  The bare bubble: no vertex corrections.

QUASIPARTICLE PROJECTION (what the kinetic theory keeps, and what it does not)
------------------------------------------------------------------------------
In the para-unitary basis a self-energy is a matrix T^dag Sigma T.  Its diagonal holds the rates and level shifts of
the modes (the relaxation Gamma_n of the kinetic equation); its off-diagonal part mixes the modes.  A wide-band bath
-i Gamma eta is diagonal (T^dag eta T = S).  Gilbert damping (-i alpha w 1) and site impurities are not, for
Bogoliubov modes: T^dag T != 1 couples the alpha column to the beta (hole) column of the same k (the exchange
enhancement cosh 2 theta of Kamra et al. on the diagonal, sinh 2 theta off it).  hall_density(..., projection=
'quasiparticle') keeps the diagonal only; with it the Keldysh kappa_xy tends to the kinetic one as Sigma -> 0 (tutorial
75).  With the full Sigma the bare bubble gains a term that does not vanish with the damping strength (a likely
reading, not proven: the mixing gives the left and right eigenvectors of a damped mode an O(alpha) difference,
which an intraband, Drude-like ~ 1/alpha factor lifts to O(1)); it has no counterpart in the kinetic theory.
Whether it survives needs the vertex corrections that come with the same Sigma (the ladder of the impurity lines,
the bath vertex of the Gilbert term), not implemented here: until then the full-Sigma number of a Bogoliubov
magnet is not a prediction.

Units: hbar = k_B = 1; coefficients per unit area (as kinetic.linear_MM; times the cell area: responses.linear).
Spin: the spin charge of the package (counted in units of -hbar z): alpha = -(raw Q-current coefficient), the
convention of responses.linear(..., 'spin').  Parallel: k chunks on parallel.pmap, summed in a fixed order (the result
does not depend on the number of workers).
"""
import numpy as np

from .. import parallel
from . import keldysh as KE
from .kinetic import _c1, _c2
from .statistics import bose
from scipy.special import wofz

TWO_PI = 2 * np.pi
SPIN_SIGN = -1.0          # spin counted in units of -hbar z (responses._sign('spin'))


# ====================================================================== grid data
class BosonBands:
    """Flat k-point data of a kinetic.QKTGrid: weights w_k (= g.meas), signed energies L (nk, d), normalized
    para-unitary columns T (t^dag eta t = s_n), T^-1 = S T^dag eta, H = eta K, the K-basis velocity V_a = eta d_a H
    and spin charge Q = eta S^z (None without spin), eta (d, d) and nambu."""

    def __init__(self, g):
        d = g.d
        self.g, self.d = g, d
        self.nk = int(np.prod(g.L.shape[:-1]))
        self.L = np.asarray(g.L, float).reshape(self.nk, d)
        eta = np.asarray(g.eta, float)
        self.eta = np.diag(eta) if eta.ndim == 1 else eta
        ed = np.diag(self.eta)
        Tm = np.asarray(g.T, complex).reshape(self.nk, d, d)
        s = np.real(np.einsum("pin,i,pin->pn", np.conj(Tm), ed, Tm))
        self.T = Tm / np.sqrt(np.abs(s))[:, None, :]
        self.s = np.sign(s)
        self.Ti = self.s[:, :, None] * np.conj(np.swapaxes(self.T, -1, -2)) * ed[None, None, :]
        self.K = np.asarray(g.K, complex).reshape(self.nk, d, d)
        self.H = np.einsum("ij,kjl->kil", self.eta, self.K)
        self.V = [np.asarray(g.V[a], complex).reshape(self.nk, d, d) for a in (0, 1)]
        self.Q = np.asarray(g._Q, complex) if g.has_spin else None
        self.w = np.full(self.nk, float(g.meas))
        self.nambu = float(g.nambu)
        self.cell_area = float(g.cell_area)

    def bounds(self, chunk):
        return [(a, min(a + chunk, self.nk)) for a in range(0, self.nk, chunk)]

    def vertices(self, b, observable):
        """K-basis (current, drive) vertices [(A_x, V_y), (A_y, V_x)] on the k points b: A = V (heat) or
        J = {Q, V}/2 (spin)."""
        V = [x[b[0]:b[1]] for x in self.V]
        if observable == "heat":
            A = V
        elif observable == "spin":
            if self.Q is None:
                raise ValueError("observable 'spin': the model has no spin charge")
            A = [0.5 * (self.Q @ x + x @ self.Q) for x in V]
        else:
            raise ValueError("observable: 'heat' or 'spin'")
        return A, V

    def qp(self, b, X):
        """T^-1 X T on the k points b."""
        return self.Ti[b[0]:b[1]] @ X @ self.T[b[0]:b[1]]


def _hall_M(bb, b, observable):
    """(M_xy - M_yx) / 2 with M^{ij}_nm = A~^i_nm V~^j_mn in the para-unitary basis (nk, d, d)."""
    A, V = bb.vertices(b, observable)
    At = [bb.qp(b, x) for x in A]
    Vt = [bb.qp(b, x) for x in V]
    T = lambda X: np.swapaxes(X, -1, -2)                                  # noqa: E731
    return 0.5 * (At[0] * T(Vt[1]) - At[1] * T(Vt[0]))


def _band_B(L, M):
    """Clean limit: B_n = sum_{m != n} 2 Im M_nm / L_nm^2, so that sigma(mu) -> sum_n theta(mu - L_n) B_n
    (B_n = -q_n Omega_n; engines.keldysh._intrinsic_chunk)."""
    dE = L[:, :, None] - L[:, None, :]
    off = np.abs(dE) > 1e-10
    inv2 = np.where(off, 1.0 / np.where(off, dE, 1.0) ** 2, 0.0)
    return np.sum(2 * M.imag * inv2, -1)


# ====================================================================== occupation weights
def weight(mu, T, p):
    """mu^p (-dn/dmu), n the Bose function (p = 2 heat, p = 1 spin); -dn/dmu = 1 / (4 T sinh^2(mu / 2T))."""
    mu = np.asarray(mu, float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return mu ** p / (4 * T * np.sinh(0.5 * mu / T) ** 2)


def phi(e, T, p):
    """Phi_p(e) = int dmu mu^p (-n') [theta(mu - e) - theta(-e)]:
    sign(e) T^2 c2(n(|e|)) (p = 2), T c1(n(|e|)) (p = 1)."""
    e = np.asarray(e, float)
    r = bose(np.abs(e), T)
    if p == 2:
        return np.sign(e) * T ** 2 * _c2(r)
    if p == 1:
        return T * _c1(r)
    raise ValueError("p: 1 (spin) or 2 (heat)")


def _panels(lo, hi, h, order):
    """Composite Gauss-Legendre nodes and weights on [lo, hi], panels of width <= h."""
    if hi <= lo:
        return np.zeros(0), np.zeros(0)
    n = max(1, int(np.ceil((hi - lo) / h)))
    x, wx = np.polynomial.legendre.leggauss(int(order))
    ed = np.linspace(lo, hi, n + 1)
    a, b = ed[:-1, None], ed[1:, None]
    return (0.5 * (b - a) * (x + 1) + a).ravel(), (0.5 * (b - a) * wx[None, :]).ravel()


def energy_nodes(band_max, T, width, order=6, tail=60.0, outer=None):
    """Nodes and weights of the mu (or energy) integrals: panels of width `width` on |mu| <= band_max + 12 width,
    coarser panels (outer, default min(T, band_max) / 4) out to M = tail * T (the weights decay as e^{-|mu|/T}; beyond
    the bands sigma(mu) - sigma(0) tends to -sigma(0), not to zero), with a panel edge at 0."""
    M = tail * T
    inner = min(band_max + 12 * width, M)
    outer = outer if outer is not None else max(width, 0.25 * min(T, band_max))
    xs, ws = [], []
    for lo, hi, h in ((0.0, inner, width), (inner, M, outer)):
        x, w = _panels(lo, hi, h, order)
        xs += [x, -x]
        ws += [w, w]
    x, w = np.concatenate(xs), np.concatenate(ws)
    o = np.argsort(x)
    return x[o], w[o]


# ====================================================================== constant Gamma: closed energy integrals
def _bastin_hall_mu(M, L, mus, gam):
    """sigma(mu) of the chunk for every mu (vectorized): -(1/2pi) sum M_nm [-J(R_m,R_n) + J(R_m,A_n) + J(A_n,R_m)
    - J(A_n,A_m)] (engines.keldysh._bastin_chunk), M with the weights folded in.  For real mu,
    J(a*, b*) = J(a, b)*, so J(A_n, A_m) = J(R_n, R_m)* and J(A_n, R_m) = J(R_n, A_m)*: with Z[n, m] = J(R_m, A_n) -
    J(R_m, R_n) the bracket is Z + conj(Z^T) (two J's instead of four)."""
    zR, zA = L - 1j * gam, L + 1j * gam
    mu = np.asarray(mus, float)[:, None, None, None]
    J = KE.energy_integral
    Z = J(zR[None, :, None, :], zA[None, :, :, None], mu) - J(zR[None, :, None, :], zR[None, :, :, None], mu)
    bb = Z + np.conj(np.swapaxes(Z, -1, -2))
    return -np.einsum("knm,uknm->u", M, bb) / TWO_PI


def hall_spectrum(g, mu, gamma, observable="heat", workers=None, chunk=256, block=32):
    """
    Energy-resolved (T = 0) Hall coefficient sigma(mu) of Bogoliubov bosons with constant broadening Gamma
    (Sigma^R = -i Gamma eta), closed energy integrals.  g: kinetic.QKTGrid; mu: array; gamma: a number.
    Returns {'mu', 'gamma', 'bastin' (nmu,), 'clean' (nmu,): sum_n theta(mu - L_n) B_n, 'imag': largest |Im| (a check)}.
    Per unit area, times nambu.
    """
    bb = BosonBands(g)
    mus = np.atleast_1d(np.asarray(mu, float))
    gam = float(gamma)
    if gam <= 0:
        raise ValueError("hall_spectrum: Gamma > 0")

    def run(b):
        M = _hall_M(bb, b, observable) * bb.w[b[0]:b[1], None, None]
        L = bb.L[b[0]:b[1]]
        out = np.concatenate([_bastin_hall_mu(M, L, mus[i:i + block], gam) for i in range(0, len(mus), block)])
        B = _band_B(L, M)
        clean = np.array([np.sum(B * (L < m)) for m in mus])
        return out, clean

    parts = parallel.pmap(run, bb.bounds(chunk), workers=workers, chunksize=1)
    bast = sum(p[0] for p in parts) * bb.nambu
    clean = sum(p[1] for p in parts) * bb.nambu
    return {"mu": mus, "gamma": gam, "bastin": bast.real, "clean": clean, "imag": float(np.max(np.abs(bast.imag)))}


def clean_transport(g, T, observable="heat"):
    """Gamma -> 0 of transport_hall: (nambu / T) sum_k w sum_n B_n Phi_p(L_n), sign convention of the package
    (spin: SPIN_SIGN).  Equals the Matsumoto-Murakami band formula (kinetic.linear_MM) on the same grid."""
    bb = BosonBands(g)
    p = 2 if observable == "heat" else 1
    tot = 0.0
    for b in bb.bounds(4096):
        M = _hall_M(bb, b, observable) * bb.w[b[0]:b[1], None, None]
        L = bb.L[b[0]:b[1]]
        tot += float(np.sum(_band_B(L, M) * phi(L, T, p)))
    val = bb.nambu * tot / T
    return SPIN_SIGN * val if observable == "spin" else val


def transport_hall(g, T, gamma, observable="heat", width=None, order=6, workers=None, chunk=256, block=32):
    """
    Transport thermal Hall (observable 'heat': kappa_xy) or spin Nernst ('spin': alpha_xy) coefficient of Bogoliubov
    bosons with a wide-band bath Gamma (module text):  (nambu / T) int dmu mu^p (-n') [sigma(mu) - sigma(0)], the
    magnetization currents included.  Per unit area; spin in the package convention (SPIN_SIGN).
    gamma: a number or a list; width: panel width of the mu grid (default Gamma, at most T / 4); order: nodes per
    panel.  Returns {'gamma', 'T', 'value' (ngam,), 'clean' (the Gamma -> 0 limit, clean_transport), 'nodes' (ngam,),
    'imag'}.
    """
    bb = BosonBands(g)
    gams = np.atleast_1d(np.asarray(gamma, float))
    p = 2 if observable == "heat" else 1
    Lmax = float(np.max(np.abs(bb.L)))
    grids = []
    for gam in gams:
        h = width if width is not None else min(gam, 0.25 * T)
        x, wx = energy_nodes(Lmax, T, h, order)
        grids.append((np.concatenate([[0.0], x]), wx))

    def run(b):
        M = _hall_M(bb, b, observable) * bb.w[b[0]:b[1], None, None]
        L = bb.L[b[0]:b[1]]
        res = []
        for gam, (x, wx) in zip(gams, grids):
            s = np.concatenate([_bastin_hall_mu(M, L, x[i:i + block], gam) for i in range(0, len(x), block)])
            res.append(np.sum(wx * weight(x[1:], T, p) * (s[1:] - s[0])))
        return np.array(res)

    parts = parallel.pmap(run, bb.bounds(chunk), workers=workers, chunksize=1)
    val = sum(parts) * bb.nambu / T
    sgn = SPIN_SIGN if observable == "spin" else 1.0
    return {"gamma": gams, "T": float(T), "value": sgn * val.real, "imag": float(np.max(np.abs(val.imag))),
            "clean": clean_transport(g, T, observable), "nodes": np.array([len(x[1]) for x in grids])}


# ====================================================================== self-energies
class ConstantGamma:
    """Wide-band bath: Sigma^R = -i Gamma eta (module text)."""

    def __init__(self, gamma, eta):
        self.gamma, self.eta = float(gamma), np.asarray(eta, float)

    def __call__(self, e):
        e = np.atleast_1d(np.asarray(e, float))
        return np.broadcast_to(-1j * self.gamma * self.eta, (len(e),) + self.eta.shape).astype(complex)

    def derivative(self, e):
        e = np.atleast_1d(np.asarray(e, float))
        return np.zeros((len(e),) + self.eta.shape, complex)


class Gilbert:
    """Gilbert damping: Sigma^R(w) = -i w diag(alpha) (alpha a number or one value per component; module text)."""

    def __init__(self, alpha, d):
        a = np.asarray(alpha, float)
        self.A = np.diag(np.full(d, float(a)) if a.ndim == 0 else a).astype(complex)

    def __call__(self, e):
        e = np.atleast_1d(np.asarray(e, float))
        return -1j * e[:, None, None] * self.A[None]

    def derivative(self, e):
        e = np.atleast_1d(np.asarray(e, float))
        return np.broadcast_to(-1j * self.A, (len(e),) + self.A.shape).copy()


class BornSelfEnergy:
    """Born self-energy of point impurities (impurity.ImpurityChannel, on-site profiles) on the grid g,
        Sigma^R(w) = sum n V0^2 U [sum_k w_k T diag(s_m g(w - L_m)) T^dag] U^dag,
    with the band poles broadened by a Gaussian of width `width` (the energy delta of lifetimes.grid_states):
      kind 'onshell' : g(x) = -i pi delta(x), the Gaussian cut at `cutoff` widths as in lifetimes (the Born-Markov rates
                       of the kinetic theory, exactly; no principal part).  Not the boundary value of an analytic
                       function: use it for rates, not in the Bastin formula (its Fermi-sea terms need G^R analytic in
                       the upper half plane, as the fermionic streda_sea_contour).
      kind 'analytic': g(x) = -i pi delta(x) + P(1/x) completed by Kramers-Kronig: g(x) = -i (sqrt(pi/2) / width)
                       w(x / (sqrt(2) width)), w the Faddeeva function (w(y) = e^{-y^2} erfc(-i y)), analytic in
                       the upper half plane; the same anti-Hermitian part (no cutoff) plus the level shift.
                       For transport."""

    def __init__(self, g, channels, width, kind="onshell", cutoff=5.0, block=64):
        if kind not in ("onshell", "analytic"):
            raise ValueError("BornSelfEnergy: kind 'onshell' or 'analytic'")
        self.bb = bb = BosonBands(g)
        self.terms = KE._local_channels(channels)
        self.width, self.kind, self.cutoff, self.block = float(width), kind, float(cutoff), int(block)
        self._TT = np.einsum("kam,kbm->kmab", bb.T, np.conj(bb.T))           # t_m t_m^dag (nk, d, d, d)

    def _kernel(self, x, der):
        s = self.width
        if self.kind == "onshell":
            dl = np.where(np.abs(x) < self.cutoff * s, np.exp(-0.5 * (x / s) ** 2) / (np.sqrt(TWO_PI) * s), 0.0)
            return -1j * np.pi * (-x / s ** 2 * dl if der else dl)
        y = x / (np.sqrt(2.0) * s)
        w = wofz(y)
        c = -1j * np.sqrt(0.5 * np.pi) / s
        if der:                                                             # w'(y) = -2 y w + 2i / sqrt(pi)
            return c * (-2 * y * w + 2j / np.sqrt(np.pi)) / (np.sqrt(2.0) * s)
        return c * w

    def _local(self, e, der):
        bb = self.bb
        out = []
        for i in range(0, len(e), self.block):
            x = e[i:i + self.block, None, None] - bb.L[None]                  # (ne, nk, d)
            D = self._kernel(x, der) * bb.s[None] * bb.w[None, :, None]
            out.append(np.einsum("ekm,kmab->eab", D, self._TT))
        return np.concatenate(out) if out else np.zeros((0, bb.d, bb.d), complex)

    def _dress(self, D):
        return sum(nV2 * U @ D @ np.conj(U).T for nV2, U in self.terms)

    def __call__(self, e):
        return self._dress(self._local(np.atleast_1d(np.asarray(e, float)), False))

    def derivative(self, e):
        return self._dress(self._local(np.atleast_1d(np.asarray(e, float)), True))


class SumSelfEnergy:
    """Sum of self-energies (Matthiessen at the level of Sigma)."""

    def __init__(self, *parts):
        self.parts = parts

    def __call__(self, e):
        return sum(p(e) for p in self.parts)

    def derivative(self, e):
        return sum(p.derivative(e) for p in self.parts)


# ====================================================================== spectral function and on-shell rates
def retarded(H, eta, omega, sigma):
    """G^R(w) = (w eta - H - Sigma(w))^-1 for H (nk, d, d), omega (nw,), sigma a self-energy (callable):
    (nw, nk, d, d)."""
    H = np.asarray(H, complex)
    om = np.atleast_1d(np.asarray(omega, float))
    S = sigma(om)
    A = om[:, None, None, None] * np.asarray(eta, float)[None, None] - H[None] - S[:, None]
    return np.linalg.inv(A)


def spectral_function(H, eta, omega, sigma):
    """A(k, w) = -2 Im tr[eta G^R(k, w)] (nw, nk); int dw A / 2 pi = d (module text)."""
    G = retarded(H, eta, omega, sigma)
    return -2 * np.imag(np.einsum("ij,wkji->wk", np.asarray(eta, float), G))


def onshell_rates(g, sigma, block=512):
    """1/tau_n(k) = 2 Gamma_n = -2 Im[s_n t_n^dag Sigma^R(L_n) t_n] on the grid (shape of g.L), Sigma evaluated at the
    pole of every column (both columns of a Bogoliubov mode)."""
    bb = BosonBands(g)
    d = bb.d
    e = bb.L.reshape(-1)
    out = np.empty(len(e))
    t = np.swapaxes(bb.T, 1, 2).reshape(-1, d)                             # column n of point k -> row k * d + n
    s = bb.s.reshape(-1)
    for i in range(0, len(e), block):
        S = sigma(e[i:i + block])
        out[i:i + block] = -2 * np.imag(s[i:i + block] * np.einsum("pa,pab,pb->p", np.conj(t[i:i + block]), S,
                                                                      t[i:i + block]))
    return out.reshape(g.L.shape)


# ====================================================================== any Sigma(e): the Bastin density
def _density_chunk(H, eta, A, V, w, e, S, dS):
    """s(e) = i sum_k w Tr[a G' b D - a D b G^A'] (Hall part) in the H basis for the energies e of the block."""
    if S.ndim == 3:                                                         # k independent: broadcast over k
        S, dS = S[:, None], dS[:, None]
    Ginv = e[:, None, None, None] * eta[None, None] - H[None] - S
    G = np.linalg.inv(Ginv)                                                 # (ne, nk, d, d)
    Ga = np.conj(np.swapaxes(G, -1, -2))
    dG = -G @ (eta[None, None] - dS) @ G
    dGa = np.conj(np.swapaxes(dG, -1, -2))
    D = (1j / TWO_PI) * (G - Ga)
    a = [eta @ x for x in A]                                                # H-basis vertices: eta x (K basis)
    b = [eta @ x for x in V]

    def tr(X, Y, Z, W):                                                     # Tr[X Y Z W], X, Z (nk, d, d)
        return np.einsum("kab,ekbc,kcd,ekda->ek", X, Y, Z, W)

    sxy = 1j * (tr(a[0], dG, b[1], D) - tr(a[0], D, b[1], dGa))
    syx = 1j * (tr(a[1], dG, b[0], D) - tr(a[1], D, b[0], dGa))
    return np.einsum("ek,k->e", 0.5 * (sxy - syx), w)


def hall_density(g, e, sigma, observable="heat", workers=None, chunk=256, block=16, projection="full"):
    """
    Bastin density s(e) = d sigma(mu)/d mu at mu = e (Hall part, per unit area, times nambu) for a self-energy
    sigma (ConstantGamma, Gilbert, BornSelfEnergy, SumSelfEnergy or any object with __call__(e) and derivative(e) giving
    (ne, d, d) in the H basis).  projection 'full': Sigma as it is; 'quasiparticle': only its diagonal in the
    para-unitary basis, Sigma_k = T^-dag diag(T^dag Sigma T) T^-1 (module text, QUASIPARTICLE PROJECTION): the same
    on-shell rates and level shifts, no damping-induced mixing of the modes.  Returns (s (ne,) real, largest |Im|).
    """
    bb = BosonBands(g)
    e = np.atleast_1d(np.asarray(e, float))
    S, dS = np.asarray(sigma(e), complex), np.asarray(sigma.derivative(e), complex)

    if projection not in ("full", "quasiparticle"):
        raise ValueError("projection: 'full' or 'quasiparticle'")

    def proj(X, b):
        if projection == "full":
            return X
        Tk, Tik = bb.T[b[0]:b[1]], bb.Ti[b[0]:b[1]]
        dg = np.einsum("kai,eab,kbi->eki", np.conj(Tk), X, Tk)            # (T^dag X T)_nn
        return np.einsum("kia,eka,kaj->ekij", np.conj(np.swapaxes(Tik, -1, -2)), dg, Tik)

    def run(b):
        A, V = bb.vertices(b, observable)
        H, w = bb.H[b[0]:b[1]], bb.w[b[0]:b[1]]
        return np.concatenate([_density_chunk(H, bb.eta, A, V, w, e[i:i + block], proj(S[i:i + block], b),
                                              proj(dS[i:i + block], b)) for i in range(0, len(e), block)])

    parts = parallel.pmap(run, bb.bounds(chunk), workers=workers, chunksize=1)
    s = sum(parts) * bb.nambu
    return s.real, float(np.max(np.abs(s.imag))) if len(s) else 0.0


def transport_hall_sigma(g, T, sigma, observable="heat", width=0.05, order=6, band_max=None, workers=None, chunk=256,
                         block=16, projection="full"):
    """
    Transport kappa_xy ('heat') or spin Nernst alpha_xy ('spin') with an energy-dependent self-energy (module text):
    (nambu / T) int de Phi_p(e) s(e), s the Bastin density of hall_density, on panels of width `width` (smaller than
    the narrowest linewidth of the bands); projection as in hall_density.
    Returns {'value', 'clean' (Gamma -> 0), 'imag', 'nodes', 'e', 's'}.
    """
    bb = BosonBands(g)
    p = 2 if observable == "heat" else 1
    Lmax = float(np.max(np.abs(bb.L))) if band_max is None else float(band_max)
    x, wx = energy_nodes(Lmax, T, width, order)
    s, im = hall_density(g, x, sigma, observable, workers, chunk, block, projection)
    val = float(np.sum(wx * phi(x, T, p) * s)) / T
    sgn = SPIN_SIGN if observable == "spin" else 1.0
    return {"value": sgn * val, "clean": clean_transport(g, T, observable), "imag": im, "nodes": len(x), "e": x,
            "s": s}
