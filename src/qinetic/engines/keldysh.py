"""
Green's-function (Keldysh) linear response of non-interacting fermions with disorder, and second-order photocurrents
with constant broadening: an independent route to the responses that the package computes with the quantum kinetic
equation (rho^(n) of engines.kinetic and engines.responses, the Wigner equation with the full Born collision operator
of engines.wigner.FullCollision and engines.extrinsic_nonlinear, the shift and injection currents of
engines.photogalvanic).

HIERARCHY
---------
Keldysh: G^R, G^A and G^< = -f (G^R - G^A) in equilibrium (fluctuation-dissipation), with the impurity self-energy
Sigma^{R,A}(eps).  The quantum kinetic equation of the package is its equal-time projection with the Markov
(energy-conserving, on-shell) approximation of the collision integral.  At linear order, in equilibrium and for a
uniform field, the Keldysh current is the Kubo-Bastin formula; the Smrcka-Streda split writes it as a Fermi-surface
term and a Fermi-sea term.  Both are implemented here from the papers, in the eigenbasis of H(k) (constant
broadening) or in the orbital basis (a matrix self-energy).

KUBO-BASTIN (A. Bastin, C. Lewiner, O. Betbeder-Matibet and P. Nozieres, J. Phys. Chem. Solids 32, 1811 (1971);
A. Crepieux and P. Bruno, PRB 64, 014416 (2001), Eq. (5)), hbar = e = 1, per unit volume (area in 2D):

    sigma_ij = i int[dk] int de f(e) Tr[ v_i dG^R/de v_j delta(e - H) - v_i delta(e - H) v_j dG^A/de ],
    delta(e - H) = (i / 2 pi) (G^R - G^A),          int[dk] = int d^dk / (2 pi)^d,      v_i = dH/dk_i.

SMRCKA-STREDA (L. Smrcka and P. Streda, J. Phys. C 10, 2153 (1977); Crepieux and Bruno 2001, Eqs. (6)-(7)):
sigma = sigma^I + sigma^II with

    sigma^I_ij  = (1 / 4 pi) int[dk] int de (-f') Tr[ v_i (G^R - G^A) v_j G^A - v_i G^R v_j (G^R - G^A) ]   (surface)
    sigma^II_ij = (1 / 4 pi) int[dk] int de f Tr[ v_i G^R v_j G^R' - v_i G^R' v_j G^R - (R -> A) ]        (sea)

(G' = dG/de).  The identity sigma^B = sigma^I + sigma^II holds for an energy-independent self-energy and is checked
in the tests.  In the clean limit sigma^B_xy = -int[dk] sum_n f_n Omega_n (Omega_n = -2 Im <d_x u_n|d_y u_n>), the
sign convention of the package (engines.responses, tutorial 18: sigma_xy = -(e^2/h) C).

CONSTANT BROADENING AND ANALYTIC ENERGY INTEGRALS
-------------------------------------------------
With Sigma^R = -i Gamma, G^R_n(e) = 1 / (e - E_n + i Gamma) in the eigenbasis, and at T = 0 every energy integral is
of one kind (partial fractions),

    J(a, b; mu) = int_{-inf}^{mu} de / ((e - a)^2 (e - b))
                = -1 / ((a - b)(mu - a)) + [L(b) - L(a)] / (a - b)^2,   L(z) = log(mu - z) + i pi sign(Im z),

(a, b = E -+ i Gamma, the poles of G^R and G^A; the i pi sign(Im z) terms are the limits of the logarithms at
-infinity) with a series in (a - b)/(mu - a) for nearly degenerate poles in the same half plane.  No energy grid is
needed, as in the Wannier-interpolation code ju_WIP (M. D. Merte, Dissertation, RWTH Aachen University (2025),
Schriften des Forschungszentrums Juelich, Reihe Information 126 (2026), doi:10.18154/RWTH-2026-04169, whose
kubo_Bastin_DC_ahc implements the constant-Gamma Bastin Hall conductivity in the form of C. S. Spencer et al.,
PRB 97, 214406 (2018), Eq. (13)); the formulas here were written independently from the papers above and compared
with ju_WIP number by number (tutorial 72).  Finite temperature: sigma(T, mu) =
int dmu' (-f'(mu' - mu)) sigma(0, mu') (exact for an energy-independent self-energy), Gauss-Legendre in
tanh((mu' - mu) / 2T).

DISORDER: BORN SELF-ENERGY AND LADDER VERTEX
--------------------------------------------
Point impurities of the package (impurity.ImpurityChannel: profile U, concentration n, <V^2> = V0^2, no cluster
offsets), the same vertices as the kinetic theory:

    Sigma^R(e) = sum_s n_s V0_s^2 int[dk] U_s G(e, k) U_s^dag,
    kind 'onshell':  G -> -i pi delta(e - H_k)                    (the anti-Hermitian part: the Born-Markov rates of
                                                                   the kinetic equation, no principal part)
    kind 'full':     G -> (e - H_k + i eta)^-1                    (Born, with the principal part)
    kind 'scba':     G -> (e - H_k - Sigma^R(e))^-1               (self-consistent Born)

and the Fermi-surface term with the ladder (non-crossing) vertex correction (N. A. Sinitsyn, A. H. MacDonald,
T. Jungwirth, V. K. Dugaev and J. Sinova, PRB 75, 045315 (2007), Sec. IV):

    sigma^I_ij = (1 / 4 pi) [ 2 T^{RA}_ij - T^{RR}_ij - T^{AA}_ij ],       T^{XY}_ij = int[dk] Tr[v_i G^X V~^{XY}_j G^Y],
    V~^{XY}_j = v_j + Lambda^{XY}_j,   Lambda = sum_s n_s V0_s^2 U_s [int[dk] G^X (v_j + Lambda) G^Y] U_s^dag,

at e = mu (T = 0).  For massive Dirac fermions with white-noise disorder the ladder result is Sinitsyn's
sigma^int + sigma^sj + sigma^adist + sigma^sk(4a) (their Eq. (68); impurity.dirac_closed_forms), the semiclassical
theory with the fourth-order Gaussian skew rate (impurity.skew_rates_fourth).  The Born-Markov kinetic equation
(engines.wigner.FullCollision, engines.extrinsic_nonlinear) keeps the ladder part (c) of omega^(4a) only (1/3 of it):
the T^(1)* T^(3) terms with the self-energy next to a virtual interband state (parts (a, b), 2/3) are of fourth order
in the impurity potential and lie outside the second-order collision integral.  tutorial 72 shows this difference.

Fermi-sea term with a self-energy analytic in the upper half plane (constant broadening, Born 'full'):
sigma^II = (1 / 2 pi) int_0^inf dy Im F^R(mu + i y), F^R(z) = int[dk] Tr[v_i G v_j G' - v_i G' v_j G],
G' = -G (1 - Sigma') G (the real-axis integral rotated to the line mu + i y; streda_sea_contour).

SECOND ORDER: PHOTOCURRENTS (photocurrent, ju_wip_photo)
--------------------------------------------------------
Field E(t) = E e^{-i w t} + c.c. = -dA/dt (A = E / (i w)), minimal coupling H(k - qA): one-photon vertex -q v^b A_b,
two-photon vertex (q^2/2) w^{bc} A_b A_c (w = d_b d_c H), current q v^a - q^2 w^{ab} A_b + (q^3/2) u^{abc} A_b A_c
(u = d_a d_b d_c H).  Constant broadening is a wide-band bath, Sigma^R = -i Gamma, Sigma^< = 2 i Gamma f(e), so that
G^< = G^R Sigma^< G^A holds exactly and G0^< = -f (G^R - G^A).  Expanding to second order in A (hbar = 1),
J^a_dc = chi^{abc} E^b E^{c*} with chi^{abc} = q^3 K^{abc} / w^2,

    K^{abc} = X_acb(w) + X_abc(-w) + Y_acb(w) + Y_abc(-w) + Z_abc + U_abc,
    X_ijk(w) = (i / 2 pi) [F_ijk(w) - F_ikj(w)^*],
    F_ijk(w) = int[dk] int de { f(e) Tr[v^i G^R v^j G^R(e + w) v^k G^R]
                               + [f(e + w) - f(e)] Tr[v^i G^R v^j G^R(e + w) v^k G^A] },
    Y_ijk(w) = (i / 2 pi) int[dk] int de { f(e) Tr[w^ij G^R(e + w) v^k (G^R - G^A)]
                                          + f(e + w) Tr[w^ij (G^R - G^A)(e + w) v^k G^A] },
    Z_abc = (i / 2 pi) int[dk] int de f(e) Tr[v^a G^R w^bc G^R - v^a G^A w^bc G^A],
    U_abc = (i / 2 pi) int[dk] int de f(e) Tr[u^abc (G^R - G^A)]

(G without argument at e).  X is the velocity triangle (paramagnetic vertices, the form of F. Freimuth, S. Bluegel and
Y. Mokrousov, PRB 94, 144432 (2016), Eq. (2), used by ju_WIP); Y, Z and U carry the two- and three-photon vertices
(the diagrams of D. E. Parker, T. Morimoto, J. Orenstein and J. E. Moore, PRB 99, 045121 (2019)).  A static A is a
pure gauge, so K(w -> 0) = 0 with all vertices (tested).  The triangle alone is not the physical current: in the
Rice-Mele chain and in gapped graphene it gives no sigma^aaa at all (tutorial 73), the d^2H, d^3H vertices carry it.  With
Gamma -> 0 the result is the length-gauge current of engines.photogalvanic (J. E. Sipe and A. I. Shkrebtii, PRB 61,
5337 (2000)), the tight-binding position operator being the one of the position gauge of the Bloch table:
    chi^{abc} = eta^{abc} / (2 Gamma) + chi_shift^{abc} + O(Gamma),
eta the injection coefficient (populations relax at the rate 2 Gamma, tau = 1 / 2 Gamma) and chi_shift the shift
tensor, the resonances Lorentzians of half width 2 Gamma (tutorial 73).  'surface' collects the window terms
[f(e + w) - f(e)] (G^R G^R(e + w) G^A, and R(e + w) A in Y), 'sea' the rest (the split of ju_WIP).
Energy integrals at T = 0: every term is int_{-inf}^{mu'} de prod_i (e - z_i)^-1 with two or three poles
z = E_n -+ i Gamma (shifted by -w) and mu' = mu or mu - w: the divided difference phi[z_1, ..., z_n] of
phi(z) = log(mu' - z) + i pi sign(Im z) (partial fractions), with a Taylor series for clusters of poles in one half
plane (degenerate or resonant bands), the analogue of Eqs. (B7)-(B11) of Freimuth et al. (2016).  Constant Gamma only:
an energy-dependent (Born) Sigma(e) has no closed energy integrals at second order.

STATISTICS
----------
Only the occupation f enters, through the smearing of the T = 0 kernels over mu (fermions).  The kernels J and the
Green's functions are statistics agnostic.  Bogoliubov bosons (magnons; metric eta, G^R = (e eta - H - Sigma)^-1, the
para-unitary basis, the vacuum-subtracted Bose function): engines.keldysh_bosons, which uses the same kernels J in
the para-unitary basis (E_n -> L_n) and replaces the mu smearing with the Smrcka-Streda moments of the Bose
function (kubo_bastin(statistics='bose') points there).

Units: hbar = e = 1, conductivities per unit area (2D: e^2/hbar; multiply by 2 pi for e^2/h) or per unit volume (3D).
"""
import numpy as np

from .. import parallel

TWO_PI = 2 * np.pi
HALL = ((0, 1), (1, 0))
PAIRS_2D = ((0, 0), (0, 1), (1, 0), (1, 1))


# ====================================================================== k-space sources
class KSpace:
    """k points, integration weights w_k (int[dk] f = sum_k w_k f_k) and a function k (nk, d) -> (H, [dH_a]) in the
    orbital basis (dH_a = dH/dk_a, the velocity, hbar = 1)."""

    def __init__(self, derivatives, k, weights, name="k space", higher=None, charge=1.0):
        self.derivatives = derivatives
        self.k = np.atleast_2d(np.asarray(k, float))
        w = np.asarray(weights, float).ravel()
        self.w = np.full(len(self.k), float(w[0])) if w.size == 1 else w
        if len(self.w) != len(self.k):
            raise ValueError("KSpace: one weight per k point")
        self.dim = self.k.shape[1]
        self.n = np.asarray(derivatives(self.k[:1])[0]).shape[-1]
        self.name = name
        # higher: k -> (H, [dH_a], [[d2H_ab]], [[[d3H_abc]]]), the two- and three-photon (diamagnetic) vertices of the
        # second-order response (photocurrent); charge: carrier charge q of the minimal coupling H(k - qA)
        self.higher = higher
        self.charge = float(charge)

    @classmethod
    def from_table(cls, table, N=120, shift=0.0, box=None, k=None, weights=None):
        """A Bloch table (engines.photogalvanic.BlochTable, position gauge, exact derivatives) on its k grid (or on
        explicit k points and weights)."""
        if k is None:
            k, w = table.grid(N, shift, box)
        else:
            w = weights

        def der(kk):
            P = table._phases(kk) * table.mats                            # (nk, nR, n, n)
            return P.sum(-3), [np.sum(P * (1j * table.dvec[..., a]), -3) for a in range(table.dim)]

        def higher(kk):
            P = table._phases(kk) * table.mats
            d, D = table.dim, table.dvec
            return (P.sum(-3), [np.sum(P * (1j * D[..., a]), -3) for a in range(d)],
                    [[np.sum(P * (-D[..., a] * D[..., b]), -3) for b in range(d)] for a in range(d)],
                    [[[np.sum(P * (-1j * D[..., a] * D[..., b] * D[..., c]), -3) for c in range(d)]
                      for b in range(d)] for a in range(d)])
        return cls(der, k, w, name=table.name, higher=higher, charge=getattr(table, "charge", 1.0))

    @classmethod
    def from_model(cls, model, N=120, shift=0.0, box=None):
        """A number-conserving fermion QuadraticModel of the package (its Bloch table in the position gauge)."""
        from .photogalvanic import BlochTable
        return cls.from_table(BlochTable.from_model(model, charge=1.0), N, shift, box)

    @classmethod
    def continuum(cls, H, dH, k, weights, name="continuum", d2H=None, d3H=None, charge=1.0):
        """H(k) (nk, n, n) and dH(k, a) (nk, n, n), e.g. impurity.dirac_hamiltonian; k, weights e.g. polar_grid.
        d2H(k, a, b), d3H(k, a, b, c): the higher derivatives for the photocurrent (zero if d2H is given without d3H;
        without d2H only the paramagnetic vertices are available)."""
        d = np.atleast_2d(np.asarray(k, float)).shape[1]
        der = lambda kk: (np.asarray(H(kk), complex), [np.asarray(dH(kk, a), complex) for a in range(d)])  # noqa: E731
        higher = None
        if d2H is not None:
            def higher(kk):
                h, v = der(kk)
                w2 = [[np.asarray(d2H(kk, a, b), complex) + 0 * h for b in range(d)] for a in range(d)]
                u3 = [[[(np.asarray(d3H(kk, a, b, c), complex) + 0 * h) if d3H is not None else 0 * h
                        for c in range(d)] for b in range(d)] for a in range(d)]
                return h, v, w2, u3
        return cls(der, k, weights, name=name, higher=higher, charge=charge)

    def bounds(self, chunk):
        nk = len(self.k)
        return [(a, min(a + chunk, nk)) for a in range(0, nk, chunk)]

    def orbital(self, b):
        """(w, H, [dH_a]) on the k points b = (start, stop)."""
        kk = self.k[b[0]:b[1]]
        H, dH = self.derivatives(kk)
        return self.w[b[0]:b[1]], np.asarray(H, complex), [np.asarray(x, complex) for x in dH]

    def eigen(self, b):
        """(w, E (nk, n), v (nk, d, n, n)) with v_a = U^dag dH_a U in the eigenbasis."""
        w, H, dH = self.orbital(b)
        E, U = np.linalg.eigh(H)
        Ud = np.conj(np.swapaxes(U, -1, -2))
        return w, E, np.stack([Ud @ x @ U for x in dH], axis=1)

    def eigen_photo(self, b, full=True):
        """(w, E, v (nk, d, n, n), w2 (nk, d, d, n, n), u3 (nk, d, d, d, n): diagonal of d3H) in the eigenbasis;
        w2 = u3 = None with full=False (paramagnetic vertices only)."""
        kk = self.k[b[0]:b[1]]
        if not full:
            w, E, v = self.eigen(b)
            return w, E, v, None, None
        if self.higher is None:
            raise ValueError("KSpace: the diamagnetic vertices need d2H and d3H (from_table, or continuum(d2H=...)); "
                             "use vertices='paramagnetic' for the velocity triangle alone")
        H, dH, d2H, d3H = self.higher(kk)
        E, U = np.linalg.eigh(np.asarray(H, complex))
        Ud = np.conj(np.swapaxes(U, -1, -2))
        d = self.dim
        v = np.stack([Ud @ np.asarray(x, complex) @ U for x in dH], axis=1)
        w2 = np.stack([np.stack([Ud @ np.asarray(d2H[a][c], complex) @ U for c in range(d)], axis=1)
                       for a in range(d)], axis=1)
        u3 = np.stack([np.stack([np.stack([np.einsum("kin,kij,kjn->kn", np.conj(U), np.asarray(d3H[a][c][e], complex),
                                                     U) for e in range(d)], axis=1) for c in range(d)], axis=1)
                       for a in range(d)], axis=1)
        return self.w[b[0]:b[1]], E, v, w2, u3


def polar_grid(k_lo, k_hi, n_r, n_phi, center=(0.0, 0.0)):
    """Midpoint polar grid, weights k dk dphi / (2 pi)^2 (as extrinsic_nonlinear.polar_grid)."""
    r = k_lo + (np.arange(n_r) + 0.5) * (k_hi - k_lo) / n_r
    dr = np.full(n_r, (k_hi - k_lo) / n_r)
    return _polar(r, dr, n_phi, center)


def _gl(lo, hi, n):
    x, wx = np.polynomial.legendre.leggauss(int(n))
    return 0.5 * (hi - lo) * (x + 1) + lo, 0.5 * (hi - lo) * wx


def lorentzian_polar_grid(k_F, width, n_r, n_phi, k_max=10.0, window=30.0, center=(0.0, 0.0)):
    """Polar grid for integrands peaked at |k| = k_F with Lorentzian profiles of half width `width` (in k) on top of a
    smooth background.  Radial Gauss-Legendre in three pieces: |k - k_F| < L = min(window * width, k_F / 2) in
    theta with k = k_F + width tan(theta) (n_r nodes), and the two sides in log|k - k_F| (n_r / 2 nodes each), out to
    k_max.  Weights k dk dphi / (2 pi)^2."""
    L = min(window * width, 0.5 * k_F)
    tm = np.arctan(L / width)
    t, wt = _gl(-tm, tm, n_r)
    r = [k_F + width * np.tan(t)]
    dr = [wt * width / np.cos(t) ** 2]
    n_o = max(4, int(n_r) // 2)
    s, ws = _gl(np.log(L), np.log(k_max - k_F), n_o)              # right: k = k_F + e^s
    r.append(k_F + np.exp(s)); dr.append(ws * np.exp(s))
    if k_F - L > 1e-12 * k_F:
        s, ws = _gl(np.log(L), np.log(k_F), n_o)                  # left: k = k_F - e^s
        r.append(k_F - np.exp(s)); dr.append(ws * np.exp(s))
    return _polar(np.concatenate(r), np.concatenate(dr), n_phi, center)


def lorentzian_spherical_grid(k_F, width, n_r, n_theta, n_phi, k_max=10.0, window=30.0, center=(0.0, 0.0, 0.0)):
    """Three-dimensional version of lorentzian_polar_grid (same radial nodes about the shell |k| = k_F), Gauss-Legendre
    in cos(theta) (n_theta) and midpoints in phi (n_phi); weights k^2 dk dcos(theta) dphi / (2 pi)^3."""
    L = min(window * width, 0.5 * k_F)
    tm = np.arctan(L / width)
    t, wt = _gl(-tm, tm, n_r)
    r, dr = [k_F + width * np.tan(t)], [wt * width / np.cos(t) ** 2]
    n_o = max(4, int(n_r) // 2)
    s, ws = _gl(np.log(L), np.log(k_max - k_F), n_o)
    r.append(k_F + np.exp(s)); dr.append(ws * np.exp(s))
    if k_F - L > 1e-12 * k_F:
        s, ws = _gl(np.log(L), np.log(k_F), n_o)
        r.append(k_F - np.exp(s)); dr.append(ws * np.exp(s))
    r, dr = np.concatenate(r), np.concatenate(dr)
    ct, wct = np.polynomial.legendre.leggauss(int(n_theta))
    ph = TWO_PI * (np.arange(n_phi) + 0.5) / n_phi
    R, CT, PH = np.meshgrid(r, ct, ph, indexing="ij")
    ST = np.sqrt(1.0 - CT ** 2)
    k = np.c_[(R * ST * np.cos(PH)).ravel(), (R * ST * np.sin(PH)).ravel(), (R * CT).ravel()] + np.asarray(center,
                                                                                                          float)
    w = (R ** 2 * dr[:, None, None] * wct[None, :, None] * (TWO_PI / n_phi)).ravel() / TWO_PI ** 3
    return k, w


def _polar(r, dr, n_phi, center):
    ph = TWO_PI * (np.arange(n_phi) + 0.5) / n_phi
    R, PH = np.meshgrid(r, ph, indexing="ij")
    DR = np.broadcast_to(dr[:, None], R.shape)
    k = np.c_[(R * np.cos(PH)).ravel(), (R * np.sin(PH)).ravel()] + np.asarray(center, float)
    w = (R * DR * TWO_PI / n_phi).ravel() / TWO_PI ** 2
    return k, w


# ====================================================================== analytic energy integrals
def energy_integral(a, b, mu, tol=1e-2, n_series=16):
    """J(a, b; mu) = int_{-inf}^{mu} de / ((e - a)^2 (e - b)) for Im a, Im b != 0 (broadcast; module text)."""
    a = np.asarray(a, complex)
    b = np.asarray(b, complex)
    a, b = np.broadcast_arrays(a, b)
    mu = np.asarray(mu, float)
    u = mu - a
    d = a - b
    small = (np.sign(a.imag) == np.sign(b.imag)) & (np.abs(d) < tol * np.abs(u))
    ds = np.where(small, 1.0, d)
    La = np.log(mu - a) + 1j * np.pi * np.sign(a.imag)
    Lb = np.log(mu - b) + 1j * np.pi * np.sign(b.imag)
    gen = -1.0 / (ds * u) + (Lb - La) / ds ** 2
    if not np.any(small):
        return gen
    x = d / u
    ser = np.zeros_like(gen)
    xp = np.ones_like(gen)
    for kk in range(2, n_series + 2):                    # sum_k (-1)^(k+1) d^(k-2) / (k u^k)
        ser = ser + (-1) ** (kk + 1) * xp / kk
        xp = xp * x
    ser = ser / u ** 2
    return np.where(small, ser, gen)


# ====================================================================== constant broadening: Bastin and Streda
def _pair_M(v, pairs):
    """M^{ij}_{nm} = v^i_nm v^j_mn (nk, npairs, n, n)."""
    return np.stack([v[:, i] * np.swapaxes(v[:, j], -1, -2) for i, j in pairs], axis=1)


def _occupation(E, mu, T):
    if T <= 0:
        return (E < mu).astype(float)
    return 0.5 * (1.0 - np.tanh(0.5 * (E - mu) / T))


def _intrinsic_chunk(w, E, v, mus, T, pairs):
    """Clean-limit Kubo formula sum_{n != m} 2 f_n Im(M_nm) / E_nm^2 = -int[dk] sum_n f_n Omega_n (antisymmetric part),
    Fermi-Dirac f at T: (nmu, npairs)."""
    M = _pair_M(v, pairs) * w[:, None, None, None]
    dE = E[:, :, None] - E[:, None, :]                                    # E_n - E_m at [n, m]
    off = np.abs(dE) > 1e-10
    inv2 = np.where(off, 1.0 / np.where(off, dE, 1.0) ** 2, 0.0)
    return np.array([np.einsum("kpnm,knm->p", 2 * M.imag, _occupation(E, mu, T)[:, :, None] * inv2) for mu in mus])


def _bastin_chunk(w, E, v, mus, gammas, pairs):
    """Per chunk: bastin, surface, sea, each (nmu, ngam, npairs) complex (T = 0 kernels at the chemical potentials
    mus)."""
    M = _pair_M(v, pairs) * w[:, None, None, None]                       # weights folded in
    nmu, ng, npr = len(mus), len(gammas), len(pairs)
    out = {key: np.zeros((nmu, ng, npr), complex) for key in ("bastin", "surface", "sea")}
    for im, mu in enumerate(mus):
        for ig, gam in enumerate(gammas):
            zR = E - 1j * gam                                             # pole of G^R
            zA = E + 1j * gam
            RR = energy_integral(zR[:, :, None], zR[:, None, :], mu)       # J(R_n, R_m) at [n, m]
            AA = energy_integral(zA[:, :, None], zA[:, None, :], mu)
            RA = energy_integral(zR[:, :, None], zA[:, None, :], mu)       # J(R_n, A_m)
            AR = energy_integral(zA[:, :, None], zR[:, None, :], mu)       # J(A_n, R_m)
            T = lambda X: np.swapaxes(X, -1, -2)                           # noqa: E731
            # Bastin: -(1/2pi) sum M_nm [-J(R_m,R_n) + J(R_m,A_n) + J(A_n,R_m) - J(A_n,A_m)]
            bb = -T(RR) + T(RA) + AR - AA
            out["bastin"][im, ig] = -np.einsum("kpnm,knm->p", M, bb) / TWO_PI
            # sea: (1/4pi) sum M_nm [-J(R_n,R_m) + J(R_m,R_n) + J(A_n,A_m) - J(A_m,A_n)]
            sb = -RR + T(RR) + AA - T(AA)
            out["sea"][im, ig] = np.einsum("kpnm,knm->p", M, sb) / (2 * TWO_PI)
            # surface at e = mu: (1/4pi) sum M_nm [(gR_m - gA_m) gA_n - gR_m (gR_n - gA_n)]
            gR = 1.0 / (mu - zR)
            gA = np.conj(gR)
            fb = (gR - gA)[:, None, :] * gA[:, :, None] - gR[:, None, :] * (gR - gA)[:, :, None]
            out["surface"][im, ig] = np.einsum("kpnm,knm->p", M, fb) / (2 * TWO_PI)
    return out


def _fermi_nodes(mu, T, n_T):
    """mu' nodes and weights of int dmu' (-f'(mu' - mu)) g(mu')."""
    if T <= 0:
        return np.array([float(mu)]), np.array([1.0])
    x, wx = np.polynomial.legendre.leggauss(int(n_T))
    return mu + 2 * T * np.arctanh(x), 0.5 * wx


def kubo_bastin(ks, mu, gamma, pairs=PAIRS_2D, T=0.0, n_T=32, workers=None, chunk=256, statistics="fermi"):
    """
    Kubo-Bastin conductivity with constant broadening Gamma and its Smrcka-Streda parts (module text).

    ks     : KSpace
    mu     : chemical potential(s); gamma: broadening(s) Gamma > 0 (Sigma^R = -i Gamma)
    pairs  : components (i, j) of sigma_ij
    T      : temperature: the T = 0 kernels smeared over mu with -f' (n_T Gauss-Legendre nodes in
             tanh((mu' - mu)/2T); accurate when the kernels are smooth on the node spacing, T / n_T << Gamma)
    Returns {'mu', 'gamma', 'pairs', 'bastin', 'surface', 'sea' (nmu, ngam, npairs), 'intrinsic' (nmu, npairs):
    the clean-limit Kubo (Berry curvature) value at T, 'imag' (largest imaginary part of the Bastin values, a check)}.
    The k points are cut in chunks summed in a fixed order: the result does not depend on `workers`.
    """
    if statistics != "fermi":
        raise NotImplementedError("keldysh.kubo_bastin: fermions only; Bogoliubov bosons (magnons): "
                                  "engines.keldysh_bosons (hall_spectrum, transport_hall, transport_hall_sigma)")
    mus = np.atleast_1d(np.asarray(mu, float))
    gams = np.atleast_1d(np.asarray(gamma, float))
    if np.any(gams <= 0):
        raise ValueError("kubo_bastin: Gamma > 0 (use intrinsic for the clean limit)")
    pairs = tuple(tuple(int(x) for x in p) for p in pairs)
    nodes = [_fermi_nodes(m, T, n_T) for m in mus]
    allmu = np.concatenate([n[0] for n in nodes])

    def run(b):
        w, E, v = ks.eigen(b)
        res = _bastin_chunk(w, E, v, allmu, gams, pairs)
        res["intrinsic"] = _intrinsic_chunk(w, E, v, mus, T, pairs)
        return res

    parts = parallel.pmap(run, ks.bounds(chunk), workers=workers, chunksize=1)
    tot = {key: sum(p[key] for p in parts) for key in parts[0]}
    out = {"mu": mus, "gamma": gams, "pairs": pairs, "T": float(T), "intrinsic": tot.pop("intrinsic").real}
    imag = 0.0
    for key, val in tot.items():
        res, i0 = [], 0
        for x, wt in nodes:
            res.append(np.tensordot(wt, val[i0:i0 + len(x)], axes=(0, 0)))
            i0 += len(x)
        res = np.array(res)
        imag = max(imag, float(np.max(np.abs(res.imag)))) if key == "bastin" else imag
        out[key] = res.real
    out["imag"] = imag
    return out


def component(res, key, i, j):
    """sigma_ij of part `key` from a kubo_bastin / streda result."""
    return res[key][..., res["pairs"].index((i, j))]


def hall(res, key="bastin"):
    """(sigma_xy - sigma_yx) / 2 of part `key`."""
    return 0.5 * (component(res, key, 0, 1) - component(res, key, 1, 0))


def intrinsic(ks, mu, pairs=HALL, T=0.0, workers=None, chunk=256):
    """Clean-limit Kubo formula -int[dk] sum_n f_n Omega_n (antisymmetric part; Fermi-Dirac f at T): the Berry-curvature
    value.  Returns {'mu', 'pairs', 'intrinsic' (nmu, npairs)}."""
    mus = np.atleast_1d(np.asarray(mu, float))
    pairs = tuple(tuple(int(x) for x in p) for p in pairs)
    parts = parallel.pmap(lambda b: _intrinsic_chunk(*ks.eigen(b), mus, T, pairs), ks.bounds(chunk),
                          workers=workers, chunksize=1)
    return {"mu": mus, "pairs": pairs, "intrinsic": sum(parts).real}


# ====================================================================== Born self-energy and ladder vertex
def _local_channels(channels):
    from .impurity import _channels
    out = []
    for ch in _channels(channels):
        if getattr(ch, "offsets", None) is not None and np.any(ch.offsets):
            raise NotImplementedError("keldysh: impurity clusters with cell offsets (k-dependent vertex) are not "
                                      "implemented; use on-site profiles")
        U = np.asarray(ch.U, complex)
        if getattr(ch, "orbitals", None) is not None:
            raise NotImplementedError("keldysh: give U on the orbitals of the cell (no orbital list)")
        out.append((float(ch.nV2), U))
    return out


def dirac_born_self_energy(eps, Delta, v=1.0, nV2=1.0):
    """On-shell Born self-energy of the massive Dirac model H = v k.sigma + Delta sigma_z with white noise n V0^2:
    Sigma^R = -i (n V0^2 / 4 v^2) (|eps| + sign(eps) Delta sigma_z) for |eps| > |Delta|, 0 in the gap (density of
    states |eps| / 2 pi v^2, angular average of the band projector (1 +- (Delta/eps) sigma_z) / 2)."""
    eps = float(eps)
    if abs(eps) <= abs(Delta):
        return np.zeros((2, 2), complex)
    return -1j * nV2 / (4 * v ** 2) * np.diag([abs(eps) + np.sign(eps) * Delta, abs(eps) - np.sign(eps) * Delta])


class BornDisorder:
    """Born self-energy and ladder vertex of point impurities (impurity.ImpurityChannel, on-site profiles) on a
    KSpace (module text, DISORDER)."""

    def __init__(self, ks, channels, workers=None, chunk=256):
        self.ks, self.terms = ks, _local_channels(channels)
        self.workers, self.chunk = workers, chunk

    def _dress(self, D):
        return sum(nV2 * U @ D @ np.conj(U).T for nV2, U in self.terms)

    def _local(self, fn):
        parts = parallel.pmap(lambda b: fn(*self.ks.orbital(b)), self.ks.bounds(self.chunk), workers=self.workers,
                              chunksize=1)
        return sum(parts)

    def local_green(self, z, sigma=None):
        """int[dk] (z - H_k - Sigma)^-1 (n, n) for complex z (Im z > 0 for the retarded function)."""
        n = self.ks.n
        S = np.zeros((n, n), complex) if sigma is None else np.asarray(sigma, complex)

        def fn(w, H, dH):
            return np.einsum("k,kab->ab", w, np.linalg.inv(z * np.eye(n) - H - S))
        return self._local(fn)

    def onshell_spectral(self, eps, width, kernel="gaussian"):
        """int[dk] delta(eps - H_k) (n, n) with a normalized Gaussian (or Lorentzian) of the given width."""
        def fn(w, H, dH):
            E, U = np.linalg.eigh(H)
            x = eps - E
            if kernel == "gaussian":
                dl = np.exp(-0.5 * (x / width) ** 2) / (np.sqrt(TWO_PI) * width)
            else:
                dl = width / np.pi / (x ** 2 + width ** 2)
            return np.einsum("k,kan,kn,kbn->ab", w, U, dl, np.conj(U))
        return self._local(fn)

    def self_energy(self, eps, kind="onshell", width=0.02, eta=1e-3, kernel="gaussian", tol=1e-10, maxiter=200,
                    mix=0.5):
        """Sigma^R(eps) (n, n): 'onshell' (-i pi sum nV^2 U delta(eps - H) U^dag, delta of `width`), 'full'
        (with the principal part, eta -> 0+) or 'scba' (self-consistent, started from 'onshell')."""
        if kind == "onshell":
            return -1j * np.pi * self._dress(self.onshell_spectral(eps, width, kernel))
        if kind == "full":
            return self._dress(self.local_green(eps + 1j * eta))
        if kind == "scba":
            S = -1j * np.pi * self._dress(self.onshell_spectral(eps, width, kernel))
            for _ in range(maxiter):
                new = self._dress(self.local_green(eps + 1j * eta, S))
                if np.max(np.abs(new - S)) < tol * max(1.0, np.max(np.abs(new))):
                    return new
                S = mix * new + (1 - mix) * S
            raise RuntimeError("BornDisorder.self_energy: SCBA did not converge")
        raise ValueError("kind: 'onshell', 'full' or 'scba'")

    def dself_energy(self, z, h=1e-5):
        """d Sigma^R / dz of the 'full' Born self-energy at complex z: -sum nV^2 U int[dk] G0(z)^2 U^dag."""
        n = self.ks.n

        def fn(w, H, dH):
            G = np.linalg.inv(z * np.eye(n) - H)
            return np.einsum("k,kab->ab", w, G @ G)
        return -self._dress(self._local(fn))

    def superoperator(self):
        """S = sum_s n_s V0_s^2 kron(U_s, conj U_s): X -> sum nV^2 U X U^dag on row-major vectors."""
        return sum(nV2 * np.kron(U, np.conj(U)) for nV2, U in self.terms)


def _surface_chunk(w, H, dH, mu, S, pairs, need_ladder):
    n = H.shape[-1]
    GR = np.linalg.inv(mu * np.eye(n) - H - S)
    GA = np.conj(np.swapaxes(GR, -1, -2))
    G = {"R": GR, "A": GA}
    d = len(dH)
    out = {}
    for XY in ("RA", "RR", "AA"):
        GX, GY = G[XY[0]], G[XY[1]]
        bare = np.array([np.einsum("k,kab,kbc,kcd,kda->", w, dH[i], GX, dH[j], GY) for i, j in pairs])
        out[XY] = {"bare": bare}
        if need_ladder:
            out[XY]["src"] = np.array([np.einsum("k,kab,kbc,kcd->ad", w, GX, dH[j], GY) for j in range(d)])
            out[XY]["left"] = np.array([np.einsum("k,kab,kbc,kcd->ad", w, GY, dH[i], GX) for i in range(d)])
            out[XY]["kern"] = np.einsum("k,kab,kcd->abcd", w, GX, GY)
    return out


def streda_surface(ks, mu, sigma, pairs=PAIRS_2D, disorder=None, vertex="ladder", workers=None, chunk=256):
    """
    Fermi-surface (Smrcka-Streda I) conductivity at T = 0 with a matrix self-energy Sigma^R (n, n) at e = mu and,
    with a BornDisorder, the ladder vertex correction (module text).  sigma: matrix, or a number (-i Gamma is
    sigma = -1j * Gamma).  vertex: 'ladder' (needs disorder) or 'bare'.
    Returns {'pairs', 'surface' (npairs,), 'bare' (npairs,) (no vertex correction), 'parts': {'RA', 'RR', 'AA'}
    bubbles, 'imag' (largest imaginary part, a check)}.
    """
    n = ks.n
    S = np.asarray(sigma, complex)
    S = S * np.eye(n) if S.ndim == 0 else S
    pairs = tuple(tuple(int(x) for x in p) for p in pairs)
    ladder = vertex == "ladder"
    if ladder and disorder is None:
        raise ValueError("streda_surface: the ladder needs a BornDisorder")
    parts = parallel.pmap(lambda b: _surface_chunk(*ks.orbital(b), float(mu), S, pairs, ladder), ks.bounds(chunk),
                          workers=workers, chunksize=1)
    tot = {XY: {key: sum(p[XY][key] for p in parts) for key in parts[0][XY]} for XY in ("RA", "RR", "AA")}
    bub = {}
    for XY, t in tot.items():
        val = t["bare"].copy()
        if ladder:
            Sop = disorder.superoperator()
            K = np.transpose(t["kern"], (0, 3, 1, 2)).reshape(n * n, n * n)      # [(a,d),(b,c)]
            A = np.eye(n * n) - Sop @ K
            lams = [np.linalg.solve(A, Sop @ t["src"][j].reshape(-1)).reshape(n, n) for j in range(ks.dim)]
            val = val + np.array([np.trace(t["left"][i] @ lams[j]) for i, j in pairs])
        bub[XY] = val
    comb = lambda b: (2 * b["RA"] - b["RR"] - b["AA"]) / (2 * TWO_PI)          # noqa: E731
    bare = comb({XY: tot[XY]["bare"] for XY in tot})
    full = comb(bub)
    return {"pairs": pairs, "surface": full.real, "bare": bare.real, "parts": bub,
            "imag": float(max(np.max(np.abs(full.imag)), np.max(np.abs(bare.imag))))}


def _sea_chunk(w, H, dH, z, S, dS, pairs):
    n = H.shape[-1]
    G = np.linalg.inv(z * np.eye(n) - H - S)
    Gp = -G @ (np.eye(n) - dS) @ G
    return np.array([np.einsum("k,kab,kbc,kcd,kda->", w, dH[i], G, dH[j], Gp)
                     - np.einsum("k,kab,kbc,kcd,kda->", w, dH[i], Gp, dH[j], G) for i, j in pairs])


def streda_sea_contour(ks, mu, sigma=None, gamma=None, pairs=HALL, n_y=48, y_scale=1.0, workers=None, chunk=256):
    """
    Fermi-sea (Smrcka-Streda II) conductivity at T = 0 on the line z = mu + i y (module text): sigma is a callable
    z -> (Sigma^R(z), dSigma/dz) analytic in the upper half plane (e.g. the 'full' Born self-energy), or give a
    constant broadening gamma (Sigma = -i gamma).  y = y_scale tan(pi x / 2), Gauss-Legendre in x (n_y nodes).
    An independent check of the analytic energy integrals of kubo_bastin ('sea').
    """
    n = ks.n
    pairs = tuple(tuple(int(x) for x in p) for p in pairs)
    if sigma is None:
        if gamma is None:
            raise ValueError("streda_sea_contour: give sigma or gamma")
        sigma = lambda z: (-1j * gamma * np.eye(n), np.zeros((n, n)))          # noqa: E731
    x, wx = np.polynomial.legendre.leggauss(int(n_y))
    t = 0.5 * (x + 1)
    ys = y_scale * np.tan(0.5 * np.pi * t)
    jac = 0.5 * wx * y_scale * 0.5 * np.pi / np.cos(0.5 * np.pi * t) ** 2
    total = np.zeros(len(pairs), complex)
    for y, jw in zip(ys, jac):
        z = mu + 1j * y
        S, dS = sigma(z)
        parts = parallel.pmap(lambda b: _sea_chunk(*ks.orbital(b), z, np.asarray(S, complex),
                                                   np.asarray(dS, complex), pairs),
                              ks.bounds(chunk), workers=workers, chunksize=1)
        total += jw * sum(parts)
    return {"pairs": pairs, "sea": (total.imag / TWO_PI)}


def hall_of(res, key):
    """(sigma_xy - sigma_yx) / 2 of a streda_surface / streda_sea_contour result (key 'surface', 'bare', 'sea')."""
    p = res["pairs"]
    return 0.5 * (res[key][p.index((0, 1))] - res[key][p.index((1, 0))])


# ====================================================================== ju_WIP conventions (code-to-code checks)
def ju_wip_bastin_hall(E, v, mu, gamma):
    """The constant-Gamma Bastin Hall kernel as written in ju_WIP's kubo_Bastin_DC_ahc (src/kubo.f90) for one k
    point: 0.5 sum_{n != m} Im(v^x_nm v^y_mn) F_nm(mu, Gamma), F the three broadening terms of that routine.  ju_WIP
    then divides the k sum by (N_k V_cell).  Used by the tests to show that it equals pi x (our Bastin Hall
    integrand), i.e. ju_WIP's number is pi sigma_xy / (e^2/hbar) for 3D cells (sigma_xy / c for a 2D layer of
    height c)."""
    E = np.asarray(E, float)
    n = len(E)
    tot = 0.0
    for a in range(n):
        for m in range(n):
            if a == m:
                continue
            dnm = E[a] - E[m]
            vv = np.imag(v[0, a, m] * v[1, m, a])
            dFn, dFm = mu - E[a], mu - E[m]
            G = gamma
            t1 = -G * dnm / (dFn ** 2 + G * G) / (dFm ** 2 + G * G)
            t2 = 2 * G / dnm / (dFm ** 2 + G * G)
            la = complex(E[m] - mu, -G) / complex(E[a] - mu, -G)
            t3 = 2 * np.imag(np.log(la)) / dnm ** 2
            tot += vv * (t1 + t2 + t3)
    return 0.5 * tot


# ====================================================================== second order: photocurrents
def _phi(mu, z):
    """Regularized primitive of 1 / (e - z) at e = mu: log(mu - z) minus its limit at e -> -inf (without log|e|)."""
    return np.log(mu - z) + 1j * np.pi * np.sign(np.imag(z))


def _pole2_raw(mu, z1, z2, tol=0.15, n_series=14):
    """int_{-inf}^{mu} de / ((e - z1)(e - z2)) = phi[z1, z2] (first divided difference); Taylor series about the
    midpoint when both poles lie in one half plane and |z1 - z2| / 2 < tol |mu - midpoint|."""
    z1, z2 = np.asarray(z1, complex), np.asarray(z2, complex)
    d = z1 - z2
    u = mu - 0.5 * (z1 + z2)
    y = 0.5 * d / u
    small = (np.sign(z1.imag) == np.sign(z2.imag)) & (np.abs(y) <= tol)
    out = (_phi(mu, z1) - _phi(mu, z2)) / np.where(small, 1.0, d)
    if np.any(small):
        out = np.array(np.broadcast_to(out, small.shape))
        ys, us = np.broadcast_to(y, small.shape)[small], np.broadcast_to(u, small.shape)[small]
        y2, s, p = ys * ys, np.zeros_like(ys), np.ones_like(ys)
        for j in range(n_series):                     # -(1/u) atanh(y)/y
            s = s + p / (2 * j + 1)
            p = p * y2
        out[small] = -s / us
    return out


def _pole3_raw(mu, z1, z2, z3, tol=0.15, n_series=28):
    """int_{-inf}^{mu} de / ((e - z1)(e - z2)(e - z3)) = phi[z1, z2, z3]: the two farthest poles in the denominator
    of the recursion; a cluster of three poles in one half plane (all within tol |mu - centre| of their centre m)
    by the series -sum_k h_k(z - m) / ((k + 2) (mu - m)^(k+2)), h_k the complete homogeneous polynomials."""
    z1, z2, z3 = (np.asarray(x, complex) for x in (z1, z2, z3))
    A, B, C = _pole2(mu, z1, z2), _pole2(mu, z2, z3), _pole2(mu, z1, z3)
    d12, d23, d13 = z1 - z2, z2 - z3, z1 - z3
    a12, a23, a13 = np.abs(d12), np.abs(d23), np.abs(d13)
    p13 = (a13 >= a12) & (a13 >= a23)
    p12 = ~p13 & (a12 >= a23)
    nz = lambda x: np.where(x == 0, 1.0, x)                                    # noqa: E731
    out = np.where(p13, (A - B) / nz(d13), np.where(p12, (C - B) / nz(d12), (A - C) / nz(d23)))
    m = (z1 + z2 + z3) / 3.0
    u = mu - m
    e1, e2, e3 = (z1 - m) / u, (z2 - m) / u, (z3 - m) / u
    s1 = np.sign(z1.imag)
    small = ((s1 == np.sign(z2.imag)) & (s1 == np.sign(z3.imag))
             & (np.maximum(np.maximum(np.abs(e1), np.abs(e2)), np.abs(e3)) <= tol))
    if np.any(small):
        out = np.array(np.broadcast_to(out, small.shape))
        sel = lambda x: np.broadcast_to(x, small.shape)[small]                 # noqa: E731
        x1, x2, x3, us = sel(e1), sel(e2), sel(e3), sel(u)
        h1, h2, h3 = np.ones_like(x1), np.ones_like(x1), np.ones_like(x1)       # h_0
        s = 0.5 * h3
        for k in range(1, n_series):
            h1 = h1 * x1
            h2 = h1 + x2 * h2
            h3 = h2 + x3 * h3
            s = s + h3 / (k + 2)
        out[small] = -s / us ** 2
    return out


def _pole2(mu, z1, z2):
    with np.errstate(divide="ignore", invalid="ignore"):      # a real midpoint at mu: the series test is False
        return _pole2_raw(mu, z1, z2)


def _pole3(mu, z1, z2, z3):
    with np.errstate(divide="ignore", invalid="ignore"):
        return _pole3_raw(mu, z1, z2, z3)


def pole_integral(mu, *z):
    """int_{-inf}^{mu} de prod_i 1 / (e - z_i) for two or three poles z_i off the real axis (broadcast): divided
    differences of phi(z) = log(mu - z) + i pi sign(Im z) (module text, SECOND ORDER)."""
    if len(z) == 2:
        return _pole2(float(mu), *z)
    if len(z) == 3:
        return _pole3(float(mu), *z)
    raise ValueError("pole_integral: two or three poles")


def _triple(c):
    ax = {"x": 0, "y": 1, "z": 2}
    return tuple(ax[x] if isinstance(x, str) else int(x) for x in c)


def _photo_components(components, d):
    if components is None:
        import itertools
        return [tuple(c) for c in itertools.product(range(d), repeat=3)]
    return [_triple(c) for c in components]


def _photo_chunk(w, E, v, w2, u3, mus, gams, oms, tri, ytr, comps):
    """Raw k sums of one chunk, at T = 0 and every chemical potential in mus: the triangle F_ijk(+-omega) (Fermi sea
    and Fermi-surface window parts), Y_ijk(+-omega), Z_abc, U_abc without the factor i / 2 pi (module text)."""
    nmu, ng, nw = len(mus), len(gams), len(oms)
    vT = np.swapaxes(v, -1, -2)                                        # vT[:, i][k, a, c] = v^i_ca
    M3 = np.stack([vT[:, i][:, :, None, :] * v[:, j][:, :, :, None] * v[:, l][:, None, :, :]
                   for i, j, l in tri]) * w[None, :, None, None, None]                  # [t, k, a, b, c]
    full = w2 is not None
    out = {"F_sea": np.zeros((nmu, ng, nw, 2, len(tri)), complex), "F_surf": np.zeros((nmu, ng, nw, 2, len(tri)),
                                                                                      complex)}
    if full:
        My = np.stack([w2[:, i, j] * vT[:, l] for i, j, l in ytr]) * w[None, :, None, None]   # w^ij_nm v^l_mn
        Mz = np.stack([v[:, p] * np.swapaxes(w2[:, q, s], -1, -2) for p, q, s in comps]) * w[None, :, None, None]
        Mu = np.stack([u3[:, p, q, s] for p, q, s in comps]) * w[None, :, None]
        out.update(Y_sea=np.zeros((nmu, ng, nw, 2, len(ytr)), complex),
                   Y_surf=np.zeros((nmu, ng, nw, 2, len(ytr)), complex),
                   Z=np.zeros((nmu, ng, len(comps)), complex), U=np.zeros((nmu, ng, len(comps)), complex))
    for im, mu in enumerate(mus):
        for ig, g in enumerate(gams):
            r, a = E - 1j * g, E + 1j * g                              # poles of G^R and G^A
            if full:
                Kz = _pole2(mu, r[:, None, :], r[:, :, None]) - _pole2(mu, a[:, None, :], a[:, :, None])
                out["Z"][im, ig] = np.tensordot(Mz, Kz, axes=3)
                out["U"][im, ig] = np.tensordot(Mu, _phi(mu, r) - _phi(mu, a), axes=2)
            for iw, om in enumerate(oms):
                for js, o in enumerate((om, -om)):
                    ra, rb = r[:, :, None, None], (r - o)[:, None, :, None]       # G^R_a(e), G^R_b(e + o)
                    rc, ac = r[:, None, None, :], a[:, None, None, :]
                    sea = _pole3(mu, ra, rb, rc)
                    surf = _pole3(mu - o, ra, rb, ac) - _pole3(mu, ra, rb, ac)
                    out["F_sea"][im, ig, iw, js] = np.tensordot(M3, sea, axes=4)
                    out["F_surf"][im, ig, iw, js] = np.tensordot(M3, surf, axes=4)
                    if full:
                        rm, am = (r - o)[:, None, :], (a - o)[:, None, :]          # band m at e + o
                        rn, an = r[:, :, None], a[:, :, None]
                        ysea = _pole2(mu, rm, rn) - _pole2(mu - o, am, an)
                        ysurf = _pole2(mu - o, rm, an) - _pole2(mu, rm, an)
                        out["Y_sea"][im, ig, iw, js] = np.tensordot(My, ysea, axes=3)
                        out["Y_surf"][im, ig, iw, js] = np.tensordot(My, ysurf, axes=3)
    return out


def _photo_sums(ks, omega, mu, gamma, tri, ytr, comps, full, T, n_T, workers, chunk):
    mus = np.atleast_1d(np.asarray(mu, float))
    gams = np.atleast_1d(np.asarray(gamma, float))
    oms = np.atleast_1d(np.asarray(omega, float))
    if np.any(gams <= 0):
        raise ValueError("photocurrent: Gamma > 0")
    nodes = [_fermi_nodes(m, T, n_T) for m in mus]
    allmu = np.concatenate([x[0] for x in nodes])
    parts = parallel.pmap(lambda b: _photo_chunk(*ks.eigen_photo(b, full), allmu, gams, oms, tri, ytr, comps),
                          ks.bounds(chunk), workers=workers, chunksize=1)
    tot = {key: sum(p[key] for p in parts) for key in parts[0]}
    res = {}
    for key, val in tot.items():                                       # smearing over mu (finite temperature)
        acc, i0 = [], 0
        for x, wt in nodes:
            acc.append(np.tensordot(wt, val[i0:i0 + len(x)], axes=(0, 0)))
            i0 += len(x)
        res[key] = np.array(acc)
    return mus, gams, oms, res


def photocurrent(ks, omega, mu, gamma, components=None, T=0.0, n_T=32, vertices="full", charge=None, workers=None,
                 chunk=128, statistics="fermi"):
    """
    Second-order dc photocurrent from the Keldysh functions with constant broadening Gamma (module text, SECOND
    ORDER):  J^a = chi^{abc}(omega) E^b E^{c*},  E(t) = E e^{-i omega t} + c.c.,  minimal coupling H(k - qA).

    ks         : KSpace (from_table/from_model: all vertices; continuum: give d2H, d3H for vertices='full')
    omega, mu, gamma : photon energies (!= 0), chemical potentials, broadenings Gamma > 0 (Sigma^R = -i Gamma)
    components : e.g. ["xxx", "yxy"] or index triples; default all d^3
    vertices   : 'full' (one-, two- and three-photon vertices: gauge invariant, the length gauge of
                 engines.photogalvanic in the clean limit) or 'paramagnetic' (the velocity triangle alone, as ju_WIP)
    T, n_T     : temperature (the T = 0 kernels smeared over mu, as kubo_bastin)
    Returns {'omega', 'mu', 'gamma', 'components' (keys), 'chi' (nmu, ngam, nw, ncomp) complex, 'surface', 'sea'
    (its Fermi-surface window and Fermi-sea parts), 'paramagnetic', 'diamagnetic' (vertex split),
    'K' = omega^2 chi / q^3 (K -> 0 as omega -> 0: a static A is a pure gauge)}.  Linear polarization:
    sigma^{abc} = Re(chi^{abc} + chi^{acb}) / 4 (J^a = 2 sigma^{abc} Re E^b E^{c*}, engines.photogalvanic);
    circular: the imaginary part of chi^{abc} - chi^{acb}.  chi^{acb} = conj(chi^{abc}) (real current).
    Units: hbar = 1, charge q, per unit volume (area) of the KSpace weights.  Workers do not change the numbers.
    """
    if statistics != "fermi":
        raise NotImplementedError("keldysh.photocurrent: fermions only")
    full = vertices == "full"
    if vertices not in ("full", "paramagnetic"):
        raise ValueError("vertices: 'full' or 'paramagnetic'")
    comps = _photo_components(components, ks.dim)
    tri = sorted({t for p, q, s in comps for t in ((p, s, q), (p, q, s))})
    ytr = tri
    mus, gams, oms, S = _photo_sums(ks, omega, mu, gamma, tri, ytr, comps, full, T, n_T, workers, chunk)
    q3 = (ks.charge if charge is None else float(charge)) ** 3
    ic = 1j / TWO_PI
    nmu, ng, nw = len(mus), len(gams), len(oms)
    part = {key: np.zeros((nmu, ng, nw, len(comps)), complex) for key in ("tri_sea", "tri_surf", "dia_sea",
                                                                         "dia_surf")}
    for ic_, (p, q, s) in enumerate(comps):
        t1, t2 = tri.index((p, s, q)), tri.index((p, q, s))
        for key, F in (("tri_sea", S["F_sea"]), ("tri_surf", S["F_surf"])):
            part[key][..., ic_] = ic * (F[..., 0, t1] - np.conj(F[..., 0, t2]) + F[..., 1, t2] - np.conj(F[..., 1, t1]))
        if full:
            for key, Y in (("dia_sea", S["Y_sea"]), ("dia_surf", S["Y_surf"])):
                part[key][..., ic_] = ic * (Y[..., 0, t1] + Y[..., 1, t2])
            part["dia_sea"][..., ic_] += ic * (S["Z"][..., ic_] + S["U"][..., ic_])[:, :, None]
    K = sum(part.values())
    om2 = np.where(oms == 0, np.nan, oms ** 2)[None, None, :, None]        # omega = 0: chi undefined (nan), K = 0

    def chi(X):
        with np.errstate(invalid="ignore"):
            return q3 * X / om2
    return {"omega": oms, "mu": mus, "gamma": gams, "components": ["".join("xyz"[i] for i in c) for c in comps],
            "chi": chi(K), "surface": chi(part["tri_surf"] + part["dia_surf"]),
            "sea": chi(part["tri_sea"] + part["dia_sea"]), "paramagnetic": chi(part["tri_sea"] + part["tri_surf"]),
            "diamagnetic": chi(part["dia_sea"] + part["dia_surf"]), "K": K, "T": float(T)}


def photo_component(res, key, comp):
    """chi^{abc} of part `key` ('chi', 'surface', 'sea', 'paramagnetic', 'diamagnetic', 'K') for comp 'abc'."""
    return res[key][..., res["components"].index(comp)]


def ju_wip_photo(ks, omega, mu, gamma, components=None, workers=None, chunk=128):
    """
    The second-order electric photocurrent tensors as ju_WIP writes them (kely_epC_surf.npy, kely_epC_sea.npy of
    src/keldysh.f90, keldysh_elec_photoC, written after the k sum times 1/omega^2): for the component (i, j, k)
        P_ijk = F_ijk(omega) + F_ikj(-omega),  surf: the [f(e + omega) - f(e)] G^R G^R(e + omega) G^A window terms,
                                              sea: the f(e) G^R G^R(e + omega) G^R terms (module text),
    divided by omega^2, with the KSpace weights (ju_WIP: 1 / (N_k V_cell), atomic units), T = 0.  The physical
    velocity-triangle current is chi_para^{pqs} = (i q^3 / 2 pi) (P_psq - conj P_pqs) / omega^2; ju_WIP leaves out
    the two- and three-photon vertices (photocurrent(vertices='full') adds them).
    Returns {'components', 'surf', 'sea' (nmu, ngam, nw, ncomp) complex}.
    """
    comps = _photo_components(components, ks.dim)
    tri = sorted({t for i, j, k in comps for t in ((i, j, k), (i, k, j))})
    mus, gams, oms, S = _photo_sums(ks, omega, mu, gamma, tri, tri, comps, False, 0.0, 1, workers, chunk)
    out = {"components": ["".join("xyz"[i] for i in c) for c in comps], "omega": oms, "mu": mus, "gamma": gams}
    for key, F in (("surf", S["F_surf"]), ("sea", S["F_sea"])):
        P = np.stack([F[..., 0, tri.index((i, j, k))] + F[..., 1, tri.index((i, k, j))] for i, j, k in comps], -1)
        out[key] = P / (oms ** 2)[None, None, :, None]
    return out


def _photoc_chunk(w, E, v, mus, etas, oms):
    dE = E[:, :, None] - E[:, None, :]                                  # E_n - E_m at [k, n, m]
    d = v.shape[1]
    out = np.zeros((len(mus), len(etas), len(oms), d, d, d), complex)
    for ie, eta in enumerate(etas):
        D1 = 1.0 / (dE - 1j * eta)
        for iw, om in enumerate(oms):
            D2 = 1.0 / (dE + om - 1j * eta) + 1.0 / (dE - om - 1j * eta)
            for im, mu in enumerate(mus):
                f = (E < mu).astype(float)
                df = f[:, None, :] - f[:, :, None]                          # f_l - f_n at [k, n, l]
                out[im, ie, iw] = np.einsum("k,knl,knm,kanl,kblm,kcmn->cab", w, df * D2, D1, v, v, v, optimize=True)
    return out


def ju_wip_photoc(ks, omega, mu, eta, workers=None, chunk=256):
    """ju_WIP's photo_2nd_cond (src/photo.f90, written after the velocity-gauge expression of Y. Zhang et al., PRB 97,
    241118(R) (2018), Eq. (1); file photoC2_naga.npy), for code-to-code checks, T = 0:
        [c, a, b] = int[dk] sum_{n, m, l != n} v^a_nl v^b_lm v^c_mn (f_l - f_n)
                    sum_{s = +-1} 1 / ((E_n - E_m - i eta)(E_n - E_l + s omega - i eta)),
    with the KSpace weights (ju_WIP: 1 / (N_k V_cell)).  Returns (nmu, neta, nw, d, d, d) complex [.., c, a, b]."""
    mus = np.atleast_1d(np.asarray(mu, float))
    etas = np.atleast_1d(np.asarray(eta, float))
    oms = np.atleast_1d(np.asarray(omega, float))
    parts = parallel.pmap(lambda b: _photoc_chunk(*ks.eigen(b), mus, etas, oms), ks.bounds(chunk), workers=workers,
                          chunksize=1)
    return sum(parts)
