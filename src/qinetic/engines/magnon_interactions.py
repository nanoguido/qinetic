"""
Magnon-magnon interactions beyond linear spin-wave theory (LSWT): the quartic (Hartree-Fock, order 1/S) renormalization
of the spectrum of collinear magnets, the four-magnon (Born) relaxation rate of a ferromagnet and the spontaneous
three-magnon decay of the 120-degree triangular-lattice antiferromagnet.

CONVENTIONS  (hbar = k_B = 1; energies in the unit of the exchange; lengths in the lattice constant)
-----------
    H = sum_bonds J_ij S_i . S_j  -  h sum_i S_i^z                      (J > 0 antiferromagnetic, J < 0 ferromagnetic)
Each bond (i, j, R, J) is given once: site i in the cell 0, site j in the cell R (integer coordinates on the lattice
vectors).  Fourier: a_i(R) = N^-1/2 sum_k e^{i k.R} a_ik (Bloch phases of the cells only).
Holstein-Primakoff about the classical direction sigma_i = +-1 of every spin (a spin down is rotated by pi about x):
    S^z = sigma (S - n),  S^+ = sqrt(2S) (1 - n/4S) a + O(S^-3/2)        (truncation at the quartic order)
Bogoliubov basis Psi_k = (a_k, a^dag_-k), H_2 = (1/2) sum_k Psi^dag_k H(k) Psi_k, H(k) = [[A(k), B(k)], [B^dag, A(-k)^T]],
diagonalized by the paraunitary T(k) of Colpa [Physica A 93, 327 (1978)]: Psi = T Phi, T^dag H T = diag(E_k, E_-k).

1. HARTREE-FOCK (1/S) RENORMALIZATION OF COLLINEAR MAGNETS
   Wick decoupling of the quartic HP terms with the mean fields n_i = <a^dag_i a_i>, chi_ij = <a^dag_i a_j> (bond of
   parallel spins) and Delta_ij = <a_i a_j> (antiparallel spins), self-consistent at temperature T.  For one bond
   (n_i = n_j = n) the quadratic form is multiplied by
        parallel:      1 - (n - chi)/S          antiparallel:     1 - (n + Delta)/S
   (Oguchi, Phys. Rev. 117, 117 (1960); Bloch, Dyson, Phys. Rev. 102, 1217 (1956); Keffer, Handbuch der Physik
   XVIII/2 (1966)).  Examples: square-lattice Neel AFM at T = 0, Z_c = 1 + r/2S with r = 1 - <sqrt(1 - gamma^2)>_BZ
   = 0.157947 (Oguchi; Igarashi, PRB 46, 10763 (1992); Hamer, Zheng, Arndt, PRB 46, 6276 (1992)); cubic FM,
   D(T)/D(0) = 1 - (pi nu/S) zeta(5/2) (T/4 pi D)^{5/2} (Dyson 1956, as written by Keffer).
   -> CollinearHeisenberg, hartree_fock, HFResult; square_afm, cubic_fm, square_fm.

2. FOUR-MAGNON SCATTERING IN A FERROMAGNET (Born approximation)
   One-site Bravais FM, J(q) = sum_delta J_delta e^{i q.delta} (all neighbours), eps_k = S [J(k) - J(0)] + h.
   HP quartic term, symmetrized under 1 <-> 2 and 3 <-> 4:
        H_4 = (1/N) sum_{1+2=3+4} V(1,2;3,4) a^dag_1 a^dag_2 a_3 a_4,
        V = (1/2) { [J(k1-k3) + J(k1-k4)]/2 - [J(k1) + J(k2) + J(k3) + J(k4)]/4 }
   On shell and for small momenta V -> -(D/2S) k1.k2 with eps = D k^2 (Dyson: long-wavelength magnons decouple).
   Relaxation rate of the occupation of mode k (Fermi golden rule, single-mode relaxation time):
        1/tau_k = (16 pi / N^2) sum_{q,k'} |V(k',q';k,q)|^2 delta(eps_k + eps_q - eps_k' - eps_q')
                  x [n_q (1 + n_k' + n_q') - n_k' n_q'],     q' = k + q - k'
   (the decay rate of the amplitude is 1/2tau_k).  -> FerromagnetQuartic.

3. THREE-MAGNON DECAY: 120-DEGREE TRIANGULAR-LATTICE HEISENBERG AFM
   Chernyshev and Zhitomirsky, PRB 79, 144416 (2009) [CZ]; RMP 85, 219 (2013).  Rotating local frame
   theta_i = Q.r_i, Q = (4 pi/3, 0); a_1 = (1, 0), a_2 = (1/2, sqrt3/2).
        H_2 = sum_k [A_k a^dag a - (B_k/2)(a^dag_k a^dag_-k + h.c.)],  A_k = 3JS(1 + gamma_k/2), B_k = (9/2) JS gamma_k
        eps_k = 3JS omega_k,  omega_k = sqrt((1 - gamma_k)(1 + 2 gamma_k)),  a_k = u_k b_k + v_k b^dag_-k   [CZ (7-13)]
        H_3 = J sqrt(S/2) sum_<ij> sin(theta_j - theta_i) [n_i (a_j + a^dag_j) - n_j (a_i + a^dag_i)]          [CZ (19)]
            = N^-1/2 sum_{k1 = k2 + k3} [W(k3) a^dag_k1 a_k2 a_k3 + h.c.],   W(k) = -3i J sqrt(3S/2) gamma-bar_k
   The decay vertex M(q, k-q; k) (H_3 contains N^-1/2 (1/2) M b^dag_q b^dag_k-q b_k) is obtained here directly
   from the Bogoliubov transformation; |M|^2 = (27/2) J^2 S Gamma-tilde_1^2 with CZ's Eq. (22).
   On-shell (Born) decay rate at T = 0, order 1/S:
        Gamma_k = -Im Sigma_k = (pi/2) (1/N) sum_q |M(q, k-q; k)|^2 delta(eps_k - eps_q - eps_k-q)
                = (9 pi J/4) <Gamma-tilde_1^2 delta(omega_k - omega_q - omega_k-q)>_BZ                       [CZ (55)]
   The delta function is integrated with the linear triangle method (exact for piecewise-linear energies).
   -> TriangularAFM.

4. FOUR-MAGNON SCATTERING IN COLLINEAR ANTIFERROMAGNETS (Bogoliubov magnons)
   Collinear magnet (sigma_i = +-1),  H = sum_b [J_b S_i.S_j + D_b z.(S_i x S_j)] + sum_i [K_i (S^z_i)^2 - B_i S^z_i]
   (Heisenberg, out-of-plane DMI such as the Kane-Mele NNN term of the Neel honeycomb AFM, single-ion anisotropy,
   field).  Holstein-Primakoff to order 1/S in the local frame of every site (a down spin rotated by pi about x):
        S^z = sigma (S - n),  S^+ = sqrt(2S) (1 - n/4S) c (up) or sqrt(2S) c^dag (1 - n/4S) (down),
   so that, with W = (J + iD)/2,  J S_i.S_j + D z.(S_i x S_j) = J S^z_i S^z_j + W S^+_i S^-_j + W* S^-_i S^+_j gives
        parallel bond     :  J n_i n_j - (W_s/2) [c^dag_j c^dag_i c_i c_i + c^dag_j c^dag_j c_j c_i] + h.c.
        antiparallel bond : -J n_i n_j - (W/2) [c^dag_i c_i c_i c_j + c^dag_j c_i c_j c_j] + h.c.     (i up, j down)
   (W_s = W for up, W* for down spins) and K (S^z)^2 = K (S - n)^2 the exact quartic term K c^dag c^dag c c; the
   quadratic part is that of models.spins.collinear (quantum_anisotropy: -K(2S - 1) n).  Harris, Kumar, Halperin and
   Hohenberg, PRB 3, 961 (1971) [HKHH], Sec. II (Dyson-Maleev form, equal on shell); Rastelli, "Statistical Mechanics
   of Magnetic Excitations" (World Scientific, 2013), Ch. 7; Chernyshev and Zhitomirsky, RMP 85, 219 (2013).
   Every term conserves S^z: in the reduced basis psi_k = (a_k [up sites], b^dag_-k [down sites]) it has two psi and two
   psi^dag.  psi_k = T(k) phi_k with the para-unitary T of K = eta h(k) (Colpa): particle columns annihilate the
   alpha magnons (S^z = -1) at k, hole columns create the beta magnons (S^z = +1) at -k.  The tree-level amplitude
        <out| H_4 |in> = M / N,
   M = sum over the terms and over the assignments of their operators to the external legs, a leg of band b at
   momentum p contributing  t_b(p) e^{+i p.r} (alpha in, through psi), t_b(p)^* e^{-i p.r} (alpha out, psi^dag),
   t_b(-p)^* e^{+i p.r} (beta in, psi^dag), t_b(-p) e^{-i p.r} (beta out, psi), r the cell of the operator.  The
   vertex functions of HKHH (alpha alpha -> alpha alpha, alpha beta -> alpha beta, and the number-changing alpha ->
   alpha alpha beta, alpha alpha beta -> alpha) all follow from this one rule.  Holstein-Primakoff (Hermitian, the
   default) and Dyson-Maleev (vertex="dyson", HKHH's form) differ off shell and give the same on-shell M.  Goldstone
   decoupling: every Bogoliubov amplitude diverges as k^-1/2, yet for the gapless Heisenberg AFM the on-shell M stays
   finite when all momenta go to zero (two of the four powers k^-1/2 cancel), as for M = A / sqrt(16 w1 w2 w3 w4) with
   the O(3) sigma-model amplitude A ~ k^2 (S. Weinberg, PRL 17, 616 (1966); HKHH Sec. II).
   Born (golden-rule) relaxation rate of the occupation of mode 1 = (b, k), the other modes in equilibrium:
        2-2 (1 + 2 -> 3 + 4): 1/tau = (pi/N^2) sum_{2,3} |M|^2 delta(E1 + E2 - E3 - E4) [n2(1+n3)(1+n4) - (1+n2)n3 n4]
        1-3 (1 -> 2 + 3 + 4): 1/tau = (pi/3N^2) sum_{2,3} |M|^2 delta(E1 - E2 - E3 - E4) [(1+n2)(1+n3)(1+n4) - n2n3n4]
        3-1 (1 + 2 + 3 -> 4): 1/tau = (pi/N^2) sum_{2,3} |M|^2 delta(E1 + E2 + E3 - E4) [n2n3(1+n4) - (1+n2)(1+n3)n4]
   (sums over the bands allowed by S^z and over the momenta, mode 4 fixed by momentum conservation; the factors 1/2,
   1/6, 1/2 undo the ordered sums over identical final or initial pairs).  For a one-site ferromagnet the 2-2 rate is
   that of FerromagnetQuartic (M = 4V).  Bayrakci et al., PRL 111, 017204 (2013): two-in/two-out dominates, the
   one-in/three-out process is negligible, Gamma_k ~ k in 2D at fixed T.
   Hartree-Fock: the Wick decoupling of the same quartic terms, self-consistent (= CollinearHeisenberg for pure
   Heisenberg models; Oguchi's Z_c = 1 + 0.157947/2S of the square lattice).
   Long-wavelength limit (checked in tests/test_afm_quartic.py and tutorial 47): for the gapless Heisenberg AFM the
   on-shell M equals the tree amplitude of the O(3) nonlinear sigma model L = (chi_perp/2)(d_t n)^2 - (rho_s/2)(grad n)^2
   (classical rho_s = J S^2 a^{2-d}, chi_perp = 1/(2zJ) per site, c^2 = rho_s/chi_perp):
        M = c^4 Atilde / (4 v_c rho_s sqrt(w1 w2 w3 w4)),   Atilde = s (alpha alpha -> alpha alpha),
                                                            u = (p1 - p4)^2 (alpha beta -> alpha beta)
   with the Mandelstam variables of the (w/c, k) four-vectors and v_c the volume of the magnetic cell (Weinberg's
   pi-pi amplitude A = (s delta_ab delta_cd + t delta_ac delta_bd + u delta_ad delta_bc)/F^2, F^2 = rho_s/c, for the
   circular magnons alpha, beta).  The Born rate then takes the scaling form
        1/tau_k = T^{2d-1} / (c^{2d-4} rho_s^2) f_d(ck/T)    (d = 2: T^3/rho_s^2; d = 3: T^5/(c^2 rho_s^2)),
   f_d the Lorentz-invariant two-body integral written out in tests/test_afm_quartic.py (sigma_model_rate).  Three
   dimensions: AntiferromagnetQuartic.cubic (simple cubic Neel AFM), 3D rate with the linear tetrahedron method.
   -> AntiferromagnetQuartic, AFMHFResult.
"""
from dataclasses import dataclass, field
from math import pi, sqrt

import numpy as np

from .diagonalize import colpa_grid


# ====================================================================================== common tools
def bose(E, T):
    """Bose function 1/(e^{E/T} - 1); 0 at T = 0 (E > 0)."""
    E = np.asarray(E, float)
    if T <= 0:
        return np.zeros_like(E)
    x = np.clip(E / T, 1e-300, 700.0)
    return 1.0 / np.expm1(x)


def colpa(H):
    """Paraunitary diagonalization of a stack of positive-definite bosonic BdG matrices H (..., 2n, 2n), from the
    package's Colpa routine (engines.diagonalize.colpa_grid) with the columns rescaled to the para-unitary norm.
    Returns (E, T): E (..., 2n) > 0 (first n: E_k ascending, last n: E_-k ascending), T^dag H T = diag(E),
    T^dag s3 T = s3."""
    H = np.asarray(H)
    n2 = H.shape[-1]
    n = n2 // 2
    s3 = np.r_[np.ones(n), -np.ones(n)]
    L, T, _ = colpa_grid(H, s3)                     # signed energies, decreasing: particles, then holes
    order = np.r_[np.arange(n - 1, -1, -1), np.arange(n, n2)]
    E = np.abs(L[..., order])
    T = T[..., order] * np.sqrt(E)[..., None, :]    # colpa_grid normalizes T^dag H T = 1
    return E, T


def kmesh(b, N, shift=0.5):
    """Uniform Monkhorst-Pack mesh of the reciprocal cell spanned by the rows of b; N int or tuple; returns (Nk, d)."""
    b = np.atleast_2d(b)
    d = b.shape[0]
    Ns = (N,) * d if np.isscalar(N) else tuple(N)
    axes = [(np.arange(m) + shift) / m for m in Ns]
    f = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)
    return f @ b


# ---------------------------------------------------------------------- delta functions on 2D grids (triangles)
@dataclass
class Patch:
    """Parallelogram origin + s e1 + t e2 (0 <= s, t <= 1) with an n x n grid of cells (2 n^2 triangles)."""
    origin: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    n: int

    @classmethod
    def square(cls, center, half, n):
        c = np.asarray(center, float)
        return cls(c - half, np.array([2 * half, 0.0]), np.array([0.0, 2 * half]), int(n))

    def vertices(self):
        s = np.linspace(0.0, 1.0, self.n + 1)
        return (np.asarray(self.origin, float)[None, None, :] + s[:, None, None] * np.asarray(self.e1)[None, None, :]
                + s[None, :, None] * np.asarray(self.e2)[None, None, :])          # (n+1, n+1, 2)

    def area(self):
        return abs(self.e1[0] * self.e2[1] - self.e1[1] * self.e2[0])

    def centers(self):
        s = (np.arange(self.n) + 0.5) / self.n
        P = (np.asarray(self.origin, float)[None, None, :] + s[:, None, None] * np.asarray(self.e1)[None, None, :]
             + s[None, :, None] * np.asarray(self.e2)[None, None, :])
        return P.reshape(-1, 2), self.area() / self.n ** 2


def delta_integral(f, g, cell_area):
    """sum over triangles of  int g delta(f) d^2q  for f, g given on the (n+1, n+1) vertices of a patch (leading axes
    are batched), f and g linear on each triangle (linear triangle method; Lehmann and Taut, phys. stat. sol. (b) 54,
    469 (1972), in 2D).  cell_area: area of one grid cell (two triangles of half that area)."""
    f = np.asarray(f, float)
    g = np.asarray(g, float)
    A = 0.5 * cell_area
    out = 0.0
    tri = (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1)))
    n1 = f.shape[-2] - 1
    n2 = f.shape[-1] - 1
    for t in tri:
        F = np.stack([f[..., i:i + n1, j:j + n2] for i, j in t], -1)
        Gv = np.stack([g[..., i:i + n1, j:j + n2] for i, j in t], -1)
        o = np.argsort(F, axis=-1)
        F = np.take_along_axis(F, o, -1)
        Gv = np.take_along_axis(Gv, o, -1)
        fa, fb, fc = F[..., 0], F[..., 1], F[..., 2]
        ga, gb, gc = Gv[..., 0], Gv[..., 1], Gv[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = (fa < 0) & (0 <= fb)                                   # zero line crosses edges a-b and a-c
            hi = (fb < 0) & (0 <= fc)                                   # crosses edges b-c and a-c
            tac = np.where(fc > fa, -fa / (fc - fa), 0.0)
            tab = np.where(fb > fa, -fa / (fb - fa), 0.0)
            tbc = np.where(fc > fb, -fb / (fc - fb), 0.0)
            D_lo = np.where(lo, 2 * A * (-fa) / ((fb - fa) * (fc - fa)), 0.0)
            D_hi = np.where(hi, 2 * A * fc / ((fc - fa) * (fc - fb)), 0.0)
            g_ac = ga + tac * (gc - ga)
            g_lo = 0.5 * (g_ac + ga + tab * (gb - ga))
            g_hi = 0.5 * (g_ac + gb + tbc * (gc - gb))
            val = np.where(lo, D_lo * g_lo, 0.0) + np.where(hi, D_hi * g_hi, 0.0)
        out = out + np.nansum(val, axis=(-2, -1))
    return out


# ---------------------------------------------------------------------- delta functions on 3D grids (tetrahedra)
@dataclass
class Box:
    """Parallelepiped origin + s e1 + t e2 + u e3 (0 <= s, t, u <= 1) with an n x n x n grid of cells (6 n^3
    tetrahedra): the 3D counterpart of Patch."""
    origin: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    e3: np.ndarray
    n: int

    @classmethod
    def cube(cls, center, half, n):
        c = np.asarray(center, float)
        return cls(c - half, np.array([2 * half, 0.0, 0.0]), np.array([0.0, 2 * half, 0.0]),
                   np.array([0.0, 0.0, 2 * half]), int(n))

    def _points(self, s):
        o, e1, e2, e3 = (np.asarray(x, float) for x in (self.origin, self.e1, self.e2, self.e3))
        return (o + s[:, None, None, None] * e1 + s[None, :, None, None] * e2 + s[None, None, :, None] * e3)

    def vertices(self):
        return self._points(np.linspace(0.0, 1.0, self.n + 1))                     # (n+1, n+1, n+1, 3)

    def volume(self):
        return abs(float(np.linalg.det(np.array([self.e1, self.e2, self.e3], float))))

    def centers(self):
        P = self._points((np.arange(self.n) + 0.5) / self.n)
        return P.reshape(-1, 3), self.volume() / self.n ** 3


# Freudenthal (Kuhn) decomposition of the unit cube into 6 tetrahedra of equal volume, corners as (i, j, l) offsets
_TETRA = tuple(((0, 0, 0),) + tuple(tuple(int(x) for x in v) for v in np.cumsum(np.eye(3, dtype=int)[list(p)], 0))
               for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))
_REF = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _tri_area(A, B, C):
    return 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=-1)


def delta_integral_3d(f, g, cell_volume):
    """sum over tetrahedra of  int g delta(f) d^3q  for f, g given on the (n+1, n+1, n+1) vertices of a Box (leading
    axes batched), f and g linear on each tetrahedron (linear tetrahedron method; Lehmann and Taut, phys. stat. sol.
    (b) 54, 469 (1972); Bloechl, Jepsen and Andersen, PRB 49, 16223 (1994)).  Exact for linear f and g: in the
    reference tetrahedron (volume 1/6) the zero surface of f is a triangle or a quadrilateral, the integral of the
    linear g over it is its area times g at the centroid of every triangle, divided by |grad f|; the affine map to the
    physical tetrahedron (volume cell_volume/6) multiplies by 6 x its volume."""
    f = np.asarray(f, float)
    g = np.asarray(g, float)
    n1, n2, n3 = (f.shape[-3] - 1, f.shape[-2] - 1, f.shape[-1] - 1)
    out = 0.0
    for tet in _TETRA:
        F = np.stack([f[..., i:i + n1, j:j + n2, l:l + n3] for i, j, l in tet], -1)
        Gv = np.stack([g[..., i:i + n1, j:j + n2, l:l + n3] for i, j, l in tet], -1)
        o = np.argsort(F, axis=-1)
        F = np.take_along_axis(F, o, -1)
        Gv = np.take_along_axis(Gv, o, -1)
        P = _REF[o]                                                      # reference positions of the sorted corners
        crossed = (F[..., 0] < 0) & (F[..., 3] >= 0)
        if not np.any(crossed):
            continue
        F, Gv, P = F[crossed], Gv[crossed], P[crossed]
        grad = np.linalg.norm(np.einsum("ti,tij->tj", F[:, 1:] - F[:, :1],
                                        np.linalg.inv(P[:, 1:] - P[:, :1]).transpose(0, 2, 1)), axis=-1)

        def edge(i, j):
            den = F[:, j] - F[:, i]
            t = np.where(den > 0, -F[:, i] / np.where(den > 0, den, 1.0), 0.0)
            return P[:, i] + t[:, None] * (P[:, j] - P[:, i]), Gv[:, i] + t * (Gv[:, j] - Gv[:, i])

        val = np.zeros(len(F))
        c1 = F[:, 1] >= 0                                                # one corner below zero: triangle
        c3 = F[:, 2] < 0                                                 # three corners below: triangle
        c2 = ~c1 & ~c3                                                   # two and two: quadrilateral
        (a01, g01), (a02, g02), (a03, g03) = edge(0, 1), edge(0, 2), edge(0, 3)
        (a12, g12), (a13, g13), (a23, g23) = edge(1, 2), edge(1, 3), edge(2, 3)
        val += np.where(c1, _tri_area(a01, a02, a03) * (g01 + g02 + g03) / 3, 0.0)
        val += np.where(c3, _tri_area(a03, a13, a23) * (g03 + g13 + g23) / 3, 0.0)
        quad = (_tri_area(a02, a03, a13) * (g02 + g03 + g13) / 3 + _tri_area(a02, a13, a12) * (g02 + g13 + g12) / 3)
        val += np.where(c2, quad, 0.0)
        # reference -> physical: volume factor 6 V_tet = cell_volume (six tetrahedra per cell)
        contrib = np.zeros(crossed.shape)
        contrib[crossed] = cell_volume * val / np.where(grad > 0, grad, np.inf)
        out = out + contrib.sum(axis=(-3, -2, -1))
    return out


# ====================================================================================== 1. collinear Hartree-Fock
class CollinearHeisenberg:
    """Collinear Heisenberg magnet: lattice vectors a (rows), classical directions sigma_i = +-1, spin S,
    bonds [(i, j, R, J)] (each once; R integer cell offset of site j), uniform field h along +z."""

    def __init__(self, a, sigma, S, bonds, h=0.0, name="collinear Heisenberg magnet"):
        self.a = np.atleast_2d(np.asarray(a, float))
        self.d = self.a.shape[0]
        self.b = 2 * pi * np.linalg.inv(self.a).T
        self.sigma = np.asarray(sigma, int)
        self.n = len(self.sigma)
        self.S = float(S)
        self.bonds = [(int(i), int(j), np.asarray(R, float), float(J)) for i, j, R, J in bonds]
        self.h = float(h)
        self.name = name
        self.parallel = np.array([self.sigma[i] == self.sigma[j] for i, j, _, _ in self.bonds])

    def zero_fields(self):
        return dict(n=np.zeros(self.n), chi=np.zeros(len(self.bonds), complex))

    def bloch(self, k, fields=None):
        """BdG matrices H(k) (Nk, 2n, 2n) of the Hartree-Fock quadratic form (LSWT for fields=None)."""
        k = np.atleast_2d(k)
        f = fields or self.zero_fields()
        nn, chi = f["n"], f["chi"]
        S, n = self.S, self.n

        def blocks(kk):
            A = np.zeros((len(kk), n, n), complex)
            B = np.zeros((len(kk), n, n), complex)
            for i in range(n):
                A[:, i, i] += self.h * self.sigma[i]
            for b, (i, j, R, J) in enumerate(self.bonds):
                ph = np.exp(1j * (kk @ (R @ self.a)))
                nbar = 0.5 * (nn[i] + nn[j])
                if self.parallel[b]:            # J[(-S + n_j - Re chi) n_i + (i<->j) + (S - nbar + chi*) a^dag_i a_j + h.c.]
                    A[:, i, i] += J * (-S + nn[j] - chi[b].real)
                    A[:, j, j] += J * (-S + nn[i] - chi[b].real)
                    t = J * (S - nbar + np.conj(chi[b]))
                    A[:, i, j] += t * ph
                    A[:, j, i] += np.conj(t) * np.conj(ph)
                else:                           # J[(S - n_j - Re D) n_i + (i<->j) + (S - nbar - D) a^dag_i a^dag_j + h.c.]
                    A[:, i, i] += J * (S - nn[j] - chi[b].real)
                    A[:, j, j] += J * (S - nn[i] - chi[b].real)
                    p = J * (S - nbar - chi[b])
                    B[:, i, j] += p * ph
                    B[:, j, i] += p * np.conj(ph)
            return A, B

        A, B = blocks(k)
        Am, _ = blocks(-k)
        top = np.concatenate([A, B], -1)
        bot = np.concatenate([np.conj(np.swapaxes(B, -1, -2)), np.swapaxes(Am, -1, -2)], -1)
        return np.concatenate([top, bot], -2)

    def spectrum(self, k, fields=None):
        """Magnon energies E_k (Nk, n), ascending."""
        E, _ = colpa(self.bloch(k, fields))
        return E[:, :self.n]

    def mean_fields(self, k, T, fields=None):
        """n_i, chi_b = <a^dag_i a_j(R)> (parallel) or Delta_b = <a_i a_j(R)> (antiparallel) on the mesh k."""
        E, Tm = colpa(self.bloch(k, fields))
        occ = np.concatenate([1 + bose(E[:, :self.n], T), bose(E[:, self.n:], T)], -1)
        C = (Tm * occ[:, None, :]) @ np.conj(np.swapaxes(Tm, -1, -2))          # <Psi Psi^dag>
        n = self.n
        nn = np.real(np.mean(np.diagonal(C[:, :n, :n], axis1=1, axis2=2), 0)) - 1.0
        chi = np.zeros(len(self.bonds), complex)
        for b, (i, j, R, J) in enumerate(self.bonds):
            ph = np.exp(1j * (k @ (R @ self.a)))
            if self.parallel[b]:
                chi[b] = np.mean(ph * C[:, j, i]) - (1.0 if (i == j and not np.any(R)) else 0.0)
            else:
                chi[b] = np.mean(np.conj(ph) * C[:, i, n + j])
        return dict(n=nn, chi=chi)

    def energy(self, fields):
        """<H> per magnetic cell in the Gaussian (Wick) state with the given mean fields (classical part included)."""
        S, nn, chi = self.S, fields["n"], fields["chi"]
        E = -self.h * float(np.sum(self.sigma * (S - nn)))
        for b, (i, j, R, J) in enumerate(self.bonds):
            ni, nj, c = nn[i], nn[j], chi[b]
            if self.parallel[b]:
                E += J * (S * S - S * (ni + nj) + 2 * S * c.real + ni * nj + abs(c) ** 2 - (ni + nj) * c.real)
            else:
                E += J * (-S * S + S * (ni + nj) + 2 * S * c.real - ni * nj - abs(c) ** 2 - (ni + nj) * c.real)
        return E

    def bond_factors(self, fields):
        """Renormalization factor of every bond, 1 - (nbar - chi)/S (parallel) or 1 - (nbar + Delta)/S (antiparallel)."""
        nn, chi = fields["n"], fields["chi"]
        out = []
        for b, (i, j, R, J) in enumerate(self.bonds):
            nbar = 0.5 * (nn[i] + nn[j])
            out.append(1 - (nbar - chi[b].real) / self.S if self.parallel[b] else 1 - (nbar + chi[b].real) / self.S)
        return np.array(out)


@dataclass
class HFResult:
    model: CollinearHeisenberg
    T: float
    fields: dict
    lswt_fields: dict
    iterations: int
    converged: bool
    mesh: np.ndarray = field(repr=False, default=None)

    @property
    def factors(self):
        return self.model.bond_factors(self.fields)

    @property
    def energy(self):
        """Hartree-Fock energy per magnetic cell."""
        return self.model.energy(self.fields)

    @property
    def magnetization(self):
        """<S^z_i> sigma_i = S - n_i (ordered moment per site)."""
        return self.model.S - self.fields["n"]

    def spectrum(self, k):
        return self.model.spectrum(k, self.fields)

    def lswt_spectrum(self, k):
        return self.model.spectrum(k)


def hartree_fock(model, T=0.0, N=64, shift=0.5, tol=1e-12, mix=1.0, maxiter=500):
    """Self-consistent Hartree-Fock (quartic HP, order 1/S) mean fields of a collinear Heisenberg model at temperature
    T on an N^d Monkhorst-Pack mesh (shifted by default: no Goldstone mode on the mesh)."""
    k = kmesh(model.b, N, shift)
    f0 = model.mean_fields(k, T)
    f = f0
    conv = False
    for it in range(1, maxiter + 1):
        g = model.mean_fields(k, T, f)
        err = max(np.max(np.abs(g["n"] - f["n"])), np.max(np.abs(g["chi"] - f["chi"]), initial=0.0))
        f = dict(n=(1 - mix) * f["n"] + mix * g["n"], chi=(1 - mix) * f["chi"] + mix * g["chi"])
        if err < tol:
            conv = True
            break
    return HFResult(model, T, f, f0, it, conv, k)


def square_afm(S=0.5, J=1.0, h=0.0):
    """Neel antiferromagnet on the square lattice (lattice constant 1): magnetic cell a1 = (1, 1), a2 = (1, -1),
    A at (0, 0) up, B at (1, 0) down; four bonds per cell."""
    a = [[1.0, 1.0], [1.0, -1.0]]
    bonds = [(0, 1, (0, 0), J), (0, 1, (-1, 0), J), (0, 1, (0, -1), J), (0, 1, (-1, -1), J)]
    return CollinearHeisenberg(a, [1, -1], S, bonds, h, "square-lattice Neel AFM")


def square_fm(S=1.0, J=1.0, h=0.0):
    """Ferromagnet on the square lattice, H = -J sum S.S (J > 0)."""
    return CollinearHeisenberg(np.eye(2), [1], S, [(0, 0, (1, 0), -J), (0, 0, (0, 1), -J)], h, "square FM")


def cubic_fm(S=1.0, J=1.0, h=0.0):
    """Simple-cubic ferromagnet, H = -J sum S.S (J > 0); eps_k = 2JS(3 - cos kx - cos ky - cos kz), D = JS."""
    bonds = [(0, 0, (1, 0, 0), -J), (0, 0, (0, 1, 0), -J), (0, 0, (0, 0, 1), -J)]
    return CollinearHeisenberg(np.eye(3), [1], S, bonds, h, "simple-cubic FM")


# ====================================================================================== 2. four-magnon scattering
class FerromagnetQuartic:
    """One-site Bravais ferromagnet with HP quartic interaction.  bonds: [(delta, J)] each once (delta Cartesian
    vector), H = sum J S_i.S_{i+delta} - h sum S^z (J < 0 ferromagnetic)."""

    def __init__(self, a, S, bonds, h=0.0):
        self.a = np.atleast_2d(np.asarray(a, float))
        self.d = self.a.shape[0]
        self.b = 2 * pi * np.linalg.inv(self.a).T
        self.S, self.h = float(S), float(h)
        self.delta = np.array([np.asarray(d, float) for d, _ in bonds])
        self.Jb = np.array([float(J) for _, J in bonds])
        self.bz_area = abs(np.linalg.det(self.b))

    @classmethod
    def square(cls, S=1.0, J=1.0, h=0.0):
        """H = -J sum S.S, nearest neighbours: eps = 2JS(2 - cos kx - cos ky) + h, D = JS."""
        return cls(np.eye(2), S, [((1, 0), -J), ((0, 1), -J)], h)

    def Jq(self, q):
        q = np.asarray(q, float)
        return 2 * np.tensordot(np.cos(q @ self.delta.T), self.Jb, axes=([-1], [0]))

    def eps(self, k):
        return self.S * (self.Jq(k) - float(np.sum(2 * self.Jb))) + self.h

    def stiffness(self):
        """D with eps = h + D k^2 for small k (cubic symmetry assumed): D = -(S/d) sum_b J_b |delta|^2."""
        return -self.S / self.d * float(np.sum(self.Jb * np.sum(self.delta ** 2, 1)))

    def vertex(self, k1, k2, k3, k4):
        """Symmetrized V(1,2;3,4) of H_4 = (1/N) sum V a^dag_1 a^dag_2 a_3 a_4 (k1 + k2 = k3 + k4)."""
        J = self.Jq
        return 0.5 * (0.5 * (J(k1 - k3) + J(k1 - k4)) - 0.25 * (J(k1) + J(k2) + J(k3) + J(k4)))

    def relaxation_rate(self, k, T, q_patch, kp_patch, chunk=32):
        """1/tau_k (occupation relaxation) in 2D: midpoint rule over q in q_patch, linear triangle method for the
        energy delta over k' in kp_patch.  The patches must hold all thermally relevant q and the whole
        energy-conserving surface in k'."""
        if self.d != 2:
            raise NotImplementedError("relaxation_rate: two dimensions")
        k = np.asarray(k, float)
        ek = self.eps(k)
        Q, wq = q_patch.centers()
        P = kp_patch.vertices()                                  # (m, m, 2)
        cell = kp_patch.area() / kp_patch.n ** 2
        epP = self.eps(P)
        nP = bose(epP, T)
        total = 0.0
        for s in range(0, len(Q), chunk):
            q = Q[s:s + chunk]
            eq = self.eps(q)
            nq = bose(eq, T)
            qp = k[None, None, None, :] + q[:, None, None, :] - P[None]      # q' = k + q - k'
            eqp = self.eps(qp)
            nqp = bose(eqp, T)
            V = self.vertex(P[None], qp, k[None, None, None, :], q[:, None, None, :])
            Bf = nq[:, None, None] * (1 + nP[None] + nqp) - nP[None] * nqp
            f = (ek + eq)[:, None, None] - epP[None] - eqp
            total += float(np.sum(delta_integral(f, V ** 2 * Bf, cell))) * wq
        return 16 * pi * total / self.bz_area ** 2


# ====================================================================================== 3. triangular 120-degree AFM
class TriangularAFM:
    """120-degree Heisenberg AFM on the triangular lattice in the rotating frame [CZ].  H = J sum_<ij> S_i.S_j."""

    a1 = np.array([1.0, 0.0])
    a2 = np.array([0.5, sqrt(3) / 2])
    Q = np.array([4 * pi / 3, 0.0])

    def __init__(self, S=0.5, J=1.0):
        self.S, self.J = float(S), float(J)
        self.b = 2 * pi * np.linalg.inv(np.array([self.a1, self.a2])).T
        self.bz_area = abs(np.linalg.det(self.b))

    # ---------------------------------------------------------------- LSWT
    @staticmethod
    def gamma(k):
        k = np.asarray(k, float)
        x, y = k[..., 0], k[..., 1]
        return (np.cos(x) + 2 * np.cos(x / 2) * np.cos(sqrt(3) / 2 * y)) / 3

    @staticmethod
    def gamma_bar(k):
        k = np.asarray(k, float)
        x, y = k[..., 0], k[..., 1]
        return (np.sin(x) - 2 * np.sin(x / 2) * np.cos(sqrt(3) / 2 * y)) / 3

    def omega(self, k):
        g = self.gamma(k)
        return np.sqrt(np.clip((1 - g) * (1 + 2 * g), 0.0, None))

    def eps(self, k):
        return 3 * self.J * self.S * self.omega(k)

    def AB(self, k):
        g = self.gamma(k)
        return 3 * self.J * self.S * (1 + g / 2), 4.5 * self.J * self.S * g

    def uv(self, k):
        """a_k = u_k b_k + v_k b^dag_-k:  u^2 + v^2 = A/eps, 2uv = B/eps (> 0 for B > 0)."""
        A, B = self.AB(k)
        e = np.sqrt(np.clip(A * A - B * B, 1e-300, None))
        u = np.sqrt(0.5 * (A / e + 1))
        v = np.sign(B) * np.sqrt(np.clip(0.5 * (A / e - 1), 0.0, None))
        return u, v

    def velocities(self):
        """Goldstone velocities of LSWT at k = 0 and at +-Q [CZ Eq. (14)]."""
        JS = self.J * self.S
        return 3 * JS * sqrt(3) / 2, 3 * JS * sqrt(3 / 8)

    def lswt_constants(self, N=600):
        """BZ averages: c_l = <gamma^l/omega> (l = 0, 1, 2) [CZ App. A], ordered-moment reduction dS = <v^2>,
        and the zero-point energy coefficient e1 of E/N = -(3/2) J S^2 [1 + e1/2S] (e1 = 2(1 - <omega>))."""
        k = kmesh(self.b, N, shift=0.5)
        g, w = self.gamma(k), self.omega(k)
        _, v = self.uv(k)
        return dict(c0=np.mean(1 / w), c1=np.mean(g / w), c2=np.mean(g * g / w), dS=np.mean(v * v),
                    e1=2 * (1 - np.mean(w)))

    # ---------------------------------------------------------------- cubic vertex
    def W(self, k):
        return -3j * self.J * sqrt(1.5 * self.S) * self.gamma_bar(k)

    def _c(self, x, y, z):
        """Coefficient of b^dag_x b^dag_y b_z (ordered) in N^1/2 H_3, x + y = z."""
        ux, vx = self.uv(x)
        uy, vy = self.uv(y)
        uz, vz = self.uv(z)
        Ws = lambda p, q: 0.5 * (self.W(p) + self.W(q))
        return (2 * ux * uz * vy * Ws(z, -y) + vx * vy * vz * Ws(-x, -y)
                + ux * uy * uz * np.conj(Ws(x, y)) + 2 * ux * vy * vz * np.conj(Ws(x, -z)))

    def decay_vertex(self, q, p, k):
        """M(q, p; k), p = k - q: H_3 contains N^-1/2 (1/2) M b^dag_q b^dag_p b_k (symmetric in q <-> p)."""
        return self._c(q, p, k) + self._c(p, q, k)

    def cz_vertex(self, q, p, k):
        """Gamma-tilde_1(q, p; k) of [CZ Eq. (22)] (so that |M|^2 = (27/2) J^2 S Gamma-tilde_1^2)."""
        u1, v1 = self.uv(q)
        u2, v2 = self.uv(p)
        u3, v3 = self.uv(k)
        gb = self.gamma_bar
        return (gb(q) * (u1 + v1) * (u2 * u3 + v2 * v3) + gb(p) * (u2 + v2) * (u1 * u3 + v1 * v3)
                - gb(k) * (u3 + v3) * (u1 * v2 + v1 * u2))

    # ---------------------------------------------------------------- decay rate
    def bz_patch(self, n):
        return Patch(np.zeros(2), self.b[0], self.b[1], int(n))

    def decay_rate(self, k, patches=None, n=600, goldstone_cut=1e-6):
        """On-shell Born decay rate Gamma_k (T = 0) = (pi/2)/A_BZ int d^2q |M|^2 delta(eps_k - eps_q - eps_k-q).
        patches: list of Patch covering the decay surface (default: the whole reciprocal cell with n x n cells).
        Mesh points on a Goldstone mode (q or k - q at 0, +-Q: omega < goldstone_cut) are taken off the decay
        surface (a set of measure zero where the vertex diverges as u, v ~ q^-1/2)."""
        k = np.asarray(k, float)
        ek = self.eps(k)
        out = 0.0
        for P in (patches or [self.bz_patch(n)]):
            V = P.vertices()
            p = k[None, None, :] - V
            f = ek - self.eps(V) - self.eps(p)
            M2 = np.abs(self.decay_vertex(V, p, k[None, None, :])) ** 2
            gold = np.minimum(self.omega(V), self.omega(p)) < goldstone_cut
            f = np.where(gold, -abs(ek) - 1.0, f)
            M2 = np.where(gold, 0.0, M2)
            out += delta_integral(f, M2, P.area() / P.n ** 2)
        return 0.5 * pi * out / self.bz_area

    def small_k_patches(self, k, n=400, scale=2.5):
        """Patches for |k| << 1: the magnon decays into one magnon near Q and one near -Q (squares of half-width
        scale |k| around +-Q); a square around k/2 holds the collinear channel (closed here: eps_k is concave)."""
        k = np.asarray(k, float)
        r = scale * float(np.linalg.norm(k))
        return [Patch.square(k / 2, r, n), Patch.square(self.Q, r, n), Patch.square(-self.Q, r, n)]

    def near_Q_patches(self, k, n=400, scale=3.0):
        """Patch for k = Q + dk, |dk| << 1: both products near -Q (3Q is a reciprocal vector) [CZ Sec. IV.A]."""
        k = np.asarray(k, float)
        dk = k - self.Q
        r = scale * float(np.linalg.norm(dk))
        return [Patch.square(-self.Q + dk / 2, r, n)]

    # ---------------------------------------------------------------- decay region
    def decay_map(self, N=120):
        """Lower edge of the two-magnon continuum E_2(k) = min_q (eps_q + eps_k-q) on an N x N mesh of the reciprocal
        cell (unshifted, N divisible by 6 holds Gamma, K and M).  Returns (k (N, N, 2), eps (N, N), E_2 (N, N)):
        magnons decay at T = 0 where E_2 < eps."""
        k = kmesh(self.b, N, shift=0.0).reshape(N, N, 2)
        e = self.eps(k)
        E2 = np.empty_like(e)
        for i in range(N):
            for j in range(N):
                E2[i, j] = np.min(e + np.roll(np.roll(e[::-1, ::-1], i + 1, 0), j + 1, 1))
        return k, e, E2

    def threshold(self, k, N=300):
        """eps_k - min_q (eps_q + eps_k-q) for one k on an N x N mesh (> 0: k can decay)."""
        q = kmesh(self.b, N, shift=0.0)
        return float(self.eps(np.asarray(k, float)) - np.min(self.eps(q) + self.eps(np.asarray(k, float) - q)))


# ====================================================================================== 4. collinear AFM, quartic
def _hp_transverse(i, R, sigma, S, kind="hp"):
    """(S^+, S^-) / sqrt(2S) of site i in cell R (global frame) to order 1/S, as lists of (coefficient, operators); an
    operator is (site, R, dag) of the local boson c_i (a down spin is rotated by pi about x: S^z = -(S - n), the global
    S^+ is the local S^-).  kind hp: Holstein-Primakoff, S^+_loc = (1 - n/4S) c, S^-_loc = c^dag (1 - n/4S);
    dyson: Dyson-Maleev, S^+_loc = (1 - n/2S) c, S^-_loc = c^dag (HKHH Eq. (2.3); not Hermitian)."""
    c, cd = (i, R, False), (i, R, True)
    if kind == "dyson":
        lower = [(1.0, (c,)), (-1.0 / (2 * S), (cd, c, c))]
        upper = [(1.0, (cd,))]
    else:
        lower = [(1.0, (c,)), (-1.0 / (4 * S), (cd, c, c))]          # sqrt(1 - n/2S) c      -> (1 - n/4S) c
        upper = [(1.0, (cd,)), (-1.0 / (4 * S), (cd, cd, c))]        # c^dag sqrt(1 - n/2S)  -> c^dag (1 - n/4S)
    return (lower, upper) if sigma > 0 else (upper, lower)


def _rsub(R1, R2):
    """R1 - R2 for integer cell tuples of any dimension."""
    return tuple(int(x) - int(y) for x, y in zip(R1, R2))


def _mul(A, B):
    return [(a * b, oa + ob) for a, oa in A for b, ob in B]


_PAIRINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))

# process: (sign of k2, sign of k3 in k4 = k1 + s2 k2 + s3 k3, (leg 2, 3, 4 outgoing?), prefactor of the rate)
_PROCESSES = {"2-2": (1, -1, (False, True, True), pi),
              "1-3": (-1, -1, (True, True, True), pi / 3),
              "3-1": (1, 1, (False, False, True), pi)}

def _run_pool(name, ctx, func, jobs, workers):
    """func(job) for every job with the context ctx, on parallel.pmap (kept for callers of the old private helper)."""
    from .. import parallel
    return parallel.pmap(lambda j: func(j, ctx), jobs, workers=workers)


def _pool_rate(job, ctx):
    m, T, kw = ctx
    k, band = job
    return m.relaxation_rate(k, band, T, **kw)


def _pool_rows(ls, ctx):
    m, args = ctx
    return ls, m._rows(ls, *args)


class AntiferromagnetQuartic:
    """Two- or three-dimensional collinear magnet (every site up or down along z) with the quartic Holstein-Primakoff interaction
    in the reduced Bogoliubov basis (module text, section 4).  Built for Neel antiferromagnets (alpha and beta
    magnons); a ferromagnet (all sites up) is a limit, where the 2-2 rate equals FerromagnetQuartic's.
        a      : lattice vectors (rows; 2 x 2, or 3 x 3 for a three-dimensional lattice: Born rates with the linear
                 tetrahedron method; Hartree-Fock, process_matrix and quadratic_model are two-dimensional)
        sigma  : +1 / -1 per site
        S      : spin length
        bonds  : [(i, j, (n1, n2), J, D)], each a term J S_i.S_j + D z.(S_i x S_j) (site j in the cell n1 a1 + n2 a2);
                 a physical bond may be given once, or from both ends with half the values (as the input files)
        K, B   : single-ion K (S^z)^2 and field -B S^z (numbers or one value per site)
        quantum_anisotropy : quadratic part of K (S - n)^2: -K(2S - 1) n (True, exact; models.spins.collinear's
                 default) or -2KS n (False); the quartic part is K c^dag c^dag c c
        positions : site positions (only for quadratic_model)
        vertex : 'hp' (Holstein-Primakoff, Hermitian; default) or 'dyson' (Dyson-Maleev, HKHH): the quartic terms of
                 the scattering vertex (equal on shell); Hartree-Fock always uses the Hermitian HP terms
    Methods: bloch / modes (LSWT), amplitude (four-magnon vertex M), relaxation_rate (Born), process_matrix (grid
    collision operator), hartree_fock (1/S renormalization), quadratic_model (for QKTGrid, grid_states)."""

    def __init__(self, a, sigma, S, bonds, K=0.0, B=0.0, quantum_anisotropy=True, positions=None,
                 name="collinear antiferromagnet", vertex="hp"):
        self.a = np.atleast_2d(np.asarray(a, float))
        if self.a.shape not in ((2, 2), (3, 3)):
            raise ValueError("AntiferromagnetQuartic: two- or three-dimensional lattices (a: 2 x 2 or 3 x 3)")
        self.dim = self.a.shape[0]
        self.b = 2 * pi * np.linalg.inv(self.a).T
        self.bz_area = abs(np.linalg.det(self.b))
        self.cell_area = abs(np.linalg.det(self.a))
        self.sigma = np.asarray(sigma, int)
        if not np.all(np.isin(self.sigma, (-1, 1))):
            raise ValueError("sigma: +1 or -1 per site")
        self.n = len(self.sigma)
        self.eta = self.sigma.astype(float)
        self.n_plus = int(np.sum(self.sigma > 0))
        # quasiparticle S^z of every band (colpa order: particle columns first): alpha -1, beta +1
        self.spin = np.where(np.arange(self.n) < self.n_plus, -1, 1)
        self.S = float(S)
        self.bonds = [(int(i), int(j), tuple(int(x) for x in R), float(J), float(D)) for i, j, R, J, D in bonds]
        if any(len(R) != self.dim for _, _, R, _, _ in self.bonds):
            raise ValueError(f"bonds: cell vectors R with {self.dim} integers")
        self.K = np.broadcast_to(np.asarray(K, float), (self.n,)).copy()
        self.B = np.broadcast_to(np.asarray(B, float), (self.n,)).copy()
        self.quantum_anisotropy = bool(quantum_anisotropy)
        self.positions = np.zeros((self.n, self.dim)) if positions is None else np.asarray(positions, float)
        self.name = name
        self._fast = self.n == 2 and tuple(self.sigma) == (1, -1)
        if vertex not in ("dyson", "hp"):
            raise ValueError("vertex: 'dyson' (Dyson-Maleev) or 'hp' (Holstein-Primakoff)")
        self.vertex = vertex
        self._expand()

    # ---------------------------------------------------------------- constructors
    @classmethod
    def from_config(cls, cfg, vertex="hp"):
        """From an input-file dictionary (collinear [lattice] spins, [[interaction]] heisenberg / dmi, [anisotropy] K,
        [field] Bz): the same bonds and DMI orientations as inputs.config.model_from_config."""
        from ..inputs import config as C
        model = C.model_from_config(cfg)
        eta = np.asarray(model.species.metric, float)
        eta = np.diag(eta) if eta.ndim == 2 else eta
        if model.bdg or not np.allclose(np.abs(eta), 1):
            raise ValueError("AntiferromagnetQuartic.from_config: a collinear model (reduced basis) is needed")
        lat = model.lattice
        m = cfg.get("model", {})
        bonds = []
        for k, it in enumerate(cfg.get("interaction", []), 1):
            kind = it["type"]
            val = float(it["J"] if kind == "heisenberg" else it["D"])
            for i, j, n1, n2, nu in C._bonds(lat, it, k):          # ordered bonds from both ends: weight 1/2
                J, D = (0.5 * val, 0.0) if kind == "heisenberg" else (0.0, 0.5 * val * nu)
                bonds.append((i, j, (n1, n2), J, D))
        K = cfg.get("anisotropy", {}).get("K", 0.0)
        B = cfg.get("field", {}).get("Bz", 0.0)
        return cls(np.array([lat.a1, lat.a2]), np.round(eta).astype(int), float(m.get("S", 1.0)), bonds, K, B,
                   bool(m.get("quantum_anisotropy", True)), positions=lat.sites, name=m.get("name", "model"),
                   vertex=vertex)

    @classmethod
    def honeycomb(cls, S=1.0, J=1.0, D2=0.3, K=-0.1, B=0.0, vertex="hp"):
        """Neel antiferromagnet on the honeycomb lattice of examples/afm_honeycomb.toml (Saez, Qaiumzadeh and Troncoso):
        J1, Kane-Mele NNN DMI D2, single-ion K (S^z)^2, field Bz; nearest-neighbour distance 1."""
        cfg = {"model": {"name": "Neel AFM, honeycomb", "S": S, "quantum_anisotropy": True},
               "lattice": {"a1": [sqrt(3), 0.0], "a2": [sqrt(3) / 2, 1.5], "sites": [[0.0, 0.0], [0.0, -1.0]],
                           "names": ["A", "B"], "spins": [1, -1]},
               "interaction": [{"type": "heisenberg", "J": J, "shell": 1}]
               + ([{"type": "dmi", "D": D2, "shell": 2}] if D2 else []),
               "anisotropy": {"K": K}, "field": {"Bz": B}}
        return cls.from_config(cfg, vertex)

    @classmethod
    def square(cls, S=0.5, J=1.0, K=0.0, B=0.0, vertex="hp"):
        """Neel antiferromagnet on the square lattice (lattice constant 1), magnetic cell a1 = (1, 1), a2 = (1, -1),
        A at (0, 0) up, B at (1, 0) down (as square_afm)."""
        bonds = [(0, 1, R, J, 0.0) for R in ((0, 0), (-1, 0), (0, -1), (-1, -1))]
        return cls([[1.0, 1.0], [1.0, -1.0]], [1, -1], S, bonds, K, B, positions=[[0.0, 0.0], [1.0, 0.0]],
                   name="square-lattice Neel AFM", vertex=vertex)

    @classmethod
    def cubic(cls, S=0.5, J=1.0, K=0.0, B=0.0, vertex="hp"):
        """Neel antiferromagnet on the simple cubic lattice (lattice constant 1, the 'G-type' order of Harris,
        Kumar, Halperin and Hohenberg, PRB 3, 961 (1971)): magnetic (rock-salt) cell a1 = (1, 1, 0), a2 = (0, 1, 1),
        a3 = (1, 0, 1) of volume 2, A at the origin up, B at (1, 0, 0) down; the six bonds of A once each.  LSWT:
        E_k = 6JS sqrt(1 - gamma_k^2), gamma_k = (cos k_x + cos k_y + cos k_z)/3, velocity c = 2 sqrt3 JS."""
        bonds = [(0, 1, R, J, 0.0) for R in ((0, 0, 0), (-1, 1, -1), (0, 1, -1), (-1, 0, 0), (-1, 1, 0), (0, 0, -1))]
        return cls([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]], [1, -1], S, bonds, K, B,
                   positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], name="simple-cubic Neel AFM", vertex=vertex)

    # ---------------------------------------------------------------- Holstein-Primakoff expansion
    def _terms(self, kind):
        """(classical constant, quadratic, quartic terms) in psi operators, Holstein-Primakoff (kind "hp") or
        Dyson-Maleev ("dyson"; same constant and quadratic part)."""
        S, sg = self.S, self.sigma
        terms = {0: [], 2: [], 4: []}
        o = (0,) * self.dim

        def add(c, ops):
            if c != 0 and len(ops) in terms:                  # order S^-1 kept; six-boson terms dropped
                terms[len(ops)].append((c, tuple(ops)))
        for i, j, R, J, D in self.bonds:
            Pi, Mi = _hp_transverse(i, o, sg[i], S, kind)
            Pj, Mj = _hp_transverse(j, R, sg[j], S, kind)
            W = 0.5 * (J + 1j * D)
            for c, ops in _mul(Pi, Mj):                       # W S^+_i S^-_j
                add(2 * S * W * c, ops)
            for c, ops in _mul(Mi, Pj):                       # W* S^-_i S^+_j
                add(2 * S * np.conj(W) * c, ops)
            zz = J * sg[i] * sg[j]                             # J sigma_i sigma_j (S - n_i)(S - n_j)
            ni, nj = ((i, o, True), (i, o, False)), ((j, R, True), (j, R, False))
            add(zz * S * S, ()); add(-zz * S, ni); add(-zz * S, nj); add(zz, ni + nj)
        for i in range(self.n):
            c, cd = (i, o, False), (i, o, True)
            Ki, Bi = self.K[i], self.B[i]
            add(Ki * S * S, ())
            add(-Ki * (2 * S - 1) if self.quantum_anisotropy else -2 * Ki * S, (cd, c))
            add(Ki, (cd, cd, c, c))
            add(-Bi * sg[i] * S, ()); add(Bi * sg[i], (cd, c))
        psi = lambda op: (op[0], op[1], bool(op[2]) ^ bool(sg[op[0]] < 0))
        return (float(np.real(sum(c for c, _ in terms[0]))), [(c, tuple(psi(x) for x in ops)) for c, ops in terms[2]],
                [(c, tuple(psi(x) for x in ops)) for c, ops in terms[4]])

    def _expand(self):
        # Holstein-Primakoff (Hermitian): classical energy per cell, LSWT and the quartic terms of Hartree-Fock
        self.const, self.quad_psi, self.quart_psi = self._terms("hp")
        self.hop0 = {}
        for c, (o1, o2) in self.quad_psi:
            self._add_quad(self.hop0, c, o1, o2)
        vq = self.quart_psi if self.vertex == "hp" else self._terms("dyson")[2]
        # vertex tables: slots (site, cell) and the terms psi_x1 psi_x2 psi^dag_y1 psi^dag_y2 (order irrelevant at
        # tree level), merged
        slots, merged = {}, {}
        sl = lambda op: slots.setdefault((op[0], op[1]), len(slots))
        for c, ops in vq:
            x = sorted(sl(op) for op in ops if not op[2])
            y = sorted(sl(op) for op in ops if op[2])
            if len(x) != 2:
                raise ValueError("a quartic term does not conserve S^z")
            key = (x[0], x[1], y[0], y[1])
            merged[key] = merged.get(key, 0.0) + c
        keys = [kk for kk, v in merged.items() if abs(v) > 1e-14]
        self._tx = np.array(keys, int).reshape(-1, 4)
        self._tg = np.array([merged[kk] for kk in keys], complex)
        inv = sorted(slots, key=slots.get)
        self._slot_site = np.array([s for s, _ in inv], int)
        self._slot_r = np.array([self._rvec(R) for _, R in inv], float).reshape(-1, self.dim)

    def _rvec(self, R):
        """Cartesian vector of the cell R (integer coordinates on the lattice vectors)."""
        return np.asarray(R, float) @ self.a

    def _add_quad(self, hop, c, o1, o2):
        """c o1 o2 (psi operators (site, cell, dag)) into H_2 = sum_k psi^dag_k h(k) psi_k (the c-number of the
        reordering psi_x psi^dag_y = psi^dag_y psi_x + delta eta_x is dropped)."""
        (s1, R1, d1), (s2, R2, d2) = o1, o2
        if d1 and not d2:
            key, a, b = _rsub(R2, R1), s1, s2
        elif d2 and not d1:
            key, a, b = _rsub(R1, R2), s2, s1
        else:
            raise ValueError("a quadratic term does not conserve S^z")
        if key not in hop:
            hop[key] = np.zeros((self.n, self.n), complex)
        hop[key][a, b] += c

    # ---------------------------------------------------------------- LSWT
    def bloch(self, k, hop=None):
        """Reduced Bloch matrix h(k) (..., n, n), H_2 = sum_k psi^dag_k h(k) psi_k (periodic gauge, cell phases)."""
        hop = self.hop0 if hop is None else hop
        k = np.asarray(k, float)
        out = np.zeros(k.shape[:-1] + (self.n, self.n), complex)
        for R, M in hop.items():
            r = self._rvec(R)
            out = out + np.exp(1j * (k @ r))[..., None, None] * M
        return out

    def _diag(self, h):
        """Para-unitary columns t (t^dag eta t = +-1) of K = eta h in colpa order (particle columns L > 0 by decreasing
        L, then the hole columns): (L, t).  Closed form for one up and one down site."""
        if self._fast:
            a, c, b = np.real(h[..., 0, 0]), np.real(h[..., 1, 1]), h[..., 0, 1]
            s, d = 0.5 * (a + c), 0.5 * (a - c)
            w = np.sqrt(np.maximum(s * s - np.abs(b) ** 2, 1e-300))
            u = np.sqrt(0.5 * (s / w + 1))
            t = np.empty(h.shape, complex)
            t[..., 0, 0], t[..., 1, 0] = u, -np.conj(b) * u / (s + w)        # alpha: (u, v)
            t[..., 0, 1], t[..., 1, 1] = -b * u / (s + w), u                  # beta:  (x, y), |x|^2 - |y|^2 = -1
            return np.stack([d + w, d - w], -1), t
        scale = 1.0 + float(np.max(np.abs(h)))
        L, T, _ = colpa_grid(h + 1e-13 * scale * np.eye(self.n), self.eta)
        return L, T * np.sqrt(np.abs(L))[..., None, :]

    def modes(self, p, hop=None):
        """Energies E (..., n) and columns t (..., n_sites, n) of the physical modes at momentum p: alpha bands
        (b < n_plus) the particle columns at p, beta bands the hole columns at -p (E = -L(-p))."""
        p = np.asarray(p, float)
        Lp, tp = self._diag(self.bloch(p, hop))
        if self.n_plus == self.n:
            return Lp, tp
        Lm, tm = self._diag(self.bloch(-p, hop))
        npl = self.n_plus
        return (np.concatenate([Lp[..., :npl], -Lm[..., npl:]], -1),
                np.concatenate([tp[..., :npl], tm[..., npl:]], -1))

    def energies(self, p, hop=None):
        return self.modes(p, hop)[0]

    def quadratic_model(self, name=None):
        """QuadraticModel of the LSWT part (reduced basis, metric diag(sigma)) for QKTGrid and lifetimes.grid_states;
        equal to models.spins.collinear.build_model of the same spin model."""
        if self.dim != 2:
            raise ValueError("quadratic_model: two-dimensional lattices only (QKTGrid is 2D)")
        from ..models.lattice import Lattice
        from ..models.model import QuadraticModel, Species
        lat = Lattice(self.a[0], self.a[1], self.positions)
        eta = np.diag(self.eta)
        sp = Species(statistics="bose", metric=eta, charges={"spin": -eta}, nambu=1.0)
        return QuadraticModel(lattice=lat, hoppings={R: M.copy() for R, M in self.hop0.items()},
                              positions=self.positions.copy(), species=sp, name=name or self.name, bdg=False)

    def bz_patch(self, n):
        """The reciprocal cell centred at Gamma (n x n cells, or n x n x n Box in 3D; midpoints avoid Gamma for even
        n)."""
        if self.dim == 3:
            return Box(-0.5 * self.b.sum(0), self.b[0].copy(), self.b[1].copy(), self.b[2].copy(), int(n))
        return Patch(-0.5 * (self.b[0] + self.b[1]), self.b[0].copy(), self.b[1].copy(), int(n))

    # ---------------------------------------------------------------- the four-magnon vertex
    def _leg(self, t_b, p, band, out):
        """(F, psi): F[..., slot] the factor of every operator slot for a leg (module text), psi = True when the leg
        is taken by a psi (alpha in, beta out), False by a psi^dag."""
        particle = band < self.n_plus
        conj = particle == bool(out)
        c = np.conj(t_b) if conj else t_b
        sgn = -1.0 if out else 1.0
        F = c[..., self._slot_site] * np.exp(1j * sgn * (np.asarray(p, float) @ self._slot_r.T))
        return F, not conj

    def _amplitude(self, legs):
        A = [F for F, ps in legs if ps]
        Cd = [F for F, ps in legs if not ps]
        if len(A) != 2:
            raise ValueError("the process does not conserve S^z (two legs through psi, two through psi^dag)")
        x1, x2, y1, y2 = self._tx.T
        (FA, FB), (FC, FD) = A, Cd
        left = FA[..., x1] * FB[..., x2] + FA[..., x2] * FB[..., x1]
        right = FC[..., y1] * FD[..., y2] + FC[..., y2] * FD[..., y1]
        return (left * right) @ self._tg

    def amplitude(self, ins, outs, hop=None):
        """Four-magnon amplitude M, <out| H_4 |in> = M / N: ins and outs lists of (band, k) (four legs in all; k
        (..., 2) broadcast; momentum conservation mod G is the caller's).  Example: alpha alpha -> alpha alpha,
        amplitude([(0, k1), (0, k2)], [(0, k3), (0, k4)]); alpha beta -> alpha beta with band 1 = beta."""
        legs = []
        for lst, out in ((ins, False), (outs, True)):
            for band, k in lst:
                _, t = self.modes(k, hop)
                legs.append(self._leg(t[..., :, band], k, band, out))
        return self._amplitude(legs)

    def combos(self, process, band):
        """Band triples (b2, b3, b4) allowed by S^z for mode 1 of band `band` in a process '2-2', '1-3' or '3-1'."""
        s2, s3, outs, _ = _PROCESSES[process]
        out = []
        for b2 in range(self.n):
            for b3 in range(self.n):
                for b4 in range(self.n):
                    sp = self.spin[[band, b2, b3, b4]]
                    tot = sp[0] + sum(-x if o else x for x, o in zip(sp[1:], outs))
                    if tot == 0:
                        out.append((b2, b3, b4))
        return out

    # ---------------------------------------------------------------- Born relaxation rate
    def relaxation_rate(self, k, band, T, processes=("2-2", "1-3", "3-1"), q_patch=None, kp_patch=None, n_q=24,
                        n_kp=64, chunk=8, goldstone_cut=1e-6, by_process=False, scale=1.0, bracket="detailed",
                        method="triangle", qgrid=None, workers=None):
        """Born relaxation rate 1/tau of the occupation of mode (band, k) (module text): midpoint rule over k2 in
        q_patch, linear triangle method for the energy delta over k3 in kp_patch (default: the whole reciprocal cell,
        n_q and n_kp cells per side; for low temperatures give patches around the thermal magnons).  The vertex is
        evaluated only on the triangles that the energy shell crosses.  Modes below goldstone_cut (Goldstone points of
        a gapless magnet, a set of measure zero) are left out.  by_process: {'2-2': .., '1-3': .., '3-1': ..}.
        bracket: the statistical factor at the mesh points, 'detailed' (default) prod_in n prod_out (1 + n)
        (1 - e^{-E1/T}), or 'difference' (the forms of the module text); equal on shell, but only the first is
        positive off shell, which the linear interpolation of the triangle method needs near Goldstone modes
        (n ~ T/E).
        method: 'triangle' (default, above) or 'shell' (on-shell quadrature of afm_born_shell via shell_rate, exact
        near collinear kinematics; qgrid: its outer grid, default polar/spherical about the thermal magnons; workers:
        parallel.pmap processes; patches, n_q, n_kp, chunk, bracket do not apply)."""
        if method == "shell":
            r = self.shell_rate(k, band, T, qgrid=qgrid, workers=workers, processes=tuple(processes),
                                by_process=True)
            r = {p: scale * v for p, v in r.items()}
            return r if by_process else float(sum(r.values()))
        if method != "triangle":
            raise ValueError("relaxation_rate: method 'triangle' or 'shell'")
        if self.dim == 3:
            return self._relaxation_rate_3d(k, band, T, processes, q_patch, kp_patch, n_q, n_kp, chunk, goldstone_cut,
                                            by_process, scale, bracket)
        k = np.asarray(k, float)
        qP = q_patch or self.bz_patch(n_q)
        kP = kp_patch or self.bz_patch(n_kp)
        E1, t1 = self.modes(k)
        E1 = float(E1[band])
        F1 = self._leg(t1[:, band], k, band, False)
        Q, wq = qP.centers()
        V = kP.vertices()
        cell = kP.area() / kP.n ** 2
        E3a, t3a = self.modes(V)
        n3a = bose(np.maximum(E3a, 1e-300), T)
        res = {}
        for proc in processes:
            s2, s3, outs, pref = _PROCESSES[proc]
            combos = self.combos(proc, band)
            tot = 0.0
            for s in range(0, len(Q), chunk):
                q = Q[s:s + chunk]
                E2a, t2a = self.modes(q)
                n2a = bose(np.maximum(E2a, 1e-300), T)
                k4 = k + s2 * q[:, None, None, :] + s3 * V[None]
                E4a, t4a = self.modes(k4)
                n4a = bose(np.maximum(E4a, 1e-300), T)
                for b2, b3, b4 in combos:
                    E2 = np.broadcast_to(E2a[:, b2][:, None, None], E4a.shape[:-1])
                    E3 = np.broadcast_to(E3a[..., b3][None], E4a.shape[:-1])
                    E4 = E4a[..., b4]
                    sg = [-1.0 if o else 1.0 for o in outs]
                    f = E1 + sg[0] * E2 + sg[1] * E3 + sg[2] * E4
                    gold = (E2 < goldstone_cut) | (E3 < goldstone_cut) | (E4 < goldstone_cut)
                    c00, c10, c01, c11 = f[:, :-1, :-1], f[:, 1:, :-1], f[:, :-1, 1:], f[:, 1:, 1:]
                    fmin = np.minimum(np.minimum(c00, c10), np.minimum(c01, c11))
                    fmax = np.maximum(np.maximum(c00, c10), np.maximum(c01, c11))
                    cr = (fmin < 0) & (fmax >= 0)
                    vm = np.zeros(f.shape, bool)
                    vm[:, :-1, :-1] |= cr; vm[:, 1:, :-1] |= cr; vm[:, :-1, 1:] |= cr; vm[:, 1:, 1:] |= cr
                    vm &= ~gold
                    g = np.zeros(f.shape)
                    iq, i1, i2 = np.nonzero(vm)
                    if len(iq):
                        F2 = self._leg(t2a[iq, :, b2], q[iq], b2, outs[0])
                        F3 = self._leg(t3a[i1, i2, :, b3], V[i1, i2], b3, outs[1])
                        F4 = self._leg(t4a[iq, i1, i2, :, b4], k4[iq, i1, i2], b4, outs[2])
                        M = self._amplitude([F1, F2, F3, F4])
                        nn = [n2a[iq, b2], n3a[i1, i2, b3], n4a[iq, i1, i2, b4]]
                        nin = [x for x, o in zip(nn, outs) if not o]
                        nout = [x for x, o in zip(nn, outs) if o]
                        fwd = np.prod(nin, 0) * np.prod([1 + x for x in nout], 0)
                        if bracket == "difference":
                            br = fwd - np.prod([1 + x for x in nin], 0) * np.prod(nout, 0)
                        else:                     # equal on shell, positive everywhere (detailed balance)
                            br = fwd * -np.expm1(-E1 / T)
                        g[iq, i1, i2] = np.abs(M) ** 2 * br
                    tot += float(np.sum(delta_integral(f, g, cell))) * wq
            res[proc] = scale * pref * tot / self.bz_area ** 2
        return res if by_process else float(sum(res.values()))

    def shell_rate(self, k, band, T, qgrid=None, workers=None, n_theta=None, n_psi=16, processes=("2-2",),
                   by_process=False, **grid):
        """Born 2-2 relaxation rate of mode (band, k) with the on-shell quadrature of engines.afm_born_shell (the k3
        energy shell integrated exactly, the vertex evaluated on it; converges at low T where the triangle /
        tetrahedron method of relaxation_rate does not, near collinear kinematics).  qgrid: afm_born_shell.QGrid
        (default: polar_q_grid / spherical_q_grid aligned with k, with the velocity c of the lowest band estimated
        from the energy at |k| or 1e-3 along k; options **grid passed on; afm_born_shell.bz_q_grid for the whole
        zone).  processes: '2-2', '1-3', '3-1' (the 1-3 / 3-1 shells of gapped magnets about the minimum of
        E_a(w) + E_b(P - w)).  Same rate as relaxation_rate(..., processes) when both converge."""
        from . import afm_born_shell as AB
        k = np.asarray(k, float)
        if qgrid is None:
            kn = float(np.linalg.norm(k))
            d = k / kn if kn > 0 else np.eye(self.dim)[0]
            h = max(kn, 1e-3)
            c = float(np.min(self.energies(h * d))) / h
            qgrid = (AB.polar_q_grid if self.dim == 2 else AB.spherical_q_grid)(k, T, c, **grid)
        sr = AB.ShellRate(self, n_theta=n_theta or (64 if self.dim == 2 else 16), n_psi=n_psi)
        return sr.rate(k, band, T, qgrid, workers=workers, processes=processes, by_process=by_process)

    def _relaxation_rate_3d(self, k, band, T, processes, q_patch, kp_patch, n_q, n_kp, chunk, goldstone_cut,
                            by_process, scale, bracket):
        """relaxation_rate on a three-dimensional lattice: midpoint rule over k2 in the Box q_patch, linear
        tetrahedron method (delta_integral_3d) for the energy delta over k3 in the Box kp_patch; the vertex is
        evaluated only at the corners of the cells that the energy shell crosses.  Same formulas and options as the
        two-dimensional rate (module text, section 4)."""
        k = np.asarray(k, float)
        qP = q_patch or self.bz_patch(n_q)
        kP = kp_patch or self.bz_patch(n_kp)
        E1, t1 = self.modes(k)
        E1 = float(E1[band])
        F1 = self._leg(t1[:, band], k, band, False)
        Q, wq = qP.centers()
        V = kP.vertices()
        cell = kP.volume() / kP.n ** 3
        E3a, t3a = self.modes(V)
        n3a = bose(np.maximum(E3a, 1e-300), T)
        res = {}
        for proc in processes:
            s2, s3, outs, pref = _PROCESSES[proc]
            combos = self.combos(proc, band)
            tot = 0.0
            for s in range(0, len(Q), chunk):
                q = Q[s:s + chunk]
                E2a, t2a = self.modes(q)
                n2a = bose(np.maximum(E2a, 1e-300), T)
                k4 = k + s2 * q[:, None, None, None, :] + s3 * V[None]
                E4a, t4a = self.modes(k4)
                n4a = bose(np.maximum(E4a, 1e-300), T)
                for b2, b3, b4 in combos:
                    E2 = np.broadcast_to(E2a[:, b2][:, None, None, None], E4a.shape[:-1])
                    E3 = np.broadcast_to(E3a[..., b3][None], E4a.shape[:-1])
                    E4 = E4a[..., b4]
                    sg = [-1.0 if o else 1.0 for o in outs]
                    f = E1 + sg[0] * E2 + sg[1] * E3 + sg[2] * E4
                    gold = (E2 < goldstone_cut) | (E3 < goldstone_cut) | (E4 < goldstone_cut)
                    corners = [f[:, i:i + kP.n, j:j + kP.n, l:l + kP.n] for i in (0, 1) for j in (0, 1) for l in (0, 1)]
                    cr = (np.min(corners, 0) < 0) & (np.max(corners, 0) >= 0)
                    vm = np.zeros(f.shape, bool)
                    for i in (0, 1):
                        for j in (0, 1):
                            for l in (0, 1):
                                vm[:, i:i + kP.n, j:j + kP.n, l:l + kP.n] |= cr
                    vm &= ~gold
                    g = np.zeros(f.shape)
                    iq, i1, i2, i3 = np.nonzero(vm)
                    if len(iq):
                        F2 = self._leg(t2a[iq, :, b2], q[iq], b2, outs[0])
                        F3 = self._leg(t3a[i1, i2, i3, :, b3], V[i1, i2, i3], b3, outs[1])
                        F4 = self._leg(t4a[iq, i1, i2, i3, :, b4], k4[iq, i1, i2, i3], b4, outs[2])
                        M = self._amplitude([F1, F2, F3, F4])
                        nn = [n2a[iq, b2], n3a[i1, i2, i3, b3], n4a[iq, i1, i2, i3, b4]]
                        nin = [x for x, o in zip(nn, outs) if not o]
                        nout = [x for x, o in zip(nn, outs) if o]
                        fwd = np.prod(nin, 0) * np.prod([1 + x for x in nout], 0)
                        if bracket == "difference":
                            br = fwd - np.prod([1 + x for x in nin], 0) * np.prod(nout, 0)
                        else:
                            br = fwd * -np.expm1(-E1 / T)
                        g[iq, i1, i2, i3] = np.abs(M) ** 2 * br
                    tot += float(np.sum(delta_integral_3d(f, g, cell))) * wq
            res[proc] = scale * pref * tot / self.bz_area ** 2
        return res if by_process else float(sum(res.values()))

    def rates(self, ks, bands, T, workers=None, **kw):
        """relaxation_rate of many modes (ks (P, 2), bands (P,)), in parallel over `workers` processes
        (qinetic.parallel.pmap; None: QKT_WORKERS / SLURM_CPUS_PER_TASK, else serial)."""
        jobs = [(np.asarray(k, float), int(b)) for k, b in zip(ks, bands)]
        return np.array(_run_pool("rate", (self, T, kw), _pool_rate, jobs, workers))

    def point_group(self, tol=1e-9, n_test=6):
        """Rotations R (multiples of 60 and 90 degrees) that leave every band energy and |M|^2 of random 2-2
        processes invariant: then 1/tau(b, R k) = 1/tau(b, k)."""
        if self.dim != 2:
            raise NotImplementedError("point_group: two-dimensional lattices")
        rng = np.random.default_rng(2024)
        q = rng.uniform(-3.0, 3.0, (16, 2))
        E0 = self.energies(q)
        k1, k2, k3 = (rng.uniform(-3.0, 3.0, (n_test, 2)) for _ in range(3))
        k4 = k1 + k2 - k3
        ops = []
        for nrot in (4, 6):
            for j in range(nrot):
                c, s = np.cos(2 * pi * j / nrot), np.sin(2 * pi * j / nrot)
                R = np.array([[c, -s], [s, c]])
                if any(np.allclose(R, R0) for R0 in ops):
                    continue
                if not np.allclose(self.energies(q @ R.T), E0, atol=tol * (1 + np.max(np.abs(E0)))):
                    continue
                good = True
                for b in range(self.n):
                    for b2, b3, b4 in self.combos("2-2", b):
                        m0 = np.abs(self.amplitude([(b, k1), (b2, k2)], [(b3, k3), (b4, k4)])) ** 2
                        m1 = np.abs(self.amplitude([(b, k1 @ R.T), (b2, k2 @ R.T)], [(b3, k3 @ R.T),
                                                                                       (b4, k4 @ R.T)])) ** 2
                        good &= bool(np.allclose(m0, m1, rtol=1e-8, atol=1e-10 * (1 + np.max(m0))))
                if good:
                    ops.append(R)
        return ops

    # ---------------------------------------------------------------- collision operator on grid states
    def _grid_setup(self, st, T, processes):
        """Per-state data of lifetimes.grid_states (reduced basis, the model's columns) for the grid operator."""
        N1, N2, ik, nb = st.grid
        B = np.array(st.recip, float)
        particle = nb < self.n_plus
        kg = np.where(particle[:, None], st.k, -st.k)                           # the grid point of every state
        c = np.linalg.solve(B.T, kg.T).T * [N1, N2]
        i = np.c_[ik // N2, ik % N2]
        sh = np.mod(c - i + 1e-7, 1.0) - 1e-7
        if np.max(np.abs(sh - sh[0])) > 1e-6 or abs(2 * sh[0, 0] - round(2 * sh[0, 0])) > 1e-6 \
                or abs(sh[0, 0] - sh[0, 1]) > 1e-6:
            raise ValueError("grid operator: a grid with shift 0 or 1/2 (states of one grid) is needed")
        shift = float(np.round(sh[0, 0] * 2) / 2)
        j = np.where(particle[:, None], i, -i - int(round(2 * shift)))            # momentum index of the mode
        j = np.c_[j[:, 0] % N1, j[:, 1] % N2]
        look = np.full((self.n, N1 * N2), -1)
        look[nb, j[:, 0] * N2 + j[:, 1]] = np.arange(st.P)
        t = st.col
        Fin = np.empty((st.P, len(self._slot_site)), complex)
        Fout = np.empty_like(Fin)
        for b in range(self.n):
            sel = nb == b
            if np.any(sel):
                Fin[sel] = self._leg(t[sel], st.k[sel], b, False)[0]
                Fout[sel] = self._leg(t[sel], st.k[sel], b, True)[0]
        return dict(N=(N1, N2), j=j, look=look, Fin=Fin, Fout=Fout, nb=nb, n=bose(st.E, T), shift=shift,
                    processes=processes)

    def _rows(self, ls, st, D, sigma, cutoff, adaptive, pv):
        """Rows ls of the (unsymmetrized) process matrix: every process seen from mode l (module text)."""
        N1, N2 = D["N"]
        Ntot = float(N1 * N2)
        j, look, nb, n, E = D["j"], D["look"], D["nb"], D["n"], st.E
        out = np.zeros((len(ls), st.P))
        byband = [np.flatnonzero(nb == b) for b in range(self.n)]
        for r, l in enumerate(ls):
            for proc in D["processes"]:
                s2, s3, outs, pref = _PROCESSES[proc]
                off = int(round(D["shift"] * (s2 + s3)))
                e = [-1.0 if o else 1.0 for o in outs]
                for b2, b3, b4 in self.combos(proc, int(nb[l])):
                    I2, I3 = byband[b2], byband[b3]
                    if len(I2) == 0 or len(I3) == 0:
                        continue
                    j1 = (j[l, 0] + s2 * j[I2, 0][:, None] + s3 * j[I3, 0][None, :] + off) % N1
                    j2 = (j[l, 1] + s2 * j[I2, 1][:, None] + s3 * j[I3, 1][None, :] + off) % N2
                    f4 = look[b4, j1 * N2 + j2]
                    ok = f4 >= 0
                    fi = np.where(ok, f4, 0)
                    dE = E[l] + e[0] * E[I2][:, None] + e[1] * E[I3][None, :] + e[2] * E[fi]
                    if adaptive is None:
                        sg = sigma
                    else:
                        tot = pv[l] + pv[I2][:, None, :] + pv[I3][None, :, :] + pv[fi]
                        p2 = np.sum(pv ** 2, axis=1)
                        D2 = 4 * (p2[l] + p2[I2][:, None] + p2[I3][None, :] + p2[fi]) - np.sum(tot ** 2, axis=-1)
                        sg = np.maximum(adaptive * np.sqrt(np.maximum(D2, 0.0) / 6.0), sigma)
                    ok &= np.abs(dE) < cutoff * sg
                    a2, a3 = np.nonzero(ok)
                    if len(a2) == 0:
                        continue
                    g2, g3, g4 = I2[a2], I3[a3], fi[a2, a3]
                    s = sg if np.ndim(sg) == 0 else sg[a2, a3]
                    M2 = np.empty(len(g2))
                    for c0 in range(0, len(g2), 100000):                  # bounded memory
                        cs = slice(c0, c0 + 100000)
                        legs = [(D["Fin"][l], nb[l] < self.n_plus)]
                        for idx, o, b in ((g2[cs], outs[0], b2), (g3[cs], outs[1], b3), (g4[cs], outs[2], b4)):
                            legs.append(((D["Fout"] if o else D["Fin"])[idx], (b < self.n_plus) != o))
                        M2[cs] = np.abs(self._amplitude(legs)) ** 2
                    dl = np.exp(-0.5 * (dE[a2, a3] / s) ** 2) / (np.sqrt(2 * np.pi) * s)
                    nn = [n[g2], n[g3], n[g4]]
                    fw, bw = n[l] * np.ones(len(g2)), (1 + n[l]) * np.ones(len(g2))
                    for x, o in zip(nn, outs):
                        fw = fw * ((1 + x) if o else x)
                        bw = bw * (x if o else (1 + x))
                    Kp = (pref / Ntot ** 2) * M2 * dl * np.sqrt(fw * bw)
                    out[r, l] += Kp.sum()
                    for idx, ee in ((g2, e[0]), (g3, e[1]), (g4, e[2])):
                        out[r] += ee * np.bincount(idx, Kp, st.P)
        return out

    def process_matrix(self, st, T, sigma, cutoff=5.0, adaptive=None, processes=("2-2", "1-3", "3-1"), workers=None,
                       block=16, return_asymmetry=False, rows=None):
        """C = sum_p P_p e_p e_p^T on lifetimes.grid_states of quadratic_model() (all four modes among the states;
        mode 4 by momentum conservation on the grid): e = +1 for the incoming and -1 for the outgoing modes, P the
        golden-rule rate 2 pi |M/N|^2 delta (Gaussian of width sigma, or adaptive as FourMagnonChannel) times the
        geometric mean of the forward and backward equilibrium fluxes.  2-2 processes conserve the alpha and beta
        numbers and the crystal momentum, 1-3 / 3-1 the momentum and S^z.  Rows are built from every mode's own
        perspective (each with its own counting factor), then symmetrized; return_asymmetry gives max|C - C^T| /
        max|C| before the symmetrization (a check of the counting).  rows (state indices): only those rows, as built
        (len(rows), P), not symmetrized: slices for separate jobs; stacked in state order they give C before the
        symmetrization."""
        if st.grid is None or not st.bogoliubov:
            raise ValueError("process_matrix: lifetimes.grid_states of quadratic_model() (Bogoliubov states)")
        D = self._grid_setup(st, T, processes)
        pv = None
        if adaptive is not None:
            N1, N2 = D["N"]
            b1, b2 = st.recip
            pv = np.c_[st.v @ np.asarray(b1) / N1, st.v @ np.asarray(b2) / N2]
        idx = np.arange(st.P) if rows is None else np.asarray(rows, dtype=int)
        blocks = [idx[s:s + block] for s in range(0, len(idx), block)]
        parts = _run_pool("rows", (self, (st, D, float(sigma), float(cutoff), adaptive, pv)), _pool_rows, blocks,
                          workers)
        K = np.zeros((st.P, st.P))
        for ls, part in parts:
            K[ls] = part
        if rows is not None:
            return K[idx]
        asym = float(np.max(np.abs(K - K.T)) / max(np.max(np.abs(K)), 1e-300))
        K = 0.5 * (K + K.T)
        return (K, asym) if return_asymmetry else K

    # ---------------------------------------------------------------- Hartree-Fock
    def correlations(self, k, T, hop=None):
        """C(k) = <psi_k psi^dag_k> (Nk, n, n) in the Gaussian state of h(k) (hop) at temperature T."""
        L, t = self._diag(self.bloch(k, hop))
        occ = np.where(L > 0, 1 + bose(np.abs(L), T), bose(np.abs(L), T))
        return (t * occ[..., None, :]) @ np.conj(np.swapaxes(t, -1, -2))

    def _expect(self, k, C):
        """<o1 o2> for psi operators from C(k) on the mesh k (cached real-space correlators)."""
        cache = {}

        def G(s, t, R):
            key = (s, t, R)
            if key not in cache:
                r = self._rvec(R)
                cache[key] = complex(np.mean(np.exp(1j * (k @ r)) * C[:, s, t]))
            return cache[key]

        def pair(o1, o2):
            (s1, R1, d1), (s2, R2, d2) = o1, o2
            if not d1 and d2:                                  # <psi_x psi^dag_y>
                return G(s1, s2, _rsub(R1, R2))
            if d1 and not d2:                                  # <psi^dag_x psi_y> = <psi_y psi^dag_x> - delta eta
                return G(s2, s1, _rsub(R2, R1)) - (self.eta[s1] if (s1 == s2 and R1 == R2) else 0.0)
            return 0.0                                         # <psi psi> = 0 (S^z)
        return pair

    def energy(self, k, C, quartic=True):
        """<H> per magnetic cell in the Gaussian state with correlations C(k) on the mesh k: classical + <H_2>
        (+ <H_4> by Wick's theorem)."""
        pair = self._expect(k, C)
        E = self.const + sum(c * pair(*ops) for c, ops in self.quad_psi)
        if quartic:
            for c, ops in self.quart_psi:
                E += c * sum(pair(ops[a], ops[b]) * pair(ops[cc], ops[d]) for (a, b), (cc, d) in _PAIRINGS)
        return float(np.real(E))

    def hf_hoppings(self, k, C):
        """Quadratic form of the Hartree-Fock (Wick) decoupling of H_4 added to the LSWT one: {R: (n, n)}."""
        pair = self._expect(k, C)
        hop = {R: M.copy() for R, M in self.hop0.items()}
        for c, ops in self.quart_psi:
            for (a, b), (cc, d) in _PAIRINGS:
                e_ab, e_cd = pair(ops[a], ops[b]), pair(ops[cc], ops[d])
                if e_cd != 0:
                    self._add_quad(hop, c * e_cd, ops[a], ops[b])
                if e_ab != 0:
                    self._add_quad(hop, c * e_ab, ops[cc], ops[d])
        return hop

    def hartree_fock(self, T=0.0, N=64, shift=0.5, tol=1e-12, mix=1.0, maxiter=500):
        """Self-consistent Hartree-Fock (order 1/S) quadratic form at temperature T on an N x N mesh (shifted: no
        Goldstone point).  Returns AFMHFResult."""
        k = kmesh(self.b, N, shift)
        C0 = self.correlations(k, T)
        hop = self.hf_hoppings(k, C0)
        conv, it = False, 0
        for it in range(1, maxiter + 1):
            new = self.hf_hoppings(k, self.correlations(k, T, hop))
            keys = set(hop) | set(new)
            z = np.zeros((self.n, self.n))
            err = max(float(np.max(np.abs(new.get(R, z) - hop.get(R, z)))) for R in keys)
            hop = {R: (1 - mix) * hop.get(R, z) + mix * new.get(R, z) for R in keys}
            if err < tol:
                conv = True
                break
        C = self.correlations(k, T, hop)
        return AFMHFResult(self, T, hop, self.energy(k, C), self.energy(k, C0, quartic=False),
                           self.energy(k, C0), it, conv)


@dataclass
class AFMHFResult:
    """Hartree-Fock result of AntiferromagnetQuartic: renormalized quadratic form hop, energies per magnetic cell
    (energy: self-consistent <H>; lswt_energy: classical + zero point; first_order: <H> in the LSWT state, the
    1/S-expansion value E_cl + E_1 + E_2)."""
    model: AntiferromagnetQuartic
    T: float
    hop: dict
    energy: float
    lswt_energy: float
    first_order: float
    iterations: int
    converged: bool

    def spectrum(self, k):
        return self.model.energies(k, self.hop)

    def lswt_spectrum(self, k):
        return self.model.energies(k)


def wigner_seitz_fold(k, b):
    """Fold Cartesian k into the Wigner-Seitz cell of the reciprocal lattice b (rows)."""
    k = np.asarray(k, float)
    best = k.copy()
    for m1 in (-2, -1, 0, 1, 2):
        for m2 in (-2, -1, 0, 1, 2):
            c = k - m1 * b[0] - m2 * b[1]
            sel = np.linalg.norm(c, axis=-1) < np.linalg.norm(best, axis=-1) - 1e-12
            best = np.where(sel[..., None], c, best)
    return best


__all__ = ["bose", "colpa", "kmesh", "Patch", "delta_integral", "Box", "delta_integral_3d", "CollinearHeisenberg", "HFResult", "hartree_fock",
           "square_afm", "square_fm", "cubic_fm", "FerromagnetQuartic", "TriangularAFM", "wigner_seitz_fold",
           "AntiferromagnetQuartic", "AFMHFResult"]
