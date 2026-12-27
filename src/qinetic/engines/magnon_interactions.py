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


__all__ = ["bose", "colpa", "kmesh", "Patch", "delta_integral", "CollinearHeisenberg", "HFResult", "hartree_fock",
           "square_afm", "square_fm", "cubic_fm", "FerromagnetQuartic", "TriangularAFM", "wigner_seitz_fold"]
