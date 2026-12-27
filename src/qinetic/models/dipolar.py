"""
Magnetic dipole-dipole interaction in linear spin-wave theory: Ewald-summed lattice tensors in 3D (bulk) and for
films (2D-periodic lattices with any number of layers), added to the bilinear spin Hamiltonian.

Spin Hamiltonian (package conventions: each pair once, energies in the model's unit, lengths in the lattice unit l):

    H_dip = (1/2) sum_{i != j} S_i^T X_ij S_j,    X_ij = E_d T(r_j - r_i),    T(r) = (1 - 3 r^ r^) / r^3 = -grad grad (1/r),

with the dipolar energy scale E_d = mu_0 (g mu_B)^2 / (4 pi l^3) (dipolar_energy_scale).  It is a bilinear exchange
tensor of infinite range, so it enters the Holstein-Primakoff expansion exactly as the bond tensors of
models/spins/noncollinear.py, but through its Bloch sum

    T_ij(k) = sum_R' T(r_j + R - r_i) e^{i k.R}          (periodic gauge, R = cell of site j, r = 0 excluded),

computed by Ewald summation (convergence parameter eta; results independent of it to round-off):

  3D (bulk_tensor, Bravais lattice a1, a2, a3 with a basis; Born and Huang 1954; Cohen and Keffer, Phys. Rev. 99, 1128
  (1955)):  T = real + reciprocal + self,
      real  : sum_R e^{ik.R} [1 B(r) - r r C(r)],   B = [erfc(eta r) + (2 eta r/sqrt pi) e^{-eta^2 r^2}] / r^3,
              C = [3 erfc(eta r) + (2 eta r/sqrt pi)(3 + 2 eta^2 r^2) e^{-eta^2 r^2}] / r^5      (r = rho + R)
      recip : (4 pi / v) sum_G e^{-i Q.rho} Q Q / Q^2 e^{-Q^2/4 eta^2},   Q = k + G,   rho = r_j - r_i
      self  : -(4 eta^3 / 3 sqrt pi) 1   for i = j.
  The G = 0 term at k = 0 is non-analytic (its limit k -> 0 is 4 pi k^ k^ / v): it is the shape (demagnetizing) term of
  the uniform state, (4 pi / v) N with the demagnetizing tensor N of the sample (argument `demag`; tr N = 1; sphere
  N = 1/3, film with normal z N = diag(0, 0, 1)).  For a cubic Bravais lattice T(k -> 0) = (4 pi / v)(k^ k^ - 1/3)
  (Lorentz field), and the uniform mode follows Kittel's formula.

  Films (film_tensor, 2D lattice a1, a2 in the plane, sites at heights z; Parry, Surf. Sci. 49, 433 (1975); the
  film sums of Kreisel, Sauli, Bartosch and Kopietz, EPJ B 71, 59 (2009), Appendix): the same real-space part, and
  the 2D Fourier transform of erf(eta r)/r at height z,
      F(Q, z) = (pi/Q) [f+ + f-],   f+- = e^{+-Qz} erfc(Q/2 eta +- eta z),
      recip : (1/A) sum_G e^{-i Q.rho} [Q_a Q_b F (in plane),  i Q_a dF/dz (a = x, y with z),  -d^2F/dz^2 (zz)],
              dF/dz = pi (f+ - f-),  d^2F/dz^2 = pi Q (f+ + f-) - 4 sqrt(pi) eta e^{-Q^2/4 eta^2 - eta^2 z^2},
  with A the cell area and z = z_j - z_i.  At Q = 0 only the zz part survives, +4 sqrt(pi) eta e^{-eta^2 z^2} / A:
  a film has no shape ambiguity, its demagnetizing field (N_zz = 1 for many layers) comes out of the sums.

Linear spin waves.  With the local triads n^a_i of noncollinear.py (n^1 = e^-/sqrt2, n^2 = e^+/sqrt2, n^3 = e^3) and
calX^{ab}_ij(k) = n^a_i . X_ij(k) . n^b_j, the quadratic Hamiltonian H2 = sum_k [a^dag M a + (1/2)(a^dag P a^dag
+ h.c.)] gets

    M_ij(k) += S calX^{21}_ij(k) - delta_ij S sum_l calX^{33}_il(0),        P_ij(k) += S calX^{22}_ij(k),

the k-space form of noncollinear._add_bonds (tensor_bdg; tested against it on a truncated tensor).  The BdG matrix is
[[M(k), P(k)], [P(k)^dag, M(-k)^T]] (metric diag(1, -1), nambu = 1/2), so add_dipolar returns a model the engines and
qinetic.analysis.bec use as any other (its H(k) is a function, the Bloch table is None: velocities by finite
differences).  The classical order must stay a stationary point with the dipolar field: checked (in-plane
magnetization of a film along a lattice axis, out-of-plane magnetization, any collinear order of a Bravais stack).

Continuum closed forms (thin-film limit), all frequencies as energies (h = gamma mu_0 H_int, w_M = gamma mu_0 M_s =
4 pi E_d S / v, w_ex k^2 = exchange energy, E = w_ex k^2 near k = 0):
  * Kittel (uniform mode of an ellipsoid, M along z): sqrt([h + w_M (N_x - N_z)][h + w_M (N_y - N_z)]); film:
    in plane sqrt(h (h + w_M)), perpendicular h - w_M (kittel);
  * bulk spin waves (Herring and Kittel, Phys. Rev. 81, 869 (1951)): sqrt((h_i + w_ex k^2)(h_i + w_ex k^2 + w_M
    sin^2 theta_k)), h_i = h - N_z w_M (herring_kittel);
  * Damon and Eshbach, J. Phys. Chem. Solids 19, 308 (1961), surface mode of a film (no exchange):
    sqrt(h (h + w_M) + (w_M^2/4)(1 - e^{-2kd})) (damon_eshbach);
  * Kalinikos and Slavin, J. Phys. C 19, 7013 (1986), lowest mode n = 0 with unpinned surface spins (Eq. 45 there):
    w^2 = (h + w_ex k^2)(h + w_ex k^2 + w_M F_00),  F_00 = P + sin^2 theta [1 - P(1 + cos^2 phi)
          + w_M P (1 - P) sin^2 phi / (h + w_ex k^2)],   P = 1 - (1 - e^{-kd}) / kd,
    theta: angle of M from the film normal, phi: angle between k and the in-plane M (kalinikos_slavin).  phi = 0 is
    the backward-volume (BV) geometry: its frequency first falls below the Kittel value and, with exchange, has two
    degenerate minima at +-k_min along M (the condensation points of magnon BEC in YIG films, Demokritov et al.,
    Nature 443, 430 (2006)); phi = 90 deg is the Damon-Eshbach geometry.  backward_volume_minimum gives +-k_min,
    E_min and the pocket masses of Eq. 45; pocket gives the same from a lattice model (bdg_energies).
"""
import numpy as np
from scipy.special import erfc, erfcx

from ..units import MU_B, HPLANCK
from .model import QuadraticModel

MU0 = 1.25663706212e-6                                        # vacuum permeability, N/A^2 (CODATA 2018)
SQPI = np.sqrt(np.pi)

__all__ = ["MU0", "dipolar_energy_scale", "bulk_tensor", "film_tensor", "direct_tensor", "square_lattice_sum",
           "tensor_bdg", "bulk_ferromagnet", "bdg_energies", "minimum_along", "add_dipolar", "film_ferromagnet", "dipolar_field", "kittel", "herring_kittel",
           "damon_eshbach", "kalinikos_slavin", "backward_volume_minimum", "pocket", "yig_film", "YIG"]


# ======================================================================================== energy scales and units
def dipolar_energy_scale(length_m, g=2.0, energy_J=HPLANCK * 1e9):
    """E_d = mu_0 (g mu_B)^2 / (4 pi l^3) in units of energy_J (default h x 1 GHz) for the lattice length unit l
    (metres).  The dipolar coupling of two moments g mu_B S at distance r l is E_d S^2 (1 - 3 cos^2) / r^3."""
    return MU0 * (g * MU_B) ** 2 / (4 * np.pi * length_m ** 3) / energy_J


def omega_M(Ed, S, cell_volume=1.0):
    """w_M = mu_0 M_s g mu_B = 4 pi E_d S / v (v: volume per spin in lattice units)."""
    return 4 * np.pi * Ed * S / cell_volume


# ======================================================================================== Ewald sums
def _real_part(k, rho3, cells, a_cart, eta, exclude_origin):
    """sum_R e^{i k.R} [1 B(r) - r r C(r)], r = rho3 + R (R = cells @ a_cart).  k: (nk, d)."""
    Rc = cells @ a_cart                                       # (nR, dim of the lattice)
    r = np.zeros((len(cells), 3))
    r[:, :Rc.shape[1]] = Rc
    r = r + rho3
    rn = np.linalg.norm(r, axis=1)
    keep = rn > 1e-12 if exclude_origin else np.ones(len(rn), bool)
    keep &= rn < 7.0 / eta
    if not np.any(keep):
        return np.zeros((len(k), 3, 3), complex)
    r, rn, Rc = r[keep], rn[keep], Rc[keep]
    x = eta * rn
    g = 2 * x / SQPI * np.exp(-x * x)
    ec = erfc(x)
    B = (ec + g) / rn ** 3
    C = (3 * ec + g * (3 + 2 * x * x)) / rn ** 5
    T = B[:, None, None] * np.eye(3) - C[:, None, None] * r[:, :, None] * r[:, None, :]
    ph = np.exp(1j * (k @ Rc.T))                              # (nk, nR)
    return np.einsum("kr,rab->kab", ph, T)


def _cells(a_cart, rmax):
    """Integer cell vectors n (n . a within rmax of the origin, with a margin)."""
    dim = a_cart.shape[0]
    B = 2 * np.pi * np.linalg.inv(a_cart @ a_cart.T) @ a_cart          # rows: reciprocal-like (a_i . b_j = 2pi d_ij)
    nmax = [int(np.ceil(rmax * np.linalg.norm(B[i]) / (2 * np.pi))) + 1 for i in range(dim)]
    grids = np.meshgrid(*[np.arange(-m, m + 1) for m in nmax], indexing="ij")
    n = np.stack([g.ravel() for g in grids], 1).astype(float)
    keep = np.linalg.norm(n @ a_cart, axis=1) <= rmax + 1e-9
    return n[keep]


def _reciprocal(a_cart):
    """Reciprocal vectors b_i (rows), a_i . b_j = 2 pi delta_ij (a_cart: rows a_i in the lattice's own dimension)."""
    return 2 * np.pi * np.linalg.inv(a_cart).T


def _unique_displacements(pos):
    """Unique displacement vectors r_j - r_i of the basis (n, 3): (unique (m, 3), index (n, n))."""
    d = pos[None, :, :] - pos[:, None, :]
    key = np.round(d.reshape(-1, 3), 9)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    return uniq, inv.reshape(len(pos), len(pos))


def bulk_tensor(k, avec, basis=None, eta=None, demag=None, tol_exp=7.0):
    """Ewald-summed dipolar tensor of a 3D lattice, T_ij(k) = sum_R' T(r_j + R - r_i) e^{ik.R}  (units 1/l^3).

    k      : (nk, 3) or (3,) wave vectors
    avec   : (3, 3) rows a1, a2, a3
    basis  : (n, 3) site positions (default one site at 0)
    demag  : (3, 3) demagnetizing tensor used for the G = 0 term at k = 0 (default 0: 'tin foil', i.e. the internal
             field of a sample whose surface charges are screened; give N of the sample for the uniform mode)
    Returns (nk, n, n, 3, 3) complex."""
    k = np.atleast_2d(np.asarray(k, float))
    A = np.asarray(avec, float)
    pos = np.zeros((1, 3)) if basis is None else np.atleast_2d(np.asarray(basis, float))
    v = abs(np.linalg.det(A))
    eta = (np.pi ** 1.5 / v) ** (1 / 3) if eta is None else float(eta)      # balances the two sums
    cells = _cells(A, tol_exp / eta + np.max(np.linalg.norm(pos[:, None] - pos[None], axis=2)))
    Bv = _reciprocal(A)
    gmax = 2 * eta * tol_exp + np.max(np.linalg.norm(k, axis=1))
    G = _cells(Bv, gmax) @ Bv
    N = np.zeros((3, 3)) if demag is None else np.asarray(demag, float)
    uniq, inv = _unique_displacements(pos)
    out = np.zeros((len(uniq), len(k), 3, 3), complex)
    for u, rho in enumerate(uniq):
        origin = np.allclose(rho, 0)
        D = _real_part(k, rho, cells, A, eta, exclude_origin=origin)
        Q = k[:, None, :] + G[None, :, :]                                  # (nk, nG, 3)
        Q2 = np.sum(Q * Q, -1)
        zero = Q2 < 1e-24
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(zero, 0.0, np.exp(-Q2 / (4 * eta * eta)) / Q2)
        ph = np.exp(-1j * (Q @ rho))
        D = D + 4 * np.pi / v * np.einsum("kg,kga,kgb->kab", w * ph, Q, Q)
        if np.any(zero):                                                   # k = 0, G = 0: the shape term
            D = D + (4 * np.pi / v) * np.any(zero, axis=1)[:, None, None] * N
        if origin:
            D = D - 4 * eta ** 3 / (3 * SQPI) * np.eye(3)
        out[u] = D
    return np.transpose(out[inv], (2, 0, 1, 3, 4))


def film_tensor(k, a1, a2, pos, eta=None, tol_exp=7.0):
    """Ewald-summed dipolar tensor of a film: a 2D lattice (a1, a2 in the xy plane) with basis sites at positions
    pos (n, 3) = (x, y, z) (any number of layers; z normal to the film).
        T_ij(k) = sum_R' T(r_j + R - r_i) e^{ik.R}  (units 1/l^3),  k: (nk, 2) in-plane wave vectors.
    Returns (nk, n, n, 3, 3) complex.  See the module docstring for the formulas."""
    k = np.atleast_2d(np.asarray(k, float))
    a = np.array([a1, a2], float)[:, :2]
    pos = np.atleast_2d(np.asarray(pos, float))
    if pos.shape[1] == 2:
        pos = np.column_stack([pos, np.zeros(len(pos))])
    Acell = abs(np.linalg.det(a))
    eta = np.sqrt(np.pi / Acell) if eta is None else float(eta)
    Bv = _reciprocal(a)
    gmax = 2 * eta * tol_exp + np.max(np.linalg.norm(k, axis=1))
    G = _cells(Bv, gmax) @ Bv
    uniq, inv = _unique_displacements(pos)
    rin = np.max(np.linalg.norm(uniq[:, :2], axis=1))
    cells = _cells(a, tol_exp / eta + rin)
    out = np.zeros((len(uniq), len(k), 3, 3), complex)
    Q = k[:, None, :] + G[None, :, :]                                      # (nk, nG, 2)
    Qn = np.linalg.norm(Q, axis=-1)
    zero = Qn < 1e-12
    Qs = np.where(zero, 1.0, Qn)
    u = Qs / (2 * eta)
    for m, rho in enumerate(uniq):
        z = rho[2]
        origin = np.allclose(rho, 0)
        D = _real_part(k, rho, cells, a, eta, exclude_origin=origin) if abs(z) < tol_exp / eta \
            else np.zeros((len(k), 3, 3), complex)
        E = np.exp(-u * u - (eta * z) ** 2)
        xp, xm = u + eta * z, u - eta * z
        with np.errstate(over="ignore", invalid="ignore"):
            fp = np.where(xp >= 0, E * erfcx(np.maximum(xp, 0)), np.exp(np.minimum(Qs * z, 0)) * erfc(xp))
            fm = np.where(xm >= 0, E * erfcx(np.maximum(xm, 0)), np.exp(np.minimum(-Qs * z, 0)) * erfc(xm))
        F = np.where(zero, 0.0, np.pi / Qs * (fp + fm))
        dF = np.where(zero, 0.0, np.pi * (fp - fm))
        d2F = np.where(zero, 0.0, np.pi * Qs * (fp + fm)) - 4 * SQPI * eta * np.exp(-u * u * (~zero) - (eta * z) ** 2)
        ph = np.exp(-1j * (Q @ rho[:2])) / Acell                           # (nk, nG)
        R = np.zeros((len(k), 3, 3), complex)
        R[:, :2, :2] = np.einsum("kg,kga,kgb->kab", ph * F, Q, Q)
        R[:, :2, 2] = 1j * np.einsum("kg,kga->ka", ph * dF, Q)
        R[:, 2, :2] = R[:, :2, 2]
        R[:, 2, 2] = -np.sum(ph * d2F, axis=1)
        D = D + R
        if origin:
            D = D - 4 * eta ** 3 / (3 * SQPI) * np.eye(3)
        out[m] = D
    return np.transpose(out[inv], (2, 0, 1, 3, 4))


def direct_tensor(k, a1, a2, pos, rmax):
    """Plain truncated sum sum_{|r| < rmax} T(r) e^{ik.R} of a film (slow; for tests of film_tensor)."""
    k = np.atleast_2d(np.asarray(k, float))
    a = np.array([a1, a2], float)[:, :2]
    pos = np.atleast_2d(np.asarray(pos, float))
    n = len(pos)
    cells = _cells(a, rmax + 2 * np.max(np.linalg.norm(pos[:, :2], axis=1)))
    Rc = cells @ a
    out = np.zeros((len(k), n, n, 3, 3), complex)
    for i in range(n):
        for j in range(n):
            r = np.column_stack([Rc + pos[j, :2] - pos[i, :2], np.full(len(Rc), pos[j, 2] - pos[i, 2])])
            rn = np.linalg.norm(r, axis=1)
            keep = (rn > 1e-12) & (rn < rmax)
            rr, rnn = r[keep], rn[keep]
            T = np.eye(3)[None] / rnn[:, None, None] ** 3 - 3 * rr[:, :, None] * rr[:, None, :] / rnn[:, None, None] ** 5
            out[:, i, j] = np.einsum("kr,rab->kab", np.exp(1j * (k @ Rc[keep].T)), T)
    return out


def square_lattice_sum():
    """sum'_R 1/|R|^3 of the unit square lattice = 4 zeta(3/2) beta(3/2) = 9.0336217...  (Dirichlet beta via Hurwitz
    zeta: beta(s) = 4^-s [zeta(s, 1/4) - zeta(s, 3/4)]; Zucker, J. Phys. A 7, 1568 (1974))."""
    from scipy.special import zeta
    beta = 4 ** -1.5 * (zeta(1.5, 0.25) - zeta(1.5, 0.75))
    return float(4 * zeta(1.5) * beta)


# ======================================================================================== spin waves
def tensor_bdg(Xk, Xmk, X0, nv, S):
    """BdG matrices (nk, 2n, 2n) of the bilinear term (1/2) sum S_i^T X_ij S_j from its Bloch sums Xk = X(k),
    Xmk = X(-k) and X0 = X(0) ((nk or 1, n, n, 3, 3)) and the spherical triads nv (n, 3, 3) (noncollinear.spherical):
        M = S calX^21(k) - delta S sum_l calX^33(0),  P = S calX^22(k),  H = [[M(k), P(k)], [P(k)^dag, M(-k)^T]]."""
    def cal(X):
        return np.einsum("iax,kijxy,jby->kijab", nv, X, nv)
    cJ, cJm, c0 = cal(Xk), cal(Xmk), cal(X0)
    n = nv.shape[0]
    diag = -S * np.sum(c0[0, :, :, 2, 2], axis=1)
    M = S * cJ[..., 1, 0] + np.diag(diag)[None]
    Mm = S * cJm[..., 1, 0] + np.diag(diag)[None]
    P = S * cJ[..., 1, 1]
    H = np.zeros((len(Xk), 2 * n, 2 * n), complex)
    H[:, :n, :n] = M
    H[:, :n, n:] = P
    H[:, n:, :n] = np.conj(np.transpose(P, (0, 2, 1)))
    H[:, n:, n:] = np.transpose(Mm, (0, 2, 1))
    return H


def bulk_ferromagnet(k, avec, S, Ed, h, m=(0.0, 0.0, 1.0), demag=None, exchange=None, eta=None):
    """Magnon energies of a 3D Bravais ferromagnet (one spin per cell) magnetized along m by the field h (energy),
    with the Ewald dipolar tensor of bulk_tensor (shape term `demag` at k = 0) and an optional exchange dispersion
    exchange(k) -> energies (e.g. |J| S sum_a 2 (1 - cos k_a) for nearest neighbours of a simple-cubic lattice).
    Returns E(k) (nk,): the positive eigenvalue of eta H(k) of the 2 x 2 BdG problem."""
    from .spins import noncollinear as NC
    k = np.atleast_2d(np.asarray(k, float))
    nv = NC.spherical(np.asarray(m, float))[None]
    Xk = Ed * bulk_tensor(k, avec, eta=eta, demag=demag)
    X0 = Ed * bulk_tensor(np.zeros((1, 3)), avec, eta=eta, demag=demag)
    H = tensor_bdg(Xk, np.conj(Xk), X0, nv, S)
    ex = np.zeros(len(k)) if exchange is None else np.asarray(exchange(k), float)
    H[:, 0, 0] += h + ex
    H[:, 1, 1] += h + ex
    ev = np.linalg.eigvals(np.diag([1.0, -1.0])[None] @ H).real
    return ev.max(axis=1)


def bdg_energies(model, k):
    """Positive magnon energies of a stable BdG model at the k points k (..., 2), sorted: with H = K K^dag (Cholesky),
    the eigenvalues of the Hermitian K^dag eta K are those of eta H (Colpa), +-E."""
    H = model.H(np.asarray(k, float))
    n = H.shape[-1] // 2
    eta = np.r_[np.ones(n), -np.ones(n)]
    K = np.linalg.cholesky(H)
    A = np.einsum("...ji,j,...jk->...ik", np.conj(K), eta, K)
    ev = np.linalg.eigvalsh(A)
    return ev[..., n:]


def minimum_along(model, direction, kmax, n=60, band=0, tol=1e-10):
    """Minimum of band `band` along k = s * direction, 0 < s < kmax: a scan on n points refined by a bounded scalar
    minimization.  Returns (k_min, E_min) (k_min = s at the minimum)."""
    from scipy.optimize import minimize_scalar
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    s = np.linspace(kmax / n, kmax, n)
    E = bdg_energies(model, s[:, None] * d)[:, band]
    i = int(np.argmin(E))
    lo, hi = s[max(i - 1, 0)], s[min(i + 1, n - 1)]
    r = minimize_scalar(lambda x: bdg_energies(model, (x * d)[None])[0, band], bounds=(lo, hi), method="bounded",
                        options=dict(xatol=tol * kmax))
    return float(r.x), float(r.fun)


def dipolar_field(model, Ed, eta=None):
    """Classical gradient of the dipolar energy, g_i = S^2 sum_j X_ij(0) n_j (n x 3), for the stationarity check."""
    lat = model.lattice
    pos = np.column_stack([lat.sites, lat.z])
    X0 = Ed * film_tensor(np.zeros((1, 2)), lat.a1, lat.a2, pos, eta)[0].real
    S = model.classical["S"]
    return S ** 2 * np.einsum("ijab,jb->ia", X0, model.directions)


def add_dipolar(model, Ed, eta=None, tol=1e-6, chunk=256):
    """The model with the dipolar interaction X_ij = E_d T_ij (film_tensor of the lattice with the site heights
    lat.z) added to its spin Hamiltonian.  model: a BdG spin model of noncollinear.build_model (or of an input file
    with a non-collinear order or [layers]).  Ed: mu_0 (g mu_B)^2 / (4 pi l^3) in the model's energy unit
    (dipolar_energy_scale).  Raises ValueError if the order is no longer a classical stationary point.
    The returned model computes H(k) on the fly (Bloch table None); extra['dipolar'] = dict(Ed, eta)."""
    from .spins import noncollinear as NC
    if not model.bdg or model.directions is None or model.classical is None:
        raise ValueError("add_dipolar: a BdG spin model (noncollinear.build_model) is needed")
    lat, cl, dirs = model.lattice, model.classical, model.directions
    S = cl["S"]
    pos = np.column_stack([lat.sites, lat.z])
    g = NC.classical_field(lat, dirs, cl["bonds"], S, cl["K"], cl["axes"], cl["B"]) + dipolar_field(model, Ed, eta)
    t = g - np.sum(g * dirs, 1)[:, None] * dirs
    torque = float(np.max(np.linalg.norm(t, axis=1)) / max(np.max(np.linalg.norm(g, axis=1)), 1e-300))
    if torque > tol:
        raise ValueError(f"add_dipolar: the order is not a classical stationary point with the dipolar field "
                         f"(relative torque {torque:.3g}); relax the directions or rotate the magnetization")
    nv = np.array([NC.spherical(d) for d in dirs])
    X0 = Ed * film_tensor(np.zeros((1, 2)), lat.a1, lat.a2, pos, eta)
    H0 = model.H

    def Hd(k):
        k = np.asarray(k, float)
        shp = k.shape[:-1]
        kk = k.reshape(-1, 2)
        out = np.empty((len(kk), 2 * lat.n, 2 * lat.n), complex)
        for s in range(0, len(kk), chunk):
            q = kk[s:s + chunk]
            Xk = Ed * film_tensor(q, lat.a1, lat.a2, pos, eta)
            Xmk = np.conj(Xk)                                   # X(R) real: X(-k) = X(k)^*
            out[s:s + chunk] = tensor_bdg(Xk, Xmk, X0, nv, S)
        return out.reshape(shp + (2 * lat.n, 2 * lat.n))

    new = QuadraticModel(lattice=lat, hoppings=dict(model.hoppings), positions=model.positions,
                         species=model.species, name=model.name + " + dipolar", bdg=True, directions=dirs,
                         classical=cl, light=model.light, extra=dict(model.extra, dipolar=dict(Ed=Ed, eta=eta)))
    new["H"] = lambda k: H0(k) + Hd(k)
    return new


def film_ferromagnet(L, S, J, Jz=None, m=(1.0, 0.0, 0.0), B=0.0, Ed=0.0, a=1.0, c=None, K=None, axes=None,
                     eta=None, name=None):
    """Simple-cubic ferromagnetic film of L square-lattice layers (lattice constant a in plane, c between layers),
    nearest-neighbour exchange J (package convention +J S_i.S_j: ferromagnetic J < 0; Jz between layers, default J),
    all spins along m, field B (energy, along m, or a 3-vector), optional single-ion K_i (S.u)^2, and the dipolar
    interaction of strength Ed (add_dipolar; 0: none).  The film normal is z; layer l at height (l - (L-1)/2) c."""
    from .lattice import Lattice
    from .spins import noncollinear as NC
    c = a if c is None else c
    Jz = J if Jz is None else Jz
    m = np.asarray(m, float) / np.linalg.norm(m)
    lat = Lattice([a, 0.0], [0.0, a], np.zeros((L, 2)), names=[f"L{l}" for l in range(L)],
                  z=(np.arange(L) - (L - 1) / 2) * c, layer=np.arange(L))
    bonds = []
    for l in range(L):
        for R in ((1, 0), (0, 1)):
            bonds += [NC.Bond(l, l, R, J * np.eye(3)), NC.Bond(l, l, (-R[0], -R[1]), J * np.eye(3))]
        if l + 1 < L:
            bonds += [NC.Bond(l, l + 1, (0, 0), Jz * np.eye(3)), NC.Bond(l + 1, l, (0, 0), Jz * np.eye(3))]
    Bv = np.asarray(B, float)
    Bv = np.outer(np.ones(L), Bv * m if Bv.ndim == 0 else Bv)
    model = NC.build_model(lat, np.tile(m, (L, 1)), S, bonds, K=K, axes=axes, B=Bv,
                           name=name or f"ferromagnetic film, {L} layers")
    return add_dipolar(model, Ed, eta) if Ed else model


# ======================================================================================== continuum closed forms
def kittel(h, wM, N=(0.0, 0.0, 1.0)):
    """Uniform-mode (Kittel) frequency of an ellipsoid magnetized along z by the external field h (energy units),
    demagnetizing factors N = (N_x, N_y, N_z):  sqrt([h + wM (N_x - N_z)][h + wM (N_y - N_z)]).
    In-plane magnetized film (normal along a transverse axis, N_x = 1): sqrt(h (h + wM)); perpendicular film
    (N_z = 1): h - wM; sphere: h."""
    Nx, Ny, Nz = N
    return np.sqrt((h + wM * (Nx - Nz)) * (h + wM * (Ny - Nz)))


def herring_kittel(k, theta_k, h, wM, wex, Nz=0.0):
    """Bulk dipole-exchange spin waves (Herring and Kittel 1951; Holstein and Primakoff 1940):
    sqrt((h_i + wex k^2)(h_i + wex k^2 + wM sin^2 theta_k)), h_i = h - Nz wM, theta_k the angle between k and M."""
    hi = h - Nz * wM + wex * np.asarray(k) ** 2
    return np.sqrt(hi * (hi + wM * np.sin(theta_k) ** 2))


def damon_eshbach(k, d, h, wM):
    """Damon-Eshbach surface mode of an in-plane magnetized film of thickness d, k perpendicular to M, no exchange:
    sqrt(h (h + wM) + (wM^2 / 4)(1 - e^{-2 |k| d}))."""
    return np.sqrt(h * (h + wM) + 0.25 * wM ** 2 * (1 - np.exp(-2 * np.abs(k) * d)))


def kalinikos_slavin(k, d, h, wM, wex=0.0, phi=0.0, theta=np.pi / 2):
    """Lowest (n = 0, unpinned) dipole-exchange mode of a film, Kalinikos and Slavin 1986 (Eq. 45):
    w^2 = (h + wex k^2)(h + wex k^2 + wM F_00),
    F_00 = P + sin^2 theta [1 - P (1 + cos^2 phi) + wM P (1 - P) sin^2 phi / (h + wex k^2)],  P = 1 - (1 - e^{-kd})/kd.
    theta: angle of M from the film normal (pi/2: in plane); phi: angle between k and M (0: backward volume,
    pi/2: Damon-Eshbach).  At k = 0 (P = 0) the in-plane film gives Kittel's sqrt(h (h + wM))."""
    k = np.abs(np.asarray(k, float))
    x = k * d
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.where(x < 1e-8, x / 2, 1 - (-np.expm1(-x)) / np.where(x == 0, 1, x))
    hk = h + wex * k ** 2
    F = P + np.sin(theta) ** 2 * (1 - P * (1 + np.cos(phi) ** 2) + wM * P * (1 - P) * np.sin(phi) ** 2 / hk)
    return np.sqrt(hk * (hk + wM * F))


def _ks_xy(kx, ky, d, h, wM, wex):
    """Kalinikos-Slavin n = 0 frequency (in-plane M along x) at the Cartesian in-plane wave vector (kx, ky)."""
    return kalinikos_slavin(np.hypot(kx, ky), d, h, wM, wex, phi=np.arctan2(ky, kx))


def backward_volume_minimum(d, h, wM, wex, rel_step=3e-3):
    """The two minima +-k_min of the backward-volume branch (k along the in-plane M) of the Kalinikos-Slavin n = 0
    mode, and the parabolic pocket around each: E = E_min + (k_x - k_min)^2 / 2 m_x + k_y^2 / 2 m_y (hbar = 1, k in the
    units of 1/d).  The dipolar term lowers the frequency below Kittel's as k grows (the dynamic surface charges
    weaken), exchange raises it as wex k^2: the minimum (the condensation points of magnon BEC in YIG films, Demokritov
    et al., Nature 443, 430 (2006)).  Masses by central differences (relative step rel_step).
    Returns dict(k_min, E_min, E_kittel, depth = E_kittel - E_min, m_x, m_y)."""
    from scipy.optimize import minimize_scalar
    f = lambda k: kalinikos_slavin(k, d, h, wM, wex, phi=0.0)
    ks = np.geomspace(1e-5 / d, 1e3 / d, 2000)
    i = int(np.argmin(f(ks)))
    if i == 0 or i == len(ks) - 1:
        raise ValueError("backward_volume_minimum: no minimum at finite k (exchange too strong or no field)")
    r = minimize_scalar(f, bounds=(ks[i - 1], ks[i + 1]), method="bounded", options=dict(xatol=1e-14 * ks[i]))
    k0, E0 = float(r.x), float(r.fun)
    s = rel_step * k0
    mx = s * s / float(_ks_xy(k0 + s, 0, d, h, wM, wex) - 2 * E0 + _ks_xy(k0 - s, 0, d, h, wM, wex))
    my = s * s / float(_ks_xy(k0, s, d, h, wM, wex) - 2 * E0 + _ks_xy(k0, -s, d, h, wM, wex))
    Ek = float(kittel(h, wM, (0.0, 1.0, 0.0)))
    return dict(k_min=k0, E_min=E0, E_kittel=Ek, depth=Ek - E0, m_x=mx, m_y=my)


def pocket(model, kmax, direction=(1.0, 0.0), band=0, rel_step=3e-3, n=60):
    """Minimum of the lattice band `band` along `direction` (minimum_along) and the parabolic pocket around it:
    masses along and across the direction by central differences of bdg_energies (relative step rel_step).
    Returns dict(k_min, E_min, m_par, m_perp)."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    e = np.array([-d[1], d[0]])
    k0, E0 = minimum_along(model, d, kmax, n=n, band=band)
    s = rel_step * k0
    pts = np.array([(k0 + s) * d, (k0 - s) * d, k0 * d + s * e, k0 * d - s * e, k0 * d])
    E = bdg_energies(model, pts)[:, band]
    return dict(k_min=k0, E_min=float(E[4]), m_par=float(s * s / (E[0] - 2 * E[4] + E[1])),
                m_perp=float(s * s / (E[2] - 2 * E[4] + E[3])))


# ======================================================================================== YIG in lattice form
# Kreisel, Sauli, Bartosch and Kopietz, EPJ B 71, 59 (2009), Sec. 2: simple-cubic lattice a = 12.376 A, 4 pi M_s =
# 1750 G, g = 2 (mu = 2 mu_B, gamma = mu/hbar = 2.803 MHz/Oe), exchange stiffness rho_ex / mu = 5.17e-13 Oe m^2,
# spin per cell S = M_s a^3 / mu = 14.2.
YIG = dict(a=12.376e-10, fourpiMs_G=1750.0, g=2.0, rho_over_mu_Oe_m2=5.17e-13)


def yig_film(d_m, H_Oe, cell=1, material=YIG, fourpiMs_G=None):
    """Lattice parameters of a YIG film (energies in GHz, i.e. h x 1 GHz; lengths in units of the cell edge l).

    d_m   : film thickness (m);  H_Oe : in-plane field (Oe);  cell : coarse-graining factor (cells of cell^3 YIG
            unit cells: l = cell a, spin per cell S cell^3, the exchange J scaled so that the stiffness rho_ex is
            kept; the micromagnetic discretization, exact for k l << 1)
    Returns dict(L, l (m), S, J (package convention, ferromagnetic < 0), Ed, h, wM, wex (GHz per (1/l)^2), d (in l),
    gamma (GHz/Oe)), with h = gamma H, wM = gamma 4 pi M_s = 4 pi Ed S, wex = rho_ex / h_GHz / l^2 = |J| S."""
    p = dict(material)
    if fourpiMs_G is not None:
        p["fourpiMs_G"] = fourpiMs_G
    mu = p["g"] * MU_B
    gamma = mu / HPLANCK * 1e-4 / 1e9                          # GHz per Oe (h f = mu B, 1 Oe = 1e-4 T in vacuum)
    l = cell * p["a"]
    Ms = p["fourpiMs_G"] / (4 * np.pi) * 1e3                   # A/m (1 G of 4 pi M = 1e3/(4 pi) A/m)
    S = Ms * l ** 3 / mu
    Ed = dipolar_energy_scale(l, p["g"])
    L = int(round(d_m / l))
    wex = p["rho_over_mu_Oe_m2"] * gamma / l ** 2              # rho_ex k^2 in GHz with k in 1/l
    J = -wex / S                                               # sc lattice: E = 2|J|S sum(1 - cos) ~ |J| S k^2
    return dict(L=L, l=l, S=S, J=J, Ed=Ed, h=gamma * H_Oe, wM=4 * np.pi * Ed * S, wex=wex, d=L * 1.0, gamma=gamma,
                fourpiMs_G=p["fourpiMs_G"])
