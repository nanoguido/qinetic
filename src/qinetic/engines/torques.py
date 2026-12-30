"""
Spin-orbit torques, Edelstein effects and spin/orbital Hall conductivities of electrons: linear response of an
operator A (spin density, orbital angular momentum density, spin or orbital current) to a uniform electric field,
for quadratic fermion Hamiltonians H(k) in any dimension (2D lattices of the package, 3D tight-binding tables,
continuum k.p models).

LINEAR RESPONSE (relaxation-time kinetic equation for the density matrix, clean limit)
------------------------------------------------------------------------------------
A particle of charge q in the field E feels H' = -q E.r.  The density matrix rho = rho_0 + rho_1 obeys the kinetic
equation  d rho/dt + (i/hbar)[H, rho] = -(rho - rho_0)_diag / tau  (intraband relaxation); to first order in E
(hbar = 1, H_a = dH/dk_a, epsilon_n, |n> eigenpairs of H(k)):
    intraband (Boltzmann, Drude):  rho_1,nn = -q tau E.H_nn f'(eps_n)
    interband (intrinsic):          rho_1,nm = i q E.H_nm (f_n - f_m) / (eps_n - eps_m)^2           (n != m)
so that  delta<A> = sum_k Tr[A rho_1]  splits into
    Boltzmann  chi_A^B = -q tau  sum_k sum_n A_nn (E.H)_nn f'(eps_n)                         (odd in tau, ~ 1/Gamma)
    intrinsic  chi_A^I = 2 q     sum_k sum_n f_n sum_{m != n} Im[A_nm (E.H)_mn] / (eps_n - eps_m)^2   (tau^0)
The intrinsic term is the Berry-curvature-like ("Kubo interband") formula of Kurebayashi et al., Nat. Nanotech. 9,
211 (2014) (Methods) and of Li, Gao, Zarbo, Vyborny, Wang, Garate, Dogan, Cejchan, Sinova, Jungwirth and Manchon,
PRB 91, 134402 (2015), Eqs. 5-6; with A = q H_x it is the anomalous Hall conductivity sigma_xy = -(q^2/hbar)
sum_k f_n Omega_n (Xiao, Chang and Niu, RMP 82, 1959 (2010)), and with A a spin/orbital current it is the
intrinsic spin/orbital Hall conductivity (Sinova et al., PRL 92, 126603 (2004); Go, Jo, Kim and Lee, PRL 121, 086602
(2018), Eq. 2).  Electrons: q = -e (default charge = -1, e = 1).
Broadened variant (constant Gamma = hbar / 2 tau, T = 0; Li et al. 2015 Eqs. 5-6):
    intraband  +(q / pi) sum A_nn (E.H)_nn Gamma^2 / ((mu - eps_n)^2 + Gamma^2)^2          (-> chi^B as Gamma -> 0)
    interband   2 q sum f_n Im[A_nm (E.H)_mn] ((eps_n - eps_m)^2 - Gamma^2) / ((eps_n - eps_m)^2 + Gamma^2)^2.

OPERATORS
---------
Spin s = sigma/2 (units of hbar) of a basis orbital x spin (index = 2 orbital + spin): spin_operators(n_orb).
Orbital angular momentum of p orbitals (p_x, p_y, p_z): (L_k)_ij = -i eps_kij (units of hbar) (Go et al. 2018,
Supplement Eq. S11); embedded in an (s, p_x, p_y, p_z) basis by p_orbital_operators.  Currents of an operator X:
J^X_b = (1/2){X, v_b} with v_b = H_b (conventional currents, as in Sinova et al. 2004 and Go et al. 2018).

SPIN-ORBIT TORQUE
-----------------
Exchange coupling H_xc = Delta sigma.m: the electron spin obeys d<sigma>/dt = 2 Delta m x <sigma> + ..., so the
angular momentum per area and time handed to the magnet is
    T = -Delta m x delta<sigma>      (code units: energy per area; delta<sigma> = 2 delta<s>)
(Manchon and Zhang, PRB 78, 212405 (2008); Manchon et al., RMP 91, 035004 (2019)).  It is decomposed as
    T = tau_FL m x e + tau_DL m x (e x m),        e = z x E/|E|   (field-like, damping-like)
by torque_components.  For the 2D Rashba ferromagnet the Boltzmann part is field-like (~ tau) and the intrinsic part
damping-like (~ tau^0): rashba_closed_forms gives both for m = z (checks: Manchon and Zhang 2008 in the Boltzmann
limit; Kurebayashi et al. 2014 intrinsic damping-like torque -> e alpha m_e / 2 pi independent of Delta for
Delta >> alpha k_F; Edelstein, Solid State Commun. 73, 233 (1990) for Delta = 0).

MODELS
------
BlochTable(hoppings {R: matrix}, lattice vectors): any dimension, exact velocities H_a = sum_R i R_a H_R e^{ik.R}.
from_quadratic(model): a 2D QuadraticModel of the package (positions in the gauge, models/quadratic.py).
Continuum models: rashba_ferromagnet (H = k^2/2m + alpha (sigma_x k_y - sigma_y k_x) + Delta sigma.m),
orbital_rashba (H = k^2/2m + alpha (L_x k_y - L_y k_x), p orbitals; Park, Kim and Han, PRL 107, 156803 (2011);
Go, Hanke, Buhl, Freimuth, Bihlmayer, Lee, Mokrousov and Bluegel, Sci. Rep. 7, 46742 (2017)).
go2018_sp_cubic: the s + p simple-cubic model of Go, Jo, Kim and Lee (2018) with SOC alpha_so L.sigma.
"""
from dataclasses import dataclass, field

import numpy as np

from .. import parallel

__all__ = ["BlochTable", "ContinuumModel", "from_quadratic", "rashba_ferromagnet", "rashba_lattice",
           "orbital_rashba", "go2018_sp_cubic", "spin_operators", "p_matrices", "p_orbital_operators",
           "bz_grid", "polar_grid", "fermi", "fermi_derivative", "response", "density",
           "chemical_potential", "spin_orbit_torque", "torque_components", "rashba_fermi_momenta",
           "rashba_closed_forms", "hall_units_si", "PAULI"]

PAULI = (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex))


# ====================================================================================== occupations
def fermi(e, mu, T):
    """Fermi-Dirac occupation (T = 0: step, 1/2 at e = mu)."""
    x = np.asarray(e, float) - mu
    if T <= 0:
        return np.where(x < 0, 1.0, np.where(x > 0, 0.0, 0.5))
    return 0.5 * (1.0 - np.tanh(0.5 * x / T))


def fermi_derivative(e, mu, T):
    """df/de = -1 / (4 T cosh^2((e - mu) / 2T))  (needs T > 0)."""
    if T <= 0:
        raise ValueError("fermi_derivative needs T > 0 (or use gamma= for a Lorentzian Fermi surface)")
    x = 0.5 * (np.asarray(e, float) - mu) / T
    return -1.0 / (4 * T * np.cosh(np.clip(x, -350, 350)) ** 2)


# ====================================================================================== models
class BlochTable:
    """H(k) = sum_R H_R e^{i k.R} in any dimension; R = sum_i n_i a_i (Cartesian lattice vectors `vectors`, rows).
    Orbitals sit at the cell origin (periodic gauge = position-including gauge)."""

    def __init__(self, hoppings, vectors, name="tight-binding model"):
        self.vectors = np.atleast_2d(np.asarray(vectors, float))
        self.dim = self.vectors.shape[1]
        keys = list(hoppings)
        self.R = np.array([np.asarray(n, float) @ self.vectors for n in keys])          # (nR, dim)
        self.mats = np.array([np.asarray(hoppings[n], complex) for n in keys])         # (nR, d, d)
        self.d = self.mats.shape[1]
        self.name = name
        H0 = self.H(np.zeros(self.dim))
        if not np.allclose(H0, H0.conj().T):
            raise ValueError("BlochTable: hoppings are not Hermitian (give both R and -R)")

    @property
    def reciprocal(self):
        return 2 * np.pi * np.linalg.inv(self.vectors).T

    def _phase(self, k):
        return np.exp(1j * np.einsum("...i,ri->...r", np.asarray(k, float), self.R))

    def H(self, k):
        return np.einsum("...r,rab->...ab", self._phase(k), self.mats)

    def dH(self, k):
        ph = self._phase(k)
        return [np.einsum("...r,rab->...ab", ph * (1j * self.R[:, a]), self.mats) for a in range(self.dim)]


@dataclass
class ContinuumModel:
    """k.p model: H(k) and dH(k) as callables of k (..., dim)."""
    H: object
    dH: object
    dim: int
    d: int
    name: str = "continuum model"
    extra: dict = field(default_factory=dict)


class _QuadraticAdapter:
    """A 2D QuadraticModel (number conserving) seen as a Bloch model with exact covariant velocities."""

    def __init__(self, model):
        from .kinetic import bloch_derivative
        if model.bdg:
            raise ValueError("from_quadratic: number-conserving fermion models only")
        self.model, self._bd = model, bloch_derivative
        self.dim, self.d = 2, model.dim if hasattr(model, "dim") else model.H(np.zeros(2)).shape[-1]
        self.name = model.name
        lat = model.lattice
        self.vectors = np.array([lat.a1, lat.a2], float)
        self.pos = np.asarray(model.positions, float)

    @property
    def reciprocal(self):
        return 2 * np.pi * np.linalg.inv(self.vectors).T

    def H(self, k):
        return self.model.H(np.asarray(k, float))

    def dH(self, k):
        return [self._bd(self.model.bloch_table, self.model.lattice, self.pos, np.asarray(k, float), (a,))
                for a in (0, 1)]


def from_quadratic(model):
    """Adapter for a QuadraticModel of the package (models/quadratic.py, statistics 'fermi', no pairing)."""
    return _QuadraticAdapter(model)


def rashba_ferromagnet(alpha, Delta, m=(0.0, 0.0, 1.0), mass=0.5):
    """2D Rashba ferromagnet (Manchon and Zhang 2008): H = k^2/2m + alpha (sigma_x k_y - sigma_y k_x) + Delta sigma.m
    (hbar = 1; mass = 1/2 means k^2).  Basis (up, down)."""
    sx, sy, sz = PAULI
    m = np.asarray(m, float) / np.linalg.norm(m)
    Hm = Delta * (m[0] * sx + m[1] * sy + m[2] * sz)

    def H(k):
        k = np.asarray(k, float)
        kx, ky = k[..., 0, None, None], k[..., 1, None, None]
        return (kx ** 2 + ky ** 2) / (2 * mass) * np.eye(2) + alpha * (sx * ky - sy * kx) + Hm

    def dH(k):
        k = np.asarray(k, float)
        kx, ky = k[..., 0, None, None], k[..., 1, None, None]
        return [kx / mass * np.eye(2) - alpha * sy, ky / mass * np.eye(2) + alpha * sx]

    return ContinuumModel(H, dH, 2, 2, "Rashba ferromagnet", dict(alpha=alpha, Delta=Delta, m=m, mass=mass))


def rashba_lattice(t=1.0, lam=0.3, Delta=0.5, m=(0.0, 0.0, 1.0)):
    """Square-lattice Rashba ferromagnet: H = -2t (cos kx + cos ky) + lam (sigma_x sin ky - sigma_y sin kx)
    + Delta sigma.m (a = 1).  Near the band bottom it is rashba_ferromagnet with mass 1/2t and alpha = lam."""
    sx, sy, sz = PAULI
    m = np.asarray(m, float) / np.linalg.norm(m)
    hop = {(0, 0): Delta * (m[0] * sx + m[1] * sy + m[2] * sz)}
    # sin k = (e^{ik} - e^{-ik}) / 2i
    for n, S, sgn in (((1, 0), sy, -1.0), ((0, 1), sx, +1.0)):
        M = -t * np.eye(2) + sgn * lam * S / 2j
        hop[n] = M
        hop[(-n[0], -n[1])] = M.conj().T
    return BlochTable(hop, np.eye(2), "square-lattice Rashba ferromagnet")


def p_matrices():
    """Orbital angular momentum of (p_x, p_y, p_z), units of hbar: (L_k)_ij = -i eps_kij."""
    L = np.zeros((3, 3, 3), complex)
    for k in range(3):
        for i in range(3):
            for j in range(3):
                eps = np.linalg.det(np.eye(3)[[k, i, j]]) if len({k, i, j}) == 3 else 0.0
                L[k, i, j] = -1j * eps
    return L


def orbital_rashba(alpha, mass=0.5):
    """Continuum orbital Rashba model of p orbitals: H = k^2/2m + alpha (L_x k_y - L_y k_x).  Bands
    k^2/2m + l alpha k with l = -1, 0, 1 (the eigenvalue of L along z x k)."""
    Lx, Ly, _ = p_matrices()

    def H(k):
        k = np.asarray(k, float)
        kx, ky = k[..., 0, None, None], k[..., 1, None, None]
        return (kx ** 2 + ky ** 2) / (2 * mass) * np.eye(3) + alpha * (Lx * ky - Ly * kx)

    def dH(k):
        k = np.asarray(k, float)
        kx, ky = k[..., 0, None, None], k[..., 1, None, None]
        return [kx / mass * np.eye(3) - alpha * Ly, ky / mass * np.eye(3) + alpha * Lx]

    return ContinuumModel(H, dH, 2, 3, "orbital Rashba (p orbitals)", dict(alpha=alpha, mass=mass))


def spin_operators(n_orb):
    """(s_x, s_y, s_z) = sigma/2 on the basis orbital x spin (index 2 o + s)."""
    return [np.kron(np.eye(n_orb), P) / 2 for P in PAULI]


def p_orbital_operators(with_s=True, spin=True):
    """(L_x, L_y, L_z) on the basis (s,) p_x, p_y, p_z (x spin): s carries l = 0."""
    L = p_matrices()
    off = 1 if with_s else 0
    out = []
    for k in range(3):
        M = np.zeros((3 + off, 3 + off), complex)
        M[off:, off:] = L[k]
        out.append(np.kron(M, np.eye(2)) if spin else M)
    return out


def go2018_sp_cubic(alpha_so=0.1, gamma_sp=0.5, t_s=0.5, t_ps=0.5, t_pp=0.2, E_s=3.2, E_p=-0.5, Delta_cf=0.0):
    """Simple-cubic s + p model of Go, Jo, Kim and Lee, PRL 121, 086602 (2018) (Supplement Eqs. S3-S11), eV, a = 1:
        H_ss = E_s - 2 t_s (cos kx + cos ky + cos kz),
        H_{px px} = E_px + 2 t_ps cos kx - 2 t_pp (cos ky + cos kz)   (cyclic),
        H_{s px} = 2 i gamma_sp sin kx                                (cyclic),
        H_so = (2 alpha_so / hbar^2) L.S = alpha_so L.sigma on the p orbitals,
    crystal field E_px,py = E_p +- Delta_cf.  Basis (s, p_x, p_y, p_z) x (up, down)."""
    E = np.diag([E_s, E_p + Delta_cf, E_p - Delta_cf, E_p])
    hop = {}
    L = p_orbital_operators()
    hop[(0, 0, 0)] = np.kron(E, np.eye(2)) + alpha_so * sum(L[k] @ np.kron(np.eye(4), PAULI[k]) for k in range(3))
    for a in range(3):
        n = tuple(int(i == a) for i in range(3))
        M = np.zeros((4, 4), complex)
        M[0, 0] = -t_s                                   # -2 t_s cos = -t_s (e^{ik} + e^{-ik})
        for b in range(3):
            M[1 + b, 1 + b] = t_ps if b == a else -t_pp
        M[0, 1 + a] = gamma_sp                           # 2 i gamma sin k = gamma (e^{ik} - e^{-ik})
        M[1 + a, 0] = -gamma_sp
        hop[n] = np.kron(M, np.eye(2))
        hop[tuple(-i for i in n)] = np.kron(M, np.eye(2)).conj().T
    return BlochTable(hop, np.eye(3), "s+p simple cubic (Go et al. 2018)")


# ====================================================================================== grids
def bz_grid(model, N, shift=0.5):
    """Uniform grid of the Brillouin zone: (k (M, dim), weights (M,)) with sum w = 1 / cell volume (per (2 pi)^dim:
    sum_k w F(k) = int d^dk/(2pi)^d F)."""
    dim = model.dim
    Ns = (int(N),) * dim if np.ndim(N) == 0 else tuple(int(n) for n in N)
    axes = [(np.arange(n) + shift) / n for n in Ns]
    U = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, dim)
    B = model.reciprocal
    k = U @ B
    vol = abs(np.linalg.det(B)) / (2 * np.pi) ** dim
    return k, np.full(len(k), vol / len(k))


def polar_grid(kmax, nk, nphi=32, kmin=0.0):
    """Disk of a 2D continuum model, midpoint rule in k and uniform phi (exact for angular harmonics < nphi):
    weights k dk dphi / (2 pi)^2."""
    dk = (kmax - kmin) / nk
    kr = kmin + (np.arange(nk) + 0.5) * dk
    ph = 2 * np.pi * (np.arange(nphi) + 0.5) / nphi
    K, P = np.meshgrid(kr, ph, indexing="ij")
    k = np.stack([K * np.cos(P), K * np.sin(P)], -1).reshape(-1, 2)
    w = (K * dk * (2 * np.pi / nphi) / (2 * np.pi) ** 2).ravel()
    return k, w


# ====================================================================================== core
def _spec_matrix(spec, dHk):
    """Operator spec -> matrices on the chunk.  spec: matrix (d, d) | ('current', X, b) = (1/2){X, H_b} |
    ('velocity', b) = H_b."""
    if isinstance(spec, tuple):
        if spec[0] == "current":
            X, b = np.asarray(spec[1], complex), int(spec[2])
            return 0.5 * (X @ dHk[b] + dHk[b] @ X)
        if spec[0] == "velocity":
            return dHk[int(spec[1])]
        raise ValueError(f"unknown operator spec {spec[0]!r}")
    return np.broadcast_to(np.asarray(spec, complex), dHk[0].shape)


def _chunks(n, size):
    for s in range(0, n, size):
        yield slice(s, min(n, s + size))


def band_quantities(model, grid, operators, efield, degen_tol=1e-9, chunk=20000, keep_pairs=False, workers=None):
    """Per (k, band) data for the response: energies e (M, d), intraband A_nn (E.H)_nn and the interband sums
    X_n = sum_{m != n} Im[A_nm (E.H)_mn] / (e_n - e_m)^2 (and the Gamma-broadened kernel is computed in response).
    The k chunks run on parallel.pmap (workers; None: from the environment); every k point is independent, so
    without keep_pairs (whose chunks are summed chunk by chunk in response) the chunks are made smaller with more
    workers without changing any number."""
    k, w = grid
    E = np.asarray(efield, float)
    M, d = len(k), model.d
    nw = parallel.workers() if workers is None else max(1, int(workers))
    if nw > 1 and not keep_pairs:
        chunk = min(chunk, max(256, -(-M // (4 * nw))))

    def part(sl):
        Hk = model.H(k[sl])
        dHk = model.dH(k[sl])
        e, U = np.linalg.eigh(Hk)
        Ud = np.conj(np.swapaxes(U, -1, -2))
        vE = sum(E[a] * dHk[a] for a in range(model.dim) if E[a] != 0)
        vEb = Ud @ vE @ U
        de = e[:, :, None] - e[:, None, :]
        off = np.abs(de) > degen_tol
        inv2 = np.where(off, 1.0 / np.where(off, de, 1.0) ** 2, 0.0)
        res = {}
        for name, spec in operators.items():
            A = Ud @ _spec_matrix(spec, dHk) @ U
            P = np.imag(A * np.swapaxes(vEb, -1, -2)) * inv2               # Im[A_nm vE_mn] / de^2, n != m
            res[name] = (np.real(np.einsum("knn,knn->kn", A, vEb)), P.sum(-1),
                         (np.imag(A * np.swapaxes(vEb, -1, -2)) * off, de) if keep_pairs else None)
        return e, res

    slices = list(_chunks(M, chunk))
    eps = np.empty((M, d))
    intra = {n: np.empty((M, d)) for n in operators}
    inter = {n: np.empty((M, d)) for n in operators}
    pairs = {n: [] for n in operators}
    for sl, (e, res) in zip(slices, parallel.pmap(part, slices, workers=nw)):
        eps[sl] = e
        for name in operators:
            intra[name][sl], inter[name][sl], pr = res[name]
            if keep_pairs:                                                  # for the Gamma-broadened kernel
                pairs[name].append(pr)
    return dict(e=eps, w=w, intra=intra, inter=inter, pairs=pairs)


def response(model, grid, operators, mu, T=0.0, efield=(1.0, 0.0), tau=1.0, gamma=None, charge=-1.0,
             degen_tol=1e-9, chunk=20000, data=None, workers=None):
    """
    Linear response delta<A> = chi E of every operator in `operators` ({name: spec}, see _spec_matrix) to a unit
    electric field along `efield`, per unit cell volume of the grid measure (per area in 2D), code units
    (hbar = 1, charge in units of e).  mu may be an array (one diagonalization for all).
    Returns {name: dict(boltzmann (tau given), boltzmann_per_tau, intrinsic[, intra_gamma, inter_gamma])} with arrays
    over mu.  T > 0 is needed for the Boltzmann part on a grid (f' smeared) unless gamma is given.
    """
    D = data if data is not None else band_quantities(model, grid, operators, efield, degen_tol, chunk,
                                                      keep_pairs=gamma is not None, workers=workers)
    e, w = D["e"], D["w"]
    mus = np.atleast_1d(np.asarray(mu, float))
    out = {}
    for name in operators:
        res = dict(boltzmann_per_tau=np.zeros(len(mus)), intrinsic=np.zeros(len(mus)))
        if gamma is not None:
            res["intra_gamma"] = np.zeros(len(mus)); res["inter_gamma"] = np.zeros(len(mus))
        for i, m in enumerate(mus):
            f = fermi(e, m, T)
            res["intrinsic"][i] = 2 * charge * np.sum(w[:, None] * f * D["inter"][name])
            if T > 0:
                res["boltzmann_per_tau"][i] = -charge * np.sum(w[:, None] * D["intra"][name]
                                                               * fermi_derivative(e, m, T))
            if gamma is not None:
                g2 = gamma ** 2
                res["intra_gamma"][i] = (charge / np.pi) * np.sum(w[:, None] * D["intra"][name] * g2
                                                                   / ((m - e) ** 2 + g2) ** 2)
                acc = 0.0
                off = 0
                for P, de in D["pairs"][name]:
                    nk = P.shape[0]
                    ff = fermi(e[off:off + nk], m, T)
                    ker = (de ** 2 - g2) / (de ** 2 + g2) ** 2
                    acc += np.sum(w[off:off + nk, None] * ff * np.sum(P * ker, -1))
                    off += nk
                res["inter_gamma"][i] = 2 * charge * acc
        res["boltzmann"] = tau * res["boltzmann_per_tau"]
        if np.ndim(mu) == 0:
            res = {kk: float(v[0]) for kk, v in res.items()}
        out[name] = res
    return out


def density(model, grid, mu, T=0.0, chunk=20000):
    """Electrons per cell: sum_k w f(e)  (times the cell volume, so the grid weights give per-cell numbers)."""
    k, w = grid
    vol_inv = np.sum(w)
    n = 0.0
    for sl in _chunks(len(k), chunk):
        e = np.linalg.eigvalsh(model.H(k[sl]))
        n += np.sum(w[sl, None] * fermi(e, mu, T))
    return n / vol_inv


def chemical_potential(model, grid, n_target, T=0.0, lo=-20.0, hi=20.0, chunk=20000):
    """mu such that density(...) = n_target electrons per cell (bisection on the stored eigenvalues)."""
    k, w = grid
    es = np.concatenate([np.linalg.eigvalsh(model.H(k[sl])) for sl in _chunks(len(k), chunk)])
    ww = np.repeat(w / np.sum(w), model.d).reshape(es.shape)
    f = lambda m: np.sum(ww * fermi(es, m, T))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < n_target else (lo, mid)
    return 0.5 * (lo + hi)


# ====================================================================================== torques
def spin_orbit_torque(make_model, m, grid, mu, T, Delta, efield=(1.0, 0.0), tau=1.0, n_orb=1, charge=-1.0,
                      gamma=None):
    """Torque T = -Delta m x delta<sigma> on the magnet (per area) for the magnetization direction m, from
    make_model(m) (a model with exchange Delta sigma.m).  Returns dict(boltzmann, intrinsic) of 3-vectors (and the
    spin densities delta<sigma>)."""
    m = np.asarray(m, float) / np.linalg.norm(m)
    model = make_model(m)
    ops = {f"sigma_{c}": 2 * S for c, S in zip("xyz", spin_operators(n_orb))}
    R = response(model, grid, ops, mu, T, efield, tau, gamma, charge)
    key_b = "intra_gamma" if (gamma is not None and T == 0) else "boltzmann"
    key_i = "inter_gamma" if gamma is not None else "intrinsic"
    ds_b = np.array([R[f"sigma_{c}"][key_b] for c in "xyz"])
    ds_i = np.array([R[f"sigma_{c}"][key_i] for c in "xyz"])
    return dict(boltzmann=-Delta * np.cross(m, ds_b), intrinsic=-Delta * np.cross(m, ds_i),
                dsigma_boltzmann=ds_b, dsigma_intrinsic=ds_i)


def torque_components(torque, m, efield=(1.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0)):
    """(tau_FL, tau_DL) of T = tau_FL m x e + tau_DL m x (e x m), e = normal x E/|E| (projection: the two vectors are
    orthogonal with equal norms |m x e|)."""
    m = np.asarray(m, float) / np.linalg.norm(m)
    E = np.zeros(3); E[:len(efield)] = efield
    e = np.cross(normal, E / np.linalg.norm(E))
    a, b = np.cross(m, e), np.cross(m, np.cross(e, m))
    nrm = np.dot(a, a)
    if nrm < 1e-14:
        return 0.0, 0.0
    return float(np.dot(torque, a) / nrm), float(np.dot(torque, b) / nrm)


# ====================================================================================== closed forms
def rashba_fermi_momenta(alpha, Delta, EF, mass=0.5):
    """Fermi momenta (k_+, k_-) of the bands k^2/2m +- sqrt(alpha^2 k^2 + Delta^2) at EF (k_+ = None when the upper
    band is empty)."""
    from scipy.optimize import brentq
    b = lambda k: np.sqrt(alpha ** 2 * k ** 2 + Delta ** 2)
    kmax = 10 * (np.sqrt(2 * mass * (abs(EF) + abs(Delta))) + 2 * mass * abs(alpha)) + 1.0
    km = brentq(lambda k: k ** 2 / (2 * mass) - b(k) - EF, 0.0, kmax)
    kp = brentq(lambda k: k ** 2 / (2 * mass) + b(k) - EF, 0.0, kmax) if EF > abs(Delta) else None
    return kp, km


def rashba_closed_forms(alpha, Delta, EF, mass=0.5, tau=1.0, e=1.0):
    """Spin densities of the 2D Rashba ferromagnet with m = z, E = x (electron charge -e, hbar = 1, T = 0, both
    bands crossing the Fermi level once with outward velocity):
      Boltzmann (field-like; Manchon and Zhang 2008):  d<sigma_y> = (e tau alpha / 4 pi) sum_{s=+-} s k_s^2 / b(k_s),
      intrinsic (damping-like; Kurebayashi et al. 2014): d<sigma_x> = -(e Delta / 4 pi alpha) [1/b(k_+) - 1/b(k_-)],
      b(k) = sqrt(alpha^2 k^2 + Delta^2), b(k_+) -> Delta when the upper band is empty (k_+ -> 0).
    Limits: Delta = 0 -> d<sigma_y> = -e tau m alpha / 2 pi (Edelstein 1990); Delta >> alpha k_F ->
    d<sigma_x> = -e alpha m / 2 pi Delta, a torque Delta d<sigma_x> = e alpha m / 2 pi independent of Delta."""
    kp, km = rashba_fermi_momenta(alpha, Delta, EF, mass)
    b = lambda k: np.sqrt(alpha ** 2 * k ** 2 + Delta ** 2)
    sy = km ** 2 / b(km) * (-1.0)
    if kp is not None:
        sy += kp ** 2 / b(kp)
    sy *= e * tau * alpha / (4 * np.pi)
    bp = b(kp) if kp is not None else abs(Delta)
    sx = -(e * Delta / (4 * np.pi * alpha)) * (1.0 / bp - 1.0 / b(km))
    return dict(sigma_y_boltzmann=sy, sigma_x_intrinsic=sx, k_plus=kp, k_minus=km,
                edelstein=-e * tau * mass * alpha / (2 * np.pi),
                intrinsic_large_Delta=-e * alpha * mass / (np.pi * Delta) / 2)


def hall_units_si(value_code, a_m):
    """A spin/orbital Hall conductivity of a 3D model in code units (e = hbar = 1, energies and k in the units of the
    model, lattice constant a = 1; operator in units of hbar) -> (hbar/e)(Ohm cm)^-1, for the lattice constant a_m
    (m): sigma = (e^2/hbar) value / a."""
    from ..units import E_CHARGE, HBAR
    return E_CHARGE ** 2 / HBAR * value_code / a_m * 1e-2
