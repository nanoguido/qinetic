"""
Matrix Wigner equation in Fourier space: the density matrix rho(r, k, t) of a quadratic Hamiltonian with all its
interband coherences, exact in the wave vector q of the perturbation (no gradient expansion), linear response,
frequency domain.  It joins the homogeneous kinetics of engines/kinetic.py (q = 0: the QKT rho^(1) with its Berry
terms; first order in q: the Moyal / real-gradient terms) and the exact finite geometries of geometries/realspace.py
(a closed ribbon with a periodic temperature profile is the same problem in real space).

FORMULATION (hbar = k_B = 1; energies in the model unit, lengths in the lattice unit)
--------------------------------------------------------------------------------------
H = sum_k Psi^dag_k H(k) Psi_k with metric eta (bosons: Colpa; BdG or the reduced collinear basis), K = eta H, and the
one-body density matrix N = <Psi Psi^dag> eta of the package (kinetic.py).  Its Fourier component of wave vector q,
taken between the momenta k + q/2 and k - q/2 (k the midpoint; Wigner function rho(r, k) = sum_q e^{i q.r} N_q(k)),
        N_q(k) = <Psi_{k+q/2} Psi^dag_{k-q/2}> eta,
obeys, for a quadratic H, EXACTLY in q
        d_t N_q(k) = -i [K(k + q/2) N_q(k) - N_q(k) K(k - q/2)] - C[N_q - N_loc,q] + S_q(k).
All Bloch matrices are in the position-including (atomic) gauge, X(k)_ij = sum_R X(R)_ij e^{i k.(R + r_j - r_i)}, in
which the Weyl symbol of an operator A(r) f(r) (A translation invariant, f = e^{i q.r} a scalar profile taken at the
midpoint of every pair of sites) is exactly A(k) at the midpoint k; the velocity is the plain derivative V_a = d_a K
(the covariant D_a K of kinetic.py in the periodic gauge).

Eigenbasis.  K(k +- q/2) = T_+- diag(L_+-) T_+-^{-1} (para-unitary for BdG: diagonalize.colpa_grid, as QKTGrid).  In
the mixed basis Nt = T_+^{-1} N T_- the coherent term is diagonal,
        (-i omega + i (L_+m - L_-n)) Nt_mn + C[Nt - Nt_loc]_mn = St_mn,
the diagonal elements Nt_nn are the band populations at finite q and the off-diagonal ones the coherences: this is
the Wigner formulation of M. Simoncelli, N. Marzari and F. Mauri, Nat. Phys. 15, 809 (2019) and Phys. Rev. X 12,
041011 (2022) (their N^{s s'}(x, q) between q + q'/2 and q - q'/2, here kept exact in q' instead of to first order in
the gradient).  For q -> 0 the commutator becomes i[K, N] + (i q/2).{V, N}: the drift term -(1/2){V, d_r N} of
kinetic.realgrad_series.

Collisions (linear, around the global equilibrium):
  * populations: any DiagonalCollision, e.g. RelaxationRates (constant 1/tau, Gilbert 1/tau + 2 alpha |eps| or any
    rate(|eps|), collisions.mode_rates; at finite q the mean of the rates at k + q/2 and k - q/2) or MatrixCollision
    (the full linearized operator of the package on the populations, e.g. LinearBoltzmann (C, W) of a Lifetimes,
    Interspecies or phonon operator: dn/dt = -C W^-1 dn);
  * coherences: relaxation-time approximation, Gamma_mn = (Gamma_m(k + q/2) + Gamma_n(k - q/2))/2 (CoherenceRTA), as
    in Simoncelli et al.  The interface OffDiagonalCollision (solve, apply) takes a full off-diagonal operator later.
  * conservation (optional): the relaxation-time approximation does not conserve the particle number, the spin or the
    energy.  `conserved=[("spin", gamma_s)]` relaxes instead to a local equilibrium with a self-consistent local
    chemical potential mu_q of that charge (N. D. Mermin, Phys. Rev. B 1, 2362 (1970): the conserving relaxation-time
    approximation), fixed by
        sum_k Tr[Q (collision term)] = gamma_s sum_k Tr[Q (N_q - N_bath,q)],
    i.e. the charge relaxes at the rate gamma_s (gamma_s = 0: exactly conserved), populations AND coherences included.
    Its generator is d_mu N0 for K -> K - mu Q (a conserved charge Q commuting with K, e.g. S^z of a collinear order);
    "heat" uses d_T N0 (a magnon temperature).

Drives (amplitude 1 at wave vector q; local-equilibrium generators at the midpoint k):
  'temperature'          bath temperature T(r) = T0 + e^{i q.r}: relaxation to N_loc = d_T N0 (Weyl local
                         equilibrium, as realspace.torus_profile); no source.  First order in q = the real gradient of
                         kinetic.realgrad_series (local current, with the curl of the energy magnetization).
  'luttinger'            gravitational potential psi(r), K -> K + (1/2){K, psi}: Weyl symbol psi_q (K_+ + K_-)/2, source
                         -i (dK N0(k - q/2) - N0(k + q/2) dK), relaxation to the global N0.  First order in q = the
                         force drive of kinetic.first_order with E_T = -grad psi.
  'zeeman'               K -> K + phi(r) Q (field gradient, as DT(form='zeeman'));  'electric': K -> K + phi eta C.
  'chemical_potential:X' a local chemical potential of the charge X imposed by a bath: relaxation to mu d_mu N0.
  'injection:X'          a source S_q = d_mu N0 of the charge X (Drive.injection: spin pumped into the magnet).
  Drive(...)             any source S_q(k) and relaxation target (orbital basis), e.g. a light-induced source.

Observables at wave vector q (per unit area, nambu included; per orbital = per site of the cell, in the atomic gauge
the amplitude of e^{i q.r_site}):
  density(O)   nambu int[dk] (O N_q)_oo                        (O k-independent: spin Q = eta S^z, eta C, ...)
  current(a)   nambu int[dk] (j_a N_q)_oo with j = (1/2){O, V} (heat: O = K) at k + q/2 ('left', the site current of
               realspace.ribbon_profile / torus_profile), at k - q/2 ('right') or their mean ('symmetric', Weyl,
               default: then the local equilibrium carries no current at first order in q).
Real-space profiles: profile() (Fourier synthesis of the amplitudes of several q).

Parallel: every (q, omega) is independent: WignerSolver.responses maps them with parallel.pmap (results identical to
the serial loop, in the order of the items); a single solve splits the k grid into blocks for the diagonalization
(also with pmap; each block is diagonalized exactly as in one call, so the numbers do not depend on the workers).

KNOWN LIMITATIONS (this version)
  * Coherences relax with the relaxation-time rates (Gamma_m + Gamma_n)/2: no off-diagonal (coherence-coherence or
    population-coherence) scattering.  Plug a full operator in through OffDiagonalCollision.
  * MatrixCollision couples the populations of different k through the eigenvectors at k +- q/2; their relative
    phases and norms are fixed by a parallel-transport choice (T_+^-1 T_- = 1 on the diagonal), exact to O(q) for
    non-degenerate bands (collinear orders: degenerate bands are resolved into S^z eigenstates, as in QKTGrid).
  * Linear response, infinite medium (boundaries only through images, e.g. tutorial 65).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .. import parallel
from .diagonalize import colpa_grid
from .statistics import statistics_of
from .collisions import mode_rates

__all__ = ["atomic_bloch", "WignerGrid", "DiagonalCollision", "RelaxationRates", "MatrixCollision",
           "OffDiagonalCollision", "CoherenceRTA", "Drive", "WignerSolver", "WignerState", "diagonal_boltzmann",
           "profile"]

_CHUNK = 4096                       # k points per block (memory of the Bloch sums; parallel blocks)
PAR_MIN = 16384                     # k points from which one solve diagonalizes its k blocks on a process pool


# ====================================================================== Bloch matrices, atomic gauge
def atomic_bloch(hop, lat, pos, k, axes=()):
    """X(k)_ij = sum_R X(R)_ij e^{i k.d_ij},  d_ij = R + r_j - r_i  (position-including gauge), and its plain
    k-derivatives (i d_a1)...(i d_am) X: d_a X(k) for axes = (a,).  hop: {(n1, n2): (d, d)}, pos: (d, 2), k: (P, 2)."""
    Rs = list(hop)
    nvec = np.array(Rs, float)
    Rc = nvec[:, :1] * lat.a1 + nvec[:, 1:] * lat.a2
    mats = np.array([hop[R] for R in Rs], complex)
    dvec = Rc[:, None, None, :] + pos[None, None, :, :] - pos[None, :, None, :]        # (nR, d, d, 2)
    for a in axes:
        mats = mats * (1j * dvec[..., a])
    k = np.asarray(k, float).reshape(-1, 2)
    out = np.empty((len(k),) + mats.shape[1:], complex)
    for s in range(0, len(k), _CHUNK):
        kk = k[s:s + _CHUNK]
        ph = np.exp(1j * np.einsum("pi,rabi->prab", kk, dvec))
        out[s:s + _CHUNK] = np.einsum("prab,rab->pab", ph, mats)
    return out


def _dagger(X):
    return np.conj(np.swapaxes(X, -1, -2))


# ====================================================================== the k grid
class WignerGrid:
    """k points (midpoints of the Wigner pairs), their measure and everything the equation needs from the model.

    WignerGrid(model, N=60, shift=0.5): regular N x N grid (or (N1, N2)) of the Brillouin zone, k = u1 b1 + u2 b2 with
    u = (n + shift)/N, as QKTGrid (same points, same order, flattened);  WignerGrid(model, k=..., weights=...): any
    points; weights per point (default: 1/(P A_cell), a uniform sampling of a full zone).  torus() builds the k set
    that reproduces a closed ribbon of geometries/realspace exactly."""

    def __init__(self, model, N=60, shift=0.5, k=None, weights=None, degen_tol=1e-7, workers=None):
        if model.bloch_table is None:
            raise ValueError("WignerGrid needs the Bloch table of the model (model['H'] was overridden)")
        self.model, self.lattice = model, model.lattice
        lat = model.lattice
        self.cell_area = float(lat.cell_area)
        if k is None:
            N1, N2 = (int(N), int(N)) if np.ndim(N) == 0 else (int(N[0]), int(N[1]))
            s1, s2 = (shift, shift) if np.ndim(shift) == 0 else (shift[0], shift[1])
            u1 = (np.arange(N1) + s1) / N1
            u2 = (np.arange(N2) + (s2 if N2 > 1 else 0.0)) / N2
            U, V = np.meshgrid(u1, u2, indexing="ij")
            k = (U[..., None] * lat.b1 + V[..., None] * lat.b2).reshape(-1, 2)
            self.shape = (N1, N2)
        else:
            k = np.asarray(k, float).reshape(-1, 2)
            self.shape = (len(k),)
        self.k = k
        self.P = len(k)
        self.meas = (np.full(self.P, 1.0 / (self.P * self.cell_area)) if weights is None
                     else np.broadcast_to(np.asarray(weights, float), (self.P,)).copy())
        self.hop = model.bloch_table
        self.pos = np.asarray(model.positions, float)
        self.eta = np.diag(np.asarray(model.species.metric, float)).copy()
        self.d = len(self.eta)
        self.herm = bool(np.all(self.eta == 1.0))
        self.bdg = bool(model.bdg)
        self.nambu = float(model.species.nambu)
        self.stats = statistics_of(model.species)
        self.tol = degen_tol
        self.workers = workers
        Sz = model.spin
        self.has_spin = Sz is not None
        self._Q = None if Sz is None else self.eta[:, None] * np.asarray(Sz, float)
        self._cache = {}
        self.base = self.spectrum(self.k)

    # ---------------------------------------------------------------- constructors
    @classmethod
    def torus(cls, model, Nkx, Ny, **kw):
        """k set of realspace.torus_profile(model, Ny, Nkx=Nkx): kx = (m + 1/2) 2 pi / (Nkx a1x) and the midpoints
        ky = (n + 1/2) q, q = 2 pi / (Ny a2y), so that k +- q/2 are the Bloch momenta of the closed ribbon.
        Returns (grid, q vector (0, q))."""
        lat = model.lattice
        Lx, a2y = float(lat.a1[0]), float(lat.a2[1])
        if abs(lat.a1[1]) > 1e-12:
            raise ValueError("torus: a1 must point along x (as geometries/realspace)")
        q = 2 * np.pi / (Ny * a2y)
        kx = (np.arange(Nkx) + 0.5) / Nkx * 2 * np.pi / Lx
        ky = (np.arange(Ny) + 0.5) * q
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        k = np.stack([KX.ravel(), KY.ravel()], -1)
        return cls(model, k=k, **kw), np.array([0.0, q])

    # ---------------------------------------------------------------- Bloch matrices and spectra
    def H(self, k):
        return atomic_bloch(self.hop, self.lattice, self.pos, k)

    def K(self, k):
        return self.eta[:, None] * self.H(k)

    def velocity(self, k):
        """[V_x, V_y] = d_a K (atomic gauge), exact from the Bloch table."""
        return [self.eta[:, None] * atomic_bloch(self.hop, self.lattice, self.pos, k, (a,)) for a in (0, 1)]

    def _diag_block(self, k):
        H = self.H(k)
        K = self.eta[:, None] * H
        if self.herm:
            L, T = np.linalg.eigh(K)
            order = np.argsort(-L, axis=-1)
            L = np.take_along_axis(L, order, -1); T = np.take_along_axis(T, order[..., None, :], -1)
            Ti = _dagger(T)
        elif self.bdg:
            Qc = None if self._Q is None else self._Q
            L, T, Ti = colpa_grid(H, self.eta, Qc)
        else:                                                  # reduced collinear basis (as QKTGrid)
            L, T = np.linalg.eig(K)
            L = L.real
            order = np.argsort(-L, axis=-1)
            L = np.take_along_axis(L, order, -1); T = np.take_along_axis(T, order[..., None, :], -1)
            Ti = np.linalg.inv(T)
        return L, T, Ti, K

    def spectrum(self, k, workers=None):
        """Eigenbasis of K at the points k: dict L (P, d), T, Ti, K (P, d, d).  Blocks of k on `workers` processes
        (parallel.pmap; every block diagonalized as in one call)."""
        k = np.asarray(k, float).reshape(-1, 2)
        w = self.workers if workers is None else workers
        nb = max(1, int(np.ceil(len(k) / _CHUNK)))
        nw = parallel.workers() if w is None else max(1, int(w))
        if nw > 1 and len(k) >= PAR_MIN:                       # a pool only pays off on large grids
            nb = max(nb, min(len(k), 4 * nw))
        blocks = [parallel.split(len(k), nb, i) for i in range(nb)]
        if nb == 1:
            parts = [self._diag_block(k)]
        else:
            parts = parallel.pmap(lambda s: self._diag_block(k[s]), blocks, workers=w)
        L, T, Ti, K = (np.concatenate([p[i] for p in parts]) for i in range(4))
        return dict(L=L, T=T, Ti=Ti, K=K)

    # ---------------------------------------------------------------- charges and equilibrium
    @property
    def Q(self):
        if self._Q is None:
            raise ValueError("this model has no spin charge: spin observables are not defined")
        return self._Q

    def charge(self, kind):
        """k-independent operator of a charge: 'spin' -> eta S^z, any other charge of the species -> eta C.
        'heat' is K itself (k-dependent) and is handled by the callers."""
        if kind == "spin":
            return self.Q
        ch = self.model.species.charges
        if kind not in ch:
            raise ValueError(f"charge {kind!r}: the model has none (available: {sorted(ch)} and 'heat')")
        return self.eta[:, None] * np.asarray(ch[kind], complex)

    def occ(self, L, T):
        return self.stats.occ(L, T)

    def X_temperature(self, T, sp=None):
        """d_T N0 at the points of the spectrum sp (default: the grid)."""
        key = ("X_temperature", float(T))
        if sp is None and key in self._cache:
            return self._cache[key]
        spx = self.base if sp is None else sp
        w1, _ = self.stats.occ_dT(spx["L"], T)
        X = spx["T"] @ (w1[..., :, None] * spx["Ti"])
        if sp is None:
            self._cache[key] = X
        return X

    def band_charges(self, O, sp=None, check=True):
        """q_n = (T^-1 O T)_nn of a k-independent charge O; raises if O does not commute with K."""
        sp = self.base if sp is None else sp
        Ot = sp["Ti"] @ O @ sp["T"]
        qn = np.real(np.diagonal(Ot, axis1=-2, axis2=-1))
        if check:
            off = Ot - qn[..., :, None] * np.eye(self.d)
            same = np.abs(sp["L"][..., :, None] - sp["L"][..., None, :]) < self.tol
            if np.max(np.abs(np.where(same, 0.0, off))) > 1e-8 * max(1.0, float(np.max(np.abs(Ot)))):
                raise ValueError("the charge does not commute with K (e.g. S^z of a non-collinear order): no local "
                                 "chemical potential for it")
        return qn

    def X_chemical(self, kind, T, sp=None):
        """d_mu N0 for K -> K - mu O (O the charge `kind`, conserved): T diag(-q_n w'(L_n)) T^-1; 'heat': d_T N0."""
        sp = self.base if sp is None else sp
        if kind == "heat":
            return self.X_temperature(T, sp)
        key = ("X_chemical", kind, float(T))
        if sp is self.base and key in self._cache:
            return self._cache[key]
        qn = self.band_charges(self.charge(kind), sp)
        wp = self.stats.docc_dE(sp["L"], T)
        X = sp["T"] @ ((-qn * wp)[..., :, None] * sp["Ti"])
        if sp is self.base:
            self._cache[key] = X
        return X


# ====================================================================== collisions
class _Context:
    """Everything one (q, omega) needs: spectra at k +- q/2 (sp_p, sp_m), the grid, T."""

    def __init__(self, grid, T, q, omega, sp_p, sp_m):
        self.grid, self.T, self.q, self.omega, self.p, self.m = grid, T, np.asarray(q, float), omega, sp_p, sp_m


class DiagonalCollision:
    """Collision operator on the band populations g (P, d) (deviations, flattened index p * d + n in the grid order).
    Subclasses give apply (C g), solve ((diag(shift) + C) g = b) and rates (the out-scattering rate of every
    population, used for the default coherence rates).  needs_gauge: True when C couples different k (MatrixCollision),
    so that the relative phases of the eigenvectors at k +- q/2 must be fixed (module text)."""
    needs_gauge = False

    def rates(self, ctx):
        raise NotImplementedError

    def apply(self, ctx, g):
        raise NotImplementedError

    def solve(self, ctx, shift, b):
        raise NotImplementedError


class RelaxationRates(DiagonalCollision):
    """Relaxation-time approximation for the populations: constant 1/tau, Gilbert 1/tau + 2 alpha |eps| or rate(|eps|)
    (collisions.mode_rates), the mean of the values at k + q/2 and k - q/2."""

    def __init__(self, tau=np.inf, alpha=0.0, rate=None):
        self.tau, self.alpha, self.rate = tau, alpha, rate

    def mode(self, L):
        return mode_rates(L, self.tau, self.alpha, self.rate) * np.ones_like(L)

    def rates(self, ctx):
        return 0.5 * (self.mode(ctx.p["L"]) + self.mode(ctx.m["L"]))

    def apply(self, ctx, g):
        return self.rates(ctx) * g

    def solve(self, ctx, shift, b):
        return b / (shift + self.rates(ctx))


class MatrixCollision(DiagonalCollision):
    """Full linearized collision operator on the populations: d g/dt = -C g, C of shape (P d, P d) (dense, scipy
    sparse or a LinearOperator), index p * d + n (grid point p, band n of the eigenbasis of K at the midpoint k).
    `fallback`: rate of the populations that C does not act on (rows and columns of zeros, e.g. outside the energy
    window of a Lifetimes), added on the diagonal.  The same C is used at every q (the populations at finite q live
    on the midpoint grid, as in the Boltzmann equation in Fourier space)."""
    needs_gauge = True

    def __init__(self, C, fallback=0.0):
        self.C = C
        n = C.shape[0]
        if isinstance(C, spla.LinearOperator) and not sp.issparse(C):
            diag = np.asarray(C.diagonal()) if hasattr(C, "diagonal") else None
            self.kind = "operator"
        elif sp.issparse(C):
            self.C = sp.csr_matrix(C); diag = self.C.diagonal(); self.kind = "sparse"
        else:
            self.C = np.asarray(C); diag = np.diag(self.C); self.kind = "dense"
        empty = np.zeros(n, bool)
        if self.kind == "dense":
            empty = (np.abs(self.C).sum(0) == 0) & (np.abs(self.C).sum(1) == 0)
        elif self.kind == "sparse":
            empty = (np.asarray(abs(self.C).sum(0)).ravel() == 0) & (np.asarray(abs(self.C).sum(1)).ravel() == 0)
        self.extra = np.where(empty, float(fallback), 0.0)
        self.diag = (np.zeros(n) if diag is None else np.real(diag)) + self.extra

    @classmethod
    def from_linear_boltzmann(cls, C, W, index, size, fallback=0.0):
        """Operator of time_dependent.LinearBoltzmann form, W dphi/dt = -C phi, dn = W phi (uniform measure of the
        states): on the populations C W^-1.  index: flat population index (p * d + n) of every state of C (e.g. from
        match_states); size: P d of the grid."""
        W = np.asarray(W, float)
        index = np.asarray(index, int)
        if sp.issparse(C):
            Cs = sp.csr_matrix(C) @ sp.diags(1.0 / W)
            Cs = Cs.tocoo()
            full = sp.csr_matrix((Cs.data, (index[Cs.row], index[Cs.col])), shape=(size, size))
        else:
            Cd = np.asarray(C, float) / W[None, :]
            full = np.zeros((size, size))
            full[np.ix_(index, index)] = Cd
        return cls(full, fallback)

    def rates(self, ctx):
        return self.diag.reshape(ctx.grid.P, ctx.grid.d)

    def apply(self, ctx, g):
        x = g.ravel()
        y = self.C @ x if self.kind != "operator" else self.C.matvec(x)
        return (np.asarray(y).ravel() + self.extra * x).reshape(g.shape)

    def solve(self, ctx, shift, b):
        s = shift.ravel() + self.extra
        x = b.ravel()
        if self.kind == "dense":
            return np.linalg.solve(self.C + np.diag(s), x).reshape(b.shape)
        if self.kind == "sparse":
            A = (self.C + sp.diags(s)).tocsc()
            return spla.spsolve(A, x).reshape(b.shape)
        n = len(x)
        A = spla.LinearOperator((n, n), matvec=lambda v: self.C.matvec(v) + s * v, dtype=complex)
        M = spla.LinearOperator((n, n), matvec=lambda v: v / np.where(self.diag + s != 0, self.diag + s, 1.0),
                                dtype=complex)
        y, info = spla.gmres(A, x.astype(complex), M=M, rtol=1e-12, restart=200, maxiter=2000)
        if info != 0:
            raise RuntimeError(f"MatrixCollision: GMRES did not converge (info {info})")
        return y.reshape(b.shape)


def match_states(grid, k_states, E_states, tol=1e-8):
    """Flat population index (p * d + n) of states given by their momenta (mod reciprocal vectors) and energies (the
    band of the grid point with L_n = E, positive branch first): e.g. the states of a lifetimes.grid_states on the same
    grid.  Raises if a state has no match."""
    lat = grid.lattice
    B = np.array([lat.b1, lat.b2])
    uk = np.linalg.solve(B.T, grid.k.T).T
    us = np.linalg.solve(B.T, np.asarray(k_states, float).T).T
    key = lambda u: np.round((u - np.floor(u + 1e-9)) * 1e7).astype(np.int64)
    table = {tuple(x): i for i, x in enumerate(key(uk))}
    out = np.empty(len(us), int)
    for s, (u, E) in enumerate(zip(key(us), np.asarray(E_states, float))):
        p = table.get(tuple(u))
        if p is None:
            raise ValueError(f"state {s}: momentum not on the Wigner grid")
        n = int(np.argmin(np.abs(grid.base["L"][p] - E)))
        if abs(grid.base["L"][p, n] - E) > tol * max(1.0, abs(E)):
            raise ValueError(f"state {s}: no band with energy {E} at its k point")
        out[s] = p * grid.d + n
    return out


class OffDiagonalCollision:
    """Collision operator of the coherences (m != n).  solve(ctx, shift, S, Y): the off-diagonal solution of
    shift o N + C_off[N - Y] = S; apply(ctx, X): C_off X.  A full operator (coherence-coherence scattering) replaces
    CoherenceRTA through this interface."""

    def solve(self, ctx, shift, S, Y):
        raise NotImplementedError

    def apply(self, ctx, X):
        raise NotImplementedError


class CoherenceRTA(OffDiagonalCollision):
    """Relaxation-time approximation of the coherences: Gamma_mn = (Gamma_m(k + q/2) + Gamma_n(k - q/2))/2, with the
    mode rates of `populations` (a RelaxationRates: its rate function; a MatrixCollision: its diagonal, i.e. the
    out-scattering rates, at the midpoint k) or of tau, alpha, rate given here (Simoncelli et al. 2019, 2022)."""

    def __init__(self, populations=None, tau=None, alpha=0.0, rate=None):
        if populations is None and tau is None and rate is None:
            raise ValueError("CoherenceRTA: give the population collision or tau / rate")
        self.pop = populations
        self.own = None if (tau is None and rate is None) else RelaxationRates(np.inf if tau is None else tau,
                                                                               alpha, rate)

    def gamma(self, ctx):
        src = self.own if self.own is not None else self.pop
        if isinstance(src, RelaxationRates):
            gp, gm = src.mode(ctx.p["L"]), src.mode(ctx.m["L"])
        else:
            g0 = src.rates(ctx)
            gp = gm = g0
        return 0.5 * (gp[..., :, None] + gm[..., None, :])

    def solve(self, ctx, shift, S, Y):
        G = self.gamma(ctx)
        return (S + G * Y) / (shift + G)

    def apply(self, ctx, X):
        return self.gamma(ctx) * X


# ====================================================================== drives
class Drive:
    """A linear drive of amplitude 1 at wave vector q.  perturbation(ctx) -> dK_q(k) (orbital basis, atomic gauge;
    None: no change of K), target(ctx) -> the local equilibrium the collisions relax to (None: the global N0, i.e.
    zero at q != 0; it is also the reference of WignerState.deviation) and source(ctx) -> an explicit source S_q(k)
    (orbital basis; e.g. Drive.injection: magnons injected with the shape of d_mu N0, a spin source)."""

    def __init__(self, perturbation=None, target=None, source=None, name="custom"):
        self.perturbation, self.target, self.source, self.name = perturbation, target, source, name

    @staticmethod
    def injection(kind="spin"):
        """Source S_q = d_mu N0 of the charge `kind`: per unit time it injects the charge chi = int Tr[O d_mu N0]
        (the susceptibility) with a local-equilibrium shape, e.g. spin pumped by a contact."""
        return Drive(source=lambda ctx: ctx.grid.X_chemical(kind, ctx.T), name=f"injection:{kind}")

    @staticmethod
    def make(spec):
        if isinstance(spec, Drive):
            return spec
        if spec == "temperature":
            return Drive(target=lambda ctx: ctx.grid.X_temperature(ctx.T), name="temperature")
        if spec == "luttinger":
            return Drive(perturbation=lambda ctx: 0.5 * (ctx.p["K"] + ctx.m["K"]), name="luttinger")
        if spec == "zeeman":
            return Drive(perturbation=lambda ctx: ctx.grid.Q, name="zeeman")
        if spec == "electric":
            return Drive(perturbation=lambda ctx: ctx.grid.charge("charge"), name="electric")
        if isinstance(spec, str) and spec.startswith("injection:"):
            return Drive.injection(spec.split(":", 1)[1])
        if isinstance(spec, str) and spec.startswith("chemical_potential:"):
            kind = spec.split(":", 1)[1]
            return Drive(target=lambda ctx: ctx.grid.X_chemical(kind, ctx.T), name=spec)
        raise ValueError("drive: 'temperature', 'luttinger', 'zeeman', 'electric', 'chemical_potential:<charge>' or a "
                         "Drive")


# ====================================================================== solver
class WignerState:
    """Solution at one (q, omega): Nt (mixed eigenbasis), N (orbital basis, atomic gauge), mu (Mermin chemical
    potentials of the conserved charges), and the observables."""

    def __init__(self, ctx, Nt, mu, target_t):
        self.ctx, self.Nt, self.mu = ctx, Nt, mu
        self.q, self.omega = ctx.q, ctx.omega
        self.N = ctx.p["T"] @ Nt @ ctx.m["Ti"]
        self._target_t = target_t

    @property
    def deviation(self):
        """N - N_target (orbital basis): the part not in the drive's local equilibrium."""
        c = self.ctx
        return c.p["T"] @ (self.Nt - self._target_t) @ c.m["Ti"]

    def _sum(self, X, per_orbital):
        g = self.ctx.grid
        diag = np.diagonal(X, axis1=-2, axis2=-1)                      # (P, d)
        w = g.nambu * g.meas[:, None]
        return np.sum(w * diag, 0) if per_orbital else complex(np.sum(w * diag))

    def density(self, kind="spin", per_orbital=False, deviation=False):
        """nambu int[dk] Tr[O N_q] (per orbital: the site densities); deviation=True: of N - N_target."""
        g = self.ctx.grid
        X = self.deviation if deviation else self.N
        if kind == "heat":
            O = 0.5 * (self.ctx.p["K"] @ X + X @ self.ctx.m["K"])
            return self._sum(O, per_orbital)
        return self._sum(g.charge(kind) @ X, per_orbital)

    def current(self, a, kind="heat", ordering="symmetric", per_orbital=False):
        """Current density along a of the charge `kind` (heat: (1/2){K, V}; else (1/2){O, V}), module text."""
        g, c = self.ctx.grid, self.ctx
        out = 0.0
        if ordering in ("left", "symmetric"):
            j = _current_op(g, c.p, c.kp, a, kind)
            out = out + (j @ self.N if ordering == "left" else 0.5 * (j @ self.N))
        if ordering in ("right", "symmetric"):
            j = _current_op(g, c.m, c.km, a, kind)
            out = out + (self.N @ j if ordering == "right" else 0.5 * (self.N @ j))
        if ordering not in ("left", "right", "symmetric"):
            raise ValueError("ordering must be 'left', 'right' or 'symmetric'")
        return self._sum(out, per_orbital)


def _current_op(g, sp, k, a, kind):
    V = g.eta[:, None] * atomic_bloch(g.hop, g.lattice, g.pos, k, (a,))
    O = sp["K"] if kind == "heat" else g.charge(kind)
    return 0.5 * (O @ V + V @ O)


class WignerSolver:
    """The linear Wigner equation on a WignerGrid at temperature T.

    populations : DiagonalCollision (default RelaxationRates(tau))
    coherences  : OffDiagonalCollision (default CoherenceRTA with the population rates)
    conserved   : [(charge, gamma)], Mermin's conserving relaxation (module text); charge 'spin', any species charge
                  or 'heat'
    """

    def __init__(self, grid, T, tau=None, populations=None, coherences=None, conserved=()):
        if populations is None:
            if tau is None:
                raise ValueError("WignerSolver: give tau or a population collision operator")
            populations = RelaxationRates(tau)
        self.grid, self.T = grid, float(T)
        self.populations = populations
        self.coherences = CoherenceRTA(populations) if coherences is None else coherences
        self.conserved = [(c, float(gm)) for c, gm in conserved]

    # ---------------------------------------------------------------- one (q, omega)
    def context(self, q, omega=0.0, workers=None):
        g = self.grid
        q = np.asarray(q, float)
        kp, km = g.k + 0.5 * q, g.k - 0.5 * q
        sp_p = g.spectrum(kp, workers)
        sp_m = sp_p if not np.any(q) else g.spectrum(km, workers)
        if self.populations.needs_gauge and np.any(q):
            M = np.diagonal(sp_p["Ti"] @ sp_m["T"], axis1=-2, axis2=-1)           # parallel transport k- -> k+
            if np.min(np.abs(M)) < 1e-3:
                raise ValueError("MatrixCollision: the bands at k + q/2 and k - q/2 do not overlap (q too large or a "
                                 "band crossing); use a RelaxationRates collision")
            sp_m = dict(sp_m, T=sp_m["T"] / M[..., None, :], Ti=sp_m["Ti"] * M[..., :, None])
        ctx = _Context(g, self.T, q, float(omega), sp_p, sp_m)
        ctx.kp, ctx.km = kp, km
        return ctx

    def _mixed(self, ctx, X):
        return ctx.p["Ti"] @ X @ ctx.m["T"]

    def _core(self, ctx, shift, St, Yt):
        """Solve shift o N + C[N - Y] = S (populations and coherences, block-diagonal collisions)."""
        d = ctx.grid.d
        eye = np.eye(d, dtype=bool)
        N = self.coherences.solve(ctx, shift, St, Yt)
        sd = np.diagonal(shift, axis1=-2, axis2=-1)
        b = np.diagonal(St, axis1=-2, axis2=-1) + self.populations.apply(ctx, np.diagonal(Yt, axis1=-2, axis2=-1))
        gpop = self.populations.solve(ctx, sd, b)
        N = np.where(eye, 0.0, N)
        N[..., np.arange(d), np.arange(d)] = gpop
        return N

    def _collide(self, ctx, X):
        d = ctx.grid.d
        eye = np.eye(d, dtype=bool)
        out = np.where(eye, 0.0, self.coherences.apply(ctx, X))
        out[..., np.arange(d), np.arange(d)] = self.populations.apply(ctx, np.diagonal(X, axis1=-2, axis2=-1))
        return out

    def _charge_functional(self, ctx, kind):
        """Ot with Tr[O N] = Tr[Ot Nt]:  Ot = T_-^{-1} O T_+ (heat: O = (K_+ + K_-)/2 inside the trace)."""
        g = ctx.grid
        if kind == "heat":
            A = ctx.m["Ti"] @ ctx.p["K"] @ ctx.p["T"]; B = ctx.m["Ti"] @ ctx.m["K"] @ ctx.p["T"]
            Ot = 0.5 * (A + B)
        else:
            Ot = ctx.m["Ti"] @ g.charge(kind) @ ctx.p["T"]
        w = g.nambu * g.meas[:, None, None]
        return lambda X: complex(np.sum(w * np.swapaxes(Ot, -1, -2) * X))

    def solve(self, q, omega=0.0, drive="temperature", workers=None):
        """WignerState for a drive of unit amplitude at wave vector q (2-vector) and frequency omega
        (e^{i q.r - i omega t})."""
        g = self.grid
        dr = Drive.make(drive)
        ctx = self.context(q, omega, workers)
        Lp, Lm = ctx.p["L"], ctx.m["L"]
        shift = -1j * ctx.omega + 1j * (Lp[..., :, None] - Lm[..., None, :])
        zero = np.zeros((g.P, g.d, g.d), complex)
        if dr.perturbation is not None:
            dK = np.broadcast_to(dr.perturbation(ctx), (g.P, g.d, g.d))
            dKt = self._mixed(ctx, dK)
            wp, wm = g.occ(Lp, self.T), g.occ(Lm, self.T)
            St = -1j * dKt * (wm[..., None, :] - wp[..., :, None])
        else:
            St = zero
        if dr.source is not None:
            St = St + self._mixed(ctx, np.broadcast_to(dr.source(ctx), (g.P, g.d, g.d)))
        Yt = zero if dr.target is None else self._mixed(ctx, np.broadcast_to(dr.target(ctx), (g.P, g.d, g.d)))
        N = self._core(ctx, shift, St, Yt)
        mu = {}
        if self.conserved:
            nc = len(self.conserved)
            Xt = [self._mixed(ctx, np.broadcast_to(g.X_chemical(c, self.T), (g.P, g.d, g.d)))
                  for c, _ in self.conserved]
            Nd = [self._core(ctx, shift, zero, X) for X in Xt]
            F = [self._charge_functional(ctx, c) for c, _ in self.conserved]
            R0 = self._collide(ctx, N - Yt)
            Rd = [self._collide(ctx, Nd[j] - Xt[j]) for j in range(nc)]
            A = np.zeros((nc, nc), complex); b = np.zeros(nc, complex)
            for i, (c, gm) in enumerate(self.conserved):
                b[i] = -F[i](R0) + gm * F[i](N - Yt)
                for j in range(nc):
                    A[i, j] = F[i](Rd[j]) - gm * F[i](Nd[j])
            m = np.linalg.solve(A, b)
            for j, (c, _) in enumerate(self.conserved):
                N = N + m[j] * Nd[j]
                mu[c] = complex(m[j])
        return WignerState(ctx, N, mu, Yt)

    # ---------------------------------------------------------------- many (q, omega)
    def responses(self, qs, omegas=0.0, drive="temperature", observables=(("density", "spin"),), workers=None,
                  per_orbital=False):
        """Observables for every pair (q, omega): qs (n, 2), omegas a number or (n,).  observables: tuples
        ('density', kind[, deviation]) or ('current', a, kind[, ordering]) or ('mu', charge).  Returns a complex array
        (n, n_obs) (per_orbital: (n, n_obs, d)).  The pairs run on `workers` processes (parallel.pmap), in order."""
        qs = np.asarray(qs, float).reshape(-1, 2)
        om = np.broadcast_to(np.asarray(omegas, float), (len(qs),))
        items = list(zip(range(len(qs)), qs, om))

        def one(item):
            _, q, w = item
            st = self.solve(q, w, drive, workers=1)
            row = []
            for ob in observables:
                if ob[0] == "density":
                    row.append(st.density(ob[1], per_orbital, *(ob[2:3] or (False,))))
                elif ob[0] == "current":
                    row.append(st.current(ob[1], ob[2], *(ob[3:4] or ("symmetric",)), per_orbital=per_orbital))
                elif ob[0] == "mu":
                    v = st.mu.get(ob[1], 0.0)
                    row.append(np.full(self.grid.d, v) if per_orbital else v)
                else:
                    raise ValueError(f"unknown observable {ob!r}")
            return np.array(row)
        return np.array(parallel.pmap(one, items, workers=workers))


# ====================================================================== diagonal Boltzmann (reference)
def diagonal_boltzmann(solver, q, omega, b, exact=True):
    """Band-diagonal Boltzmann equation in Fourier space with the solver's population collision,
        (-i omega + i dE_n(k, q) + C) g = b,   dE = L_n(k + q/2) - L_n(k - q/2) (exact=True) or q.v_n(k),
    a minimal reference for the population block of the Wigner equation (no coherences).  The full space-time
    Boltzmann engine (relaxons, (q, omega) maps) is engines/spacetime.py; both share this population block."""
    g = solver.grid
    ctx = solver.context(q, omega, workers=1)
    if exact:
        dE = ctx.p["L"] - ctx.m["L"]
    else:
        V = g.velocity(g.k)
        sp0 = g.base
        v = [np.real(np.diagonal(sp0["Ti"] @ V[a] @ sp0["T"], axis1=-2, axis2=-1)) for a in (0, 1)]
        dE = q[0] * v[0] + q[1] * v[1]
        ctx = _Context(g, solver.T, q, omega, sp0, sp0)
    return solver.populations.solve(ctx, -1j * omega + 1j * dE, b)


# ====================================================================== real-space profiles
def profile(qs, amplitudes, r):
    """Fourier synthesis sum_j A_j e^{i q_j . r} at the points r (n_r, 2); qs (n, 2), amplitudes (n,) or (n, m)."""
    ph = np.exp(1j * np.asarray(r, float).reshape(-1, 2) @ np.asarray(qs, float).reshape(-1, 2).T)
    return ph @ np.asarray(amplitudes)
