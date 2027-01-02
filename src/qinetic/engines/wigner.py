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
  * the whole density matrix: FullCollision, the microscopic linearized collision operator of populations AND
    coherences (section FULL COLLISION OPERATOR below);
  * coherences only (with a separate population operator): CoherenceRTA, the relaxation-time rates
    Gamma_mn = (Gamma_m(k + q/2) + Gamma_n(k - q/2))/2 of Simoncelli et al., kept as an option and as the secular
    limit the full operator is checked against.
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

FULL COLLISION OPERATOR (FullCollision)
---------------------------------------
Second order in the scatterer (Born) and Markov, the collision integral of the one-body density matrix is
        J[N] = - int_0^inf dt < [W, [e^{-iKt} W e^{iKt}, N]] >,          W = eta U (bosons: the generator perturbation),
the Redfield / quantum-kinetic form of D. Culcer, A. Sekine and A. H. MacDonald, PRB 96, 035106 (2017), Eq. (9)
(also Sekine, Culcer and MacDonald, PRB 96, 235134 (2017)).  The Wigner transport equation of Simoncelli et al.
(PRX 12, 041011 (2022)) uses its relaxation-time form on the coherences; the Kubo (Green's function) formulation of
G. Caldarelli, M. Simoncelli, N. Marzari, F. Mauri and L. Benfatto, PRB 106, 024312 (2022) agrees with it in the
quasiparticle regime (linewidths in the propagators, no in-scattering vertex): the terms beyond it are the
in-scattering and population <-> coherence blocks below.
Keeping the energy-conserving part pi delta(L - L') of the time integral (Gaussian of width sigma; the principal part,
a band renormalization, is dropped as in Culcer et al.), in the mixed eigenbasis at k +- q/2 (exact in q: the
impurity transfers the same momentum to both sides of the Wigner pair):
        J[N]_mn = -pi sum <W_ma W_ab N_bn d(L_a - L_b) + N_ma W_ab W_bn d(L_a - L_b)
                           - W_ma N_ab W_bn [d(L_b - L_n) + d(L_m - L_a)]>,
(extrinsic_nonlinear.BornCollisions, the code of the second-order extrinsic responses, with the intermediate
states of the out-scattering terms on the same shifted k set as the in-scattering ones: exact local conservation at
any q on the grid, _conserving_born).  Its blocks:
  * populations (m = n): the golden rule 2 pi n V0^2 |t^dag U t'|^2 delta (in- and out-scattering): EXACTLY the
    operator C of lifetimes.Lifetimes / impurity.ImpurityChannel on the same states (tests);
  * coherences (m != n): the dephasing (Gamma_m + Gamma_n)/2 (Gamma the golden-rule out-scattering rates: the
    CoherenceRTA rates) plus in-scattering into coherences and coherence mixing at the same k;
  * population <-> coherence: the disorder-induced interband coherence (side jump) and its feedback (skew-type
    terms), and, through the q dependence of J_q, the anomalous distribution (coordinate shift of the scattering).
Gilbert damping enters exactly through the LLG equation in the boson basis, i dpsi/dt = K psi + A eta dpsi/dt
(lifetimes.GilbertDamping): to first order in A = diag(alpha), dpsi/dt = -i K psi - A H psi, so
        C_G[N] = A H_+ N + N eta H_- A eta,
whose population block is the Gilbert rate 2 alpha E t^dag t of lifetimes.GilbertDamping and whose coherence block is
(Gamma_m + Gamma_n)/2 plus the non-secular terms alpha s_m (T^dag T)_mn L_n of a para-unitary (BdG) basis (zero for a
ferromagnet in a unit metric: there the full Gilbert operator IS the relaxation-time one).  Channels without a
coherence-resolved form (inelastic magnon-magnon, magnon-phonon operators given on the populations) enter with
their population operator and the secular limit (Gamma_m + Gamma_n)/2 on the coherences (stated in FullCollision).
Statistical drives: the bath channels (Gilbert, RelaxationRates, inelastic population operators) relax to the
drive's local equilibrium N_loc; elastic impurities know no temperature and act on N itself, J_q[N] =
J_q[N - N_loc] + (J_q - J_0)[N_loc] (J_0 annihilates a function of K up to the broadening): the second term is the
in-scattering from the displaced local equilibrium, the anomalous distribution of the side-jump theory.
Conservation: a local scatterer conserves the local density of every charge that commutes with it (Tr of a
commutator), at any q; elastic scattering conserves the energy on shell (up to the broadening sigma).  For
well-separated bands (|L_m - L_n| >> Gamma) the coherences are slaved to i (L_m - L_n) and the full operator gives
the relaxation-time longitudinal response up to a small coherence correction (tutorial 67, 24 x 24 grid,
Delta / Gamma = 3-16: |D / D_Boltzmann - 1| ~ 1e-4 with the full operator, ~1e-8 with relaxation-time coherences;
almost all of it from the same-k population-coherence mixing of the impurity kernel).  The Hall response gains
the extrinsic terms of order tau^0 (side jump, anomalous distribution and the Born
part of the intrinsic skew), independent of the disorder strength: on the massive Dirac model they reproduce
sj + adist + sk(4a)/3 of Sinitsyn et al. (2007) within 0.3% (tutorial 67; the Born ladder carries 1/3 of the 4a skew
term).

BOLTZMANN = WIGNER PROJECTED ON THE POPULATIONS
-----------------------------------------------
With drift='linear' and the coherences pinned (FullCollision(..., pin_coherences=True) or a decoupled
CoherenceRTA), the population block is exactly the space-time Boltzmann equation of engines.spacetime with the same
operator (MatrixCollision.from_spacetime / from_linear_boltzmann share its relaxons): chi(q, omega), D and the
relaxation lengths coincide to round-off (tests).  The coherences enter the populations as the Nakajima-Zwanzig
self-energy Sigma = C_PQ (shift_Q + C_QQ)^-1 C_QP (a Schur complement); with CoherenceRTA it vanishes (C_PQ = 0),
with the full operator C_QQ couples all k and the Schur complement costs as much as the full solve.

KNOWN LIMITATIONS (this version)
  * The full operator is dense, (P d^2)^2: grids up to N ~ 36 for d = 2 (memory ~0.5 GB per (q, omega) worker).
  * Inelastic channels (four-magnon, magnon-phonon) act on the coherences only through their secular dephasing.
  * MatrixCollision couples the populations of different k through the eigenvectors at k +- q/2; their relative
    phases and norms are fixed by a parallel-transport choice (T_+^-1 T_- = 1 on the diagonal), exact to O(q) for
    non-degenerate bands (collinear orders: degenerate bands are resolved into S^z eigenstates, as in QKTGrid).
  * Linear response, infinite medium (boundaries only through images, e.g. tutorial 65).
"""
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import scipy.sparse.linalg as spla

from .. import parallel
from .diagonalize import colpa_grid
from .statistics import statistics_of
from .collisions import mode_rates

__all__ = ["atomic_bloch", "WignerGrid", "DiagonalCollision", "RelaxationRates", "MatrixCollision",
           "OffDiagonalCollision", "CoherenceRTA", "FullCollision", "Drive", "WignerSolver", "WignerState",
           "diagonal_boltzmann",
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
        self._charges = model.species.charges
        hop, pos = self.hop, self.pos
        self._Hfun = lambda kk: atomic_bloch(hop, lat, pos, kk)
        self._dHfun = lambda kk, a: atomic_bloch(hop, lat, pos, kk, (a,))
        self._cache = {}
        self.base = self.spectrum(self.k)

    @classmethod
    def continuum(cls, H, dH, k, weights, stats="fermi", eta=None, positions=None, nambu=1.0, charges=None,
                  degen_tol=1e-7, workers=None):
        """A continuum model (e.g. a massive Dirac cone, impurity.dirac_hamiltonian) on any k points with weights
        (sum_k w_k F = int d^2k/(2 pi)^2 F, e.g. extrinsic_nonlinear.polar_grid): H(k) (P, d, d) and dH(k, a) in the
        position-including gauge (positions: intracell positions, default zero).  stats: 'fermi', 'bose' or an
        object with occ, occ_dT, docc_dE (e.g. an energy window for shell kernels).  charges: {name: (d, d)}
        ('number' = 1 by default; 'spin' if given)."""
        self = cls.__new__(cls)
        self.model, self.lattice, self.cell_area = None, None, 1.0
        self.k = np.atleast_2d(np.asarray(k, float))
        self.shape = (len(self.k),)
        self.P = len(self.k)
        self.meas = np.broadcast_to(np.asarray(weights, float), (self.P,)).copy()
        self.hop = None
        d = np.asarray(H(self.k[:1])).shape[-1]
        self.pos = np.zeros((d, 2)) if positions is None else np.asarray(positions, float)
        self.eta = np.ones(d) if eta is None else np.asarray(eta, float)
        self.d = d
        self.herm = bool(np.all(self.eta == 1.0))
        self.bdg = False
        self.nambu = float(nambu)
        if isinstance(stats, str):
            from .statistics import Fermi, Bose
            stats = Fermi() if stats == "fermi" else Bose()
        self.stats = stats
        self.tol, self.workers = degen_tol, workers
        self._charges = {"number": np.eye(d)} if charges is None else dict(charges)
        Sz = self._charges.get("spin")
        self.has_spin = Sz is not None
        self._Q = None if Sz is None else self.eta[:, None] * np.asarray(Sz, float)
        self._Hfun = lambda kk: np.asarray(H(np.atleast_2d(kk)), complex)
        self._dHfun = lambda kk, a: np.asarray(dH(np.atleast_2d(kk), a), complex)
        self._cache = {}
        self.base = self.spectrum(self.k)
        return self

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
        return self._Hfun(np.asarray(k, float).reshape(-1, 2))

    def periodic_H(self, k):
        """H in the periodic (lattice) gauge, H_per(k)_ab = e^{i k.r_a} H(k)_ab e^{-i k.r_b}
        (extrinsic_nonlinear.Bands)."""
        k = np.asarray(k, float).reshape(-1, 2)
        ph = np.exp(1j * k @ self.pos.T)
        return ph[:, :, None] * self.H(k) * np.conj(ph)[:, None, :]

    def K(self, k):
        return self.eta[:, None] * self.H(k)

    def velocity(self, k):
        """[V_x, V_y] = d_a K (atomic gauge), exact from the Bloch table."""
        k = np.asarray(k, float).reshape(-1, 2)
        return [self.eta[:, None] * self._dHfun(k, a) for a in (0, 1)]

    def band_velocities(self):
        """v_n(k) = Re (T^-1 V_a T)_nn at the grid points, (P, d, 2) (the drift of the linear-drift mode)."""
        if "vband" not in self._cache:
            V = self.velocity(self.k)
            b = self.base
            self._cache["vband"] = np.stack([np.real(np.diagonal(b["Ti"] @ V[a] @ b["T"], axis1=-2, axis2=-1))
                                             for a in (0, 1)], -1)
        return self._cache["vband"]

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
        ch = self._charges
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
    on the midpoint grid, as in the Boltzmann equation in Fourier space).

    Solve.  Built from the symmetric form (from_linear_boltzmann(C, W, ...): W dphi/dt = -C phi, C = C^T) the
    population equation (diag(s) + C W^-1) g = b is solved in the relaxon basis of engines.spacetime
    (SpaceTimeBoltzmann.relaxons: A = W^-1/2 C W^-1/2 = Theta Lambda Theta^T, decomposed once and shared by every
    (q, omega)): with y = W^-1/2 g, (Lambda + Theta^T diag(s) Theta) z = Theta^T W^-1/2 b, y = Theta z (exact with
    all relaxons; n_relaxons keeps the slowest ones, a Galerkin reduction).  method 'auto' uses it up to
    RELAXON_MAX states, 'direct' always solves the population matrix (dense LU, sparse LU or GMRES)."""
    needs_gauge = True
    RELAXON_MAX = 6000

    def __init__(self, C, fallback=0.0, method="direct", n_relaxons=None):
        self.method, self.n_relaxons = method, n_relaxons
        self._sym = None
        self._stb = None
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
    def from_linear_boltzmann(cls, C, W, index, size, fallback=0.0, method="auto", n_relaxons=None):
        """Operator of time_dependent.LinearBoltzmann form, W dphi/dt = -C phi, dn = W phi (uniform measure of the
        states): on the populations C W^-1.  index: flat population index (p * d + n) of every state of C (e.g. from
        match_states); size: P d of the grid.  method: 'auto' / 'relaxon' (engines.spacetime relaxons, class text)
        or 'direct'."""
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
        out = cls(full, fallback, method=method, n_relaxons=n_relaxons)
        out._sym = (C, W, index)
        return out

    @classmethod
    def from_spacetime(cls, stb, index, size, fallback=0.0, method="auto"):
        """The populations of an engines.spacetime.SpaceTimeBoltzmann (same C, W, active modes, relaxons shared):
        index maps its states (length stb.P) to the flat population index p * d + n of the grid."""
        index = np.asarray(index, int)
        out = cls.from_linear_boltzmann(stb.C, stb.W, index[stb.active], size, fallback, method, stb.n_relaxons)
        out._sym = (stb.C, stb.W, np.asarray(index, int))       # indexed by the states of stb (active subset)
        out._stb = stb
        return out

    @property
    def spacetime(self):
        """The engines.spacetime.SpaceTimeBoltzmann of the symmetric form (relaxons), built on first use."""
        if self._stb is None:
            if self._sym is None:
                raise ValueError("MatrixCollision: no symmetric form (build it with from_linear_boltzmann)")
            from .spacetime import SpaceTimeBoltzmann
            C, W, _ = self._sym
            self._stb = SpaceTimeBoltzmann(C, W, np.zeros((len(W), 1)), tol=0.0, w_floor=0.0,
                                           n_relaxons=self.n_relaxons, workers=1)
        return self._stb

    def _use_relaxons(self):
        if self._sym is None or self.method == "direct":
            return False
        return self.method == "relaxon" or len(self._sym[1]) <= self.RELAXON_MAX

    def _solve_relaxon(self, s, x):
        """(diag(s) + C W^-1) g = x in the relaxon basis (class text); states outside C: x / (s + fallback)."""
        stb = self.spacetime
        rel = stb.relaxons()
        idx = self._sym[2][stb.active]
        out = x / np.where(s != 0, s, 1.0)
        Th, sq = rel["Theta"], stb._sq
        M = np.diag(rel["rates"].astype(complex)) + Th.T @ (s[idx][:, None] * Th)
        z = np.linalg.solve(M, Th.T @ (x[idx] / sq))
        out[idx] = sq * (Th @ z)
        return out

    def rates(self, ctx):
        return self.diag.reshape(ctx.grid.P, ctx.grid.d)

    def apply(self, ctx, g):
        x = g.ravel()
        y = self.C @ x if self.kind != "operator" else self.C.matvec(x)
        return (np.asarray(y).ravel() + self.extra * x).reshape(g.shape)

    def solve(self, ctx, shift, b):
        s = shift.ravel() + self.extra
        x = b.ravel()
        if self._use_relaxons():
            return self._solve_relaxon(s.astype(complex), x.astype(complex)).reshape(b.shape)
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


def _conserving_born():
    """extrinsic_nonlinear.BornCollisions with the intermediate states of the out-scattering terms (W W~ N, N W~ W)
    summed over the same shifted k set as those of the in-scattering terms (k' + q/2 on the left, k' - q/2 on the
    right).  Both are quadratures of the same integral (identical at q = 0); with the same set every collision
    term is the trace of a commutator on the grid, so a local scatterer conserves the local density of every charge
    that commutes with it EXACTLY at any q (with the unshifted set: only up to the k quadrature, which leaks into
    q^2 quantities such as D)."""
    from .extrinsic_nonlinear import BornCollisions

    class ConservingBorn(BornCollisions):
        def _vertices_rows(self, i, q, r, ctx):
            k = self.b.k
            kp, km = k + 0.5 * q, k - 0.5 * q
            e0, ep, em = ctx
            sub = lambda e: tuple(x[r] for x in e)
            W_pp = self._W(i, kp[r], kp)
            W_mm = self._W(i, km, km[r])
            Y_pp_c = self._Y(ep, sub(ep), self._W(i, kp, kp[r]))          # [k', k_r]
            Y_mm_r = self._Y(sub(em), em, self._W(i, km[r], km))          # [k_r, k']
            Y_mm = self._Y(em, sub(em), W_mm)
            Y_pp = self._Y(sub(ep), ep, W_pp)
            return W_pp, Y_pp_c, Y_mm_r, W_mm, W_pp, Y_mm, Y_pp, W_mm

    return ConservingBorn


class FullCollision(OffDiagonalCollision):
    """Linearized collision operator of the WHOLE density matrix (populations and coherences coupled), from the
    microscopic processes (module text, FULL COLLISION OPERATOR):

      impurities  impurity.ImpurityChannel list (e.g. impurity.site_impurities, white_noise): the Born-Markov
                  (Redfield) collision integral J_q = -<[W, [W~, N_q]]> of extrinsic_nonlinear.BornCollisions, exact in
                  q, Gaussian energy delta of width sigma (cut at cutoff sigma), bosonic metric (W = eta U);
      alpha       Gilbert damping (a number or one value per component), the LLG equation in the boson basis:
                  C_G[N] = A H_+ N + N eta H_- A eta, A = diag(alpha) (H_+- = H(k +- q/2));
      populations any DiagonalCollision of channels without a coherence-resolved form (e.g. a MatrixCollision of
                  inelastic magnon-magnon or magnon-phonon operators): its population block, and on the coherences
                  its secular (Bloch-Redfield) limit, the dephasing (Gamma_m + Gamma_n)/2 (stated: no in-scattering
                  into coherences for these channels).

    C (P d^2, P d^2) is built per q in the mixed eigenbasis (T_+^-1 . T_-) of the context, k blocks of the Born part
    on parallel.pmap (workers; identical results for any number of workers).  solve: dense LU of shift + C (cached
    for the last (q, omega)); pin_coherences=True solves only the population block with the coherences held at the
    drive's local equilibrium (the band Boltzmann equation of the same population block: the reference of the
    coherence corrections).  Sizes: P d^2 unknowns (N = 24, d = 2: 2304; N = 36: 5184).
    fourth=True adds the fourth-order (a + b) skew rates of omega^(4a) (BornCollisions.superoperator4, population block,
    momentum local; scaled(s) multiplies them by s^2): the Born-Markov (Redfield) ladder carries only part (c), so
    with fourth=True the Hall response is that of the stationary form (engines.extrinsic_nonlinear, BORN FORMS).  Off
    by default, so the population block stays the golden-rule operator of Lifetimes."""
    full = True

    def __init__(self, grid, impurities=(), sigma=None, cutoff=8.0, alpha=0.0, populations=None, principal=False,
                 workers=None, pin_coherences=False, fourth=False):
        self.grid = grid
        self.alpha = alpha
        self.pop = populations
        self.needs_gauge = bool(populations is not None and populations.needs_gauge)
        self.workers, self.pin = workers, bool(pin_coherences)
        self.born = None
        self.fourth = bool(fourth)
        self._sup4 = None
        chs = list(impurities) if impurities is not None else []
        if chs:
            if sigma is None:
                raise ValueError("FullCollision: impurities need the width sigma of the energy delta")
            from .extrinsic_nonlinear import Bands
            BornCollisions = _conserving_born()
            b0 = grid.base
            ph = np.exp(1j * grid.k @ grid.pos.T)                   # atomic -> periodic gauge (Bands convention)
            bands = Bands(grid.k, grid.meas, grid.periodic_H, grid.eta, grid.pos, grid.stats, grid.nambu, None, None,
                          b0["L"], ph[:, :, None] * b0["T"], b0["Ti"] * np.conj(ph)[:, None, :], Q=grid._Q,
                          cell_area=grid.cell_area)
            self.born = BornCollisions(bands, chs, sigma, cutoff, principal=principal)
        if self.born is None and not np.any(alpha) and populations is None:
            raise ValueError("FullCollision: give impurities, alpha or populations")
        self.factor = 1.0
        self.method = "lu"
        self._store = {"mat": (None, None)}          # shared by pinned() / scaled() copies
        self._lu = (None, None)

    def _copy(self):
        out = FullCollision.__new__(FullCollision)
        out.__dict__.update(self.__dict__)
        out._lu = (None, None)
        return out

    def pinned(self):
        """The same operator with the coherences pinned to the local equilibrium (populations only: the band
        Boltzmann equation of the same, q-dependent, population block)."""
        out = self._copy()
        out.pin = True
        return out

    def schur(self, local=False):
        """The same operator solved through the populations (schur_solve; local: k-local coherence block)."""
        out = self._copy()
        out.method = "schur_local" if local else "schur"
        return out

    def scaled(self, s):
        """s C (e.g. the disorder concentration times s when only impurities are present), same stored matrix."""
        out = self._copy()
        out.factor = self.factor * float(s)
        return out

    def population_operator(self):
        """The q = 0 population block of C as a MatrixCollision (on the eigenbasis of the grid): with CoherenceRTA it
        is the relaxation-time treatment of the coherences with the same microscopic population operator."""
        g = self.grid
        ctx = _Context(g, 0.0, np.zeros(2), 0.0, g.base, g.base)
        ctx.drift = "exact"
        C = self.matrix(ctx).reshape(g.P, g.d, g.d, g.P, g.d, g.d)
        Cp = np.einsum("kmmlnn->kmln", C).reshape(g.P * g.d, g.P * g.d)
        if np.max(np.abs(Cp.imag)) <= 1e-12 * max(np.max(np.abs(Cp)), 1e-300):
            Cp = Cp.real
        return MatrixCollision(np.array(Cp))

    # ---------------------------------------------------------------- the superoperator
    @staticmethod
    def _key(ctx):
        return (tuple(np.round(np.asarray(ctx.q), 15)), getattr(ctx, "drift", "exact"))

    def matrix(self, ctx):
        """C on the mixed eigenbasis of ctx, (P d^2, P d^2), index (k, m, n) of Nt_mn(k) (times factor)."""
        C = self._matrix(ctx)
        if self.factor == 1.0:
            return C
        if self.fourth and self.born is not None:          # the fourth-order part scales with factor^2
            return self.factor * C + (self.factor ** 2 - self.factor) * self._store["c4"][1]
        return self.factor * C

    def _matrix(self, ctx):
        key = self._key(ctx)
        if self._store["mat"][0] == key:
            return self._store["mat"][1]
        g = ctx.grid
        P, d = g.P, g.d
        Tp, Tip, Tm, Tim = ctx.p["T"], ctx.p["Ti"], ctx.m["T"], ctx.m["Ti"]
        C = np.zeros((P, d, d, P, d, d), complex)
        eye = np.eye(d)
        kk = np.arange(P)
        if self.born is not None:
            qb = np.zeros(2) if getattr(ctx, "drift", "exact") == "linear" else ctx.q
            Sup, _ = self.born.superoperator(qb, workers=self.workers)
            Sup = Sup.reshape(P, d, d, P, d, d)
            T0, Ti0 = g.base["T"], g.base["Ti"]
            A, B = Ti0 @ Tp, Tim @ T0                       # Born basis X~ = A Nt B (input)
            Ai, Bi = Tip @ T0, Ti0 @ Tm                     # Nt = Ai J~ Bi (output)
            S1 = np.einsum("kax,kxylbc->kaylbc", Ai, Sup, optimize=True)
            S1 = np.einsum("kaylbc,kyd->kadlbc", S1, Bi, optimize=True)
            S1 = np.einsum("kadlxy,lxb,lcy->kadlbc", S1, A, B, optimize=True)
            C -= S1                                         # dN/dt = J = -C
            self._store["imp"] = (key, (-S1).reshape(P * d * d, P * d * d), (A, B, Ai, Bi))
            del Sup, S1
            if self.fourth:                                 # (a + b) skew of omega^(4a): momentum local, ~ (n V0^2)^2
                if self._sup4 is None:
                    self._sup4 = self.born.superoperator4().reshape(P, d, d, P, d, d)
                S4 = np.einsum("kax,kxylbc->kaylbc", Ai, self._sup4, optimize=True)
                S4 = np.einsum("kaylbc,kyd->kadlbc", S4, Bi, optimize=True)
                S4 = np.einsum("kadlxy,lxb,lcy->kadlbc", S4, A, B, optimize=True)
                C -= S4
                self._store["c4"] = (key, (-S4).reshape(P * d * d, P * d * d))
                del S4
        if np.any(self.alpha):
            a = np.broadcast_to(np.asarray(self.alpha, float), (d,))
            Dm = (a * g.eta)[:, None]
            At = (Tip @ (Dm * Tp)) * ctx.p["L"][:, None, :]          # (T_+^-1 A eta T_+) diag(L_+)
            Bt = ctx.m["L"][:, :, None] * (Tim @ (Dm * Tm))          # diag(L_-) (T_-^-1 A eta T_-)
            C[kk, :, :, kk, :, :] += (np.einsum("kab,dc->kadbc", At, eye)
                                      + np.einsum("ab,kcd->kadbc", eye, Bt))
        if self.pop is not None:
            n = P * d
            if isinstance(self.pop, MatrixCollision):
                Cp = self.pop.C.toarray() if self.pop.kind == "sparse" else (
                    self.pop.C.matmat(np.eye(n)) if self.pop.kind == "operator" else np.asarray(self.pop.C))
                Cp = Cp + np.diag(self.pop.extra)
            else:
                Cp = np.diag(self.pop.rates(ctx).ravel())
            Cp = Cp.reshape(P, d, P, d)
            for m in range(d):
                for nn in range(d):
                    C[:, m, m, :, nn, nn] += Cp[:, m, :, nn]
            G = CoherenceRTA(self.pop).gamma(ctx)
            off = ~np.eye(d, dtype=bool)
            for m in range(d):
                for nn in range(d):
                    if off[m, nn]:
                        C[kk, m, nn, kk, m, nn] += G[:, m, nn]
        C = C.reshape(P * d * d, P * d * d)
        self._store["mat"] = (key, C)
        return C

    def apply(self, ctx, X):
        return (self.matrix(ctx) @ X.ravel()).reshape(X.shape)

    def _born_source(self, ctx, Y):
        """-(C_imp,q - C_imp,0)[Y] (flat): elastic impurities do not know the bath; they act on N itself,
        J_q[N] = J_q[N - Y] + J_q[Y], and J_0 annihilates a local equilibrium Y = f(K) (up to the broadening, dropped
        as in extrinsic_nonlinear), so J_q[Y] -> (J_q - J_0)[Y]: the coordinate shift of the scattering in the
        local-equilibrium gradient (the anomalous distribution of N. A. Sinitsyn et al., PRB 75, 045315 (2007)).
        Zero at q = 0, with drift "linear" and without impurities."""
        if self.born is None or getattr(ctx, "drift", "exact") == "linear" or not np.any(ctx.q) or not np.any(Y):
            return 0.0
        self._matrix(ctx)
        _, Cq, (A, B, Ai, Bi) = self._store["imp"]
        if "imp0" not in self._store:
            Sup0, _ = self.born.superoperator(np.zeros(2), workers=self.workers)
            self._store["imp0"] = -Sup0
        P, d = ctx.grid.P, ctx.grid.d
        Yb = (A @ Y.reshape(P, d, d) @ B).ravel()                       # to the q = 0 eigenbasis at k
        J0Y = Ai @ (self._store["imp0"] @ Yb).reshape(P, d, d) @ Bi
        return self.factor * (J0Y.ravel() - Cq @ Y.ravel())

    def solve(self, ctx, shift, S, Y):
        """N with shift o N + C[N - Y] - (J_q - J_0)[Y] = S (all blocks; impurities: _born_source;
        pin_coherences: populations only, coherences = Y)."""
        C = self.matrix(ctx)
        shape = S.shape
        P, d = ctx.grid.P, ctx.grid.d
        rhs = S.ravel() + C @ Y.ravel() + self._born_source(ctx, Y)
        key = (self._key(ctx), complex(ctx.omega), self.factor, shift.tobytes())
        if self.pin:
            pop = (np.arange(P)[:, None] * d * d + np.arange(d)[None, :] * (d + 1)).ravel()
            Yf = Y.ravel().copy()
            Yf[pop] = 0.0
            b = rhs[pop] - C[np.ix_(pop, np.arange(len(rhs)))] @ Yf
            A = C[np.ix_(pop, pop)] + np.diag(shift.reshape(P, d * d)[:, ::d + 1].ravel())
            out = Y.astype(complex).ravel().copy()
            out[pop] = np.linalg.solve(A, b)
            return out.reshape(shape)
        if self.method != "lu":
            return self.schur_solve(ctx, shift, S, Y, local=self.method == "schur_local")
        if self._lu[0] != key:
            self._lu = (key, sla.lu_factor(C + np.diag(shift.ravel())))
        return sla.lu_solve(self._lu[1], rhs).reshape(shape)

    def schur_solve(self, ctx, shift, S, Y, local=False):
        """The same solution through the populations (Nakajima-Zwanzig projection, module text): with A = shift + C,
            (A_PP - Sigma) N_P = r_P - A_PQ A_QQ^-1 r_Q,   Sigma = A_PQ A_QQ^-1 A_QP,   N_Q = A_QQ^-1 (r_Q - A_QP N_P),
        r = S + C Y.  local=False: exact (equal to solve; A_QQ couples all k, so it costs as much).  local=True:
        A_QQ replaced by its k-diagonal blocks (dephasing, Gilbert and the same-k coherence mixing; the in-scattering
        of coherences from k' != k dropped): a batched (d^2 - d)-block inverse, then one population solve of size P d,
        the cost of the Boltzmann equation; its error measures the in-scattering of coherences."""
        C = self.matrix(ctx)
        P, d = ctx.grid.P, ctx.grid.d
        n = P * d * d
        A = C + np.diag(shift.ravel())
        rhs = S.ravel() + C @ Y.ravel() + self._born_source(ctx, Y)
        diag_mask = np.eye(d, dtype=bool).ravel()
        pp = (np.arange(P)[:, None] * d * d + np.flatnonzero(diag_mask)[None, :]).ravel()
        qq = (np.arange(P)[:, None] * d * d + np.flatnonzero(~diag_mask)[None, :]).ravel()
        App, Apq, Aqp = A[np.ix_(pp, pp)], A[np.ix_(pp, qq)], A[np.ix_(qq, pp)]
        nq = d * d - d
        if local:
            A4 = A.reshape(P, d * d, P, d * d)
            blocks = A4[np.arange(P), :, np.arange(P), :][:, ~diag_mask][:, :, ~diag_mask]      # (P, nq, nq)
            inv = np.linalg.inv(blocks)
            qinv = lambda X: np.einsum("kab,kb...->ka...", inv, X.reshape((P, nq) + X.shape[1:])).reshape(X.shape)
        else:
            lu = sla.lu_factor(A[np.ix_(qq, qq)])
            qinv = lambda X: sla.lu_solve(lu, X)
        G_qp = qinv(Aqp)
        g_q = qinv(rhs[qq])
        Np = np.linalg.solve(App - Apq @ G_qp, rhs[pp] - Apq @ g_q)
        out = np.empty(n, complex)
        out[pp] = Np
        out[qq] = g_q - G_qp @ Np
        return out.reshape(S.shape)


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
    V = g.eta[:, None] * g._dHfun(np.asarray(k, float).reshape(-1, 2), a)
    O = sp["K"] if kind == "heat" else g.charge(kind)
    return 0.5 * (O @ V + V @ O)


class WignerSolver:
    """The linear Wigner equation on a WignerGrid at temperature T.

    populations : DiagonalCollision (default RelaxationRates(tau))
    coherences  : OffDiagonalCollision (default CoherenceRTA with the population rates), or a FullCollision (the
                  microscopic operator of the whole density matrix; then populations must be None: they are part
                  of it)
    conserved   : [(charge, gamma)], Mermin's conserving relaxation (module text); charge 'spin', any species charge
                  or 'heat'
    drift       : 'exact' (default: L_m(k + q/2) - L_n(k - q/2), the equation exact in q) or 'linear' (first order
                  in q on the eigenbasis at k: i(L_m - L_n) + i q.(v_m + v_n)/2, i.e. the drift i q.v of the
                  Boltzmann equation of engines.spacetime on the populations; for cross-checks, statistical drives
                  and sources only)
    """

    def __init__(self, grid, T, tau=None, populations=None, coherences=None, conserved=(), drift="exact"):
        full = bool(getattr(coherences, "full", False))
        if full and populations is not None:
            raise ValueError("WignerSolver: a FullCollision contains the populations; give extra population "
                             "channels to it (FullCollision(..., populations=...))")
        if populations is None and not full:
            if tau is None:
                raise ValueError("WignerSolver: give tau or a population collision operator")
            populations = RelaxationRates(tau)
        if drift not in ("exact", "linear"):
            raise ValueError("drift must be 'exact' or 'linear'")
        self.grid, self.T = grid, float(T)
        self.populations = populations
        self.coherences = CoherenceRTA(populations) if coherences is None else coherences
        self.full = full
        self.conserved = [(c, float(gm)) for c, gm in conserved]
        self.drift = drift

    # ---------------------------------------------------------------- one (q, omega)
    def context(self, q, omega=0.0, workers=None):
        g = self.grid
        if self.drift == "linear":                  # complex q allowed (poles: relaxation lengths)
            q = np.asarray(q)
            q = q.astype(complex) if np.iscomplexobj(q) else q.astype(float)
            ctx = _Context(g, self.T, np.zeros(2), float(omega), g.base, g.base)
            ctx.q = q
            ctx.kp = ctx.km = g.k
            ctx.drift = "linear"
            return ctx
        q = np.asarray(q, float)
        kp, km = g.k + 0.5 * q, g.k - 0.5 * q
        sp_p = g.spectrum(kp, workers)
        sp_m = sp_p if not np.any(q) else g.spectrum(km, workers)
        gauge = (self.populations is not None and self.populations.needs_gauge) or \
            bool(getattr(self.coherences, "needs_gauge", False))
        if gauge and np.any(q):
            M = np.diagonal(sp_p["Ti"] @ sp_m["T"], axis1=-2, axis2=-1)           # parallel transport k- -> k+
            if np.min(np.abs(M)) < 1e-3:
                raise ValueError("MatrixCollision: the bands at k + q/2 and k - q/2 do not overlap (q too large or a "
                                 "band crossing); use a RelaxationRates collision")
            sp_m = dict(sp_m, T=sp_m["T"] / M[..., None, :], Ti=sp_m["Ti"] * M[..., :, None])
        ctx = _Context(g, self.T, q, float(omega), sp_p, sp_m)
        ctx.kp, ctx.km = kp, km
        ctx.drift = "exact"
        return ctx

    def shift(self, ctx):
        """-i omega + the coherent term on the mixed eigenbasis, (P, d, d) (class text, drift)."""
        if ctx.drift == "linear":
            L = ctx.p["L"]
            qv = ctx.grid.band_velocities() @ ctx.q                                    # (P, d)
            return (-1j * ctx.omega + 1j * (L[..., :, None] - L[..., None, :])
                    + 0.5j * (qv[..., :, None] + qv[..., None, :]))
        Lp, Lm = ctx.p["L"], ctx.m["L"]
        return -1j * ctx.omega + 1j * (Lp[..., :, None] - Lm[..., None, :])

    def _mixed(self, ctx, X):
        return ctx.p["Ti"] @ X @ ctx.m["T"]

    def _core(self, ctx, shift, St, Yt):
        """Solve shift o N + C[N - Y] = S (populations and coherences; block-diagonal collisions or the full
        operator)."""
        if self.full:
            return self.coherences.solve(ctx, shift, St, Yt)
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
        if self.full:
            return self.coherences.apply(ctx, X)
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
        shift = self.shift(ctx)
        zero = np.zeros((g.P, g.d, g.d), complex)
        if dr.perturbation is not None and ctx.drift == "linear":
            raise ValueError("drift='linear': statistical drives and sources only (no perturbation of K)")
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
        (n, n_obs) (per_orbital: (n, n_obs, d)).  The pairs run on `workers` processes (parallel.pmap), in order,
        each with single-threaded BLAS (serial loop too: engines.spacetime._map), so the numbers do not depend on
        the workers."""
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
        from .spacetime import _map
        return np.array(_map(one, items, workers))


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
