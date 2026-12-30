"""
Microscopic lifetimes: mode-resolved scattering rates 1/tau_n(k) of several scattering channels on a common set of
states, their Matthiessen sum, the full linearized (elastic) collision operator and the transport times obtained by
solving the linearized Boltzmann equation instead of the relaxation-time approximation.

STATES
------
A set of one-particle states l = (k, n) of a quadratic Hamiltonian: number conserving (fermions, or bosons with
metric 1: ferromagnetic magnons, phonons in a number-conserving basis), or Bogoliubov bosons (BdG basis, or the
reduced collinear (a, b^dag) basis of a Neel antiferromagnet, see BOGOLIUBOV MAGNONS below), with
    E_l (energy; fermions from mu), v_l = dE/dk, u_l (Bloch eigenvector, periodic/lattice gauge),
    m_l the measure: sums over states represent integrals,  sum_l m_l F_l  =  int d^2k/(2 pi)^2 F   (per unit area),
and, for the interband (virtual) processes of impurity.py, every band at the same k.  Two kinds:
  * 'shell': the states lie on one energy shell E_l = E0 (a Fermi contour), and m_l already contains the energy
    delta function:  sum_l m_l F_l = int d^2k/(2 pi)^2 delta(E_k - E0) F.  Exact quadrature (spectral in the angle);
    results are energy-resolved kernels (zero-temperature conductivities at E0, per unit charge).
  * 'grid': all states of a periodic k grid inside an energy window, m_l = 1/(N A_c); the energy delta function of
    the elastic processes is a normalized Gaussian of width sigma; results are thermal (weights -df0/dE).

CHANNELS
--------
A channel is any object with a `name`, `rates(states)` (out-scattering rates 1/tau_l, energy units, hbar = 1) and
`operator(states)` (the linearized collision operator C, acting on deviations psi with g_l = (-df0/dE) psi_l):
        (C psi)_l = sum_l' W_{ll'} m_l' (psi_l - psi_l')        (elastic channel with symmetric pair rates W),
so that the linearized Boltzmann equation reads  C psi = X_l v_l . F  (X_l the charge conjugate to the force F).
Implemented: impurity.ImpurityChannel (Born rates of point impurities and white-noise disorder), GilbertDamping
(magnons, below), ConstantRate (a phenomenological rate, e.g. boundary scattering, C = gamma 1) and NormalProcesses
(momentum-conserving normal scattering in the Callaway model, below).  Other microscopic channels (electron-phonon,
magnon-magnon, magnon-phonon: engines.interspecies, engines.magnon_interactions) enter by providing the same two
methods on the same states.

    Lifetimes(states, {"impurities": ch1, "gilbert": GilbertDamping(1e-3)})
        .rates()          {name: 1/tau_l}            single-mode (quasiparticle) rates of every channel
        .total_rate()     Matthiessen sum  1/tau_l = sum_c 1/tau_l^c
        .operator()       full operator    C = sum_c C^c   (dense; Lifetimes(..., sparse=True): CSR)
        .sparse_operator()  the same in scipy.sparse CSR form, built row block by row block (energy cutoff of the
                          Gaussian delta: only pairs within cutoff * sigma are stored)
        .transport_times(full=True)   tau^tr_l = psi_l.v_l / |v_l|^2 with C psi = v (full=False: the Matthiessen
                          quasiparticle time, the relaxation-time approximation)
        .conductivity(T, observable)  Boltzmann tensor L_ab (J_a = L_ab F_b)

The Matthiessen rule is exact for the single-mode rates; for transport it is an approximation (the solution of the
summed operator is not the sum of the inverse transport times): Ziman, "Electrons and Phonons" (1960), Sec. 9.14.
It fails badly when one channel conserves momentum (normal processes): alone it does not relax the current, so the
full solution is limited by the momentum-relaxing channels only, while the Matthiessen rate counts it in full
(Callaway, Phys. Rev. 113, 1046 (1959); tutorial 47).  It also fails, less dramatically, for two momentum-relaxing
channels with different energy dependence ("deviations from Matthiessen's rule": the resistivities do not add).

GILBERT DAMPING OF MAGNONS
--------------------------
Landau-Lifshitz-Gilbert equation dm/dt = -gamma m x H_eff + alpha m x dm/dt (T. L. Gilbert, IEEE Trans. Magn. 40,
3443 (2004)) with the same alpha on every sublattice.  Linearized around a collinear (or any) order in the boson
basis psi of the model (metric eta, K = eta H), the damping term opposes the precession of every sublattice:
        i d_t psi = K psi + alpha eta d_t psi      ->      lambda (1 + i alpha eta) t = K t.
To first order in alpha the mode with para-unitary eigenvector t (t^dag eta t = +-1) and energy E = |L| gets
        Im lambda = -Gamma,    Gamma = alpha E t^dag t = alpha E (|u|^2 + |v|^2)        (amplitude decay rate),
and its occupation (number of magnons ~ |amplitude|^2) relaxes at
        1/tau = 2 Gamma = 2 alpha E (|u|^2 + |v|^2).
Ferromagnet (t^dag t = 1): 1/tau = 2 alpha omega, the uniform-mode linewidth Delta omega = alpha omega.  Two-sublattice
antiferromagnet: t^dag t = cosh 2 theta_k = A_k / E_k, so Gamma = alpha A_k, the exchange-enhanced damping of
antiferromagnetic magnons (A. Kamra, R. E. Troncoso, W. Belzig and A. Brataas, PRB 98, 184402 (2018); S. M. Rezende,
A. Azevedo and R. L. Rodriguez-Suarez, J. Appl. Phys. 126, 151101 (2019)).  alpha may be given per component
(sublattice-resolved damping): Gamma = E sum_i alpha_i |t_i|^2.  GilbertDamping (states) and gilbert_rates (a QKTGrid).

NORMAL PROCESSES (Callaway model)
---------------------------------
NormalProcesses(gamma_N, T) relaxes every mode at gamma_N towards the drifting distribution psi = lambda . k that
carries the same crystal momentum: C_N = gamma_N (1 - P), P the projector on the momentum modes k_x, k_y in the
thermal inner product <a, b> = sum_l m_l (-df0/dE)_l a_l b_l (an energy-dependent gamma_N(E) weights it).  It conserves
momentum exactly: alone it gives an infinite conductivity (J. Callaway, Phys. Rev. 113, 1046 (1959)).  The full
solution with momentum-relaxing rates gamma_R is Callaway's two-term formula; tutorial 47 checks it.

BOGOLIUBOV MAGNONS
------------------
grid_states of a Bogoliubov model takes the para-unitary eigenvectors of K = eta H on the QKTGrid points (Colpa,
Physica A 93, 327 (1978)).  A physical mode X = (k, band) enters the field operator as Psi_k ∋ u_X gamma_X and
Psi_{-k} ∋ w_X gamma^dag_X (u the particle and w the hole amplitude, interspecies.bogoliubov_modes).  For a
quadratic perturbation delta H = c sum Psi^dag U Psi (c = 1 in the reduced basis, 1/2 in the BdG basis, as the model's
Hamiltonian) the one-magnon matrix element is
        Gamma_{XX'} = c [ u_X^dag U u_X' + conj(w_X^dag U w_X') ],
the second term from the hole parts (normal ordering).  In the reduced collinear basis Psi_k = (a_k, b^dag_-k) of a
Neel antiferromagnet the alpha magnon (S^z = -1) of the column L > 0 has w = 0, the beta magnon (S^z = +1) of the
column L < 0 at the grid point k has u = 0, momentum -k and energy -L; Gamma_{alpha beta} = 0: a perturbation in
this basis conserves S^z.  These mixed states give Born rates, transport times and Drude tensors; the extrinsic
Hall parts (side jump, skew) of Bogoliubov magnons use the para-unitary sectors of impurity.sector_states
(impurity.BogoliubovImpurityTransport).

K-DEPENDENT TAU IN THE RESPONSES
--------------------------------
drude_tensor(g, T, tau) is the band-diagonal (Boltzmann) Drude tensor on a kinetic.QKTGrid with a scalar tau
(= responses.linear()['drude_xx'] * tau / cell area), an array tau_n(k) of the grid's shape, or a callable
tau(k, E) (E the physical energy |L|).  impurity.tau_on_grid / Lifetimes.on_grid give tau_n(k) on the same grid,
gilbert_rates the Gilbert rates.  responses.linear(..., tau=...) and responses.second_order(..., tau=...) take the
same tau (or a Lifetimes object built on the grid) and return the coefficients with tau_n(k) included; tau_grid
converts any of these forms.

LARGE GRIDS (engines.linalg)
--------------------------
From P >= linalg.SPARSE_MIN states (or with Lifetimes(..., sparse=True)) the full solve never forms a dense matrix:
the channels give their operators in CSR form (sparse_operator), the conservation blocks are the connected
components of the sparse coupling graph, and the symmetric form s C is solved with Jacobi-preconditioned conjugate
gradients (relative residual solver_rtol = 1e-13; sparse LU for a non-symmetric operator).  The results equal the
dense LU path to ~1e-12 (tests/test_sparse_collisions.py).  sparse=False keeps the dense path at any size.
When even the CSR operator does not fit (more than QKT_MATRIX_FREE_GB = 6 GB of pairs inside the energy window, or
Lifetimes(..., matrix_free=True)), the solve is matrix-free (engines.matrix_free): C x is recomputed block by block
over the energy-sorted states from O(P) data per state (the factors of the impurity and Tamura rates, the rank-2
projector of NormalProcesses, the diagonal channels), on parallel.pmap, and the same symmetric form is solved by
block Jacobi-CG; equal to the sparse path to ~1e-12 (tests/test_matrix_free.py).

Units: hbar = k_B = 1; energies in the model unit, lengths in the lattice unit; coefficients per unit area.
"""
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from . import linalg as LA

from .statistics import bose, fermi


# ====================================================================== band data
def _fd_derivative(hamiltonian, h=1e-6):
    def dH(k, a):
        e = np.zeros(2); e[a] = h
        return (hamiltonian(k + e) - hamiltonian(k - e)) / (2 * h)
    return dH


def band_data(hamiltonian, k, dH=None, positions=None, reg=1e-12):
    """Eigen-decomposition and interband objects of H(k) at momenta k (P, 2):
        E (P, d) ascending energies, U (P, d, d) eigenvectors (columns), v (P, d, 2) band velocities (Hellmann-Feynman),
        w (P, 2, d, d): w[p, a, :, n] = Q_n d_a u_n = sum_{m != n} u_m (u_m^dag d_a H u_n) / (E_n - E_m)
                        (interband part of the k derivative of the eigenvector; gauge covariant),
        R (P, d, d, d): R[p, n] = sum_{m != n} u_m u_m^dag / (E_n - E_m), the reduced resolvent of band n,
        r (P, d, 2): intracell mean position sum_o |u_n(o)|^2 r_o (zero without positions).
    hamiltonian(k) -> (P, d, d); dH(k, a) -> (P, d, d) the Cartesian derivative in the same (periodic) gauge."""
    k = np.atleast_2d(np.asarray(k, float))
    dH = dH or _fd_derivative(hamiltonian)
    H = np.asarray(hamiltonian(k), complex)
    E, U = np.linalg.eigh(H)
    Ud = np.conj(np.swapaxes(U, -1, -2))
    Vb = np.stack([Ud @ np.asarray(dH(k, a), complex) @ U for a in (0, 1)], axis=1)        # (P, 2, d, d) band basis
    v = np.real(np.diagonal(Vb, axis1=-2, axis2=-1))                                         # (P, 2, d)
    v = np.swapaxes(v, 1, 2)                                                                 # (P, d, 2)
    den = E[:, None, :] - E[:, :, None]                                                      # [m, n] = E_n - E_m
    scale = max(1.0, float(np.max(np.abs(E))))
    inv = np.where(np.abs(den) > 1e-10 * scale, den / (den ** 2 + (reg * scale) ** 2), 0.0)
    w = np.einsum("pim,pamn->pain", U, Vb * inv[:, None])                                   # (P, 2, d, d)
    R = np.einsum("pim,pmn,pjm->pnij", U, inv, np.conj(U))
    if positions is None:
        r = np.zeros(E.shape + (2,))
    else:
        r = np.einsum("pon,oa->pna", np.abs(U) ** 2, np.asarray(positions, float))
    return dict(E=E, U=U, v=v, w=w, R=R, r=r)


class States:
    """One-particle states l = (k, band) with everything the elastic scattering theory needs (see the module text).
    Arrays (P = number of states, d = number of components):
        k (P, 2), band (P,), E (P,), v (P, 2), u (P, d), w (P, 2, d), R (P, d, d), r (P, 2), m (P,).
    mode 'shell' (energy E0, m contains the delta function) or 'grid' (Gaussian delta of width sigma)."""

    def __init__(self, k, band, E, v, u, w, R, r, m, stats="fermi", mode="grid", sigma=None, cutoff=5.0,
                 energy=None, grid=None, hole=None, col=None, amp=1.0, recip=None, partner=None):
        """Bogoliubov states (module text) also carry hole (P, d) the hole amplitudes w_X, col (P, d) the
        para-unitary eigenvector of K = eta H (Gilbert rates; default u), amp the factor c of the matrix elements
        (1/2 in the BdG basis); recip (b1, b2) folds k into the first Brillouin zone (momentum of NormalProcesses);
        partner (ik, nb) the second grid column of the same physical mode (BdG basis), for on_grid."""
        self.k, self.band, self.E, self.v = np.asarray(k, float), np.asarray(band, int), np.asarray(E, float), \
            np.asarray(v, float)
        self.u, self.w, self.R, self.r, self.m = u, w, R, np.asarray(r, float), np.asarray(m, float)
        self.hole = hole
        self.col = u if col is None else col
        self.amp, self.recip, self.partner = float(amp), recip, partner
        if stats not in ("fermi", "bose"):
            raise ValueError("stats must be 'fermi' or 'bose'")
        if mode not in ("shell", "grid"):
            raise ValueError("mode must be 'shell' or 'grid'")
        if mode == "grid" and not sigma:
            raise ValueError("grid states need the width sigma of the energy delta function")
        self.stats, self.mode, self.sigma, self.cutoff, self.energy = stats, mode, sigma, float(cutoff), energy
        self.grid = grid                          # (N1, N2, ik, nb) for states taken from a periodic grid
        self.P, self.d = self.u.shape
        self._K = None

    @classmethod
    def from_band_data(cls, bd, sel_k, sel_n, m, **kw):
        """States (sel_k[i], sel_n[i]) of band_data bd."""
        return cls(k=kw.pop("k"), band=sel_n, E=bd["E"][sel_k, sel_n], v=bd["v"][sel_k, sel_n],
                   u=bd["U"][sel_k, :, sel_n], w=bd["w"][sel_k, :, :, sel_n], R=bd["R"][sel_k, sel_n],
                   r=bd["r"][sel_k, sel_n], m=m, **kw)

    def kernel(self):
        """K_{ll'} = delta(E_l - E_l') of the elastic processes (shell: 1, the delta is in m; grid: Gaussian)."""
        if self._K is None:
            if self.mode == "shell":
                self._K = np.ones((self.P, self.P))
            else:
                x = self.E[:, None] - self.E[None, :]
                s = self.sigma
                self._K = np.where(np.abs(x) < self.cutoff * s,
                                   np.exp(-0.5 * (x / s) ** 2) / (np.sqrt(2 * np.pi) * s), 0.0)
        return self._K

    def kernel_rows(self, idx):
        """Rows idx of the kernel (len(idx), P), computed without the full matrix (sparse builders)."""
        idx = np.asarray(idx, int)
        if self._K is not None:
            return self._K[idx]
        if self.mode == "shell":
            return np.ones((len(idx), self.P))
        x = self.E[idx, None] - self.E[None, :]
        s = self.sigma
        return np.where(np.abs(x) < self.cutoff * s, np.exp(-0.5 * (x / s) ** 2) / (np.sqrt(2 * np.pi) * s), 0.0)

    def weights(self, T=None):
        """Thermal weight -df0/dE of every state (shell: 1, the kernel is energy resolved)."""
        if self.mode == "shell":
            return np.ones(self.P)
        if T is None:
            raise ValueError("grid states: give the temperature")
        return minus_df0(self.stats, self.E, T)

    def charges(self, observable, T=None):
        """(Q_l, X_l): the charge carried by the current and the charge conjugate to the force.
        'charge'/'number': (1, 1), unit charge (sigma = q^2 x this);  'heat': (E, E/T), force -grad T."""
        one = np.ones(self.P)
        if observable in ("charge", "number"):
            return one, one
        if observable == "heat":
            if T is None:
                raise ValueError("observable 'heat' needs the temperature")
            if self.mode == "shell":
                raise ValueError("shell states give energy-resolved kernels: use thermal_average for heat")
            return self.E, self.E / T
        raise ValueError("observable must be 'charge', 'number' or 'heat'")

    def concatenate(self, other):
        """Union of two sets of states of the same kind (e.g. the shells of two bands at the same energy)."""
        if self.mode != other.mode or self.stats != other.stats:
            raise ValueError("concatenate: states of the same mode and statistics only")
        if (self.hole is None) != (other.hole is None) or self.amp != other.amp:
            raise ValueError("concatenate: number-conserving and Bogoliubov states cannot be mixed")
        cat = lambda a, b: np.concatenate([a, b], axis=0)
        return States(cat(self.k, other.k), cat(self.band, other.band), cat(self.E, other.E), cat(self.v, other.v),
                      cat(self.u, other.u), cat(self.w, other.w), cat(self.R, other.R), cat(self.r, other.r),
                      cat(self.m, other.m), self.stats, self.mode, self.sigma, self.cutoff, self.energy,
                      hole=None if self.hole is None else cat(self.hole, other.hole), col=cat(self.col, other.col),
                      amp=self.amp, recip=self.recip)

    @property
    def bogoliubov(self):
        """True for Bogoliubov states (hole amplitudes present)."""
        return self.hole is not None

    def momentum(self):
        """Crystal momentum of the states (P, 2), folded into the first Brillouin zone when the reciprocal vectors are
        known (grid states); continuum (shell) states: k itself."""
        if self.recip is None:
            return self.k
        B = np.array(self.recip, float)                                   # rows b1, b2
        c = np.linalg.solve(B.T, self.k.T).T
        k0 = (c - np.round(c)) @ B
        best = k0.copy()
        for n1, n2 in ((1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, -1), (-1, 1)):
            cand = k0 + n1 * B[0] + n2 * B[1]
            better = np.sum(cand ** 2, axis=1) < np.sum(best ** 2, axis=1) - 1e-12
            best[better] = cand[better]
        return best


def minus_df0(stats, E, T):
    """-df0/dE: Fermi f(1 - f)/T, Bose n(1 + n)/T (E > 0)."""
    E = np.asarray(E, float)
    if stats == "fermi":
        f = fermi(E, T)
        return f * (1 - f) / T
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        n = np.where(E > 0, bose(np.where(E > 0, E, 1.0), T), 0.0)
    return n * (1 + n) / T


# ====================================================================== builders
def _is_bogoliubov(model):
    """Bosons with a para-unitary metric (BdG basis, or the reduced collinear (a, b^dag) basis)."""
    eta = np.asarray(model.species.metric, float)
    eta = np.diag(eta) if eta.ndim == 2 else eta
    return model.species.statistics == "bose" and not np.allclose(eta, 1.0)


def _model_functions(model):
    """H(k), its periodic-gauge derivative and the component positions of a number-conserving QuadraticModel."""
    eta = np.diag(np.asarray(model.species.metric, float))
    if model.bdg or not np.allclose(eta, 1.0):
        raise NotImplementedError("lifetimes/impurity: energy shells and band_data need a number-conserving model "
                                  "(metric 1: electrons, ferromagnetic magnons); for Bogoliubov magnons (e.g. a "
                                  "Neel antiferromagnet) use grid_states")
    from .interspecies import _bloch
    return (lambda k: _bloch(model, k)), (lambda k, a: _bloch(model, k, a)), np.asarray(model.positions, float)


def shell(hamiltonian, energy, band, n_phi=256, dH=None, center=(0.0, 0.0), k_max=10.0, k_min=0.0,
          positions=None, stats="fermi", phase=0.5):
    """States on the energy shell E_band(k) = energy of a continuum (or lattice) Hamiltonian, found along n_phi rays
    k = center + kappa (cos phi, sin phi) by bisection in [k_min, k_max] (the contour must be star-shaped around
    center and cross every ray once).  band: an index or a list of indices (their shells are concatenated).
    The measure  m = kappa dphi / ((2 pi)^2 |v . n_phi|)  contains the energy delta function."""
    if np.ndim(band):
        out = None
        for b in band:
            s = shell(hamiltonian, energy, int(b), n_phi, dH, center, k_max, k_min, positions, stats, phase)
            out = s if out is None else out.concatenate(s)
        return out
    phi = 2 * np.pi * (np.arange(n_phi) + phase) / n_phi
    nhat = np.c_[np.cos(phi), np.sin(phi)]
    c = np.asarray(center, float)
    f = lambda kap: np.linalg.eigvalsh(hamiltonian(c + kap[:, None] * nhat))[:, band] - energy
    lo, hi = np.full(n_phi, float(k_min)), np.full(n_phi, float(k_max))
    flo, fhi = f(lo), f(hi)
    if np.any(np.sign(flo) == np.sign(fhi)):
        raise ValueError(f"shell: the band {band} does not cross E = {energy} on every ray in [k_min, k_max]")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        left = np.sign(fm) == np.sign(flo)
        lo, flo = np.where(left, mid, lo), np.where(left, fm, flo)
        hi = np.where(left, hi, mid)
    kap = 0.5 * (lo + hi)
    k = c + kap[:, None] * nhat
    bd = band_data(hamiltonian, k, dH, positions)
    idx = np.arange(n_phi)
    vr = np.einsum("pa,pa->p", bd["v"][idx, band], nhat)
    m = kap * (2 * np.pi / n_phi) / ((2 * np.pi) ** 2 * np.abs(vr))
    return States.from_band_data(bd, idx, np.full(n_phi, band), m, k=k, stats=stats, mode="shell", energy=energy)


def model_shell(model, energy, band, n_phi=256, center=(0.0, 0.0), k_max=1.0, k_min=0.0, phase=0.5):
    """shell() of a lattice QuadraticModel (number conserving): a Fermi pocket around `center`."""
    H, dH, pos = _model_functions(model)
    return shell(H, energy, band, n_phi, dH, center, k_max, k_min, pos, model.species.statistics, phase)


def grid_states(model, N, window, sigma, shift=0.0, cutoff=5.0, bands=None, pad=None):
    """States of a periodic N x N grid (the k points and band order of kinetic.QKTGrid(model, N, shift=shift)) with
    energies in window = (E_lo, E_hi) widened by pad on both sides; Gaussian energy delta of width sigma (sigma >
    |v| dk, the grid step across the shell, for the shell to be sampled), cut at cutoff sigma.  m = 1/(N1 N2 A_c).
    pad (default cutoff sigma): the states within pad of the window are kept as scattering partners, so that the
    rates of the states in the window are complete (a window narrower than the delta width would leave out final
    states and underestimate every rate).  Their thermal weights decide whether they carry current."""
    pad = cutoff * sigma if pad is None else float(pad)
    window = (window[0] - pad, window[1] + pad)
    if _is_bogoliubov(model):          # para-unitary modes of the QKTGrid, E = |L| (_bogoliubov_grid_states)
        return _bogoliubov_grid_states(model, N, window, sigma, shift, cutoff, bands)
    H, dH, pos = _model_functions(model)
    N1, N2 = (int(N), int(N)) if np.ndim(N) == 0 else (int(N[0]), int(N[1]))
    lat = model.lattice
    u1 = (np.arange(N1) + shift) / N1
    u2 = (np.arange(N2) + (shift if N2 > 1 else 0.0)) / N2
    U1, U2 = np.meshgrid(u1, u2, indexing="ij")
    k = (U1[..., None] * lat.b1 + U2[..., None] * lat.b2).reshape(-1, 2)
    bd = band_data(H, k, dH, pos)
    sel = (bd["E"] >= window[0]) & (bd["E"] <= window[1])
    if bands is not None:
        keep = np.zeros(bd["E"].shape[1], bool); keep[list(bands)] = True
        sel &= keep[None, :]
    ik, nb = np.nonzero(sel)
    m = np.full(len(ik), 1.0 / (N1 * N2 * lat.cell_area))
    st = States.from_band_data(bd, ik, nb, m, k=k[ik], stats=model.species.statistics, mode="grid",
                               sigma=sigma, cutoff=cutoff, grid=(N1, N2, ik, nb))
    st.recip = (np.asarray(lat.b1, float), np.asarray(lat.b2, float))
    return st


def paraunitary_columns(g):
    """Eigenvectors of K = eta H on a kinetic.QKTGrid normalized to |t^dag eta t| = 1 (para-unitary; unitary for
    metric 1), whatever the normalization of the diagonalization: (M, d, d) with M = N1 N2 grid points in the order of
    g.L.reshape(-1, d), and the signs s_n = t_n^dag eta t_n (M, d)."""
    d = g.d
    Tm = g.T.reshape(-1, d, d)
    eta = np.asarray(g.eta, float)
    eta = np.diag(eta) if eta.ndim == 2 else eta
    s = np.real(np.einsum("pin,i,pin->pn", np.conj(Tm), eta, Tm))
    return Tm / np.sqrt(np.abs(s))[:, None, :], np.sign(s)


def _minus_k_index(N1, N2, shift):
    """Index map i -> j of the grid point -k (flattened N1 x N2 grid of QKTGrid), or None when -k is not on the grid
    (2 shift not an integer)."""
    if abs(2 * shift - round(2 * shift)) > 1e-12:
        return None
    s2 = int(round(2 * shift))
    i1, i2 = np.meshgrid(np.arange(N1), np.arange(N2), indexing="ij")
    j1 = (-i1 - s2) % N1
    j2 = (-i2 - (s2 if N2 > 1 else 0)) % N2
    return (j1 * N2 + j2).ravel()


def _bogoliubov_grid_states(model, N, window, sigma, shift, cutoff, bands):
    """Physical modes of a Bogoliubov model on the QKTGrid(model, N, shift) points with E = |L| in the (padded) window.
    Reduced collinear basis (metric diag(s_i), nambu 1): every column is a physical mode, L > 0 the particle modes at k
    (u = t, w = 0), L < 0 the hole modes at -k (u = 0, w = t, energy -L).  BdG basis (nambu 1/2): the columns L > 0 at
    k (u = t, w = sigma_x t^*), each physical mode once; the column L < 0 of the same mode at -k is its partner.
    Velocities v = d_k L (= Ti V T diagonal, exact from the Bloch table); the interband objects w, R of number-conserving
    states are not defined here (zeros), so the extrinsic Hall parts are refused (impurity.ImpurityTransport)."""
    from .kinetic import QKTGrid
    g = QKTGrid(model, N, shift=shift)
    d = g.d
    N1, N2 = g.N1, g.N2
    L = g.L.reshape(-1, d)
    kk = g.k.reshape(-1, 2)
    vel = np.stack([np.real(np.diagonal(g.to_qp(g.V[a]), axis1=-2, axis2=-1)).reshape(-1, d) for a in (0, 1)], -1)
    tp, sgn = paraunitary_columns(g)
    E = np.abs(L)
    sel = (E >= window[0]) & (E <= window[1])
    if model.bdg:
        sel &= L > 0
    if bands is not None:
        keep = np.zeros(d, bool); keep[list(bands)] = True
        sel &= keep[None, :]
    ik, nb = np.nonzero(sel)
    t = tp[ik, :, nb]                                                     # (P, d)
    zero = np.zeros_like(t)
    partner = None
    if model.bdg:
        n = d // 2
        u, hole = t, np.concatenate([np.conj(t[:, n:]), np.conj(t[:, :n])], axis=1)
        k = kk[ik]
        mk = _minus_k_index(N1, N2, shift)
        if mk is not None:
            jk = mk[ik]
            # the partner is the column of -k along sigma_x t^* (= hole): largest overlap among the columns L < 0
            # (an energy match alone is ambiguous for degenerate modes, e.g. alpha and beta of a PT antiferromagnet)
            ov = np.abs(np.einsum("pin,pi->pn", np.conj(tp[jk]), hole))
            ov = np.where(L[jk] < 0, ov, -1.0)
            jn = np.argmax(ov, axis=1)
            partner = (jk, jn)
        amp = 0.5
    else:
        part = (L[ik, nb] > 0)[:, None]
        u, hole = np.where(part, t, zero), np.where(part, zero, t)
        k = np.where(part, kk[ik], -kk[ik])
        amp = 1.0
    P = len(ik)
    m = np.full(P, 1.0 / (N1 * N2 * model.lattice.cell_area))
    return States(k=k, band=nb, E=E[ik, nb], v=vel[ik, nb], u=u, w=np.zeros((P, 2, d), complex),
                  R=np.zeros((P, d, d), complex), r=np.zeros((P, 2)), m=m, stats="bose", mode="grid", sigma=sigma,
                  cutoff=cutoff, grid=(N1, N2, ik, nb), hole=hole, col=t, amp=amp,
                  recip=(np.asarray(g.b1, float), np.asarray(g.b2, float)), partner=partner)


# ====================================================================== channels and the collision operator
def collision_operator(states, W):
    """C of symmetric pair rates W (P, P):  (C psi)_l = sum_l' W_{ll'} m_l' (psi_l - psi_l')."""
    out = W @ states.m
    return np.diag(out) - W * states.m[None, :]


def collision_operator_sparse(states, W):
    """collision_operator of sparse symmetric pair rates W (CSR): diag(W m) - W diag(m)."""
    W = sp.csr_matrix(W)
    return (sp.diags(W @ states.m) - W @ sp.diags(states.m)).tocsr()


def sparse_rows(rows_func, P, chunk=1024, workers=None):
    """CSR matrix (P, P) from a function rows_func(idx) -> dense rows (len(idx), P), evaluated on contiguous row
    blocks of `chunk` rows (in parallel with engines.linalg.pmap); only the nonzero entries of every block are kept,
    so the memory is that of the result plus one block."""
    chunk = max(1, min(int(chunk), 4_000_000 // max(P, 1)))            # at most ~32 MB per dense block
    blocks = [np.arange(i0, min(i0 + chunk, P)) for i0 in range(0, P, chunk)]
    parts = LA.pmap(lambda idx: sp.csr_matrix(rows_func(idx)), blocks, workers=workers)
    return sp.vstack(parts, format="csr") if parts else sp.csr_matrix((P, P))


class Channel:
    """Base class of a scattering channel: rates(states) and operator(states) (see the module text).
    A channel may also give pair_rates_rows(states, idx) (rows idx of the pair rates W, (len(idx), P)): then
    sparse_operator builds C block by block without the dense matrix."""
    name = "channel"
    chunk_rows = 1024

    def pair_rates(self, states):
        raise NotImplementedError

    def rates(self, states):
        # row blocks (no P x P matrix) only for channels whose pair_rates_rows are the full rows, diagonal included
        # (impurities, Tamura); others (electron-phonon) leave the diagonal out of their rows
        if getattr(self, "rows_with_diagonal", False) and LA.want_sparse(states.P):
            out = np.empty(states.P)
            chunk = max(1, min(int(self.chunk_rows), 4_000_000 // max(states.P, 1)))
            for i0 in range(0, states.P, chunk):
                idx = np.arange(i0, min(i0 + chunk, states.P))
                out[idx] = self.pair_rates_rows(states, idx) @ states.m
            return out
        return self.pair_rates(states) @ states.m

    def operator(self, states):
        return collision_operator(states, self.pair_rates(states))

    def sparse_operator(self, states, workers=None):
        """The operator in CSR form (module text, LARGE GRIDS): from pair_rates_rows when the channel has it, else
        the dense operator converted."""
        if hasattr(self, "pair_rates_rows"):
            W = sparse_rows(lambda idx: self.pair_rates_rows(states, idx), states.P, self.chunk_rows, workers)
            return collision_operator_sparse(states, W)
        return sp.csr_matrix(self.operator(states))


class ConstantRate(Channel):
    """A phenomenological rate gamma (energy units, a number or a callable gamma(E)) that relaxes every mode towards
    equilibrium (boundary scattering, a fitted rate; for magnons GilbertDamping gives the LLG rate).
    C = diag(gamma_l): momentum is not conserved and the channel adds to the Matthiessen sum and to the operator
    alike."""

    def __init__(self, gamma, name="constant"):
        self.gamma, self.name = gamma, name

    def rates(self, states):
        g = self.gamma(states.E) if callable(self.gamma) else self.gamma
        return np.broadcast_to(np.asarray(g, float), (states.P,)).copy()

    def operator(self, states):
        return np.diag(self.rates(states))

    def sparse_operator(self, states, workers=None):
        return sp.diags(self.rates(states), format="csr")


def _gilbert_weight(col, alpha):
    """sum_i alpha_i |t_i|^2 of para-unitary columns col (P, d); alpha a number or one value per component."""
    a = np.asarray(alpha, float)
    if a.ndim == 0:
        return float(a) * np.sum(np.abs(col) ** 2, axis=1)
    if a.shape != (col.shape[1],):
        raise ValueError(f"Gilbert alpha: a number or one value per component ({col.shape[1]})")
    return np.abs(col) ** 2 @ a


class GilbertDamping(Channel):
    """Gilbert damping of magnons (module text): out-scattering rate of the occupation
        1/tau_l = 2 Gamma_l = 2 E_l sum_i alpha_i |t_l,i|^2      (= 2 alpha E for a ferromagnet),
    t_l the para-unitary eigenvector of the mode (states.col).  alpha: a number or one value per component of the
    model's basis (sublattice-resolved damping).  Not momentum conserving: C = diag(1/tau_l)."""

    def __init__(self, alpha, name="gilbert"):
        self.alpha, self.name = alpha, name

    def rates(self, states):
        return 2.0 * states.E * _gilbert_weight(states.col, self.alpha)

    def operator(self, states):
        return np.diag(self.rates(states))

    def sparse_operator(self, states, workers=None):
        return sp.diags(self.rates(states), format="csr")


def gilbert_rates(g, alpha):
    """Gilbert rates 1/tau_n(k) = 2 |L| sum_i alpha_i |t_i|^2 on a kinetic.QKTGrid, array of the shape of g.L (both
    columns of a Bogoliubov mode carry its rate).  1 / gilbert_rates(g, alpha) is a tau for responses.linear /
    second_order and drude_tensor."""
    tp, _ = paraunitary_columns(g)
    d = g.d
    out = np.stack([_gilbert_weight(tp[:, :, n], alpha) for n in range(d)], axis=1)
    return 2.0 * np.abs(g.L) * out.reshape(g.L.shape)


class NormalProcesses(Channel):
    """Momentum-conserving normal scattering in the Callaway model (module text; J. Callaway, Phys. Rev. 113, 1046
    (1959)): every mode relaxes at gamma_N (a number or a callable gamma_N(E)) towards the drifting distribution with
    the same crystal momentum,
        C_N = diag(gamma_N) (1 - P),   P psi = k . G^-1 <k, psi>,   G_ab = <k_a, k_b>,
    with the inner product <a, b> = sum_l m_l (-df0/dE)_l gamma_N,l a_l b_l at the temperature T (give the same T to
    Lifetimes.conductivity).  k is the crystal momentum folded into the first Brillouin zone (States.momentum): the
    model is meant for the thermal states near the band minimum at Gamma, not for umklapp.  The operator is
    symmetric in the thermal metric m (-df0/dE), not in m alone: Lifetimes.solve then uses the operator as it is."""
    symmetric = False

    def __init__(self, gamma, T, name="normal"):
        self.gamma, self.T, self.name = gamma, float(T), name

    def rates(self, states):
        g = self.gamma(states.E) if callable(self.gamma) else self.gamma
        return np.broadcast_to(np.asarray(g, float), (states.P,)).copy()

    def operator(self, states):
        gam = self.rates(states)
        e = states.momentum()                                              # (P, 2)
        mw = states.m * states.weights(self.T) * gam
        G = e.T @ (mw[:, None] * e)
        P = e @ np.linalg.solve(G, (mw[:, None] * e).T)
        return gam[:, None] * (np.eye(states.P) - P)


class Lifetimes:
    """Channels on a common set of states: single-mode rates, Matthiessen sum, full operator, transport times."""

    def __init__(self, states, channels, eta=1e-9, T=None, sparse=None, solver="auto", solver_rtol=1e-13,
                 workers=None, matrix_free=None, block_entries=None):
        """T (optional): the temperature of the linearized operator.  Without it the operator is symmetrized with the
        measure m (exact for elastic channels, whose energy kernel makes -df0/dE equal on both sides); with it, with
        the thermal measure s = m (-df0/dE), which inelastic channels (three-phonon, inelastic electron-phonon) and
        NormalProcesses need.  Grid states only make a difference (shell states have weight 1).
        sparse: None (automatic: the sparse solve from linalg.SPARSE_MIN states on), True or False (module text,
        LARGE GRIDS); operator() is dense unless sparse=True.  solver: 'auto' (dense LU; sparse: conjugate gradients
        with a Jacobi preconditioner, sparse LU for a non-symmetric operator), or one of linalg.SymmetricSolver /
        GeneralSolver.  workers: processes of the sparse operator build (None: parallel.workers()).
        matrix_free: None (automatic: when the sparse path is taken and its CSR operator would exceed
        matrix_free.MATRIX_FREE_BYTES), True or False (module text, LARGE GRIDS); block_entries: kernel entries per row
        block of the matrix-free products (memory per worker)."""
        if not isinstance(channels, dict):
            channels = {getattr(c, "name", f"channel{i}"): c for i, c in enumerate(channels)}
        self.states, self.channels, self.eta = states, dict(channels), float(eta)
        self.T = None if T is None else float(T)
        self.sparse, self.solver, self.solver_rtol, self.workers = sparse, solver, float(solver_rtol), workers
        self.matrix_free, self.block_entries = matrix_free, block_entries
        self._C = self._fac = self._Csp = None

    def _s(self):
        """Measure of the symmetric form s C: m, or m (-df0/dE) at the temperature T of the Lifetimes."""
        st = self.states
        return st.m if self.T is None else st.m * st.weights(self.T)

    def rates(self):
        """{channel name: 1/tau_l} (quasiparticle rates, energy units)."""
        return {name: ch.rates(self.states) for name, ch in self.channels.items()}

    def total_rate(self):
        """Matthiessen sum of the single-mode rates."""
        return sum(self.rates().values())

    def operator(self):
        """Full linearized collision operator C = sum over channels (CSR with Lifetimes(..., sparse=True))."""
        if self.sparse is True:
            return self.sparse_operator()
        if self._C is None:
            self._C = sum(ch.operator(self.states) for ch in self.channels.values())
        return self._C

    def sparse_operator(self):
        """C in CSR form, every channel through its sparse_operator (module text, LARGE GRIDS)."""
        if self._Csp is None:
            out = sp.csr_matrix((self.states.P, self.states.P))
            for ch in self.channels.values():
                op = ch.sparse_operator(self.states, workers=self.workers) if hasattr(ch, "sparse_operator") \
                    else sp.csr_matrix(ch.operator(self.states))
                out = out + op
            self._Csp = out.tocsr()
        return self._Csp

    def _use_sparse(self):
        return LA.want_sparse(self.states.P, self.sparse)

    def _use_matrix_free(self):
        """Matrix-free solve: matrix_free when given, else when the sparse path would store more than
        matrix_free.MATRIX_FREE_BYTES of pairs (grid states)."""
        if self.matrix_free is not None:
            return bool(self.matrix_free)
        if not self._use_sparse() or self.states.mode != "grid":
            return False
        from . import matrix_free as MF
        return MF.estimate_csr_bytes(self.states) > MF.MATRIX_FREE_BYTES

    def _factorize_sparse(self):
        """The sparse counterpart of the factorization in solve: same blocks, same regularization."""
        s = self._s()
        S = LA.scale(self.sparse_operator(), left=s)
        symmetric = self.T is not None or all(getattr(ch, "symmetric", True) for ch in self.channels.values())
        if symmetric:
            S = LA.symmetrize(S)
        diag = np.abs(S.diagonal())
        self._blocks = LA.number_conserving_blocks(S)
        S = (S + sp.diags(self.eta * max(float(np.mean(diag)), 1e-300) * s / max(float(np.mean(s)), 1e-300))).tocsr()
        if symmetric:
            return LA.SymmetricSolver(S, self.solver, rtol=self.solver_rtol)
        return LA.GeneralSolver(S, self.solver, rtol=self.solver_rtol)

    def solve(self, B):
        """psi with C psi = B (B (P,) or (P, n)).  The symmetric form m C is factorized once.  An elastic channel that
        conserves the number of particles has a zero mode on every block of states it connects (psi constant on a
        shell), which carries no current: the source is projected onto the range of C on such blocks, a relative
        regularization eta makes the matrix regular, and the zero-mode component of psi (round-off / eta) is removed:
        sum_l m_l psi_l = 0 on every block (no change of the particle number).
        With a temperature (Lifetimes(..., T=T)) the measure is s = m (-df0/dE) instead of m (inelastic channels).
        A channel with symmetric = False (NormalProcesses: symmetric in the thermal measure only) switches the
        symmetrization off when no T is given (the LU factorization does not need it); a channel with
        inelastic = True needs T."""
        st = self.states
        if self._fac is None:
            if self.T is None and any(getattr(ch, "inelastic", False) for ch in self.channels.values()):
                raise ValueError("Lifetimes: inelastic channels need the temperature, Lifetimes(states, channels, T=T)")
        if self._fac is None and self._use_matrix_free():
            from . import matrix_free as MF
            self._fac = MF.lifetimes_solver(self)
        if self._fac is None and self._use_sparse():
            self._fac = self._factorize_sparse()
        if self._fac is None:
            s = self._s()
            S = s[:, None] * self.operator()
            if self.T is not None or all(getattr(ch, "symmetric", True) for ch in self.channels.values()):
                S = 0.5 * (S + S.T)
            diag = np.abs(np.diag(S))
            from scipy.sparse.csgraph import connected_components
            _, label = connected_components(S != 0, directed=False)
            blocks = []
            for b in np.unique(label):
                idx = np.flatnonzero(label == b)
                leak = np.max(np.abs(S[np.ix_(idx, idx)].sum(axis=1)))
                if leak <= 1e-10 * max(float(np.max(diag[idx])), 1e-300):         # number conserving: zero mode
                    blocks.append(idx)
            self._blocks = blocks
            S = S + np.diag(self.eta * max(float(np.mean(diag)), 1e-300) * s / max(float(np.mean(s)), 1e-300))
            self._fac = sla.lu_factor(S)
        s = self._s()
        B = np.asarray(B, float)
        rhs = s[:, None] * B if B.ndim == 2 else s * B
        rhs = rhs.copy()
        for idx in self._blocks:
            mb = s[idx]
            rhs[idx] -= np.multiply.outer(mb, rhs[idx].sum(axis=0) / mb.sum()) if rhs.ndim == 2 else \
                mb * rhs[idx].sum() / mb.sum()
        if hasattr(self._fac, "solve"):                       # sparse or matrix-free solver objects
            return self._gauge(self._fac.solve(rhs))
        return self._gauge(sla.lu_solve(self._fac, rhs))

    def _gauge(self, psi):
        """Remove the zero-mode component: sum_l s_l psi_l = 0 on every number-conserving block (s = m without T)."""
        m = self._s()
        for idx in self._blocks:
            psi[idx] -= (m[idx] @ psi[idx]) / m[idx].sum()
        return psi

    def transport_times(self, full=True):
        """Mode-resolved transport time tau^tr_l = psi_l . v_l / |v_l|^2 with C psi_a = v_a (full=True), or the
        Matthiessen quasiparticle time 1/sum_c(1/tau_c) (full=False, relaxation-time approximation)."""
        st = self.states
        if not full:
            return 1.0 / self.total_rate()
        psi = self.solve(st.v)
        v2 = np.sum(st.v ** 2, axis=1)
        return np.where(v2 > 0, np.sum(psi * st.v, axis=1) / np.where(v2 > 0, v2, 1.0), 0.0)

    def conductivity(self, T=None, observable="charge", full=True):
        """Boltzmann tensor L_ab, J_a = L_ab F_b (charge: F = E, sigma = q^2 L; heat: F = -grad T, kappa = L).
        Shell states: the energy-resolved kernel (per unit charge).  full=False: relaxation-time approximation with
        the Matthiessen rate."""
        st = self.states
        if self.T is not None and T is not None and not np.isclose(self.T, T):
            raise ValueError(f"Lifetimes built at T = {self.T:g}, the conductivity is asked at T = {T:g}")
        for ch in self.channels.values():
            Tc = getattr(ch, "T", None)
            if Tc is not None and T is not None and not np.isclose(Tc, T):
                raise ValueError(f"channel {ch.name!r} was built at T = {Tc:g}, the conductivity is asked at T = {T:g}")
        Q, X = st.charges(observable, T)
        wt = st.m * st.weights(T) * Q
        if full:
            psi = self.solve(X[:, None] * st.v)
        else:
            psi = (X / self.total_rate())[:, None] * st.v
        return np.einsum("l,la,lb->ab", wt, st.v, psi)

    def on_grid(self, values=None, full=True, fill=0.0):
        """Per-state values (default: the transport times, transport_times(full)) on the QKTGrid points the states
        were taken from (grid_states): array (N1, N2, d) in the band order of the grid, `fill` where no state was
        kept (outside the energy window).  BdG states fill both columns of every physical mode (the partner at -k).
        The result is a tau for responses.linear / second_order and drude_tensor."""
        st = self.states
        if st.grid is None:
            raise ValueError("on_grid: states from grid_states only")
        N1, N2, ik, nb = st.grid
        vals = self.transport_times(full) if values is None else np.asarray(values, float)
        d = st.u.shape[1]
        out = np.full((N1 * N2, d), float(fill))
        out[ik, nb] = vals
        if st.amp != 1.0:                                                # BdG basis: the hole column at -k
            if st.partner is None:
                raise ValueError("on_grid: BdG states need a grid symmetric under k -> -k (shift 0 or 1/2)")
            out[st.partner[0], st.partner[1]] = vals
        return out.reshape(N1, N2, d)


# ====================================================================== k-dependent tau in the responses
def _physical_energy(g):
    """Energies of the grid columns as the callables of tau see them: L (number-conserving; fermions from mu) or
    |L| (Bogoliubov bosons: the column L < 0 is a physical mode of energy -L)."""
    return g.L if g.herm else np.abs(g.L)


def tau_grid(g, tau):
    """tau in any accepted form as an array of the shape of g.L (N1, N2, d), or a float for a constant tau, or None:
    None; a number; an array of that shape; a callable tau(k, E) (k = g.k (N1, N2, 2), E the physical energies
    (N1, N2, d), see _physical_energy); an object with on_grid() (a Lifetimes built on grid_states of the same grid)."""
    if tau is None:
        return None
    if hasattr(tau, "on_grid"):
        tau = tau.on_grid()
    elif callable(tau):
        tau = tau(g.k, _physical_energy(g))
    if np.ndim(tau) == 0:
        return float(tau)
    tau = np.asarray(tau, float)
    if tau.shape != g.L.shape:
        try:
            tau = np.broadcast_to(tau, g.L.shape)
        except ValueError:
            raise ValueError(f"tau: shape {tau.shape} does not match the grid {g.L.shape} (N1, N2, bands); build it "
                             "on the same grid (N, shift)")
    return np.array(tau, float)


def drude_tensor(g, T, tau=1.0, observable="heat"):
    """Band-diagonal Boltzmann Drude tensor on a kinetic.QKTGrid, per unit area:
        L_ab = nambu sum_n int d^2k/(2 pi)^2 (-df0/dE) Q_n X_n v_a v_b tau_n(k),
    Q, X = (E, E/T) for 'heat' (kappa, force -grad T) or (q_n, q_n) for a charge of the model ('charge': sigma).
    Bogoliubov bosons: E = |L| in the weight, Q X = L^2 / T, v = d_k L (every grid column a physical mode; nambu 1/2 in
    the BdG basis, which has each mode twice).
    tau: a number (then L = responses.linear(g, T, observable)['drude_xx'] * tau / cell area for xx), an array of the
    shape of g.L (N1, N2, d), a callable tau(k, E) -> array of that shape, or a Lifetimes on the same grid
    (tau_grid)."""
    L = g.L
    stats = g.stats.name
    wt = minus_df0(stats, _physical_energy(g), T)
    v = [np.real(np.diagonal(g.to_qp(g.V[a]), axis1=-2, axis2=-1)) for a in (0, 1)]
    if observable == "heat":
        Q, X = L, L / T
    else:
        q = np.real(np.diagonal(g.to_qp(np.broadcast_to(g.charge(observable), g.K.shape).astype(complex)),
                                axis1=-2, axis2=-1))
        Q, X = q, q
    tau = np.broadcast_to(np.asarray(tau_grid(g, tau), float), L.shape)
    out = np.zeros((2, 2))
    for a in (0, 1):
        for b in (0, 1):
            out[a, b] = float(np.sum(wt * Q * X * v[a] * v[b] * tau)) * g.meas * g.nambu
    return out
