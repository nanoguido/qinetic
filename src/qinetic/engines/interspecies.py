"""
Collisions between two species of quasiparticles: Fermi golden rule on k grids, mode-resolved rates, and the
linearized coupled two-species Boltzmann equation (drag).

PROCESSES
---------
A carrier of species A (electron, magnon, ...) absorbs or emits one quantum of a boson species B (magnon, phonon):

    H_int = N^{-1/2} sum_{k, q} sum_{n' m n} g_{n' m n}(k, q) gamma^dag_{n', k+q} gamma_{n, k} beta_{m, q}  +  h.c.

N cells; gamma the carrier modes (unitary eigenvectors, or para-unitary for bosons), beta the boson modes
(para-unitary: Psi_q = T(q) (beta_q, beta^dag_{-q})).  The vertex g(k, q) is supplied by a coupling model
(models/vertices.py: s-d exchange for electron-magnon, exchange striction for magnon-phonon).  The golden rule
(hbar = k_B = 1) for A(n, k) + B(m, q) -> A(n', k + q):

    W = (2 pi / N) |g_{n' m n}(k, q)|^2  delta(E_{n'}(k+q) - E_n(k) - w_m(q)),

and the net forward flux of the process (s = +1 Bose, -1 Fermi; B is a boson)

    F = W [ f_i N_m (1 + s f_f) - f_f (1 + s f_i)(1 + N_m) ].

On shell (E_f = E_i + w_m) F vanishes identically in equilibrium, because f/(1 + s f) = e^{-E/T} for both
statistics (detailed balance): flux_imbalance() evaluates the bracket.

LINEARIZATION (Ziman, "Electrons and Phonons", Ch. 7; Allen, PRB 17, 3725 (1978))
-------------
f = f0 + w phi with w = f0 (1 + s f0) = -T df0/dE.  To first order F = P (phi_i + phi_m - phi_f) with the
equilibrium flux P = W f0_i N0_m (1 + s f0_f), so that

    d(delta n)/dt |_coll = - C phi,      C = sum_processes P e e^T,     e = (+1 at i, +1 at m, -1 at f).

C is symmetric and positive semidefinite: the entropy production T^-1 phi.C.phi >= 0 (H theorem), and C x = 0 for
every quantity x conserved process by process (e.x = 0): carrier number, crystal momentum of normal processes,
total S^z (s-d exchange), and the energy on shell.

Single-mode rates (all other modes in equilibrium), the golden-rule imaginary part of the self-energy:
    carrier i absorbing (i initial):    1/tau_i = sum W (N_m - s f_f)
    carrier i emitting  (i final):      1/tau_i = sum W (1 + N_m + s f_i')
    boson m:                            1/tau_m = sum W (f_i - f_f)
and 1/tau_i = C_ii / w_i (exactly for the boson and for a carrier that absorbs; for a carrier that emits up to the
energy mismatch within the delta width, since its own w_i is not put on shell).
(Grimvall, "The electron-phonon interaction in metals", North-Holland (1981), Ch. 5.)

DELTA FUNCTION (choice)
-----------------------
A normalized Gaussian of width `sigma`, delta(x) = exp(-x^2 / 2 sigma^2) / (sqrt(2 pi) sigma), cut at |x| < cutoff
sigma.  The broadening only measures the phase-space density of final states: the statistical factors of a process
are evaluated ON SHELL, with the energies of the initial carrier and of the boson and E_f -> E_i + w_m.  Then
detailed balance and the symmetry of C are exact for any sigma, and the rates converge at a width well above the
temperature (a plain broadened sum needs sigma << T).  Optionally (adaptive = a) the width of every process follows
the grid step across the energy shell (Yates et al., PRB 75, 195121 (2007); see smearing()): the rates then converge
with the grid alone, also where the shell passes through q = 0 (Cherenkov cone), where a fixed width leaves an
O(sigma) error.
The energy is conserved only up to the broadening: (C eps)_j = - sum P e_j (E_f - E_i - w), which vanishes as
sigma -> 0 (sigma^2 for smooth bands); carrier number, momentum (normal processes) and spin are exact.
Requirement: sigma > |grad_q (E_f - w)| dq on the grid (else the shell is not sampled).

DRAG: COUPLED LINEAR RESPONSE
-----------------------------
Both species relax also by their own (intrinsic: impurities, Gilbert, boundaries) processes, in relaxation-time form
diag(w / tau).  With forces X^beta conjugate to per-mode charges Q^beta (electric field E for the charge q,
-grad T / T for the heat E), the linearized Boltzmann equation v.d_r f0 + F.d_k f0 = -C_tot phi reads

    C_tot phi = (1/T) sum_beta B^beta X^beta,      B^beta_{a, i} = w_i Q^beta_i v_{a, i},

and the currents per unit area are J^alpha_a = (1/(N A_c)) sum_i Q^alpha_i v_{a, i} w_i phi_i, so

    L^{alpha beta}_{ab} = (1 / (N A_c T)) B^alpha_a . C_tot^{-1} . B^beta_b,          J = L X.

C_tot symmetric => L^{alpha beta}_{ab} = L^{beta alpha}_{ba} (Onsager): e.g. the magnon-drag thermopower
(electric current from the magnon heat drive) equals the magnon-drag Peltier coefficient (magnon heat current from
the electric field).  To leading order in the coupling, the drag block is
    L_drag = - (1/(N A_c T)) B^alpha_A . C_AA^{-1} C_AB C_BB^{-1} . B^beta_B,
which vanishes linearly with |g|^2 and with the partner's intrinsic relaxation time.

BOGOLIUBOV CARRIERS (antiferromagnetic magnons)
------------------------------------------------
When the scattered species A is itself a Bogoliubov boson (BdG basis Psi = (a, a^dag), or the reduced collinear basis
psi = (a on spin-up sites, b^dag on spin-down sites) of models/spins/collinear.py), a vertex written as a bilinear in
the model components,
    H_int = N^{-1/2} sum_{k, q} sum_{o, i, m} G_{o i m}(k, q) Psi^dag_{o, k+q} Psi_{i, k} beta_{m, q}  +  h.c.,
contains normal AND anomalous Bogoliubov parts.  Every physical mode X = (band, p) enters the field operator as
    Psi_k  =  sum_X [ u_X gamma_X delta_{k, p}  +  w_X gamma^dag_X delta_{k, -p} ],
with u_X the para-unitary particle column of T(p) and w_X the hole column of T(-p) (Colpa, Physica A 93, 327
(1978)): BdG basis w_X = sigma_x u_X^*; reduced basis u_X != 0, w_X = 0 for the alpha branch (S^z = -1, particle
columns) and u_X = 0, w_X != 0 for the beta branch (S^z = +1, hole columns at -p, energy -L(-p)).  Inserting this:
  scattering  X(p) + B(m, q) -> Y(p + q):
      M = u_Y^dag G(p, q) u_X  +  w_X^dag G(-p - q, q) w_Y
      (the second term is the anomalous contribution gamma_{-k-q} gamma^dag_{-k} = gamma^dag_{-k} gamma_{-k-q} + c);
  pair processes  Y(p) + Z(p') <-> B(m, q = p + p')  (confluence of two magnons into one boson and its reverse):
      M = u_Y^dag G(-p', q) w_Z  +  u_Z^dag G(-p, q) w_Y,
      W = (2 pi / N) |M|^2 delta(w_m - E_Y - E_Z) / 2 per ORDERED pair (Y, Z) (1/4 for Y = Z), so that every
      unordered pair has the golden rule rate (2 pi / N) |M|^2 delta.
Every process is a three-particle event "in1 + in2 -> out" with the on-shell flux P = W n_in1 n_in2 (1 + s n_out) and
e = (+1, +1, -1); C keeps its symmetry, positivity and conservation laws (the pair events conserve S^z when the
vertex does: an alpha and a beta magnon are created together).  For a number-conserving carrier w = 0 and only the
first scattering term survives.  (Pair and anomalous terms of the magnetoelastic magnon-phonon interaction:
Rueckriegel, Kopietz, Bozhko, Serga and Hillebrands, PRB 89, 184413 (2014); Streib et al., PRB 99, 184442 (2019),
Eq. (4.4), "non-conserving" terms.)

ENERGY-WINDOW PREFILTER (performance)
-------------------------------------
The common grid has N^2 carrier momenta, so the list of (k, q) pairs is O(N^4).  With window = (E_lo, E_hi) only
carrier modes whose energy lies in the window enter (both the initial and the final carrier of a scattering, both
partners of a pair), and boson_max drops bosons above that energy.  The pairs are then enumerated directly between the
momenta that hold a mode in the window (k, k') with q = k' - k (or q = k + k' for pairs): a cost O(N_w^2) instead of
O(N^4), N_w the number of momenta in the window (e.g. the Fermi shell of the electrons, |E - mu| < a few T).  The
equilibrium weight w = f(1 + s f) of a mode outside the window is negligible by construction, so the operator restricted
to the window gives the same transport (the modes outside are then not driven and are pinned), up to one caveat: a
process is kept when |E_f - E_i - w| < cutoff sigma and its factors are taken on shell, so with a broad (e.g. adaptive)
width a final state just outside the window can carry a weight that is not small.  Keep the window wider than the
energy range of interest by several delta widths; the difference vanishes with the width (tutorial 37: 1e-4 on a 36^2
grid of fast electrons).

Units: hbar = k_B = 1, energies in the model unit, lengths in the lattice unit; rates in energy units.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import linalg as LA
from .statistics import bose, fermi
from .diagonalize import colpa_grid

SIGN = {"bose": 1.0, "fermi": -1.0}


# ====================================================================== bands of one species
def _bloch(model, k, axis=None):
    """H(k), or its Cartesian derivative d_a H(k) = sum_R i R_a H(R) e^{i k.R} (periodic gauge)."""
    if axis is None:
        return model.H(k)
    hop = model.bloch_table
    if hop is None:                                   # H given as a function: central difference
        h = 1e-6
        e = np.eye(2)[axis] * h
        return (model.H(k + e) - model.H(k - e)) / (2 * h)
    lat = model.lattice
    out = 0.0
    for (n1, n2), X in hop.items():
        R = n1 * lat.a1 + n2 * lat.a2
        out = out + (1j * R[axis]) * np.exp(1j * (k @ R))[:, None, None] * np.asarray(X)[None]
    return out


def _is_bogoliubov(model):
    """Bosons with a para-unitary metric: BdG basis, or the reduced collinear (a, b^dag) basis."""
    return model.species.statistics == "bose" and not np.allclose(np.diag(np.asarray(model.species.metric, float)),
                                                                   1.0)


def bogoliubov_modes(model, k, resolve=None, chunk=100000):
    """
    Physical modes of a Bogoliubov boson (BdG or reduced collinear basis) at momenta k (P, 2), as the two amplitudes
    with which every mode X = (band, k) enters the field operator (see BOGOLIUBOV CARRIERS above):
        Psi_k  ∋  u_X gamma_X,        Psi_{-k}  ∋  w_X gamma^dag_X.
    Returns E (P, nb), u (P, d, nb), w (P, d, nb), v (P, nb, 2) band velocities, valid (P, nb).
      BdG (d = 2n): nb = n, u = the para-unitary particle columns of T(k), w = sigma_x u^* (the hole columns of T(-k)).
      Reduced (d = n, metric diag(s_i)): nb = n; the first n_+ = #(s_i = +1) bands are the alpha modes (particle
        columns of T(k), w = 0), the next n_- are the beta modes (u = 0, w = hole column of T(-k), energy
        E = -L(-k), velocity v = -w^dag dH(-k) w), e.g. for a two-sublattice Neel antiferromagnet band 0 is the
        S^z = -1 magnon and band 1 the S^z = +1 magnon.
    resolve: a conserved charge (d, d) (e.g. the spin) splitting degenerate bands into its eigenstates."""
    k = np.atleast_2d(np.asarray(k, float))
    eta = np.diag(np.asarray(model.species.metric, float))
    if not _is_bogoliubov(model):
        raise ValueError("bogoliubov_modes: bosons with a para-unitary metric (BdG or reduced basis) only")
    if model.bdg:
        E, u, v, valid = diagonalize(model, k, resolve, chunk)
        n = u.shape[1] // 2
        w = np.concatenate([np.conj(u[:, n:, :]), np.conj(u[:, :n, :])], axis=1)
        return E, u, w, v, valid
    d = eta.size
    npl = int(np.sum(eta > 0))
    P = len(k)
    E = np.zeros((P, d)); v = np.zeros((P, d, 2)); valid = np.ones((P, d), bool)
    u = np.zeros((P, d, d), complex); w = np.zeros((P, d, d), complex)
    Q = None if resolve is None else eta[:, None] * np.asarray(resolve)
    for s0 in range(0, P, chunk):
        rows = np.arange(s0, min(s0 + chunk, P))
        for sign, cols in ((1.0, slice(0, npl)), (-1.0, slice(npl, d))):
            if cols.start == cols.stop:
                continue
            kk = sign * k[rows]
            H = _bloch(model, kk)
            Hh = 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))
            ok = np.linalg.eigvalsh(Hh)[:, 0] > 1e-9 * max(1.0, np.max(np.abs(Hh)))
            valid[rows, cols] = ok[:, None]
            if not np.any(ok):
                continue
            L, Tc, _ = colpa_grid(H[ok], eta, Q)
            Tp = (Tc * np.sqrt(np.abs(L))[:, None, :])[:, :, cols]      # para-unitary columns
            idx = rows[ok]
            if sign > 0:
                E[idx, cols] = L[:, cols]
                u[idx, :, cols] = Tp
            else:
                E[idx, cols] = -L[:, cols]
                w[idx, :, cols] = Tp
            for a in (0, 1):
                dH = _bloch(model, kk[ok], a)
                vel = np.real(np.einsum("pji,pjk,pki->pi", np.conj(Tp), dH, Tp))
                v[idx, cols, a] = sign * vel
    return E, u, w, v, valid


def diagonalize(model, k, resolve=None, chunk=100000):
    """Physical bands at momenta k (P, 2):
        E (P, nb) energies (fermions: from mu; bosons: the positive para-unitary eigenvalues),
        amp (P, d, nb) amplitudes in the model basis: unitary eigenvectors (metric 1), or the para-unitary columns of
            the positive modes (BdG bosons, T^dag eta T = eta), Psi_k = T (beta_k, beta^dag_{-k}),
        v (P, nb, 2) band velocities dE/dk (Hellmann-Feynman),
        valid (P, nb) False for zero modes (acoustic phonons at k = 0), which are left out.
    resolve: a (d, d) Hermitian charge (e.g. S^z) commuting with H, used to split degenerate bands into its
    eigenstates (the energies are recomputed without the shift)."""
    k = np.atleast_2d(np.asarray(k, float))
    eta = np.diag(np.asarray(model.species.metric, float))
    d = eta.size
    herm = np.allclose(eta, 1.0)
    if not herm and not model.bdg:
        raise NotImplementedError("diagonalize: models with metric 1 (electrons, number-conserving bosons) or BdG "
                                  "bosons; the reduced (a, b^dag) basis has its modes at k and -k: use "
                                  "bogoliubov_modes")
    if herm and model.species.statistics == "fermi" and model.bdg:
        raise NotImplementedError("interspecies: superconductors (fermion BdG) are not supported")
    nb = d if herm else d // 2
    P = len(k)
    E = np.zeros((P, nb)); amp = np.zeros((P, d, nb), complex); v = np.zeros((P, nb, 2))
    valid = np.ones((P, nb), bool)
    for s in range(0, P, chunk):
        kk = k[s:s + chunk]
        H = _bloch(model, kk)
        if herm:
            Hr = H if resolve is None else H + 1e-6 * max(1.0, np.max(np.abs(H))) * np.asarray(resolve)[None]
            _, U = np.linalg.eigh(Hr)
            L = np.real(np.einsum("pji,pjk,pki->pi", np.conj(U), H, U))
            Tp = U
        else:
            Hh = 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))
            lo = np.linalg.eigvalsh(Hh)[:, 0]
            ok = lo > 1e-9 * max(1.0, np.max(np.abs(Hh)))
            L = np.zeros((len(kk), d)); Tp = np.zeros((len(kk), d, d), complex)
            if np.any(ok):
                Q = None if resolve is None else eta[:, None] * np.asarray(resolve)
                Lc, Tc, _ = colpa_grid(H[ok], eta, Q)
                L[ok] = Lc
                Tp[ok] = Tc * np.sqrt(np.abs(Lc))[:, None, :]          # para-unitary: T^dag eta T = eta
            valid[s:s + chunk] = ok[:, None]
            L, Tp = L[:, :nb], Tp[:, :, :nb]                          # positive modes first (Colpa order)
        E[s:s + chunk] = L[:, :nb]
        amp[s:s + chunk] = Tp
        for a in (0, 1):
            dH = _bloch(model, kk, a)
            v[s:s + chunk, :, a] = np.real(np.einsum("pji,pjk,pki->pi", np.conj(Tp), dH, Tp))
    return E, amp, v, valid


class Bands:
    """One species on a periodic k grid: k_{i1 i2} = ((i1 + shift)/N1) b1 + ((i2 + shift)/N2) b2, flattened as
    i = i1 N2 + i2.  The boson species of a process must use shift = 0, so that k + q of the carrier grid is again on
    the carrier grid; its zero modes at q = 0 (acoustic phonons) are left out (valid = False)."""

    def __init__(self, model, N, shift=0.0, resolve=None, name=None):
        N1, N2 = (int(N), int(N)) if np.ndim(N) == 0 else (int(N[0]), int(N[1]))
        self.model, self.N1, self.N2, self.shift = model, N1, N2, float(shift)
        self.name = name or model.name
        lat = self.lattice = model.lattice
        i1, i2 = np.meshgrid(np.arange(N1), np.arange(N2), indexing="ij")
        self.idx = np.c_[i1.ravel(), i2.ravel()]
        self.u = np.c_[(i1.ravel() + shift) / N1, (i2.ravel() + shift) / N2]
        self.k = self.u @ np.array([lat.b1, lat.b2])
        uc = self.u - np.floor(self.u + 0.5)                          # fractional coordinates in [-1/2, 1/2)
        self.uc = uc
        self.kc = uc @ np.array([lat.b1, lat.b2])                     # momentum in the first (parallelogram) zone
        self.Nk = N1 * N2
        self.cell_area = lat.cell_area
        self.stats = model.species.statistics
        self.s = SIGN[self.stats]
        self.resolve = resolve
        self.bogoliubov = _is_bogoliubov(model)
        if self.bogoliubov:                   # Bogoliubov bosons: amplitudes u (at k) and w (at -k), see above
            self.E, self.u, self.w, self.v, self.valid = bogoliubov_modes(model, self.k, resolve)
            self.amp = self.u
        else:
            self.E, self.amp, self.v, self.valid = diagonalize(model, self.k, resolve)
        self.nb = self.E.shape[1]
        self.n_orb = self.amp.shape[1] if not model.bdg else self.amp.shape[1] // 2

    def plus(self, ik, iq):
        """Grid index of k_ik + q_iq for q on an unshifted grid of the same size."""
        a = (self.idx[ik, 0] + iq // self.N2) % self.N1
        b = (self.idx[ik, 1] + iq % self.N2) % self.N2
        return a * self.N2 + b

    def difference(self, kf, ki):
        """Index of q = k_kf - k_ki on the unshifted grid of the same size."""
        a = (self.idx[kf, 0] - self.idx[ki, 0]) % self.N1
        b = (self.idx[kf, 1] - self.idx[ki, 1]) % self.N2
        return a * self.N2 + b

    def total(self, k1, k2):
        """Index of q = k_k1 + k_k2 on the unshifted grid (the grid shift must be 0 or 1/2)."""
        s2 = int(round(2 * self.shift))
        if abs(2 * self.shift - s2) > 1e-12:
            raise ValueError("pair processes need a grid shift of 0 or 1/2 (a grid closed under k -> -k)")
        a = (self.idx[k1, 0] + self.idx[k2, 0] + s2) % self.N1
        b = (self.idx[k1, 1] + self.idx[k2, 1] + s2) % self.N2
        return a * self.N2 + b

    def occupation(self, T):
        return occupation(self.stats, self.E, T) * self.valid

    def weight(self, T):
        """w = f0 (1 + s f0) = -T df0/dE."""
        f = self.occupation(T)
        return f * (1 + self.s * f)

    def charge(self, Q):
        """Per-mode value of a one-body charge Q (d, d) commuting with H: (amp^dag Q amp)_nn (para-unitary norm for
        bosons, so the charge of a magnon on a spin-up site is the model's spin charge, -1).  Reduced (a, b^dag)
        basis, Q = sum psi^dag Q psi: u^dag Q u + w^dag Q w (alpha magnons -1, beta magnons +1 for the spin)."""
        if self.bogoliubov and not self.model.bdg:
            Q = np.asarray(Q)
            return np.real(np.einsum("pji,jk,pki->pi", np.conj(self.u), Q, self.u)
                           + np.einsum("pji,jk,pki->pi", np.conj(self.w), Q, self.w))
        return np.real(np.einsum("pji,jk,pki->pi", np.conj(self.amp), np.asarray(Q), self.amp))


def occupation(stats, E, T):
    """Equilibrium occupation: Fermi-Dirac (E from mu) or Bose (E > 0) of the physical band energies."""
    if stats == "fermi":
        return fermi(E, T)
    with np.errstate(divide="ignore", over="ignore"):
        return np.where(E > 0, bose(np.where(E > 0, E, 1.0), T), 0.0)


def gaussian(x, sigma):
    """Normalized Gaussian representation of the energy delta function."""
    return np.exp(-0.5 * (x / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)


def smearing(grad, bands, sigma, adaptive):
    """Width of the delta of every process.  adaptive = None: the fixed sigma.  adaptive = a: the adaptive width of
    Yates, Wang, Vanderbilt and Souza, PRB 75, 195121 (2007),
        sigma_p = a sqrt( sum_i (grad_q dE . b_i / N_i)^2 ),   bounded below by sigma,
    with grad_q dE the q-gradient of the energy mismatch (difference of the group velocities of the final carrier
    and of the boson): the width follows the grid step across the energy shell, so the rates converge with the grid
    alone, also where the shell passes through q = 0 (Cherenkov cone), where a fixed width gives an O(sigma) error."""
    if adaptive is None:
        return np.full(grad.shape[:-1], float(sigma))
    lat = bands.lattice
    st = np.sqrt((grad @ lat.b1 / bands.N1) ** 2 + (grad @ lat.b2 / bands.N2) ** 2)
    return np.maximum(adaptive * st, sigma)


def flux_imbalance(Ei, w, Ef, T, s):
    """Equilibrium bracket of the net flux, f_i N (1 + s f_f) - f_f (1 + s f_i)(1 + N), relative to f_i N (1 + s f_f):
    identically zero on shell (Ef = Ei + w), for Bose (s = +1) and Fermi (s = -1) carriers (detailed balance)."""
    st = "bose" if s > 0 else "fermi"
    fi, ff, N = occupation(st, np.asarray(Ei, float), T), occupation(st, np.asarray(Ef, float), T), bose(w, T)
    fwd = fi * N * (1 + s * ff)
    return (fwd - ff * (1 + s * fi) * (1 + N)) / fwd


def _carrier_amp(A, amp):
    """Particle components of the carrier amplitudes; BdG carriers must have no anomalous part."""
    if not A.model.bdg:
        return amp
    n = amp.shape[1] // 2
    if np.max(np.abs(amp[:, n:, :])) > 1e-8:
        raise NotImplementedError("interspecies: BdG carriers with Bogoliubov (anomalous) amplitudes, e.g. "
                                  "antiferromagnetic magnons, are not supported yet")
    return amp[:, :n, :]


def vertex_matrix(vertex, k, q, Tq, d):
    """G_{o m i}(k, q) of a vertex in the carrier's model components (P, d, m, d): the vertex evaluated with unit
    carrier amplitudes (any vertex linear in Ui and antilinear in Uf); LocalVertex.matrix when available."""
    if hasattr(vertex, "matrix"):
        return vertex.matrix(k, q, Tq, d)
    I = np.broadcast_to(np.eye(d, dtype=complex), (len(k), d, d))
    return vertex(k, I, q, Tq, I)


def _scatter_amplitude(vertex, ki, kf, q, Tq, uX, wX, uY, wY):
    """Bogoliubov scattering amplitude M (P, nbY, m, nbX) of X(ki) + B(q) -> Y(kf = ki + q):
    M = u_Y^dag G(ki, q) u_X + w_X^dag G(-kf, q) w_Y."""
    d = uX.shape[1]
    M = np.einsum("pdy,pdme,pex->pymx", np.conj(uY), vertex_matrix(vertex, ki, q, Tq, d), uX)
    if np.any(wX) and np.any(wY):
        M = M + np.einsum("pdx,pdme,pey->pymx", np.conj(wX), vertex_matrix(vertex, -kf, q, Tq, d), wY)
    return M


def _pair_amplitude(vertex, kY, kZ, q, Tq, uY, wY, uZ, wZ):
    """Pair amplitude M (P, nbY, m, nbZ) of Y(kY) + Z(kZ) <-> B(q = kY + kZ):
    M = u_Y^dag G(-kZ, q) w_Z + u_Z^dag G(-kY, q) w_Y."""
    d = uY.shape[1]
    M = np.einsum("pdy,pdme,pez->pymz", np.conj(uY), vertex_matrix(vertex, -kZ, q, Tq, d), wZ)
    return M + np.einsum("pdz,pdme,pey->pymz", np.conj(uZ), vertex_matrix(vertex, -kY, q, Tq, d), wY)


# ====================================================================== processes on a common grid
class Interspecies:
    """
    All processes A(n, k) + B(m, q) -> A(n', k + q) on a common grid, with their golden-rule weights, and, when A is a
    Bogoliubov boson (antiferromagnetic magnons), the pair processes A + A <-> B.

    A, B    : Bands of the carrier and of the boson (same lattice and grid size; B with shift 0, BdG or metric 1)
    vertex  : callable g = vertex(k, Ui, q, Tq, Uf) -> (P, nf, m, ni), see models/vertices.py
    sigma   : Gaussian width of the energy delta (energy units);  cutoff: kept for |mismatch| < cutoff sigma
    adaptive: None, or the factor a of the adaptive width (smearing()); sigma is then its lower bound
    normal_only : drop umklapp processes (k + q leaves the first zone), so that momentum is conserved exactly
    window  : None or (E_lo, E_hi): only carrier modes with energies in the window (prefilter, see above)
    boson_max : None or the largest boson energy kept
    pairs   : include the pair processes of Bogoliubov carriers (default True; no effect for other carriers)
    workers : processes of the enumeration (None: parallel.workers()); the chunks of momentum pairs are independent
              and their processes are concatenated in the serial order (identical results)

    Stored per scattering process p: carrier modes ia (initial), fa (final), boson mode mb, the weight
    W = 2 pi |g|^2 delta / N, the mismatch dE = E_f - E_i - w and whether it is a normal process.
    Stored per pair process: carrier modes pa, pz (the two partners), boson mode pm, pW, pdE, pnormal.
    """

    def __init__(self, A, B, vertex, sigma, cutoff=5.0, normal_only=False, adaptive=None, chunk=400000,
                 window=None, boson_max=None, pairs=True, workers=None):
        if B.stats != "bose":
            raise ValueError("interspecies: the exchanged species B must be bosons")
        if (A.N1, A.N2) != (B.N1, B.N2) or abs(B.shift) > 0:
            raise ValueError("interspecies: A and B need the same grid size and B an unshifted grid")
        if not np.allclose([A.lattice.a1, A.lattice.a2], [B.lattice.a1, B.lattice.a2]):
            raise ValueError("interspecies: A and B must live on the same lattice")
        if B.bogoliubov and not B.model.bdg:
            raise NotImplementedError("interspecies: the exchanged boson must be in the BdG basis (or metric 1); "
                                      "convert a reduced (a, b^dag) magnon model with vertices.nambu_doubled")
        self.A, self.B, self.vertex, self.sigma, self.cutoff = A, B, vertex, float(sigma), float(cutoff)
        self.adaptive = adaptive
        self.window, self.boson_max = window, boson_max
        Nk = A.Nk
        inA = A.valid.copy()
        if window is not None:
            inA &= (A.E >= window[0]) & (A.E <= window[1])
        inB = B.valid.copy()
        if boson_max is not None:
            inB &= B.E <= boson_max
        self.in_window = inA
        bog = A.bogoliubov
        rows = {k: [] for k in ("ik", "ni", "iq", "m", "kf", "nf", "W", "dE", "normal")}

        def scatter(spec):
            ik, iq, kf = self._pair_chunk(spec, "scatter")
            dE = A.E[kf][:, :, None, None] - A.E[ik][:, None, None, :] - B.E[iq][:, None, :, None]
            grad = A.v[kf][:, :, None, None, :] - B.v[iq][:, None, :, None, :]       # d(dE)/dq at fixed k
            sg = np.broadcast_to(smearing(grad, A, sigma, adaptive), dE.shape)
            ok = (np.abs(dE) < cutoff * sg) & inB[iq][:, None, :, None]
            ok &= inA[kf][:, :, None, None] & inA[ik][:, None, None, :]
            sel = np.any(ok, axis=(1, 2, 3))
            if not np.any(sel):
                return None
            ik, iq, kf, dE, ok, sg = ik[sel], iq[sel], kf[sel], dE[sel], ok[sel], sg[sel]
            if bog:
                g = _scatter_amplitude(vertex, A.k[ik], A.k[kf], B.k[iq], B.amp[iq], A.u[ik], A.w[ik], A.u[kf],
                                       A.w[kf])
            else:
                g = vertex(A.k[ik], _carrier_amp(A, A.amp[ik]), B.k[iq], B.amp[iq], _carrier_amp(A, A.amp[kf]))
            W = 2 * np.pi * np.abs(g) ** 2 * gaussian(dE, sg) / Nk
            p, nf, m, ni = np.nonzero(ok & (W > 0))
            normal = np.all(np.abs(A.uc[ik[p]] + B.uc[iq[p]] - A.uc[kf[p]]) < 1e-9, axis=1)
            return (("ik", ik[p]), ("ni", ni), ("iq", iq[p]), ("m", m), ("kf", kf[p]), ("nf", nf),
                    ("W", W[p, nf, m, ni]), ("dE", dE[p, nf, m, ni]), ("normal", normal))

        for res in LA.pmap(scatter, self._pair_specs(chunk, "scatter"), workers=workers):
            for key, val in res or ():
                rows[key].append(val)
        for key, val in rows.items():
            setattr(self, key, np.concatenate(val) if val else np.zeros(0))
        # ---------------------------------------------------------- pair processes Y + Z <-> B (Bogoliubov carriers)
        prow = {k: [] for k in ("pa", "pz", "pm", "pW", "pdE", "pnormal")}
        def pair(spec):
            iy, iz, iq = self._pair_chunk(spec, "pair")
            dE = B.E[iq][:, None, :, None] - A.E[iy][:, :, None, None] - A.E[iz][:, None, None, :]
            grad = A.v[iy][:, :, None, None, :] - B.v[iq][:, None, :, None, :]    # d(dE)/dq at fixed Z
            sg = np.broadcast_to(smearing(grad, A, sigma, adaptive), dE.shape)
            ok = (np.abs(dE) < cutoff * sg) & inB[iq][:, None, :, None]
            ok &= inA[iy][:, :, None, None] & inA[iz][:, None, None, :]
            sel = np.any(ok, axis=(1, 2, 3))
            if not np.any(sel):
                return None
            iy, iz, iq, dE, ok, sg = iy[sel], iz[sel], iq[sel], dE[sel], ok[sel], sg[sel]
            g = _pair_amplitude(vertex, A.k[iy], A.k[iz], B.k[iq], B.amp[iq], A.u[iy], A.w[iy], A.u[iz],
                                A.w[iz])
            W = 2 * np.pi * np.abs(g) ** 2 * gaussian(dE, sg) / Nk
            p, y, m, z = np.nonzero(ok & (W > 0))
            same = (iy[p] == iz[p]) & (y == z)
            Wp = W[p, y, m, z] * np.where(same, 0.25, 0.5)          # ordered pairs; Y = Z counted once
            normal = np.all(np.abs(A.uc[iy[p]] + A.uc[iz[p]] - B.uc[iq[p]]) < 1e-9, axis=1)
            return (("pa", iy[p] * A.nb + y), ("pz", iz[p] * A.nb + z), ("pm", iq[p] * B.nb + m),
                    ("pW", Wp), ("pdE", dE[p, y, m, z]), ("pnormal", normal))

        if bog and pairs and np.any(inA) and np.any(inB) and self._pairs_possible(inA, inB):
            for res in LA.pmap(pair, self._pair_specs(chunk, "pair"), workers=workers):
                for key, val in res or ():
                    prow[key].append(val)
        for key, val in prow.items():
            setattr(self, key, np.concatenate(val) if val else np.zeros(0, int if key in ("pa", "pz", "pm")
                                                                       else float))
        self.pa, self.pz, self.pm = self.pa.astype(int), self.pz.astype(int), self.pm.astype(int)
        if normal_only:
            keep = self.normal.astype(bool)
            for key in rows:
                setattr(self, key, getattr(self, key)[keep])
            keep = self.pnormal.astype(bool)
            for key in prow:
                setattr(self, key, getattr(self, key)[keep])
        self.ia = self.ik.astype(int) * A.nb + self.ni.astype(int)       # carrier mode index, initial
        self.fa = self.kf.astype(int) * A.nb + self.nf.astype(int)       # carrier mode index, final
        self.mb = self.iq.astype(int) * B.nb + self.m.astype(int)        # boson mode index
        self.nA, self.nB = Nk * A.nb, Nk * B.nb
        self.n_processes = len(self.W)
        self.n_pairs = len(self.pW)

    def _pair_specs(self, chunk, kind):
        """The chunks of momentum triples as (first, stop) ranges of the outer momentum (see _pair_chunk)."""
        A = self.A
        if kind == "scatter" and self.window is None:
            n = A.Nk
        else:
            n = int(np.count_nonzero(np.any(self.in_window, axis=1)))
        if n == 0:
            return []
        per = max(1, chunk // n)
        return [(s0, min(s0 + per, n)) for s0 in range(0, n, per)]

    def _pair_chunk(self, spec, kind):
        """Momentum triples of one chunk.  scatter: (k_i, q, k_f = k_i + q); pair: (k_Y, k_Z, q = k_Y + k_Z).
        Without a window (and for scattering) every (k, q) of the grid, as in the original enumeration; with a
        window only the momenta that hold a carrier mode in the window."""
        A = self.A
        Nk = A.Nk
        s0, s1 = spec
        if kind == "scatter" and self.window is None:
            ik = np.repeat(np.arange(s0, s1), Nk)
            iq = np.tile(np.arange(Nk), len(ik) // Nk)
            return ik, iq, A.plus(ik, iq)
        ks = np.nonzero(np.any(self.in_window, axis=1))[0]
        n = len(ks)
        k1 = np.repeat(ks[s0:s1], n)
        k2 = np.tile(ks, len(k1) // n)
        if kind == "scatter":
            return k1, A.difference(k2, k1), k2
        return k1, k2, A.total(k1, k2)

    def _momentum_pairs(self, chunk, kind):
        """Generator over the chunks of momentum triples (_pair_chunk), in order."""
        for spec in self._pair_specs(chunk, kind):
            yield self._pair_chunk(spec, kind)

    def _pairs_possible(self, inA, inB):
        """False when no boson can reach the energy of two carriers (a cheap test before the pair enumeration)."""
        A, B = self.A, self.B
        Emin, wmax = np.min(A.E[inA]), np.max(B.E[inB])
        smax = self.sigma
        if self.adaptive is not None:
            step = max(np.linalg.norm(A.lattice.b1) / A.N1, np.linalg.norm(A.lattice.b2) / A.N2) * np.sqrt(2)
            vmax = np.max(np.linalg.norm(A.v[inA], axis=-1)) + np.max(np.linalg.norm(B.v[inB], axis=-1))
            smax = max(smax, self.adaptive * vmax * step)
        return wmax + self.cutoff * smax > 2 * Emin

    # ------------------------------------------------------------------ equilibrium factors (on shell)
    def _factors(self, T):
        A, B = self.A, self.B
        Ei = A.E.ravel()[self.ia]
        w = B.E.ravel()[self.mb]
        fi = occupation(A.stats, Ei, T)
        ff = occupation(A.stats, Ei + w, T)                               # on shell: E_f -> E_i + w
        N = bose(w, T)
        return fi, ff, N

    def flux(self, T):
        """Equilibrium flux P = W f_i N (1 + s f_f) of every scattering process (on shell)."""
        fi, ff, N = self._factors(T)
        return self.W * fi * N * (1 + self.A.s * ff)

    def _pair_factors(self, T):
        E1 = self.A.E.ravel()[self.pa]
        E2 = self.A.E.ravel()[self.pz]
        return bose(E1, T), bose(E2, T), bose(E1 + E2, T)                # on shell: w -> E_Y + E_Z

    def pair_flux(self, T):
        """Equilibrium flux P = W n_Y n_Z (1 + N(E_Y + E_Z)) of every pair process Y + Z -> B (on shell)."""
        if self.n_pairs == 0:
            return np.zeros(0)
        n1, n2, No = self._pair_factors(T)
        return self.pW * n1 * n2 * (1 + No)

    def rates(self, T):
        """Golden-rule single-mode rates 1/tau of every carrier mode (Nk, nbA) and boson mode (Nk, nbB):
        carrier: absorption sum W (N - s f_f) + emission sum W (1 + N + s f_i) [+ pairs sum W (n_Z - N(E_Y + E_Z)),
        doubled for Y = Z];  boson: sum W (f_i - f_f) [+ pairs sum W (1 + n_Y + n_Z)]."""
        fi, ff, N = self._factors(T)
        s = self.A.s
        GA = np.bincount(self.ia, self.W * (N - s * ff), self.nA) + np.bincount(self.fa, self.W * (1 + N + s * fi),
                                                                               self.nA)
        GB = np.bincount(self.mb, self.W * (fi - ff), self.nB)
        if self.n_pairs:
            n1, n2, No = self._pair_factors(T)
            mult = np.where(self.pa == self.pz, 2.0, 1.0)
            GA = GA + np.bincount(self.pa, mult * self.pW * (n2 - No), self.nA) \
                + np.bincount(self.pz, mult * self.pW * (n1 - No), self.nA)
            GB = GB + np.bincount(self.pm, self.pW * (1 + n1 + n2), self.nB)
        return GA.reshape(-1, self.A.nb), GB.reshape(-1, self.B.nb)

    def operator(self, T):
        """Linearized collision operator C (sparse, symmetric, PSD) on the modes (carrier modes, then boson modes):
        d(delta n)/dt = - C phi,  C = sum_p P_p e_p e_p^T,  e_p = (+1 at i, +1 at m, -1 at f) for a scattering and
        (+1 at Y, +1 at Z, -1 at m) for a pair process."""
        groups = [(self.flux(T), [self.ia, self.nA + self.mb, self.fa])]
        if self.n_pairs:
            groups.append((self.pair_flux(T), [self.pa, self.pz, self.nA + self.pm]))
        sg = [1.0, 1.0, -1.0]
        r, c, v = [], [], []
        for P, idx in groups:
            for a in range(3):
                for b in range(3):
                    r.append(idx[a]); c.append(idx[b]); v.append(sg[a] * sg[b] * P)
        n = self.nA + self.nB
        return sp.coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(n, n)).tocsr()

    # ------------------------------------------------------------------ per-mode vectors
    def weights(self, T):
        return np.r_[self.A.weight(T).ravel(), self.B.weight(T).ravel()]

    def energies(self):
        return np.r_[(self.A.E * self.A.valid).ravel(), (self.B.E * self.B.valid).ravel()]

    def momenta(self):
        """Crystal momentum of every mode in the first zone, (nA + nB, 2)."""
        kA = np.repeat(self.A.kc, self.A.nb, axis=0)
        kB = np.repeat(self.B.kc, self.B.nb, axis=0) * np.repeat(self.B.valid.ravel()[:, None], 1, axis=1)
        return np.r_[kA, kB]

    def velocities(self):
        return np.r_[self.A.v.reshape(-1, 2), (self.B.v * self.B.valid[..., None]).reshape(-1, 2)]

    def stack(self, QA=None, QB=None):
        """A per-mode vector over (carrier modes, boson modes): QA (Nk, nbA) or scalar, QB likewise; None = 0."""
        a = np.zeros(self.nA) if QA is None else np.broadcast_to(np.asarray(QA, float), (self.A.Nk, self.A.nb)).ravel()
        b = np.zeros(self.nB) if QB is None else np.broadcast_to(np.asarray(QB, float), (self.B.Nk, self.B.nb)).ravel()
        return np.r_[a, b * self.B.valid.ravel()]


# ====================================================================== single-mode rate at any k
def carrier_rate_at(A_model, k, band, B, vertex, T, sigma, resolve=None, cutoff=5.0, adaptive=None):
    """Golden-rule rate of the carrier (band, k), k anywhere in the zone, due to the bosons of the grid B (other modes
    in equilibrium).  Final carrier states at k +- q are diagonalized on the fly.  Statistical factors on shell:
        absorption  k + q_m -> k + q:   W (N(w) - s f(E_k + w))
        emission    k - q + q_m -> k:   W (1 + N(w) + s f(E_{k-q}))
    (the emission factor uses the energy of the final carrier state, as Interspecies.rates and the Bogoliubov route do;
    on shell E_{k-q} = E_k - w).
    adaptive: None (fixed sigma) or the factor a of the adaptive width (smearing()), sigma then being its floor.
    Bogoliubov carriers (antiferromagnetic magnons, BdG or reduced basis): see _bogoliubov_rate_at (also a 'pair'
    entry).  Returns dict(absorption, emission, total) in energy units."""
    if _is_bogoliubov(A_model):
        return _bogoliubov_rate_at(A_model, k, band, B, vertex, T, sigma, resolve, cutoff, adaptive)
    k = np.asarray(k, float).reshape(1, 2)
    st = A_model.species.statistics
    s = SIGN[st]
    E0, U0, _, _ = diagonalize(A_model, k, resolve)
    Ek = E0[0, band]
    q = B.k
    out = {}
    for name, kk, sgn in (("absorption", k + q, 1), ("emission", k - q, -1)):
        E1, U1, v1, _ = diagonalize(A_model, kk, resolve)
        grad = v1[:, :, None, :] - B.v[:, None, :, :]                 # q-gradient of the mismatch (both channels)
        sg = smearing(grad, B, sigma, adaptive)
        U0r = np.repeat(U0, len(q), axis=0)
        if A_model.bdg:
            n = U1.shape[1] // 2
            U1, U0r = U1[:, :n], U0r[:, :n]
        w = B.E                                                   # (Nq, nbB)
        if sgn > 0:
            g = vertex(np.repeat(k, len(q), 0), U0r, q, B.amp, U1)[:, :, :, band]      # (Nq, nf, m)
            dE = E1[:, :, None] - Ek - w[:, None, :]
            fac = bose(np.maximum(w, 1e-300), T)[:, None, :] - s * occupation(st, Ek + w, T)[:, None, :]
        else:
            g = vertex(kk, U1, q, B.amp, U0r)[:, band, :, :]                          # (Nq, m, ni)
            g = np.swapaxes(g, 1, 2)                                                    # (Nq, ni, m)
            dE = Ek - E1[:, :, None] - w[:, None, :]
            fac = 1 + bose(np.maximum(w, 1e-300), T)[:, None, :] + s * occupation(st, E1, T)[:, :, None]
        ok = (np.abs(dE) < cutoff * sg) & B.valid[:, None, :]
        W = np.where(ok, 2 * np.pi * np.abs(g) ** 2 * gaussian(dE, sg), 0.0) / B.Nk
        out[name] = float(np.sum(W * fac))
    out["total"] = out["absorption"] + out["emission"]
    return out


def _bogoliubov_rate_at(A_model, k, band, B, vertex, T, sigma, resolve=None, cutoff=5.0, adaptive=None,
                        chunk=100000):
    """Golden-rule rate of the Bogoliubov carrier X = (band, k), k anywhere, from the bosons of the grid B (other
    modes in equilibrium, factors on shell, amplitudes of the BOGOLIUBOV CARRIERS section):
        absorption  X(k) + B(q) -> Y(k + q):     W (N(w) - n(E_X + w))
        emission    Y(k - q) + B(q) -> X(k):     W (1 + N(w) + n(E_Y))     (E_Y the initial carrier, as in the
                                                 operator: on shell E_X = E_Y + w)
        pair        X(k) + Z(q - k) -> B(q):     W (n(E_Z) - N(E_X + E_Z))     (confluence; its reverse is the decay
                                                 of the boson, included through the same factor)
    Returns dict(absorption, emission, pair, total)."""
    k = np.asarray(k, float).reshape(1, 2)
    E0, u0, w0, _, _ = bogoliubov_modes(A_model, k, resolve)
    EX, uX, wX = E0[0, band], u0[0, :, band], w0[0, :, band]
    d = u0.shape[1]
    out = dict(absorption=0.0, emission=0.0, pair=0.0)

    def add(name, M, dE, fac, grad, ok):
        sg = smearing(grad, B, sigma, adaptive)
        ok = ok & (np.abs(dE) < cutoff * sg)
        W = np.where(ok, 2 * np.pi * np.abs(M) ** 2 * gaussian(dE, sg), 0.0) / B.Nk
        out[name] += float(np.sum(W * np.where(ok, fac, 0.0)))

    for s0 in range(0, B.Nk, chunk):
        sl = slice(s0, min(s0 + chunk, B.Nk))
        q, Tq, w, vq, okq = B.k[sl], B.amp[sl], B.E[sl], B.v[sl], B.valid[sl]
        kr = np.repeat(k, len(q), axis=0)
        Nw = np.where(okq, bose(np.maximum(w, 1e-300), T), 0.0)
        Gc = vertex_matrix(vertex, kr - q, q, Tq, d)                      # G(k - q, q)
        Gd = vertex_matrix(vertex, -kr, q, Tq, d)                         # G(-k, q)
        # absorption
        E1, u1, w1, v1, ok1 = bogoliubov_modes(A_model, kr + q, resolve)
        M = np.einsum("pdy,pdme,e->pym", np.conj(u1), vertex_matrix(vertex, kr, q, Tq, d), uX)
        if np.any(wX):
            M = M + np.einsum("d,pdme,pey->pym", np.conj(wX), vertex_matrix(vertex, -(kr + q), q, Tq, d), w1)
        add("absorption", M, E1[:, :, None] - EX - w[:, None, :],
            Nw[:, None, :] - occupation("bose", EX + w, T)[:, None, :],
            v1[:, :, None, :] - vq[:, None, :, :], ok1[:, :, None] & okq[:, None, :])
        # emission
        E2, u2, w2, v2, ok2 = bogoliubov_modes(A_model, kr - q, resolve)
        M = np.einsum("d,pdme,pey->pym", np.conj(uX), Gc, u2)
        if np.any(wX):
            M = M + np.einsum("pdy,pdme,e->pym", np.conj(w2), Gd, wX)
        add("emission", M, EX - E2[:, :, None] - w[:, None, :],
            1 + Nw[:, None, :] + occupation("bose", E2, T)[:, :, None],
            v2[:, :, None, :] - vq[:, None, :, :], ok2[:, :, None] & okq[:, None, :])
        # pair X(k) + Z(q - k) -> B(q)
        E3, u3, w3, v3, ok3 = bogoliubov_modes(A_model, q - kr, resolve)
        M = np.einsum("d,pdme,pez->pzm", np.conj(uX), Gc, w3) + np.einsum("pdz,pdme,e->pzm", np.conj(u3), Gd, wX)
        add("pair", M, w[:, None, :] - EX - E3[:, :, None],
            occupation("bose", E3, T)[:, :, None] - occupation("bose", EX + E3, T)[:, :, None],
            v3[:, :, None, :] - vq[:, None, :, :], ok3[:, :, None] & okq[:, None, :])
    out["total"] = out["absorption"] + out["emission"] + out["pair"]
    return out


# ====================================================================== coupled linear response (drag)
def coupled_response(coll, T, tau_A, tau_B, charges, use_coupling=True, solver="auto", tol=1e-11):
    """
    Onsager matrix of the coupled two-species Boltzmann equation,
        C_tot = C (interspecies) + diag(w_A / tau_A, w_B / tau_B),
        L^{alpha beta}_{ab} = (1/(N A_c T)) B^alpha_a . C_tot^{-1} . B^beta_b,   B^beta_{a,i} = w_i Q^beta_i v_{a,i}.
    charges : {name: per-mode vector over (carrier, boson) modes} (Interspecies.stack), e.g.
              electric charge of the electrons, heat of the electrons E, heat of the magnons w.
              Conjugate forces: E (electric field) for a charge, -grad T / T for a heat.
    tau_A, tau_B : intrinsic relaxation times (scalars or per-mode arrays); tau_B = 0 keeps B in equilibrium
              (phi_B = 0), tau = np.inf means no intrinsic relaxation.
    use_coupling=False drops C (uncoupled species).
    solver  : 'direct' (sparse LU, minimum-degree ordering of the symmetric pattern) or 'cg' (conjugate gradients
              with a Jacobi preconditioner, relative residual tol; C_tot is symmetric positive definite once the modes
              without weight are pinned): for large grids, 'cg' with tol = 1e-13 equals 'direct' to ~1e-12;
              'auto' (default): 'direct' below engines.linalg.SPARSE_MIN modes, 'cg' with tol min(tol, 1e-13) above
              (N = 80 electron-magnon grid: 3 s instead of 430 s).
    Returns (names, L) with L of shape (n_charges, 2, n_charges, 2):  J^alpha_a = sum L[alpha, a, beta, b] X^beta_b.
    """
    A, B = coll.A, coll.B
    w = coll.weights(T)
    nA = coll.nA
    with np.errstate(divide="ignore"):
        rA = np.broadcast_to(1.0 / np.asarray(tau_A, float), (nA,)) if np.all(np.asarray(tau_A) > 0) else None
    if rA is None:
        raise ValueError("tau_A must be positive")
    eqB = np.all(np.asarray(tau_B, float) == 0)
    rB = np.zeros(coll.nB) if eqB else np.broadcast_to(1.0 / np.asarray(tau_B, float), (coll.nB,))
    D = np.r_[w[:nA] * rA, w[nA:] * rB]
    C = coll.operator(T) if use_coupling else sp.csr_matrix((nA + coll.nB, nA + coll.nB))
    Ct = (C + sp.diags(D)).tocsr()
    act = np.arange(nA) if eqB else np.arange(nA + coll.nB)
    Ct = Ct[act][:, act]
    dg = Ct.diagonal()
    dead = dg <= 1e-300 * max(1.0, np.max(np.abs(dg)))              # modes with no weight: not driven, pinned
    Ct = (Ct + sp.diags(np.where(dead, 1.0, 0.0))).tocsc()
    v = coll.velocities()[act]
    names = list(charges)
    Bm = np.array([[w[act] * np.asarray(charges[n], float)[act] * v[:, a] for a in (0, 1)] for n in names])
    rhs = Bm.reshape(-1, len(act)).T
    if solver == "auto":
        solver = "cg" if LA.want_sparse(len(act)) else "direct"
        tol = min(tol, 1e-13)
    if solver == "direct":                     # sparse LU, one factorization, fill-reducing order of A + A^T
        sol = spla.splu(Ct, permc_spec="MMD_AT_PLUS_A").solve(np.ascontiguousarray(rhs))
        sol = sol.reshape(len(act), -1) if sol.ndim == 1 else sol
    elif solver == "cg":
        Ct = Ct.tocsr()
        pre = sp.diags(1.0 / Ct.diagonal())
        sol = np.zeros_like(rhs)
        for c in range(rhs.shape[1]):
            if not np.any(rhs[:, c]):
                continue
            try:
                x, info = spla.cg(Ct, rhs[:, c], M=pre, rtol=tol, atol=0.0, maxiter=20 * len(act))
            except TypeError:                                         # scipy < 1.12
                x, info = spla.cg(Ct, rhs[:, c], M=pre, tol=tol, atol=0.0, maxiter=20 * len(act))
            if info != 0:
                raise RuntimeError(f"coupled_response: conjugate gradients did not converge (info = {info})")
            sol[:, c] = x
    else:
        raise ValueError("solver must be 'direct' or 'cg'")
    L = rhs.T @ sol / (A.Nk * A.cell_area * T)
    return names, L.reshape(len(names), 2, len(names), 2)


def drag_leading_order(coll, T, tau_A, tau_B, QA, QB, a=0, b=0):
    """Leading order in the coupling of the drag coefficient L^{A B}_{ab} (charge QA of the carriers, QB of the
    bosons), with intrinsic relaxation only on the diagonal:
        L_drag = - (tau_A tau_B / (N A_c T)) sum_{p} P_p (e_p . V_A) (e_p . V_B),
    V_A = Q_A v_a on the carrier modes, V_B = Q_B v_b on the boson modes (scalar tau_A, tau_B)."""
    P = coll.flux(T)
    vA = coll.A.v.reshape(-1, 2)[:, a] * np.asarray(QA, float).ravel()
    vB = coll.B.v.reshape(-1, 2)[:, b] * np.asarray(QB, float).ravel() * coll.B.valid.ravel()
    eA = vA[coll.ia] - vA[coll.fa]
    eB = vB[coll.mb]
    tot = float(np.sum(P * eA * eB))
    if getattr(coll, "n_pairs", 0):                                   # pair processes: e = (+1 Y, +1 Z, -1 m)
        tot += float(np.sum(coll.pair_flux(T) * (vA[coll.pa] + vA[coll.pz]) * (-vB[coll.pm])))
    return -tau_A * tau_B * tot / (coll.A.Nk * coll.A.cell_area * T)
