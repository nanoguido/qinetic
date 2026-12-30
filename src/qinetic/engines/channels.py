"""
Scattering mechanisms of the package as channels of the microscopic-lifetimes API (engines.lifetimes):

    life = Lifetimes(states, {"impurities": ..., "gilbert": ..., "magnon-phonon": ..., "four-magnon": ...}, T=T)
    life.rates(), life.total_rate(), life.transport_times(), life.on_grid()  ->  responses.linear(g, T, ..., tau=life)

The channels below wrap the native modules without changing them (their rates are the native rates):

  InterspeciesChannel   one side of an interspecies.Interspecies collision object, the partner species in
                        equilibrium: the carrier side (magnons scattered by phonons, electrons scattered by magnons)
                        or the boson side (magnons damped by electrons, phonons scattered by magnons).
                        magnon_phonon_channel  : exchange striction (models.vertices.exchange_striction), magnon side
                        electron_magnon_channel: s-d exchange (models.vertices.sd_exchange), electron or magnon side
  FourMagnonChannel     the Born four-magnon rate of a ferromagnet (magnon_interactions.FerromagnetQuartic), with the
                        linearized momentum-conserving operator on the grid states (or its Callaway projection)
  engines.dislocations  DislocationCore (Klemens, N_d V^(4/3) w^3 / v^2) and DislocationStrain (Klemens,
                        (2^(3/2)/3^(7/2)) gamma^2 N_d b^2 F w; edge/screw) and DislocationCarruthers
                        (Carruthers 1959, ln^2(R/b) gamma^2 N_d b^2 w): diagonal phonon channels for
                        lifetimes.Lifetimes and phonon_scattering.thermal_conductivity (tutorial 63)
  all_channels          the recipe tau_mag(k) = impurities + Gilbert + magnon-phonon + four-magnon (+ electrons)

PARTNER IN EQUILIBRIUM
----------------------
interspecies.Interspecies linearizes the coupled two-species Boltzmann equation, d(delta n)/dt = - C phi with the
deviation phi of the occupation, delta n = w phi, w = f0 (1 + s f0) = -T df0/dE, and C = sum_p P_p e_p e_p^T over all
processes (symmetric, positive semidefinite).  With the partner species held in equilibrium (phi = 0 on its modes)
the scattered species obeys d phi/dt = -(1/w) C_AA phi, the block of its own modes.  In the variables of
engines.lifetimes (psi with g = (-df0/dE) psi, the same up to the constant T) the channel operator is
        C^ch = diag(1/w) C_AA          (restricted to the states of the Lifetimes),
symmetric with the thermal measure s = m (-df0/dE) = m w / T (give Lifetimes the temperature: inelastic = True),
and its single-mode rates are the native golden-rule rates Interspecies.rates(T) (other modes in equilibrium; equal to
C_ii / w_i up to the energy mismatch within the delta width, see interspecies).  The single-mode route
interspecies.carrier_rate_at gives the same absorption part; for number-conserving carriers its emission part puts the
emitting carrier on shell, f(E_k - w), where the grid uses the grid energy of that carrier: the two agree up to the
delta width (a few per cent at sigma ~ T/2; Bogoliubov carriers use the grid convention in both).  Processes whose partner mode of the
same species is not among the states (outside the energy window) enter the diagonal and drop out of the off-diagonal
part: those modes are pinned at equilibrium, which is harmless when the window holds the thermal modes (Ziman,
"Electrons and Phonons" (1960), Ch. 7; Allen, PRB 17, 3725 (1978) for the linearized operator).

The states (lifetimes.grid_states of the scattered species) and the Bands of the Interspecies object must be on the
same k grid (same N, and the same shift; a boson species has shift 0).  Every state is matched to its Bands mode by its
momentum and by the largest overlap of its amplitudes (u, and the hole amplitude w of Bogoliubov modes), with equal
energy: for a Neel antiferromagnet in the reduced (a, b^dag) basis the beta magnon of the grid column L < 0 at k is
the Bands mode at -k (interspecies.bogoliubov_modes).  Degenerate bands must be resolved in the same way in both
(the Bands `resolve` charge); the Neel alpha/beta pair is told apart by the amplitudes.

FOUR-MAGNON SCATTERING (ferromagnet, Born approximation)
-------------------------------------------------------
H_4 = (1/N) sum_{1+2=3+4} V(1,2;3,4) a^dag_1 a^dag_2 a_3 a_4 (Dyson vertex, magnon_interactions).  A process
{1, 2} -> {3, 4} has the golden-rule rate 2 pi |4V/N|^2 delta(E_1 + E_2 - E_3 - E_4); linearized,
        C_4m = sum_processes P e e^T,   e = (+1, +1, -1, -1) at (1, 2, 3, 4),   P = Gamma n1 n2 (1 + n3)(1 + n4),
which conserves the magnon number, the crystal momentum (normal processes) and, on shell, the energy, and whose
diagonal gives the native rate 1/tau_1 = (16 pi / N^2) sum |V|^2 delta [n_q (1 + n_k' + n_q') - n_k' n_q'] of
FerromagnetQuartic.relaxation_rate.  On the grid states (all four modes among them, k_4 = k_1 + k_2 - k_3 on the
grid) the energy delta is a Gaussian of width sigma and P takes the geometric mean of the forward and backward
equilibrium fluxes, sqrt(n1 n2 (1 + n3)(1 + n4) n3 n4 (1 + n1)(1 + n2)): equal to both on shell, and it keeps C
exactly symmetric off shell.  FourMagnonChannel.rates are the native rates (linear triangle method on patches, exact
in the delta function); operator='callaway' replaces the microscopic operator by its Callaway projection
diag(gamma)(1 - P_k) with the same rates (lifetimes.NormalProcesses; J. Callaway, Phys. Rev. 113, 1046 (1959)).
Because the channel conserves momentum, the full solution with momentum-relaxing channels (impurities, Gilbert
damping) is not limited by it: Matthiessen's rule fails strongly, as in the Callaway model (tutorial 47).

FOUR-MAGNON SCATTERING (collinear antiferromagnet, Bogoliubov magnons)
---------------------------------------------------------------------
FourMagnonChannel also takes a magnon_interactions.AntiferromagnetQuartic (Neel honeycomb AFM with J1, Kane-Mele D2
and K_z; square-lattice AFM; any collinear up/down order), on lifetimes.grid_states of afm.quadratic_model() (the
reduced (a, b^dag) basis: alpha magnons S^z = -1, beta magnons S^z = +1).  Rates: the native Born rates
AntiferromagnetQuartic.relaxation_rate (2-2, 1-3 and 3-1 processes, linear triangle method).  Operator: the
linearized process matrix AntiferromagnetQuartic.process_matrix on the grid states, C = sum_p P e e^T with e = +1
(incoming) / -1 (outgoing): the 2-2 processes (alpha alpha -> alpha alpha, alpha beta -> alpha beta, beta beta ->
beta beta) conserve the alpha and beta numbers separately and the crystal momentum; 1-3 / 3-1 (alpha <-> alpha alpha
beta, ...) conserve the momentum and S^z only.  operator='callaway' again keeps the rates and projects out the momentum.

Units: hbar = k_B = 1, energies in the model unit, lengths in the lattice unit, rates in energy units.
"""
import numpy as np

from .. import parallel
from . import interspecies as IS
from .lifetimes import Channel, GilbertDamping, NormalProcesses, minus_df0
from .magnon_interactions import AntiferromagnetQuartic, FerromagnetQuartic, Patch, bose


# ====================================================================== states <-> Bands modes
def match_modes(states, bands, tol=1e-7):
    """Flat Bands mode index (ik * nb + n) of every state (lifetimes.States from grid_states of the same model on
    the same grid): momentum on the Bands grid, then the band of equal energy with the largest amplitude overlap."""
    lat = bands.lattice
    Bm = np.array([lat.b1, lat.b2], float)
    c = np.linalg.solve(Bm.T, np.asarray(states.k, float).T).T * [bands.N1, bands.N2] - bands.shift
    i = np.round(c)
    if np.max(np.abs(c - i), initial=0.0) > 1e-6:
        raise ValueError("match_modes: the states are not on the k grid of the Bands (same N and shift needed)")
    p = (i[:, 0].astype(int) % bands.N1) * bands.N2 + (i[:, 1].astype(int) % bands.N2)
    if bands.bogoliubov:
        U, Wh = bands.u[p], bands.w[p]                                        # (P, d, nb)
        hole = np.zeros_like(states.u) if states.hole is None else states.hole
        ov = np.abs(np.einsum("pd,pdn->pn", np.conj(states.u), U)) ** 2 \
            + np.abs(np.einsum("pd,pdn->pn", np.conj(hole), Wh)) ** 2
    else:
        U = bands.amp[p]
        if U.shape[1] != states.u.shape[1]:
            raise ValueError("match_modes: states and Bands of different models")
        ov = np.abs(np.einsum("pd,pdn->pn", np.conj(states.u), U)) ** 2
    E = bands.E[p]
    same = np.abs(E - states.E[:, None]) <= tol * np.maximum(1.0, np.abs(states.E[:, None]))
    same &= bands.valid[p]
    if not np.all(np.any(same, axis=1)):
        raise ValueError("match_modes: a state has no mode of equal energy in the Bands (different model?)")
    n = np.argmax(np.where(same, ov, -1.0), axis=1)
    return p * bands.nb + n


# ====================================================================== interspecies collisions as a channel
class InterspeciesChannel(Channel):
    """One species of an interspecies.Interspecies collision object as a channel, the other species in equilibrium
    (module text).
        coll  : interspecies.Interspecies (carrier A, boson B, vertex, delta width)
        T     : temperature (the operator is thermal; Lifetimes(..., T=T) with the same T)
        side  : 'carrier' (the states are modes of A) or 'boson' (modes of B)
    rates(states) = the native golden-rule rates coll.rates(T) of the matched modes; operator(states) =
    diag(1/w) C_side,side restricted to the states."""
    inelastic = True
    symmetric = False

    def __init__(self, coll, T, side="carrier", name=None):
        if side not in ("carrier", "boson"):
            raise ValueError("side must be 'carrier' or 'boson'")
        self.coll, self.T, self.side = coll, float(T), side
        self.name = name or f"{coll.A.name}-{coll.B.name} ({side})"
        self._rates = self._C = None
        self._cache = {}

    def at(self, T):
        """The same channel at another temperature (the processes are reused)."""
        return InterspeciesChannel(self.coll, T, self.side, self.name)

    @property
    def bands(self):
        return self.coll.A if self.side == "carrier" else self.coll.B

    def modes(self, states):
        """Flat mode index of every state in the Bands of its side (cached per States object)."""
        key = id(states)
        if key not in self._cache or self._cache[key][0] is not states:
            idx = match_modes(states, self.bands)
            if self.side == "carrier" and self.coll.window is not None:
                if not np.all(self.coll.in_window.ravel()[idx]):
                    raise ValueError("InterspeciesChannel: states outside the energy window of the Interspecies "
                                     "object (its rates would be zero): widen the window")
            self._cache = {key: (states, idx)}
        return self._cache[key][1]

    def native_rates(self):
        """coll.rates(T) of this side, (Nk, nb)."""
        if self._rates is None:
            GA, GB = self.coll.rates(self.T)
            self._rates = GA if self.side == "carrier" else GB
        return self._rates

    def rates(self, states):
        return self.native_rates().ravel()[self.modes(states)]

    def operator(self, states):
        idx = self.modes(states)
        if self._C is None:
            self._C = self.coll.operator(self.T).tocsr()
        off = 0 if self.side == "carrier" else self.coll.nA
        g = off + idx
        C = self._C[g][:, g].toarray()
        w = self.bands.weight(self.T).ravel()[idx]
        return C / w[:, None]


def magnon_phonon_channel(magnons, phonons, dJ, S, bonds, states, T, sigma, shift=0.0, adaptive=None,
                          normal_only=False, window=None, boson_max=None, resolve=None, name="magnon-phonon"):
    """Exchange-striction magnon-phonon scattering (models.vertices.exchange_striction, interspecies) as a magnon
    channel with the phonons in equilibrium.  magnons: collinear magnon model (ferromagnet, or Neel antiferromagnet in
    the reduced or BdG basis); phonons: phonons.build_phonons model of the same lattice; dJ = dJ/dr; bonds (i, j, n1,
    n2); states: lifetimes.grid_states(magnons, N, ..., shift=shift); sigma (adaptive) the width of the golden-rule
    delta.  Returns an InterspeciesChannel (its .coll holds the processes)."""
    from ..models.vertices import exchange_striction
    N = (states.grid[0], states.grid[1])
    A, B = IS.Bands(magnons, N, shift=shift, resolve=resolve), IS.Bands(phonons, N)
    coll = IS.Interspecies(A, B, exchange_striction(magnons, phonons, dJ, S, bonds), sigma, adaptive=adaptive,
                           normal_only=normal_only, window=window, boson_max=boson_max)
    return InterspeciesChannel(coll, T, "carrier", name)


def electron_magnon_channel(electrons, magnons, J_sd, S, states, T, sigma, side="electron", pairs=((0, 1, 0),),
                            shift=0.5, adaptive=None, normal_only=False, window=None, resolve=None, name=None):
    """s-d exchange electron-magnon scattering (models.vertices.sd_exchange, interspecies) as a channel:
        side='electron': electrons scattered by magnons in equilibrium (states: grid_states(electrons, N, ...,
                         shift=shift)); resolve the electron spin (e.g. diag(1/2, -1/2)) when bands are degenerate;
        side='magnon'  : magnons damped by electrons in equilibrium (states: grid_states(magnons, N, ..., shift=0),
                         the boson grid).
    magnons: ferromagnet (metric 1) or BdG antiferromagnet (vertices.nambu_doubled of the reduced model; the states
    then from grid_states of the BdG model)."""
    from ..models.vertices import sd_exchange
    if side not in ("electron", "magnon"):
        raise ValueError("side must be 'electron' or 'magnon'")
    N = (states.grid[0], states.grid[1])
    A, B = IS.Bands(electrons, N, shift=shift, resolve=resolve), IS.Bands(magnons, N)
    coll = IS.Interspecies(A, B, sd_exchange(electrons, magnons, J_sd, S, pairs), sigma, adaptive=adaptive,
                           normal_only=normal_only, window=window)
    return InterspeciesChannel(coll, T, "carrier" if side == "electron" else "boson",
                               name or f"electron-magnon ({side})")


# ====================================================================== four-magnon scattering (ferromagnet)
def ferromagnet_model(fm, name="ferromagnet"):
    """QuadraticModel (one site, metric 1, spin charge -1) of a FerromagnetQuartic: E(k) = S [J(k) - J(0)] + h,
    for lifetimes.grid_states and responses on the same magnons."""
    from ..models.lattice import Lattice
    from ..models.quadratic import build_quadratic
    if fm.d != 2:
        raise NotImplementedError("ferromagnet_model: two dimensions")
    a = fm.a
    lat = Lattice(a[0], a[1], np.zeros((1, 2)))
    hop = []
    for dlt, J in zip(fm.delta, fm.Jb):
        n = np.linalg.solve(a.T, dlt)
        if np.max(np.abs(n - np.round(n))) > 1e-9:
            raise ValueError("ferromagnet_model: bond vectors must be lattice vectors")
        hop.append((0, 0, int(round(n[0])), int(round(n[1])), fm.S * J))
    onsite = fm.h - 2 * fm.S * float(np.sum(fm.Jb))
    return build_quadratic(lat, onsite=[(0, onsite)], hoppings=hop, charges={"spin": [-1]}, statistics="bose",
                           name=name)


def point_group(fm, tol=1e-12):
    """Orthogonal 2x2 operations R (rotations by multiples of 60 and 90 degrees, with and without the mirror y -> -y)
    that leave J(q) of the FerromagnetQuartic invariant, J(R q) = J(q): then eps and the Dyson vertex are invariant
    and so is the four-magnon rate, 1/tau(R k) = 1/tau(k)."""
    q = np.random.default_rng(12345).uniform(-4.0, 4.0, (24, 2))
    J0 = fm.Jq(q)
    ops = []
    for n in (4, 6):
        for j in range(n):
            c, s = np.cos(2 * np.pi * j / n), np.sin(2 * np.pi * j / n)
            for M in (np.eye(2), np.diag([1.0, -1.0])):
                R = np.array([[c, -s], [s, c]]) @ M
                if np.allclose(fm.Jq(q @ R.T), J0, rtol=0.0, atol=tol * max(1.0, float(np.max(np.abs(J0))))) and \
                        not any(np.allclose(R, R0) for R0 in ops):
                    ops.append(R)
    return ops


def default_patches(fm, k, T, cut=20.0, n_q=32, n_kp=96):
    """Integration patches of FerromagnetQuartic.relaxation_rate for the mode k: q over the thermal magnons
    (eps_q - h < cut T, |q| < sqrt(cut T / D)), k' over the disc that holds the energy surface eps_k' + eps_q' =
    eps_k + eps_q (|k'| <= sqrt(|k|^2 + q_max^2) for eps = h + D k^2) plus a margin; either becomes the whole
    Brillouin zone (periodic integrand) when larger."""
    D = fm.stiffness()
    qmax = np.sqrt(cut * T / D)
    kmax = np.sqrt(float(np.dot(k, k)) + qmax ** 2) + 0.5 * np.sqrt(T / D)
    b = fm.b
    lim = 0.5 * min(np.linalg.norm(b[0]), np.linalg.norm(b[1]))

    def patch(half, n):
        if half >= lim:
            return Patch(-0.5 * (b[0] + b[1]), b[0].copy(), b[1].copy(), n)
        return Patch.square((0.0, 0.0), half, n)
    return patch(qmax, n_q), patch(kmax, n_kp)


class FourMagnonChannel(Channel):
    """Four-magnon (Born) scattering of a two-dimensional one-site ferromagnet or collinear antiferromagnet
    (module text).
        fm       : magnon_interactions.FerromagnetQuartic (states: lifetimes.grid_states(ferromagnet_model(fm), ..)) or
                   AntiferromagnetQuartic (the states: grid_states(fm.quadratic_model(), N, ..., shift=0.5))
        T        : temperature
        operator : 'full' (microscopic linearized operator on the grid states, delta width sigma) or 'callaway'
                   (diag(gamma)(1 - P_k), lifetimes.NormalProcesses with the native rates)
        sigma    : Gaussian width of the four-magnon energy delta on the grid (default: the states' sigma)
        adaptive : None (fixed sigma) or the factor a of an adaptive width per process (sigma its floor),
                   sigma_p = a sqrt( (1/6) sum_{i<j} sum_c ((v_i - v_j) . b_c / N_c)^2 ): the grid step across the
                   energy shell, symmetric in the four modes (C stays symmetric); after Yates, Wang, Vanderbilt and
                   Souza, PRB 75, 195121 (2007) and the adaptive three-phonon widths of Li, Carrete, Katcho and
                   Mingo, Comput. Phys. Commun. 185, 1747 (2014)
        patches  : callable (k, T) -> (q_patch, kp_patch) for the native rates (default_patches)
        scale    : multiplies the vertex squared (rates and operator), for sweeps
        symmetry : compute the native rate once per orbit of the point group of J(q) (point_group)
    rates(states) are FerromagnetQuartic.relaxation_rate of every state at its crystal momentum in the first zone
    (cached; representatives() gives the momenta at which they are evaluated)."""
    inelastic = True
    symmetric = False

    def __init__(self, fm, T, operator="full", sigma=None, cutoff=5.0, patches=None, scale=1.0, chunk=200,
                 symmetry=True, adaptive=None, name="four-magnon", processes=("2-2", "1-3", "3-1"), workers=None,
                 rate_options=None):
        """Antiferromagnets (fm an AntiferromagnetQuartic): processes the Born processes kept in rates and operator,
        workers the processes (qinetic.parallel; None: QKT_WORKERS or the Slurm allocation) for the native rates
        and the operator rows, rate_options extra arguments of AntiferromagnetQuartic.relaxation_rate (n_q, n_kp,
        q_patch, kp_patch, ...); patches(k, T) may return (q_patch, kp_patch) as for the ferromagnet."""
        if not isinstance(fm, (FerromagnetQuartic, AntiferromagnetQuartic)):
            raise TypeError("FourMagnonChannel: a magnon_interactions.FerromagnetQuartic or AntiferromagnetQuartic")
        if operator not in ("full", "callaway"):
            raise ValueError("operator must be 'full' or 'callaway'")
        self.fm, self.T, self.kind, self.sigma, self.cutoff = fm, float(T), operator, sigma, float(cutoff)
        self.afm = isinstance(fm, AntiferromagnetQuartic)
        self.symmetry, self.adaptive = bool(symmetry), adaptive
        if self.afm:
            self.patches = patches
        else:
            self.patches = patches or (lambda k, T: default_patches(fm, k, T))
        self.scale, self.chunk, self.name = float(scale), int(chunk), name
        self.processes, self.workers = tuple(processes), workers
        self.rate_options = dict(rate_options or {})
        self._cache = {}

    def _check(self, states):
        if self.afm:
            if not states.bogoliubov or states.amp != 1.0 or states.u.shape[1] != self.fm.n:
                raise ValueError("FourMagnonChannel: Bogoliubov states of AntiferromagnetQuartic.quadratic_model() "
                                 "(reduced basis)")
            E = self.fm.energies(states.k)[np.arange(states.P), states.band]
            if np.max(np.abs(E - states.E)) > 1e-8 * max(1.0, float(np.max(np.abs(E)))):
                raise ValueError("FourMagnonChannel: the states' energies differ from the AntiferromagnetQuartic bands")
            return
        if states.bogoliubov or states.u.shape[1] != 1:
            raise ValueError("FourMagnonChannel: states of the one-site ferromagnet (ferromagnet_model)")
        E = self.fm.eps(states.k)
        if np.max(np.abs(E - states.E)) > 1e-8 * max(1.0, float(np.max(np.abs(E)))):
            raise ValueError("FourMagnonChannel: the states' energies differ from eps_k of the FerromagnetQuartic")

    def _store(self, states):
        key = id(states)
        if key not in self._cache or self._cache[key][0] is not states:
            self._check(states)
            self._cache = {key: [states, None, None]}
        return self._cache[key]

    def representatives(self, states):
        """(k_rep (R, 2), inverse (P,)): the crystal momenta of the states folded into the first zone
        (states.momentum()) and, with symmetry=True, reduced to one representative per orbit of the point group of
        J(q) (point_group): states.k folded = R_g k_rep[inverse]."""
        k = states.momentum()
        if not self.symmetry:
            return k, np.arange(states.P)
        ops = self.fm.point_group() if self.afm else point_group(self.fm)
        orb = np.stack([k @ R.T for R in ops], axis=1)                            # (P, G, 2)
        key = np.round(orb, 9)
        if self.afm:                                  # orbits per band: the band index rides along as a third key
            bd = np.broadcast_to(states.band[:, None, None].astype(float), key.shape[:2] + (1,))
            key = np.concatenate([bd, key], axis=-1)
            g = np.zeros(states.P, int)
            for j in range(1, len(ops)):
                a, b = key[np.arange(states.P), g], key[:, j]
                better = (b[:, 1] > a[:, 1]) | ((b[:, 1] == a[:, 1]) & (b[:, 2] > a[:, 2]))
                g = np.where(better, j, g)
            rep = key[np.arange(states.P), g]
            _, first, inverse = np.unique(rep, axis=0, return_index=True, return_inverse=True)
            return (orb[first, g[first]], states.band[first]), inverse.ravel()
        g = np.zeros(states.P, int)                       # lexicographic maximum (k_x, then k_y) of every orbit
        for j in range(1, len(ops)):
            a, b = key[np.arange(states.P), g], key[:, j]
            better = (b[:, 0] > a[:, 0]) | ((b[:, 0] == a[:, 0]) & (b[:, 1] > a[:, 1]))
            g = np.where(better, j, g)
        rep = key[np.arange(states.P), g]
        _, first, inverse = np.unique(rep, axis=0, return_index=True, return_inverse=True)
        return orb[first, g[first]], inverse.ravel()

    def native_rates(self, states):
        """FerromagnetQuartic.relaxation_rate(k, T, *patches(k, T)) of every state (unscaled), at its crystal
        momentum folded into the first zone (the patches are centred at Gamma); with symmetry=True once per orbit of
        the point group (exact up to the quadrature of the patches)."""
        c = self._store(states)
        if c[1] is None:
            reps, inv = self.representatives(states)
            if self.afm:
                # AntiferromagnetQuartic.relaxation_rate of (band, k) per orbit (point group of bands and vertex)
                ks, bands = reps if self.symmetry else (reps, states.band)
                kw = dict(self.rate_options, processes=self.processes)
                if self.patches is not None:
                    vals = np.array(parallel.pmap(
                        lambda kb: self.fm.relaxation_rate(kb[0], kb[1], self.T, *self.patches(kb[0], self.T), **kw),
                        list(zip(ks, bands)), workers=self.workers))
                else:
                    vals = self.fm.rates(ks, bands, self.T, workers=self.workers, **kw)
            else:
                vals = np.array(parallel.pmap(lambda k: self.fm.relaxation_rate(k, self.T, *self.patches(k, self.T)),
                                              list(reps), workers=self.workers))
            c[1] = vals[inv]
        return c[1]

    def rates(self, states):
        return self.scale * self.native_rates(states)

    def process_matrix(self, states):
        """C_4m (the symmetric, positive semidefinite operator sum_p P e e^T of the module text, unscaled) on the
        grid states; the channel operator is diag(1/w) C_4m."""
        c = self._store(states)
        if c[2] is None:
            c[2] = self._build(states)
        return c[2]

    def _build(self, st):
        if st.grid is None:
            raise ValueError("FourMagnonChannel: grid states (lifetimes.grid_states) for the operator")
        if self.afm:
            return self.fm.process_matrix(st, self.T, float(self.sigma or st.sigma), self.cutoff, self.adaptive,
                                          self.processes, workers=self.workers)
        N1, N2, ik, _ = st.grid
        P = st.P
        look = np.full(N1 * N2, -1)
        look[ik] = np.arange(P)
        i1, i2 = ik // N2, ik % N2
        sig = float(self.sigma or st.sigma)
        n = bose(st.E, self.T)
        K = np.zeros((P, P))
        Ntot = float(N1 * N2)
        pre = 16 * np.pi / Ntot ** 2
        k = st.k
        if self.adaptive is not None:
            if st.recip is None:
                raise ValueError("FourMagnonChannel: adaptive widths need the reciprocal vectors of grid states")
            b1, b2 = st.recip
            pv = np.c_[st.v @ np.asarray(b1) / N1, st.v @ np.asarray(b2) / N2]  # v . b_c / N_c of every state
            pv2 = np.sum(pv ** 2, axis=1)
        for s0 in range(0, P, self.chunk):
            L = np.arange(s0, min(s0 + self.chunk, P))
            for l in L:
                # partners 2 (rows) and 3 (columns) among the states; 4 = l + 2 - 3 on the grid
                j1 = (i1[l] + i1[:, None] - i1[None, :]) % N1
                j2 = (i2[l] + i2[:, None] - i2[None, :]) % N2
                f = look[j1 * N2 + j2]                                           # (P, P) index of mode 4
                ok = f >= 0
                fi = np.where(ok, f, 0)
                dE = st.E[l] + st.E[:, None] - st.E[None, :] - st.E[fi]
                if self.adaptive is None:
                    sg = sig
                else:
                    # sum_{i<j} |x_i - x_j|^2 = 4 sum |x_i|^2 - |sum x_i|^2 over the four modes
                    tot = pv[l] + pv[:, None, :] + pv[None, :, :] + pv[fi]
                    D2 = 4 * (pv2[l] + pv2[:, None] + pv2[None, :] + pv2[fi]) - np.sum(tot ** 2, axis=-1)
                    sg = np.maximum(self.adaptive * np.sqrt(np.maximum(D2, 0.0) / 6.0), sig)
                ok &= np.abs(dE) < self.cutoff * sg
                a2, a3 = np.nonzero(ok)
                if len(a2) == 0:
                    continue
                a4 = fi[a2, a3]
                s = sg if np.ndim(sg) == 0 else sg[a2, a3]
                V = self.fm.vertex(k[l][None], k[a2], k[a3], k[a4])
                dl = np.exp(-0.5 * (dE[a2, a3] / s) ** 2) / (np.sqrt(2 * np.pi) * s)
                fw = n[l] * n[a2] * (1 + n[a3]) * (1 + n[a4])
                bw = n[a3] * n[a4] * (1 + n[l]) * (1 + n[a2])
                Kp = pre * V ** 2 * dl * np.sqrt(fw * bw)
                # row l of C = sum_p P e_l e: +K (diag), +K (mode 2), -K (mode 3), -K (mode 4)
                K[l, l] += Kp.sum()
                K[l] += np.bincount(a2, Kp, P) - np.bincount(a3, Kp, P) - np.bincount(a4, Kp, P)
        return 0.5 * (K + K.T)                                                   # exact up to round-off

    def grid_rates(self, states):
        """Diagonal of the grid operator, C_ll / w_l: the four-magnon rate of the grid quadrature (scaled)."""
        w = states.weights(self.T) * self.T
        return self.scale * np.diag(self.process_matrix(states)) / w

    def operator(self, states):
        if self.kind == "callaway":
            gam = self.rates(states)
            return NormalProcesses(lambda E: gam, self.T).operator(states)
        w = states.weights(self.T) * self.T                                        # n (1 + n)
        return self.scale * self.process_matrix(states) / w[:, None]


# ====================================================================== the recipe
def all_channels(model, states, T, impurities=None, alpha=None, phonons=None, four_magnon=None, electrons=None):
    """Channels of the magnon lifetime tau_mag(k) on grid states of `model` (a collinear magnon model), as a dict for
    lifetimes.Lifetimes(states, all_channels(...), T=T); every argument None leaves the mechanism out:
        impurities  : dict(density=, V0=[, V1=, orbitals=]) site impurities (impurity.site_impurities, one channel
                      per sublattice), or a list / dict of ready channels
        alpha       : Gilbert damping (a number or one value per component; lifetimes.GilbertDamping)
        phonons     : dict(model=, dJ=, S=, bonds=, sigma=[, shift=, adaptive=, normal_only=, window=, boson_max=])
                      exchange-striction magnon-phonon (magnon_phonon_channel)
        four_magnon : a FerromagnetQuartic (one-site ferromagnet) or AntiferromagnetQuartic (collinear AFM; the states
                      from grid_states(afm.quadratic_model(), ...)), or dict(fm=[, operator=, sigma=, patches=, scale=,
                      processes=, workers=, rate_options=]) (FourMagnonChannel)
        electrons   : dict(model=, J_sd=, S=, sigma=[, pairs=, adaptive=, normal_only=, window=]) magnon damping by
                      the s-d exchange with conduction electrons (electron_magnon_channel, side 'magnon'; BdG or
                      metric-1 magnons on the unshifted grid)
    Example (tau_n(k) of the Matthiessen sum and of the full Boltzmann equation into the responses):
        st = lifetimes.grid_states(model, N, (0, Emax), sigma)
        life = lifetimes.Lifetimes(st, all_channels(model, st, T, impurities=dict(density=0.01, V0=1.0), alpha=1e-3,
                                                    phonons=dict(model=ph, dJ=0.5, S=1.0, bonds=bonds, sigma=0.05)),
                                   T=T)
        responses.linear(QKTGrid(model, N), T, "heat", "gradient", tau=life)"""
    from . import impurity as IM
    out = {}
    if impurities is not None:
        if isinstance(impurities, dict) and "density" in impurities:
            kw = dict(impurities)
            chs = IM.site_impurities(model, kw.pop("density"), kw.pop("V0"), **kw)
            for i, ch in enumerate(chs):
                out[f"impurities {i}" if len(chs) > 1 else "impurities"] = ch
        else:
            out.update(impurities if isinstance(impurities, dict) else {c.name: c for c in impurities})
    if alpha is not None:
        out["gilbert"] = GilbertDamping(alpha)
    if phonons is not None:
        kw = dict(phonons)
        ph = kw.pop("model")
        out["magnon-phonon"] = magnon_phonon_channel(model, ph, kw.pop("dJ"), kw.pop("S"), kw.pop("bonds"), states,
                                                     T, kw.pop("sigma"), **kw)
    if four_magnon is not None:
        kw = ({"fm": four_magnon} if isinstance(four_magnon, (FerromagnetQuartic, AntiferromagnetQuartic))
              else dict(four_magnon))
        out["four-magnon"] = FourMagnonChannel(kw.pop("fm"), T, **kw)
    if electrons is not None:
        kw = dict(electrons)
        el = kw.pop("model")
        out["electron-magnon"] = electron_magnon_channel(el, model, kw.pop("J_sd"), kw.pop("S"), states, T,
                                                         kw.pop("sigma"), side="magnon", **kw)
    return out


def drift_conductivity(states, resistive, T, observable="heat"):
    """Drift (strong normal-scattering) limit of the Boltzmann tensor with a momentum-conserving channel and the
    momentum-relaxing part R (rates (P,) or an operator (P, P), e.g. the sum of the other channels' operators):
    psi = lambda . k, the projection of C psi = X v on the momentum modes,
        L_ab = <Q v_a, k_c> [<k, R k>^-1]_cd <k_d, X v_b>,      <a, b> = sum_l m_l (-df0/dE)_l a_l b_l
    (Callaway 1959; the limit of every momentum-conserving operator, microscopic or Callaway)."""
    Q, X = states.charges(observable, T)
    s = states.m * minus_df0(states.stats, states.E, T)
    kk = states.momentum()
    R = np.asarray(resistive, float)
    Rk = R[:, None] * kk if R.ndim == 1 else R @ kk
    G = kk.T @ (s[:, None] * Rk)
    A = (s * Q)[:, None, None] * states.v[:, :, None] * kk[:, None, :]             # (P, a, c)
    Bx = (s * X)[:, None, None] * kk[:, :, None] * states.v[:, None, :]            # (P, d, b)
    return np.einsum("ac,cd,db->ab", A.sum(0), np.linalg.inv(G), Bx.sum(0))
