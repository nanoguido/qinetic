"""
Elastic impurity scattering in bulk Boltzmann transport, for fermions and number-conserving bosons with the same
engine: Born rates with Bloch form factors, transport times from the linearized Boltzmann equation, and the
extrinsic (disorder-induced) anomalous Hall response: side jump, anomalous distribution and skew scattering.

DISORDER
--------
V(r) = sum_s sum_{i in s} V_i U_s delta(r - R_i): impurities of kind (channel) s at random positions R_i, with
concentration n_s (per unit area), strengths of moments <V_i^2> = V0^2, <V_i^3> = V1^3, and an orbital profile U_s
(d x d, in the basis of the model: U = 1 for the delta impurity of a continuum Dirac model, U = |o><o| for an
impurity on orbital o of a lattice; for a cluster of sites spanning several cells, Gamma below is taken on its sites,
u~_l(c) = e^{ik.R_c} u_l(o_c), see ImpurityChannel).  Gaussian white noise <V(r) V(r')> = gamma delta(r - r') is
the case n V0^2 = gamma, n V1^3 = 0.  Matrix elements between Bloch states l = (k, n), l' (periodic gauge):
        Gamma^s_{ll'} = u_l^dag U_s u_l'.
Lattice impurities (site_impurities, white_noise) convert per-cell numbers: n = n_cell / A_c, V = V_cell A_c.

RATES (Fermi golden rule with the T matrix, disorder averaged, non-crossing; Sinitsyn et al. 2007 below)
-----
omega_{ll'} is the rate from l' into l (energy delta function delta(E_l - E_l')):
  * Born (symmetric):  omega^(2)_{ll'} = 2 pi sum_s n_s V0_s^2 |Gamma^s_{ll'}|^2 delta.
  * third order (non-Gaussian, antisymmetric):
        omega^(3a)_{ll'} = (2 pi)^2 sum_s n_s V1_s^3 delta(E_l - E_l') sum_l'' delta(E - E_l'') Im[G_{l'l} G_{ll''} G_{l''l'}]
    (Sinitsyn, J. Phys.: Condens. Matter 20, 023201 (2008), Eq. (39); Sinitsyn et al., PRB 75, 045315 (2007), Eq. (18)).
  * fourth order, Gaussian (antisymmetric, "intrinsic skew scattering"), sum over two channels s (impurity i) and t
    (impurity j), both from |T|^2 at order (n V0^2)^2 in the non-crossing approximation (PRB 75, 045315, Fig. 9):
      (a, b) T^(1)* x T^(3) with the pair j on two adjacent vertices, its on-shell part (Im of the self energy,
             -i pi u^dag U_t D U_t u with D = sum_l'' delta(E - E_l'') u_l'' u_l''^dag) next to a virtual INTERBAND
             state at k' (or k) with the reduced resolvent R_n(k) = sum_{m != n} u_m u_m^dag / (E_n - E_m(k)):
             + (2 pi)^2 n_s V0_s^2 n_t V0_t^2 delta Im{ G^s_{l'l} [u_l^dag U_s R_l' U_t D U_t u_l' + u_l^dag U_t D U_t R_l U_s u_l'] }
      (c)    |T^(2)|^2 ladder, cross term of the on-shell intermediate state l'' (delta) and the interband virtual
             states at the same k'' (principal value):
             - (2 pi)^2 n_s V0_s^2 n_t V0_t^2 delta Im sum_l'' delta(E - E_l'') conj(G^s_{l l''} G^t_{l'' l'}) (u_l^dag U_s R_l'' U_t u_l')
    For the massive Dirac model (a + b) gives 2/3 and (c) 1/3 of omega^(4a) = 3 pi Delta k^2 (n V0^2)^2 sin(phi - phi')
    delta / 4 E^3 (PRB 75, 045315, Eq. (71)).  The real part of the self energy renormalizes the bands and is left
    out; the crossed diagrams (Ado et al., EPL 111, 37004 (2015)) are not included (as in Sinitsyn et al.).
    The rates are antisymmetrized explicitly (their symmetric parts at these orders only correct 1/tau).

COORDINATE SHIFT AND SIDE JUMP (Sinitsyn et al., PRB 73, 075318 (2006); PRB 75, 045315, Eqs. (9)-(13))
------------------------------
    delta r_{l'l} = A_l' - A_l - (d_k' + d_k) arg Gamma_{l'l},    A = <u| i d_k u>,
evaluated in the gauge-covariant form (w_l = Q_n d_k u_l, the interband part of the eigenvector derivative)
    delta r_{l'l} = - Im[ (w_l'^dag U u_l + u_l'^dag U w_l) / Gamma_{l'l} ]  +  (r_l' - r_l),
where r_l = sum_o |u_l(o)|^2 r_o is the intracell position of the state (the position-including gauge of the package;
zero for a continuum model).  Side-jump velocity  v^sj_l = sum_l' omega_{l'l} delta r_{l'l}.

BOLTZMANN EQUATION (per channel of force F: F = q E, or F = -grad T with the charge X_l = E_l/T)
------------------
g_l = (-df0/dE) psi_l;  C psi = X v.F with (C psi)_l = sum_l' omega^(2)_{ll'} (psi_l - psi_l') (measure included).
    normal:       C psi_b      = X v_b                      J^drude = sum Q v psi
    side jump:                                               J^sj    = sum Q v^sj psi
    anomalous distribution (energy gained in the jump, F.delta r):
                  C psi^adist_b = - X v^sj_b                J^adist = sum Q v psi^adist
    skew (to first order in omega^a):
                  C psi^sk_b   = sum_l' omega^a_{ll'} (psi_l' + psi_l)     J^sk = sum Q v psi^sk
with sum = sum_l m_l (-df0/dE)_l Q_l, Q the transported charge (q, or E for the heat current).  All tensors L_ab with
J_a = L_ab F_b; the Hall coefficient is (L_xy - L_yx)/2.  The extrinsic parts are Fermi-surface (on-shell) terms;
the intrinsic (Berry curvature) part comes from fermi_sea_hall (continuum fermions) or the package's band formulas
(responses.linear, kinetic.linear_MM for magnons).  Elastic scattering conserves energy, so for bosons and fermions
alike every coefficient is the energy integral of the zero-temperature kernel s(E) of a shell:
    sigma(T, mu) = q^2 int dE (-df0/dE) s(E),     kappa(T) = (1/T) int dE E^2 (-df0/dE) s(E)       (thermal_average).

MASSIVE DIRAC CLOSED FORMS (H = v k.sigma + Delta sigma_z, U = 1, E_F > Delta, hbar = 1, e^2 -> q^2)
--------------------------
1/tau^tr = n V0^2 (v^2 k^2 + 4 Delta^2) / (4 v^2 E),  sigma_xy^int = -q^2 Delta / (4 pi E),
sigma^sj = sigma^adist = -q^2 Delta v^2k^2 / (2 pi E (v^2k^2 + 4 Delta^2)),
sigma^sk = -(3 q^2 / 4 pi) Delta (vk)^4 / (E (v^2k^2 + 4 Delta^2)^2) - (q^2 / 2 pi) (V1^3 / n V0^4) Delta (vk)^4 / (v^2k^2 + 4 Delta^2)^2
(Sinitsyn et al., PRB 75, 045315 (2007), Eqs. (54), (58), (68), (72); total Eq. (2)).  dirac_closed_forms() codes them.

BOGOLIUBOV MAGNONS (para-unitary T matrix)
------------------------------------------
For H = sum Psi^dag (H0 + V U) Psi with metric eta (reduced collinear basis; BdG basis with the factor 1/2 on both)
the one-magnon problem is the eigenproblem of K = eta (H0 + V U).  With the para-unitary columns t_n of K0
(t_n^dag eta t_n = s_n = +-1), completeness sum_n s_n t_n t_n^dag eta = 1 gives the free resolvent
        (E - K0)^-1 eta = sum_n s_n t_n t_n^dag / (E - L_n),
so the T matrix between physical magnons (particle columns, s = +1) is t_l^dag [V U + V U g V U + ...] t_l' with
g = sum over ALL columns (particles and holes) weighted by s_n: the number-conserving formulas above hold with
    u_l = t_l,   w_l = sum_{m != n} s_m t_m (t_m^dag d_k H t_n)/(L_n - L_m),   R_l = sum_{m != n} s_m t_m t_m^dag/(L_n - L_m),
    r_l = sum_o eta_o |t_l(o)|^2 r_o,   A_l = i t_l^dag eta d_k t_l (the wave-packet Berry connection),
and on-shell states only among the particle columns (a hole column has L < 0 and is a virtual state, E + |L| in the
denominator).  The coordinate shift keeps its gauge-invariant form because d_k t_l = -i A_l t_l + w_l (eta
projector).  In the reduced basis Psi_k = (a_k, b^dag_-k) the alpha magnons (S^z = -1) are the particle columns of
K(k); the beta magnons (S^z = +1) are the particle columns of the same problem written in Phi_p = (a^dag_-p, b_p):
H'(p) = H(-p)^T, metric -eta, profile U^T, amplitude phi(p) = t(-p)^*.  A perturbation Psi^dag U Psi conserves S^z,
so the two sectors never mix and the responses add (sector_states, BogoliubovImpurityTransport).  In the BdG basis
the alpha and beta magnons are the L > 0 columns of one sector (equivalent, tests/test_impurity.py).  A ferromagnet
written in BdG form has hole columns that U never connects to the particles: the number-conserving result exactly.
The force of -grad T on the anomalous distribution is the same as for fermions (the local equilibrium at the jumped
position, f0(E, T(r + delta r))), so the extrinsic heat and spin Nernst parts follow with Q = E or the spin q.
Reference (Berry connection of bosonic wave packets): R. Matsumoto and S. Murakami, PRL 106, 197202 (2011);
R. Matsumoto, R. Shindou and S. Murakami, PRB 89, 054420 (2014).

SECOND ORDER IN THE TEMPERATURE GRADIENT (ImpurityTransport.second_order)
---------------------------------------------------------------------------
Uniform -grad T = F, relaxation to the local equilibrium f0(T(r)).  Elastic channels act on one energy shell and
commute with any function of E, so every distribution factorizes into a T derivative of f0 times a shell quantity:
    g1 = d_T f0  Lambda.F,      C Lambda = v - v^sj + A Lambda               (first order, as tensors())
    C g2 = d_T^2 f0 (v.F)(Lambda.F)                     drift of g1 (v.grad_r g1 = (v.grad T) d_T g1)
         - sum_l' S^a_{ll'} F_a d_T^2 f0 (Lambda_l'.F)    the jump l' -> l lands displaced by delta r (side_jump_matrix)
         + A g2                                         skew scattering of g2
    j_c = sum_l m_l Q_l (v + v^sj)_l g2_l.
With C ~ n_i (1/tau), v^sj and S ~ n_i, the Gaussian skew A4 ~ n_i^2 and the non-Gaussian A3 ~ n_i:
  Drude (no insertion) tau^2;  one side-jump / adist insertion, or one Gaussian skew: tau^1;  one V1^3 skew: tau^2;
  two side-jump / Gaussian-skew insertions: tau^0.
Implemented: the Drude term and every term LINEAR in one insertion (the semiclassical second-order theory of
Z. Z. Du, C. M. Wang, S. Li, H.-Z. Lu and X. C. Xie, Nat. Commun. 10, 3047 (2019), here for the thermal drive, which
needs no k derivative).  Caveat: for the electric drive C. Xiao, Z. Z. Du and Q. Niu, PRB 100, 165422 (2019) found
an extra term of the quantum kinetic theory beyond this naive nonlinear Boltzmann equation; its thermal counterpart
is not included, so these terms are a semiclassical estimate.  PT selection rule: PT maps alpha(k) to beta(k) with every extrinsic first-order quantity
(v^sj, delta r, omega^a) reversed (tensors(): beta = alpha^T), so the terms linear in one insertion cancel in the
heat current of a PT-symmetric antiferromagnet and survive in the spin current (they compete with the tau^1 spin
Berry-curvature dipole).  The extrinsic terms that compete with the intrinsic (quantum-metric) tau^0 heat current
are QUADRATIC in the insertions (side jump x side jump, side jump x Gaussian skew, Gaussian skew squared); a
consistent theory of them needs the second order in delta r of the collision integral and the interband coherences
of the disorder-averaged density matrix (R. B. Atencia, D. Xiao and D. Culcer, PRB 108, L201115 (2023), for PT-
symmetric Dirac fermions): see engines.extrinsic_nonlinear (Born quantum kinetic equation; thermal drive with the
coordinate-shift gradient corrections J1, J2; electric drive with Atencia's field-corrected collision integral).

Units: hbar = k_B = 1, coefficients per unit area; the Hall conductance quantum e^2/h is q^2/(2 pi).
"""
import numpy as np
import scipy.linalg as sla

from .lifetimes import (Channel, Lifetimes, States, band_data, collision_operator, grid_states, minus_df0,  # noqa: F401
                        shell, model_shell, drude_tensor, _fd_derivative)

TWO_PI = 2 * np.pi


# ====================================================================== disorder channels
class ImpurityChannel(Channel):
    """Point impurities of one kind: profile U (n, n), concentration n (per area), moments <V^2> = V0^2,
    <V^3> = V1^3 (V1 signed; V1 = V0 for impurities of one fixed strength V0).  Units: V in energy x area.
    By default U acts on the d orbitals of one cell.  An impurity cluster that spans several cells (a bond to the next
    cell, a site with its neighbours) lists its sites: orbitals (n,) the orbital of every cluster site and offsets
    (n, 2) the Cartesian lattice vector of its cell (an orbital may appear several times).  The Bloch amplitude on
    site c is u~_l(c) = e^{i k.R_c} u_l(o_c) (dressed()), so Gamma_{ll'} = u~_l^dag U u~_l'."""

    def __init__(self, U, density, V0, V1=0.0, name="impurities", offsets=None, orbitals=None):
        self.U = np.atleast_2d(np.asarray(U, complex))
        self.density, self.V0, self.V1, self.name = float(density), float(V0), float(V1), name
        self.offsets = None if offsets is None else np.asarray(offsets, float).reshape(-1, 2)
        self.orbitals = None if orbitals is None else np.asarray(orbitals, int).ravel()
        n = self.U.shape[0]
        for arr, what in ((self.offsets, "offsets"), (self.orbitals, "orbitals")):
            if arr is not None and arr.shape[0] != n:
                raise ValueError(f"ImpurityChannel: {what} must list the {n} sites of U")

    @property
    def nV2(self):
        return self.density * self.V0 ** 2

    @property
    def nV3(self):
        return self.density * self.V1 ** 3

    def _index(self, states):
        return np.arange(states.u.shape[1]) if self.orbitals is None else self.orbitals

    def phases(self, states):
        """e^{i k_l . R_c} (P, n), or None without offsets."""
        if self.offsets is None or not np.any(self.offsets):
            return None
        return np.exp(1j * states.k @ self.offsets.T)

    def dressed(self, states):
        """(u~, w~, r): amplitudes on the cluster sites u~(c) = e^{ik.R_c} u(o_c) (P, n), their interband derivatives
        w~_a(c) = e^{ik.R_c} (w_a(o_c) + i R_c,a u(o_c)) (P, 2, n) and the intracell positions r (P, 2) of the states.
        The phase derivative i R_c u~ is the part of d_k u~ that is not a Berry connection of the state, so the
        coordinate shift built from (u~, w~, r) is gauge invariant (module text)."""
        ph, idx = self.phases(states), self._index(states)
        if ph is None and self.orbitals is None:
            return states.u, states.w, states.r
        u = states.u[:, idx]
        w = states.w[:, :, idx]
        if ph is None:
            return u, w, states.r
        wt = np.stack([ph * (w[:, a] + 1j * self.offsets[None, :, a] * u) for a in (0, 1)], axis=1)
        return ph * u, wt, states.r

    def dressed_hole(self, states):
        """Hole amplitudes of Bogoliubov states on the cluster sites, w~(c) = e^{-ik.R_c} w(o_c) (P, n): w enters the
        field operator at -k (lifetimes module text, BOGOLIUBOV MAGNONS)."""
        ph, idx = self.phases(states), self._index(states)
        w = states.hole if self.orbitals is None else states.hole[:, idx]
        return w if ph is None else np.conj(ph) * w

    def amplitudes(self, states):
        """Gamma_{ll'} = u~_l^dag U u~_l' (P, P); Bogoliubov states: c [u~_l^dag U u~_l' + conj(w~_l^dag U w~_l')],
        c = states.amp (lifetimes module text)."""
        u = self.dressed(states)[0]
        G = np.conj(u) @ self.U @ u.T
        if states.hole is not None:
            w = self.dressed_hole(states)
            G = states.amp * (G + np.conj(np.conj(w) @ self.U @ w.T))
        return G

    def pair_rates(self, states):
        """Born pair rates W_{ll'} = 2 pi n V0^2 |Gamma_{ll'}|^2 delta(E_l - E_l') (symmetric)."""
        G = self.amplitudes(states)
        return TWO_PI * self.nV2 * np.abs(G) ** 2 * states.kernel()

    def amplitudes_rows(self, states, idx):
        """Rows idx of amplitudes (len(idx), P), without the full matrix."""
        idx = np.asarray(idx, int)
        u = self.dressed(states)[0]
        G = np.conj(u[idx]) @ self.U @ u.T
        if states.hole is not None:
            w = self.dressed_hole(states)
            G = states.amp * (G + np.conj(np.conj(w[idx]) @ self.U @ w.T))
        return G

    rows_with_diagonal = True               # pair_rates_rows are exact rows (lifetimes.Channel.rates)

    def pair_rates_rows(self, states, idx):
        """Rows idx of pair_rates (len(idx), P) from states.kernel_rows: the channel's sparse_operator is then built
        block by block (lifetimes.sparse_rows, on parallel.pmap) without the dense P x P matrices."""
        return TWO_PI * self.nV2 * np.abs(self.amplitudes_rows(states, idx)) ** 2 * states.kernel_rows(idx)

    def factors(self, states):
        """Real factors (L, R) of the pair rates, W_ll' = K_ll' sum_q L_lq R_l'q (engines.matrix_free): Gamma_ll' =
        sum_j a_lj b_l'j with a = u~^* U, b = u~ (Bogoliubov states: c [u~^* U, w~ U^*] and [u~, w~^*]), and |Gamma|^2
        expanded in r^2 real products (matrix_free.hermitian_factors)."""
        from .matrix_free import hermitian_factors
        u = self.dressed(states)[0]
        a, b = np.conj(u) @ self.U, u
        if states.hole is not None:
            w = self.dressed_hole(states)
            a = states.amp * np.concatenate([a, w @ np.conj(self.U)], axis=1)
            b = np.concatenate([b, np.conj(w)], axis=1)
        L, R = hermitian_factors(a, b)
        return TWO_PI * self.nV2 * L, R


def continuum_white_noise(gamma, d, V1=0.0, density=None, name="white noise"):
    """Gaussian white noise <V(r)V(r')> = gamma delta(r - r') coupling to every component alike (U = 1), as a channel
    with n V0^2 = gamma.  With a density (and V1) it describes point impurities of that concentration instead."""
    if density is None:
        return ImpurityChannel(np.eye(d), 1.0, np.sqrt(gamma), 0.0, name)
    return ImpurityChannel(np.eye(d), density, np.sqrt(gamma / density), V1, name)


def site_impurities(model, density_per_cell, V0, V1=0.0, orbitals=None, name="site impurities"):
    """Impurities on the orbitals of a lattice model: an impurity of strength V (energy) on orbital o of a cell,
    density_per_cell impurities of each kind per cell, independent positions for every orbital (one channel per
    orbital).  Converted to area units: n = density_per_cell / A_c, V0 -> V0 A_c, V1 -> V1 A_c.
    Note: a single-orbital (rank-1) impurity has a factorized T matrix, T_{ll'} = u_l(o)^* t(E) u_l'(o), so
    |T_{ll'}|^2 = |T_{l'l}|^2 to all orders: it gives no skew scattering (see tutorial 46 for its side jump).
    Magnons: the impurity changes the on-site energy V a_o^dag a_o of the Holstein-Primakoff boson of site o (a local
    field or anisotropy change).  Reduced collinear basis: U = e_o e_o^T (on a down site, Psi_o = b^dag and
    Psi_o^dag Psi_o = b^dag b + 1); BdG basis: the particle and hole entries of site o (orbitals are the sites)."""
    Ac = model.lattice.cell_area
    d = np.asarray(model.positions).shape[0]
    bdg = bool(getattr(model, "bdg", False)) and model.species.statistics == "bose"
    n = d // 2 if bdg else d
    orbitals = range(n) if orbitals is None else orbitals
    out = []
    for o in orbitals:
        U = np.zeros((d, d)); U[o, o] = 1.0
        if bdg:             # BdG basis (a, a^dag): V a_o^dag a_o = (1/2) Psi^dag diag(e_o, e_o) Psi + const
            U[o + n, o + n] = 1.0
        out.append(ImpurityChannel(U, density_per_cell / Ac, V0 * Ac, V1 * Ac, f"{name} {o}"))
    return out


def cluster_impurity(model, U, cells, density_per_cell, V0, V1=0.0, name="cluster impurity", orbitals=None):
    """An impurity acting on a cluster of sites with profile U (n, n): site c is orbital orbitals[c] of the cell
    cells[c] = (n1, n2).  Without orbitals the sites are the d orbitals of the model in order (n = d), e.g. a defect
    on the bond between orbital i of cell 0 and orbital j of cell R: cells[j] = R.  With orbitals an orbital may
    appear several times, e.g. a site with its three neighbours on the honeycomb lattice.  Per-cell numbers are
    converted to area units as in site_impurities."""
    lat = model.lattice
    Ac = lat.cell_area
    cells = np.asarray(cells, float).reshape(-1, 2)
    offsets = cells[:, :1] * lat.a1 + cells[:, 1:] * lat.a2
    return ImpurityChannel(U, density_per_cell / Ac, V0 * Ac, V1 * Ac, name, offsets=offsets, orbitals=orbitals)


def white_noise(model, W, orbitals=None, name="white noise"):
    """Anderson (on-site Gaussian white-noise) disorder of rms W on every orbital of a lattice model: <V_o V_o'> = W^2
    delta_oo' per site, i.e. n V0^2 = W^2 A_c per orbital channel (a box distribution of width w has W^2 = w^2/12)."""
    return site_impurities(model, 1.0, W, 0.0, orbitals, name)


def _channels(channels):
    if isinstance(channels, dict):
        return list(channels.values())
    if isinstance(channels, Channel):
        return [channels]
    return list(channels)


def _impurities(channels, need="nV2"):
    return [c for c in _channels(channels) if isinstance(c, ImpurityChannel) and getattr(c, need) != 0]


def _number_conserving(states, what):
    if getattr(states, "hole", None) is not None:
        raise NotImplementedError(f"{what}: these states mix particle and hole amplitudes (lifetimes.grid_states of a "
                                  "Bogoliubov model: Born rates, transport times, Drude tensors only); for the "
                                  "extrinsic Hall parts of Bogoliubov magnons build the para-unitary sectors with "
                                  "sector_states / BogoliubovImpurityTransport")


# ====================================================================== coordinate shift and side jump
def _shift_numerators(states, ch):
    """Gamma_{l'l} (P, P), X^a_{l'l} = w_l'^dag U u_l + u_l'^dag U w_l (2, P, P), index [l', l], and the positions r
    (P, 2), all in the dressed basis of the channel."""
    u, w, r = ch.dressed(states)
    U = ch.U
    G = np.conj(u) @ U @ u.T
    X = np.stack([np.conj(w[:, a]) @ U @ u.T + np.conj(u) @ U @ w[:, a].T for a in (0, 1)])
    return G, X, r


def coordinate_shift(states, ch):
    """delta r_{l'l} (2, P, P), index [a, l', l] (scattering l -> l'), gauge invariant (module text).  Undefined
    (nan) where Gamma_{l'l} = 0."""
    _number_conserving(states, "coordinate_shift")
    G, X, r = _shift_numerators(states, ch)
    with np.errstate(divide="ignore", invalid="ignore"):
        dr = -np.imag(X / G[None])
    return dr + (r[:, None, :] - r[None, :, :]).transpose(2, 0, 1)


def side_jump_velocity(states, channels):
    """v^sj_l = sum_l' omega_{l'l} delta r_{l'l} (P, 2), summed over the channels.  |Gamma|^2 delta r =
    -Im[conj(Gamma) X] + |Gamma|^2 (r_l' - r_l): no division by Gamma."""
    _number_conserving(states, "side_jump_velocity")
    out = np.zeros((states.P, 2))
    K = states.kernel()
    for ch in _impurities(channels):
        G, X, r = _shift_numerators(states, ch)
        pref = TWO_PI * ch.nV2 * K * states.m[:, None]                 # [l', l]: rate density x measure of l'
        G2 = np.abs(G) ** 2
        for a in (0, 1):
            num = -np.imag(np.conj(G) * X[a]) + G2 * (r[:, a][:, None] - r[:, a][None, :])
            out[:, a] += np.sum(pref * num, axis=0)
    return out


def side_jump_matrix(states, channels):
    """S^a_{ll'} (2, P, P) = omega_{l'l} m_l' delta r^a_{l'l} summed over the channels: the jump rate density l -> l'
    times its displacement, so that v^sj_l = sum_l' S_{ll'} and the displacement source of a distribution h(T(r)) at
    second order is sum_l' S^a_{ll'} d_aT d_T h_l' (SECOND ORDER in the module text)."""
    _number_conserving(states, "side_jump_matrix")
    out = np.zeros((2, states.P, states.P))
    K = states.kernel()
    for ch in _impurities(channels):
        G, X, r = _shift_numerators(states, ch)
        pref = TWO_PI * ch.nV2 * K * states.m[:, None]
        G2 = np.abs(G) ** 2
        for a in (0, 1):
            num = -np.imag(np.conj(G) * X[a]) + G2 * (r[:, a][:, None] - r[:, a][None, :])
            out[a] += (pref * num).T
    return out


def d2f0_dT2(stats, E, T):
    """d^2 f0 / dT^2 at fixed energy: (x c / T^2) [(1 +- 2 f) x - 2], c = f (1 +- f), x = E/T (+ Bose, - Fermi)."""
    E = np.asarray(E, float)
    c = minus_df0(stats, E, T) * T
    if stats == "fermi":
        from .statistics import fermi
        f = fermi(E, T)
        return (E / T) * c / T ** 2 * ((1 - 2 * f) * E / T - 2)
    from .statistics import bose
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        n = np.where(E > 0, bose(np.where(E > 0, E, 1.0), T), 0.0)
    return (E / T) * c / T ** 2 * ((1 + 2 * n) * E / T - 2)


# ====================================================================== antisymmetric (skew) rates
def _on_shell_projector(states, u):
    """D_l = sum_l'' delta(E_l - E_l'') m_l'' u_l'' u_l''^dag (P, d, d) of (dressed) vectors u."""
    uu = np.einsum("pi,pj->pij", u, np.conj(u)) * states.m[:, None, None]
    return np.einsum("lp,pij->lij", states.kernel(), uu)


def _antisym(A):
    return 0.5 * (A - A.T)


def skew_rates_third(states, channels):
    """omega^(3a)_{ll'} (P, P), rate density from l' into l (no measure), antisymmetrized."""
    _number_conserving(states, "skew_rates_third")
    K = states.kernel()
    out = np.zeros((states.P, states.P))
    for ch in _impurities(channels, "nV3"):
        u = ch.dressed(states)[0]
        D = _on_shell_projector(states, u)
        U = ch.U
        Gt = (np.conj(u) @ U @ u.T).T                                   # [l, l'] -> Gamma_{l'l}
        a = np.einsum("li,ij,ljk,km->lm", np.conj(u), U, D, U, optimize=True)          # u_l^dag U D_l U
        loop = a @ u.T                                                  # [l, l'] = u_l^dag U D_l U u_l'
        out += (TWO_PI ** 2) * ch.nV3 * K * np.imag(Gt * loop)
    return _antisym(out)


def skew_rates_fourth(states, channels, parts=False):
    """omega^(4a)_{ll'} (P, P), Gaussian fourth order (non-crossing), antisymmetrized.  parts=True returns also the
    two pieces {'ab': T1* T3 self-energy terms, 'c': |T2|^2 ladder cross term}.  Channels s, t meet through the
    mixed resolvent R^{st}_l[c, c'] = e^{ik.R_c} R_l[o_c, o_c'] e^{-ik.R_c'} (c a cluster site of s, c' of t)."""
    _number_conserving(states, "skew_rates_fourth")
    K = states.kernel()
    R, m = states.R, states.m
    P = states.P
    chs = _impurities(channels)
    idx = [c._index(states) for c in chs]
    dres = [c.dressed(states)[0] for c in chs]
    phs = [c.phases(states) for c in chs]
    Ds = [_on_shell_projector(states, u) for u in dres]
    ab = np.zeros((P, P)); cc = np.zeros((P, P))

    def mixed(i, j):
        """R^{st}_l (P, n_s, n_t) for channels i (left) and j (right)."""
        out = R[:, idx[i]][:, :, idx[j]]
        if phs[i] is not None:
            out = phs[i][:, :, None] * out
        if phs[j] is not None:
            out = out * np.conj(phs[j])[:, None, :]
        return out

    for i, s in enumerate(chs):
        Us, us = s.U, dres[i]
        Gt = (np.conj(us) @ Us @ us.T).T                                # Gamma^s_{l'l} at [l, l']
        x = np.conj(us) @ Us                                            # u~s_l^dag U_s  (P, n_s)
        alpha = (np.conj(Us).T @ us.T).T                                # U_s^dag u~s_l  (P, n_s)
        for j, t in enumerate(chs):
            Ut, ut, Dt = t.U, dres[j], Ds[j]
            pref = (TWO_PI ** 2) * s.nV2 * t.nV2
            Rst, Rts = mixed(i, j), mixed(j, i)
            # (a): u~s_l^dag U_s [R^st_l' U_t D^t_l' U_t u~t_l']
            y = np.einsum("pij,jk,pkm,mn,pn->pi", Rst, Ut, Dt, Ut, ut, optimize=True)
            first = x @ y.T
            # (b): [u~t_l^dag U_t D^t_l U_t R^ts_l U_s] u~s_l'
            z = np.einsum("pi,ij,pjk,km,pmn,nr->pr", np.conj(ut), Ut, Dt, Ut, Rts, Us, optimize=True)
            second = z @ us.T
            ab += pref * K * np.imag(Gt * (first + second))
            # (c): sum_{ijmn} alpha_i conj(alpha_m) T4_ijmn(l) conj(beta_j) beta_n,  beta = U_t u~t_l',
            #      T4_ijmn(l) = sum_l'' K_{l l''} m_l'' conj(u~s''_i) u~t''_j R^st''_mn
            T4 = np.einsum("pi,pj,pmn->pijmn", np.conj(us), ut, Rst) * m[:, None, None, None, None]
            T4 = (K @ T4.reshape(P, -1)).reshape(P, *Rst.shape[1:], *Rst.shape[1:])
            beta = (Ut @ ut.T).T
            Y = np.einsum("li,lm,lijmn->ljn", alpha, np.conj(alpha), T4, optimize=True).reshape(P, -1)
            BB = np.einsum("pj,pn->pjn", np.conj(beta), beta).reshape(P, -1)
            cc += -pref * K * np.imag(Y @ BB.T)
    tot = _antisym(ab + cc)
    if parts:
        return tot, dict(ab=_antisym(ab), c=_antisym(cc))
    return tot


# ====================================================================== transport with the extrinsic Hall terms
class _ConservingLifetimes(Lifetimes):
    """Lifetimes.solve with the conservation blocks found as in the kinetic engine (extrinsic_nonlinear._null): the
    sets of states linked by rates above null_tol of the largest one.  With a Gaussian energy delta two groups of
    states (e.g. two magnon bands) may be linked only through the tail of the Gaussian, a coupling of order
    e^-(cutoff^2/2) (1e-14 for cutoff 8): exactly connected, so Lifetimes.solve sees one block and projects one
    constant out, while the operator has a second, numerically null mode (the population difference of the two
    groups).  The source component along it is then amplified by 1/eta (eta the relative regularization) and the
    transport tensors become grid-dependent noise.  Every group below the threshold is its own conservation block
    here: its particle number is a conserved quantity, the source is projected onto the range of the operator on it
    and the zero-mode component of the solution is removed (sum_l m_l psi_l = 0 on every block).  null_tol = 0
    restores the exact-connectivity blocks of Lifetimes."""

    def __init__(self, states, channels, eta=1e-9, null_tol=1e-9, T=None):
        super().__init__(states, channels, eta=eta, T=T)
        self.null_tol = float(null_tol)

    def solve(self, B):
        st = self.states
        if self._fac is None:
            if self.T is None and any(getattr(ch, "inelastic", False) for ch in self.channels.values()):
                raise ValueError("Lifetimes: inelastic channels need the temperature, Lifetimes(states, channels, T=T)")
            s = self._s()
            S = s[:, None] * self.operator()
            if self.T is not None or all(getattr(ch, "symmetric", True) for ch in self.channels.values()):
                S = 0.5 * (S + S.T)
            diag = np.abs(np.diag(S))
            from scipy.sparse.csgraph import connected_components
            top = max(float(np.max(np.abs(S))), 1e-300) if S.size else 1e-300
            links = (S != 0) if self.null_tol <= 0 else (np.abs(S) > self.null_tol * top)
            _, label = connected_components(links, directed=False)
            leak_tol = 1e-10 if self.null_tol <= 0 else 1e-6           # 1e-6: as extrinsic_nonlinear._null
            blocks = []
            for b in np.unique(label):
                idx = np.flatnonzero(label == b)
                leak = np.max(np.abs(S[np.ix_(idx, idx)].sum(axis=1)))     # the tails below the cut leave the block
                if leak <= leak_tol * max(float(np.max(diag[idx])), 1e-300):
                    blocks.append(idx)
            self._blocks = blocks
            S = S + np.diag(self.eta * max(float(np.mean(diag)), 1e-300) * s / max(float(np.mean(s)), 1e-300))
            self._fac = sla.lu_factor(S)
        s = self._s()
        B = np.asarray(B, float)
        rhs = (s[:, None] * B if B.ndim == 2 else s * B).copy()
        for idx in self._blocks:
            mb = s[idx]
            rhs[idx] -= np.multiply.outer(mb, rhs[idx].sum(axis=0) / mb.sum()) if rhs.ndim == 2 else \
                mb * rhs[idx].sum() / mb.sum()
        return self._gauge(sla.lu_solve(self._fac, rhs))


class ImpurityTransport:
    """Boltzmann transport of `states` with impurity channels (and optionally other channels, e.g. ConstantRate,
    which then enter the operator; the side jump and skew rates come from the impurity channels).  The operator, its
    factorization, the side-jump velocity and the skew rates are computed once; tensors(T, observable) then costs a
    few back-substitutions.  null_tol: conservation blocks are the sets of states linked by rates above null_tol of
    the largest one (_ConservingLifetimes; 0: exact connectivity, the behaviour before 2026-12-28)."""

    def __init__(self, states, channels, fourth_order=True, eta=1e-9, null_tol=1e-9):
        _number_conserving(states, "ImpurityTransport")
        self.states = states
        self.channels = _channels(channels)
        self.life = _ConservingLifetimes(states, {getattr(c, "name", f"c{i}") + f"#{i}": c
                                                  for i, c in enumerate(self.channels)}, eta=eta, null_tol=null_tol)
        self.v_sj = side_jump_velocity(states, self.channels)
        self.om3 = skew_rates_third(states, self.channels)
        self.om4 = skew_rates_fourth(states, self.channels) if fourth_order else np.zeros((states.P, states.P))

    def rates(self):
        return self.life.rates()

    def transport_times(self, full=True):
        return self.life.transport_times(full)

    def _skew_source(self, om, psi):
        """sum_l' omega^a_{ll'} m_l' (psi_l' + psi_l)  for psi (P, 2)."""
        A = om * self.states.m[None, :]
        return A @ psi + (A @ np.ones(self.states.P))[:, None] * psi

    def tensors(self, T=None, observable="charge", skew="leading", carried=None):
        """Dict of (2, 2) tensors L_ab (J_a = L_ab F_b): 'drude', 'side_jump', 'adist', 'skew3', 'skew4' and 'total'
        (their sum), plus 'hall' {part: (L_xy - L_yx)/2}.  skew='full' solves (C - A) psi = X v with the antisymmetric
        rates to all orders instead ('skew3' then holds the whole skew part, 'skew4' zero).
        carried (optional, (P,)): the charge carried by the current instead of Q of the observable, with the force of
        the observable (e.g. the spin of every magnon with observable 'heat': the spin Nernst response to -grad T)."""
        st = self.states
        Q, X = st.charges(observable, T)
        if carried is not None:
            Q = np.broadcast_to(np.asarray(carried, float), (st.P,))
        wt = st.m * st.weights(T) * Q
        L = lambda vel, psi: np.einsum("l,la,lb->ab", wt, vel, psi)
        psi = self.life.solve(X[:, None] * st.v)
        out = dict(drude=L(st.v, psi), side_jump=L(self.v_sj, psi))
        out["adist"] = L(st.v, self.life.solve(-X[:, None] * self.v_sj))
        if skew == "leading":
            out["skew3"] = L(st.v, self.life.solve(self._skew_source(self.om3, psi)))
            out["skew4"] = L(st.v, self.life.solve(self._skew_source(self.om4, psi)))
        elif skew == "full":
            om = self.om3 + self.om4
            A = om * st.m[None, :]
            Afull = A + np.diag(A @ np.ones(st.P))
            C = self.life.operator()
            S = st.m[:, None] * (C - Afull)
            S = S + np.diag(self.life.eta * np.mean(np.abs(np.diag(st.m[:, None] * C))) * st.m / np.mean(st.m))
            rhs = st.m[:, None] * (X[:, None] * st.v)
            for idx in self.life._blocks:                              # range of C, as in Lifetimes.solve
                rhs[idx] -= np.multiply.outer(st.m[idx], rhs[idx].sum(axis=0) / st.m[idx].sum())
            psi_full = self.life._gauge(np.linalg.solve(S, rhs))
            out["skew3"] = L(st.v, psi_full) - out["drude"]
            out["skew4"] = np.zeros((2, 2))
        else:
            raise ValueError("skew must be 'leading' or 'full'")
        out["total"] = sum(out[k] for k in ("drude", "side_jump", "adist", "skew3", "skew4"))
        out["hall"] = {k: 0.5 * (v[0, 1] - v[1, 0]) for k, v in out.items() if k != "hall"}
        return out


    def second_order(self, T, observable="heat", carried=None):
        """Second-order response to a uniform temperature gradient (module text, SECOND ORDER), linear in the
        extrinsic insertions: dict of (2, 2, 2) tensors L2_{c;ab} (symmetric in a, b), j_c = L2_cab d_aT d_bT, per
        unit area: 'drude' (tau^2), 'side_jump' (v^sj on the Drude g2), 'adist' (drift of the first-order anomalous
        distribution + the jump displacement acting on g1), 'skew3', 'skew4' (drift of the first-order skew
        distribution + skew scattering of the Drude g2), 'total'.  observable 'heat' (Q = E) or 'number'
        (Q = 1); carried overrides Q (e.g. the magnon spin)."""
        st = self.states
        P = st.P
        Q = st.E if observable == "heat" else np.ones(P)
        if carried is not None:
            Q = np.broadcast_to(np.asarray(carried, float), (P,))
        wt = st.m * Q
        d2 = d2f0_dT2(st.stats, st.E, T)
        life = self.life
        if getattr(self, "_S", None) is None:
            self._S = side_jump_matrix(st, self.channels)
        S = self._S
        lam0 = life.solve(st.v)                                         # C Lambda = v  (g1 = d_T f0 Lambda.F)
        lam_ad = life.solve(-self.v_sj)
        sym = lambda A: 0.5 * (A + A.transpose(0, 2, 1))

        def solve2(src):
            return life.solve(src.reshape(P, 4)).reshape(P, 2, 2)

        def drift(lam):                                                 # C g2 = d2 (v.F)(Lambda.F)
            return solve2(sym(d2[:, None, None] * st.v[:, :, None] * lam[:, None, :]))

        def displacement(lam):                                          # C g2 = -sum_l' S^a d2 Lambda_b F_a F_b
            return solve2(-sym(np.einsum("alm,mb->lab", S, d2[:, None] * lam)))

        J = lambda vel, g: np.einsum("l,lc,lab->cab", wt, vel, g)
        gD = drift(lam0)
        out = dict(drude=J(st.v, gD), side_jump=J(self.v_sj, gD), adist=J(st.v, drift(lam_ad) + displacement(lam0)))
        for key, om in (("skew3", self.om3), ("skew4", self.om4)):
            lam_sk = life.solve(self._skew_source(om, lam0))
            g_sk = solve2(self._skew_source(om, gD.reshape(P, 4)).reshape(P, 2, 2))
            out[key] = J(st.v, drift(lam_sk) + g_sk)
        out["total"] = sum(out[k] for k in PARTS)
        return out


def hall(states, channels, T=None, observable="charge", skew="leading", fourth_order=True):
    """One-shot ImpurityTransport(states, channels).tensors(T, observable, skew)."""
    return ImpurityTransport(states, channels, fourth_order).tensors(T, observable, skew)


# ====================================================================== Bogoliubov magnons: para-unitary sectors
def paraunitary_band_data(hamiltonian, k, dH, eta, positions=None, Q=None, reg=1e-12):
    """band_data of a bosonic quadratic Hamiltonian with metric eta (BOGOLIUBOV MAGNONS in the module text): the
    columns of K = eta H (Colpa, engines.diagonalize.colpa_grid; Q = eta S^z resolves degenerate columns into S^z
    eigenstates) normalized para-unitarily, t^dag eta t = s = +-1 (particles first), and
        v_n = s_n t_n^dag d_a H t_n                         (= d_a L_n),
        w_n = sum_{m != n} s_m t_m (t_m^dag d_a H t_n) / (L_n - L_m)     (interband part of d_a t_n, eta projector),
        R_n = sum_{m != n} s_m t_m t_m^dag / (L_n - L_m)                   (reduced resolvent (E - K)^-1 eta),
        r_n = s_n sum_o eta_o |t_n(o)|^2 r_o                                (intracell position of the wave packet).
    Same keys as band_data (E holds the signed energies L) plus s.  hamiltonian, dH in the periodic gauge."""
    from .diagonalize import colpa_grid
    k = np.atleast_2d(np.asarray(k, float))
    eta = np.asarray(eta, float)
    eta = np.diag(eta) if eta.ndim == 2 else eta
    H = np.asarray(hamiltonian(k), complex)
    L, Tm, _ = colpa_grid(H, eta, Q)
    t = Tm * np.sqrt(np.abs(L))[:, None, :]
    s = np.sign(np.real(np.einsum("pin,i,pin->pn", np.conj(t), eta, t)))
    td = np.conj(np.swapaxes(t, -1, -2))
    Hb = np.stack([td @ np.asarray(dH(k, a), complex) @ t for a in (0, 1)], axis=1)          # (P, 2, d, d)
    v = np.swapaxes(s[:, None, :] * np.real(np.diagonal(Hb, axis1=-2, axis2=-1)), 1, 2)       # (P, d, 2)
    den = L[:, None, :] - L[:, :, None]                                                        # [m, n] = L_n - L_m
    scale = max(1.0, float(np.max(np.abs(L))))
    inv = np.where(np.abs(den) > 1e-10 * scale, den / (den ** 2 + (reg * scale) ** 2), 0.0)
    sinv = s[:, :, None] * inv                                                                  # s_m / (L_n - L_m)
    w = np.einsum("pim,pamn->pain", t, Hb * sinv[:, None])
    R = np.einsum("pim,pmn,pjm->pnij", t, sinv, np.conj(t))
    if positions is None:
        r = np.zeros(L.shape + (2,))
    else:
        r = s[:, :, None] * np.einsum("pon,o,oa->pna", np.abs(t) ** 2, eta, np.asarray(positions, float))
    return dict(E=L, U=t, s=s, v=v, w=w, R=R, r=r)


def _bogoliubov_sectors(model):
    """The para-unitary problems whose particle columns are the physical magnons (module text):
    BdG basis: one sector (H, eta), every mode once among the L > 0 columns;
    reduced collinear basis Psi_k = (a_k, b^dag_-k): 'alpha' (H(k), eta, S^z) and 'beta', the alpha sector of the
    basis Phi_p = (a^dag_-p, b_p):  H'(p) = H(-p)^T, metric -eta, S'^z = (S^z)^T, impurity profiles U' = U^T."""
    from .interspecies import _bloch
    eta = np.asarray(model.species.metric, float)
    eta = np.diag(eta) if eta.ndim == 2 else eta
    S = model.spin
    S = None if S is None else np.asarray(S, float)
    if S is not None and S.ndim == 1:
        S = np.diag(S)
    H = lambda k: _bloch(model, k)
    dH = lambda k, a: _bloch(model, k, a)
    if model.bdg:
        return [dict(name="bdg", H=H, dH=dH, eta=eta, S=S, transpose=False)]
    Hb = lambda p: np.swapaxes(_bloch(model, -p), -1, -2)
    dHb = lambda p, a: -np.swapaxes(_bloch(model, -p, a), -1, -2)
    return [dict(name="alpha", H=H, dH=dH, eta=eta, S=S, transpose=False),
            dict(name="beta", H=Hb, dH=dHb, eta=-eta, S=None if S is None else S.T, transpose=True)]


def sector_states(model, N, window, sigma, shift=0.0, cutoff=5.0, pad=None):
    """Bogoliubov magnons of a periodic N x N grid as number-conserving-like States, one set per sector
    (_bogoliubov_sectors): u = t the para-unitary particle column, w, R, r from paraunitary_band_data, so that every
    function of this module (Born and skew rates, coordinate shift, side jump, ImpurityTransport) applies unchanged.
    Energies in window (padded by pad, default cutoff sigma, as lifetimes.grid_states), Gaussian delta of width sigma.
    Every state carries q, its spin in the sign convention of engines.responses (q = -t^dag S^z t: +1 for a magnon
    that lowers the spin of an up site, the alpha magnon), and the sector name.  Returns {sector name: States}."""
    from .lifetimes import _is_bogoliubov
    if not _is_bogoliubov(model):
        raise ValueError("sector_states: a Bogoliubov model (metric not 1); number-conserving models use grid_states")
    pad = cutoff * sigma if pad is None else float(pad)
    lo, hi = window[0] - pad, window[1] + pad
    N1, N2 = (int(N), int(N)) if np.ndim(N) == 0 else (int(N[0]), int(N[1]))
    lat = model.lattice
    u1 = (np.arange(N1) + shift) / N1
    u2 = (np.arange(N2) + (shift if N2 > 1 else 0.0)) / N2
    U1, U2 = np.meshgrid(u1, u2, indexing="ij")
    k = (U1[..., None] * lat.b1 + U2[..., None] * lat.b2).reshape(-1, 2)
    pos = np.asarray(model.positions, float)
    out = {}
    for sec in _bogoliubov_sectors(model):
        S = sec["S"]
        Qm = None if S is None else np.diag(sec["eta"]) @ S
        bd = paraunitary_band_data(sec["H"], k, sec["dH"], sec["eta"], pos, Qm)
        sel = (bd["s"] > 0) & (bd["E"] >= lo) & (bd["E"] <= hi)
        ik, nb = np.nonzero(sel)
        m = np.full(len(ik), 1.0 / (N1 * N2 * lat.cell_area))
        st = States.from_band_data(bd, ik, nb, m, k=k[ik], stats="bose", mode="grid", sigma=sigma, cutoff=cutoff)
        st.recip = (np.asarray(lat.b1, float), np.asarray(lat.b2, float))
        st.sector, st.transpose = sec["name"], sec["transpose"]
        st.q = None if S is None else -np.real(np.einsum("pi,ij,pj->p", np.conj(st.u), S, st.u))
        out[sec["name"]] = st
    return out


def sector_channel(ch, states):
    """The channel as the sector of `states` sees it: impurity profiles transposed in the beta sector of the reduced
    basis (U' = U^T); every other channel unchanged."""
    if not getattr(states, "transpose", False) or not isinstance(ch, ImpurityChannel):
        return ch
    return ImpurityChannel(ch.U.T, ch.density, ch.V0, ch.V1, ch.name, offsets=ch.offsets, orbitals=ch.orbitals)


PARTS = ("drude", "side_jump", "adist", "skew3", "skew4")


class BogoliubovImpurityTransport:
    """Extrinsic (and Drude) transport of Bogoliubov magnons, e.g. the Neel antiferromagnet: ImpurityTransport on
    every para-unitary sector (sector_states) with the channels as each sector sees them (sector_channel), summed.
    The channels must conserve S^z in the reduced basis (they do by construction: Psi^dag U Psi); in the BdG basis
    any BdG-form profile works, and the alpha and beta magnons of a collinear order are one set of states."""

    def __init__(self, model, N, channels, window, sigma, shift=0.0, fourth_order=True, cutoff=5.0, eta=1e-9,
                 null_tol=1e-9):
        self.model = model
        self.sectors = sector_states(model, N, window, sigma, shift, cutoff)
        chs = _channels(channels)
        self.transport = {name: ImpurityTransport(st, [sector_channel(c, st) for c in chs], fourth_order, eta,
                                                  null_tol)
                          for name, st in self.sectors.items()}

    def tensors(self, T, observable="heat", skew="leading"):
        """Response to -grad T: observable 'heat' (kappa) or 'spin' (spin Nernst, every magnon carrying its spin q,
        responses' sign convention).  Returns the dict of ImpurityTransport.tensors summed over the sectors, plus
        'sectors' {name: the dict of that sector} (alpha and beta separately in the reduced basis)."""
        per = {}
        for name, tr in self.transport.items():
            if observable == "heat":
                per[name] = tr.tensors(T, "heat", skew)
            elif observable == "spin":
                if tr.states.q is None:
                    raise ValueError("observable 'spin': the model has no spin charge")
                per[name] = tr.tensors(T, "heat", skew, carried=tr.states.q)
            else:
                raise ValueError("observable must be 'heat' or 'spin'")
        out = {key: sum(per[n][key] for n in per) for key in PARTS + ("total",)}
        out["hall"] = {k: 0.5 * (v[0, 1] - v[1, 0]) for k, v in out.items()}
        out["sectors"] = per
        return out


    def second_order(self, T, observable="heat"):
        """ImpurityTransport.second_order summed over the sectors (observable 'heat' or 'spin', every magnon
        carrying its spin q), plus 'sectors' {name: dict}."""
        per = {}
        for name, tr in self.transport.items():
            if observable == "heat":
                per[name] = tr.second_order(T, "heat")
            elif observable == "spin":
                per[name] = tr.second_order(T, "number", carried=tr.states.q)
            else:
                raise ValueError("observable must be 'heat' or 'spin'")
        out = {key: sum(per[n][key] for n in per) for key in PARTS + ("total",)}
        out["sectors"] = per
        return out


def bogoliubov_hall(model, N, channels, window, sigma, T, observable="heat", shift=0.0, skew="leading",
                    fourth_order=True):
    """One-shot BogoliubovImpurityTransport(model, N, channels, window, sigma, shift).tensors(T, observable, skew)."""
    return BogoliubovImpurityTransport(model, N, channels, window, sigma, shift, fourth_order).tensors(T, observable,
                                                                                                      skew)


# ====================================================================== thermal averages of energy-resolved kernels
def thermal_average(energies, weights, kernels, T, stats, observable="heat"):
    """Energy integral of shell kernels s(E) (any array per energy): sum_j weights_j (-df0/dE)(E_j) c(E_j) s(E_j),
    c = 1 for 'charge' (sigma / q^2) and E^2 / T for 'heat' (kappa).  energies, weights: a quadrature of the window."""
    E = np.asarray(energies, float)
    c = np.ones_like(E) if observable in ("charge", "number") else E ** 2 / T
    fac = np.asarray(weights, float) * minus_df0(stats, E, T) * c
    return np.tensordot(fac, np.asarray(kernels, float), axes=(0, 0))


# ====================================================================== intrinsic part (continuum fermions)
def berry_curvature(bd):
    """Omega_n(k) = -2 Im <Q d_x u_n | Q d_y u_n> (P, d) from band_data (periodic gauge)."""
    w = bd["w"]
    return -2 * np.imag(np.einsum("pin,pin->pn", np.conj(w[:, 0]), w[:, 1]))


def fermi_sea_hall(hamiltonian, mu, dH=None, n_phi=64, n_r=200, scale=1.0, center=(0.0, 0.0), k_max_search=1e3):
    """Intrinsic Hall conductivity of a continuum fermion model at T = 0, sigma^int_xy = -q^2 sum_n int f0 Omega_n
    (per unit q^2; Sinitsyn et al. 2007, Eq. (32)).  Radial integrals in polar coordinates around `center`: a band
    entirely below mu is integrated to infinity (kappa = scale tan(pi x / 2), Gauss-Legendre in x); a band crossing
    mu once along every ray up to its Fermi radius (bands that cross mu only at large k beyond k_max_search, or
    several times, are not handled)."""
    dH = dH or _fd_derivative(hamiltonian)
    x, wx = np.polynomial.legendre.leggauss(n_r)
    phi = TWO_PI * (np.arange(n_phi) + 0.5) / n_phi
    nhat = np.c_[np.cos(phi), np.sin(phi)]
    c = np.asarray(center, float)
    d = np.asarray(hamiltonian(c[None]), complex).shape[-1]
    total = 0.0
    for n in range(d):
        Ek = lambda kap: np.linalg.eigvalsh(hamiltonian(c + kap[:, None] * nhat))[:, n]
        e0, einf = Ek(np.zeros(n_phi)), Ek(np.full(n_phi, k_max_search))
        if np.all(e0 >= mu) and np.all(einf >= mu):
            continue
        if np.all(e0 < mu) and np.all(einf < mu):                      # filled band: [0, infinity)
            t = 0.5 * (x + 1); wt = 0.5 * wx
            kap = scale * np.tan(0.5 * np.pi * t)
            jac = scale * 0.5 * np.pi / np.cos(0.5 * np.pi * t) ** 2
            for j in range(n_phi):
                kk = c + kap[:, None] * nhat[j]
                Om = berry_curvature(band_data(hamiltonian, kk, dH))[:, n]
                total += np.sum(wt * jac * kap * Om) * (TWO_PI / n_phi) / TWO_PI ** 2
            continue
        if not (np.all(e0 < mu) and np.all(einf > mu)):
            raise NotImplementedError("fermi_sea_hall: a band filled outside a Fermi radius is not handled")
        kF = model_free_radius(hamiltonian, mu, n, c, nhat, k_max_search)
        for j in range(n_phi):
            kap = 0.5 * kF[j] * (x + 1)
            kk = c + kap[:, None] * nhat[j]
            Om = berry_curvature(band_data(hamiltonian, kk, dH))[:, n]
            total += np.sum(0.5 * kF[j] * wx * kap * Om) * (TWO_PI / n_phi) / TWO_PI ** 2
    return -total


def model_free_radius(hamiltonian, mu, band, center, nhat, k_max):
    """Radius at which band crosses mu along every ray (bisection)."""
    f = lambda kap: np.linalg.eigvalsh(hamiltonian(center + kap[:, None] * nhat))[:, band] - mu
    lo, hi = np.zeros(len(nhat)), np.full(len(nhat), float(k_max))
    flo = f(lo)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        left = np.sign(fm) == np.sign(flo)
        lo, flo = np.where(left, mid, lo), np.where(left, fm, flo)
        hi = np.where(left, hi, mid)
    return 0.5 * (lo + hi)


# ====================================================================== massive Dirac model
def dirac_hamiltonian(v=1.0, Delta=0.1, eps0=0.0):
    """H(k) = eps0 + v (k_x sigma_x + k_y sigma_y) + Delta sigma_z (continuum), and its exact derivative."""
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0, -1.0])

    def H(k):
        k = np.atleast_2d(k)
        return eps0 * np.eye(2) + v * (k[:, 0, None, None] * sx + k[:, 1, None, None] * sy) + Delta * sz

    def dH(k, a):
        k = np.atleast_2d(k)
        return np.broadcast_to(v * (sx if a == 0 else sy), (len(k), 2, 2)).copy()
    return H, dH


def dirac_closed_forms(E, Delta, v=1.0, nV2=1.0, nV3=0.0):
    """Sinitsyn et al., PRB 75, 045315 (2007), for |E| > |Delta| (energy from the Dirac point), per unit q^2:
    tau_tr, sigma_xx, and the Hall parts int, sj, adist, sk3 (V1^3), sk4 (Gaussian), total.  Lower band (E < 0):
    sigma_z (H(Delta) + V) sigma_z = -(H(-Delta) - V), so a carrier of the lower band at E sees the upper band of the
    opposite mass and of the opposite impurity potential at |E|: every part is even in E except sk3, which is odd
    (it is odd in V; the Gaussian parts are even in V).  Checked against the engine (tests/test_impurity.py)."""
    sgn = np.sign(np.asarray(E, float))
    E = np.abs(np.asarray(E, float))
    k2 = (E ** 2 - Delta ** 2)                     # (v k)^2
    b = k2 + 4 * Delta ** 2
    tau_tr = 4 * v ** 2 * E / (nV2 * b)
    out = dict(tau_tr=tau_tr,
               inv_tau=nV2 * (E ** 2 + Delta ** 2) / (2 * v ** 2 * E),
               sigma_xx=v ** 2 * k2 / (np.pi * nV2 * b),
               int=-Delta / (4 * np.pi * E),
               sj=-Delta * k2 / (2 * np.pi * E * b),
               adist=-Delta * k2 / (2 * np.pi * E * b),
               sk4=-3 * Delta * k2 ** 2 / (4 * np.pi * E * b ** 2),
               sk3=-sgn * (nV3 / nV2 ** 2) * Delta * k2 ** 2 / (2 * np.pi * b ** 2))
    out["total"] = out["int"] + out["sj"] + out["adist"] + out["sk4"] + out["sk3"]
    return out


# ====================================================================== tau_n(k) on a QKTGrid
def tau_on_grid(model, N, channels, window, sigma, shift=0.0, full=True, fill=0.0):
    """Transport times tau_n(k) of impurity (and other) channels on the k points and band order of
    kinetic.QKTGrid(model, N, shift=shift): array (N1, N2, d); states outside the energy window get `fill`
    (choose the window so that -df0/dE is negligible outside).  Use with lifetimes.drude_tensor(g, T, tau) and
    responses.linear / second_order(..., tau=tau).  Bogoliubov magnons (a Neel antiferromagnet): the physical modes of
    every grid column (lifetimes.grid_states); GilbertDamping and other channels may be mixed in."""
    st = grid_states(model, N, window, sigma, shift)
    life = Lifetimes(st, {getattr(c, "name", f"c{i}") + f"#{i}": c for i, c in enumerate(_channels(channels))})
    return life.on_grid(life.transport_times(full), fill=fill)
