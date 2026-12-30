"""
Phonon lifetimes as scattering channels of engines.lifetimes, and the lattice thermal conductivity from the
linearized phonon Boltzmann equation: relaxation-time approximation, Callaway model and the full solution.

HARMONIC PHONONS
----------------
Dynamics(model) reads a phonon model of models.phonons.build_phonons (masses, displacement directions, force-constant
blocks) and builds the dynamical matrix in the lattice gauge (no basis positions in the phases),
    D_ij(k) = sum_R Phi_ij(R) e^{i k.R} / sqrt(m_i m_j),     D e_s = omega_s^2 e_s,     v_s = e_s^dag (dD/dk) e_s / 2 omega_s,
with the mass-weighted polarization vectors e_s(k) (|e| = 1).  The phonon states are lifetimes.States with E = omega,
u = e, stats 'bose':  grid_states (Gamma-centred N x N grid of the Brillouin zone, closed under k + k', as the
three-phonon processes need), box_states (a fine Cartesian box around Gamma, for low temperatures) and
shell_states (an exact constant-frequency contour; the measure contains delta(omega - omega0)).

CHANNELS  (rates in frequency units, hbar = k_B = 1; the convention of engines.lifetimes: g_l = (-dn0/dw) psi_l,
-dg_l/dt = (-dn0/dw)_l (C psi)_l, diagonal C_ll = 1/tau_l)
--------
* TamuraChannel  mass disorder (isotopes), S. Tamura, PRB 27, 858 (1983):
      1/tau_l = (pi / 2N) omega_l^2 sum_l' sum_b g_b |e_b(l)^* . e_b(l')|^2 delta(omega_l - omega_l'),
  g_b = sum_i f_i (1 - m_i / mbar_b)^2 the mass variance of site b (isotope_g).  Elastic: pair rates
  W_ll' = (pi/2) A_c omega omega' sum_b g_b |e_b^* . e_b'|^2 delta(omega - omega') (sum_l' m_l' = (1/N A_c) sum_l').
  Low frequency, one atom per cell, in-plane modes of an isotropic 2D lattice (Rayleigh law, omega^{d+1}; omega^4 in
  3D):  1/tau = (pi/4) g omega^2 DOS(omega) = (g A_c / 8) omega^3 sum_s 1/c_s^2   (tamura_debye_2d).
* BoundaryScattering  Casimir, H. B. G. Casimir, Physica 5, 495 (1938); with a specularity p (J. M. Ziman, "Electrons and
  Phonons" (1960), Ch. 11):  1/tau_l = (1 - p)/(1 + p) |v_l| / L.  Boundary-limited conductivity of a 2D Debye
  solid: kappa = (3 zeta(3) / 2 pi) L_eff T^2 sum_s 1/c_s   (casimir_kappa_2d), the T^d law.
* ThreePhononChannel  anharmonic three-phonon scattering from cubic bond-stretching force constants
      V3 = sum_cells sum_bonds (lambda_b / 6) s_b^3,     s_b = e_b . (u_j(R) - u_i(0))   (cubic_bonds; FPU-alpha bonds)
  Normal coordinates u_lb = sum_lambda e_b(lambda) e^{i k.R_l} X_lambda / sqrt(N m_b), X = (a + a^dag_{-lambda})/sqrt(2w),
  give V3 = (1/6 sqrt N) sum Delta(k + k' + k'') Psi(lambda, lambda', lambda'') X X' X'' with the vertex
      Psi(lambda, lambda', lambda'') = sum_b lambda_b f_b(lambda) f_b(lambda') f_b(lambda''),
      f_b(k, s) = e_b . [e_j(k, s) e^{i k.R_b} / sqrt(m_j) - e_i(k, s) / sqrt(m_i)],   f_b(-lambda) = f_b(lambda)^*,
  the Fourier transform of the cubic force constants contracted with e/sqrt(m) (phono3py: Phi_{lambda lambda'
  lambda''} = Psi / (6 sqrt N) / sqrt(8 w w' w''); A. Togo, L. Chaput and I. Tanaka, PRB 91, 094306 (2015)).
  Golden rule (Togo et al. 2015; Srivastava, "The Physics of Phonons" (1990), Ch. 6):
      1/tau_lambda = (pi / 8N) sum_{k' s' s''} |Psi(lambda, -lambda', -lambda'')|^2 / (w w' w'')
                     x [(1 + n' + n'') delta(w - w' - w'') + 2 (n' - n'') delta(w + w' - w'')],   k'' = k - k' (+ G).
  The linearized collision operator is built from the ordered decay triples (a -> b + c) with weight
      A_abc = (pi / 4N) |Psi|^2 / (w_a w_b w_c) delta(w_a - w_b - w_c),   B = A / (8 s_a s_b s_c),  s = sinh(w / 2T),
  -dn/dt = Omega phi (n = n0 + n0(n0 + 1) phi) with Omega = sum_processes B (e_a - e_b - e_c)(e_a - e_b - e_c)^T:
  symmetric and positive semi-definite (L. Chaput, PRL 110, 265506 (2013): the 1/sinh form, equal to the Bose
  factors n_a (1 + n_b)(1 + n_c) on the energy shell).  Its diagonal / n0(n0 + 1) is the single-mode rate above.
  Normal (G = 0) and umklapp (G != 0) processes are labelled with the Wigner-Seitz-folded momenta (odd N avoids grid
  points on the zone boundary, where the label is ambiguous): processes = 'normal', 'umklapp' or 'all'.
  Energy conservation is a Gaussian of width sigma; the 1/sinh weights need sigma < T / 3 or so (off the shell they
  differ from the Bose factors by e^{(w_a - w_b - w_c)/2T}).

FLEXURAL (OUT-OF-PLANE) PHONONS  (directions 'xyz' or 'z')
-------------------------------
A flat two-dimensional crystal is symmetric under the reflection z -> -z, so its force constants never couple an odd
number of out-of-plane displacements: the harmonic modes split into in-plane (x, y) and flexural (z: ZA, ZO) modes,
and every anharmonic process has an even number of flexural phonons (L. Lindsay, D. A. Broido and N. Mingo, PRB 82,
115427 (2010), LBM below: the selection rule that makes ZA phonons dominate kappa of graphene).
* Bending (flexural_blocks): the zz force constants of the lattice Laplacian squared on the square lattice,
  k_zz = 8 kappa, -2 kappa, -kappa on the shells |R| = 1, sqrt 2, 2:  m omega_ZA^2 = kappa (4 - 2 cos k_x - 2 cos k_y)^2,
  so omega_ZA = sqrt(kappa/m) k^2 at small k (rotational invariance: no k^2 term in omega^2; LBM; the quadratic ZA
  branch of a membrane, Landau and Lifshitz, Theory of Elasticity, Sec. 25).
* Anharmonic coupling (membrane_bonds): the length of a bond to second order in the displacements,
  delta r = e.(u_j - u_i) + (u_j^z - u_i^z)^2 / 2r, in the energy (k_L/2) delta r^2 of a central spring gives the cubic
  term (k_L / 2r) s_b (dz_b)^2: one stretching factor and two flexural factors, the lowest flexural anharmonicity of
  a flat membrane (geometric nonlinearity).  With z_b(k, s) = z.[e_j e^{i k.R_b}/sqrt(m_j) - e_i/sqrt(m_i)] the vertex
  of V3 = sum_b g_b s_b dz_b^2 in the normalization of the module text is
      Psi_z(1, 2, 3) = 2 sum_b g_b [f_b(1) z_b(2) z_b(3) + z_b(1) f_b(2) z_b(3) + z_b(1) z_b(2) f_b(3)],
  added to the stretching vertex (ThreePhononTriples(..., flexural=membrane_bonds(...))).  Processes with one or three
  flexural phonons vanish identically (f = 0 on flexural modes, z = 0 on in-plane modes): ZA + ZA <-> LA/TA and
  ZA + LA/TA <-> ZA are the allowed ones.  A model with z displacements only (directions 'z') has no three-phonon
  processes at all.

THERMAL CONDUCTIVITY  (thermal_conductivity; 2D, per unit area: kappa in units of k_B [omega], hbar = k_B = 1)
--------------------
      kappa_ab = sum_l m_l (-dn0/dw)_l w_l v_la psi_lb,     C psi_b = (w / T) v_b,
* 'rta'  psi = tau (w/T) v with the Matthiessen rate (relaxation-time approximation; also lifetimes.Lifetimes(...)
  .conductivity(T, 'heat', full=False));
* 'full' the linearized Boltzmann equation in its symmetric form  Omega~ y = S (w/T) v,  S_l = sqrt(m_l/mbar)/(2 s_l),
  Omega~ = S C S^-1 (exactly symmetric for the three-phonon channel; the elastic and diagonal channels are symmetrized);
  Cholesky, or the pseudo-inverse when exact zero modes exist (normal processes alone conserve crystal momentum:
  then kappa is infinite and inf is returned);
* 'callaway'  J. Callaway, Phys. Rev. 113, 1046 (1959), with mode-resolved rates (P. B. Allen, PRB 88, 144302 (2013)):
  normal processes relax towards the drifting distribution psi^D = q . beta (crystal momentum q),
      psi = (X v + Gamma_N q . beta) / Gamma_C,   Gamma_C = Gamma_N + Gamma_R,
      sum_l m_l w_l q_l Gamma_N (psi_l - q_l . beta) = 0   (normal processes conserve crystal momentum),
  so kappa = kappa_RTA(Gamma_C) + the drift term; Gamma_N -> 0 gives the RTA, Gamma_N -> inf the drift limit
  (drift_conductivity(offdiagonal=False)).  Callaway relaxes the resistive processes towards equilibrium; the full
  solution keeps what they give back to the drift (an umklapp process loses only G), so in the drift limit it tends
  to drift_conductivity(offdiagonal=True).  The relaxation-time approximation treats normal processes as resistive
  and underestimates kappa when they dominate; the full solution needs no such model.

COUPLED PROBLEMS (phonon drag)
------------------------------
collision_matrix(states, channels, T, method) returns the phonon block Sigma = diag(m n0 (n0 + 1)) C of a coupled
linearized Boltzmann problem ('full', 'callaway' with the momentum-restoring normal term, or 'rta'), the form used by
engines.electron_phonon.LatticeDrag2D (electron-phonon and magnon-phonon drag with lattice phonons).

Note: lifetimes.Lifetimes.solve symmetrizes m C, which holds for elastic channels only; for the inelastic
three-phonon channel use thermal_conductivity (Lifetimes .rates(), .total_rate() and RTA conductivities are fine).

LARGE GRIDS (engines.linalg)
----------------------------
A three-phonon operator couples a mode only to the modes its triples reach inside the Gaussian window (10-25 % of the
pairs on the test grids), so from linalg.SPARSE_MIN modes on symmetric_operator and thermal_conductivity work with
CSR matrices assembled in blocks of triples (ThreePhononTriples.matrix(..., sparse=True)), and the full solve is a
Jacobi-preconditioned conjugate-gradient solve (relative residual 1e-13; a stall, e.g. the zero modes of normal
processes alone, falls back to the dense eigen-decomposition).  collision_matrix stays dense unless sparse=True or
None is asked (LatticeDrag2D does).  The enumeration of the triples runs over the initial momenta in parallel
(workers; identical triples in the same order).
"""
import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.special import zeta

from . import linalg as LA

from .lifetimes import Channel, States, minus_df0, shell as _lt_shell

_IDX = {"x": 0, "y": 1, "z": 2}


# ====================================================================== harmonic dynamics
class Dynamics:
    """Dynamical matrix of a phonon model (models.phonons.build_phonons) in the lattice gauge."""

    def __init__(self, model):
        ex = model.extra
        if "force_blocks" not in ex:
            raise ValueError("Dynamics: a phonon model of models.phonons.build_phonons is needed")
        self.lattice = lat = model.lattice
        self.masses = np.asarray(ex["masses"], float)
        self.directions = ex.get("displacements", "xyz")
        self.comp = [_IDX[c] for c in self.directions]
        self.nd = nd = len(self.comp)
        n = lat.n
        self.n_sites, self.d = n, n * nd
        Phi = {}
        for i, j, n1, n2, X in ex["force_blocks"]:
            for R, a, b, Y in (((int(n1), int(n2)), i, j, X), ((0, 0), i, i, -X)):     # acoustic sum rule
                Phi.setdefault(R, np.zeros((n, n, 3, 3)))[a, b] += Y
        sq = np.sqrt(np.outer(self.masses, self.masses))
        self.R, self.Dmats = [], []
        for R, F in Phi.items():
            D = np.zeros((self.d, self.d))
            for i in range(n):
                for j in range(n):
                    D[i * nd:(i + 1) * nd, j * nd:(j + 1) * nd] = F[i, j][np.ix_(self.comp, self.comp)] / sq[i, j]
            self.R.append(lat.R(*R)); self.Dmats.append(D)
        self.R = np.array(self.R); self.Dmats = np.array(self.Dmats)

    def D(self, k):
        k = np.atleast_2d(np.asarray(k, float))
        ph = np.exp(1j * k @ self.R.T)                                      # (P, nR)
        return np.einsum("pr,rij->pij", ph, self.Dmats)

    def dD(self, k, a):
        k = np.atleast_2d(np.asarray(k, float))
        ph = 1j * self.R[:, a][None, :] * np.exp(1j * k @ self.R.T)
        return np.einsum("pr,rij->pij", ph, self.Dmats)

    def modes(self, k):
        """omega (P, d) ascending, e (P, d, d) polarization vectors (columns), v (P, d, 2) group velocities."""
        k = np.atleast_2d(np.asarray(k, float))
        w2, e = np.linalg.eigh(self.D(k))
        scale = max(1.0, float(np.max(np.abs(w2))))
        if np.any(w2 < -1e-9 * scale):
            raise ValueError("Dynamics: negative omega^2 (unstable lattice)")
        om = np.sqrt(np.clip(w2, 0.0, None))
        v = np.zeros(om.shape + (2,))
        for a in (0, 1):
            Va = np.einsum("pis,pij,pjs->ps", np.conj(e), self.dD(k, a), e).real
            with np.errstate(divide="ignore", invalid="ignore"):
                v[..., a] = np.where(om > 0, Va / (2 * np.where(om > 0, om, 1.0)), 0.0)
        return om, e, v

    def omega_max(self, N=64):
        u = np.arange(N) / N
        U1, U2 = np.meshgrid(u, u, indexing="ij")
        k = (U1[..., None] * self.lattice.b1 + U2[..., None] * self.lattice.b2).reshape(-1, 2)
        return float(np.max(self.modes(k)[0]))

    def fold(self, k):
        """Wigner-Seitz representative of every k (P, 2): k - G with the shortest length."""
        k = np.atleast_2d(np.asarray(k, float))
        b1, b2 = self.lattice.b1, self.lattice.b2
        G = np.array([n1 * b1 + n2 * b2 for n1 in range(-2, 3) for n2 in range(-2, 3)])
        # reduce first to the parallelogram, then pick the nearest G
        A = np.array([b1, b2]).T
        c = np.linalg.solve(A, k.T).T
        k0 = k - np.floor(c + 0.5) @ np.array([b1, b2])
        d = np.linalg.norm(k0[:, None, :] - G[None], axis=2)
        return k0 - G[np.argmin(d + 1e-12 * np.arange(len(G))[None, :], axis=1)]


def _states(dyn, k, m, mode, sigma, omega_min, cutoff=5.0, energy=None):
    om, e, v = dyn.modes(k)
    omega_min = 1e-7 * max(1.0, float(np.max(om))) if omega_min is None else float(omega_min)
    ik, s = np.nonzero(om > omega_min)
    P, d = len(ik), dyn.d
    st = States(k=k[ik], band=s, E=om[ik, s], v=v[ik, s], u=e[ik, :, s], w=np.zeros((P, 2, d)),
                R=np.zeros((P, d, d)), r=np.zeros((P, 2)), m=np.broadcast_to(np.asarray(m, float), (P,)).copy(),
                stats="bose", mode=mode, sigma=sigma, cutoff=cutoff, energy=energy)
    st.ik, st.cell_area = ik, dyn.lattice.cell_area
    st.q = dyn.fold(st.k)                                      # crystal momentum (first Brillouin zone)
    return st, om, e


def grid_states(dyn, N, sigma, cutoff=5.0, omega_min=None):
    """All modes of the Gamma-centred N x N grid k = (i1 b1 + i2 b2)/N (closed under k + k'), Gaussian energy delta
    of width sigma.  The acoustic modes at Gamma (omega = 0) are left out.  m = 1/(N^2 A_c)."""
    N = int(N)
    u = np.arange(N) / N
    U1, U2 = np.meshgrid(u, u, indexing="ij")
    lat = dyn.lattice
    k = (U1[..., None] * lat.b1 + U2[..., None] * lat.b2).reshape(-1, 2)
    st, om, e = _states(dyn, k, 1.0 / (N * N * lat.cell_area), "grid", sigma, omega_min, cutoff)
    st.N, st.grid_omega, st.grid_e, st.grid_k = N, om, e, k
    st.grid = (N, N, st.ik, st.band)
    return st


def box_states(dyn, K, n, sigma=None, cutoff=5.0):
    """Modes on the midpoints of an n x n Cartesian grid of the box [-K, K]^2 around Gamma (Gamma itself excluded):
    low temperatures need k ~ T / c only.  m = (2K/n)^2 / (2 pi)^2.  Not closed under k + k' (no three-phonon)."""
    x = -K + (np.arange(n) + 0.5) * 2 * K / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    k = np.c_[X.ravel(), Y.ravel()]
    st, _, _ = _states(dyn, k, (2 * K / n) ** 2 / (2 * np.pi) ** 2, "grid", sigma or 1.0, None, cutoff)
    return st


def shell_states(dyn, omega, branch, n_phi=256, k_max=np.pi, center=(0.0, 0.0)):
    """States on the contour omega_branch(k) = omega (exact angular quadrature; the measure m contains
    delta(omega_k - omega), m = kappa dphi / ((2 pi)^2 |v . n|)).  branch: an index or a list of indices."""
    st = _lt_shell(dyn.D, omega ** 2, branch, n_phi=n_phi, dH=dyn.dD, center=center, k_max=k_max, stats="bose")
    w = np.sqrt(st.E)
    out = States(k=st.k, band=st.band, E=w, v=st.v / (2 * w[:, None]), u=st.u, w=st.w, R=st.R, r=st.r,
                 m=st.m * 2 * omega, stats="bose", mode="shell", energy=omega)
    out.cell_area = dyn.lattice.cell_area
    out.q = dyn.fold(out.k)
    return out


# ====================================================================== mass disorder (Tamura)
def isotope_g(masses, abundances):
    """Tamura's mass-variance parameter g = sum_i f_i (1 - m_i / mbar)^2, mbar = sum_i f_i m_i."""
    m = np.asarray(masses, float); f = np.asarray(abundances, float) / np.sum(abundances)
    mbar = float(f @ m)
    return float(f @ (1 - m / mbar) ** 2)


class TamuraChannel(Channel):
    """Mass-disorder (isotope) scattering, Tamura PRB 27, 858 (1983).  g: one value or one per site."""

    def __init__(self, dyn, g, name="isotopes", chunk=2048):
        self.name, self.chunk = name, int(chunk)
        g = np.broadcast_to(np.asarray(g, float), (dyn.n_sites,))
        self.g, self.nd, self.cell_area = g.copy(), dyn.nd, dyn.lattice.cell_area

    def _overlap(self, ua, ub):
        """sum_b g_b |e_b(a)^* . e_b(b)|^2  (len(a), len(b))."""
        out = 0.0
        for b, gb in enumerate(self.g):
            if gb:
                sl = slice(b * self.nd, (b + 1) * self.nd)
                out = out + gb * np.abs(np.conj(ua[:, sl]) @ ub[:, sl].T) ** 2
        return out if np.ndim(out) else np.zeros((len(ua), len(ub)))

    def _kernel_rows(self, st, idx):
        if st.mode == "shell":
            return np.ones((len(idx), st.P))
        x = st.E[idx, None] - st.E[None, :]
        s = st.sigma
        return np.where(np.abs(x) < st.cutoff * s, np.exp(-0.5 * (x / s) ** 2) / (np.sqrt(2 * np.pi) * s), 0.0)

    def _rows(self, st, idx):
        return 0.5 * np.pi * self.cell_area * np.outer(st.E[idx], st.E) * self._overlap(st.u[idx], st.u) \
            * self._kernel_rows(st, idx)

    def pair_rates(self, states):
        return self._rows(states, np.arange(states.P))

    rows_with_diagonal = True               # pair_rates_rows are exact rows (lifetimes.Channel.rates)

    def pair_rates_rows(self, states, idx):
        """Rows idx of the pair rates (lifetimes.Channel.sparse_operator builds the CSR operator from them)."""
        return self._rows(states, np.asarray(idx))

    def factors(self, states):
        """Real factors (L, R) of the pair rates, W_ll' = K_ll' sum_q L_lq R_l'q (engines.matrix_free): one group
        (pi/2) A_c g_b E_l E_l' |e_b(l)^* . e_b(l')|^2 per site b."""
        from .matrix_free import hermitian_factors
        Ls, Rs = [], []
        for b, gb in enumerate(self.g):
            if gb:
                sl = slice(b * self.nd, (b + 1) * self.nd)
                L, R = hermitian_factors(np.conj(states.u[:, sl]), states.u[:, sl])
                Ls.append(0.5 * np.pi * self.cell_area * gb * states.E[:, None] * L)
                Rs.append(states.E[:, None] * R)
        if not Ls:
            return np.zeros((states.P, 0)), np.zeros((states.P, 0))
        return np.concatenate(Ls, axis=1), np.concatenate(Rs, axis=1)

    def rates(self, states):
        out = np.empty(states.P)
        for i0 in range(0, states.P, self.chunk):
            idx = np.arange(i0, min(i0 + self.chunk, states.P))
            out[idx] = self._rows(states, idx) @ states.m
        return out


def tamura_debye_2d(omega, g, cell_area, velocities):
    """Low-frequency Tamura rate of a monatomic 2D lattice with isotropic in-plane sound velocities c_s:
    1/tau = (pi/2) g omega^2 DOS(omega)/2,  DOS = A_c omega/(2 pi) sum_s 1/c_s^2  ->  (g A_c/8) omega^3 sum_s 1/c_s^2."""
    return g * cell_area / 8 * np.asarray(omega, float) ** 3 * float(np.sum(1.0 / np.asarray(velocities) ** 2))


# ====================================================================== boundary (Casimir)
class BoundaryScattering(Channel):
    """Casimir boundary scattering 1/tau = (1 - p)/(1 + p) |v| / L (p: specularity of the surfaces)."""

    def __init__(self, L, specularity=0.0, name="boundary"):
        if not 0 <= specularity < 1:
            raise ValueError("specularity p must be in [0, 1)")
        self.L, self.p, self.name = float(L), float(specularity), name

    def rates(self, states):
        return (1 - self.p) / (1 + self.p) * np.linalg.norm(states.v, axis=1) / self.L

    def operator(self, states):
        return np.diag(self.rates(states))

    def sparse_operator(self, states, workers=None):
        return sp.diags(self.rates(states), format="csr")


def casimir_kappa_2d(T, L, velocities, specularity=0.0):
    """Boundary-limited kappa_xx of an isotropic 2D Debye solid (per unit area, k_B = hbar = 1):
    sum_s int d^2k/(2 pi)^2 C(w) v_x^2 L_eff/c_s = (3 zeta(3)/2 pi) L_eff T^2 sum_s 1/c_s,  L_eff = L (1+p)/(1-p)."""
    Leff = L * (1 + specularity) / (1 - specularity)
    return 3 * zeta(3) / (2 * np.pi) * Leff * np.asarray(T, float) ** 2 * float(np.sum(1.0 / np.asarray(velocities)))


# ====================================================================== three-phonon scattering
def cubic_bonds(lattice, shells):
    """Cubic bond-stretching constants on neighbour shells, every physical bond once: {shell: lambda} ->
    [(i, j, n1, n2, lambda)]  (V3 = sum lambda s^3 / 6 per bond)."""
    out = []
    for sh, lam in dict(shells).items():
        for i, j, n1, n2, _ in lattice.shell(int(sh)):
            if (i < j) or (i == j and (n1 > 0 or (n1 == 0 and n2 > 0))):
                out.append((int(i), int(j), int(n1), int(n2), float(lam)))
    return out


def flexural_blocks(lattice, kappa):
    """Bending force constants (zz blocks) of a one-site square lattice: k_zz = 8 kappa, -2 kappa, -kappa on the
    shells 1, 2, 3 (module text), so that m omega_ZA^2 = kappa (4 - 2 cos k_x - 2 cos k_y)^2.  Returns blocks for
    models.phonons.build_phonons (both ends of every bond, as lattice.shell lists them); add the in-plane springs."""
    from ..models.phonons import spring_block
    if lattice.n != 1 or abs(np.dot(lattice.a1, lattice.a2)) > 1e-12 or \
            abs(np.linalg.norm(lattice.a1) - np.linalg.norm(lattice.a2)) > 1e-12:
        raise NotImplementedError("flexural_blocks: one-site square lattice")
    out = []
    for sh, kz in ((1, 8.0 * kappa), (2, -2.0 * kappa), (3, -1.0 * kappa)):
        for i, j, n1, n2, d in lattice.shell(sh):
            out.append((i, j, n1, n2, spring_block(d, kZ=kz)))
    return out


def membrane_bonds(lattice, shells):
    """Cubic flexural (membrane) couplings g_b = k_L / (2 r_b) of central springs k_L on neighbour shells, every
    physical bond once: {shell: k_L} -> [(i, j, n1, n2, g)]  (V3 = sum g s dz^2 per bond; module text)."""
    out = []
    for i, j, n1, n2, lam in cubic_bonds(lattice, shells):
        r = np.linalg.norm(lattice.bond_vector(i, j, n1, n2))
        out.append((i, j, n1, n2, lam / (2.0 * r)))
    return out


def _bond_projection(dyn, bonds, k, e, axis):
    """n_b . [e_j(k, s) e^{i k.R_b}/sqrt(m_j) - e_i(k, s)/sqrt(m_i)] with n_b = axis(bond vector) -> (nb, P, d)."""
    lat, nd = dyn.lattice, dyn.nd
    k = np.atleast_2d(k)
    out = np.zeros((len(bonds), len(k), dyn.d), complex)
    for ib, (i, j, n1, n2, _) in enumerate(bonds):
        eb = axis(lat.bond_vector(i, j, n1, n2))[dyn.comp]
        ej = np.einsum("a,pas->ps", eb, e[:, j * nd:(j + 1) * nd, :])
        ei = np.einsum("a,pas->ps", eb, e[:, i * nd:(i + 1) * nd, :])
        ph = np.exp(1j * k @ lat.R(n1, n2))
        out[ib] = ej * ph[:, None] / np.sqrt(dyn.masses[j]) - ei / np.sqrt(dyn.masses[i])
    return out


def flexural_factors(dyn, bonds, k, e):
    """z_b(k, s) = z . [e_j(k, s) e^{i k.R_b}/sqrt(m_j) - e_i(k, s)/sqrt(m_i)] -> (n_bonds, P, d); zero without
    z displacements."""
    if "z" not in dyn.directions:
        return np.zeros((len(bonds), len(np.atleast_2d(k)), dyn.d), complex)
    return _bond_projection(dyn, bonds, k, e, lambda d: np.array([0.0, 0.0, 1.0]))


def bond_factors(dyn, bonds, k, e):
    """f_b(k, s) = e_b . [e_j(k, s) e^{i k.R_b}/sqrt(m_j) - e_i(k, s)/sqrt(m_i)]  ->  (n_bonds, P, d).  A model
    with out-of-plane displacements only ('z') has f = 0 (no bond stretching to first order)."""
    if "x" not in dyn.directions or "y" not in dyn.directions:
        if dyn.directions == "z":
            return np.zeros((len(bonds), len(np.atleast_2d(k)), dyn.d), complex)
        raise NotImplementedError("three-phonon bond stretching needs both in-plane displacements ('xy' or 'xyz')")
    lat, nd = dyn.lattice, dyn.nd
    k = np.atleast_2d(k)
    out = np.zeros((len(bonds), len(k), dyn.d), complex)
    for ib, (i, j, n1, n2, _) in enumerate(bonds):
        d = lat.bond_vector(i, j, n1, n2)
        eb = np.zeros(3); eb[:2] = d / np.linalg.norm(d)
        eb = eb[dyn.comp]
        ej = np.einsum("a,pas->ps", eb, e[:, j * nd:(j + 1) * nd, :])
        ei = np.einsum("a,pas->ps", eb, e[:, i * nd:(i + 1) * nd, :])
        ph = np.exp(1j * k @ lat.R(n1, n2))
        out[ib] = ej * ph[:, None] / np.sqrt(dyn.masses[j]) - ei / np.sqrt(dyn.masses[i])
    return out


def cubic_vertex(dyn, bonds, ks, branches, conjugate=(False, False, False), flexural=None):
    """Psi = sum_b lambda_b f_b(1) f_b(2) f_b(3) for three modes (k_i, s_i) (f^* where conjugate[i]), plus the
    membrane vertex Psi_z of the flexural bonds (membrane_bonds; module text) when given."""
    lam = np.array([b[4] for b in bonds])
    out = lam.astype(complex)
    fs, zs = [], []
    for kq, s, c in zip(ks, branches, conjugate):
        om, e, _ = dyn.modes(np.atleast_2d(kq))
        f = bond_factors(dyn, bonds, np.atleast_2d(kq), e)[:, 0, s]
        out = out * (np.conj(f) if c else f)
        if flexural:
            ff = bond_factors(dyn, flexural, np.atleast_2d(kq), e)[:, 0, s]
            zz = flexural_factors(dyn, flexural, np.atleast_2d(kq), e)[:, 0, s]
            fs.append(np.conj(ff) if c else ff); zs.append(np.conj(zz) if c else zz)
    total = complex(out.sum())
    if flexural:
        g = np.array([b[4] for b in flexural])
        total += complex(np.sum(2 * g * (fs[0] * zs[1] * zs[2] + zs[0] * fs[1] * zs[2] + zs[0] * zs[1] * fs[2])))
    return total


def _log2sinh(x):
    """log(2 sinh(x/2)), x > 0."""
    return 0.5 * x + np.log(-np.expm1(-x))


class ThreePhononTriples:
    """Every ordered decay triple (a -> b + c) of grid_states with k_a = k_b + k_c (+ G) inside the Gaussian energy
    window, its weight A_abc (module text; frequency units) and its umklapp label.  T independent: build once."""

    def __init__(self, states, dyn, bonds, sigma=None, cutoff=None, flexural=None, workers=None):
        """workers: processes of the enumeration over the initial momenta (None: parallel.workers(); the triples are
        identical to the serial ones, in the same order)."""
        if not hasattr(states, "N"):
            raise ValueError("three-phonon scattering needs grid_states (a Gamma-centred grid closed under k + k')")
        self.states, self.dyn, self.bonds = states, dyn, list(bonds)
        self.flexural = list(flexural) if flexural else []
        N = states.N; Nq = N * N
        sigma = states.sigma if sigma is None else float(sigma)
        cutoff = states.cutoff if cutoff is None else float(cutoff)
        self.sigma, self.Nq = sigma, Nq
        om, e, k = states.grid_omega, states.grid_e, states.grid_k
        F = bond_factors(dyn, self.bonds, k, e)                               # (nb, Nq, d)
        lam = np.array([b[4] for b in self.bonds], float)
        if self.flexural:                                                     # membrane vertex (module text)
            Ff = bond_factors(dyn, self.flexural, k, e)
            Zf = flexural_factors(dyn, self.flexural, k, e)
            gf = 2.0 * np.array([b[4] for b in self.flexural], float)
        index = -np.ones((Nq, dyn.d), int)
        index[states.ik, states.band] = np.arange(states.P)
        kf = dyn.fold(k)
        i1, i2 = np.divmod(np.arange(Nq), N)
        tol = 1e-8 * np.linalg.norm(dyn.lattice.b1)
        pref = np.pi / (4 * Nq)
        it = np.int32 if states.P < 2 ** 31 - 1 else np.int64

        def one(a):
            """Triples (a, b, c) of the initial momentum a (all branches): (L_a, L_b, L_c, A, umklapp) or None."""
            c = ((i1[a] - i1) % N) * N + (i2[a] - i2) % N                  # k_c = k_a - k_b
            psi = np.einsum("b,bs,bpt,bpu->pstu", lam, F[:, a, :], np.conj(F), np.conj(F[:, c, :]))
            if self.flexural:
                Zb, Zc, Fb, Fc = np.conj(Zf), np.conj(Zf[:, c, :]), np.conj(Ff), np.conj(Ff[:, c, :])
                psi = psi + np.einsum("b,bs,bpt,bpu->pstu", gf, Ff[:, a, :], Zb, Zc) \
                    + np.einsum("b,bs,bpt,bpu->pstu", gf, Zf[:, a, :], Fb, Zc) \
                    + np.einsum("b,bs,bpt,bpu->pstu", gf, Zf[:, a, :], Zb, Fc)
            wa, wb, wc = om[a][None, :, None, None], om[:, None, :, None], om[c][:, None, None, :]
            delta = wa - wb - wc
            mask = (np.abs(delta) < cutoff * sigma) & (index[a][None, :, None, None] >= 0) \
                & (index[:, None, :, None] >= 0) & (index[c][:, None, None, :] >= 0)
            if not mask.any():
                return None
            p, s, t, u = np.nonzero(mask)
            g = np.exp(-0.5 * (delta[p, s, t, u] / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
            A = pref * np.abs(psi[p, s, t, u]) ** 2 / (om[a, s] * om[p, t] * om[c[p], u]) * g
            G = kf[a] - kf[p] - kf[c[p]]
            return (index[a, s].astype(it), index[p, t].astype(it), index[c[p], u].astype(it), A,
                    np.linalg.norm(G, axis=1) > tol)

        def block(sl):
            return [r for r in (one(a) for a in range(sl.start, sl.stop)) if r is not None]
        nw = LA.workers(None) if workers is None else max(1, int(workers))
        nparts = 1 if nw <= 1 else min(Nq, 8 * nw)
        from ..parallel import split
        found = [r for part in LA.pmap(block, [split(Nq, nparts, i) for i in range(nparts)], workers=nw)
                 for r in part]
        cat = lambda j, dt: np.concatenate([r[j] for r in found]).astype(dt, copy=False) if found else np.zeros(0, dt)
        self.a, self.b, self.c = cat(0, it), cat(1, it), cat(2, it)
        self.A, self.umklapp = cat(3, float), cat(4, bool)

    def select(self, processes):
        if processes == "all":
            return np.ones(len(self.A), bool)
        if processes == "normal":
            return ~self.umklapp
        if processes == "umklapp":
            return self.umklapp.copy()
        raise ValueError("processes must be 'all', 'normal' or 'umklapp'")

    def _entries(self, T, processes, symmetric, chunk=None):
        """Rows, columns and values of C (symmetric=False) or Omega~ = S C S^-1 (symmetric=True); with chunk, a
        generator over blocks of `chunk` triples (bounded memory: six entries of 20 bytes per triple)."""
        sel = np.flatnonzero(self.select(processes))
        ls = _log2sinh(self.states.E / T)

        def part(sl):
            a, b, c, A = self.a[sl], self.b[sl], self.c[sl], self.A[sl]
            base = -(ls[a] + ls[b] + ls[c])
            rows, cols, vals = [], [], []
            # (row, column, coefficient): decay seen from a, coalescence b + c -> a seen from b
            for r, cc, coef in ((a, a, 0.5), (a, b, -0.5), (a, c, -0.5), (b, b, 1.0), (b, c, 1.0), (b, a, -1.0)):
                ex = base + (ls[r] + ls[cc] if symmetric else 2 * ls[r])
                rows.append(r); cols.append(cc); vals.append(coef * A * np.exp(ex))
            return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        if chunk is None:
            return part(sel)
        return (part(sel[i:i + chunk]) for i in range(0, len(sel), chunk))

    def matrix(self, T, processes="all", symmetric=False, sparse=False, chunk=2_000_000):
        """C (symmetric=False) or Omega~ (symmetric=True) at T: dense (sparse=False, the default), CSR (True), or
        automatic (None: CSR from linalg.SPARSE_MIN states).  Assembled in blocks of `chunk` triples."""
        P = self.states.P
        if LA.want_sparse(P, sparse):
            return LA.accumulate(self._entries(T, processes, symmetric, chunk), P, True)
        M = np.zeros((P, P))
        for r, c, v in self._entries(T, processes, symmetric, chunk):
            np.add.at(M, (r, c), v)
        return M

    def rates(self, T, processes="all"):
        """Single-mode relaxation rates C_ll (= the diagonal of Omega / n0(n0 + 1)).  A coalescence b + b -> a of two
        equal phonons enters twice (it changes n_b by two), as in the diagonal of the collision matrix."""
        sel = self.select(processes)
        a, b, c, A = self.a[sel], self.b[sel], self.c[sel], self.A[sel]
        ls = _log2sinh(self.states.E / T)
        out = np.zeros(self.states.P)
        np.add.at(out, a, 0.5 * A * np.exp(ls[a] - ls[b] - ls[c]))
        np.add.at(out, b, np.where(b == c, 2.0, 1.0) * A * np.exp(ls[b] - ls[a] - ls[c]))
        return out


class ThreePhononChannel(Channel):
    """Three-phonon scattering at temperature T on the states of `triples` ('normal', 'umklapp' or 'all'
    processes; scale multiplies the rates, i.e. lambda^2).  at(T) gives the channel at another temperature."""
    inelastic = True

    def __init__(self, triples, T=None, processes="all", scale=1.0, name=None):
        self.triples, self.T, self.processes, self.scale = triples, T, processes, float(scale)
        self.name = name or f"three-phonon ({processes})"

    def at(self, T):
        return ThreePhononChannel(self.triples, T, self.processes, self.scale, self.name)

    def _check(self, states):
        if states is not self.triples.states:
            raise ValueError("ThreePhononChannel: use the states its triples were built on")
        if self.T is None:
            raise ValueError("ThreePhononChannel: give the temperature (channel.at(T))")

    def rates(self, states):
        self._check(states)
        return self.scale * self.triples.rates(self.T, self.processes)

    def operator(self, states):
        self._check(states)
        return self.scale * self.triples.matrix(self.T, self.processes, symmetric=False)

    def sparse_operator(self, states, workers=None):
        self._check(states)
        return self.scale * self.triples.matrix(self.T, self.processes, symmetric=False, sparse=True)

    def symmetric_operator(self, states, T=None, sparse=False):
        self._check(states)
        return self.scale * self.triples.matrix(self.T, self.processes, symmetric=True, sparse=sparse)


def three_phonon_channels(states, dyn, bonds, T=None, sigma=None, flexural=None):
    """{'normal': ..., 'umklapp': ...} channels sharing one set of triples (flexural: membrane_bonds)."""
    tr = ThreePhononTriples(states, dyn, bonds, sigma, flexural=flexural)
    return {"normal": ThreePhononChannel(tr, T, "normal", name="normal"),
            "umklapp": ThreePhononChannel(tr, T, "umklapp", name="umklapp")}


# ====================================================================== thermal conductivity
def _at(channels, T):
    if not isinstance(channels, dict):
        channels = {getattr(c, "name", f"channel{i}"): c for i, c in enumerate(channels)}
    return {n: (c.at(T) if hasattr(c, "at") else c) for n, c in channels.items()}


def _similarity(states, T):
    """S_l = sqrt(m_l / mbar) / (2 sinh(w_l / 2T)):  Omega~ = S C S^-1 is symmetric."""
    return np.sqrt(states.m / np.mean(states.m)) * np.exp(-_log2sinh(states.E / T))


def symmetric_operator(states, channels, T, sparse=None):
    """Omega~ = S (sum_c C^c) S^-1 of all channels at temperature T (exactly symmetric for the three-phonon channel,
    symmetrized for the others).  sparse: None (CSR from linalg.SPARSE_MIN states on), True (CSR) or False (dense)."""
    chs = _at(channels, T)
    S = _similarity(states, T)
    if not LA.want_sparse(states.P, sparse):
        out = np.zeros((states.P, states.P))
        for ch in chs.values():
            if hasattr(ch, "symmetric_operator"):
                out += ch.symmetric_operator(states)
            else:
                C = np.asarray(ch.operator(states), float)
                M = S[:, None] * C / S[None, :]
                out += 0.5 * (M + M.T)
        return out
    out = sp.csr_matrix((states.P, states.P))
    for ch in chs.values():
        if hasattr(ch, "symmetric_operator"):
            out = out + ch.symmetric_operator(states, sparse=True)
        else:
            C = ch.sparse_operator(states) if hasattr(ch, "sparse_operator") else sp.csr_matrix(ch.operator(states))
            out = out + LA.symmetrize(LA.scale(C, left=S, right=1.0 / S))
    return out.tocsr()


def _solve_symmetric(Om, B, rtol=1e-12):
    """y with Om y = B for a symmetric positive semi-definite Om (dense or CSR); inf columns when B overlaps an exact
    zero mode (engines.linalg.solve_psd)."""
    return LA.solve_psd(Om, B, rtol)


def _rates(states, chs):
    return {n: np.asarray(c.rates(states), float) for n, c in chs.items()}


def _rta_psi(X, v, rate):
    v2 = np.sum(v ** 2, axis=1)
    if np.any((rate <= 0) & (v2 > 0)):
        warnings.warn("modes with zero scattering rate and nonzero velocity: kappa is infinite")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v2[:, None] > 0, (X / rate)[:, None] * v, 0.0)


def thermal_conductivity(states, channels, T, method="full", normal=("normal",), sparse=None, matrix_free=False,
                         workers=None):
    """Lattice thermal conductivity tensor kappa_ab (per unit area) at temperature T.
    channels: {name: channel} (channels with .at(T) are taken at T).  method 'rta', 'full' or 'callaway'
    (normal: the names of the momentum-conserving channels).  sparse: the operator format of 'full' (None:
    automatic, engines.linalg).  matrix_free=True: 'full' without storing Omega~ (engines.matrix_free: the
    three-phonon entries recomputed from the triples at every product, Tamura from its factors; needs momentum-
    relaxing processes, a conserved current raises RuntimeError)."""
    chs = _at(channels, T)
    st = states
    w = minus_df0("bose", st.E, T)
    Q, X = st.E, st.E / T
    if method == "rta":
        psi = _rta_psi(X, st.v, sum(_rates(st, chs).values()))
    elif method == "full":
        S = _similarity(st, T)
        if matrix_free:
            from .matrix_free import phonon_symmetric_solve
            y = phonon_symmetric_solve(st, chs, T, S[:, None] * X[:, None] * st.v, workers=workers)
        else:
            y = _solve_symmetric(symmetric_operator(st, chs, T, sparse), S[:, None] * X[:, None] * st.v)
        psi = y / S[:, None]
    elif method == "callaway":
        psi = _callaway_psi(st, _rates(st, chs), T, normal)
    else:
        raise ValueError("method must be 'rta', 'full' or 'callaway'")
    infinite = np.any(~np.isfinite(psi), axis=0)                  # a conserved current: kappa diverges
    psi = np.where(np.isfinite(psi), psi, 0.0)
    kappa = np.einsum("l,la,lb->ab", st.m * w * Q, st.v, psi)
    kappa[:, infinite] = np.inf
    return kappa


def _callaway_psi(st, rates, T, normal):
    w = minus_df0("bose", st.E, T)
    X = st.E / T
    GN = sum((r for n, r in rates.items() if n in normal), np.zeros(st.P))
    GR = sum((r for n, r in rates.items() if n not in normal), np.zeros(st.P))
    GC = GN + GR
    psi0 = _rta_psi(X, st.v, GC)
    if not np.any(GN > 0):
        return psi0
    q = st.q
    mw = st.m * w
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(GC > 0, GN / GC, 0.0)
    M = np.einsum("l,la,lc->ac", mw * f * GR, q, q)
    Nm = np.einsum("l,la,lb->ab", mw * f * X, q, st.v)
    beta = np.linalg.solve(M, Nm)                                          # (2, 2): beta_c for the force b
    return psi0 + f[:, None] * (q @ beta)


def callaway_conductivity(states, channels, T, normal=("normal",)):
    return thermal_conductivity(states, channels, T, "callaway", normal)


def drift_conductivity(states, resistive_channels, T, offdiagonal=True):
    """The limit of dominant normal processes: the distribution is the drifting one, psi = q . beta, and the
    resistive processes fix beta through the crystal-momentum balance
        M beta = Nm,   Nm_ab = sum_l m w q_a (w/T) v_b,   kappa_ab = sum_l m w w v_a (q . beta)_b,
    offdiagonal=True:  M_ac = sum_l m w q_a (C_R q_c)_l  with the full resistive operator (the exact limit of the
                       linearized Boltzmann equation when q_x, q_y are the only odd conserved quantities of the normal
                       processes; a U process loses only its G: q.Omega.q = sum B G^2);
    offdiagonal=False: M_ac = sum_l m w q_a q_c Gamma_R  (resistive processes relax to equilibrium: the limit of the
                       Callaway model, which ignores what the resistive processes give back to the drift)."""
    chs = _at(resistive_channels, T)
    st = states
    w = minus_df0("bose", st.E, T)
    X = st.E / T
    if offdiagonal:
        S = _similarity(st, T)
        Sq = S[:, None] * st.q
        M = np.mean(st.m) / T * Sq.T @ symmetric_operator(st, chs, T) @ Sq
    else:
        GR = sum(_rates(st, chs).values())
        M = np.einsum("l,la,lc->ac", st.m * w * GR, st.q, st.q)
    Nm = np.einsum("l,la,lb->ab", st.m * w * X, st.q, st.v)
    beta = np.linalg.solve(M, Nm)
    return np.einsum("l,la,lb->ab", st.m * w * st.E, st.v, st.q @ beta)


def heat_capacity(states, T):
    """Phonon heat capacity per unit area sum_l m_l w_l^2 (-dn0/dw)_l / T (k_B = 1)."""
    return float(np.sum(states.m * states.E ** 2 * minus_df0("bose", states.E, T) / T))


# ====================================================================== the phonon block of a coupled (drag) problem
class CallawayOperator:
    """Sigma = diag(d) - Y M^-1 Y^T with M = q^T Y (collision_matrix(..., 'callaway', structured=True)): the diagonal d =
    m w Gamma_C and the rank-k (k = 2: crystal momentum) momentum-restoring term, stored as factors (Y, M^-1 Y^T).
    Products X -> Sigma X cost O(P k); diagonal(), toarray() (the dense matrix, as collision_matrix builds it),
    linear_operator() (a matrix_free.OperatorForm for LinearBoltzmann(..., mode='matrix_free')), shape, @."""

    def __init__(self, d, Y=None, q=None):
        self.d = np.asarray(d, float)
        self.shape = (len(self.d), len(self.d))
        if Y is None:
            self.Y = self.Z = None
        else:
            self.Y = np.asarray(Y, float)
            self.Z = np.linalg.solve(np.asarray(q, float).T @ self.Y, self.Y.T)          # M^-1 Y^T  (k, P)

    def matmat(self, X):
        X = np.asarray(X)
        one = X.ndim == 1
        X2 = X.reshape(self.shape[0], -1)
        out = self.d[:, None] * X2
        if self.Y is not None:
            out = out - self.Y @ (self.Z @ X2)
        return out[:, 0] if one else out

    def __matmul__(self, X):
        return self.matmat(X)

    def diagonal(self):
        if self.Y is None:
            return self.d.copy()
        return self.d - np.einsum("lk,kl->l", self.Y, self.Z)

    def toarray(self):
        out = np.diag(self.d)
        if self.Y is not None:
            out -= self.Y @ self.Z
        return out

    def linear_operator(self):
        from .matrix_free import OperatorForm
        return OperatorForm(self.matmat, self.diagonal())


def collision_matrix(states, channels, T, method="full", normal=("normal",), sparse=False, structured=False):
    """The phonon collision operator in the symmetric form of a coupled linearized Boltzmann problem,
        Sigma = diag(m n0 (n0 + 1)) C,     phi.Sigma.phi = sum_l m_l n0_l (n0_l + 1) phi_l (C phi)_l,
    (n = n0 + n0 (n0 + 1) phi; the measure of engines.electron_phonon.LatticeDrag2D and engines.interspecies), with
      'full'      C of all channels at T: Sigma = mbar S Omega~ S, S of _similarity (exactly symmetric for the
                  three-phonon channel; elastic and diagonal channels symmetrized as in symmetric_operator);
      'callaway'  the Callaway operator with the momentum-restoring normal term (J. Callaway, Phys. Rev. 113, 1046
                  (1959); module text): C psi = Gamma_C psi - Gamma_N q . beta[psi],
                  beta = M^-1 sum_l m w Gamma_N q psi,  M = sum_l m w Gamma_N q q^T  (w = n0 (n0 + 1)),
                  i.e. Sigma = diag(m w Gamma_C) - (m w Gamma_N q) M^-1 (m w Gamma_N q)^T: symmetric, positive
                  semi-definite, and Sigma q = diag(m w Gamma_R) q (normal processes conserve crystal momentum);
                  the rates of the channels named in `normal` are Gamma_N, the others Gamma_R;
      'rta'       diag(m w sum of the rates).
    states: phonon States (stats 'bose'; their crystal momentum states.q, else states.k).
    sparse: False (dense, the default), True (CSR) or None (CSR from linalg.SPARSE_MIN states); 'callaway' is dense
    in any case (its momentum-restoring term has rank 2 but fills the matrix).
    structured=True ('callaway', 'rta'): the operator diag(m w Gamma_C) - Y M^-1 Y^T, Y = m w Gamma_N q, as a
    CallawayOperator (diagonal + rank-2 factors, O(P) memory, products in O(P k)): equal to the dense matrix to round-off
    (tests), for time_dependent.LinearBoltzmann(..., mode='matrix_free') and large grids."""
    chs = _at(channels, T)
    st = states
    w = T * minus_df0("bose", st.E, T)                          # n0 (n0 + 1)
    mw = st.m * w
    use = LA.want_sparse(st.P, sparse)
    if method == "full":
        if not chs:
            return sp.csr_matrix((st.P, st.P)) if use else np.zeros((st.P, st.P))
        S = _similarity(st, T)
        Om = symmetric_operator(st, chs, T, use)
        if use:
            return LA.scale(Om, left=float(np.mean(st.m)) * S, right=S)
        return float(np.mean(st.m)) * S[:, None] * Om * S[None, :]
    rates = _rates(st, chs)
    if method == "rta":
        if structured:
            return CallawayOperator(mw * sum(rates.values(), np.zeros(st.P)), None, None)
        return LA.diag_matrix(mw * sum(rates.values(), np.zeros(st.P)), use)
    if method != "callaway":
        raise ValueError("method must be 'full', 'callaway' or 'rta'")
    GN = sum((r for n, r in rates.items() if n in normal), np.zeros(st.P))
    GC = sum(rates.values(), np.zeros(st.P))
    if structured:
        return CallawayOperator(mw * GC, (mw * GN)[:, None] * getattr(st, "q", st.k) if np.any(GN > 0) else None,
                                getattr(st, "q", st.k))
    out = np.diag(mw * GC)
    if np.any(GN > 0):
        q = getattr(st, "q", st.k)
        Y = (mw * GN)[:, None] * q
        out -= Y @ np.linalg.solve(q.T @ Y, Y.T)
    return out
