"""
Ab initio phonon transport of a three-dimensional crystal from harmonic and cubic force constants
(inputs.phonopy.AnharmonicCrystal, e.g. load_phono3py): three-phonon, isotope and boundary scattering on a
Monkhorst-Pack grid, the relaxation-time approximation (RTA), the full linearized Boltzmann equation, the mean-free-
path accumulation and the transient-grating response of engines.spacetime / experiments.transient_grating.

SI units: frequencies omega in rad/s, velocities in m/s, rates in 1/s, conductivities in W/(m K).

GRID AND SYMMETRY
-----------------
Gamma-centred grid q = (m / N) . (b_1, b_2, b_3), m_i = 0..N_i - 1, in the lattice gauge of AnharmonicCrystal, where
D(q + G) = D(q) and e(-q) = e(q)^*: the modes are computed on one point of every pair (q, -q) and the partner gets
the complex-conjugate vectors and the opposite velocities, so that the three-phonon vertex of a mode at -q is the
complex conjugate of the one at q exactly (also inside degenerate multiplets).  The crystal point group is found
from the lattice metric and the atom positions (rotations W of the reduced coordinates, any fractional
translation); a wave vector transforms as k -> W^-T k.  The RTA rates are computed on the irreducible points (point
group + time reversal) and copied to their stars (rates averaged over degenerate modes first, as phono3py does).

THREE-PHONON SCATTERING
-----------------------
With the vertex V(1, 2, 3) of inputs.phonopy (q_1 + q_2 + q_3 = G; eigenvectors at q_2 and q_3 as they are) the
equilibrium rate of a process a + b -> c (omega_a + omega_b = omega_c) is, in the symmetric form of L. Chaput,
PRL 110, 265506 (2013),
    P_abc = (hbar pi / 4 N) |V|^2 / (omega_a omega_b omega_c) delta(omega_a + omega_b - omega_c) / (8 s_a s_b s_c),
s = sinh(hbar omega / 2 k_B T); on the energy shell 1 / (8 s_a s_b s_c) = n_a n_b (n_c + 1).  The linearized collision
operator for n = n0 + n0 (n0 + 1) psi,  dn/dt = -Omega psi, is
    Omega = sum_processes P (e_a + e_b - e_c)(e_a + e_b - e_c)^T,
symmetric and positive semidefinite, its diagonal / n0 (n0 + 1) the single-mode rate (up to the processes in which a
mode meets itself, weight 1/N, which Omega counts with their stoichiometry)
    1/tau_l = (1/N) [ sum_+ Gamma^+ + (1/2) sum_- Gamma^- ],
    Gamma^+ = (hbar pi / 4) (n' - n'') |V^+|^2 / (w w' w'') delta(w + w' - w''),
    Gamma^- = (hbar pi / 4) (n' + n'' + 1) |V^-|^2 / (w w' w'') delta(w - w' - w''),
the golden-rule rates of W. Li, J. Carrete, N. A. Katcho and N. Mingo, CPC 185, 1747 (2014), Eqs. 6-8, and of
A. Togo, L. Chaput and I. Tanaka, PRB 91, 094306 (2015), Eq. 9 (the two forms coincide on the shell).  Row l of
Omega (mode l at q_1, q_2 over the grid, q_3 = -q_1 - q_2):
    plus  l + (q_2 s_2) -> (-q_3 s_3):   Omega_ll += P,  Omega_{l, q_2 s_2} += P,   Omega_{l, -q_3 s_3} -= P;
    minus l -> (-q_2 s_2) + (-q_3 s_3):  Omega_ll += P/2, Omega_{l, -q_2 s_2} -= P/2, Omega_{l, -q_3 s_3} -= P/2
(ordered pairs: every decay appears twice).  Normal and umklapp processes are told apart by G = q_1 + q_2 + q_3
with every q folded into the Wigner-Seitz cell (ambiguous on the zone boundary).
Delta function: a Gaussian, either of fixed width sigma (THz, of nu = omega / 2 pi, as phono3py's --sigma) or
adaptive (Li et al. 2014, Eq. 12: sigma^2 = (a^2 / 12) sum_i [(v' - v'') . b_i / N_i]^2), here with the rotational
average sum_i b_i b_i^T / N_i^2 -> (sum_i |b_i|^2 / 3 N_i^2) 1 (so that the widths, and the rates, are invariant under
the point group) and symmetrized over the three pairs of the process (the mean of the three squared widths) so
that Omega stays exactly symmetric, with a floor sigma_min; cut at 5 sigma.

ISOTOPES AND BOUNDARIES
-----------------------
Mass disorder (S. Tamura, PRB 27, 858 (1983); Li et al. 2014, Eq. 10): the elastic process l <-> l' with
    P_ll' = (pi / 2N) omega omega' sum_i g_i |e_i(l)^* . e_i(l')|^2 delta(omega - omega') / (4 s s'),
    1/tau_l = (pi omega^2 / 2N) sum_l' delta(omega - omega') sum_i g_i |e_i^* . e_i'|^2   (on the shell),
g_i = sum_s f_s (1 - m_s / mbar)^2 (inputs.phonopy.isotope_g; natural Si: SILICON_ISOTOPES, g = 2.0e-4), adaptive
width from the two velocities.  Boundaries (Casimir): 1/tau = |v| / L, diagonal.

THERMAL CONDUCTIVITY
--------------------
Heat capacity of a mode c_l = k_B (x/2)^2 / sinh^2(x/2), x = hbar omega / k_B T.
    RTA:   kappa_ab = (1 / N V) sum_l c_l v_a v_b tau_l;
    full:  Omega y_b = n0 (n0 + 1) x v_b,   kappa_ab = (k_B / N V) sum_l x_l n0 (n0 + 1) v_a y_b
(the linearized Boltzmann equation of the psi variable; RTA is the diagonal of Omega), solved by conjugate gradients
in the Jacobi-scaled form (Omega is singular along the energy pattern; the drive is orthogonal to it).
Mean free paths Lambda_l = |v_l| tau_l; accumulation kappa(Lambda) = sum_{Lambda_l < Lambda} c v^2 tau / 3 / N V
(K. Esfarjani, G. Chen and H. T. Stokes, PRB 84, 085204 (2011), Eq. 21; isotropic average, = kappa_xx summed over a
cubic grid).

SPACE-TIME FORM (engines.spacetime, experiments.transient_grating)
------------------------------------------------------------------
Variable phi_l = delta T_l (mode temperature, n = n0 + (dn0/dT) delta T_l): W = diag(c) / N V (J / m^3 K),
    C = (k_B / N V) diag(x) Omega diag(x)       (full),      C = conserving_relaxation(W, 1/tau, 'number')   (RTA),
the energy-conserving relaxation-time operator of C. Hua and A. J. Minnich, PRB 89, 094302 (2014) in the RTA case.
The Gaussian broadening violates energy conservation of every process by ~sigma; with conserve_energy the full
operator is replaced by Pi^T C Pi, Pi = 1 - 1 W^T / sum W (W-orthogonal projection: uniform delta T is then an exact
zero mode; the size of the correction is reported).  Membranes: the Fuchs-Sondheimer reduction of every mean free
path (experiments.transient_grating.fuchs_sondheimer, as there) as an extra diagonal resistive rate.
For the energy-conserving RTA operator the quasi-static transient-grating response has a closed form (Sherman-
Morrison; ttg_kappa_eff_rta): with g_l = 1 / (Gamma_l + i q v_l),
    chi(q) = sum w g + (sum w Gamma g)^2 / sum w Gamma i q v g,   kappa_eff(q) = C^2 / (q^2 Re chi),
equal to SpaceTimeBoltzmann.effective_diffusion x C at every q and cheap on dense grids (10^5 modes).  The
Fuchs-Sondheimer + suppression-function estimate of J. A. Johnson et al., PRL 110, 025901 (2013), SM Eq. S12
(kappa_eff = sum_l kappa_l S_l A(q Lambda_l S_l), A of Maznev, Johnson and Nelson, PRB 84, 195206 (2011)) is
ttg_kappa_eff_johnson.

PARALLEL
--------
Rows of Omega (grid points q_1) are independent: they run on parallel.pmap (workers=None: parallel.workers()), each
with single-threaded BLAS, so the results are identical for any number of workers.

NOT INCLUDED: four-phonon scattering, temperature-renormalized (anharmonic) frequencies, non-analytic (LO-TO)
correction for polar crystals, the tetrahedron method (Gaussian broadening only).
"""
import itertools
import math

import numpy as np

from ..units import HBAR, KB
from ..inputs.phonopy import AnharmonicCrystal, EV_J, SI_MASS_AMU  # noqa: F401  (re-exported for users)

__all__ = ["MPGrid", "point_group", "PhononBTE", "ttg_kappa_eff_rta", "ttg_kappa_eff_johnson", "fuchs_sondheimer_rates"]

# |V|^2 in (eV/A^3)^2 / amu^3 -> J^2 / (m^6 kg^3)
_V2_SI = (EV_J / 1e-30) ** 2 / SI_MASS_AMU ** 3


# ====================================================================== grid and symmetry
class MPGrid:
    """Gamma-centred Monkhorst-Pack grid of N (int or 3 ints): integer points m (Nq, 3), reduced k = m / N."""

    def __init__(self, N):
        self.N = np.array([N] * 3 if np.isscalar(N) else N, int)
        self.m = np.array(list(itertools.product(*[range(n) for n in self.N])), int)
        self.n = len(self.m)
        self.k = self.m / self.N
        self.neg = self.index(-self.m)

    def index(self, m):
        m = np.asarray(m, int) % self.N
        return (m[..., 0] * self.N[1] + m[..., 1]) * self.N[2] + m[..., 2]


def point_group(crystal, tol=1e-5):
    """Rotations W (3x3 integers acting on reduced coordinates, x -> W x + t for some t) of the crystal point group:
    lattice metric preserved and atoms (with equal masses) mapped onto atoms."""
    A = crystal.lattice
    G = A @ A.T
    frac = crystal.positions @ np.linalg.inv(A)
    out = []
    for c in itertools.product((-1, 0, 1), repeat=9):
        W = np.array(c, float).reshape(3, 3)
        if abs(abs(np.linalg.det(W)) - 1) > 1e-8 or not np.allclose(W.T @ G @ W, G, atol=tol * np.max(G)):
            continue
        y = frac @ W.T
        ok = False
        for j in range(len(frac)):
            t = frac[j] - y[0]
            d = (y + t)[:, None, :] - frac[None, :, :]
            d -= np.round(d)
            match = np.all(np.abs(d) < tol, axis=2) & np.isclose(crystal.masses[:, None], crystal.masses[None, :])
            if np.all(match.any(axis=1)):
                ok = True
                break
        if ok:
            out.append(W.astype(int))
    return out


def _irreducible(grid, rotations):
    """(representatives, rep (Nq,) the representative of every point) under the point group and time reversal."""
    Winv = [np.round(np.linalg.inv(W).T).astype(int) for W in rotations]     # k -> W^-T k
    rep = -np.ones(grid.n, int)
    reps = []
    for a in range(grid.n):
        if rep[a] >= 0:
            continue
        reps.append(a)
        for M in Winv:
            mm = (M @ grid.m[a])
            for s in (1, -1):
                x = s * mm
                if np.all(np.mod(x * 1.0, 1) == 0):
                    b = int(grid.index(x))
                    if rep[b] < 0:
                        rep[b] = a
        rep[a] = a
    return np.array(reps, int), rep


def _ws_fold(q, recip):
    """Shortest representative q + G (Cartesian) of every q over the 125 nearest reciprocal vectors."""
    G = np.array(list(itertools.product(range(-2, 3), repeat=3)), float) @ recip
    c = q[:, None, :] + G[None, :, :]
    return c[np.arange(len(q)), np.argmin(np.linalg.norm(c, axis=2), axis=1)]


def _map(func, items, workers):
    from .spacetime import _map as stmap
    return stmap(func, items, workers)


# ====================================================================== the Boltzmann equation of the crystal
class PhononBTE:
    """
    Phonons of an AnharmonicCrystal on the grid `mesh` with three-phonon, isotope and boundary scattering (module
    text).  isotopes: None, a number g (every atom) or a list per atom, or [(abundance, mass)] for every atom alike;
    boundary: Casimir length L (m) or None; sigma: fixed Gaussian width in THz (of nu) or None for the adaptive one
    (scale `scalebroad`, floor sigma_min_THz); nu_cut_THz: modes below are left out (acoustic modes at Gamma).
    """

    def __init__(self, crystal, mesh, isotopes=None, boundary=None, sigma=None, scalebroad=1.0, sigma_min_THz=1e-3,
                 nu_cut_THz=1e-2, workers=None, chunk=512):
        from ..inputs.phonopy import isotope_g
        self.crystal = crystal
        self.grid = MPGrid(mesh)
        self.N = self.grid.n
        self.nb = crystal.n_modes
        self.workers = workers
        self.chunk = int(chunk)
        self.volume = crystal.volume * 1e-30                                 # m^3
        self.q = self.grid.k @ crystal.recip                                 # 1/A
        self.sigma = None if sigma is None else 2 * np.pi * float(sigma) * 1e12
        self.scalebroad = float(scalebroad)
        self.sigma_min = 2 * np.pi * float(sigma_min_THz) * 1e12
        self.boundary = boundary
        if isotopes is None:
            g = np.zeros(crystal.n_atoms)
        elif np.isscalar(isotopes):
            g = np.full(crystal.n_atoms, float(isotopes))
        elif len(isotopes) and isinstance(isotopes[0], (tuple, list)):
            g = np.full(crystal.n_atoms, isotope_g(isotopes))
        else:
            g = np.asarray(isotopes, float)
        self.g = g
        self._modes()
        self.omega_cut = 2 * np.pi * nu_cut_THz * 1e12
        self.valid = self.omega > self.omega_cut
        # reciprocal steps b_i / N_i (1/m) for the adaptive width
        steps = (crystal.recip * 1e10) / self.grid.N[:, None]
        self._step2 = float(np.sum(steps ** 2)) / 3.0                        # rotational average of sum_i (b_i/N_i) (b_i/N_i)^T
        self._ws = _ws_fold(self.q, crystal.recip)
        self._prep_vertex()
        self._cache = {}

    # ---------------------------------------------------------------- harmonic part on the grid
    def _modes(self):
        g = self.grid
        half = [a for a in range(g.n) if g.neg[a] >= a]                      # one of every (q, -q) pair
        om, e, v, vv = self.crystal.modes(self.q[half], products=True)
        n, nb = g.n, self.nb
        self.omega = np.zeros((n, nb))
        self.e = np.zeros((n, nb, nb), complex)
        self.v = np.zeros((n, nb, 3))
        self.vv = np.zeros((n, nb, 3, 3))
        for x, a in enumerate(half):
            self.omega[a], self.e[a], self.v[a], self.vv[a] = om[x], e[x], v[x], vv[x]
            b = g.neg[a]
            if b != a:
                self.omega[b], self.e[b], self.v[b], self.vv[b] = om[x], np.conj(e[x]), -v[x], vv[x]
        # self-conjugate points (-q = q + G): D(q) is real, the vectors must be real (e(-q) = e(q)^* = e(q)); the
        # velocities of standing waves vanish (vv keeps the gauge-invariant products)
        for a in np.flatnonzero(g.neg == np.arange(n)):
            D = np.real(self.crystal.dynamical_matrix(self.q[a][None, :])[0])
            _, er = np.linalg.eigh(0.5 * (D + D.T))
            self.e[a] = er.astype(complex)
            self.v[a] = 0.0

    def _prep_vertex(self):
        cr = self.crystal
        if cr.fc3 is None:
            self.A = None
            return
        n, nb = cr.n_atoms, self.nb
        # supercell atoms that carry cubic force constants (all for a full fc3; fewer after a cutoff)
        mag = np.max(np.abs(cr.fc3), axis=(3, 4, 5))
        act = np.flatnonzero((mag.max(axis=(0, 2)) > 0) | (mag.max(axis=(0, 1)) > 0))
        ns = len(act)
        sm = 1.0 / np.sqrt(cr.masses)
        self._act3, self._kap3, self._sm = act, cr.kappa3[act], sm
        self.A = self._A_of(self.q, self.e)
        F = np.transpose(cr.fc3[:, act][:, :, act], (0, 3, 1, 4, 2, 5)).reshape(n, 3, 3 * ns, 3 * ns)
        self.F = F * sm[:, None, None, None]

    def heat_capacity_modes(self, T):
        """c_l = k_B (x/2)^2 / sinh^2(x/2) (J/K per mode; zero for the excluded modes), shape (Nq, nb)."""
        x = HBAR * self.omega / (KB * T)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            c = KB * (x / 2) ** 2 / np.sinh(np.where(self.valid, x / 2, 1.0)) ** 2
        return np.where(self.valid, c, 0.0)

    def heat_capacity(self, T):
        """Volumetric heat capacity sum c / N V (J / m^3 K)."""
        return float(self.heat_capacity_modes(T).sum() / (self.N * self.volume))

    # ---------------------------------------------------------------- delta functions
    def _width(self, *vels):
        """Gaussian width of a process from the velocities of its modes (module text)."""
        if self.sigma is not None:
            return self.sigma
        acc = 0.0
        pairs = list(itertools.combinations(range(len(vels)), 2)) if len(vels) > 2 else [(0, None), (1, None)]
        for a, b in pairs:
            d = vels[a] - vels[b] if b is not None else vels[a]
            acc = acc + self._step2 * np.sum(d * d, axis=-1)
        s = self.scalebroad / math.sqrt(12.0) * np.sqrt(acc / len(pairs))
        return np.maximum(s, self.sigma_min)

    @staticmethod
    def _gauss(x, s):
        return np.where(np.abs(x) < 5 * s, np.exp(-0.5 * (x / s) ** 2) / (s * math.sqrt(2 * np.pi)), 0.0)

    def _A_of(self, q, e):
        """A[q, i, (j beta), s] = p_ij(q) e_s(kappa_j beta) / sqrt(m_j) (Nq, n, 3 n_s, nb) of the cubic vertex."""
        cr, n, nb = self.crystal, self.crystal.n_atoms, self.nb
        p3 = AnharmonicCrystal._phases(q, cr.R3[:, self._act3], cr.w3[:, self._act3])          # (Nq, n, ns)
        er = e.reshape(len(q), n, 3, nb) * self._sm[None, :, None, None]                     # e / sqrt(m)
        A = p3[:, :, :, None, None] * er[:, self._kap3][:, None, :, :, :]                     # (Nq, i, j, beta, s)
        return A.reshape(len(q), n, 3 * len(self._act3), nb)

    # ---------------------------------------------------------------- the row kernel
    def _vertex(self, a, q2, q3):
        """|V(q_1 s_1, q_2 s_2, q_3 s_3)|^2 (C, nb, nb, nb) in SI for the row point a and the chunk q2, q3."""
        return self._vertex_e(self.e[a], self.A[q2], self.A[q3])

    def _vertex_e(self, e1, A2, A3):
        """|V|^2 for the vectors e1 (nb, nb) of the row mode and the vertex factors A2, A3 (C, n, J, nb)."""
        n, nb = self.crystal.n_atoms, self.nb
        C = len(A2)
        V = np.zeros((C, nb, nb, nb), complex)
        for i in range(n):
            F1 = np.einsum("aJK,as->sJK", self.F[i], e1[3 * i:3 * i + 3])       # (nb, J, K)
            J = F1.shape[1]
            A3i = A3[:, i]                                                     # (C, K, s3)
            G = (F1.reshape(nb * J, J) @ np.transpose(A3i, (1, 0, 2)).reshape(J, C * nb)).reshape(nb, J, C, nb)
            Gt = np.transpose(G, (2, 1, 0, 3)).reshape(C, J, nb * nb)          # (c, J, s1 s3)
            X = np.matmul(np.transpose(A2[:, i], (0, 2, 1)), Gt)               # (c, s2, s1 s3)
            V += np.transpose(X.reshape(C, nb, nb, nb), (0, 2, 1, 3))
        return (np.abs(V) ** 2) * _V2_SI

    def _row(self, a, T, full, processes):
        """Rates (dict of (nb,) arrays, 1/s) of the modes at grid point a and, if full, the row block of Omega
        (nb, N, nb) restricted to `processes` ('all', 'normal', 'umklapp')."""
        g, nb, N = self.grid, self.nb, self.N
        x = HBAR * self.omega / (KB * T)
        with np.errstate(over="ignore"):
            sh = np.where(self.valid, np.sinh(np.where(self.valid, x / 2, 1.0)), np.inf)
        w1, v1, s1 = self.omega[a], self.v[a], sh[a]
        ok1 = self.valid[a]
        out = {k: np.zeros(nb) for k in ("normal", "umklapp", "isotope", "boundary")}
        row = np.zeros((nb, N, nb)) if full else None
        tiny = 1e-300
        if self.A is not None and np.any(ok1):
            K = HBAR * np.pi / (4.0 * N)
            # |V(1, 2, 3)|^2 = |V(1, 3, 2)|^2 (s_2 <-> s_3): the vertex is computed for q_2 <= q_3 only
            allq3 = g.index(-g.m[a][None, :] - g.m)
            half = np.flatnonzero(np.arange(N) <= allq3)
            for start in range(0, len(half), self.chunk):
                q2c = half[start:start + self.chunk]
                q3c = allq3[q2c]
                V2c = self._vertex(a, q2c, q3c)
                lt = q2c < q3c
                q2 = np.concatenate([q2c, q3c[lt]])
                q3 = np.concatenate([q3c, q2c[lt]])
                V2 = np.concatenate([V2c, np.transpose(V2c[lt], (0, 1, 3, 2))])
                w2, w3 = self.omega[q2], self.omega[q3]
                vv1 = v1[None, :, None, None, :]
                vv2 = self.v[q2][:, None, :, None, :]
                vv3 = self.v[q3][:, None, None, :, :]
                ok = (ok1[None, :, None, None] & self.valid[q2][:, None, :, None] & self.valid[q3][:, None, None, :])
                den = w1[None, :, None, None] * w2[:, None, :, None] * w3[:, None, None, :]
                ss = s1[None, :, None, None] * sh[q2][:, None, :, None] * sh[q3][:, None, None, :]
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    base = np.where(ok, K * V2 / np.maximum(den, tiny) / (8.0 * ss), 0.0)
                G = self._ws[a][None, :] + self._ws[q2] + self._ws[q3]
                normal = (np.linalg.norm(G, axis=1) < 1e-6)[:, None, None, None]
                # minus: a -> (-q2) + (-q3); physical velocities v1, -v2, -v3
                sm = self._width(vv1, -vv2, -vv3)
                Pm = base * self._gauss(w1[None, :, None, None] - w2[:, None, :, None] - w3[:, None, None, :], sm)
                # plus: a + (q2) -> (-q3); physical velocities v1, v2, -v3
                sp = self._width(vv1, vv2, -vv3)
                Pp = base * self._gauss(w1[None, :, None, None] + w2[:, None, :, None] - w3[:, None, None, :], sp)
                dN = 0.5 * np.where(normal, Pm, 0).sum(axis=(0, 2, 3)) + np.where(normal, Pp, 0).sum(axis=(0, 2, 3))
                dT = 0.5 * Pm.sum(axis=(0, 2, 3)) + Pp.sum(axis=(0, 2, 3))
                out["normal"] += dN
                out["umklapp"] += dT - dN
                if full:
                    if processes == "normal":
                        Pm, Pp = np.where(normal, Pm, 0.0), np.where(normal, Pp, 0.0)
                    elif processes == "umklapp":
                        Pm, Pp = np.where(normal, 0.0, Pm), np.where(normal, 0.0, Pp)
                    row[:, g.neg[q2], :] -= 0.5 * np.transpose(Pm.sum(axis=3), (1, 0, 2))
                    row[:, g.neg[q3], :] -= 0.5 * np.transpose(Pm.sum(axis=2), (1, 0, 2))
                    row[:, q2, :] += np.transpose(Pp.sum(axis=3), (1, 0, 2))
                    row[:, g.neg[q3], :] -= np.transpose(Pp.sum(axis=2), (1, 0, 2))
                    row[np.arange(nb), a, np.arange(nb)] += 0.5 * Pm.sum(axis=(0, 2, 3)) + Pp.sum(axis=(0, 2, 3))
        if np.any(self.g > 0) and np.any(ok1):
            q2 = np.arange(N)
            e2 = self.e.reshape(N, self.crystal.n_atoms, 3, nb)
            e1 = self.e[a].reshape(self.crystal.n_atoms, 3, nb)
            ov = np.einsum("ias,qiat->qist", np.conj(e1), e2)                 # (q, atom, s1, s2)
            M = np.einsum("i,qist->qst", self.g, np.abs(ov) ** 2)
            sw = self._width(v1[None, :, None, :], self.v[q2][:, None, :, :])
            ok = ok1[None, :, None] & self.valid[:, None, :]
            P = np.where(ok, (np.pi / (2.0 * N)) * w1[None, :, None] * self.omega[:, None, :] * M
                         * self._gauss(w1[None, :, None] - self.omega[:, None, :], sw)
                         / (4.0 * s1[None, :, None] * sh[:, None, :]), 0.0)
            P[a, np.arange(nb), np.arange(nb)] = 0.0                          # self term cancels in Omega
            out["isotope"] += P.sum(axis=(0, 2))
            if full:
                row[:, :, :] -= np.transpose(P, (1, 0, 2))
                row[np.arange(nb), a, np.arange(nb)] += P.sum(axis=(0, 2))
        if self.boundary is not None:
            pb = np.where(ok1, np.linalg.norm(v1, axis=1) / self.boundary / (4.0 * s1 ** 2), 0.0)
            out["boundary"] += pb
            if full:
                row[np.arange(nb), a, np.arange(nb)] += pb
        conv = np.where(ok1, 4.0 * np.where(ok1, s1, 0.0) ** 2, 0.0)          # Omega_ll -> 1/tau = Omega / n(n+1)
        rates = {k: val * conv for k, val in out.items()}
        return rates, row

    # ---------------------------------------------------------------- RTA
    def rates(self, T, symmetry=True):
        """Single-mode rates (1/s) on the whole grid: dict(normal, umklapp, isotope, boundary, total), each (Nq, nb);
        computed on the irreducible points (symmetry=True) and copied to their stars; degenerate modes averaged."""
        key = ("rates", float(T), bool(symmetry))
        if key in self._cache:
            return self._cache[key]
        if symmetry and len(set(self.grid.N.tolist())) == 1:              # the point group maps a uniform grid
            reps, rep = _irreducible(self.grid, self._rotations())
        else:
            reps, rep = np.arange(self.N), np.arange(self.N)
        res = _map(lambda a: self._row(a, T, False, "all")[0], list(reps), self.workers)
        out = {k: np.zeros((self.N, self.nb)) for k in ("normal", "umklapp", "isotope", "boundary")}
        tab = {k: np.array([r[k] for r in res]) for k in out}
        pos = {int(a): x for x, a in enumerate(reps)}
        for k in out:
            tab[k] = np.array([self._degenerate_average(int(a), t) for a, t in zip(reps, tab[k])])
            out[k] = tab[k][[pos[int(r)] for r in rep]]
        out["total"] = sum(out[k] for k in ("normal", "umklapp", "isotope", "boundary"))
        out["n_irreducible"] = len(reps)
        self._cache[key] = out
        return out

    def _degenerate_average(self, a, r, tol=1e-5):
        w = self.omega[a]
        r = np.array(r, float)
        scale = max(float(np.max(np.abs(w))), 1e-300)
        s = 0
        while s < self.nb:
            t = s + 1
            while t < self.nb and abs(w[t] - w[s]) < tol * scale:
                t += 1
            r[s:t] = r[s:t].mean()
            s = t
        return r

    # ---------------------------------------------------------------- states (grid, or grid refined around Gamma)
    def states(self, T, refine=None):
        """The phonon states of the RTA sums: dict(omega (M, nb), v (M, nb, 3), weight (M,) (Brillouin-zone
        fraction of each point), rates (dict of (M, nb)), valid (M, nb)).  refine=None: the grid (weight 1/N);
        refine=(n_sub, shells): the grid with the cells of Gamma and its first `shells` neighbour shells replaced by
        n_sub^3 sub-points each (refine_gamma)."""
        if refine is not None:
            return self.refine_gamma(T, *refine)
        r = self.rates(T)
        return dict(omega=self.omega, v=self.v, weight=np.full(self.N, 1.0 / self.N), valid=self.valid,
                    rates={k: r[k] for k in ("normal", "umklapp", "isotope", "boundary", "total")})

    def _capacity(self, omega, valid, T):
        x = HBAR * omega / (KB * T)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            c = KB * (x / 2) ** 2 / np.sinh(np.where(valid, x / 2, 1.0)) ** 2
        return np.where(valid, c, 0.0)

    def kappa_rta(self, T, rates=None, refine=None):
        """RTA conductivity tensor (3, 3) in W/(m K) (module text); rates: total rates on the grid (default: all
        channels); refine: see states."""
        st = self.states(T, refine)
        rt = st["rates"]["total"] if rates is None else rates
        ok = st["valid"] & (rt > 0)
        c = self._capacity(st["omega"], st["valid"], T) * st["weight"][:, None]
        tau = np.where(ok, 1.0 / np.where(ok, rt, 1.0), 0.0)
        k = np.einsum("qs,qsa,qsb->ab", c * tau, st["v"], st["v"]) / self.volume
        return self.symmetrize(k)

    # ---------------------------------------------------------------- refinement around Gamma
    def _offgrid_row(self, q1, T, cos, perm, a_self=None):
        """RTA rates (dict of (nb,), 1/s) of the modes at an off-grid point q1 (1/A) against the grid points q_2,
        q_3 = -q_1 - q_2 being the coset `cos` (dict om, v, A, ws, valid) in the order perm[q_2]; a_self: the grid index of
        q_1 when it is a grid point (its isotope self term is dropped, as in _row)."""
        N, nb = self.N, self.nb
        om1, e1, v1 = (x[0] for x in self.crystal.modes(q1[None, :]))
        ok1 = om1 > self.omega_cut
        x1 = HBAR * om1 / (KB * T)
        s1 = np.where(ok1, np.sinh(np.where(ok1, x1 / 2, 1.0)), np.inf)
        with np.errstate(over="ignore"):
            sh2 = np.where(self.valid, np.sinh(np.where(self.valid, HBAR * self.omega / (2 * KB * T), 1.0)), np.inf)
            sh3 = np.where(cos["valid"], np.sinh(np.where(cos["valid"], HBAR * cos["om"] / (2 * KB * T), 1.0)),
                           np.inf)
        out = {k: np.zeros(nb) for k in ("normal", "umklapp", "isotope", "boundary")}
        ws1 = _ws_fold(q1[None, :], self.crystal.recip)[0]
        K = HBAR * np.pi / (4.0 * N)
        for start in range(0, N, self.chunk):
            q2 = np.arange(start, min(N, start + self.chunk))
            k3 = perm[q2]
            V2 = self._vertex_e(e1, self.A[q2], cos["A"][k3])
            w2, w3 = self.omega[q2], cos["om"][k3]
            vv1 = v1[None, :, None, None, :]
            vv2 = self.v[q2][:, None, :, None, :]
            vv3 = cos["v"][k3][:, None, None, :, :]
            ok = ok1[None, :, None, None] & self.valid[q2][:, None, :, None] & cos["valid"][k3][:, None, None, :]
            den = om1[None, :, None, None] * w2[:, None, :, None] * w3[:, None, None, :]
            ss = s1[None, :, None, None] * sh2[q2][:, None, :, None] * sh3[k3][:, None, None, :]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                base = np.where(ok, K * V2 / np.maximum(den, 1e-300) / (8.0 * ss), 0.0)
            G = ws1[None, :] + self._ws[q2] + cos["ws"][k3]
            normal = (np.linalg.norm(G, axis=1) < 1e-6)[:, None, None, None]
            Pm = base * self._gauss(om1[None, :, None, None] - w2[:, None, :, None] - w3[:, None, None, :],
                                    self._width(vv1, -vv2, -vv3))
            Pp = base * self._gauss(om1[None, :, None, None] + w2[:, None, :, None] - w3[:, None, None, :],
                                    self._width(vv1, vv2, -vv3))
            dN = 0.5 * np.where(normal, Pm, 0).sum(axis=(0, 2, 3)) + np.where(normal, Pp, 0).sum(axis=(0, 2, 3))
            dT = 0.5 * Pm.sum(axis=(0, 2, 3)) + Pp.sum(axis=(0, 2, 3))
            out["normal"] += dN
            out["umklapp"] += dT - dN
        if np.any(self.g > 0):
            n = self.crystal.n_atoms
            ov = np.einsum("ias,qiat->qist", np.conj(e1.reshape(n, 3, nb)), self.e.reshape(N, n, 3, nb))
            M = np.einsum("i,qist->qst", self.g, np.abs(ov) ** 2)
            sw = self._width(v1[None, :, None, :], self.v[:, None, :, :])
            ok = ok1[None, :, None] & self.valid[:, None, :]
            P = np.where(ok, (np.pi / (2.0 * N)) * om1[None, :, None] * self.omega[:, None, :] * M
                         * self._gauss(om1[None, :, None] - self.omega[:, None, :], sw)
                         / (4.0 * s1[None, :, None] * sh2[:, None, :]), 0.0)
            if a_self is not None:
                P[a_self, np.arange(nb), np.arange(nb)] = 0.0
            out["isotope"] += P.sum(axis=(0, 2))
        if self.boundary is not None:
            out["boundary"] += np.where(ok1, np.linalg.norm(v1, axis=1) / self.boundary / (4.0 * s1 ** 2), 0.0)
        conv = np.where(ok1, 4.0 * np.where(ok1, s1, 0.0) ** 2, 0.0)
        return om1, {k: val * conv for k, val in out.items()}

    def refine_gamma(self, T, n_sub=3, shells=1):
        """States with the grid cells of Gamma and of its first `shells` neighbour shells replaced by n_sub^3 sub-points
        each (n_sub odd: a uniform (n_sub N)^3 grid inside those cells, the coarse point at the centre of its cell),
        weight 1 / (N n_sub^3).  The long-mean-free-path phonons near Gamma carry much of kappa and of the ballistic
        response but few grid points: their rates are computed at the sub-points against the coarse grid (q_3 on the
        fine grid, one coset of it per task), on the irreducible sub-points (point group + time reversal), in
        parallel.  Returns the dict of states (see states) plus n_fine, n_irreducible."""
        key = ("refine", float(T), int(n_sub), int(shells))
        if key in self._cache:
            return self._cache[key]
        g, cr = self.grid, self.crystal
        if len(set(g.N.tolist())) != 1 or n_sub % 2 == 0:
            raise ValueError("refine_gamma needs a uniform grid and an odd n_sub")
        Nc = int(g.N[0])
        Nf = Nc * n_sub
        r = np.linalg.norm(self._ws, axis=1)
        levels = np.unique(np.round(r, 8))
        sel = np.flatnonzero(r <= levels[min(shells, len(levels) - 1)] + 1e-8)
        h = (n_sub - 1) // 2
        D = np.array(list(itertools.product(range(-h, h + 1), repeat=3)), int)
        mc = np.round(self._ws[sel] @ np.linalg.inv(cr.recip) * Nc).astype(int)
        mf = (n_sub * mc[:, None, :] + D[None, :, :]).reshape(-1, 3)
        qf = (mf / Nf) @ cr.recip

        def fidx(m):
            m = np.mod(m, Nf)
            return (m[..., 0] * Nf + m[..., 1]) * Nf + m[..., 2]
        Winv = [np.round(np.linalg.inv(W).T).astype(int) for W in self._rotations()]
        images = np.stack([fidx(s * (mf @ M.T)) for M in Winv for s in (1, -1)])
        _, rep_of = np.unique(images.min(axis=0), return_inverse=True)
        reps = np.array([np.flatnonzero(rep_of == u)[0] for u in range(rep_of.max() + 1)])
        groups = {}
        for x in reps:
            groups.setdefault(tuple(np.mod(-mf[x], n_sub)), []).append(int(x))

        def task(item):
            d, members = item
            m3 = np.array(d)[None, :] + n_sub * g.m
            q3 = (m3 / Nf) @ cr.recip
            om, e, v = cr.modes(q3)
            cos = dict(om=om, v=v, A=self._A_of(q3, e), ws=_ws_fold(q3, cr.recip), valid=om > self.omega_cut)
            res = []
            for x in members:
                c0 = (-mf[x] - np.array(d)) // n_sub
                perm = g.index(c0[None, :] - g.m)
                on_grid = not np.any(np.mod(mf[x], n_sub))
                a_self = int(g.index(mf[x] // n_sub)) if on_grid else None
                om1, rt = self._offgrid_row(qf[x], T, cos, perm, a_self)
                res.append((x, om1, rt))
            return res
        parts = _map(task, sorted(groups.items()), self.workers)
        names = ("normal", "umklapp", "isotope", "boundary")
        tab = {}
        for part in parts:
            for x, om1, rt in part:
                tab[x] = {k: self._degenerate_average_w(om1, rt[k]) for k in names}
        om_f, _, v_f = cr.modes(qf)
        rep_point = reps[rep_of]
        fine_rates = {k: np.array([tab[int(p)][k] for p in rep_point]) for k in names}
        keep = np.setdiff1d(np.arange(self.N), sel)
        base = self.rates(T)
        out = dict(omega=np.concatenate([self.omega[keep], om_f]), v=np.concatenate([self.v[keep], v_f]),
                   weight=np.concatenate([np.full(len(keep), 1.0 / self.N),
                                          np.full(len(mf), 1.0 / (self.N * n_sub ** 3))]),
                   rates={k: np.concatenate([base[k][keep], fine_rates[k]]) for k in names},
                   n_fine=len(mf), n_irreducible=len(reps), replaced=sel)
        out["valid"] = out["omega"] > self.omega_cut
        out["rates"]["total"] = sum(out["rates"][k] for k in names)
        self._cache[key] = out
        return out

    def _degenerate_average_w(self, w, r, tol=1e-5):
        r = np.array(r, float)
        scale = max(float(np.max(np.abs(w))), 1e-300)
        s = 0
        while s < len(w):
            t = s + 1
            while t < len(w) and abs(w[t] - w[s]) < tol * scale:
                t += 1
            r[s:t] = r[s:t].mean()
            s = t
        return r

    def symmetrize(self, k):
        """(1/|G|) sum_R R k R^T over the Cartesian point-group rotations R = A^T W A^-T: removes the small
        anisotropy that the velocity basis of degenerate multiplets leaves on a grid (phono3py averages v v^T over
        the stars in the same way)."""
        A = self.crystal.lattice
        Rs = [A.T @ W @ np.linalg.inv(A.T) for W in self._rotations()]
        return sum(R @ k @ R.T for R in Rs) / len(Rs)

    def _rotations(self):
        if "rotations" not in self._cache:
            self._cache["rotations"] = point_group(self.crystal)
        return self._cache["rotations"]

    def mean_free_paths(self, T, rates=None):
        """Lambda_l = |v_l| tau_l (m), (Nq, nb) (zero for excluded modes)."""
        rt = self.rates(T)["total"] if rates is None else rates
        return np.where(self.valid & (rt > 0), np.linalg.norm(self.v, axis=2) / np.where(rt > 0, rt, 1.0), 0.0)

    def accumulation(self, T, rates=None, refine=None):
        """(Lambda sorted (m), cumulative kappa (W/m K)) with kappa_l = c |v|^2 tau / 3 / N V (module text)."""
        st = self.states(T, refine)
        rt = st["rates"]["total"] if rates is None else rates
        ok = st["valid"] & (rt > 0)
        lam = np.where(ok, np.linalg.norm(st["v"], axis=2) / np.where(ok, rt, 1.0), 0.0).ravel()
        c = self._capacity(st["omega"], st["valid"], T) * st["weight"][:, None]
        tau = np.where(ok, 1.0 / np.where(ok, rt, 1.0), 0.0)
        kl = (c * tau * np.sum(st["v"] ** 2, axis=2) / 3.0).ravel() / self.volume
        o = np.argsort(lam)
        return lam[o], np.cumsum(kl[o])

    # ---------------------------------------------------------------- full collision operator
    def collision_matrix(self, T, processes="all"):
        """Dense Omega (N nb, N nb) in 1/s (rows of every grid point on pmap; symmetrized, the asymmetry before
        symmetrization in self.extra-like dict 'asymmetry'), and the rates of its rows.  Returns dict(Omega,
        rates (as PhononBTE.rates, without symmetry use), asymmetry)."""
        key = ("omega", float(T), processes)
        if key in self._cache:
            return self._cache[key]
        res = _map(lambda a: self._row(a, T, True, processes), list(range(self.N)), self.workers)
        P = self.N * self.nb
        Om = np.concatenate([r[1].reshape(self.nb, P) for r in res], axis=0)
        asym = float(np.max(np.abs(Om - Om.T)) / max(float(np.max(np.abs(Om))), 1e-300))
        Om = 0.5 * (Om + Om.T)
        rates = {k: np.array([r[0][k] for r in res]) for k in ("normal", "umklapp", "isotope", "boundary")}
        rates["total"] = sum(rates.values())
        out = dict(Omega=Om, rates=rates, asymmetry=asym)
        self._cache[key] = out
        return out

    def _drive(self, T):
        x = HBAR * self.omega / (KB * T)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            nn = np.where(self.valid, 0.25 / np.sinh(np.where(self.valid, x / 2, 1.0)) ** 2, 0.0)
        return x, nn

    def kappa_full(self, T, Omega=None, rtol=1e-10, maxiter=5000):
        """Conductivity tensor (3, 3) of the full linearized Boltzmann equation (module text) and the CG
        information: (kappa, dict(iterations, residual))."""
        import scipy.sparse.linalg as spla
        Om = self.collision_matrix(T)["Omega"] if Omega is None else Omega
        x, nn = self._drive(T)
        act = np.flatnonzero(self.valid.ravel())
        Oa = Om[np.ix_(act, act)]
        d = np.sqrt(np.diag(Oa))
        At = Oa / d[:, None] / d[None, :]
        kap = np.zeros((3, 3))
        info = dict(iterations=[], residual=[])
        xs, ns = x.ravel()[act], nn.ravel()[act]
        for b in range(3):
            rhs = ns * xs * self.v.reshape(-1, 3)[act, b] / d
            it = [0]
            z, _ = spla.cg(spla.aslinearoperator(At), rhs, rtol=rtol, atol=0.0, maxiter=maxiter,
                           callback=lambda _: it.__setitem__(0, it[0] + 1))
            info["iterations"].append(it[0])
            info["residual"].append(float(np.linalg.norm(At @ z - rhs) / max(np.linalg.norm(rhs), 1e-300)))
            y = z / d
            kap[:, b] = KB * np.einsum("l,la,l->a", xs * ns, self.v.reshape(-1, 3)[act], y) / (self.N * self.volume)
        return self.symmetrize(kap), info

    # ---------------------------------------------------------------- space-time / transient grating
    def membrane_rates(self, T, thickness, rates=None):
        """Total rates (Nq, nb) with the Fuchs-Sondheimer reduction of every mean free path for a film of the given
        thickness (m): Gamma -> Gamma / S(d / Lambda) (experiments.transient_grating.fuchs_sondheimer)."""
        rt = self.rates(T)["total"] if rates is None else rates
        return fuchs_sondheimer_rates(rt, np.linalg.norm(self.v, axis=2), thickness, self.valid)

    def operator(self, T, kind="rta", membrane=None, conserve_energy=True, Omega=None):
        """Space-time form (module text): dict(C (P, P) J/(m^3 K s), W (P,) J/(m^3 K), v (P, 3) m/s, rates (P,)
        1/s, energy_violation (Rayleigh quotient of uniform delta T before the projection, relative to the mean
        rate; full only)).  kind 'rta' (energy-conserving relaxation) or 'full' (Omega, optionally given)."""
        from .spacetime import conserving_relaxation
        c = self.heat_capacity_modes(T).ravel()
        Wv = c / (self.N * self.volume)
        rt = self.rates(T)["total"]
        rm = rt if membrane is None else self.membrane_rates(T, membrane, rt)
        rmv = rm.ravel()
        out = dict(W=Wv, v=self.v.reshape(-1, 3), rates=rmv)
        if kind == "rta":
            out["C"] = conserving_relaxation(Wv, np.where(Wv > 0, rmv, 0.0), "number")
            return out
        Om = self.collision_matrix(T)["Omega"] if Omega is None else Omega
        x, nn = self._drive(T)
        xs = x.ravel() * self.valid.ravel()
        C = KB * xs[:, None] * Om * xs[None, :] / (self.N * self.volume)
        if membrane is not None:
            C = C + np.diag(Wv * (rmv - rt.ravel()))
        one = np.ones(len(Wv))
        out["energy_violation"] = float(one @ C @ one / max(float(np.sum(np.diag(C))), 1e-300))
        if conserve_energy:
            Pi = np.eye(len(Wv)) - np.outer(one, Wv) / Wv.sum()
            C = Pi.T @ C @ Pi
        out["C"] = 0.5 * (C + C.T)
        return out

    def phonon_grating(self, T, kind="rta", membrane=None, direction=(1.0, 0.0, 0.0), conserve_energy=True,
                       Omega=None, workers=None):
        """experiments.transient_grating.PhononGrating of this crystal (solver in um and ns, as there): kappa_eff(L)
        of the space-time Boltzmann equation with the RTA or the full operator (dense: small grids)."""
        from . import spacetime as STB
        from ..experiments.transient_grating import PhononGrating
        op = self.operator(T, kind, membrane, conserve_energy, Omega)
        n = np.asarray(direction, float) / np.linalg.norm(direction)
        vx = op["v"] @ n
        scale = float(np.max(op["W"]))
        wn = op["W"] / scale
        solver = STB.SpaceTimeBoltzmann(op["C"] / scale * 1e-9, wn, vx * 1e-3, tol=0.0, workers=workers)
        G = op["rates"]
        kr = float(np.sum(np.where(op["W"] > 0, op["W"] * vx ** 2 / np.where(G > 0, G, 1.0), 0.0)))
        return PhononGrating(solver=solver, w=wn, w_scale=scale, C=float(op["W"].sum()), kappa_rta=kr, T=T,
                             membrane=membrane, rates=G, v=vx,
                             extra=dict(kind=kind, mesh=self.grid.N.tolist(), crystal=self.crystal.name,
                                        energy_violation=op.get("energy_violation")))

    def ttg(self, T, periods, membrane=None, direction=(1.0, 0.0, 0.0), rates=None, refine=None):
        """kappa_eff(L) (W/m K) of a transient thermal grating of periods L (m) with the energy-conserving RTA
        operator, closed form (ttg_kappa_eff_rta), and Johnson's estimate (ttg_kappa_eff_johnson):
        dict(period, kappa_eff, kappa_johnson, kappa_rta (q -> 0), C).  refine: see states."""
        st = self.states(T, refine)
        rt = st["rates"]["total"] if rates is None else rates
        speed = np.linalg.norm(st["v"], axis=2)
        rm = rt if membrane is None else fuchs_sondheimer_rates(rt, speed, membrane, st["valid"])
        c = (self._capacity(st["omega"], st["valid"], T) * st["weight"][:, None] / self.volume).ravel()
        n = np.asarray(direction, float) / np.linalg.norm(direction)
        vx = (st["v"] @ n).ravel()
        G = rm.ravel()
        q = 2 * np.pi / np.atleast_1d(np.asarray(periods, float))
        k_ex = ttg_kappa_eff_rta(c, vx, G, q)
        # Johnson SM Eq. S12 with the bulk kappa_l and Lambda_l and the FS factor S_l
        okr = st["valid"].ravel() & (rt.ravel() > 0)
        lam = np.where(okr, speed.ravel() / np.where(okr, rt.ravel(), 1.0), 0.0)
        kl = np.where(okr, c * speed.ravel() ** 2 / 3.0 / np.where(okr, rt.ravel(), 1.0), 0.0)
        S = np.ones_like(lam) if membrane is None else np.where(G > 0, rt.ravel() / np.where(G > 0, G, 1.0), 1.0)
        k_j = ttg_kappa_eff_johnson(kl, lam, q, S)
        ok = G > 0
        kr = float(np.sum(np.where(ok, c * vx ** 2 / np.where(ok, G, 1.0), 0.0)))
        return dict(period=np.atleast_1d(periods), kappa_eff=k_ex, kappa_johnson=k_j, kappa_rta=kr, C=float(c.sum()))


# ====================================================================== closed forms
def fuchs_sondheimer_rates(rates, speed, thickness, valid=None):
    """Gamma / S(d / Lambda), Lambda = |v| / Gamma (Fuchs-Sondheimer, diffuse surfaces)."""
    from ..experiments.transient_grating import fuchs_sondheimer
    rt = np.asarray(rates, float)
    ok = (rt > 0) if valid is None else (valid & (rt > 0))
    lam = np.where(ok, np.asarray(speed, float) / np.where(ok, rt, 1.0), 0.0)
    S = np.where(ok & (lam > 0), fuchs_sondheimer(thickness / np.where(lam > 0, lam, 1.0)), 1.0)
    return np.where(ok, rt / S, rt)


def ttg_kappa_eff_rta(w, vx, rates, q):
    """Quasi-static transient-grating conductivity kappa_eff(q) = C^2 / (q^2 Re chi(q)) of the energy-conserving
    relaxation operator (module text; Sherman-Morrison).  w (P,) heat capacities (J/m^3 K), vx (P,) velocity along
    the grating vector (m/s), rates (P,) 1/s, q (n,) 1/m.  Modes with w = 0 or rate 0 are left out."""
    w, vx, G = (np.asarray(a, float) for a in (w, vx, rates))
    ok = (w > 0) & (G > 0)
    w, vx, G = w[ok], vx[ok], G[ok]
    C = float(w.sum())
    out = []
    for qq in np.atleast_1d(np.asarray(q, float)):
        g = 1.0 / (G + 1j * qq * vx)
        chi = np.sum(w * g) + np.sum(w * G * g) ** 2 / np.sum(w * G * 1j * qq * vx * g)
        out.append(C * C / (qq * qq * chi.real))
    return np.array(out)


def ttg_kappa_eff_johnson(kappa_modes, Lambda, q, S=None):
    """kappa_eff(q) = sum_l kappa_l S_l A(q Lambda_l S_l) (Johnson et al. 2013, SM Eq. S12; S = 1: bulk, S10)."""
    from ..experiments.transient_grating import maznev_suppression
    k = np.asarray(kappa_modes, float)
    lam = np.asarray(Lambda, float)
    S = np.ones_like(lam) if S is None else np.asarray(S, float)
    return np.array([float(np.sum(k * S * maznev_suppression(qq * lam * S)))
                     for qq in np.atleast_1d(np.asarray(q, float))])
