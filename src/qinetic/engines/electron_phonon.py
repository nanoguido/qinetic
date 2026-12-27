"""
Electron-phonon scattering as a lifetimes channel: golden-rule emission and absorption of equilibrium phonons with
Bose and Fermi factors, the quasi-elastic (Fermi-surface) and the fully inelastic linearized collision operator,
the Eliashberg transport function alpha^2_tr F and the Bloch-Gruneisen resistivity.

COUPLING
--------
H_ep = sum_{k q nu mn} g_{mn,nu}(k, q) c^dag_{m,k+q} c_{n,k} (b_{q nu} + b^dag_{-q nu}),  with the lattice displacement
    u_{s,L} = sum_{q nu} (N M_s)^{-1/2} e_{s,nu}(q) e^{i q.L} (b_{q nu} + b^dag_{-q nu}) / sqrt(2 omega_nu(q))
(e the mass-weighted eigenvector of the dynamical matrix D(q) = sum_R Phi(R) e^{i q.R} / sqrt(M_s M_s'), L the cell;
periodic (cell) gauge for electrons and phonons alike, as in models/model.py).  Two vertices:
  * BondStretching (SSH type, lattice electrons): every hopping t_ij(R) of the electron model (a^dag_i(0) a_j(R),
    bond vector d = r_j + R - r_i) depends on the bond length as t ~ |d|^(-beta), so that to first order
        delta t_ij(R) = -beta t_ij(R) d.(u_{j,R} - u_{i,0}) / |d|^2      (Su, Schrieffer and Heeger, PRL 42, 1698 (1979);
    graphene: beta = -dln t/dln d ~ 2-3, Castro Neto et al., RMP 81, 109 (2009)).  Its Bloch matrix element is
        g_{mn}(k, q) = u_m(k+q)^dag M(k, q) u_n(k),
        M_ij = sum_R e^{i k.R} gamma_ij(R) . (A_j(q) e^{i q.R} - A_i(q)),   gamma_ij(R) = -beta t_ij(R) d / |d|^2,
    A_s = e_s / sqrt(2 M_s omega) the displacement amplitude of the atom carrying orbital s.
  * DeformationPotential (continuum): H_ep = D div u, g = i D (q.e) <u_{k+q}|u_k> / sqrt(2 rho omega), rho the mass
    per unit area (Bardeen and Shockley, Phys. Rev. 80, 72 (1950)); only longitudinal modes couple.
|g|^2 is stored per unit area (x A_c for a lattice), so that  sum_l' m_l' 2 pi |g|^2 delta(...)  is a rate.
Phonon modes: LatticePhonons(model) from a models/phonons.py model (force constants and masses), or the isotropic
elastic continuum ContinuumPhonons(c_L, c_T, density, q_debye).  Modes with omega = 0 (acoustic at q = 0, beyond the
Debye cutoff) do not scatter.

COLLISION OPERATOR (phonons in equilibrium at T; Ziman, Electrons and Phonons (1960), Ch. 9; Grimvall, The
Electron-Phonon Interaction in Metals (1981), Ch. 6)
------------------
Golden rule, l' -> l with q = k_l - k_l':  emission  2 pi |g|^2 f_l'(1 - f_l)(n + 1) delta(E_l' - E_l - omega),
absorption 2 pi |g|^2 f_l'(1 - f_l) n delta(E_l' - E_l + omega).  Linearized with f = f0 + (-df0/dE) psi, the
equilibrium transition rates P_ll' = P_l'l give (C psi)_l = sum_l' W_ll' m_l' (psi_l - psi_l') with
  * mode 'inelastic' (states on an energy grid):
        W_ll' = 2 pi sum_nu |g|^2 [delta(E_l - E_l' - omega) + delta(E_l - E_l' + omega)]
                * cosh(E_l / 2T) / (cosh(E_l' / 2T) 2 sinh(omega / 2T)),
    i.e. w_l W_ll' = P_ll'/T is symmetric (w = -df0/dE); its diagonal sum_l' W m is the quasiparticle decay rate
    2 pi sum |g|^2 [(n + 1 - f_l') delta_em + (n + f_l') delta_abs];
  * mode 'quasielastic' (omega << E_F, psi independent of the energy, the energy integrals done analytically,
    int dE int dE' f (1 - f') (n + 1) delta(E - E' - omega) = omega n (n + 1), twice):
        W_ll' = 4 pi sum_nu |g_ll'nu|^2 F(omega/T),   F(x) = x n(x) (n(x) + 1) = x / (4 sinh^2(x/2)),
    symmetric, on a Fermi shell (or with the elastic kernel delta(E_l - E_l') on grid states).  Its transport solution
    with the trial psi = v is Allen's lowest-order variational resistivity (P. B. Allen, PRB 17, 3725 (1978)):
        rho_xx = 1 / (sum_l m_l v_x^2 tau_tr),
        1/tau_tr = 4 pi int domega alpha^2_tr F(omega) F(omega / T)  ->  2 pi lambda_tr T  (T >> Theta),
    with N_F = sum m (per area, one spin), alpha^2 F(omega) = (1/N_F) sum_ll' m m |g|^2 delta(omega - omega_q),
    alpha^2_tr F: the same with v_x(l) (v_x(l) - v_x(l')) / <v_x^2>, lambda(_tr) = 2 int alpha^2(_tr) F / omega.
The Matthiessen sum with other channels (impurities, lifetimes.ConstantRate) and the full solve follow
lifetimes.Lifetimes; the inelastic operator is symmetric with the thermal weight m (-df0/dE) only, which
ThermalLifetimes uses.

BLOCH-GRUNEISEN LAWS (tested)
--------------------
3D metal with 3D acoustic phonons: rho ~ T^5 below Theta_BG (Bloch 1930; Ziman Ch. 9.5; Grimvall Ch. 6).  The
package's electrons are two-dimensional: a 2D metal with 2D acoustic phonons and a deformation-potential (or bond)
coupling has |g|^2 ~ q, one power of q fewer in the phase space and
        rho ~ T^4  for T << T_BG = 2 c k_F,        rho ~ T  for T >> T_BG
(E. H. Hwang and S. Das Sarma, PRB 77, 115449 (2008), Eqs. (9)-(13); D. K. Efetov and P. Kim, PRL 105, 256805
(2010)), while the quasiparticle (RTA, no 1 - cos theta) rate goes as T^2.  bloch_gruneisen_2d() codes the
parabolic band + Debye continuum in closed form (one angular quadrature) with its limits:
    1/tau_tr -> (24 zeta(4) / 2 pi) D^2 T^4 / (rho c^5 v_F k_F^2),   1/tau_qp -> pi D^2 T^2 / (3 rho c^3 v_F),
    1/tau_tr -> 2 pi lambda_tr T,  lambda_tr = lambda = N_F D^2 / (rho c^2)  (q_D > 2 k_F).

Units: hbar = k_B = 1; energies in the model unit, lengths in the lattice unit; sigma per unit q^2, per unit area,
one spin species (multiply by 2 for spin-degenerate electrons).
"""
import numpy as np
import scipy.linalg as sla

from .lifetimes import Channel, Lifetimes, States, _model_functions, shell
from .statistics import bose, fermi

TWO_PI = 2 * np.pi
_XYZ = {"x": 0, "y": 1, "z": 2}


# ====================================================================== phonon modes
class ContinuumPhonons:
    """Isotropic 2D elastic continuum: LA (omega = c_L q, e = q/|q|) and, with c_T, TA (omega = c_T q, e = z x q/|q|);
    mass density rho per unit area; modes with |q| > q_debye are absent (omega = 0)."""

    def __init__(self, c_L, c_T=None, density=1.0, q_debye=np.inf):
        self.c_L, self.c_T, self.density, self.q_debye = float(c_L), c_T, float(density), float(q_debye)
        self.masses = np.array([self.density])
        self.n_sites, self.area = 1, 1.0
        self.n_modes = 1 if c_T is None else 2

    def modes(self, q):
        """omega (..., nb), e (..., nb, 1, 3) for momenta q (..., 2)."""
        q = np.asarray(q, float)
        qn = np.linalg.norm(q, axis=-1)
        safe = np.where(qn > 0, qn, 1.0)
        qh = q / safe[..., None]
        qh = np.where((qn > 0)[..., None], qh, np.array([1.0, 0.0]))
        inside = (qn <= self.q_debye)
        z = np.zeros(qn.shape)
        om = [np.where(inside, self.c_L * qn, 0.0)]
        ev = [np.stack([qh[..., 0], qh[..., 1], z], -1)]
        if self.c_T is not None:
            om.append(np.where(inside, float(self.c_T) * qn, 0.0))
            ev.append(np.stack([-qh[..., 1], qh[..., 0], z], -1))
        return np.stack(om, -1), np.stack(ev, -2)[..., None, :]


class LatticePhonons:
    """Phonon modes of a models/phonons.py model (build_phonons or [phonons] in a TOML file): the dynamical matrix is
    rebuilt from model.extra['force_blocks'] and the masses (periodic gauge, acoustic sum rule as in build_phonons;
    the Raman term is not included)."""

    def __init__(self, model):
        ex = model.extra
        if "force_blocks" not in ex:
            raise ValueError("LatticePhonons: a phonon model from models/phonons.py (force_blocks in model.extra)")
        lat = model.lattice
        self.lattice = lat
        self.masses = np.asarray(ex["masses"], float)
        self.directions = ex.get("displacements", "xyz")
        comp = [_XYZ[c] for c in self.directions]
        n, nd = lat.n, len(comp)
        self.n_sites, self.nd, self.comp = n, nd, comp
        dim = n * nd
        Phi = {}
        for i, j, n1, n2, X in ex["force_blocks"]:
            for R, a, b, Y in (((int(n1), int(n2)), int(i), int(j), X), ((0, 0), int(i), int(i), -np.asarray(X))):
                Phi.setdefault(R, np.zeros((dim, dim)))
                Phi[R][a * nd:(a + 1) * nd, b * nd:(b + 1) * nd] += np.asarray(Y, float)[np.ix_(comp, comp)]
        sq = np.sqrt(np.repeat(self.masses, nd))
        Rs = sorted(Phi)
        self.Rcart = np.array([n1 * lat.a1 + n2 * lat.a2 for n1, n2 in Rs])
        self.Dmats = np.array([Phi[R] / np.outer(sq, sq) for R in Rs])
        self.dim, self.n_modes, self.area = dim, dim, lat.cell_area

    def dynamical_matrix(self, q):
        q = np.asarray(q, float)
        ph = np.exp(1j * (q.reshape(-1, 2) @ self.Rcart.T))
        D = (ph @ self.Dmats.reshape(len(self.Rcart), -1)).reshape(-1, self.dim, self.dim)
        return 0.5 * (D + np.conj(np.swapaxes(D, -1, -2)))

    def modes(self, q):
        """omega (..., nb), e (..., nb, n_sites, 3) (mass-weighted eigenvectors, zero on absent components)."""
        q = np.asarray(q, float)
        shp = q.shape[:-1]
        w2, V = np.linalg.eigh(self.dynamical_matrix(q))
        om = np.sqrt(np.clip(w2, 0.0, None))
        e = np.swapaxes(V, -1, -2).reshape(-1, self.dim, self.n_sites, self.nd)
        out = np.zeros(e.shape[:-1] + (3,), complex)
        out[..., self.comp] = e
        return om.reshape(shp + (self.dim,)), out.reshape(shp + (self.dim, self.n_sites, 3))


def _amplitudes(omega, e, masses, omega_min):
    """A_s = e_s / sqrt(2 M_s omega) (..., nb, n_sites, 3); zero for absent modes (omega <= omega_min)."""
    ok = omega > omega_min
    inv = np.where(ok, 1.0 / np.sqrt(2 * np.where(ok, omega, 1.0)), 0.0)
    return e * inv[..., None, None] / np.sqrt(masses)[:, None], ok


# ====================================================================== vertices
class DeformationPotential:
    """Continuum deformation potential H_ep = D div u (only longitudinal modes couple), with the Bloch form factor
    <u_l|U|u_l'> (U = 1 by default)."""

    def __init__(self, phonons, D, U=None, omega_min=1e-12):
        self.phonons, self.D, self.U, self.omega_min = phonons, float(D), U, float(omega_min)

    def couplings(self, st, rows):
        """(omega, |g|^2) (r, P, nb) for final states rows and every initial state, per unit area."""
        k = st.k
        q = k[rows, None, :] - k[None, :, :]
        omega, e = self.phonons.modes(q)
        A, ok = _amplitudes(omega, e, self.phonons.masses, self.omega_min)
        qA = np.einsum("rpa,rpnsa->rpn", q, A[..., :2])              # q . A (one site)
        u = st.u
        ov = np.conj(u[rows]) @ (u.T if self.U is None else np.asarray(self.U) @ u.T)
        g2 = self.D ** 2 * np.abs(qA) ** 2 * (np.abs(ov) ** 2)[..., None] * self.phonons.area
        return np.where(ok, omega, 0.0), np.where(ok, g2, 0.0)


class BondStretching:
    """SSH-type coupling of a lattice electron model to lattice phonons: every hopping t of the electron model scales
    as |d|^(-beta) with the bond length (module text).  The atom carrying electron orbital o is the phonon site at
    the same position (or sites[o])."""

    def __init__(self, electrons, phonons, beta, sites=None, omega_min=1e-12, tol=1e-8):
        self.phonons, self.beta, self.omega_min = phonons, float(beta), float(omega_min)
        lat = electrons.lattice
        pos = np.asarray(electrons.positions, float)
        d_orb = pos.shape[0]
        if sites is None:
            sites = []
            for o in range(d_orb):
                hit = np.flatnonzero(np.linalg.norm(phonons.lattice.sites - pos[o], axis=1) < 1e-6)
                if len(hit) != 1:
                    raise ValueError(f"BondStretching: no phonon site at the position of orbital {o}; give sites=")
                sites.append(int(hit[0]))
        self.sites = np.asarray(sites, int)
        Rs, G = [], []
        for (n1, n2), X in electrons.hoppings.items():
            X = np.asarray(X)
            R = n1 * lat.a1 + n2 * lat.a2
            Gam = np.zeros((d_orb, d_orb, 2), complex)
            for i in range(d_orb):
                for j in range(d_orb):
                    if abs(X[i, j]) < tol:
                        continue
                    d = pos[j] + R - pos[i]
                    L2 = float(d @ d)
                    if L2 < tol:
                        continue                                       # on-site energies are not modulated here
                    Gam[i, j] = -self.beta * X[i, j] * d / L2
            if np.any(Gam):
                Rs.append(R); G.append(Gam)
        self.Rcart, self.Gam = np.array(Rs), np.array(G)              # (nR, 2), (nR, d, d, 2)

    def gamma_k(self, k):
        """sum_R e^{i k.R} gamma(R)  (P, d, d, 2)."""
        ph = np.exp(1j * (np.atleast_2d(k) @ self.Rcart.T))
        return np.einsum("pr,rija->pija", ph, self.Gam)

    def amplitudes(self, k_f, u_f, k_i, u_i, A):
        """Matrix elements <k_f, u_f| delta H |k_i, u_i> of the displacement field u_{s,L} = A_s e^{i q.L},
        q = k_f - k_i: k_f, u_f (r, 2), (r, d); k_i, u_i (P, 2), (P, d); A (r, P, nb, n_sites, 2 or 3) -> (r, P, nb)."""
        A = np.asarray(A)[..., :2][..., self.sites, :]                 # on the orbitals (r, P, nb, d, 2)
        X1 = np.einsum("ri,rija->rja", np.conj(u_f), self.gamma_k(k_f))
        Y = np.einsum("pija,pj->pia", self.gamma_k(k_i), u_i)
        t1 = np.einsum("rpnja,rja,pj->rpn", A, X1, u_i, optimize=True)
        t2 = np.einsum("rpnia,ri,pia->rpn", A, np.conj(u_f), Y, optimize=True)
        return t1 - t2

    def couplings(self, st, rows):
        k = st.k
        q = k[rows, None, :] - k[None, :, :]
        omega, e = self.phonons.modes(q)
        A, ok = _amplitudes(omega, e, self.phonons.masses, self.omega_min)
        g = self.amplitudes(k[rows], st.u[rows], k, st.u, A)
        return np.where(ok, omega, 0.0), np.where(ok, np.abs(g) ** 2 * self.phonons.area, 0.0)


# ====================================================================== the channel
def thermal_factor(x):
    """F(x) = x n(x) (n(x) + 1) = x / (4 sinh^2(x/2)) for x > 0: F ~ 1/x for x << 1, x e^{-x} for x >> 1
    (x = 0, an absent mode: 0)."""
    x = np.asarray(x, float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out = np.where(np.abs(x) > 0, x / (4 * np.sinh(0.5 * x) ** 2), 0.0)
    return np.where(np.isfinite(out), out, 0.0)


class ElectronPhononChannel(Channel):
    """Electron-phonon scattering with phonons in equilibrium at temperature T (module text).
    coupling : DeformationPotential or BondStretching (any object with couplings(states, rows) -> (omega, |g|^2))
    mode     : 'quasielastic' (Fermi shell, or grid states with the elastic kernel) or 'inelastic' (grid states,
               e.g. shell_stack: the energy delta functions are hats of the energy step, otherwise Gaussians of sigma)
    The couplings (omega, |g|^2) of all pairs are computed once per set of states and kept: a temperature scan
    changes channel.T only (or use at(T))."""

    def __init__(self, coupling, T, mode="quasielastic", name="electron-phonon", chunk=4_000_000):
        if mode not in ("quasielastic", "inelastic"):
            raise ValueError("mode must be 'quasielastic' or 'inelastic'")
        self.coupling, self.T, self.mode, self.name, self.chunk = coupling, float(T), mode, name, int(chunk)
        self._cache = None

    def at(self, T):
        """The same channel (sharing the stored couplings) at another temperature."""
        new = ElectronPhononChannel(self.coupling, T, self.mode, self.name, self.chunk)
        new._cache = self._cache
        return new

    def spectral(self, states):
        """(omega, |g|^2) of every pair, (P, P, nb), index [l, l'] = final, initial."""
        if self._cache is not None and self._cache[0] is states:
            return self._cache[1], self._cache[2]
        P = states.P
        nb = self.coupling.phonons.n_modes
        om = np.zeros((P, P, nb)); g2 = np.zeros((P, P, nb))
        step = max(1, self.chunk // max(1, P * nb))
        start = 0
        while start < P:
            rows = np.arange(start, min(P, start + step))
            o, g = self.coupling.couplings(states, rows)
            om[rows], g2[rows] = o, g
            start = rows[-1] + 1
        self._cache = (states, om, g2)
        return om, g2

    def _delta(self, states, x):
        h = getattr(states, "energy_step", None)
        if h:
            return np.clip(1.0 - np.abs(x) / h, 0.0, None) / h
        s = states.sigma
        return np.where(np.abs(x) < states.cutoff * s, np.exp(-0.5 * (x / s) ** 2) / (np.sqrt(TWO_PI) * s), 0.0)

    def pair_rates(self, states):
        om, g2 = self.spectral(states)
        T = self.T
        if self.mode == "quasielastic":
            Wn = 2 * TWO_PI * g2 * thermal_factor(om / T)
            if states.mode == "grid":
                return np.sum(Wn, axis=-1) * states.kernel()
            return np.sum(_fill_forward(Wn, om, states), axis=-1)
        if states.mode != "grid":
            raise ValueError("inelastic electron-phonon scattering needs states on an energy grid (shell_stack or "
                             "lifetimes.grid_states)")
        E = states.E
        dE = (E[:, None] - E[None, :])[..., None]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            nn = np.where(om > 0, 1.0 / (2 * np.sinh(0.5 * om / T)), 0.0)          # sqrt(n (n + 1))
            ch = np.cosh(np.clip(0.5 * E / T, -700, 700))
        Wn = TWO_PI * g2 * nn * (self._delta(states, dE - om) + self._delta(states, dE + om))
        return np.sum(_fill_forward(Wn, om, states), axis=-1) * (ch[:, None] / ch[None, :])


def _fill_forward(Wn, om, states):
    """Shell states: the pair l' = l (q = 0, where an acoustic mode is absent) is a node of the angular quadrature at
    which |g|^2 F(omega/T) has a finite limit (|g|^2 ~ q, F ~ T/omega); it is extrapolated from the nearest states of
    the same band and energy (Richardson from the rays at +-h and +-2h, fourth order in the spacing; the energy shells
    of shell_stack alike; states without two such neighbours are left out).  Only the single-mode rates need it:
    W_ll cancels in C."""
    P = states.P
    i = np.arange(P)
    miss = (om[i, i] == 0)                                             # (P, nb)
    if not np.any(miss):
        return Wn
    d = np.linalg.norm(states.k[:, None, :] - states.k[None, :, :], axis=-1)
    d[i, i] = np.inf
    scale = max(1.0, float(np.max(np.abs(states.E))))
    d[(states.band[:, None] != states.band[None, :]) | (np.abs(states.E[:, None] - states.E[None, :]) > 1e-9 * scale)] \
        = np.inf
    K = min(4, P - 1)
    nn = np.argpartition(d, K - 1, axis=1)[:, :K]
    nn = np.take_along_axis(nn, np.argsort(np.take_along_axis(d, nn, 1), axis=1), 1)
    dn = np.take_along_axis(d, nn, 1)
    ok2 = np.isfinite(dn[:, 1])
    Wn = Wn.copy()
    first = 0.5 * (Wn[i, nn[:, 0]] + Wn[i, nn[:, 1]])
    fill = first
    if K == 4:                       # Richardson: f(0) = 4/3 <f(+-h)> - 1/3 <f(+-2h)> on equally spaced rays
        ok4 = np.isfinite(dn[:, 3]) & np.isclose(dn[:, 2], 2 * dn[:, 0], rtol=0.05) & \
            np.isclose(dn[:, 1], dn[:, 0], rtol=0.05)
        second = 0.5 * (Wn[i, nn[:, 2]] + Wn[i, nn[:, 3]])
        fill = np.where(ok4[:, None], (4 * first - second) / 3, first)
    Wn[i, i] = np.where(miss & ok2[:, None], fill, Wn[i, i])
    return Wn


# ====================================================================== states on an energy grid
def shell_stack(hamiltonian, energies, band, n_phi=128, dH=None, center=(0.0, 0.0), k_max=10.0, k_min=0.0,
                positions=None, stats="fermi", phase=0.5):
    """States on equally spaced energy shells E_j (uniform energies): lifetimes.shell at every energy, with the
    measure m = dE x (shell measure), so that sum_l m_l F_l = int d^2k/(2 pi)^2 F.  Returned as 'grid' states
    (sigma = dE) with the attribute energy_step = dE: the inelastic delta functions are hat functions of width dE
    (a partition of unity on the energy grid)."""
    E = np.asarray(energies, float)
    h = float(E[1] - E[0]) if len(E) > 1 else 1.0
    if len(E) > 2 and not np.allclose(np.diff(E), h, rtol=1e-8, atol=1e-12):
        raise ValueError("shell_stack: equally spaced energies")
    out = None
    for e in E:
        s = shell(hamiltonian, e, band, n_phi, dH, center, k_max, k_min, positions, stats, phase)
        out = s if out is None else out.concatenate(s)
    st = States(out.k, out.band, out.E, out.v, out.u, out.w, out.R, out.r, out.m * h, stats, mode="grid", sigma=h,
                cutoff=1.0)
    st.energy_step = h
    return st


def model_shell_stack(model, energies, band, n_phi=128, center=(0.0, 0.0), k_max=1.0, k_min=0.0, phase=0.5):
    """shell_stack() of a lattice QuadraticModel (number conserving)."""
    H, dH, pos = _model_functions(model)
    return shell_stack(H, energies, band, n_phi, dH, center, k_max, k_min, pos, model.species.statistics, phase)


# ====================================================================== transport with the thermal weights
class ThermalLifetimes(Lifetimes):
    """Lifetimes at temperature T whose linearized operator is symmetric with the thermal measure s_l = m_l
    (-df0/dE)_l (the inelastic electron-phonon operator; elastic channels are symmetric with it as well, up to the
    width of their energy kernel).  Shell states: identical to Lifetimes."""

    def __init__(self, states, channels, T, eta=1e-9):
        super().__init__(states, channels, eta)
        self.T = float(T)

    def _s(self):
        return self.states.m * self.states.weights(self.T)

    def solve(self, B):
        st = self.states
        s = self._s()
        if self._fac is None:
            S = s[:, None] * self.operator()
            S = 0.5 * (S + S.T)
            diag = np.abs(np.diag(S))
            from scipy.sparse.csgraph import connected_components
            _, label = connected_components(S != 0, directed=False)
            blocks = []
            for b in np.unique(label):
                idx = np.flatnonzero(label == b)
                leak = np.max(np.abs(S[np.ix_(idx, idx)].sum(axis=1)))
                if leak <= 1e-10 * max(float(np.max(diag[idx])), 1e-300):
                    blocks.append(idx)
            self._blocks = blocks
            S = S + np.diag(self.eta * max(float(np.mean(diag)), 1e-300) * s / max(float(np.mean(s)), 1e-300))
            self._fac = sla.lu_factor(S)
        B = np.asarray(B, float)
        rhs = (s[:, None] * B if B.ndim == 2 else s * B).copy()
        for idx in self._blocks:
            sb = s[idx]
            rhs[idx] -= np.multiply.outer(sb, rhs[idx].sum(axis=0) / sb.sum()) if rhs.ndim == 2 else \
                sb * rhs[idx].sum() / sb.sum()
        psi = sla.lu_solve(self._fac, rhs)
        for idx in self._blocks:
            psi[idx] -= (s[idx] @ psi[idx]) / s[idx].sum()
        return psi


def variational_resistivity(life, T=None, axis=0):
    """Lowest-order variational resistivity with the trial psi = v_axis (Ziman Ch. 7.7; Allen 1978):
        rho_var = <v|s C|v> / <v|s|v>^2,  s = m (-df0/dE);   rho_var >= rho (the full solution) always."""
    st = life.states
    s = st.m * st.weights(T)
    v = st.v[:, axis]
    return float(v @ (s * (life.operator() @ v))) / float(s @ v ** 2) ** 2


# ====================================================================== Eliashberg functions (Fermi shell)
def eliashberg(states, channel, omega=None):
    """Allen's spectral functions on a Fermi shell (P. B. Allen, PRB 17, 3725 (1978); Grimvall Ch. 3, 6):
        N_F = sum_l m_l,  lambda = (2/N_F) sum_ll' m m |g|^2 / omega,
        lambda_tr[a] = (2 / sum m v_a^2) sum_ll' m m |g|^2 / omega  v_a(l) (v_a(l) - v_a(l')),   a = x, y,
    and, on equally spaced frequencies omega (bin centres), the histograms alpha^2 F and alpha^2_tr F (x):
        alpha^2 F(w) = (1/N_F) sum_ll' m m |g|^2 delta(w - omega_ll'),
        alpha^2_tr F(w) = (1/(N_F <v_x^2>)) sum_ll' m m |g|^2 delta(w - omega_ll') v_x(l) (v_x(l) - v_x(l')).
    Then 1/tau_tr(T) = 4 pi int alpha^2_tr F(w) F(w/T) dw -> 2 pi lambda_tr T and rho_var = 2 pi lambda_tr T /
    sum m v_x^2 at high T (thermal_factor F)."""
    if states.mode != "shell":
        raise ValueError("eliashberg: Fermi-shell states (the measure contains the energy delta function)")
    om, g2 = channel.spectral(states)
    m = states.m
    NF = float(m.sum())
    mm = (m[:, None] * m[None, :])[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = mm * _fill_forward(np.where(om > 0, g2 / np.where(om > 0, om, 1.0), 0.0), om, states)
    out = dict(N_F=NF, lam=2 * float(w.sum()) / NF)
    lt = []
    for a in (0, 1):
        va = states.v[:, a]
        fac = (va[:, None] * (va[:, None] - va[None, :]))[..., None]
        lt.append(2 * float(np.sum(w * fac)) / float(m @ va ** 2))
    out["lam_tr"] = np.array(lt)
    out["v2"] = np.array([float(m @ states.v[:, a] ** 2) / NF for a in (0, 1)])
    if omega is not None:
        omega = np.asarray(omega, float)
        dw = float(omega[1] - omega[0])
        edges = np.r_[omega - 0.5 * dw, omega[-1] + 0.5 * dw]
        va = states.v[:, 0]
        fac = (va[:, None] * (va[:, None] - va[None, :]))[..., None] / out["v2"][0]
        sel = om > 0
        a2F = np.histogram(om[sel], edges, weights=(mm * g2)[sel] / NF)[0] / dw
        a2Ftr = np.histogram(om[sel], edges, weights=(mm * g2 * fac)[sel] / NF)[0] / dw
        out.update(omega=omega, a2F=a2F, a2F_tr=a2Ftr)
    return out


# ====================================================================== parabolic band + Debye continuum (closed form)
def bloch_gruneisen_2d(T, k_F, v_F, D, density, c, q_debye=np.inf, n=4001):
    """2D parabolic band (Fermi radius k_F, velocity v_F) coupled by a deformation potential D to the longitudinal
    acoustic phonons omega = c q (|q| <= q_debye) of a 2D elastic continuum of mass density rho per area, one spin:
        1/tau_tr = (k_F D^2 / pi rho c v_F) int_0^pi dtheta q F(c q / T) (1 - cos theta),  q = 2 k_F sin(theta/2),
        1/tau_qp = the same without (1 - cos theta)   (the Fermi-surface average of the quasi-elastic rate);
    rho_xx = 2 / (N_F v_F^2) / tau_tr, N_F = k_F / (2 pi v_F); asymptotes (Hwang and Das Sarma, PRB 77, 115449
    (2008)): low T, 1/tau_tr = 24 zeta(4) D^2 T^4 / (2 pi rho c^5 v_F k_F^2), 1/tau_qp = pi D^2 T^2 / (3 rho c^3 v_F);
    high T, 1/tau_tr = 2 pi lambda_tr T with lambda_tr = N_F D^2 / (rho c^2) (q_debye >= 2 k_F).  The angular integral
    is a Gauss-Legendre quadrature with n points (an independent quadrature of the engine's shell sums)."""
    from scipy.special import zeta
    T = np.atleast_1d(np.asarray(T, float))
    x, wx = np.polynomial.legendre.leggauss(n)
    th = 0.5 * np.pi * (x + 1); wt = 0.5 * np.pi * wx
    q = 2 * k_F * np.sin(0.5 * th)
    inside = q <= q_debye
    pref = k_F * D ** 2 / (np.pi * density * c * v_F)
    itr, iqp = [], []
    for t in T:
        f = np.where(inside, q * thermal_factor(c * q / t), 0.0)
        itr.append(pref * np.sum(wt * f * (1 - np.cos(th))))
        iqp.append(pref * np.sum(wt * f))
    NF = k_F / (TWO_PI * v_F)
    itr, iqp = np.array(itr), np.array(iqp)
    lam = NF * D ** 2 / (density * c ** 2)
    return dict(inv_tau_tr=itr, inv_tau_qp=iqp, rho=2 * itr / (NF * v_F ** 2), N_F=NF, lam_tr=lam, T_BG=2 * c * k_F,
                low_tr=24 * zeta(4) * D ** 2 * T ** 4 / (TWO_PI * density * c ** 5 * v_F * k_F ** 2),
                low_qp=np.pi * D ** 2 * T ** 2 / (3 * density * c ** 3 * v_F),
                high_tr=TWO_PI * lam * T)
