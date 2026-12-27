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

FROHLICH COUPLING TO POLAR LO PHONONS
-------------------------------------
The longitudinal optical phonon of a polar crystal carries a macroscopic polarization; its Coulomb field couples to
the electrons with |g(q)|^2 = (omega_LO / 2) [V_inf(q) - V_0(q)], V the Coulomb interaction screened by the electrons
of the ions only (infinity) or by the ions as well (0) (H. Frohlich, Adv. Phys. 3, 325 (1954); G. D. Mahan,
Many-Particle Physics, 3rd ed. (2000), Sec. 1.4):
  * bulk (3D):   V |g(q)|^2 = 2 pi e^2 omega_LO / (eps_p q^2),   1/eps_p = 1/eps_inf - 1/eps_0,
                 = 2 sqrt(2) pi alpha omega_LO^(3/2) / (sqrt(m) q^2),  alpha = (e^2/eps_p) sqrt(m / 2 omega_LO);
    FrohlichBulk, with the textbook rates of a parabolic band (no degeneracy; E = band energy):
        1/tau_abs = 2 alpha omega n sqrt(omega/E) asinh sqrt(E/omega),
        1/tau_em  = 2 alpha omega (n + 1) sqrt(omega/E) asinh sqrt(E/omega - 1)   (E > omega: emission threshold),
    and the momentum-relaxation rates (weight 1 - k'.k/k^2)
        1/tau_m,abs = alpha omega n sqrt(omega/E) [sqrt(1 + omega/E) - (omega/E) asinh sqrt(E/omega)],
        1/tau_m,em  = alpha omega (n + 1) sqrt(omega/E) [sqrt(1 - omega/E) + (omega/E) asinh sqrt(E/omega - 1)]
    (M. Lundstrom, Fundamentals of Carrier Transport, 2nd ed. (2000), Ch. 2; B. K. Ridley, Quantum Processes in
    Semiconductors (1999), Ch. 3); polar_optical_rates_3d.  At low T only absorption is left, 1/tau_m -> (2/3)
    alpha omega n(omega): the mobility is activated, mu ~ exp(omega_LO / T) (relaxation-time approximation,
    polar_optical_mobility_3d; H. Frohlich, Proc. R. Soc. A 160, 230 (1937); D. J. Howarth and E. H. Sondheimer,
    Proc. R. Soc. A 219, 53 (1953) for the variational treatment).
  * monolayer (2D electrons and 2D polar phonons): the 2D dipole sheet of the LO mode gives a coupling that stays
    FINITE at q -> 0 and is screened by the 2D dielectric function eps(q) = kappa + r_eff q (Keldysh form;
    kappa = (eps_above + eps_below)/2):
        A |g(q)|^2 = G0 erfc(q sigma / 2)^2 / (kappa + r_eff q)^2,   G0 = (2 pi e^2 Z)^2 / (2 A_c M omega_LO)
    (T. Sohier, M. Calandra and F. Mauri, PRB 94, 085415 (2016): Born charge Z, mode (reduced) mass
    M, cell area A_c, sigma the effective thickness); FrohlichMonolayer.  With r_eff = sigma = 0 the coupling is a
    constant and the rates of a parabolic band are steps:  1/tau = m G0 [n + f(E + omega) + (n + 1 - f(E - omega))
    Theta(E - omega)] (Fermi factors f of the other electrons).
  * quantum well (2D electrons, 3D bulk LO phonons, zero thickness): A |g(q)|^2 = pi e^2 omega_LO / (eps_p q), the
    bulk vertex summed over q_z (S. Das Sarma and B. A. Mason, Ann. Phys. 163, 78 (1985)); FrohlichQuantumWell,
    with the closed form 1/tau_abs = 2 alpha omega n sqrt(2 m omega) K(4 k k'/(k + k')^2) / (k + k') (K the
    complete elliptic integral; pi alpha omega n at the band bottom).
All three plug into ElectronPhononChannel(mode='inelastic') on shell_stack states (LO phonons are not quasi-elastic):
the shells must be spaced by omega_LO / integer.  With a constant coupling the scattering is isotropic, the full
Boltzmann solution is psi = v / Gamma(E) and the resistivity is a one-dimensional energy integral; at T << omega_LO
it is activated,  rho -> 12 pi m G0 e^{-omega/T} / mu  (2D parabolic band, one spin, E_F = mu >> omega;
frohlich_monolayer_conductivity).

PHONON DRAG (coupled electron-phonon Boltzmann equation)
-----------
PhononDrag2D: a 2D parabolic electron gas (mass m, chemical potential mu) and 2D longitudinal acoustic phonons
omega = c q coupled by A |g(q)|^2 (deformation potential D^2 q / (2 rho c) by default), the phonons OUT of
equilibrium.  The linearized two-species operator (interspecies.py conventions, f = f0 + w phi, w = f(1 -+ f)) is
        phi.C.phi = sum_processes P (phi_k + phi_q - phi_k')^2,   P = 2 pi |g|^2 f_k N_q (1 - f_k') delta(...),
plus the intrinsic relaxation of each species (electrons: impurities, a ConstantRate gamma_e(E); phonons: boundaries
(Casimir, c/L), point defects, gamma_b(q)).  Rotation invariance decouples the angular harmonics exactly; the
response to a field along x lives in the l = 1 sector phi_k = cos(theta_k) xi(E), phi_q = cos(theta_q) chi(q).
There the momentum delta function fixes the angle between k and q,  cos a = (2 m omega - q^2) / (2 k q), and the
reduced operator is
        x.C.x = sum_{E, q} W(E, q) |xi(E) k^ + chi(q) q^ - xi(E + omega) k'^|^2,
        W = m^2 h dq A|g(q)|^2 N(omega) f(E) (1 - f(E + omega)) / ((2 pi)^2 k |sin a|)
on an energy grid of step h and phonon momenta q_i = i h / c (so that omega_i = i h: the energy delta is exact);
1/(k |sin a|) = 1/sqrt(k^2 - b^2), b = (2 m omega - q^2)/2q, is averaged over the energy cell analytically (k^2 is
linear in E), which integrates the backscattering edge q -> k + k' exactly.
It is symmetric, positive and conserves momentum exactly (C.(k, q) = 0: xi = k, chi = q is a drift).  With charge
(electric field E) and heat (-grad T / T) forces, L = (1/T) B.(C + D)^-1.B (Onsager symmetric), the thermopower
S = L_ch / (T L_cc) (charge q = 1: electrons have S of the opposite sign), and its drag part is the electric current
driven by the phonon heat force (equal to the drag Peltier coefficient / T).
Closed forms (tested):
  * the phonon decay rate by electrons (Landau damping, degenerate, A|g|^2 = D^2 q / (2 rho c)):
        1/tau_pe(q) = m D^2 q / (2 pi rho v |sin a|),   v, a at the energy mu - omega/2;
  * Herring's phonon-drag thermopower (C. Herring, Phys. Rev. 96, 1163 (1954); in 2D:
    D. G. Cantrell and P. N. Butcher, J. Phys. C 20, 1985 (1987))
        S_drag = (1 / (d n q)) sum_q C_q tau_p(q) / tau_pe(q),   C_q = omega dN/dT,   1/tau_p = 1/tau_pe + 1/tau_b,
    exact when the electrons relax their momentum fast (they do not feed it back), saturating at C_ph / (d n q) when
    the electrons are the only sink of phonon momentum, and vanishing linearly with tau_b (clamped phonons);
    at T << T_BG with boundary scattering:  S_drag = tau_b m D^2 pi^2 T^3 / (30 n rho v_F c^3)  (2D, ~T^3);
  * the resistivity with drifting phonons (variational, trial xi = k): every phonon contributes to the resistivity
    with the factor tau_p / tau_b = (1 + tau_b / tau_pe)^-1 (R. Peierls, Ann. Phys. 4, 121 (1930); M. Bailyn, Phys.
    Rev. 112, 1587 (1958); Ziman Ch. 9):
        rho_var = [sum_q N(N + 1) q_x^2 gamma_pe gamma_b / (gamma_pe + gamma_b) + gamma_e T m n] / (T n^2)
    (sum_q = int d^2q / (2 pi)^2, constant gamma_e);
    clamped phonons (gamma_b -> infinity): the Bloch-Gruneisen resistivity bloch_gruneisen_2d; no phonon relaxation
    and no impurities: total momentum is conserved and rho = 0 (rho ~ gamma, the drift being the exact solution).
  * clamped phonons and a constant gamma_e: Mott's diffusion thermopower S_diff = pi^2 T / (3 mu) (2D).
PhononDrag2D.transport() returns L, sigma, S, S_diff, S_drag, Pi_drag, kappa (clamped=True: phonons held in
equilibrium, the drag correction to sigma is transport()['sigma'] - transport(clamped=True)['sigma']); herring(),
variational_resistivity(), phonon_decay_rate(); the closed forms phonon_decay_rate_2d and herring_drag_2d.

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

    @property
    def inelastic(self):
        """True in mode 'inelastic': Lifetimes needs the temperature (thermal measure m (-df0/dE))."""
        return self.mode == "inelastic"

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


# ====================================================================== Frohlich coupling (polar LO phonons)
class _LOMode:
    """One dispersionless longitudinal optical branch omega_LO (the phonons attribute of the Frohlich vertices)."""
    n_modes = 1

    def __init__(self, omega):
        self.omega = float(omega)


class _FrohlichVertex:
    """Common part of the Frohlich vertices for ElectronPhononChannel: (omega_LO, A |g(q)|^2 |<u_l|u_l'>|^2) for every
    pair, q = k_l - k_l' (the overlap is 1 for one-band models).  q = 0 pairs (same state) get |g|^2 = 0: they never
    exchange an LO phonon (|E_l - E_l'| = 0 != omega_LO)."""

    def couplings(self, st, rows):
        k = st.k
        q = np.linalg.norm(k[rows, None, :] - k[None, :, :], axis=-1)
        g2 = np.zeros(q.shape)
        ok = q > 1e-12
        g2[ok] = self.g2(q[ok])
        if st.u.shape[1] > 1:
            g2 = g2 * np.abs(np.conj(st.u[rows]) @ st.u.T) ** 2
        return np.full(q.shape + (1,), self.omega), g2[..., None]


class FrohlichBulk:
    """Frohlich coupling of electrons to the LO phonons of a bulk (3D) polar crystal (module text):
        V |g(q)|^2 = 2 pi e2_p omega_LO / q^2,   e2_p = e2 (1/eps_inf - 1/eps_0),
    the polaron constant alpha = e2_p sqrt(m / (2 omega_LO)) (H. Frohlich, Adv. Phys. 3, 325 (1954)).  The package's
    electrons are 2D, so the bulk vertex provides the closed forms of a 3D parabolic band (rates, RTA mobility) and is
    the parent of FrohlichQuantumWell."""

    def __init__(self, omega_LO, eps_inf, eps_0, e2=1.0):
        if not eps_0 > eps_inf > 0:
            raise ValueError("FrohlichBulk: eps_0 > eps_inf > 0 (a polar crystal)")
        self.omega, self.eps_inf, self.eps_0 = float(omega_LO), float(eps_inf), float(eps_0)
        self.e2p = float(e2) * (1.0 / eps_inf - 1.0 / eps_0)
        self.phonons = _LOMode(self.omega)

    def alpha(self, mass):
        """Dimensionless Frohlich constant alpha = e2_p sqrt(m / (2 omega_LO))."""
        return self.e2p * np.sqrt(mass / (2 * self.omega))

    def g2(self, q):
        """V |g(q)|^2 (per unit volume)."""
        return TWO_PI * self.e2p * self.omega / np.asarray(q, float) ** 2

    def rates(self, E, T, mass):
        return polar_optical_rates_3d(E, self.omega, self.alpha(mass), T)

    def mobility(self, T, mass):
        return polar_optical_mobility_3d(T, self.omega, self.alpha(mass), mass)


class FrohlichQuantumWell(_FrohlichVertex, FrohlichBulk):
    """2D electrons (zero thickness) coupled to the bulk LO phonons of the surrounding polar crystal, the bulk vertex
    summed over q_z:  A |g(q)|^2 = pi e2_p omega_LO / q  (S. Das Sarma and B. A. Mason, Ann. Phys. 163, 78 (1985)).
    A vertex for ElectronPhononChannel(mode='inelastic') on shell_stack states (spacing omega_LO / integer)."""

    def g2(self, q):
        return np.pi * self.e2p * self.omega / np.asarray(q, float)


class FrohlichMonolayer(_FrohlichVertex):
    """Frohlich coupling of a polar monolayer to its own (2D) LO phonon (T. Sohier, M. Calandra and F. Mauri, PRB 94,
    085415 (2016)):
        A |g(q)|^2 = G0 erfc(q sigma / 2)^2 / eps(q)^2,   eps(q) = kappa + r_eff q,
        G0 = (2 pi e2 Z)^2 / (2 A_c M omega_LO)
    (Born charge Z, reduced mass M of the polar mode, cell area A_c; give G0 directly or Z, mass, cell_area).
    kappa = (eps_above + eps_below)/2 the environment, r_eff the screening length of the layer, sigma its effective
    thickness.  Unlike the bulk 1/q, the coupling is finite at q -> 0.  A vertex for ElectronPhononChannel
    (mode='inelastic') on shell_stack states."""

    def __init__(self, omega_LO, G0=None, Z=None, mass=None, cell_area=None, kappa=1.0, r_eff=0.0, sigma=0.0,
                 e2=1.0):
        self.omega = float(omega_LO)
        if G0 is None:
            if Z is None or mass is None or cell_area is None:
                raise ValueError("FrohlichMonolayer: give G0, or Z, mass and cell_area")
            G0 = (TWO_PI * e2 * Z) ** 2 / (2 * cell_area * mass * self.omega)
        self.G0, self.kappa, self.r_eff, self.sigma = float(G0), float(kappa), float(r_eff), float(sigma)
        self.phonons = _LOMode(self.omega)

    def g2(self, q):
        from scipy.special import erfc
        q = np.asarray(q, float)
        return self.G0 * erfc(0.5 * q * self.sigma) ** 2 / (self.kappa + self.r_eff * q) ** 2


def polar_optical_rates_3d(E, omega, alpha, T):
    """Golden-rule rates of a 3D parabolic band (energy E > 0 from the band bottom, no degeneracy) with the bulk
    Frohlich coupling (module text; Lundstrom (2000) Ch. 2, Ridley (1999) Ch. 3):
        abs, em    the out-scattering rates (absorption ~ n(omega), emission ~ n + 1 above the threshold E = omega),
        m_abs, m_em  the momentum-relaxation rates (weight 1 - k.k'/k^2), and the sums 'total', 'momentum'."""
    E = np.atleast_1d(np.asarray(E, float))
    n = bose(omega, T)
    x = omega / E
    pre = alpha * omega * np.sqrt(x)
    ash = np.arcsinh(np.sqrt(1 / x))
    above = E > omega
    xe = np.where(above, x, 0.5)
    ashe = np.where(above, np.arcsinh(np.sqrt(np.clip(1 / xe - 1, 0, None))), 0.0)
    out = dict(abs=2 * pre * n * ash,
               em=np.where(above, 2 * pre * (n + 1) * ashe, 0.0),
               m_abs=alpha * omega * n * _momentum_abs_factor(E / omega),
               m_em=np.where(above, pre * (n + 1) * (np.sqrt(np.clip(1 - xe, 0, None)) + xe * ashe), 0.0))
    out["total"] = out["abs"] + out["em"]
    out["momentum"] = out["m_abs"] + out["m_em"]
    return out


def _momentum_abs_factor(y):
    """sqrt(x) (sqrt(1 + x) - x asinh(1/sqrt(x))), x = omega/E = 1/y (the absorption momentum rate / alpha omega n),
    with the series 2/3 - y/5 + 3 y^2/28 - 5 y^3/72 for y < 1e-3 (no cancellation at E << omega)."""
    y = np.asarray(y, float)
    small = y < 1e-3
    ys = np.where(small, y, 1.0)
    x = 1 / np.where(small, 1.0, y)
    exact = np.sqrt(x) * (np.sqrt(1 + x) - x * np.arcsinh(np.sqrt(1 / x)))
    series = 2 / 3 - ys / 5 + 3 * ys ** 2 / 28 - 5 * ys ** 3 / 72
    return np.where(small, series, exact)


def polar_optical_mobility_3d(T, omega, alpha, mass):
    """Mobility (charge 1) of a nondegenerate 3D parabolic band limited by polar-optical scattering in the
    relaxation-time approximation with the momentum rate:  mu = <<tau_m>> / m,
        <<tau_m>> = int dE E^(3/2) e^(-E/T) tau_m(E) / int dE E^(3/2) e^(-E/T)
    (Lundstrom (2000) Ch. 3).  Low T: tau_m -> 3 / (2 alpha omega n(omega)), so mu -> mu_low = 3 / (2 m alpha omega
    n(omega)) ~ exp(omega/T) (activated; first correction mu / mu_low = 1 + (3/4) T / omega).  The RTA is not
    exact for this inelastic scattering (Howarth and Sondheimer 1953); returns (mu, mu_low)."""
    from scipy.integrate import quad
    T = float(T)

    def num(E):
        return E ** 1.5 * np.exp(-E / T) / polar_optical_rates_3d(E, omega, alpha, T)["momentum"][0]

    top = max(60 * T, 2 * omega)
    a = quad(num, 0, omega, limit=400, epsabs=0, epsrel=1e-11)[0]
    a += quad(num, omega, top, limit=400, epsabs=1e-13 * a, epsrel=1e-10)[0]      # above the emission threshold
    b = quad(lambda E: E ** 1.5 * np.exp(-E / T), 0, top, epsabs=0, epsrel=1e-12)[0]
    mu_low = 3 / (2 * mass * alpha * omega * bose(omega, T))
    return a / b / mass, mu_low


def polar_optical_rates_qw(E, omega, alpha, mass, T, mu=None):
    """Closed-form rates of a 2D parabolic band (band energy E > 0) coupled to bulk LO phonons (FrohlichQuantumWell):
        1/tau_abs = 2 alpha omega n sqrt(2 m omega) K(4 k k'/(k + k')^2) / (k + k'),  k'^2 = k^2 + 2 m omega,
        1/tau_em  = the same with n + 1 and k'^2 = k^2 - 2 m omega (E > omega),
    K the complete elliptic integral of parameter m (scipy.special.ellipk); at the band bottom 1/tau_abs = pi alpha
    omega n.  With mu (the chemical potential, from the band bottom) the Pauli factors of the final states are
    included as in ElectronPhononChannel: n -> n + f(E + omega), n + 1 -> n + 1 - f(E - omega)."""
    from scipy.special import ellipk
    E = np.atleast_1d(np.asarray(E, float))
    n = bose(omega, T)
    k = np.sqrt(2 * mass * E)
    pre = 2 * alpha * omega * np.sqrt(2 * mass * omega)
    ka = np.sqrt(k ** 2 + 2 * mass * omega)
    fa = n if mu is None else n + fermi(E + omega - mu, T)
    absr = pre * fa * ellipk(4 * k * ka / (k + ka) ** 2) / (k + ka)
    above = E > omega
    ke = np.sqrt(np.clip(k ** 2 - 2 * mass * omega, 0, None))
    fe = n + 1 if mu is None else n + 1 - fermi(E - omega - mu, T)
    em = np.where(above, pre * fe * ellipk(np.where(above, 4 * k * ke / (k + ke) ** 2, 0.0)) / (k + ke), 0.0)
    return dict(abs=absr, em=em, total=absr + em)


def polar_optical_rates_2d(E, omega, g2, mass, T, mu=None, n_phi=2001):
    """Rates of a 2D parabolic band (band energy E > 0) for any isotropic 2D coupling A|g(q)|^2 = g2(q) (e.g.
    FrohlichMonolayer.g2) by an independent angular quadrature (Gauss-Legendre in the scattering angle):
        1/tau_abs = (m / 2 pi) (n + f(E + omega)) int_0^2pi dphi g2(|k' - k|),  k'^2 = k^2 + 2 m omega,
    emission alike (n + 1 - f(E - omega), E > omega); without mu the Pauli factors are dropped."""
    E = np.atleast_1d(np.asarray(E, float))
    x, wx = np.polynomial.legendre.leggauss(n_phi)
    phi, wphi = np.pi * (x + 1), np.pi * wx
    n = bose(omega, T)

    def ang(k, kp):
        q = np.sqrt(np.clip(k[:, None] ** 2 + kp[:, None] ** 2 - 2 * k[:, None] * kp[:, None] * np.cos(phi), 1e-300,
                            None))
        return g2(q) @ wphi
    k = np.sqrt(2 * mass * E)
    ka = np.sqrt(k ** 2 + 2 * mass * omega)
    fa = n if mu is None else n + fermi(E + omega - mu, T)
    absr = mass / TWO_PI * fa * ang(k, ka)
    above = E > omega
    ke = np.sqrt(np.clip(k ** 2 - 2 * mass * omega, 0, None))
    fe = n + 1 if mu is None else n + 1 - fermi(E - omega - mu, T)
    em = np.where(above, mass / TWO_PI * fe * ang(k, ke), 0.0)
    return dict(abs=absr, em=em, total=absr + em)


def frohlich_monolayer_rate(E, mu, mass, omega, G, T):
    """Decay rate of a 2D parabolic band (energy E from the chemical potential mu, one spin) with a constant coupling
    A|g|^2 = G (FrohlichMonolayer with r_eff = sigma = 0, G = G0 / kappa^2):
        Gamma(E) = m G [n + f(E + omega) + (n + 1 - f(E - omega)) Theta(E + mu - omega)]."""
    E = np.asarray(E, float)
    n = bose(omega, T)
    return mass * G * (n + fermi(E + omega, T) + np.where(E + mu > omega, n + 1 - fermi(E - omega, T), 0.0))


def frohlich_monolayer_conductivity(T, mu, mass, omega, G, energies=None):
    """Conductivity (per unit charge^2, one spin) of the 2D parabolic band with a constant Frohlich coupling: the
    scattering is isotropic, so the full linearized Boltzmann solution is psi = v / Gamma(E) and
        sigma = (1 / 2 pi) int dE (-df0/dE) (E + mu) / Gamma(E)
    (scipy quad; or the midpoint sum on equally spaced `energies`, the quadrature of shell_stack).  Returns
    (sigma, rho_low) with the activated low-T limit (T << omega << mu):  rho -> 12 pi m G e^(-omega/T) / mu."""
    from scipy.integrate import quad
    integrand = lambda E: minus_df0_fermi(E, T) * (E + mu) / frohlich_monolayer_rate(E, mu, mass, omega, G, T)
    if energies is None:
        lo = max(-mu, -60 * T)
        pts = [p for p in (omega - mu,) if lo < p < 60 * T]
        sig = quad(integrand, lo, 60 * T, points=pts or None, limit=400, epsabs=0, epsrel=1e-12)[0] / TWO_PI
    else:
        E = np.asarray(energies, float)
        sig = float(np.sum(integrand(E))) * float(E[1] - E[0]) / TWO_PI
    return sig, 12 * np.pi * mass * G * np.exp(-omega / T) / mu


def minus_df0_fermi(E, T):
    """-df0/dE = 1 / (4 T cosh^2(E / 2T)) of the Fermi function (energies from mu)."""
    return 0.25 / (T * np.cosh(np.clip(0.5 * np.asarray(E, float) / T, -350, 350)) ** 2)


# ====================================================================== phonon drag (coupled Boltzmann equation)
class PhononDrag2D:
    """Coupled linearized Boltzmann equation of a 2D parabolic electron gas and 2D longitudinal acoustic phonons
    omega = c q, with the phonons out of equilibrium (module text, PHONON DRAG).
    mass, mu  electron band k^2 / 2m (one spin, chemical potential mu from the band bottom, T << mu)
    c, density, D  sound velocity, mass density per area, deformation potential: A|g(q)|^2 = D^2 q / (2 rho c);
              or g2(q) a callable A|g(q)|^2
    gamma_e   intrinsic electron momentum relaxation (impurities): a number or a callable gamma_e(E), E from mu
    gamma_b   intrinsic phonon relaxation (boundaries c/L, point defects): a number or a callable gamma_b(q)
    T         temperature; the grids: electron energies E_i = i h in [-window T, window T] (cut at the band
              bottom), phonons q_j = j h / c up to omega = window T (and q <= q_max), h = T / steps.
    The process weights carry the energy-cell average of 1/(k |sin a|) (product integration: k^2 - b^2 is linear in
    E, so the integrable 1/sqrt singularity at the backscattering edge q -> k + k' is integrated exactly); processes
    whose cell centre lies outside |cos a| < 1 are dropped.
    Phonon modes that neither couple to the electrons nor relax (gamma_b = 0 beyond q = 2 k_F) are left out (their
    ballistic heat current is not in L_hp,hp)."""

    def __init__(self, mass, mu, c, T, gamma_e=0.0, gamma_b=0.0, D=None, density=1.0, g2=None, steps=4,
                 window=30.0, q_max=np.inf):
        self.mass, self.mu, self.c, self.T = float(mass), float(mu), float(c), float(T)
        if g2 is None:
            if D is None:
                raise ValueError("PhononDrag2D: give the deformation potential D or g2(q)")
            D, rho = float(D), float(density)
            g2 = lambda q: D ** 2 * q / (2 * rho * self.c)
        self.g2, self.gamma_e, self.gamma_b = g2, gamma_e, gamma_b
        h = self.T / steps
        self.h = h
        W = window * self.T
        i0 = int(np.floor(min(W, self.mu - h) / h))
        self.E = h * np.arange(-i0, int(np.floor(W / h)) + 1)                     # electron energies from mu
        jmax = int(np.floor(W / h))
        q = h * np.arange(1, jmax + 1) / self.c
        self.q = q[q <= q_max]
        self.omega = self.c * self.q
        self.k = np.sqrt(2 * self.mass * (self.E + self.mu))
        self.n_e, self.n_p = len(self.E), len(self.q)
        self._build()

    # ------------------------------------------------------------------ the reduced (l = 1) operator
    def _build(self):
        m, T, h, c = self.mass, self.T, self.h, self.c
        E, k, q, om = self.E, self.k, self.q, self.omega
        ne, npn = self.n_e, self.n_p
        I, J = np.meshgrid(np.arange(ne), np.arange(1, npn + 1), indexing="ij")
        I, J = I.ravel(), J.ravel()
        I2 = I + J                                                         # final electron state (omega_j = j h)
        keep = I2 < ne
        I, J, I2 = I[keep], J[keep], I2[keep]
        qq, ww = q[J - 1], om[J - 1]
        k1, k2 = k[I], k[I2]
        cosa = (2 * m * ww - qq ** 2) / (2 * k1 * qq)
        ok = np.abs(cosa) < 1
        I, J, I2, qq, ww, k1, k2, cosa = I[ok], J[ok], I2[ok], qq[ok], ww[ok], k1[ok], k2[ok], cosa[ok]
        sina = np.sqrt(1 - cosa ** 2)
        # cell average of 1/(k |sin a|) = 1/sqrt(k^2 - b^2), b = (2 m omega - q^2) / 2q, k^2 = 2 m (E + mu)
        b2 = ((2 * m * ww - qq ** 2) / (2 * qq)) ** 2
        X = lambda e: np.clip(2 * m * (e + self.mu) - b2, 0, None)
        inv_ks = (np.sqrt(X(E[I] + 0.5 * h)) - np.sqrt(X(E[I] - 0.5 * h))) / (m * h)
        N = bose(ww, T)
        f1, f2 = fermi(E[I], T), fermi(E[I2], T)
        Wt = m ** 2 * h * (h / c) * self.g2(qq) * N * f1 * (1 - f2) * inv_ks / TWO_PI ** 2
        # unit vectors: k^ = (1, 0), q^ = (cos a, sin a), k'^ = (k + q cos a, q sin a) / k'
        kk = (k1 + qq * cosa) / k2
        qk = (k1 * cosa + qq) / k2
        P = ne + J - 1
        n = ne + npn
        C = np.zeros((n, n))
        for a, b, val in ((I, I, Wt), (P, P, Wt), (I2, I2, Wt), (I, P, Wt * cosa), (P, I, Wt * cosa),
                          (I, I2, -Wt * kk), (I2, I, -Wt * kk), (P, I2, -Wt * qk), (I2, P, -Wt * qk)):
            np.add.at(C, (a, b), val)
        self.C = C
        self.process = dict(i=I, j=J, i2=I2, weight=Wt, cosa=cosa, sina=sina)
        # measures of the l = 1 sector: sum_k w cos^2 -> (m / 4 pi) sum_i h w_i;  sum_q W cos^2 -> (1/4 pi) sum q dq W
        self.w_e = fermi(E, T) * (1 - fermi(E, T))
        Nq = bose(om, T)
        self.w_p = Nq * (1 + Nq)
        self.mu_e = m * h * self.w_e / (4 * np.pi)
        self.mu_p = (h / c) * q * self.w_p / (4 * np.pi)
        v = k / m
        self.B = np.zeros((n, 3))
        self.B[:ne, 0] = self.mu_e * v                                     # charge current
        self.B[:ne, 1] = self.mu_e * v * E                                 # electron heat current
        self.B[ne:, 2] = self.mu_p * c * om                                # phonon heat current
        ge = self.gamma_e(E) if callable(self.gamma_e) else np.full(ne, float(self.gamma_e))
        gb = self.gamma_b(q) if callable(self.gamma_b) else np.full(npn, float(self.gamma_b))
        self.relax = np.r_[self.mu_e * ge, self.mu_p * gb]                 # D (diagonal)

    def operator(self):
        """The symmetric reduced electron-phonon operator C (n_e + n_p square): x.C.x = sum P |xi k^ + chi q^ -
        xi' k'^|^2 for x = (xi(E_i), chi(q_j))."""
        return self.C

    def drift(self):
        """The drifting distribution x = (k(E_i), q_j): C x = 0 (momentum conservation)."""
        return np.r_[self.k, self.q]

    def phonon_decay_rate(self):
        """Landau damping 1/tau_pe(q_j) of the phonons by the electrons, from the phonon diagonal of C."""
        d = np.diag(self.C)[self.n_e:]
        return np.where(self.mu_p > 0, d / np.where(self.mu_p > 0, self.mu_p, 1.0), 0.0)

    def density(self):
        """Electron density of the Drude sums (one spin): n = m sum_k w v_x^2 / T (= m mu / 2 pi for T << mu)."""
        return float(self.mass * np.sum(self.mu_e * (self.k / self.mass) ** 2) / self.T)

    def _active(self, clamped):
        A = self.C + np.diag(self.relax)
        idx = np.arange(self.n_e) if clamped else np.flatnonzero(np.diag(A) > 0)
        if clamped and np.any(np.diag(A)[idx] <= 0):
            raise ValueError("PhononDrag2D: electrons without relaxation")
        return A, idx

    def transport(self, clamped=False):
        """Onsager matrix L_ij = (1/T) B_i.(C + D)^-1.B_j for the currents (charge, electron heat, phonon heat) and
        the forces (E, -grad T / T, -grad T / T), and from it
            sigma = L_cc;  S = (L_c,he + L_c,hp) / (T sigma), split into S_diff and S_drag = L_c,hp / (T sigma);
            Pi_drag = L_hp,c / sigma (the phonon heat current per electric current: Pi_drag = T S_drag, Kelvin);
            kappa = (L_hh - L_hc^2 / L_cc) / T  (h = he + hp, open circuit).
        clamped=True: the phonons held in equilibrium (chi = 0; only the electron block), no drag."""
        A, idx = self._active(clamped)
        B = self.B[idx]
        X = _scaled_solve(A[np.ix_(idx, idx)], B)
        L = B.T @ X / self.T
        sig = L[0, 0]
        Lh = L[0, 1] + L[0, 2]
        Lhh = L[1, 1] + 2 * L[1, 2] + L[2, 2]
        return dict(L=L, sigma=sig, rho=1 / sig, S=Lh / (self.T * sig), S_diff=L[0, 1] / (self.T * sig),
                    S_drag=L[0, 2] / (self.T * sig), Pi_drag=L[2, 0] / sig, kappa=(Lhh - Lh ** 2 / sig) / self.T,
                    x=X)

    def peltier_drag(self):
        """Drag Peltier coefficient from the response to the electric field alone (one solve with the charge source):
        the phonon heat current per electric current, Pi_drag = J_Q,ph / J."""
        A, idx = self._active(False)
        x = _scaled_solve(A[np.ix_(idx, idx)], self.B[idx, 0])
        return float(self.B[idx, 2] @ x) / float(self.B[idx, 0] @ x)

    def seebeck_drag(self):
        """Drag thermopower from the response to the phonon heat force alone: S_drag = J(phonon force) / (T sigma)."""
        A, idx = self._active(False)
        x = _scaled_solve(A[np.ix_(idx, idx)], self.B[idx, 2])
        y = _scaled_solve(A[np.ix_(idx, idx)], self.B[idx, 0])
        return float(self.B[idx, 0] @ x) / float(self.B[idx, 0] @ y) / self.T

    def herring(self):
        """Herring's phonon-drag thermopower (C. Herring, Phys. Rev. 96, 1163 (1954); 2D: Cantrell and Butcher, J.
        Phys. C 20, 1985 (1987)) with this operator's Landau damping:
            S_H = (1 / (2 n)) sum_q C_q tau_p / tau_pe,   C_q = omega^2 N (N + 1) / T^2,  1/tau_p = 1/tau_pe + gamma_b,
        sum_q = int q dq / 2 pi.  Exact limit of S_drag when the electrons relax fast (gamma_e -> infinity, constant)."""
        gpe = self.phonon_decay_rate()
        gb = self.gamma_b(self.q) if callable(self.gamma_b) else np.full(self.n_p, float(self.gamma_b))
        Cq = self.omega ** 2 * self.w_p / self.T ** 2
        tot = gpe + gb
        frac = np.where(tot > 0, gpe / np.where(tot > 0, tot, 1.0), 0.0)
        return float(np.sum((self.h / self.c) * self.q * Cq * frac) / TWO_PI) / (2 * self.density())

    def variational_resistivity(self, clamped=False):
        """Lowest-order variational resistivity, trial xi = k(E) (rigid electron drift) and the best chi(q) for it:
            rho_var = T (x.(C + D).x) / (B_c.x)^2 >= rho;  chi_j = -(C + D)_{j,e}.xi / (C + D)_jj,
        i.e. every phonon resists with gamma_pe gamma_b / (gamma_pe + gamma_b) (module text); clamped=True: chi = 0
        (phonons in equilibrium; the Bloch-Gruneisen variational resistivity)."""
        A = self.C + np.diag(self.relax)
        xi = self.k
        quad = xi @ A[:self.n_e, :self.n_e] @ xi
        if not clamped:
            cross = A[self.n_e:, :self.n_e] @ xi
            dpp = np.diag(A)[self.n_e:]
            on = dpp > 0
            quad -= np.sum(cross[on] ** 2 / dpp[on])
        return self.T * quad / float(self.B[:self.n_e, 0] @ xi) ** 2


def _scaled_solve(A, B):
    """Solve the symmetric positive system A x = B with Jacobi scaling (the thermal measures of the states span many
    orders of magnitude: N(N + 1) ~ e^(-omega/T))."""
    d = 1.0 / np.sqrt(np.diag(A))
    y = sla.solve(A * np.outer(d, d), (B.T * d).T, assume_a="sym")
    return (y.T * d).T


def phonon_decay_rate_2d(q, T, mass, mu, c, D, density, exact=True):
    """Landau damping of a 2D LA phonon by a 2D parabolic electron gas (deformation potential, one spin):
        exact:  1/tau_pe = (m^2 D^2 / (2 pi rho c)) int dE (f(E) - f(E + omega)) / (k |sin a|),
                k^2 = 2 m (E + mu), k |sin a| = sqrt(k^2 - b^2), b = (2 m omega - q^2) / 2q  (scipy quad);
        degenerate (exact=False):  m D^2 q / (2 pi rho v |sin a|) at E = -omega/2."""
    from scipy.integrate import quad
    q = np.atleast_1d(np.asarray(q, float))
    out = []
    for qq in q:
        om = c * qq
        b2 = ((2 * mass * om - qq ** 2) / (2 * qq)) ** 2
        if not exact:
            k2 = 2 * mass * (mu - 0.5 * om)
            out.append(mass ** 2 * D ** 2 * om / (TWO_PI * density * c * np.sqrt(k2 - b2)) if k2 > b2 else 0.0)
            continue
        lo = max(b2 / (2 * mass) - mu, -mu, -60 * T - om)
        f = lambda E: (fermi(E, T) - fermi(E + om, T)) / np.sqrt(max(2 * mass * (E + mu) - b2, 1e-300))
        top = 60 * T
        val = quad(f, lo, top, limit=500, epsabs=0, epsrel=1e-11)[0] if lo < top else 0.0
        out.append(mass ** 2 * D ** 2 / (TWO_PI * density * c) * val)
    return np.array(out)


def herring_drag_2d(T, mass, mu, c, D, density, gamma_b):
    """Herring's phonon-drag thermopower of the 2D electron gas (charge 1, one spin; electrons in the degenerate
    limit, Landau damping phonon_decay_rate_2d(exact=False), q < 2 k_F):
        S = (1 / 2n) int q dq / 2 pi  C_q gamma_pe / (gamma_pe + gamma_b),  n = m mu / 2 pi;
    returns (S, S_low) with the weak-coupling low-T law (gamma_pe << gamma_b, T << T_BG = 2 c k_F)
        S_low = pi^2 m D^2 T^3 / (30 n rho v_F c^3 gamma_b)."""
    from scipy.integrate import quad
    kF = np.sqrt(2 * mass * mu)
    n = mass * mu / TWO_PI

    def integrand(q):
        om = c * q
        Nq = bose(om, T)
        gpe = phonon_decay_rate_2d(q, T, mass, mu, c, D, density, exact=False)[0]
        return q * (om / T) ** 2 * Nq * (1 + Nq) * gpe / (gpe + gamma_b) / TWO_PI
    q_edge = 2 * np.sqrt(2 * mass * mu - (mass * c) ** 2)             # k(mu - omega/2) = |b|: backscattering edge
    top = min(q_edge * (1 - 1e-12), 60 * T / c)
    S = quad(integrand, 0, top, limit=500, epsabs=0, epsrel=1e-10)[0] / (2 * n)
    S_low = np.pi ** 2 * mass * D ** 2 * T ** 3 / (30 * n * density * (kF / mass) * c ** 3 * gamma_b)
    return S, S_low
