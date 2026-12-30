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

PHONON DRAG WITH LATTICE PHONONS (LatticeDrag2D)
--------------------------------
The same coupled problem with a general phonon set: all branches of a force-constant model (phonon_scattering.
Dynamics, a models.phonons model, a monolayer phonopy PhononTable, LatticePhonons) or the continuum, on phonon States
of any sampling (phonon_scattering.grid_states: the Brillouin zone, closed under q + q', with three-phonon
scattering; polar_phonon_states: a fine polar grid around Gamma for T << Theta_D), with the phonon collision
operator of phonon_scattering (three-phonon full or Callaway, Tamura isotopes, Casimir boundaries;
phonon_scattering.collision_matrix).  The carriers are an isotropic 2D band (ParabolicBand: electrons, or magnons
with stats 'bose'; DiracBand: chiral graphene-like electrons), f = f0 + w phi with
    phi(E, theta) = sum_l [xi_lc(E) cos l theta + xi_ls(E) sin l theta],   l = 1 .. harmonics,
piecewise constant on energy cells E_i = i h, and every phonon state p = (q, nu) keeps its own chi_p.  For each
phonon state and initial energy the momentum delta function fixes the two carrier angles theta = phi_q +- a,
cos a = b / k,  b = (k'^2 - k^2 - q^2) / 2q  (k' = k(E + omega_p)), with the Jacobian of the angular integral
    sum_k delta(E_k + omega - E_k+q) = int dE / (2 pi)^2  sum_{+-}  k k' / (v v' q sqrt(k^2 - b^2)),
sqrt(k^2 - b^2) averaged over the energy cell (linear in E: exact for the parabolic band, as in PhononDrag2D).
The quadratic form
    x.C.x = sum_{i, p, +-} W |phi(E, theta) + chi_p - phi(E + omega_p, theta')|^2,
    W = g h m_p 2 pi A|g_p|^2 F(k, k') f(E) N(omega_p) (1 -+ f(E + omega_p)) k k' <1/sqrt(k^2 - b^2)> / (v v' q (2 pi)^2)
(g the flavour degeneracy, F the chirality (1 + cos theta_kk')/2 of DiracBand or a vertex factor of the coupling)
is symmetric and positive; the final carrier state is interpolated linearly in k between its two energy cells,
which keeps momentum conservation exact (C x = 0 for the drift xi = k, chi = q, for every phonon set).  The phonon
block is Sigma = diag(m n (n + 1)) C_ph of phonon_scattering.collision_matrix; the carrier block the impurity rate
gamma_e.  With one linear LA branch on the polar grid q_j = j h / c the l = 1 sector reproduces PhononDrag2D to
rounding (tested).  Electron-phonon vertex (LatticeDeformationPotential): the dilation of the centre-of-mass
displacement, A|g|^2 = A_c |sum_s D_s sqrt(M_s) q.e_s|^2 / (2 omega M_tot^2): LA modes couple, TA modes only
through their longitudinal admixture, optical modes vanish at q -> 0 and flexural (ZA, ZO) modes not at all at
linear order (a flat sheet is even under z -> -z, their polarization is odd; the two-ZA vertex D (grad h)^2 / 2 of
E. Mariani and F. von Oppen, PRL 100, 076801 (2008) is a two-phonon process: its resistivity and Herring drag are
in engines/flexural_two_phonon.py); here ZA phonons act on the drag only through the phonon collision operator
(membrane vertex ZA + ZA <-> LA/TA of phonon_scattering).
ExchangeStriction: magnons (ParabolicBand stats 'bose') with D(k, k') = -(beta/2) k.k'/2m: phonon drag of magnons
and magnon drag of phonons.  transport() gives the 6 x 6 Onsager matrix (charge, carrier heat, phonon heat; x, y)
and the xx quantities of PhononDrag2D; herring() the fast-carrier limit with the full phonon operator.
Closed forms: drag_thermopower_low_T (Herring T^3 law of any isotropic band; Dirac: ~ T^3 n^(-1/2), S. S. Kubakaddi,
PRB 79, 075417 (2009)) and drag_thermopower_equipartition_dirac (T >> T_BG: tau_b D^2 k_F^2 / 4 rho v_F^2, the
L D^2 E_F^2 T^0 law of S. V. Koniakhin and E. D. Eidelman, arXiv:1508.04098).

Other couplings for LatticeDrag2D: OpticalDeformationPotential (zeroth-order optical deformation potential D0 of
K. Kaasbjerg, K. S. Thygesen and K. W. Jacobsen, PRB 85, 115317 (2012), on EinsteinPhonons or lattice branches),
ContactCoupling (constant |g|^2, e.g. s-d exchange to a MagnonBranch: magnon drag), and static screening
(screening=eps(q): thomas_fermi_2d, lindhard_2d_static, dirac_rpa_static) of every coupling.  Closed forms:
optical_deformation_rate_2d, optical_deformation_rate_first_order_2d, acoustic_deformation_rate_2d,
polar_optical_momentum_rate_2d, rta_mobility_2d (Kaasbjerg Eqs. (18)-(32)); screened_drag_ratio_low_T (T^3 -> T^5);
magnon_drag_thermopower_3d (S. J. Watzman et al., PRB 94, 144407 (2016), Eq. (2)) and boson_heat_capacity_2d.

Units: hbar = k_B = 1; energies in the model unit, lengths in the lattice unit; sigma per unit q^2, per unit area,
one spin species (multiply by 2 for spin-degenerate electrons).
"""
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from . import linalg as LA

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

    def pair_rates_rows(self, states, idx):
        """Rows idx of pair_rates without the (P, P, nb) couplings of all pairs (lifetimes sparse_operator: the
        operator in CSR form, row block by row block).  The diagonal W_ll (the q = 0 extrapolation of _fill_forward)
        is left out: it cancels in the operator."""
        idx = np.asarray(idx, int)
        if self._cache is not None and self._cache[0] is states:
            om, g2 = self._cache[1][idx], self._cache[2][idx]
        else:
            om, g2 = self.coupling.couplings(states, idx)
        T = self.T
        if self.mode == "quasielastic":
            Wn = 2 * TWO_PI * g2 * thermal_factor(om / T)
            return np.sum(Wn, axis=-1) * states.kernel_rows(idx)
        if states.mode != "grid":
            raise ValueError("inelastic electron-phonon scattering needs states on an energy grid (shell_stack or "
                             "lifetimes.grid_states)")
        E = states.E
        dE = (E[idx, None] - E[None, :])[..., None]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            nn = np.where(om > 0, 1.0 / (2 * np.sinh(0.5 * om / T)), 0.0)
            ch = np.cosh(np.clip(0.5 * E / T, -700, 700))
        Wn = TWO_PI * g2 * nn * (self._delta(states, dE - om) + self._delta(states, dE + om))
        return np.sum(Wn, axis=-1) * (ch[idx, None] / ch[None, :])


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

    def __init__(self, states, channels, T, eta=1e-9, sparse=None, solver="auto"):
        super().__init__(states, channels, eta, sparse=sparse, solver=solver)
        self.T = float(T)

    def _s(self):
        return self.states.m * self.states.weights(self.T)

    def solve(self, B):
        if self._use_sparse():                       # Lifetimes.solve with T: the same symmetric form, CSR
            return super().solve(B)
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


def _scaled_solve(A, B, solver="auto", rtol=1e-13):
    """Solve the symmetric positive system A x = B with Jacobi scaling (the thermal measures of the states span many
    orders of magnitude: N(N + 1) ~ e^(-omega/T)).  Dense: LAPACK; CSR: engines.linalg.SymmetricSolver (conjugate
    gradients on the scaled matrix, relative residual rtol)."""
    if sp.issparse(A):
        d = 1.0 / np.sqrt(A.diagonal())
        y = LA.SymmetricSolver(LA.scale(A, d, d), solver, rtol=rtol).solve((np.asarray(B, float).T * d).T)
        return (y.T * d).T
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


# ====================================================================== phonon drag with lattice phonons
def _occupation(stats, E, T):
    return fermi(E, T) if stats == "fermi" else bose(E, T)


def _thermal_weight(stats, E, T):
    """f (1 - f) (fermions) or n (1 + n) (bosons) at energies E from the chemical potential."""
    f = _occupation(stats, E, T)
    return f * (1 - f) if stats == "fermi" else f * (1 + f)


class ParabolicBand:
    """Isotropic band E = k^2 / 2m + gap - mu, energies measured from the chemical potential mu.
    Electrons: stats 'fermi', gap 0 (band bottom at -mu, mu = E_F).  Magnons: stats 'bose', gap Delta >= mu (mu = 0
    for thermal magnons), the gap being the band bottom."""

    def __init__(self, mass, mu, gap=0.0, stats="fermi"):
        if stats not in ("fermi", "bose"):
            raise ValueError("stats must be 'fermi' or 'bose'")
        self.mass, self.mu, self.gap, self.stats = float(mass), float(mu), float(gap), stats
        self.bottom = self.gap - self.mu
        if stats == "bose" and self.bottom < 0:
            raise ValueError("ParabolicBand: bosons need mu <= gap")

    def k2(self, E):
        """k^2 (negative below the band bottom: the cell averages clip it)."""
        return 2 * self.mass * (np.asarray(E, float) - self.bottom)

    def k(self, E):
        return np.sqrt(np.clip(self.k2(E), 0.0, None))

    def velocity(self, E):
        return self.k(E) / self.mass

    def dos(self, E):
        """Density of states per area and flavour, k / (2 pi v) = m / 2 pi."""
        return np.full(np.shape(E), self.mass / TWO_PI)

    def form(self, cos):
        return 1.0

    def density(self):
        """Carrier density per flavour at T = 0 (fermions): k_F^2 / 4 pi = m mu / 2 pi."""
        return self.mass * self.mu / TWO_PI


class DiracBand:
    """Conduction band of a massless Dirac cone, E = v_F k - mu (n-doped, mu = E_F > 0 from the Dirac point, T << mu:
    the valence band is left out).  chiral: the pseudospin overlap |<u_k'|u_k>|^2 = (1 + cos theta_kk') / 2 of the
    intraband deformation-potential vertex (graphene; Castro Neto et al., RMP 81, 109 (2009);
    E. H. Hwang and S. Das Sarma, PRB 77, 115449 (2008))."""
    stats = "fermi"

    def __init__(self, v_F, mu, chiral=True):
        self.v_F, self.mu, self.chiral = float(v_F), float(mu), bool(chiral)
        if self.mu <= 0:
            raise ValueError("DiracBand: mu > 0 (n-doped)")
        self.bottom = -self.mu

    def k2(self, E):
        x = (np.asarray(E, float) + self.mu) / self.v_F
        return np.sign(x) * x ** 2

    def k(self, E):
        return np.clip((np.asarray(E, float) + self.mu) / self.v_F, 0.0, None)

    def velocity(self, E):
        return np.full(np.shape(E), self.v_F)

    def dos(self, E):
        return self.k(E) / (TWO_PI * self.v_F)

    def form(self, cos):
        return 0.5 * (1 + cos) if self.chiral else 1.0

    def density(self):
        return (self.mu / self.v_F) ** 2 / (4 * np.pi)


class _PhononSource:
    """Uniform access to the harmonic phonons of phonon_scattering.Dynamics (or a models.phonons model),
    ContinuumPhonons, LatticePhonons and inputs.phonopy.PhononTable (in-plane wave vectors of a monolayer table):
    modes(q) -> omega (P, nb), e (P, nb, n_sites, 3) mass-weighted polarization in the lattice gauge (phases
    e^{i q.R} of the cells only), v (P, nb, 2), u (P, nb, d) the flat polarization of the States (layout of
    Dynamics for a Dynamics source: sites x displacement directions)."""

    def __init__(self, src):
        from . import phonon_scattering as PS
        if isinstance(src, _PhononSource):
            self.__dict__.update(src.__dict__)
            return
        if not isinstance(src, (PS.Dynamics, ContinuumPhonons, LatticePhonons)) and hasattr(src, "extra") \
                and "force_blocks" in getattr(src, "extra", {}):
            src = PS.Dynamics(src)
        self.src = src
        if hasattr(src, "boson_modes"):                         # EinsteinPhonons, MagnonBranch (one-site bosons)
            self.kind, self.masses, self.n_sites = "boson", src.masses, 1
            self.comp, self.nd, self.cell_area = [0, 1, 2], 3, 1.0
        elif isinstance(src, PS.Dynamics):
            self.kind, self.masses, self.n_sites = "dynamics", src.masses, src.n_sites
            self.comp, self.nd, self.cell_area = list(src.comp), src.nd, src.lattice.cell_area
        elif isinstance(src, ContinuumPhonons):
            self.kind, self.masses, self.n_sites = "continuum", src.masses, 1
            self.comp, self.nd, self.cell_area = [0, 1, 2], 3, 1.0
        elif isinstance(src, LatticePhonons):
            self.kind, self.masses, self.n_sites = "lattice", src.masses, src.n_sites
            self.comp, self.nd, self.cell_area = [0, 1, 2], 3, src.area
        elif hasattr(src, "table") and hasattr(src, "positions"):                 # inputs.phonopy.PhononTable
            self.kind, self.masses, self.n_sites = "table", src.masses, src.n_atoms
            self.comp, self.nd = [0, 1, 2], 3
            self.cell_area = float(abs(np.cross(src.lattice[0, :2], src.lattice[1, :2])))
        else:
            raise TypeError("phonons: phonon_scattering.Dynamics, a models.phonons model, ContinuumPhonons, "
                            "LatticePhonons or a phonopy PhononTable")
        self.masses = np.asarray(self.masses, float)

    def unflatten(self, u):
        """(..., d) flat polarizations -> (..., n_sites, 3)."""
        u = np.asarray(u)
        e = u.reshape(u.shape[:-1] + (self.n_sites, self.nd))
        out = np.zeros(u.shape[:-1] + (self.n_sites, 3), complex)
        out[..., self.comp] = e
        return out

    def modes(self, q):
        q = np.atleast_2d(np.asarray(q, float))
        P = len(q)
        if self.kind == "dynamics":
            om, e, v = self.src.modes(q)
            u = np.swapaxes(e, 1, 2)                                            # (P, nb, d)
            return om, self.unflatten(u), v, u
        if self.kind == "table":
            q3 = np.c_[q, np.zeros(P)]
            om, ev = self.src.modes(q3)
            om = np.where(om > 0, om, 0.0)
            v = np.moveaxis(self.src.group_velocities(q3)[:2], 0, -1)             # (P, nb, 2)
            ph = np.exp(1j * q @ self.src.positions[:, :2].T)                      # position -> lattice gauge
            e = np.swapaxes(ev, 1, 2).reshape(P, -1, self.n_sites, 3) * ph[:, None, :, None]
            return om, e, v, e.reshape(P, -1, 3 * self.n_sites)
        if self.kind == "boson":
            om, e, v = self.src.boson_modes(q)
            return om, e, v, e.reshape(P, e.shape[1], -1)
        om, e = self.src.modes(q)
        if self.kind == "continuum":
            qn = np.linalg.norm(q, axis=1)
            qh = q / np.where(qn > 0, qn, 1.0)[:, None]
            c = [self.src.c_L] + ([float(self.src.c_T)] if self.src.c_T is not None else [])
            v = np.stack([np.where(om[:, s] > 0, 1.0, 0.0)[:, None] * c[s] * qh for s in range(len(c))], 1)
        else:                                                                       # LatticePhonons: numerical v
            dq = 1e-6
            v = np.stack([(self.src.modes(q + dq * np.eye(2)[a])[0] - self.src.modes(q - dq * np.eye(2)[a])[0])
                          / (2 * dq) for a in (0, 1)], -1)
        e = np.asarray(e, complex)
        return om, e, v, e.reshape(P, e.shape[1], -1)


def polar_phonon_states(phonons, dq, n_q, n_phi=16, branches=None, sigma=None, phase=0.5, omega_min=1e-12):
    """Phonon States on a polar grid around Gamma, q_j = j dq (j = 1 .. n_q), phi_b = 2 pi (b + phase) / n_phi:
    the fine small-q sampling that drag at T << Theta_D needs (a Brillouin-zone grid, phonon_scattering.grid_states,
    resolves 2 k_F only for k_F ~ 1/a).  Measure m = q dq dphi / (2 pi)^2 (sum_l m_l F_l = sum_nu int d^2q/(2 pi)^2
    F), E = omega, v, u (layout of _PhononSource), q = k (not folded); stats 'bose', mode 'grid' with Gaussian width
    sigma for elastic channels (Tamura; default 2 dq max|v|).  Not closed under q + q' (no three-phonon channel:
    use collision_matrix(method='callaway') with model rates, or grid_states).
    phonons: phonon_scattering.Dynamics or a models.phonons model, ContinuumPhonons, LatticePhonons, PhononTable."""
    src = _PhononSource(phonons)
    qs = dq * np.arange(1, int(n_q) + 1)
    phis = TWO_PI * (np.arange(int(n_phi)) + phase) / int(n_phi)
    Q, PH = np.meshgrid(qs, phis, indexing="ij")
    qv = np.c_[(Q * np.cos(PH)).ravel(), (Q * np.sin(PH)).ravel()]
    meas = (Q * dq * (TWO_PI / n_phi) / TWO_PI ** 2).ravel()
    om, e, v, u = src.modes(qv)
    nb = om.shape[1]
    br = np.arange(nb) if branches is None else np.atleast_1d(branches).astype(int)
    sel = np.zeros(om.shape, bool)
    sel[:, br] = om[:, br] > omega_min
    ik, s = np.nonzero(sel)
    P, d = len(ik), u.shape[-1]
    sig = sigma if sigma else 2 * dq * max(float(np.max(np.linalg.norm(v[ik, s], axis=-1))), 1e-12)
    st = States(k=qv[ik], band=s, E=om[ik, s], v=v[ik, s], u=u[ik, s], w=np.zeros((P, 2, d)),
                R=np.zeros((P, d, d)), r=np.zeros((P, 2)), m=meas[ik], stats="bose", mode="grid", sigma=sig)
    st.q, st.cell_area, st.source, st.polar = st.k.copy(), src.cell_area, src, (float(dq), int(n_q), int(n_phi))
    return st


class LatticeDeformationPotential:
    """Deformation-potential coupling of an isotropic electron band to lattice phonons: the electrons feel the
    dilation of the centre-of-mass displacement of the cell, H_ep = D div u_cm, u_cm = sum_s M_s u_s / M_tot
    (Bardeen and Shockley, Phys. Rev. 80, 72 (1950); with one D per site, sum_s D_s M_s u_s / M_tot).  For a phonon
    (q, nu) with mass-weighted polarization e_s (lattice gauge)
        A |g_q nu|^2 = A_c |sum_s D_s sqrt(M_s) q . e_s|^2 / (2 omega M_tot^2),
    which for one site of mass rho A_c and e = q^ is the continuum D^2 q / (2 rho c) of PhononDrag2D.  Acoustic
    modes at small q: e_s = sqrt(M_s / M_tot) eps, so only the longitudinal part q . eps couples; optical modes
    decouple at q -> 0 (sum_s sqrt(M_s) e_s = 0), and flexural (out-of-plane) modes do not couple at all: q is
    in plane and their polarization is along z (z -> -z symmetry of a flat sheet; linear order).
    vertex(k, k') multiplies |g|^2 per process (1 here; ExchangeStriction for magnons).
    screening: None (bare) or a static dielectric function eps(q) of the carriers (thomas_fermi_2d,
    lindhard_2d_static, dirac_rpa_static): A|g|^2 -> A|g|^2 / eps(q)^2 (static screening of the deformation
    potential; S. S. Kubakaddi, PRB 79, 075417 (2009); K. S. Bhargavi, S. S. Kubakaddi and C. J. B. Ford,
    arXiv:1704.00210)."""

    def __init__(self, phonons, D, omega_min=1e-12, screening=None):
        self.source = _PhononSource(phonons)
        self.D = np.broadcast_to(np.asarray(D, float), (self.source.n_sites,)).copy()
        self.omega_min = float(omega_min)
        self.screening = screening

    def g2(self, states):
        """A |g|^2 of every phonon state (P,) (momentum states.q, else states.k)."""
        src = self.source
        e = src.unflatten(states.u)
        q = getattr(states, "q", states.k)
        amp = np.einsum("s,psa,pa->p", self.D * np.sqrt(src.masses), e[..., :2], q)
        om = states.E
        Mt = float(np.sum(src.masses))
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(om > self.omega_min, src.cell_area * np.abs(amp) ** 2
                           / (2 * np.where(om > 0, om, 1.0) * Mt ** 2), 0.0)
        return _screen(out, q, self.screening)

    def vertex(self, k1, k2):
        return 1.0


class ExchangeStriction(LatticeDeformationPotential):
    """Number-conserving magnon-phonon coupling of a ferromagnet with exchange J ~ |d|^(-beta): the exchange energy of
    a magnon changes under a dilation by delta E = -(beta / 2) (k . k' / 2m) div u (2D; exchange magnetoelastic
    energy ~ (dJ/d ln a) d_i m d_j m u_ij, A. I. Akhiezer, V. G. Bar'yakhtar and S. V. Peletminskii, Spin Waves
    (1968), Ch. 4), i.e. a deformation potential D(k, k') = -(beta/2) k . k' / 2m with the lattice phonons of
    LatticeDeformationPotential (D = 1).  Use with ParabolicBand(stats='bose'): magnons dragging phonons and
    phonons dragging magnons."""

    def __init__(self, phonons, beta, mass, omega_min=1e-12, screening=None):
        super().__init__(phonons, 1.0, omega_min, screening)
        self.beta, self.mass = float(beta), float(mass)

    def vertex(self, k1, k2):
        return (0.5 * self.beta * np.sum(k1 * k2, axis=-1) / (2 * self.mass)) ** 2


# ====================================================================== screening, optical modes, magnons
def _screen(g2, q, screening):
    """A|g|^2 / eps(|q|)^2 (screening None: unchanged)."""
    if screening is None:
        return g2
    qn = np.linalg.norm(np.asarray(q, float), axis=-1)
    return g2 / np.asarray(screening(qn), float) ** 2


def thomas_fermi_wavevector(dos, e2=1.0, kappa=1.0):
    """2D Thomas-Fermi wave vector q_TF = 2 pi e2 N / kappa (Gaussian units, hbar = 1; N the total density of states
    per area at the Fermi level, all flavours; kappa the background dielectric constant).  SI: e^2 N / (2 eps0 kappa).
    Graphene (N = 4 k_F / 2 pi v_F): q_TF = 4 alpha_g k_F, alpha_g = e2 / (kappa v_F)."""
    return TWO_PI * e2 * dos / kappa


def thomas_fermi_2d(q_TF):
    """Static Thomas-Fermi dielectric function of a 2D gas, eps(q) = 1 + q_TF / q."""
    q_TF = float(q_TF)
    return lambda q: 1.0 + q_TF / np.maximum(np.asarray(q, float), 1e-300)


def lindhard_2d_static(k_F, q_TF):
    """Static RPA (Lindhard, T = 0) dielectric function of a 2D parabolic gas (F. Stern, PRL 18, 546 (1967)):
        eps(q) = 1 + (q_TF / q) F(q),  F = 1 (q <= 2 k_F),  1 - sqrt(1 - (2 k_F / q)^2) (q > 2 k_F)."""
    k_F, q_TF = float(k_F), float(q_TF)

    def eps(q):
        qs = np.maximum(np.asarray(q, float), 1e-300)
        F = np.where(qs <= 2 * k_F, 1.0, 1.0 - np.sqrt(np.clip(1.0 - (2 * k_F / qs) ** 2, 0.0, None)))
        return 1.0 + q_TF / qs * F
    return eps


def dirac_rpa_static(k_F, q_TF):
    """Static RPA dielectric function of doped graphene (E. H. Hwang and S. Das Sarma, PRB 75, 205418 (2007),
    Eq. (6)): eps(q) = 1 + (q_TF / q) Pi(q) / N_F with Pi / N_F = 1 for q <= 2 k_F and
        1 + pi q / 8 k_F - (1/2) sqrt(1 - 4 k_F^2 / q^2) - (q / 4 k_F) arcsin(2 k_F / q)   (q > 2 k_F)."""
    k_F, q_TF = float(k_F), float(q_TF)

    def eps(q):
        qs = np.maximum(np.asarray(q, float), 1e-300)
        y = np.clip(2 * k_F / qs, 0.0, 1.0)
        big = 1 + np.pi * qs / (8 * k_F) - 0.5 * np.sqrt(1 - y ** 2) - qs / (4 * k_F) * np.arcsin(y)
        return 1.0 + q_TF / qs * np.where(qs <= 2 * k_F, 1.0, big)
    return eps


def screened_drag_ratio_low_T(T, c, q_TF):
    """S_drag(screened) / S_drag(bare) of the low-T Herring law (T << T_BG, thermal q = T/c << q_TF): the coupling
    gains (q / q_TF)^2 and the Bose integral int x^n e^x / (e^x - 1)^2 dx = n! zeta(n) goes from n = 4 to n = 6,
        ratio = (6! zeta(6) / 4! zeta(4)) (T / c q_TF)^2 = (20 pi^2 / 7) (T / c q_TF)^2,
    i.e. S ~ T^3 -> T^5 and, for graphene (q_TF ~ k_F), n^(-1/2) -> n^(-3/2) (Bhargavi, Kubakaddi and Ford,
    arXiv:1704.00210)."""
    return 20 * np.pi ** 2 / 7 * (np.asarray(T, float) / (c * q_TF)) ** 2


class EinsteinPhonons:
    """A dispersionless optical branch omega0 (Einstein mode) of a 2D crystal with mass density rho per area, as a
    phonon source for polar_phonon_states / LatticeDrag2D: omega = omega0, v = 0 (the polarization is irrelevant for
    the zeroth-order optical deformation potential)."""
    n_modes = 1

    def __init__(self, omega0, density=1.0):
        self.omega0, self.density = float(omega0), float(density)
        self.masses = np.array([self.density])

    def boson_modes(self, q):
        q = np.atleast_2d(np.asarray(q, float))
        P = len(q)
        e = np.zeros((P, 1, 1, 3), complex)
        e[..., 2] = 1.0
        return np.full((P, 1), self.omega0), e, np.zeros((P, 1, 2))


class MagnonBranch:
    """An isotropic quadratic boson branch omega = gap + D q^2 (|q| <= q_max) as the 'phonons' of LatticeDrag2D: the
    acoustic magnons of a ferromagnet dragged by (or dragging) conduction electrons through a contact coupling
    (ContactCoupling; s-d exchange).  v = 2 D q."""
    n_modes = 1

    def __init__(self, D, gap=0.0, q_max=np.inf):
        self.D, self.gap, self.q_max = float(D), float(gap), float(q_max)
        self.masses = np.array([1.0])

    def boson_modes(self, q):
        q = np.atleast_2d(np.asarray(q, float))
        P = len(q)
        qn = np.linalg.norm(q, axis=1)
        inside = qn <= self.q_max
        om = np.where(inside, self.gap + self.D * qn ** 2, 0.0)[:, None]
        e = np.zeros((P, 1, 1, 3), complex)
        e[..., 2] = 1.0
        v = np.where(inside[:, None], 2 * self.D * q, 0.0)[:, None, :]
        return om, e, v


class OpticalDeformationPotential:
    """Zeroth-order optical deformation potential D0 (energy / length): H_ep = D0 u of the optical displacement,
        A |g|^2 = A_c D0^2 / (2 omega M_tot)  (= D0^2 / (2 rho omega) for EinsteinPhonons),
    independent of q (K. Kaasbjerg, K. S. Thygesen and K. W. Jacobsen, PRB 85, 115317 (2012), Eqs. (29), (31);
    with a parabolic band the scattering is isotropic, the in-scattering term vanishes and the RTA is exact).
    branches: the branch indices that couple (None: all); screening as LatticeDeformationPotential."""

    def __init__(self, phonons, D0, branches=None, omega_min=1e-12, screening=None):
        self.source = _PhononSource(phonons)
        self.D0, self.omega_min, self.screening = float(D0), float(omega_min), screening
        self.branches = None if branches is None else np.atleast_1d(branches).astype(int)

    def g2(self, states):
        src = self.source
        om = states.E
        Mt = float(np.sum(src.masses))
        ok = om > self.omega_min
        if self.branches is not None:
            ok &= np.isin(states.band, self.branches)
        out = np.where(ok, src.cell_area * self.D0 ** 2 / (2 * np.where(om > 0, om, 1.0) * Mt), 0.0)
        return _screen(out, getattr(states, "q", states.k), self.screening)

    def vertex(self, k1, k2):
        return 1.0


class ContactCoupling:
    """A constant coupling A|g|^2 = g2 to every boson state of energy > omega_min (s-d exchange of conduction
    electrons and magnons, J_sd^2 S / (2 N) per area in the long-wavelength limit; a toy optical coupling)."""

    def __init__(self, g2, omega_min=1e-12, screening=None):
        self.g2c, self.omega_min, self.screening = float(g2), float(omega_min), screening

    def g2(self, states):
        out = np.where(states.E > self.omega_min, self.g2c, 0.0)
        return _screen(out, getattr(states, "q", states.k), self.screening)

    def vertex(self, k1, k2):
        return 1.0


def optical_deformation_rate_2d(E, omega, D0, density, mass, T):
    """Momentum (= out-scattering) rate of a 2D parabolic band (energy E from the band bottom, one final valley, no
    Pauli blocking) for the zeroth-order optical deformation potential (Kaasbjerg et al. 2012, Eq. (31)):
        1/tau = (m D0^2 / 2 rho omega) [N + (N + 1) Theta(E - omega)]."""
    E = np.asarray(E, float)
    N = bose(omega, T)
    return mass * D0 ** 2 / (2 * density * omega) * (N + np.where(E > omega, N + 1, 0.0))


def optical_deformation_rate_first_order_2d(E, omega, D1, density, mass, T):
    """Momentum rate for the first-order optical (or zone-boundary acoustic) deformation potential D1 (energy),
    A |g|^2 = D1^2 q^2 / (2 rho omega) (Kaasbjerg et al. 2012, Eq. (32)):
        1/tau = (m^2 D1^2 / rho omega) [N (2E + omega) + (N + 1) (2E - omega) Theta(E - omega)]."""
    E = np.asarray(E, float)
    N = bose(omega, T)
    return mass ** 2 * D1 ** 2 / (density * omega) * (N * (2 * E + omega)
                                                     + np.where(E > omega, (N + 1) * (2 * E - omega), 0.0))


def acoustic_deformation_rate_2d(mass, Xi, density, c, T):
    """Elastic equipartition rate of the acoustic deformation potential Xi (2D parabolic band, T >> c k):
    1/tau = m Xi^2 T / (rho c^2) (Kaasbjerg et al. 2012, Eq. (25))."""
    return mass * Xi ** 2 * T / (density * c ** 2)


def polar_optical_momentum_rate_2d(E, omega, g2, mass, T, n_phi=2001):
    """Momentum-relaxation rate of a 2D parabolic band (no Pauli blocking) for an isotropic coupling A|g(q)|^2 = g2(q)
    (e.g. FrohlichMonolayer.g2): polar_optical_rates_2d with the weight 1 - (k'/k) cos phi in the angular integral
    (the usual momentum rate of inelastic scattering; Kaasbjerg et al. 2012, Sec. IV)."""
    E = np.atleast_1d(np.asarray(E, float))
    x, wx = np.polynomial.legendre.leggauss(n_phi)
    phi, wphi = np.pi * (x + 1), np.pi * wx
    N = bose(omega, T)
    k = np.sqrt(2 * mass * E)

    def ang(kp):
        q = np.sqrt(np.clip(k[:, None] ** 2 + kp[:, None] ** 2 - 2 * k[:, None] * kp[:, None] * np.cos(phi),
                            1e-300, None))
        wgt = 1 - kp[:, None] / np.maximum(k[:, None], 1e-300) * np.cos(phi)
        return (g2(q) * wgt) @ wphi
    ka = np.sqrt(k ** 2 + 2 * mass * omega)
    above = E > omega
    ke = np.sqrt(np.clip(k ** 2 - 2 * mass * omega, 0, None))
    return mass / TWO_PI * (N * ang(ka) + np.where(above, (N + 1) * ang(ke), 0.0))


def chemical_potential_2d(n, mass, T, degeneracy=1):
    """Chemical potential (from the band bottom) of a 2D parabolic band of total density n:
    n = (g m T / 2 pi) ln(1 + e^(mu/T))."""
    x = TWO_PI * n / (degeneracy * mass * T)
    return T * (x + np.log(-np.expm1(-x)))


def rta_mobility_2d(T, mass, rate, mu=None, n_E=6000, top=60.0):
    """RTA mobility (charge 1) of a 2D parabolic band, mu_e = <tau> / m with
        <tau> = int dE E tau(E) (-df/dE) / int dE E (-df/dE)
    (Kaasbjerg et al. 2012, Eqs. (18)-(20)); f Fermi with the chemical potential mu (from the band bottom) or
    Boltzmann (mu None).  rate(E) the total momentum rate (vectorized); midpoint rule on [0, top T]."""
    h = top * T / n_E
    E = h * (np.arange(n_E) + 0.5)
    if mu is None:
        w = E * np.exp(-E / T)
    else:
        w = E * minus_df0_fermi(E - mu, T)
    return float(np.sum(w / rate(E)) / np.sum(w)) / mass


def boson_heat_capacity_2d(T, D):
    """Heat capacity per area of a gapless 2D quadratic boson branch omega = D q^2: C = pi T / (12 D)
    (int_0^inf x^2 e^x / (e^x - 1)^2 dx = pi^2 / 3).  With carriers as the only sink of magnon momentum the
    saturated magnon-drag thermopower of a 2D band is S = C / n (the 2D analogue of Watzman Eq. (2))."""
    return np.pi * np.asarray(T, float) / (12 * D)


def magnon_drag_herring_2d(T, D, g2, mass, v_F, n, tau_b):
    """Weak-coupling (Herring) magnon-drag thermopower of a degenerate 2D parabolic band with a contact coupling
    A|g|^2 = g2 to gapless magnons omega = D q^2 relaxed at the rate 1/tau_b >> gamma_me:
        gamma_me(q) = g2 m omega / (pi v_F q) = g2 m D q / (pi v_F)   (Landau damping, q << k_F),
        S = (tau_b / n T^2) sum_q N (N + 1) omega D q^2 gamma_me(q)
          = (tau_b g2 m D / (pi v_F n)) (1 / 4 pi) (T / D)^(3/2) Gamma(7/2) zeta(5/2)   (~ T^(3/2))."""
    from scipy.special import gamma as G, zeta
    T = np.asarray(T, float)
    return tau_b * g2 * mass * D / (np.pi * v_F * n) / (4 * np.pi) * (T / D) ** 1.5 * G(3.5) * zeta(2.5)


def magnon_heat_capacity_3d(T, D):
    """Heat capacity per volume of a gapless 3D quadratic magnon branch omega = D q^2 (k_B = hbar = 1):
    C_m = (15 zeta(5/2) / 32 pi^(3/2)) (T / D)^(3/2) = 0.1129 (T / D)^(3/2)."""
    from scipy.special import zeta
    return 15 * zeta(2.5) / (32 * np.pi ** 1.5) * (np.asarray(T, float) / D) ** 1.5


def magnon_drag_thermopower_3d(T, D, n_e, tau_ratio=0.0):
    """Hydrodynamic magnon-drag thermopower of a ferromagnetic metal (S. J. Watzman et al., PRB 94, 144407 (2016),
    Eq. (2); M. E. Lucassen et al., APL 99, 262506 (2011)):
        alpha_md = (2/3) C_m / (n_e e) / (1 + tau_em / tau_m),
    C_m = magnon_heat_capacity_3d, n_e the carrier density, tau_ratio = tau_em / tau_m (0: magnons lose their momentum
    only to the electrons).  Units hbar = k_B = e = 1 (alpha in units of k_B / e = 86.17 uV/K when T/D is in 1/length^2
    and n_e in 1/length^3)."""
    return 2.0 / 3.0 * magnon_heat_capacity_3d(T, D) / n_e / (1.0 + tau_ratio)


class LatticeDrag2D:
    """Coupled linearized Boltzmann equation of an isotropic 2D carrier band and a set of lattice phonons out of
    equilibrium (module text, PHONON DRAG WITH LATTICE PHONONS).
    band      ParabolicBand (electrons or magnons) or DiracBand (graphene-like)
    phonons   phonon States: phonon_scattering.grid_states (Brillouin zone, closed under q + q': three-phonon) or
              box_states, or polar_phonon_states (fine sampling around Gamma); all branches they contain
    coupling  LatticeDeformationPotential / ExchangeStriction (g2(states), vertex(k, k'))
    T         temperature
    phonon_channels  {name: channel} of phonon_scattering (ThreePhononChannel, TamuraChannel, BoundaryScattering,
              lifetimes.ConstantRate, ...), combined by phonon_scattering.collision_matrix(method, normal)
    gamma_e   intrinsic carrier momentum relaxation (impurities): a number or gamma_e(E)
    harmonics carrier angular harmonics l = 1 .. harmonics (cos l theta, sin l theta) of the carrier distribution
              (exact for an isotropic phonon set with 1; a variational truncation otherwise: L only grows with it)
    degeneracy spin x valley flavours g (identical copies: carrier measures and processes x g)
    steps, window  carrier energies E_i = i h (h = T / steps), |E| <= window T (from the band bottom for bosons)
    sparse    None (automatic: CSR from engines.linalg.SPARSE_MIN unknowns on when C is less than 30 % full; the
              public operator() / full_operator() stay dense), True (CSR everywhere) or False (dense, as before);
              the sparse solves use Jacobi-preconditioned conjugate gradients (solver, rtol 1e-13: the Onsager
              matrix equals the dense one to ~1e-12)
    """

    def __init__(self, band, phonons, coupling, T, phonon_channels=None, gamma_e=0.0, harmonics=1, degeneracy=1,
                 steps=4, window=30.0, method="full", normal=("normal",), sparse=None, solver="auto"):
        self.band, self.ph, self.coupling, self.T = band, phonons, coupling, float(T)
        self.stats = band.stats
        self.gamma_e, self.degeneracy = gamma_e, float(degeneracy)
        self.channels = dict(phonon_channels or {})
        self.method, self.normal = method, tuple(normal)
        self.harm = [(l, cs) for l in range(1, int(harmonics) + 1) for cs in ("c", "s")]
        self.H = len(self.harm)
        h = self.T / steps
        self.h = h
        W = window * self.T
        if self.stats == "fermi":
            i0 = int(np.floor(min(W, -band.bottom - h) / h))
            self.E = h * np.arange(-i0, int(np.floor(W / h)) + 1)
        else:
            self.E = band.bottom + h * (np.arange(int(np.floor(W / h))) + 0.5)
        self.k = band.k(self.E)
        self.n_e, self.n_p = len(self.E), phonons.P
        self.ne = self.n_e * self.H                                          # carrier unknowns
        self.sparse = LA.want_sparse(self.ne + self.n_p, sparse)
        self._sparse_asked = sparse is True
        self.solver = solver
        self._build()

    # ------------------------------------------------------------------ the operator
    def _build(self):
        import scipy.sparse as sp
        from .phonon_scattering import collision_matrix
        band, T, h, ph = self.band, self.T, self.h, self.ph
        E, kE = self.E, self.k
        ne, H, npn = self.n_e, self.H, self.n_p
        qv = np.asarray(getattr(ph, "q", ph.k), float)
        qn = np.linalg.norm(qv, axis=1)
        phi = np.arctan2(qv[:, 1], qv[:, 0])
        om = ph.E
        g2 = self.coupling.g2(ph)
        on = np.flatnonzero((g2 > 0) & (om > 0) & (qn > 0))
        I, J = np.meshgrid(np.arange(ne), on, indexing="ij")
        I, J = I.ravel(), J.ravel()
        E1 = E[I]
        E2 = E1 + om[J]
        jf = (E2 - E[0]) / h
        jl = np.floor(jf + 1e-9).astype(int)
        keep = jl < ne - 1
        keep |= (np.abs(jf - (ne - 1)) < 1e-9)
        I, J, E1, E2, jf, jl = I[keep], J[keep], E1[keep], E2[keep], jf[keep], jl[keep]
        q, w = qn[J], om[J]

        def X(e1):                         # k^2 - b^2 at the initial energy e1 (final e1 + omega), b = k |cos a|
            b = (band.k2(e1 + w) - band.k2(e1) - q ** 2) / (2 * q)
            return band.k2(e1) - b ** 2, b
        X0, b = X(E1)
        ok = X0 > 0
        I, J, E1, E2, jf, jl, q, w, X0, b = (a[ok] for a in (I, J, E1, E2, jf, jl, q, w, X0, b))
        Xp, _ = X(E1 + 0.5 * h)
        Xm, _ = X(E1 - 0.5 * h)
        Xp, Xm = np.clip(Xp, 0, None), np.clip(Xm, 0, None)
        dX = Xp - Xm
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(np.abs(dX) > 1e-12 * np.maximum(X0, 1e-300), 2 * (np.sqrt(Xp) - np.sqrt(Xm)) / dX,
                           1 / np.sqrt(X0))                      # cell average of 1 / sqrt(k^2 - b^2)
        k1, k2 = band.k(E1), band.k(E2)
        v1, v2 = band.velocity(E1), band.velocity(E2)
        occ = _occupation(self.stats, E1, T) * bose(w, T) * \
            (1 - _occupation(self.stats, E2, T) if self.stats == "fermi" else 1 + _occupation(self.stats, E2, T))
        base = self.degeneracy * h * ph.m[J] * TWO_PI * g2[J] * occ * k1 * k2 * inv / (v1 * v2 * q * TWO_PI ** 2)
        cosa = b / k1
        sina = np.sqrt(np.clip(1 - cosa ** 2, 0, None))
        rows_I, rows_J, rows_jl, rows_t, rows_W, th1, th2 = [], [], [], [], [], [], []
        for sgn in (1.0, -1.0):
            t1 = phi[J] + sgn * np.arctan2(sina, cosa)
            kv = k1[:, None] * np.c_[np.cos(t1), np.sin(t1)]
            k2v = kv + qv[J]
            t2 = np.arctan2(k2v[:, 1], k2v[:, 0])
            c12 = np.sum(kv * k2v, axis=1) / np.maximum(k1 * np.linalg.norm(k2v, axis=1), 1e-300)
            Wt = base * band.form(c12) * self.coupling.vertex(kv, k2v)
            # final state between the carrier cells jl and jl + 1: linear in k (exact for the drift xi = k)
            top = np.minimum(jl + 1, ne - 1)
            dk = kE[top] - kE[jl]
            t = np.where(dk > 0, (k2 - kE[jl]) / np.where(dk > 0, dk, 1.0), 0.0)
            t = np.where(np.abs(jf - np.round(jf)) < 1e-9, np.where(np.round(jf) == jl, 0.0, 1.0), t)
            rows_I.append(I); rows_J.append(J); rows_jl.append(jl); rows_t.append(t); rows_W.append(Wt)
            th1.append(t1); th2.append(t2)
        I, J, jl, t, Wt = (np.concatenate(a) for a in (rows_I, rows_J, rows_jl, rows_t, rows_W))
        t1, t2 = np.concatenate(th1), np.concatenate(th2)
        npr = len(Wt)
        Y = lambda th: np.stack([np.cos(l * th) if cs == "c" else np.sin(l * th) for l, cs in self.harm], 1)
        Y1, Y2 = Y(t1), Y(t2)
        hh = np.arange(H)
        r = np.arange(npr)
        rows = [np.repeat(r, H), r, np.repeat(r, H), np.repeat(r, H)]
        cols = [(I[:, None] * H + hh).ravel(), self.ne + J, (jl[:, None] * H + hh).ravel(),
                (np.minimum(jl + 1, ne - 1)[:, None] * H + hh).ravel()]
        vals = [Y1.ravel(), np.ones(npr), (-(1 - t)[:, None] * Y2).ravel(), (-t[:, None] * Y2).ravel()]
        n = self.ne + npn
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(npr, n))
        Csp = (A.T @ sp.diags(Wt) @ A).tocsr()
        if self.sparse and not self._sparse_asked and Csp.nnz > 0.3 * n * n:   # automatic: dense when it pays
            self.sparse = False
        self.C = Csp if self.sparse else np.asarray(Csp.todense())
        self.process = dict(i=I, p=J, j=jl, t=t, weight=Wt, theta=t1, theta2=t2)
        # measures: carriers sum_k w Y_h^2 -> g h dos w / 2;  phonons m n (n + 1)
        self.w_e = _thermal_weight(self.stats, E, T)
        self.mu_e = self.degeneracy * h * band.dos(E) * self.w_e / 2
        Nq = bose(np.where(om > 0, om, 1.0), T)
        self.w_p = np.where(om > 0, Nq * (1 + Nq), 0.0)
        self.mu_p = ph.m * self.w_p
        v = band.velocity(E)
        ic, isn = self.harm.index((1, "c")), self.harm.index((1, "s"))
        self.B = np.zeros((n, 6))                    # charge x, y; carrier heat x, y; phonon heat x, y
        for col, hs in ((0, ic), (1, isn)):
            self.B[hs:self.ne:H, col] = self.mu_e * v
            self.B[hs:self.ne:H, col + 2] = self.mu_e * v * E
        self.B[self.ne:, 4] = self.mu_p * om * ph.v[:, 0]
        self.B[self.ne:, 5] = self.mu_p * om * ph.v[:, 1]
        ge = self.gamma_e(E) if callable(self.gamma_e) else np.full(ne, float(self.gamma_e))
        self.D_e = np.repeat(self.mu_e * ge, H)
        self.D_p = collision_matrix(ph, self.channels, T, self.method, self.normal, sparse=self.sparse) \
            if self.channels else (sp.csr_matrix((npn, npn)) if self.sparse else np.zeros((npn, npn)))

    def operator(self):
        """The symmetric carrier-phonon operator C (x.C.x = sum P (phi_k + chi_q - phi_k')^2); dense, CSR only with
        LatticeDrag2D(..., sparse=True)."""
        return self.C.toarray() if sp.issparse(self.C) and not self._sparse_asked else self.C

    def full_operator(self):
        """C plus the carrier and phonon relaxation blocks (dense, CSR only with sparse=True)."""
        A = self._full()
        return A.toarray() if sp.issparse(A) and not self._sparse_asked else A

    def _full(self):
        if self.sparse:
            return (self.C + sp.block_diag([sp.diags(self.D_e), sp.csr_matrix(self.D_p)])).tocsr()
        A = self.C.copy()
        A[:self.ne, :self.ne] += np.diag(self.D_e)
        A[self.ne:, self.ne:] += self.D_p
        return A

    def _solve(self, A, B):
        return _scaled_solve(A, B, self.solver)

    def drift(self, axis=0):
        """The drift along axis, x = (k(E) cos theta or sin theta, q_axis): C x = 0 (momentum conservation)."""
        x = np.zeros(self.ne + self.n_p)
        x[self.harm.index((1, "c" if axis == 0 else "s")):self.ne:self.H] = self.k
        x[self.ne:] = np.asarray(getattr(self.ph, "q", self.ph.k))[:, axis]
        return x

    def phonon_decay_rate(self):
        """Damping 1/tau_pe of every phonon state by the carriers (diagonal of C over the phonon measure)."""
        d = LA.diagonal(self.C)[self.ne:]
        return np.where(self.mu_p > 0, d / np.where(self.mu_p > 0, self.mu_p, 1.0), 0.0)

    def _active(self, clamped):
        A = self._full()
        idx = np.arange(self.ne) if clamped else np.flatnonzero(LA.diagonal(A) > 0)
        return A, idx

    def transport(self, clamped=False):
        """Onsager matrix L (6 x 6: charge x, y; carrier heat x, y; phonon heat x, y; forces E, -grad T / T) and the
        xx quantities of PhononDrag2D.transport: sigma, rho, S, S_diff, S_drag, Pi_drag, kappa; tensors
        sigma_t (2 x 2), S_drag_t = sigma^-1 L_c,hp / T.  clamped: phonons held in equilibrium."""
        A, idx = self._active(clamped)
        B = self.B[idx]
        X = self._solve(LA.submatrix(A, idx), B)
        L6 = B.T @ X / self.T
        L = L6[np.ix_([0, 2, 4], [0, 2, 4])]
        sig = L[0, 0]
        Lh = L[0, 1] + L[0, 2]
        Lhh = L[1, 1] + 2 * L[1, 2] + L[2, 2]
        st = L6[:2, :2]
        return dict(L=L, L6=L6, sigma=sig, rho=1 / sig, S=Lh / (self.T * sig), S_diff=L[0, 1] / (self.T * sig),
                    S_drag=L[0, 2] / (self.T * sig), Pi_drag=L[2, 0] / sig, kappa=(Lhh - Lh ** 2 / sig) / self.T,
                    sigma_t=st, S_drag_t=np.linalg.solve(st, L6[:2, 4:6]) / self.T, x=X)

    def peltier_drag(self):
        """Pi_drag = J_Q,ph / J under an electric field alone."""
        A, idx = self._active(False)
        x = self._solve(LA.submatrix(A, idx), self.B[idx, 0])
        return float(self.B[idx, 4] @ x) / float(self.B[idx, 0] @ x)

    def seebeck_drag(self):
        """S_drag = J(phonon heat force) / (T sigma)."""
        A, idx = self._active(False)
        x = self._solve(LA.submatrix(A, idx), self.B[idx, 4])
        y = self._solve(LA.submatrix(A, idx), self.B[idx, 0])
        return float(self.B[idx, 0] @ x) / float(self.B[idx, 0] @ y) / self.T

    def herring(self):
        """Herring's limit of S_drag (fast carrier relaxation, gamma_e -> infinity): the phonons solve their own
        problem with the carriers clamped, (C_pp + Sigma_ph) chi = B_hp, and hand over their momentum,
            S_H = -B_c . D_e^-1 C_ep chi / (T^2 sigma_e),   sigma_e = B_c . D_e^-1 B_c / T
        (C. Herring, Phys. Rev. 96, 1163 (1954); independent of a constant gamma_e; with diagonal phonon relaxation
        the sum (1/2n) sum_q C_q tau_p / tau_pe of PhononDrag2D.herring)."""
        ne = self.ne
        A = self._full()
        App = LA.submatrix(A, np.arange(ne, A.shape[0]))
        on = np.flatnonzero(LA.diagonal(App) > 0)
        chi = np.zeros(self.n_p)
        chi[on] = self._solve(LA.submatrix(App, on), self.B[ne:, 4][on])
        De = self.D_e if np.any(self.D_e > 0) else np.repeat(self.mu_e, self.H)
        ok = De > 0
        Bc = self.B[:ne, 0]
        y = np.where(ok, Bc / np.where(ok, De, 1.0), 0.0)
        Cep = LA.submatrix(self.C, np.arange(ne), np.arange(ne, self.C.shape[0]))
        return float(-y @ (Cep @ chi)) / (self.T * float(y @ Bc))


def drag_thermopower_low_T(T, band, D, density, c, tau_b, degeneracy=1):
    """Herring's drag thermopower of an isotropic degenerate band and one isotropic LA branch omega = c q with a
    deformation potential D (mass density rho per area), weak coupling (tau_p = tau_b, boundaries) and
    T << T_BG = 2 c k_F:
        S_drag = (1 / 2n) sum_q C_q tau_b / tau_pe(q),   1/tau_pe = g D^2 q nu_F / (rho v_F)   (q << k_F),
               = pi^3 g nu_F D^2 tau_b T^3 / (15 n rho v_F c^3)        (int x^4 e^x / (e^x - 1)^2 = 4 pi^4 / 15),
    n = g k_F^2 / 4 pi.  Parabolic: pi^2 m D^2 tau_b T^3 / (30 n rho v_F c^3) (herring_drag_2d);  Dirac (graphene):
    2 pi^3 D^2 tau_b T^3 / (15 rho v_F^2 c^3 k_F) ~ T^3 n^(-1/2) (S. S. Kubakaddi, PRB 79, 075417 (2009);
    K. S. Bhargavi, S. S. Kubakaddi and C. J. B. Ford, arXiv:1704.00210)."""
    T = np.asarray(T, float)
    vF = float(band.velocity(0.0))
    nuF = float(band.dos(0.0))
    n = degeneracy * band.density()
    return np.pi ** 3 * degeneracy * nuF * D ** 2 * tau_b * T ** 3 / (15 * n * density * vF * c ** 3)


def drag_thermopower_equipartition_dirac(D, density, v_F, k_F, tau_b):
    """The same for a chiral Dirac band at T >> T_BG (all phonons q < 2 k_F classical, C_q = 1):
        S_drag = (tau_b / 2n) sum_{q < 2k_F} 1/tau_pe(q),  1/tau_pe = g D^2 q nu_F sqrt(1 - q^2/4k_F^2) / (rho v_F)
               = tau_b D^2 k_F^2 / (4 rho v_F^2),
    independent of T (S. V. Koniakhin and E. D. Eidelman, arXiv:1508.04098, Eq. (10), the same L D^2 E_F^2 T^0
    form)."""
    return tau_b * D ** 2 * k_F ** 2 / (4 * density * v_F ** 2)
