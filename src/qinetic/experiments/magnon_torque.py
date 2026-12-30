"""
Magnon spin-transfer torque: a spin current carried by magnons through an insulating spacer (antiferromagnet NiO,
or a ferromagnetic insulator) into a second magnet exerts a torque on it, strong enough to switch it (Wang, Zhu,
Yang, Lee, Mishra, Go, Oh, Kim, Cai, Liu, Pollard, Shi, Lee, Teo, Wu, Lee and Yang, Science 366, 1125 (2019):
Bi2Se3/NiO(25 nm)/NiFe(6 nm), room temperature, magnon torque comparable with the electron torque without NiO).

1. Spin source (charge units of Cornelissen, Peters and van Wees, PRB 94, 014412 (2016) and of
   experiments.nonlocal_pt: spin accumulation mu_s in V, spin currents in A/m^2, conductances in S/m^2).
   A spin Hall layer (spin Hall angle theta, conductivity sigma, spin diffusion length lambda_s, thickness t, open far
   face) under the charge current j_c is a Thevenin source:
        mu_0 = theta j_c lambda_s tanh(t / 2 lambda_s) / (sigma / 2),   G_N = (sigma / 2 lambda_s) tanh(t / lambda_s)
   (open-circuit accumulation and internal conductance; short-circuit current theta j_c (1 - sech(t / lambda_s))).
   A precessing ferromagnet is a Norton source: the pumped current J_p = (2e/hbar) j_pump (experiments.spin_pumping)
   with the back-flow conductance of its interface.
2. Magnon spacer (thickness d, magnon spin conductivity sigma_m, relaxation length lambda_m): diffusive two-port
   (nonlocal_pt.MagnonChannel.two_port; Cornelissen et al. 2016; antiferromagnets: Rezende, Rodriguez-Suarez and
   Azevedo, PRB 93, 054412 (2016)), with electron-to-magnon interface conductances g_1 (source side) and g_2 (into the
   free magnet; Bender and Tserkovnyak, PRB 91, 140402(R) (2015): j = g (mu_s - mu_m)).  Closed form (G_m =
   sigma_m / lambda_m, a = G_m coth(d/lambda_m), b = G_m / sinh(d/lambda_m), G_1 = (1/G_N + 1/g_1)^-1):
        J_d = mu_0 G_1 G_2 b / [(G_1 + a)(G_2 + a) - b^2]                         (transmitted_current)
   Limits: d -> 0 (no spacer): J_d = mu_0 (1/G_1 + 1/G_2)^-1, and with transparent interfaces J_d = theta j_c
   (1 - sech(t/lambda_s)): the spin-orbit torque of the source on a magnet in direct contact;  d >> lambda_m:
   J_d -> 2 mu_0 G_1 G_2 G_m e^{-d/lambda_m} / (G_1 + G_m)(G_2 + G_m).  transmitted_current is checked against
   engines.accumulation.solve_stack (spin Hall layer + spacer + sink).
3. Polarization (spacer as a filter of the spin direction p of the source):
   * ferromagnetic-insulator spacer magnetized along m_1: magnons carry spin only along m_1, so only p.m_1 is
     transmitted (the transverse part is absorbed at the first interface as a torque on the spacer);
   * antiferromagnetic spacer with Neel axis n: the component along n diffuses with lambda_par (thermal magnons),
     the transverse components with lambda_perp (evanescent Neel dynamics below the resonance gap: Khymyn,
     Lisenkov, Tiberkevich, Slavin and Ivanov, PRB 93, 224421 (2016)); lambda_perp = lambda_par for a multidomain
     easy-plane film (NiO).
4. Torque on the free magnet m (Slonczewski, JMMM 159, L1 (1996); Brataas, Bauer and Kelly, Phys. Rep. 427, 157
   (2006)): the arriving spin current polarized along p_d is absorbed in its components transverse to m,
        T = (hbar / 2e) J_d [ m x (p_d x m) ]  (+ beta m x p_d, field-like, from Im g; beta = 0 by default),
   per area (J/m^2).  Damping-like efficiency theta_m = J_d |p_d . p_perp| / j_c.  FM spacer: |T| ~ (p.m_1) sin
   angle(m_1, m).
5. Switching of a macrospin of thickness t_F, magnetization M_s, damping alpha by the damping-like torque (field
   B_J = hbar theta_eff j_c / (2 e M_s t_F) in tesla):
   * in-plane magnet, p along the easy axis (Sun, PRB 62, 570 (2000); Liu, Pai, Ralph and Buhrman, PRL 106, 036601
     (2011), Eq. 2):  j_c0 = (2e/hbar) (alpha mu_0 M_s t_F / theta_eff) (H_K + M_eff / 2);
   * perpendicular magnet, p in plane (Lee, Lee, Lee, Shin and Lee, APL 102, 112410 (2013)):
        j_c = (2e/hbar) (mu_0 M_s t_F / theta_eff) (H_K / 2 - H_x / sqrt 2).
   macrospin_rhs / linear_threshold integrate and linearize the Landau-Lifshitz-Gilbert-Slonczewski equation
        dm/dt = -gamma m x B + alpha m x dm/dt - gamma B_J m x (m x p) + beta gamma B_J m x p
   (tests: the linear instability of m = -p gives the in-plane formula exactly; above it an in-plane magnet first
   precesses on a large orbit and reverses only at a somewhat larger current, Bazaliy, Jones and Zhang, PRB 69,
   094421 (2004)).  static_threshold follows the fixed point m(B_J) (A = 0, independent of alpha) to the
   saddle-node where it disappears: for the perpendicular magnet this is the quasi-static criterion of Lee et al.
   (dynamic switching with small damping sets in somewhat earlier, by precessional overshoot).
6. Field-like torque.  A complex interface conductance g = g_r + i g_i gives T_FL = beta (hbar/2e) m x J with
   beta = -g_i/g_r (beta_from_mixing); first-principles estimates for insulator|metal interfaces give |g_i| of order
   10 % of g_r or less (Jia, Liu, Xia and Bauer, EPL 96, 17005 (2011)), so beta is an input.  It acts as the field
   -beta B_J p.  In-plane magnet, p along the easy axis (inplane_threshold): the damping threshold becomes
   alpha (B_K + B_d/2) / (1 - alpha beta) (a 1e-3 effect for beta ~ 0.1), and for beta < 0 the field-like field
   destabilizes m at |beta| B_J ~ B_K (saddle; exact quadratic in inplane_threshold).  Perpendicular magnet: static_threshold(beta) (the field-like field is along p, in plane).
   beta = 0 everywhere by default.
7. Spacer thickness (Wang et al. 2019: torque decreases up to ~10 nm NiO and increases from 10 to 25 nm, which the
   authors relate to the improving antiferromagnetic order of thicker NiO).  thickness_series adds an electron
   (tunneling) torque theta exp(-d/ell) and the magnon torque through a film whose Neel temperature follows finite-
   size scaling (neel_temperature_film) and whose magnon spin conductivity scales with the squared order parameter
   (film_spacer).  All lengths and the conductivity are inputs: the result is a qualitative picture (a minimum
   where the tunneling torque has died and the film is not yet ordered at T, a maximum where order is established and
   the magnon decay e^{-d/lambda_m} takes over), not a fit.
   A homogeneous film orders all at once at d_c = xi0 (1 - T/T_N)^-nu, so the rise is steep.  Real films are not
   homogeneous: thickness fluctuations (roughness, terraces) and a distribution of grain sizes and strain spread the
   local ordering temperature.  inhomogeneous_thickness_series averages the local (column) torque efficiency over
        local thickness d' = d + delta,   delta ~ Gaussian(0, sigma_d)                (roughness; d' < 0: pinhole, d' = 0)
        local Neel temperature T_N(d') (1 + eps),   eps ~ Gaussian(0, sigma_TN)       (grain-to-grain spread)
   (parallel, independent columns: the area average of theta_eff; the electron tunneling part is averaged over d'
   as well unless average_electron=False).  sigma_d and sigma_TN are inputs; the local onset thickness is spread over
        delta d_c ~ sqrt(sigma_d^2 + (nu d_c tau sigma_TN / (1 - tau))^2),   tau = T / T_N(bulk)
   (from T_N(d_c)(1 + eps) = T), which smooths the rise (rise_width measures it).
Units: SI (fields in tesla, mu_0 H).
"""
import math
from dataclasses import dataclass

import numpy as np

from ..units import HBAR, E_CHARGE

__all__ = ["SpinHallSource", "NortonSource", "MagnonSpacer", "transmitted_current", "polarization_filter",
           "magnon_torque", "torque_efficiency", "critical_current_inplane", "critical_current_perpendicular",
           "spin_torque_field", "macrospin_rhs", "linear_threshold", "static_threshold", "run_macrospin",
           "stack_check", "inplane_threshold", "beta_from_mixing", "neel_temperature_film", "order_parameter",
           "film_spacer", "tunneling_efficiency", "thickness_series", "inhomogeneous_thickness_series",
           "rise_width", "GAMMA", "MU0"]

GAMMA = 1.76085963e11          # rad / (s T), g = 2.0023
MU0 = 4e-7 * math.pi


# ====================================================================================== sources and spacer
@dataclass
class SpinHallSource:
    """Spin Hall layer: theta, sigma (S/m), lambda_s (m), thickness (m); open far face."""
    theta: float
    sigma: float
    lambda_s: float
    thickness: float
    name: str = "spin Hall layer"

    def accumulation(self, j_c):
        """Open-circuit spin accumulation mu_0 (V)."""
        return self.theta * j_c * self.lambda_s * math.tanh(self.thickness / (2 * self.lambda_s)) / (self.sigma / 2)

    def conductance(self):
        """Internal spin conductance G_N (S/m^2)."""
        return self.sigma / (2 * self.lambda_s) * math.tanh(self.thickness / self.lambda_s)

    def direct_torque_current(self, j_c):
        """Short-circuit spin current theta j_c (1 - sech(t / lambda_s)) (A/m^2): the torque on a magnet in direct,
        transparent contact."""
        return self.theta * j_c * (1.0 - 1.0 / math.cosh(self.thickness / self.lambda_s))


@dataclass
class NortonSource:
    """A current source J_p (A/m^2, e.g. (2e/hbar) times a pumped spin current) with a parallel conductance G
    (S/m^2): Thevenin mu_0 = J_p / G, G_N = G."""
    J: float
    G: float
    name: str = "pumping source"

    def accumulation(self, j_c=None):
        return self.J / self.G

    def conductance(self):
        return self.G


@dataclass
class MagnonSpacer:
    """Insulating magnet between source and free layer: thickness d (m), sigma_m (S/m), lambda_m (m) (component
    along the Neel axis / magnetization), lambda_perp (m, transverse components; None: = lambda_m), g_1, g_2 (S/m^2)
    interface conductances, kind 'afm' or 'fm', axis (Neel axis n or magnetization m_1)."""
    d: float
    sigma_m: float
    lambda_m: float
    g_1: float
    g_2: float
    kind: str = "afm"
    axis: tuple = (0.0, 1.0, 0.0)
    lambda_perp: float = None
    name: str = "spacer"


def transmitted_current(mu_0, G_N, spacer, lam=None):
    """Spin current J_d (A/m^2) arriving at the free magnet (closed form of the module text, sink at mu = 0 behind
    g_2).  lam overrides spacer.lambda_m (transverse components)."""
    lam = spacer.lambda_m if lam is None else lam
    G1 = 1.0 / (1.0 / G_N + 1.0 / spacer.g_1)
    G2 = spacer.g_2
    if spacer.d <= 0:
        return mu_0 / (1.0 / G1 + 1.0 / G2)
    Gm, x = spacer.sigma_m / lam, spacer.d / lam
    if x > 40:                                                    # overflow-free asymptote
        return 2 * mu_0 * G1 * G2 * Gm * math.exp(-x) / ((G1 + Gm) * (G2 + Gm))
    a, b = Gm / math.tanh(x), Gm / math.sinh(x)
    return mu_0 * G1 * G2 * b / ((G1 + a) * (G2 + a) - b * b)


def polarization_filter(mu_0, G_N, spacer, p):
    """Vector spin current (A/m^2) arriving at the free magnet for a source polarized along p (unit vector): FM
    spacer: only p.m_1 along m_1; AFM spacer: the component along n with lambda_m, the transverse ones with
    lambda_perp."""
    p = np.asarray(p, float) / np.linalg.norm(p)
    ax = np.asarray(spacer.axis, float) / np.linalg.norm(spacer.axis)
    par = np.dot(p, ax) * ax
    J_par = transmitted_current(mu_0, G_N, spacer)
    if spacer.kind == "fm":
        return J_par * par
    lp = spacer.lambda_m if spacer.lambda_perp is None else spacer.lambda_perp
    return J_par * par + transmitted_current(mu_0, G_N, spacer, lp) * (p - par)


def magnon_torque(J_vec, m, beta=0.0):
    """Torque per area (J/m^2) on the free magnet m: (hbar/2e) [m x (J x m) + beta m x J] for the arriving vector
    spin current J_vec (A/m^2).  Returns dict(T, damping_like (= (hbar/2e)|J_perp|), field_like)."""
    m = np.asarray(m, float) / np.linalg.norm(m)
    J = np.asarray(J_vec, float)
    k = HBAR / (2 * E_CHARGE)
    dl = k * np.cross(m, np.cross(J, m))
    fl = k * beta * np.cross(m, J)
    return dict(T=dl + fl, damping_like=float(np.linalg.norm(dl)), field_like=float(np.linalg.norm(fl)))


def torque_efficiency(source, spacer, j_c=1.0, p=(0.0, 1.0, 0.0), m=(1.0, 0.0, 0.0)):
    """Damping-like torque efficiency theta_eff = (2e/hbar) |T_DL| / j_c of the source through the spacer onto m."""
    J = polarization_filter(source.accumulation(j_c), source.conductance(), spacer, p)
    return magnon_torque(J, m)["damping_like"] * 2 * E_CHARGE / HBAR / j_c


def stack_check(source, spacer, j_c=1.0):
    """The same J_d from engines.accumulation.solve_stack: spin Hall layer (channel conductivity sigma/2, source
    theta j_c, open far face) | g_1 | spacer (sigma_m, lambda_m) | g_2 to a sink at 0."""
    from ..engines import accumulation as AC
    lay1 = AC.Layer(source.thickness, source.sigma / 2, source.lambda_s, source.theta * j_c)
    lays, ifs = [lay1], []
    if spacer.d > 0:
        lays.append(AC.Layer(spacer.d, spacer.sigma_m, spacer.lambda_m, 0.0)); ifs.append(spacer.g_1)
        prof = AC.solve_stack(lays, ifs, bottom=0.0, top=spacer.g_2)
    else:
        prof = AC.solve_stack(lays, [], bottom=0.0, top=1.0 / (1.0 / spacer.g_1 + 1.0 / spacer.g_2))
    return prof.face_values(len(lays), -1)[1]


# ====================================================================================== switching
def spin_torque_field(theta_eff, j_c, Ms, t_F):
    """B_J = hbar theta_eff j_c / (2 e M_s t_F) (tesla)."""
    return HBAR * theta_eff * j_c / (2 * E_CHARGE * Ms * t_F)


def critical_current_inplane(alpha, Ms, t_F, mu0HK, mu0Meff, theta_eff):
    """Sun (2000) / Liu et al. (2011): j_c0 = (2e/hbar) alpha M_s t_F (mu_0 H_K + mu_0 M_eff / 2) / theta_eff
    (A/m^2; fields in tesla)."""
    return 2 * E_CHARGE / HBAR * alpha * Ms * t_F * (mu0HK + mu0Meff / 2) / theta_eff


def critical_current_perpendicular(Ms, t_F, mu0HK, mu0Hx, theta_eff):
    """Lee et al. (2013): j_c = (2e/hbar) M_s t_F (mu_0 H_K / 2 - mu_0 H_x / sqrt 2) / theta_eff (A/m^2)."""
    return 2 * E_CHARGE / HBAR * Ms * t_F * (mu0HK / 2 - mu0Hx / math.sqrt(2)) / theta_eff


def _beff(m, BK, easy, Bd, normal, Bext):
    return BK * np.dot(m, easy) * easy - Bd * np.dot(m, normal) * normal + Bext


def macrospin_rhs(m, BJ, p, alpha, BK, easy, Bd=0.0, normal=(0.0, 0.0, 1.0), Bext=(0.0, 0.0, 0.0), gamma=GAMMA,
                  beta=0.0):
    """dm/dt of the LLG-Slonczewski equation (module text) with uniaxial anisotropy field BK along `easy`, thin-film
    demagnetization Bd = mu_0 M_eff along `normal`, external field Bext (tesla), field-like ratio beta."""
    m = np.asarray(m, float)
    p, easy, normal, Bext = (np.asarray(v, float) for v in (p, easy, normal, Bext))
    B = _beff(m, BK, easy, Bd, normal, Bext)
    A = -gamma * np.cross(m, B) - gamma * BJ * np.cross(m, np.cross(m, p)) + gamma * beta * BJ * np.cross(m, p)
    return (A + alpha * np.cross(m, A)) / (1 + alpha ** 2)


def _jacobian(m0, BJ, kw):
    """2x2 Jacobian of the flow on the sphere at the fixed point m0 (tangent basis e1, e2)."""
    m0 = np.asarray(m0, float)
    e1 = np.cross(m0, [1.0, 0.0, 0.0] if abs(m0[0]) < 0.9 else [0.0, 1.0, 0.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(m0, e1)
    h = 1e-7
    J = np.zeros((2, 2))
    for j, e in enumerate((e1, e2)):
        mp = m0 + h * e; mp /= np.linalg.norm(mp)
        mm = m0 - h * e; mm /= np.linalg.norm(mm)
        d = (macrospin_rhs(mp, BJ, **kw) - macrospin_rhs(mm, BJ, **kw)) / (2 * h)
        J[:, j] = [np.dot(d, e1), np.dot(d, e2)]
    return J


def linear_threshold(p, alpha, BK, easy, Bd=0.0, normal=(0.0, 0.0, 1.0), lo=0.0, hi=None, beta=0.0):
    """B_J at which m = -p (p along the easy axis) becomes linearly unstable (bisection on the largest real part of
    the Jacobian eigenvalues).  In-plane closed form: inplane_threshold (alpha (B_K + B_d / 2) at beta = 0)."""
    kw = dict(p=p, alpha=alpha, BK=BK, easy=easy, Bd=Bd, normal=normal, beta=beta)
    m0 = -np.asarray(p, float) / np.linalg.norm(p)
    grow = lambda BJ: np.max(np.linalg.eigvals(_jacobian(m0, BJ, kw)).real)
    hi = 10 * alpha * (BK + Bd) / max(1 - abs(alpha * beta), 0.1) + 1e-6 if hi is None else hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if grow(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def static_threshold(m0, BJ_max, p, BK, easy, Bd=0.0, normal=(0.0, 0.0, 1.0), Bext=(0.0, 0.0, 0.0), n=3001,
                     beta=0.0):
    """B_J (same sign as BJ_max) at which the fixed point continued from m0 (B_J = 0) disappears: continuation in
    n steps up to BJ_max, Newton on the tangent components of A(m) = -m x B - B_J m x (m x p) (gamma = 1); the
    step before Newton fails or the branch jumps (m . m0 < 0) is returned with the fixed point there."""
    p, easy, normal, Bext = (np.asarray(v, float) for v in (p, easy, normal, Bext))

    def A(m, BJ):
        return (-np.cross(m, _beff(m, BK, easy, Bd, normal, Bext)) - BJ * np.cross(m, np.cross(m, p))
                + beta * BJ * np.cross(m, p))

    def newton(m, BJ):
        for _ in range(100):
            e1 = np.cross(m, [1.0, 0.0, 0.0] if abs(m[0]) < 0.9 else [0.0, 1.0, 0.0]); e1 /= np.linalg.norm(e1)
            e2 = np.cross(m, e1)
            F = A(m, BJ); f = np.array([F @ e1, F @ e2])
            if np.linalg.norm(f) < 1e-13 * (abs(BK) + abs(Bd) + np.linalg.norm(Bext) + abs(BJ) * (1 + abs(beta))):
                return m, True
            h, J = 1e-7, np.zeros((2, 2))
            for j, e in enumerate((e1, e2)):
                mp = m + h * e; mp /= np.linalg.norm(mp)
                mm = m - h * e; mm /= np.linalg.norm(mm)
                d = (A(mp, BJ) - A(mm, BJ)) / (2 * h)
                J[:, j] = [d @ e1, d @ e2]
            try:
                dx = np.clip(np.linalg.solve(J, -f), -0.05, 0.05)
            except np.linalg.LinAlgError:
                return m, False
            m = m + dx[0] * e1 + dx[1] * e2; m /= np.linalg.norm(m)
        return m, False

    m0 = np.asarray(m0, float) / np.linalg.norm(m0)
    m, last = m0.copy(), 0.0
    for BJ in np.linspace(0.0, BJ_max, n):
        m2, ok = newton(m, BJ)
        if not ok or np.dot(m2, m0) < 0:
            break
        m, last = m2, BJ
    return last, m


def inplane_threshold(alpha, BK, Bd, beta=0.0):
    """Instability field of m = -p for an in-plane magnet with p along the easy axis, damping-like B_J and field-like
    beta B_J.  Linearizing, the flow on the sphere at m = -p is (A + alpha R A)/(1 + alpha^2) with
    A = gamma (B_J 1 + [[0, a], [-b, 0]]), a = B_K + B_d + beta B_J, b = B_K + beta B_J (stiffnesses; the
    field-like field -beta B_J p adds to both).  Instability when either
        trace < 0 fails:  B_J = alpha (B_K + B_d/2) / (1 - alpha beta)                  (damping)
        det   < 0:        (1 + beta^2) B_J^2 + beta (2 B_K + B_d) B_J + B_K (B_K + B_d) = 0   (saddle; beta < 0,
                          ~ B_K / |beta| for B_K << B_d: the field-like field overcomes the anisotropy).
    Returns the smallest positive of the two."""
    out = []
    if 1 - alpha * beta > 0:
        out.append(alpha * (BK + Bd / 2) / (1 - alpha * beta))
    qa, qb, qc = 1 + beta ** 2, beta * (2 * BK + Bd), BK * (BK + Bd)
    disc = qb * qb - 4 * qa * qc
    if disc >= 0:
        out += [x for x in ((-qb - math.sqrt(disc)) / (2 * qa), (-qb + math.sqrt(disc)) / (2 * qa)) if x > 0]
    return min(out) if out else math.inf


def beta_from_mixing(g_r, g_i):
    """Field-like ratio of the absorbed spin current, beta = -Im g / Re g (Brataas, Bauer and Kelly 2006:
    j = (1/4 pi)[g_r m x (mu x m) + g_i mu x m]; magnon_torque writes T = (hbar/2e)[m x (J x m) + beta m x J])."""
    return -g_i / g_r


# ====================================================================================== spacer thickness (Wang et al.)
def neel_temperature_film(d, TN_bulk, xi0, nu=0.7):
    """Finite-size scaling of the ordering temperature of a film of thickness d (Fisher and Barber, PRL 28, 1516
    (1972); used for CoO and NiO films, Ambrose and Chien, PRL 76, 1743 (1996), Alders et al., PRB 57, 11623 (1998)):
        T_N(d) = T_N(bulk) [1 - (xi0 / d)^(1/nu)]   (>= 0),   nu = 0.7 (3D Heisenberg); xi0 an input length."""
    d = np.asarray(d, float)
    return TN_bulk * np.clip(1.0 - (xi0 / np.maximum(d, 1e-30)) ** (1.0 / nu), 0.0, None)


def order_parameter(T, TN, beta_c=0.35):
    """Reduced sublattice magnetization (1 - T/T_N)^beta_c below T_N, 0 above (beta_c = 0.35, 3D Heisenberg)."""
    TN = np.asarray(TN, float)
    x = np.where(TN > 0, 1.0 - T / np.where(TN > 0, TN, 1.0), 0.0)
    return np.where(x > 0, np.abs(x) ** beta_c, 0.0)


def film_spacer(d, T, sigma_bulk, lambda_m, TN_bulk, xi0, g_1, g_2, nu=0.7, beta_c=0.35, **kw):
    """MagnonSpacer of thickness d whose magnon spin conductivity follows the Neel order of the film at temperature
    T: sigma_m(d) = sigma_bulk n(T, T_N(d))^2 (spin carried per magnon ~ sublattice magnetization; an input
    assumption, zero above T_N(d): paramagnetic spin transport is not included)."""
    n = float(order_parameter(T, neel_temperature_film(d, TN_bulk, xi0, nu), beta_c))
    return MagnonSpacer(d=d, sigma_m=sigma_bulk * n * n, lambda_m=lambda_m, g_1=g_1, g_2=g_2, **kw)


def tunneling_efficiency(d, theta_direct, ell):
    """Electron torque through a thin insulating spacer: theta_direct exp(-d / ell) (tunneling, input decay ell)."""
    return theta_direct * np.exp(-np.asarray(d, float) / ell)


def thickness_series(ds, source, T, sigma_bulk, lambda_m, TN_bulk, xi0, g_1, g_2, ell_tunnel, j_c=1.0, nu=0.7,
                     beta_c=0.35, p=(0.0, 1.0, 0.0), m=(1.0, 0.0, 0.0)):
    """Torque efficiency vs spacer thickness: electron (tunneling) part + magnon part through film_spacer.
    Returns dict(d, electron, magnon, total, T_N, order)."""
    ds = np.asarray(ds, float)
    th_direct = source.direct_torque_current(j_c) / j_c
    mag = np.array([torque_efficiency(source, film_spacer(d, T, sigma_bulk, lambda_m, TN_bulk, xi0, g_1, g_2, nu,
                                                          beta_c), j_c, p, m) for d in ds])
    el = tunneling_efficiency(ds, th_direct, ell_tunnel)
    TN = neel_temperature_film(ds, TN_bulk, xi0, nu)
    return dict(d=ds, electron=el, magnon=mag, total=el + mag, T_N=TN, order=order_parameter(T, TN, beta_c))



def _transmitted_vec(mu_0, G_N, d, sigma_m, lam, g_1, g_2):
    """transmitted_current for arrays d, sigma_m (same closed form, vectorized; sigma_m = 0 or d <= 0 handled as the
    scalar function: d <= 0 -> no spacer, sigma_m = 0 -> 0)."""
    d, sm = np.broadcast_arrays(np.asarray(d, float), np.asarray(sigma_m, float))
    G1 = 1.0 / (1.0 / G_N + 1.0 / g_1)
    G2 = g_2
    out = np.zeros(d.shape)
    thin = d <= 0
    out[thin] = mu_0 / (1.0 / G1 + 1.0 / G2)
    sel = (~thin) & (sm > 0)
    x = d[sel] / lam
    Gm = sm[sel] / lam
    big = x > 40
    res = np.empty(x.shape)
    res[big] = 2 * mu_0 * G1 * G2 * Gm[big] * np.exp(-x[big]) / ((G1 + Gm[big]) * (G2 + Gm[big]))
    xs, Gs = x[~big], Gm[~big]
    a, b = Gs / np.tanh(xs), Gs / np.sinh(xs)
    res[~big] = mu_0 * G1 * G2 * b / ((G1 + a) * (G2 + a) - b * b)
    out[sel] = res
    return out


def _geometry(p, m):
    """|m x (p x m)| for unit p, m: the damping-like share of a spin current polarized along p."""
    p = np.asarray(p, float) / np.linalg.norm(p)
    m = np.asarray(m, float) / np.linalg.norm(m)
    return float(np.linalg.norm(np.cross(m, np.cross(p, m))))


def inhomogeneous_thickness_series(ds, source, T, sigma_bulk, lambda_m, TN_bulk, xi0, g_1, g_2, ell_tunnel,
                                   sigma_d=0.0, sigma_TN=0.0, j_c=1.0, nu=0.7, beta_c=0.35, p=(0.0, 1.0, 0.0),
                                   m=(1.0, 0.0, 0.0), n_d=161, n_TN=41, width=5.0, average_electron=True):
    """thickness_series averaged over an inhomogeneous film (module text, item 7): local thickness d + delta,
    delta ~ N(0, sigma_d) (m), and local Neel temperature T_N(d') (1 + eps), eps ~ N(0, sigma_TN) (relative).
    The Gaussian averages are midpoint sums on n_d x n_TN points over +- width standard deviations (the integrand
    has the kink of the ordering onset, so a dense rule rather than Gauss-Hermite).  AFM spacer with lambda_perp =
    lambda_m (NiO multidomain; the transmitted current is then along p).  sigma_d = sigma_TN = 0 gives
    thickness_series exactly.  Returns dict(d, electron, magnon, total, order (area-averaged n), and the inputs)."""
    ds = np.asarray(ds, float)
    geo = _geometry(p, m)
    mu0, GN = source.accumulation(j_c), source.conductance()
    th_direct = source.direct_torque_current(j_c) / j_c

    def nodes(sig, n):
        if sig <= 0:
            return np.zeros(1), np.ones(1)
        u = (np.arange(n) + 0.5) / n * 2 * width - width                 # midpoints on [-width, width]
        w = np.exp(-0.5 * u * u)
        return sig * u, w / w.sum()
    dd, wd = nodes(sigma_d, n_d)
    ee, we = nodes(sigma_TN, n_TN)
    dl = np.maximum(ds[:, None] + dd[None, :], 0.0)                         # (n_ds, n_d): local thickness
    TN = neel_temperature_film(dl, TN_bulk, xi0, nu)[:, :, None] * (1.0 + ee)[None, None, :]
    n_loc = order_parameter(T, TN, beta_c)                                   # (n_ds, n_d, n_TN)
    J = _transmitted_vec(mu0, GN, np.broadcast_to(dl[:, :, None], n_loc.shape), sigma_bulk * n_loc ** 2,
                         lambda_m, g_1, g_2)
    W = wd[None, :, None] * we[None, None, :]
    mag = np.sum(W * J, axis=(1, 2)) * geo / j_c
    el = np.sum(wd[None, :] * tunneling_efficiency(dl, th_direct, ell_tunnel), axis=1) if average_electron \
        else tunneling_efficiency(ds, th_direct, ell_tunnel)
    return dict(d=ds, electron=el, magnon=mag, total=el + mag, order=np.sum(W * n_loc, axis=(1, 2)),
                sigma_d=sigma_d, sigma_TN=sigma_TN)


def rise_width(d, total, lo=0.1, hi=0.9):
    """Thickness range of the rise of a torque-vs-thickness curve: from its minimum to its following maximum, the
    thicknesses where the rise reaches the fractions lo and hi.  Returns dict(d_min, d_max, d_lo, d_hi, width)."""
    d, y = np.asarray(d, float), np.asarray(total, float)
    i0 = int(np.argmin(y)); i1 = i0 + int(np.argmax(y[i0:]))
    seg_d, seg_y = d[i0:i1 + 1], (y[i0:i1 + 1] - y[i0]) / max(y[i1] - y[i0], 1e-300)
    run = np.maximum.accumulate(seg_y)
    d_lo, d_hi = float(np.interp(lo, run, seg_d)), float(np.interp(hi, run, seg_d))
    return dict(d_min=float(d[i0]), d_max=float(d[i1]), d_lo=d_lo, d_hi=d_hi, width=d_hi - d_lo)

def run_macrospin(m0, BJ, t_end, n_out=400, **kw):
    """Integrate the LLG-Slonczewski equation (scipy solve_ivp, renormalizing |m| = 1); returns (t, m (n_out, 3))."""
    from scipy.integrate import solve_ivp
    sol = solve_ivp(lambda t, m: macrospin_rhs(m / np.linalg.norm(m), BJ, **kw), (0.0, t_end),
                    np.asarray(m0, float), t_eval=np.linspace(0, t_end, n_out), rtol=1e-8, atol=1e-10,
                    method="DOP853")
    m = sol.y.T
    return sol.t, m / np.linalg.norm(m, axis=1)[:, None]
