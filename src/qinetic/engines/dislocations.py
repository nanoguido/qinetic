"""
Phonon scattering by dislocations as channels of the microscopic-lifetimes API (engines.lifetimes,
engines.phonon_scattering), and the Debye-Callaway conductivity of a dislocated crystal.

Static scattering in the Born approximation (P. G. Klemens, Proc. Phys. Soc. A 68, 1113 (1955); the forms below are
those used for nitride films by B. Sun et al., Nat. Mater. 18, 136 (2019), Supplementary Eqs. (2)-(3), and by
J. Zou, D. Kotchetkov, A. A. Balandin, D. I. Florescu and F. H. Pollak, J. Appl. Phys. 92, 2534 (2002)):

  * core (the missing/distorted atoms along the line), N_d lines per unit area, V the volume per atom:
        1/tau_core = N_d V^(4/3) omega^3 / v^2                                      (Rayleigh-like, omega^3)
  * strain field (the anharmonic response to the long-range strain of the line), Grueneisen parameter gamma,
    Burgers vectors b:
        1/tau_strain = (2^(3/2) / 3^(7/2)) gamma^2 omega [ N_screw b_s^2 + N_edge b_e^2 F_edge ],
        F_edge = 1/2 + (1/24) [(1 - 2 nu) / (1 - nu)]^2 [1 + sqrt2 (v_L / v_T)^2]^2      (nu: Poisson ratio)
    (mixed dislocations enter both terms).  The rate is linear in omega and independent of the velocity.

Geometry.  The rates are Klemens' averages over the angle between the phonon and the line.  For threading
dislocations along the normal of a film (density per unit area of the film plane, the number quoted by experiments)
the in-plane transport of the 2D models of the package sees them as N_d point scatterers per unit area.

Low-temperature limit (checked in tutorial 63).  A 2D Debye solid (branches s, velocities c_s) whose phonons are
limited by the strain field alone, 1/tau = A omega, has in the relaxation-time approximation (k_B = hbar = 1)
        kappa_xx = sum_s int d^2k/(2pi)^2 C v_x^2 / (A omega) = n_branches pi T / (12 A),
independent of the velocities (int_0^inf x^2 e^x / (e^x - 1)^2 dx = pi^2 / 3).

Status of the Klemens forms.  The core and strain expressions above are checked term by term against Sun et al.,
Supplementary Eqs. (2)-(3) (arXiv:1804.02825, supplementary section on phonon-dislocation scattering): core
N_d V^(4/3) omega^3 / v_s^2, strain (2^(3/2)/3^(7/2)) gamma^2 omega {N_s b_s^2 + N_e b_e^2 F_edge} with the same F_edge.
Mixed dislocations count in both terms there (N_s -> N_ds + N_dm, N_e -> N_de + N_dm).  Their Carruthers form,
Supplementary Eq. (4), 1/tau = (1/3) N_d b^2 gamma^2 v_s |q| [ln(1/(b sqrt(N_d)))]^2, is carruthers_rate with the
typical constants below.  The strain-field prefactor is also checked against Carruthers (1959), who quotes Klemens' edge
result, enlarged by Klemens' later anharmonicity factor ~15 and an edge factor ~1.1, as
1/tau_K = N_d b^2 gamma^2 omega (Carruthers Eq. 51): 1 / (15 x 1.1) = 0.0606 against 2^(3/2)/3^(7/2) = 0.0605.

* Carruthers' strain field (P. Carruthers, Phys. Rev. 114, 995 (1959)).  The Fourier component of the displacement
  of an edge dislocation, not of its dilatation, enters the matrix element; its y part carries ln(R/r0) (Eq. 25), so
        1/tau_C = G q |cos theta|,   G = N_d [g b alpha ln(R/b)]^2 / (48 pi rho^2 c^3)          (Eqs. 45, 47)
  with alpha = (1 - 2 nu) / (2 (1 - nu)) (Eq. 33), core radius r0 = b, and Klemens' anharmonicity g = 24 rho gamma c^2
  (Eq. 49).  With c q = omega:
        1/tau_C = (12 / pi) alpha^2 <|cos theta|> gamma^2 N_d b^2 [ln(R/b)]^2 omega.
  Carruthers' typical values (2 alpha)^2 = 1/2 and |cos theta| = 1/sqrt2 give the prefactor 3 / (2 sqrt2 pi) = 0.338,
  which he rounds to 1/3 (Eq. 50: 1/tau = (1/3) N_d b^2 gamma^2 c [ln(R/b)]^2 q).  The strain-field range is
  R = N_d^(-1/2) for a random array (Eq. 53).  The ratio to Klemens' (x15) rate is beta = (1/3) [ln(R/b)]^2
  (Eq. 52); the rate is again linear in omega and independent of the velocity.  Both Eq. 50 and Eq. 51 assume heat
  flow perpendicular to the lines; for random orientation Carruthers (footnote 26) suggests a factor ~1/2
  (`orientation`).  Screw dislocations have no logarithm (Eq. 28) and scatter about as in Klemens' theory.
  `scale` multiplies the rate (Sun et al. 2019, Fig. 3, compare with 1.9 x and 3 x Carruthers); it is 1 unless set.

Not implemented: the dynamic (fluttering) scattering of Granato-Ninomiya and the nonperturbative "dislon" picture
(M. Li, Z. Ding, Q. Meng, J. Zhou, Y. Zhu, H. Liu, M. S. Dresselhaus and G. Chen, Nano Lett. 17, 1587 (2017)).

Units: the channels take frequencies, velocities and lengths in the units of the states (hbar = k_B = 1 in the
lattice models); debye_callaway_kappa_3d works in SI.
"""
import math

import numpy as np
import scipy.sparse as sp
from scipy.constants import hbar as HBAR, k as K_B

from .lifetimes import Channel

__all__ = ["core_rate", "strain_rate", "edge_factor", "DislocationCore", "DislocationStrain",
           "carruthers_alpha", "carruthers_rate", "DislocationCarruthers", "CARRUTHERS_TYPICAL",
           "strain_limited_kappa_2d", "umklapp_rate", "debye_callaway_kappa_3d", "calibrate_umklapp"]

_trapz = getattr(np, "trapezoid", None) or np.trapz
KLEMENS_STRAIN = 2 ** 1.5 / 3 ** 3.5
CARRUTHERS_TYPICAL = 3 / (2 * math.sqrt(2) * math.pi)   # Carruthers Eq. 50: ~1/3


def edge_factor(nu, v_L, v_T):
    """F_edge = 1/2 + (1/24) [(1 - 2 nu)/(1 - nu)]^2 [1 + sqrt2 (v_L/v_T)^2]^2."""
    return 0.5 + ((1 - 2 * nu) / (1 - nu)) ** 2 * (1 + math.sqrt(2) * (v_L / v_T) ** 2) ** 2 / 24


def core_rate(omega, N_d, V, v):
    """Klemens core scattering N_d V^(4/3) omega^3 / v^2."""
    return N_d * V ** (4 / 3) * np.asarray(omega, float) ** 3 / np.asarray(v, float) ** 2


def strain_rate(omega, gamma, N_edge=0.0, b_edge=0.0, N_screw=0.0, b_screw=0.0, nu=0.25, v_L=1.0, v_T=1.0):
    """Klemens strain-field scattering (2^(3/2)/3^(7/2)) gamma^2 omega [N_s b_s^2 + N_e b_e^2 F_edge]."""
    S = N_screw * b_screw ** 2 + (N_edge * b_edge ** 2 * edge_factor(nu, v_L, v_T) if N_edge else 0.0)
    return KLEMENS_STRAIN * gamma ** 2 * S * np.asarray(omega, float)


class _Diagonal(Channel):
    def operator(self, states):
        return np.diag(self.rates(states))

    def sparse_operator(self, states, workers=None):
        return sp.diags(self.rates(states), format="csr")


class DislocationCore(_Diagonal):
    """Core scattering of N_d lines per unit area, V the volume per atom; v: the sound velocity of Klemens' formula
    (a number), or None for the group velocity |v| of every mode (the Debye limit of the same formula)."""

    def __init__(self, N_d, V, velocity=None, name="dislocation cores"):
        self.N_d, self.V, self.velocity, self.name = float(N_d), float(V), velocity, name

    def rates(self, states):
        v = np.linalg.norm(states.v, axis=1) if self.velocity is None else self.velocity
        return core_rate(states.E, self.N_d, self.V, np.maximum(v, 1e-300))


class DislocationStrain(_Diagonal):
    """Strain-field scattering of N_d lines per unit area (kind 'edge' or 'screw'; Burgers vector b), Grueneisen
    parameter gamma; nu, v_L, v_T enter the edge factor."""

    def __init__(self, N_d, b, gamma, kind="edge", nu=0.25, v_L=1.0, v_T=1.0, name="dislocation strain"):
        if kind not in ("edge", "screw"):
            raise ValueError("kind must be 'edge' or 'screw'")
        self.N_d, self.b, self.gamma, self.kind, self.name = float(N_d), float(b), float(gamma), kind, name
        self.nu, self.v_L, self.v_T = float(nu), float(v_L), float(v_T)

    @property
    def A(self):
        """1/tau = A omega."""
        if self.kind == "edge":
            return float(strain_rate(1.0, self.gamma, N_edge=self.N_d, b_edge=self.b, nu=self.nu, v_L=self.v_L,
                                     v_T=self.v_T))
        return float(strain_rate(1.0, self.gamma, N_screw=self.N_d, b_screw=self.b))

    def rates(self, states):
        return self.A * np.asarray(states.E, float)


def carruthers_alpha(nu):
    """alpha = (1 - 2 nu) / (2 (1 - nu)) (Carruthers 1959, Eq. 33)."""
    return (1 - 2 * nu) / (2 * (1 - nu))


def carruthers_rate(omega, gamma, N_d, b, R=None, nu=None, cos_theta=1 / math.sqrt(2), orientation=1.0, scale=1.0):
    """Carruthers' edge-dislocation strain-field rate (Phys. Rev. 114, 995 (1959), Eqs. 45-49):
        1/tau = scale orientation (12/pi) alpha^2 |cos theta| gamma^2 N_d b^2 [ln(R/b)]^2 omega,
    R = N_d^(-1/2) (Eq. 53) unless given; nu None: Carruthers' typical (2 alpha)^2 = 1/2, so that with the default
    |cos theta| = 1/sqrt2 the prefactor is CARRUTHERS_TYPICAL ~ 1/3 (Eq. 50).  gamma may be an array (per branch)."""
    if N_d <= 0:
        return 0.0 * np.asarray(omega, float) * np.asarray(gamma, float)
    R = N_d ** -0.5 if R is None else R
    a2 = 0.125 if nu is None else carruthers_alpha(nu) ** 2
    L = math.log(R / b)
    g2 = np.asarray(gamma, float) ** 2
    return scale * orientation * (12 / math.pi) * a2 * cos_theta * g2 * N_d * b * b * L * L * \
        np.asarray(omega, float)


class DislocationCarruthers(_Diagonal):
    """Carruthers' strain-field scattering of N_d edge dislocations per unit area (Burgers vector b, Grueneisen
    gamma): 1/tau = A omega (carruthers_rate).  R, nu, cos_theta, orientation, scale: see carruthers_rate."""

    def __init__(self, N_d, b, gamma, R=None, nu=None, cos_theta=1 / math.sqrt(2), orientation=1.0, scale=1.0,
                 name="dislocation strain (Carruthers)"):
        self.N_d, self.b, self.gamma, self.name = float(N_d), float(b), float(gamma), name
        self.R, self.nu, self.cos_theta, self.orientation, self.scale = R, nu, cos_theta, orientation, scale

    @property
    def A(self):
        """1/tau = A omega."""
        return float(carruthers_rate(1.0, self.gamma, self.N_d, self.b, self.R, self.nu, self.cos_theta,
                                     self.orientation, self.scale))

    def rates(self, states):
        return self.A * np.asarray(states.E, float)


def strain_limited_kappa_2d(T, A, n_branches=2):
    """kappa_xx of a 2D Debye solid limited by 1/tau = A omega (RTA, k_B = hbar = 1): n_branches pi T / (12 A)."""
    return n_branches * np.pi * np.asarray(T, float) / (12 * A)


# ====================================================================== 3D Debye-Callaway (SI)
def umklapp_rate(omega, T, B_U, theta_D):
    """Intrinsic (umklapp) rate B_U omega^2 T exp(-theta_D / 3T) (Callaway / Slack form), 1/s."""
    return B_U * np.asarray(omega, float) ** 2 * T * np.exp(-theta_D / (3 * T))


def debye_callaway_kappa_3d(T, v, theta_D, rate, n=4000):
    """RTA Debye-Callaway conductivity (W/(m K)) with one averaged sound velocity v (three branches),
        kappa = (k_B / 2 pi^2 v) (k_B T / hbar)^3 int_0^{theta_D/T} tau(x) x^4 e^x / (e^x - 1)^2 dx,
    J. Callaway, Phys. Rev. 113, 1046 (1959); rate(omega) -> 1/tau in 1/s."""
    xD = theta_D / T
    x = np.linspace(xD / n / 2, xD, n)
    w = K_B * T * x / HBAR
    f = x ** 4 * np.exp(x) / np.expm1(x) ** 2 / rate(w)
    return float(K_B / (2 * math.pi ** 2 * v) * (K_B * T / HBAR) ** 3 * _trapz(f, x))


def calibrate_umklapp(kappa0, T, v, theta_D, extra=None):
    """B_U such that debye_callaway_kappa_3d = kappa0 at T with the umklapp rate (+ extra(omega), optional)."""
    from scipy.optimize import brentq
    ex = extra if extra is not None else (lambda w: 0.0)

    def f(lb):
        B = 10 ** lb
        return math.log(debye_callaway_kappa_3d(T, v, theta_D, lambda w: umklapp_rate(w, T, B, theta_D) + ex(w))
                        / kappa0)
    return 10 ** brentq(f, -30, -10)
