"""
Electron energy-loss spectroscopy (EELS) of a 2D electron gas: the loss function -Im 1/eps(q, omega) in the random-
phase approximation, the plasmon and its Landau damping in the particle-hole continuum.

Units: Hartree atomic units inside (hbar = e^2 = m_e = 1; lengths in Bohr, energies in Hartree); Gas2D.lab converts
from an areal density (cm^-2), an effective mass (m_e) and the background dielectric constant, and to_lab gives
q in 1/Angstrom and omega in meV.

1. Lindhard function of the 2D gas at T = 0 in closed form (Stern, PRL 18, 546 (1967); Giuliani and Vignale, Quantum
   Theory of the Electron Liquid (2005), Eq. (4.27)), density response per area with spin degeneracy g_s:
       chi0(q, omega) = -N0 [1 - (k_F/q) (s(nu_+) - s(nu_-))],   N0 = g_s m / (2 pi),
       nu_+- = (omega + i0) / (q v_F) +- q / (2 k_F),    s(nu) = sqrt(nu - 1) sqrt(nu + 1)  (principal roots:
       the branch cut on [-1, 1], s ~ nu at infinity),
   so chi0(q, 0) = -N0 for q < 2 k_F and chi0 -> n q^2 / (m omega^2) at high frequency.  Im chi0 != 0 in the particle-
   hole continuum  max(0, q^2/2m - q v_F) < omega < q^2/2m + q v_F  (Landau damping).
   The same chi0 is computed by quadrature in engines.bethe_salpeter.ElectronGas2D (tested against it).
2. RPA: eps(q, omega) = 1 - v_q chi0(q, omega),  v_q = 2 pi / (eps_b q);  loss function L = -Im 1/eps.
   Outside the continuum the plasmon is a pole, L = pi delta(omega - omega_pl) / (d Re eps / d omega): plasmon() gives
   omega_pl(q) and its weight pi / eps'(omega_pl); small q: omega_pl -> sqrt(2 pi n q / (eps_b m)) (Stern 1967).
3. f-sum rule: int_0^inf omega L(q, omega) d omega = (pi/2) omega_p(q)^2,  omega_p(q)^2 = 2 pi n q / (eps_b m)
   (exact for any eps from a density response obeying the f-sum rule; Pines and Nozieres, The Theory of Quantum
   Liquids (1966), Ch. 3).  fsum() adds the continuum integral and the plasmon pole.
4. Measured map: L(q, omega) on a grid convolved with a Gaussian energy resolution (eels_map); the kinematic factor
   of the scattering cross section (~ 1/q^2 for transmission, surface loss function for reflection) is left out, as
   the instrumental constants of the neutron module.
"""
import numpy as np
from scipy.integrate import quad
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq

BOHR_A = 0.529177210903               # Angstrom
HARTREE_MEV = 27211.386245988         # meV
FWHM_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))

__all__ = ["BOHR_A", "HARTREE_MEV", "Gas2D", "lindhard_2d"]


def _s(nu):
    nu = np.asarray(nu, complex)
    return np.sqrt(nu - 1) * np.sqrt(nu + 1)


def lindhard_2d(q, omega, kF, m=1.0, spin=2, eta=1e-12):
    """chi0(q, omega + i eta) of the 2D electron gas at T = 0 (module docstring, 1); broadcasts q and omega."""
    q = np.asarray(q, float)
    w = np.asarray(omega, float) + 1j * eta
    vF = kF / m
    N0 = spin * m / (2 * np.pi)
    nup = w / (q * vF) + q / (2 * kF)
    num = w / (q * vF) - q / (2 * kF)
    return -N0 * (1 - (kF / q) * (_s(nup) - _s(num)))


class Gas2D:
    """2D electron gas: Fermi wave vector kF, mass m, background dielectric constant eps_b, spin degeneracy
    (atomic units)."""

    def __init__(self, kF, m=1.0, eps_b=1.0, spin=2):
        self.kF, self.m, self.eps_b, self.spin = float(kF), float(m), float(eps_b), int(spin)

    @classmethod
    def lab(cls, n_cm2, m_star, eps_b, spin=2):
        """From the areal density (cm^-2), effective mass (m_e) and background dielectric constant."""
        n_au = n_cm2 * (BOHR_A * 1e-8) ** 2
        return cls(np.sqrt(4 * np.pi * n_au / spin), m_star, eps_b, spin)

    @staticmethod
    def to_lab(q=None, omega=None):
        """(q in 1/A, omega in meV) from atomic units."""
        return (None if q is None else np.asarray(q) / BOHR_A,
                None if omega is None else np.asarray(omega) * HARTREE_MEV)

    @staticmethod
    def from_lab(q_invA=None, omega_meV=None):
        return (None if q_invA is None else np.asarray(q_invA) * BOHR_A,
                None if omega_meV is None else np.asarray(omega_meV) / HARTREE_MEV)

    # ---------------------------------------------------------------- basic quantities
    @property
    def density(self):
        return self.spin * self.kF ** 2 / (4 * np.pi)

    @property
    def vF(self):
        return self.kF / self.m

    def coulomb(self, q):
        return 2 * np.pi / (self.eps_b * np.asarray(q, float))

    def continuum(self, q):
        """(lower, upper) edge of the particle-hole continuum."""
        e = q * q / (2 * self.m)
        return max(0.0, e - q * self.vF), e + q * self.vF

    def omega_p(self, q):
        """sqrt(2 pi n q / (eps_b m)), the long-wavelength plasmon (Stern 1967)."""
        return np.sqrt(2 * np.pi * self.density * np.asarray(q, float) / (self.eps_b * self.m))

    # ---------------------------------------------------------------- RPA
    def chi0(self, q, omega, eta=1e-12):
        return lindhard_2d(q, omega, self.kF, self.m, self.spin, eta)

    def epsilon(self, q, omega, eta=1e-12):
        return 1 - self.coulomb(q) * self.chi0(q, omega, eta)

    def loss(self, q, omega, eta=1e-12):
        """-Im 1/eps(q, omega) (the continuum part; the plasmon pole needs eta > 0 to show)."""
        return -np.imag(1.0 / self.epsilon(q, omega, eta))

    def plasmon(self, q):
        """(omega_pl, pole weight pi / (d Re eps / d omega)) above the continuum, or (nan, 0) when the plasmon has
        entered it (Landau damped)."""
        hi = self.continuum(q)[1]
        f = lambda w: float(np.real(self.epsilon(q, w)))
        top = max(4 * hi, 4 * float(self.omega_p(q)))
        if f(hi * (1 + 1e-12)) >= 0:
            return np.nan, 0.0
        w = brentq(f, hi * (1 + 1e-12), top, xtol=1e-15, rtol=1e-14)
        h = 1e-6 * w
        d = (f(w + h) - f(w - h)) / (2 * h)
        return w, np.pi / d

    def fsum(self, q):
        """(int_0^inf omega L d omega, (pi/2) omega_p(q)^2): the continuum integrated with quad (eta -> 0), plus the
        plasmon pole omega_pl x weight."""
        lo, hi = self.continuum(q)
        cont = quad(lambda w: w * float(self.loss(q, w)), lo, hi, limit=400, epsabs=0, epsrel=1e-10)[0]
        w, Z = self.plasmon(q)
        pole = 0.0 if np.isnan(w) else w * Z
        return cont + pole, 0.5 * np.pi * float(self.omega_p(q)) ** 2

    def eels_map(self, q, omega, dE=0.0, gamma=0.0):
        """Loss function on the grid q (n_q,) x omega (n_w,) (uniform omega), with a phenomenological plasmon
        damping gamma (omega -> omega + i gamma/2, so that the pole is a Lorentzian of full width gamma) and a
        Gaussian energy resolution of full width dE."""
        q = np.asarray(q, float)
        om = np.asarray(omega, float)
        L = self.loss(q[:, None], om[None, :], eta=max(0.5 * gamma, 1e-12))
        if dE > 0:
            L = gaussian_filter1d(L, dE / FWHM_SIGMA / (om[1] - om[0]), axis=1, mode="nearest")
        return L
