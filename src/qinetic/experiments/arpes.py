"""
Angle-resolved photoemission (ARPES): the photocurrent I(k, omega) of a 2D band dressed by the electron-phonon
self-energy, with the Fermi cut-off and the energy and momentum resolution of the analyser.

Units (lab): energies in eV measured from the Fermi level (omega < 0: occupied, binding energy -omega), wave vectors in
1/Angstrom, temperatures in K.  Band: xi(k) = hbar^2 k^2 / (2 m* m_e) - E_F (HBAR2_2ME = hbar^2 / 2 m_e in eV A^2).

1. Photocurrent (sudden approximation; Damascelli, Hussain and Shen, RMP 75, 473 (2003), Eq. (14)):
       I(k, omega) = |M|^2 A(k, omega) f(omega) (x) R(Delta E, Delta k),
       A(k, omega) = -(1/pi) Im 1 / (omega - xi_k - Sigma(omega)),
   f the Fermi function, R a Gaussian of full widths Delta E (energy) and Delta k (momentum); |M|^2 = 1.

2. Electron-phonon self-energy (Migdal, one dispersionless phonon omega_0, k-independent coupling): the decay rate
   Gamma(omega) = -2 Im Sigma of engines.electron_phonon.frohlich_monolayer_rate (2D parabolic band, constant coupling
   A|g|^2 = G: the Frohlich vertex of a polar monolayer with r_eff = sigma = 0, Sohier, Calandra and Mauri, PRB 94,
   085415 (2016)), restricted to final states inside the band [-E_F, W] (W: band top above E_F), and
       Re Sigma(omega) = P int dnu (Gamma(nu) / 2 pi) / (omega - nu)          (Kramers-Kronig; Sigma -> 0 at infinity)
   by the exact Hilbert transform of the piecewise-linear rate (engines.bethe_salpeter.hilbert_linear).  Re Sigma(0) is
   absorbed into the chemical potential (the Fermi wave vector is not renormalized, Luttinger).  The coupling is given
   by the dimensionless lambda = 2 N_F G / omega_0 = m G / (pi omega_0) (N_F = m / 2 pi per spin), the Engelsberg-
   Schrieffer constant: for E_F, W >> omega_0 and T = 0
       Re Sigma = -(lambda omega_0 / 2) ln|(omega + omega_0) / (omega - omega_0)|,   Im Sigma = -(pi/2) lambda omega_0
   for |omega| > omega_0 (Engelsberg and Schrieffer, Phys. Rev. 131, 993 (1963)): the kink at omega_0 and the mass
   enhancement v_F / v_F* = 1 + lambda below it.  A constant impurity rate gamma_imp (Im Sigma -= gamma_imp / 2) keeps the
   quasiparticle peak finite at the Fermi level.

3. Polaron replica bands (strong coupling, low density E_F < omega_0): the independent-boson (Franck-Condon) spectral
   function of a hole coupled to one phonon branch (Mahan, Many-Particle Physics, 3rd ed., Sec. 4.3; the cumulant
   line shape used for anatase TiO2 by Moser et al., PRL 110, 196403 (2013), and SrTiO3 by Wang et al., Nat. Mater. 15,
   835 (2016)):
       A(k, omega) = sum_n e^{-a} a^n / n! L(omega - xi*_k + n omega_0),     a = sum_q |g_q|^2 / omega_0^2,
   Poisson weights (I_1 / I_0 = a), replicas every omega_0 towards higher binding energy, quasiparticle weight
   Z = e^{-a}.  huang_rhys gives a for any 2D coupling A|g(q)|^2 (e.g. FrohlichMonolayer.g2).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import gammaln

from ..engines import electron_phonon as EP
from ..engines.bethe_salpeter import hilbert_linear
from ..units import KB, E_CHARGE

HBAR2_2ME = 3.80998212                 # hbar^2 / (2 m_e) in eV Angstrom^2 (CODATA 2018)
FWHM_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))

__all__ = ["HBAR2_2ME", "kelvin_to_eV", "Band", "fermi", "PhononSelfEnergy", "spectral_function", "photocurrent",
           "resolve", "mdc_peaks", "franck_condon", "replica_map", "huang_rhys", "edc_peaks"]


def kelvin_to_eV(T_K):
    return float(T_K) * KB / E_CHARGE


def fermi(omega, T_K):
    """Fermi function of energies omega (eV, from E_F) at T (K); T = 0: the step."""
    omega = np.asarray(omega, float)
    if T_K <= 0:
        return np.where(omega < 0, 1.0, np.where(omega > 0, 0.0, 0.5))
    return EP.fermi(omega, kelvin_to_eV(T_K))


class Band:
    """2D parabolic band xi(k) = HBAR2_2ME k^2 / mass - E_F (eV, k in 1/A, mass in m_e)."""

    def __init__(self, mass, E_F):
        self.mass, self.E_F = float(mass), float(E_F)

    @property
    def m_code(self):
        """Mass in the units of electron_phonon (hbar = 1, k^2 / 2m in eV with k in 1/A): eV^-1 A^-2."""
        return self.mass / (2.0 * HBAR2_2ME)

    @property
    def k_F(self):
        return np.sqrt(self.E_F * self.mass / HBAR2_2ME)

    @property
    def v_F(self):
        """d xi / dk at k_F (eV A)."""
        return 2.0 * HBAR2_2ME * self.k_F / self.mass

    def xi(self, k):
        return HBAR2_2ME * np.asarray(k, float) ** 2 / self.mass - self.E_F

    def k_of(self, xi):
        """Positive k with xi(k) = xi (NaN below the band bottom)."""
        x = np.asarray(xi, float) + self.E_F
        return np.where(x >= 0, np.sqrt(np.clip(x, 0, None) * self.mass / HBAR2_2ME), np.nan)


class PhononSelfEnergy:
    """Migdal self-energy of a 2D parabolic band with one Einstein (LO) phonon omega0 (eV) and a constant coupling of
    strength lam (Engelsberg-Schrieffer lambda), band top W (eV above E_F), temperature T_K (K > 0), plus a constant
    impurity rate gamma_imp (eV).  The rate comes from electron_phonon.frohlich_monolayer_rate (module docstring)."""

    def __init__(self, band, omega0, lam, T_K=10.0, W=None, gamma_imp=0.0, n_grid=4000):
        if T_K <= 0:
            raise ValueError("PhononSelfEnergy: T_K > 0 (the rate has Bose and Fermi factors)")
        self.band, self.omega0, self.lam = band, float(omega0), float(lam)
        self.T_K, self.T = float(T_K), kelvin_to_eV(T_K)
        self.W = 10.0 * band.E_F if W is None else float(W)
        self.gamma_imp = float(gamma_imp)
        self.G = np.pi * self.omega0 * self.lam / band.m_code          # A|g|^2 in eV^2 A^2
        self.nu = self._grid(int(n_grid))
        self.rate_nu = self.rate(self.nu)
        self._shift = 0.0
        self._shift = float(np.real(self._sigma_ep(np.array([0.0]))[0]))

    def _grid(self, n):
        """Energies of the Kramers-Kronig integral: the support [-E_F - omega0, W + omega0] of the rate, refined
        (+-12 T and a few grid steps) around the steps at +-omega0, -E_F -+ omega0 and W + omega0."""
        lo, hi = -self.band.E_F - self.omega0, self.W + self.omega0
        h = max(self.T, 1e-4 * self.omega0)
        pts = [np.linspace(lo, hi, n)]
        for s in (self.omega0, -self.omega0, -self.band.E_F + self.omega0, lo, hi):
            pts.append(np.clip(s + np.linspace(-12 * h, 12 * h, 241), lo, hi))
        return np.unique(np.concatenate(pts))

    def rate(self, nu):
        """Gamma_ep(nu) = -2 Im Sigma_ep (eV): frohlich_monolayer_rate with the final states inside the band."""
        nu = np.asarray(nu, float)
        b = self.band
        g = EP.frohlich_monolayer_rate(nu, b.E_F, b.m_code, self.omega0, self.G, self.T)
        n = EP.bose(self.omega0, self.T)
        absorb = n + EP.fermi(nu + self.omega0, self.T)           # final state nu + omega0
        emit = np.where(nu + b.E_F > self.omega0, n + 1 - EP.fermi(nu - self.omega0, self.T), 0.0)
        m = b.m_code * self.G
        ok_abs = (nu + self.omega0 > -b.E_F) & (nu + self.omega0 < self.W)
        ok_em = nu - self.omega0 < self.W
        # frohlich_monolayer_rate = m G (absorb + emit); keep only the final states inside [-E_F, W]
        return g - m * (absorb * ~ok_abs + emit * ~ok_em)

    def _sigma_ep(self, omega, chunk=512):
        om = np.atleast_1d(np.asarray(omega, float))
        out = np.empty(om.shape, complex)
        for s in range(0, len(om), chunk):
            z = om[s:s + chunk] + 1e-12j
            out[s:s + chunk] = hilbert_linear(self.nu, self.rate_nu / (2 * np.pi), z)
        return out - self._shift

    def __call__(self, omega):
        """Sigma(omega) (eV), Re Sigma(0) = 0, impurity rate included."""
        return self._sigma_ep(omega) - 0.5j * self.gamma_imp

    def mass_enhancement(self, d=1e-4):
        """lambda_eff = -d Re Sigma / d omega at omega = 0 (central difference, step d omega0)."""
        h = d * self.omega0
        s = np.real(self._sigma_ep(np.array([-h, h])))
        return float(-(s[1] - s[0]) / (2 * h))


def spectral_function(band, sigma, k, omega):
    """A(k, omega) (1/eV) on the grid k (n_k,) x omega (n_w,); sigma: callable Sigma(omega) or an array (n_w,)."""
    om = np.asarray(omega, float)
    S = sigma(om) if callable(sigma) else np.asarray(sigma, complex)
    G = 1.0 / (om[None, :] - band.xi(k)[:, None] - S[None, :])
    return -np.imag(G) / np.pi


def resolve(I, k, omega, dE=0.0, dk=0.0):
    """Convolution with Gaussians of full widths dE (eV) and dk (1/A) on uniform grids (edges: nearest value)."""
    out = np.asarray(I, float)
    if dk > 0:
        out = gaussian_filter1d(out, dk / FWHM_SIGMA / (k[1] - k[0]), axis=0, mode="nearest")
    if dE > 0:
        out = gaussian_filter1d(out, dE / FWHM_SIGMA / (omega[1] - omega[0]), axis=1, mode="nearest")
    return out


def photocurrent(band, sigma, k, omega, T_K, dE=0.0, dk=0.0, matrix_element=1.0):
    """ARPES intensity I(k, omega) = |M|^2 A f (x) resolution (module docstring, 1); arrays (n_k, n_w)."""
    I = np.abs(matrix_element) ** 2 * spectral_function(band, sigma, k, omega) * fermi(omega, T_K)[None, :]
    return resolve(I, k, omega, dE, dk)


def mdc_peaks(k, I):
    """Momentum-distribution-curve maxima: for every energy (column of I (n_k, n_w)) the k of the maximum, refined by
    the parabola through the three highest points.  Returns (n_w,)."""
    j = np.clip(np.argmax(I, axis=0), 1, len(k) - 2)
    c = np.arange(I.shape[1])
    y0, y1, y2 = I[j - 1, c], I[j, c], I[j + 1, c]
    den = y0 - 2 * y1 + y2
    dx = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1.0), 0.0)
    return k[j] + dx * (k[1] - k[0])


# ------------------------------------------------------------------ polaron replicas (Franck-Condon)
def _lorentz(x, fwhm):
    g = 0.5 * fwhm
    return (g / np.pi) / (x * x + g * g)


def franck_condon(omega, E_qp, a, omega0, fwhm, n_max=None):
    """Hole spectral function sum_n e^{-a} a^n / n! L(omega - E_qp + n omega0) (Lorentzians of full width fwhm, eV);
    n_max default: enough terms for a Poisson tail below 1e-12."""
    om = np.asarray(omega, float)
    if n_max is None:
        n_max = int(a + 12 * np.sqrt(a + 1) + 10)
    n = np.arange(n_max + 1)
    P = np.exp(-a + n * np.log(max(a, 1e-300)) - gammaln(n + 1)) if a > 0 else (n == 0).astype(float)
    return np.sum(P[:, None] * _lorentz(om[None, :] - E_qp + n[:, None] * omega0, fwhm), 0)


def replica_map(band, k, omega, a, omega0, fwhm, T_K, dE=0.0, dk=0.0):
    """I(k, omega) of a shallow band (E_F < omega0) of polarons: every occupied quasiparticle state xi*(k) (the band
    given, already renormalized) carries its Franck-Condon replicas at the same k (long-range Frohlich coupling,
    small momentum transfer; Moser et al. 2013, Fig. 2), times f(omega), with resolution."""
    om = np.asarray(omega, float)
    xi = band.xi(k)
    A = np.array([franck_condon(om, e, a, omega0, fwhm) for e in xi])
    return resolve(A * fermi(om, T_K)[None, :], k, om, dE, dk)


def edc_peaks(omega, y, min_rel=0.02):
    """Local maxima of an energy-distribution curve (parabolic refinement), above min_rel of the highest one, sorted
    from the Fermi level down.  Returns (positions, heights)."""
    y = np.asarray(y, float)
    i = np.nonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    i = i[y[i] > min_rel * y.max()]
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = y0 - 2 * y1 + y2
    dx = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1.0), 0.0)
    x = omega[i] + dx * (omega[1] - omega[0])
    h = y1 - 0.25 * (y0 - y2) * dx
    o = np.argsort(-x)
    return x[o], h[o]


def huang_rhys(g2, omega0, q_max, n=4000):
    """a = int d^2q/(2 pi)^2 A|g(q)|^2 / omega0^2 for an isotropic 2D coupling g2(q) (same units as omega0^2 times
    the area unit, q in the inverse length unit), q < q_max (Gauss-Legendre in q)."""
    t, w = np.polynomial.legendre.leggauss(n)
    q = 0.5 * q_max * (t + 1)
    return float(np.sum(0.5 * q_max * w * q * g2(q)) / (2 * np.pi) / omega0 ** 2)
