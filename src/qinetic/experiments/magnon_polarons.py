"""
Magnon polarons in the longitudinal spin Seebeck effect (LSSE) of YIG: the anomalies of the LSSE voltage at the
magnetic fields where the magnon dispersion touches the transverse (TA) and longitudinal (LA) acoustic phonon branches.
Measurement: T. Kikkawa, K. Shen, B. Flebus, R. A. Duine, K. Uchida, Z. Qiu, G. E. W. Bauer and E. Saitoh, PRL 117,
207203 (2016) (KSF below): peaks at mu0 H_TA ~ 2.6 T and mu0 H_LA ~ 9.3 T.  Theory: the magnon-polaron Boltzmann
theory of B. Flebus, K. Shen, T. Kikkawa, K. Uchida, Z. Qiu, E. Saitoh, R. A. Duine and G. E. W. Bauer, PRB 95,
144420 (2017) (FSK below; equation numbers of arXiv:1702.02270, checked against its source).

Model (bulk, three dimensions, SI units; the 3D counterpart of the 2D lattice hybrid of models/magnetoelastic.py,
tutorial 08).  Wave vector k = k (sin t cos p, sin t sin p, cos t), magnetization and field along z.
  magnons  omega_m = sqrt((D k^2 + gamma B)(D k^2 + gamma B + gamma mu0 Ms sin^2 t))        (FSK Eq. (9), KSF Eq. (1))
  phonons  omega_lambda = c_lambda k: two degenerate TA branches and one LA branch
  coupling FSK Eq. (19): the magnon couples to TA1 with the angular factor cos 2t, to TA2 with cos t and to LA with
           sin 2t.  The two TA branches are degenerate, so the magnon sees one bright TA combination
           (TA1 fraction f1 = cos^2 2t / s_T^2, TA2 fraction f2 = cos^2 t / s_T^2, s_T^2 = cos^2 2t + cos^2 t); the dark
           combination is a pure phonon.  Off-diagonal element g_lambda = omega~_lambda / 2 with
           omega~_lambda^2 = S_lambda k s_lambda^2,  S_lambda = (n B_perp)^2 gamma hbar^2 / (4 Ms rho c_lambda)
           (FSK Eq. (33) and below; n = 1/a0^3, B_perp in rad/s as in FSK Table I).
  The polarons are the eigenvectors of [[omega_m, g_T, g_L], [g_T, c_T k, 0], [g_L, 0, c_L k]] (number basis: the
  Bogoliubov squeezing of the magnon, |v_k|^2 ~ (mu0 Ms / 4 (H + D k^2/gamma))^2 < 1e-3 at the touching points, is
  dropped).  Spin weight W_i = |<magnon|psi_i>|^2 (FSK W_ik below Eq. (26)).  Group velocity d Omega / d k from
  Hellmann-Feynman, radial and polar parts (the polar part is the dipolar anisotropy, FSK Eq. (30) uses the full
  gradient); for grad T along x, perpendicular to M, the phi average gives
      v_x^2 -> (1/2) sin^2 t (v_k - (cos t / k) d Omega / d cos t)^2.

Scattering: elastic disorder, s-wave magnon and phonon potentials v_mag, v_ph (FSK Eqs. (10), (16)).  Golden rule,
FSK Eq. (31): with incoherent magnetic and elastic disorder
    1/tau_i(k) = 2 pi sum_l |<l|psi_i(k)>|^2 (L^3 |v_l|^2 / hbar^2) rho_l(Omega_i(k)),
    rho_l(w) = int d^3k'/(2 pi)^3 sum_j |<l|psi_j(k')>|^2 delta(w - Omega_j(k'))     (s/m^3)
over the components l = magnon, TA1, TA2, LA: a polaron scatters through its magnetic part into the magnetic density of
states of all modes at its energy, and through its elastic parts into the elastic ones.  Without coupling this is FSK
Eq. (32): 1/tau_mag = X k / (2 pi D), 1/tau_ph = (X / eta) k^2 / (pi c_lambda), with X = L^3 |v_mag|^2 / hbar^2 =
1e-5 m^3/s^2 (FSK Sec. IV A, "|v_mag|^2 = 1e-5 s^-2 in units of hbar", fixed by the low-temperature magnon mean free
path, here l = 4 pi D^2 / X = 75 um) and eta = |v_mag / v_ph|^2.  rho_l is evaluated as the exact uncoupled density
(analytic in k for each direction) plus the change caused by the coupling: the integrated projected densities of the
coupled minus the uncoupled (k, cos t) grid (so the discretization of the uncoupled part cancels), differentiated over
a frequency window 2 c_L dk (the resolution of the k grid).  rates="local" uses
instead the bare rates of FSK Eq. (32) at the same k weighted with |<l|psi_i>|^2 (the approximation behind FSK
Eq. (36)).

Transport (FSK Eq. (30), grad T along x):
    L^mn = int d^3k/(2pi)^3 sum_i W_i^m tau_i v_x^2 (-df/de) (hbar Omega_i)^n,
    sigma_xx = L^10 (1/(J s m)),  zeta_xx = L^11 / T (1/(K s m)),  kappa^(m)_xx = L^12 / T (W/(K m)),
spin current j = -sigma grad mu - zeta grad T (FSK Eq. (27); KSF Eq. (2) is zeta_xx).  Spin relaxation (FSK
Eqs. (43)-(45)): g_mu = int sum_i W_i (2 alpha Omega_i) (-df/de), lambda_n = sqrt(sigma_xx / g_mu), alpha = 1e-4 (FSK
Table I).

LSSE voltage.  FSK Sec. IV C (and KSF): the interface and the diffusion are disregarded, "the measured voltage is then
directly proportional to the bulk spin Seebeck coefficient": the bulk spin current 2 e zeta_xx |grad T| (charge units)
enters the Pt unchanged and is converted by the inverse spin Hall effect, sigma_SSE = E_ISHE / |grad T|
(lsse(model="bulk"), the default).  lsse(model="diffusive") puts the same bulk coefficients into the magnon diffusion
model of a film (experiments/spin_seebeck.lsse_1d, Cornelissen et al. PRB 94, 014412 (2016)) with lambda_n of FSK
Eq. (45).  For a film thinner than lambda_n (KSF: 4 um, lambda_n ~ 16 um) that signal is proportional to
zeta_xx / sigma_xx, in which the polaron lifetime cancels to leading order; see tutorial 62 for the consequences.

Mechanism (FSK Sec. IV A): at the touching field the TA (LA) branch is tangent to the magnon branch, k = c / 2D, so the
hybridized phase space is largest; the polaron scatters with the weighted magnetic and elastic disorder, so for
eta > 1 (phonons scattered less) the spin current is enhanced (peak), for eta < 1 suppressed (dip), for eta = 1 the
anomaly vanishes.  One-mode model (FSK Eq. (37)): L^nm ~ y_m(dH) with y_0, y_1 of one_mode_factors.
Touching field without the dipolar term: B = c^2 / (4 D gamma) (FSK Sec. III A); the dipolar term lowers it by up to
mu0 Ms / 2.
Not included: Bogoliubov squeezing, three-magnon and inelastic magnon-phonon scattering, interface (Kapitza)
resistances, the paramagnetic GGG substrate (KSF discuss its contribution to the background).
"""
from dataclasses import dataclass, replace
import math
from typing import Optional

import numpy as np
from scipy.constants import e as E_CHARGE, hbar as HBAR, k as K_B, mu_0 as MU0
from scipy.optimize import brentq

from .nonlocal_pt import MagnonChannel, PtContact
from .spin_seebeck import lsse_1d

__all__ = ["YIGPolarons", "touching_field", "field_sweep", "coefficients_many", "peak_field", "one_mode_factors",
           "mean_free_path"]

TWO_PI2 = 2 * math.pi ** 2


def _interp_many(xq, xp, fps):
    """Linear interpolation of several fp arrays on the same non-decreasing xp; zero outside [xp[0], xp[-1]]."""
    n = len(xp)
    i = np.clip(np.searchsorted(xp, xq), 1, n - 1)
    x0, x1 = xp[i - 1], xp[i]
    dx = x1 - x0
    t = np.where(dx > 0, (xq - x0) / np.where(dx > 0, dx, 1.0), 0.0)
    inside = (xq >= xp[0]) & (xq <= xp[-1])
    return [np.where(inside, fp[i - 1] + t * (fp[i] - fp[i - 1]), 0.0) for fp in fps]


@dataclass(frozen=True)
class YIGPolarons:
    """YIG parameters of FSK Table I (KSF Table I for D, c_T, c_L) and the scattering model of the module text."""
    D: float = 7.7e-6                 # m^2/s, exchange stiffness (hbar omega = hbar D k^2)
    gamma: float = 2 * math.pi * 28e9  # rad/(s T)
    mu0Ms: float = 0.2439             # T
    c_T: float = 3.9e3                # m/s
    c_L: float = 7.2e3                # m/s
    B_perp: float = 2 * math.pi * 1988e9   # rad/s (FSK Table I)
    a0: float = 12.376e-10            # m
    rho: float = 5.17e3               # kg/m^3
    alpha: float = 1e-4               # Gilbert damping (FSK Table I): only in g_mu, lambda_n (FSK Eqs. (43)-(45))
    eta: float = 100.0                # |v_mag / v_ph|^2
    v2_mag: float = 1e-5              # m^3/s^2, X = L^3 |v_mag|^2 / hbar^2 (FSK Sec. IV A)
    Gamma_0: Optional[float] = None   # legacy: TA disorder rate at k = c_T / 2D (1/s); if given, sets X
    rates: str = "golden"             # "golden": FSK Eq. (31); "local": Eq. (32) rates at the same k
    coupling: bool = True
    dipolar: bool = True
    n_mu: int = 24                    # Gauss-Legendre nodes in cos t on (0, 1)
    dk_fine: float = 2e5              # 1/m, uniform k step up to 1.2 x the largest crossing wave number
    n_coarse: int = 400               # k points of the thermal tail
    n_omega: int = 100000             # frequency mesh of the coupling-induced change of the densities of states
    k_min: float = 0.0                # 1/m: modes with smaller |k| are left out of the transport sums
    dos_window: float = 2.0           # change of the densities of states averaged over dos_window * c_L * dk_fine

    # -------------------------------------------------------------- parameters
    @property
    def Ms(self):
        return self.mu0Ms / MU0

    @property
    def k_T(self):
        return self.c_T / (2 * self.D)

    @property
    def X(self):
        """L^3 |v_mag|^2 / hbar^2 (m^3/s^2)."""
        if self.Gamma_0 is not None:      # magnon rate at k_T = eta Gamma_0 = X k_T / (2 pi D)
            return 2 * math.pi * self.D * self.eta * self.Gamma_0 / self.k_T
        return self.v2_mag

    # -------------------------------------------------------------- dispersions
    def magnon(self, k, mu, B):
        """omega_m and d omega_m / dk (rad/s, m/s) at |k| = k, cos t = mu."""
        s2 = (1 - mu ** 2) if self.dipolar else 0.0 * mu
        x = self.D * k ** 2 + self.gamma * B
        y = x + self.gamma * self.mu0Ms * s2
        w = np.sqrt(x * y)
        return w, self.D * k * (x + y) / w

    def _S(self, c):
        """S_lambda = (n B_perp)^2 gamma hbar^2 / (4 Ms rho c)  (FSK below Eq. (33)), rad^2 m / s^2."""
        n = 1 / self.a0 ** 3
        return (n * self.B_perp) ** 2 * self.gamma * HBAR ** 2 / (4 * self.Ms * self.rho * c)

    def couplings(self, k, mu):
        """g_T, g_L (rad/s): omega~/2 of FSK Eq. (33) with the angular factors of the bright TA and the LA mode."""
        if not self.coupling:
            z = 0.0 * k * mu
            return z, z
        c2t = 2 * mu ** 2 - 1
        sT2, sL2 = c2t ** 2 + mu ** 2, 4 * mu ** 2 * (1 - mu ** 2)
        return 0.5 * np.sqrt(self._S(self.c_T) * k * sT2), 0.5 * np.sqrt(self._S(self.c_L) * k * sL2)

    def _coupling_mu_derivatives(self, k, mu):
        if not self.coupling:
            z = 0.0 * k * mu
            return z, z
        c2t = 2 * mu ** 2 - 1
        sT2 = c2t ** 2 + mu ** 2
        gT = 0.5 * np.sqrt(self._S(self.c_T) * k * sT2)
        dgT = gT * (16 * mu ** 3 - 6 * mu) / (2 * sT2)
        dgL = 0.5 * np.sqrt(self._S(self.c_L) * k) * 2 * (1 - 2 * mu ** 2) / np.sqrt(1 - mu ** 2)
        return dgT, dgL

    @staticmethod
    def ta_fractions(mu):
        """TA1 and TA2 fractions f1, f2 of the bright TA combination at cos t = mu."""
        c2t2, ct2 = (2 * mu ** 2 - 1) ** 2, mu ** 2
        return c2t2 / (c2t2 + ct2), ct2 / (c2t2 + ct2)

    def spectrum(self, k, mu, B):
        """Polaron frequencies Omega (..., 3), radial velocities d Omega/dk (..., 3), d Omega / d cos t (..., 3) and
        weights |<m|i>|^2, |<T|i>|^2, |<L|i>|^2 (..., 3, 3: component, mode); T is the bright TA combination."""
        wm, vm = self.magnon(k, mu, B)
        gT, gL = self.couplings(k, mu)
        shape = np.broadcast(k, mu).shape
        H = np.zeros(shape + (3, 3))
        H[..., 0, 0], H[..., 1, 1], H[..., 2, 2] = wm, self.c_T * k, self.c_L * k
        H[..., 0, 1] = H[..., 1, 0] = gT
        H[..., 0, 2] = H[..., 2, 0] = gL
        dHk = np.zeros_like(H)
        dHk[..., 0, 0], dHk[..., 1, 1], dHk[..., 2, 2] = vm, self.c_T, self.c_L
        dHk[..., 0, 1] = dHk[..., 1, 0] = gT / (2 * k)
        dHk[..., 0, 2] = dHk[..., 2, 0] = gL / (2 * k)
        dHm = np.zeros_like(H)
        if self.dipolar:
            x = self.D * k ** 2 + self.gamma * B
            dHm[..., 0, 0] = -x * self.gamma * self.mu0Ms * mu / wm
        dgT, dgL = self._coupling_mu_derivatives(k, mu)
        dHm[..., 0, 1] = dHm[..., 1, 0] = dgT
        dHm[..., 0, 2] = dHm[..., 2, 0] = dgL
        Om, U = np.linalg.eigh(H)
        vk = np.einsum("...ji,...jk,...ki->...i", U, dHk, U)
        vmu = np.einsum("...ji,...jk,...ki->...i", U, dHm, U)
        return Om, vk, vmu, U ** 2

    def modes(self, k, mu, B):
        """Polaron frequencies Omega (..., 3), radial velocities v (..., 3) and weights (..., 3, 3: component, mode)."""
        Om, vk, _, P = self.spectrum(k, mu, B)
        return Om, vk, P

    # -------------------------------------------------------------- k grid
    def grids(self, T):
        """(k, w_k) trapezoid grid and (mu, w_mu) Gauss-Legendre nodes on (0, 1)."""
        k_fine = 1.2 * self.c_L / self.D                     # beyond 2 k_L = c_L / D, the last LA crossing
        k_th = math.sqrt(40 * K_B * T / (HBAR * self.D))
        kf = np.arange(self.dk_fine / 2, k_fine, self.dk_fine)
        kf = kf[kf >= self.k_min]
        k = kf if k_th <= k_fine else np.r_[kf, np.linspace(k_fine, k_th, self.n_coarse + 1)[1:]]
        wk = np.gradient(k)
        x, w = np.polynomial.legendre.leggauss(self.n_mu)
        return k, wk, 0.5 * (x + 1), 0.5 * w

    # -------------------------------------------------------------- densities of states and lifetimes
    def _omega_cut(self):
        """Above this frequency the coupling changes no density of states (all crossings lie below c_L^2 / D)."""
        return 1.5 * self.c_L ** 2 / self.D

    def magnon_dos(self, w, B, mu, wmu):
        """Uncoupled magnon density of states rho_m(w) = int d^3k/(2pi)^3 delta(w - omega_m) (s/m^3) with the
        cos t quadrature (mu, wmu) on (0, 1); D k^2 = -gamma B - a/2 + sqrt(a^2/4 + w^2), a = gamma mu0 Ms sin^2 t."""
        w = np.asarray(w, float)[..., None]
        a = self.gamma * self.mu0Ms * (1 - mu ** 2) if self.dipolar else 0.0 * mu
        Dk2 = -self.gamma * B - a / 2 + np.sqrt(a ** 2 / 4 + w ** 2)
        ok = Dk2 > 0
        Dk2 = np.where(ok, Dk2, 1.0)
        k = np.sqrt(Dk2 / self.D)
        x = Dk2 + self.gamma * B
        dens = np.where(ok, k ** 2 * np.maximum(w, 1e-300) / (self.D * k * (2 * x + a)), 0.0)  # k^2 / v_m
        return dens @ wmu / TWO_PI2

    def projected_dos(self, w, B, grid):
        """rho_l(w) for l = magnon, TA1, TA2, LA (array (4, *w.shape), s/m^3): the exact uncoupled densities plus
        the change caused by the coupling on the grid = (k, mu, wmu, Om, vk, P) of spectrum()."""
        k, mu, wmu, Om, vk, P = grid
        w = np.asarray(w, float)
        rho = np.zeros((4,) + w.shape)
        rho[0] = self.magnon_dos(w, B, mu, wmu)
        rho[1] = rho[2] = w ** 2 / (TWO_PI2 * self.c_T ** 3)
        rho[3] = w ** 2 / (TWO_PI2 * self.c_L ** 3)
        if not self.coupling:
            return rho
        Om0, vk0, _, P0 = replace(self, coupling=False).spectrum(k[:, None], mu[None, :], B)
        f1, f2 = self.ta_fractions(mu)
        # integrated projected densities N_l(w) = int d^3k/(2pi)^3 sum_j |<l|j>|^2 Theta(w - Omega_j) of the coupled
        # minus the uncoupled grid (linear Omega within each k cell, so N_l is a sum of ramps and never spikes),
        # differentiated over a window h wider than the frequency span c_L dk of one k cell
        cut = self._omega_cut()
        qs = np.linspace(0.0, cut, self.n_omega)
        dN = np.zeros((4, qs.size))
        dk = np.diff(k)
        for O, PP, sgn in ((Om, P, 1.0), (Om0, P0, -1.0)):
            for jm in range(len(mu)):
                cw = sgn * wmu[jm] / TWO_PI2
                for j in range(3):
                    xp = np.maximum.accumulate(O[:, jm, j])
                    cum = []
                    for comp in range(3):
                        f = PP[:, jm, comp, j] * k ** 2
                        cum.append(np.interp(qs, xp, np.r_[0.0, np.cumsum(0.5 * (f[1:] + f[:-1]) * dk)]))
                    dN[0] += cw * cum[0]
                    dN[1] += cw * f1[jm] * cum[1]
                    dN[2] += cw * f2[jm] * cum[1]
                    dN[3] += cw * cum[2]
        h = max(self.dos_window * self.c_L * self.dk_fine, 2 * qs[1])
        drho = np.array([(np.interp(qs + h / 2, qs, n) - np.interp(qs - h / 2, qs, n)) / h for n in dN])
        q = w.ravel()
        flat = rho.reshape(4, -1)
        for l in range(4):
            flat[l] += np.interp(q, qs, drho[l], right=0.0)
        return np.maximum(flat, 0.0).reshape(rho.shape)

    def scattering_rates(self, Om, P, mu, k, rho=None):
        """1/tau of the polarons (same shape as Om): FSK Eq. (31) with the projected densities rho
        (projected_dos at Om), or rates="local" (FSK Eq. (32) at the same k)."""
        X, Xp = self.X, self.X / self.eta
        Pm, Pb, PL = P[..., 0, :], P[..., 1, :], P[..., 2, :]
        if self.rates == "local":
            k = k[..., None]
            return Pm * X * k / (2 * math.pi * self.D) + (Pb / self.c_T + PL / self.c_L) * Xp * k ** 2 / math.pi
        f1, f2 = self.ta_fractions(mu)
        f1, f2 = f1[..., None], f2[..., None]
        G = 2 * math.pi * (X * Pm * rho[0] + Xp * (Pb * (f1 * rho[1] + f2 * rho[2]) + PL * rho[3]))
        return np.maximum(G, 1e-300)

    def relaxation_times(self, B, T, k, mu=0.0):
        """Omega (rad/s), tau (s) and W of the three polaron modes along the line |k| = k, cos t = mu, plus the
        uncoupled magnon and TA times (golden rule at their energies, FSK Fig. 3)."""
        kg, wk, mug, wmu = self.grids(T)
        Om, vk, _, P = self.spectrum(kg[:, None], mug[None, :], B)
        grid = (kg, mug, wmu, Om, vk, P)
        k = np.asarray(k, float)
        mu_arr = np.full_like(k, mu)
        Oml, vl, _, Pl = self.spectrum(k, mu_arr, B)
        rho = self.projected_dos(Oml, B, grid) if self.rates == "golden" else None
        tau = 1 / self.scattering_rates(Oml, Pl, mu_arr, k, rho)
        wm, _ = self.magnon(k, mu_arr, B)
        m0 = replace(self, coupling=False)
        tau_m = 1 / (2 * math.pi * self.X * m0.magnon_dos(wm, B, mug, wmu))
        tau_T = 1 / (2 * math.pi * self.X / self.eta * (self.c_T * k) ** 2 / (TWO_PI2 * self.c_T ** 3))
        return dict(k=k, Omega=Oml, tau=tau, W=Pl[..., 0, :], P=Pl, tau_magnon=tau_m, tau_TA=tau_T)

    # -------------------------------------------------------------- transport
    def coefficients(self, B, T):
        """dict: sigma_N = sigma_xx (1/(J s m)), zeta_N = zeta_xx (1/(K s m)), kappa_m (W/(K m)), R = g_mu
        (1/(J s m^3)), lambda_m = lambda_n (m), sigma_m = 2 e^2 sigma_N (S/m), L = 2 e T zeta_N (A/m)."""
        k, wk, mu, wmu = self.grids(T)
        K, MU = k[:, None], mu[None, :]
        Om, vk, vmu, P = self.spectrum(K, MU, B)
        W = P[..., 0, :]
        rho = self.projected_dos(Om, B, (k, mu, wmu, Om, vk, P)) if self.rates == "golden" else None
        G = self.scattering_rates(Om, P, MU, K, rho)
        x = HBAR * Om / (K_B * T)
        mdf = np.exp(-x) / (-np.expm1(-x)) ** 2 / (K_B * T)              # -df/de, 1/J
        vx2 = 0.5 * (1 - MU ** 2)[..., None] * (vk - MU[..., None] * vmu / K[..., None]) ** 2
        meas = ((wk * k ** 2)[:, None] * wmu[None, :] / TWO_PI2)[..., None]
        base = meas * W * vx2 * mdf / G
        E = HBAR * Om
        sigma_N = float(np.sum(base))
        zeta_N = float(np.sum(base * E)) / T
        kappa_m = float(np.sum(base * E ** 2)) / T
        R = float(np.sum(meas * W * mdf * 2 * self.alpha * Om))
        lam = math.sqrt(sigma_N / R)
        return dict(sigma_N=sigma_N, zeta_N=zeta_N, kappa_m=kappa_m, R=R, lambda_m=lam,
                    sigma_m=2 * E_CHARGE ** 2 * sigma_N, L=2 * E_CHARGE * T * zeta_N)

    def lsse(self, B, T, film_thickness=4e-6, pt=None, coefficients=None, model="bulk"):
        """sigma_SSE = E_ISHE / |grad T| (V/K) of YIG under Pt (KSF: 5 nm Pt on a 4 um film).
        model="bulk" (FSK Sec. IV C, KSF): the bulk spin current 2 e zeta_xx |grad T| enters the Pt unchanged
        (film_thickness drops out).  model="diffusive": spin_seebeck.lsse_1d with sigma_m, L and lambda_n."""
        c = coefficients if coefficients is not None else self.coefficients(B, T)
        pt = pt if pt is not None else PtContact(thickness=5e-9)
        if model == "bulk":
            return pt.detection_field(c["L"] / T)
        if model != "diffusive":
            raise ValueError(f"model must be 'bulk' or 'diffusive', not {model!r}")
        ch = MagnonChannel(sigma_m=c["sigma_m"], lambda_m=c["lambda_m"], L=c["L"], T=T)
        return lsse_1d(film_thickness, ch, pt)["sigma_sse"]


def mean_free_path(model: YIGPolarons):
    """Magnon mean free path of FSK Eq. (32) without dipolar term: v tau = 2 D k * 2 pi D / (X k) = 4 pi D^2 / X (m),
    the same for every k."""
    return 4 * math.pi * model.D ** 2 / model.X


def one_mode_factors(eta, x):
    """FSK Eq. (37): y_0 and y_1 of the touching mode, x = (detuning) / omega~ (FSK: k~ delta H).
    y_m = sum_{i=1,2} W_i^m / ((1 - W_i) + eta W_i) with W_{1,2} = (1 +- x / sqrt(1 + x^2)) / 2."""
    x2 = np.asarray(x, float) ** 2
    den = 1 + eta * (2 + 4 * x2 + eta)
    return 4 * (1 + x2) * (1 + eta) / den, 2 * (1 + 2 * x2 + eta) / den


def touching_field(model: YIGPolarons, c, mu=0.0):
    """Field (T) at which omega = c k is tangent to the magnon branch at cos t = mu: the smallest B with
    omega_m(k) >= c k for every k.  Without the dipolar term (or at mu = 1) it is c^2 / (4 D gamma)."""
    k = np.geomspace(1e-3, 50.0, 40001) * c / (2 * model.D)

    def gap(B):
        return float(np.min(model.magnon(k, mu, B)[0] - c * k))
    B0 = c ** 2 / (4 * model.D * model.gamma)
    return brentq(gap, 0.5 * B0, 1.5 * B0, xtol=1e-10)


def coefficients_many(jobs, workers=None):
    """[model.coefficients(B, T) for (model, B, T) in jobs] on qinetic.parallel.pmap (QKT_WORKERS / Slurm
    allocation; same numbers as the serial loop)."""
    from .. import parallel
    jobs = list(jobs)
    return parallel.pmap(lambda j: j[0].coefficients(j[1], j[2]), jobs, workers=workers)


def field_sweep(model: YIGPolarons, fields, T, lsse=False, workers=None, **kw):
    """zeta_xx, sigma_N, kappa_m, lambda_m (and sigma_SSE when lsse; kw go to YIGPolarons.lsse) versus field, with
    and without the coupling (suffix _0)."""
    fields = [float(B) for B in fields]
    out = {"B": np.asarray(fields, float)}
    pair = (model, replace(model, coupling=False))
    allrows = coefficients_many([(m, B, T) for m in pair for B in fields], workers)
    for n, (tag, m) in enumerate((("", pair[0]), ("_0", pair[1]))):
        rows = allrows[n * len(fields):(n + 1) * len(fields)]
        for key in ("zeta_N", "sigma_N", "kappa_m", "lambda_m"):
            out[key + tag] = np.array([r[key] for r in rows])
        if lsse:
            out["sigma_sse" + tag] = np.array([m.lsse(B, T, coefficients=c, **kw) for B, c in zip(fields, rows)])
    return out


def peak_field(B, y, window, sign=1):
    """Field of the extremum (sign = +1 maximum, -1 minimum) of y(B) inside window = (B_lo, B_hi), refined by a
    parabola through the extreme point and its neighbours."""
    B, y = np.asarray(B, float), sign * np.asarray(y, float)
    sel = np.where((B >= window[0]) & (B <= window[1]))[0]
    i = sel[np.argmax(y[sel])]
    if 0 < i < len(B) - 1:
        x0, x1, x2 = B[i - 1:i + 2]
        y0, y1, y2 = y[i - 1:i + 2]
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        b = (x2 ** 2 * (y0 - y1) + x1 ** 2 * (y2 - y0) + x0 ** 2 * (y1 - y2)) / den
        if a < 0:
            return float(-b / (2 * a))
    return float(B[i])
