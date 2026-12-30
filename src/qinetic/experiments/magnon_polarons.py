"""
Magnon polarons in the longitudinal spin Seebeck effect (LSSE) of YIG: the anomalies of the LSSE voltage at the
magnetic fields where the magnon dispersion touches the transverse (TA) and longitudinal (LA) acoustic phonon branches
(T. Kikkawa, K. Shen, B. Flebus, R. A. Duine, K. Uchida, Z. Qiu, G. E. W. Bauer and E. Saitoh, PRL 117, 207203
(2016), KSF below: peaks at mu0 H_TA ~ 2.6 T and mu0 H_LA ~ 9.3 T; theory: B. Flebus, K. Shen, T. Kikkawa, K. Uchida,
Z. Qiu, E. Saitoh, R. A. Duine and G. E. W. Bauer, PRB 95, 144420 (2017), FSK below).

Model (bulk, three dimensions, SI units; the 3D counterpart of the 2D lattice hybrid of models/magnetoelastic.py,
tutorial 08).  Wave vector k = k (sin t cos p, sin t sin p, cos t), magnetization and field along z.
  magnons  omega_m = sqrt((D k^2 + gamma B)(D k^2 + gamma B + gamma mu0 Ms sin^2 t))          (KSF Eq. (1))
  phonons  omega_lambda = c_lambda k: two degenerate TA branches and one LA branch
  coupling Kittel's magnetoelastic energy B_perp (KSF; Kittel, Phys. Rev. 110, 836 (1958)).  The magnon couples to
           TA1 with the angular factor cos 2t, to TA2 with cos t and to LA with sin 2t (KSF, H_mec); the two TA
           branches are degenerate, so the magnon sees one bright TA combination, s_T^2 = cos^2 2t + cos^2 t, and
           s_L^2 = sin^2 2t.  The off-diagonal element of the hybrid Hamiltonian is g_lambda = omega~_lambda / 2 with
           (hbar omega~_lambda)^2 = (hbar n B_perp)^2 gamma hbar^2 k s_lambda^2 / (4 Ms rho c_lambda)
           (FSK Eq. (33): omega~_k^2 = S_perp k at t = pi/2; B_perp in rad/s as in FSK Table I, n = 1/a0^3).
  The hybrid modes are the eigenvectors of [[omega_m, g_T, g_L], [g_T, c_T k, 0], [g_L, 0, c_L k]] (rotating-wave,
  magnon number basis; the dark TA combination carries no spin and drops out of the spin transport).
  Spin weight of mode i: W_i = |<magnon|psi_i>|^2.  Radial group velocity from Hellmann-Feynman; the polar component
  (d omega_m / d t)/k, of order gamma mu0 Ms / k, is neglected.

Scattering (FSK Eqs. (31), (32), (36)): elastic disorder, s-wave potentials v_mag, v_ph.  The bare rates follow the
density of states, Gamma_mag(k) = eta Gamma_0 k / k_T and Gamma_lambda(k) = Gamma_0 (k / k_T)^2 c_T / c_lambda with
k_T = c_T / 2D (the TA touching wave number) and eta = |v_mag / v_ph|^2: at the touching point the magnon and TA
densities of states are equal and Gamma_mag / Gamma_TA = eta.  A polaron relaxes at the weight-averaged rate
Gamma_i = W_i Gamma_mag + sum_lambda |<lambda|psi_i>|^2 Gamma_lambda (FSK Eq. (36) at the touching point).
Spin non-conserving relaxation (FSK Eq. (44)): Gamma_nc = 2 alpha Omega_i on the magnon weight.

Transport (FSK Eq. (30); temperature gradient along x, perpendicular to M):
    sigma_N = int d^3k/(2pi)^3 sum_i W_i tau_i v_x^2 (-df/de),    zeta_N = ... (e / T)   (KSF Eq. (2): zeta_xx),
    R = int d^3k/(2pi)^3 sum_i W_i (-df/de) Gamma_nc,   lambda_m = sqrt(sigma_N / R),
with v_x^2 -> v_r^2 sin^2 t cos^2 p.  The LSSE voltage of a YIG film under Pt follows from these coefficients with
experiments/spin_seebeck.lsse_1d (sigma_m = 2 e^2 sigma_N, L = 2 e T zeta_N).

Mechanism (FSK Sec. IV): at the touching field the TA (LA) branch is tangent to the magnon branch, k_T = c_T / 2D, so
magnons and phonons share energy and group velocity over a wide range of k and the hybridized phase space is
largest.  The polaron borrows the lifetime of its phonon part: for eta > 1 (phonons scattered less, high acoustic
quality) the spin current is enhanced, a peak; for eta < 1 a dip; for eta = 1 the anomaly disappears (KSF Fig. 4).
Touching field without the dipolar term: B = c^2 / (4 D gamma) (FSK); the dipolar term lowers it by up to mu0 Ms / 2.
Not included: the dipolar group velocity, Bogoliubov squeezing of the magnon (B_k of KSF), three-magnon and
magnon-phonon inelastic scattering, the paramagnetic GGG substrate (KSF discuss its contribution to the background).
"""
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.constants import e as E_CHARGE, hbar as HBAR, k as K_B, mu_0 as MU0
from scipy.optimize import brentq

from .nonlocal_pt import MagnonChannel, PtContact
from .spin_seebeck import lsse_1d

__all__ = ["YIGPolarons", "touching_field", "field_sweep", "peak_field"]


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
    alpha: float = 1e-4               # Gilbert damping (spin non-conserving relaxation)
    eta: float = 100.0                # |v_mag / v_ph|^2
    Gamma_0: float = 1e6              # 1/s, TA phonon disorder rate at k_T (sets the overall scale only)
    coupling: bool = True
    dipolar: bool = True
    n_mu: int = 24                    # Gauss-Legendre nodes in cos t on (0, 1)
    dk_fine: float = 2e5              # 1/m, uniform k step up to 1.2 x the largest crossing wave number
    n_coarse: int = 400               # k points of the thermal tail

    # -------------------------------------------------------------- dispersions
    @property
    def Ms(self):
        return self.mu0Ms / MU0

    @property
    def k_T(self):
        return self.c_T / (2 * self.D)

    def magnon(self, k, mu, B):
        """omega_m and d omega_m / dk (rad/s, m/s) at |k| = k, cos t = mu."""
        s2 = (1 - mu ** 2) if self.dipolar else 0.0 * mu
        x = self.D * k ** 2 + self.gamma * B
        y = x + self.gamma * self.mu0Ms * s2
        w = np.sqrt(x * y)
        return w, self.D * k * (x + y) / w

    def couplings(self, k, mu):
        """g_T, g_L (rad/s): omega~/2 of FSK Eq. (33) with the angular factors of the bright TA and the LA mode."""
        if not self.coupling:
            z = 0.0 * k * mu
            return z, z
        n = 1 / self.a0 ** 3
        pref = (HBAR * n * self.B_perp) ** 2 * self.gamma * HBAR ** 2 / (4 * self.Ms * self.rho) / HBAR ** 2
        c2t = 2 * mu ** 2 - 1
        sT2, sL2 = c2t ** 2 + mu ** 2, 4 * mu ** 2 * (1 - mu ** 2)
        return 0.5 * np.sqrt(pref * k * sT2 / self.c_T), 0.5 * np.sqrt(pref * k * sL2 / self.c_L)

    def modes(self, k, mu, B):
        """Polaron frequencies Omega (..., 3), radial velocities v (..., 3) and weights |<m|i>|^2, |<T|i>|^2,
        |<L|i>|^2 (..., 3, 3: component, mode)."""
        wm, vm = self.magnon(k, mu, B)
        gT, gL = self.couplings(k, mu)
        H = np.zeros(np.broadcast(k, mu).shape + (3, 3))
        H[..., 0, 0], H[..., 1, 1], H[..., 2, 2] = wm, self.c_T * k, self.c_L * k
        H[..., 0, 1] = H[..., 1, 0] = gT
        H[..., 0, 2] = H[..., 2, 0] = gL
        dH = np.zeros_like(H)
        dH[..., 0, 0], dH[..., 1, 1], dH[..., 2, 2] = vm, self.c_T, self.c_L
        dH[..., 0, 1] = dH[..., 1, 0] = gT / (2 * k)
        dH[..., 0, 2] = dH[..., 2, 0] = gL / (2 * k)
        Om, U = np.linalg.eigh(H)
        v = np.einsum("...ji,...jk,...ki->...i", U, dH, U)
        return Om, v, U ** 2

    # -------------------------------------------------------------- k grid
    def grids(self, T):
        """(k, w_k) trapezoid grid and (mu, w_mu) Gauss-Legendre nodes on (0, 1)."""
        k_fine = 1.2 * self.c_L / self.D                     # beyond 2 k_L = c_L / D, the last LA crossing
        k_th = math.sqrt(40 * K_B * T / (HBAR * self.D))
        kf = np.arange(self.dk_fine / 2, k_fine, self.dk_fine)
        k = kf if k_th <= k_fine else np.r_[kf, np.linspace(k_fine, k_th, self.n_coarse + 1)[1:]]
        wk = np.gradient(k)
        x, w = np.polynomial.legendre.leggauss(self.n_mu)
        return k, wk, 0.5 * (x + 1), 0.5 * w

    # -------------------------------------------------------------- transport
    def coefficients(self, B, T):
        """dict: sigma_N (1/(J s m)), zeta_N (= zeta_xx of KSF, 1/(K s m)), R (1/(J s m^3)), lambda_m (m),
        sigma_m (S/m), L (A/m)."""
        k, wk, mu, wmu = self.grids(T)
        K, MU = k[:, None], mu[None, :]
        Om, v, P = self.modes(K, MU, B)
        W = P[..., 0, :]
        x = HBAR * Om / (K_B * T)
        mdf = np.exp(-x) / (-np.expm1(-x)) ** 2 / (K_B * T)              # -df/de, 1/J
        Gm = self.eta * self.Gamma_0 * K / self.k_T
        GT = self.Gamma_0 * (K / self.k_T) ** 2
        GL = GT * self.c_T / self.c_L
        rate = W * Gm[..., None] + P[..., 1, :] * GT[..., None] + P[..., 2, :] * GL[..., None]
        meas_v = (wk * k ** 2)[:, None] * wmu[None, :] * (1 - mu ** 2)[None, :] / (4 * math.pi ** 2)
        meas = (wk * k ** 2)[:, None] * wmu[None, :] / (2 * math.pi ** 2)
        base = W * v ** 2 / rate * mdf
        sigma_N = float(np.sum(meas_v[..., None] * base))
        zeta_N = float(np.sum(meas_v[..., None] * base * HBAR * Om / T))
        R = float(np.sum(meas[..., None] * W * mdf * 2 * self.alpha * Om))
        lam = math.sqrt(sigma_N / R)
        return dict(sigma_N=sigma_N, zeta_N=zeta_N, R=R, lambda_m=lam, sigma_m=2 * E_CHARGE ** 2 * sigma_N,
                    L=2 * E_CHARGE * T * zeta_N)

    def lsse(self, B, T, film_thickness=4e-6, pt=None, coefficients=None):
        """sigma_SSE (V/K) of a YIG film (KSF: 4 um) under Pt (KSF: 5 nm), spin_seebeck.lsse_1d."""
        c = coefficients if coefficients is not None else self.coefficients(B, T)
        pt = pt if pt is not None else PtContact(thickness=5e-9)
        ch = MagnonChannel(sigma_m=c["sigma_m"], lambda_m=c["lambda_m"], L=c["L"], T=T)
        return lsse_1d(film_thickness, ch, pt)["sigma_sse"]


def touching_field(model: YIGPolarons, c, mu=0.0):
    """Field (T) at which omega = c k is tangent to the magnon branch at cos t = mu: the smallest B with
    omega_m(k) >= c k for every k.  Without the dipolar term (or at mu = 1) it is c^2 / (4 D gamma)."""
    k = np.geomspace(1e-3, 50.0, 40001) * c / (2 * model.D)

    def gap(B):
        return float(np.min(model.magnon(k, mu, B)[0] - c * k))
    B0 = c ** 2 / (4 * model.D * model.gamma)
    return brentq(gap, 0.5 * B0, 1.5 * B0, xtol=1e-10)


def field_sweep(model: YIGPolarons, fields, T, lsse=False, **kw):
    """zeta_xx, sigma_N, lambda_m (and sigma_SSE when lsse) versus field, with and without the coupling."""
    out = {"B": np.asarray(fields, float)}
    for tag, m in (("", model), ("_0", replace(model, coupling=False))):
        rows = [m.coefficients(B, T) for B in fields]
        for key in ("zeta_N", "sigma_N", "lambda_m"):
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
