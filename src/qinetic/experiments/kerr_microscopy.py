"""
Scanning Kerr microscopy of current-induced edge accumulation: spin (spin Hall effect: Y. K. Kato, R. C. Myers,
A. C. Gossard and D. D. Awschalom, Science 306, 1910 (2004), n-GaAs) or orbital angular momentum (orbital Hall effect:
Y.-G. Choi et al., Nature 619, 52 (2023), Ti).  A focused probe beam (Gaussian intensity, FWHM w_probe) is scanned
across a bar of width W carrying the current density j along x; the polar Kerr rotation measures the z component of
the accumulated angular momentum under the spot.

ACCUMULATION (engines.accumulation; Zhang, PRL 85, 393 (2000)): the Hall current j_src = sigma_H E of the angular
momentum (units of hbar/2 for spin, hbar for orbital: say which) relaxes with the diffusion length lambda in a bar with
open edges,
    mu(y) = (j_src lambda / sigma) sinh(y / lambda) / cosh(W / 2 lambda),      density  s(y) = chi mu(y),
with sigma = chi D the diffusion conductivity of the channel (accumulation.open_bar_profile) and lambda = sqrt(D tau_s).
In density form, j_src = theta j / e (a flux of angular-momentum quanta, m^-2 s^-1) and D (m^2/s):
    s(y) = (j_src lambda / D) sinh(y/lambda) / cosh(W/2lambda)    (quanta per m^3).

KERR SIGNAL  theta_K(y0) = C_MO int dy G(y - y0) int_0^{d} dz s(y, z) e^{-z/delta}   (rad),
with the magneto-optical coupling C_MO (rad per quantum per m^2 of the probed column) as an explicit DEVICE
PARAMETER (it depends on the photon energy, the band structure and, for the orbital case, on how L couples to light),
the optical penetration depth delta and the film thickness d.  The accumulation is uniform in z here (d << lambda
across the thickness), so the column density is s(y) d_eff, d_eff = delta (1 - e^{-d/delta}).
calibrate_C_MO turns a published (Kerr rotation, density) pair into C_MO, for set-ups where the paper gives both.
"""
import math

import numpy as np

from ..engines.accumulation import open_bar_profile

__all__ = ["edge_density", "kerr_scan", "surface_kerr", "d_eff", "calibrate_C_MO"]

E_CHARGE = 1.602176634e-19


def edge_density(y, W, j, theta, D, lam):
    """Accumulated density s(y) (quanta / m^3) for the charge current density j (A/m^2), Hall angle theta (quanta
    current = theta j / e), diffusion constant D (m^2/s) and diffusion length lam (m); y in m, |y| <= W/2."""
    src = theta * j / E_CHARGE
    return open_bar_profile(src, D, lam, W, y)


def d_eff(thickness, delta):
    """Probed depth delta (1 - exp(-d / delta)) (m)."""
    return delta * (1 - math.exp(-thickness / delta)) if math.isfinite(delta) else thickness


def kerr_scan(y0, W, j, theta, D, lam, C_MO, w_probe, thickness, delta=math.inf, n=4001):
    """Kerr rotation theta_K(y0) (rad) of a probe (Gaussian, FWHM w_probe, m) at the positions y0 (m).  The
    accumulation exists only inside the bar (|y| <= W/2).  Returns dict(y0, theta_K, y, s, column)."""
    y = np.linspace(-W / 2, W / 2, n)
    s = edge_density(y, W, j, theta, D, lam)
    col = s * d_eff(thickness, delta)
    sig = w_probe / (2 * math.sqrt(2 * math.log(2)))
    y0 = np.atleast_1d(np.asarray(y0, float))
    G = np.exp(-0.5 * ((y[None, :] - y0[:, None]) / sig) ** 2) / (math.sqrt(2 * math.pi) * sig)
    dy = y[1] - y[0]
    wts = np.full(n, dy); wts[[0, -1]] = dy / 2
    th = C_MO * (G * col[None, :]) @ wts
    return dict(y0=y0, theta_K=th, y=y, s=s, column=col)


def surface_kerr(thickness, j, theta, D, lam, C_MO, delta, n=2001):
    """Kerr rotation (rad) of the accumulation at the TOP surface of a film (both faces open; the Hall current flows
    along the normal z, as in Choi et al. 2023): s(z) = open-bar profile across the thickness, sampled by the light
    with weight exp(-(t - z)/delta) from the top face:  theta_K = C_MO int_0^t s(z) e^{-(t - z)/delta} dz.
    Returns dict(theta_K, z, s)."""
    z = np.linspace(-thickness / 2, thickness / 2, n)
    s = edge_density(z, thickness, j, theta, D, lam)
    w = np.exp(-(thickness / 2 - z) / delta) if math.isfinite(delta) else np.ones(n)
    dz = z[1] - z[0]
    f = s * w
    return dict(theta_K=C_MO * dz * (np.sum(f) - 0.5 * (f[0] + f[-1])), z=z + thickness / 2, s=s)


def calibrate_C_MO(theta_K, density, thickness, delta=math.inf):
    """C_MO (rad m^2) from a measured Kerr rotation (rad) and the density (quanta / m^3) quoted with it."""
    return theta_K / (density * d_eff(thickness, delta))
