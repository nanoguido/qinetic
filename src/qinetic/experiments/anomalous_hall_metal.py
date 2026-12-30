"""
Anomalous Hall measurement of a ferromagnetic metal film: a current I along x through a film of thickness t; the Hall
voltage V_xy = rho_xy I / t has an ordinary part R_0 B and, above saturation, the anomalous part rho_AH.

From the conductivity to the measured resistivity (tensor inversion, sigma_yy = sigma_xx):
    rho_xy = -sigma_xy / (sigma_xx^2 + sigma_xy^2)   ~  -sigma_xy rho_xx^2   (|sigma_xy| << sigma_xx),
the relation used to extract the intrinsic anomalous Hall conductivity from rho_xy and rho_xx
(N. Nagaosa, J. Sinova, S. Onoda, A. H. MacDonald and N. P. Ong, RMP 82, 1539 (2010), Sec. I).  The intrinsic
sigma_xy comes from engines.wannier_berry.anomalous_hall (Wannier90 sign, S/cm); rho_xx (the longitudinal
resistivity of the film) is a device parameter.

Units: sigma in S/cm (the convention of wannier_berry and of the literature), rho in Ohm m (also micro-Ohm cm),
B in T, V in volts.
"""
import numpy as np

__all__ = ["rho_from_sigma", "hall_loop", "hall_angle"]

UOHM_CM = 1e-8              # Ohm m per micro-Ohm cm


def rho_from_sigma(sigma_xy_S_cm, rho_xx_uohm_cm):
    """rho_xy (Ohm m) from the Hall conductivity (S/cm) and the longitudinal resistivity (micro-Ohm cm): exact 2x2
    inversion, and the leading form -sigma_xy rho_xx^2.  Returns dict(rho_xy, rho_xy_leading, rho_xy_uohm_cm)."""
    sxy = np.asarray(sigma_xy_S_cm, float) * 100.0                     # S/m
    rxx = np.asarray(rho_xx_uohm_cm, float) * UOHM_CM
    sxx = 1.0 / rxx
    exact = -sxy / (sxx ** 2 + sxy ** 2)
    return dict(rho_xy=exact, rho_xy_leading=-sxy * rxx ** 2, rho_xy_uohm_cm=exact / UOHM_CM)


def hall_angle(sigma_xy_S_cm, rho_xx_uohm_cm):
    """Anomalous Hall angle sigma_xy / sigma_xx."""
    return np.asarray(sigma_xy_S_cm) * 100.0 * np.asarray(rho_xx_uohm_cm) * UOHM_CM


def hall_loop(B, I, thickness, rho_AH, R0=0.0, B_sat=1.0):
    """Hall voltage (V) of a field sweep B (T) for a film magnetized out of plane with a linear (demagnetization-
    limited) approach to saturation at B_sat: rho_xy = R0 B + rho_AH clip(B / B_sat, -1, 1).  I in A, thickness in m,
    rho in Ohm m, R0 in Ohm m / T."""
    B = np.asarray(B, float)
    rho = R0 * B + rho_AH * np.clip(B / B_sat, -1.0, 1.0)
    return rho * I / thickness
