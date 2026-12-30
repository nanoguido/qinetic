"""
Steady-state thermal Hall bar (phonons or any heat carrier): a heater at one end drives the heat current Q along x
through a bar of width w and thickness t; two longitudinal thermometers at distance l measure Delta T_x, two
transverse ones across the width measure Delta T_y.  This is the set-up of the phonon thermal Hall measurements
(C. Strohm, G. L. J. A. Rikken and P. Wyder, PRL 95, 155901 (2005); X. Li, B. Fauque, Z. Zhu and
K. Behnia, PRL 124, 105901 (2020); G. Grissonnanche et al., Nature 571, 376 (2019)).

SI units: W, K, m; kappa in W/(m K).

CONVENTION  j = -kappa grad T, kappa = [[kxx, kxy], [-kxy, kyy]] (Onsager: kyx = -kxy in a field).  In a long bar
(l, w >> t, contacts far from the ends) j_y = 0 gives
    d_y T = (kxy / kyy) d_x T,     j_x = -(kxx + kxy^2 / kyy) d_x T,
so with the heat current Q = j_x w t flowing towards +x,
    Delta T_x = T(x) - T(x + l) = Q l / (w t (kxx + kxy^2/kyy)),
    Delta T_y = T(+w/2) - T(-w/2) = -(kxy / kyy) (w / l) Delta T_x,
and the experimental inversion (the formula of Li et al. and Grissonnanche et al., kxx = kyy):
    kxy / kxx = -(l / w) Delta T_y / Delta T_x,   kxx = Q l / (w t Delta T_x (1 + (kxy/kxx)^2))
(the first-order form kxx = Q l / (w t Delta T_x) is the one quoted in the papers).
The thermal Hall angle is kxy / kxx.  The antisymmetrization in the field, Delta T_y(B) - Delta T_y(-B), removes the
misalignment of the transverse contacts (offset_m below).

ENGINE COEFFICIENTS  kappa_from_engine: the linear heat response of a QKTGrid (engines.responses.linear, statistical
drive: kxy the transport Hall coefficient, of order tau^0; kxx = tau drude_xx), per cell -> per area (/ cell area),
code units -> W/K (k_B E_u / hbar) and sheet -> bulk (/ layer spacing), as experiments.lockin_2omega.
"""
import math
from dataclasses import dataclass

import numpy as np

from ..units import KB, HBAR, MEV

__all__ = ["HallBar", "bar_temperatures", "invert", "kappa_from_engine"]


@dataclass
class HallBar:
    """Bar geometry (m): contact spacing l, width w, thickness t; offset_m: misalignment of the transverse contacts
    along x (it adds a longitudinal pick-up, even in the field)."""
    l: float = 2e-3
    w: float = 1e-3
    t: float = 0.5e-3
    offset_m: float = 0.0


def bar_temperatures(Q, kappa, bar):
    """Delta T_x and Delta T_y (K) for the heat current Q (W) and the tensor kappa (2x2, W/m/K)."""
    k = np.asarray(kappa, float)
    kxx, kxy, kyy = k[0, 0], k[0, 1], k[1, 1]
    dTdx = -Q / (bar.w * bar.t * (kxx + kxy ** 2 / kyy))
    dTx = -dTdx * bar.l
    dTy = (kxy / kyy) * dTdx * bar.w + dTdx * bar.offset_m
    return dict(dTx=dTx, dTy=dTy, grad_x=dTdx, hall_angle=kxy / kxx)


def invert(Q, dTx, dTy_plus, dTy_minus, bar):
    """kxx and kxy (W/m/K) from the measured differences at +B and -B (antisymmetrized transverse signal)."""
    dTy = 0.5 * (dTy_plus - dTy_minus)
    angle = -(bar.l / bar.w) * dTy / dTx                      # kxy / kyy
    kxx = Q * bar.l / (bar.w * bar.t * dTx) / (1 + angle ** 2)  # kxx = kyy: j_x = -kxx (1 + angle^2) d_x T
    return dict(kxx=kxx, kxy=angle * kxx, dTy_odd=dTy)


def kappa_from_engine(g, T, tau, energy_meV, layer_spacing_A, kappa_background=0.0):
    """Bulk kappa tensor (W/m/K) of the carriers of the QKTGrid g at code temperature T with the relaxation time tau
    (code units), plus an isotropic background (other phonon branches, W/m/K).  Returns (kappa, parts)."""
    from ..engines import responses as R
    r = R.linear(g, T, "heat", tau=tau)
    to_si = KB * energy_meV * MEV / HBAR / g.cell_area / (layer_spacing_A * 1e-10)
    kxx, kyy = r["drude_tau"][0, 0] * to_si, r["drude_tau"][1, 1] * to_si
    kxy = r["hall"] * to_si
    K = np.array([[kxx, kxy], [-kxy, kyy]]) + kappa_background * np.eye(2)
    return K, dict(kxx_carriers=kxx, kxy=kxy, to_si=to_si)
