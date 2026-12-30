"""
Harmonic Hall measurement of spin-orbit torques (U. H. Pi et al., APL 97, 162507 (2010); K. Garello et al.,
Nat. Nanotechnol. 8, 587 (2013); M. Hayashi, J. Kim, M. Yamanouchi and H. Ohno, PRB 89, 144425 (2014)):
a perpendicularly magnetized film (anisotropy field H_K, m_z = s = +-1) in a Hall cross carries I(t) = I0 sin(omega t)
along x.  The current-induced effective fields tilt m in phase with I, so the Hall resistance oscillates and the
Hall voltage acquires a 2 omega part.  An in-plane field swept along x (longitudinal) or y (transverse) separates the
damping-like and field-like fields.

MACROSPIN (fields in tesla, mu_0 H): equilibrium of m in
    B_eff = B_ext + B_K m_z z + i(t) [B_D (y x m) + B_F y],      i(t) = I(t) / I0,
(the damping-like field B_D (sigma x m), sigma = y the spin polarization of a current along x, is along x with sign s
for m = s z: the longitudinal field Delta_L = s B_D; the field-like field is the transverse Delta_T = B_F), solved
quasi-statically at every phase of I (omega far below the FMR frequency).  Hall voltage
    V(t) = I(t) [R_A m_z + R_P m_x m_y]           (anomalous and planar Hall; xi = R_P / R_A),
harmonics:  V_omega = coefficient of sin(omega t),  V_2omega = coefficient of cos(2 omega t).

ANALYSIS (small-angle expansion, |B| << B_K; Hayashi et al. 2014, Eqs. 6-7, with their xi_H = R_P / (2 R_A) since
R_P m_x m_y = (R_P / 2) sin^2(theta) sin(2 phi)):
    b_x = (dV_2omega / dB_x) / (d^2 V_omega / dB_x^2),   b_y likewise for the transverse sweep,
    Delta_L = -2 (b_x + s xi b_y) / (1 - xi^2),   Delta_T = -2 (b_y + s xi b_x) / (1 - xi^2).
(Derivation: m_x = (B_x + i Delta_L)/B_K, m_y = (B_y + i Delta_T)/B_K, m_z = s(1 - (m_x^2 + m_y^2)/2); the cos(2 omega t)
part of V is -(I0 B_x / 2 B_K^2)(R_P Delta_T - s R_A Delta_L) and d^2 V_omega / dB_x^2 = -s I0 R_A / B_K^2.)

FIELDS FROM THE ENGINE.  engines.torques gives the torque per area of a 2D model (code units: energy E_u per a^2 per
unit field E_u/(e a)), split by torques.torque_components into T = tau_FL m x e + tau_DL m x (e x m), e = z x E/|E|.
Per SI electric field the torque is tau_code e / a (J m^-2 per V/m).  A torque density T on a film of magnetization
M_s and thickness t_F acts as the field B with T = -M_s t_F m x B (precession dm/dt = -gamma m x B, gamma > 0), so
    B_F = -tau_FL e / (a M_s t_F) per V/m (along y),   B_D = -tau_DL e / (a M_s t_F) per V/m (in the form B_D (y x m)),
and per current density j = E / rho_stack.  The spin Hall form B_D = (hbar / 2e) theta_DL j / (M_s t_F) is given by
fields_from_spin_hall.
"""
import math

import numpy as np

from ..units import E_CHARGE, HBAR

__all__ = ["Device", "equilibrium", "harmonics", "sweep", "analyse", "fields_from_torque", "fields_from_spin_hall"]


class Device:
    """B_K (T), R_A, R_P (Ohm), I0 (A), B_D, B_F (T at the current amplitude I0), s = +-1 (m_z)."""

    def __init__(self, B_K=1.0, R_A=1.0, R_P=0.0, I0=1e-3, B_D=1e-3, B_F=1e-3, s=1):
        self.B_K, self.R_A, self.R_P, self.I0, self.B_D, self.B_F, self.s = B_K, R_A, R_P, I0, B_D, B_F, s


def equilibrium(dev, B_ext, i, m0=None, tol=1e-13, iters=20000):
    """Static m (unit vector) for the external field B_ext (3,) and the current fraction i, by damped relaxation of
    m towards the effective field (the damping-like field is evaluated at the current m)."""
    y = np.array([0.0, 1.0, 0.0])
    m = np.array([0.0, 0.0, float(dev.s)]) if m0 is None else np.array(m0, float)
    for _ in range(iters):
        B = np.asarray(B_ext, float) + dev.B_K * m[2] * np.array([0, 0, 1.0]) \
            + i * (dev.B_D * np.cross(y, m) + dev.B_F * y)
        Bp = B - (B @ m) * m
        if np.linalg.norm(Bp) < tol * dev.B_K:
            break
        m = m + 0.2 * Bp / dev.B_K
        m /= np.linalg.norm(m)
    return m


def harmonics(dev, B_ext, n=32):
    """V_omega (sin coefficient) and V_2omega (cos 2 omega t coefficient) in volts over one period (n phases)."""
    ph = 2 * math.pi * (np.arange(n) + 0.5) / n
    V = np.empty(n); m = None
    for j, p in enumerate(ph):
        i = math.sin(p)
        m = equilibrium(dev, B_ext, i, m)
        V[j] = dev.I0 * i * (dev.R_A * m[2] + dev.R_P * m[0] * m[1])
    return 2 * np.mean(V * np.sin(ph)), 2 * np.mean(V * np.cos(2 * ph))


def sweep(dev, fields, axis=0, n=32):
    """In-plane field sweep along x (axis 0) or y (axis 1): arrays B, V1, V2."""
    B = np.asarray(fields, float)
    out = np.array([harmonics(dev, np.eye(3)[axis] * b, n) for b in B])
    return dict(B=B, V1=out[:, 0], V2=out[:, 1])


def _ratio(sw):
    """(dV2/dB) / (d^2V1/dB^2) from quadratic / linear fits of a sweep."""
    s2 = np.polyfit(sw["B"], sw["V2"], 1)[0]
    c1 = 2 * np.polyfit(sw["B"], sw["V1"], 2)[0]
    return s2 / c1


def analyse(sw_x, sw_y, xi, s):
    """Delta_L and Delta_T (T) from the longitudinal and transverse sweeps (formula above)."""
    bx, by = _ratio(sw_x), _ratio(sw_y)
    d = 1 - xi ** 2
    return dict(b_x=bx, b_y=by, Delta_L=-2 * (bx + s * xi * by) / d, Delta_T=-2 * (by + s * xi * bx) / d,
                Delta_L_no_phe=-2 * bx, Delta_T_no_phe=-2 * by)


def fields_from_torque(tau_FL, tau_DL, length_A, Ms, t_F):
    """Effective fields per electric field (T per V/m) from the engine torque coefficients (code units, per unit
    code field; torques.torque_components): returns dict(B_F, B_D)."""
    f = -E_CHARGE / (length_A * 1e-10 * Ms * t_F)
    return dict(B_F=tau_FL * f, B_D=tau_DL * f)


def fields_from_spin_hall(theta, j, Ms, t_F):
    """B = (hbar / 2e) theta j / (M_s t_F) (T): j in A/m^2, Ms in A/m, t_F in m."""
    return HBAR / (2 * E_CHARGE) * theta * j / (Ms * t_F)
