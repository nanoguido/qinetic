"""
Nonlinear Hall effect measured with a lock-in: a Hall bar (channel length L between the longitudinal probes, width
W) of a time-reversal-symmetric metal is driven by I(t) = I0 cos(omega t); the transverse voltage has a 2 omega
component quadratic in I0 (Q. Ma et al., Nature 565, 337 (2019); K. Kang, T. Li, E. Sohn, J. Shan and K. F. Mak,
Nat. Mater. 18, 324 (2019)).

SECOND-ORDER CURRENT (I. Sodemann and L. Fu, PRL 115, 216806 (2015); omega tau << 1): j_c = tau chi_{c;ab} E_a E_b,
for a carrier of charge q chi_{y;xx} = q^3 D_x / hbar^2 with the Berry curvature dipole D (per area; a length in
2D).  For E_x(t) = E0 cos(omega t),  E0^2 cos^2 = (E0^2/2)(1 + cos 2 omega t), so the 2 omega current amplitude is
tau chi E0^2 / 2.  Open transverse circuit (sigma_xy = 0 by time reversal):
    E_y(2 omega) = -tau chi_{y;xx} E0^2 / (2 sigma_yy),    sigma_yy = tau drude_yy,
the relaxation time cancels:  E_y(2 omega) / E0^2 = -chi_{y;xx} / (2 drude_yy) = r.  With a parabolic band
(sigma = n q^2 tau / m) this is r = -q D m / (2 hbar^2 n), the relation used by Ma et al. and Kang et al. to read D
from V_2omega / V_omega^2.
Laboratory signal (amplitudes; a lock-in reading rms values gives 1/sqrt(2) of each):
    V_omega = E0 L,  E0 = I0 / (sigma_sheet W)   ->   V_2omega = r W E0^2 = r (W / L^2) V_omega^2.

ENGINE.  coefficients_from_engine takes chi (engines.responses.second_order, drive 'electric', the tau^1 part) and
drude (responses.linear, drive 'electric') of a QKTGrid, both per cell in code units (charge in units of e, energy unit
E_u, length unit a): r_code has the units of (e a / E_u), so r (m/V) = r_code * a / (E_u / e).
"""
import numpy as np

from ..units import MEV, E_CHARGE

__all__ = ["coefficients_from_engine", "hall_bar_signal", "r_parabolic", "dipole_from_ratio"]


def coefficients_from_engine(g, T, energy_meV, length_A, component=(1, 0, 0)):
    """r = E_y(2 omega) / E_x(omega)^2 (m/V) of the model g at code temperature T (tau-independent), and the code
    values chi (tau^1 second-order charge coefficient, per cell) and drude (sigma / tau, per cell).
    component (c, a, b) = (y, x, x) by default; the drude element is (c, c)."""
    from ..engines import responses as R
    c, a, b = component
    chi = R.second_order(g, T, "charge", "electric")[1]
    lin = R.linear(g, T, "charge", "electric", tau=1.0)
    drude = lin["drude_tau"][c, c]
    r_code = -chi[c, a, b] / (2.0 * drude)
    E_u_volt = energy_meV * MEV / E_CHARGE
    return dict(r=r_code * length_A * 1e-10 / E_u_volt, r_code=r_code, chi=chi, drude=drude,
                dipole_per_area=chi[c, a, b] / g.cell_area)


def hall_bar_signal(r, I0, sigma_sheet, L, W):
    """V_omega and V_2omega (amplitudes, V) for the current amplitude I0 (A, array), the sheet conductance
    sigma_sheet (S) and the bar dimensions L, W (m)."""
    I0 = np.asarray(I0, float)
    E0 = I0 / (sigma_sheet * W)
    return dict(I0=I0, E0=E0, V1=E0 * L, V2=r * W * E0 ** 2)


def r_parabolic(D, n, m_eff, q=-1.0):
    """r = -q e D m / (2 hbar^2 n) (m/V) for a parabolic band: D (m, 2D dipole), n (m^-2), m_eff (kg), q in units of e."""
    from ..units import HBAR
    return -q * E_CHARGE * D * m_eff / (2 * HBAR ** 2 * n)


def dipole_from_ratio(V2, V1, L, W, n, m_eff, q=-1.0):
    """Experimental inversion (Ma et al., Kang et al.): D = -2 hbar^2 n r / (q e m), r = V2 L^2 / (W V1^2)."""
    from ..units import HBAR
    r = V2 * L ** 2 / (W * V1 ** 2)
    return -2 * HBAR ** 2 * n * r / (q * E_CHARGE * m_eff)
