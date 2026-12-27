"""
Spin pumping from a precessing magnet into a normal metal and its detection by the inverse spin Hall effect (ISHE).

1. Pumped spin current (Tserkovnyak, Brataas and Bauer, PRL 88, 117601 (2002), Eq. 2; TBB below).  A magnetization
   direction m(t) at the interface with a normal metal pumps the spin-current density (angular momentum per area and
   time, J/m^2, flowing into the metal)
        j_s = (hbar / 4 pi) [g_r m x dm/dt - g_i dm/dt],
   g_r, g_i: real and imaginary parts of the spin-mixing conductance per unit area (m^-2; e.g. Py|Pt 2.1e19,
   Mosendz et al., PRL 104, 046601 (2010)).  Its dc part along the precession axis z is
        j_s^dc = (hbar g_r / 4 pi) <m x dm/dt>_z = (hbar omega g_r / 4 pi) sin^2 theta   (circular cone theta)
                                                 = (hbar omega g_r / 4 pi) m_x m_y          (ellipse, semi-axes m_x, m_y).
   In magnon language (pumping_from_mode): a coherent magnon mode with n magnons per spin S gives
   <m x dm/dt>_z = -(2 omega / S) n sum over sublattices of the Bogoliubov weights: for a ferromagnet (u^2 - v^2 = 1)
   exactly -2 omega n / S, independent of the ellipticity (the magnon number fixes the transverse area of the cone).
2. Gilbert damping enhancement (TBB; Mosendz et al. Eq. 5):  Delta alpha = g mu_B g_r / (4 pi M_s d_F)
   (gilbert_enhancement; mixing_conductance_from_linewidth inverts it from the FMR half widths, Delta H = alpha w/gamma).
3. Antiferromagnets (Cheng, Xiao, Niu and Brataas, PRL 113, 057601 (2014)): with the Neel vector n = (m_A - m_B)/2 and
   m = (m_A + m_B)/2 at a compensated interface,
        j_s = (hbar / 4 pi) [g_r (n x dn/dt + m x dm/dt) - g_i dm/dt],
   and n x n' + m x m' = (m_A x m_A' + m_B x m_B')/2: each sublattice pumps as a ferromagnet.  For the uniform mode of an
   easy-axis antiferromagnet both sublattices precess in the same sense with cone amplitudes u, v (Bogoliubov), so per
   magnon the pump is (u^2 + v^2) = (w_E + w_A)/w_0 times that of a ferromagnet with the same magnons per spin
   (afm_pumping_enhancement): large, since the Neel cone is wide for a small net magnetization.  The two modes (spin
   -1 and +1) pump opposite spin; a field splits them (w_0 +- gamma B).
4. ISHE detection (Saitoh, Ueda, Miyajima and Tatara, APL 88, 182509 (2006); Mosendz et al. Eq. 10): in charge units
   J = (2e/hbar) j_s (A/m^2), an open-circuit strip of thickness t_N, conductivity sigma_N, spin diffusion length
   lambda, spin Hall angle theta carries the field E = theta <J> / sigma_N with <J> = J (lambda / t_N) tanh(t_N / 2 lambda)
   (nonlocal_pt.PtContact.detection_field) and V = E L sin(alpha) (field at angle alpha to the strip):
        V = theta g_r e L lambda omega sin^2(theta_c) sin(alpha) tanh(t_N / 2 lambda) / (2 pi sigma_N t_N).
5. Driven ferromagnetic resonance of an in-plane magnetized film (driven_film_precession): the linearized
   Landau-Lifshitz-Gilbert equation with the Kittel ellipse gives, at resonance, |m_x| = h / (alpha (2H + 4 pi M)),
   |m_y| = gamma (H + 4 pi M) |m_x| / omega, hence (Ando et al., J. Appl. Phys. 109, 103913 (2011))
        j_s = g_r gamma^2 h^2 hbar [4 pi M gamma + sqrt((4 pi M gamma)^2 + 4 omega^2)] / (8 pi alpha^2 [(4 pi M gamma)^2
              + 4 omega^2])                                                                    (ando_spin_current).
Units: SI except where Gaussian fields (Oe, G) are named; gamma in rad/(s Oe) for the Gaussian functions.
"""
import math

import numpy as np

from ..units import HBAR, MU_B, E_CHARGE

__all__ = ["pumped_current", "gilbert_enhancement", "mixing_conductance_from_linewidth", "ishe_voltage",
           "mosendz_voltage", "driven_film_precession", "ando_spin_current", "precession_from_mode",
           "pumping_from_mode", "afm_pumping_enhancement", "keffer_kittel", "kittel_field", "GAMMA_E"]

GAMMA_E = 2.0 * MU_B / HBAR * 1e-4                       # g = 2: gamma = g mu_B / hbar in rad/(s Oe)


# ========================================================================================== pumping, damping
def pumped_current(omega, g_r, mx=None, my=None, cone=None):
    """dc pumped spin-current density (J/m^2) along the precession axis: (hbar omega g_r / 4 pi) m_x m_y for an ellipse
    of semi-axes m_x, m_y, or (hbar omega g_r / 4 pi) sin^2(cone) for a circular cone (omega in rad/s)."""
    if cone is not None:
        return HBAR * omega * g_r / (4 * math.pi) * math.sin(cone) ** 2
    return HBAR * omega * g_r / (4 * math.pi) * mx * my


def gilbert_enhancement(g_r, Ms, d, g=2.0):
    """Delta alpha = g mu_B g_r / (4 pi M_s d)  (g_r in m^-2, M_s in A/m, d in m)."""
    return g * MU_B * g_r / (4 * math.pi * Ms * d)


def mixing_conductance_from_linewidth(dH_with, dH_without, f, Ms, d):
    """g_r from the increase of the FMR half width (Oe) at frequency f (Hz) (Mosendz et al. Eq. 5, SI form):
    Delta alpha = gamma Delta(Delta H) / omega with gamma = g mu_B / hbar, so g_r = 4 pi M_s d Delta(Delta H) / (hbar
    omega) (g cancels); Delta H in Oe is converted to tesla (1 Oe = 1e-4 T)."""
    return 4 * math.pi * Ms * d * (dH_with - dH_without) * 1e-4 / (HBAR * 2 * math.pi * f)


def ishe_voltage(j_s, pt, sin_alpha=1.0):
    """ISHE voltage (V) of the strip `pt` (nonlocal_pt.PtContact: theta, sigma_e, lambda_s, thickness, length) into
    which the spin current j_s (J/m^2) flows: J = (2e/hbar) j_s, V = pt.detection_field(J) * length * sin(alpha)."""
    return pt.detection_field(2 * E_CHARGE / HBAR * j_s) * pt.length * sin_alpha


def mosendz_voltage(theta_SH, g_r, L, lam, omega, sigma_N, t_N, cone, sin_alpha=1.0):
    """Mosendz et al. (2010), Eq. 10 (magnitude):
    V = theta g_r e L lambda omega sin^2(cone) sin(alpha) tanh(t_N / 2 lambda) / (2 pi sigma_N t_N)."""
    return (theta_SH * g_r * E_CHARGE * L * lam * omega * math.sin(cone) ** 2 * sin_alpha
            * math.tanh(t_N / (2 * lam)) / (2 * math.pi * sigma_N * t_N))


# ========================================================================================== driven FMR
def driven_film_precession(omega, H, fourpiM, h, alpha, gamma=GAMMA_E):
    """Linearized LLG of a film magnetized in plane along z (normal x) by H (Oe), with 4 pi M (G), driven by the
    in-plane rf field h (Oe, along y) at omega (rad/s):
        dm_x/dt = -gamma (H m_y - h) - alpha dm_y/dt,   dm_y/dt = gamma (H + 4 pi M) m_x + alpha dm_x/dt.
    Returns dict(mx, my (complex amplitudes of m e^{-i omega t}), cross = <m x dm/dt>_z = omega Im(mx^* my))."""
    w = omega
    A = np.array([[-1j * w, gamma * H - 1j * w * alpha],
                  [-(gamma * (H + fourpiM) - 1j * w * alpha), -1j * w]], complex)
    mx, my = np.linalg.solve(A, np.array([gamma * h, 0.0], complex))
    return dict(mx=mx, my=my, cross=float(w * np.imag(np.conj(mx) * my)))


def ando_spin_current(omega, fourpiM, h, alpha, g_r, gamma=GAMMA_E):
    """j_s at resonance with the Kittel ellipse (Ando et al. 2011):
    g_r gamma^2 h^2 hbar [4 pi M gamma + sqrt((4 pi M gamma)^2 + 4 omega^2)] / (8 pi alpha^2 [(4 pi M gamma)^2 + 4 omega^2])."""
    a = fourpiM * gamma
    return g_r * gamma ** 2 * h ** 2 * HBAR * (a + math.sqrt(a * a + 4 * omega ** 2)) / (
        8 * math.pi * alpha ** 2 * (a * a + 4 * omega ** 2))


def kittel_field(omega, fourpiM, gamma=GAMMA_E):
    """Resonance field H_r (Oe) of the in-plane film: (omega/gamma)^2 = H (H + 4 pi M)."""
    x = omega / gamma
    return 0.5 * (-fourpiM + math.sqrt(fourpiM ** 2 + 4 * x * x))


# ========================================================================================== from LSWT modes
def _mode(model, k, band):
    """(omega, psi, norm sign) of the band-th positive physical mode at k (eigenvector of K = eta H, normalized to
    |psi^dag eta psi| = 1)."""
    H = model.H(np.asarray(k, float)[None])[0]
    eta = np.asarray(model.species.metric, float)
    w, v = np.linalg.eig(eta @ H)
    w = w.real
    if model.bdg:
        idx = np.nonzero(w > 1e-12)[0]
        idx = idx[np.argsort(w[idx])]
    else:
        idx = np.argsort(np.abs(w))
    j = idx[band]
    psi = v[:, j]
    nrm = np.real(np.conj(psi) @ eta @ psi)
    return abs(w[j]), psi / np.sqrt(abs(nrm)), np.sign(nrm)


def precession_from_mode(model, n, band=0, k=(0.0, 0.0), axis=(0.0, 0.0, 1.0), S=None):
    """Classical precession of every site when the mode `band` at k holds n magnons per magnetic cell (coherent
    state, amplitude sqrt(n)).  Returns dict(omega (model energy = angular frequency, hbar = 1), Z (n_sites, 3)
    complex: delta m_i(t) = Re(Z_i e^{-i omega t}), cross (n_sites,): <m_i x dm_i/dt> . axis).

    BdG spin models (noncollinear.build_model): a_i = sqrt(n)(u_i e^{-iwt} + v_i^* e^{iwt}), delta m_i =
    (1/sqrt S)(n^1_i a_i + n^2_i a_i^*), so Z_i = 2 sqrt(n/S)(n^1_i u_i + n^2_i v_i) and <dm x dm'> = -(w/2) Im(Z x Z^*).
    Collinear reduced basis (spins along +-z): every site rotates in the sense of the mode, <m_i x m_i'>_z =
    -sgn(norm) (2 w n / S) |psi_i|^2 (spin -1 modes: negative; spin +1 modes: positive); give S for these."""
    w, psi, sg = _mode(model, k, band)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    if model.bdg:
        from ..models.spins import noncollinear as NC
        S = model.classical["S"]
        ns = model.dim // 2
        u, v = psi[:ns], psi[ns:]
        nv = np.array([NC.spherical(d) for d in model.directions])
        Z = 2 * np.sqrt(n / S) * (nv[:, 0, :] * u[:, None] + nv[:, 1, :] * v[:, None])
        cross = -(w / 2) * np.imag(np.cross(Z, np.conj(Z))) @ ax
        return dict(omega=w, Z=Z, cross=cross)
    if S is None:
        raise ValueError("precession_from_mode: give the spin length S for a collinear (reduced-basis) model")
    cross = -sg * 2 * w * n / S * np.abs(psi) ** 2
    return dict(omega=w, Z=None, cross=cross)


def pumping_from_mode(model, n, g_r, energy_J, sites=None, band=0, k=(0.0, 0.0), axis=(0.0, 0.0, 1.0), S=None):
    """dc spin-current density (J/m^2) pumped into a normal metal touching the sites `sites` (default all) of the
    magnetic cell, when the mode holds n magnons per cell: (hbar g_r / 4 pi) <m x dm/dt> . axis averaged over the
    interface sites (each sublattice pumps as a ferromagnet; Cheng et al. 2014 for antiferromagnets).
    energy_J: the model's energy unit in joules (angular frequencies omega = E / hbar)."""
    p = precession_from_mode(model, n, band, k, axis, S)
    sel = np.arange(len(p["cross"])) if sites is None else np.asarray(sites)
    rate = np.mean(p["cross"][sel]) * energy_J / HBAR                       # rad/s
    return HBAR * g_r / (4 * math.pi) * rate


def afm_pumping_enhancement(wE, wA):
    """Pumped spin per magnon of the uniform mode of an easy-axis antiferromagnet relative to a ferromagnet:
    u^2 + v^2 = (w_E + w_A) / w_0,  w_0 = sqrt(w_A (2 w_E + w_A))  (w_E = z J S, w_A = anisotropy energy)."""
    return (wE + wA) / math.sqrt(wA * (2 * wE + wA))


def keffer_kittel(HE, HA, B=0.0, gamma=1.0):
    """Antiferromagnetic resonance of a uniaxial antiferromagnet (Keffer and Kittel, Phys. Rev. 85, 329 (1952)):
    w = gamma [sqrt(H_A (2 H_E + H_A)) +- B], returned as (lower, upper)."""
    w0 = gamma * math.sqrt(HA * (2 * HE + HA))
    return w0 - gamma * B, w0 + gamma * B
