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
6. Spin rectification (Juretschke, J. Appl. Phys. 31, 1401 (1960); Mecking, Gui and Hu, PRB 76, 224430 (2007);
   review: Harder, Gui and Hu, Phys. Rep. 661, 1 (2016)).  A strip whose resistance depends on the in-plane angle phi
   of M (anisotropic magnetoresistance R = R_0 + Delta R cos^2 phi, phi from the strip axis) carries an rf current
   I(t) = Re(I e^{-i w t}); the precession rotates M in plane by delta phi(t) = Re(m_y e^{-i w t}) and the product
   rectifies:  V_dc = <I(t) delta R(t)> = -(Delta R / 2) sin 2phi Re(I^* m_y)          (amr_rectification).
   driven_film_response gives m_y for an in-plane (h_ip, transverse to M) and an out-of-plane (h_op) rf field.
   Field sweeps are written as V(H) = V_S L(H) + V_A D(H) + offset, with the symmetric Lorentzian
   L = Delta H^2 / ((H - H_r)^2 + Delta H^2) and the antisymmetric D = Delta H (H - H_r) / ((H - H_r)^2 + Delta H^2)
   (fit_lineshape: linear least squares at given H_r, Delta H, so V_S and V_A are linear in V and a sum of channels
   decomposes channel by channel).  Angular separation for a strip in the slot of a coplanar waveguide (out-of-plane
   rf field, Keller et al., Nano Lett. 25, 13462 (2025), Eq. 1):
        V_S(phi) = V_pump sin phi + V_AMR^ST-FMR cos phi sin 2phi + V_AMR^NL sin 2phi     (angular_decomposition):
   pumping (out-of-plane drive, polarization along M, ISHE field along the strip ~ sin phi); AMR with the current the
   waveguide induces in the strip (drive independent of phi, sin 2phi); AMR of spin-torque FMR (the strip's own rf
   current: Oersted field and damping-like torque ~ cos phi, times sin 2phi).
Units: SI except where Gaussian fields (Oe, G) are named; gamma in rad/(s Oe) for the Gaussian functions.
"""
import math

import numpy as np

from ..units import HBAR, MU_B, E_CHARGE

__all__ = ["pumped_current", "gilbert_enhancement", "mixing_conductance_from_linewidth", "ishe_voltage",
           "mosendz_voltage", "driven_film_precession", "ando_spin_current", "precession_from_mode",
           "pumping_from_mode", "afm_pumping_enhancement", "keffer_kittel", "kittel_field", "GAMMA_E",
           "driven_film_response", "lorentzian", "dispersive", "fit_lineshape", "amr_rectification",
           "angular_decomposition", "ANGULAR_BASIS"]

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


def driven_film_response(omega, H, fourpiM, h_ip=0.0, h_op=0.0, alpha=0.01, gamma=GAMMA_E):
    """driven_film_precession with both rf field components: h_ip in plane transverse to M (y), h_op out of plane
    (film normal x), complex amplitudes (Oe):
        dm_x/dt = -gamma (H m_y - h_ip) - alpha dm_y/dt,   dm_y/dt = gamma ((H + 4 pi M) m_x - h_op) + alpha dm_x/dt.
    H may be an array (field sweep).  Returns dict(mx, my, cross = <m x dm/dt>_z = omega Im(mx^* my))."""
    w = omega
    Hs = np.atleast_1d(np.asarray(H, float))
    mx = np.empty(len(Hs), complex); my = np.empty(len(Hs), complex)
    for i, Hv in enumerate(Hs):
        A = np.array([[-1j * w, gamma * Hv - 1j * w * alpha],
                      [-(gamma * (Hv + fourpiM) - 1j * w * alpha), -1j * w]], complex)
        mx[i], my[i] = np.linalg.solve(A, np.array([gamma * h_ip, -gamma * h_op], complex))
    cross = w * np.imag(np.conj(mx) * my)
    if np.ndim(H) == 0:
        return dict(mx=mx[0], my=my[0], cross=float(cross[0]))
    return dict(mx=mx, my=my, cross=cross)


def lorentzian(H, Hr, dH):
    """Symmetric Lorentzian dH^2 / ((H - Hr)^2 + dH^2) (1 at resonance)."""
    return dH ** 2 / ((np.asarray(H) - Hr) ** 2 + dH ** 2)


def dispersive(H, Hr, dH):
    """Antisymmetric Lorentzian dH (H - Hr) / ((H - Hr)^2 + dH^2) (extrema +-1/2 at H = Hr +- dH)."""
    x = np.asarray(H) - Hr
    return dH * x / (x ** 2 + dH ** 2)


def fit_lineshape(H, V, Hr, dH, background=True):
    """V(H) = V_S L + V_A D (+ c0 + c1 (H - Hr)) by linear least squares at given Hr, dH: returns (V_S, V_A)."""
    H = np.asarray(H, float)
    cols = [lorentzian(H, Hr, dH), dispersive(H, Hr, dH)]
    if background:
        cols += [np.ones_like(H), H - Hr]
    c = np.linalg.lstsq(np.array(cols).T, np.asarray(V, float), rcond=None)[0]
    return float(c[0]), float(c[1])


def amr_rectification(I_rf, dR, phi, my):
    """dc voltage of the AMR rectification: -(Delta R / 2) sin 2phi Re(I^* m_y) (I_rf complex amplitude in A,
    Delta R in Ohm, m_y the complex in-plane precession amplitude = delta phi)."""
    return -0.5 * dR * np.sin(2 * phi) * np.real(np.conj(I_rf) * np.asarray(my))


ANGULAR_BASIS = {"pump": lambda p: np.sin(p), "amr_st_fmr": lambda p: np.cos(p) * np.sin(2 * p),
                 "amr_nl": lambda p: np.sin(2 * p)}


def angular_decomposition(phi, VS):
    """Keller et al. (2025) Eq. 1: V_S(phi) = V_pump sin phi + V_AMR^ST-FMR cos phi sin 2phi + V_AMR^NL sin 2phi,
    least squares over the measured angles; returns dict(pump, amr_st_fmr, amr_nl, residual (rms))."""
    phi = np.asarray(phi, float)
    M = np.array([f(phi) for f in ANGULAR_BASIS.values()]).T
    c, *_ = np.linalg.lstsq(M, np.asarray(VS, float), rcond=None)
    out = dict(zip(ANGULAR_BASIS, map(float, c)))
    out["residual"] = float(np.sqrt(np.mean((M @ c - VS) ** 2)))
    return out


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
