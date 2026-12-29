"""
Phonon-limited transport parameters of the conduction band of monolayer MoS2 (K. Kaasbjerg, K. S. Thygesen and
K. W. Jacobsen, PRB 85, 115317 (2012), Table I) and the total momentum rate of their Sec. V, in natural units
(hbar = k_B = 1, energies in eV, lengths in Angstrom), with the unit converters used for it.
Intervalley phonon energies are not tabulated in the paper; the values below are read from its Fig. 3 (K point:
TA 23 meV, LA 29 meV, TO 48 meV, LO 46 meV).
"""
import numpy as np

from ..engines import electron_phonon as EP

HBAR, QE = 1.054571817e-34, 1.602176634e-19
HBAR_EVS = HBAR / QE                         # eV s
KB_EV = 8.617333262e-5                       # eV / K
MU_CM2 = QE / HBAR * 1e-20 * 1e4             # mobility tau/m in A^2 (hbar = 1) -> cm^2 / V s

__all__ = ["MOS2", "nat_mass", "nat_density", "nat_velocity", "mos2_rate", "mos2_mobility", "HBAR_EVS", "KB_EV",
           "MU_CM2"]


def nat_mass(m_rel):
    """electron-mass ratio -> eV^-1 A^-2 (hbar^2 / 2 m_e = 3.80998 eV A^2)."""
    return m_rel / (2 * 3.80998212)


def nat_density(rho_si):
    """kg/m^2 -> eV^-1 A^-4."""
    return rho_si * QE / HBAR ** 2 * 1e-40


def nat_velocity(v_si):
    """m/s -> eV A."""
    return HBAR * v_si / QE * 1e10


MOS2 = dict(m=0.48, a=3.14, rho=3.1e-6, cTA=4.2e3, cLA=6.7e3, XiTA=1.6, XiLA=2.8, gFr=0.098, sigma=4.41,
            first=[(5.9, 0.023), (3.9, 0.029), (4.0, 0.048), (1.9, 0.048)],      # (D1 eV, hbar omega eV)
            zeroth=[(2.6, 0.046), (4.1, 0.050)],                               # (D0 eV/A, hbar omega eV)
            wLO=0.048)


def mos2_rate(T_K, parts=("ac", "odp0", "odp1", "fr")):
    """(rate(E), mass, T): total momentum rate (eV) of the MoS2 conduction band at T_K (kelvin), energies E (eV) from
    the band bottom; parts: acoustic DP (Eq. 25), zeroth-order (Eq. 31) and first-order (Eq. 32) optical DP,
    Frohlich (A|g|^2 = A_c g_Fr^2 erfc^2(q sigma / 2))."""
    from scipy.special import erfc
    p = MOS2
    m, rho, T = nat_mass(p["m"]), nat_density(p["rho"]), KB_EV * T_K
    Ac = np.sqrt(3) / 2 * p["a"] ** 2

    def g2fr(q):
        return Ac * p["gFr"] ** 2 * erfc(0.5 * q * p["sigma"]) ** 2

    def rate(E):
        E = np.asarray(E, float)
        r = np.zeros_like(E)
        if "ac" in parts:
            for Xi, c in ((p["XiTA"], p["cTA"]), (p["XiLA"], p["cLA"])):
                r = r + EP.acoustic_deformation_rate_2d(m, Xi, rho, nat_velocity(c), T)
        if "odp0" in parts:
            for D0, w in p["zeroth"]:
                r = r + EP.optical_deformation_rate_2d(E, w, D0, rho, m, T)
        if "odp1" in parts:
            for D1, w in p["first"]:
                r = r + EP.optical_deformation_rate_first_order_2d(E, w, D1, rho, m, T)
        if "fr" in parts:
            r = r + EP.polar_optical_momentum_rate_2d(E, p["wLO"], g2fr, m, T, n_phi=801)
        return r
    return rate, m, T


def mos2_mobility(T_K, n_cm2=1e11, parts=("ac", "odp0", "odp1", "fr")):
    """RTA mobility (cm^2/Vs) at density n (cm^-2), spin x valley degeneracy 4 (Eqs. (18)-(20))."""
    rate, m, T = mos2_rate(T_K, parts)
    mu = EP.chemical_potential_2d(n_cm2 * 1e-16, m, T, degeneracy=4)
    return EP.rta_mobility_2d(T, m, rate, mu=mu, n_E=3000, top=40.0) * MU_CM2
