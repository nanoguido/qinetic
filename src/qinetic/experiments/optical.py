"""
Optical spectroscopy of bound states: absorbance of a 2D semiconductor with excitons (Bethe-Salpeter, engines/
bethe_salpeter.IsotropicExcitons) and the two-magnon Raman spectrum of a square-lattice antiferromagnet
(SquareAFMRaman), as laboratory spectra with a linewidth and the thermal factors.

1. Absorbance of a free-standing 2D layer at normal incidence (thin-sheet limit, A << 1):
       A(omega) = Re sigma(omega) / (eps_0 c) = 4 pi alpha Re sigma / (e^2 / hbar),
       Re sigma(omega) / (e^2/hbar) = pi sum_lambda (|e . P_lambda|^2 / E_lambda) L_gamma(omega - E_lambda)
   (1/omega -> 1/E_lambda on each line: the same at resonance, integrable Lorentzian tails)
   (Kubo formula with the Tamm-Dancoff exciton states; Haug and Koch, Quantum Theory of the Optical and Electronic
   Properties of Semiconductors, 5th ed., Ch. 10), P_lambda = int d^2k/(2pi)^2 A_lambda(k) <c k| v |v k>, e the
   polarization vector of the absorbed photon (circular sigma^+-: e = (x +- i y)/sqrt2, so |e . P|^2 = |P_+-|^2 / 2 with
   P_+- = <c| v_x +- i v_y |v>, IsotropicExcitons.optical_amplitude).  Atomic units (hbar = e^2 = m_e = 1, energies
   in Hartree, velocities in units of alpha c); a_u() converts Delta (eV) and hbar v (eV A).
   Closed forms used as tests: without interaction a massive Dirac valley tau absorbs sigma^tau light as
       Re sigma / (e^2/hbar) = (1/16) (1 + tau Delta/omega)^2 Theta(omega - Delta)     (sigma^-tau: (1 - tau Delta/omega)^2)
   (graphene limit Delta = 0: pi alpha / 4 per valley and spin; circular dichroism of Yao, Xiao and Niu, PRB 77, 235406
   (2008)); with the Coulomb interaction the parabolic two-band model gives the 2D Elliott formula, lines
   |psi_n(0)|^2 = 1 / (pi a*^2 (n - 1/2)^3) at E_g - Ry*/(n - 1/2)^2 and the continuum (mu/2pi) S(omega) with the 2D
   Sommerfeld factor S = e^{pi/kappa} / cosh(pi/kappa), kappa = sqrt((omega - E_g)/Ry*) (Shinada and Sugano, J. Phys.
   Soc. Jpn. 21, 1936 (1966)), S = 2 at the edge.

2. Two-magnon Raman scattering (B1g, square-lattice Neel AFM, ladder; SquareAFMRaman).  The response -Im chi(omega)
   (omega in units of J) becomes, by the fluctuation-dissipation theorem, the Stokes (energy loss omega > 0) and
   anti-Stokes intensities
       I_S(omega) = [n_B(omega) + 1] (-Im chi(omega)),     I_AS(omega) = n_B(omega) (-Im chi(omega)),
   I_AS / I_S = e^{-omega/T} exactly; each convolved with a Lorentzian of full width fwhm (the instrument and the
   damping).  Lab units: Raman shift in cm^-1 (1 meV = 8.0655 cm^-1), J in meV.
"""
import numpy as np

from ..units import KB, MEV, HPLANCK, C_LIGHT

ALPHA = 7.2973525693e-3             # fine-structure constant (CODATA 2018)
HARTREE_EV = 27.211386245988
BOHR_A = 0.529177210903
CM_PER_MEV = MEV / (HPLANCK * C_LIGHT * 100.0)    # 8.0655 cm^-1 per meV

__all__ = ["ALPHA", "HARTREE_EV", "BOHR_A", "CM_PER_MEV", "a_u", "oscillator_lines", "absorbance",
           "dirac_free_conductance",
           "raman_spectrum", "lorentzian"]


def a_u(Delta_eV=None, hbar_v_eVA=None):
    """(Delta in Hartree, v in atomic units) from Delta (eV) and hbar v (eV Angstrom)."""
    D = None if Delta_eV is None else Delta_eV / HARTREE_EV
    v = None if hbar_v_eVA is None else hbar_v_eVA / (HARTREE_EV * BOHR_A)
    return D, v


def lorentzian(x, fwhm):
    g = 0.5 * fwhm
    return (g / np.pi) / (np.asarray(x, float) ** 2 + g * g)


def oscillator_lines(exc, pol, N=200, kscale=None, ms=(0, -2, 2)):
    """(E_lambda, |P_lambda|^2) of every exciton state (bound and discretized continuum) on the radial grid of N
    nodes and scale kscale (default 1/Bohr radius; use the band scale Delta/v when the interaction is weak), in the
    units of IsotropicExcitons.optical_amplitude (v for Dirac, psi(0) for parabolic)."""
    E_all, P_all = [], []
    for m in ms:
        E, a, k, w = exc.solve(m, N, kscale)
        P = exc.optical_amplitude(m, a, k, w, pol)
        E_all.append(E); P_all.append(np.abs(P) ** 2)
    return np.concatenate(E_all), np.concatenate(P_all)


def absorbance(exc, omega, pol, gamma, N=200, p_cv=1.0, kscale=None, ms=(0, -2, 2)):
    """(A(omega), Re sigma / (e^2/hbar)) of the exciton model exc (atomic units) for circular light pol = +1/-1,
    every line a Lorentzian of half width gamma (as IsotropicExcitons.absorption).  Massive Dirac: the amplitudes
    are in units of v (exc.v); parabolic: in units of the envelope psi(0), times p_cv."""
    om = np.asarray(omega, float)
    unit = exc.v if exc.kind == "dirac" else float(p_cv)
    E, P2 = oscillator_lines(exc, pol, N, kscale, ms)
    if np.any(E[P2 > 0] <= 0):
        raise ValueError("absorbance: exciton energies must be positive (measure them from the vacuum, Eg > binding)")
    # 1/omega -> 1/E_lambda on every line: equal at resonance, and the Lorentzian tails of the growing continuum
    # weight |P|^2 ~ E stay integrable (with 1/omega their sum diverges logarithmically with the grid cut-off)
    L = (gamma / np.pi) / ((om[:, None] - E) ** 2 + gamma ** 2)
    w_line = np.where(P2 > 0, P2 / np.where(E > 0, E, 1.0), 0.0)                  # |P|^2 / E_lambda
    sig = 0.5 * np.pi * np.sum(w_line * L, -1) * unit ** 2                     # |e . P|^2 = |P|^2 / 2
    return 4 * np.pi * ALPHA * sig, sig


def dirac_free_conductance(omega, Delta, pol=1, valley=1):
    """Re sigma / (e^2/hbar) of one massive Dirac valley without interaction (module docstring, 1)."""
    om = np.asarray(omega, float)
    s = pol * valley
    return np.where(om > Delta, (1 + s * Delta / np.maximum(om, 1e-300)) ** 2 / 16.0, 0.0)


def raman_spectrum(raman, shift, J_meV, T_K, fwhm=0.0, interacting=True, **kw):
    """Stokes and anti-Stokes two-magnon intensities on the positive Raman shifts `shift` (cm^-1, uniform grid):
    returns (I_S, I_AS), arbitrary units common to both.  raman: a SquareAFMRaman (energies in units of J)."""
    sh = np.asarray(shift, float)
    J_cm = J_meV * CM_PER_MEV
    w = sh / J_cm                                                          # units of J
    R = np.clip(raman.intensity(w * raman.J, interacting, **kw), 0, None)
    T_cm = T_K * KB / MEV * CM_PER_MEV
    with np.errstate(over="ignore", divide="ignore"):
        n = 1.0 / np.expm1(sh / T_cm) if T_K > 0 else np.zeros_like(sh)
    IS, IAS = (n + 1) * R, n * R
    if fwhm > 0 and len(sh) > 1:
        n_s = len(sh)
        h = sh[1] - sh[0]
        ker = lorentzian(np.arange(-n_s + 1, n_s) * h, fwhm) * h
        IS = np.convolve(IS, ker)[n_s - 1:2 * n_s - 1]
        IAS = np.convolve(IAS, ker)[n_s - 1:2 * n_s - 1]
    return IS, IAS
