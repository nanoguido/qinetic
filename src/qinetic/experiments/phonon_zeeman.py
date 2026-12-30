"""
Magneto-optics of chiral phonons: the magnetic moment of a circularly polarized optical phonon and the Zeeman
splitting of the right/left circular pair in a field B, as seen in THz/Raman magneto-spectroscopy.

PHONON MAGNETIC MOMENT (D. M. Juraschek and N. A. Spaldin, Phys. Rev. Materials 3, 064405 (2019)): ions of Born
effective charge Z_i e and mass M_i circling with the angular momentum l_i (units of hbar) carry the orbital moment
    mu_ph = sum_i (Z_i e hbar / (2 M_i)) l_i,     l_i = eps_i^dag S^z eps_i,  S^z = [[0, -i], [i, 0]]  (x, y),
with the mass-weighted polarization vector eps of the circular mode (sum_i l_i = +-1 for a fully circular mode).
Diatomic crystal, optical mode at Gamma: |eps_1|^2 = M_2 / (M_1 + M_2), Z_2 = -Z_1 = -Z, so
    mu_ph = (Z e hbar / 2) (1/M_1 - 1/M_2)                       (closed form, tests).
Zeeman splitting of the circular pair:  hbar Delta omega = 2 mu_ph B  (E_+- = hbar omega0 -+ mu_ph B).

THE SAME SPLITTING FROM THE EQUATIONS OF MOTION.  The Lorentz force Z_i e udot x B on ion i is the Raman (gauge) term
of models.phonons with h_i = Z_i e B / (2 M_i) (the ionic Larmor frequency): q'' + 2 A q' + D q = 0, A = h J per site
(tutorial 21).  zeeman_from_dynamics solves it at Gamma with the dynamical matrix of engines.phonon_scattering.Dynamics
and returns the exact splitting; to first order in B it equals 2 mu_ph B / hbar.

SI units: B in T, moments in J/T (also in Bohr magnetons, mu_B), frequencies in rad/s (also cm^-1).
"""
import math

import numpy as np

from ..units import E_CHARGE, HBAR, MU_B, C_LIGHT

AMU = 1.66053906660e-27
MU_N = 5.0507837461e-27            # nuclear magneton, J/T

__all__ = ["diatomic_moment", "circular_doublet", "phonon_moment", "zeeman_from_dynamics", "to_cm1"]


def to_cm1(omega):
    """Angular frequency (rad/s) -> wavenumber (cm^-1)."""
    return np.asarray(omega) / (2 * math.pi * C_LIGHT * 100.0)


def diatomic_moment(Z, M1_amu, M2_amu):
    """mu_ph (J/T) of the circular optical phonon of a diatomic ionic crystal (closed form above)."""
    return 0.5 * Z * E_CHARGE * HBAR * (1.0 / (M1_amu * AMU) - 1.0 / (M2_amu * AMU))


def circular_doublet(dyn, k=(0.0, 0.0), branch=-1, tol=1e-6):
    """The circular (+) combination of the in-plane degenerate doublet that contains mode `branch` (index in the
    ascending list of Dynamics.modes) at k.  Returns (omega, eps_plus (d,), l_site (n_sites,)), with
    l = eps^dag S^z eps > 0 for eps_plus (counter-clockwise motion)."""
    if dyn.directions[:2] != "xy":
        raise ValueError("circular_doublet: needs in-plane displacements ('xy' or 'xyz')")
    om, e, _ = dyn.modes(np.asarray(k, float))
    om, e = om[0], e[0]
    i = branch % len(om)
    idx = np.flatnonzero(np.abs(om - om[i]) < tol * max(1.0, om[i]))
    if len(idx) != 2:
        raise ValueError(f"circular_doublet: mode {i} is not doubly degenerate ({len(idx)} modes at {om[i]})")
    V = e[:, idx]
    nd, n = dyn.nd, dyn.n_sites
    Sz = np.zeros((dyn.d, dyn.d), complex)
    for s in range(n):
        Sz[s * nd:s * nd + 2, s * nd:s * nd + 2] = [[0, -1j], [1j, 0]]
    lam, U = np.linalg.eigh(V.conj().T @ Sz @ V)          # L^z inside the doublet: eigenvalues -l, +l
    eps = V @ U[:, -1]
    l_site = np.array([np.real(eps[s * nd:s * nd + 2].conj() @ np.array([[0, -1j], [1j, 0]]) @ eps[s * nd:s * nd + 2])
                       for s in range(n)])
    return float(om[i]), eps, l_site


def phonon_moment(l_site, born_charges, masses_amu):
    """mu_ph = sum_i Z_i e hbar l_i / (2 M_i) (J/T).  Returns dict(mu (J/T), mu_B (in Bohr magnetons), mu_N)."""
    Z = np.asarray(born_charges, float); M = np.asarray(masses_amu, float) * AMU
    mu = float(np.sum(Z * E_CHARGE * HBAR * np.asarray(l_site) / (2 * M)))
    return dict(mu=mu, mu_B=mu / MU_B, mu_N=mu / MU_N)


def zeeman_from_dynamics(dyn, born_charges, B, omega_unit, k=(0.0, 0.0)):
    """Exact mode frequencies at k in the field B (T) from q'' + 2 A q' + D q = 0 with A_i = h_i J,
    h_i = Z_i e B / (2 M_i) (masses of the model in amu; Dynamics frequencies in units of omega_unit rad/s).
    Returns the positive frequencies (rad/s, ascending)."""
    D = dyn.D(np.asarray(k, float))[0] * omega_unit ** 2
    w2, U = np.linalg.eigh(D)
    Dh = (U * np.sqrt(np.clip(w2, 0.0, None))) @ U.conj().T
    nd = dyn.nd
    A = np.zeros((dyn.d, dyn.d))
    for s, (Z, m) in enumerate(zip(np.broadcast_to(born_charges, (dyn.n_sites,)), dyn.masses)):
        h = Z * E_CHARGE * B / (2 * m * AMU)
        A[s * nd:s * nd + 2, s * nd:s * nd + 2] = h * np.array([[0.0, 1.0], [-1.0, 0.0]])
    H = np.block([[np.zeros_like(D), 1j * Dh], [-1j * Dh, -2j * A]])
    ev = np.linalg.eigvalsh(0.5 * (H + H.conj().T))
    return np.sort(ev[ev > 1e-9 * max(1.0, np.max(np.abs(ev)))])
