"""
Scanning tunnelling spectroscopy (STM dI/dV) of a superconductor: the tunnelling conductance of a normal tip with a
flat density of states, from the quasiparticle density of states of the sample.

Units: any one energy unit for E, V (as an energy eV), Delta, Gamma and T (k_B = 1); helpers for meV and K.

1. Conductance (Tinkham, Introduction to Superconductivity, 2nd ed., Eq. (3.82)):
       G(V) / G_N = int dE N_s(E) / N_n [-df(E - eV)/dE]        (normal tip, energy-independent matrix element)
   i.e. the density of states smeared by the thermal window 1 / (4 T cosh^2((E - eV)/2T)).
2. Dynes density of states (Dynes, Narayanamurti and Garno, PRL 41, 1509 (1978)): the BCS DOS with a pair-breaking
   rate, E -> E + i Gamma,
       N_s(E) / N_n = |Re[(E + i Gamma) / sqrt((E + i Gamma)^2 - Delta^2)]|,
   evaluated as z / (sqrt(z - Delta) sqrt(z + Delta)) (branch cut on [-Delta, Delta], -> 1 at large |E|).
3. Lattice density of states of a BdG model (e.g. the BCS mean field of models.meanfield): electron part of the
   spectral function with every Bogoliubov level broadened by the same Gamma (G(E + i Gamma)),
       N(E) = (1/N_k) sum_k sum_n sum_{a in electrons} |U_an(k)|^2 (Gamma/pi) / ((E - E_n)^2 + Gamma^2),
   per orbital (divide by the number of electron orbitals); with a constant normal DOS it reduces to 2.
4. Closed forms used as tests: zero-bias conductance of the BCS DOS (Gamma = 0)
       G(0) / G_N = 2 (Delta/T) sum_{n>=1} (-1)^{n+1} n K_1(n Delta / T)
   (from -f'(E) = (1/T) sum (-1)^{n+1} n e^{-n|E|/T} and int_Delta^inf E e^{-aE} / sqrt(E^2 - Delta^2) = Delta K_1(a Delta)),
   -> sqrt(2 pi Delta / T) e^{-Delta/T} for T << Delta; weak-coupling BCS 2 Delta(0) = 2 pi e^{-gamma_E} k_B T_c
   = 3.528 k_B T_c (BCS, Phys. Rev. 108, 1175 (1957)).
"""
import numpy as np

from ..units import KB, MEV

__all__ = ["kelvin_to_meV", "dynes_dos", "thermal_window", "conductance", "bdg_dos", "zero_bias_bcs", "BCS_RATIO"]

_trapz = getattr(np, "trapezoid", None) or np.trapz
BCS_RATIO = 2 * np.pi * np.exp(-np.euler_gamma)          # 2 Delta / k_B T_c = 3.5278 (weak coupling)


def kelvin_to_meV(T_K):
    return float(T_K) * KB / MEV


def dynes_dos(E, Delta, Gamma=0.0):
    """N_s(E) / N_n of the Dynes formula (module docstring, 2); Gamma = 0: BCS, 0 inside the gap."""
    z = np.asarray(E, float) + 1j * (Gamma if Gamma > 0 else 1e-300)
    return np.abs(np.real(z / (np.sqrt(z - Delta) * np.sqrt(z + Delta))))


def thermal_window(x, T):
    """-df/dE at E - eV = x: 1 / (4 T cosh^2(x / 2T)) (T > 0)."""
    return 0.25 / T / np.cosh(np.clip(0.5 * np.asarray(x, float) / T, -350, 350)) ** 2


def conductance(V, E, dos, T):
    """G(V)/G_N = int dE N(E) [-f'(E - eV)] on the energy grid E (uniform, wide enough: |E - eV| up to ~ 30 T beyond
    the bias window); dos the normalized DOS on E (array) or a callable."""
    E = np.asarray(E, float)
    N = dos(E) if callable(dos) else np.asarray(dos, float)
    V = np.atleast_1d(np.asarray(V, float))
    W = thermal_window(E[None, :] - V[:, None], T)
    return _trapz(W * N[None, :], E, axis=1)


def bdg_dos(model, E, Gamma, k, electrons=None, chunk=20000):
    """Lattice density of states per electron orbital (module docstring, 3) of a fermionic BdG model on the k points
    k (P, 2) (weights 1/P), every level a Lorentzian of half width Gamma.  electrons: indices of the particle
    components (default: the first half of the BdG basis)."""
    E = np.asarray(E, float)
    k = np.asarray(k, float)
    out = np.zeros_like(E)
    n_el = None
    for s in range(0, len(k), chunk):
        H = model.H(k[s:s + chunk])
        ev, U = np.linalg.eigh(H)
        idx = np.arange(H.shape[-1] // 2) if electrons is None else np.asarray(electrons)
        n_el = len(idx)
        wgt = np.sum(np.abs(U[:, idx, :]) ** 2, axis=1)                  # (P, n_bdg)
        x = E[:, None] - ev.reshape(-1)[None, :]
        out += np.sum(wgt.reshape(-1)[None, :] * (Gamma / np.pi) / (x * x + Gamma * Gamma), axis=1)
    return out / (len(k) * n_el)


def zero_bias_bcs(Delta, T, n_terms=200):
    """Exact G(0)/G_N of the BCS DOS: 2 (Delta/T) sum (-1)^{n+1} n K_1(n Delta/T) (module docstring, 4)."""
    from scipy.special import k1e
    n = np.arange(1, n_terms + 1)
    x = n * Delta / T
    return float(2 * Delta / T * np.sum((-1.0) ** (n + 1) * n * k1e(x) * np.exp(-x)))
