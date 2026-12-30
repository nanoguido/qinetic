"""
Brillouin light scattering (BLS) by magnons: Stokes and anti-Stokes lines from the linear-spin-wave dynamical
structure factor at the small momentum transfer of visible light, with the magneto-optical coupling and the optical
depth profile of the sample.

Units: frequencies in the model's energy unit (GHz for the YIG films of models.dipolar.yig_film); q in the inverse
lattice unit; T in the model's energy unit (kelvin_to_model converts).

1. Momentum transfer.  Backscattering at angle of incidence theta, wavelength lambda: the in-plane momentum given to
   the magnet is q = (4 pi / lambda) sin theta (bls_wavevector; Demokritov, Hillebrands and Slavin, Phys. Rep. 348,
   441 (2001), Sec. 2).

2. Magneto-optical coupling.  The magnetization m = m0 + delta m changes the dielectric tensor (Wettling, Cottam and
   Sandercock, J. Phys. C 8, 211 (1975); Cottam and Lockwood, Light Scattering in Magnetic Solids (1986), Ch. 4):
       delta eps_ij = i K eps_ijk delta m_k + G (m0_i delta m_j + delta m_i m0_j)       (linear + quadratic)
   and the scattered amplitude E_out^* . delta eps . E_in = c . delta m with the optical vector
       c = i K (E_out^* x E_in) + G [(E_out^* . m0) E_in + (E_in . m0) E_out^*]          (optical_vector).
   With delta m_b ~ S^b at the site, the golden rule gives the BLS spectrum
       I(q, omega) = sum_ab conj(c_a) c_b S^{ab}_w(q, omega)
   with S^{ab} of experiments/neutron.py (S^a_q creates momentum q): omega > 0 Stokes (a magnon of momentum q is
   created, weight n_B + 1), omega < 0 anti-Stokes (a magnon of momentum -q is annihilated, weight n_B).  For a mode
   with circular precession (delta S = sqrt(S/2)(e^- a + e^+ a^dag)) the Stokes amplitude is c . e^+ and the
   anti-Stokes one c . e^-, so
       I_AS / I_S = e^{-omega/T} |c . e^-|^2 / |c . e^+|^2,
   the thermal ratio for a linear-only (c = i K x real vector) coupling, and an asymmetry when the linear and quadratic
   terms interfere (complex c, circular selection).

3. Depth profile.  Light probes the spins at depth z below the illuminated surface with amplitude e^{-z/delta}
   (incoming and scattered fields, delta the amplitude decay length of the product): the site vertex
   u^b_alpha(q) of neutron.spin_vertices is multiplied by e^{-(z_top - z_alpha)/delta} (delta = inf: uniform).
   Damon-Eshbach surface modes of a film are localized at the top surface for one sign of q x m0 and at the bottom
   for the other (Damon and Eshbach, J. Phys. Chem. Solids 19, 308 (1961)): the Stokes line (mode at +q) and the
   anti-Stokes line (mode at -q) then have different intensities, reversed by q -> -q or m0 -> -m0 (Grunberg and
   Metawe, PRL 39, 1561 (1977); Camley, Grunberg and Mayr, PRB 26, 2609 (1982)).  For a real optical vector c the
   hole branch at q is the conjugate of the particle branch at -q (Colpa), so I_AS(q) / n_B = I_S(-q) / (n_B + 1):
   the asymmetry factor R(q) = e^{omega/T} I_AS(q) / I_S(q) obeys R(q) R(-q) = 1 exactly.
"""
import numpy as np

from ..units import KB, HPLANCK
from . import neutron as NE

__all__ = ["bls_wavevector", "kelvin_to_model", "optical_vector", "depth_weights", "bls_modes", "bls_spectrum",
           "line_weights", "experiment"]


def bls_wavevector(theta_deg, wavelength_nm):
    """In-plane momentum transfer of backscattering (1/m): (4 pi / lambda) sin theta."""
    return 4 * np.pi / (wavelength_nm * 1e-9) * np.sin(np.radians(theta_deg))


def kelvin_to_model(T_K, energy_J=HPLANCK * 1e9):
    """k_B T in the model's energy unit (default h x 1 GHz)."""
    return float(T_K) * KB / energy_J


def optical_vector(E_in, E_out, m0, K=1.0, G=0.0):
    """c = i K (E_out^* x E_in) + G [(E_out^* . m0) E_in + (E_in . m0) E_out^*]  (module docstring, 2)."""
    Ei, Eo, m0 = (np.asarray(v, complex) for v in (E_in, E_out, m0))
    Eoc = np.conj(Eo)
    return 1j * K * np.cross(Eoc, Ei) + G * (np.dot(Eoc, m0) * Ei + np.dot(Ei, m0) * Eoc)


def depth_weights(model, delta=np.inf):
    """e^{-(z_top - z_alpha)/delta} of every site (lattice heights model.lattice.z; delta in lattice units)."""
    z = np.asarray(model.lattice.z, float)
    if not np.isfinite(delta):
        return np.ones(len(z))
    return np.exp(-(z.max() - z) / float(delta))


def bls_modes(model, q, c, T=0.0, delta=np.inf):
    """Energies L (M, 2n) and BLS weights W (M, 2n) of every mode at the momenta q (M, 2): W_mu = |<mu| c.S_q |0>|^2
    with the thermal factor (n_B + 1 for the particles = Stokes, n_B for the holes = anti-Stokes), the optical vector c
    (3,) and the depth weights.  The same Colpa algebra as neutron.lswt_modes with the weighted site vertex."""
    NE._check_model(model)
    q = np.atleast_2d(np.asarray(q, float))[:, :2]
    S = float(model["classical"]["S"])
    eta = np.diag(np.asarray(model["metric"], float))
    n2 = len(eta); n = n2 // 2
    L, Tm, ok = NE._colpa_safe(model["H"](q), eta)
    d = depth_weights(model, delta)
    u = NE.spin_vertices(model, q) * np.concatenate([d, d])[None, :, None]      # (M, 2n, 3)
    uc = u @ np.asarray(c, complex)                                             # c . u   (M, 2n)
    w = np.einsum("mji,mj->mi", np.conj(Tm), uc)                                # T^dag (c.u)
    A = (S / n2) * eta[None, :] * np.abs(w) ** 2
    f = np.empty_like(L)
    f[:, :n] = 1.0 + NE.bose(L[:, :n], T)
    f[:, n:] = -NE.bose(-L[:, n:], T)
    W = A * f
    W[~ok] = 0.0
    return L, W


def bls_spectrum(model, q, omega, c, T=0.0, delta=np.inf, fwhm=0.1, shape="lorentzian"):
    """BLS intensity I(omega) (n_omega,) at one momentum transfer q (2,): every line broadened to unit area of full
    width fwhm (the magnon linewidth convolved with the interferometer resolution)."""
    L, W = bls_modes(model, np.asarray(q, float)[None], c, T, delta)
    om = np.asarray(omega, float)
    return np.sum(W[0][None, :] * NE.RESOLUTION[shape](om[:, None] - L[0][None, :], fwhm), 1)


def line_weights(model, q, c, T=0.0, delta=np.inf, band=0):
    """(frequency, Stokes weight, anti-Stokes weight) of the band `band` (0 = lowest) at the momentum transfer q:
    Stokes creates the magnon at +q, anti-Stokes annihilates the magnon at -q (the hole branch at q)."""
    L, W = bls_modes(model, np.asarray(q, float)[None], c, T, delta)
    n = L.shape[1] // 2
    ip = np.argsort(L[0, :n])[band]
    ih = n + np.argsort(-L[0, n:])[band]                                         # holes: L = -E(-q)
    return float(L[0, ip]), float(W[0, ip]), float(W[0, ih])


def experiment(model, ex, energy_meV, length_A):
    """The BLS set-up of an [[experiment]] table (type = "bls"), model in the units of [units] (energy_meV,
    length_A).  Keys: q (in-plane, inverse lattice units) or theta_deg (45), wavelength_nm (532) and direction
    (in-plane unit vector of q, default [0, 1]); omega (energies, a list or {start, stop, num}); T (K); fwhm (energy
    units, 0.05); delta_nm (optical decay length, default inf); E_in, E_out (polarizations; without them the
    optical vector is a unit vector transverse to the moment: z, or x for a magnet along z), K (1), G (0).
    Returns dict(q, omega, intensity, stokes_weight, anti_stokes_weight, frequency)."""
    from ..units import MEV
    E_J = energy_meV * MEV
    if "q" in ex:
        q = np.asarray(ex["q"], float)
    else:
        d = np.asarray(ex.get("direction", [0.0, 1.0]), float)
        q = bls_wavevector(float(ex.get("theta_deg", 45.0)), float(ex.get("wavelength_nm", 532.0))) \
            * length_A * 1e-10 * d / np.linalg.norm(d)
    om = ex["omega"]
    om = (np.linspace(float(om["start"]), float(om["stop"]), int(om["num"])) if isinstance(om, dict)
          else np.asarray(om, float))
    m0 = np.asarray(model.directions[0], float)
    if "E_in" in ex or "E_out" in ex:
        c = optical_vector(ex.get("E_in", [1.0, 0.0, 0.0]), ex.get("E_out", [0.0, 1.0, 0.0]), m0,
                           float(ex.get("K", 1.0)), float(ex.get("G", 0.0)))
    else:                                       # crossed polarizers, linear MO: c along z (x for a z magnet)
        c = np.array([0.0, 0.0, 1.0]) if abs(m0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    T = kelvin_to_model(float(ex.get("T", 300.0)), E_J)
    delta = float(ex.get("delta_nm", np.inf)) * 1e-9 / (length_A * 1e-10)
    I = bls_spectrum(model, q, om, c, T, delta, float(ex.get("fwhm", 0.05)))
    f, s, a = line_weights(model, q, c, T, delta)
    return dict(q=q, omega=om, intensity=I, frequency=f, stokes_weight=s, anti_stokes_weight=a)
