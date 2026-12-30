"""
Time-resolved magneto-optical Kerr effect (TR-MOKE) after a femtosecond pump: the ultrafast demagnetization of a
ferromagnetic film (E. Beaurepaire, J.-C. Merle, A. Daunois and J.-Y. Bigot, PRL 76, 4250 (1996), Ni).

SET-UP.  A pump of incident fluence F (J/m^2) is absorbed with absorptance A over the depth d_abs (film thickness or
optical penetration depth): energy density E = F A / d_abs (demagnetization.absorbed_energy_density).  M(t)/M(0)
comes from engines.demagnetization: the M3TM of Koopmans et al. (Nat. Mater. 9, 259 (2010); demagnetization.m3tm) or
Beaurepaire's 3TM (demagnetization.beaurepaire_3tm, absorbed energy fixed by the measured T_e maximum, as in the
paper).  The probe (Gaussian, FWHM tau_probe) measures the Kerr rotation
    theta_K(t) = theta_K0 int dt' G(t - t') M(t')/M(0),
proportional to the magnetization in the probed depth (theta_K0: static Kerr rotation of the film, a device
parameter).  The pump duration is already in the source of the simulation, so only the probe is convolved here.

Units: t in ps, fluence in mJ/cm^2 (1 mJ/cm^2 = 10 J/m^2), energy density J/m^3, Kerr rotation in rad.
"""
import math

import numpy as np

from ..engines import demagnetization as DM

__all__ = ["probe_convolve", "trmoke_m3tm", "trmoke_beaurepaire", "implied_absorptance", "MJ_CM2"]

MJ_CM2 = 10.0               # J/m^2 per mJ/cm^2


def probe_convolve(t, m, tau_probe):
    """Probe-averaged trace: Gaussian of FWHM tau_probe (ps) on a uniform grid t (outside the grid m is held at its
    end values)."""
    t = np.asarray(t, float); m = np.asarray(m, float)
    if tau_probe <= 0:
        return m.copy()
    dt = t[1] - t[0]
    sig = tau_probe / (2 * math.sqrt(2 * math.log(2)))
    nk = int(math.ceil(4 * sig / dt))
    k = np.exp(-0.5 * (np.arange(-nk, nk + 1) * dt / sig) ** 2); k /= k.sum()
    mp = np.concatenate([np.full(nk, m[0]), m, np.full(nk, m[-1])])
    return np.convolve(mp, k, mode="valid")


def trmoke_m3tm(material, fluence_mJ_cm2, absorptance, depth_m, t_ps, fwhm_pump_ps=0.05, tau_probe_ps=0.05,
                theta_K0=1.0, T0=295.0, **m3tm_kw):
    """TR-MOKE trace with the M3TM of `material` (demagnetization.material name or a Material); t_ps uniform.
    Returns dict(t, m (M/M0), kerr (probe-averaged theta_K, rad), energy_density, Te, Tp, features (probe),
    features_true)."""
    mat = DM.material(material) if isinstance(material, str) else material
    E = DM.absorbed_energy_density(fluence_mJ_cm2 * MJ_CM2, absorptance, depth_m)
    r = DM.m3tm(mat, t_ps, E, fwhm_ps=fwhm_pump_ps, T0=T0, **m3tm_kw)
    m = r["m"] / r["m0"]
    mk = probe_convolve(r["t"], m, tau_probe_ps)
    return dict(t=r["t"], m=m, kerr=theta_K0 * mk, energy_density=E, Te=r["Te"], Tp=r["Tp"],
                features=DM.demag_features(r["t"], mk), features_true=DM.demag_features(r["t"], m))


def trmoke_beaurepaire(t_ps, tau_probe_ps=0.06, theta_K0=1.0, spin_heat="weiss"):
    """Beaurepaire's 3TM of Ni (paper parameters) seen through a probe of FWHM tau_probe (ps); t_ps uniform.
    Returns the beaurepaire_3tm dict plus kerr and features_probe."""
    r = DM.beaurepaire_3tm(t_ps, spin_heat)
    mk = probe_convolve(r["t"], r["m"], tau_probe_ps)
    r.update(kerr=theta_K0 * mk, features_probe=DM.demag_features(r["t"], mk))
    return r


def implied_absorptance(energy_density, fluence_mJ_cm2, depth_m):
    """A = E d / F: the absorptance a fluence F needs to deposit E (J/m^3) over the depth d (m)."""
    return energy_density * depth_m / (fluence_mJ_cm2 * MJ_CM2)
