"""
Ultrafast demagnetization of real ferromagnets: the microscopic three-temperature model (M3TM) of Koopmans et al. and
the phenomenological three-temperature model (3TM) of Beaurepaire et al., in SI units with literature parameters.
The reduced-unit versions (time_dependent.two_temperature, three_temperature, m3tm) are the special cases used in
tutorial 52; this module adds the material tables, the laser source and the spin-S magnetization dynamics.

M3TM (B. Koopmans, G. Malinowski, F. Dalla Longa, D. Steiauf, M. Faehnle, T. Roth, M. Cinchetti and M. Aeschlimann,
Nat. Mater. 9, 259 (2010))
-----------------------------------------------------------------------------------------------------------------
Two-temperature model for the electrons (C_e = gamma_e T_e) and the phonons (C_p), coupled by g_ep, heated by the
absorbed laser power density P(t), with an optional heat sink of the film (time tau_D, towards T_amb):
        gamma_e T_e dT_e/dt = g_ep (T_p - T_e) + P(t),
        C_p dT_p/dt         = g_ep (T_e - T_p) - C_p (T_p - T_amb) / tau_D.
The spins are an ensemble of mean-field spins S (Weiss), magnetization m = <m_s>/S, exchange splitting between
neighbouring levels Delta = 3 k_B T_C m / (S + 1).  Elliott-Yafet scattering of the electrons with phonons flips a
spin by Delta m_s = +-1 at the rates
        W_up(m_s -> m_s + 1) = c w(m_s) Delta / (1 - e^{-Delta / k_B T_e}),
        W_dn(m_s + 1 -> m_s) = c w(m_s) Delta / (e^{Delta / k_B T_e} - 1),
        w(m_s) = S(S + 1) - m_s(m_s + 1)  (spin-ladder matrix element),   c = R T_p / (2 k_B T_C^2),
detailed balance at the electron temperature (the levels relax towards the Brillouin magnetization of T_e) and
the number of phonons available for the flip proportional to T_p.  For S = 1/2 this is Koopmans' equation
        dm/dt = R m (T_p / T_C) [1 - m coth(m T_C / T_e)]      (time_dependent.m3tm_rate; tested),
and for general S the ladder form of M. Beens et al., PRB 100, 220409 (2019) (Eq. (S3) of T. Griepe and
U. Atxitia, arXiv:2210.15269, with J = 3 k_B T_C S / (S + 1) and Delta = J m / S).  The material constant
        R = 8 a_sf g_ep k_B T_C^2 V_at / (mu_at E_D^2)        (E_D = k_B T_D: Debye energy; mu_at in Bohr magnetons)
contains the Elliott-Yafet spin-flip probability a_sf.  The spin energy is not fed back into the electrons (as in
the paper).  Demagnetization time tau_M ~ 1 / R (the ratio of the spin-flip rate to the electron-phonon
equilibration rate decides the shape): type I (Ni, Co: R ~ 20 ps^-1, demagnetization within ~0.1 ps, recovery with
the electron-phonon equilibration) and type II (Gd: R ~ 0.1 ps^-1, a fast first step while T_e is hot, then a slow
second step over tens of ps at T_e ~ T_p), Koopmans' classification.

3TM (E. Beaurepaire, J.-C. Merle, A. Daunois and J.-Y. Bigot, PRL 76, 4250 (1996))
---------------------------------------------------------------------------------
Electrons, spins and lattice with heat capacities C_e = gamma_e T_e, C_s, C_l and couplings G_el, G_es, G_sl
(time_dependent.three_temperature in SI units); the magnetization follows the spin temperature through the
equilibrium M(T_s) (here the Weiss S = 1/2 curve, an assumption of this module; parameters in BEAUREPAIRE_NI).

Units: SI (J, m, s, K) internally; times in ps at the interface (t in ps, rates in ps^-1); fluences in J/m^2
(1 mJ/cm^2 = 10 J/m^2).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

KB = 1.380649e-23            # J/K
MU_B = 9.2740100783e-24      # J/T
HBAR = 1.054571817e-34       # J s
PS = 1e-12                   # s
MEV = 1.602176634e-22        # J


# ====================================================================== materials
@dataclass
class Material:
    """Parameters of one ferromagnet.  sources: {parameter: reference}; fitted: names of the parameters that are
    fits (of the reference to its own data) rather than independent inputs."""
    name: str
    T_C: float                      # K
    mu_at: float                    # Bohr magnetons per atom
    a_sf: float                     # Elliott-Yafet spin-flip probability
    S: float                        # mean-field spin of the M3TM
    gamma_e: float                  # J m^-3 K^-2  (C_e = gamma_e T_e)
    C_p: float                      # J m^-3 K^-1  (lattice, constant above T_D)
    g_ep: float                     # W m^-3 K^-1
    T_D: float                      # K, Debye temperature
    V_at: float                     # m^3, volume per atom
    R: float = None                 # ps^-1 (None: from the formula)
    sources: dict = field(default_factory=dict)
    fitted: tuple = ()

    def R_formula(self, g_ep=None):
        """R = 8 a_sf g_ep k_B T_C^2 V_at / (mu_at E_D^2) in ps^-1 (Koopmans et al. 2010)."""
        g = self.g_ep if g_ep is None else g_ep
        return 8 * self.a_sf * g * KB * self.T_C ** 2 * self.V_at / (self.mu_at * (KB * self.T_D) ** 2) * PS

    def R_ps(self):
        return self.R_formula() if self.R is None else self.R

    def implied_g_ep(self):
        """g_ep that gives the tabulated R through the formula (W m^-3 K^-1)."""
        return self.g_ep * self.R / self.R_formula() if self.R is not None else self.g_ep

    def tau_E(self, T):
        """Electron-phonon equilibration time gamma_e T / g_ep (ps) at the electron temperature T."""
        return self.gamma_e * T / self.g_ep / PS


def _hcp_volume(a, c):
    return np.sqrt(3) / 2 * a ** 2 * c / 2


# Material tables.  Every number is an INPUT taken from the literature (no fits are made here):
#   T_C, R, g_ep, C_p and gamma_e = C_p / (5 T_C)  (the convention of Koopmans et al. 2010): Supplementary Table I of
#       S. Mokarian Zanjani and M. C. Onbasli, arXiv:2005.03493 (the M3TM parameters of Koopmans et al. (2010)
#       for Ni, Co, Gd, and Fe);
#   mu_at, a_sf for Co and Gd, and S = 7/2 with R = a_sf (R / a_sf) for Gd: J. Hintermayr and B. Koopmans,
#       arXiv:2402.09878, Table A.2 (after Koopmans et al. 2010 and Beens et al. 2019);
#   a_sf for Ni: Koopmans et al. (2010), 0.17-0.20 (range quoted in Table I of T. Griepe and U. Atxitia,
#       arXiv:2210.15269), midpoint 0.185;  mu_at for Ni: 0.62 (Koopmans et al. 2010);
#   Fe: no a_sf in Koopmans et al. (2010); a_sf is IMPLIED by the tabulated R through the R formula (marked 'fitted');
#   T_D and the lattice constants (V_at): C. Kittel, Introduction to Solid State Physics, 8th ed. (tables of Debye
#       temperatures and crystal structures, room temperature).
# The Koopmans R of Gd (0.092 ps^-1) was obtained with S = 1/2; with S = 7/2 the ladder rates of this module (= Beens
# et al. 2019, Eq. (S3) of arXiv:2210.15269) use R = 0.081 x 1.19 ps^-1 (Hintermayr and Koopmans).
_SRC_K = "Koopmans et al., Nat. Mater. 9, 259 (2010), via Supp. Table I of arXiv:2005.03493"
_SRC_H = "Hintermayr and Koopmans, arXiv:2402.09878, Table A.2"
_SRC_KIT = "Kittel, Introduction to Solid State Physics (8th ed.)"
MATERIALS = {
    "Ni": Material("Ni", T_C=627.0, mu_at=0.62, a_sf=0.185, S=0.5, gamma_e=2.33e6 / (5 * 627.0), C_p=2.33e6,
                   g_ep=4.05e18, T_D=450.0, V_at=3.524e-10 ** 3 / 4, R=17.2,
                   sources=dict(T_C=_SRC_K, R=_SRC_K, g_ep=_SRC_K, C_p=_SRC_K, gamma_e=_SRC_K + " (C_p = 5 gamma T_C)",
                                mu_at="Koopmans et al. (2010)", a_sf="Koopmans et al. (2010), 0.17-0.20 "
                                "(arXiv:2210.15269, Table I): midpoint", T_D=_SRC_KIT,
                                V_at=_SRC_KIT + ": fcc, a = 3.524 A")),
    "Co": Material("Co", T_C=1388.0, mu_at=1.72, a_sf=0.15, S=0.5, gamma_e=2.07e6 / (5 * 1388.0), C_p=2.07e6,
                   g_ep=4.05e18, T_D=445.0, V_at=_hcp_volume(2.507e-10, 4.069e-10), R=25.3,
                   sources=dict(T_C=_SRC_K, R=_SRC_K, g_ep=_SRC_K, C_p=_SRC_K, gamma_e=_SRC_K + " (C_p = 5 gamma T_C)",
                                mu_at=_SRC_H, a_sf=_SRC_H, T_D=_SRC_KIT,
                                V_at=_SRC_KIT + ": hcp, a = 2.507 A, c = 4.069 A")),
    "Fe": Material("Fe", T_C=1043.0, mu_at=2.22, a_sf=np.nan, S=0.5, gamma_e=3.46e6 / (5 * 1043.0), C_p=3.46e6,
                   g_ep=0.7e18, T_D=470.0, V_at=2.8665e-10 ** 3 / 2, R=1.86,
                   sources=dict(T_C=_SRC_K, R="Supp. Table I of arXiv:2005.03493", g_ep="Supp. Table I of "
                                "arXiv:2005.03493", C_p="Supp. Table I of arXiv:2005.03493", gamma_e="C_p / (5 T_C)",
                                mu_at=_SRC_KIT + " (saturation moment)", a_sf="implied by R (R formula)",
                                T_D=_SRC_KIT, V_at=_SRC_KIT + ": bcc, a = 2.8665 A"),
                   fitted=("a_sf",)),
    "Gd": Material("Gd", T_C=297.0, mu_at=7.55, a_sf=0.081, S=3.5, gamma_e=1.78e6 / (5 * 297.0), C_p=1.78e6,
                   g_ep=0.21e18, T_D=200.0, V_at=_hcp_volume(3.636e-10, 5.783e-10), R=0.081 * 1.19,
                   sources=dict(T_C=_SRC_K, R=_SRC_H + " (R/a_sf = 1.19 ps^-1, S = 7/2)", g_ep=_SRC_K, C_p=_SRC_K,
                                gamma_e=_SRC_K + " (C_p = 5 gamma T_C)", mu_at=_SRC_H, a_sf=_SRC_H, S=_SRC_H,
                                T_D=_SRC_KIT, V_at=_SRC_KIT + ": hcp, a = 3.636 A, c = 5.783 A")),
}
_fe = MATERIALS["Fe"]
_fe.a_sf = 1.0
_fe.a_sf = _fe.R / _fe.R_formula()          # implied spin-flip probability of Fe (R formula with the table g_ep)

# Beaurepaire's 3TM of Ni: G_el = 8e17 W m^-3 K^-1 (Beaurepaire et al. 1996, quoted by D. Zahn et al., arXiv:2008.04611)
# and G_es = 6e17, G_sl = 3e16 W m^-3 K^-1, C_s = 2e5 J m^-3 K^-1 (Supp. Table I of arXiv:2005.03493, refs. to
# Beaurepaire et al. 1996); the electron and lattice heat capacities are those of the Ni table above (Beaurepaire's
# own values were not accessible).  Experiment: 22 nm Ni film, 60 fs pump pulses, magnetization minimum after about
# 2 ps (as summarized by W. Huebner and G. P. Zhang, arXiv:cond-mat/9709264).
BEAUREPAIRE_NI = dict(G_el=8e17, G_es=6e17, G_sl=3e16, C_s=2e5, thickness=22e-9, fwhm_ps=0.06, t_min_ps=2.0)


def material(name):
    """A copy of the tabulated material (MATERIALS) by name ('Ni', 'Co', 'Fe', 'Gd')."""
    import copy
    return copy.deepcopy(MATERIALS[name])


# ====================================================================== magnetization dynamics
def brillouin(x, S):
    """Brillouin function B_S(x)."""
    x = np.asarray(x, float)
    a, b = (2 * S + 1) / (2 * S), 1 / (2 * S)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / np.tanh(a * x) - b / np.tanh(b * x)
    return np.where(np.abs(x) < 1e-8, (S + 1) / (3 * S) * x, out)


def weiss_m(T, T_C, S=0.5):
    """Mean-field magnetization m(T): m = B_S(3 S T_C m / ((S + 1) T)) (0 above T_C), by bracketed root finding."""
    from scipy.optimize import brentq
    T = np.atleast_1d(np.asarray(T, float))
    out = np.zeros_like(T)
    for i, x in enumerate(T):
        if x >= T_C:
            continue
        g = lambda m: m - float(brillouin(3 * S * T_C * m / ((S + 1) * x), S))
        out[i] = brentq(g, 1e-12, 1.0, xtol=1e-16, rtol=4 * np.finfo(float).eps, maxiter=500)
    return out


def _levels(S):
    return np.arange(-S, S + 0.5, 1.0)


def level_populations(m, S, T_C):
    """Boltzmann populations of the levels m_s at the magnetization m in its own exchange field (the equilibrium
    of the spin system at T where m = weiss_m(T)): f ~ exp(m_s Delta / k_B T_s), solved for T_s."""
    ms = _levels(S)
    if m <= 0:
        return np.full(len(ms), 1.0 / len(ms))
    # x = Delta / k_B T_s from B_S(S x) = m
    from scipy.optimize import brentq
    x = brentq(lambda y: float(brillouin(S * y, S)) - m, 1e-14, 1e4, xtol=1e-15, rtol=4 * np.finfo(float).eps,
               maxiter=500)
    w = np.exp(x * (ms - S))
    return w / w.sum()


def spin_rates(f, S, T_C, R, Te, Tp):
    """df/dt of the level populations f (2S + 1,) (module text), rates in ps^-1 for R in ps^-1."""
    ms = _levels(S)
    m = float(np.dot(ms, f)) / S
    Delta_kB = 3 * T_C * m / (S + 1)                      # Delta / k_B  (K)
    c = R * Tp / (2 * T_C ** 2)                           # (ps K)^-1
    w = S * (S + 1) - ms[:-1] * (ms[:-1] + 1)
    x = Delta_kB / Te
    if abs(x) < 1e-10:
        up = dn = c * w * Te
    else:
        up = c * w * Delta_kB / -np.expm1(-x)
        dn = c * w * Delta_kB / np.expm1(x)
    flow = up * f[:-1] - dn * f[1:]                       # net rate m_s -> m_s + 1
    df = np.zeros_like(f)
    df[:-1] -= flow
    df[1:] += flow
    return df


def m3tm_S_half_rate(m, Te, Tp, R, T_C):
    """Koopmans' closed form for S = 1/2: dm/dt = R m (T_p/T_C) [1 - m coth(m T_C/T_e)]."""
    return R * m * (Tp / T_C) * (1.0 - m / np.tanh(m * T_C / Te))


# ====================================================================== laser source
def absorbed_energy_density(fluence, absorptance, depth):
    """Energy density (J/m^3) deposited by an incident fluence (J/m^2) absorbed with the given absorptance over the
    depth (film thickness or optical penetration depth, m)."""
    return fluence * absorptance / depth


def gaussian_power(t_ps, energy_density, fwhm_ps, t0_ps=0.0):
    """P(t) (W/m^3) of a Gaussian pulse of the given FWHM depositing energy_density (J/m^3)."""
    s = fwhm_ps / (2 * np.sqrt(2 * np.log(2)))
    return energy_density / (np.sqrt(2 * np.pi) * s * PS) * np.exp(-0.5 * ((t_ps - t0_ps) / s) ** 2)


# ====================================================================== simulations
def m3tm(mat, t_ps, energy_density, fwhm_ps=0.05, T0=295.0, t0_ps=0.0, tau_D_ps=None, T_amb=None, S=None,
         rtol=1e-8, atol=1e-10):
    """M3TM of material mat after a pulse (module text).  t_ps: output times (ps, increasing, may start before the
    pulse); energy_density: absorbed J/m^3; T0: initial temperature (K) of electrons, phonons and spins (m(0) =
    weiss_m(T0)).  Returns dict(t, Te, Tp, m)."""
    S = mat.S if S is None else S
    R = mat.R_ps()
    ms = _levels(S)
    m0 = float(weiss_m(T0, mat.T_C, S)[0])
    f0 = level_populations(m0, S, mat.T_C)
    T_amb = T0 if T_amb is None else T_amb
    g = mat.g_ep * PS                                      # J m^-3 K^-1 per ps

    def rhs(t, y):
        Te, Tp = y[0], y[1]
        f = y[2:]
        P = gaussian_power(t, energy_density, fwhm_ps, t0_ps) * PS
        dTe = (g * (Tp - Te) + P) / (mat.gamma_e * Te)
        dTp = g * (Te - Tp) / mat.C_p
        if tau_D_ps:
            dTp -= (Tp - T_amb) / tau_D_ps
        return np.concatenate([[dTe, dTp], spin_rates(f, S, mat.T_C, R, Te, Tp)])
    t = np.asarray(t_ps, float)
    sol = solve_ivp(rhs, (t[0], t[-1]), np.concatenate([[T0, T0], f0]), t_eval=t, method="LSODA",
                    rtol=rtol, atol=atol, max_step=max(fwhm_ps / 4, 1e-4))
    m = ms @ sol.y[2:] / S
    return dict(t=sol.t, Te=sol.y[0], Tp=sol.y[1], m=m, m0=m0)


def three_temperature_si(t_ps, gamma_e, C_s, C_l, G_el, G_es, G_sl, energy_density, fwhm_ps, T0=300.0, t0_ps=0.0,
                         rtol=1e-8, atol=1e-10):
    """Beaurepaire's 3TM in SI units: heat capacities (J m^-3 K^-1; C_e = gamma_e T_e, C_s a number or callable of
    T_s), couplings (W m^-3 K^-1), absorbed energy density (J/m^3).  Returns dict(t, Te, Ts, Tl)."""
    Cs = C_s if callable(C_s) else (lambda T: C_s)

    def rhs(t, y):
        Te, Ts, Tl = y
        P = gaussian_power(t, energy_density, fwhm_ps, t0_ps)
        return np.array([(-G_el * (Te - Tl) - G_es * (Te - Ts) + P) / (gamma_e * Te),
                         (-G_es * (Ts - Te) - G_sl * (Ts - Tl)) / Cs(Ts),
                         (-G_el * (Tl - Te) - G_sl * (Tl - Ts)) / C_l]) * PS
    t = np.asarray(t_ps, float)
    sol = solve_ivp(rhs, (t[0], t[-1]), [T0, T0, T0], t_eval=t, method="LSODA", rtol=rtol, atol=atol,
                    max_step=max(fwhm_ps / 4, 1e-4))
    return dict(t=sol.t, Te=sol.y[0], Ts=sol.y[1], Tl=sol.y[2])


# ====================================================================== analysis of a trace
def demag_features(t, m):
    """Features of a normalized trace m(t)/m(0): the minimum (value, time), the time to reach half of the full
    drop (t_half), and for a two-step (type II) trace the drop reached at 1 ps compared with the full drop."""
    t, m = np.asarray(t, float), np.asarray(m, float)
    q = m / m[0] if m[0] != 0 else m
    i = int(np.argmin(q))
    drop = 1 - q[i]
    half = np.flatnonzero(1 - q >= 0.5 * drop)
    j1 = int(np.searchsorted(t, 1.0))
    return dict(m_min=float(q[i]), t_min=float(t[i]), t_half=float(t[half[0]]) if len(half) else np.nan,
                drop_1ps_fraction=float((1 - q[min(j1, len(q) - 1)]) / drop) if drop > 0 else np.nan)


def koopmans_type(features, tau_E_ps, factor=20.0):
    """Koopmans' classification from the simulated trace: type I (one step) when the magnetization reaches its
    minimum while the electrons are still hot, within factor x the electron-phonon time tau_E; type II (two steps)
    when the magnetization keeps falling long after the electrons and phonons have equilibrated."""
    return "I" if features["t_min"] < factor * tau_E_ps else "II"


def two_step_fit(t, m, t_max=None):
    """Double-exponential fit of the demagnetization 1 - m/m0 = A1 (1 - e^{-t/tau1}) + A2 (1 - e^{-t/tau2}) for
    0 <= t <= t_max (default: the time of the minimum), tau1 < tau2.  Returns dict(A1, tau1, A2, tau2)."""
    from scipy.optimize import curve_fit
    t, m = np.asarray(t, float), np.asarray(m, float)
    q = 1 - m / m[0]
    t_max = float(t[np.argmin(m)]) if t_max is None else t_max
    sel = (t >= 0) & (t <= t_max)

    def f(x, A1, l1, A2, l2):
        return A1 * (1 - np.exp(-x / np.exp(l1))) + A2 * (1 - np.exp(-x / np.exp(l2)))
    dq = float(q[sel].max())
    p0 = [0.5 * dq, np.log(0.1 * t_max + 1e-3), 0.5 * dq, np.log(0.5 * t_max + 1e-3)]
    p, _ = curve_fit(f, t[sel], q[sel], p0=p0, maxfev=20000)
    A1, t1, A2, t2 = p[0], np.exp(p[1]), p[2], np.exp(p[3])
    if t1 > t2:
        A1, t1, A2, t2 = A2, t2, A1, t1
    return dict(A1=float(A1), tau1=float(t1), A2=float(A2), tau2=float(t2))


def equilibrium_energy(mat, T0, T1):
    """Energy density (J/m^3) that brings electrons and phonons from T0 to the common temperature T1 (no heat sink):
    gamma_e (T1^2 - T0^2) / 2 + C_p (T1 - T0)."""
    return 0.5 * mat.gamma_e * (T1 ** 2 - T0 ** 2) + mat.C_p * (T1 - T0)


# ====================================================================== electron-phonon coupling estimate
def allen_g(gamma_e, lam_omega2_meV2):
    """Allen's high-temperature electron-phonon coupling G = 3 hbar gamma_e lambda<omega^2> / (pi k_B)
    (P. B. Allen, PRL 59, 1460 (1987); time_dependent.allen_coupling in SI), lambda<omega^2> in meV^2."""
    lw2 = lam_omega2_meV2 * MEV ** 2 / HBAR ** 2                    # rad^2 s^-2
    return 3 * HBAR * gamma_e * lw2 / (np.pi * KB)


def debye_lambda_omega2(lam, T_D):
    """lambda<omega^2> (meV^2) of a Debye Eliashberg function alpha^2F ~ omega^2 below k_B T_D with mass enhancement
    lam: lambda<omega^2> = lam (k_B T_D)^2 / 2."""
    return lam * (KB * T_D / MEV) ** 2 / 2
