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
contains the Elliott-Yafet spin-flip probability a_sf.  By default the spin energy is not fed back into the
electrons (as in the paper).  Demagnetization time tau_M ~ 1 / R (the ratio of the spin-flip rate to the electron-phonon
equilibration rate decides the shape): type I (Ni, Co: R ~ 20 ps^-1, demagnetization within ~0.1 ps, recovery with
the electron-phonon equilibration) and type II (Gd: R ~ 0.1 ps^-1, a fast first step while T_e is hot, then a slow
second step over tens of ps at T_e ~ T_p), Koopmans' classification.

Refined M3TM (options of m3tm; T. Roth et al., PRX 2, 021006 (2012) refit C_e and a_sf for Ni):
  * Ce(T_e), Cp(T_p): temperature-dependent heat capacities (callables), e.g. the DFT tables of Z. Lin, L. V.
    Zhigilei and V. Celli, PRB 77, 075133 (2008) (lin2008_table: C_e and G of Ni and bcc Fe up to 10^4 K);
  * g_ep(T_e): R follows the coupling (R is proportional to a_sf g_ep): R -> R g_ep(T_e) / Material.g_ep, and
    a_sf: R -> R a_sf / Material.a_sf;
  * spin_heat: the electrons pay the spin energy, d(E_e)/dt gets - dE_s/dt with the mean-field spin energy
    E_s = -(3/2) n_at k_B T_C S m^2 / (S + 1) (energy conservation of electrons + phonons + spins; tested);
  * weiss_spin_heat_capacity, debye_heat_capacity: C_s(T) = dE_s/dT of the Weiss magnet, Debye C_l(T).

3TM (E. Beaurepaire, J.-C. Merle, A. Daunois and J.-Y. Bigot, PRL 76, 4250 (1996))
---------------------------------------------------------------------------------
Electrons, spins and lattice with heat capacities C_e = gamma_e T_e, C_s, C_l and couplings G_el, G_es, G_sl
(time_dependent.three_temperature in SI units); the magnetization follows the spin temperature through the
equilibrium M(T_s) (here the Weiss S = 1/2 curve, an assumption of this module).  BEAUREPAIRE_NI holds the
parameters of the paper (gamma_e = 6e3 J m^-3 K^-2, C_l = 2.2e6 J m^-3 K^-1, G_el = 8e17, G_es = 6e17,
G_sl = 3e16 W m^-3 K^-1, T_e max 675 K); its C_s(T_s) (measured specific heat minus the linear parts) is not
tabulated there: beaurepaire_3tm uses the Weiss C_s(T_s) of the Ni atoms or a constant (the minimum then falls at
3.8 ps or, for 2e5 J m^-3 K^-1, 1.0 ps, around the measured 2 ps).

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

# Beaurepaire's 3TM of Ni, every number from the paper (E. Beaurepaire et al., PRL 76, 4250 (1996), p. 4252):
#   C_e = gamma T_e with an effective gamma = 6e3 J m^-3 K^-2; C_l = C(300 K) - C_e(300 K) = 2.2e6 J m^-3 K^-1
#   (constant); G_el = 8e17, G_es = 6e17, G_sl = 0.3e17 W m^-3 K^-1; T_C = 631 K; Gaussian pulses of 100 fs in the
#   simulation (60 fs in the experiment); the source P(t) adjusted to the measured maximum T_e = 675 K.
#   C_s(T_s): "obtained from the total specific heat C by subtracting the linear contribution" (a measured curve,
#   maximum at T_C, not tabulated in the paper): beaurepaire_3tm uses the Weiss S = 1/2 spin heat capacity of the
#   Ni atom density (weiss_spin_heat_capacity, an assumption of this module) or a constant.
#   Measured (Figs. 2, 3a; 22 nm film, 7 mJ/cm^2): T_e peaks at 675 K and saturates at 550 K; T_s rises during the
#   first picosecond to a broad maximum of 580 K around 2 ps (the magnetization minimum), then follows T_e.
# C_s = 2e5 J m^-3 K^-1 (constant) is the value of Supp. Table I of arXiv:2005.03493 (kept as the 'constant' option);
# t_min_ps: the time of the magnetization minimum.
BEAUREPAIRE_NI = dict(gamma_e=6e3, C_l=2.2e6, G_el=8e17, G_es=6e17, G_sl=3e16, T_C=631.0, T0=300.0, fwhm_ps=0.1,
                      thickness=22e-9, Te_max=675.0, Te_plateau=550.0, Ts_max=580.0, t_min_ps=2.0, C_s=2e5,
                      fluence=70.0,
                      source="Beaurepaire et al., PRL 76, 4250 (1996): parameters p. 4252, data Figs. 2 and 3(a)")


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
         rtol=1e-8, atol=1e-10, Ce=None, g_ep=None, Cp=None, spin_heat=False, a_sf=None):
    """M3TM of material mat after a pulse (module text).  t_ps: output times (ps, increasing, may start before the
    pulse); energy_density: absorbed J/m^3; T0: initial temperature (K) of electrons, phonons and spins (m(0) =
    weiss_m(T0)).  Returns dict(t, Te, Tp, m).
    Refinements (all off by default: Koopmans et al. 2010; module text, REFINED M3TM):
      Ce        callable C_e(T_e) (J m^-3 K^-1) instead of gamma_e T_e (e.g. lin2008_table('Ni', 'Ce'));
      g_ep      number or callable g(T_e) (W m^-3 K^-1) instead of mat.g_ep; R scales with it, R g(T_e)/mat.g_ep
                (R is proportional to g_ep: the spin flips are a fraction a_sf of the electron-phonon events);
      Cp        callable C_p(T_p) instead of the constant mat.C_p (e.g. debye_heat_capacity below T_D);
      a_sf      spin-flip probability replacing mat.a_sf in R = R_formula (R a_sf / mat.a_sf; e.g. Roth et al.: 0.08);
      spin_heat the energy of the spin flips is taken from (given to) the electrons: the mean-field spin energy
                E_s = -n_at (3/2) k_B T_C S m^2 / (S + 1) per volume (n_at = 1/V_at), so C_e dT_e/dt gets -dE_s/dt
                (the spin specific heat that Roth et al., PRX 2, 021006 (2012) restore near T_C)."""
    S = mat.S if S is None else S
    R = mat.R_ps()
    ms = _levels(S)
    m0 = float(weiss_m(T0, mat.T_C, S)[0])
    f0 = level_populations(m0, S, mat.T_C)
    T_amb = T0 if T_amb is None else T_amb
    g_fun = g_ep if callable(g_ep) else None
    g_const = (mat.g_ep if g_ep is None else float(g_ep)) if g_fun is None else None
    ce = Ce if Ce is not None else (lambda T: mat.gamma_e * T)
    cp = Cp if Cp is not None else (lambda T: mat.C_p)
    e_flip = 3 * KB * mat.T_C * S / (S + 1) / mat.V_at          # -dE_s/dt = e_flip m dm/dt  (J m^-3)

    def rhs(t, y):
        Te, Tp = y[0], y[1]
        f = y[2:]
        P = gaussian_power(t, energy_density, fwhm_ps, t0_ps) * PS
        g_si = g_fun(Te) if g_fun is not None else g_const
        Rt = R * g_si / mat.g_ep if (g_fun is not None or g_ep is not None) else R
        if a_sf is not None:
            Rt = Rt * a_sf / mat.a_sf
        g = g_si * PS                                      # J m^-3 K^-1 per ps
        df = spin_rates(f, S, mat.T_C, Rt, Te, Tp)
        dTe_num = g * (Tp - Te) + P
        if spin_heat:
            m = float(ms @ f) / S
            dTe_num += e_flip * m * float(ms @ df) / S        # electrons pay the energy of the flips
        dTe = dTe_num / ce(Te)
        dTp = g * (Te - Tp) / cp(Tp)
        if tau_D_ps:
            dTp -= (Tp - T_amb) / tau_D_ps
        return np.concatenate([[dTe, dTp], df])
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


# ====================================================================== temperature-dependent inputs
def weiss_spin_heat_capacity(T, T_C, n_at, S=0.5):
    """Mean-field (Weiss) spin heat capacity per volume (J m^-3 K^-1) of n_at spins S per m^3:
    C_s = dE_s/dT with E_s = -n_at (3/2) k_B T_C S m^2/(S + 1), m = weiss_m(T); dm/dT from implicit differentiation
    of m = B_S(x), x = 3 S T_C m/((S + 1) T); 0 above T_C (mean-field jump n_at k_B 5 S(S+1)/(2S^2 + 2S + 1) at T_C;
    3/2 n_at k_B for S = 1/2)."""
    T = np.atleast_1d(np.asarray(T, float))
    m = weiss_m(T, T_C, S)
    a = 3 * S * T_C / (S + 1)
    A, b = (2 * S + 1) / (2 * S), 1 / (2 * S)
    c1 = (A * A - b * b) / 3                               # B_S'(0) = (S + 1)/(3 S); a c1 = T_C
    out = np.zeros_like(T)
    for i, (x_T, mm) in enumerate(zip(T, m)):
        if mm <= 0 or x_T <= 0:
            continue
        x = a * mm / x_T
        if x < 1e-2:                                       # c1 - B'(x) by its series (no cancellation near T_C)
            dBm = (A ** 4 - b ** 4) * x * x / 15 - 2 * (A ** 6 - b ** 6) * x ** 4 / 189
        else:
            dBm = c1 - ((-A * A / np.sinh(A * x) ** 2 + b * b / np.sinh(b * x) ** 2) if x < 300 else 0.0)
        dB = c1 - dBm
        den = (x_T - T_C) / x_T + a * dBm / x_T            # 1 - a B'(x) / T, written without cancellation
        dmdT = -dB * a * mm / x_T ** 2 / den
        out[i] = -n_at * KB * a * mm * dmdT
    return out


def debye_heat_capacity(T, T_D, n_at, n_grid=400):
    """Debye lattice heat capacity per volume 9 n_at k_B (T/T_D)^3 int_0^{T_D/T} x^4 e^x/(e^x - 1)^2 dx
    (Kittel, Introduction to Solid State Physics, Ch. 5); -> 3 n_at k_B above T_D."""
    T = np.atleast_1d(np.asarray(T, float))
    out = np.empty_like(T)
    for i, x_T in enumerate(T):
        xD = T_D / x_T
        x = np.linspace(0.0, xD, n_grid + 1)[1:]
        y = x ** 4 * np.exp(-x) / (-np.expm1(-x)) ** 2
        integral = np.trapezoid(np.r_[0.0, y], np.r_[0.0, x]) if hasattr(np, "trapezoid") else \
            np.trapz(np.r_[0.0, y], np.r_[0.0, x])
        out[i] = 9 * n_at * KB * integral / xD ** 3
    return out


# Electron heat capacity C_e(T_e) and electron-phonon coupling G(T_e) from the electron density of states (DFT):
# Z. Lin, L. V. Zhigilei and V. Celli, PRB 77, 075133 (2008) (Ni: Fig. 5; method), tabulated by the Zhigilei group
# at https://compmat.org/electron-phonon-coupling/ (files G_Ni.dat, Ce_Ni.dat, G_Fe_BCC.dat, Ce_Fe_BCC.dat; there
# T_e in 10^4 K, G in 10^17 W m^-3 K^-1, C_e in 10^5 J m^-3 K^-1).  Subsample 300 K - 10^4 K reproduced below in
# those units (Ni at room temperature: G = 10.5e17, the measured value of the thermoreflectance experiments that
# Lin et al. use to fix lambda<omega^2>).  INPUTS from the literature, not fits.
_LIN_T = np.r_[np.arange(300.0, 2001.0, 100.0), np.arange(2300.0, 9801.0, 500.0)]
_LIN = {
    ("Ni", "G"): [10.594, 9.746, 8.9628, 8.2874, 7.6739, 7.1393, 6.6639, 6.2468, 5.8785, 5.5466, 5.2508, 4.9859,
                  4.751, 4.5348, 4.3415, 4.1648, 4.0027, 3.8559, 3.4788, 3.0141, 2.6793, 2.4282, 2.2312, 2.0742,
                  1.9445, 1.8365, 1.7445, 1.6649, 1.5953, 1.5336, 1.4785, 1.4289, 1.3837, 1.3426],
    ("Ni", "Ce"): [3.6886, 4.1433, 4.48, 4.6964, 4.8489, 4.9746, 5.0988, 5.2438, 5.3892, 5.5482, 5.7408, 5.9506,
                   6.1631, 6.3844, 6.6187, 6.8549, 7.1136, 7.3756, 8.1445, 9.452, 10.756, 12.04, 13.307, 14.492,
                   15.646, 16.71, 17.711, 18.654, 19.497, 20.308, 21.041, 21.695, 22.297, 22.861],
    ("Fe", "G"): [54.822, 55.131, 55.735, 56.429, 57.053, 57.469, 57.685, 57.64, 57.385, 56.976, 56.396, 55.723,
                  54.944, 54.119, 53.248, 52.348, 51.43, 50.505, 47.763, 43.486, 39.742, 36.527, 33.788, 31.457,
                  29.468, 27.763, 26.292, 25.011, 23.886, 22.889, 21.997, 21.192, 20.459, 19.788],
}
# bcc Fe C_e: its file has a slightly different temperature grid (K, 10^5 J m^-3 K^-1)
_LIN_FE_CE = ([300.0, 400.0, 498.6, 598.3, 698.0, 797.7, 897.4, 997.1, 1097.0, 1196.0, 1296.0, 1396.0, 1496.0,
               1595.0, 1695.0, 1795.0, 1894.0, 1994.0, 2293.0, 2792.0, 3290.0, 3789.0, 4288.0, 4786.0, 5285.0,
               5783.0, 6282.0, 6780.0, 7279.0, 7777.0, 8276.0, 8774.0, 9273.0, 9772.0],
              [3.5099, 4.7601, 6.1992, 7.3449, 8.4126, 9.3768, 10.233, 10.987, 11.649, 12.231, 12.744, 13.196,
               13.596, 13.95, 14.265, 14.545, 14.795, 15.019, 15.575, 16.283, 16.96, 17.771, 18.773, 19.949, 21.237,
               22.582, 23.891, 25.141, 26.291, 27.312, 28.218, 28.959, 29.601, 30.134])
LIN2008_SOURCE = ("Lin, Zhigilei and Celli, PRB 77, 075133 (2008); tables of https://compmat.org/electron-phonon-"
                  "coupling/ (Ni; bcc Fe from the same tabulation)")


def lin2008_table(element, quantity):
    """Callable of T_e (K): the electron-phonon coupling G(T_e) (W m^-3 K^-1, quantity 'G') or the electron heat
    capacity C_e(T_e) (J m^-3 K^-1, 'Ce') of 'Ni' or 'Fe' (bcc) from the tabulation of Lin et al. (2008)
    (LIN2008_SOURCE), linear interpolation in 300 K - 9800 K (constant outside)."""
    if element == "Fe" and quantity == "Ce":
        T, v = np.asarray(_LIN_FE_CE[0]), np.asarray(_LIN_FE_CE[1]) * 1e5
    else:
        T, v = _LIN_T, np.asarray(_LIN[(element, quantity)]) * (1e17 if quantity == "G" else 1e5)
    return lambda x: np.interp(x, T, v)


# ====================================================================== Beaurepaire et al. (1996), as published
def beaurepaire_3tm(t_ps, spin_heat="weiss", Te_max=None, params=None, S=0.5, rtol=1e-9, atol=1e-9):
    """Beaurepaire's 3TM of Ni with the parameters of the paper (BEAUREPAIRE_NI): the absorbed energy is adjusted,
    as in the paper, to the measured maximum electron temperature Te_max (675 K); C_s(T_s) is the Weiss spin heat
    capacity of the Ni atom density ('weiss', an assumption: the paper's measured C_s is not tabulated) or the
    constant BEAUREPAIRE_NI['C_s'] ('constant'); the magnetization follows weiss_m(T_s) (S = 1/2, T_C = 631 K).
    Returns dict(t, Te, Ts, Tl, m (= M(T_s)/M(T0)), E (absorbed J/m^3), features: Te_max, Ts_max, t_Ts_max,
    Te_end (last time), m_min, t_min)."""
    from scipy.optimize import brentq
    B = dict(BEAUREPAIRE_NI if params is None else params)
    Te_max = B["Te_max"] if Te_max is None else Te_max
    n_at = 4 / 3.524e-10 ** 3                                        # fcc Ni (Kittel)
    if spin_heat == "weiss":
        floor = 1e-3 * n_at * KB                                    # keeps C_s > 0 (T_s stays below T_C here)
        Cs = lambda T: max(float(weiss_spin_heat_capacity(T, B["T_C"], n_at, S)[0]), floor)
    elif spin_heat == "constant":
        Cs = B["C_s"]
    else:
        raise ValueError("spin_heat: 'weiss' or 'constant'")
    t = np.asarray(t_ps, float)
    t_pk = np.linspace(t[0], min(t[-1], 2.0), 801)

    def run(E, tt):
        return three_temperature_si(tt, B["gamma_e"], Cs, B["C_l"], B["G_el"], B["G_es"], B["G_sl"], E,
                                    B["fwhm_ps"], T0=B["T0"], rtol=rtol, atol=atol)
    E = brentq(lambda E: run(E, t_pk)["Te"].max() - Te_max, 1e7, 1e11, xtol=1e2, rtol=1e-10)
    s = run(E, t)
    m0 = float(weiss_m(B["T0"], B["T_C"], S)[0])
    m = weiss_m(s["Ts"], B["T_C"], S) / m0
    i = int(np.argmax(s["Ts"]))
    j = int(np.argmin(m))
    feat = dict(Te_max=float(s["Te"].max()), Ts_max=float(s["Ts"][i]), t_Ts_max=float(s["t"][i]),
                Te_end=float(s["Te"][-1]), m_min=float(m[j]), t_min=float(s["t"][j]))
    return dict(t=s["t"], Te=s["Te"], Ts=s["Ts"], Tl=s["Tl"], m=m, E=E, features=feat, params=B)
