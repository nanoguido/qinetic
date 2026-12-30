"""
3-omega measurement of the thermal conductivity of a substrate (D. G. Cahill, Rev. Sci. Instrum. 61, 802 (1990)):
a metal line (half-width b, length l, resistance R0, temperature coefficient dR/dT) on the substrate carries the
current I(t) = I0 cos(omega t).  The Joule power oscillates at 2 omega, the line temperature follows at 2 omega, its
resistance too, and the voltage acquires a 3 omega component that measures the temperature oscillation.

SI units throughout: m, s, W, K, V, A; omega is the angular frequency of the CURRENT (rad/s).

LINE HEATER (Cahill 1990, Eq. 1; semi-infinite isotropic substrate, heater of negligible heat capacity)
    Delta T(2 omega) = (P / (l pi kappa)) int_0^inf sin^2(k b) / ((k b)^2 sqrt(k^2 + q^2)) dk,
    q = sqrt(2 i omega / D)  (1/|q| the thermal penetration depth, D = kappa / C the diffusivity),
with P = I0^2 R0 / 2 the amplitude of the 2 omega power (= the rms power).  For b |q| << 1 (penetration depth much
longer than the heater width) the in-phase part is linear in ln(omega):
    Re Delta T = (P / (l pi kappa)) [ (1/2) ln(D / b^2) - (1/2) ln(2 omega) + eta ],   Im Delta T = -P / (4 l kappa),
so the SLOPE gives kappa without knowing D:  kappa = -(P / (2 pi l)) / (d Re Delta T / d ln omega).
3 omega voltage (amplitudes):  R(t) = R0 + (dR/dT) Re[Delta T e^{2 i omega t}],  V(t) = I(t) R(t)
    V_3omega = (I0 / 2) (dR/dT) Delta T(2 omega),
and in Cahill's rms form  kappa = V^3 ln(f2/f1) (dR/dT) / (4 pi l R0^2 (V_3,1 - V_3,2))  (rms V, V_3; the slope
formula below, tested to be the same).

SUBSTRATE CONDUCTIVITY FROM THE ENGINE (Debye-Callaway models through engines.phonon_scattering)
-------------------------------------------------------------------------------------------------
Isotropic Debye branches s (velocity v_s) are sampled as phonon States (Fibonacci directions x radial midpoints up to
the branch cut-off k_s, weight d^3k/(2 pi)^3, energies in kelvin: E = hbar v k / k_B) and passed to
phonon_scattering.thermal_conductivity ('rta' or 'callaway').  The engine returns sum_l m_l (E/T)^2 n(n+1) v_a psi_b;
times k_B this is kappa in W/(m K).  kappa_debye_closed_form is the same model as an independent radial integral.

Two material models (DebyeSolid.model):

'mhs'  D. T. Morelli, J. P. Heremans and G. A. Slack, PRB 66, 195304 (2002) (MHS), the cards SILICON, GERMANIUM,
       DIAMOND and GAN (every number from their Tables I-III; see each card's `sources`):
  * one longitudinal and two transverse branches, each linear, omega = v_s k, up to its own Debye temperature
    theta_s (MHS Table I, from the zone-boundary frequency): k_s = k_B theta_s / (hbar v_s);
  * Umklapp (MHS Eqs. 9-12):   1/tau_U = B_U omega^2 T exp(-theta_s / 3T),     B_U = hbar gamma_s^2 / (M v_s^2 theta_s);
  * normal processes (MHS Eqs. 18, 20):  LA  1/tau_N = B_N^L omega^2 T^3,  B_N^L = k_B^3 gamma_L^2 V / (M hbar^2 v_L^5),
                                         TA  1/tau_N = B_N^T omega T^4,    B_N^T = k_B^4 gamma_T^2 V / (M hbar^3 v_T^5);
  * isotopes (MHS Eq. 14, Klemens):  1/tau_I = V Gamma omega^4 / (4 pi v_s^3),  Gamma = sum_i c_i (1 - m_i/mbar)^2
    (MHS Eq. 15; binary compounds MHS Eq. 16, gamma_compound);
  * boundaries (MHS Eq. 17):  1/tau_B = v_s / d, d the effective sample diameter of MHS Table III (L_boundary);
  * Callaway per branch (MHS Eqs. 1-4): kappa = kappa_L + 2 kappa_T, each branch with its own drift term
    kappa_2 = (1/3) C T^3 [int tau_C/tau_N ...]^2 / int tau_C/(tau_N tau_R) ...  (the engine's 'callaway' run on the
    states of one branch at a time, drift='branch').
  V is the volume per atom and M the average atomic mass.  coefficients='gamma' (default) builds B_U and B_N from the
  Grueneisen parameters of MHS Table III; coefficients='table' takes the coefficients printed in that table (for Si
  LA, C TA and GaN TA the printed numbers correspond to slightly different gamma, see the cards).

'debye' (the earlier card, kept for comparison): every branch linear up to k_D (6 pi^2 n = k_D^3), Umklapp in the
  same Slack form with theta_s = hbar v_s k_D / k_B, isotopes in Tamura's form (PRB 27, 858 (1983))
  1/tau = (V g / (12 pi)) omega^4 sum_s 1/v_s^3, no normal processes.

Extra resistive rates (dislocations, ...) enter as extra={name: f(omega, s)} (omega in rad/s, s the branch index or an
array of them; 1/s), in the engine and in the closed form alike.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from ..units import KB, HBAR

AMU = 1.66053906660e-27          # kg

__all__ = ["LineHeater", "delta_T_line", "v3omega", "kappa_from_slope", "kappa_cahill_rms", "frequency_sweep",
           "DebyeBranch", "DebyeSolid", "SILICON", "GERMANIUM", "DIAMOND", "GAN", "SILICON_DEBYE",
           "gamma_compound", "branch_rates", "debye_states", "kappa_debye", "kappa_debye_closed_form",
           "kappa_branches_closed_form"]


# ====================================================================== the measurement
@dataclass
class LineHeater:
    """Metal line on the substrate: half-width b (m), length l (m), resistance R0 (Ohm), dR/dT (Ohm/K)."""
    b: float = 5e-6
    l: float = 1e-3
    R0: float = 20.0
    dRdT: float = 0.05


def delta_T_line(omega, P, kappa, D, b, l):
    """Complex temperature oscillation Delta T(2 omega) (K) of a line heater (Cahill 1990, Eq. 1).  omega: current
    angular frequency (rad/s; array), P: 2 omega power amplitude (W), kappa (W/m/K), D (m^2/s), b, l (m)."""
    from scipy.integrate import quad
    out = []
    for w in np.atleast_1d(np.asarray(omega, float)):
        qb2 = 2j * w / D * b * b                            # (q b)^2
        f = lambda x: np.sin(x) ** 2 / (x * x * np.sqrt(x * x + qb2)) if x > 0 else 1.0 / np.sqrt(qb2)
        X = 64 * math.pi                                     # integrate period by period (oscillatory sin^2)
        edges = np.arange(0.0, X + 1e-9, math.pi)
        re = sum(quad(lambda x: f(x).real, a, b, limit=100)[0] for a, b in zip(edges[:-1], edges[1:]))
        im = sum(quad(lambda x: f(x).imag, a, b, limit=100)[0] for a, b in zip(edges[:-1], edges[1:]))
        tail = 0.25 / X ** 2                                 # int_X^inf sin^2 x / x^3 dx (average 1/2) for x >> |qb|
        out.append(re + tail + 1j * im)
    return P / (l * math.pi * kappa) * np.array(out)


def v3omega(I0, heater, dT):
    """3 omega voltage amplitude (complex, V) for the current amplitude I0 (A) and Delta T(2 omega) (K)."""
    return 0.5 * I0 * heater.dRdT * np.asarray(dT)


def frequency_sweep(freqs_hz, I0, heater, kappa, C):
    """Simulated lock-in data: f (Hz, current frequency), Delta T(2 omega), V_1omega, V_3omega (amplitudes).
    kappa (W/m/K) and the volumetric heat capacity C (J/m^3/K) of the substrate."""
    f = np.asarray(freqs_hz, float)
    P = 0.5 * I0 ** 2 * heater.R0
    dT = delta_T_line(2 * np.pi * f, P, kappa, kappa / C, heater.b, heater.l)
    return dict(f=f, P=P, dT=dT, V1=I0 * heater.R0, V3=v3omega(I0, heater, dT))


def kappa_from_slope(freqs_hz, V3, I0, heater):
    """Slope method: kappa = -(P / 2 pi l) / (d Re Delta T / d ln omega), Re Delta T = 2 Re V3 / (I0 dR/dT)
    (least-squares slope over the given points)."""
    x = np.log(2 * np.pi * np.asarray(freqs_hz, float))
    y = 2 * np.real(V3) / (I0 * heater.dRdT)
    s = np.polyfit(x, y, 1)[0]
    P = 0.5 * I0 ** 2 * heater.R0
    return -P / (2 * math.pi * heater.l * s)


def kappa_cahill_rms(V_rms, f1, f2, V3_1_rms, V3_2_rms, heater):
    """Cahill's two-frequency formula in rms quantities: kappa = V^3 ln(f2/f1) (dR/dT) / (4 pi l R^2 (V3,1 - V3,2))."""
    return V_rms ** 3 * math.log(f2 / f1) * heater.dRdT / (4 * math.pi * heater.l * heater.R0 ** 2
                                                            * (V3_1_rms - V3_2_rms))




# ====================================================================== the substrate: Debye-Callaway through the engine
@dataclass
class DebyeBranch:
    name: str                    # 'LA', 'TA1', ... (a name starting with 'L' is longitudinal)
    v: float                     # m/s
    gamma: float                 # Grueneisen parameter of the Umklapp (and, in 'mhs', normal) rate
    theta: float = None          # K: branch Debye temperature (cut-off k_B theta / hbar v); None: k_D
    B_U: float = None            # s/K: published Umklapp coefficient (used with coefficients='table')
    B_N: float = None            # published normal coefficient: s K^-3 (LA), K^-4 (TA)

    @property
    def longitudinal(self):
        return self.name.upper().startswith("L")


@dataclass
class DebyeSolid:
    name: str
    n_atoms: float               # atoms per m^3
    mbar_amu: float              # average atomic mass
    branches: tuple
    isotope_masses: tuple = ()   # amu
    isotope_abundances: tuple = ()
    C: float = None              # volumetric heat capacity (J/m^3/K) used for D = kappa / C in the 3 omega formula
    sources: dict = field(default_factory=dict)
    model: str = "debye"         # 'debye' or 'mhs' (module text)
    Gamma: float = None          # mass-variance parameter, if not computed from the isotopes (compounds)
    L_boundary: float = None     # m: effective sample diameter d (MHS Table III); None: no boundary scattering
    coefficients: str = "gamma"  # 'gamma' (MHS Eqs. 11b, 12b, 20) or 'table' (B_U, B_N of the branches)

    @property
    def k_D(self):
        return (6 * math.pi ** 2 * self.n_atoms) ** (1 / 3)

    @property
    def V(self):
        """Volume per atom (m^3)."""
        return 1.0 / self.n_atoms

    @property
    def M(self):
        """Average atomic mass (kg)."""
        return self.mbar_amu * AMU

    def theta(self, br):
        """Debye temperature of the branch (K): its own theta ('mhs' cards) or hbar v k_D / k_B."""
        return br.theta if br.theta is not None else HBAR * br.v * self.k_D / KB

    def k_max(self, br):
        """Cut-off wave number of the branch (1/m)."""
        return KB * br.theta / (HBAR * br.v) if br.theta is not None else self.k_D

    def isotope_g(self):
        if self.Gamma is not None:
            return float(self.Gamma)
        if not self.isotope_masses:
            return 0.0
        from ..engines.phonon_scattering import isotope_g
        return isotope_g(self.isotope_masses, self.isotope_abundances)

    def B_U(self, br):
        """Umklapp coefficient (s/K): hbar gamma^2 / (M v^2 theta) (MHS Eqs. 10, 11b, 12b), or the table value."""
        if self.coefficients == "table" and br.B_U is not None:
            return br.B_U
        return HBAR * br.gamma ** 2 / (self.M * br.v ** 2 * self.theta(br))

    def B_N(self, br):
        """Normal coefficient (MHS Eq. 20): LA k_B^3 gamma^2 V / (M hbar^2 v^5) (s K^-3, rate B_N omega^2 T^3);
        TA k_B^4 gamma^2 V / (M hbar^3 v^5) (K^-4, rate B_N omega T^4).  Or the table value."""
        if self.coefficients == "table" and br.B_N is not None:
            return br.B_N
        if br.longitudinal:
            return KB ** 3 * br.gamma ** 2 * self.V / (self.M * HBAR ** 2 * br.v ** 5)
        return KB ** 4 * br.gamma ** 2 * self.V / (self.M * HBAR ** 3 * br.v ** 5)

    def with_(self, **kw):
        """A copy with some fields changed (e.g. Gamma=0.0 for an isotopically pure crystal)."""
        from dataclasses import replace
        return replace(self, **kw)


def gamma_compound(MA, GA, MB, GB):
    """Mass-variance parameter of a binary compound AB (MHS Eq. 16):
    Gamma(AB) = 2 [ (MA/(MA+MB))^2 Gamma(A) + (MB/(MA+MB))^2 Gamma(B) ]."""
    s = MA + MB
    return 2 * ((MA / s) ** 2 * GA + (MB / s) ** 2 * GB)


def _isotopes(masses, abundances):
    from ..engines.phonon_scattering import isotope_g
    return isotope_g(masses, abundances)


# Morelli-Heremans-Slack cards.  Table I: v_T, v_L, theta_T, theta_L; Table II: natural isotope compositions (in %,
# normalized here) and Gamma; Table III: gamma_L, gamma_T, (B_U)_T,L, (B_N)_T,L and the effective diameter d.
# Isotope masses: AME/IUPAC atomic masses.  Atom densities and the heat capacity C (3 omega only): see `sources`.
_MHS = "Morelli, Heremans and Slack, PRB 66, 195304 (2002)"
SILICON = DebyeSolid(
    "Si", n_atoms=5e28, mbar_amu=28.0855, model="mhs", L_boundary=4e-3,
    branches=(DebyeBranch("LA", 8430.0, 1.1, theta=586.0, B_U=5.5e-20, B_N=2.4e-24),
              DebyeBranch("TA1", 5840.0, 0.6, theta=240.0, B_U=1.0e-19, B_N=7.1e-13),
              DebyeBranch("TA2", 5840.0, 0.6, theta=240.0, B_U=1.0e-19, B_N=7.1e-13)),
    isotope_masses=(27.97693, 28.97649, 29.97377), isotope_abundances=(92.2, 4.7, 3.1),
    C=0.7e3 * 2329.0,
    sources=dict(v_theta=_MHS + ", Table I", gamma_d_coefficients=_MHS + ", Table III (natural Si, d = 4 mm)",
                 isotopes=_MHS + ", Table II (Gamma = 2.0e-4)",
                 n_atoms="Ioffe database, Si basic parameters (5e22 cm^-3)",
                 C="Ioffe database, Si thermal properties (0.7 J/g/K) x density 2.329 g/cm^3",
                 note="Table III prints (B_U)_L = 5.5e-20 s/K and (B_N)_L = 2.4e-24 s/K^3, which follow from "
                      "Eqs. 11b and 20a with gamma_L = 1.0; with the tabulated gamma_L = 1.1 they are 1.21 x larger"))
GERMANIUM = DebyeSolid(
    "Ge", n_atoms=4.42e28, mbar_amu=72.630, model="mhs", L_boundary=4e-3,
    branches=(DebyeBranch("LA", 4920.0, 1.1, theta=333.0, B_U=1.3e-19, B_N=1.9e-23),
              DebyeBranch("TA1", 3540.0, 0.6, theta=150.0, B_U=1.6e-19, B_N=3.7e-12),
              DebyeBranch("TA2", 3540.0, 0.6, theta=150.0, B_U=1.6e-19, B_N=3.7e-12)),
    isotope_masses=(69.92425, 71.92208, 72.92346, 73.92118, 75.92140),
    isotope_abundances=(20.5, 27.4, 7.8, 36.5, 7.8),
    sources=dict(v_theta=_MHS + ", Table I", gamma_d_coefficients=_MHS + ", Table III",
                 isotopes=_MHS + ", Table II (Gamma = 6.08e-4)",
                 n_atoms="Ioffe database, Ge basic parameters (4.42e22 cm^-3)"))
DIAMOND = DebyeSolid(
    "C", n_atoms=8 / 3.567e-10 ** 3, mbar_amu=12.011, model="mhs", L_boundary=0.55e-3,
    branches=(DebyeBranch("LA", 17500.0, 1.0, theta=1820.0, B_U=9.6e-21, B_N=4.1e-26),
              DebyeBranch("TA1", 12800.0, 0.9, theta=1233.0, B_U=2.7e-20, B_N=2.5e-14),
              DebyeBranch("TA2", 12800.0, 0.9, theta=1233.0, B_U=2.7e-20, B_N=2.5e-14)),
    isotope_masses=(12.0, 13.00335), isotope_abundances=(98.9, 1.1),
    sources=dict(v_theta=_MHS + ", Table I", gamma_d_coefficients=_MHS + ", Table III",
                 isotopes=_MHS + ", Table II (Gamma = 0.75e-4)",
                 n_atoms="8 atoms per cubic cell, a = 3.567 A (Ioffe database, diamond)",
                 note="Table III prints (B_U)_T = 2.7e-20 s/K and (B_N)_T = 2.5e-14 K^-4, which follow from "
                      "Eqs. 12b and 20b with gamma_T = 1.0 rather than the tabulated 0.9"))
_G_GA = _isotopes((68.92557, 70.92470), (60.1, 39.9))
_G_N = _isotopes((14.00307, 15.00011), (99.63, 0.37))
GAN = DebyeSolid(
    "GaN", n_atoms=4 / (math.sqrt(3) / 2 * 3.189e-10 ** 2 * 5.185e-10), mbar_amu=(69.723 + 14.007) / 2,
    model="mhs", L_boundary=0.8e-3,
    branches=(DebyeBranch("LA", 7960.0, 1.0, theta=434.0, B_U=5.5e-20, B_N=1.2e-24),
              DebyeBranch("TA1", 4130.0, 0.7, theta=301.0, B_U=1.1e-19, B_N=1.5e-12),
              DebyeBranch("TA2", 4130.0, 0.7, theta=301.0, B_U=1.1e-19, B_N=1.5e-12)),
    Gamma=gamma_compound(69.723, _G_GA, 14.007, _G_N),
    sources=dict(v_theta=_MHS + ", Table I (theta_T, f_T: average of the two TA modes along Gamma-M)",
                 gamma_d_coefficients=_MHS + ", Table III",
                 isotopes=_MHS + ", Table II compositions, Eq. 16 (Gamma = 2.74e-4)",
                 n_atoms="wurtzite, 4 atoms in a cell of a = 3.189 A, c = 5.185 A (Ioffe database, GaN)",
                 note="Table III prints (B_U)_T = 1.1e-19 s/K and (B_N)_T = 1.5e-12 K^-4, which follow from "
                      "Eqs. 12b and 20b with gamma_T ~ 0.6 rather than the tabulated 0.7"))

# The card used before v1.1 (every branch linear to k_D, gamma = 1, Tamura isotopes, no normal processes): kept to
# show what the MHS model changes (it gives kappa(Si, 300 K) ~ 750 W/mK).
SILICON_DEBYE = DebyeSolid(
    "Si (single-cutoff Debye)", n_atoms=5e28, mbar_amu=28.0855,
    branches=(DebyeBranch("LA", 8.43e3, 1.0), DebyeBranch("TA1", 5.84e3, 1.0), DebyeBranch("TA2", 5.84e3, 1.0)),
    isotope_masses=(27.97693, 28.97649, 29.97377), isotope_abundances=(0.92223, 0.04685, 0.03092),
    C=0.7e3 * 2329.0,
    sources=dict(v="Ioffe database, Si mechanical properties ([100] sound velocities)",
                 gamma="1.0 for every branch: a choice of this card, not taken from a paper"))


def branch_rates(solid, s, omega, T, L_boundary=None, extra=None):
    """{channel: 1/tau (1/s)} of branch s (an index, or an integer array matching omega) at angular frequencies
    omega (rad/s) and temperature T (K).  'mhs': isotopes, umklapp, normal, boundary; 'debye': isotopes (Tamura),
    umklapp, boundary.  extra: {name: f(omega, s)}."""
    om = np.asarray(omega, float)
    s = np.asarray(s, int)
    brs = solid.branches
    v = np.array([b.v for b in brs])[s]
    th = np.array([solid.theta(b) for b in brs])[s]
    BU = np.array([solid.B_U(b) for b in brs])[s]
    g = solid.isotope_g()
    out = {"umklapp": BU * om ** 2 * T * np.exp(-th / (3 * T))}
    if solid.model == "mhs":
        out["isotopes"] = solid.V * g * om ** 4 / (4 * math.pi * v ** 3)
        BN = np.array([solid.B_N(b) for b in brs])[s]
        lon = np.array([b.longitudinal for b in brs])[s]
        out["normal"] = np.where(lon, BN * om ** 2 * T ** 3, BN * om * T ** 4)
    elif solid.model == "debye":
        inv_v3 = sum(1.0 / b.v ** 3 for b in brs)
        out["isotopes"] = solid.V * g / (12 * math.pi) * om ** 4 * inv_v3 + 0 * v
    else:
        raise ValueError("model must be 'mhs' or 'debye'")
    if L_boundary and math.isfinite(L_boundary):
        out["boundary"] = v / L_boundary + 0 * om
    for name, f in (extra or {}).items():
        out[name] = np.asarray(f(om, s), float) + 0 * om
    return out


class _RateChannel:
    """A channel of rates(states) for phonon_scattering.thermal_conductivity (rates in 1/s)."""

    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def rates(self, states):
        return self.fn(states)


def _fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = math.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def debye_states(solid, n_k=120, n_dir=146, branches=None):
    """lifetimes.States of the isotropic Debye branches (E in kelvin, v in m/s, k and q in 1/m, weights m in m^-3);
    radial midpoints up to the cut-off of each branch (solid.k_max).  branches: the indices to include (all)."""
    from ..engines.lifetimes import States
    dirs = _fibonacci_sphere(n_dir)
    K, E, V, M, B = [], [], [], [], []
    for s, br in enumerate(solid.branches):
        if branches is not None and s not in branches:
            continue
        km = solid.k_max(br)
        kr = (np.arange(n_k) + 0.5) / n_k * km
        wk = 4 * math.pi * kr ** 2 * (km / n_k) / (2 * math.pi) ** 3 / n_dir
        kv = (kr[:, None, None] * dirs[None]).reshape(-1, 3)
        K.append(kv); V.append(np.repeat(br.v * dirs[None], n_k, 0).reshape(-1, 3))
        E.append(np.repeat(HBAR * br.v * kr / KB, n_dir)); M.append(np.repeat(wk, n_dir))
        B.append(np.full(n_k * n_dir, s))
    k = np.concatenate(K)
    P = len(k)
    st = States(k=k, band=np.concatenate(B), E=np.concatenate(E), v=np.concatenate(V), u=np.ones((P, 1)), w=None,
                R=None, r=np.zeros((P, 2)), m=np.concatenate(M), stats="bose", mode="shell")
    st.q = k
    return st


def _boundary(solid, L_boundary):
    return solid.L_boundary if L_boundary is None else L_boundary


def _channels(solid, T, L_boundary=None, extra=None):
    """Scattering channels of the Debye solid at temperature T (K) for the engine (rates in 1/s)."""
    names = branch_rates(solid, 0, 1.0, T, L_boundary, extra).keys()

    def make(name):
        return _RateChannel(name, lambda st: branch_rates(solid, st.band, st.E * KB / HBAR, T, L_boundary,
                                                          extra)[name])
    return {n: make(n) for n in names}


def kappa_debye(solid, T, method="rta", L_boundary=None, n_k=120, n_dir=146, states=None, extra=None, drift=None):
    """kappa_xx (W/m/K) of the Debye solid at T (K) from phonon_scattering.thermal_conductivity (isotropic: the
    trace / 3 is returned).  method 'rta' (normal processes counted as resistive) or 'callaway'.
    L_boundary: None takes solid.L_boundary; math.inf removes boundary scattering.  extra: {name: f(omega, s)}.
    drift: 'branch' (one Callaway drift per branch, MHS Eqs. 3-4; default for 'mhs' cards) or 'common' (one drift
    for all branches: the engine's Callaway on all states at once)."""
    from ..engines.phonon_scattering import thermal_conductivity
    L = _boundary(solid, L_boundary)
    ch = _channels(solid, T, L, extra)
    drift = drift or ("branch" if solid.model == "mhs" else "common")
    if method == "callaway" and drift == "branch" and states is None:
        tot = 0.0
        for s in range(len(solid.branches)):
            st = debye_states(solid, n_k, n_dir, branches=[s])
            tot += float(np.trace(thermal_conductivity(st, ch, T, method="callaway")))
        return KB * tot / 3.0
    st = debye_states(solid, n_k, n_dir) if states is None else states
    K = thermal_conductivity(st, ch, T, method=method)
    return KB * float(np.trace(K)) / 3.0


def kappa_branches_closed_form(solid, T, L_boundary=None, n=4000, method="callaway", extra=None):
    """Independent radial integrals, branch by branch (W/m/K): with c(x) = k_B x^2 e^x / (e^x - 1)^2 and
    <f> = int_0^{k_s} k^2 dk / (2 pi^2) c v_s^2 f / 3,
        kappa_1 = <tau_C>,   kappa_2 = <tau_C / tau_N>^2 / <tau_C / (tau_N tau_R)>   (MHS Eqs. 3-4 in k),
    tau_C^-1 = tau_N^-1 + tau_R^-1.  method 'rta': kappa_1 only.  Returns the list of (kappa_1, kappa_2)."""
    L = _boundary(solid, L_boundary)
    out = []
    for s, br in enumerate(solid.branches):
        km = solid.k_max(br)
        k = (np.arange(n) + 0.5) / n * km
        om = br.v * k
        r = branch_rates(solid, s, om, T, L, extra)
        rN = r.get("normal", 0 * om)
        rR = sum(val for name, val in r.items() if name != "normal")
        tC = 1.0 / (rN + rR)
        x = HBAR * om / (KB * T)
        w = k ** 2 / (2 * math.pi ** 2) * KB * x * x * np.exp(-x) / (-np.expm1(-x)) ** 2 * br.v ** 2 / 3 * km / n
        k1 = float(np.sum(w * tC))
        k2 = 0.0
        if method == "callaway" and np.any(rN > 0):
            k2 = float(np.sum(w * tC * rN)) ** 2 / float(np.sum(w * tC * rN * rR))
        out.append((k1, k2))
    return out


def kappa_debye_closed_form(solid, T, L_boundary=None, n=4000, method="rta", extra=None):
    """Independent radial integral of kappa_debye (W/m/K): the sum over branches of kappa_branches_closed_form
    (method 'rta': kappa_1; 'callaway': kappa_1 + kappa_2 per branch, i.e. drift='branch')."""
    return sum(a + b for a, b in kappa_branches_closed_form(solid, T, L_boundary, n, method, extra))
