"""
Spin and orbital pumping from a precessing ferromagnet into a normal metal, inverse spin and orbital Hall detection,
and the spin rectification background, as in the ferromagnetic-resonance experiment of Keller, Bose, Soya, Hauth,
Kammerbauer, Gupta, Hayashi, Kashiki, Jakob, Krishnia, Ando and Klaui, Nano Lett. 25, 13462 (2025) (NM(4 nm)/FM
strips, NM = Nb or Pt, FM = Ni or FeCoB, in the slot of a coplanar waveguide).

PHYSICS
-------
1. Pumping.  The precessing magnetization pumps the spin current j_s = (hbar g_r / 4 pi) <m x dm/dt> into the metal
   (Tserkovnyak, Brataas and Bauer, PRL 88, 117601 (2002); experiments.spin_pumping) and, through the spin-orbit
   coupling of the ferromagnet, an orbital angular momentum current j_L (orbital pumping: Go, Ando, Pezo, Bluegel,
   Manchon and Mokrousov, PRB 111, L140409 (2025); Han, Ko, Oh, Lee, Lee and Kim, PRL 134, 036305 (2025); observed
   by Hayashi, Go, Haku, Mokrousov and Ando, Nat. Electron. 7, 646 (2024)).  Go et al. find from first principles
   j_L / j_s = 5 % (Fe) to 15 % (Ni): the ratio follows the orbital-to-spin conversion of the ferromagnet (Onsager
   reciprocal of the orbital torque).  Here
        j_L = eta_L(t_F) j_s,   eta_L(t_F) = eta_L tanh(t_F / lambda_LF),
   eta_L the bulk ratio (input, Go et al. 2025) and lambda_LF the depth over which the ferromagnet converts (input;
   the long-range orbital torque of Ni, Hayashi et al., Commun. Phys. 6, 32 (2023), suggests several nm).
2. Detection.  In the metal (thickness t_N, conductivity sigma_N) both currents become charge currents, the spin one
   by the inverse spin Hall effect (theta_SH, spin diffusion length lambda_s), the orbital one by the inverse orbital
   Hall effect (theta_OH, orbital diffusion length lambda_L):
        <J_X> = (2e/hbar) theta_X j_X (lambda_X / t_N) tanh(t_N / 2 lambda_X)        (Mosendz et al., PRL 104, 046601
                                                                                     (2010), Eq. 10)
   and the open-circuit field along the strip, shunted by the ferromagnet (sigma_F t_F), is
        E = (<J_s> + <J_L>) t_N / (sigma_N t_N + sigma_F t_F),    V = E L sin phi.
   Nb and Pt have opposite spin Hall angles (Nb -0.87 %, Pt +2.1 %: Morota et al., PRB 83, 174405 (2011)) but
   orbital Hall conductivities of the same (positive) sign (Tanaka et al., PRB 77, 165117 (2008); Jo, Go and Lee,
   PRB 98, 214405 (2018); Salemi and Oppeneer, PRM 6, 095001 (2022)).  In Nb the small negative theta_SH competes with
   eta_L theta_OH: with a strong converter (Ni) the orbital term wins and the voltage has the sign of Pt, with a weak
   one (FeCoB) it has the sign of the spin Hall angle of Nb - the sign reversal of Keller et al.
   sign_reversal_window(nm, eta_strong, eta_weak) gives the range of the effective theta_OH for which this happens.
3. Rectification (experiments.spin_pumping, Harder, Gui and Hu, Phys. Rep. 661, 1 (2016)): the AMR of the strip
   mixes the precession with rf currents: the current the waveguide induces in the strip (V ~ sin 2phi) and the
   strip's own rf current, whose Oersted field and damping-like torque drive the precession ~ cos phi
   (V ~ cos phi sin 2phi).  Pumping by these weak drives is second order in them and neglected.
4. Separation (Keller et al. Eq. 1): symmetric/antisymmetric Lorentzian fit of every field sweep, then
   V_S(phi) = V_pump sin phi + V_AMR^ST-FMR cos phi sin 2phi + V_AMR^NL sin 2phi.  Both steps are linear in V, so a
   sum of channels separates exactly into the channels' own coefficients (tests).

FIRST-PRINCIPLES INPUT
----------------------
HallConductivities holds spin and orbital Hall conductivities (numbers, or tables vs Fermi energy from Wannier
interpolation / OrbiTrans-like codes, or computed with engines.torques), in (hbar/e)(Ohm cm)^-1, and converts them
to Hall angles theta = (2e/hbar) sigma_H / sigma_xx.  load_hall_table reads a text table (columns E, sigma_SH,
sigma_OH); hall_table_from_model computes one with engines.torques.

Units: SI; fields in Oe and gamma in rad/(s Oe) as in experiments.spin_pumping.
"""
import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import spin_pumping as SP
from ..units import HBAR, E_CHARGE

__all__ = ["NormalMetal", "Ferromagnet", "Stack", "HallConductivities", "load_hall_table", "hall_table_from_model",
           "orbital_ratio", "detected_current", "pumping_voltage", "sign_reversal_window", "simulate", "separate",
           "OE_PER_A_PER_M", "with_thickness"]

OE_PER_A_PER_M = 4 * math.pi / 1000.0          # 1 A/m = 4 pi / 1000 Oe


# ====================================================================================== materials
@dataclass
class NormalMetal:
    """Detector layer.  sigma (S/m), thickness (m), theta_SH, lambda_s (m), theta_OH (effective inverse orbital Hall
    angle, including the interface transparency for orbital currents), lambda_L (orbital diffusion length, m)."""
    name: str
    sigma: float
    thickness: float
    theta_SH: float
    lambda_s: float
    theta_OH: float = 0.0
    lambda_L: float = 5e-9


@dataclass
class Ferromagnet:
    """Precessing layer.  fourpiM (G), Ms (A/m), alpha0 (intrinsic Gilbert damping), sigma (S/m), thickness (m),
    amr (Delta R / R of the ferromagnet), eta_L (orbital / spin pumping ratio of a thick film; Go et al. 2025),
    lambda_LF (conversion depth, m), g_r (spin-mixing conductance, m^-2)."""
    name: str
    fourpiM: float
    Ms: float
    alpha0: float
    sigma: float
    thickness: float
    amr: float
    eta_L: float
    lambda_LF: float = 5e-9
    g_r: float = 2e19


@dataclass
class Stack:
    """NM/FM strip of width x length (m) in a waveguide at frequency f (Hz): out-of-plane rf field h_op (Oe);
    induced rf current I_nl (A, complex: phase relative to h_op); the strip's own rf current I_st (A, complex) with
    its Oersted field (NM share, sheet I/2w) and a damping-like effective field xi_dl (Oe per A, out of plane)."""
    nm: NormalMetal
    fm: Ferromagnet
    f: float = 8e9
    width: float = 8e-6
    length: float = 200e-6
    h_op: float = 1.0
    I_nl: complex = 0.0
    I_st: complex = 0.0
    xi_dl: float = 0.0

    @property
    def omega(self):
        return 2 * math.pi * self.f

    @property
    def alpha(self):
        return self.fm.alpha0 + SP.gilbert_enhancement(self.fm.g_r, self.fm.Ms, self.fm.thickness)

    @property
    def resonance(self):
        """(H_r, Delta H) in Oe: Kittel field of the in-plane film, half width alpha omega / gamma."""
        return SP.kittel_field(self.omega, self.fm.fourpiM), self.alpha * self.omega / SP.GAMMA_E

    @property
    def sheet_conductance(self):
        return self.nm.sigma * self.nm.thickness + self.fm.sigma * self.fm.thickness

    @property
    def resistance(self):
        return self.length / (self.width * self.sheet_conductance)

    @property
    def amr_resistance(self):
        """Delta R of the strip: the AMR of the ferromagnet weighted by its share of the current."""
        return self.fm.amr * self.resistance * self.fm.sigma * self.fm.thickness / self.sheet_conductance


# ====================================================================================== pumping and detection
def orbital_ratio(fm):
    """eta_L(t_F) = eta_L tanh(t_F / lambda_LF)."""
    return fm.eta_L * math.tanh(fm.thickness / fm.lambda_LF)


def detected_current(j, theta, lam, t):
    """Thickness-averaged charge current density (A/m^2) from an angular-momentum current j (J/m^2):
    (2e/hbar) theta j (lambda/t) tanh(t / 2 lambda)."""
    return 2 * E_CHARGE / HBAR * theta * j * lam / t * math.tanh(t / (2 * lam))


def pumping_voltage(stack, j_s):
    """Open-circuit voltage (V) at phi = 90 deg for the pumped spin current j_s (J/m^2): spin + orbital parts.
    Returns dict(total, spin, orbital, j_L)."""
    nm, fm = stack.nm, stack.fm
    jL = orbital_ratio(fm) * j_s
    Js = detected_current(j_s, nm.theta_SH, nm.lambda_s, nm.thickness)
    JL = detected_current(jL, nm.theta_OH, nm.lambda_L, nm.thickness)
    k = nm.thickness / stack.sheet_conductance * stack.length
    return dict(total=(Js + JL) * k, spin=Js * k, orbital=JL * k, j_L=jL)


def sign_reversal_window(nm, eta_strong, eta_weak):
    """Range of theta_OH for which theta_SH f_s + eta theta_OH f_L changes sign between eta_strong and eta_weak
    (f_X = lambda_X tanh(t_N / 2 lambda_X)): (-theta_SH f_s / (eta_strong f_L), -theta_SH f_s / (eta_weak f_L))."""
    fs = nm.lambda_s * math.tanh(nm.thickness / (2 * nm.lambda_s))
    fL = nm.lambda_L * math.tanh(nm.thickness / (2 * nm.lambda_L))
    lo, hi = -nm.theta_SH * fs / (eta_strong * fL), -nm.theta_SH * fs / (eta_weak * fL)
    return (min(lo, hi), max(lo, hi))


# ====================================================================================== field sweeps
def simulate(stack, phis, n_field=241, span=8.0):
    """Field sweeps V(H) at every in-plane angle phi (rad, from the strip axis): channels 'pump', 'amr_nl',
    'amr_st_fmr' and their sum.  Returns dict(H (Oe), phi, Hr, dH, V {channel: (n_phi, n_field)}, j_s (n_field))."""
    st = stack
    w, fpm, a = st.omega, st.fm.fourpiM, st.alpha
    Hr, dH = st.resonance
    H = Hr + span * dH * np.linspace(-1, 1, n_field)
    phis = np.atleast_1d(np.asarray(phis, float))
    drive_op = SP.driven_film_response(w, H, fpm, 0.0, st.h_op, a)          # waveguide field (independent of phi)
    j_s = HBAR * st.fm.g_r / (4 * math.pi) * drive_op["cross"]
    Vp = pumping_voltage(st, j_s)["total"]
    dR = st.amr_resistance
    I_N = st.I_st * st.nm.sigma * st.nm.thickness / st.sheet_conductance
    h_oe = I_N / (2 * st.width) * OE_PER_A_PER_M                           # Oersted field of the NM sheet current
    V = {c: np.zeros((len(phis), n_field)) for c in ("pump", "amr_nl", "amr_st_fmr")}
    for i, p in enumerate(phis):
        V["pump"][i] = Vp * math.sin(p)
        V["amr_nl"][i] = SP.amr_rectification(st.I_nl, dR, p, drive_op["my"])
        if st.I_st != 0:
            r = SP.driven_film_response(w, H, fpm, h_oe * math.cos(p), st.xi_dl * st.I_st * math.cos(p), a)
            V["amr_st_fmr"][i] = SP.amr_rectification(st.I_st, dR, p, r["my"])
    V["total"] = V["pump"] + V["amr_nl"] + V["amr_st_fmr"]
    return dict(H=H, phi=phis, Hr=Hr, dH=dH, V=V, j_s=j_s)


def separate(sim, channel="total"):
    """Keller et al.'s analysis: symmetric/antisymmetric fit of every sweep, then the angular decomposition of V_S.
    Returns dict(VS, VA (per phi), decomposition (SP.angular_decomposition))."""
    VS, VA = [], []
    for row in sim["V"][channel]:
        s, a = SP.fit_lineshape(sim["H"], row, sim["Hr"], sim["dH"])
        VS.append(s); VA.append(a)
    VS, VA = np.array(VS), np.array(VA)
    return dict(VS=VS, VA=VA, decomposition=SP.angular_decomposition(sim["phi"], VS))


# ====================================================================================== first-principles input
UNITS = {"hbar/e per ohm cm": 1.0, "hbar/2e per ohm cm": 0.5, "hbar/e S/m": 1e-2}


@dataclass
class HallConductivities:
    """Spin and orbital Hall conductivities, numbers or tables vs Fermi energy E (eV), stored in (hbar/e)(Ohm cm)^-1.
    units: 'hbar/e per ohm cm' (default), 'hbar/2e per ohm cm' or 'hbar/e S/m'."""
    sigma_SH: object
    sigma_OH: object
    energy: object = None
    units: str = "hbar/e per ohm cm"
    source: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        c = UNITS[self.units]
        self.sigma_SH = np.asarray(self.sigma_SH, float) * c
        self.sigma_OH = np.asarray(self.sigma_OH, float) * c
        self.units = "hbar/e per ohm cm"
        if self.energy is not None:
            self.energy = np.asarray(self.energy, float)

    def at(self, E=0.0):
        """(sigma_SH, sigma_OH) at the Fermi energy E (linear interpolation of a table)."""
        if self.energy is None:
            return float(self.sigma_SH), float(self.sigma_OH)
        return (float(np.interp(E, self.energy, self.sigma_SH)), float(np.interp(E, self.energy, self.sigma_OH)))

    def angles(self, sigma_xx, E=0.0):
        """Hall angles theta = (2e/hbar) sigma_H / sigma_xx (sigma_xx in S/m) at E."""
        s, o = self.at(E)
        return 2 * s * 100.0 / sigma_xx, 2 * o * 100.0 / sigma_xx

    def metal(self, name, sigma, thickness, lambda_s, lambda_L, E=0.0, orbital_efficiency=1.0):
        """A NormalMetal with these Hall angles (orbital_efficiency: interface/detection factor on theta_OH)."""
        ts, to = self.angles(sigma, E)
        return NormalMetal(name, sigma, thickness, ts, lambda_s, orbital_efficiency * to, lambda_L)


def load_hall_table(path, units="hbar/e per ohm cm", source=""):
    """Text table (comments '#', whitespace or commas): one row 'sigma_SH sigma_OH' (single values) or columns
    'E sigma_SH sigma_OH' (vs Fermi energy in eV)."""
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.split("#")[0].replace(",", " ").strip()
            if line:
                rows.append([float(x) for x in line.split()])
    A = np.array(rows, float)
    if A.shape[1] == 2 and len(A) == 1:
        return HallConductivities(A[0, 0], A[0, 1], None, units, source or path)
    if A.shape[1] != 3:
        raise ValueError("load_hall_table: rows 'sigma_SH sigma_OH' or 'E sigma_SH sigma_OH'")
    A = A[np.argsort(A[:, 0])]
    return HallConductivities(A[:, 1], A[:, 2], A[:, 0], units, source or path)


def hall_table_from_model(model, grid, mus, a_m, T=0.02, spin_op=None, orbital_op=None, efield=(1.0, 0.0, 0.0),
                          current_axis=1):
    """Intrinsic spin and orbital Hall conductivities of a 3D tight-binding model (engines.torques) vs chemical
    potential: sigma^{X_z}_{yx} with X = S_z, L_z, converted with the lattice constant a_m (m)."""
    from ..engines import torques as TQ
    n_orb = model.d // 2
    S = spin_op if spin_op is not None else TQ.spin_operators(n_orb)[2]
    L = orbital_op if orbital_op is not None else TQ.p_orbital_operators(with_s=(n_orb == 4))[2]
    R = TQ.response(model, grid, {"SH": ("current", S, current_axis), "OH": ("current", L, current_axis)},
                    np.asarray(mus, float), T, efield)
    conv = lambda v: TQ.hall_units_si(np.asarray(v), a_m)
    return HallConductivities(conv(R["SH"]["intrinsic"]), conv(R["OH"]["intrinsic"]), np.asarray(mus, float),
                              source=f"engines.torques: {getattr(model, 'name', 'model')}", meta=dict(a=a_m, T=T))


def with_thickness(stack, t_F):
    """The same stack with another ferromagnet thickness (m)."""
    return replace(stack, fm=replace(stack.fm, thickness=t_F))
