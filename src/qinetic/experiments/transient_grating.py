"""
Transient grating (TG) experiments with the space-time Boltzmann equation (engines.spacetime): two crossed pump
pulses write a sinusoidal excitation of period L (q = 2 pi / L) into the sample, a probe diffracted by the grating
follows its decay.  Fourier geometry: the grating IS one wave vector, so the engine's chi(q, omega) and the relaxon
modes of Lambda + i q V give the signal without any real-space grid.

OBSERVABLES (per period L)
  * the time trace of the grating amplitude after an impulsive, local-equilibrium excitation (source b = w),
        rho(q, t) = o^T exp[-(W^-1 C + i q v) t] W^-1 b = sum_j a_j c_j exp(-mu_j(q) t),
    mu_j the eigenvalues of Lambda + i q V_x in the relaxon basis (Cepellotti and Marzari, PRX 6, 041013 (2016));
    its decay rate gamma is fitted by an exponential where rho / rho(0) lies in `window` (as the single-exponential
    fit of the measured thermal decay);
  * the quasi-static effective diffusivity D_eff(q) = (chi_s / chi(q, 0) - Gamma) / q^2 (SpaceTimeBoltzmann.
    effective_diffusion), i.e. the decay rate Gamma + D_eff q^2 of a slowly varying grating (C. Hua and
    A. J. Minnich, PRB 89, 094302 (2014)).
  In the diffusive limit both give gamma = Gamma + D q^2 (Gamma = 0 for a conserved quantity: heat).

PHONONS: transient thermal grating (TTG) in silicon (J. A. Johnson, A. A. Maznev, J. Cuffe, J. K. Eliason,
A. J. Minnich, T. Kehoe, C. M. Sotomayor Torres, G. Chen and K. A. Nelson, PRL 110, 025901 (2013): 400 nm Si
membranes, room temperature, L = 2-25 um; the effective conductivity kappa_eff = C gamma / q^2 drops below the
long-period value for L below ~10 um).
  * Phonons: the isotropic Debye branches of experiments.three_omega (Morelli-Heremans-Slack card SILICON, package
    defaults, no fit), states on (radial midpoints) x (Gauss-Legendre directions) per branch (spacetime.
    isotropic_states), variable phi = delta T_k (mode temperature), measure the mode heat capacity
        w_k = (d^3k/(2 pi)^3) k_B x^2 e^x / (e^x - 1)^2,   x = hbar omega_k / k_B T   (sum w = C, J/(m^3 K));
  * collisions: the MHS rates of three_omega.branch_rates (umklapp, isotopes, normal, boundary) in the energy-
    conserving relaxation-time operator  C = diag(w Gamma) - (w Gamma)(w Gamma)^T / sum w Gamma  (every mode relaxes
    to the local temperature defined by energy conservation; Hua and Minnich 2014), normal processes counted as
    resistive ('rta', default) or with their crystal momentum kept ('callaway': a second conserving operator with
    the patterns 1 and k_x / omega = cos / v_s, the drifting distribution);
  * membrane (thickness d): the Fuchs-Sondheimer reduction of every mode's mean free path, Lambda -> Lambda S(d / Lambda),
        S(delta) = 1 - 3 / (8 delta) + (3 / (2 delta)) [E_3(delta) - E_5(delta)]   (diffuse surfaces;
    E. H. Sondheimer, Adv. Phys. 1, 1 (1952); the reduction used by Johnson et al., SM Eq. S11), entered as an extra
    resistive rate.  The membrane surfaces are not resolved (Fourier engine): in-plane transport only.
  At q -> 0, D C = kappa_RTA = sum w v_x^2 / Gamma (three_omega.kappa_branches_closed_form for the bulk).
  Two-group check (two_group_kappa): a ballistic group (C_b, Lambda_b) inside a diffusive reservoir that holds most
  of the heat capacity gives kappa_eff = kappa_r + kappa_b A(q Lambda_b),
        A(x) = (3 / x^2) (1 - arctan(x) / x)
  (A. A. Maznev, J. A. Johnson and K. A. Nelson, PRB 84, 195206 (2011); Johnson et al. 2013, Eq. 3).

MAGNONS: spin (magnon chemical-potential) transient grating, a PREDICTION (no measurement to compare with): the same
observables for the magnon number of a nonlocal_pt.SpaceTimeTransport (e.g. YIGMagnons(...).spacetime(T)); the decay
rate is Gamma_m + D_eff(q) q^2, Gamma_m = D / lambda_m^2 the number relaxation, so a grating of period L >> lambda_m
decays at Gamma_m and one of L << lambda_m measures the magnon diffusion constant.  Optical excitation of a magnon
grating is assumed to be a chemical-potential-like source (b = w); the probe is assumed linear in the magnon number.

Not included: the electronic (carrier) grating that precedes the thermal one in Si, thermal expansion and the
acoustic response, the membrane surfaces beyond the Fuchs-Sondheimer factor, second sound (needs 'callaway' and a
material with dominant normal scattering, e.g. graphite: S. Huberman et al., Science 364, 375 (2019); not checked).
"""
import math
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
from scipy.special import expn

from ..units import HBAR, KB
from ..engines import spacetime as STB

__all__ = ["fuchs_sondheimer", "maznev_suppression", "grating_trace", "fit_decay", "grating_decay",
           "PhononGrating", "phonon_grating", "two_group_kappa", "magnon_grating"]


# ====================================================================== closed forms
def fuchs_sondheimer(delta):
    """In-plane mean-free-path reduction of a film with diffuse surfaces, delta = d / Lambda (module text):
    S = 1 - 3 / (8 delta) + (3 / (2 delta)) [E_3(delta) - E_5(delta)]; S -> 1 for delta -> inf."""
    d = np.maximum(np.asarray(delta, float), 1e-300)
    big = d > 50.0
    db = np.where(big, d, 1.0)
    ds = np.where(big, 1.0, d)
    small = 1.0 - 3.0 / (8.0 * ds) + 1.5 / ds * (expn(3, ds) - expn(5, ds))
    return np.where(big, 1.0 - 3.0 / (8.0 * db), small)


def maznev_suppression(x):
    """A(x) = (3 / x^2) (1 - arctan(x) / x), x = q Lambda (Maznev, Johnson and Nelson 2011; Johnson et al. 2013,
    Eq. 3): the heat-flux suppression of a ballistic group in a sinusoidal temperature field.  A(0) = 1."""
    x = np.asarray(x, float)
    xs = np.where(np.abs(x) < 1e-3, 1.0, x)
    series = 1.0 - 3.0 * x ** 2 / 5.0
    return np.where(np.abs(x) < 1e-3, series, 3.0 / xs ** 2 * (1.0 - np.arctan(xs) / xs))


# ====================================================================== the grating signal
def grating_trace(stb, o, b, q, t, direction=None):
    """rho(q, t) / rho(q, 0) of an impulsive source b observed with o (module text), for one wave vector q (solver
    units) at times t: the eigen-decomposition of Lambda + i q V_n in the relaxon basis."""
    rel = stb.relaxons()
    n = np.zeros(stb.dim)
    n[0] = 1.0
    if direction is not None:
        n = np.asarray(direction, float) / np.linalg.norm(direction)
    Vn = np.tensordot(n, rel["V"], axes=(0, 0))
    oo, bb = stb.project(o), stb.project(b)
    mu, R = sla.eig(np.diag(rel["rates"].astype(complex)) + 1j * q * Vn)
    c = sla.solve(R, bb.astype(complex))
    a = R.T @ oo
    t = np.asarray(t, float)
    tr = np.real(np.exp(-np.outer(t, mu)) @ (a * c))
    return tr / float(oo @ bb), mu


def fit_decay(t, trace, window=(0.6, 0.1)):
    """Exponential decay rate of a trace: least-squares slope of log(trace) where window[1] <= trace <= window[0]."""
    t, y = np.asarray(t, float), np.asarray(trace, float)
    sel = (y <= window[0]) & (y >= window[1])
    if np.sum(sel) < 3:
        return float("nan")
    return float(-np.polyfit(t[sel], np.log(y[sel]), 1)[0])


def grating_decay(stb, o, b, periods, length_unit, time_unit, n_t=400, window=(0.6, 0.1), traces=False,
                  workers=None):
    """Both observables of a TG experiment for every period (m): dict(period, q (1/m), D_eff (m^2/s, quasi-static),
    Gamma (1/s), rate_static = Gamma + D_eff q^2, rate_fit (1/s, exponential fit of the trace in `window`),
    D_fit = (rate_fit - Gamma) / q^2, and t, traces (solver time grids, normalized traces) if traces).
    Solver units: lengths length_unit (m), times time_unit (s).  The (q) points run on parallel.pmap."""
    L = np.atleast_1d(np.asarray(periods, float))
    qs = 2 * np.pi / (L / length_unit)                                   # solver units
    eff = stb.effective_diffusion(o, b, qs, workers=workers)
    G = eff["Gamma"]
    rate_s = G + eff["D_eff"] * qs ** 2                                  # 1/time_unit

    def one(i):
        tmax = 4.0 / rate_s[i]
        t = np.linspace(0.0, tmax, int(n_t))
        tr, _ = grating_trace(stb, o, b, qs[i], t)
        return t, tr
    res = STB._map(one, range(len(L)), stb.workers if workers is None else workers)
    rate_f = np.array([fit_decay(t, tr, window) for t, tr in res])
    out = dict(period=L, q=qs / length_unit, D_eff=eff["D_eff"] * length_unit ** 2 / time_unit,
               Gamma=G / time_unit, rate_static=rate_s / time_unit, rate_fit=rate_f / time_unit,
               D_fit=(rate_f - G) / qs ** 2 * length_unit ** 2 / time_unit)
    if traces:
        out["t"] = [t * time_unit for t, _ in res]
        out["traces"] = [tr for _, tr in res]
    return out


# ====================================================================== phonons: transient thermal grating
@dataclass
class PhononGrating:
    """Space-time phonon Boltzmann solver of a Debye solid (module text).  solver: SpaceTimeBoltzmann in um and ns;
    w: mode heat capacities / w_scale; C: volumetric heat capacity (J/(m^3 K)); kappa_rta: sum w v_x^2 / Gamma
    (W/(m K)); rates: total resistive rate of every state (1/s, FS included); v: velocity along x (m/s)."""
    solver: object
    w: np.ndarray
    w_scale: float
    C: float
    kappa_rta: float
    T: float
    membrane: float = None
    rates: np.ndarray = None
    v: np.ndarray = None
    branch: np.ndarray = None
    length_unit: float = 1e-6
    time_unit: float = 1e-9
    extra: dict = field(default_factory=dict)

    @property
    def diffusivity(self):
        """Fourier diffusivity kappa_rta / C (m^2/s)."""
        return self.kappa_rta / self.C

    def kappa_eff(self, periods, observable="static", **kw):
        """kappa_eff(L) = C gamma / q^2 (W/(m K)), gamma the quasi-static rate ('static') or the fitted decay rate
        of the trace ('fit'); returns (kappa_eff, grating_decay dict)."""
        g = grating_decay(self.solver, self.w, self.w, periods, self.length_unit, self.time_unit, **kw)
        rate = g["rate_static"] if observable == "static" else g["rate_fit"]
        return self.C * rate / g["q"] ** 2, g


def phonon_grating(solid=None, T=300.0, membrane=None, n_k=40, n_angles=16, normal="rta", L_boundary=None,
                   workers=None):
    """
    PhononGrating of a three_omega.DebyeSolid (default: the MHS card SILICON) at T (K).  membrane: thickness (m) for
    the Fuchs-Sondheimer reduction (None: bulk); L_boundary: the MHS boundary length (None: the card's, inf: none);
    normal 'rta' (normal processes resistive) or 'callaway' (their momentum kept, module text).
    """
    from . import three_omega as TO
    solid = TO.SILICON if solid is None else solid
    Lb = solid.L_boundary if L_boundary is None else L_boundary
    ks, wks, es, vs, Gr, GN, br = [], [], [], [], [], [], []
    blocks = []
    for s, b in enumerate(solid.branches):
        km = solid.k_max(b)
        k = (np.arange(int(n_k)) + 0.5) / int(n_k) * km
        st = STB.isotropic_states(k, np.full(int(n_k), km / int(n_k)), lambda kk, v=b.v: HBAR * v * kk,
                                  lambda kk, v=b.v: v + 0 * kk, int(n_angles), 3)
        om = b.v * st["k"]
        r = TO.branch_rates(solid, s, om, T, Lb)
        rN = r.get("normal", 0 * om)
        rR = sum(val for name, val in r.items() if name != "normal")
        blocks.append((st, rR, rN, s, b.v))
    w_all, v_all, rR_all, rN_all, mom, brs = [], [], [], [], [], []
    for st, rR, rN, s, v in blocks:
        x = st["E"] / (KB * T)
        w_all.append(st["measure"] * KB * x * x * np.exp(-x) / (-np.expm1(-x)) ** 2)
        v_all.append(st["v"][:, 0])
        rR_all.append(rR); rN_all.append(rN)
        mom.append(st["cos"] / v)
        brs.append(np.full(len(x), s))
    w = np.concatenate(w_all); v = np.concatenate(v_all)
    rR, rN = np.concatenate(rR_all), np.concatenate(rN_all)
    G = rR + rN
    if membrane is not None:                                       # Fuchs-Sondheimer: tau -> tau S(d / v tau)
        speed = np.abs(np.concatenate([np.full(len(st["E"]), vv) for st, _, _, _, vv in blocks]))
        S = fuchs_sondheimer(membrane * G / speed)
        rR = rR + G * (1.0 / S - 1.0)
        G = rR + rN
    scale = float(np.max(w))
    wn = w / scale
    to_ns = 1e-9
    if normal == "rta":
        Cm = STB.conserving_relaxation(wn, G * to_ns, "number")
    elif normal == "callaway":
        X = np.stack([np.ones_like(wn), np.concatenate(mom)], axis=1)
        Cm = STB.conserving_relaxation(wn, rR * to_ns, "number") + STB.conserving_relaxation(wn, rN * to_ns, X)
    else:
        raise ValueError("normal: 'rta' or 'callaway'")
    solver = STB.SpaceTimeBoltzmann(Cm, wn, v * 1e-3, tol=0.0, workers=workers)     # m/s -> um/ns
    kappa_rta = float(np.sum(w * v ** 2 / G))
    return PhononGrating(solver=solver, w=wn, w_scale=scale, C=float(np.sum(w)), kappa_rta=kappa_rta, T=T,
                         membrane=membrane, rates=G, v=v, branch=np.concatenate(brs),
                         extra=dict(solid=solid.name, normal=normal, L_boundary=Lb, n_k=n_k, n_angles=n_angles))


def two_group_kappa(C_r, Lambda_r, C_b, Lambda_b, v=1.0, n_angles=64, workers=None):
    """Gray two-group medium (reservoir r, ballistic b; speed v, rates v / Lambda) in the energy-conserving
    relaxation-time operator: a SpaceTimeBoltzmann and its heat-capacity vector, for the Maznev closed form
    kappa_eff = kappa_r + kappa_b A(q Lambda_b), kappa_g = C_g v Lambda_g / 3 (C_b << C_r, q Lambda_r << 1)."""
    st = STB.isotropic_states(np.array([1.0]), np.array([1.0]), lambda k: 0 * k, lambda k: v + 0 * k,
                              int(n_angles), 3)
    m = st["measure"] / st["measure"].sum()
    w = np.concatenate([C_r * m, C_b * m])
    rates = np.concatenate([np.full(len(m), v / Lambda_r), np.full(len(m), v / Lambda_b)])
    vel = np.concatenate([st["v"], st["v"]])
    C = STB.conserving_relaxation(w, rates, "number")
    return STB.SpaceTimeBoltzmann(C, w, vel, tol=0.0, workers=workers), w


# ====================================================================== magnons: spin transient grating
def magnon_grating(transport, periods, **kw):
    """Spin (magnon-number) transient grating of a nonlocal_pt.SpaceTimeTransport (a PREDICTION, module text):
    grating_decay of the number density o with a chemical-potential source o, in SI (periods in m).  Adds
    lambda_m (m) and D (m^2/s, the relaxon diffusion constant) for reference."""
    g = grating_decay(transport.solver, transport.o, transport.o, periods, transport.length_unit,
                      transport.time_unit, **kw)
    dif = transport.diffusion()
    g.update(lambda_m=transport.lambda_m, D=dif["D"], Gamma_relaxon=dif["Gamma"])
    return g
