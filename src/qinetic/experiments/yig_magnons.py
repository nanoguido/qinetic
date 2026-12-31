"""
Bulk magnon transport of YIG with a three-dimensional acoustic magnon branch (the realistic counterpart of the 2D
stand-in of tutorial 13): energy-resolved relaxation rates inside 3D Boltzmann integrals, giving sigma_m(T), L(T),
lambda_m(T) for experiments/nonlocal_pt.py and experiments/spin_seebeck.py.

Magnons.  Acoustic (Goldstone) branch eps(k) = Delta + D k^2, isotropic, inside the Debye sphere of one acoustic mode
per primitive cell (bcc, V_c = a^3 / 2, a = 12.376 A: k_D = (6 pi^2 / V_c)^(1/3)); D = 8.458e-40 J m^2 (the exchange
stiffness J_s of YIG in Cornelissen, Peters, Bauer, Duine and van Wees, PRB 94, 014412 (2016), Table II, about 0.53 eV A^2;
V. Cherepanov, I. Kolokolov and V. L'vov, Phys. Rep. 229, 81 (1993)).  Gap: the in-plane Kittel frequency
Delta = hbar gamma sqrt(B (B + mu0 Ms)) (mu0 Ms = 0.18 T); dipolar effects beyond the gap are not included.  The
optical branches of the 20-sublattice spectrum (A. J. Princep et al., npj Quantum Mater. 2, 63 (2017)) are left out.

Rates (s^-1, Matthiessen):
  * magnon-phonon, LA phonons (c_L, rho) in equilibrium, exchange-striction deformation potential
    Xi_kk' = b D (k . k') (the exchange energy D k.k' changes with the dilation, b = d ln D / d ln V; the 3D form of
    engines.electron_phonon.ExchangeStriction), golden rule with exact kinematics (absorption N, emission N + 1):
        Gamma_mp(k) = (b^2 D / 8 pi k rho c) int dq q^2 (k . k')^2 [N(cq) or N(cq) + 1],
        k . k' = k^2 + k q cos,  cos = (hbar c -+ D q) / (2 D k)  (absorption, emission; |cos| <= 1);
    magnons slower than sound (2 D k < hbar c) cannot emit (no Cerenkov emission), so at low T the rate is
    activated (phonons of q >= hbar c / D - 2 k);
  * boundaries (Casimir): v(k) / L_b;
  * an elastic floor gamma0 (disorder; constant);
  * magnon-number relaxation (spin non-conserving): Gamma_nc = 2 alpha_mr eps / hbar (Gilbert form; alpha_mr is
    fitted to lambda_m, it is much smaller than the FMR damping: see tutorial 13).
Transport (number current j = -sigma_N grad mu - zeta_N grad T; CPBDW units sigma_m = 2 e^2 sigma_N, L = 2 e T zeta_N):
    sigma_N = int d^3k/(2 pi)^3 (v^2/3) tau (-dn/deps),  zeta_N = ... (eps/T),  kappa_m = ... eps^2 / T,
    chi = int (-dn/deps),  R = int (-dn/deps) Gamma_nc,  lambda_m = sqrt(sigma_N / R),
    tau = 1 / (Gamma_mp + v/L_b + gamma0 + Gamma_nc).
Parameters with no fit: D, a, c_L = 7.2 km/s, c_T = 3.8 km/s (not coupled at this order), rho = 5170 kg/m^3, mu0 Ms,
B, L_b (film thickness).  Fitted (YIGMagnons.calibrate): b, gamma0, alpha_mr.
Outcome (tutorial 13, check_yig3d.py): with b ~ 3 and 210 nm boundaries sigma_m(293 K) is ~2e8 S/m and
sigma_m(5 K)/sigma_m(293 K) ~ 0.01, against 5.1e5 S/m and 0.14 measured: the k^4-weighted exchange-striction rate is
far too weak for thermal magnons and leaves the subthermal magnons (which dominate sigma_N through the
log(k_B T / Delta) of the gapped 3D band) almost free.  A fit needs b ~ 1.5e3, i.e. another, stronger channel.
"""
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.constants import e as E_CHARGE, hbar as HBAR, k as K_B

from .nonlocal_pt import BulkMagnonCoefficients

__all__ = ["YIGMagnons", "kittel_gap"]

GAMMA_E = 1.76085963e11                       # electron gyromagnetic ratio, 1/(s T)


def kittel_gap(B, mu0Ms):
    """hbar omega of the uniform mode of an in-plane magnetized film, hbar gamma sqrt(B (B + mu0 Ms)) (J)."""
    return HBAR * GAMMA_E * math.sqrt(B * (B + mu0Ms))


@dataclass(frozen=True)
class YIGMagnons:
    D: float = 8.458e-40          # J m^2 (Cornelissen et al. 2016, Table II)
    a: float = 12.376e-10         # m
    B: float = 0.01               # T
    mu0Ms: float = 0.18           # T
    c_L: float = 7.2e3            # m/s
    c_T: float = 3.8e3            # m/s
    rho: float = 5170.0           # kg/m^3
    b: float = 1.0                # exchange-striction parameter (fitted)
    gamma0: float = 0.0           # s^-1, elastic floor (fitted)
    L_b: float = 210e-9           # m, boundary (film thickness)
    alpha_mr: float = 1e-7        # magnon-number relaxation (fitted)
    n_k: int = 500
    n_q: int = 400

    # -------------------------------------------------------------- band
    @property
    def gap(self):
        return kittel_gap(self.B, self.mu0Ms)

    @property
    def k_D(self):
        return (6 * math.pi ** 2 / (self.a ** 3 / 2)) ** (1 / 3)

    def energy(self, k):
        return self.gap + self.D * np.asarray(k, float) ** 2

    def velocity(self, k):
        return 2 * self.D * np.asarray(k, float) / HBAR

    def k_grid(self):
        """Log grid from far below the gap wave vector to k_D, with trapezoid weights in k."""
        k0 = 1e-3 * math.sqrt(max(self.gap, 1e-30) / self.D)
        u = np.linspace(math.log(k0), math.log(self.k_D), self.n_k)
        k = np.exp(u)
        w = np.gradient(u) * k
        return k, w

    # -------------------------------------------------------------- rates
    def magnon_phonon_rate(self, k, T):
        """Gamma_mp(k) (s^-1): absorption + emission of LA phonons, exact kinematics (module text)."""
        k = np.atleast_1d(np.asarray(k, float))
        D, hc = self.D, HBAR * self.c_L
        qmax = 2 * self.k_D
        out = np.zeros_like(k)
        x, wx = np.polynomial.legendre.leggauss(self.n_q)
        for sgn in (1.0, -1.0):                                    # absorption, emission
            # q range where |cos| <= 1: absorption [hc/D - 2k, hc/D + 2k], emission [0, 2k - hc/D]
            if sgn > 0:
                lo, hi = np.clip(hc / D - 2 * k, 0, None), np.minimum(hc / D + 2 * k, qmax)
            else:
                lo, hi = np.zeros_like(k), np.clip(2 * k - hc / D, 0, None)
            hi = np.maximum(hi, lo)
            q = 0.5 * (hi - lo)[:, None] * (x[None, :] + 1) + lo[:, None]
            wq = 0.5 * (hi - lo)[:, None] * wx[None, :]
            cos = (sgn * hc - D * q) / (2 * D * k[:, None])
            kk = k[:, None] ** 2 + k[:, None] * q * cos
            xph = hc * q / (K_B * T)
            N = 1.0 / np.expm1(np.clip(xph, 1e-300, 700))
            occ = N if sgn > 0 else N + 1
            ok = np.abs(cos) <= 1
            out += np.sum(np.where(ok, wq * q ** 2 * kk ** 2 * occ, 0.0), axis=1)
        return self.b ** 2 * D / (8 * math.pi * k * self.rho * self.c_L) * out

    def rates(self, k, T):
        """dict of the rates (s^-1) at wave vectors k: phonon, boundary, floor, number (and total)."""
        k = np.atleast_1d(np.asarray(k, float))
        r = dict(phonon=self.magnon_phonon_rate(k, T), boundary=self.velocity(k) / self.L_b,
                 floor=np.full(k.shape, float(self.gamma0)),
                 number=2 * self.alpha_mr * self.energy(k) / HBAR)
        r["total"] = r["phonon"] + r["boundary"] + r["floor"] + r["number"]
        return r

    # -------------------------------------------------------------- transport
    def coefficients(self, T):
        """BulkMagnonCoefficients (SI) at temperature T (K)."""
        k, w = self.k_grid()
        e, v = self.energy(k), self.velocity(k)
        x = e / (K_B * T)
        mdn = np.exp(-x) / (-np.expm1(-x)) ** 2 / (K_B * T)            # -dn/de
        meas = w * k ** 2 / (2 * math.pi ** 2)                        # d^3k / (2 pi)^3
        r = self.rates(k, T)
        tau = 1 / r["total"]
        base = meas * v ** 2 / 3 * tau * mdn
        sigma_N = float(np.sum(base))
        zeta_N = float(np.sum(base * e / T))
        kappa_m = float(np.sum(base * e ** 2 / T))
        chi = float(np.sum(meas * mdn))
        R = float(np.sum(meas * mdn * r["number"]))
        lam = math.sqrt(sigma_N / R) if R > 0 else float("nan")
        tau_mean = sigma_N / float(np.sum(meas * v ** 2 / 3 * mdn))
        return BulkMagnonCoefficients(T=T, tau=tau_mean, sigma_N=sigma_N, zeta_N=zeta_N,
                                      sigma_m=2 * E_CHARGE ** 2 * sigma_N, L=2 * E_CHARGE * T * zeta_N,
                                      kappa_m=kappa_m, chi=chi, relaxation=R, lambda_m=lam)

    def spacetime(self, T, n_angles=24, workers=None):
        """
        The space-time Boltzmann solver of this model at temperature T (K), as a nonlocal_pt.SpaceTimeTransport
        (transport = "spacetime"): states of the isotropic 3D branch on the k grid of the model times n_angles
        Gauss-Legendre directions (spacetime.isotropic_states), measure w = d^3k/(2 pi)^3 (-dn/de), and
            C = conserving_relaxation(w, Gamma_boundary + Gamma_floor, shells)   elastic: number kept on every shell
              + conserving_relaxation(w, Gamma_phonon, 'number')                  magnons <-> equilibrium phonons
              + diag(w Gamma_number)                                              the number-relaxing channel
        (the operator of tutorial 64).  Solver units: ps and um; rates spanning many decades keep every positive
        relaxon (tol = 0).  Velocities of the states along the transport axis x."""
        from ..engines import spacetime as STB
        from .nonlocal_pt import SpaceTimeTransport
        k, wk = self.k_grid()
        st = STB.isotropic_states(k, wk, self.energy, self.velocity, int(n_angles), 3)
        x = st["E"] / (K_B * T)
        w = st["measure"] * np.exp(-x) / (-np.expm1(-x)) ** 2 / (K_B * T)       # 1/(J m^3)
        scale = float(np.max(w))
        wn = w / scale
        r = self.rates(k, T)
        sh = st["shell"]
        el = (r["boundary"] + r["floor"])[sh] * 1e-12
        C = STB.conserving_relaxation(wn, el, st["X_shell"]) \
            + STB.conserving_relaxation(wn, r["phonon"][sh] * 1e-12, "number") + np.diag(wn * r["number"][sh] * 1e-12)
        v = st["v"] * 1e-6                                                          # m/s -> um/ps
        solver = STB.SpaceTimeBoltzmann(C, wn, v, tol=0.0, workers=workers)
        return SpaceTimeTransport(solver=solver, o=wn, o_current=wn * v[:, 0], b_thermal=wn * v[:, 0] * x,
                                  w_scale=scale, T=T, length_unit=1e-6, time_unit=1e-12, o_heat=wn * v[:, 0] * x)

    def calibrate(self, sigma_hot, T_hot, lambda_hot, sigma_cold=None, T_cold=None):
        """Fit b to sigma_m(T_hot), alpha_mr to lambda_m(T_hot) and (when given) gamma0 to sigma_m(T_cold).
        Returns the calibrated model."""
        from scipy.optimize import brentq
        m = self
        for _ in range(4):                                         # b and gamma0 couple weakly: iterate
            if sigma_cold is not None:
                f0 = lambda lg: math.log(replace(m, gamma0=10 ** lg).coefficients(T_cold).sigma_m / sigma_cold)
                m = replace(m, gamma0=10 ** brentq(f0, 6, 14))
            fb = lambda lb: math.log(replace(m, b=10 ** lb).coefficients(T_hot).sigma_m / sigma_hot)
            m = replace(m, b=10 ** brentq(fb, -2, 6))
        fa = lambda la: math.log(replace(m, alpha_mr=10 ** la).coefficients(T_hot).lambda_m / lambda_hot)
        return replace(m, alpha_mr=10 ** brentq(fa, -14, -2))
