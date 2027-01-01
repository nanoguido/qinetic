"""
Magnon-number relaxation of the YIG acoustic branch from microscopic channels that do not conserve the magnon number,
golden rule with exact kinematics, rates in s^-1 as functions of k and T, and the relaxation length lambda_m they give
with the transport of experiments/yig_magnons.py (tutorial 68: drift diffusion and space time).  Tutorial 71.

Magnons (bulk, M along z, internal field B, SI units).  Holstein-Primakoff spin field psi, M_z = Ms - hbar gamma |psi|^2,
M_+ = sqrt(2 Ms hbar gamma) psi; nu = hbar gamma / Ms.  Dispersion with exchange and dipolar fields (Herring-Kittel;
FSK Eq. (9) below):
    eps(k) = sqrt(A (A + Om sin^2 t)),   A = hbar gamma B + D k^2,   Om = hbar gamma mu0 Ms,
t the angle between k and M (dipolar=False: eps = Delta + D k^2, the isotropic band of YIGMagnons).  Number basis: the
Bogoliubov factors of the dipolar squeezing (|v_k|^2 <~ (Om / 4 eps)^2) are dropped, as in experiments/magnon_polarons.

Channels (each process changes the magnon number by dN):
 1. Three-magnon dipolar splitting and confluence (dN = 1).  The cross term of M_z and M_perp in the magnetostatic
    energy (mu0 / 2V) sum_q |q^ . M_q|^2 gives (T. Kasuya and R. C. LeCraw, PRL 6, 223 (1961); M. Sparks,
    Ferromagnetic-Relaxation Theory (McGraw-Hill, 1964); S. M. Rezende, Fundamentals of Magnonics (Springer, 2020))
        H3 = sum_{k,q} [V_q a+_k a+_q a_{k+q} + h.c.],   V_q = -Om sqrt(nu / 2V) sin t_q cos t_q e^{i phi_q}.
    Amplitude of p -> k1 + k2 (and of the reverse confluence): V_k1 + V_k2.  Golden rule, linearized around the
    Bose distribution:
        Gamma_split(p) = (2 pi / hbar) (1/2) sum_k1 |V_k1 + V_k2|^2 delta(eps_p - eps_1 - eps_2) (1 + n_1)(1 + n_2)/(1 + n_p),
        Gamma_conf(k)  = (2 pi / hbar) sum_k' |V_k + V_k'|^2 delta(eps_k + eps_k' - eps_k+k') n_k' (1 + n_k+k')/(1 + n_k).
 2. One-magnon <-> one-phonon conversion (dN = 1): the B_perp hybridization of experiments/magnon_polarons
    (couplings g_T, g_L of FSK Eq. (33), B_perp = B_PERP_YIG of yig_magnons) with phonons that decay at the rate
    gamma_ph (default: the FSK elastic phonon disorder 2 pi (X / eta) rho_ph(omega) = (X / eta) k^2 / (pi c), FSK Eq. (32)).
    The magnon-like eigenvalue lam of [[w_m, g_T, g_L], [g_T, c_T k - i gamma_T / 2, 0], [g_L, 0, c_L k - i gamma_L / 2]]
    decays at Gamma_conv = -2 Im lam (g << gamma: the Lorentzian g^2 gamma / (dw^2 + gamma^2/4), whose k integral
    is the gamma-independent golden-rule limit relaxation_conversion_golden; g >> gamma: polarons, rate ~ gamma).
 3. Anomalous magnetoelastic terms (dN = 2): the second-order (psi psi) part of the magnetoelastic energy
    (1/Ms^2) sum_ab B_ab M_a M_b X_ab (A. Rueckriegel, P. Kopietz, D. A. Bozhko, A. A. Serga and B. Hillebrands,
    PRB 89, 184413 (2014), Eqs. (3.1), (3.3); B. Flebus et al., PRB 95, 144420 (2017)) with M_x^2 - M_y^2 = Re M_+^2,
    2 M_x M_y = Im M_+^2:
        H_an = int (nu / 2) [B_par (X_xx - X_yy) - 2 i B_perp X_xy] psi psi + h.c.     (B_par, B_perp = n B, J/m^3)
    i.e. two magnons k1 + k2 -> one phonon (q, lambda) and back, matrix element
        |M|^2 = nu^2 (hbar / 2 rho V c q) q^2 |B_par (q^_x e_x - q^_y e_y) - i B_perp (q^_x e_y + q^_y e_x)|^2,
        Gamma_an(k) = (2 pi / hbar) sum_k' |M|^2 delta(eps_k + eps_k' - hbar c |k + k'|) n_k' (1 + N_q) / (1 + n_k),
    LA (e = q^) and both TA polarizations; kinematics need 2 D k < hbar c (subthermal magnons only).
Kinematics: momentum conservation is exact; the energy delta is solved for the polar angle of the second momentum
around the first one (bisection on the exact dispersion), Jacobian |dF/dcos|, log Gauss-Legendre in its modulus,
uniform azimuths; all momenta inside the Debye sphere k_D (phonons up to q_ph of the YIGMagnons model).

Number relaxation (linearized, uniform magnon chemical potential mu): dN/dt = -R mu with
    R = sum_processes (dN)^2 beta W_eq = sum_k w_k Gamma_n(k),   w_k = d^3k/(2 pi)^3 (-dn/deps)
(the R of YIGMagnons.coefficients, lambda_m = sqrt(sigma_N / R); Cornelissen et al. PRB 94, 014412 (2016)).  Per mode:
    three magnons  R_3m = sum w Gamma_split = (1/2) sum w Gamma_conf (detailed balance; checked), Gamma_n = (Gamma_split
                   + Gamma_conf) / 3 (same R; the diagonal form used in the space-time operator),
    anomalous      Gamma_n = 2 Gamma_an (dN = 2 per process, each counted from both magnons),
    conversion     Gamma_n = Gamma_conv (phonon bath in equilibrium).
The number-weighted average rate is Gamma_n = R / chi, chi = sum_k w_k (YIGMagnons: BulkMagnonCoefficients.chi);
the equivalent Gilbert parameter alpha_eq = R / sum_k w_k (2 eps_k / hbar).

YIGNumberRelaxation (a YIGMagnons) adds these rates to the 'number' channel (and to the Matthiessen total, as the
Gilbert term of YIGMagnons), so coefficients(T) and spacetime(T) give lambda_m with the microscopic channels.
"""
from dataclasses import dataclass, field, replace
from functools import lru_cache
import math
from typing import Optional

import numpy as np
from scipy.constants import hbar as HBAR, k as K_B, mu_0 as MU0
from scipy.optimize import brentq

from .yig_magnons import B_PAR_YIG, B_PERP_YIG, GAMMA_E, YIGMagnons

__all__ = ["NumberChannels", "YIGNumberRelaxation", "CHANNELS", "three_magnon_vertex"]

CHANNELS = ("three_magnon", "anomalous", "conversion")
PRE = 1.0 / (4 * math.pi ** 2 * HBAR)           # (2 pi / hbar) / (2 pi)^3


def three_magnon_vertex(kv, Om, nu):
    """sqrt(V) V_q = -Om sqrt(nu / 2) k_z (k_x + i k_y) / k^2 (J m^{3/2}) of the dipolar three-magnon term."""
    kv = np.asarray(kv, float)
    k2 = np.maximum(np.sum(kv ** 2, -1), 1e-300)
    return -Om * math.sqrt(nu / 2) * kv[..., 2] * (kv[..., 0] + 1j * kv[..., 1]) / k2


@dataclass(frozen=True)
class NumberChannels:
    """Golden-rule rates of the number-nonconserving channels (module text) for the band of `model` (a YIGMagnons:
    D, B, mu0Ms, c_L, c_T, rho, a, k_D, q_ph).  Grids: n_theta directions of the magnon (Gauss-Legendre in cos t on
    (0, 1)), n_x log nodes for the modulus and n_beta azimuths of the second momentum, n_bisect bisection steps."""
    model: YIGMagnons = field(default_factory=YIGMagnons.literature)
    dipolar: bool = True
    n_theta: int = 6
    n_x: int = 64
    n_beta: int = 16
    n_bisect: int = 46
    n_scan: int = 48
    gamma_ph: Optional[float] = None    # phonon decay rate (1/s) for the conversion; None: FSK disorder rate
    gamma_ph_scale: float = 1.0
    eta: float = 100.0                  # FSK |v_mag / v_ph|^2 (phonon disorder X / eta)
    X_dis: float = 1e-5                 # FSK X = L^3 |v_mag|^2 / hbar^2 (m^3/s^2)

    # -------------------------------------------------------------- band
    @property
    def Om(self):
        return HBAR * GAMMA_E * self.model.mu0Ms

    @property
    def gap_min(self):
        """Lowest magnon energy (J): hbar gamma B (dipolar band, k -> 0 along M) or the YIGMagnons gap."""
        return HBAR * GAMMA_E * self.model.B if self.dipolar else self.model.gap

    @property
    def q_max(self):
        m = self.model
        return m.k_D if m.q_ph is None else min(m.q_ph, 2 * m.k_D)

    def energy(self, kv):
        """eps(k) (J) for wave vectors kv (..., 3)."""
        kv = np.asarray(kv, float)
        k2 = np.sum(kv ** 2, -1)
        if not self.dipolar:
            return self.model.gap + self.model.D * k2
        A = HBAR * GAMMA_E * self.model.B + self.model.D * k2
        s2 = (kv[..., 0] ** 2 + kv[..., 1] ** 2) / np.maximum(k2, 1e-300)
        return np.sqrt(A * (A + self.Om * s2))

    def occupation(self, e, T):
        return 1.0 / np.expm1(np.clip(e / (K_B * T), 1e-300, 700.0))

    def polarons(self):
        """experiments.magnon_polarons.YIGPolarons with the parameters of the model (couplings g_T, g_L of FSK Eq. (33),
        B_perp = B_PERP_YIG)."""
        from .magnon_polarons import YIGPolarons
        m = self.model
        return YIGPolarons(D=m.D / HBAR, gamma=GAMMA_E, mu0Ms=m.mu0Ms, c_T=m.c_T, c_L=m.c_L, rho=m.rho, a0=m.a,
                           B_perp=B_PERP_YIG * m.a ** 3 / HBAR, eta=self.eta, v2_mag=self.X_dis, dipolar=self.dipolar)

    # -------------------------------------------------------------- kinematics
    def _directions(self):
        c, wc = np.polynomial.legendre.leggauss(self.n_theta)
        return 0.5 * (c + 1), 0.5 * wc                      # cos t on (0, 1), weights summing to 1

    @staticmethod
    def _frames(k, ct):
        """Parents k (n_k,) x directions cos t (n_t,): vectors (P, 3) and orthonormal frames e3 = k^, e1, e2."""
        K, C = np.meshgrid(k, ct, indexing="ij")
        K, C = K.ravel(), C.ravel()
        S = np.sqrt(1 - C ** 2)
        e3 = np.stack([S, 0 * S, C], -1)
        e1 = np.stack([C, 0 * S, -S], -1)
        e2 = np.stack([0 * S, 1 + 0 * S, 0 * S], -1)
        return K[:, None] * e3, e3, e1, e2

    def _moduli(self, F, e3, lo, hi, n_int):
        """Log Gauss-Legendre moduli of the second momentum on the intervals of [lo, hi] where the energy shell exists.
        At fixed modulus x the shell (a root of F in the polar cosine c, F monotonic in c) exists iff F(c = +1) and
        F(c = -1) differ in sign; both are independent of the azimuth (x along +-k^).  Their sign changes in log x are
        located on a scan of n_scan points and refined by bisection; the first n_int valid intervals get n_x nodes
        each (so the integrands are smooth on every interval: no step at the kinematic edges).
        Returns x (P, n_int n_x) and weights of int x^2 dx (= x^3 du)."""
        P = len(lo)
        lo = np.maximum(np.asarray(lo, float), 1e-30)
        hi = np.maximum(np.asarray(hi, float), lo * (1 + 1e-12))
        L0, L1 = np.log(lo), np.log(hi)
        S = int(self.n_scan)
        U = L0[:, None] + (L1 - L0)[:, None] * np.linspace(0.0, 1.0, S)[None, :]
        G = lambda u, sgn: F(sgn * np.exp(u)[:, :, None, None] * e3[:, None, None, :])[:, :, 0]
        cuts = []
        for sgn in (1.0, -1.0):
            g = G(U, sgn)
            ch = np.sign(g[:, 1:]) != np.sign(g[:, :-1])
            order = np.argsort(~ch, axis=1, kind="stable")[:, :2]          # first two sign changes per parent
            has = np.take_along_axis(ch, order, 1)
            a, b = np.take_along_axis(U, order, 1), np.take_along_axis(U, order + 1, 1)
            ga = G(a, sgn)
            for _ in range(self.n_bisect):
                mid = 0.5 * (a + b)
                gm = G(mid, sgn)
                left = np.sign(gm) == np.sign(ga)
                a, ga = np.where(left, mid, a), np.where(left, gm, ga)
                b = np.where(left, b, mid)
            cuts.append(np.where(has, 0.5 * (a + b), L1[:, None]))
        br = np.sort(np.concatenate([L0[:, None]] + cuts + [L1[:, None]], 1), axis=1)
        A, B = br[:, :-1], br[:, 1:]
        mid = 0.5 * (A + B)
        valid = (np.sign(G(mid, 1.0)) * np.sign(G(mid, -1.0)) < 0) & (B > A)
        order = np.argsort(~valid, axis=1, kind="stable")[:, :n_int]
        keep = np.take_along_axis(valid, order, 1)
        A, B = np.take_along_axis(A, order, 1), np.take_along_axis(B, order, 1)
        B = np.where(keep, B, A)
        t, wt = np.polynomial.legendre.leggauss(self.n_x)
        u = A[:, :, None] + (B - A)[:, :, None] * (t[None, None, :] + 1) / 2
        x = np.exp(u).reshape(P, -1)
        wx = ((B - A)[:, :, None] / 2 * wt[None, None, :]).reshape(P, -1) * x ** 3
        return x, wx

    def _shell(self, F, e3, e1, e2, lo, hi, n_int=1):
        """Energy shell of a second momentum x around each parent: moduli from _moduli (intervals inside [lo, hi]),
        uniform azimuths beta; for each (x, beta) the polar cosine c with F(x_vec) = 0 by bisection (one sign change
        of F on [-1, 1]).  Returns x_vec (P, X, B, 3), measure x^3 du dbeta / |dF/dc| (zero without a root)."""
        lo = np.maximum(np.asarray(lo, float), 1e-30)
        x, wx = self._moduli(F, e3, lo, hi, n_int)
        nb = self.n_beta
        b = 2 * math.pi * (np.arange(nb) + 0.5) / nb
        perp = np.cos(b)[None, :, None] * e1[:, None, :] + np.sin(b)[None, :, None] * e2[:, None, :]   # (P, B, 3)

        def vec(c):
            s = np.sqrt(np.clip(1 - c ** 2, 0.0, 1.0))
            return x[:, :, None, None] * (c[..., None] * e3[:, None, None, :] + s[..., None] * perp[:, None, :, :])

        shape = (len(lo), x.shape[1], nb)
        cl, ch = -np.ones(shape), np.ones(shape)
        fl, fh = F(vec(cl)), F(vec(ch))
        ok = np.sign(fl) * np.sign(fh) < 0
        for _ in range(self.n_bisect):
            cm = 0.5 * (cl + ch)
            fm = F(vec(cm))
            left = np.sign(fm) == np.sign(fl)
            cl, fl = np.where(left, cm, cl), np.where(left, fm, fl)
            ch = np.where(left, ch, cm)
        c = 0.5 * (cl + ch)
        h = 1e-6
        cp, cm = np.clip(c + h, -1, 1), np.clip(c - h, -1, 1)
        dF = (F(vec(cp)) - F(vec(cm))) / np.maximum(cp - cm, 1e-300)
        meas = np.where(ok, wx[:, :, None] * (2 * math.pi / nb) / np.maximum(np.abs(dF), 1e-300), 0.0)
        return vec(c), meas

    # -------------------------------------------------------------- rates on (k, cos t)
    def split_rate(self, k, T, ct=None):
        """Gamma_split (s^-1), array (n_k, n_t): three-magnon splitting of the magnon (k, cos t)."""
        ct = self._directions()[0] if ct is None else np.atleast_1d(ct)
        k = np.atleast_1d(np.asarray(k, float))
        p, e3, e1, e2 = self._frames(k, ct)
        D, kD = self.model.D, self.model.k_D
        ep = self.energy(p)
        P = p[:, None, None, :]
        F = lambda xv: ep[:, None, None] - self.energy(xv) - self.energy(P - xv)
        kp = np.linalg.norm(p, axis=-1)
        lo = 0.5 * self.gap_min / (2 * D * kp)
        xv, meas = self._shell(F, e3, e1, e2, lo, kp)
        x2 = P - xv
        a1, a2 = np.sum(xv ** 2, -1) ** 2, np.sum(x2 ** 2, -1) ** 2
        small = a2 / np.maximum(a1 + a2, 1e-300)      # smooth partition s(k1) + s(k2) = 1: each pair once
        inside = (np.sum(x2 ** 2, -1) <= kD ** 2)
        V = three_magnon_vertex(xv, self.Om, self.model.nu) + three_magnon_vertex(x2, self.Om, self.model.nu)
        n1, n2 = self.occupation(self.energy(xv), T), self.occupation(self.energy(x2), T)
        occ = (1 + n1) * (1 + n2) / (1 + self.occupation(ep, T))[:, None, None]
        g = np.sum(np.where(inside, small * meas * np.abs(V) ** 2 * occ, 0.0), axis=(1, 2))
        return (PRE * g).reshape(len(k), len(ct))

    def confluence_rate(self, k, T, ct=None):
        """Gamma_conf (s^-1), array (n_k, n_t): confluence of the magnon (k, cos t) with any thermal magnon."""
        ct = self._directions()[0] if ct is None else np.atleast_1d(ct)
        k = np.atleast_1d(np.asarray(k, float))
        p, e3, e1, e2 = self._frames(k, ct)
        D, kD = self.model.D, self.model.k_D
        ek = self.energy(p)
        P = p[:, None, None, :]
        F = lambda xv: ek[:, None, None] + self.energy(xv) - self.energy(P + xv)
        kp = np.linalg.norm(p, axis=-1)
        lo = 0.5 * self.gap_min / (2 * D * kp)
        hi = np.full_like(kp, min(kD, math.sqrt(60 * K_B * T / D)))
        xv, meas = self._shell(F, e3, e1, e2, lo, np.maximum(hi, lo))
        x3 = P + xv
        inside = np.sum(x3 ** 2, -1) <= kD ** 2
        V = three_magnon_vertex(p, self.Om, self.model.nu)[:, None, None] + three_magnon_vertex(xv, self.Om,
                                                                                                 self.model.nu)
        occ = self.occupation(self.energy(xv), T) * (1 + self.occupation(self.energy(x3), T)) \
            / (1 + self.occupation(ek, T))[:, None, None]
        g = np.sum(np.where(inside, meas * np.abs(V) ** 2 * occ, 0.0), axis=(1, 2))
        return (PRE * g).reshape(len(k), len(ct))

    def anomalous_rate(self, k, T, ct=None, branches=("LA", "TA")):
        """Gamma_an (s^-1), array (n_k, n_t): two magnons (k, k') -> one phonon q = k + k' (B_par, B_perp anomalous
        terms), summed over LA and both TA polarizations."""
        ct = self._directions()[0] if ct is None else np.atleast_1d(ct)
        k = np.atleast_1d(np.asarray(k, float))
        p, e3, e1, e2 = self._frames(k, ct)
        m = self.model
        D, kD, nu = m.D, m.k_D, m.nu
        ek = self.energy(p)
        P = p[:, None, None, :]
        kp = np.linalg.norm(p, axis=-1)
        out = np.zeros(len(kp))
        for br in branches:
            c = m.c_L if br == "LA" else m.c_T
            hc = HBAR * c
            F = lambda qv: ek[:, None, None] + self.energy(qv - P) - hc * np.linalg.norm(qv, axis=-1)
            # shell exists between the roots of F(c = +1) = 0 and outside those of F(c = -1) = 0 (q3 < q < q4)
            hi = np.minimum(1.05 * (hc + 2 * D * kp) / D, self.q_max)
            lo = 0.5 * (2 * self.gap_min + 2 * D * kp ** 2) / (hc + 2 * D * kp)
            act = hi > lo
            if not np.any(act):
                continue
            qv, meas = self._shell(F, e3, e1, e2, np.where(act, lo, 1.0), np.where(act, hi, 1.0), n_int=2)
            meas = np.where(act[:, None, None], meas, 0.0)
            q = np.linalg.norm(qv, axis=-1)
            qh = qv / np.maximum(q, 1e-300)[..., None]
            k2v = qv - P
            inside = (np.sum(k2v ** 2, -1) <= kD ** 2) & (q <= self.q_max)
            if br == "LA":
                pols = [qh]
            else:
                zc = np.cross(np.array([0.0, 0.0, 1.0]), qh)
                nz = np.linalg.norm(zc, axis=-1)
                zc = np.where(nz[..., None] > 1e-8, zc / np.maximum(nz, 1e-300)[..., None], np.array([1.0, 0, 0]))
                pols = [zc, np.cross(qh, zc)]
            A2 = 0.0
            for e in pols:
                A = B_PAR_YIG * (qh[..., 0] * e[..., 0] - qh[..., 1] * e[..., 1]) \
                    - 1j * B_PERP_YIG * (qh[..., 0] * e[..., 1] + qh[..., 1] * e[..., 0])
                A2 = A2 + np.abs(A) ** 2
            M2 = nu ** 2 * HBAR * q * A2 / (2 * m.rho * c)                   # |M|^2 V
            N = self.occupation(hc * q, T)
            occ = self.occupation(self.energy(k2v), T) * (1 + N) / (1 + self.occupation(ek, T))[:, None, None]
            out += np.sum(np.where(inside, meas * M2 * occ, 0.0), axis=(1, 2))
        return (PRE * out).reshape(len(k), len(ct))

    def phonon_decay(self, q, c):
        """Phonon number decay rate (1/s) for the conversion: gamma_ph, or the FSK disorder rate (X/eta) q^2 / (pi c)."""
        if self.gamma_ph is not None:
            return np.full_like(np.asarray(q, float), self.gamma_ph * self.gamma_ph_scale)
        return self.gamma_ph_scale * (self.X_dis / self.eta) * np.asarray(q, float) ** 2 / (math.pi * c)

    def conversion_rate(self, k, T=None, ct=None):
        """Gamma_conv (s^-1), array (n_k, n_t): decay of the magnon-like eigenvalue of the damped magnon-phonon
        matrix (module text).  Independent of T (phonon bath in equilibrium, gamma_ph independent of T)."""
        ct = self._directions()[0] if ct is None else np.atleast_1d(ct)
        k = np.atleast_1d(np.asarray(k, float))
        K, C = np.meshgrid(k, ct, indexing="ij")
        p, _, _, _ = self._frames(k, ct)
        wm = self.energy(p).reshape(K.shape) / HBAR
        pol = self.polarons()
        gT, gL = pol.couplings(K, C)
        m = self.model
        H = np.zeros(K.shape + (3, 3), complex)
        H[..., 0, 0] = wm
        H[..., 1, 1] = m.c_T * K - 0.5j * self.phonon_decay(K, m.c_T)
        H[..., 2, 2] = m.c_L * K - 0.5j * self.phonon_decay(K, m.c_L)
        H[..., 0, 1] = H[..., 1, 0] = gT
        H[..., 0, 2] = H[..., 2, 0] = gL
        lam, vec = np.linalg.eig(H)
        i = np.argmax(np.abs(vec[..., 0, :]) ** 2, axis=-1)
        lm = np.take_along_axis(lam, i[..., None], -1)[..., 0]
        return np.maximum(-2 * lm.imag, 0.0)

    # -------------------------------------------------------------- direction averages and number relaxation
    def rates(self, k, T):
        """Direction-averaged rates (s^-1) at moduli k: split, conf, anomalous (linewidths) and the per-mode
        number-relaxation rates three_magnon = (split + conf)/3, anomalous_n = 2 anomalous, conversion, total_n."""
        ct, wc = self._directions()
        sp = self.split_rate(k, T, ct) @ wc
        co = self.confluence_rate(k, T, ct) @ wc
        an = self.anomalous_rate(k, T, ct) @ wc
        cv = self.conversion_rate(k, T, ct) @ wc
        out = dict(split=sp, conf=co, anomalous=an, three_magnon=(sp + co) / 3, anomalous_n=2 * an, conversion=cv)
        out["total_n"] = out["three_magnon"] + out["anomalous_n"] + out["conversion"]
        return out

    def k_nodes(self, T, n_k):
        """Log Gauss-Legendre moduli from 0.05 sqrt(gap/D) to min(k_D, sqrt(40 k_B T / D)) and weights of int dk."""
        m = self.model
        lo, hi = 0.05 * math.sqrt(self.gap_min / m.D), min(m.k_D, math.sqrt(40 * K_B * T / m.D))
        u, wu = np.polynomial.legendre.leggauss(n_k)
        k = np.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * (u + 1) / 2)
        return k, (math.log(hi) - math.log(lo)) / 2 * wu * k

    def relaxation(self, T, n_k=24, measure="dipolar"):
        """Number relaxation R (1/(J m^3 s)) per channel, chi (1/(J m^3)), the number-weighted rates R / chi (1/s)
        and alpha_eq = R / sum w 2 eps / hbar.  measure 'dipolar': w with the dispersion of the rates (consistent:
        R_split = R_conf / 2); 'isotropic': w of the YIGMagnons band (as in YIGMagnons.coefficients)."""
        k, wk = self.k_nodes(T, n_k)
        ct, wc = self._directions()
        p, _, _, _ = self._frames(k, ct)
        if measure == "dipolar":
            e = self.energy(p).reshape(len(k), len(ct))
        else:
            e = np.repeat(self.model.energy(k)[:, None], len(ct), 1)
        x = e / (K_B * T)
        w = (wk * k ** 2 / (2 * math.pi ** 2))[:, None] * wc[None, :] * np.exp(-x) / np.expm1(-x) ** 2 / (K_B * T)
        sp, co = self.split_rate(k, T, ct), self.confluence_rate(k, T, ct)
        an, cv = self.anomalous_rate(k, T, ct), self.conversion_rate(k, T, ct)
        R = dict(split=float(np.sum(w * sp)), conf_half=float(np.sum(w * co)) / 2,
                 anomalous=float(np.sum(w * 2 * an)), conversion=float(np.sum(w * cv)))
        R["three_magnon"] = float(np.sum(w * (sp + co) / 3))
        R["total"] = R["three_magnon"] + R["anomalous"] + R["conversion"]
        chi = float(np.sum(w))
        gilbert1 = float(np.sum(w * 2 * e / HBAR))
        return dict(T=T, R=R, chi=chi, Gamma_n={c: v / chi for c, v in R.items()},
                    alpha_eq={c: v / gilbert1 for c, v in R.items()}, k=k)

    def relaxation_conversion_golden(self, T, n_theta=24):
        """Golden-rule (gamma_ph >> g) limit of R_conv: sum_lambda int d^3k/(2 pi)^3 w 2 pi g_lambda^2
        delta(w_m - c_lambda k) = sum_lambda int dOmega / (2 pi)^3 k*^2 w(k*) 2 pi g^2 / |v_m - c| at the upper
        crossing k* ~ hbar c / D of each direction (the lower crossing k ~ gap / hbar c is left out)."""
        c, wc = np.polynomial.legendre.leggauss(n_theta)
        ct, wc = 0.5 * (c + 1), 0.5 * wc
        pol = self.polarons()
        m = self.model
        tot = 0.0
        for j, (mu, w) in enumerate(zip(ct, wc)):
            dirv = np.array([math.sqrt(1 - mu ** 2), 0.0, mu])
            wm = lambda kk: float(self.energy(kk * dirv)) / HBAR
            gT, gL = pol.couplings(np.array([1.0]), np.array([mu]))
            for cs, g1 in ((m.c_T, gT[0]), (m.c_L, gL[0])):
                f = lambda kk: wm(kk) - cs * kk
                ks = brentq(f, 0.5 * HBAR * cs / m.D, 3 * HBAR * cs / m.D)
                h = 1e-6 * ks
                vm = (wm(ks + h) - wm(ks - h)) / (2 * h)
                e = HBAR * wm(ks)
                xx = e / (K_B * T)
                wth = math.exp(-xx) / math.expm1(-xx) ** 2 / (K_B * T)
                g2 = g1 ** 2 * ks                                           # g^2 grows as k
                tot += w * 4 * math.pi / (2 * math.pi) ** 3 * ks ** 2 * wth * 2 * math.pi * g2 / abs(vm - cs)
        return tot


# ====================================================================== YIGMagnons with the microscopic channels
@lru_cache(maxsize=64)
def _number_table(nc, T, n_table):
    m = nc.model
    k = np.geomspace(0.05 * math.sqrt(nc.gap_min / m.D), m.k_D, n_table)
    return k, nc.rates(k, T)


@dataclass(frozen=True)
class YIGNumberRelaxation(YIGMagnons):
    """YIGMagnons whose 'number' rate is the Gilbert term 2 alpha_mr eps / hbar (alpha_mr = 0 by default here) plus
    the microscopic channels of `channels` (module text), tabulated on n_table log moduli and interpolated (linear
    in log k; zero above k_D).  literature() keeps every tutorial-68 channel and sets alpha_mr = 0."""
    channels: tuple = CHANNELS
    n_table: int = 24
    nc_theta: int = 6
    nc_x: int = 48
    nc_beta: int = 12
    nc_dipolar: bool = True
    gamma_ph: Optional[float] = None
    gamma_ph_scale: float = 1.0

    @classmethod
    def literature(cls, **kw):
        alpha = kw.pop("alpha_mr", 0.0)
        return replace(super().literature(**kw), alpha_mr=alpha)

    def number_channels(self):
        base = YIGMagnons(**{f: getattr(self, f) for f in YIGMagnons.__dataclass_fields__})
        return NumberChannels(model=base, dipolar=self.nc_dipolar, n_theta=self.nc_theta, n_x=self.nc_x,
                              n_beta=self.nc_beta, gamma_ph=self.gamma_ph, gamma_ph_scale=self.gamma_ph_scale)

    def number_rates(self, k, T):
        """dict channel -> per-mode number-relaxation rate (s^-1) at moduli k (interpolated table)."""
        kt, tab = _number_table(self.number_channels(), float(T), int(self.n_table))
        k = np.atleast_1d(np.asarray(k, float))
        lk = np.log(np.clip(k, kt[0], None))
        key = dict(three_magnon="three_magnon", anomalous="anomalous_n", conversion="conversion")
        return {c: np.where(k <= kt[-1], np.interp(lk, np.log(kt), tab[key[c]]), 0.0) for c in self.channels}

    def rates(self, k, T):
        r = super().rates(k, T)
        extra = self.number_rates(k, T)
        add = sum(extra.values()) if extra else 0.0
        r["gilbert"] = r["number"]
        r.update({f"number_{c}": v for c, v in extra.items()})
        r["number"] = r["number"] + add
        r["total"] = r["total"] + add
        return r
