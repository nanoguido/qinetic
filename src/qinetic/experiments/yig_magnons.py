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
Magnetization M along z, a cubic axis.  Spin density s = Ms / (g mu_B), nu = 1 / s.

Rates (s^-1).  Momentum-relaxing channels add (Matthiessen); normal magnon-magnon collisions conserve the momentum
and enter through the Callaway form below.
  * 'phonon': exchange striction, LA phonons (c_L, rho) in equilibrium, deformation potential
    Xi_kk' = b D (k . k') (the exchange energy D k.k' changes with the dilation, b = d ln D / d ln V; the 3D form of
    engines.electron_phonon.ExchangeStriction), golden rule with exact kinematics (absorption N, emission N + 1):
        Gamma(k) = (1 / 8 pi k rho c D) int dq q^2 |V(k, k')|^2 [N(cq) or N(cq) + 1],     |V|^2 = b^2 D^2 (k . k')^2,
        k . k' = k^2 + k q cos,  cos = (hbar c -+ D q) / (2 D k)  (absorption, emission; |cos| <= 1);
    magnons slower than sound (2 D k < hbar c) cannot emit (no Cerenkov emission), so at low T the rate is
    activated (phonons of q >= hbar c / D - 2 k).  Phonon wave numbers up to q_ph (default 2 k_D).
  * 'magnetoelastic': the anisotropic magnetoelastic energy (n / Ms^2) sum B_ab M_a M_b X_ab with
    B_ab = delta_ab B_par + (1 - delta_ab) B_perp (A. Rueckriegel, P. Kopietz, D. A. Bozhko, A. A. Serga and
    B. Hillebrands, PRB 89, 184413 (2014), Eqs. (3.1), (3.3); nB_par = 3.48e5 J/m^3, nB_perp = 6.96e5 J/m^3, Eq. (3.7);
    the B_perp of B. Flebus et al., PRB 95, 144420 (2017), Table I, experiments/magnon_polarons.py, is the same).
    To second order in the magnon field the number-conserving (two-magnon, one-phonon) part comes from B_par only:
        H = int dV G psi^+ psi (X_xx + X_yy - 2 X_zz),     G = B_par g mu_B / Ms   (J),
    the vertex U_q of Rueckriegel et al. Eq. (3.32a) (B_perp enters the one-magnon one-phonon hybridization of
    magnon_polarons and the anomalous two-magnon terms V_q, left out).  It does not depend on k at small k: it is the
    channel that reaches the subthermal magnons.  For a phonon (q, e_lambda) the strain is X:(Q) = i q (q^ . Q . e),
    Q = diag(1, 1, -2): LA (q^ Q q^)^2 = (1 - 3 cos^2)^2, TA1 (polar polarization) 9 cos^2 sin^2, TA2 0 (the TA1/TA2/LA
    structure of FSK Eq. (19)).  The rate has the kinematics of 'phonon' with |V|^2 = G^2 <A_lambda^2>, the
    angular average over phonon directions (direction-averaged magnon rate): <A_LA^2> = 4/5, <A_TA1^2> = 6/5.
  * 'disorder': s-wave magnetic disorder, golden rule 2 pi X rho(omega) = X k hbar / (2 pi D) with
    X = L^3 |v_mag|^2 / hbar^2 (FSK Eq. (32), Sec. IV A: X = 1e-5 m^3/s^2, mean free path 4 pi (D/hbar)^2 / X ~ 80 um).
  * 'boundary' (Casimir): v(k) / L_b;  'floor': an elastic constant gamma0.
  * 'number' (spin non-conserving): Gamma_nc = 2 alpha_mr eps / hbar (Gilbert form).  With alpha_mr = the FMR damping
    (FSK Table I: 1e-4) this is a literature input; YIGMagnons.calibrate fits it to lambda_m instead.
  * 'four_magnon' (normal, momentum conserving): exchange four-magnon scattering of the continuum ferromagnet.  The
    exchange energy A (grad m)^2 with the Holstein-Primakoff field (m_+ = sqrt(2 nu) psi sqrt(1 - nu |psi|^2 / 2),
    m_z = 1 - nu |psi|^2, D = 2 A nu) gives H_4 = (D nu / 2) int [(grad rho)^2 / 2 - rho |grad psi|^2], rho = |psi|^2,
    whose symmetrized vertex is -(D nu / 2 V) (k1 . k2) on shell (the long-wavelength Dyson vertex; dyson_vertex).
    Golden rule (linearized out-scattering rate):
        Gamma_N(k1) = (D nu^2 / 16 pi^3 hbar) int k2^2 dk2 dc (k1 . k2)^2 n2 r int_-1^1 dmu (1 + n3)(1 + n4) / (1 + n1),
    k3,4 = P/2 +- r n^ on the energy shell (P = k1 + k2, r = |k1 - k2| / 2, mu = n^ . P^); all four inside k_D.
    four_magnon = 'off' (default), 'callaway' (momentum conserving, below) or 'rta' (added to the Matthiessen sum:
    the naive treatment, for comparison).
Transport (number current j = -sigma_N grad mu - zeta_N grad T; CPBDW units sigma_m = 2 e^2 sigma_N, L = 2 e T zeta_N),
w = d^3k/(2 pi)^3 (-dn/deps):
    RTA:  sigma_N = sum w (v^2/3) tau,  zeta_N = ... (eps/T),  kappa_m = ... eps^2 / T,  tau = 1 / Gamma_R,
          Gamma_R = phonon + magnetoelastic + disorder + boundary + floor + number;
    Callaway (J. Callaway, Phys. Rev. 113, 1046 (1959)): the collision operator relaxes at Gamma_R + Gamma_N, the
    normal part towards the drifting distribution (the momentum pattern p = k_x is conserved:
    engines.spacetime.conserving_relaxation).  For sources a, b odd in k_x (Sherman-Morrison):
          L_ab = sum w a b / (3 Gamma) + A_a A_b / den,  A_a = sum w a k Gamma_N / (3 Gamma),
          den = sum w k^2 Gamma_N Gamma_R / (3 Gamma),  Gamma = Gamma_R + Gamma_N,  a, b = v, v eps.
    For a parabolic band the number current is (2D / hbar^2) times the momentum, so with Gamma_N -> infinity
    sigma_N = (2D/hbar)^2 (sum w k^2/3)^2 / sum w k^2 Gamma_R / 3: the subthermal log is gone.
    chi = sum w,  R = sum w Gamma_nc,  lambda_m = sqrt(sigma_N / R).
Parameters.  YIGMagnons() keeps the exchange-striction model of tutorial 13 (b, gamma0, alpha_mr fitted by
calibrate()).  YIGMagnons.literature() switches on every channel with literature inputs and nothing fitted: B_par
(Rueckriegel et al.), X (FSK), alpha_mr = FMR damping (FSK Table I), c_L, c_T, rho (Rueckriegel Eq. (3.16), (3.15)),
D (CPBDW), Ms; b = 3 is an estimate (Bloch's rule J ~ r^-10 gives d ln D / d ln V = (2 - 10)/3 ~ -2.7), not a fit.
Outcome (tutorial 68): the magnetoelastic (~5e5 1/s), disorder and Gilbert rates stay below 0.1 x the boundary rate
of a 210 nm film, so the literature model is boundary limited: sigma_m(293 K) = 6.5e7 S/m against the 5.1e5 S/m
extracted from the nonlocal data with g_s = 1.5e13 S/m^2 (the same signal follows with g_s ~ 1.2e12 S/m^2), and
sigma_m(5 K)/sigma_m(293 K) = 0.01 against 0.14.
"""
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.constants import e as E_CHARGE, hbar as HBAR, k as K_B, mu_0 as MU0

from .nonlocal_pt import BulkMagnonCoefficients

__all__ = ["YIGMagnons", "kittel_gap", "magnetoelastic_angular_weights", "dyson_vertex", "B_PAR_YIG", "B_PERP_YIG"]

GAMMA_E = 1.76085963e11                       # electron gyromagnetic ratio, 1/(s T)
B_PAR_YIG = 3.48e5                            # J/m^3, n B_par of YIG (Rueckriegel et al. 2014, Eq. (3.7))
B_PERP_YIG = 6.96e5                           # J/m^3, n B_perp (same; = hbar B_perp / a0^3 of FSK Table I)


def kittel_gap(B, mu0Ms):
    """hbar omega of the uniform mode of an in-plane magnetized film, hbar gamma sqrt(B (B + mu0 Ms)) (J)."""
    return HBAR * GAMMA_E * math.sqrt(B * (B + mu0Ms))


def magnetoelastic_angular_weights(n=64):
    """Angular averages over phonon directions q^ of |q^ . Q . e_lambda|^2, Q = diag(1, 1, -2) (the strain combination
    X_xx + X_yy - 2 X_zz of the B_par vertex), for e = LA (q^), TA1 (polar unit vector), TA2 (azimuthal), by
    quadrature with explicit polarization vectors.  Closed forms: 4/5, 6/5, 0."""
    x, w = np.polynomial.legendre.leggauss(n)
    ph = 2 * np.pi * (np.arange(2 * n) + 0.5) / (2 * n)
    C, P = np.meshgrid(x, ph, indexing="ij")
    S = np.sqrt(1 - C ** 2)
    qh = np.stack([S * np.cos(P), S * np.sin(P), C])
    eth = np.stack([C * np.cos(P), C * np.sin(P), -S])
    eph = np.stack([-np.sin(P), np.cos(P), 0 * P])
    Q = np.array([1.0, 1.0, -2.0])[:, None, None]
    out = {}
    for name, e in (("LA", qh), ("TA1", eth), ("TA2", eph)):
        A = np.sum(qh * Q * e, axis=0)
        out[name] = float(np.sum(w[:, None] * A ** 2) / (2 * 2 * n))
    return out


def dyson_vertex(k1, k2, k3, k4):
    """Symmetrized coefficient f of (D nu / 2 V) a1^+ a2^+ a3 a4 in the quartic exchange energy (module text):
    f = [(k1 - k3)^2 + (k1 - k4)^2] / 4 - (k1 + k2) . (k3 + k4) / 4  (= -k1 . k2 on the energy shell)."""
    k1, k2, k3, k4 = (np.asarray(v, float) for v in (k1, k2, k3, k4))
    return (np.sum((k1 - k3) ** 2, -1) + np.sum((k1 - k4) ** 2, -1)) / 4 - np.sum((k1 + k2) * (k3 + k4), -1) / 4


@dataclass(frozen=True)
class YIGMagnons:
    D: float = 8.458e-40          # J m^2 (Cornelissen et al. 2016, Table II)
    a: float = 12.376e-10         # m
    B: float = 0.01               # T
    mu0Ms: float = 0.18           # T
    c_L: float = 7.2e3            # m/s
    c_T: float = 3.843e3          # m/s (Rueckriegel et al. 2014, Eq. (3.16))
    rho: float = 5170.0           # kg/m^3
    b: float = 1.0                # exchange-striction parameter (fitted by calibrate)
    gamma0: float = 0.0           # s^-1, elastic floor (fitted)
    L_b: float = 210e-9           # m, boundary (film thickness)
    alpha_mr: float = 1e-7        # magnon-number relaxation (fitted)
    n_k: int = 500
    n_q: int = 400
    B_par: float = 0.0            # J/m^3, magnetoelastic B_par (literature: B_PAR_YIG); 0 = channel off
    X_dis: float = 0.0            # m^3/s^2, disorder L^3 |v_mag|^2 / hbar^2 (FSK: 1e-5); 0 = off
    four_magnon: str = "off"      # 'off', 'callaway' (momentum conserving) or 'rta'
    q_ph: float = None            # 1/m, largest phonon wave number (None: 2 k_D, the legacy value)
    n_4m: int = 32                # Gauss-Legendre nodes per variable of the four-magnon integral

    @classmethod
    def literature(cls, **kw):
        """Every channel on, literature inputs, nothing fitted (module text): B_par (Rueckriegel et al. 2014),
        X and alpha (FSK Table I, Sec. IV A), b = 3 (Bloch's-rule estimate), Callaway four-magnon collisions,
        acoustic phonons inside the Debye sphere of the primitive cell (q_ph = k_D)."""
        from .magnon_polarons import YIGPolarons
        fsk = YIGPolarons()
        base = cls(b=3.0, gamma0=0.0, alpha_mr=fsk.alpha, B_par=B_PAR_YIG, X_dis=fsk.v2_mag, four_magnon="callaway")
        base = replace(base, q_ph=base.k_D)
        return replace(base, **kw)

    # -------------------------------------------------------------- band
    @property
    def gap(self):
        return kittel_gap(self.B, self.mu0Ms)

    @property
    def k_D(self):
        return (6 * math.pi ** 2 / (self.a ** 3 / 2)) ** (1 / 3)

    @property
    def nu(self):
        """Volume per unit spin, g mu_B / Ms (m^3)."""
        return HBAR * GAMMA_E / (self.mu0Ms / MU0)

    @property
    def G_me(self):
        """Magnetoelastic number-conserving vertex G = B_par g mu_B / Ms (J)."""
        return self.B_par * self.nu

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
    def _phonon_lines(self, k, T, c):
        """Gauss-Legendre q nodes of the one-phonon processes of magnon k with a phonon of velocity c (module text):
        yields (q, wq, k . k', occupation, allowed) for absorption and emission."""
        D, hc = self.D, HBAR * c
        qmax = 2 * self.k_D if self.q_ph is None else self.q_ph
        x, wx = np.polynomial.legendre.leggauss(self.n_q)
        for sgn in (1.0, -1.0):                                    # absorption, emission
            # q range where |cos| <= 1: absorption [hc/D - 2k, hc/D + 2k], emission [0, 2k - hc/D]
            if sgn > 0:
                lo, hi = np.clip(hc / D - 2 * k, 0, None), np.minimum(hc / D + 2 * k, qmax)
            else:
                lo, hi = np.zeros_like(k), np.minimum(np.clip(2 * k - hc / D, 0, None), qmax)
            hi = np.maximum(hi, lo)
            q = 0.5 * (hi - lo)[:, None] * (x[None, :] + 1) + lo[:, None]
            wq = 0.5 * (hi - lo)[:, None] * wx[None, :]
            cos = (sgn * hc - D * q) / (2 * D * k[:, None])
            kk = k[:, None] ** 2 + k[:, None] * q * cos
            xph = hc * q / (K_B * T)
            N = 1.0 / np.expm1(np.clip(xph, 1e-300, 700))
            occ = N if sgn > 0 else N + 1
            yield q, wq, kk, occ, np.abs(cos) <= 1

    def magnon_phonon_rate(self, k, T):
        """Gamma_mp(k) (s^-1): exchange striction, absorption + emission of LA phonons, exact kinematics."""
        k = np.atleast_1d(np.asarray(k, float))
        out = np.zeros_like(k)
        for q, wq, kk, occ, ok in self._phonon_lines(k, T, self.c_L):
            out += np.sum(np.where(ok, wq * q ** 2 * kk ** 2 * occ, 0.0), axis=1)
        return self.b ** 2 * self.D / (8 * math.pi * k * self.rho * self.c_L) * out

    def magnetoelastic_rate(self, k, T, branches=("LA", "TA1")):
        """Gamma_me(k) (s^-1): the B_par two-magnon one-phonon vertex (module text), LA and TA1 phonons, exact
        kinematics, direction-averaged angular weights <A^2> (TA2 does not couple)."""
        k = np.atleast_1d(np.asarray(k, float))
        out = np.zeros_like(k)
        if self.B_par == 0.0:
            return out
        A2 = {"LA": 0.8, "TA1": 1.2, "TA2": 0.0}
        for br in branches:
            c = self.c_L if br == "LA" else self.c_T
            s = np.zeros_like(k)
            for q, wq, kk, occ, ok in self._phonon_lines(k, T, c):
                s += np.sum(np.where(ok, wq * q ** 2 * occ, 0.0), axis=1)
            out += A2[br] * s / c
        return self.G_me ** 2 / (8 * math.pi * k * self.rho * self.D) * out

    def disorder_rate(self, k):
        """2 pi X rho(omega) = X k hbar / (2 pi D) (s^-1), FSK Eq. (32) with hbar omega = D k^2."""
        return self.X_dis * HBAR * np.asarray(k, float) / (2 * math.pi * self.D)

    def four_magnon_rate(self, k, T):
        """Gamma_N(k) (s^-1): normal exchange four-magnon scattering, golden rule on the energy shell (module text)."""
        k1 = np.atleast_1d(np.asarray(k, float))
        kT = K_B * T
        kD = self.k_D
        k2max = min(kD, math.sqrt(60 * kT / self.D))
        n = int(self.n_4m)
        x, wx = np.polynomial.legendre.leggauss(n)
        k2, w2 = 0.5 * k2max * (x + 1), 0.5 * k2max * wx
        c, wc = x, wx
        mu, wm = 0.5 * (x + 1), wx                                   # (0, 1), x2 for the mu -> -mu symmetry (w/2 * 2)
        occ = lambda kk: 1.0 / np.expm1((self.gap + self.D * kk) / kT)
        K2, C = k2[:, None, None], c[None, :, None]
        n2 = occ(K2 ** 2)
        out = np.zeros_like(k1)
        for i, ka in enumerate(k1):
            P2 = ka ** 2 + K2 ** 2 + 2 * ka * K2 * C
            r = 0.5 * np.sqrt(np.maximum(ka ** 2 + K2 ** 2 - 2 * ka * K2 * C, 0.0))
            Pr = np.sqrt(P2) * r * mu[None, None, :]
            k3s, k4s = P2 / 4 + r ** 2 + Pr, P2 / 4 + r ** 2 - Pr
            inside = (k3s <= kD ** 2) & (k4s <= kD ** 2)
            F = np.sum(wm * np.where(inside, (1 + occ(k3s)) * (1 + occ(k4s)), 0.0), axis=-1)
            g = (w2[:, None] * wc[None, :]) * k2[:, None] ** 2 * (ka * k2[:, None] * c[None, :]) ** 2 \
                * n2[..., 0] * r[..., 0] * F
            out[i] = np.sum(g) / (1 + occ(ka ** 2))
        return self.D * self.nu ** 2 / (16 * math.pi ** 3 * HBAR) * out

    def rates(self, k, T):
        """dict of the rates (s^-1) at wave vectors k: phonon, magnetoelastic, disorder, boundary, floor, number,
        four_magnon (normal) and total (the Matthiessen sum of the momentum-relaxing ones; four_magnon is in it only
        for four_magnon = 'rta')."""
        k = np.atleast_1d(np.asarray(k, float))
        r = dict(phonon=self.magnon_phonon_rate(k, T), boundary=self.velocity(k) / self.L_b,
                 floor=np.full(k.shape, float(self.gamma0)),
                 number=2 * self.alpha_mr * self.energy(k) / HBAR)
        tot = r["phonon"] + r["boundary"] + r["floor"] + r["number"]
        if self.B_par != 0.0:
            r["magnetoelastic"] = self.magnetoelastic_rate(k, T)
            tot = tot + r["magnetoelastic"]
        if self.X_dis != 0.0:
            r["disorder"] = self.disorder_rate(k)
            tot = tot + r["disorder"]
        if self.four_magnon not in ("off", "callaway", "rta"):
            raise ValueError(f"four_magnon must be 'off', 'callaway' or 'rta', not {self.four_magnon!r}")
        if self.four_magnon != "off":
            r["four_magnon"] = self.four_magnon_rate(k, T)
            if self.four_magnon == "rta":
                tot = tot + r["four_magnon"]
        r["total"] = tot
        return r

    # -------------------------------------------------------------- transport
    def coefficients(self, T):
        """BulkMagnonCoefficients (SI) at temperature T (K); extra: the RTA sigma_N and the Callaway correction."""
        k, w = self.k_grid()
        e, v = self.energy(k), self.velocity(k)
        x = e / (K_B * T)
        mdn = np.exp(-x) / (-np.expm1(-x)) ** 2 / (K_B * T)            # -dn/de
        meas = w * k ** 2 / (2 * math.pi ** 2)                        # d^3k / (2 pi)^3
        r = self.rates(k, T)
        extra = {}
        if self.four_magnon == "callaway":
            GN, GR = r["four_magnon"], r["total"]
            G = GR + GN
            wt = meas * mdn / 3
            den = float(np.sum(wt * k ** 2 * GN * GR / G))
            A1 = float(np.sum(wt * v * k * GN / G))
            AE = float(np.sum(wt * v * e * k * GN / G))
            tau = 1 / G
            base = meas * v ** 2 / 3 * tau * mdn
            corr = (lambda a, b: a * b / den) if den > 0 else (lambda a, b: 0.0)
            sigma_N = float(np.sum(base)) + corr(A1, A1)
            zeta_N = float(np.sum(base * e / T)) + corr(A1, AE) / T
            kappa_m = float(np.sum(base * e ** 2 / T)) + corr(AE, AE) / T
            extra = dict(sigma_N_rta=float(np.sum(meas * v ** 2 / 3 * mdn / GR)), callaway_term=corr(A1, A1))
        else:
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
                                      kappa_m=kappa_m, chi=chi, relaxation=R, lambda_m=lam, extra=extra)

    def spacetime(self, T, n_angles=24, workers=None):
        """
        The space-time Boltzmann solver of this model at temperature T (K), as a nonlocal_pt.SpaceTimeTransport
        (transport = "spacetime"): states of the isotropic 3D branch on the k grid of the model times n_angles
        Gauss-Legendre directions (spacetime.isotropic_states), measure w = d^3k/(2 pi)^3 (-dn/de), and
            C = conserving_relaxation(w, Gamma_boundary + Gamma_floor (+ Gamma_disorder), shells)   elastic
              + conserving_relaxation(w, Gamma_phonon (+ Gamma_magnetoelastic), 'number')   magnons <-> phonons
              + conserving_relaxation(w, Gamma_four_magnon, [1, E, k_x])     normal collisions ('callaway')
              + diag(w Gamma_number)                                              the number-relaxing channel
        (the operator of tutorial 64; four_magnon = 'rta' puts Gamma_four_magnon with the phonons).  Solver units:
        ps and um; rates spanning many decades keep every positive relaxon (tol = 0).  Velocities of the states
        along the transport axis x."""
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
        elastic = r["boundary"] + r["floor"] + r.get("disorder", 0.0)
        inel = r["phonon"] + r.get("magnetoelastic", 0.0) + (r["four_magnon"] if self.four_magnon == "rta" else 0.0)
        C = STB.conserving_relaxation(wn, elastic[sh] * 1e-12, st["X_shell"]) \
            + STB.conserving_relaxation(wn, inel[sh] * 1e-12, "number") + np.diag(wn * r["number"][sh] * 1e-12)
        if self.four_magnon == "callaway":
            kT = math.sqrt(K_B * T / self.D)
            X = np.stack([np.ones_like(x), x, st["k"] * st["cos"] / kT], axis=1)
            C = C + STB.conserving_relaxation(wn, r["four_magnon"][sh] * 1e-12, X)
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
