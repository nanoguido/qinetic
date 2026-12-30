"""
Two-flexural-phonon (two-ZA) scattering of Dirac electrons in a suspended membrane (graphene): resistivity and
Herring phonon-drag thermopower.

A flat sheet is even under z -> -z, so out-of-plane (flexural, ZA) phonons h(r) couple to the electrons only at
second order, through the strain u_ij = (1/2) d_i h d_j h (E. Mariani and F. von Oppen, PRL 100, 076801 (2008);
E. V. Castro, H. Ochoa, M. I. Katsnelson, R. V. Gorbachev, D. C. Elias, K. S. Novoselov, A. K. Geim and F. Guinea,
PRL 105, 266601 (2010)):
    scalar (deformation) potential   V_s = g (u_xx + u_yy)               (g screened, g ~ 3 eV for graphene),
    gauge field                      A = g2 (u_xx - u_yy, -2 u_xy),  g2 = beta hbar v_F / 2a  (beta ~ 3).
Flexural modes  omega(q) = sqrt(alpha^2 q^4 + ubar v_L^2 q^2),  alpha = sqrt(kappa / rho) (bending rigidity kappa,
mass density rho), ubar a built-in strain (tension) and v_L the longitudinal sound velocity; h = sum_q l_q (b_q +
b^+_-q) e^{iqr}, l_q^2 = 1 / (2 rho omega_q) (unit area).  For a pair (q1, q2) of phonons the strain amplitude is
-(q1_i q2_j + q1_j q2_i) l1 l2 / 2 (both orderings of the product counted), so the squared matrix elements between
the chiral states k -> k' = k + Q are
    |M_s|^2 = g^2 (q1 . q2)^2 l1^2 l2^2 (1 + cos theta_kk') / 2,
    |M_g|^2 = g2^2 q1^2 q2^2 l1^2 l2^2 [1 - cos(2 phi_Q + 2 phi_1 + 2 phi_2)] / 2   (one valley),
whose orientation-dependent part and the scalar-gauge interference average out over the rotation of the pair
(trigonal, not isotropic, terms): <|M_g|^2> = g2^2 q1^2 q2^2 l1^2 l2^2 / 2.
Processes (each unordered pair of initial and final configurations once):
    (a) absorb q1, emit q2:  Q = q1 - q2,  Omega = omega1 - omega2,  N1 (N2 + 1),
    (b) absorb q1 and q2:    Q = q1 + q2,  Omega = omega1 + omega2,  N1 N2,
both summed over ordered pairs with a factor 1/2.  The degenerate electrons (T << E_F) scatter quasi-elastically
on the Fermi circle:  sum_k f_k (1 - f_k') delta(E_k' - E_k - Omega) -> Omega (1 + n(Omega)) J(Q) with the pair
density J(Q) = k_F / (2 pi^2 v_F^2 Q sqrt(1 - Q^2 / 4 k_F^2)) (Q < 2 k_F) and (1 + cos theta_kk')/2 = 1 - Q^2/4k_F^2.
Resistivity (variational, trial phi = k_x; exact for quasi-elastic scattering of a degenerate isotropic band):
    rho = (1 / T n^2) (1/2) sum_types int d^2q1 d^2Q / (2 pi)^4  g_s 2 pi <|M|^2> Nfac Omega (1 + n(Omega)) J(Q) Q^2 / 2.
Herring drag (phonons driven by -grad T with relaxation time tau_p, electrons relaxing fast; C. Herring, Phys. Rev.
96, 1163 (1954)): chi_q = -tau_p omega v_q . grad T / T^2 and
    S_drag = (1 / n T^2) (1/2) sum_types int ... P (tau1 omega1 v1 +- tau2 omega2 v2) . Q / 2
(+ for (b), - for (a)), which for one phonon reduces to (1/2n) sum_q C_q tau_p / tau_pe.
Quadrature: Q = 2 k_F sin t (removes the 1/sqrt edge of J), q1 in log scale (Gauss-Legendre), the relative angle chi
of Q and q1 by the periodic trapezoid rule, restricted to q1 <= q2 (the integrands are symmetric under
q1 <-> q2: the reverse process for (a)), so that soft phonons sit at the log-spaced q1 -> q_c edge; phonons with
q < q_c (infrared cutoff: finite size, or the crossover to the anharmonic regime) are absent.
High-T asymptote (q_c << 2 k_F << q_T, ubar = 0): the leading logarithm comes from pairs with one soft phonon,
    rho -> D^2 T^2 ln(2 k_F / q_c) / (2 g_s kappa^2 v_F^2 k_F^2),   D^2 = g^2 / 2 + g2^2,
i.e. 1/tau = D^2 T^2 ln(2 k_F / q_c) / (8 pi kappa^2 v_F k_F) (the D^2 combination of Castro et al. 2010;
flexural_high_T_resistivity).  The logarithm is cut at 2 k_F (the other phonon carries the transfer Q < 2 k_F),
not at q_T: pairs of two thermal phonons give a convergent, T^2 k_F^-1 term without logarithm.
Comparison with Castro et al., PRL 105, 266601 (2010) (castro_eq5_rate, castro_rate; tutorial 47):
  * their Eq. (5), evaluated numerically, equals our process (a) alone (absorb one phonon, emit the other) to 1e-4;
    process (b) (absorb or emit both) is not in Eq. (5) and contributes as much at T >> T_BG, so our rate is
    2 x Eq. (5);
  * the leading logarithm of Eq. (5) is D^2 T^2 ln(2 k_F / q_c) / (16 pi kappa^2 v_F k_F), and Eq. (5) is exactly
    proportional to T^2 at fixed q_c; Eq. (7), D^2 T^2 ln(T / omega_c) / (64 pi kappa^2 v_F k_F), has half that
    coefficient of ln q_c (ln omega_c = 2 ln q_c + const) and T, not omega(2 k_F), in the logarithm.
The ratio 8 of the coefficients (ours 1/8 pi in front of ln q, Eq. (7) 1/64 pi in front of ln omega) is therefore
2 (process (b)) x 2 (Eq. (7) vs the asymptote of Eq. (5)) x 2 (ln omega = 2 ln q).  At their parameters the two
slips partly compensate: Eq. (7) is within +-25 % of Eq. (5) for T = 100-300 K, n = 1e12 cm^-2.
E. Mariani and F. von Oppen, PRB 82, 195403 (2010), Eq. (26), keep all four processes; their rates are given up to
factors of order one (and with g2 ~ 1.5 eV instead of beta hbar v_F / 2a ~ 7 eV).
Units: hbar = k_B = e = 1 (energy, length of the caller; rho in units of hbar / e^2 = 4108.24 Ohm).
Unit converters for graphene (eV, Angstrom): graphene_castro_parameters().
"""
import numpy as np

TWO_PI = 2 * np.pi
HBAR_OVER_E2 = 4108.2362        # Ohm
__all__ = ["FlexuralTwoPhonon", "flexural_high_T_resistivity", "castro_rate", "one_phonon_dirac_resistivity",
           "graphene_castro_parameters", "HBAR_OVER_E2"]


def _bose(x):
    return 1.0 / np.expm1(np.clip(x, 1e-300, 700))


def _energy_factor(W, T):
    """Omega (1 + n(Omega)) = Omega / (1 - e^{-Omega/T}) (-> T at Omega -> 0), any sign of Omega."""
    x = np.asarray(W, float) / T
    small = np.abs(x) < 1e-8
    xs = np.where(small, 1.0, x)
    return T * np.where(small, 1.0 + 0.5 * x, xs / -np.expm1(-xs))


class FlexuralTwoPhonon:
    """Two-ZA resistivity and Herring drag of a chiral Dirac band (module text).
    kappa, density   bending rigidity and mass density (omega = sqrt(kappa/rho) q^2 without tension)
    v_F, k_F         Fermi velocity and wave vector (n = g_s k_F^2 / 4 pi)
    g, g2            scalar deformation potential (a number or g(Q), e.g. bare g0 / eps(Q)) and gauge coupling
    tension, v_L     built-in strain ubar and longitudinal sound velocity (omega^2 = alpha^2 q^4 + ubar v_L^2 q^2)
    q_c, q_max       infrared cutoff and largest phonon momentum (default: omega(q_max) = 40 T of the call)
    degeneracy       spin x valley flavours g_s (4)."""

    def __init__(self, kappa, density, v_F, k_F, g=0.0, g2=0.0, tension=0.0, v_L=0.0, q_c=0.0, q_max=None,
                 degeneracy=4):
        self.kappa, self.rho, self.v_F, self.k_F = float(kappa), float(density), float(v_F), float(k_F)
        self.alpha = np.sqrt(self.kappa / self.rho)
        self.g, self.g2 = g, float(g2)
        self.c2 = float(tension) * float(v_L) ** 2
        self.q_c, self.q_max, self.gs = float(q_c), q_max, float(degeneracy)

    @property
    def density_e(self):
        return self.gs * self.k_F ** 2 / (4 * np.pi)

    def omega(self, q):
        q = np.asarray(q, float)
        return np.sqrt(self.alpha ** 2 * q ** 4 + self.c2 * q ** 2)

    def velocity(self, q):
        """|d omega / d q| (along q)."""
        q = np.asarray(q, float)
        w = np.maximum(self.omega(q), 1e-300)
        return (2 * self.alpha ** 2 * q ** 3 + self.c2 * q) / w

    def _gs(self, Q):
        return self.g(Q) if callable(self.g) else np.full(np.shape(Q), float(self.g))

    def _qmax(self, T):
        if self.q_max is not None:
            return float(self.q_max)
        x = 40.0 * T                                  # omega(q) = x
        a2, c2 = self.alpha ** 2, self.c2
        return float(np.sqrt((-c2 + np.sqrt(c2 ** 2 + 4 * a2 * x ** 2)) / (2 * a2)))

    def _integrate(self, T, what, tau_p=None, n_q1=160, n_chi=256, n_t=48, types=("a", "b")):
        """sum_types (1/2) int d^2q1 d^2Q / (2 pi)^4 g_s 2 pi <|M|^2> Nfac Omega (1 + n) J(Q) X,
        X = Q^2/2 ('rho') or (tau1 omega1 v1 +- tau2 omega2 v2) . Q / 2 ('drag')."""
        T = float(T)
        kF = self.k_F
        qlo, qhi = max(self.q_c, 1e-6 * kF), self._qmax(T)
        x, wx = np.polynomial.legendre.leggauss(n_q1)
        u = 0.5 * (np.log(qhi) - np.log(qlo)) * (x + 1) + np.log(qlo)
        q1 = np.exp(u)
        w1 = 0.5 * (np.log(qhi) - np.log(qlo)) * wx * q1 ** 2         # q1 dq1 = q1^2 du
        chi = TWO_PI * np.arange(n_chi) / n_chi
        wchi = np.full(n_chi, TWO_PI / n_chi)
        xt, wt = np.polynomial.legendre.leggauss(n_t)
        t = 0.25 * np.pi * (xt + 1)
        wt = 0.25 * np.pi * wt
        Q = 2 * kF * np.sin(t)
        chir = np.cos(t) ** 2
        # J(Q) Q dQ = (k_F / 2 pi^2 v_F^2) 2 k_F dt;  overall rotation of the pair: 2 pi
        pref = 0.5 * TWO_PI * self.gs * TWO_PI / TWO_PI ** 4 * kF * 2 * kF / (2 * np.pi ** 2 * self.v_F ** 2)
        Q1, CH, QQ = np.meshgrid(q1, chi, Q, indexing="ij")
        W = (w1[:, None, None] * wchi[None, :, None] * wt[None, None, :])
        CHIR = np.broadcast_to(chir[None, None, :], Q1.shape)
        gs = self._gs(QQ)
        Qx, Qy = QQ * np.cos(CH), QQ * np.sin(CH)                  # q1 along x
        om1 = self.omega(Q1)
        N1 = _bose(om1 / T)
        total = 0.0
        for typ in types:
            if typ == "a":
                q2x, q2y = Q1 - Qx, -Qy                              # q2 = q1 - Q  (emitted)
            else:
                q2x, q2y = Qx - Q1, Qy                               # q2 = Q - q1  (absorbed)
            q2 = np.hypot(q2x, q2y)
            ok = (q2 >= Q1) & (q2 <= qhi)                             # q1 the softer phonon (x 2 below)
            q2s = np.where(ok, q2, 1.0)
            om2 = self.omega(q2s)
            N2 = _bose(om2 / T)
            if typ == "a":
                Om, Nf = om1 - om2, N1 * (N2 + 1)
            else:
                Om, Nf = om1 + om2, N1 * N2
            dot = Q1 * q2x
            M2 = (gs ** 2 * dot ** 2 * CHIR + 0.5 * self.g2 ** 2 * Q1 ** 2 * q2s ** 2) / (4 * self.rho ** 2 * om1 * om2)
            P = M2 * Nf * _energy_factor(Om, T)
            if what == "rho":
                X = 0.5 * QQ ** 2
            else:
                t1 = tau_p(Q1) if callable(tau_p) else float(tau_p)
                t2 = tau_p(q2s) if callable(tau_p) else float(tau_p)
                v1, v2 = self.velocity(Q1), self.velocity(q2s)
                A1 = t1 * om1 * v1 * Qx                              # (tau omega v) . Q, v1 along q1 = x
                A2 = t2 * om2 * v2 * (q2x * Qx + q2y * Qy) / q2s
                X = 0.5 * (A1 - A2 if typ == "a" else A1 + A2)
            total += 2.0 * float(np.sum(np.where(ok, W * P * X, 0.0)))
        return pref * total

    def resistivity(self, T, **kw):
        """Two-ZA resistivity (units hbar / e^2) at temperature T."""
        return self._integrate(T, "rho", **kw) / (float(T) * self.density_e ** 2)

    def gamma(self, T, **kw):
        """1 / mobility / T^2 = n rho / T^2 (units of 1/mu: e = 1), T-independent in the T^2 regime."""
        return self.density_e * self.resistivity(T, **kw) / float(T) ** 2

    def scattering_rate(self, T, **kw):
        """Transport rate 1/tau = rho e^2 N_F v_F^2 / 2 = rho g_s k_F v_F / (4 pi)."""
        return self.resistivity(T, **kw) * self.gs * self.k_F * self.v_F / (4 * np.pi)

    def castro_eq5_rate(self, T, n_u=48, n_q=160, n_psi=128):
        """The transport rate of Castro et al., PRL 105, 266601 (2010), Eq. (5), evaluated numerically (with the square
        (K^2 + q^2 - Q^2)^2 / 4 under the root, as the dimensions require):
            1/tau = 1/(32 pi^3 rho^2 v_F k_F) int_0^2kF dK D(K)^2 K^2 / sqrt(k_F^2 - K^2/4)
                    int dq q^3 n_q / omega_q int_|K-q|^{K+q} dQ Q^3 (n_Q + 1) / (omega_Q sqrt(K^2 q^2 - (K^2+q^2-Q^2)^2/4)),
        D(K)^2 = g(K)^2 (1 - K^2/4k_F^2) + g2^2.  It counts one process, absorption of q and emission of Q
        (quasi-elastic), with both phonons above the cut-off q_c.  The inner double integral is
        (1/2) int d^2q a(q) b(|K - q|), a = q^2 n/omega, b = Q^2 (n + 1)/omega, done with the smaller of the two
        momenta on a logarithmic grid (both orderings), as _integrate."""
        T = float(T)
        kF = self.k_F
        qlo, qhi = max(self.q_c, 1e-6 * kF), self._qmax(T)
        xu, wu = np.polynomial.legendre.leggauss(n_u)
        u = 0.25 * np.pi * (xu + 1)
        wu = 0.25 * np.pi * wu
        K = 2 * kF * np.sin(u)
        D2 = self._gs(K) ** 2 * np.cos(u) ** 2 + self.g2 ** 2
        x, wx = np.polynomial.legendre.leggauss(n_q)
        s = np.exp(0.5 * (np.log(qhi) - np.log(qlo)) * (x + 1) + np.log(qlo))
        ws = 0.5 * (np.log(qhi) - np.log(qlo)) * wx * s ** 2                 # s ds
        psi = TWO_PI * np.arange(n_psi) / n_psi
        S, PS, KK = np.meshgrid(s, psi, K, indexing="ij")
        R = np.sqrt(KK ** 2 + S ** 2 - 2 * KK * S * np.cos(PS))                # |K - s|
        ok = (R > S) & (R <= qhi)
        Rs = np.where(ok, R, 1.0)
        a = lambda q: q ** 2 * _bose(self.omega(q) / T) / self.omega(q)
        bq = lambda q: q ** 2 * (_bose(self.omega(q) / T) + 1) / self.omega(q)
        f = np.where(ok, a(S) * bq(Rs) + a(Rs) * bq(S), 0.0)                  # small one = q, then = Q
        inner = 0.5 * np.einsum("i,ijk->k", ws, f) * (TWO_PI / n_psi)
        return float(np.sum(2 * wu * D2 * K ** 2 * inner)) / (32 * np.pi ** 3 * self.rho ** 2 * self.v_F * kF)

    def drag_thermopower(self, T, tau_p, **kw):
        """Herring two-ZA drag thermopower (units k_B / e) with the flexural relaxation time tau_p (a number or
        tau_p(q)); weak coupling (tau_p not limited by the electrons)."""
        return self._integrate(T, "drag", tau_p=tau_p, **kw) / (self.density_e * float(T) ** 2)


def flexural_high_T_resistivity(T, D2, kappa, v_F, k_F, q_c, degeneracy=4):
    """Leading-logarithm asymptote of the two-ZA resistivity (module text), q_c << 2 k_F << q_T, no tension:
        rho = D^2 T^2 ln(2 k_F / q_c) / (2 g_s kappa^2 v_F^2 k_F^2),  D^2 = g^2 / 2 + g2^2."""
    return D2 * np.asarray(T, float) ** 2 * np.log(2 * k_F / q_c) / (2 * degeneracy * kappa ** 2 * v_F ** 2 * k_F ** 2)


def castro_rate(T, D2, kappa, v_F, k_F, omega_c):
    """Castro et al., PRL 105, 266601 (2010), Eq. (7) (no tension, T >> T*): 1/tau = D^2 T^2 ln(T / omega_c) /
    (64 pi kappa^2 v_F k_F) (hbar = k_B = 1); without the logarithm when omega_c = T / e.  As printed; the
    asymptote of their own Eq. (5) is D^2 T^2 ln(2 k_F / q_c) / (16 pi kappa^2 v_F k_F) (module text)."""
    T = np.asarray(T, float)
    return D2 * T ** 2 * np.log(T / omega_c) / (64 * np.pi * kappa ** 2 * v_F * k_F)


def one_phonon_dirac_resistivity(T, D, density, c, v_F, k_F, degeneracy=4, n_q=4000):
    """Normalization check of the quasi-elastic formulae with one LA phonon (A|g|^2 = D^2 q / 2 rho c), the same
    pair density J(Q) and chirality:  rho = (1/T n^2) int d^2q/(2 pi)^2 g_s 2 pi |g|^2 N Omega (1 + N) J(q) chi q^2/2
    (absorption only; emission is the reverse).  High T: pi D^2 T / (4 rho c^2 v_F^2) for g_s = 4 (E. H. Hwang and
    S. Das Sarma, PRB 77, 115449 (2008))."""
    xt, wt = np.polynomial.legendre.leggauss(n_q)
    t = 0.25 * np.pi * (xt + 1)
    wt = 0.25 * np.pi * wt
    q = 2 * k_F * np.sin(t)
    om = c * q
    N = _bose(om / T)
    g2 = D ** 2 * q / (2 * density * c)
    # d^2q J(q) = 2 pi q dq J = 2 pi (k_F / 2 pi^2 v_F^2) 2 k_F dt
    meas = TWO_PI * k_F * 2 * k_F / (2 * np.pi ** 2 * v_F ** 2) / TWO_PI ** 2
    form = np.sum(wt * meas * degeneracy * TWO_PI * g2 * N * om * (1 + N) * np.cos(t) ** 2 * 0.5 * q ** 2)
    n = degeneracy * k_F ** 2 / (4 * np.pi)
    return form / (T * n ** 2)


def graphene_castro_parameters():
    """Graphene parameters of Castro et al. (2010) in eV and Angstrom (hbar = k_B = 1):
    kappa = 1 eV, rho = 7.6e-7 kg/m^2, v_F = 1e6 m/s, g = 3 eV (screened), beta = 3, a = 1.42 A
    (g2 = beta hbar v_F / 2a), v_L = 2.1e4 m/s.  Also the conversions K -> eV and m^-2 -> A^-2."""
    hbar, e = 1.054571817e-34, 1.602176634e-19
    rho = 7.6e-7 * e / hbar ** 2 * 1e-40                          # kg/m^2 -> eV^-1 A^-4 (hbar = 1)
    vF = hbar * 1e6 / e * 1e10                                     # m/s -> eV A
    a, beta = 1.42, 3.0
    return dict(kappa=1.0, density=rho, v_F=vF, g=3.0, g2=beta * vF / (2 * a), v_L=hbar * 2.1e4 / e * 1e10,
                kelvin=8.617333262e-5, per_m2=1e-20, a=a, beta=beta)
