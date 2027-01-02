"""
Second-order response to a uniform electric field with the Born collision integral: the dissipative field-corrected
collision integral J_E, the second-order equilibrium term J_E2[N0], the disorder-free intrinsic second-order current
and the semiclassical Berry-curvature-dipole reference.  Built on engines.extrinsic_nonlinear (BornCollisions,
ExtrinsicNonlinear, Bands), which it does not change.

FIELD-CORRECTED COLLISION INTEGRAL (R. B. Atencia, D. Xiao and D. Culcer, PRB 108, L201115 (2023), Eqs. (2), (3))
-----------------------------------------------------------------------------------------------------------------
With a uniform force F (potential Phi = -F.r) the fluctuating part g of the density matrix obeys
dg/dt = -i [K + Phi, g] - i [W, X]; order by order in Phi (pair representation (k, k'), [Phi, g] = -i F.(d_k + d_k') g):
    g0 = -i I[W, X],        g1 = -I(F.d g0),        g2 = -I(F.d g1),        J_E^(n)[X] = -i < [W, g_n] >,
with the propagator I(x) = int_0^inf dt e^{-i x t} = pi delta(x) - i P(1/x) (x = L_n(k) - L_m(k')).  Products of two
propagators of the same pair, I(x) d_x I(x), are boundary values from one side (retarded) and are well defined; a
mixture of the two sides, e.g. a delta-only outer factor (pi delta = (I + I*)/2) times a retarded inner one, contains
the pinched product I* d I ~ 1/sigma^2 (sigma: width of the energy delta) and has the wrong behaviour under time
reversal.  The time-reversal (antiunitary) map of the kinetic equation replaces I by I* (advanced).  The kinetic
equation (i[K,.] - z J) rho = S keeps its form with z -> -z when J is invariant and J_E changes sign under this map
(J_E carries one more field vertex), and J_E2 is again invariant.  Hence the dissipative parts
    J_0  = Re-part (pi delta, as in engines.extrinsic_nonlinear),
    J_E  = (J_E^R - J_E^A) / 2,           J_E2 = (J_E2^R + J_E2^A) / 2,
where R / A use I / I* in every propagator.  The remaining parts, (J_E^R + J_E^A)/2 and (J_E2^R - J_E2^A)/2, are the
field corrections of the real (principal-value) self-energy, a band renormalization, left out together with the
principal part of J_0 (N. A. Sinitsyn et al., PRB 75, 045315 (2007); D. Culcer, A. Sekine and A. H. MacDonald, PRB 96,
035106 (2017)).  On the equilibrium the inner energy-conserving part vanishes (f(L) = f(L') on shell), the inner
propagator is the static response, and J_E[N0] = (J_E^R - J_E^A)/2 reduces (for sigma -> 0; with the Gaussian delta
f(L) - f(L') is O(sigma f')) to BornCollisions.field_correction_equilibrium (delta outer, static inner): the anomalous
distribution of the side-jump theory, which run_electric2 keeps for J_E[N0].  On a non-equilibrium X (the first-order density matrix rho1) both orderings, delta(outer) x
P(inner) and P(outer) x delta(inner), enter, and the delta x delta product drops out.
Consequence (tests, tutorial 47): with the dissipative J_E the second-order currents of a single tilted massive Dirac
cone obey the M_x T selection rule exactly: the components with an even number of y indices (chi_xxx, chi_xyy,
chi_yxy) contain only even powers of tau, those with an odd number (chi_yxx, chi_xxy, chi_yyy) only odd powers.
The odd components (tau^1) are the nonlinear Hall effect of one cone (Berry curvature dipole, side jump, skew
scattering: Z. Z. Du et al., Nat. Commun. 10, 3047 (2019)); they cancel between the two PT partners
(H(kx, ky) and H(kx, -ky)) of Atencia et al., which leaves only even powers of tau.

INTRINSIC SECOND ORDER (disorder free): S1 = (i Delta)^-1 (-F.D N0)_od, S2 = (i Delta)^-1 (-F.D S1)_od, current of
S2 (Atencia et al., Eq. (5), first term, and Eq. (6)); a Fermi-sea quantity of the states between the Fermi surface and
the band top, computed on a large annulus (intrinsic_second_order).

CONSTANT RELAXATION TIME (set_collisions): the closed forms of the literature solve the population equation in the
relaxation-time approximation with a constant tau (Du et al. 2019; C. Xiao, Z. Z. Du and Q. Niu, PRB 100, 165422
(2019)) or with the per-state rates of the untilted cone (Atencia et al. 2023), and keep the Born rates for side jump
and skew scattering.  set_collisions(tau) replaces the population block J_DD of J_0 by -1/tau (a number or one value
per state), keeps the Born blocks J_OD, J_DO, J_OO and the field corrections, and set_collisions(tau, blocks=...) drops
blocks for term-by-term comparisons.  The relaxation-time block has no null modes, so no bordered solve is needed.
(Freezing the untilted Born J_DD on the tilted bands is not a consistent alternative: its null modes are functions of
eps_0 = |eps - t k_x|, not of the energy, and the tilted drift source has an O(t) projection on them.)  The tau^0
coefficients depend on this choice at O(tilt) (tutorial 47, check_efield_constant_tau.py); the exact-Born value
(set_collisions(None), the default) is the prediction of the kinetic equation.

Units: hbar = 1, force F = q E, particle current j_c = sum_ab X[c, a, b] F_a F_b (X symmetric in a, b), per unit area.
"""
import numpy as np

from . import extrinsic_nonlinear as EX
from .. import parallel

DIRS = EX.DIRS
__all__ = ["DissipativeBorn", "ElectricNonlinear", "intrinsic_second_order", "bcd_second_order",
           "mirror_split", "DIRS"]


class DissipativeBorn(EX.BornCollisions):
    """BornCollisions with the retarded / advanced field corrections and their dissipative combinations (module
    text).  Same constructor."""

    _adv = False

    def _I(self, x, principal=None):
        I = super()._I(x, principal)
        return np.conj(I) if (self._adv and np.iscomplexobj(I)) else I

    def field_correction_ra(self, Xper, F, dXper=None, advanced=False):
        """J_E^R[X] (advanced=False) or J_E^A[X]: field_correction with the full propagator (delta and principal
        part) in both factors, I or I*."""
        self._adv = bool(advanced)
        try:
            return EX.BornCollisions.field_correction(self, Xper, F, dXper, outer_principal=True)
        finally:
            self._adv = False

    def field_correction_dissipative(self, Xper, F, dXper=None):
        """J_E[X] = (J_E^R - J_E^A) / 2 (module text); X (P, d, d) periodic orbital basis, F . D_k X optional."""
        if dXper is None:
            dXper = self.b.covariant_dk(Xper, F)
        R = self.field_correction_ra(Xper, F, dXper, False)
        A = self.field_correction_ra(Xper, F, dXper, True)
        return 0.5 * (R - A)

    def field_correction2_equilibrium(self, T, F, fermi_surface=None):
        """J_E2[N0] = (J_E2^R + J_E2^A) / 2, second order in the force F (module text): g0 the exact static response
        of the equilibrium (BornCollisions._g0_static, intraband only with fermi_surface=True) at the momenta shifted
        by s h F (s = -2, 0, 2), g1 = -I(F.d g0) at s = -1, 1, J_E2 = i <[W, I(F.d g1)]>; central differences
        with step h of the common shift.  Periodic orbital basis, (P, d, d).  Unit metric only."""
        b = self.b
        if not b.herm:
            raise NotImplementedError("field_correction2_equilibrium: electrons (unit metric) only")
        if fermi_surface is None:
            fermi_surface = self.form == "redfield"
        F = np.asarray(F, float)
        k = b.k
        h = self.h / max(1.0, float(np.linalg.norm(F)))
        ph = b.phase(k)
        m = b.meas
        eig = {s: self._eig_pi(k + s * h * F) for s in (-2, -1, 0, 1, 2)}
        scale = max(1.0, max(float(np.max(np.abs(eig[s][0]))) for s in eig))
        out = 0.0
        for i, ch in enumerate(self.channels):
            Wsh = lambda s: self._W(i, k + s * h * F, k + s * h * F)
            g0 = {s: self._g0_static(eig[s], Wsh(s), T, fermi_surface, None, scale) for s in (-2, 0, 2)}
            W0 = Wsh(0)
            for adv in (False, True):
                self._adv = adv
                try:
                    sg = -1.0 if adv else 1.0                   # static response: g0^A = -g0^R
                    g1 = {s: -self._Y(eig[s], eig[s], sg * (g0[s + 1] - g0[s - 1]) / (2 * h), principal=True)
                          for s in (-1, 1)}
                    Gam = self._Y(eig[0], eig[0], -1j * (g1[1] - g1[-1]) / (2 * h), principal=True)
                finally:
                    self._adv = False
                out = out - 0.5 * ch.nV2 * (EX._pair_loop(m, W0, Gam) - EX._pair_loop(m, Gam, W0))
        return ph[:, :, None] * out * np.conj(ph)[:, None, :]


class ElectricNonlinear(EX.ExtrinsicNonlinear):
    """ExtrinsicNonlinear with the dissipative field corrections (module text).  Same constructor.
    set_collisions(tau, blocks) selects the population model of J_0 (exact Born or a relaxation time, module text
    CONSTANT RELAXATION TIME) and the population / coherence blocks kept (for term-by-term comparisons)."""

    BLOCKS = ("OD", "DO", "OO")

    def __init__(self, bands, channels, sigma, **kw):
        super().__init__(bands, channels, sigma, **kw)
        self.coll.__class__ = DissipativeBorn
        self._tau_pop = None
        self._blocks = set(self.BLOCKS)
        self._radius0 = self.radius

    # ---- collision-operator model (module text, CONSTANT RELAXATION TIME)
    def set_collisions(self, tau=None, blocks=BLOCKS):
        """tau: None (exact Born population block, default) or the relaxation time of the populations, a number or
        an array (P, d) (per state): J_DD = -diag(1/tau), the relaxation-time Boltzmann operator of the semiclassical
        theories (no in-scattering, no conserved numbers); the coherence blocks keep the Born form.  blocks: the
        population <-> coherence blocks of J_0 kept, subset of ('OD', 'DO', 'OO') ('OD': populations -> coherences,
        the side-jump velocity; 'DO': coherences -> populations, the Born skew scattering and the intrinsic coherence
        fed back; 'OO': coherence damping).  Applies to the variants 'full', 'coherent', 'nofeed' of run_electric2
        and to second_order_parts (tau only).  The Cauchy radius is reset for the new operator."""
        b = self.b
        if tau is None:
            self._tau_pop = None
        else:
            t = np.broadcast_to(np.asarray(tau, float), (b.P, b.d)).astype(float)
            if np.any(t <= 0) or not np.all(np.isfinite(t)):
                raise ValueError("set_collisions: tau must be positive and finite")
            self._tau_pop = t.reshape(-1)
        blocks = set(blocks)
        if not blocks <= set(self.BLOCKS):
            raise ValueError(f"set_collisions: blocks must be a subset of {self.BLOCKS}")
        self._blocks = blocks
        self.radius = self._radius0
        if self._tau_pop is not None or blocks != set(self.BLOCKS):
            gap = np.min(np.abs(self.Delta[self.isO])) if np.any(self.isO) else 1.0
            J = self._model_J("full")
            self.radius = min(self._radius0, 0.25 * gap / max(float(np.max(np.sum(np.abs(J), axis=1))), 1e-300))
        return self

    def _model_J(self, variant):
        J = self.J0.copy()
        Dp, Op = np.flatnonzero(self.isD), np.flatnonzero(~self.isD)
        drop = set(self.BLOCKS) - self._blocks
        if variant == "nofeed":
            drop.add("DO")
        for name, (r, c) in {"OD": (Op, Dp), "DO": (Dp, Op), "OO": (Op, Op)}.items():
            if name in drop:
                J[np.ix_(r, c)] = 0.0
        if self._tau_pop is not None:
            J[np.ix_(Dp, Dp)] = 0.0
            J[Dp, Dp] = -1.0 / self._tau_pop
        return J

    def _custom(self, variant):
        return variant in ("full", "coherent", "nofeed") and (
            self._tau_pop is not None or self._blocks != set(self.BLOCKS))

    def operator(self, z, variant="full"):
        if self._custom(variant):
            A = np.diag(self.Delta) - z * self._model_J(variant)
            if self.J04 is not None and variant in ("full", "coherent") and self._tau_pop is None:
                A -= z ** 2 * self.J04              # fourth-order (a + b) skew (extrinsic_nonlinear module text)
            return A
        return super().operator(z, variant)

    def _factor(self, z, variant, U=None):
        if self._custom(variant) and self._tau_pop is not None:
            U = np.zeros((self.n, 0))                  # relaxation time: no conserved numbers
        return super()._factor(z, variant, U)

    def run_electric2(self, T, variants=("full",), observable="number", sea=False, energy_modes=None, je1=True,
                      je="dissipative", je2=False, je_on="all", workers=None):
        """Laurent coefficients (powers of the disorder, m = -2, -1, 0) of the first- and second-order currents in a
        uniform force F, as ExtrinsicNonlinear.run_electric:
            (i[K,.] - z J) rho1 = -F.D_k N0 + z J_E[N0],
            (i[K,.] - z J) rho2 = -F.D_k rho1 + z J_E[rho1] + z J_E2[N0].
        J: the variant's collision operator ('rta', 'boltzmann', 'coherent', 'full', 'nofeed'; 'full' = 'coherent').
        je1: J_E[N0] at first order (field_correction_equilibrium); je: J_E[rho1] at second order, 'dissipative'
        ((R - A)/2, module text), 'delta' (BornCollisions.field_correction: delta outer, full inner; for
        comparison) or None; je_on: 'all', 'diag' or 'offdiag' (the part of rho1, eigenbasis, J_E acts on);
        je2: add J_E2[N0] (dissipative, Fermi-surface static response).  sea=False removes the interband part of the
        first-order drift (the intrinsic Fermi-sea coherence, truncated on an annulus; intrinsic_second_order gives
        its second-order current).  Returns {variant: dict(first={m: (2, 2)}, second={m: (2, 2, 2)})}."""
        b = self.b
        P, d = b.P, b.d
        jt = b.current_vertices(observable)
        N0 = b.N0_at(b.k, T)
        keys = list(DIRS)
        eye = np.eye(d)[None]
        src = {}
        for key in keys:
            F = DIRS[key]
            s0 = b.to_qp(-b.covariant_dk(N0, F, b.dN0(T, F)))
            if not sea:
                s0 = s0 * eye
            sE = b.to_qp(self.coll.field_correction_equilibrium(T, F, **self._fs_kw(sea))) if je1 else np.zeros_like(s0)
            s2 = b.to_qp(self.coll.field_correction2_equilibrium(T, F, **self._fs_kw(sea))) if je2 else None
            src[key] = (s0.reshape(-1), sE.reshape(-1), s2)
        UE = self.U if energy_modes == 0 else self.energy_modes(energy_modes)
        zs = self._zs()
        M = len(zs)

        def jE(r1, F):
            if je is None:
                return None
            x = r1
            if je_on == "diag":
                x = r1 * eye
            elif je_on == "offdiag":
                x = r1 * (1 - eye)
            xp = b.from_qp(x)
            dx = b.covariant_dk(xp, F)
            if je == "dissipative":
                return b.to_qp(self.coll.field_correction_dissipative(xp, F, dx))
            return b.to_qp(self.coll.field_correction(xp, F, dx))

        out = {}
        for v in variants:
            def one_z(z):
                fac = self._factor(z, v, UE)
                rows = []
                for key in keys:
                    F = DIRS[key]
                    s0, sE, s2 = src[key]
                    r1 = self._solve(fac, (s0 + z * sE).reshape(P, d, d))
                    rhs2 = b.to_qp(-b.covariant_dk(b.from_qp(r1), F))
                    e = jE(r1, F)
                    if e is not None:
                        rhs2 = rhs2 + z * e
                    if s2 is not None:
                        rhs2 = rhs2 + z * s2
                    r2 = self._solve(fac, rhs2)
                    rows.append((b.current(jt, r1), b.current(jt, r2)))
                return rows

            acc1 = {mm: np.zeros((3, 2), complex) for mm in (-2, -1, 0)}
            acc2 = {mm: np.zeros((3, 2), complex) for mm in (-2, -1, 0)}
            for z, rows in zip(zs, parallel.pmap(one_z, list(zs), workers=self._z_workers(workers))):
                w = {mm: z ** (-mm) / M for mm in (-2, -1, 0)}
                for ik, (c1, c2) in enumerate(rows):
                    for mm in (-2, -1, 0):
                        acc1[mm][ik] += c1 * w[mm]
                        acc2[mm][ik] += c2 * w[mm]
            first = {mm: np.real(acc1[mm][:2].T) for mm in (-2, -1, 0)}
            second = {}
            for mm in (-2, -1, 0):
                cx, cy, cs = (np.real(acc2[mm][i]) for i in range(3))
                cxy = 0.5 * (cs - cx - cy)
                second[mm] = np.array([[[cx[c], cxy[c]], [cxy[c], cy[c]]] for c in (0, 1)])
            out[v] = dict(first=first, second=second)
        return out


    def second_order_parts(self, T, observable="number", energy_modes=None):
        """The tau^0 second-order pieces of R. B. Atencia, D. Xiao and D. Culcer, PRB 108, L201115 (2023), from the
        operators of this theory at the physical disorder (z = 1; each piece has a definite power of the disorder):
        J = J_0 (Born), G = (i Delta)^-1 on the coherences, J_DD^-1 the bordered inverse on the populations,
        n_D = -J_DD^-1 (-F.D N0)_D (Drude, tau^1), n_sj = -J_DD^-1 J_E[N0]_D (anomalous distribution, tau^0):
            'bcd'    G (-F.D n_sj)_O                              (extrinsic Berry curvature dipole, their Eq. (7)),
            'sj_od'  G J_OD n2, n2 = -J_DD^-1 (-F.D n_sj)_D        (side jump, Eqs. (8), (9)),
            'sj_je'  -J_DD^-1 J_E[n_sj]_D                         (side jump from J_E, 'identical to Eq. (9)'),
            'sk'     -J_DD^-1 J_DO (bcd + sj_od)                  (skew scattering, Eq. (10), Fermi-surface S2),
        and tau^0 pieces not in their list:
            'je_drude'   G J_E[n_D]_O       (J_E acting on the Drude distribution, its interband part),
            'sjv_drift'  G (-F.D S_sj)_O, S_sj = G J_OD n_D        (drift of the first-order side-jump coherence),
            'je_sjv'     -J_DD^-1 J_E[S_sj]_D                     (J_E acting on that coherence),
            'sk_rest'    -J_DD^-1 J_DO (je_drude + sjv_drift)      (their feed-back into the populations),
            'oo'         G J_OO G (-F.D n_D)_O                     (coherence damping of the Drude BCD coherence).
        J_DD^-1 is bordered with number conservation on every energy shell (energy_modes(); energy_modes=0: the
        number of each connected set only), the constraint rows weighted by the k-measure (_weighted): the s-wave tilt
        part of the anomalous distribution is a zero mode of the elastic J_0 that only this fixes; with it n_sj
        reproduces the closed-form conserving moment (tests).
        Returns {piece: X (2, 2, 2)} (j_c = sum X F_a F_b, particle current of `observable`)."""
        import scipy.linalg as sla
        b = self.b
        P, d = b.P, b.d
        jt = b.current_vertices(observable)
        Dp, Op = np.flatnonzero(self.isD), np.flatnonzero(self.isO)
        J = self.J0
        JDD, JDO, JOD = J[np.ix_(Dp, Dp)], J[np.ix_(Dp, Op)], J[np.ix_(Op, Dp)]
        G = 1.0 / self.Delta[Op]
        if self._tau_pop is not None:                  # relaxation-time populations (set_collisions)
            JDD = np.diag(-1.0 / self._tau_pop).astype(complex)
            tp = self._tau_pop
            jinv = lambda x: -tp * x
        else:
            UE = self.U if energy_modes == 0 else self.energy_modes(energy_modes)
            UD = UE[Dp]
            UD = UD[:, np.abs(UD).sum(axis=0) > 0]
            WD = self._weighted(UE)[Dp][:, np.abs(UE[Dp]).sum(axis=0) > 0]
            nc = UD.shape[1]
            Bm = np.zeros((len(Dp) + nc, len(Dp) + nc), complex)
            Bm[:len(Dp), :len(Dp)] = JDD
            Bm[:len(Dp), len(Dp):] = UD
            Bm[len(Dp):, :len(Dp)] = WD.T
            lu = sla.lu_factor(Bm)
            jinv = lambda x: sla.lu_solve(lu, np.concatenate([x, np.zeros(nc)]))[:len(Dp)]

        def full(pos, vals):
            X = np.zeros(self.n, complex)
            X[pos] = vals
            return X.reshape(P, d, d)

        drift = lambda Xt, F: b.to_qp(-b.covariant_dk(b.from_qp(Xt), F)).reshape(-1)
        JE = lambda Xt, F: b.to_qp(self.coll.field_correction_dissipative(b.from_qp(Xt), F)).reshape(-1)
        N0 = b.N0_at(b.k, T)
        names = ("bcd", "sj_od", "sj_je", "sk", "je_drude", "sjv_drift", "je_sjv", "sk_rest", "oo")
        JOO = J[np.ix_(Op, Op)]
        cur = {p: {} for p in names}
        for key, F in DIRS.items():
            s0 = b.to_qp(-b.covariant_dk(N0, F, b.dN0(T, F))).reshape(-1)
            sE = b.to_qp(self.coll.field_correction_equilibrium(T, F)).reshape(-1)
            nD, nsj = -jinv(s0[Dp]), -jinv(sE[Dp])
            dsj = drift(full(Dp, nsj), F)
            S_bcd = G * dsj[Op]
            S_sjod = G * (JOD @ (-jinv(dsj[Dp])))
            S_sj = G * (JOD @ nD)
            S_jd = G * JE(full(Dp, nD), F)[Op]
            S_sd = G * drift(full(Op, S_sj), F)[Op]
            pieces = dict(bcd=(Op, S_bcd), sj_od=(Op, S_sjod),
                          sj_je=(Dp, -jinv(JE(full(Dp, nsj), F)[Dp])),
                          sk=(Dp, -jinv(JDO @ (S_bcd + S_sjod))),
                          je_drude=(Op, S_jd), sjv_drift=(Op, S_sd),
                          je_sjv=(Dp, -jinv(JE(full(Op, S_sj), F)[Dp])),
                          sk_rest=(Dp, -jinv(JDO @ (S_jd + S_sd))),
                          oo=(Op, G * (JOO @ (G * drift(full(Dp, nD), F)[Op]))))
            for p, (pos, vals) in pieces.items():
                cur[p][key] = np.real(b.current(jt, full(pos, vals)))
        out = {}
        for p in names:
            cx, cy, cs = cur[p]["x"], cur[p]["y"], cur[p]["s"]
            cxy = 0.5 * (cs - cx - cy)
            out[p] = np.array([[[cx[c], cxy[c]], [cxy[c], cy[c]]] for c in (0, 1)])
        return out


def intrinsic_second_order(bands, T, observable="number"):
    """Disorder-free second-order current (module text): X[c, a, b] with j_c = sum X F_a F_b from
    S2 = (i Delta)^-1 (-F.D S1)_od, S1 = (i Delta)^-1 (-F.D N0)_od (degenerate pairs dropped).  bands: Bands with
    a derivative (Bands.deriv, e.g. PolarDerivative on a large annulus around and outside the Fermi surface)."""
    b = bands
    d = b.d
    jt = b.current_vertices(observable)
    N0 = b.N0_at(b.k, T)
    dL = b.L[:, :, None] - b.L[:, None, :]
    od = np.abs(dL) > 1e-9 * max(1.0, float(np.max(np.abs(b.L))))
    G = np.where(od, 1.0 / np.where(od, 1j * dL, 1.0), 0.0)
    cur = {}
    for key in DIRS:
        F = DIRS[key]
        S1 = G * b.to_qp(-b.covariant_dk(N0, F, b.dN0(T, F)))
        S2 = G * b.to_qp(-b.covariant_dk(b.from_qp(S1), F))
        cur[key] = np.real(b.current(jt, S2))
    cx, cy, cs = cur["x"], cur["y"], cur["s"]
    cxy = 0.5 * (cs - cx - cy)
    return np.array([[[cx[c], cxy[c]], [cxy[c], cy[c]]] for c in (0, 1)])


def bcd_second_order(bands, T, tau, band=1):
    """Semiclassical Berry-curvature-dipole current of one band (I. Sodemann and L. Fu, PRL 115, 216806 (2015)):
    r' = v - F x Omega z, f1 = -tau F.d_k f0, so j = -sum_k f1 Omega (F_y, -F_x) and X[y, x, x] = -D,
    X[x, x, y] = X[x, y, x] = D / 2, D = sum_k tau d_x f0 Omega (likewise for the y dipole).  Berry curvature
    Omega_n = -2 Im sum_m <n|d_x H|m><m|d_y H|n> / (L_n - L_m)^2 (D. Xiao, M.-C. Chang and Q. Niu, RMP 82, 1959
    (2010)); tau: number or array (P,) for the band.  Returns X (2, 2, 2)."""
    b = bands
    L, Tm = b.L, b.T
    Ti = np.conj(np.swapaxes(Tm, -1, -2))
    vx, vy = (Ti @ b.V[a] @ Tm for a in (0, 1))
    n = band
    dL = L[:, n, None] - L
    den = np.where(np.abs(dL) > 1e-12, dL, np.inf) ** 2
    Om = -2 * np.imag(np.sum(vx[:, n, :] * vy[:, :, n] / den, axis=1))
    f1 = b.stats.occ(L[:, n] + 1e-5, T) - b.stats.occ(L[:, n] - 1e-5, T)
    fp = f1 / 2e-5                                                 # f0'(L)
    dfx, dfy = fp * np.real(vx[:, n, n]), fp * np.real(vy[:, n, n])
    tau = np.broadcast_to(np.asarray(tau, float), (b.P,))
    Dx = float(np.sum(b.meas * tau * dfx * Om))
    Dy = float(np.sum(b.meas * tau * dfy * Om))
    X = np.zeros((2, 2, 2))
    # j_x = -sum f1 Om F_y, j_y = sum f1 Om F_x with f1 = -tau (F_x d_x f0 + F_y d_y f0)
    X[1, 0, 0] = -Dx
    X[1, 0, 1] = X[1, 1, 0] = -0.5 * Dy
    X[0, 1, 1] = Dy
    X[0, 0, 1] = X[0, 1, 0] = 0.5 * Dx
    return X


def mirror_split(X):
    """(even, odd) parts of X (2, 2, 2) by the number of y indices: even = (xxx, xyy, yxy), odd = (yxx, xxy, yyy)
    (symmetric pairs included)."""
    ny = np.add.outer(np.add.outer(np.arange(2), np.arange(2)), np.arange(2))
    return np.where(ny % 2 == 0, X, 0.0), np.where(ny % 2 == 1, X, 0.0)
