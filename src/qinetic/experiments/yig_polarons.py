"""
Magnon polarons of YIG with the matrix Wigner equation: the magnon-phonon hybridization kept as COHERENCES between the
magnon and the acoustic phonons, not only as mixed-band populations (the Boltzmann theory of B. Flebus et al., PRB 95,
144420 (2017), FSK below, experiments/magnon_polarons.py, tutorial 62).  Tutorial 74.

HAMILTONIAN (number basis, rad/s; fixed component basis psi = (magnon, u_x, u_y, u_z), M and B along z)
        H(k) = [[ omega_m(k),  G(k)^dag ],
                [ G(k),        Omega_ph(k) ]],
  omega_m = sqrt((D k^2 + gamma B)(D k^2 + gamma B + gamma mu0 Ms sin^2 t))            (FSK Eq. (9));
  Omega_ph = c_T k (1 - k^k^) + c_L k k^k^          (isotropic acoustic phonons in a Cartesian polarization basis);
  G(k) = (1/2) sqrt(S_0) Omega_ph^(-1/2) w(k),   w = (k_z, -i k_z, k_x - i k_y),   S_0 = (n B_perp)^2 gamma hbar^2 / (4 Ms rho).
The vector w is the Kittel magnetoelastic coupling of the transverse magnetization to the shear strains e_xz, e_yz
(C. Kittel, Phys. Rev. 110, 836 (1958); A. Rueckriegel, P. Kopietz, D. A. Bozhko, A. A. Serga and B. Hillebrands,
PRB 89, 184413 (2014), Eqs. (3.1)-(3.3)) in the rotating-wave (number-conserving) form, and Omega_ph^(-1/2) the phonon
zero-point amplitude sqrt(hbar / 2 rho omega_lambda) of each branch.  Projected on the polarizations theta^, phi^, k^
it gives exactly the couplings of FSK Eq. (19): |g_TA1| = (1/2) sqrt(S_T k) |cos 2t|, |g_TA2| = (1/2) sqrt(S_T k) |cos t|,
|g_LA| = (1/2) sqrt(S_L k) |sin 2t|, S_lambda = S_0 / c_lambda (FSK Eq. (33)); the eigenvalues are the three polaron
branches of magnon_polarons.YIGPolarons plus the dark TA phonon c_T k.  Chiral selectivity: for k along M the magnon
couples to one circular phonon only, u_x - i u_y (the co-rotating one for this sign of the precession; V. Williams and
B. Flebus, arXiv:2512.02222), and the dark partner stays uncoupled (test).  Because H is a function of the Cartesian
k in a k-independent basis, the velocity matrices V_a = d H / d k_a (analytic) are gauge invariant, and H(k +- q/2)
is exact at any q.

COLLISIONS (engines/wigner_hybrid.py): elastic disorder acting on one component at a time (magnetic disorder on the
magnon, X = L^3 |v_mag|^2 / hbar^2; elastic disorder on each phonon polarization, X / eta; FSK Eqs. (10), (16), (31)),
and optional baths: a magnon rate gamma_m (s^-1; e.g. the thermal magnon linewidth), the Gilbert rate 2 alpha omega
on the magnon component (transport_alpha=True; FSK keep alpha only in g_mu) and an acoustic damping omega / Q_ac on the
phonons.  Rate operator G(omega) = sum_l r_l(omega) P_l, r_l = 2 pi X_l rho_l(omega) + bath, with the projected
densities of states rho_l (magnon, TA1 = theta^, TA2 = phi^, LA = k^) of YIGPolarons.projected_dos.  Its diagonal in
the polaron basis is the golden-rule rate of FSK Eq. (31).

TRANSPORT (q -> 0; j = -sigma grad mu - zeta grad T, FSK Eq. (27); grad along x, perpendicular to M)
  Source -(1/2) {V_x, X}, X = diag(-df/de) (number chemical potential, the L^10 of FSK Eq. (30)) or
  diag((hbar Omega_n / T)(-df/de)) (temperature).  Spin current operator:
    'weyl' (default): j = (1/2) {P_m, V_x}, P_m the magnon projector (the Weyl-ordered magnon current, the convention of
           engines/wigner.py current(a) = (1/2){O, V});
    'band':           j_mn = (1/2)(W_m + W_n) V_mn, W_n = |<m|n>|^2.  Its diagonal W_n v_n is the band spin current of
           FSK Eq. (30), the band-diagonal part of the conserved ("proper") current d(r P_m)/dt of J. Shi, P. Zhang,
           D. Xiao and Q. Niu, PRL 96, 076604 (2006) (a polaron wave packet carries its magnon weight at its group
           velocity).  Its off-diagonal part, the analogue of the Simoncelli heat flux, is NOT a valid operator once
           hbar Gamma >~ Delta_mp (the band labels become arbitrary and the coherent 'band' response blows up,
           tutorial 74); use it with the populations only.
  The spin is not conserved (the magnetoelastic coupling moves angular momentum into the lattice), so the two
  operators differ already on the populations: for phonon-like polarons of long lifetime the Weyl current counts the
  magnon component at the magnon velocity, the band current at the polaron group velocity (tutorial 74: the sigma_xx
  anomaly at H_TA, 50 K, is +1.7 % vs +4.8 %; zeta_xx barely changes).  The proper current with its off-diagonal
  torque-dipole part is not implemented (Known limitations).
  The mode 'populations' with 'band' IS FSK's Boltzmann theory: sigma_N, zeta_N equal YIGPolarons.coefficients to
  rounding (test, tutorial 74).  The xx response is computed on the phi = 0 half plane of the (k, cos t) grid of
  YIGPolarons and averaged over the in-plane directions x and y (exact: H is covariant under rotations about z, the
  rotation acting on the phonon polarization and as a phase on the magnon; the mirror z -> -z maps cos t -> -cos t).
  Spin relaxation g_mu and lambda_n = sqrt(sigma_N / g_mu): FSK Eqs. (43)-(45), alpha only there (as tutorial 62).

FINITE q (thermal_kernel): a bath temperature profile T0 + dT e^{i q x}, relaxation to the local equilibrium (Weyl,
midpoint k), the Wigner pair k +- q/2 exactly; zeta(q) = J(q) / (-i q dT) -> zeta_N for q -> 0 (test).  The Boltzmann
counterpart (populations, linear drift at the midpoint) is zeta_B(q) = sum W v_x X Gamma / (Gamma + i q v_x) / (-i q).
Unlike the LSSE coefficient, the kernel needs a phi grid (q breaks the rotation about z).

Known limitations: out-scattering (Redfield) part of the disorder kernel only (exact for the odd current responses
of s-wave disorder, not for even drives); the extra bath rates are relaxation-time rates towards the local
equilibrium (a momentum-conserving four-magnon channel would dephase the coherences without relaxing the current;
not separated here); rotating-wave coupling (no Bogoliubov squeezing, |v_k|^2 < 1e-3 at the touching points);
parabolic magnon, isotropic phonons; linear response.
"""
from dataclasses import dataclass, field, replace
import math
from typing import Optional

import numpy as np
from scipy.constants import hbar as HBAR, k as K_B

from ..engines import wigner_hybrid as WH
from .magnon_polarons import YIGPolarons

__all__ = ["YIGHybrid", "hybridization_gap", "magnon_linewidth", "nonlocal_factors", "TOUCH_READOFF"]

TWO_PI2 = 2 * math.pi ** 2
D4 = 4


def _mdf(Om, T):
    """-df/de (1/J) of Bose occupations at frequencies Om (rad/s)."""
    x = HBAR * np.asarray(Om, float) / (K_B * T)
    x = np.maximum(x, 1e-12)
    return np.exp(-x) / (-np.expm1(-x)) ** 2 / (K_B * T)


@dataclass(frozen=True)
class YIGHybrid:
    """Magnon polarons of YIG in the matrix Wigner equation (module text).  `polarons` carries the FSK parameters,
    grids and densities of states (experiments/magnon_polarons.YIGPolarons, tutorial 62)."""
    polarons: YIGPolarons = field(default_factory=YIGPolarons)
    gamma_m: float = 0.0               # s^-1, extra magnon rate (bath), in every mode
    transport_alpha: bool = False      # Gilbert 2 alpha omega on the magnon component as a transport rate
    Q_ac: float = math.inf             # acoustic quality factor: phonon bath rate omega / Q_ac
    spin_current: str = "weyl"         # 'weyl' or 'band' (module text)

    # -------------------------------------------------------------- Hamiltonian and velocities
    def hamiltonian(self, kv, B, derivatives=False):
        """H (..., 4, 4) at Cartesian wave vectors kv (..., 3) (1/m), field B (T); with derivatives=True also
        [dH/dk_x, dH/dk_y, dH/dk_z] (m/s)."""
        p = self.polarons
        kv = np.asarray(kv, float)
        kx, ky, kz = kv[..., 0], kv[..., 1], kv[..., 2]
        k = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
        kh = kv / k[..., None]
        shape = k.shape
        a = p.gamma * p.mu0Ms if p.dipolar else 0.0
        s2 = 1.0 - (kz / k) ** 2
        x = p.D * k ** 2 + p.gamma * B
        y = x + a * s2
        wm = np.sqrt(x * y)
        eye = np.eye(3)
        Pl = kh[..., :, None] * kh[..., None, :]
        Pt = eye - Pl
        Oph = (p.c_T * k)[..., None, None] * Pt + (p.c_L * k)[..., None, None] * Pl
        al, be = (p.c_T * k) ** -0.5, (p.c_L * k) ** -0.5
        Oih = al[..., None, None] * Pt + be[..., None, None] * Pl
        w = np.stack([kz + 0j, -1j * kz, kx - 1j * ky], -1)
        c0 = 0.5 * math.sqrt(p._S(1.0)) if p.coupling else 0.0
        G = c0 * np.einsum("...ij,...j->...i", Oih, w)
        H = np.zeros(shape + (D4, D4), complex)
        H[..., 0, 0] = wm
        H[..., 1:, 0] = G
        H[..., 0, 1:] = np.conj(G)
        H[..., 1:, 1:] = Oph
        if not derivatives:
            return H
        dH = []
        dw = [np.array([0, 0, 1], complex), np.array([0, 0, -1j]), np.array([1, -1j, 0])]
        for c in range(3):
            ka = kh[..., c]
            dx = 2 * p.D * kv[..., c]
            ds2 = 2 * kz ** 2 * kv[..., c] / k ** 4 - (2 * kz / k ** 2 if c == 2 else 0.0)
            dy = dx + a * ds2
            dwm = (dx * y + x * dy) / (2 * wm)
            e_c = eye[c]
            dPl = ((e_c[:, None] * kh[..., None, :] + kh[..., :, None] * e_c[None, :])
                   - 2 * Pl * ka[..., None, None]) / k[..., None, None]
            dOph = (p.c_T * ka)[..., None, None] * Pt + (p.c_L * ka)[..., None, None] * Pl \
                + ((p.c_L - p.c_T) * k)[..., None, None] * dPl
            dal, dbe = -0.5 * al * ka / k, -0.5 * be * ka / k
            dOih = dal[..., None, None] * Pt + dbe[..., None, None] * Pl + (be - al)[..., None, None] * dPl
            dG = c0 * (np.einsum("...ij,...j->...i", dOih, w) + np.einsum("...ij,j->...i", Oih, dw[c]))
            M = np.zeros(shape + (D4, D4), complex)
            M[..., 0, 0] = dwm
            M[..., 1:, 0] = dG
            M[..., 0, 1:] = np.conj(dG)
            M[..., 1:, 1:] = dOph
            dH.append(M)
        return H, dH

    @staticmethod
    def projectors(kv):
        """Component projectors (..., 4, 4, 4): magnon, TA1 (theta^), TA2 (phi^), LA (k^)."""
        kv = np.asarray(kv, float)
        k = np.linalg.norm(kv, axis=-1)
        kp = np.hypot(kv[..., 0], kv[..., 1])
        safe = kp > 0
        cp = np.where(safe, kv[..., 0] / np.where(safe, kp, 1.0), 1.0)
        sp = np.where(safe, kv[..., 1] / np.where(safe, kp, 1.0), 0.0)
        ct, st = kv[..., 2] / k, kp / k
        th = np.stack([ct * cp, ct * sp, -st], -1)
        ph = np.stack([-sp, cp, 0.0 * cp], -1)
        kh = kv / k[..., None]
        P = np.zeros(k.shape + (4, D4, D4))
        P[..., 0, 0, 0] = 1.0
        for l, e in ((1, th), (2, ph), (3, kh)):
            P[..., l, 1:, 1:] = e[..., :, None] * e[..., None, :]
        return P

    # -------------------------------------------------------------- rates
    def _dos_grid(self, B, T):
        p = self.polarons
        k, wk, mu, wmu = p.grids(T)
        Om, vk, _, P = p.spectrum(k[:, None], mu[None, :], B)
        return (k, mu, wmu, Om, vk, P), (k, wk, mu, wmu)

    def component_rates(self, L, B, dgrid):
        """r_l(L) (..., 4 components, d) (1/s) at the eigenfrequencies L (..., d)."""
        p = self.polarons
        rho = p.projected_dos(L, B, dgrid)                             # (4, ..., d)
        X, Xp = p.X, p.X / p.eta
        r = 2 * math.pi * np.stack([X * rho[0], Xp * rho[1], Xp * rho[2], Xp * rho[3]], -2)
        bath_m = self.gamma_m + (2 * p.alpha * L if self.transport_alpha else 0.0)
        r[..., 0, :] += bath_m
        if math.isfinite(self.Q_ac):
            r[..., 1:, :] += (L / self.Q_ac)[..., None, :]
        return r

    # -------------------------------------------------------------- q = 0 transport
    def _points(self, T):
        p = self.polarons
        k, wk, mu, wmu = p.grids(T)
        K, MU = np.meshgrid(k, mu, indexing="ij")
        st = np.sqrt(1 - MU ** 2)
        kv = np.stack([K * st, 0.0 * K, K * MU], -1).reshape(-1, 3)
        meas = ((wk * k ** 2)[:, None] * wmu[None, :] / TWO_PI2).ravel()
        return kv, meas

    def _observable(self, Pm_t, Vt, kind=None):
        kind = kind or self.spin_current
        if kind == "weyl":
            return 0.5 * (Pm_t @ Vt + Vt @ Pm_t)
        if kind == "band":
            W = np.real(np.diagonal(Pm_t, axis1=-2, axis2=-1))
            return 0.5 * (W[..., :, None] + W[..., None, :]) * Vt
        raise ValueError(f"spin_current must be 'weyl' or 'band', not {kind!r}")

    def coefficients(self, B, T, modes=("full", "secular", "populations"), observables=("weyl", "band"),
                     workers=None, resolved=False):
        """dict {(mode, observable): {sigma_N, zeta_N}} (1/(J s m), 1/(K s m)) plus 'R' (g_mu, FSK Eq. (43)),
        'lambda' {(mode, obs): lambda_n (m)} and, with resolved=True, the k-resolved zeta_N integrand of each entry
        ('zeta_k': (k, cos t) arrays, for figures)."""
        p = self.polarons
        dgrid, _ = self._dos_grid(B, T)
        kv, meas = self._points(T)
        H, dH = self.hamiltonian(kv, B, derivatives=True)
        L, U = WH.eigh_sorted(H)
        L = np.maximum(L, 1e-30)
        r = self.component_rates(L, B, dgrid)
        G = WH.component_rates(U, self.projectors(kv), r)
        Ud = np.conj(np.swapaxes(U, -1, -2))
        Vt = [Ud @ dH[a] @ U for a in (0, 1)]
        Pm = np.zeros((D4, D4)); Pm[0, 0] = 1.0
        Pm_t = Ud @ Pm @ U
        mdf = _mdf(L, T)
        xs = {"sigma_N": mdf, "zeta_N": mdf * HBAR * L / T}
        names = [(q, a) for q in xs for a in (0, 1)]
        R = np.stack([WH.gradient_source(Vt[a], xs[q]) for q, a in names], 1)
        out = {}
        W = np.real(np.diagonal(Pm_t, axis1=-2, axis2=-1))
        out["R"] = float(np.sum(meas[:, None] * W * mdf * 2 * p.alpha * L))
        lam = {}
        zk = {}
        for mode in modes:
            N = WH.solve(L, L, G, G, R, 0.0, mode, workers=workers)
            for obs in observables:
                js = [self._observable(Pm_t, Vt[a], obs) for a in (0, 1)]
                vals = {}
                for i, (q, a) in enumerate(names):
                    tr = np.real(WH.trace_observable(js[a], N[:, i]))
                    vals.setdefault(q, 0.0)
                    vals[q] += -0.5 * float(np.sum(meas * tr))
                    if resolved and q == "zeta_N":
                        zk[(mode, obs)] = zk.get((mode, obs), 0.0) - 0.5 * meas * tr
                out[(mode, obs)] = vals
                lam[(mode, obs)] = math.sqrt(max(vals["sigma_N"], 0.0) / out["R"])
        out["lambda"] = lam
        if resolved:
            k, _, mu, _ = p.grids(T)
            out["zeta_k"] = {key: v.reshape(len(k), len(mu)) for key, v in zk.items()}
            out["grid"] = (k, mu)
        return out

    def zeta_many(self, jobs, workers=None, **kw):
        """[coefficients(B, T, **kw) for (B, T) in jobs] (or (model, B, T)) on parallel.pmap (numbers identical to the
        serial loop; inside a worker each solve is serial)."""
        from .. import parallel
        def one(j):
            m, B, T = (self, *j) if len(j) == 2 else j
            return m.coefficients(B, T, **kw)
        return parallel.pmap(one, list(jobs), workers=workers)

    # -------------------------------------------------------------- finite q
    def thermal_kernel(self, B, T, qs, n_phi=8, mode="full", k_window=None, workers=None):
        """zeta(q) (complex, 1/(K s m)) of the bath temperature profile T0 + dT e^{i q x}: Wigner (mode 'full' or
        'secular', 'weyl' spin current) and Boltzmann (populations, linear drift) for every q (1/m) in qs.
        Returns dict q, wigner, boltzmann.  k_window = (k_lo, k_hi) restricts the k grid (tests)."""
        p = self.polarons
        dgrid, (k, wk, mu, wmu) = self._dos_grid(B, T)
        if k_window is not None:
            sel = (k >= k_window[0]) & (k <= k_window[1])
            k, wk = k[sel], wk[sel]
        phi = (np.arange(n_phi) + 0.5) * 2 * math.pi / n_phi
        K, MU, PH = np.meshgrid(k, mu, phi, indexing="ij")
        st = np.sqrt(1 - MU ** 2)
        kv = np.stack([K * st * np.cos(PH), K * st * np.sin(PH), K * MU], -1).reshape(-1, 3)
        meas = (((wk * k ** 2)[:, None] * wmu[None, :] / TWO_PI2)[..., None] / n_phi
                * np.ones(n_phi)).ravel()
        H0, dH0 = self.hamiltonian(kv, B, derivatives=True)
        L0, U0 = WH.eigh_sorted(H0)
        U0d = np.conj(np.swapaxes(U0, -1, -2))
        xT = _mdf(L0, T) * HBAR * L0 / T
        Xloc = U0 @ (xT[..., :, None] * U0d)                            # d_T N0 at the midpoint (component basis)
        Pm = np.zeros((D4, D4)); Pm[0, 0] = 1.0
        jx = 0.5 * (Pm @ dH0[0] + dH0[0] @ Pm)
        # Boltzmann: band quantities at the midpoint
        r0 = self.component_rates(L0, B, dgrid)
        G0 = WH.component_rates(U0, self.projectors(kv), r0)
        Gam = np.real(np.diagonal(G0, axis1=-2, axis2=-1))
        vx = np.real(np.diagonal(U0d @ dH0[0] @ U0, axis1=-2, axis2=-1))
        Wn = np.abs(U0[..., 0, :]) ** 2
        res = {"q": np.asarray(qs, float), "wigner": [], "boltzmann": []}
        for q in qs:
            dq = np.array([0.5 * q, 0.0, 0.0])
            Lp, Up = WH.eigh_sorted(self.hamiltonian(kv + dq, B))
            Lm, Um = WH.eigh_sorted(self.hamiltonian(kv - dq, B))
            Gp = WH.component_rates(Up, self.projectors(kv + dq), self.component_rates(Lp, B, dgrid))
            Gm = WH.component_rates(Um, self.projectors(kv - dq), self.component_rates(Lm, B, dgrid))
            Xt = WH.mixed(Up, Xloc, Um)
            if mode == "full":
                Rt = 0.5 * (Gp @ Xt + Xt @ np.conj(np.swapaxes(Gm, -1, -2)))
            else:
                Rt = 0.5 * (np.diagonal(Gp, axis1=-2, axis2=-1)[..., :, None] * Xt
                            + Xt * np.conj(np.diagonal(Gm, axis1=-2, axis2=-1))[..., None, :])
            Nt = WH.solve(Lp, Lm, Gp, Gm, Rt[:, None], 0.0, mode, workers=workers)[:, 0]
            Ot = WH.mixed(Um, jx, Up)
            J = np.sum(meas * WH.trace_observable(Ot, Nt))
            Jb = np.sum(meas[:, None] * Wn * vx * xT * Gam / (Gam + 1j * q * vx))
            res["wigner"].append(complex(J / (-1j * q)))
            res["boltzmann"].append(complex(Jb / (-1j * q)))
        res["wigner"] = np.array(res["wigner"])
        res["boltzmann"] = np.array(res["boltzmann"])
        return res


# ====================================================================== helpers
def hybridization_gap(model: YIGHybrid, B, mu=0.0):
    """Anticrossing gap Delta_mp = 2 |g_TA(k*)| (rad/s) of the magnon and the TA phonon at cos t = mu and field B,
    k* the wave number of closest approach of omega_m(k) and c_T k (the crossing, or the touching point; FSK Eq. (33)).
    Returns (Delta_mp, k*): the scale to compare with the broadening hbar Gamma."""
    p = model.polarons
    k = np.linspace(0.05, 3.0, 20001) * p.k_T
    wm, _ = p.magnon(k, mu, B)
    i = int(np.argmin(np.abs(wm - p.c_T * k)))
    gT, _ = p.couplings(k[i], mu)
    return float(2 * gT), float(k[i])


def magnon_linewidth(T, k, B=2.6, channels=("phonon", "magnetoelastic", "four_magnon", "number")):
    """Literature magnon relaxation rate (1/s) at wave number k (1/m) and temperature T (K): the sum of the chosen
    channels of experiments/yig_magnons.YIGMagnons.literature() (tutorial 68: exchange-striction and magnetoelastic
    magnon-phonon scattering, normal four-magnon scattering, number relaxation), i.e. the broadening of a magnon at
    the crossing in the absence of the hybridization.  Returns (total, dict of channels)."""
    from .yig_magnons import YIGMagnons
    m = YIGMagnons.literature(B=B)
    r = m.rates(np.atleast_1d(float(k)), T)
    parts = {c: float(r[c][0]) for c in channels if c in r}
    return sum(parts.values()), parts


def nonlocal_factors(base, d_list, f_sigma, f_zeta, f_lambda=1.0, film_thickness=2.5e-6, pt=None, **kw):
    """Relative change of the thermal (2 omega) nonlocal spin Seebeck voltage at the touching field for the
    enhancement factors f_sigma, f_zeta (and f_lambda) of the magnon spin conductivity, the bulk spin Seebeck
    coefficient and the relaxation length, with the finite-volume model of nonlocal_pt.lateral_nonlocal (the
    finite-element analysis of Cornelissen et al., PRB 96, 104441 (2017)).  base: MagnonChannel; returns an array
    V(f) / V(1) - 1 over d_list."""
    from .nonlocal_pt import PtContact, lateral_nonlocal
    pt = pt if pt is not None else PtContact(width=100e-9, thickness=10e-9, g_s=3.4e11)
    ch1 = replace(base, sigma_m=base.sigma_m * f_sigma, L=base.L * f_zeta, lambda_m=base.lambda_m * f_lambda)
    out = []
    for d in d_list:
        v0 = lateral_nonlocal(pt, pt, base, d, film_thickness, mode="thermal", **kw)
        v1 = lateral_nonlocal(pt, pt, ch1, d, film_thickness, mode="thermal", **kw)
        out.append(v1.R / v0.R - 1)
    return np.array(out)


# Data read off the published figures (by eye, see tutorials/74_yig_magnon_polarons_wigner/experiment_readoff.csv).
TOUCH_READOFF = {
    "kikkawa2016_fig3d_TA_relative": {49.61: 0.055, 34.38: 0.09, 16.24: 0.13, 13.22: 0.2, 3.46: 0.9},
    "cornelissen2017_fig3a_300K_relative": {5e-6: -0.12, 6e-6: -0.09, 8e-6: -0.11},
    "cornelissen2017_fig3b_d2um_relative": {3.0: -0.025, 10.0: -0.012, 20.0: -0.009, 50.0: -0.04, 100.0: -0.08},
}
