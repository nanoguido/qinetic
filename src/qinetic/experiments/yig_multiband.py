"""
Magnon transport of YIG on the full 20-band LSWT spectrum (models.yig_garnet): every branch, its spin (chirality),
its group velocity and its thermal population, with the momentum-relaxing rates of experiments.yig_magnons applied
per branch, and the four-magnon exchange scattering (normal, umklapp, interbranch) on the true band structure.

Brillouin-zone quadrature.  The first zone of the bcc lattice (a rhombic dodecahedron) cut into 12 pyramids with apex
Gamma and a rhombic face as base (models.yig_garnet.bz_faces): k = s F(u, v), F a point of the face, Gauss-Legendre
in (u, v) on the face and in the radial variable s: in ln s on [k_lo / |F|, f_c], linearly on [f_c, 1].  The
integrand is smooth inside each pyramid, so the zone volume is exact (no kinks of the zone boundary inside a cell).  k_lo = 1e-3 sqrt(Bz / D_ref) (below the gap wave vector: the subthermal magnons of a boundary-limited
film carry a logarithm that needs the log grid).  Weights w = d^3k / (2 pi)^3 per volume; the sum of the weights is the
zone volume / (2 pi)^3 = 1 / V_cell up to the missing ball k < k_lo.

Transport (Boltzmann, relaxation time per state and band; T in K, SI units).  For band b with S^z = s_b (-1 alpha,
+1 beta) and occupation n(E_b - mu_b), a magnon spin accumulation mu_s shifts mu_b = -s_b mu_s (it favours the magnons
that lower S^z, the alpha ones, and disfavours the beta ones).  The spin current in units of hbar (positive for alpha
magnons moving along +x), j_s = sum_b (-s_b) v n_b, is then
    j_s = -sigma_s grad mu_s - zeta_s grad T,
    sigma_s = sum_b sigma_b             (s_b^2 = 1: both chiralities ADD to the spin conductivity),
    zeta_s  = sum_b (-s_b) zeta_b       (the beta branches SUBTRACT from the spin Seebeck coefficient),
    sigma_b = sum_k w (|v|^2 / 3) tau (-dn/dE),   zeta_b = sum_k w (|v|^2 / 3) tau (-dn/dE) E / T,
    chi = sum_b sum_k w (-dn/dE),   R = sum_b sum_k w (-dn/dE) Gamma_nc   (spin relaxation, s_b^2 = 1),
and sigma_m = 2 e^2 sigma_s, L = 2 e T zeta_s, lambda_m = sqrt(sigma_s / R) as in nonlocal_pt.BulkMagnonCoefficients
(the conventions of L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB 94,
014412 (2016)).  The one-band reading (every magnon an alpha magnon) is sigma_alpha, zeta_alpha (alpha bands only) or
the acoustic branch alone.
Rates per state (1/s), the channels of yig_magnons applied to every branch:
    boundary |v| / L_b (Casimir), Gilbert 2 alpha E / hbar (number and spin relaxing; also in tau),
    disorder 2 pi X rho(E) = X hbar k_E / (2 pi D_ref), k_E = sqrt((E - Bz) / D_ref) (the parabolic density of states
    of B. Flebus et al., PRB 95, 144420 (2017), Eq. (32), evaluated at the energy of the state), and an optional
    momentum-relaxing four-magnon rate Gamma_U(E) (umklapp; interpolated from four_magnon_rate).
Interface pumping (J. Barker and G. E. W. Bauer, PRL 117, 217201 (2016), Eq. (6)): the equal-time correlator
    S = (1/N_c) sum_i < dS^y_i/dt S^x_i - dS^x_i/dt S^y_i >    (normalized spins, s^-1)
in LSWT: S = (1/N_c) sum_{k,b} c_b (E_b / hbar) n_b (2 / S) sum_i |t_ib|^2 / N_k, c_b = +1 (alpha, '+' chirality),
-1 (beta).  With classical (Rayleigh-Jeans) occupations E n = k_B T and the para-unitary completeness
sum_b c_b |t_ib|^2 = sigma_i this is exactly S = (2 k_B T / hbar S) (sum_i sigma_i / N_c), spectrum independent
(checked); with Bose occupations the frozen optical modes make S depend on the spectrum.

Four-magnon scattering (four_magnon_rate): the Born rate of engines.magnon_interactions.AntiferromagnetQuartic
(Holstein-Primakoff quartic vertex of every bond, golden rule, linear tetrahedron method for the energy delta, the
2-2 processes conserve N_alpha and N_beta) on the 20-band model, restricted to a set of bands for the other three legs
and split into
    normal (N): k1 + k2 - k3 in the first zone (all momenta folded into it) / umklapp (U): it needs a reciprocal vector;
    intra (all four legs on the acoustic branch) / inter (at least one leg on another branch).
U processes and the current-relaxing part of interbranch processes are the momentum-relaxing collisions missing from
the continuum model of yig_magnons (whose four-magnon collisions are normal, Callaway).
"""
from dataclasses import dataclass, field, replace
import math

import numpy as np
from scipy.constants import e as E_CHARGE, hbar as HBAR, k as K_B

from ..models import yig_garnet as YG
from .nonlocal_pt import BulkMagnonCoefficients

__all__ = ["YIGMultiband", "bz_quadrature", "pumping_correlator", "four_magnon_rate"]

MEV = 1e-3 * E_CHARGE


def bz_quadrature(a=YG.A_YIG, n_face=4, n_log=32, n_lin=24, k_lo=1e-4, f_c=0.25):
    """(k, w): Cartesian points (P, 3) in 1/A and weights (P,) in 1/A^3 (d^3k, without (2 pi)^-3) of the first bcc
    zone cut into the 12 pyramids Gamma + rhombic face (module text): k = s (c + u e1 + v e2), d^3k =
    s^2 |c . (e1 x e2)| ds du dv, Gauss-Legendre n_face x n_face in (u, v), radial nodes in ln s on [k_lo / |F|, f_c]
    (n_log) and in s on [f_c, 1] (n_lin).  The weights add up to the zone volume minus the ball k < k_lo."""
    gu, wu = np.polynomial.legendre.leggauss(n_face)
    gu, wu = 0.5 * (gu + 1), 0.5 * wu
    gl, wl = np.polynomial.legendre.leggauss(n_log)
    gk, wk = np.polynomial.legendre.leggauss(n_lin)
    ks, ws = [], []
    for c, e1, e2 in YG.bz_faces(a):
        jac = abs(float(c @ np.cross(e1, e2)))
        for u, wuu in zip(gu, wu):
            for v, wv in zip(gu, wu):
                F = c + u * e1 + v * e2
                u0, u1 = math.log(k_lo / np.linalg.norm(F)), math.log(f_c)
                s_log = np.exp(0.5 * (u1 - u0) * (gl + 1) + u0)
                w_log = 0.5 * (u1 - u0) * wl * s_log ** 3                # s^2 ds = s^3 d ln s
                s_lin = 0.5 * (1 - f_c) * (gk + 1) + f_c
                w_lin = 0.5 * (1 - f_c) * wk * s_lin ** 2
                s = np.r_[s_log, s_lin]
                ks.append(s[:, None] * F[None])
                ws.append(np.r_[w_log, w_lin] * jac * wuu * wv)
    return np.concatenate(ks), np.concatenate(ws)


def pumping_correlator(garnet, T, N=12, classical=False, bands=None, k=None):
    """Interface pumping correlator S(T) (s^-1) of Barker and Bauer in LSWT (module text) on an N^3 mesh: dict with
    total, alpha (alpha bands only), beta and acoustic parts.  classical=True: Rayleigh-Jeans occupations."""
    kk = garnet.bz_mesh(N) if k is None else np.asarray(k, float)
    E, t = garnet.modes(kk)
    amp = np.sum(np.abs(t) ** 2, axis=-2)                            # sum_i |t_ib|^2
    c = np.where(np.arange(garnet.n) < garnet.n_plus, 1.0, -1.0)
    kT = K_B * T / MEV
    En = kT * np.ones_like(E) if classical else E / np.expm1(np.clip(E / kT, 1e-12, 700))
    terms = c * En * MEV / HBAR * amp * (2.0 / garnet.S) / garnet.n     # per k, per band
    per_band = np.mean(terms, axis=0)
    out = dict(total=float(per_band.sum()), alpha=float(per_band[:garnet.n_plus].sum()),
               beta=float(per_band[garnet.n_plus:].sum()), acoustic=float(per_band[garnet.acoustic]))
    out["classical_closed_form"] = 2 * K_B * T / (HBAR * garnet.S) * float(np.sum(garnet.sigma)) / garnet.n
    return out


@dataclass
class YIGMultiband:
    """
    Boltzmann transport of the 20 YIG branches (module text).  garnet: models.yig_garnet.YIGGarnet (Princep et al.
    exchange); L_b film thickness (m); alpha Gilbert damping; X_dis (m^3/s^2) disorder; D_ref (J m^2) the stiffness of
    the disorder density of states; bands: 'all' (20 LSWT bands), 'acoustic' (the acoustic LSWT branch only) or
    'parabolic' (one branch Bz + D_ref k^2 in the same zone: the continuum model of yig_magnons for comparison);
    umklapp: None or a callable Gamma_U(E_J, T) (1/s) added to the momentum-relaxing rates of every state.
    Quadrature: 12 n_face^2 directions, n_log + n_lin radial nodes (bz_quadrature).
    """
    garnet: object = None
    L_b: float = 210e-9
    alpha: float = 1e-4
    X_dis: float = 1e-5
    D_ref: float = 8.458e-40
    bands: str = "all"
    umklapp: object = None
    n_face: int = 4
    n_log: int = 32
    n_lin: int = 24
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        if self.garnet is None:
            self.garnet = YG.YIGGarnet()
        if self.bands not in ("all", "acoustic", "parabolic"):
            raise ValueError("bands: 'all', 'acoustic' or 'parabolic'")

    # -------------------------------------------------------------- states
    def states(self):
        """Dict: k (P, 3) 1/m, w (P,) 1/m^3 (d^3k/(2 pi)^3), E (P, nb) J, v (P, nb) |velocity| m/s, s (P, nb) S^z per
        magnon, kE (P, nb) the disorder wave number (1/m)."""
        if "st" in self._cache:
            return self._cache["st"]
        g = self.garnet
        Bz_J = g.Bz * MEV
        k_lo = 1e-3 * math.sqrt(max(Bz_J, 1e-30) / self.D_ref) * 1e-10          # 1/A
        k, w = bz_quadrature(g.a, self.n_face, self.n_log, self.n_lin, k_lo=k_lo)
        if self.bands == "parabolic":
            kn = np.linalg.norm(k, axis=1) * 1e10
            E = (Bz_J + self.D_ref * kn ** 2)[:, None]
            v = (2 * self.D_ref * kn / HBAR)[:, None]
            s = -np.ones_like(E)
        else:
            Em, hv, t = g.bands(k)
            E = Em * MEV
            v = np.linalg.norm(hv, axis=-1) * MEV * 1e-10 / HBAR
            s = -np.einsum("pib,i,pib->pb", np.conj(t), g.sigma.astype(float), t).real
            if self.bands == "acoustic":
                E, v, s = E[:, [g.acoustic]], v[:, [g.acoustic]], s[:, [g.acoustic]]
        kE = np.sqrt(np.maximum(E - Bz_J, 0.0) / self.D_ref)
        st = dict(k=k * 1e10, w=w * 1e30 / (2 * math.pi) ** 3, E=E, v=v, s=s, kE=kE)
        self._cache["st"] = st
        return st

    def magnetization(self, T):
        """LSWT M(T)/M(0) on the zone quadrature of the states (bands 'all'; models.yig_garnet.YIGGarnet.magnetization)."""
        if self.bands != "all":
            raise ValueError("magnetization: bands='all'")
        st = self.states()
        return self.garnet.magnetization(T, k=st["k"] * 1e-10, w=st["w"] * (2 * math.pi) ** 3 * 1e-30,
                                         E=st["E"] / MEV, s=st["s"])

    def rates(self, T):
        """dict of rates (P, nb) in 1/s: boundary, gilbert, disorder, umklapp (if set) and total (momentum relaxing)."""
        st = self.states()
        r = dict(boundary=st["v"] / self.L_b, gilbert=2 * self.alpha * st["E"] / HBAR,
                 disorder=self.X_dis * HBAR * st["kE"] / (2 * math.pi * self.D_ref))
        tot = r["boundary"] + r["gilbert"] + r["disorder"]
        if self.umklapp is not None:
            r["umklapp"] = np.asarray(self.umklapp(st["E"], T), float) * np.ones_like(tot)
            tot = tot + r["umklapp"]
        r["total"] = tot
        return r

    # -------------------------------------------------------------- transport
    def coefficients(self, T):
        """Transport coefficients at T (K): dict with per-band arrays sigma_b, zeta_b, chi_b, R_b, n_b (magnons per
        volume), the spin-weighted totals sigma_s, zeta_s, the one-band readings (alpha, acoustic), populations and
        `channel`: the nonlocal_pt.BulkMagnonCoefficients of the spin transport (sigma_s, zeta_s, chi, R)."""
        st = self.states()
        r = self.rates(T)
        kT = K_B * T
        x = st["E"] / kT
        mdn = np.exp(-x) / np.expm1(-x) ** 2 / kT                     # -dn/dE
        occ = 1.0 / np.expm1(np.clip(x, 1e-12, 700))
        w = st["w"][:, None]
        tau = 1.0 / r["total"]
        base = w * st["v"] ** 2 / 3 * tau * mdn
        sig_b = base.sum(0)
        zeta_b = (base * st["E"] / T).sum(0)
        kap_b = (base * st["E"] ** 2 / T).sum(0)
        chi_b = (w * mdn).sum(0)
        R_b = (w * mdn * r["gilbert"]).sum(0)
        n_b = (w * occ).sum(0)
        s_b = np.round(np.mean(st["s"], 0))
        g = self.garnet
        alpha_mask = s_b < 0
        sigma_s, zeta_s = float(sig_b.sum()), float(np.sum(-s_b * zeta_b))
        chi, R = float(chi_b.sum()), float(R_b.sum())
        lam = math.sqrt(sigma_s / R) if R > 0 else float("nan")
        ac = g.acoustic if self.bands == "all" else 0
        out = dict(T=T, sigma_b=sig_b, zeta_b=zeta_b, kappa_b=kap_b, chi_b=chi_b, R_b=R_b, n_b=n_b, s_b=s_b,
                   sigma_s=sigma_s, zeta_s=zeta_s, sigma_number=sigma_s, zeta_number=float(zeta_b.sum()),
                   sigma_alpha=float(sig_b[alpha_mask].sum()), zeta_alpha=float(zeta_b[alpha_mask].sum()),
                   sigma_acoustic=float(sig_b[ac]), zeta_acoustic=float(zeta_b[ac]),
                   n_alpha=float(n_b[alpha_mask].sum()), n_beta=float(n_b[~alpha_mask].sum()),
                   sigma_m=2 * E_CHARGE ** 2 * sigma_s, L=2 * E_CHARGE * T * zeta_s, lambda_m=lam)
        tau_mean = sigma_s / float(np.sum(w * st["v"] ** 2 / 3 * mdn))
        out["channel"] = BulkMagnonCoefficients(T=T, tau=tau_mean, sigma_N=sigma_s, zeta_N=zeta_s,
                                                sigma_m=out["sigma_m"], L=out["L"], kappa_m=float(kap_b.sum()),
                                                chi=chi, relaxation=R, lambda_m=lam,
                                                extra=dict(sigma_alpha=out["sigma_alpha"], zeta_alpha=out["zeta_alpha"]))
        return out

    def one_band_channel(self, T, which="alpha"):
        """BulkMagnonCoefficients of the one-band reading ('alpha': alpha bands only, 'acoustic'): sigma, zeta, chi
        and R of those bands alone."""
        c = self.coefficients(T)
        sel = c["s_b"] < 0 if which == "alpha" else (np.arange(len(c["s_b"])) == (
            self.garnet.acoustic if self.bands == "all" else 0))
        s, z = float(c["sigma_b"][sel].sum()), float(c["zeta_b"][sel].sum())
        chi, R = float(c["chi_b"][sel].sum()), float(c["R_b"][sel].sum())
        lam = math.sqrt(s / R) if R > 0 else float("nan")
        return BulkMagnonCoefficients(T=T, tau=float("nan"), sigma_N=s, zeta_N=z, sigma_m=2 * E_CHARGE ** 2 * s,
                                      L=2 * E_CHARGE * T * z, kappa_m=float(c["kappa_b"][sel].sum()), chi=chi,
                                      relaxation=R, lambda_m=lam)


# ====================================================================================== four-magnon scattering
def four_magnon_rate(garnet, k, band, T, bands=None, processes=("2-2",), n_q=8, n_kp=8, q_patch=None,
                     kp_patch=None, chunk=2, goldstone_cut=1e-6, workers=None):
    """
    Born four-magnon relaxation rate (1/s) of the mode (band, k) of the YIG model (k in 1/A), split into normal /
    umklapp and intra / interbranch processes (module text).  Same golden rule, vertex and tetrahedron quadrature as
    AntiferromagnetQuartic.relaxation_rate on a three-dimensional lattice (midpoint rule for k2 over q_patch, linear
    tetrahedron method for k3 over kp_patch; default: the whole reciprocal cell with n_q^3 and n_kp^3 cells), with the
    other three legs restricted to `bands` (default: the acoustic and the lowest beta branch).  T in K.
    Returns {(process, 'N' | 'U', 'intra' | 'inter'): rate} and 'total'.  Parallel over the k2 chunks
    (qinetic.parallel.pmap, workers as there).
    """
    from .. import parallel
    from ..engines.magnon_interactions import _PROCESSES, bose, delta_integral_3d
    m = garnet.quartic
    bands = tuple(range(garnet.n)) if bands == "all" else tuple(bands or (garnet.acoustic, garnet.beta_low))
    kTm = K_B * T / MEV                                                     # meV
    k = np.asarray(k, float)
    qP = q_patch or m.bz_patch(n_q)
    kP = kp_patch or m.bz_patch(n_kp)
    E1, t1 = garnet.modes(k)
    E1 = float(E1[band])
    F1 = m._leg(t1[:, band], k, band, False)
    Q, wq = qP.centers()
    V = kP.vertices()
    cell = kP.volume() / kP.n ** 3
    E3a, t3a = garnet.modes(V)
    n3a = bose(np.maximum(E3a, 1e-300), kTm)
    k1w = YG.fold_bz(k, garnet.a)
    Vw = YG.fold_bz(V, garnet.a)
    combos = {p: [c for c in m.combos(p, band) if all(b in bands for b in c)] for p in processes}

    def run(sl):
        res = {}
        q = Q[sl]
        if len(q) == 0:
            return res
        qw = YG.fold_bz(q, garnet.a)
        E2a, t2a = garnet.modes(q)
        n2a = bose(np.maximum(E2a, 1e-300), kTm)
        for proc in processes:
            s2, s3, outs, pref = _PROCESSES[proc]
            k4 = k + s2 * q[:, None, None, None, :] + s3 * V[None]
            E4a, t4a = garnet.modes(k4)
            n4a = bose(np.maximum(E4a, 1e-300), kTm)
            k4w = k1w + s2 * qw[:, None, None, None, :] + s3 * Vw[None]
            U = np.linalg.norm(YG.fold_bz(k4w, garnet.a) - k4w, axis=-1) > 1e-6
            sg = [-1.0 if o else 1.0 for o in outs]
            ranges = [(E2a.min(0), E2a.max(0)), (E3a.reshape(-1, garnet.n).min(0), E3a.reshape(-1, garnet.n).max(0)),
                      (E4a.reshape(-1, garnet.n).min(0), E4a.reshape(-1, garnet.n).max(0))]
            for b2, b3, b4 in combos[proc]:
                # energy window: skip band triples whose energy shell cannot be met anywhere on this chunk
                lo = E1 + sum(s * (rg[0][b] if s > 0 else rg[1][b]) for s, rg, b in zip(sg, ranges, (b2, b3, b4)))
                hi = E1 + sum(s * (rg[1][b] if s > 0 else rg[0][b]) for s, rg, b in zip(sg, ranges, (b2, b3, b4)))
                if lo >= 0 or hi < 0:
                    continue
                E2 = np.broadcast_to(E2a[:, b2][:, None, None, None], E4a.shape[:-1])
                E3 = np.broadcast_to(E3a[..., b3][None], E4a.shape[:-1])
                E4 = E4a[..., b4]
                f = E1 + sg[0] * E2 + sg[1] * E3 + sg[2] * E4
                gold = (E2 < goldstone_cut) | (E3 < goldstone_cut) | (E4 < goldstone_cut)
                corners = [f[:, i:i + kP.n, j:j + kP.n, l:l + kP.n] for i in (0, 1) for j in (0, 1) for l in (0, 1)]
                cr = (np.min(corners, 0) < 0) & (np.max(corners, 0) >= 0)
                vm = np.zeros(f.shape, bool)
                for i in (0, 1):
                    for j in (0, 1):
                        for l in (0, 1):
                            vm[:, i:i + kP.n, j:j + kP.n, l:l + kP.n] |= cr
                vm &= ~gold
                iq, i1, i2, i3 = np.nonzero(vm)
                if len(iq) == 0:
                    continue
                g = np.zeros(f.shape)
                F2 = m._leg(t2a[iq, :, b2], q[iq], b2, outs[0])
                F3 = m._leg(t3a[i1, i2, i3, :, b3], V[i1, i2, i3], b3, outs[1])
                F4 = m._leg(t4a[iq, i1, i2, i3, :, b4], k4[iq, i1, i2, i3], b4, outs[2])
                M = m._amplitude([F1, F2, F3, F4])
                nn = [n2a[iq, b2], n3a[i1, i2, i3, b3], n4a[iq, i1, i2, i3, b4]]
                nin = [x for x, o in zip(nn, outs) if not o]
                nout = [x for x, o in zip(nn, outs) if o]
                br = np.prod(nin, 0) * np.prod([1 + x for x in nout], 0) * -np.expm1(-E1 / kTm)
                g[iq, i1, i2, i3] = np.abs(M) ** 2 * br
                kind = "intra" if all(b == garnet.acoustic for b in (band, b2, b3, b4)) else "inter"
                for tag, mask in (("N", ~U), ("U", U)):
                    if not np.any(mask & vm):
                        continue
                    val = float(np.sum(delta_integral_3d(f, np.where(mask, g, 0.0), cell))) * wq
                    key = (proc, tag, kind)
                    res[key] = res.get(key, 0.0) + pref * val
        return res

    nparts = max(1, math.ceil(len(Q) / chunk))
    parts = parallel.pmap(run, [parallel.split(len(Q), nparts, i) for i in range(nparts)], workers=workers)
    out = {}
    for p in parts:
        for key, v in p.items():
            out[key] = out.get(key, 0.0) + v
    conv = MEV / HBAR / m.bz_area ** 2                                       # meV -> 1/s
    out = {key: v * conv for key, v in out.items()}
    out["total"] = float(sum(out.values()))
    return out
